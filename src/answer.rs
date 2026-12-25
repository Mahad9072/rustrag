//! Extractive answer composition — a readable answer with citations,
//! without an LLM.
//!
//! The top retrieved chunks are mined for the sentences most relevant
//! to the query (stemmed + synonym-aware term overlap, weighted by
//! chunk score). The best sentences are stitched in source order, each
//! followed by its citation marker `[1]`, `[2]`, … pointing at the
//! ranked source list. If retrieval confidence is too low, the answer
//! honestly says "not found" instead of dressing up weak matches.
//!
//! This is deliberately extractive: every word comes from the user's
//! documents, so it cannot hallucinate. An Ollama-generated answer can
//! replace the composer later; citations stay the same.

use crate::embed::{analyze, synonyms_of};
use std::collections::HashSet;

/// Below this top-chunk cosine score, retrieval is treated as no match.
/// TF-IDF cosine scores run lower than neural ones; on the sample books
/// relevant hits score ~0.15–0.35. Score alone is not trusted (hash
/// collisions inflate unrelated queries on small corpora), so `compose`
/// also requires lexical evidence: an exact or synonym query term must
/// actually appear in the top chunk.
pub const MIN_SCORE: f32 = 0.06;

/// One retrieved chunk, as the composer sees it.
#[derive(Debug, Clone)]
pub struct Source<'a> {
    pub document: &'a str,
    pub text: &'a str,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Answer {
    /// Composed answer text with `[n]` citation markers, or the
    /// not-found message when `found` is false.
    pub text: String,
    pub found: bool,
    /// 0.0–1.0 retrieval confidence (top score + separation margin).
    pub confidence: f32,
    /// "high" | "medium" | "low" | "none"
    pub confidence_label: &'static str,
    /// 1-based source ranks actually cited, in citation order.
    pub cited: Vec<usize>,
}

/// Split text into sentences (., !, ? terminators). Keeps it simple
/// and predictable; abbreviations may split early, which only affects
/// sentence granularity, never correctness of the words shown.
pub fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        cur.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let s = cur.trim().to_string();
            if s.split_whitespace().count() >= 3 {
                out.push(s);
            }
            cur.clear();
        }
    }
    let tail = cur.trim().to_string();
    if tail.split_whitespace().count() >= 3 {
        out.push(tail);
    }
    out
}

fn confidence_of(sources: &[Source]) -> f32 {
    let Some(top) = sources.first() else {
        return 0.0;
    };
    if top.score < MIN_SCORE {
        return (top.score / MIN_SCORE * 0.25).clamp(0.0, 0.25);
    }
    // Saturating map of the top score, plus a small bonus when the
    // top hit clearly separates from the runner-up.
    let base = 1.0 - (-top.score * 5.0).exp();
    let margin = sources
        .get(1)
        .map(|s| ((top.score - s.score) / top.score.max(1e-6)).clamp(0.0, 1.0))
        .unwrap_or(0.5);
    (base * 0.85 + margin * 0.15).clamp(0.0, 1.0)
}

fn label(confidence: f32, found: bool) -> &'static str {
    if !found {
        "none"
    } else if confidence >= 0.65 {
        "high"
    } else if confidence >= 0.40 {
        "medium"
    } else {
        "low"
    }
}

/// Compose an answer for `query` from ranked `sources` (best first).
pub fn compose(query: &str, sources: &[Source]) -> Answer {
    let confidence = confidence_of(sources);
    // Lexical-evidence gate: exact term, or >=2 synonym terms, or one
    // synonym with a strong score. Stops hash-noise "matches".
    let evidence = sources.first().is_some_and(|top| {
        let q_terms: HashSet<String> = analyze(query).into_iter().collect();
        let top_terms: HashSet<String> = analyze(top.text).into_iter().collect();
        let exact = q_terms.intersection(&top_terms).count();
        let syn = q_terms
            .iter()
            .filter(|t| !top_terms.contains(*t))
            .filter(|t| synonyms_of(t).iter().any(|s| top_terms.contains(s)))
            .count();
        exact >= 1 || syn >= 2 || (syn >= 1 && top.score >= 0.15)
    });
    let found = evidence && sources.first().is_some_and(|s| s.score >= MIN_SCORE);
    if !found {
        return Answer {
            text: "Not found in your documents. Nothing indexed matches that closely enough — try the words the document itself would use, or add a file that covers it.".to_string(),
            found: false,
            confidence,
            confidence_label: "none",
            cited: Vec::new(),
        };
    }

    // Query terms + their synonyms, for sentence scoring.
    let q_terms: HashSet<String> = analyze(query).into_iter().collect();
    let mut q_expanded: HashSet<String> = q_terms.clone();
    for t in &q_terms {
        for s in synonyms_of(t) {
            q_expanded.insert(s.clone());
        }
    }

    // Score every sentence in the top sources.
    struct Cand {
        source_rank: usize, // 0-based
        sentence_idx: usize,
        text: String,
        score: f32,
    }
    let mut cands: Vec<Cand> = Vec::new();
    for (rank, src) in sources.iter().take(5).enumerate() {
        if src.score < MIN_SCORE * 0.6 {
            continue;
        }
        for (si, sent) in sentences(src.text).into_iter().enumerate() {
            let terms: HashSet<String> = analyze(&sent).into_iter().collect();
            if terms.is_empty() {
                continue;
            }
            let exact = terms.intersection(&q_terms).count() as f32;
            let expanded = terms.intersection(&q_expanded).count() as f32;
            // Exact query words count double; synonyms support.
            let overlap = exact * 2.0 + (expanded - exact).max(0.0);
            if overlap <= 0.0 {
                continue;
            }
            let coverage = overlap / (q_terms.len().max(1) as f32 * 2.0);
            let score = coverage * 0.7 + src.score * 0.3 - rank as f32 * 0.02;
            cands.push(Cand {
                source_rank: rank,
                sentence_idx: si,
                text: sent,
                score,
            });
        }
    }

    if cands.is_empty() {
        // Retrieval matched but no single sentence contains query terms
        // (match came from trigrams/bigrams). Fall back to the opening
        // of the top chunk, cited — still honest, still sourced.
        let top = &sources[0];
        let opening: String = sentences(top.text)
            .into_iter()
            .take(2)
            .collect::<Vec<_>>()
            .join(" ");
        let opening = if opening.is_empty() {
            top.text.chars().take(300).collect()
        } else {
            opening
        };
        return Answer {
            text: format!("{opening} [1]"),
            found: true,
            confidence,
            confidence_label: label(confidence, true),
            cited: vec![1],
        };
    }

    cands.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    // Pick top sentences, skipping near-duplicates (overlap chunks
    // repeat sentences), at most 2 per source, 4 total.
    let mut picked: Vec<Cand> = Vec::new();
    let mut per_source: Vec<usize> = vec![0; sources.len()];
    for cand in cands {
        if picked.len() >= 4 {
            break;
        }
        if per_source[cand.source_rank] >= 2 {
            continue;
        }
        let norm: HashSet<String> = analyze(&cand.text).into_iter().collect();
        let duplicate = picked.iter().any(|p| {
            let other: HashSet<String> = analyze(&p.text).into_iter().collect();
            let inter = norm.intersection(&other).count() as f32;
            let union = norm.union(&other).count().max(1) as f32;
            inter / union > 0.6
        });
        if duplicate {
            continue;
        }
        per_source[cand.source_rank] += 1;
        picked.push(cand);
    }
    // Read in source order, not score order.
    picked.sort_by_key(|c| (c.source_rank, c.sentence_idx));

    let mut cited: Vec<usize> = Vec::new();
    let mut parts: Vec<String> = Vec::new();
    for cand in &picked {
        let cite = cand.source_rank + 1;
        if !cited.contains(&cite) {
            cited.push(cite);
        }
        parts.push(format!("{} [{}]", cand.text, cite));
    }
    Answer {
        text: parts.join(" "),
        found: true,
        confidence,
        confidence_label: label(confidence, true),
        cited,
    }
}
