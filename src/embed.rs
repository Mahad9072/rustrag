//! Text embeddings: turn text into a fixed-size vector of numbers whose
//! direction captures meaning, so similar texts point the same way.
//!
//! Everything goes through the [`Embedder`] trait. Phase 1 ships
//! [`TfIdfHashEmbedder`] (pure Rust, no model download, works offline).
//! Phase 3 plugs in Candle + all-MiniLM-L6-v2 by implementing this same
//! trait — chunking, indexing, HNSW and the CLI do not change.

use crate::normalize;

/// Anything that can turn text into a vector.
pub trait Embedder {
    fn dim(&self) -> usize;
    /// Embed one text. Implementations return L2-normalized vectors.
    fn embed(&self, text: &str) -> Vec<f32>;
}

/// Lowercase alphanumeric tokens, length >= 2.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            cur.extend(ch.to_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                tokens.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        tokens.push(cur);
    }
    tokens
}

/// FNV-1a hash — stable across runs/platforms (unlike std's SipHash with
/// random keys), which matters because index files store bucket numbers.
fn hash_token(token: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in token.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// TF-IDF embeddings with feature hashing.
///
/// Each token is hashed into one of `dim` buckets (signed hashing reduces
/// collision damage). A bucket's weight is TF (sublinear, `1 + ln(count)`)
/// times IDF (rare words count more than "the"/"and"). Bigrams are hashed
/// too, so word order carries a little signal.
///
/// Fit it on the corpus with [`TfIdfHashEmbedder::fit`], or use
/// [`TfIdfHashEmbedder::unfitted`] (all IDF = 1) for a quick start.
#[derive(Debug, Clone)]
pub struct TfIdfHashEmbedder {
    dim: usize,
    /// IDF weight per bucket, length = dim.
    pub idf: Vec<f32>,
}

impl TfIdfHashEmbedder {
    pub fn unfitted(dim: usize) -> Self {
        TfIdfHashEmbedder {
            dim,
            idf: vec![1.0; dim],
        }
    }

    /// Learn IDF weights from a corpus of documents/chunks.
    pub fn fit<'a, I: IntoIterator<Item = &'a str>>(dim: usize, corpus: I) -> Self {
        let docs: Vec<Vec<String>> = corpus.into_iter().map(tokenize).collect();
        let n = docs.len().max(1) as f32;
        let mut df = vec![0usize; dim];
        for doc in &docs {
            let mut seen = vec![false; dim];
            for tok in doc {
                seen[(hash_token(tok) % dim as u64) as usize] = true;
            }
            for (i, s) in seen.iter().enumerate() {
                if *s {
                    df[i] += 1;
                }
            }
        }
        let idf = df
            .iter()
            .map(|&d| ((n + 1.0) / (d as f32 + 1.0)).ln() + 1.0)
            .collect();
        TfIdfHashEmbedder { dim, idf }
    }

    /// Rebuild from stored IDF weights (used when loading an index file).
    pub fn from_idf(idf: Vec<f32>) -> Self {
        TfIdfHashEmbedder {
            dim: idf.len(),
            idf,
        }
    }

    fn add_feature(&self, v: &mut [f32], feature: &str, weight: f32) {
        let h = hash_token(feature);
        let bucket = (h % self.dim as u64) as usize;
        // Sign from a high bit so collisions cancel instead of only adding.
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[bucket] += sign * weight * self.idf[bucket];
    }
}

impl Embedder for TfIdfHashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let tokens = tokenize(text);
        let mut v = vec![0.0f32; self.dim];
        if tokens.is_empty() {
            return v;
        }
        // Unigram term frequencies (sublinear scaling).
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for tok in &tokens {
            match counts.iter_mut().find(|(t, _)| *t == tok.as_str()) {
                Some((_, c)) => *c += 1,
                None => counts.push((tok.as_str(), 1)),
            }
        }
        for (tok, c) in &counts {
            let tf = 1.0 + (*c as f32).ln();
            self.add_feature(&mut v, tok, tf);
        }
        // Bigrams at half weight.
        for pair in tokens.windows(2) {
            let bigram = format!("{} {}", pair[0], pair[1]);
            self.add_feature(&mut v, &bigram, 0.5);
        }
        normalize(&mut v);
        v
    }
}
