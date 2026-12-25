//! Text embeddings: turn text into a fixed-size vector of numbers whose
//! direction captures meaning, so similar texts point the same way.
//!
//! Everything goes through the [`Embedder`] trait. [`TfIdfHashEmbedder`]
//! is pure Rust — no model download, works offline. A neural embedder
//! (Candle + all-MiniLM-L6-v2) can implement the same trait later;
//! chunking, indexing, HNSW and the CLI do not change.
//!
//! v2 semantic upgrades over plain TF-IDF (still zero dependencies):
//! - **stopword removal** — "the/and/what" no longer dilute the vector
//! - **light stemming** — searching / searched / searches → `search`
//! - **synonym expansion** — a small curated dictionary, so a query for
//!   "fast search" also matches a chunk that says "quick retrieval"
//! - **character trigrams** — spelling variation still overlaps
//!   ("retrival" vs "retrieval" share most trigrams)
//!
//! Honest limit: this is lexical semantics, not a neural model. It
//! bridges common synonyms and word forms; it does not understand
//! paraphrases the dictionary does not cover.

use crate::normalize;
use std::collections::HashMap;
use std::sync::OnceLock;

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

/// Common English stopwords: high frequency, near-zero meaning.
const STOPWORDS: &[&str] = &[
    "a", "about", "above", "after", "again", "all", "also", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "but", "by", "can", "could", "did", "do", "does",
    "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me",
    "more", "most", "my", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "our", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your",
];

pub fn is_stopword(token: &str) -> bool {
    STOPWORDS.binary_search(&token).is_ok()
}

/// Light suffix-stripping stemmer (Porter-inspired, deliberately small).
/// Collapses word forms: `searching/searched/searches → search`.
pub fn stem(word: &str) -> String {
    let w = word;
    if w.len() <= 3 {
        return w.to_string();
    }
    if let Some(s) = w.strip_suffix("ies") {
        if s.len() >= 2 {
            return format!("{s}y");
        }
    }
    if let Some(s) = w.strip_suffix("ing") {
        if s.len() >= 3 {
            return undouble_or_restore_e(s);
        }
    }
    if let Some(s) = w.strip_suffix("ed") {
        if s.len() >= 3 {
            return undouble_or_restore_e(s);
        }
    }
    if let Some(s) = w.strip_suffix("ly") {
        if s.len() >= 3 {
            return s.to_string();
        }
    }
    if let Some(s) = w.strip_suffix("ness") {
        if s.len() >= 3 {
            return s.to_string();
        }
    }
    if let Some(s) = w.strip_suffix("ment") {
        if s.len() >= 4 && !s.ends_with('u') {
            return s.to_string();
        }
    }
    if let Some(s) = w.strip_suffix("es") {
        if s.len() >= 3
            && (s.ends_with('s') || s.ends_with('x') || s.ends_with('z')
                || s.ends_with("ch") || s.ends_with("sh"))
        {
            return s.to_string();
        }
    }
    if let Some(s) = w.strip_suffix('s') {
        if s.len() >= 3 && !s.ends_with('s') && !s.ends_with('u') && !s.ends_with('i') {
            return s.to_string();
        }
    }
    w.to_string()
}

fn undouble_or_restore_e(s: &str) -> String {
    let bytes = s.as_bytes();
    let n = bytes.len();
    if n >= 2 && bytes[n - 1] == bytes[n - 2] && !b"aeiou".contains(&bytes[n - 1]) {
        return s[..n - 1].to_string();
    }
    if n >= 3 {
        let (a, b, c) = (bytes[n - 3], bytes[n - 2], bytes[n - 1]);
        let vowel = |x: u8| b"aeiou".contains(&x);
        if !vowel(a) && vowel(b) && !vowel(c) && !b"wxy".contains(&c) {
            return format!("{s}e");
        }
    }
    s.to_string()
}

/// Curated synonym groups: every word expands to the others at reduced
/// weight, bridging vocabulary mismatch between asker and document.
/// Conservative on purpose — loose expansion trades precision for recall.
const SYNONYM_GROUPS: &[&[&str]] = &[
    &["fast", "quick", "rapid", "swift", "speedy"],
    &["search", "retrieval", "retrieve", "lookup", "query", "find"],
    &["document", "file", "text", "book", "page"],
    &["price", "cost", "fee", "charge", "rate"],
    &["buy", "purchase", "order"],
    &["big", "large", "huge", "massive"],
    &["small", "tiny", "little", "mini"],
    &["start", "begin", "launch", "initiate"],
    &["end", "finish", "complete", "conclude"],
    &["make", "create", "build", "generate", "produce"],
    &["use", "using", "usage", "utilize"],
    &["help", "support", "assist", "assistance"],
    &["error", "bug", "failure", "fault", "issue", "problem"],
    &["fix", "repair", "resolve", "solve"],
    &["show", "display", "present", "view"],
    &["hide", "hidden", "conceal"],
    &["send", "deliver", "ship", "dispatch"],
    &["receive", "get", "obtain", "fetch"],
    &["store", "save", "keep", "storage"],
    &["delete", "remove", "erase"],
    &["add", "insert", "append", "include"],
    &["change", "modify", "update", "edit", "alter"],
    &["check", "verify", "validate", "confirm", "test"],
    &["user", "customer", "client", "visitor"],
    &["company", "business", "firm", "organization", "organisation"],
    &["job", "work", "career", "employment", "role"],
    &["money", "payment", "pay", "cash", "billing"],
    &["free", "gratis", "complimentary"],
    &["private", "privacy", "confidential", "secure", "security"],
    &["local", "offline", "onsite"],
    &["online", "internet", "web", "cloud"],
    &["answer", "response", "reply", "solution"],
    &["question", "ask", "inquiry", "enquiry"],
    &["important", "critical", "essential", "key", "vital"],
    &["good", "great", "excellent", "best"],
    &["bad", "poor", "worst", "terrible"],
    &["new", "fresh", "recent", "latest"],
    &["old", "ancient", "outdated", "legacy"],
    &["easy", "simple", "straightforward"],
    &["hard", "difficult", "complex", "tough"],
    &["learn", "study", "training", "education", "course"],
    &["teach", "tutorial", "guide", "lesson"],
    &["image", "picture", "photo", "photograph"],
    &["video", "clip", "recording"],
    &["voice", "audio", "speech", "sound"],
    &["phone", "mobile", "smartphone", "cellphone"],
    &["computer", "laptop", "pc", "machine"],
    &["food", "meal", "dish", "cuisine"],
    &["restaurant", "cafe", "eatery", "diner"],
    &["delivery", "shipping", "courier"],
    &["health", "medical", "doctor", "clinic", "hospital"],
    &["student", "pupil", "learner"],
    &["teacher", "professor", "instructor", "tutor"],
    &["city", "town", "urban"],
    &["house", "home", "residence", "apartment"],
    &["car", "vehicle", "automobile"],
    &["travel", "trip", "journey", "tour"],
    &["weather", "climate", "temperature"],
    &["rain", "rainfall", "shower"],
    &["hot", "warm", "heat"],
    &["cold", "cool", "chilly"],
    &["happy", "glad", "pleased", "joy"],
    &["sad", "unhappy", "sorrow"],
    &["love", "like", "enjoy", "prefer"],
    &["need", "require", "want", "demand"],
    &["allow", "permit", "enable"],
    &["stop", "halt", "pause", "prevent"],
    &["increase", "grow", "growth", "rise", "raise"],
    &["decrease", "reduce", "decline", "lower"],
    &["similar", "related", "relevant", "matching", "match"],
    &["different", "distinct", "separate", "unique"],
    &["result", "outcome", "output", "conclusion"],
    &["data", "information", "info", "records"],
    &["model", "algorithm", "system", "engine"],
    &["meaning", "semantic", "semantics", "sense"],
    &["vector", "embedding", "representation"],
    &["index", "catalog", "catalogue", "directory"],
    &["chunk", "segment", "passage", "section", "paragraph"],
    &["summary", "summarize", "summarise", "overview", "abstract"],
    &["translate", "translation", "convert", "conversion"],
    &["detect", "detection", "recognize", "recognise", "identify"],
    &["predict", "prediction", "forecast", "estimate"],
    &["train", "fit", "fitting"],
    &["accuracy", "precision", "correctness"],
    &["speed", "latency", "performance", "throughput"],
    &["memory", "ram"],
    &["network", "connection", "connectivity"],
    &["password", "credential", "login", "authentication"],
    &["account", "profile", "registration"],
    &["message", "chat", "conversation"],
    &["booking", "reservation", "ordering"],
    &["menu", "dishes", "items"],
    &["discount", "offer", "deal", "sale", "promotion"],
    &["review", "rating", "feedback", "comment"],
    &["emotion", "sentiment", "feeling", "mood"],
    &["angry", "anger", "furious", "annoyed"],
    &["urgent", "urgency", "immediate", "immediately", "asap"],
];

fn synonym_map() -> &'static HashMap<String, Vec<String>> {
    static MAP: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for group in SYNONYM_GROUPS {
            let stems: Vec<String> = group.iter().map(|w| stem(w)).collect();
            for s in &stems {
                let entry = map.entry(s.clone()).or_default();
                for other in &stems {
                    if other != s && !entry.contains(other) {
                        entry.push(other.clone());
                    }
                }
            }
        }
        map
    })
}

/// Synonyms (stemmed) for an already-stemmed token.
pub fn synonyms_of(stemmed: &str) -> &[String] {
    synonym_map().get(stemmed).map(|v| v.as_slice()).unwrap_or(&[])
}

/// Analyzed tokens: tokenized, stopwords removed, stemmed. Falls back
/// to stemmed raw tokens if everything was a stopword.
pub fn analyze(text: &str) -> Vec<String> {
    let raw = tokenize(text);
    let kept: Vec<String> = raw.iter().filter(|t| !is_stopword(t)).map(|t| stem(t)).collect();
    if kept.is_empty() {
        raw.iter().map(|t| stem(t)).collect()
    } else {
        kept
    }
}

/// Weighted features: stemmed unigrams (sublinear TF), synonym
/// expansions (0.55x), character trigrams (0.30), bigrams (0.5).
/// Used for both IDF fitting and embedding so they always agree.
fn features(text: &str) -> Vec<(String, f32)> {
    let tokens = analyze(text);
    let mut out: Vec<(String, f32)> = Vec::new();
    fn push(out: &mut Vec<(String, f32)>, feat: String, w: f32) {
        match out.iter_mut().find(|(f, _)| *f == feat) {
            Some((_, total)) => *total += w,
            None => out.push((feat, w)),
        }
    }
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for tok in &tokens {
        match counts.iter_mut().find(|(t, _)| *t == tok.as_str()) {
            Some((_, c)) => *c += 1,
            None => counts.push((tok.as_str(), 1)),
        }
    }
    for (tok, c) in &counts {
        let tf = 1.0 + (*c as f32).ln();
        push(&mut out, tok.to_string(), tf);
        for syn in synonyms_of(tok) {
            push(&mut out, syn.clone(), 0.55 * tf);
        }
        if tok.chars().count() >= 4 {
            let padded = format!("#{tok}#");
            let chars: Vec<char> = padded.chars().collect();
            for tri in chars.windows(3) {
                let tri: String = tri.iter().collect();
                push(&mut out, format!("~{tri}"), 0.30);
            }
        }
    }
    for pair in tokens.windows(2) {
        push(&mut out, format!("{} {}", pair[0], pair[1]), 0.5);
    }
    out
}

/// FNV-1a hash — stable across runs/platforms, which matters because
/// index files store bucket numbers.
fn hash_token(token: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in token.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// TF-IDF embeddings with feature hashing + v2 lexical semantics.
/// Fit on the corpus with [`TfIdfHashEmbedder::fit`], or use
/// [`TfIdfHashEmbedder::unfitted`] (all IDF = 1) for a quick start.
#[derive(Debug, Clone)]
pub struct TfIdfHashEmbedder {
    dim: usize,
    pub idf: Vec<f32>,
}

impl TfIdfHashEmbedder {
    pub fn unfitted(dim: usize) -> Self {
        TfIdfHashEmbedder { dim, idf: vec![1.0; dim] }
    }

    pub fn fit<'a, I: IntoIterator<Item = &'a str>>(dim: usize, corpus: I) -> Self {
        let docs: Vec<Vec<(String, f32)>> = corpus.into_iter().map(features).collect();
        let n = docs.len().max(1) as f32;
        let mut df = vec![0usize; dim];
        for doc in &docs {
            let mut seen = vec![false; dim];
            for (feat, _) in doc {
                seen[(hash_token(feat) % dim as u64) as usize] = true;
            }
            for (i, s) in seen.iter().enumerate() {
                if *s {
                    df[i] += 1;
                }
            }
        }
        let idf = df.iter().map(|&d| ((n + 1.0) / (d as f32 + 1.0)).ln() + 1.0).collect();
        TfIdfHashEmbedder { dim, idf }
    }

    pub fn from_idf(idf: Vec<f32>) -> Self {
        TfIdfHashEmbedder { dim: idf.len(), idf }
    }

    fn add_feature(&self, v: &mut [f32], feature: &str, weight: f32) {
        let h = hash_token(feature);
        let bucket = (h % self.dim as u64) as usize;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[bucket] += sign * weight * self.idf[bucket];
    }
}

impl Embedder for TfIdfHashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0f32; self.dim];
        if self.dim == 0 {
            return v;
        }
        for (feat, weight) in features(text) {
            self.add_feature(&mut v, &feat, weight);
        }
        normalize(&mut v);
        v
    }
}
