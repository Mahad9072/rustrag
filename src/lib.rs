//! RustRAG — a fast, private, local RAG (Retrieval-Augmented Generation) engine in Rust.
//!
//! v2 (this crate):
//! - [`ingest`] — validate/clean .txt/.md documents, clear errors
//! - [`chunk`]  — split documents into overlapping chunks
//! - [`embed`]  — text -> vectors, behind the [`embed::Embedder`] trait
//!   (TF-IDF hash embeddings + stemming, synonyms, char trigrams;
//!   Candle + all-MiniLM-L6-v2 plugs in later by implementing the
//!   same trait — no other code changes)
//! - [`index`]  — brute-force cosine search (exact, the correctness baseline)
//! - [`hnsw`]   — HNSW approximate nearest-neighbour index, written from scratch
//! - [`answer`] — extractive answer composer with citations + confidence
//! - [`store`]  — index/document persistence (atomic, human-inspectable)
//! - [`server`] — std-only HTTP dashboard + JSON API, persistent docs
//! - [`bench`]  — synthetic benchmark: latency + recall@10, HNSW vs brute force
//!
//! Roadmap: Ollama answer generation, neural embeddings, PDF ingestion.

pub mod answer;
pub mod bench;
pub mod chunk;
pub mod embed;
pub mod hnsw;
pub mod index;
pub mod ingest;
pub mod rng;
pub mod server;
pub mod store;

/// A search hit: which item, and its cosine similarity score in [-1, 1]
/// (higher = more similar).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub id: usize,
    pub score: f32,
}

/// Cosine similarity between two vectors. Returns 0.0 for zero vectors
/// or mismatched lengths.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let d = dot(a, b);
    let na = dot(a, a);
    let nb = dot(b, b);
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    d / (na.sqrt() * nb.sqrt())
}

/// Dot product with multiple accumulators so the compiler can
/// auto-vectorize (a single FP accumulator cannot be reordered).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 4];
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (x, y) in ca.by_ref().zip(cb.by_ref()) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
    }
    let mut sum = acc[0] + acc[1] + acc[2] + acc[3];
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        sum += x * y;
    }
    sum
}

/// Scale a vector to unit length in place (no-op for zero vectors).
pub fn normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}
