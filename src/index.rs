//! Brute-force (exact) cosine search: compare the query against every
//! vector. O(n·dim) per query — perfect for small collections and the
//! ground truth that HNSW recall is measured against.

use crate::{cosine, Hit};

#[derive(Debug, Default)]
pub struct BruteForceIndex {
    vectors: Vec<Vec<f32>>,
}

impl BruteForceIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_vectors(vectors: Vec<Vec<f32>>) -> Self {
        BruteForceIndex { vectors }
    }

    /// Add a vector, returns its id.
    pub fn add(&mut self, vector: Vec<f32>) -> usize {
        self.vectors.push(vector);
        self.vectors.len() - 1
    }

    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Top-`k` most similar vectors, best first.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<Hit> {
        let mut hits: Vec<Hit> = self
            .vectors
            .iter()
            .enumerate()
            .map(|(id, v)| Hit {
                id,
                score: cosine(query, v),
            })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        hits.truncate(k);
        hits
    }
}
