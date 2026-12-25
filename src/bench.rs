//! Synthetic benchmark: HNSW vs brute force on clustered vectors
//! (clusters mimic real embeddings, where related items group together).
//!
//! Reports build time, mean query latency, speedup, and recall@10
//! (fraction of the exact top-10 that HNSW also found).

use crate::hnsw::HnswIndex;
use crate::index::BruteForceIndex;
use crate::rng::Rng;
use crate::{normalize, Hit};
use std::collections::HashSet;
use std::time::Instant;

pub struct BenchResult {
    pub n: usize,
    pub dim: usize,
    pub queries: usize,
    pub ef_search: usize,
    pub hnsw_build_ms: f64,
    pub brute_query_us: f64,
    pub hnsw_query_us: f64,
    pub recall_at_10: f64,
}

impl BenchResult {
    pub fn speedup(&self) -> f64 {
        self.brute_query_us / self.hnsw_query_us
    }
}

/// Generate `n` clustered unit vectors: pick a random cluster centre,
/// add Gaussian noise. Queries are fresh points from the same clusters.
pub fn synthetic(n: usize, dim: usize, clusters: usize, queries: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut rng = Rng::new(seed);
    let centers: Vec<Vec<f32>> = (0..clusters)
        .map(|_| {
            let mut c: Vec<f32> = (0..dim).map(|_| rng.next_gauss()).collect();
            normalize(&mut c);
            c
        })
        .collect();
    let make = |rng: &mut Rng| {
        let center = &centers[rng.below(clusters)];
        let mut v: Vec<f32> = center
            .iter()
            .map(|c| c + rng.next_gauss() * 1.2 / (dim as f32).sqrt())
            .collect();
        normalize(&mut v);
        v
    };
    let data: Vec<Vec<f32>> = (0..n).map(|_| make(&mut rng)).collect();
    let qs: Vec<Vec<f32>> = (0..queries).map(|_| make(&mut rng)).collect();
    (data, qs)
}

pub fn run(n: usize, dim: usize, queries: usize, ef_search: usize) -> BenchResult {
    let (data, qs) = synthetic(n, dim, 100, queries, 42);

    let brute = BruteForceIndex::from_vectors(data.clone());

    let t = Instant::now();
    let mut hnsw = HnswIndex::with_defaults(42);
    for v in &data {
        hnsw.add(v.clone());
    }
    let hnsw_build_ms = t.elapsed().as_secs_f64() * 1000.0;

    // Warm up, then time both over the same queries.
    let _ = brute.search(&qs[0], 10);
    let _ = hnsw.search(&qs[0], 10, ef_search);

    let t = Instant::now();
    let exact: Vec<Vec<Hit>> = qs.iter().map(|q| brute.search(q, 10)).collect();
    let brute_query_us = t.elapsed().as_secs_f64() * 1e6 / queries as f64;

    let t = Instant::now();
    let approx: Vec<Vec<Hit>> = qs.iter().map(|q| hnsw.search(q, 10, ef_search)).collect();
    let hnsw_query_us = t.elapsed().as_secs_f64() * 1e6 / queries as f64;

    let mut found = 0usize;
    let mut total = 0usize;
    for (e, a) in exact.iter().zip(&approx) {
        let exact_ids: HashSet<usize> = e.iter().map(|h| h.id).collect();
        found += a.iter().filter(|h| exact_ids.contains(&h.id)).count();
        total += e.len();
    }

    BenchResult {
        n,
        dim,
        queries,
        ef_search,
        hnsw_build_ms,
        brute_query_us,
        hnsw_query_us,
        recall_at_10: found as f64 / total as f64,
    }
}
