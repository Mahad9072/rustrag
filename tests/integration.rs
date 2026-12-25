use rustrag::bench::synthetic;
use rustrag::chunk::chunk_text;
use rustrag::cosine;
use rustrag::embed::{Embedder, TfIdfHashEmbedder};
use rustrag::hnsw::HnswIndex;
use rustrag::index::BruteForceIndex;
use std::collections::HashSet;

#[test]
fn chunking_counts_and_overlap() {
    let text: Vec<String> = (0..100).map(|i| format!("w{i}")).collect();
    let chunks = chunk_text(&text.join(" "), 30, 10);
    // step = 20 -> starts at 0,20,40,60,70(end=100 stops)
    assert_eq!(chunks.len(), 5);
    assert_eq!(chunks[0].start_word, 0);
    assert_eq!(chunks[1].start_word, 20);
    // Overlap: last 10 words of chunk 0 == first 10 words of chunk 1.
    let c0: Vec<&str> = chunks[0].text.split_whitespace().collect();
    let c1: Vec<&str> = chunks[1].text.split_whitespace().collect();
    assert_eq!(&c0[20..30], &c1[0..10]);
    // Last chunk reaches the end.
    assert!(chunks.last().unwrap().text.ends_with("w99"));
}

#[test]
fn chunking_short_and_empty() {
    assert_eq!(chunk_text("hello world", 120, 20).len(), 1);
    assert!(chunk_text("   ", 120, 20).is_empty());
    assert!(chunk_text("", 120, 20).is_empty());
}

#[test]
fn cosine_basics() {
    assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
    assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
    assert!((cosine(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
    assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
}

#[test]
fn embedder_similar_text_scores_higher() {
    let corpus = [
        "the cat sat on the mat and slept all afternoon",
        "dogs bark loudly at strangers near the gate",
        "rust is a systems programming language with ownership",
    ];
    let emb = TfIdfHashEmbedder::fit(384, corpus.iter().copied());
    let q = emb.embed("cat sleeping on a mat");
    let cat = emb.embed(corpus[0]);
    let rust = emb.embed(corpus[2]);
    assert_eq!(q.len(), 384);
    assert!(
        cosine(&q, &cat) > cosine(&q, &rust),
        "cat chunk should beat rust chunk: {} vs {}",
        cosine(&q, &cat),
        cosine(&q, &rust)
    );
    // Normalized output.
    let norm: f32 = q.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
}

#[test]
fn brute_force_orders_by_similarity() {
    let mut idx = BruteForceIndex::new();
    idx.add(vec![1.0, 0.0]);
    idx.add(vec![0.0, 1.0]);
    idx.add(vec![0.9, 0.1]);
    let hits = idx.search(&[1.0, 0.0], 2);
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id, 0);
    assert_eq!(hits[1].id, 2);
    assert!(hits[0].score >= hits[1].score);
}

#[test]
fn hnsw_recall_above_0_9_on_synthetic() {
    let (data, queries) = synthetic(2_000, 64, 50, 50, 7);
    let brute = BruteForceIndex::from_vectors(data.clone());
    let mut hnsw = HnswIndex::with_defaults(7);
    for v in &data {
        hnsw.add(v.clone());
    }
    let mut found = 0usize;
    let mut total = 0usize;
    for q in &queries {
        let exact: HashSet<usize> = brute.search(q, 10).iter().map(|h| h.id).collect();
        let approx = hnsw.search(q, 10, 64);
        assert_eq!(approx.len(), 10);
        found += approx.iter().filter(|h| exact.contains(&h.id)).count();
        total += exact.len();
    }
    let recall = found as f64 / total as f64;
    assert!(recall > 0.9, "HNSW recall@10 = {recall:.3}, expected > 0.9");
}

#[test]
fn hnsw_empty_and_small() {
    let hnsw = HnswIndex::with_defaults(1);
    assert!(hnsw.search(&[1.0, 0.0], 5, 64).is_empty());
    let mut hnsw = HnswIndex::with_defaults(1);
    hnsw.add(vec![1.0, 0.0]);
    let hits = hnsw.search(&[1.0, 0.0], 5, 64);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 0);
}
