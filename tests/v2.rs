//! v2 tests: semantic embedder, ingestion, answer composer, persistence.

use rustrag::answer::{compose, Source};
use rustrag::chunk::chunk_text;
use rustrag::cosine;
use rustrag::embed::{analyze, stem, synonyms_of, Embedder, TfIdfHashEmbedder};
use rustrag::index::BruteForceIndex;
use rustrag::ingest;
use rustrag::store::{self, StoredIndex};

#[test]
fn stemming_collapses_word_forms() {
    assert_eq!(stem("searching"), "search");
    assert_eq!(stem("searched"), "search");
    assert_eq!(stem("searches"), "search");
    assert_eq!(stem("documents"), "document");
    assert_eq!(stem("quickly"), "quick");
    assert_eq!(stem("running"), "run");
    assert_eq!(stem("studies"), "study");
    assert_eq!(stem("prices"), "price");
    // Guards: do not mangle these.
    assert_eq!(stem("class"), "class");
    assert_eq!(stem("status"), "status");
    assert_eq!(stem("document"), "document");
}

#[test]
fn stopwords_removed_from_analysis() {
    let terms = analyze("what is the price of the document");
    assert!(terms.contains(&"price".to_string()));
    assert!(terms.contains(&"document".to_string()));
    assert!(!terms.contains(&"the".to_string()));
    assert!(!terms.contains(&"what".to_string()));
}

#[test]
fn synonyms_bridge_vocabulary() {
    assert!(synonyms_of("fast").contains(&"quick".to_string()));
    assert!(synonyms_of("search").contains(&"retrieval".to_string()));
    assert!(synonyms_of("price").contains(&"cost".to_string()));
}

/// The headline v2 behaviour: a query in different words still finds
/// the right chunk ("fast search" -> "quick retrieval").
#[test]
fn semantic_query_matches_synonym_chunk() {
    let corpus = [
        "Quick retrieval over a large collection needs an inverted index and ranking.",
        "The lighthouse keeper trimmed the lamp before the storm arrived at night.",
        "Hyderabad biryani is layered rice with meat potatoes and whole spices.",
        "Crawlers follow links from page to page downloading copies of the web.",
    ];
    let emb = TfIdfHashEmbedder::fit(384, corpus.iter().copied());
    let idx = BruteForceIndex::from_vectors(corpus.iter().map(|c| emb.embed(c)).collect());

    let hits = idx.search(&emb.embed("fast search"), 2);
    assert_eq!(hits[0].id, 0, "fast search should match quick retrieval chunk");

    let hits = idx.search(&emb.embed("how much does it cost"), 4);
    // No price content in corpus: best score stays low (not-found zone).
    assert!(hits[0].score < 0.20, "unrelated query score {}", hits[0].score);
}

#[test]
fn spelling_variation_still_overlaps() {
    let emb = TfIdfHashEmbedder::unfitted(384);
    let correct = emb.embed("retrieval ranking documents");
    let typo = emb.embed("retrival ranking documents");
    let unrelated = emb.embed("lighthouse storm waves fishing");
    assert!(cosine(&typo, &correct) > cosine(&typo, &unrelated));
    assert!(cosine(&typo, &correct) > 0.3);
}

#[test]
fn ingest_accepts_txt_and_markdown() {
    let doc = ingest::prepare("notes.txt", "Hello world, this is a document.").unwrap();
    assert_eq!(doc.words, 6);

    let md = "---\ntitle: Test\n---\n# Heading\n\nSome **bold** text with a [link](https://example.com) and `code`.\n\n- item one\n- item two\n";
    let doc = ingest::prepare("notes.md", md).unwrap();
    assert!(doc.text.contains("Heading"));
    assert!(doc.text.contains("bold"));
    assert!(doc.text.contains("link"));
    assert!(!doc.text.contains("example.com"), "url stripped: {}", doc.text);
    assert!(!doc.text.contains("title:"), "front matter stripped");
    assert!(!doc.text.contains('#'));
}

#[test]
fn ingest_rejects_bad_input_with_clear_errors() {
    let e = ingest::prepare("book.pdf", "whatever text here").unwrap_err();
    assert!(e.contains("PDF"), "{e}");
    let e = ingest::prepare("empty.txt", "   \n  ").unwrap_err();
    assert!(e.contains("empty"), "{e}");
    let e = ingest::prepare("tiny.txt", "hi").unwrap_err();
    assert!(e.contains("too little"), "{e}");
    let garbage = "\u{0}\u{1}\u{2}".repeat(200);
    let e = ingest::prepare("fake.txt", &garbage).unwrap_err();
    assert!(e.contains("binary"), "{e}");
    let e = ingest::prepare("photo.png", "some text here now").unwrap_err();
    assert!(e.contains("binary"), "{e}");
}

#[test]
fn ingest_long_document_chunks_fine() {
    let text = "search engines rank documents by relevance and speed. ".repeat(5_000);
    let doc = ingest::prepare("long.txt", &text).unwrap();
    assert_eq!(doc.words, 40_000);
    let chunks = chunk_text(&doc.text, 120, 20);
    assert!(chunks.len() > 300);
}

#[test]
fn answer_composer_cites_sources() {
    let sources = vec![
        Source {
            document: "a.txt",
            text: "Quick retrieval needs an inverted index. Ranking orders the matching documents by relevance. Crawlers download pages.",
            score: 0.30,
        },
        Source {
            document: "b.txt",
            text: "The lighthouse lamp burns all night. Storms shake the tower windows.",
            score: 0.08,
        },
    ];
    let ans = compose("fast search ranking", &sources);
    assert!(ans.found);
    assert!(ans.text.contains("[1]"), "cited: {}", ans.text);
    assert!(ans.cited.contains(&1));
    assert!(ans.confidence > 0.4);
    assert_ne!(ans.confidence_label, "none");
    // Extractive: answer words come from the source.
    assert!(ans.text.to_lowercase().contains("retrieval") || ans.text.to_lowercase().contains("ranking"));
}

#[test]
fn answer_composer_says_not_found() {
    let sources = vec![Source {
        document: "a.txt",
        text: "The lighthouse lamp burns all night during storms.",
        score: 0.01,
    }];
    let ans = compose("quantum chromodynamics", &sources);
    assert!(!ans.found);
    assert!(ans.text.contains("Not found"));
    assert_eq!(ans.confidence_label, "none");
    assert!(ans.cited.is_empty());

    let ans = compose("anything", &[]);
    assert!(!ans.found);
}

#[test]
fn docs_persistence_round_trip() {
    let dir = std::env::temp_dir().join("rustrag-v2-test-docs");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("docs.data");
    let docs = vec![
        ("book.txt".to_string(), "Line one.\nLine two with \\ backslash.".to_string()),
        ("notes.md".to_string(), "Some markdown cleaned text here.".to_string()),
    ];
    store::save_docs(&path, &docs).unwrap();
    let loaded = store::load_docs(&path).unwrap();
    assert_eq!(loaded, docs);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn index_persistence_round_trip_and_corruption_detected() {
    let dir = std::env::temp_dir().join("rustrag-v2-test-index");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test.index");
    let chunks = chunk_text("quick retrieval ranking documents search engines", 120, 20);
    let emb = TfIdfHashEmbedder::fit(64, chunks.iter().map(|c| c.text.as_str()));
    let stored = StoredIndex {
        dim: 64,
        idf: emb.idf.clone(),
        vectors: chunks.iter().map(|c| emb.embed(&c.text)).collect(),
        chunks,
    };
    store::save(&path, &stored).unwrap();
    let loaded = store::load(&path).unwrap();
    assert_eq!(loaded.dim, 64);
    assert_eq!(loaded.chunks.len(), 1);
    assert_eq!(loaded.vectors[0].len(), 64);

    // Corrupt file -> clear error, not a panic.
    std::fs::write(&path, "RUSTRAG1\ndim 99999\nchunks 1\nidf 1 2 3\n").unwrap();
    assert!(store::load(&path).is_err());
    std::fs::write(&path, "not an index at all").unwrap();
    assert!(store::load(&path).is_err());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn answer_gate_rejects_hash_noise() {
    // High cosine but no exact/synonym query term in the chunk:
    // must say not found rather than dress up a weak match.
    let sources = vec![Source {
        document: "a.txt",
        text: "The lighthouse lamp burns all night during heavy storms at sea.",
        score: 0.20,
    }];
    let ans = compose("quantum chromodynamics lattice", &sources);
    assert!(!ans.found);
    assert_eq!(ans.confidence_label, "none");
}
