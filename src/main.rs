//! RustRAG CLI.
//!
//! ```text
//! rustrag index <file.txt|file.md> [more files...] [--chunk-words N] [--overlap N] [--dim N] [--out FILE]
//! rustrag search "your question" [--top K] [--index FILE] [--hnsw] [--ef N]
//! rustrag bench [--n N] [--dim N] [--queries N] [--ef N]
//! rustrag serve [--port 8080] [--no-preload] [--data FILE] [--no-persist]
//! ```

use rustrag::answer::{self, Source};
use rustrag::bench;
use rustrag::chunk::chunk_text;
use rustrag::embed::{Embedder, TfIdfHashEmbedder};
use rustrag::hnsw::HnswIndex;
use rustrag::index::BruteForceIndex;
use rustrag::ingest;
use rustrag::store::{self, StoredIndex};
use std::path::PathBuf;
use std::process::ExitCode;

const DEFAULT_INDEX: &str = "rustrag.index";
const DEFAULT_DIM: usize = 384;

fn usage() {
    eprintln!(
        "RustRAG — fast, private, local document search\n\n\
         USAGE:\n  \
         rustrag index <file.txt|file.md> [more...] [--chunk-words 120] [--overlap 20] [--dim 384] [--out rustrag.index]\n  \
         rustrag search \"your question\" [--top 5] [--index rustrag.index] [--hnsw] [--ef 64]\n  \
         rustrag bench [--n 10000] [--dim 384] [--queries 100] [--ef 64]\n  \
         rustrag serve [--port 8080] [--no-preload] [--data rustrag-server.data] [--no-persist]   dashboard + JSON API"
    );
}

/// Value of `--flag value`, if present.
fn flag(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
}

/// First positional argument (skipping `--flag value` pairs).
fn positional(args: &[String]) -> Option<&String> {
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            // --hnsw is boolean; every other flag takes a value.
            i += if matches!(args[i].as_str(), "--hnsw" | "--no-preload" | "--no-persist") { 1 } else { 2 };
        } else {
            return Some(&args[i]);
        }
    }
    None
}

fn flag_usize(args: &[String], name: &str, default: usize) -> usize {
    flag(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn cmd_index(args: &[String]) -> Result<(), String> {
    // All positional args are files (flags consume their values).
    let mut files: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
        } else {
            files.push(args[i].clone());
            i += 1;
        }
    }
    if files.is_empty() {
        return Err("index: missing <file.txt|file.md> (one or more)".to_string());
    }
    let chunk_words = flag_usize(args, "--chunk-words", 120);
    let overlap = flag_usize(args, "--overlap", 20);
    if chunk_words == 0 || overlap >= chunk_words {
        return Err(format!(
            "invalid chunking: --overlap ({overlap}) must be smaller than --chunk-words ({chunk_words})"
        ));
    }
    let dim = flag_usize(args, "--dim", DEFAULT_DIM);
    if !(32..=8192).contains(&dim) {
        return Err(format!("invalid --dim {dim}: use 32..=8192 (384 is a good default)"));
    }
    let out = PathBuf::from(flag(args, "--out").unwrap_or_else(|| DEFAULT_INDEX.to_string()));

    let mut all_chunks = Vec::new();
    let mut total_words = 0usize;
    for file in &files {
        let raw = std::fs::read_to_string(file)
            .map_err(|e| format!("cannot read {file}: {e}"))?;
        let doc = ingest::prepare(file, &raw)?;
        total_words += doc.words;
        let mut chunks = chunk_text(&doc.text, chunk_words, overlap);
        for c in &mut chunks {
            c.id += all_chunks.len();
        }
        println!("  {}: {} words -> {} chunks", doc.name, doc.words, chunks.len());
        all_chunks.extend(chunks);
    }

    let embedder = TfIdfHashEmbedder::fit(dim, all_chunks.iter().map(|c| c.text.as_str()));
    let vectors: Vec<Vec<f32>> = all_chunks.iter().map(|c| embedder.embed(&c.text)).collect();
    let n_chunks = all_chunks.len();
    let n_files = files.len();
    let stored = StoredIndex {
        dim,
        idf: embedder.idf.clone(),
        chunks: all_chunks,
        vectors,
    };
    store::save(&out, &stored).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    println!(
        "Indexed {n_files} file(s): {total_words} words -> {n_chunks} chunks ({chunk_words} words, {overlap} overlap), dim {dim}"
    );
    println!("Index written to {}", out.display());
    Ok(())
}

fn cmd_search(args: &[String]) -> Result<(), String> {
    let query = positional(args)
        .ok_or("search: missing \"query\"")?
        .clone();
    let top = flag_usize(args, "--top", 5);
    let ef = flag_usize(args, "--ef", 64);
    let use_hnsw = args.iter().any(|a| a == "--hnsw");
    let index_path =
        PathBuf::from(flag(args, "--index").unwrap_or_else(|| DEFAULT_INDEX.to_string()));

    let stored = store::load(&index_path).map_err(|e| {
        format!(
            "cannot load {} ({e}). Run `rustrag index <file.txt>` first.",
            index_path.display()
        )
    })?;
    let embedder = TfIdfHashEmbedder::from_idf(stored.idf.clone());
    let q = embedder.embed(&query);

    let hits = if use_hnsw {
        let mut hnsw = HnswIndex::with_defaults(42);
        for v in &stored.vectors {
            hnsw.add(v.clone());
        }
        hnsw.search(&q, top, ef)
    } else {
        BruteForceIndex::from_vectors(stored.vectors.clone()).search(&q, top)
    };

    println!(
        "Query: {query:?}  ({} chunks, {})",
        stored.chunks.len(),
        if use_hnsw { "HNSW" } else { "brute force" }
    );
    let sources: Vec<Source> = hits
        .iter()
        .map(|h| Source {
            document: "index",
            text: &stored.chunks[h.id].text,
            score: h.score,
        })
        .collect();
    let ans = answer::compose(&query, &sources);
    println!(
        "\nAnswer (confidence {:.0}%, {}):\n{}",
        ans.confidence * 100.0,
        ans.confidence_label,
        ans.text
    );
    if ans.found {
        println!("\nSources:");
    }
    for (rank, hit) in hits.iter().enumerate() {
        let chunk = &stored.chunks[hit.id];
        let preview: String = chunk.text.chars().take(300).collect();
        println!(
            "\n{}. [chunk {} @ word {}] score {:.4}\n   {}",
            rank + 1,
            chunk.id,
            chunk.start_word,
            hit.score,
            preview
        );
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let n = flag_usize(args, "--n", 10_000);
    let dim = flag_usize(args, "--dim", DEFAULT_DIM);
    let queries = flag_usize(args, "--queries", 100);
    let ef = flag_usize(args, "--ef", 64);

    println!("Benchmark: {n} synthetic clustered vectors, dim {dim}, {queries} queries, ef_search {ef}");
    let r = bench::run(n, dim, queries, ef);
    println!("HNSW build time:      {:>10.1} ms", r.hnsw_build_ms);
    println!("Brute-force query:    {:>10.1} us/query", r.brute_query_us);
    println!("HNSW query:           {:>10.1} us/query", r.hnsw_query_us);
    println!("Speedup:              {:>10.1}x", r.speedup());
    println!("Recall@10 vs exact:   {:>10.3}", r.recall_at_10);
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let port = flag_usize(args, "--port", 8080) as u16;
    let preload = !args.iter().any(|a| a == "--no-preload");
    let persist = !args.iter().any(|a| a == "--no-persist");
    let data = PathBuf::from(
        flag(args, "--data").unwrap_or_else(|| "rustrag-server.data".to_string()),
    );
    rustrag::server::serve(port, preload, persist.then_some(data))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        usage();
        return ExitCode::FAILURE;
    };
    let rest = &args[1..];
    let result = match cmd.as_str() {
        "index" => cmd_index(rest),
        "search" => cmd_search(rest),
        "bench" => cmd_bench(rest),
        "serve" => cmd_serve(rest),
        "-h" | "--help" | "help" => {
            usage();
            return ExitCode::SUCCESS;
        }
        other => Err(format!("unknown command {other:?}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            usage();
            ExitCode::FAILURE
        }
    }
}
