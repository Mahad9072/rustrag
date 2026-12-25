# RustRAG 🦀

**Chat with your documents — fast, private, local, free. Engine written in Rust, from scratch.**

Think of a big book. You ask: *"What does it say about prices?"*
RustRAG cuts the book into small pieces (chunks), turns each piece into numbers
that capture its meaning (an embedding), and stores them in a fast search index.
Your question becomes numbers too, the index finds the matching pieces in a
fraction of a millisecond, and those pieces are the evidence an answer is built
from. Nothing leaves your machine. No cloud, no API keys, no per-query billing.

This is the retrieval engine behind RAG (Retrieval-Augmented Generation) —
built as a portfolio project by [Mahad Imran](https://mahad9072.github.io/),
final-year BS Artificial Intelligence, SZABIST Hyderabad.

## Status: Phase 1 + 2 complete ✅

| Phase | What | Status |
|---|---|---|
| 1 | Chunking, TF-IDF hash embeddings, brute-force cosine search, CLI | ✅ Done |
| 2 | HNSW index from scratch + benchmark vs brute force | ✅ Done |
| 3 | HTTP API + dashboard wired to engine (std-only server; Ollama answers next) | ✅ API/dashboard, 🔜 Ollama |
| 4 | Web dashboard (Claude-designed, real numbers), Docker, demo GIF | ✅ Dashboard, 🔜 Docker/GIF |
| 5 | Candle + all-MiniLM-L6-v2 neural embeddings, publish | 🔜 |

**Zero external dependencies** so far — pure `std` Rust. Everything (HNSW graph,
TF-IDF, hashing, RNG, index file format) is implemented in this repo.

## Architecture

```
document.txt
    │  chunk.rs    split into overlapping word windows (default 120 words, 20 overlap)
    ▼
  chunks ────────► embed.rs    TF-IDF + signed feature hashing → 384-dim unit vectors
    │                          (behind the `Embedder` trait — MiniLM plugs in later)
    ▼
  vectors ───────► index.rs    brute-force cosine search (exact ground truth)
    │              hnsw.rs     HNSW layered graph (approximate, ~17–42× faster)
    ▼
  store.rs         human-inspectable text index file (chunks + vectors + IDF)
    │
    ▼
  main.rs          CLI: index / search / bench
```

### Key design decisions

- **`Embedder` trait** — Phase 1 uses TF-IDF hash embeddings (no model download,
  works offline, distinctive words weighted above common ones, bigrams included).
  Phase 5 implements the same trait with Candle + all-MiniLM-L6-v2 for semantic
  embeddings; chunking, indexing and CLI don't change.
- **HNSW from scratch** (Malkov & Yashunin, 2016) — layered graph, `M = 16`,
  `ef_construction = 100`, neighbour-selection heuristic (Algorithm 4) so links
  spread in different directions, tunable `ef_search` at query time.
- **Brute force kept as ground truth** — recall@10 is always measured against
  exact results, never guessed.
- **Deterministic** — own xorshift RNG + FNV-1a hashing, so tests, benchmarks
  and index files are reproducible across runs and machines.

## How to run

Requires Rust (`cargo`). No other dependencies, no downloads.

```bash
# Index a document
cargo run --release -- index docs/sample.txt --chunk-words 60 --overlap 15

# Search it (exact)
cargo run --release -- search "how does HNSW graph search work" --top 3

# Search it (HNSW approximate index)
cargo run --release -- search "privacy sensitive documents local" --top 3 --hnsw

# Benchmark: 10,000 synthetic clustered vectors, dim 384
cargo run --release -- bench --n 10000 --dim 384 --queries 100 --ef 64

# Tests
cargo test
```

CLI reference:

```
rustrag index <file.txt> [--chunk-words 120] [--overlap 20] [--dim 384] [--out rustrag.index]
rustrag search "your question" [--top 5] [--index rustrag.index] [--hnsw] [--ef 64]
rustrag bench [--n 10000] [--dim 384] [--queries 100] [--ef 64]
```

## Demo (real output, see `docs/demo.log`)

```
$ rustrag index docs/sample.txt --chunk-words 60 --overlap 15
Indexed docs/sample.txt: 557 words -> 13 chunks (60 words, 15 overlap), dim 384
Index written to rustrag.index

$ rustrag search "how does HNSW graph search work" --top 3
Query: "how does HNSW graph search work"  (13 chunks, brute force)

1. [chunk 6 @ word 270] score 0.1172
   simple and always correct, but its cost grows linearly with the collection
   size. For a few thousand chunks brute force is perfectly fine. For millions
   of vectors, an approximate index such as HNSW trades a tiny amount of
   recall for a very large speedup...
```

## Benchmarks (measured, release build, this machine)

Synthetic clustered vectors (100 clusters — related items group together, like
real embeddings), 100 queries, `ef_search = 64`, recall measured against exact
brute-force top-10:

| Vectors | Dim | HNSW build | Brute force | HNSW | Speedup | Recall@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 384 | 3.33 s | 3,113 µs/query | 185 µs/query | **16.8×** | **0.999** |
| 50,000 | 384 | 18.3 s | 16,000 µs/query | 385 µs/query | **41.6×** | **0.915** |

Honest notes: single-threaded; build time is the current weak spot (parallel
insertion is a Phase 3+ optimisation). Query latency is what users feel, and
there HNSW is already sub-millisecond. Numbers vary by machine — run
`rustrag bench` to reproduce on yours.

## Tests

7 integration tests, all passing (`cargo test`):

- chunking counts, overlap correctness, short/empty input
- cosine similarity basics
- embedder: similar text scores higher than unrelated text, unit-norm output
- brute-force ordering
- **HNSW recall@10 > 0.9** on synthetic clustered data
- HNSW empty/small index edge cases

## Roadmap

- **Phase 3** — Axum API (`POST /index`, `POST /search`, WebSocket streaming),
  Ollama local LLM answers with chunk citations.
- **Phase 4** — Web dashboard (upload, ask, highlighted sources; design done
  separately), Docker image, architecture diagram, demo GIF.
- **Phase 5** — Candle + all-MiniLM-L6-v2 neural embeddings behind the existing
  `Embedder` trait, PDF ingestion, parallel HNSW build, publish + portfolio
  case study.

## License

MIT — see `LICENSE`. Built entirely with free/open-source tools.

## Dashboard + API (Phase 3)

```bash
cargo run --release -- serve            # http://127.0.0.1:8080/
cargo run --release -- serve --port 9000 --no-preload
```

On startup the server preloads the sample books in `docs/books/`
(original short texts written for testing — drop your own `.txt`/`.md`
books onto the dashboard to index them live). Endpoints:

```bash
curl localhost:8080/api/stats
curl -X POST 'localhost:8080/api/index?name=my-book.txt' \
  -H 'Content-Type: text/plain' --data-binary @docs/books/how-search-engines-work.txt
curl -X POST localhost:8080/api/search -H 'Content-Type: application/json' \
  -d '{"query":"How does ranking work?","top":3}'
```

Search uses exact brute force below 1,000 chunks (faster and perfect at
that size) and the HNSW graph at scale. Answers are extractive for now —
the top chunks with citations; Ollama generation is the next step.
