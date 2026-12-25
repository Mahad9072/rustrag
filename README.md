# RustRAG 🦀

**Chat with your documents — fast, private, local, free. Engine written in Rust, from scratch, zero dependencies.**

Think of a big book. You ask: *"What does it say about prices?"*
RustRAG cuts the book into small pieces (chunks), turns each piece into numbers
that capture its meaning (an embedding), and stores them in a fast search index.
Your question becomes numbers too, the index finds the matching pieces in a
fraction of a millisecond, and an answer is composed from those pieces with
citations — every word traceable to your document. Nothing leaves your
machine. No cloud, no API keys, no per-query billing.

This is the retrieval engine behind RAG (Retrieval-Augmented Generation) —
built as a portfolio project by [Mahad Imran](https://mahad9072.github.io/),
final-year BS Artificial Intelligence, SZABIST Hyderabad.

## What's new in v2 (0.2.0)

- **Semantic-ish embeddings** — stemming (`searching → search`), stopword
  removal, a curated synonym dictionary (`fast search` matches
  `quick retrieval`), and character trigrams for spelling tolerance.
  Still pure Rust, still no model download.
- **Answers with citations + confidence** — an extractive composer stitches
  the most relevant sentences from the top chunks, each marked `[1]`, `[2]`,
  with a confidence score. When nothing matches well enough it honestly
  says **"Not found"** instead of dressing up weak matches.
- **Robust ingestion** — `.txt` and `.md` (Markdown stripped), long documents,
  and clear errors for empty / binary / PDF / oversized input.
- **Persistence** — server documents survive restarts (atomic save to
  `rustrag-server.data`); index files are validated on load.
- **Multi-file CLI indexing** and a dashboard that shows the composed
  answer, confidence, and real server error messages.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Chunking, TF-IDF hash embeddings, brute-force cosine search, CLI | ✅ Done |
| 2 | HNSW index from scratch + benchmark vs brute force | ✅ Done |
| 3 | HTTP API + dashboard wired to engine (std-only server) | ✅ Done |
| 4 | v2: semantic embedder, cited answers, persistence, robust ingestion | ✅ Done |
| 5 | Neural embeddings (Candle + MiniLM), Ollama generation, PDF ingestion | 🔜 Roadmap |

**Zero external dependencies** — pure `std` Rust, server included. Everything
(HNSW graph, TF-IDF, stemmer, synonym expansion, HTTP server, JSON handling,
index file format) is implemented in this repo.

## Architecture

```mermaid
flowchart LR
    A[".txt / .md documents"] --> B["ingest.rs<br/>validate + clean"]
    B --> C["chunk.rs<br/>120-word windows, 20 overlap"]
    C --> D["embed.rs<br/>stem + synonyms + trigrams<br/>TF-IDF hashing → 384-dim"]
    D --> E["index.rs<br/>brute-force exact"]
    D --> F["hnsw.rs<br/>HNSW graph from scratch"]
    E --> G["answer.rs<br/>extractive answer<br/>citations + confidence"]
    F --> G
    G --> H["CLI search"]
    G --> I["server.rs<br/>dashboard + JSON API"]
    B --> J["store.rs<br/>atomic persistence"]
    J --> I
```

```text
document.txt/.md
    │  ingest.rs   validate format/size/content, strip Markdown
    ▼
  clean text ────► chunk.rs    overlapping word windows (120 words, 20 overlap)
    │                          answer.rs  cited extractive answer + confidence
    ▼                                    ▲
  chunks ────────► embed.rs    stopwords + stemming + synonyms + char
    │                          trigrams, TF-IDF hashing → 384-dim vectors
    ▼                          (behind the `Embedder` trait — MiniLM later)
  vectors ───────► index.rs    brute-force cosine (exact ground truth)
    │              hnsw.rs     HNSW layered graph (approximate, 15–44× faster)
    ▼
  store.rs         atomic, human-inspectable persistence (index + documents)
    │
    ├──► main.rs   CLI: index / search / bench / serve
    └──► server.rs std-only HTTP: dashboard + /api/stats /api/index /api/search
```

### Key design decisions

- **`Embedder` trait** — v2 uses TF-IDF hash embeddings upgraded with lexical
  semantics (stemming, synonyms, trigrams). No model download, works offline,
  deterministic. A neural embedder implements the same trait later; chunking,
  indexing, HNSW, answers and CLI don't change.
- **HNSW from scratch** (Malkov & Yashunin, 2016) — layered graph, `M = 16`,
  `ef_construction = 100`, neighbour-selection heuristic (Algorithm 4),
  tunable `ef_search` at query time.
- **Brute force kept as ground truth** — recall@10 is always measured against
  exact results, never guessed. The server uses exact search below 1,000
  chunks (faster and perfect at that size) and HNSW at scale.
- **Extractive answers** — every word comes from the user's documents, so the
  answer cannot hallucinate. A lexical-evidence gate (an exact or synonym
  query term must appear in the top chunk) stops hash-noise "matches" from
  being presented as answers.
- **Deterministic** — own xorshift RNG + FNV-1a hashing, so tests, benchmarks
  and index files are reproducible across runs and machines.

## How to run

Requires Rust (`cargo`). No other dependencies, no downloads.

```bash
# Dashboard + API (preloads docs/books, persists documents across restarts)
cargo run --release -- serve            # http://127.0.0.1:8080/
cargo run --release -- serve --port 9000 --no-preload --no-persist

# Index one or more documents (.txt / .md)
cargo run --release -- index docs/books/how-search-engines-work.txt \
  docs/books/the-lighthouse-keepers-log.txt \
  docs/books/a-short-guide-to-hyderabad-sindh.txt

# Ask — answer with citations + confidence, then ranked sources
cargo run --release -- search "fast search" --top 3
cargo run --release -- search "quick retrieval of documents" --top 3 --hnsw

# Benchmark: synthetic clustered vectors, dim 384
cargo run --release -- bench --n 10000 --dim 384 --queries 100 --ef 64

# Tests (21)
cargo test --release
```

CLI reference:

```text
rustrag index <file.txt|file.md> [more files...] [--chunk-words 120] [--overlap 20] [--dim 384] [--out rustrag.index]
rustrag search "your question" [--top 5] [--index rustrag.index] [--hnsw] [--ef 64]
rustrag bench [--n 10000] [--dim 384] [--queries 100] [--ef 64]
rustrag serve [--port 8080] [--no-preload] [--data rustrag-server.data] [--no-persist]
```

## Demo queries (try these)

With the sample books indexed (or the server running):

| Query | What it proves |
|---|---|
| `fast search` | Synonym bridge — matches "quick retrieval" / "speed" passages |
| `quick retrieval of documents` | Stemming + synonyms + ranking |
| `how much does it cost` | `cost`/`price`/`fee` synonym group, stopwords ignored |
| `storm waves fishing boat` | Multi-term topical retrieval (lighthouse book) |
| `biryani food price` | Cross-book ranking, Hyderabad guide wins |
| `quantum chromodynamics lattice` | Honest **"Not found"** — no dressed-up weak match |

Real output:

```text
$ rustrag search "fast search" --top 3
Query: "fast search"  (16 chunks, brute force)

Answer (confidence 66%, high):
The index is the real product of a search engine; the crawler merely feeds
it. [1] Early engines counted how often query words appeared, and spammers
quickly learned to repeat words hundreds of times. [1] Semantic search goes
further by embedding queries and documents into vectors… [2]

Sources:
1. [chunk 2 @ word 200] score 0.2991 …
```

## API

```bash
curl localhost:8080/api/stats
curl -X POST 'localhost:8080/api/index?name=my-book.txt' \
  -H 'Content-Type: text/plain' --data-binary @docs/books/how-search-engines-work.txt
curl -X POST localhost:8080/api/search -H 'Content-Type: application/json' \
  -d '{"query":"fast search","top":3}'
# -> {query, answer, found, confidence, confidence_label, engine,
#     latency_us, results:[{rank, score, document, chunk_id, text}]}
```

Invalid uploads return `400 {"error": "..."}` with a message that says how
to fix it (e.g. PDF → export as `.txt`/`.md`).

## Benchmarks (measured, release build, this machine)

Synthetic clustered vectors (100 clusters — related items group together, like
real embeddings), 100 queries, `ef_search = 64`, recall measured against exact
brute-force top-10. Re-measured for v2:

| Vectors | Dim | HNSW build | Brute force | HNSW | Speedup | Recall@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 384 | 3.06 s | 2,829 µs/query | 188 µs/query | **15.0×** | **0.999** |
| 50,000 | 384 | 17.2 s | 14,988 µs/query | 338 µs/query | **44.3×** | **0.915** |

Honest notes: single-threaded; build time is the current weak spot (parallel
insertion is a roadmap optimisation). Query latency is what users feel, and
there HNSW is already sub-millisecond. Numbers vary by machine — run
`rustrag bench` to reproduce on yours.

## Tests

21 tests, all passing (`cargo test --release`):

- chunking counts, overlap correctness, short/empty input
- cosine similarity basics; brute-force ordering
- **HNSW recall@10 > 0.9** on synthetic clustered data; empty/small edge cases
- stemming collapses word forms; stopwords removed; synonym dictionary
- **semantic query** — `fast search` ranks the `quick retrieval` chunk first
- spelling variation (`retrival`) still overlaps the correct term
- ingestion: `.txt`/`.md` accepted (Markdown stripped), PDF/empty/binary/
  oversized rejected with clear errors, 40k-word document chunks fine
- answer composer: citations present, confidence sane, **not-found** for
  unrelated queries, hash-noise gate
- persistence: documents + index round-trip, corrupt files error cleanly
- JSON helpers round-trip (including Urdu text)

## Honest limitations

- **Lexical semantics, not neural understanding.** Stemming + synonyms +
  trigrams bridge common vocabulary mismatch, but paraphrases outside the
  dictionary (and non-English text) still miss. Neural embeddings
  (Candle + all-MiniLM-L6-v2) are the planned fix, behind the same trait.
- **Extractive answers.** Sentences are quoted from your documents with
  citations — trustworthy, but not a fluent generated summary. Ollama
  generation is on the roadmap.
- **No PDF/Office parsing yet** — export to `.txt`/`.md` first (the error
  message tells you this). Scanned/image PDFs would need OCR regardless.
- **Single-threaded HNSW build** (~17 s at 50k vectors) and in-memory
  vectors; very large collections (millions of chunks) need parallel
  insertion and memory-mapping.
- **English-tuned** stopwords/stemmer/synonyms. Other languages tokenize and
  search by exact terms/trigrams, without the semantic layer.
- Confidence is a retrieval heuristic (top score + separation), not a
  calibrated probability.

## Roadmap

- **Neural embeddings** — Candle + all-MiniLM-L6-v2 behind the `Embedder`
  trait; hybrid lexical + neural ranking.
- **Ollama answers** — local LLM generation grounded in the same cited chunks.
- **PDF ingestion** — text extraction for born-digital PDFs.
- **Scale** — parallel HNSW build, incremental indexing (no full refit),
  Docker image, demo GIF.

## License

MIT — see `LICENSE`. Built entirely with free/open-source tools.
Sample books in `docs/books/` are original short texts written for testing.
