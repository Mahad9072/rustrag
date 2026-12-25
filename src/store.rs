//! Index file persistence: a simple, human-inspectable text format.
//!
//! ```text
//! RUSTRAG1
//! dim 384
//! chunks 42
//! idf <384 space-separated floats>
//! chunk <id> <start_word> <escaped text, \n and \\ escaped>
//! vec <384 space-separated floats>
//! ... (chunk/vec pairs repeat)
//! ```

use crate::chunk::Chunk;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

pub struct StoredIndex {
    pub dim: usize,
    pub idf: Vec<f32>,
    pub chunks: Vec<Chunk>,
    pub vectors: Vec<Vec<f32>>,
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n")
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn floats(v: &[f32]) -> String {
    let mut s = String::new();
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{x:.6}");
    }
    s
}

fn parse_floats(s: &str) -> io::Result<Vec<f32>> {
    s.split_whitespace()
        .map(|t| {
            t.parse::<f32>()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
        })
        .collect()
}

pub fn save(path: &Path, index: &StoredIndex) -> io::Result<()> {
    let mut out = String::new();
    out.push_str("RUSTRAG1\n");
    let _ = writeln!(out, "dim {}", index.dim);
    let _ = writeln!(out, "chunks {}", index.chunks.len());
    let _ = writeln!(out, "idf {}", floats(&index.idf));
    for (chunk, vec) in index.chunks.iter().zip(&index.vectors) {
        let _ = writeln!(
            out,
            "chunk {} {} {}",
            chunk.id,
            chunk.start_word,
            escape(&chunk.text)
        );
        let _ = writeln!(out, "vec {}", floats(vec));
    }
    write_atomic(path, &out)
}

pub fn load(path: &Path) -> io::Result<StoredIndex> {
    let raw = fs::read_to_string(path)?;
    let mut lines = raw.lines();
    let bad = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());

    if lines.next() != Some("RUSTRAG1") {
        return Err(bad("not a RustRAG index file (missing RUSTRAG1 header)"));
    }
    let dim: usize = lines
        .next()
        .and_then(|l| l.strip_prefix("dim "))
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| bad("missing dim line"))?;
    let count: usize = lines
        .next()
        .and_then(|l| l.strip_prefix("chunks "))
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| bad("missing chunks line"))?;
    let idf = parse_floats(
        lines
            .next()
            .and_then(|l| l.strip_prefix("idf "))
            .ok_or_else(|| bad("missing idf line"))?,
    )?;

    if dim == 0 || dim > 8192 {
        return Err(bad("implausible dim — file may be corrupt"));
    }
    if idf.len() != dim {
        return Err(bad("idf length does not match dim — file may be corrupt"));
    }
    if count > 10_000_000 {
        return Err(bad("implausible chunk count — file may be corrupt"));
    }
    let mut chunks = Vec::with_capacity(count);
    let mut vectors = Vec::with_capacity(count);
    for _ in 0..count {
        let line = lines.next().ok_or_else(|| bad("unexpected end of index"))?;
        let rest = line
            .strip_prefix("chunk ")
            .ok_or_else(|| bad("expected chunk line"))?;
        let mut parts = rest.splitn(3, ' ');
        let id: usize = parts
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| bad("bad chunk id"))?;
        let start_word: usize = parts
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| bad("bad chunk start_word"))?;
        let text = unescape(parts.next().unwrap_or(""));
        chunks.push(Chunk {
            id,
            text,
            start_word,
        });

        let vline = lines.next().ok_or_else(|| bad("unexpected end of index"))?;
        let vrest = vline
            .strip_prefix("vec ")
            .ok_or_else(|| bad("expected vec line"))?;
        let vec = parse_floats(vrest)?;
        if vec.len() != dim {
            return Err(bad("vector length does not match dim — file may be corrupt"));
        }
        vectors.push(vec);
    }
    Ok(StoredIndex {
        dim,
        idf,
        chunks,
        vectors,
    })
}

/// Atomically write `contents` to `path` (temp file + rename), so a
/// crash mid-save never leaves a half-written index behind.
fn write_atomic(path: &Path, contents: &str) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, contents)?;
    fs::rename(&tmp, path)
}

// ---------- server document persistence ----------
//
// The server keeps the source documents (not just vectors) so a
// restart restores the exact same collection, and re-indexing after
// an embedder upgrade stays possible.
//
// ```text
// RUSTRAGDOCS1
// docs 2
// doc <escaped name>
// text <escaped full text>
// ... (doc/text pairs repeat)
// ```

pub fn save_docs(path: &Path, docs: &[(String, String)]) -> io::Result<()> {
    let mut out = String::new();
    out.push_str("RUSTRAGDOCS1\n");
    let _ = writeln!(out, "docs {}", docs.len());
    for (name, text) in docs {
        let _ = writeln!(out, "doc {}", escape(name));
        let _ = writeln!(out, "text {}", escape(text));
    }
    write_atomic(path, &out)
}

pub fn load_docs(path: &Path) -> io::Result<Vec<(String, String)>> {
    let raw = fs::read_to_string(path)?;
    let mut lines = raw.lines();
    let bad = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
    if lines.next() != Some("RUSTRAGDOCS1") {
        return Err(bad("not a RustRAG docs file (missing RUSTRAGDOCS1 header)"));
    }
    let count: usize = lines
        .next()
        .and_then(|l| l.strip_prefix("docs "))
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| bad("missing docs count"))?;
    if count > 100_000 {
        return Err(bad("implausible docs count — file may be corrupt"));
    }
    let mut docs = Vec::with_capacity(count);
    for _ in 0..count {
        let name = lines
            .next()
            .and_then(|l| l.strip_prefix("doc "))
            .map(unescape)
            .ok_or_else(|| bad("expected doc line"))?;
        let text = lines
            .next()
            .and_then(|l| l.strip_prefix("text "))
            .map(unescape)
            .ok_or_else(|| bad("expected text line"))?;
        docs.push((name, text));
    }
    Ok(docs)
}
