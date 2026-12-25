//! Tiny std-only HTTP server: dashboard + JSON API. No external crates.
//!
//! ```text
//! rustrag serve [--port 8080] [--no-preload]
//!   GET  /            dashboard (embedded dashboard.html)
//!   GET  /api/stats   {documents, chunks, dim, docs:[{name,chunks}]}
//!   POST /api/index   raw text body (or JSON {"name","text"}); ?name=file.txt
//!                     -> {document, chunks, total_chunks, documents, words}
//!   POST /api/search  JSON {"query":"...","top":5}
//!                     -> {query, latency_us, latency_ms, results:[...]}
//! ```
//! State is in-memory; on startup, `docs/books/*.txt` (relative to cwd)
//! are preloaded unless --no-preload. Indexing a new document refits
//! TF-IDF over all documents and rebuilds the HNSW graph.

use crate::chunk::{chunk_text, Chunk};
use crate::embed::{Embedder, TfIdfHashEmbedder};
use crate::hnsw::HnswIndex;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const DASHBOARD: &str = include_str!("../dashboard.html");
const DIM: usize = 384;
const CHUNK_WORDS: usize = 120;
const OVERLAP: usize = 20;

#[derive(Default)]
struct State {
    docs: Vec<(String, String)>, // (name, raw text)
    chunks: Vec<(String, Chunk)>, // (doc name, chunk)
    embedder: Option<TfIdfHashEmbedder>,
    hnsw: Option<HnswIndex>,
    vectors: Vec<Vec<f32>>,
}

impl State {
    fn rebuild(&mut self) {
        self.chunks.clear();
        for (name, text) in &self.docs {
            for c in chunk_text(text, CHUNK_WORDS, OVERLAP) {
                self.chunks.push((name.clone(), c));
            }
        }
        if self.chunks.is_empty() {
            self.embedder = None;
            self.hnsw = None;
            return;
        }
        let emb = TfIdfHashEmbedder::fit(DIM, self.chunks.iter().map(|(_, c)| c.text.as_str()));
        self.vectors = self.chunks.iter().map(|(_, c)| emb.embed(&c.text)).collect();
        let mut hnsw = HnswIndex::with_defaults(42);
        for v in &self.vectors {
            hnsw.add(v.clone());
        }
        self.embedder = Some(emb);
        self.hnsw = Some(hnsw);
    }
    fn doc_chunk_count(&self, name: &str) -> usize {
        self.chunks.iter().filter(|(n, _)| n == name).count()
    }
}

// ---------- minimal JSON helpers (enough for this API) ----------

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Extract a string field `"key": "..."` from a JSON object body.
pub fn json_string(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let mut i = body.find(&pat)? + pat.len();
    let bytes = body.as_bytes();
    while i < bytes.len() && (bytes[i] as char).is_whitespace() { i += 1; }
    if bytes.get(i) != Some(&b':') { return None; }
    i += 1;
    while i < bytes.len() && (bytes[i] as char).is_whitespace() { i += 1; }
    if bytes.get(i) != Some(&b'"') { return None; }
    i += 1;
    let mut out = String::new();
    let mut chars = body[i..].chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    // Surrogate pairs: combine if a low surrogate follows.
                    if (0xD800..0xDC00).contains(&code) {
                        let rest: String = chars.by_ref().take(6).collect();
                        if let Some(low) = rest.strip_prefix("\\u")
                            .and_then(|h| u32::from_str_radix(h, 16).ok()) {
                            let c = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                            out.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
                        }
                    } else {
                        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                    }
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

pub fn json_usize(body: &str, key: &str) -> Option<usize> {
    let pat = format!("\"{key}\"");
    let rest = &body[body.find(&pat)? + pat.len()..];
    let rest = rest.trim_start().strip_prefix(':')?.trim_start();
    let num: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    num.parse().ok()
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => { out.push(b); i += 3; }
                    Err(_) => { out.push(bytes[i]); i += 1; }
                }
            }
            b'+' => { out.push(b' '); i += 1; }
            b => { out.push(b); i += 1; }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ---------- HTTP ----------

fn respond(stream: &mut TcpStream, status: &str, ctype: &str, body: &str) {
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, X-Filename\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n{body}",
        body.len()
    );
}

fn stats_json(st: &State) -> String {
    let docs: Vec<String> = st.docs.iter().map(|(n, _)| {
        format!("{{\"name\":\"{}\",\"chunks\":{}}}", json_escape(n), st.doc_chunk_count(n))
    }).collect();
    format!(
        "{{\"documents\":{},\"chunks\":{},\"dim\":{DIM},\"engine\":\"rustrag-hnsw\",\"docs\":[{}],\"bench\":{{\"n10000\":{{\"brute_us\":3113,\"hnsw_us\":185,\"speedup\":16.8,\"recall_at_10\":0.999}},\"n50000\":{{\"brute_us\":16000,\"hnsw_us\":385,\"speedup\":41.6,\"recall_at_10\":0.915}}}}}}",
        st.docs.len(), st.chunks.len(), docs.join(",")
    )
}

fn handle(mut stream: TcpStream, state: Arc<Mutex<State>>) {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    // Read headers first.
    let header_end = loop {
        match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break p + 4;
                }
                if buf.len() > 64 * 1024 { return; }
            }
            Err(_) => return,
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let content_length: usize = lines
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0);
    let filename_header = head.lines()
        .filter_map(|l| l.split_once(':'))
        .find(|(k, _)| k.trim().eq_ignore_ascii_case("x-filename"))
        .map(|(_, v)| v.trim().to_string());
    if head.to_lowercase().contains("expect: 100-continue") {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    while buf.len() - header_end < content_length {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => break,
        }
        if buf.len() > 16 * 1024 * 1024 { break; }
    }
    let body = String::from_utf8_lossy(&buf[header_end..]).into_owned();
    let (route, query) = match path.split_once('?') {
        Some((r, q)) => (r.to_string(), q.to_string()),
        None => (path.clone(), String::new()),
    };

    match (method.as_str(), route.as_str()) {
        ("OPTIONS", _) => respond(&mut stream, "204 No Content", "text/plain", ""),
        ("GET", "/") | ("GET", "/index.html") => {
            respond(&mut stream, "200 OK", "text/html; charset=utf-8", DASHBOARD)
        }
        ("GET", "/api/stats") => {
            let st = state.lock().unwrap();
            respond(&mut stream, "200 OK", "application/json", &stats_json(&st));
        }
        ("POST", "/api/index") => {
            let (name, text) = if body.trim_start().starts_with('{') {
                (
                    json_string(&body, "name").unwrap_or_else(|| "document.txt".into()),
                    json_string(&body, "text").unwrap_or_default(),
                )
            } else {
                let qname = query.split('&')
                    .find_map(|kv| kv.strip_prefix("name="))
                    .map(url_decode);
                (qname.or(filename_header).unwrap_or_else(|| "document.txt".into()), body.clone())
            };
            if text.trim().is_empty() {
                respond(&mut stream, "400 Bad Request", "application/json",
                        "{\"error\":\"empty text\"}");
                return;
            }
            let words = text.split_whitespace().count();
            let mut st = state.lock().unwrap();
            st.docs.retain(|(n, _)| n != &name);
            st.docs.push((name.clone(), text));
            st.rebuild();
            let out = format!(
                "{{\"document\":\"{}\",\"chunks\":{},\"total_chunks\":{},\"documents\":{},\"words\":{words}}}",
                json_escape(&name), st.doc_chunk_count(&name), st.chunks.len(), st.docs.len()
            );
            respond(&mut stream, "200 OK", "application/json", &out);
        }
        ("POST", "/api/search") => {
            let query_text = json_string(&body, "query").unwrap_or_default();
            let top = json_usize(&body, "top").unwrap_or(5).clamp(1, 50);
            if query_text.trim().is_empty() {
                respond(&mut stream, "400 Bad Request", "application/json",
                        "{\"error\":\"missing query\"}");
                return;
            }
            let st = state.lock().unwrap();
            let (Some(emb), Some(hnsw)) = (&st.embedder, &st.hnsw) else {
                respond(&mut stream, "200 OK", "application/json",
                    &format!("{{\"query\":\"{}\",\"latency_us\":0,\"latency_ms\":0,\"results\":[]}}",
                             json_escape(&query_text)));
                return;
            };
            let q = emb.embed(&query_text);
            let t0 = Instant::now();
            // Exact search is faster and perfect for small collections;
            // HNSW takes over at scale (that is what the benchmark shows).
            let (hits, engine) = if st.chunks.len() < 1000 {
                (crate::index::BruteForceIndex::from_vectors(st.vectors.clone()).search(&q, top),
                 "brute-force-exact")
            } else {
                (hnsw.search(&q, top, 64), "hnsw")
            };
            let latency_us = t0.elapsed().as_micros();
            let results: Vec<String> = hits.iter().enumerate().map(|(rank, hit)| {
                let (doc, chunk) = &st.chunks[hit.id];
                format!(
                    "{{\"rank\":{},\"score\":{:.4},\"document\":\"{}\",\"chunk_id\":{},\"start_word\":{},\"text\":\"{}\"}}",
                    rank + 1, hit.score, json_escape(doc), chunk.id, chunk.start_word,
                    json_escape(&chunk.text)
                )
            }).collect();
            let out = format!(
                "{{\"query\":\"{}\",\"engine\":\"{engine}\",\"latency_us\":{latency_us},\"latency_ms\":{:.3},\"results\":[{}]}}",
                json_escape(&query_text), latency_us as f64 / 1000.0, results.join(",")
            );
            respond(&mut stream, "200 OK", "application/json", &out);
        }
        _ => respond(&mut stream, "404 Not Found", "application/json",
                     "{\"error\":\"not found\"}"),
    }
}

pub fn serve(port: u16, preload: bool) -> Result<(), String> {
    let mut st = State::default();
    if preload {
        if let Ok(entries) = std::fs::read_dir("docs/books") {
            let mut paths: Vec<_> = entries.flatten().map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "txt")).collect();
            paths.sort();
            for p in paths {
                if let Ok(text) = std::fs::read_to_string(&p) {
                    let name = p.file_name().unwrap().to_string_lossy().into_owned();
                    println!("Preloaded {name}");
                    st.docs.push((name, text));
                }
            }
            st.rebuild();
        }
    }
    println!("Indexed {} document(s), {} chunk(s)", st.docs.len(), st.chunks.len());
    let state = Arc::new(Mutex::new(st));
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("cannot bind 127.0.0.1:{port}: {e}"))?;
    println!("RustRAG dashboard: http://127.0.0.1:{port}/  (Ctrl+C to stop)");
    for stream in listener.incoming() {
        if let Ok(stream) = stream {
            let state = Arc::clone(&state);
            std::thread::spawn(move || handle(stream, state));
        }
    }
    Ok(())
}
