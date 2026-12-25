//! Document chunking: split text into overlapping word windows.
//!
//! Overlap matters for RAG: an answer that straddles a chunk boundary
//! still appears whole inside at least one chunk.

/// One chunk of a document.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub id: usize,
    pub text: String,
    /// Word offset of this chunk's first word in the source document.
    pub start_word: usize,
}

/// Split `text` into chunks of `chunk_words` words, each overlapping the
/// previous by `overlap_words` words.
///
/// Panics if `chunk_words == 0` or `overlap_words >= chunk_words`
/// (that would never advance).
pub fn chunk_text(text: &str, chunk_words: usize, overlap_words: usize) -> Vec<Chunk> {
    assert!(chunk_words > 0, "chunk_words must be > 0");
    assert!(
        overlap_words < chunk_words,
        "overlap_words must be < chunk_words"
    );
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    let step = chunk_words - overlap_words;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + chunk_words).min(words.len());
        chunks.push(Chunk {
            id: chunks.len(),
            text: words[start..end].join(" "),
            start_word: start,
        });
        if end == words.len() {
            break;
        }
        start += step;
    }
    chunks
}
