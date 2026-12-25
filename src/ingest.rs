//! Document ingestion: validate and clean user-supplied text before
//! indexing, with clear, actionable errors instead of silent garbage.
//!
//! Supported: `.txt`, `.md` / `.markdown` (Markdown syntax stripped),
//! extensionless text. PDFs and Office files are rejected with a
//! message telling the user how to export text — a real PDF parser is
//! on the roadmap, and pretending binary bytes are text would poison
//! the index.

/// Hard cap so one huge file cannot exhaust memory. ~20 MB of text is
/// roughly 3 million words — far beyond a book.
pub const MAX_DOC_BYTES: usize = 20 * 1024 * 1024;
/// Below this many words there is nothing meaningful to search.
pub const MIN_DOC_WORDS: usize = 3;

#[derive(Debug, Clone, PartialEq)]
pub struct CleanDoc {
    pub name: String,
    pub text: String,
    pub words: usize,
}

/// Validate + clean one document. `name` is the file name (used for
/// format detection and citations); `raw` is its full text content.
pub fn prepare(name: &str, raw: &str) -> Result<CleanDoc, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("document has no name".to_string());
    }
    let lower = name.to_lowercase();
    let ext = lower.rsplit('.').next().unwrap_or("");
    let has_ext = lower.contains('.');
    match (has_ext, ext) {
        (true, "pdf") => {
            return Err(format!(
                "{name}: PDF is not supported yet. Export or copy it as .txt/.md and add that file instead."
            ))
        }
        (true, "doc" | "docx" | "ppt" | "pptx" | "xls" | "xlsx" | "odt") => {
            return Err(format!(
                "{name}: Office documents are not supported yet. Save/export as .txt or .md first."
            ))
        }
        (true, "png" | "jpg" | "jpeg" | "gif" | "webp" | "zip" | "exe" | "bin") => {
            return Err(format!(
                "{name}: that looks like a binary file, not text. Add a .txt or .md document."
            ))
        }
        _ => {}
    }

    if raw.len() > MAX_DOC_BYTES {
        return Err(format!(
            "{name}: {} MB is over the {} MB limit. Split the document into parts and add them separately.",
            raw.len() / (1024 * 1024),
            MAX_DOC_BYTES / (1024 * 1024)
        ));
    }
    if raw.trim().is_empty() {
        return Err(format!("{name}: file is empty — nothing to index."));
    }
    // Binary garbage that slipped through (e.g. renamed .pdf): NUL bytes,
    // many control chars, or mostly non-text symbols.
    let total = raw.chars().count().max(1) as f32;
    let control = raw
        .chars()
        .filter(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        .count() as f32;
    let replacement = raw.chars().filter(|c| *c == '\u{FFFD}').count() as f32;
    if control / total > 0.02 || replacement / total > 0.02 {
        return Err(format!(
            "{name}: content looks like binary data, not readable text. Export it as .txt/.md first."
        ));
    }

    let is_markdown = matches!(ext, "md" | "markdown" | "mdx");
    let text = if is_markdown {
        strip_markdown(raw)
    } else {
        normalize_text(raw)
    };
    let words = text.split_whitespace().count();
    if words < MIN_DOC_WORDS {
        return Err(format!(
            "{name}: only {words} word(s) of readable text — too little to index. Add a fuller document."
        ));
    }
    Ok(CleanDoc {
        name: name.to_string(),
        text,
        words,
    })
}

/// Collapse excessive blank lines / trailing spaces, keep paragraphs.
pub fn normalize_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut blank_run = 0;
    for line in raw.lines() {
        let line = line.trim_end();
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run <= 1 {
                out.push('\n');
            }
        } else {
            blank_run = 0;
            out.push_str(line);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

/// Strip Markdown syntax, keeping the words: headings, emphasis,
/// links (keep link text), images (keep alt text), code fences,
/// blockquotes, list markers, tables, and simple HTML tags.
pub fn strip_markdown(raw: &str) -> String {
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut lines = raw.lines().peekable();
    // YAML front matter
    if raw.starts_with("---\n") || raw.starts_with("---\r\n") {
        lines.next();
        for l in lines.by_ref() {
            if l.trim() == "---" {
                break;
            }
        }
    }
    for line in lines {
        let t = line.trim();
        if t.starts_with("```") || t.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            out_lines.push(line.to_string());
            continue;
        }
        // Table separator rows |---|---|
        if t.starts_with('|') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' ')) {
            continue;
        }
        let mut s = t.to_string();
        // Heading / blockquote / list markers
        s = s.trim_start_matches('#').trim_start().to_string();
        s = s.trim_start_matches('>').trim_start().to_string();
        for marker in ["- ", "* ", "+ "] {
            if let Some(rest) = s.strip_prefix(marker) {
                s = rest.to_string();
                break;
            }
        }
        // Ordered list "1. text"
        if let Some((num, rest)) = s.split_once(". ") {
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                s = rest.to_string();
            }
        }
        // Table pipes -> spaces
        if s.contains('|') {
            s = s.replace('|', " ");
        }
        out_lines.push(strip_inline(&s));
    }
    normalize_text(&out_lines.join("\n"))
}

fn strip_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            // Image ![alt](url) -> alt ; link [text](url) -> text
            '!' if chars.get(i + 1) == Some(&'[') => {
                i += 1;
                continue;
            }
            '[' => {
                if let Some(close) = (i + 1..chars.len()).find(|&j| chars[j] == ']') {
                    if chars.get(close + 1) == Some(&'(') {
                        if let Some(end) = (close + 2..chars.len()).find(|&j| chars[j] == ')') {
                            out.extend(&chars[i + 1..close]);
                            i = end + 1;
                            continue;
                        }
                    }
                }
                out.push(chars[i]);
                i += 1;
            }
            // HTML tag <...> -> space
            '<' => {
                if let Some(end) = (i + 1..chars.len()).find(|&j| chars[j] == '>') {
                    out.push(' ');
                    i = end + 1;
                } else {
                    out.push(chars[i]);
                    i += 1;
                }
            }
            // Emphasis / code / strikethrough markers
            '*' | '_' | '`' | '~' => {
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}
