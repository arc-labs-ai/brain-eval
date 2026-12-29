use std::sync::Arc;

use crate::client::Secret;

/// Output-boundary redaction shared by configuration, diagnostics and run artifacts.
#[derive(Clone, Default)]
pub struct Redactor(Arc<Patterns>);

#[derive(Default)]
struct Patterns {
    text: Vec<Secret>,
    json: Vec<String>,
    html: Vec<String>,
}

impl Redactor {
    /// Build a redactor from the credential values resolved for the run.
    pub fn new(mut credentials: Vec<Secret>) -> Self {
        credentials.retain(|secret| !secret.expose_secret().is_empty());
        credentials.sort_by_key(|secret| std::cmp::Reverse(secret.expose_secret().len()));
        let variants = |encoding| {
            let mut patterns: Vec<_> = credentials
                .iter()
                .map(|value| {
                    let secret = value.expose_secret();
                    match encoding {
                        OutputEncoding::Json => {
                            let quoted =
                                serde_json::to_string(secret).expect("string encodes as JSON");
                            quoted[1..quoted.len() - 1].to_owned()
                        }
                        OutputEncoding::Html => secret
                            .replace('&', "&amp;")
                            .replace('<', "&lt;")
                            .replace('>', "&gt;")
                            .replace('"', "&quot;")
                            .replace('\'', "&#39;"),
                        OutputEncoding::Text => secret.to_owned(),
                    }
                })
                .collect();
            patterns.sort_by_key(|pattern| std::cmp::Reverse(pattern.len()));
            patterns
        };
        let json = variants(OutputEncoding::Json);
        let mut html = variants(OutputEncoding::Html);
        html.extend(json.iter().map(|value| {
            value
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('"', "&quot;")
                .replace('\'', "&#39;")
        }));
        html.sort_by_key(|pattern| std::cmp::Reverse(pattern.len()));
        Self(Arc::new(Patterns {
            text: credentials,
            json,
            html,
        }))
    }

    /// Remove resolved credential values from display text.
    pub fn text(&self, input: &str) -> String {
        let mut output = input.to_owned();
        for value in self.0.text.iter() {
            let secret = value.expose_secret();
            if output.contains(secret) {
                output = output.replace(secret, "[REDACTED]");
            }
        }
        output
    }

    /// Redact a diagnostic that may contain debug-escaped credential text.
    pub fn diagnostic(&self, input: &str) -> String {
        let mut output = self.text(input);
        for escaped in &self.0.json {
            if output.contains(escaped) {
                output = output.replace(escaped, "[REDACTED]");
            }
        }
        output
    }

    /// Redact strings before encoding, including values that require JSON escapes.
    pub fn json(&self, value: &mut serde_json::Value) {
        match value {
            serde_json::Value::String(text) => *text = self.text(text),
            serde_json::Value::Array(items) => {
                for item in items {
                    self.json(item);
                }
            }
            serde_json::Value::Object(fields) => {
                let mut redacted = serde_json::Map::new();
                for (key, mut field) in std::mem::take(fields) {
                    self.json(&mut field);
                    redacted.insert(self.text(&key), field);
                }
                *fields = redacted;
            }
            _ => {}
        }
    }
}

/// Allowed encodings for streamed report and event redaction.
#[derive(Clone, Copy)]
pub enum OutputEncoding {
    /// Plain text.
    Text,
    /// JSON, where credential matches are replaced inside strings.
    Json,
    /// HTML with entity-escaped string content.
    Html,
}

impl Redactor {
    /// Wrap an output sink, retaining only the longest possible credential suffix.
    pub fn writer<W: std::io::Write>(
        &self,
        output: W,
        encoding: OutputEncoding,
    ) -> RedactedWriter<'_, W> {
        let patterns = match encoding {
            OutputEncoding::Text => EncodedPatterns::Text(&self.0.text),
            OutputEncoding::Json => EncodedPatterns::Escaped(&self.0.json),
            OutputEncoding::Html => EncodedPatterns::Escaped(&self.0.html),
        };
        let longest = patterns.longest();
        RedactedWriter {
            output,
            patterns,
            longest,
            pending: Vec::new(),
            json: matches!(encoding, OutputEncoding::Json),
            in_string: false,
            escaped: false,
        }
    }
}

enum EncodedPatterns<'a> {
    Text(&'a [Secret]),
    Escaped(&'a [String]),
}

impl EncodedPatterns<'_> {
    fn longest(&self) -> usize {
        match self {
            Self::Text(patterns) => patterns
                .first()
                .map_or(0, |pattern| pattern.expose_secret().len()),
            Self::Escaped(patterns) => patterns.first().map_or(0, String::len),
        }
    }

    fn matched_width(&self, candidate: &[u8]) -> Option<usize> {
        let matches = |pattern: &str| {
            candidate
                .starts_with(pattern.as_bytes())
                .then_some(pattern.len())
        };
        match self {
            Self::Text(patterns) => patterns
                .iter()
                .find_map(|pattern| matches(pattern.expose_secret())),
            Self::Escaped(patterns) => patterns.iter().find_map(|pattern| matches(pattern)),
        }
    }
}

/// A bounded redacting writer. Flush the writer to finish the last output fragment.
pub struct RedactedWriter<'a, W> {
    output: W,
    patterns: EncodedPatterns<'a>,
    longest: usize,
    pending: Vec<u8>,
    json: bool,
    in_string: bool,
    escaped: bool,
}

impl<W: std::io::Write> RedactedWriter<'_, W> {
    fn emit(&mut self, end: usize) -> std::io::Result<()> {
        let mut index = 0;
        let mut start = 0;
        while index < end {
            let candidate = &self.pending[index..];
            if !self.json || (self.in_string && !self.escaped) {
                if let Some(width) = self.patterns.matched_width(candidate) {
                    self.output.write_all(&self.pending[start..index])?;
                    self.output.write_all(b"[REDACTED]")?;
                    index += width;
                    start = index;
                    continue;
                }
            }
            if self.json {
                match (self.in_string, self.escaped, candidate[0]) {
                    (_, true, _) => self.escaped = false,
                    (true, false, b'\\') => self.escaped = true,
                    (_, false, b'"') => self.in_string = !self.in_string,
                    _ => {}
                }
            }
            index += 1;
        }
        self.output.write_all(&self.pending[start..index])?;
        self.pending.drain(..index);
        Ok(())
    }
}

impl<W: std::io::Write> std::io::Write for RedactedWriter<'_, W> {
    fn write(&mut self, input: &[u8]) -> std::io::Result<usize> {
        if self.longest == 0 {
            return self.output.write(input);
        }
        let consumed = input.len().min(8 * 1024);
        self.pending.extend_from_slice(&input[..consumed]);
        let safe = self.pending.len().saturating_sub(self.longest - 1);
        self.emit(safe)?;
        Ok(consumed)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.emit(self.pending.len())?;
        self.output.flush()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn streamed_redaction_handles_chunk_boundaries_and_encoded_credentials() {
        let secret = r#"private<&"\credential"#;
        let redactor = Redactor::new(vec![Secret::new(secret)]);
        let document =
            serde_json::json!({ "answer": format!("prefix {secret} suffix"), "score": 1 });
        let mut output = Vec::new();
        {
            let mut writer = redactor.writer(&mut output, OutputEncoding::Json);
            for byte in document.to_string().bytes() {
                writer.write_all(&[byte]).unwrap();
            }
            writer.flush().unwrap();
        }
        let value: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(value["answer"], "prefix [REDACTED] suffix");
        assert_eq!(value["score"], 1);
        assert!(!redactor
            .diagnostic(&format!("{secret:?}"))
            .contains("credential"));
    }
}
