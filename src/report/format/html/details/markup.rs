//! Escaped field, list and text writers shared by every evidence section.

use std::fmt;
use std::io::{self, Write};

pub fn field<W: Write>(out: &mut W, label: &str, value: impl fmt::Display) -> io::Result<()> {
    field_with(out, label, |escaped| write!(escaped, "{value}"))
}

pub fn field_with<W: Write>(
    out: &mut W,
    label: &str,
    value: impl FnOnce(&mut HtmlEscapingWriter<&mut W>) -> io::Result<()>,
) -> io::Result<()> {
    out.write_all(b"<dt>")?;
    text(out, label)?;
    out.write_all(b"</dt><dd>")?;
    value(&mut HtmlEscapingWriter::new(&mut *out))?;
    out.write_all(b"</dd>")
}

pub fn write_list<W: Write, T>(
    out: &mut HtmlEscapingWriter<W>,
    entries: impl IntoIterator<Item = T>,
    empty: &str,
    mut write_entry: impl FnMut(&mut HtmlEscapingWriter<W>, T) -> io::Result<()>,
) -> io::Result<()> {
    let mut entries = entries.into_iter();
    let Some(first) = entries.next() else {
        return out.write_all(empty.as_bytes());
    };
    write_entry(out, first)?;
    for entry in entries {
        out.write_all(b", ")?;
        write_entry(out, entry)?;
    }
    Ok(())
}

pub fn text<W: Write>(out: &mut W, value: &str) -> io::Result<()> {
    let mut escaped = HtmlEscapingWriter::new(out);
    escaped.write_all(value.as_bytes())
}

pub fn observed(value: Option<u64>) -> String {
    value.map_or_else(
        || "Unavailable (not observed)".to_owned(),
        |value| format!("{value} (observed)"),
    )
}

pub fn optional<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(
        || "Unavailable (not recorded)".to_owned(),
        |value| value.to_string(),
    )
}

/// Escapes HTML metacharacters while preserving arbitrary UTF-8 byte runs.
pub struct HtmlEscapingWriter<W> {
    destination: W,
}

impl<W> HtmlEscapingWriter<W> {
    pub fn new(destination: W) -> Self {
        Self { destination }
    }
}

impl<W: Write> Write for HtmlEscapingWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut run_start = 0;
        for (index, byte) in bytes.iter().enumerate() {
            let entity = match byte {
                b'&' => Some(b"&amp;".as_slice()),
                b'<' => Some(b"&lt;".as_slice()),
                b'>' => Some(b"&gt;".as_slice()),
                b'"' => Some(b"&quot;".as_slice()),
                b'\'' => Some(b"&#39;".as_slice()),
                _ => None,
            };
            if let Some(entity) = entity {
                self.destination.write_all(&bytes[run_start..index])?;
                self.destination.write_all(entity)?;
                run_start = index + 1;
            }
        }
        self.destination.write_all(&bytes[run_start..])?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.destination.flush()
    }
}
