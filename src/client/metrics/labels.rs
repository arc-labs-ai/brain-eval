//! Label-body scanning, escaping and span extraction for exposition lines.

use std::borrow::Cow;
use std::collections::HashSet;

use super::LabelSpan;

pub fn label_end(text: &str) -> Option<usize> {
    let mut quoted = false;
    let mut escaped = false;
    for (index, c) in text.char_indices().skip(1) {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && c == '\\' {
            escaped = true;
        } else if c == '"' {
            quoted = !quoted;
        } else if c == '}' && !quoted {
            return Some(index);
        }
    }
    None
}

fn read_label_value(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut end = 0;
    loop {
        match bytes.get(end)? {
            b'"' => return Some((&text[..end], &text[end + 1..])),
            b'\\' => {
                end += 1;
                if !matches!(bytes.get(end), Some(b'\\' | b'"' | b'n')) {
                    return None;
                }
            }
            b'\n' => return None,
            _ => {}
        }
        end += 1;
    }
}

pub fn decode_label_value(raw: &str) -> Cow<'_, str> {
    if !raw.contains('\\') {
        return Cow::Borrowed(raw);
    }
    let mut decoded = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some((head, tail)) = rest.split_once('\\') {
        decoded.push_str(head);
        let (escape, tail) = tail.split_at(1);
        decoded.push_str(if escape == "n" { "\n" } else { escape });
        rest = tail;
    }
    decoded.push_str(rest);
    Cow::Owned(decoded)
}

pub fn parse_label_spans<'a>(
    mut text: &'a str,
    body_offset: usize,
    labels: &mut Vec<LabelSpan>,
) -> Option<&'a str> {
    let body_end = body_offset + text.len();
    let mut inline = [""; 4];
    let mut inline_len = 0;
    let mut overflow: Option<HashSet<&str>> = None;
    loop {
        text = text.trim_start();
        if let Some(values) = text.strip_prefix('}') {
            return Some(values);
        }
        let end = text
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(text.len());
        let key = &text[..end];
        if key.is_empty() || key.as_bytes()[0].is_ascii_digit() {
            return None;
        }
        let rest = &text[end..];
        let value_start = rest.strip_prefix("=\"").or_else(|| {
            rest.trim_start()
                .strip_prefix('=')?
                .trim_start()
                .strip_prefix('"')
        })?;
        let (value, remaining) = read_label_value(value_start)?;
        if let Some(seen) = &mut overflow {
            if !seen.insert(key) {
                return None;
            }
        } else if inline[..inline_len].contains(&key) {
            return None;
        } else if let Some(slot) = inline.get_mut(inline_len) {
            *slot = key;
            inline_len += 1;
        } else {
            overflow = Some(inline.into_iter().chain([key]).collect());
        }
        let key_offset = body_end - text.len();
        let value_offset = body_end - value_start.len();
        labels.push(LabelSpan {
            name: key_offset..key_offset + key.len(),
            value: value_offset..value_offset + value.len(),
        });
        text = remaining.trim_start();
        if let Some(values) = text.strip_prefix('}') {
            return Some(values);
        }
        text = text.strip_prefix(',')?;
    }
}

/// Value of the label whose `name="` prefix is `needle`, matched only where a
/// label name may legally begin: at the start of the label text, or directly
/// after a comma. `None` when the sample carries no such label.
pub fn label_value(labels: &str, needle: &str) -> Option<String> {
    let mut from = 0usize;
    while let Some(rel) = labels[from..].find(needle) {
        let at = from + rel;
        if at == 0 || labels.as_bytes()[at - 1] == b',' {
            let rest = &labels[at + needle.len()..];
            return Some(
                rest.find('"')
                    .map_or(String::new(), |end| rest[..end].to_owned()),
            );
        }
        from = at + needle.len();
    }
    None
}
