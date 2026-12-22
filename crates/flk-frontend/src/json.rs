//! Shared RFC 8259 JSON string escaping and decoding primitives (zero deps, WASM32 clean).

use std::fmt::Write as _;

/// Append `value` as a quoted RFC 8259 JSON string onto `output`.
pub fn push_json_escaped(output: &mut String, value: &str) {
    output.push('"');
    let bytes = value.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\\' || b < 0x20 {
            if start < i {
                output.push_str(&value[start..i]);
            }
            match b {
                b'"' => output.push_str("\\\""),
                b'\\' => output.push_str("\\\\"),
                b'\n' => output.push_str("\\n"),
                b'\r' => output.push_str("\\r"),
                b'\t' => output.push_str("\\t"),
                0x08 => output.push_str("\\b"),
                0x0c => output.push_str("\\f"),
                control => {
                    let _ = write!(output, "\\u{:04x}", u32::from(control));
                }
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        output.push_str(&value[start..]);
    }
    output.push('"');
}

/// Format `s` as a quoted RFC 8259 JSON string.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_json_escaped(&mut out, s);
    out
}

/// Append a JSON array of escaped strings onto `output` with caller-chosen separator.
pub fn push_json_str_array(output: &mut String, items: &[String], sep: &str) {
    output.push('[');
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            output.push_str(sep);
        }
        push_json_escaped(output, item);
    }
    output.push(']');
}

/// Parse 4 hex digits at `*pos`, advancing `*pos` by 4.
pub fn parse_json_hex4(src: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    let mut value = 0u32;
    for _ in 0..4 {
        let digit = src
            .get(*pos)
            .and_then(|&byte| (byte as char).to_digit(16))
            .ok_or("invalid Unicode escape")?;
        value = (value << 4) | digit;
        *pos += 1;
    }
    Ok(value)
}

/// Parse an RFC 8259 JSON string starting right AFTER the opening `"` byte at `*pos`.
/// Advances `*pos` past the closing `"` byte.
pub fn parse_json_string_after_open_quote(
    src: &[u8],
    pos: &mut usize,
) -> Result<String, &'static str> {
    let mut out = String::new();
    loop {
        let rest = &src[*pos..];
        let Some(rel) = memchr::memchr2(b'"', b'\\', rest) else {
            if rest.iter().any(|&b| b < 0x20) {
                return Err("unescaped control character");
            }
            return Err("unterminated string");
        };
        let run = &rest[..rel];
        if run.iter().any(|&b| b < 0x20) {
            return Err("unescaped control character");
        }
        if rel > 0 {
            let chunk = std::str::from_utf8(run).map_err(|_| "invalid UTF-8 in string")?;
            *pos += rel;
            if out.is_empty() && src[*pos] == b'"' {
                *pos += 1;
                return Ok(chunk.to_owned());
            }
            out.push_str(chunk);
        }
        if src[*pos] == b'"' {
            *pos += 1;
            return Ok(out);
        }
        // Escape sequence (`src[*pos] == b'\\'`).
        *pos += 1;
        let escaped = *src.get(*pos).ok_or("unterminated escape")?;
        *pos += 1;
        out.push(match escaped {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{08}',
            b'f' => '\u{0c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let mut code = parse_json_hex4(src, pos)?;
                if (0xd800..=0xdbff).contains(&code) {
                    if !src[*pos..].starts_with(b"\\u") {
                        return Err("missing low surrogate");
                    }
                    *pos += 2;
                    let low = parse_json_hex4(src, pos)?;
                    if !(0xdc00..=0xdfff).contains(&low) {
                        return Err("invalid low surrogate");
                    }
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                }
                char::from_u32(code).ok_or("invalid Unicode scalar")?
            }
            _ => return Err("invalid string escape"),
        });
    }
}
