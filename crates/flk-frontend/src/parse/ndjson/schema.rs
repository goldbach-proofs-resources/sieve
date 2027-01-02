//! Authoritative generic RFC 8259 NDJSON cursor and `lean4export` schema record parser.
use super::compact::AsciiIe;
use super::sink::{ExprIdMap, IdMap, NdjsonSink};
use super::MAX_SKIP_DEPTH;
use crate::arena::intern::GlobalArena;
use crate::kernel::{CheckPolicy, DirectProgramBuilder};
use crate::types::*;
use memchr::memchr2;
use num_bigint::BigUint;
use rustc_hash::FxHashSet;

/// Supported `lean4export` NDJSON format versions.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExportVersion {
    /// `lean4export` 3.1.0 (Lean 4.20–4.36 Arena baseline).
    V3_1_0,
    /// `lean4export` 3.2.0 (Lean 4.38+ kernel semantics, explicit inductive flags, `byteArrayVal`).
    V3_2_0,
}

impl ExportVersion {
    /// Parse a `meta.format.version` string into a known `ExportVersion`.
    pub fn parse(ver: &str) -> Option<Self> {
        match ver {
            "3.1.0" => Some(Self::V3_1_0),
            "3.2.0" => Some(Self::V3_2_0),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V3_1_0 => "3.1.0",
            Self::V3_2_0 => "3.2.0",
        }
    }
}

#[derive(Copy, Clone)]
enum StrRef<'a> {
    Borrowed(&'a str),
    Escaped,
}

impl<'a> StrRef<'a> {
    #[inline]
    fn as_str<'b>(self, scratch: &'b str) -> &'b str
    where
        'a: 'b,
    {
        match self {
            StrRef::Borrowed(s) => s,
            StrRef::Escaped => scratch,
        }
    }
    #[inline]
    fn into_cow(self, scratch: &str) -> std::borrow::Cow<'a, str> {
        match self {
            StrRef::Borrowed(s) => std::borrow::Cow::Borrowed(s),
            StrRef::Escaped => std::borrow::Cow::Owned(scratch.to_owned()),
        }
    }
}

/// Byte-slice cursor for a single NDJSON line.
struct JsonCursor<'a> {
    buf: &'a [u8],
    pos: usize,
    line_no: usize,
}

impl<'a> JsonCursor<'a> {
    #[inline]
    fn new(buf: &'a [u8], line_no: usize) -> Self {
        Self {
            buf,
            pos: 0,
            line_no,
        }
    }

    #[inline]
    fn err(&self, msg: impl std::fmt::Display) -> KernelError {
        KernelError::new(
            "PARSE_ERROR",
            format!("line {} col {}: {msg}", self.line_no, self.pos + 1),
        )
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.buf.len() {
            match self.buf[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.buf.get(self.pos).copied()
    }

    #[inline]
    fn expect_byte(&mut self, expected: u8) -> Result<(), KernelError> {
        self.skip_ws();
        match self.buf.get(self.pos) {
            Some(&b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(&b) => Err(self.err(format!(
                "expected '{}', found byte 0x{b:02x}",
                expected as char
            ))),
            None => Err(self.err(format!("unexpected EOF, expected '{}'", expected as char))),
        }
    }

    /// Fast single-pass JSON key parser for short unescaped ASCII keys (99.99% of keys),
    /// transparently falling back to full RFC 8259 string decoding if escapes or non-ASCII appear.
    #[inline]
    fn parse_key_into(&mut self, scratch: &mut String) -> Result<StrRef<'a>, KernelError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let mut p = start;
        let bytes = self.buf;
        while p < bytes.len() {
            let b = bytes[p];
            if b == b'"' {
                // Every byte in `start..p` was verified in `0x20..=0x7F` (valid ASCII UTF-8, no escapes).
                let s = std::str::from_utf8(&bytes[start..p])
                    .map_err(|_| self.err("invalid UTF-8 in key"))?;
                self.pos = p + 1;
                return Ok(StrRef::Borrowed(s));
            }
            if b < 0x20 || b == b'\\' || b >= 0x80 {
                // Rewind before opening quote and delegate to full UTF-8 / escape parser.
                self.pos = start - 1;
                return self.parse_str_into(scratch);
            }
            p += 1;
        }
        Err(self.err("unterminated JSON key string"))
    }

    /// Parse a JSON string without copying on the common unescaped path.
    /// Escaped strings are decoded into `scratch`.
    #[inline]
    fn parse_str_into(&mut self, scratch: &mut String) -> Result<StrRef<'a>, KernelError> {
        self.expect_byte(b'"')?;
        let start = self.pos;
        let rest = &self.buf[start..];
        let Some(rel) = memchr2(b'"', b'\\', rest) else {
            return Err(self.err("unterminated JSON string"));
        };
        if rest[rel] == b'"' {
            let raw = &rest[..rel];
            if raw.iter().any(|&b| b < 0x20) {
                return Err(self.err("unescaped control character in JSON string"));
            }
            let s = std::str::from_utf8(raw).map_err(|_| self.err("invalid UTF-8 in string"))?;
            self.pos = start + rel + 1;
            return Ok(StrRef::Borrowed(s));
        }
        self.parse_str_escaped(start, rel, scratch)?;
        Ok(StrRef::Escaped)
    }

    #[cold]
    fn parse_str_escaped(
        &mut self,
        start: usize,
        first_backslash_rel: usize,
        scratch: &mut String,
    ) -> Result<(), KernelError> {
        scratch.clear();
        let mut chunk_start = start;
        let mut cur = start + first_backslash_rel;

        loop {
            if cur > chunk_start {
                let raw = &self.buf[chunk_start..cur];
                if raw.iter().any(|&b| b < 0x20) {
                    return Err(self.err("unescaped control character in JSON string"));
                }
                let s =
                    std::str::from_utf8(raw).map_err(|_| self.err("invalid UTF-8 in string"))?;
                scratch.push_str(s);
            }

            // `self.buf[cur]` is `b'\\'`.
            cur += 1;
            let Some(&esc) = self.buf.get(cur) else {
                self.pos = cur;
                return Err(self.err("unterminated escape sequence"));
            };
            cur += 1;
            match esc {
                b'"' => scratch.push('"'),
                b'\\' => scratch.push('\\'),
                b'/' => scratch.push('/'),
                b'b' => scratch.push('\u{0008}'),
                b'f' => scratch.push('\u{000C}'),
                b'n' => scratch.push('\n'),
                b'r' => scratch.push('\r'),
                b't' => scratch.push('\t'),
                b'u' => {
                    let code = self.parse_hex4_at(cur)?;
                    cur += 4;
                    if (0xD800..=0xDBFF).contains(&code) {
                        // High surrogate must be followed by `\uXXXX` low surrogate.
                        if self.buf.get(cur..cur + 2) != Some(b"\\u") {
                            self.pos = cur;
                            return Err(self.err("unpaired UTF-16 high surrogate"));
                        }
                        cur += 2;
                        let low = self.parse_hex4_at(cur)?;
                        cur += 4;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            self.pos = cur;
                            return Err(self.err("invalid UTF-16 low surrogate"));
                        }
                        let cp = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                        let ch = char::from_u32(cp)
                            .ok_or_else(|| self.err("invalid unicode scalar from surrogate"))?;
                        scratch.push(ch);
                    } else if (0xDC00..=0xDFFF).contains(&code) {
                        self.pos = cur;
                        return Err(self.err("unpaired UTF-16 low surrogate"));
                    } else {
                        let ch = char::from_u32(code as u32)
                            .ok_or_else(|| self.err("invalid unicode scalar"))?;
                        scratch.push(ch);
                    }
                }
                _ => {
                    self.pos = cur;
                    return Err(self.err(format!("invalid JSON escape '\\{}'", esc as char)));
                }
            }

            chunk_start = cur;
            let rest = &self.buf[chunk_start..];
            let Some(rel) = memchr2(b'"', b'\\', rest) else {
                self.pos = self.buf.len();
                return Err(self.err("unterminated JSON string"));
            };
            if rest[rel] == b'"' {
                if rel > 0 {
                    let raw = &rest[..rel];
                    if raw.iter().any(|&b| b < 0x20) {
                        return Err(self.err("unescaped control character in JSON string"));
                    }
                    let s = std::str::from_utf8(raw)
                        .map_err(|_| self.err("invalid UTF-8 in string"))?;
                    scratch.push_str(s);
                }
                self.pos = chunk_start + rel + 1;
                return Ok(());
            }
            cur = chunk_start + rel;
        }
    }

    #[inline]
    fn parse_hex4_at(&self, pos: usize) -> Result<u16, KernelError> {
        let Some(slice) = self.buf.get(pos..pos + 4) else {
            return Err(self.err("truncated \\uXXXX escape"));
        };
        let mut val: u16 = 0;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("non-hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    /// Parse a JSON non-negative integer into `u64` (strict RFC 8259: no leading zeros like `01`).
    #[inline]
    fn parse_u64(&mut self) -> Result<u64, KernelError> {
        self.skip_ws();
        let Some(&first) = self.buf.get(self.pos) else {
            return Err(self.err("unexpected EOF, expected unsigned integer"));
        };
        if !first.is_ascii_digit() {
            return Err(self.err(format!(
                "expected unsigned integer, found byte 0x{first:02x}"
            )));
        }
        if first == b'0' {
            self.pos += 1;
            if let Some(&next) = self.buf.get(self.pos) {
                if next.is_ascii_digit() {
                    return Err(self.err("leading zero in JSON integer"));
                }
            }
            return Ok(0);
        }
        let mut val: u64 = (first - b'0') as u64;
        self.pos += 1;
        let mut digits: u32 = 1;
        while let Some(&b) = self.buf.get(self.pos) {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            digits += 1;
            if digits <= 19 {
                val = val * 10 + (d as u64);
            } else {
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(d as u64))
                    .ok_or_else(|| self.err("u64 integer overflow"))?;
            }
            self.pos += 1;
        }
        Ok(val)
    }

    #[inline]
    fn parse_u32(&mut self) -> Result<u32, KernelError> {
        let v = self.parse_u64()?;
        u32::try_from(v).map_err(|_| self.err(format!("u32 integer overflow: {v}")))
    }

    #[inline]
    fn parse_bool(&mut self) -> Result<bool, KernelError> {
        self.skip_ws();
        if self.buf.get(self.pos..self.pos + 4) == Some(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.buf.get(self.pos..self.pos + 5) == Some(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self.err("expected boolean (`true` or `false`)"))
        }
    }

    /// Validate and skip any arbitrary JSON value iteratively (stack-safe), strictly
    /// rejecting duplicate object keys at every nesting depth (including `\uXXXX` escape aliases).
    fn skip_value(&mut self, scratch: &mut String) -> Result<(), KernelError> {
        enum SeenKeys<'a> {
            Empty,
            One(std::borrow::Cow<'a, str>),
            Small(Vec<std::borrow::Cow<'a, str>>),
            Large(FxHashSet<std::borrow::Cow<'a, str>>),
        }

        impl<'a> SeenKeys<'a> {
            #[inline]
            fn insert(&mut self, key: std::borrow::Cow<'a, str>) -> bool {
                match self {
                    SeenKeys::Empty => {
                        *self = SeenKeys::One(key);
                        true
                    }
                    SeenKeys::One(first) => {
                        if *first == key {
                            return false;
                        }
                        let prev = std::mem::replace(self, SeenKeys::Empty);
                        let SeenKeys::One(first_key) = prev else {
                            unreachable!()
                        };
                        let mut v = Vec::with_capacity(4);
                        v.push(first_key);
                        v.push(key);
                        *self = SeenKeys::Small(v);
                        true
                    }
                    SeenKeys::Small(v) => {
                        if v.contains(&key) {
                            return false;
                        }
                        if v.len() < 8 {
                            v.push(key);
                            true
                        } else {
                            let mut set =
                                FxHashSet::with_capacity_and_hasher(16, Default::default());
                            for existing in v.drain(..) {
                                set.insert(existing);
                            }
                            set.insert(key);
                            *self = SeenKeys::Large(set);
                            true
                        }
                    }
                    SeenKeys::Large(set) => set.insert(key),
                }
            }
        }

        enum Frame<'a> {
            Obj { first: bool, seen: SeenKeys<'a> },
            ArrStart,
            ArrNext,
        }

        let mut stack: Vec<Frame<'a>> = Vec::new();
        loop {
            // Parse one value at current position.
            self.skip_ws();
            let Some(&b) = self.buf.get(self.pos) else {
                return Err(self.err("unexpected EOF in JSON value"));
            };
            match b {
                b'{' => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                    } else {
                        if stack.len() >= MAX_SKIP_DEPTH {
                            return Err(self.err("JSON nesting depth exceeded"));
                        }
                        stack.push(Frame::Obj {
                            first: true,
                            seen: SeenKeys::Empty,
                        });
                    }
                }
                b'[' => {
                    self.pos += 1;
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                    } else {
                        if stack.len() >= MAX_SKIP_DEPTH {
                            return Err(self.err("JSON nesting depth exceeded"));
                        }
                        stack.push(Frame::ArrStart);
                    }
                }
                b'"' => {
                    self.parse_str_into(scratch)?;
                }
                b't' => {
                    if self.buf.get(self.pos..self.pos + 4) != Some(b"true") {
                        return Err(self.err("invalid JSON literal"));
                    }
                    self.pos += 4;
                }
                b'f' => {
                    if self.buf.get(self.pos..self.pos + 5) != Some(b"false") {
                        return Err(self.err("invalid JSON literal"));
                    }
                    self.pos += 5;
                }
                b'n' => {
                    if self.buf.get(self.pos..self.pos + 4) != Some(b"null") {
                        return Err(self.err("invalid JSON literal"));
                    }
                    self.pos += 4;
                }
                b'-' | b'0'..=b'9' => {
                    self.skip_json_number()?;
                }
                _ => {
                    return Err(self.err(format!("unexpected byte 0x{b:02x} in JSON value")));
                }
            }

            // Advance parent container frames.
            loop {
                let Some(top) = stack.last_mut() else {
                    return Ok(());
                };
                match top {
                    Frame::Obj { first, seen } if *first => {
                        *first = false;
                        let key_ref = self.parse_key_into(scratch)?;
                        seen.insert(key_ref.into_cow(scratch));
                        self.expect_byte(b':')?;
                        break; // Parse the field's value next.
                    }
                    Frame::Obj { seen, .. } => {
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => {
                                self.pos += 1;
                                let key_ref = self.parse_key_into(scratch)?;
                                let key_cow = key_ref.into_cow(scratch);
                                if !seen.insert(key_cow) {
                                    let dup = key_ref.as_str(scratch);
                                    return Err(
                                        self.err(format!("duplicate field '{dup}' in JSON object"))
                                    );
                                }
                                self.expect_byte(b':')?;
                                break;
                            }
                            Some(b'}') => {
                                self.pos += 1;
                                stack.pop();
                            }
                            _ => return Err(self.err("expected ',' or '}' in JSON object")),
                        }
                    }
                    Frame::ArrStart => {
                        *top = Frame::ArrNext;
                        break; // Parse first array element next.
                    }
                    Frame::ArrNext => {
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => {
                                self.pos += 1;
                                break;
                            }
                            Some(b']') => {
                                self.pos += 1;
                                stack.pop();
                            }
                            _ => return Err(self.err("expected ',' or ']' in JSON array")),
                        }
                    }
                }
            }
        }
    }

    fn skip_json_number(&mut self) -> Result<(), KernelError> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid JSON number")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid fractional JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid exponent in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        Ok(())
    }

    /// Drive a JSON object loop, calling `on_field` for each `"key": value` pair.
    /// Strictly enforces RFC 8259 comma separation (no trailing commas).
    #[inline]
    fn for_each_object_field<F>(
        &mut self,
        key_scratch: &mut String,
        mut on_field: F,
    ) -> Result<(), KernelError>
    where
        F: FnMut(&mut Self, &str) -> Result<(), KernelError>,
    {
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let key_ref = self.parse_key_into(key_scratch)?;
            self.expect_byte(b':')?;
            let key = key_ref.as_str(key_scratch);
            on_field(self, key)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(self.err("expected ',' or '}' in JSON object")),
            }
        }
    }

    /// Drive a JSON array loop, calling `on_elem` for each element.
    #[inline]
    fn for_each_array_elem<F>(&mut self, mut on_elem: F) -> Result<(), KernelError>
    where
        F: FnMut(&mut Self) -> Result<(), KernelError>,
    {
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            on_elem(self)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(self.err("expected ',' or ']' in JSON array")),
            }
        }
    }
}

fn set_once<T>(
    slot: &mut Option<T>,
    val: T,
    field: &str,
    cursor: &JsonCursor<'_>,
) -> Result<(), KernelError> {
    if slot.is_some() {
        return Err(cursor.err(format!("duplicate field '{field}'")));
    }
    *slot = Some(val);
    Ok(())
}

fn require<T>(slot: Option<T>, field: &str, cursor: &JsonCursor<'_>) -> Result<T, KernelError> {
    slot.ok_or_else(|| cursor.err(format!("missing required field '{field}'")))
}

#[derive(Copy, Clone)]
enum TopPayload {
    None,
    Single,
    Name(NameId),
    Level(LevelId),
    Expr(ExprId),
}

/// Cursor for the exporter's compact spelling. A mismatch restarts the whole
pub(super) struct NdjsonParser<S: NdjsonSink> {
    pub(super) sink: S,
    pub(super) prealloc_failed: bool,
    pub(super) require_meta_first: bool,
    pub(super) awaiting_meta: bool,
    pub(super) format_version: Option<ExportVersion>,
    pub(super) name_map: IdMap,
    pub(super) level_map: IdMap,
    pub(super) expr_map: ExprIdMap,
    pub(super) ie_ascii: AsciiIe,
    pub(super) key_scratch: String,
    pub(super) val_scratch: String,
    pub(super) levels_scratch: Vec<LevelId>,
    pub(super) names_scratch: Vec<NameId>,
}

impl NdjsonParser<GlobalArena> {
    pub(super) fn with_input_len(byte_len: usize) -> Self {
        Self::with_input_len_and_policy(byte_len, CheckPolicy::OleanLibrary)
    }

    pub(super) fn with_input_len_and_policy(byte_len: usize, policy: CheckPolicy) -> Self {
        // Heuristic pre-sizing: lean4export NDJSON averages ~59 bytes per expression line
        // on large corpora (Mathlib: 59.1 B/expr). Reserve large tables fallibly via
        // `try_reserve` and short-circuit remaining reservations after the first failure
        // so an adversarial multi-GiB sparse/whitespace file never aborts upfront or leaves
        // partially over-reserved sibling vectors behind.
        let est_exprs = (byte_len / 59).min(1 << 27);
        let est_names = (est_exprs / 24).clamp(16, 1 << 23);
        let est_levels = (est_exprs / 64).clamp(16, 1 << 16);
        let est_decls = (est_exprs / 256).clamp(16, 1 << 19);

        let mut arena = GlobalArena::with_capacity_uninterned_exprs(
            est_names.min(1 << 16),
            est_levels.min(1 << 16),
            0,
            0,
        );
        let mut prealloc_failed = false;
        let mut try_res = |res: Result<(), std::collections::TryReserveError>| {
            if res.is_err() {
                prealloc_failed = true;
                false
            } else {
                true
            }
        };
        let _ = try_res(arena.names.try_reserve(est_names))
            && try_res(arena.levels.try_reserve(est_levels))
            && try_res(arena.level_has_param.try_reserve(est_levels))
            && try_res(arena.exprs.nodes.try_reserve(est_exprs))
            && try_res(arena.expr_wide.binder_entries.try_reserve(est_exprs / 6))
            && try_res(arena.decls.try_reserve(est_decls))
            && try_res(arena.decl_by_name.try_reserve(est_decls));

        let (id_names, id_levels) = if prealloc_failed {
            (0, 0)
        } else {
            (est_names, est_levels)
        };
        let require_meta_first = policy == CheckPolicy::StrictArena;
        Self::with_sink(
            arena,
            prealloc_failed,
            id_names,
            id_levels,
            require_meta_first,
        )
    }
}

impl NdjsonParser<DirectProgramBuilder> {
    pub(super) fn with_input_len_direct(byte_len: usize, policy: CheckPolicy) -> Self {
        let est_exprs = (byte_len / 55).min(1 << 27);
        let est_names = (est_exprs / 24).clamp(16, 1 << 23);
        let est_levels = (est_exprs / 64).clamp(16, 1 << 16);
        let builder = DirectProgramBuilder::with_input_len(byte_len, policy);
        let prealloc_failed = builder.prealloc_failed();
        let (id_names, id_levels) = if prealloc_failed {
            (0, 0)
        } else {
            (est_names, est_levels)
        };
        let require_meta_first = policy == CheckPolicy::StrictArena;
        Self::with_sink(
            builder,
            prealloc_failed,
            id_names,
            id_levels,
            require_meta_first,
        )
    }
}

impl<S: NdjsonSink> NdjsonParser<S> {
    /// Extract `(sink, prealloc_failed)` and immediately drop `name_map`, `level_map`,
    /// `expr_map`, and parser scratch buffers strictly before finalization (`finish()`).
    #[inline]
    pub(super) fn into_sink(self) -> (S, bool) {
        (self.sink, self.prealloc_failed)
    }

    pub(super) fn with_sink(
        sink: S,
        prealloc_failed: bool,
        est_names: usize,
        est_levels: usize,
        require_meta_first: bool,
    ) -> Self {
        Self {
            sink,
            prealloc_failed,
            require_meta_first,
            awaiting_meta: require_meta_first,
            format_version: None,
            name_map: IdMap::new("name", est_names, Some(NameId::ANONYMOUS.0)),
            level_map: IdMap::new("level", est_levels, Some(LevelId::ZERO.0)),
            expr_map: ExprIdMap::new(),
            ie_ascii: AsciiIe::new(),
            key_scratch: String::with_capacity(64),
            val_scratch: String::with_capacity(256),
            levels_scratch: Vec::with_capacity(16),
            names_scratch: Vec::with_capacity(16),
        }
    }

    #[cold]
    pub(super) fn missing_meta_header_err(&self, line_no: usize) -> KernelError {
        KernelError::new(
            "PARSE_ERROR",
            format!("line {line_no}: the first record must be the 'meta' header"),
        )
    }

    pub(super) fn get_name(&self, ext: u64, line_no: usize) -> Result<NameId, KernelError> {
        self.name_map.get(ext, line_no).map(NameId)
    }

    #[inline]
    pub(super) fn get_level(&self, ext: u64, line_no: usize) -> Result<LevelId, KernelError> {
        self.level_map.get(ext, line_no).map(LevelId)
    }

    #[inline]
    pub(super) fn get_expr(&self, ext: u64, line_no: usize) -> Result<ExprId, KernelError> {
        self.expr_map.get(ext, line_no).map(ExprId)
    }

    pub(super) fn parse_line(&mut self, line: &[u8], line_no: usize) -> Result<(), KernelError> {
        let mut cursor = JsonCursor::new(line, line_no);

        let mut payload = TopPayload::None;
        let mut in_id: Option<u64> = None;
        let mut il_id: Option<u64> = None;
        let mut ie_id: Option<u64> = None;

        // Parse top-level object fields in ANY order.
        cursor.expect_byte(b'{')?;
        cursor.skip_ws();
        if cursor.peek() == Some(b'}') {
            return Err(cursor.err("empty top-level JSON object"));
        }

        loop {
            let key_ref = cursor.parse_key_into(&mut self.key_scratch)?;
            cursor.expect_byte(b':')?;

            // Dispatch on top-level key; copy key tag out before mutating `self.key_scratch` in nested objects.
            let key = key_ref.as_str(&self.key_scratch);
            enum TopKey {
                In,
                Il,
                Ie,
                NameStr,
                NameNum,
                LevelSucc,
                LevelMax,
                LevelIMax,
                LevelParam,
                ExprBVar,
                ExprSort,
                ExprConst,
                ExprApp,
                ExprLam,
                ExprForallE,
                ExprLetE,
                ExprProj,
                ExprNatVal,
                ExprStrVal,
                ExprByteArrayVal,
                ExprMData,
                Meta,
                Axiom,
                Def,
                Thm,
                Opaque,
                Quot,
                Inductive,
            }

            let top_key = match key {
                "in" => TopKey::In,
                "il" => TopKey::Il,
                "ie" => TopKey::Ie,
                "str" => TopKey::NameStr,
                "num" => TopKey::NameNum,
                "succ" => TopKey::LevelSucc,
                "max" => TopKey::LevelMax,
                "imax" => TopKey::LevelIMax,
                "param" => TopKey::LevelParam,
                "bvar" => TopKey::ExprBVar,
                "sort" => TopKey::ExprSort,
                "const" => TopKey::ExprConst,
                "app" => TopKey::ExprApp,
                "lam" => TopKey::ExprLam,
                "forallE" => TopKey::ExprForallE,
                "letE" => TopKey::ExprLetE,
                "proj" => TopKey::ExprProj,
                "natVal" => TopKey::ExprNatVal,
                "strVal" => TopKey::ExprStrVal,
                "byteArrayVal" => TopKey::ExprByteArrayVal,
                "mdata" => TopKey::ExprMData,
                "meta" => TopKey::Meta,
                "axiom" => TopKey::Axiom,
                "def" => TopKey::Def,
                "thm" => TopKey::Thm,
                "opaque" => TopKey::Opaque,
                "quot" => TopKey::Quot,
                "inductive" => TopKey::Inductive,
                other => {
                    return Err(cursor.err(format!("unknown top-level key '{other}'")));
                }
            };

            if self.awaiting_meta
                && !matches!(top_key, TopKey::Meta)
                && matches!(payload, TopPayload::None)
            {
                return Err(self.missing_meta_header_err(line_no));
            }

            match top_key {
                TopKey::In => set_once(&mut in_id, cursor.parse_u64()?, "in", &cursor)?,
                TopKey::Il => set_once(&mut il_id, cursor.parse_u64()?, "il", &cursor)?,
                TopKey::Ie => set_once(&mut ie_id, cursor.parse_u64()?, "ie", &cursor)?,
                TopKey::NameStr => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Name(self.parse_name_str(&mut cursor)?);
                }
                TopKey::NameNum => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Name(self.parse_name_num(&mut cursor)?);
                }
                TopKey::LevelSucc => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let u = self.get_level(cursor.parse_u64()?, line_no)?;
                    payload = TopPayload::Level(self.sink.intern_level(LevelNode::Succ(u))?);
                }
                TopKey::LevelMax => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let (u, v) = self.parse_level_pair(&mut cursor)?;
                    payload = TopPayload::Level(self.sink.intern_level(LevelNode::Max(u, v))?);
                }
                TopKey::LevelIMax => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let (u, v) = self.parse_level_pair(&mut cursor)?;
                    payload = TopPayload::Level(self.sink.intern_level(LevelNode::IMax(u, v))?);
                }
                TopKey::LevelParam => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let n = self.get_name(cursor.parse_u64()?, line_no)?;
                    payload = TopPayload::Level(self.sink.intern_level(LevelNode::Param(n))?);
                }
                TopKey::ExprBVar => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let idx = cursor.parse_u32()?;
                    payload = TopPayload::Expr(self.sink.push_bvar(idx)?);
                }
                TopKey::ExprSort => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let u = self.get_level(cursor.parse_u64()?, line_no)?;
                    payload = TopPayload::Expr(self.sink.push_sort(u)?);
                }
                TopKey::ExprConst => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_const(&mut cursor)?);
                }
                TopKey::ExprApp => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_app(&mut cursor)?);
                }
                TopKey::ExprLam => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_binder(&mut cursor, true)?);
                }
                TopKey::ExprForallE => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_binder(&mut cursor, false)?);
                }
                TopKey::ExprLetE => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_let(&mut cursor)?);
                }
                TopKey::ExprProj => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_proj(&mut cursor)?);
                }
                TopKey::ExprNatVal => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_nat_val(&mut cursor)?);
                }
                TopKey::ExprStrVal => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    let s_ref = cursor.parse_str_into(&mut self.val_scratch)?;
                    let s = s_ref.as_str(&self.val_scratch);
                    payload = TopPayload::Expr(self.sink.push_str(s)?);
                }
                TopKey::ExprByteArrayVal => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_byte_array_val(&mut cursor)?);
                }
                TopKey::ExprMData => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_mdata(&mut cursor)?);
                }
                TopKey::Meta => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    if self.require_meta_first && !self.awaiting_meta {
                        return Err(cursor.err("unexpected 'meta' header after first record"));
                    }
                    self.parse_meta(&mut cursor)?;
                    payload = TopPayload::Single;
                }
                TopKey::Axiom => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    self.parse_axiom(&mut cursor)?;
                    payload = TopPayload::Single;
                }
                TopKey::Def => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    self.parse_def(&mut cursor)?;
                    payload = TopPayload::Single;
                }
                TopKey::Thm => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    self.parse_thm(&mut cursor)?;
                    payload = TopPayload::Single;
                }
                TopKey::Opaque => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    self.parse_opaque(&mut cursor)?;
                    payload = TopPayload::Single;
                }
                TopKey::Quot => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    self.parse_quot(&mut cursor)?;
                    payload = TopPayload::Single;
                }
                TopKey::Inductive => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    self.parse_inductive(&mut cursor)?;
                    payload = TopPayload::Single;
                }
            }

            cursor.skip_ws();
            match cursor.peek() {
                Some(b',') => {
                    cursor.pos += 1;
                }
                Some(b'}') => {
                    cursor.pos += 1;
                    break;
                }
                _ => return Err(cursor.err("expected ',' or '}' in top-level object")),
            }
        }

        cursor.skip_ws();
        if !cursor.is_eof() {
            return Err(cursor.err("trailing characters after JSON object"));
        }

        match (payload, in_id, il_id, ie_id) {
            (TopPayload::Single, None, None, None) => {
                if self.awaiting_meta {
                    self.awaiting_meta = false;
                }
                Ok(())
            }
            (TopPayload::Name(nid), Some(ext), None, None) => {
                self.name_map.set(ext, nid.0, line_no)
            }
            (TopPayload::Level(lid), None, Some(ext), None) => {
                self.level_map.set(ext, lid.0, line_no)
            }
            (TopPayload::Expr(eid), None, None, Some(ext)) => {
                self.expr_map.set(ext, eid.0, line_no)
            }
            _ => Err(cursor.err("mismatched or incomplete top-level NDJSON record")),
        }
    }

    #[inline]
    fn ensure_no_payload(payload: &TopPayload, cursor: &JsonCursor<'_>) -> Result<(), KernelError> {
        if !matches!(payload, TopPayload::None) {
            return Err(cursor.err("duplicate top-level payload key"));
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Name / Level / Expr Parsers
    // -------------------------------------------------------------------------

    fn parse_name_str(&mut self, cursor: &mut JsonCursor<'_>) -> Result<NameId, KernelError> {
        let mut pre: Option<u64> = None;
        let mut s_slot: Option<StrRef<'_>> = None;
        let val_scratch = &mut self.val_scratch;
        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "pre" => set_once(&mut pre, c.parse_u64()?, "pre", c),
            "str" => {
                let r = c.parse_str_into(val_scratch)?;
                set_once(&mut s_slot, r, "str", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in name.str"))),
        })?;
        let parent = self.get_name(require(pre, "pre", cursor)?, cursor.line_no)?;
        let s_ref = require(s_slot, "str", cursor)?;
        let s = s_ref.as_str(&self.val_scratch);
        self.sink.intern_name_str(parent, s)
    }

    fn parse_name_num(&mut self, cursor: &mut JsonCursor<'_>) -> Result<NameId, KernelError> {
        let mut pre: Option<u64> = None;
        let mut num: Option<u64> = None;
        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "pre" => set_once(&mut pre, c.parse_u64()?, "pre", c),
            "i" => set_once(&mut num, c.parse_u64()?, "i", c),
            other => Err(c.err(format!("unknown field '{other}' in name.num"))),
        })?;
        let parent = self.get_name(require(pre, "pre", cursor)?, cursor.line_no)?;
        let n = require(num, "i", cursor)?;
        self.sink.intern_name_num(parent, n)
    }

    fn parse_level_pair(
        &mut self,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<(LevelId, LevelId), KernelError> {
        let mut lhs: Option<u64> = None;
        let mut rhs: Option<u64> = None;
        let mut count = 0usize;
        cursor.for_each_array_elem(|c| {
            let v = c.parse_u64()?;
            match count {
                0 => lhs = Some(v),
                1 => rhs = Some(v),
                _ => return Err(c.err("expected 2-element array for level max/imax")),
            }
            count += 1;
            Ok(())
        })?;
        if count != 2 {
            return Err(cursor.err("expected 2-element array for level max/imax"));
        }
        let (Some(lhs_id), Some(rhs_id)) = (lhs, rhs) else {
            return Err(cursor.err("expected 2-element array for level max/imax"));
        };
        let u = self.get_level(lhs_id, cursor.line_no)?;
        let v = self.get_level(rhs_id, cursor.line_no)?;
        Ok((u, v))
    }

    fn parse_expr_const(&mut self, cursor: &mut JsonCursor<'_>) -> Result<ExprId, KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut has_us = false;
        self.levels_scratch.clear();
        let line_no = cursor.line_no;
        let level_map = &self.level_map;
        let levels_scratch = &mut self.levels_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "us" => {
                if has_us {
                    return Err(c.err("duplicate field 'us'"));
                }
                has_us = true;
                c.for_each_array_elem(|c2| {
                    let u_ext = c2.parse_u64()?;
                    let u = level_map.get(u_ext, line_no)?;
                    levels_scratch.push(LevelId(u));
                    Ok(())
                })
            }
            other => Err(c.err(format!("unknown field '{other}' in expr.const"))),
        })?;

        if !has_us {
            return Err(cursor.err("missing required field 'us'"));
        }
        let name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        self.sink.push_const(name, &self.levels_scratch)
    }

    fn parse_expr_app(&mut self, cursor: &mut JsonCursor<'_>) -> Result<ExprId, KernelError> {
        let mut fn_ext: Option<u64> = None;
        let mut arg_ext: Option<u64> = None;
        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "fn" => set_once(&mut fn_ext, c.parse_u64()?, "fn", c),
            "arg" => set_once(&mut arg_ext, c.parse_u64()?, "arg", c),
            other => Err(c.err(format!("unknown field '{other}' in expr.app"))),
        })?;
        let fn_id = self.get_expr(require(fn_ext, "fn", cursor)?, cursor.line_no)?;
        let arg_id = self.get_expr(require(arg_ext, "arg", cursor)?, cursor.line_no)?;
        self.sink.push_app(fn_id, arg_id)
    }

    fn parse_binder_info(s: &str, cursor: &JsonCursor<'_>) -> Result<BinderInfo, KernelError> {
        match s {
            "default" => Ok(BinderInfo::Default),
            "implicit" => Ok(BinderInfo::Implicit),
            "strictImplicit" => Ok(BinderInfo::StrictImplicit),
            "instImplicit" => Ok(BinderInfo::InstImplicit),
            _ => Err(cursor.err(format!("invalid binderInfo '{s}'"))),
        }
    }

    fn parse_expr_binder(
        &mut self,
        cursor: &mut JsonCursor<'_>,
        is_lam: bool,
    ) -> Result<ExprId, KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut type_ext: Option<u64> = None;
        let mut body_ext: Option<u64> = None;
        let mut info: Option<BinderInfo> = None;
        let val_scratch = &mut self.val_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "body" => set_once(&mut body_ext, c.parse_u64()?, "body", c),
            "binderInfo" => {
                let s_ref = c.parse_str_into(val_scratch)?;
                let bi = Self::parse_binder_info(s_ref.as_str(val_scratch), c)?;
                set_once(&mut info, bi, "binderInfo", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in binder expr"))),
        })?;

        let line_no = cursor.line_no;
        let binder_name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let domain_ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let body = self.get_expr(require(body_ext, "body", cursor)?, line_no)?;
        let binder_info = require(info, "binderInfo", cursor)?;
        if is_lam {
            self.sink
                .push_lam(binder_name, domain_ty, body, binder_info)
        } else {
            self.sink
                .push_forall(binder_name, domain_ty, body, binder_info)
        }
    }

    fn parse_expr_let(&mut self, cursor: &mut JsonCursor<'_>) -> Result<ExprId, KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut type_ext: Option<u64> = None;
        let mut val_ext: Option<u64> = None;
        let mut body_ext: Option<u64> = None;
        let mut nondep: Option<bool> = None;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "value" => set_once(&mut val_ext, c.parse_u64()?, "value", c),
            "body" => set_once(&mut body_ext, c.parse_u64()?, "body", c),
            "nondep" => set_once(&mut nondep, c.parse_bool()?, "nondep", c),
            other => Err(c.err(format!("unknown field '{other}' in expr.letE"))),
        })?;

        let line_no = cursor.line_no;
        let binder_name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let value = self.get_expr(require(val_ext, "value", cursor)?, line_no)?;
        let body = self.get_expr(require(body_ext, "body", cursor)?, line_no)?;
        let non_dep = require(nondep, "nondep", cursor)?;
        self.sink.push_let(binder_name, ty, value, body, non_dep)
    }

    fn parse_expr_proj(&mut self, cursor: &mut JsonCursor<'_>) -> Result<ExprId, KernelError> {
        let mut type_name_ext: Option<u64> = None;
        let mut idx: Option<u32> = None;
        let mut struct_ext: Option<u64> = None;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "typeName" => set_once(&mut type_name_ext, c.parse_u64()?, "typeName", c),
            "idx" => set_once(&mut idx, c.parse_u32()?, "idx", c),
            "struct" => set_once(&mut struct_ext, c.parse_u64()?, "struct", c),
            other => Err(c.err(format!("unknown field '{other}' in expr.proj"))),
        })?;

        let line_no = cursor.line_no;
        let struct_name = self.get_name(require(type_name_ext, "typeName", cursor)?, line_no)?;
        let field_idx = require(idx, "idx", cursor)?;
        let struct_expr = self.get_expr(require(struct_ext, "struct", cursor)?, line_no)?;
        self.sink.push_proj(struct_name, field_idx, struct_expr)
    }

    fn parse_expr_nat_val(&mut self, cursor: &mut JsonCursor<'_>) -> Result<ExprId, KernelError> {
        /// Maximum allowed decimal digits for a `natVal` literal (aligned with `.kproof`
        /// `MAX_BIGNAT_BYTES = 65_536` ≈ 138,098 decimal digits) to prevent quadratic
        /// decimal-to-BigUint CPU/RAM DoS on untrusted inputs.
        const MAX_NAT_VAL_DIGITS: usize = 138_098;

        let s_ref = cursor.parse_str_into(&mut self.val_scratch)?;
        let s = s_ref.as_str(&self.val_scratch);
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(cursor.err(format!("invalid natVal decimal string '{s}'")));
        }
        if s.len() > 1 && s.as_bytes()[0] == b'0' {
            return Err(cursor.err(format!("invalid natVal leading zero in '{s}'")));
        }
        if s.len() > MAX_NAT_VAL_DIGITS {
            return Err(cursor.err(format!(
                "natVal length {} exceeds {MAX_NAT_VAL_DIGITS}-digit limit",
                s.len()
            )));
        }
        // Fast inline u64 path for <= 19 digits (always fits in u64) and 20-digit <= u64::MAX.
        if s.len() <= 19 {
            let mut v: u64 = 0;
            for &b in s.as_bytes() {
                v = v * 10 + (b - b'0') as u64;
            }
            return self.sink.push_nat_u64(v);
        }
        if s.len() == 20 {
            if let Ok(v) = s.parse::<u64>() {
                return self.sink.push_nat_u64(v);
            }
        }
        let big = BigUint::parse_bytes(s.as_bytes(), 10)
            .ok_or_else(|| cursor.err("failed to parse BigUint natVal"))?;
        self.sink.push_nat_big(&big)
    }

    fn parse_expr_byte_array_val(
        &mut self,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<ExprId, KernelError> {
        /// Maximum allowed hex character length for a `byteArrayVal` literal (32 MiB decoded).
        const MAX_BYTE_ARRAY_HEX_LEN: usize = 64 * 1024 * 1024;

        if self.format_version != Some(ExportVersion::V3_2_0) {
            return Err(cursor.err("byteArrayVal requires format version 3.2.0"));
        }
        let s_ref = cursor.parse_str_into(&mut self.val_scratch)?;
        let s = s_ref.as_str(&self.val_scratch);
        let raw = s.as_bytes();
        if (raw.len() & 1) != 0 {
            return Err(cursor.err("byteArrayVal hex string must have even length"));
        }
        if raw.len() > MAX_BYTE_ARRAY_HEX_LEN {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                format!(
                    "byteArrayVal hex length {} exceeds {MAX_BYTE_ARRAY_HEX_LEN}-char limit",
                    raw.len()
                ),
            ));
        }
        #[inline]
        fn lower_hex_nibble(b: u8) -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                _ => None,
            }
        }
        let mut out = Vec::with_capacity(raw.len() / 2);
        let mut i = 0usize;
        while i < raw.len() {
            let Some(hi) = lower_hex_nibble(raw[i]) else {
                return Err(cursor.err("byteArrayVal must be lowercase hex (0-9, a-f)"));
            };
            let Some(lo) = lower_hex_nibble(raw[i + 1]) else {
                return Err(cursor.err("byteArrayVal must be lowercase hex (0-9, a-f)"));
            };
            out.push((hi << 4) | lo);
            i += 2;
        }
        self.sink.push_bytes(&out)
    }

    fn parse_expr_mdata(&mut self, cursor: &mut JsonCursor<'_>) -> Result<ExprId, KernelError> {
        let mut expr_ext: Option<u64> = None;
        let mut has_data = false;
        let val_scratch = &mut self.val_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "expr" => set_once(&mut expr_ext, c.parse_u64()?, "expr", c),
            "data" => {
                if has_data {
                    return Err(c.err("duplicate field 'data'"));
                }
                has_data = true;
                c.skip_value(val_scratch)
            }
            other => Err(c.err(format!("unknown field '{other}' in expr.mdata"))),
        })?;

        if !has_data {
            return Err(cursor.err("missing required field 'data' in expr.mdata"));
        }
        let inner = self.get_expr(require(expr_ext, "expr", cursor)?, cursor.line_no)?;
        self.sink.push_mdata(inner)
    }

    // -------------------------------------------------------------------------
    // Meta & Declaration Parsers
    // -------------------------------------------------------------------------

    fn parse_meta(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut version: Option<Box<str>> = None;
        let mut seen_meta_keys: FxHashSet<Box<str>> = FxHashSet::default();
        let val_scratch = &mut self.val_scratch;
        let mut inner_key_scratch = String::new();

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| {
            if !seen_meta_keys.insert(k.into()) {
                return Err(c.err(format!("duplicate field '{k}' in meta")));
            }
            match k {
                "format" => {
                    let mut seen_format_keys: FxHashSet<Box<str>> = FxHashSet::default();
                    c.for_each_object_field(&mut inner_key_scratch, |c2, k2| {
                        if !seen_format_keys.insert(k2.into()) {
                            return Err(c2.err(format!("duplicate field '{k2}' in meta.format")));
                        }
                        match k2 {
                            "version" => {
                                let s_ref = c2.parse_str_into(val_scratch)?;
                                version = Some(s_ref.as_str(val_scratch).into());
                                Ok(())
                            }
                            _ => c2.skip_value(val_scratch),
                        }
                    })
                }
                _ => c.skip_value(val_scratch),
            }
        })?;

        if let Some(ver) = version {
            match ExportVersion::parse(ver.as_ref()) {
                Some(parsed @ (ExportVersion::V3_1_0 | ExportVersion::V3_2_0)) => {
                    if let Some(prev) = self.format_version {
                        if prev != parsed {
                            return Err(cursor.err(format!(
                                "conflicting NDJSON format version '{ver}' (previously '{}')",
                                prev.as_str()
                            )));
                        }
                    }
                    self.format_version = Some(parsed);
                    self.sink.set_format_version(ver);
                }
                None => {
                    return Err(KernelError::new(
                        "UNSUPPORTED_FORMAT",
                        format!(
                            "unsupported NDJSON format version '{ver}', expected '3.1.0' or '3.2.0'"
                        ),
                    ));
                }
            }
        } else if self.require_meta_first {
            return Err(cursor.err("missing required field 'meta.format.version'"));
        }
        Ok(())
    }

    fn parse_name_array(
        name_map: &IdMap,
        names_scratch: &mut Vec<NameId>,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<Box<[NameId]>, KernelError> {
        names_scratch.clear();
        let line_no = cursor.line_no;
        cursor.for_each_array_elem(|c| {
            let ext = c.parse_u64()?;
            let id = name_map.get(ext, line_no)?;
            names_scratch.push(NameId(id));
            Ok(())
        })?;
        Ok(names_scratch.as_slice().into())
    }

    fn parse_hints(
        val_scratch: &mut String,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<ReducibilityHints, KernelError> {
        cursor.skip_ws();
        match cursor.peek() {
            Some(b'"') => {
                let s_ref = cursor.parse_str_into(val_scratch)?;
                match s_ref.as_str(val_scratch) {
                    "opaque" => Ok(ReducibilityHints::Opaque),
                    "abbrev" => Ok(ReducibilityHints::Abbrev),
                    other => Err(cursor.err(format!("invalid hints string '{other}'"))),
                }
            }
            Some(b'{') => {
                let mut reg: Option<u32> = None;
                let mut hint_key_scratch = String::new();
                cursor.for_each_object_field(&mut hint_key_scratch, |c, k| match k {
                    "regular" => set_once(&mut reg, c.parse_u32()?, "regular", c),
                    other => Err(c.err(format!("unknown field '{other}' in hints object"))),
                })?;
                Ok(ReducibilityHints::Regular(require(reg, "regular", cursor)?))
            }
            _ => Err(cursor.err("invalid reducibility hints")),
        }
    }

    fn parse_safety(s: &str, cursor: &JsonCursor<'_>) -> Result<DefinitionSafety, KernelError> {
        match s {
            "unsafe" => Ok(DefinitionSafety::Unsafe),
            "safe" => Ok(DefinitionSafety::Safe),
            "partial" => Ok(DefinitionSafety::Partial),
            _ => Err(cursor.err(format!("invalid definition safety '{s}'"))),
        }
    }

    fn parse_quot_kind(s: &str, cursor: &JsonCursor<'_>) -> Result<QuotKind, KernelError> {
        match s {
            "type" => Ok(QuotKind::Type),
            "ctor" => Ok(QuotKind::Ctor),
            "lift" => Ok(QuotKind::Lift),
            "ind" => Ok(QuotKind::Ind),
            _ => Err(cursor.err(format!("invalid quot kind '{s}'"))),
        }
    }

    fn parse_axiom(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut is_unsafe: Option<bool> = None;
        let name_map = &self.name_map;
        let names_scratch = &mut self.names_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "isUnsafe" => set_once(&mut is_unsafe, c.parse_bool()?, "isUnsafe", c),
            other => Err(c.err(format!("unknown field '{other}' in axiom"))),
        })?;

        let line_no = cursor.line_no;
        let name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let lp = require(level_params, "levelParams", cursor)?;
        let ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let is_unsafe = require(is_unsafe, "isUnsafe", cursor)?;
        self.sink.push_axiom(name, &lp, ty, is_unsafe);
        Ok(())
    }

    fn parse_def(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut val_ext: Option<u64> = None;
        let mut hints: Option<ReducibilityHints> = None;
        let mut safety: Option<DefinitionSafety> = None;
        let mut all: Option<Box<[NameId]>> = None;
        let name_map = &self.name_map;
        let names_scratch = &mut self.names_scratch;
        let val_scratch = &mut self.val_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "value" => set_once(&mut val_ext, c.parse_u64()?, "value", c),
            "hints" => {
                let h = Self::parse_hints(val_scratch, c)?;
                set_once(&mut hints, h, "hints", c)
            }
            "safety" => {
                let s_ref = c.parse_str_into(val_scratch)?;
                let sf = Self::parse_safety(s_ref.as_str(val_scratch), c)?;
                set_once(&mut safety, sf, "safety", c)
            }
            "all" => {
                let a = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut all, a, "all", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in def"))),
        })?;

        let line_no = cursor.line_no;
        let name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let lp = require(level_params, "levelParams", cursor)?;
        let ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let val = self.get_expr(require(val_ext, "value", cursor)?, line_no)?;
        let hints = require(hints, "hints", cursor)?;
        let safety = require(safety, "safety", cursor)?;
        let all = require(all, "all", cursor)?;
        self.sink.push_def(name, &lp, ty, val, hints, safety, &all);
        Ok(())
    }

    fn parse_thm(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut val_ext: Option<u64> = None;
        let mut all: Option<Box<[NameId]>> = None;
        let name_map = &self.name_map;
        let names_scratch = &mut self.names_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "value" => set_once(&mut val_ext, c.parse_u64()?, "value", c),
            "all" => {
                let a = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut all, a, "all", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in thm"))),
        })?;

        let line_no = cursor.line_no;
        let name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let lp = require(level_params, "levelParams", cursor)?;
        let ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let val = self.get_expr(require(val_ext, "value", cursor)?, line_no)?;
        let all = require(all, "all", cursor)?;
        self.sink.push_thm(name, &lp, ty, val, &all);
        Ok(())
    }

    fn parse_opaque(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut val_ext: Option<u64> = None;
        let mut is_unsafe: Option<bool> = None;
        let mut all: Option<Box<[NameId]>> = None;
        let name_map = &self.name_map;
        let names_scratch = &mut self.names_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "value" => set_once(&mut val_ext, c.parse_u64()?, "value", c),
            "isUnsafe" => set_once(&mut is_unsafe, c.parse_bool()?, "isUnsafe", c),
            "all" => {
                let a = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut all, a, "all", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in opaque"))),
        })?;

        let line_no = cursor.line_no;
        let name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let lp = require(level_params, "levelParams", cursor)?;
        let ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let val = self.get_expr(require(val_ext, "value", cursor)?, line_no)?;
        let is_unsafe = require(is_unsafe, "isUnsafe", cursor)?;
        let all = require(all, "all", cursor)?;
        self.sink.push_opaque(name, &lp, ty, val, is_unsafe, &all);
        Ok(())
    }

    fn parse_quot(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut kind: Option<QuotKind> = None;
        let name_map = &self.name_map;
        let names_scratch = &mut self.names_scratch;
        let val_scratch = &mut self.val_scratch;

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "kind" => {
                let s_ref = c.parse_str_into(val_scratch)?;
                let qk = Self::parse_quot_kind(s_ref.as_str(val_scratch), c)?;
                set_once(&mut kind, qk, "kind", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in quot"))),
        })?;

        let line_no = cursor.line_no;
        let name = self.get_name(require(name_ext, "name", cursor)?, line_no)?;
        let lp = require(level_params, "levelParams", cursor)?;
        let ty = self.get_expr(require(type_ext, "type", cursor)?, line_no)?;
        let kind = require(kind, "kind", cursor)?;
        self.sink.push_quot(name, &lp, ty, kind);
        Ok(())
    }

    fn parse_inductive(&mut self, cursor: &mut JsonCursor<'_>) -> Result<(), KernelError> {
        let mut types: Option<(Vec<InductiveInfo>, Vec<u8>)> = None;
        let mut ctors: Option<Vec<ConstructorInfo>> = None;
        let mut recs: Option<Vec<RecursorInfo>> = None;

        let version = self.format_version.unwrap_or(ExportVersion::V3_1_0);
        let name_map = &self.name_map;
        let expr_map = &self.expr_map;
        let names_scratch = &mut self.names_scratch;
        let mut elem_key_scratch = String::new();
        let mut rule_key_scratch = String::new();

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "types" => {
                let mut list = Vec::new();
                let mut flags_list = Vec::new();
                c.for_each_array_elem(|c2| {
                    let (info, v320_flags) = Self::parse_induct_info(
                        version,
                        name_map,
                        expr_map,
                        names_scratch,
                        &mut elem_key_scratch,
                        c2,
                    )?;
                    list.push(info);
                    flags_list.push(v320_flags);
                    Ok(())
                })?;
                set_once(&mut types, (list, flags_list), "types", c)
            }
            "ctors" => {
                let mut list = Vec::new();
                c.for_each_array_elem(|c2| {
                    let info = Self::parse_ctor_info(
                        name_map,
                        expr_map,
                        names_scratch,
                        &mut elem_key_scratch,
                        c2,
                    )?;
                    list.push(info);
                    Ok(())
                })?;
                set_once(&mut ctors, list, "ctors", c)
            }
            "recs" => {
                let mut list = Vec::new();
                c.for_each_array_elem(|c2| {
                    let info = Self::parse_rec_info(
                        name_map,
                        expr_map,
                        names_scratch,
                        &mut elem_key_scratch,
                        &mut rule_key_scratch,
                        c2,
                    )?;
                    list.push(info);
                    Ok(())
                })?;
                set_once(&mut recs, list, "recs", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in inductive"))),
        })?;

        let (types, type_flags) = require(types, "types", cursor)?;
        let ctors = require(ctors, "ctors", cursor)?;
        let recs = require(recs, "recs", cursor)?;
        self.sink
            .push_inductive_block(types, &type_flags, ctors, recs);
        Ok(())
    }

    fn parse_induct_info(
        version: ExportVersion,
        name_map: &IdMap,
        expr_map: &ExprIdMap,
        names_scratch: &mut Vec<NameId>,
        key_scratch: &mut String,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<(InductiveInfo, u8), KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut num_params: Option<u32> = None;
        let mut num_indices: Option<u32> = None;
        let mut all: Option<Box<[NameId]>> = None;
        let mut ctors: Option<Box<[NameId]>> = None;
        let mut num_nested: Option<u32> = None;
        let mut is_rec: Option<bool> = None;
        let mut is_unsafe: Option<bool> = None;
        let mut is_reflexive: Option<bool> = None;
        let mut is_impredicative: Option<bool> = None;
        let mut is_k: Option<bool> = None;
        let mut has_projections: Option<bool> = None;
        let mut has_eta: Option<bool> = None;
        let mut has_large_elim: Option<bool> = None;

        cursor.for_each_object_field(key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "numParams" => set_once(&mut num_params, c.parse_u32()?, "numParams", c),
            "numIndices" => set_once(&mut num_indices, c.parse_u32()?, "numIndices", c),
            "all" => {
                let a = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut all, a, "all", c)
            }
            "ctors" => {
                let cs = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut ctors, cs, "ctors", c)
            }
            "numNested" => set_once(&mut num_nested, c.parse_u32()?, "numNested", c),
            "isRec" => set_once(&mut is_rec, c.parse_bool()?, "isRec", c),
            "isUnsafe" => set_once(&mut is_unsafe, c.parse_bool()?, "isUnsafe", c),
            "isReflexive" => {
                if version == ExportVersion::V3_2_0 {
                    return Err(c.err("unexpected field 'isReflexive' in format 3.2.0 inductive"));
                }
                set_once(&mut is_reflexive, c.parse_bool()?, "isReflexive", c)
            }
            "isImpredicative" => {
                let b = c.parse_bool()?;
                if version != ExportVersion::V3_2_0 {
                    return Err(KernelError::new(
                        "UNSUPPORTED_FORMAT",
                        format!(
                            "line {}: inductive flag 'isImpredicative' requires format 3.2.0",
                            c.line_no
                        ),
                    ));
                }
                set_once(&mut is_impredicative, b, "isImpredicative", c)
            }
            "isK" => {
                let b = c.parse_bool()?;
                if version != ExportVersion::V3_2_0 {
                    return Err(KernelError::new(
                        "UNSUPPORTED_FORMAT",
                        format!(
                            "line {}: unsupported future inductive flag 'isK'",
                            c.line_no
                        ),
                    ));
                }
                set_once(&mut is_k, b, "isK", c)
            }
            "hasProjections" => {
                let b = c.parse_bool()?;
                if version != ExportVersion::V3_2_0 {
                    return Err(KernelError::new(
                        "UNSUPPORTED_FORMAT",
                        format!(
                            "line {}: inductive flag 'hasProjections' requires format 3.2.0",
                            c.line_no
                        ),
                    ));
                }
                set_once(&mut has_projections, b, "hasProjections", c)
            }
            "hasEta" => {
                let b = c.parse_bool()?;
                if version != ExportVersion::V3_2_0 {
                    return Err(KernelError::new(
                        "UNSUPPORTED_FORMAT",
                        format!(
                            "line {}: inductive flag 'hasEta' requires format 3.2.0",
                            c.line_no
                        ),
                    ));
                }
                set_once(&mut has_eta, b, "hasEta", c)
            }
            "hasLargeElim" => {
                let b = c.parse_bool()?;
                if version != ExportVersion::V3_2_0 {
                    return Err(KernelError::new(
                        "UNSUPPORTED_FORMAT",
                        format!(
                            "line {}: inductive flag 'hasLargeElim' requires format 3.2.0",
                            c.line_no
                        ),
                    ));
                }
                set_once(&mut has_large_elim, b, "hasLargeElim", c)
            }
            other => Err(c.err(format!("unknown field '{other}' in inductive.types[]"))),
        })?;

        let line_no = cursor.line_no;
        let (is_reflexive_val, v320_flags) = if version == ExportVersion::V3_2_0 {
            let mut flags = ind_flags::HAS_EXPLICIT_V320;
            if require(is_impredicative, "isImpredicative", cursor)? {
                flags |= ind_flags::IS_IMPREDICATIVE;
            }
            if require(is_k, "isK", cursor)? {
                flags |= ind_flags::IS_K;
            }
            if require(has_projections, "hasProjections", cursor)? {
                flags |= ind_flags::HAS_PROJECTIONS;
            }
            if require(has_eta, "hasEta", cursor)? {
                flags |= ind_flags::HAS_ETA;
            }
            if require(has_large_elim, "hasLargeElim", cursor)? {
                flags |= ind_flags::HAS_LARGE_ELIM;
            }
            (false, flags)
        } else {
            (require(is_reflexive, "isReflexive", cursor)?, 0u8)
        };
        Ok((
            InductiveInfo {
                name: NameId(name_map.get(require(name_ext, "name", cursor)?, line_no)?),
                level_params: require(level_params, "levelParams", cursor)?,
                ty: ExprId(expr_map.get(require(type_ext, "type", cursor)?, line_no)?),
                num_params: require(num_params, "numParams", cursor)?,
                num_indices: require(num_indices, "numIndices", cursor)?,
                all: require(all, "all", cursor)?,
                ctors: require(ctors, "ctors", cursor)?,
                num_nested: require(num_nested, "numNested", cursor)?,
                is_rec: require(is_rec, "isRec", cursor)?,
                is_unsafe: require(is_unsafe, "isUnsafe", cursor)?,
                is_reflexive: is_reflexive_val,
            },
            v320_flags,
        ))
    }

    fn parse_ctor_info(
        name_map: &IdMap,
        expr_map: &ExprIdMap,
        names_scratch: &mut Vec<NameId>,
        key_scratch: &mut String,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<ConstructorInfo, KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut induct_ext: Option<u64> = None;
        let mut cidx: Option<u32> = None;
        let mut num_params: Option<u32> = None;
        let mut num_fields: Option<u32> = None;
        let mut is_unsafe: Option<bool> = None;

        cursor.for_each_object_field(key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "induct" => set_once(&mut induct_ext, c.parse_u64()?, "induct", c),
            "cidx" => set_once(&mut cidx, c.parse_u32()?, "cidx", c),
            "numParams" => set_once(&mut num_params, c.parse_u32()?, "numParams", c),
            "numFields" => set_once(&mut num_fields, c.parse_u32()?, "numFields", c),
            "isUnsafe" => set_once(&mut is_unsafe, c.parse_bool()?, "isUnsafe", c),
            other => Err(c.err(format!("unknown field '{other}' in inductive.ctors[]"))),
        })?;

        let line_no = cursor.line_no;
        Ok(ConstructorInfo {
            name: NameId(name_map.get(require(name_ext, "name", cursor)?, line_no)?),
            level_params: require(level_params, "levelParams", cursor)?,
            ty: ExprId(expr_map.get(require(type_ext, "type", cursor)?, line_no)?),
            indep_ind: NameId(name_map.get(require(induct_ext, "induct", cursor)?, line_no)?),
            cidx: require(cidx, "cidx", cursor)?,
            num_params: require(num_params, "numParams", cursor)?,
            num_fields: require(num_fields, "numFields", cursor)?,
            is_unsafe: require(is_unsafe, "isUnsafe", cursor)?,
        })
    }

    fn parse_rec_info(
        name_map: &IdMap,
        expr_map: &ExprIdMap,
        names_scratch: &mut Vec<NameId>,
        key_scratch: &mut String,
        rule_key_scratch: &mut String,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<RecursorInfo, KernelError> {
        let mut name_ext: Option<u64> = None;
        let mut level_params: Option<Box<[NameId]>> = None;
        let mut type_ext: Option<u64> = None;
        let mut all: Option<Box<[NameId]>> = None;
        let mut num_params: Option<u32> = None;
        let mut num_indices: Option<u32> = None;
        let mut num_motives: Option<u32> = None;
        let mut num_minors: Option<u32> = None;
        let mut rules: Option<Box<[RecursorRule]>> = None;
        let mut k_flag: Option<bool> = None;
        let mut is_unsafe: Option<bool> = None;

        cursor.for_each_object_field(key_scratch, |c, k| match k {
            "name" => set_once(&mut name_ext, c.parse_u64()?, "name", c),
            "levelParams" => {
                let lp = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut level_params, lp, "levelParams", c)
            }
            "type" => set_once(&mut type_ext, c.parse_u64()?, "type", c),
            "all" => {
                let a = Self::parse_name_array(name_map, names_scratch, c)?;
                set_once(&mut all, a, "all", c)
            }
            "numParams" => set_once(&mut num_params, c.parse_u32()?, "numParams", c),
            "numIndices" => set_once(&mut num_indices, c.parse_u32()?, "numIndices", c),
            "numMotives" => set_once(&mut num_motives, c.parse_u32()?, "numMotives", c),
            "numMinors" => set_once(&mut num_minors, c.parse_u32()?, "numMinors", c),
            "rules" => {
                let mut list = Vec::new();
                c.for_each_array_elem(|c2| {
                    let rule = Self::parse_rec_rule(name_map, expr_map, rule_key_scratch, c2)?;
                    list.push(rule);
                    Ok(())
                })?;
                set_once(&mut rules, list.into_boxed_slice(), "rules", c)
            }
            "k" => set_once(&mut k_flag, c.parse_bool()?, "k", c),
            "isUnsafe" => set_once(&mut is_unsafe, c.parse_bool()?, "isUnsafe", c),
            other => Err(c.err(format!("unknown field '{other}' in inductive.recs[]"))),
        })?;

        let line_no = cursor.line_no;
        Ok(RecursorInfo {
            name: NameId(name_map.get(require(name_ext, "name", cursor)?, line_no)?),
            level_params: require(level_params, "levelParams", cursor)?,
            ty: ExprId(expr_map.get(require(type_ext, "type", cursor)?, line_no)?),
            all: require(all, "all", cursor)?,
            num_params: require(num_params, "numParams", cursor)?,
            num_indices: require(num_indices, "numIndices", cursor)?,
            num_motives: require(num_motives, "numMotives", cursor)?,
            num_minors: require(num_minors, "numMinors", cursor)?,
            rules: require(rules, "rules", cursor)?,
            k: require(k_flag, "k", cursor)?,
            is_unsafe: require(is_unsafe, "isUnsafe", cursor)?,
        })
    }

    fn parse_rec_rule(
        name_map: &IdMap,
        expr_map: &ExprIdMap,
        key_scratch: &mut String,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<RecursorRule, KernelError> {
        let mut ctor_ext: Option<u64> = None;
        let mut nfields: Option<u32> = None;
        let mut rhs_ext: Option<u64> = None;

        cursor.for_each_object_field(key_scratch, |c, k| match k {
            "ctor" => set_once(&mut ctor_ext, c.parse_u64()?, "ctor", c),
            "nfields" => set_once(&mut nfields, c.parse_u32()?, "nfields", c),
            "rhs" => set_once(&mut rhs_ext, c.parse_u64()?, "rhs", c),
            other => Err(c.err(format!("unknown field '{other}' in rec rule"))),
        })?;

        let line_no = cursor.line_no;
        Ok(RecursorRule {
            ctor: NameId(name_map.get(require(ctor_ext, "ctor", cursor)?, line_no)?),
            nfields: require(nfields, "nfields", cursor)?,
            rhs: ExprId(expr_map.get(require(rhs_ext, "rhs", cursor)?, line_no)?),
        })
    }
}
