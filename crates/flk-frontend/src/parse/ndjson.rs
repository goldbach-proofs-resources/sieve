//! Zero-copy streaming `lean4export` v3.1.0 NDJSON parser (Role 1 Exclusive Territory).
//!
//! FORBIDDEN: `serde` / `serde_json`!
//! Uses `memchr` line splitting + quote/escape scanning and a handwritten byte-slice
//! state machine with reusable scratch buffers. Supports arbitrary JSON key ordering,
//! full RFC 8259 UTF-8 / `\uXXXX` surrogate-pair escapes, arbitrary-precision `natVal`,
//! and out-of-order or sparse external IDs.

use crate::arena::intern::GlobalArena;
use crate::kernel::{check_direct_program, CheckPolicy, DirectProgram, DirectProgramBuilder};
use crate::types::*;
use memchr::{memchr, memchr2, memrchr};
use num_bigint::BigUint;
use rustc_hash::{FxHashMap, FxHashSet};

const UNSET_ID: u32 = u32::MAX;
const DENSE_ID_LIMIT: usize = 1 << 27; // 134M dense entries max (~512 MB)
const MAX_DENSE_GAP: usize = 65_536;
const MAX_SKIP_DEPTH: usize = 1024;
const DEFAULT_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024; // 4 MiB
/// Maximum single NDJSON line length allowed by the streaming parser (64 MiB).
pub const DEFAULT_MAX_NDJSON_LINE_BYTES: usize = 64 * 1024 * 1024;

/// Hybrid external-ID (`u64`) -> internal arena ID (`u32`) mapper.
///
/// Sequential / dense / mildly-gapped IDs hit a flat `Vec<u32>` at array-index speed;
/// huge sparse external IDs fall back to `FxHashMap` without risking OOM.
struct IdMap {
    dense: Vec<u32>,
    sparse: FxHashMap<u64, u32>,
    count: usize,
    kind: &'static str,
}

impl IdMap {
    fn new(kind: &'static str, initial_cap: usize, pre_zero: Option<u32>) -> Self {
        let mut dense = Vec::new();
        let min_cap = usize::from(pre_zero.is_some());
        if dense.try_reserve(initial_cap.max(min_cap)).is_err() {
            dense.reserve(min_cap);
        }
        let mut count = 0;
        if let Some(z) = pre_zero {
            dense.push(z);
            count = 1;
        }
        Self {
            dense,
            sparse: FxHashMap::default(),
            count,
            kind,
        }
    }

    #[inline(always)]
    fn get_dense(&self, ext: u64) -> Option<u32> {
        if ext < self.dense.len() as u64 {
            let v = self.dense[ext as usize];
            if v != UNSET_ID {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn get(&self, ext: u64, line_no: usize) -> Result<u32, KernelError> {
        if ext < self.dense.len() as u64 {
            let v = self.dense[ext as usize];
            if v != UNSET_ID {
                return Ok(v);
            }
        }
        if !self.sparse.is_empty() {
            if let Some(&v) = self.sparse.get(&ext) {
                return Ok(v);
            }
        }
        Err(KernelError::new(
            "PARSE_ERROR",
            format!("line {line_no}: undefined {} id {ext}", self.kind),
        ))
    }

    #[cold]
    fn duplicate_err(&self, ext: u64, line_no: usize) -> KernelError {
        KernelError::new(
            "PARSE_ERROR",
            format!("line {line_no}: duplicate {} id {ext}", self.kind),
        )
    }

    fn init_dense_identity(&mut self, len: usize) {
        debug_assert!(self.dense.is_empty() && self.sparse.is_empty());
        self.dense.reserve(len);
        self.dense.extend(0..len as u32);
        self.count = len;
    }

    #[inline]
    fn set(&mut self, ext: u64, internal: u32, line_no: usize) -> Result<(), KernelError> {
        if ext < DENSE_ID_LIMIT as u64 {
            let idx = ext as usize;
            if idx == self.dense.len() {
                if !self.sparse.is_empty() && self.sparse.contains_key(&ext) {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense.push(internal);
                self.count += 1;
                return Ok(());
            }
            if idx < self.dense.len() {
                if self.dense[idx] != UNSET_ID
                    || (!self.sparse.is_empty() && self.sparse.contains_key(&ext))
                {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense[idx] = internal;
                self.count += 1;
                return Ok(());
            }
            let max_dense_idx = (self.count + 4096).saturating_mul(8);
            if idx - self.dense.len() <= MAX_DENSE_GAP && idx < max_dense_idx {
                if !self.sparse.is_empty() && self.sparse.contains_key(&ext) {
                    return Err(self.duplicate_err(ext, line_no));
                }
                self.dense.resize(idx + 1, UNSET_ID);
                self.dense[idx] = internal;
                self.count += 1;
                return Ok(());
            }
        }
        if (ext < self.dense.len() as u64 && self.dense[ext as usize] != UNSET_ID)
            || self.sparse.insert(ext, internal).is_some()
        {
            return Err(self.duplicate_err(ext, line_no));
        }
        self.count += 1;
        Ok(())
    }
}

struct ExprIdMap {
    /// When `Some(n)`, external `ie` IDs `0..n` map identically to `ExprId(0..n)` with
    /// zero backing table allocation. Falls back lazily to `IdMap` on any gap/sparse ID.
    direct_len: Option<u32>,
    fallback: IdMap,
}

impl ExprIdMap {
    fn new() -> Self {
        Self {
            direct_len: Some(0),
            fallback: IdMap::new("expr", 0, None),
        }
    }

    #[inline(always)]
    fn get(&self, ext: u64, line_no: usize) -> Result<u32, KernelError> {
        if let Some(n) = self.direct_len {
            if ext < u64::from(n) {
                return Ok(ext as u32);
            }
            return Err(KernelError::new(
                "PARSE_ERROR",
                format!("line {line_no}: undefined expr id {ext}"),
            ));
        }
        self.fallback.get(ext, line_no)
    }

    #[inline(always)]
    fn set(&mut self, ext: u64, internal: u32, line_no: usize) -> Result<(), KernelError> {
        if let Some(n) = self.direct_len {
            if ext == u64::from(n) && internal == n {
                self.direct_len = Some(n + 1);
                return Ok(());
            }
            if ext < u64::from(n) {
                return Err(self.fallback.duplicate_err(ext, line_no));
            }
            self.fallback.init_dense_identity(n as usize);
            self.direct_len = None;
        }
        self.fallback.set(ext, internal, line_no)
    }
}

/// Zero-copy string reference avoiding borrow conflicts with reusable `val_scratch`.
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
/// line in JsonCursor, which handles other field orders, whitespace and escapes.
struct Compact<'a>(&'a [u8]);

impl<'a> Compact<'a> {
    #[inline]
    fn take(&mut self, literal: &[u8]) -> Option<()> {
        self.0 = self.0.strip_prefix(literal)?;
        Some(())
    }

    /// Called just after the opening quote. Leave escapes and invalid strings
    /// to JsonCursor, including a newline before the closing quote.
    #[inline]
    fn unescaped_str(&mut self) -> Option<&'a str> {
        let bytes = self.0;
        let fast_limit = bytes.len().min(32);
        let mut i = 0usize;
        while i < fast_limit {
            let b = bytes[i];
            if b == b'"' {
                let s = std::str::from_utf8(&bytes[..i]).ok()?;
                self.0 = &bytes[i + 1..];
                return Some(s);
            }
            if b < 0x20 || b == b'\\' {
                return None;
            }
            i += 1;
        }
        let tail = &bytes[i..];
        let rel = memchr2(b'"', b'\\', tail)?;
        if tail[rel] != b'"' || tail[..rel].iter().any(|&b| b < 0x20) {
            return None;
        }
        let end = i + rel;
        let s = std::str::from_utf8(&bytes[..end]).ok()?;
        self.0 = &bytes[end + 1..];
        Some(s)
    }

    /// Specialized SWAR 1..=9-digit decimal parser for dense internal `u32` IDs (`< 1_000_000_000`),
    /// covering the entire 28-bit expression/name ID space (`< 268_435_456`, including Mathlib's
    /// 9-digit `100M..107M` tail) without falling out of `fast_expr_run`.
    #[inline(always)]
    fn number_u32(&mut self) -> Option<u32> {
        let s = self.0;
        if s.len() >= 8 {
            // Subtracting `'0'` yields exact 0..=9 nibbles for valid digits; bytes < `'0'` set
            // bit 7 directly and bytes > `'9'` overflow bit 7 after `+ 0x76`. Little-endian
            // borrows only propagate upward, so bytes `0..n` remain exact before the left shift.
            let x = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
            let d = x.wrapping_sub(0x3030_3030_3030_3030);
            let d0 = d as u8;
            let bad = (d | d.wrapping_add(0x7676_7676_7676_7676)) & 0x8080_8080_8080_8080;
            let n = (bad.trailing_zeros() >> 3) as usize;
            if d0.wrapping_sub(1) >= 9 {
                if d0 == 0 && n == 1 {
                    self.0 = &s[1..];
                    return Some(0);
                }
                return None;
            }
            let v = d << ((8 - n) * 8);
            let v = (v.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
            let v = (v.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
            let mut value = (v as u32)
                .wrapping_mul(10_000)
                .wrapping_add((v >> 32) as u32);
            let mut used = n;
            if n == 8 {
                let d8 = s.get(8).copied().unwrap_or(0).wrapping_sub(b'0');
                if d8 <= 9 {
                    if s.get(9).is_some_and(u8::is_ascii_digit) {
                        return None;
                    }
                    value = value * 10 + u32::from(d8);
                    used = 9;
                }
            }
            self.0 = &s[used..];
            return Some(value);
        }
        u32::try_from(self.number()?).ok()
    }

    #[inline(always)]
    fn binder_u32(&mut self) -> Option<(BinderInfo, u32, u32, u32)> {
        self.take(br#"{"binderInfo":""#)?;
        let info = match *self.0.first()? {
            b'd' => {
                self.take(b"default")?;
                BinderInfo::Default
            }
            b's' => {
                self.take(b"strictImplicit")?;
                BinderInfo::StrictImplicit
            }
            b'i' => {
                if self.take(b"implicit").is_some() {
                    BinderInfo::Implicit
                } else {
                    self.take(b"instImplicit")?;
                    BinderInfo::InstImplicit
                }
            }
            _ => return None,
        };
        self.take(br#"","body":"#)?;
        let body = self.number_u32()?;
        self.take(br#","name":"#)?;
        let name = self.number_u32()?;
        self.take(br#","type":"#)?;
        let ty = self.number_u32()?;
        self.take(b"}")?;
        Some((info, body, name, ty))
    }

    #[inline(always)]
    fn number(&mut self) -> Option<u64> {
        let s = self.0;
        if s.len() >= 8 {
            // SWAR 8-digit decimal parser: checks and converts 1..=8 ASCII digits in one word.
            let x = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
            let bad = (x.wrapping_sub(0x3030_3030_3030_3030)
                | x.wrapping_add(0x4646_4646_4646_4646))
                & 0x8080_8080_8080_8080;
            let n = (bad.trailing_zeros() >> 3) as usize;
            if n == 0 || (n > 1 && s[0] == b'0') {
                return None;
            }
            let v = (x & 0x0f0f_0f0f_0f0f_0f0f) << ((8 - n) * 8);
            let v = (v.wrapping_mul(10) + (v >> 8)) & 0x00ff_00ff_00ff_00ff;
            let v = (v.wrapping_mul(100) + (v >> 16)) & 0x0000_ffff_0000_ffff;
            let mut value = u64::from(v as u32) * 10_000 + (v >> 32);
            let mut rest = &s[n..];
            if n == 8 && rest.first().is_some_and(u8::is_ascii_digit) {
                // Up to 19 total decimal digits always fit in u64; a 20th digit falls back
                // to `JsonCursor` for exact u64::MAX / overflow handling.
                let mut extra = 0usize;
                for &b in rest.iter().take(11) {
                    let d = b.wrapping_sub(b'0');
                    if d > 9 {
                        break;
                    }
                    value = value * 10 + u64::from(d);
                    extra += 1;
                }
                rest = &rest[extra..];
                if rest.first().is_some_and(u8::is_ascii_digit) {
                    return None;
                }
            }
            self.0 = rest;
            return Some(value);
        }
        let (&first, rest) = s.split_first()?;
        let mut value = u64::from(first.checked_sub(b'0')?);
        if value > 9 {
            return None;
        }
        self.0 = rest;
        if value == 0 {
            if rest.first().is_some_and(u8::is_ascii_digit) {
                return None;
            }
            return Some(0);
        }
        let mut digits = 0usize;
        for &b in rest {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            value = value * 10 + u64::from(d);
            digits += 1;
        }
        self.0 = &rest[digits..];
        Some(value)
    }

    fn binder(&mut self) -> Option<(BinderInfo, u64, u64, u64)> {
        self.take(br#"{"binderInfo":""#)?;
        let info = match self.0.first()? {
            b'd' => {
                self.take(b"default")?;
                BinderInfo::Default
            }
            b's' => {
                self.take(b"strictImplicit")?;
                BinderInfo::StrictImplicit
            }
            b'i' if self.0.starts_with(b"implicit") => {
                self.take(b"implicit")?;
                BinderInfo::Implicit
            }
            b'i' => {
                self.take(b"instImplicit")?;
                BinderInfo::InstImplicit
            }
            _ => return None,
        };
        self.take(br#"","body":"#)?;
        let body = self.number()?;
        self.take(br#","name":"#)?;
        let name = self.number()?;
        self.take(br#","type":"#)?;
        let ty = self.number()?;
        self.take(b"}")?;
        Some((info, body, name, ty))
    }

    #[inline]
    fn end(&mut self) -> Option<()> {
        // Match the usual two-byte suffix with a single prefix check.
        if self.take(b"}\n").is_some() || self.take(b"}\r\n").is_some() {
            return Some(());
        }
        (self.0.len() == 1).then_some(())?;
        self.take(b"}")
    }
}

/// Streaming NDJSON sink implemented by both `GlobalArena` (full cold metadata for
/// audits/receipts/builtins) and `DirectProgramBuilder` (zero-`GlobalArena` direct
/// decode into `OwnedProgram` + `DirectCold`).
trait NdjsonSink {
    fn set_format_version(&mut self, ver: Box<str>);
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError>;
    fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError>;
    fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError>;
    fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError>;
    fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError>;
    fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError>;
    fn push_const_0_fast(&mut self, name: u32) -> Option<u32>;
    fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32>;
    fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32>;
    fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError>;
    fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32>;
    fn push_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError>;
    fn push_lam_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32>;
    fn push_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError>;
    fn push_forall_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32>;
    fn push_let(
        &mut self,
        binder_name: NameId,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> Result<ExprId, KernelError>;
    fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError>;
    fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError>;
    fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError>;
    fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError>;
    fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError>;
    fn push_axiom(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, is_unsafe: bool);
    #[allow(clippy::too_many_arguments)]
    fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    );
    fn push_thm(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    );
    fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    );
    fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind);
    fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    );
}

impl NdjsonSink for GlobalArena {
    #[inline]
    fn set_format_version(&mut self, ver: Box<str>) {
        self.format_version = Some(ver);
    }

    #[inline]
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        Ok(GlobalArena::intern_name_str(self, parent, s))
    }

    #[inline]
    fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        Ok(GlobalArena::intern_name_num(self, parent, n))
    }

    #[inline]
    fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError> {
        Ok(GlobalArena::intern_level(self, node))
    }

    #[inline]
    fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_bvar(idx))
    }

    #[inline]
    fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_sort(level))
    }

    #[inline]
    fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_const(name, levels))
    }

    #[inline(always)]
    fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
        Some(self.push_uninterned_const(NameId(name), &[]).0)
    }

    #[inline(always)]
    fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
        Some(self.push_uninterned_const(NameId(name), &[LevelId(l0)]).0)
    }

    #[inline(always)]
    fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
        Some(
            self.push_uninterned_const(NameId(name), &[LevelId(l0), LevelId(l1)])
                .0,
        )
    }

    #[inline]
    fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_app(fn_id, arg_id))
    }

    #[inline(always)]
    fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
        Some(self.push_uninterned_app(ExprId(fn_id), ExprId(arg_id)).0)
    }

    #[inline]
    fn push_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_lam(binder_name, domain_ty, body, info))
    }

    #[inline(always)]
    fn push_lam_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32> {
        Some(
            self.push_uninterned_lam(binder_name, ExprId(domain_ty), ExprId(body), info)
                .0,
        )
    }

    #[inline]
    fn push_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_forall(binder_name, domain_ty, body, info))
    }

    #[inline(always)]
    fn push_forall_fast(
        &mut self,
        binder_name: NameId,
        domain_ty: u32,
        body: u32,
        info: BinderInfo,
    ) -> Option<u32> {
        Some(
            self.push_uninterned_forall(binder_name, ExprId(domain_ty), ExprId(body), info)
                .0,
        )
    }

    #[inline]
    fn push_let(
        &mut self,
        binder_name: NameId,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_let(binder_name, ty, val, body, non_dep))
    }

    #[inline]
    fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_nat_u64(v))
    }

    #[inline]
    fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_nat_big(v))
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_str(s))
    }

    #[inline]
    fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_proj(struct_name, field_idx, struct_expr))
    }

    #[inline]
    fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError> {
        Ok(self.push_uninterned_mdata(inner))
    }

    #[inline]
    fn push_axiom(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, is_unsafe: bool) {
        self.push_decl(Decl::Axiom {
            name,
            level_params: level_params.into(),
            ty,
            is_unsafe,
        });
    }

    #[inline]
    fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    ) {
        self.push_decl(Decl::Definition {
            name,
            level_params: level_params.into(),
            ty,
            val,
            hints,
            safety,
            all: all.into(),
        });
    }

    #[inline]
    fn push_thm(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    ) {
        self.push_decl(Decl::Theorem {
            name,
            level_params: level_params.into(),
            ty,
            val,
            all: all.into(),
        });
    }

    #[inline]
    fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    ) {
        self.push_decl(Decl::Opaque {
            name,
            level_params: level_params.into(),
            ty,
            val,
            is_unsafe,
            all: all.into(),
        });
    }

    #[inline]
    fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind) {
        self.push_decl(Decl::Quot {
            name,
            level_params: level_params.into(),
            ty,
            kind,
        });
    }

    #[inline]
    fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        GlobalArena::push_inductive_block(self, types, ctors, recs);
    }
}

impl NdjsonSink for DirectProgramBuilder {
    #[inline]
    fn set_format_version(&mut self, ver: Box<str>) {
        DirectProgramBuilder::set_format_version(self, ver);
    }

    #[inline]
    fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        DirectProgramBuilder::intern_name_str(self, parent, s)
    }

    #[inline]
    fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        DirectProgramBuilder::intern_name_num(self, parent, n)
    }

    #[inline]
    fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError> {
        DirectProgramBuilder::intern_level(self, node)
    }

    #[inline]
    fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_bvar(self, idx)
    }

    #[inline]
    fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_sort(self, level)
    }

    #[inline]
    fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_const(self, name, levels)
    }

    #[inline(always)]
    fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
        DirectProgramBuilder::push_const_0_fast(self, name)
    }

    #[inline(always)]
    fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
        DirectProgramBuilder::push_const_1_fast(self, name, l0)
    }

    #[inline(always)]
    fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
        DirectProgramBuilder::push_const_2_fast(self, name, l0, l1)
    }

    #[inline]
    fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_app(self, fn_id, arg_id)
    }

    #[inline(always)]
    fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
        DirectProgramBuilder::push_app_fast(self, fn_id, arg_id)
    }

    #[inline]
    fn push_lam(
        &mut self,
        _binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        _info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_lam(self, domain_ty, body)
    }

    #[inline(always)]
    fn push_lam_fast(
        &mut self,
        _binder_name: NameId,
        domain_ty: u32,
        body: u32,
        _info: BinderInfo,
    ) -> Option<u32> {
        DirectProgramBuilder::push_lam_fast(self, domain_ty, body)
    }

    #[inline]
    fn push_forall(
        &mut self,
        _binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        _info: BinderInfo,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_forall(self, domain_ty, body)
    }

    #[inline(always)]
    fn push_forall_fast(
        &mut self,
        _binder_name: NameId,
        domain_ty: u32,
        body: u32,
        _info: BinderInfo,
    ) -> Option<u32> {
        DirectProgramBuilder::push_forall_fast(self, domain_ty, body)
    }

    #[inline]
    fn push_let(
        &mut self,
        _binder_name: NameId,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
        _non_dep: bool,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_let(self, ty, val, body)
    }

    #[inline]
    fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_nat_u64(self, v)
    }

    #[inline]
    fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_nat_big(self, v)
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_str(self, s)
    }

    #[inline]
    fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_proj(self, struct_name, field_idx, struct_expr)
    }

    #[inline]
    fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError> {
        DirectProgramBuilder::push_mdata(self, inner)
    }

    #[inline]
    fn push_axiom(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, is_unsafe: bool) {
        DirectProgramBuilder::push_axiom(self, name, level_params, ty, is_unsafe);
    }

    #[inline]
    fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    ) {
        DirectProgramBuilder::push_def_with_all(
            self,
            name,
            level_params,
            ty,
            val,
            hints,
            safety,
            all,
        );
    }

    #[inline]
    fn push_thm(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    ) {
        DirectProgramBuilder::push_thm_with_all(self, name, level_params, ty, val, all);
    }

    #[inline]
    fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    ) {
        DirectProgramBuilder::push_opaque_with_all(
            self,
            name,
            level_params,
            ty,
            val,
            is_unsafe,
            all,
        );
    }

    #[inline]
    fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind) {
        DirectProgramBuilder::push_quot(self, name, level_params, ty, kind);
    }

    #[inline]
    fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        DirectProgramBuilder::push_inductive_block(self, types, ctors, recs);
    }
}

/// Persisted zero-mask incremental ASCII matcher for sequential `"ie":<cur>}\n` fields.
///
/// For all `cur >= 100_000` (`6..=10` digits, `tot = dlen + 2` in `8..=12`), the full
/// `"<cur>}\n"` suffix is covered with zero gaps by two overlapping unmasked loads
/// (`head4` at `0..4` and `tail8` at `tot-8..tot`), and 90% of increments execute as a
/// single `tail8 += 1u64 << 40` with zero multiplication or `memcmp` call.
#[derive(Clone, Copy)]
struct AsciiIe {
    val: u32,
    tot: u8,
    head4: u32,
    tail8: u64,
    buf: [u8; 12],
}

impl AsciiIe {
    fn new() -> Self {
        let mut s = Self {
            val: u32::MAX,
            tot: 0,
            head4: 0,
            tail8: 0,
            buf: [0u8; 12],
        };
        s.set(0);
        s
    }

    #[cold]
    #[inline(never)]
    fn set(&mut self, v: u32) {
        self.val = v;
        let mut x = v;
        let mut tmp = [0u8; 10];
        let mut pos = 10usize;
        loop {
            pos -= 1;
            tmp[pos] = b'0' + (x % 10) as u8;
            x /= 10;
            if x == 0 {
                break;
            }
        }
        let dlen = 10 - pos;
        self.buf[..dlen].copy_from_slice(&tmp[pos..10]);
        self.buf[dlen] = b'}';
        self.buf[dlen + 1] = b'\n';
        let tot = dlen + 2;
        self.tot = tot as u8;
        if tot >= 8 {
            self.head4 = u32::from_le_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]);
            let off = tot - 8;
            self.tail8 = u64::from_le_bytes([
                self.buf[off],
                self.buf[off + 1],
                self.buf[off + 2],
                self.buf[off + 3],
                self.buf[off + 4],
                self.buf[off + 5],
                self.buf[off + 6],
                self.buf[off + 7],
            ]);
        }
    }

    #[inline(always)]
    fn sync(&mut self, cur: u32) {
        if self.val != cur {
            self.set(cur);
        }
    }

    #[inline(always)]
    fn match_with_end<'b>(&self, s: &'b [u8]) -> Option<&'b [u8]> {
        let tot = self.tot as usize;
        if tot >= 8 {
            if s.len() >= tot {
                let off = tot - 8;
                let h = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let t = u64::from_le_bytes([
                    s[off],
                    s[off + 1],
                    s[off + 2],
                    s[off + 3],
                    s[off + 4],
                    s[off + 5],
                    s[off + 6],
                    s[off + 7],
                ]);
                if h == self.head4 && t == self.tail8 {
                    return Some(&s[tot..]);
                }
            }
            return None;
        }
        s.strip_prefix(&self.buf[..tot])
    }

    #[inline(always)]
    fn match_digits<'b>(&self, s: &'b [u8]) -> Option<&'b [u8]> {
        let tot = self.tot as usize;
        let dlen = tot - 2;
        if tot >= 8 {
            if s.len() >= tot {
                let off = tot - 8;
                let h = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                let t = u64::from_le_bytes([
                    s[off],
                    s[off + 1],
                    s[off + 2],
                    s[off + 3],
                    s[off + 4],
                    s[off + 5],
                    s[off + 6],
                    s[off + 7],
                ]);
                if h == self.head4 && ((t ^ self.tail8) << 16) == 0 {
                    return Some(&s[dlen..]);
                }
            }
            return None;
        }
        s.strip_prefix(&self.buf[..dlen])
    }

    #[inline(always)]
    fn inc(&mut self, next_val: u32) {
        if self.tot >= 8 && ((self.tail8 >> 40) as u8) < b'9' {
            self.tail8 += 1u64 << 40;
            self.val = next_val;
        } else {
            self.set(next_val);
        }
    }
}

struct NdjsonParser<S: NdjsonSink> {
    sink: S,
    prealloc_failed: bool,
    name_map: IdMap,
    level_map: IdMap,
    expr_map: ExprIdMap,
    ie_ascii: AsciiIe,
    key_scratch: String,
    val_scratch: String,
    levels_scratch: Vec<LevelId>,
    names_scratch: Vec<NameId>,
}

impl NdjsonParser<GlobalArena> {
    fn with_input_len(byte_len: usize) -> Self {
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
            && try_res(arena.expr_hot.try_reserve(est_exprs))
            && try_res(arena.expr_uses.try_reserve(est_exprs))
            && try_res(arena.cold_binders.try_reserve(est_exprs / 6))
            && try_res(arena.cold_levels.try_reserve(est_exprs / 12))
            && try_res(arena.decls.try_reserve(est_decls))
            && try_res(arena.decl_meta.try_reserve(est_decls))
            && try_res(arena.decl_by_name.try_reserve(est_decls));

        let (id_names, id_levels) = if prealloc_failed {
            (0, 0)
        } else {
            (est_names, est_levels)
        };
        Self::with_sink(arena, prealloc_failed, id_names, id_levels)
    }
}

impl NdjsonParser<DirectProgramBuilder> {
    fn with_input_len_direct(byte_len: usize, policy: CheckPolicy) -> Self {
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
        Self::with_sink(builder, prealloc_failed, id_names, id_levels)
    }
}

impl<S: NdjsonSink> NdjsonParser<S> {
    fn with_sink(sink: S, prealloc_failed: bool, est_names: usize, est_levels: usize) -> Self {
        Self {
            sink,
            prealloc_failed,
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

    /// Register-hoisted dense fast-path loop for consecutive canonical `app`, `const` (0/1/2
    /// universe args), `forallE`, and `ie+lam` lines (~96% of large `lean4export` v3.1.0 streams).
    /// Keeps `cur`, persisted `ie_ascii`, and `rest` in registers and updates `expr_map.direct_len`
    /// once per run.
    #[inline]
    fn fast_expr_run<'a>(&mut self, mut rest: &'a [u8]) -> (&'a [u8], usize) {
        let Some(mut cur) = self.expr_map.direct_len else {
            return (rest, 0);
        };
        let mut ie = self.ie_ascii;
        ie.sync(cur);
        let mut count = 0usize;
        while let Some(&b2) = rest.get(2) {
            match b2 {
                b'a' => {
                    let Some(after_pfx) = rest.strip_prefix(br#"{"app":{"arg":"#) else {
                        break;
                    };
                    let mut c = Compact(after_pfx);
                    let Some(arg) = c.number_u32() else { break };
                    if c.take(br#","fn":"#).is_none() {
                        break;
                    }
                    let Some(fun) = c.number_u32() else { break };
                    if c.take(br#"},"ie":"#).is_none() || fun >= cur || arg >= cur {
                        break;
                    }
                    let Some(after_line) = ie.match_with_end(c.0) else {
                        break;
                    };
                    let Some(pushed) = self.sink.push_app_fast(fun, arg) else {
                        break;
                    };
                    debug_assert_eq!(pushed, cur);
                    cur += 1;
                    ie.inc(cur);
                    count += 1;
                    rest = after_line;
                }
                b'c' => {
                    let Some(after_pfx) = rest.strip_prefix(br#"{"const":{"name":"#) else {
                        break;
                    };
                    let mut c = Compact(after_pfx);
                    let Some(name) = c.number_u32() else { break };
                    let Some(name_id) = self.name_map.get_dense(u64::from(name)) else {
                        break;
                    };
                    if c.take(br#","us":[]},"ie":"#).is_some() {
                        let Some(after_line) = ie.match_with_end(c.0) else {
                            break;
                        };
                        let Some(pushed) = self.sink.push_const_0_fast(name_id) else {
                            break;
                        };
                        debug_assert_eq!(pushed, cur);
                        cur += 1;
                        ie.inc(cur);
                        count += 1;
                        rest = after_line;
                    } else if c.take(br#","us":["#).is_some() {
                        let Some(u0) = c.number_u32() else { break };
                        if c.take(br#"]},"ie":"#).is_some() {
                            let Some(after_line) = ie.match_with_end(c.0) else {
                                break;
                            };
                            let Some(l0) = self.level_map.get_dense(u64::from(u0)) else {
                                break;
                            };
                            let Some(pushed) = self.sink.push_const_1_fast(name_id, l0) else {
                                break;
                            };
                            debug_assert_eq!(pushed, cur);
                            cur += 1;
                            ie.inc(cur);
                            count += 1;
                            rest = after_line;
                        } else if c.take(b",").is_some() {
                            let Some(u1) = c.number_u32() else { break };
                            if c.take(br#"]},"ie":"#).is_none() {
                                break;
                            }
                            let Some(after_line) = ie.match_with_end(c.0) else {
                                break;
                            };
                            let Some(l0) = self.level_map.get_dense(u64::from(u0)) else {
                                break;
                            };
                            let Some(l1) = self.level_map.get_dense(u64::from(u1)) else {
                                break;
                            };
                            let Some(pushed) = self.sink.push_const_2_fast(name_id, l0, l1) else {
                                break;
                            };
                            debug_assert_eq!(pushed, cur);
                            cur += 1;
                            ie.inc(cur);
                            count += 1;
                            rest = after_line;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                b'f' => {
                    let Some(after_pfx) = rest.strip_prefix(br#"{"forallE":"#) else {
                        break;
                    };
                    let mut c = Compact(after_pfx);
                    let Some((info, body, name, ty)) = c.binder_u32() else {
                        break;
                    };
                    if c.take(br#","ie":"#).is_none() || ty >= cur || body >= cur {
                        break;
                    }
                    let Some(after_line) = ie.match_with_end(c.0) else {
                        break;
                    };
                    let Some(name_id) = self.name_map.get_dense(u64::from(name)) else {
                        break;
                    };
                    let Some(pushed) = self.sink.push_forall_fast(NameId(name_id), ty, body, info)
                    else {
                        break;
                    };
                    debug_assert_eq!(pushed, cur);
                    cur += 1;
                    ie.inc(cur);
                    count += 1;
                    rest = after_line;
                }
                b'i' if rest.get(3) == Some(&b'e') => {
                    let Some(after_pfx) = rest.strip_prefix(br#"{"ie":"#) else {
                        break;
                    };
                    let Some(after_ie) = ie.match_digits(after_pfx) else {
                        break;
                    };
                    let mut c = Compact(after_ie);
                    if c.take(br#","lam":"#).is_none() {
                        break;
                    }
                    let Some((info, body, name, ty)) = c.binder_u32() else {
                        break;
                    };
                    if c.take(b"}\n").is_none() || ty >= cur || body >= cur {
                        break;
                    }
                    let Some(name_id) = self.name_map.get_dense(u64::from(name)) else {
                        break;
                    };
                    let Some(pushed) = self.sink.push_lam_fast(NameId(name_id), ty, body, info)
                    else {
                        break;
                    };
                    debug_assert_eq!(pushed, cur);
                    cur += 1;
                    ie.inc(cur);
                    count += 1;
                    rest = c.0;
                }
                _ => break,
            }
        }
        self.ie_ascii = ie;
        if count > 0 {
            self.expr_map.direct_len = Some(cur);
        }
        (rest, count)
    }

    #[inline(always)]
    fn get_name(&self, ext: u64, line_no: usize) -> Result<NameId, KernelError> {
        self.name_map.get(ext, line_no).map(NameId)
    }

    #[inline]
    fn get_level(&self, ext: u64, line_no: usize) -> Result<LevelId, KernelError> {
        self.level_map.get(ext, line_no).map(LevelId)
    }

    #[inline]
    fn get_expr(&self, ext: u64, line_no: usize) -> Result<ExprId, KernelError> {
        self.expr_map.get(ext, line_no).map(ExprId)
    }

    /// Consume exactly one compact record, including its terminator. Only
    /// scratch storage can change before the complete spelling is recognized.
    #[inline]
    fn compact_line<'a>(
        &mut self,
        input: &'a [u8],
        line: usize,
    ) -> Option<Result<&'a [u8], KernelError>> {
        let mut c = Compact(input);
        let (id, expr) = match input.get(2)? {
            b'a' => {
                c.take(br#"{"app":{"arg":"#)?;
                let arg = c.number()?;
                c.take(br#","fn":"#)?;
                let fun = c.number()?;
                c.take(br#"},"ie":"#)?;
                let id = c.number()?;
                c.end()?;
                let expr = self.get_expr(fun, line).and_then(|f| {
                    let a = self.get_expr(arg, line)?;
                    self.sink.push_app(f, a)
                });
                (id, expr)
            }
            b'c' => {
                c.take(br#"{"const":{"name":"#)?;
                let name = c.number()?;
                c.take(br#","us":["#)?;
                self.levels_scratch.clear();
                let mut first_err: Option<KernelError> = None;
                if !c.0.starts_with(b"]") {
                    loop {
                        let u = c.number()?;
                        if first_err.is_none() {
                            match self.get_level(u, line) {
                                Ok(level) => self.levels_scratch.push(level),
                                Err(e) => first_err = Some(e),
                            }
                        }
                        if c.take(b",").is_none() {
                            break;
                        }
                    }
                }
                c.take(br#"]},"ie":"#)?;
                let id = c.number()?;
                c.end()?;
                if let Some(e) = first_err {
                    return Some(Err(e));
                }
                (
                    id,
                    self.get_name(name, line)
                        .and_then(|n| self.sink.push_const(n, &self.levels_scratch)),
                )
            }
            b't' => {
                c.take(br#"{"thm":{"#)?;
                self.names_scratch.clear();
                let mut first_err: Option<KernelError> = None;
                let (name, ty, value, params_range, all_range) = if c.take(br#""all":["#).is_some()
                {
                    // Canonical `lean4export` v3.1.0 alphabetical key order:
                    // `{"thm":{"all":[...],"levelParams":[...],"name":N,"type":T,"value":V}}`
                    if !c.0.starts_with(b"]") {
                        loop {
                            let external = c.number()?;
                            if first_err.is_none() {
                                match self.get_name(external, line) {
                                    Ok(n) => self.names_scratch.push(n),
                                    Err(error) => first_err = Some(error),
                                }
                            }
                            if c.take(b",").is_none() {
                                break;
                            }
                        }
                    }
                    let all_end = self.names_scratch.len();
                    c.take(br#"],"levelParams":["#)?;
                    if !c.0.starts_with(b"]") {
                        loop {
                            let external = c.number()?;
                            if first_err.is_none() {
                                match self.get_name(external, line) {
                                    Ok(n) => self.names_scratch.push(n),
                                    Err(error) => first_err = Some(error),
                                }
                            }
                            if c.take(b",").is_none() {
                                break;
                            }
                        }
                    }
                    let params_end = self.names_scratch.len();
                    c.take(br#"],"name":"#)?;
                    let name = c.number()?;
                    c.take(br#","type":"#)?;
                    let ty = c.number()?;
                    c.take(br#","value":"#)?;
                    let value = c.number()?;
                    c.take(b"}")?;
                    c.end()?;
                    (name, ty, value, all_end..params_end, 0..all_end)
                } else {
                    // Legacy order: `{"thm":{"name":N,"levelParams":[...],"type":T,"value":V,"all":[...]}}`
                    c.take(br#""name":"#)?;
                    let name = c.number()?;
                    c.take(br#","levelParams":["#)?;
                    if !c.0.starts_with(b"]") {
                        loop {
                            let external = c.number()?;
                            if first_err.is_none() {
                                match self.get_name(external, line) {
                                    Ok(n) => self.names_scratch.push(n),
                                    Err(error) => first_err = Some(error),
                                }
                            }
                            if c.take(b",").is_none() {
                                break;
                            }
                        }
                    }
                    c.take(br#"],"type":"#)?;
                    let ty = c.number()?;
                    c.take(br#","value":"#)?;
                    let value = c.number()?;
                    c.take(br#","all":["#)?;
                    let params_end = self.names_scratch.len();
                    if !c.0.starts_with(b"]") {
                        loop {
                            let external = c.number()?;
                            if first_err.is_none() {
                                match self.get_name(external, line) {
                                    Ok(n) => self.names_scratch.push(n),
                                    Err(error) => first_err = Some(error),
                                }
                            }
                            if c.take(b",").is_none() {
                                break;
                            }
                        }
                    }
                    let all_end = self.names_scratch.len();
                    c.take(b"]}")?;
                    c.end()?;
                    (name, ty, value, 0..params_end, params_end..all_end)
                };
                if let Some(error) = first_err {
                    return Some(Err(error));
                }
                return Some((|| {
                    let name = self.get_name(name, line)?;
                    let ty = self.get_expr(ty, line)?;
                    let val = self.get_expr(value, line)?;
                    self.sink.push_thm(
                        name,
                        &self.names_scratch[params_range],
                        ty,
                        val,
                        &self.names_scratch[all_range],
                    );
                    Ok(c.0)
                })());
            }
            b'd' => {
                // Canonical `lean4export` v3.1.0 alphabetical key order:
                // `{"def":{"all":[...],"hints":...,"levelParams":[...],"name":N,"safety":...,"type":T,"value":V}}`
                c.take(br#"{"def":{"all":["#)?;
                self.names_scratch.clear();
                let mut first_err: Option<KernelError> = None;
                if !c.0.starts_with(b"]") {
                    loop {
                        let external = c.number()?;
                        if first_err.is_none() {
                            match self.get_name(external, line) {
                                Ok(n) => self.names_scratch.push(n),
                                Err(error) => first_err = Some(error),
                            }
                        }
                        if c.take(b",").is_none() {
                            break;
                        }
                    }
                }
                let all_end = self.names_scratch.len();
                c.take(br#"],"hints":"#)?;
                let hints = match c.0.first()? {
                    b'"' => {
                        if c.take(br#""abbrev""#).is_some() {
                            ReducibilityHints::Abbrev
                        } else if c.take(br#""opaque""#).is_some() {
                            ReducibilityHints::Opaque
                        } else {
                            return None;
                        }
                    }
                    b'{' => {
                        c.take(br#"{"regular":"#)?;
                        let h = u32::try_from(c.number()?).ok()?;
                        c.take(b"}")?;
                        ReducibilityHints::Regular(h)
                    }
                    _ => return None,
                };
                c.take(br#","levelParams":["#)?;
                if !c.0.starts_with(b"]") {
                    loop {
                        let external = c.number()?;
                        if first_err.is_none() {
                            match self.get_name(external, line) {
                                Ok(n) => self.names_scratch.push(n),
                                Err(error) => first_err = Some(error),
                            }
                        }
                        if c.take(b",").is_none() {
                            break;
                        }
                    }
                }
                c.take(br#"],"name":"#)?;
                let name = c.number()?;
                c.take(br#","safety":""#)?;
                let safety = match c.0.first()? {
                    b's' => {
                        c.take(br#"safe""#)?;
                        DefinitionSafety::Safe
                    }
                    b'u' => {
                        c.take(br#"unsafe""#)?;
                        DefinitionSafety::Unsafe
                    }
                    b'p' => {
                        c.take(br#"partial""#)?;
                        DefinitionSafety::Partial
                    }
                    _ => return None,
                };
                c.take(br#","type":"#)?;
                let ty = c.number()?;
                c.take(br#","value":"#)?;
                let value = c.number()?;
                c.take(b"}")?;
                c.end()?;
                if let Some(error) = first_err {
                    return Some(Err(error));
                }
                return Some((|| {
                    let name = self.get_name(name, line)?;
                    let ty = self.get_expr(ty, line)?;
                    let val = self.get_expr(value, line)?;
                    self.sink.push_def(
                        name,
                        &self.names_scratch[all_end..],
                        ty,
                        val,
                        hints,
                        safety,
                        &self.names_scratch[..all_end],
                    );
                    Ok(c.0)
                })());
            }
            b'f' => {
                c.take(br#"{"forallE":"#)?;
                let binder = c.binder()?;
                c.take(br#","ie":"#)?;
                let id = c.number()?;
                c.end()?;
                (id, self.compact_binder(binder, false, line))
            }
            b'b' => {
                c.take(br#"{"bvar":"#)?;
                let index = u32::try_from(c.number()?).ok()?;
                c.take(br#","ie":"#)?;
                let id = c.number()?;
                c.end()?;
                (id, self.sink.push_bvar(index))
            }
            b'i' => match input.get(3)? {
                b'e' => {
                    c.take(br#"{"ie":"#)?;
                    let id = c.number()?;
                    c.take(br#",""#)?;
                    match c.0.first()? {
                        b'l' if c.take(br#"lam":"#).is_some() => {
                            let binder = c.binder()?;
                            c.end()?;
                            (id, self.compact_binder(binder, true, line))
                        }
                        b'l' => {
                            c.take(br#"letE":{"body":"#)?;
                            let body = c.number()?;
                            c.take(br#","name":"#)?;
                            let name = c.number()?;
                            c.take(br#","nondep":"#)?;
                            let non_dep = if c.take(b"false").is_some() {
                                false
                            } else if c.take(b"true").is_some() {
                                true
                            } else {
                                return None;
                            };
                            c.take(br#","type":"#)?;
                            let ty = c.number()?;
                            c.take(br#","value":"#)?;
                            let value = c.number()?;
                            c.take(b"}")?;
                            c.end()?;
                            let expr = (|| {
                                let n = self.get_name(name, line)?;
                                let t = self.get_expr(ty, line)?;
                                let v = self.get_expr(value, line)?;
                                let b = self.get_expr(body, line)?;
                                self.sink.push_let(n, t, v, b, non_dep)
                            })();
                            (id, expr)
                        }
                        b'p' => {
                            c.take(br#"proj":{"idx":"#)?;
                            let field_idx = u32::try_from(c.number()?).ok()?;
                            c.take(br#","struct":"#)?;
                            let struct_expr = c.number()?;
                            c.take(br#","typeName":"#)?;
                            let type_name = c.number()?;
                            c.take(b"}")?;
                            c.end()?;
                            let expr = (|| {
                                let tn = self.get_name(type_name, line)?;
                                let se = self.get_expr(struct_expr, line)?;
                                self.sink.push_proj(tn, field_idx, se)
                            })();
                            (id, expr)
                        }
                        b'n' => {
                            c.take(br#"natVal":""#)?;
                            let v = c.number()?;
                            c.take(b"\"")?;
                            c.end()?;
                            (id, self.sink.push_nat_u64(v))
                        }
                        b's' if c.take(br#"strVal":""#).is_some() => {
                            let s = c.unescaped_str()?;
                            c.end()?;
                            (id, self.sink.push_str(s))
                        }
                        b's' => {
                            c.take(br#"sort":"#)?;
                            let u = c.number()?;
                            c.end()?;
                            (
                                id,
                                self.get_level(u, line).and_then(|l| self.sink.push_sort(l)),
                            )
                        }
                        _ => return None,
                    }
                }
                b'n' => {
                    c.take(br#"{"in":"#)?;
                    let id = c.number()?;
                    if c.take(br#","str":{"pre":"#).is_some() {
                        let pre = c.number()?;
                        c.take(br#","str":""#)?;
                        let name = c.unescaped_str()?;
                        c.take(b"}")?;
                        c.end()?;
                        return Some(self.get_name(pre, line).and_then(|parent| {
                            let name = self.sink.intern_name_str(parent, name)?;
                            self.name_map.set(id, name.0, line)?;
                            Ok(c.0)
                        }));
                    }
                    c.take(br#","num":{"i":"#)?;
                    let number = c.number()?;
                    c.take(br#","pre":"#)?;
                    let parent = c.number()?;
                    c.take(b"}")?;
                    c.end()?;
                    return Some(self.get_name(parent, line).and_then(|parent| {
                        let name = self.sink.intern_name_num(parent, number)?;
                        self.name_map.set(id, name.0, line)?;
                        Ok(c.0)
                    }));
                }
                b'l' => {
                    c.take(br#"{"il":"#)?;
                    let id = c.number()?;
                    c.take(br#",""#)?;
                    let level_res = match c.0.first()? {
                        b'm' => {
                            c.take(br#"max":["#)?;
                            let u = c.number()?;
                            c.take(b",")?;
                            let v = c.number()?;
                            c.take(b"]")?;
                            c.end()?;
                            (|| {
                                let lu = self.get_level(u, line)?;
                                let lv = self.get_level(v, line)?;
                                self.sink.intern_level(LevelNode::Max(lu, lv))
                            })()
                        }
                        b's' => {
                            c.take(br#"succ":"#)?;
                            let u = c.number()?;
                            c.end()?;
                            self.get_level(u, line)
                                .and_then(|lu| self.sink.intern_level(LevelNode::Succ(lu)))
                        }
                        b'i' => {
                            c.take(br#"imax":["#)?;
                            let u = c.number()?;
                            c.take(b",")?;
                            let v = c.number()?;
                            c.take(b"]")?;
                            c.end()?;
                            (|| {
                                let lu = self.get_level(u, line)?;
                                let lv = self.get_level(v, line)?;
                                self.sink.intern_level(LevelNode::IMax(lu, lv))
                            })()
                        }
                        b'p' => {
                            c.take(br#"param":"#)?;
                            let n = c.number()?;
                            c.end()?;
                            self.get_name(n, line)
                                .and_then(|ln| self.sink.intern_level(LevelNode::Param(ln)))
                        }
                        _ => return None,
                    };
                    return Some(level_res.and_then(|lvl| {
                        self.level_map.set(id, lvl.0, line)?;
                        Ok(c.0)
                    }));
                }
                _ => return None,
            },
            _ => return None,
        };
        Some(expr.and_then(|e| {
            self.expr_map.set(id, e.0, line)?;
            Ok(c.0)
        }))
    }

    fn compact_binder(
        &mut self,
        (info, body, name, ty): (BinderInfo, u64, u64, u64),
        lam: bool,
        line: usize,
    ) -> Result<ExprId, KernelError> {
        let name = self.get_name(name, line)?;
        let ty = self.get_expr(ty, line)?;
        let body = self.get_expr(body, line)?;
        if lam {
            self.sink.push_lam(name, ty, body, info)
        } else {
            self.sink.push_forall(name, ty, body, info)
        }
    }

    fn parse_line(&mut self, line: &[u8], line_no: usize) -> Result<(), KernelError> {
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
                TopKey::ExprMData => {
                    Self::ensure_no_payload(&payload, &cursor)?;
                    payload = TopPayload::Expr(self.parse_expr_mdata(&mut cursor)?);
                }
                TopKey::Meta => {
                    Self::ensure_no_payload(&payload, &cursor)?;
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
            (TopPayload::Single, None, None, None) => Ok(()),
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
            if ver.as_ref() != "3.1.0" {
                return Err(KernelError::new(
                    "UNSUPPORTED_FORMAT",
                    format!("unsupported NDJSON format version '{ver}', expected '3.1.0'"),
                ));
            }
            self.sink.set_format_version(ver);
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
        let mut types: Option<Vec<InductiveInfo>> = None;
        let mut ctors: Option<Vec<ConstructorInfo>> = None;
        let mut recs: Option<Vec<RecursorInfo>> = None;

        let name_map = &self.name_map;
        let expr_map = &self.expr_map;
        let names_scratch = &mut self.names_scratch;
        let mut elem_key_scratch = String::new();
        let mut rule_key_scratch = String::new();

        cursor.for_each_object_field(&mut self.key_scratch, |c, k| match k {
            "types" => {
                let mut list = Vec::new();
                c.for_each_array_elem(|c2| {
                    let info = Self::parse_induct_info(
                        name_map,
                        expr_map,
                        names_scratch,
                        &mut elem_key_scratch,
                        c2,
                    )?;
                    list.push(info);
                    Ok(())
                })?;
                set_once(&mut types, list, "types", c)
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

        let types = require(types, "types", cursor)?;
        let ctors = require(ctors, "ctors", cursor)?;
        let recs = require(recs, "recs", cursor)?;
        self.sink.push_inductive_block(types, ctors, recs);
        Ok(())
    }

    fn parse_induct_info(
        name_map: &IdMap,
        expr_map: &ExprIdMap,
        names_scratch: &mut Vec<NameId>,
        key_scratch: &mut String,
        cursor: &mut JsonCursor<'_>,
    ) -> Result<InductiveInfo, KernelError> {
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
            "isReflexive" => set_once(&mut is_reflexive, c.parse_bool()?, "isReflexive", c),
            "isK" => {
                let _ = c.parse_bool()?;
                Err(KernelError::new(
                    "UNSUPPORTED_FORMAT",
                    format!(
                        "line {}: unsupported future inductive flag 'isK'",
                        c.line_no
                    ),
                ))
            }
            other => Err(c.err(format!("unknown field '{other}' in inductive.types[]"))),
        })?;

        let line_no = cursor.line_no;
        Ok(InductiveInfo {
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
            is_reflexive: require(is_reflexive, "isReflexive", cursor)?,
        })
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

/// Summary metadata collected while streaming an NDJSON input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NdjsonStreamSummary {
    pub bytes_read: u64,
    pub has_records: bool,
    pub sha256: Option<String>,
}

fn parse_complete_slice<S: NdjsonSink>(
    parser: &mut NdjsonParser<S>,
    slice: &[u8],
    line_no: &mut usize,
    saw_non_ws: &mut bool,
) -> Result<(), KernelError> {
    let mut offset = 0usize;
    while offset < slice.len() {
        let rest = &slice[offset..];
        let (after, ran) = parser.fast_expr_run(rest);
        if ran > 0 {
            *line_no += ran;
            *saw_non_ws = true;
            offset = slice.len() - after.len();
            if offset >= slice.len() {
                break;
            }
        }
        let rest = &slice[offset..];
        *line_no += 1;
        if let Some(result) = parser.compact_line(rest, *line_no) {
            *saw_non_ws = true;
            offset = slice.len() - result?.len();
            continue;
        }
        let (raw_line, next_offset) = match memchr(b'\n', rest) {
            Some(nl) => (&rest[..nl], offset + nl + 1),
            None => (rest, slice.len()),
        };
        offset = next_offset;

        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            continue;
        }
        *saw_non_ws = true;
        parser.parse_line(line, *line_no)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parse_ndjson_reader_inner_sink<R, S, Out, FFinish>(
    reader: &mut R,
    mut parser: NdjsonParser<S>,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    chunk_size: usize,
    finish: FFinish,
) -> Result<(Result<Out, KernelError>, NdjsonStreamSummary), KernelError>
where
    R: std::io::Read,
    S: NdjsonSink,
    FFinish: FnOnce(S, bool) -> Out,
{
    let chunk_size = chunk_size.max(1);
    let max_line_bytes = DEFAULT_MAX_NDJSON_LINE_BYTES;
    let max_buf_len = max_line_bytes.saturating_add(1).max(chunk_size);
    let clamped_hint = size_hint.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
    let initial_buf = if clamped_hint > 0 {
        clamped_hint.saturating_add(1).min(chunk_size)
    } else {
        chunk_size.min(64 * 1024)
    }
    .max(1);
    let mut buf = vec![0u8; initial_buf];
    let mut valid = 0usize;
    let mut total_bytes = 0u64;
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    let mut hasher = compute_sha256.then(crate::receipt::Sha256::new);
    let mut parse_err: Option<KernelError> = None;

    loop {
        if valid == buf.len() {
            if valid > max_line_bytes {
                return Err(KernelError::new(
                    "NDJSON_LIMIT",
                    format!(
                        "{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"
                    ),
                ));
            }
            let target_grow = if buf.len() < chunk_size {
                buf.len().saturating_mul(2).min(chunk_size) - buf.len()
            } else {
                buf.len().min(64 * 1024 * 1024).max(chunk_size)
            };
            let remaining_plus_one = max_bytes.saturating_sub(total_bytes).saturating_add(1);
            let line_room = max_buf_len.saturating_sub(buf.len());
            if line_room == 0 {
                return Err(KernelError::new(
                    "NDJSON_LIMIT",
                    format!(
                        "{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"
                    ),
                ));
            }
            let grow = target_grow
                .min(usize::try_from(remaining_plus_one).unwrap_or(usize::MAX))
                .min(line_room)
                .max(1);
            if buf.try_reserve_exact(grow).is_err() {
                return Err(KernelError::new(
                    "NDJSON_LIMIT",
                    format!("{source_label}: single NDJSON line exceeds available memory"),
                ));
            }
            buf.resize(buf.len() + grow, 0);
        }

        let remaining_plus_one = max_bytes.saturating_sub(total_bytes).saturating_add(1);
        let max_read =
            (buf.len() - valid).min(usize::try_from(remaining_plus_one).unwrap_or(usize::MAX));
        let n = match reader.read(&mut buf[valid..valid + max_read]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "NDJSON_IO",
                    format!("{source_label}: {e}"),
                ));
            }
        };

        total_bytes = total_bytes.saturating_add(n as u64);
        if total_bytes > max_bytes {
            return Err(KernelError::new(
                "NDJSON_LIMIT",
                format!("{source_label}: stream exceeds limit {max_bytes} bytes"),
            ));
        }

        if let Some(h) = hasher.as_mut() {
            h.update(&buf[valid..valid + n]);
        }
        valid += n;

        if parse_err.is_some() {
            valid = 0;
            continue;
        }

        // The carried prefix ends after the previous read's last newline.
        // Searching it again on short reads makes a long record quadratic.
        let start = valid - n;
        if let Some(last_nl) = memrchr(b'\n', &buf[start..valid]) {
            let split = start + last_nl + 1;
            if split > max_line_bytes {
                let mut pos = 0usize;
                while pos < split {
                    let end = match memchr(b'\n', &buf[pos..split]) {
                        Some(rel) => pos + rel,
                        None => split,
                    };
                    if end - pos > max_line_bytes {
                        return Err(KernelError::new(
                            "NDJSON_LIMIT",
                            format!(
                                "{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"
                            ),
                        ));
                    }
                    pos = end + 1;
                }
            }
            if let Err(err) =
                parse_complete_slice(&mut parser, &buf[..split], &mut line_no, &mut saw_non_ws)
            {
                if hasher.is_some() {
                    parse_err = Some(err);
                    valid = 0;
                    if buf.len() > chunk_size.saturating_mul(2) {
                        buf.truncate(chunk_size);
                        buf.shrink_to_fit();
                    }
                    continue;
                }
                return Ok((
                    Err(err),
                    NdjsonStreamSummary {
                        bytes_read: total_bytes,
                        has_records: saw_non_ws,
                        sha256: None,
                    },
                ));
            }
            let rem = valid - split;
            if rem > max_line_bytes {
                return Err(KernelError::new(
                    "NDJSON_LIMIT",
                    format!(
                        "{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"
                    ),
                ));
            }
            if rem > 0 {
                buf.copy_within(split..valid, 0);
            }
            valid = rem;
            if buf.len() > chunk_size.saturating_mul(2) && valid <= chunk_size {
                buf.truncate(chunk_size);
                buf.shrink_to_fit();
            }
        } else if valid > max_line_bytes {
            return Err(KernelError::new(
                "NDJSON_LIMIT",
                format!("{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"),
            ));
        }
    }

    if parse_err.is_none() && valid > 0 {
        if valid > max_line_bytes {
            return Err(KernelError::new(
                "NDJSON_LIMIT",
                format!("{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"),
            ));
        }
        if let Err(err) =
            parse_complete_slice(&mut parser, &buf[..valid], &mut line_no, &mut saw_non_ws)
        {
            parse_err = Some(err);
        }
    }

    let summary = NdjsonStreamSummary {
        bytes_read: total_bytes,
        has_records: saw_non_ws,
        sha256: hasher.map(|h| crate::receipt::bytes_to_hex(&h.finalize())),
    };
    let result = match parse_err {
        Some(err) => Err(err),
        None => Ok(finish(parser.sink, parser.prealloc_failed)),
    };
    Ok((result, summary))
}

fn parse_ndjson_reader_inner<R: std::io::Read>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    chunk_size: usize,
) -> Result<(Result<GlobalArena, KernelError>, NdjsonStreamSummary), KernelError> {
    let clamped_hint = size_hint.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
    let parser = NdjsonParser::with_input_len(clamped_hint);
    parse_ndjson_reader_inner_sink(
        reader,
        parser,
        clamped_hint,
        max_bytes,
        source_label,
        compute_sha256,
        chunk_size,
        |mut arena, prealloc_failed| {
            // Only shrink when preallocation partially failed or actual parsed tables are
            // vastly smaller than the upfront heuristic hint (e.g., whitespace/comment-heavy
            // or inflated-size inputs). Shrinking a close-fit large corpus (like `std`/`mathlib`)
            // triggers a duplicate `realloc` copy that spikes peak RSS right before
            // `OwnedProgram::from_arena`.
            if prealloc_failed
                || arena.expr_hot.capacity() > arena.expr_hot.len().saturating_mul(4).max(4096)
                || arena.expr_uses.capacity() > arena.expr_uses.len().saturating_mul(4).max(4096)
                || arena.names.capacity() > arena.names.len().saturating_mul(4).max(4096)
            {
                arena.shrink_excess_capacity();
            }
            arena
        },
    )
}

/// Stream-parse `lean4export` v3.1.0 NDJSON directly into a `DirectProgram` (`OwnedProgram`
/// + `DirectCold`), bypassing intermediate `GlobalArena` allocation and lowering.
pub fn parse_ndjson_reader_direct_with_summary<R: std::io::Read>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    policy: CheckPolicy,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    let clamped_hint = size_hint.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
    let parser = NdjsonParser::with_input_len_direct(clamped_hint, policy);
    parse_ndjson_reader_inner_sink(
        reader,
        parser,
        clamped_hint,
        max_bytes,
        source_label,
        compute_sha256,
        DEFAULT_STREAM_CHUNK_BYTES,
        |builder, _| builder.finish(),
    )
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) directly into a
/// `DirectProgram` within `max_bytes`, without ever materializing `GlobalArena`.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file_direct_bounded(
    path: &std::path::Path,
    max_bytes: u64,
    compute_sha256: bool,
    policy: CheckPolicy,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    let (mut file, meta) =
        crate::parse::olean_loader::open_regular_file_follow_symlinks(path, "NDJSON_IO")?;
    if meta.len() > max_bytes {
        return Err(KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: file size {} exceeds limit {} bytes",
                path.display(),
                meta.len(),
                max_bytes
            ),
        ));
    }
    let size_hint = usize::try_from(meta.len().min(max_bytes)).unwrap_or(usize::MAX);
    let label = path.display().to_string();
    parse_ndjson_reader_direct_with_summary(
        &mut file,
        size_hint,
        max_bytes,
        &label,
        compute_sha256,
        policy,
    )
}

/// Parse raw `lean4export` v3.1.0 NDJSON bytes directly into a `DirectProgram`.
pub fn parse_ndjson_direct(
    bytes: &[u8],
    policy: CheckPolicy,
) -> Result<DirectProgram, KernelError> {
    let mut parser = NdjsonParser::with_input_len_direct(bytes.len(), policy);
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    parse_complete_slice(&mut parser, bytes, &mut line_no, &mut saw_non_ws)?;
    Ok(parser.sink.finish())
}

/// Incremental, zero-I/O push-based NDJSON stream parser lowering directly into `DirectProgram`.
///
/// Each [`Self::push`] parses complete newline-terminated lines immediately without buffering the
/// full payload in memory, strictly enforcing `max_bytes` and `DEFAULT_MAX_NDJSON_LINE_BYTES`.
pub struct DirectNdjsonStream {
    parser: NdjsonParser<DirectProgramBuilder>,
    carry: Vec<u8>,
    line_no: usize,
    saw_non_ws: bool,
    total_bytes: u64,
    max_bytes: u64,
    max_line_bytes: usize,
    failed: Option<KernelError>,
}

impl DirectNdjsonStream {
    /// Create a new incremental NDJSON stream targeting `DirectProgram`.
    pub fn new(policy: CheckPolicy, max_bytes: u64) -> Self {
        Self {
            parser: NdjsonParser::with_input_len_direct(0, policy),
            carry: Vec::new(),
            line_no: 0,
            saw_non_ws: false,
            total_bytes: 0,
            max_bytes,
            max_line_bytes: DEFAULT_MAX_NDJSON_LINE_BYTES,
            failed: None,
        }
    }

    fn record_err(&mut self, err: KernelError) -> KernelError {
        self.failed = Some(err.clone());
        err
    }

    fn validate_line_lengths(&self, complete: &[u8]) -> Result<(), KernelError> {
        if complete.len() <= self.max_line_bytes {
            return Ok(());
        }
        let mut pos = 0usize;
        while pos < complete.len() {
            let end = match memchr(b'\n', &complete[pos..]) {
                Some(rel) => pos + rel,
                None => complete.len(),
            };
            if end - pos > self.max_line_bytes {
                return Err(KernelError::new(
                    "NDJSON_LIMIT",
                    format!(
                        "<stream>: single NDJSON line exceeds limit {} bytes",
                        self.max_line_bytes
                    ),
                ));
            }
            pos = end + 1;
        }
        Ok(())
    }

    fn append_carry(&mut self, slice: &[u8]) -> Result<(), KernelError> {
        if self.carry.len().saturating_add(slice.len()) > self.max_line_bytes {
            return Err(self.record_err(KernelError::new(
                "NDJSON_LIMIT",
                format!(
                    "<stream>: single NDJSON line exceeds limit {} bytes",
                    self.max_line_bytes
                ),
            )));
        }
        if self.carry.try_reserve(slice.len()).is_err() {
            return Err(self.record_err(KernelError::new(
                "NDJSON_LIMIT",
                "<stream>: single NDJSON line exceeds available memory",
            )));
        }
        self.carry.extend_from_slice(slice);
        Ok(())
    }

    /// Push the next chunk of NDJSON bytes, parsing all complete lines immediately.
    pub fn push(&mut self, mut chunk: &[u8]) -> Result<(), KernelError> {
        if let Some(err) = &self.failed {
            return Err(err.clone());
        }
        if chunk.is_empty() {
            return Ok(());
        }
        let next_total = self.total_bytes.saturating_add(chunk.len() as u64);
        if next_total > self.max_bytes {
            return Err(self.record_err(KernelError::new(
                "NDJSON_LIMIT",
                format!("<stream>: stream exceeds limit {} bytes", self.max_bytes),
            )));
        }
        self.total_bytes = next_total;

        if !self.carry.is_empty() {
            if let Some(first_nl) = memchr(b'\n', chunk) {
                let line_tail = &chunk[..=first_nl];
                if self.carry.len().saturating_add(first_nl) > self.max_line_bytes {
                    return Err(self.record_err(KernelError::new(
                        "NDJSON_LIMIT",
                        format!(
                            "<stream>: single NDJSON line exceeds limit {} bytes",
                            self.max_line_bytes
                        ),
                    )));
                }
                if self.carry.try_reserve(line_tail.len()).is_err() {
                    return Err(self.record_err(KernelError::new(
                        "NDJSON_LIMIT",
                        "<stream>: single NDJSON line exceeds available memory",
                    )));
                }
                self.carry.extend_from_slice(line_tail);
                if let Err(err) = parse_complete_slice(
                    &mut self.parser,
                    &self.carry,
                    &mut self.line_no,
                    &mut self.saw_non_ws,
                ) {
                    return Err(self.record_err(err));
                }
                self.carry.clear();
                if self.carry.capacity() > 64 * 1024 {
                    self.carry.shrink_to(4096);
                }
                chunk = &chunk[first_nl + 1..];
            } else {
                return self.append_carry(chunk);
            }
        }

        if chunk.is_empty() {
            return Ok(());
        }
        if let Some(last_nl) = memrchr(b'\n', chunk) {
            let split = last_nl + 1;
            if let Err(err) = self.validate_line_lengths(&chunk[..split]) {
                return Err(self.record_err(err));
            }
            if let Err(err) = parse_complete_slice(
                &mut self.parser,
                &chunk[..split],
                &mut self.line_no,
                &mut self.saw_non_ws,
            ) {
                return Err(self.record_err(err));
            }
            let rem = &chunk[split..];
            if !rem.is_empty() {
                self.append_carry(rem)?;
            }
            Ok(())
        } else {
            self.append_carry(chunk)
        }
    }

    /// Finalize the stream, parsing any trailing unterminated line and returning `DirectProgram`.
    pub fn finish(mut self) -> Result<DirectProgram, KernelError> {
        if let Some(err) = self.failed.take() {
            return Err(err);
        }
        if !self.carry.is_empty() {
            parse_complete_slice(
                &mut self.parser,
                &self.carry,
                &mut self.line_no,
                &mut self.saw_non_ws,
            )?;
            self.carry.clear();
        }
        if !self.saw_non_ws {
            return Err(KernelError::new("EMPTY_INPUT", "empty ndjson input"));
        }
        Ok(self.parser.sink.finish())
    }
}

/// Stream-parse `lean4export` v3.1.0 NDJSON from any `Read` source in fixed-size chunks,
/// enforcing `max_bytes` and optionally computing the incremental SHA-256 of the full stream.
///
/// Returns `Err` for transport/limit failures (`NDJSON_IO` / `NDJSON_LIMIT`), or `Ok((parse_result, summary))`
/// so callers emitting verifiable receipts retain full-stream `bytes_read` and `sha256` even when
/// `parse_result` is `Err(PARSE_ERROR)` or `summary.has_records` is `false`.
pub fn parse_ndjson_reader_with_summary<R: std::io::Read>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
) -> Result<(Result<GlobalArena, KernelError>, NdjsonStreamSummary), KernelError> {
    parse_ndjson_reader_inner(
        reader,
        size_hint,
        max_bytes,
        source_label,
        compute_sha256,
        DEFAULT_STREAM_CHUNK_BYTES,
    )
}

/// Stream-parse `lean4export` v3.1.0 NDJSON from a `Read` source within `max_bytes`.
pub fn parse_ndjson_reader<R: std::io::Read>(
    reader: &mut R,
    max_bytes: u64,
) -> Result<GlobalArena, KernelError> {
    let (res, _) = parse_ndjson_reader_with_summary(reader, 0, max_bytes, "<stream>", false)?;
    res
}

/// Read an NDJSON regular file (following symlinks to regular files) safely into memory without
/// blocking on FIFOs, without `Mmap` concurrent-truncation `SIGBUS`, and strictly enforcing `max_bytes`.
#[cfg(feature = "native-io")]
pub fn read_ndjson_file_bounded(
    path: &std::path::Path,
    max_bytes: u64,
) -> Result<Vec<u8>, KernelError> {
    crate::parse::olean_loader::read_regular_file_bounded_follow_symlinks(
        path,
        max_bytes,
        "NDJSON_IO",
        "NDJSON_LIMIT",
    )
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) within `max_bytes`,
/// without ever holding the entire raw file in memory.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file_bounded(
    path: &std::path::Path,
    max_bytes: u64,
    compute_sha256: bool,
) -> Result<(Result<GlobalArena, KernelError>, NdjsonStreamSummary), KernelError> {
    let (mut file, meta) =
        crate::parse::olean_loader::open_regular_file_follow_symlinks(path, "NDJSON_IO")?;
    if meta.len() > max_bytes {
        return Err(KernelError::new(
            "NDJSON_LIMIT",
            format!(
                "{}: file size {} exceeds limit {} bytes",
                path.display(),
                meta.len(),
                max_bytes
            ),
        ));
    }
    let size_hint = usize::try_from(meta.len().min(max_bytes)).unwrap_or(usize::MAX);
    let label = path.display().to_string();
    parse_ndjson_reader_with_summary(&mut file, size_hint, max_bytes, &label, compute_sha256)
}

/// Stream-parse a regular NDJSON file (following symlinks to regular files) within
/// `DEFAULT_MAX_NDJSON_FILE_BYTES`.
#[cfg(feature = "native-io")]
pub fn parse_ndjson_file(path: &std::path::Path) -> Result<GlobalArena, KernelError> {
    let (res, _) = parse_ndjson_file_bounded(
        path,
        crate::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES,
        false,
    )?;
    res
}

/// Parse raw `lean4export` v3.1.0 NDJSON bytes into a `GlobalArena`.
///
/// Names and universe levels are globally interned, while expression nodes are appended
/// uninterned (`NdjsonParser::with_input_len` skips expr hash-consing caches for throughput).
pub fn parse_ndjson(bytes: &[u8]) -> Result<GlobalArena, KernelError> {
    let mut parser = NdjsonParser::with_input_len(bytes.len());
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    parse_complete_slice(&mut parser, bytes, &mut line_no, &mut saw_non_ws)?;
    parser.sink.shrink_excess_capacity();
    Ok(parser.sink)
}

/// Parse and type-check raw NDJSON bytes with default `CheckConfig`.
pub fn check_ndjson_bytes(bytes: &[u8]) -> crate::types::KernelOutcome {
    check_ndjson_bytes_with_config(bytes, crate::kernel::decl::CheckConfig::default()).0
}

/// Parse and type-check raw NDJSON bytes with explicit `CheckConfig`.
pub fn check_ndjson_bytes_with_config(
    bytes: &[u8],
    config: crate::kernel::decl::CheckConfig,
) -> (crate::types::KernelOutcome, crate::kernel::decl::CheckStats) {
    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return (
            crate::types::KernelOutcome::Rejected(KernelError::new(
                "EMPTY_INPUT",
                "empty ndjson input",
            )),
            crate::kernel::decl::CheckStats::default(),
        );
    }
    match parse_ndjson_direct(bytes, config.policy) {
        Ok(program) => check_direct_program(&program, config),
        Err(e)
            if e.code == "UNIMPLEMENTED"
                || e.code == "DECLINED_LIMIT"
                || e.code == "UNSUPPORTED_FORMAT" =>
        {
            (
                crate::types::KernelOutcome::Declined(e.detail),
                crate::kernel::decl::CheckStats::default(),
            )
        }
        Err(e) => (
            crate::types::KernelOutcome::Rejected(e),
            crate::kernel::decl::CheckStats::default(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_full_v310_features_and_arbitrary_key_order() {
        // Deliberately scrambles top-level & nested JSON key order, uses sparse/out-of-order IDs,
        // UTF-8 escapes + surrogate pair, inline u64 & >u64::MAX natVal, mdata, and all decl kinds.
        let ndjson = concat!(
            "{\"meta\":{\"lean\":{\"version\":\"4.35.0\",\"githash\":\"abc\"},\"format\":{\"version\":\"3.1.0\"},\"exporter\":{\"name\":\"lean4export\",\"version\":\"3.1.0\"}}}\n",
            "{\"str\":{\"str\":\"u\",\"pre\":0},\"in\":10}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"My\\u03b1\\n\\uD83D\\uDE00\"}}\n",
            "{\"num\":{\"i\":4283319217,\"pre\":2},\"in\":5}\n",
            "{\"in\":1000000,\"str\":{\"pre\":0,\"str\":\"SparseName\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":2,\"str\":\"mk\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":2,\"str\":\"rec\"}}\n",
            "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Q\"}}\n",
            "{\"il\":2,\"succ\":0}\n",
            "{\"il\":1,\"succ\":2}\n",
            "{\"param\":10,\"il\":3}\n",
            "{\"max\":[1,3],\"il\":4}\n",
            "{\"il\":5,\"imax\":[3,0]}\n",
            "{\"sort\":0,\"ie\":0}\n",
            "{\"ie\":1,\"sort\":4}\n",
            "{\"bvar\":0,\"ie\":2}\n",
            "{\"const\":{\"us\":[3],\"name\":2},\"ie\":3}\n",
            "{\"app\":{\"arg\":0,\"fn\":3},\"ie\":4}\n",
            "{\"lam\":{\"body\":2,\"binderInfo\":\"implicit\",\"type\":0,\"name\":10},\"ie\":5}\n",
            "{\"ie\":6,\"lam\":{\"name\":2,\"type\":0,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"forallE\":{\"type\":0,\"body\":2,\"name\":10,\"binderInfo\":\"strictImplicit\"},\"ie\":7}\n",
            "{\"letE\":{\"nondep\":false,\"body\":2,\"value\":0,\"type\":0,\"name\":10},\"ie\":8}\n",
            "{\"proj\":{\"struct\":4,\"idx\":1,\"typeName\":2},\"ie\":9}\n",
            "{\"natVal\":\"42\",\"ie\":10}\n",
            "{\"ie\":11,\"natVal\":\"18446744073709551616\"}\n",
            "{\"strVal\":\"hello\\t\\\"world\\\"\\u0021\",\"ie\":12}\n",
            "{\"mdata\":{\"data\":{\"nested\":[1,true,null,-3.5e2]},\"expr\":12},\"ie\":13}\n",
            "{\"axiom\":{\"type\":0,\"isUnsafe\":false,\"name\":1000000,\"levelParams\":[10]}}\n",
            "{\"def\":{\"value\":5,\"type\":7,\"safety\":\"safe\",\"name\":5,\"levelParams\":[10],\"hints\":{\"regular\":7},\"all\":[5]}}\n",
            "{\"thm\":{\"all\":[10],\"value\":6,\"type\":7,\"name\":10,\"levelParams\":[]}}\n",
            "{\"opaque\":{\"all\":[3],\"value\":5,\"type\":7,\"name\":3,\"levelParams\":[],\"isUnsafe\":false}}\n",
            "{\"quot\":{\"type\":0,\"name\":6,\"levelParams\":[10],\"kind\":\"type\"}}\n",
            "{\"inductive\":{\"recs\":[{\"type\":7,\"rules\":[{\"rhs\":5,\"nfields\":1,\"ctor\":3}],\"numParams\":0,\"numMotives\":1,\"numMinors\":1,\"numIndices\":0,\"name\":4,\"levelParams\":[10],\"k\":false,\"isUnsafe\":false,\"all\":[2]}],\"types\":[{\"type\":1,\"numParams\":0,\"numNested\":0,\"numIndices\":0,\"name\":2,\"levelParams\":[10],\"isUnsafe\":false,\"isReflexive\":false,\"isRec\":false,\"ctors\":[3],\"all\":[2]}],\"ctors\":[{\"type\":7,\"numParams\":0,\"numFields\":1,\"name\":3,\"levelParams\":[10],\"isUnsafe\":false,\"induct\":2,\"cidx\":0}]}}\n"
        );

        let arena = parse_ndjson(ndjson.as_bytes()).expect("valid v3.1.0 ndjson should parse");
        assert_eq!(arena.format_version.as_deref(), Some("3.1.0"));
        assert_eq!(arena.num_decls(), 8); // axiom + def + thm + opaque + quot + ind + ctor + rec
        assert_eq!(arena.inductive_blocks.len(), 1);

        let block = arena.inductive_blocks[0];
        assert_eq!((block.types_start, block.types_end), (5, 6));
        assert_eq!((block.ctors_start, block.ctors_end), (6, 7));
        assert_eq!((block.recs_start, block.recs_end), (7, 8));

        // Verify both ie:5 (implicit Lam) and ie:6 (default Lam) are parsed and preserved as
        // distinct uninterned Lam nodes sharing the same domain/body structure.
        let def_decl = arena.get_decl(DeclId(1));
        let thm_decl = arena.get_decl(DeclId(2));
        match (def_decl, thm_decl) {
            (
                Decl::Definition {
                    val: def_val,
                    hints,
                    safety,
                    ..
                },
                Decl::Theorem { val: thm_val, .. },
            ) => {
                assert_ne!(def_val, thm_val);
                let def_hot = arena.get_expr(*def_val);
                let thm_hot = arena.get_expr(*thm_val);
                assert_eq!(def_hot.tag, ExprTag::Lam);
                assert_eq!(thm_hot.tag, ExprTag::Lam);
                assert_eq!((def_hot.a, def_hot.b), (thm_hot.a, thm_hot.b));
                assert_eq!(*hints, ReducibilityHints::Regular(7));
                assert_eq!(*safety, DefinitionSafety::Safe);
            }
            _ => panic!("unexpected decl kinds"),
        }

        // Verify escaped UTF-8 + surrogate pair name & string literal.
        let mut found_unicode_name = false;
        for n in &arena.names {
            if let NameNode::Str { s, .. } = n {
                if s.as_ref() == "My\u{03b1}\n\u{1F600}" {
                    found_unicode_name = true;
                }
            }
        }
        assert!(found_unicode_name, "decoded unicode + surrogate name");
        assert!(arena
            .cold_strings
            .iter()
            .any(|s| s.as_ref() == "hello\t\"world\"!"));

        // Verify >u64::MAX BigUint literal was stored in cold_bignats.
        let expected_big = BigUint::parse_bytes(b"18446744073709551616", 10).unwrap();
        assert_eq!(arena.cold_bignats, vec![expected_big]);
    }

    #[test]
    fn rejects_malformed_ndjson_and_duplicate_or_missing_ids() {
        // Undefined expr reference
        let err = parse_ndjson(b"{\"ie\":0,\"app\":{\"fn\":99,\"arg\":0}}\n").unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");

        // Duplicate top-level ID key
        let err = parse_ndjson(b"{\"ie\":0,\"bvar\":0,\"ie\":1}\n").unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");

        // Duplicate top-level payload key
        let err = parse_ndjson(b"{\"ie\":0,\"bvar\":0,\"sort\":0}\n").unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");

        // Trailing comma
        let err = parse_ndjson(b"{\"ie\":0,\"bvar\":0,}\n").unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");

        // Unpaired UTF-16 surrogate
        let err = parse_ndjson(b"{\"ie\":0,\"strVal\":\"\\uD800\"}\n").unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");

        // Mismatched ID tag and payload
        let err = parse_ndjson(b"{\"in\":1,\"bvar\":0}\n").unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");

        // Unsupported NDJSON format version
        let err = parse_ndjson(b"{\"meta\":{\"format\":{\"version\":\"2.0.0\"}}}\n").unwrap_err();
        assert_eq!(err.code, "UNSUPPORTED_FORMAT");
    }

    #[test]
    fn wave0_decl_all_reserved_quot_and_future_format_declined() {
        use crate::types::KernelOutcome;

        let meta = "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n";

        // 1. Future export version 3.2.0 must Decline (not Reject).
        let ver_out = check_ndjson_bytes(b"{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n");
        assert!(
            matches!(ver_out, KernelOutcome::Declined(ref msg) if msg.contains("3.2.0")),
            "version 3.2.0 should Decline, got {ver_out:?}"
        );

        // 2. Future inductive flag `isK` must Decline when bool, Reject when malformed.
        let base_ind = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"inductive\":{\"ctors\":[],\"recs\":[],\"types\":[{\"all\":[1],\"ctors\":[],\"isK\":false,\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n"
        );
        let isk_out = check_ndjson_bytes(base_ind.as_bytes());
        assert!(
            matches!(isk_out, KernelOutcome::Declined(ref msg) if msg.contains("isK")),
            "isK flag should Decline, got {isk_out:?}"
        );
        let isk_bad = base_ind.replace("\"isK\":false", "\"isK\":\"bad\"");
        let isk_bad_out = check_ndjson_bytes(isk_bad.as_bytes());
        assert!(
            matches!(isk_bad_out, KernelOutcome::Rejected(ref e) if e.code == "PARSE_ERROR"),
            "malformed isK value should Reject with PARSE_ERROR, got {isk_bad_out:?}"
        );

        // 3. Declaration group `all` validation across canonical fast-path and fallback paths.
        let hdr = format!(
            "{meta}\
             {{\"in\":1,\"str\":{{\"pre\":0,\"str\":\"D\"}}}}\n\
             {{\"in\":2,\"str\":{{\"pre\":0,\"str\":\"E\"}}}}\n\
             {{\"il\":1,\"succ\":0}}\n\
             {{\"ie\":0,\"sort\":0}}\n\
             {{\"ie\":1,\"sort\":1}}\n"
        );
        for bad_all in ["[]", "[2]", "[1,1]"] {
            // Canonical fast def
            let def_fast = format!(
                "{hdr}{{\"def\":{{\"all\":{bad_all},\"hints\":\"abbrev\",\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"
            );
            let out = check_ndjson_bytes(def_fast.as_bytes());
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_DECL_ALL"),
                "fast def all={bad_all} should reject with INVALID_DECL_ALL, got {out:?}"
            );
            // General-path def (scrambled keys)
            let def_gen = format!(
                "{hdr}{{\"def\":{{\"name\":1,\"all\":{bad_all},\"hints\":\"abbrev\",\"levelParams\":[],\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"
            );
            let out = check_ndjson_bytes(def_gen.as_bytes());
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_DECL_ALL"),
                "general def all={bad_all} should reject with INVALID_DECL_ALL, got {out:?}"
            );
            // Canonical fast thm
            let thm_fast = format!(
                "{hdr}{{\"thm\":{{\"all\":{bad_all},\"levelParams\":[],\"name\":1,\"type\":0,\"value\":0}}}}\n"
            );
            let out = check_ndjson_bytes(thm_fast.as_bytes());
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_DECL_ALL"),
                "fast thm all={bad_all} should reject with INVALID_DECL_ALL, got {out:?}"
            );
            // Opaque
            let opq = format!(
                "{hdr}{{\"opaque\":{{\"all\":{bad_all},\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"type\":1,\"value\":0}}}}\n"
            );
            let out = check_ndjson_bytes(opq.as_bytes());
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_DECL_ALL"),
                "opaque all={bad_all} should reject with INVALID_DECL_ALL, got {out:?}"
            );
        }
        // Valid mutual group containing self without duplicates must accept.
        let def_mut_ok = format!(
            "{hdr}{{\"def\":{{\"all\":[1,2],\"hints\":\"abbrev\",\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"
        );
        assert!(
            matches!(
                check_ndjson_bytes(def_mut_ok.as_bytes()),
                KernelOutcome::Accepted
            ),
            "valid mutual all=[1,2] containing self must accept"
        );

        // 4. Reserved quotient names rejected as plain axioms in DirectProgram NDJSON path; siblings allowed.
        let qhdr = format!(
            "{meta}\
             {{\"in\":1,\"str\":{{\"pre\":0,\"str\":\"Quot\"}}}}\n\
             {{\"in\":2,\"str\":{{\"pre\":1,\"str\":\"mk\"}}}}\n\
             {{\"in\":3,\"str\":{{\"pre\":1,\"str\":\"lift\"}}}}\n\
             {{\"in\":4,\"str\":{{\"pre\":1,\"str\":\"ind\"}}}}\n\
             {{\"in\":5,\"str\":{{\"pre\":1,\"str\":\"other\"}}}}\n\
             {{\"ie\":0,\"sort\":0}}\n"
        );
        for id in [1u32, 2, 3, 4] {
            let s = format!(
                "{qhdr}{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":{id},\"type\":0}}}}\n"
            );
            let out = check_ndjson_bytes(s.as_bytes());
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "RESERVED_QUOT_NAME"),
                "reserved quot name id={id} as axiom should reject with RESERVED_QUOT_NAME, got {out:?}"
            );
        }
        let ok_other = format!(
            "{qhdr}{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"type\":0}}}}\n"
        );
        assert!(
            matches!(
                check_ndjson_bytes(ok_other.as_bytes()),
                KernelOutcome::Accepted
            ),
            "Quot.other as axiom must accept"
        );
    }

    #[test]
    fn rejects_duplicate_ids_across_sparse_dense_boundary() {
        // Minimal repro: ie:32768 starts in sparse (max_dense_idx == 32768),
        // then count becomes 1 so max_dense_idx == 32776 and the second ie:32768
        // takes the dense branch.
        let minimal = concat!(
            "{\"il\":1,\"succ\":0}\n",
            "{\"ie\":32768,\"sort\":0}\n",
            "{\"ie\":32768,\"sort\":1}\n",
        );
        let err = parse_ndjson(minimal.as_bytes()).unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");
        assert!(
            err.detail.contains("duplicate expr id 32768"),
            "unexpected error: {}",
            err.detail
        );

        // Larger repro: ie:50000 goes into sparse, then ie:0..2160 grow count so
        // 50000 falls under max_dense_idx (50056) and within MAX_DENSE_GAP, then
        // ie:50000 is inserted again into dense.
        let mut sparse_to_dense = String::from("{\"ie\":50000,\"bvar\":0}\n");
        for i in 0..2160u64 {
            use std::fmt::Write;
            let _ = writeln!(sparse_to_dense, "{{\"ie\":{i},\"bvar\":0}}");
        }
        sparse_to_dense.push_str("{\"ie\":50000,\"bvar\":1}\n");
        let err = parse_ndjson(sparse_to_dense.as_bytes()).unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");
        assert!(
            err.detail.contains("duplicate expr id 50000"),
            "unexpected error: {}",
            err.detail
        );

        // Also cover the idx == dense.len() and idx < dense.len() (UNSET_ID hole)
        // dense branches colliding with an earlier sparse insert.
        let mut map_eq = IdMap::new("expr", 0, None);
        map_eq.set(32768, 10, 1).unwrap();
        for i in 0..32768u64 {
            map_eq.set(i, i as u32, (i + 2) as usize).unwrap();
        }
        let err = map_eq.set(32768, 11, 32770).unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");
        assert_eq!(map_eq.get(32768, 32771).unwrap(), 10);

        let mut map_hole = IdMap::new("expr", 0, None);
        map_hole.set(32768, 10, 1).unwrap();
        for i in 0..32768u64 {
            map_hole.set(i, i as u32, (i + 2) as usize).unwrap();
        }
        map_hole.set(32769, 99, 32770).unwrap();
        let err = map_hole.set(32768, 11, 32771).unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR");
        assert_eq!(map_hole.get(32768, 32772).unwrap(), 10);
    }

    #[test]
    fn parse_all_real_corpus_files_if_present() {
        use std::path::{Path, PathBuf};

        fn collect_ndjson(dir: &Path, out: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    collect_ndjson(&p, out);
                } else if p.extension().and_then(|e| e.to_str()) == Some("ndjson") {
                    out.push(p);
                }
            }
        }

        let roots = [
            Path::new("/home/ubuntu/arena-assets"),
            Path::new("/root/fast-lean-kernel-assets"),
        ];
        let Some(root) = roots.into_iter().find(|p| p.exists()) else {
            return;
        };

        let mut files = Vec::new();
        collect_ndjson(&root.join("good"), &mut files);
        collect_ndjson(&root.join("bad"), &mut files);
        collect_ndjson(&root.join("lean-kernel-arena"), &mut files);
        files.sort();
        assert!(!files.is_empty(), "expected ndjson assets under {:?}", root);

        // Preload all files into memory so timing reflects pure in-memory parse throughput.
        let blobs: Vec<(PathBuf, Vec<u8>)> = files
            .into_iter()
            .map(|path| {
                let bytes = std::fs::read(&path)
                    .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
                (path, bytes)
            })
            .collect();

        let total_bytes: usize = blobs.iter().map(|(_, b)| b.len()).sum();
        let mut total_decls: usize = 0;
        let t0 = std::time::Instant::now();
        for (path, bytes) in &blobs {
            let arena = parse_ndjson(bytes)
                .unwrap_or_else(|e| panic!("failed parsing {}: {e}", path.display()));
            total_decls += arena.num_decls();
        }
        let elapsed = t0.elapsed();
        let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed.as_secs_f64().max(1e-9);
        eprintln!(
            "[ndjson corpus] parsed {} files ({:.2} MiB, {} decls) in {:.3}s ({:.1} MiB/s pure parse)",
            blobs.len(),
            total_bytes as f64 / (1024.0 * 1024.0),
            total_decls,
            elapsed.as_secs_f64(),
            mb_s
        );
    }

    #[test]
    fn issue241_ndjson_natval_cap_leading_zero_meta_dup_and_opaque_is_unsafe() {
        // 1. Leading zeros in natVal must be rejected ("0" stays valid).
        let valid_zero = b"{\"ie\":0,\"natVal\":\"0\"}\n";
        assert!(parse_ndjson(valid_zero).is_ok());

        for bad_nat in [
            b"{\"ie\":0,\"natVal\":\"00\"}\n".as_slice(),
            b"{\"ie\":0,\"natVal\":\"007\"}\n".as_slice(),
        ] {
            let err = parse_ndjson(bad_nat).unwrap_err();
            assert_eq!(
                err.code, "PARSE_ERROR",
                "leading-zero natVal must be rejected"
            );
        }

        // 2. Oversized natVal (> 138_098 digits) must be rejected in O(1) without BigUint parse DoS.
        let mut huge = Vec::with_capacity(150_050);
        huge.extend_from_slice(b"{\"ie\":0,\"natVal\":\"1");
        huge.resize(huge.len() + 149_999, b'0');
        huge.extend_from_slice(b"\"}\n");
        let t0 = std::time::Instant::now();
        let err_huge = parse_ndjson(&huge).unwrap_err();
        assert_eq!(err_huge.code, "PARSE_ERROR");
        assert!(
            t0.elapsed().as_millis() < 200,
            "oversized natVal rejected too slowly"
        );

        // 3. Duplicate keys inside `meta` or `meta.format` must be rejected.
        for dup_meta in [
            b"{\"meta\":{\"format\":{\"version\":\"3.1.0\",\"version\":\"3.1.0\"}}}\n".as_slice(),
            b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"},\"format\":{\"version\":\"3.1.0\"}}}\n"
                .as_slice(),
        ] {
            let err = parse_ndjson(dup_meta).unwrap_err();
            assert_eq!(
                err.code, "PARSE_ERROR",
                "duplicate key in meta must be rejected"
            );
        }

        // 4. Missing `isUnsafe` on `opaque` must be rejected rather than silently defaulting false.
        let opaque_no_unsafe = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Op\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"opaque\":{\"name\":1,\"levelParams\":[],\"type\":0,\"value\":0,\"all\":[1]}}\n"
        );
        let err_op = parse_ndjson(opaque_no_unsafe.as_bytes()).unwrap_err();
        assert_eq!(
            err_op.code, "PARSE_ERROR",
            "opaque missing required isUnsafe must be rejected"
        );
    }

    #[test]
    fn issue269_ndjson_20_digit_u64_external_ids_in_compact_lines() {
        // 20-digit u64 IDs (e.g. u64::MAX = 18446744073709551615 and 10^19 + 1) inside
        // compact `const.us`, `thm.levelParams`, and `thm.all` must fall back from
        // Compact::number() to JsonCursor rather than truncating to 19 digits and failing
        // on immediate get_level/get_name lookup.
        let doc = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"BigThm\"}}\n",
            "{\"in\":10000000000000000001,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":18446744073709551615,\"str\":{\"pre\":0,\"str\":\"BigAll\"}}\n",
            "{\"il\":18446744073709551615,\"param\":10000000000000000001}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"const\":{\"name\":1,\"us\":[18446744073709551615]},\"ie\":1}\n",
            "{\"thm\":{\"name\":1,\"levelParams\":[10000000000000000001],\"type\":0,\"value\":1,\"all\":[18446744073709551615]}}\n",
        );
        let arena = parse_ndjson(doc.as_bytes())
            .expect("valid 20-digit u64 external IDs must parse via fallback");
        assert_eq!(arena.num_decls(), 1);
        let thm_name = arena.lookup_name_path(&["BigThm"]).expect("BigThm name");
        let did = arena.get_decl_id(thm_name).expect("BigThm decl");
        assert!(matches!(arena.get_decl(did), Decl::Theorem { .. }));
    }

    #[test]
    fn issue249_rejects_duplicate_json_keys_in_skip_value_and_escaped_aliases() {
        // 1. Duplicate keys inside skipped `meta.*` sub-objects (`meta.lean`, `meta.exporter`, `meta.format.extra`).
        for (label, doc) in [
            (
                "meta.lean duplicate version",
                r#"{"meta":{"lean":{"version":"4.35.0","version":"4.36.0"}}}"#,
            ),
            (
                "meta.exporter duplicate key via unicode escape alias",
                r#"{"meta":{"exporter":{"name":"a","\u006eame":"b"}}}"#,
            ),
            (
                "meta.format nested extra object duplicate key",
                r#"{"meta":{"format":{"version":"3.1.0","extra":{"k":1,"k":2}}}}"#,
            ),
            (
                "meta duplicate key via unicode escape alias",
                r#"{"meta":{"format":{"version":"3.1.0"},"for\u006dat":{"version":"3.1.0"}}}"#,
            ),
        ] {
            let mut bytes = doc.as_bytes().to_vec();
            bytes.push(b'\n');
            let err = parse_ndjson(&bytes).unwrap_err();
            assert_eq!(err.code, "PARSE_ERROR", "case={label}: {err:?}");
        }

        // 2. Duplicate keys inside `mdata.data` objects and nested arrays of objects.
        for (label, mdata_line) in [
            (
                "mdata.data top-level duplicate key",
                r#"{"ie":1,"mdata":{"data":{"a":1,"a":2},"expr":0}}"#,
            ),
            (
                "mdata.data nested array object escaped duplicate key",
                r#"{"ie":1,"mdata":{"data":[{"x":1,"\u0078":2}],"expr":0}}"#,
            ),
            (
                "mdata.data deeply nested object duplicate key",
                r#"{"ie":1,"mdata":{"data":{"outer":{"inner":{"dup":true,"dup":false}}},"expr":0}}"#,
            ),
        ] {
            let doc = format!("{{\"ie\":0,\"sort\":0}}\n{mdata_line}\n");
            let err = parse_ndjson(doc.as_bytes()).unwrap_err();
            assert_eq!(err.code, "PARSE_ERROR", "case={label}: {err:?}");
        }
    }

    #[test]
    fn compact_crlf_strings_and_apps_preserve_record_boundaries() {
        let doc = concat!(
            "{\"ie\":0,\"strVal\":\"α 🦀\"}\r\n",
            "{\"ie\":1,\"sort\":0}\r\n",
            "{\"app\":{\"arg\":0,\"fn\":1},\"ie\":2}\r\n",
            "{\"ie\":3,\"strVal\":\"\"}"
        );
        let mut parser = NdjsonParser::with_input_len(doc.len());
        let mut rest = doc.as_bytes();
        for line in 1..=4 {
            rest = parser
                .compact_line(rest, line)
                .expect("compact record")
                .unwrap();
        }
        assert!(rest.is_empty());
        assert_eq!(parser.sink.num_exprs(), 4);
        assert_eq!(parser.sink.get_lit_str(ExprId(0)), "α 🦀");
        assert_eq!(parser.sink.get_lit_str(ExprId(3)), "");

        for invalid in [
            b"{\"ie\":4,\"strVal\":\"bad\nline\"}\r\n".as_slice(),
            b"{\"ie\":4,\"strVal\":\"\xff\"}\r\n",
            b"{\"ie\":4,\"strVal\":\"x\",\"ie\":5}\r\n",
            b"{\"ie\":4,\"strVal\":\"x\"}\rx\n",
            b"{\"ie\":4,\"strVal\":\"\\uD800\"}\r\n",
        ] {
            assert!(parser.compact_line(invalid, 5).is_none());
            assert_eq!(parse_ndjson(invalid).unwrap_err().code, "PARSE_ERROR");
        }
        assert_eq!(parser.sink.num_exprs(), 4);
        let escaped = b"{\"ie\":4,\"strVal\":\"a\\u000ab\"}\r\n";
        assert!(parser.compact_line(escaped, 5).is_none());
        assert_eq!(
            parse_ndjson(escaped).unwrap().get_lit_str(ExprId(0)),
            "a\nb"
        );
    }

    #[test]
    fn streaming_short_reads_preserve_partial_records_and_digest() {
        struct ShortReads<'a>(&'a [u8]);
        impl std::io::Read for ShortReads<'_> {
            fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
                let n = dst.len().min(7).min(self.0.len());
                dst[..n].copy_from_slice(&self.0[..n]);
                self.0 = &self.0[n..];
                Ok(n)
            }
        }
        let payload = "α".repeat(65_536);
        let doc = format!(
            "{{\"ie\":0,\"sort\":0}}\r\n{{\"ie\":1,\"strVal\":\"{payload}\"}}\r\n{{\"ie\":2,\"sort\":0}}"
        );
        let raw = doc.as_bytes();
        let (result, summary) = parse_ndjson_reader_inner(
            &mut ShortReads(raw),
            0,
            raw.len() as u64,
            "<short>",
            true,
            128,
        )
        .unwrap();
        let arena = result.unwrap();
        // Direct uninterned NDJSON indexing preserves 1:1 `ie` -> `ExprId` mapping without
        // global `expr_table` hash-consing during parse.
        assert_eq!(arena.num_exprs(), 3);
        assert_eq!(arena.get_expr(ExprId(0)), arena.get_expr(ExprId(2)));
        assert_eq!(arena.get_lit_str(ExprId(1)), payload);
        assert_eq!(summary.bytes_read, raw.len() as u64);
        assert_eq!(summary.sha256, Some(crate::receipt::sha256_hex(raw)));
    }

    #[test]
    fn p1_expr_uses_bitmask_and_swar_number_edges() {
        use crate::arena::intern::expr_uses;
        let doc = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
            "{\"il\":1,\"param\":1}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"sort\":1}\n",
            "{\"bvar\":0,\"ie\":2}\n",
            "{\"bvar\":3,\"ie\":3}\n",
            "{\"bvar\":14,\"ie\":4}\n",
            "{\"app\":{\"arg\":3,\"fn\":2},\"ie\":5}\n",
            "{\"ie\":6,\"lam\":{\"binderInfo\":\"default\",\"body\":5,\"name\":2,\"type\":0}}\n",
            "{\"ie\":7,\"lam\":{\"binderInfo\":\"default\",\"body\":4,\"name\":2,\"type\":1}}\n",
        );
        let arena = parse_ndjson(doc.as_bytes()).unwrap();
        assert_eq!(arena.get_expr_uses(ExprId(0)), 0);
        assert_eq!(arena.get_expr_uses(ExprId(1)), expr_uses::OPEN_LEVELS);
        assert_eq!(arena.get_expr_uses(ExprId(2)), 1 << 0);
        assert_eq!(arena.get_expr_uses(ExprId(3)), 1 << 3);
        assert_eq!(arena.get_expr_uses(ExprId(4)), expr_uses::HIGH);
        assert_eq!(arena.get_expr_uses(ExprId(5)), (1 << 0) | (1 << 3));
        // Under one binder: BVar(0) is bound, BVar(3) becomes BVar(2).
        assert_eq!(arena.get_expr_uses(ExprId(6)), 1 << 2);
        // Under one binder: HIGH shifts down to set bit 13 AND stays sticky; domain sets OPEN_LEVELS.
        assert_eq!(
            arena.get_expr_uses(ExprId(7)),
            (1 << 13) | expr_uses::HIGH | expr_uses::OPEN_LEVELS
        );

        // SWAR number parser boundary cases (0..=19 digits, leading zeros, <8 bytes).
        for (raw, expected) in [
            (b"0,12345678".as_slice(), Some(0u64)),
            (b"7}".as_slice(), Some(7)),
            (b"12345678,".as_slice(), Some(12_345_678)),
            (b"123456789,".as_slice(), Some(123_456_789)),
            (
                b"9999999999999999999,".as_slice(),
                Some(9_999_999_999_999_999_999),
            ),
            (b"01,12345678".as_slice(), None),
            (b"01}".as_slice(), None),
            (b"18446744073709551615,".as_slice(), None),
        ] {
            let mut c = Compact(raw);
            assert_eq!(c.number(), expected, "raw={:?}", std::str::from_utf8(raw));
        }
    }

    #[test]
    fn issue296_streaming_ndjson_matches_in_memory_across_chunk_boundaries() {
        // Mix compact exporter-ordered lines, reordered lines, CRLF, blank lines, and EOF without '\n'.
        let doc = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\r\n",
            "\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"A\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
            "{\"il\":1,\"succ\":0}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"sort\":1}\n",
            "{\"bvar\":0,\"ie\":2}\n",
            "{\"app\":{\"arg\":0,\"fn\":0},\"ie\":3}\n",
            "{\"lam\":{\"binderInfo\":\"default\",\"body\":2,\"name\":2,\"type\":0},\"ie\":4}\n",
            "{\"forallE\":{\"binderInfo\":\"implicit\",\"body\":0,\"name\":2,\"type\":0},\"ie\":5}\n",
            "   \t  \r\n",
            "{\"def\":{\"all\":[1],\"hints\":{\"regular\":1},\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":5,\"value\":4}}"
        );
        let raw = doc.as_bytes();
        let expected = parse_ndjson(raw).expect("in-memory parse must succeed");
        let expected_sha = crate::receipt::sha256_hex(raw);

        for chunk_size in [1usize, 2, 7, 13, 31, 64, 256, 4096] {
            let mut cursor = std::io::Cursor::new(raw);
            let (arena_res, summary) = parse_ndjson_reader_inner(
                &mut cursor,
                raw.len(),
                raw.len() as u64,
                "<test>",
                true,
                chunk_size,
            )
            .unwrap_or_else(|e| panic!("chunk_size={chunk_size}: {e:?}"));
            let arena =
                arena_res.unwrap_or_else(|e| panic!("chunk_size={chunk_size} parse error: {e:?}"));
            assert_eq!(
                arena.num_names(),
                expected.num_names(),
                "chunk_size={chunk_size}"
            );
            assert_eq!(
                arena.num_levels(),
                expected.num_levels(),
                "chunk_size={chunk_size}"
            );
            assert_eq!(
                arena.num_exprs(),
                expected.num_exprs(),
                "chunk_size={chunk_size}"
            );
            assert_eq!(
                arena.num_decls(),
                expected.num_decls(),
                "chunk_size={chunk_size}"
            );
            assert_eq!(summary.bytes_read, raw.len() as u64);
            assert!(summary.has_records);
            assert_eq!(summary.sha256.as_deref(), Some(expected_sha.as_str()));
        }
    }

    #[test]
    fn issue296_streaming_ndjson_long_line_empty_limit_and_error_digest() {
        // 1. Single line significantly longer than chunk_size must grow, parse, and shrink cleanly.
        let payload_str = "z".repeat(512);
        let long_doc =
            format!("{{\"ie\":0,\"strVal\":\"{payload_str}\"}}\n{{\"ie\":1,\"sort\":0}}\n");
        let long_bytes = long_doc.as_bytes();
        let mut cursor = std::io::Cursor::new(long_bytes);
        let (arena_res, summary) =
            parse_ndjson_reader_inner(&mut cursor, 0, long_bytes.len() as u64, "<long>", true, 16)
                .expect("long line within max_bytes should succeed");
        let arena = arena_res.expect("long line must parse");
        assert_eq!(arena.num_exprs(), 2);
        assert_eq!(arena.cold_strings.len(), 1);
        assert_eq!(arena.cold_strings[0].as_ref(), payload_str);
        assert_eq!(summary.bytes_read, long_bytes.len() as u64);
        assert_eq!(
            summary.sha256.as_deref(),
            Some(crate::receipt::sha256_hex(long_bytes).as_str())
        );

        // 2. Empty and whitespace-only streams report has_records = false with exact digest.
        for empty in [b"".as_slice(), b"  \t\r\n \n".as_slice()] {
            let mut cur = std::io::Cursor::new(empty);
            let (res, sum) = parse_ndjson_reader_inner(&mut cur, 0, 1024, "<empty>", true, 4)
                .expect("empty stream should not be transport error");
            assert!(res.is_ok());
            assert!(!sum.has_records);
            assert_eq!(sum.bytes_read, empty.len() as u64);
            assert_eq!(
                sum.sha256.as_deref(),
                Some(crate::receipt::sha256_hex(empty).as_str())
            );
        }

        // 3. Exceeding max_bytes by even 1 byte mid-stream triggers NDJSON_LIMIT.
        let mut over_cur = std::io::Cursor::new(long_bytes);
        let err_lim = parse_ndjson_reader_inner(
            &mut over_cur,
            0,
            (long_bytes.len() - 1) as u64,
            "<limit>",
            true,
            16,
        )
        .expect_err("stream exceeding max_bytes must fail");
        assert_eq!(err_lim.code, "NDJSON_LIMIT", "got {err_lim:?}");

        // 4. Mid-stream parse error with compute_sha256=true drains to compute full-stream digest,
        //    while compute_sha256=false stops early without reading the tail.
        let bad_doc =
            b"{\"ie\":0,\"bvar\":0,\"ie\":1}\n{\"ie\":2,\"sort\":0}\n{\"ie\":3,\"sort\":0}\n";
        let mut bad_cur_hash = std::io::Cursor::new(bad_doc.as_slice());
        let (bad_res_hash, bad_sum_hash) =
            parse_ndjson_reader_inner(&mut bad_cur_hash, 0, 1024, "<bad>", true, 16)
                .expect("parse error should not be transport error");
        assert_eq!(bad_res_hash.unwrap_err().code, "PARSE_ERROR");
        assert_eq!(bad_sum_hash.bytes_read, bad_doc.len() as u64);
        assert_eq!(
            bad_sum_hash.sha256.as_deref(),
            Some(crate::receipt::sha256_hex(bad_doc).as_str())
        );

        let mut bad_cur_fast = std::io::Cursor::new(bad_doc.as_slice());
        let (bad_res_fast, bad_sum_fast) =
            parse_ndjson_reader_inner(&mut bad_cur_fast, 0, 1024, "<bad>", false, 16)
                .expect("parse error should not be transport error");
        assert_eq!(bad_res_fast.unwrap_err().code, "PARSE_ERROR");
        assert!(bad_sum_fast.sha256.is_none());
        assert!(
            bad_sum_fast.bytes_read < bad_doc.len() as u64,
            "compute_sha256=false should short-circuit on first parse error"
        );

        // 5. Parse error followed by tail exceeding max_bytes still enforces NDJSON_LIMIT when hashing.
        let mut bad_cur_over = std::io::Cursor::new(bad_doc.as_slice());
        let err_bad_over = parse_ndjson_reader_inner(
            &mut bad_cur_over,
            0,
            (bad_doc.len() - 1) as u64,
            "<bad_over>",
            true,
            16,
        )
        .expect_err("draining oversized bad stream must still enforce NDJSON_LIMIT");
        assert_eq!(err_bad_over.code, "NDJSON_LIMIT", "got {err_bad_over:?}");
    }

    #[test]
    fn issue302_compact_line_new_branches_and_seen_keys_overflow_parity() {
        let doc = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"D\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
            "{\"il\":1,\"param\":1}\n",
            "{\"il\":2,\"succ\":1}\n",
            "{\"il\":3,\"max\":[1,2]}\n",
            "{\"il\":4,\"imax\":[2,0]}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"sort\":4}\n",
            "{\"bvar\":0,\"ie\":2}\n",
            "{\"ie\":3,\"letE\":{\"body\":2,\"name\":4,\"nondep\":false,\"type\":0,\"value\":0}}\n",
            "{\"ie\":4,\"letE\":{\"body\":2,\"name\":4,\"nondep\":true,\"type\":0,\"value\":0}}\n",
            "{\"ie\":5,\"proj\":{\"idx\":1,\"struct\":2,\"typeName\":2}}\n",
            "{\"ie\":6,\"natVal\":\"0\"}\n",
            "{\"ie\":7,\"natVal\":\"1234567890123456789\"}\n",
            "{\"ie\":8,\"natVal\":\"18446744073709551616\"}\n",
            "{\"ie\":9,\"mdata\":{\"data\":{\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9,\"k10\":10},\"expr\":7}}\n",
            "{\"def\":{\"all\":[2],\"hints\":{\"regular\":5},\"levelParams\":[1],\"name\":2,\"safety\":\"safe\",\"type\":0,\"value\":3}}\n",
            "{\"def\":{\"all\":[4],\"hints\":\"abbrev\",\"levelParams\":[],\"name\":4,\"safety\":\"partial\",\"type\":0,\"value\":4}}\n",
            "{\"thm\":{\"all\":[3],\"levelParams\":[1],\"name\":3,\"type\":0,\"value\":5}}\n",
        );
        let mut arena =
            parse_ndjson(doc.as_bytes()).expect("all new compact_line branches must parse");
        assert_eq!(arena.num_decls(), 3);
        assert_eq!(arena.cold_bignats.len(), 1);
        arena.finalize_readonly();
        assert_eq!(arena.num_decls(), 3);

        // Verify SeenKeys Small->Large transition still rejects duplicates beyond 8 keys.
        let dup_10 = "{\"ie\":0,\"sort\":0}\n{\"ie\":1,\"mdata\":{\"data\":{\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9,\"k1\":10},\"expr\":0}}\n";
        assert_eq!(
            parse_ndjson(dup_10.as_bytes()).unwrap_err().code,
            "PARSE_ERROR"
        );

        // Leading zero in compact natVal must still fall back and reject.
        assert_eq!(
            parse_ndjson(b"{\"ie\":0,\"natVal\":\"01\"}\n")
                .unwrap_err()
                .code,
            "PARSE_ERROR"
        );
    }

    #[test]
    fn ndjson_fast_const_lam_forall_and_unescaped_str_parity() {
        let long_name = "long_identifier_exceeding_32_bytes_for_simd_tail_check";
        assert!(long_name.len() > 32);
        let doc = format!(
            concat!(
                "{{\"in\":1,\"str\":{{\"pre\":0,\"str\":\"u\"}}}}\n",
                "{{\"in\":2,\"str\":{{\"pre\":0,\"str\":\"{long}\"}}}}\n",
                "{{\"in\":3,\"str\":{{\"pre\":0,\"str\":\"αβγ\"}}}}\n",
                "{{\"in\":4,\"num\":{{\"i\":42,\"pre\":2}}}}\n",
                "{{\"il\":1,\"param\":1}}\n",
                "{{\"il\":2,\"succ\":0}}\n",
                "{{\"ie\":0,\"sort\":0}}\n",
                "{{\"ie\":1,\"sort\":2}}\n",
                "{{\"const\":{{\"name\":2,\"us\":[]}},\"ie\":2}}\n",
                "{{\"const\":{{\"name\":3,\"us\":[0]}},\"ie\":3}}\n",
                "{{\"bvar\":0,\"ie\":4}}\n",
                "{{\"forallE\":{{\"binderInfo\":\"default\",\"body\":3,\"name\":4,\"type\":3}},\"ie\":5}}\n",
                "{{\"ie\":6,\"lam\":{{\"binderInfo\":\"default\",\"body\":4,\"name\":4,\"type\":3}}}}\n",
                "{{\"app\":{{\"arg\":2,\"fn\":6}},\"ie\":7}}\n",
                "{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"type\":1}}}}\n",
                "{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[1],\"name\":3,\"type\":0}}}}\n",
                "{{\"thm\":{{\"all\":[4],\"levelParams\":[],\"name\":4,\"type\":5,\"value\":6}}}}\n",
            ),
            long = long_name
        );
        let arena = parse_ndjson(doc.as_bytes()).expect("GlobalArena parse must succeed");
        let direct = parse_ndjson_direct(doc.as_bytes(), CheckPolicy::StrictArena)
            .expect("DirectProgram parse must succeed");
        assert_eq!(arena.num_decls(), 3);
        let (o_arena, _) =
            flk_kernel::check_arena_v2(&arena, flk_kernel::decl::CheckConfig::default());
        let (o_direct, _) =
            flk_kernel::check_direct_program(&direct, flk_kernel::decl::CheckConfig::default());
        assert!(matches!(o_arena, flk_ir::types::KernelOutcome::Accepted));
        assert!(matches!(o_direct, flk_ir::types::KernelOutcome::Accepted));

        // `unescaped_str` edge cases: empty, <=32B ASCII, >32B ASCII, UTF-8, escape, control char.
        for (raw, expected) in [
            (b"\"rest".as_slice(), Some("")),
            (b"abc\"rest".as_slice(), Some("abc")),
            (
                b"0123456789012345678901234567890123456789\"rest".as_slice(),
                Some("0123456789012345678901234567890123456789"),
            ),
            ("αβγ\"rest".as_bytes(), Some("αβγ")),
            (b"ab\\nc\"rest".as_slice(), None),
            (b"ab\x01c\"rest".as_slice(), None),
            (
                b"0123456789012345678901234567890123\x07\"rest".as_slice(),
                None,
            ),
            (b"unterminated".as_slice(), None),
        ] {
            let mut c = Compact(raw);
            assert_eq!(c.unescaped_str(), expected);
        }

        // Unknown name ID inside fast_const / fast_forall / fast_ie_lam must fall back and reject cleanly.
        for bad in [
            "{\"const\":{\"name\":999,\"us\":[]},\"ie\":0}\n",
            "{\"ie\":0,\"sort\":0}\n{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":999,\"type\":0},\"ie\":1}\n",
            "{\"ie\":0,\"sort\":0}\n{\"ie\":1,\"lam\":{\"binderInfo\":\"default\",\"body\":0,\"name\":999,\"type\":0}}\n",
        ] {
            assert_eq!(
                parse_ndjson(bad.as_bytes()).unwrap_err().code,
                "PARSE_ERROR"
            );
        }
    }

    #[test]
    fn swar_number_u32_9digit_and_ascii_ie_boundaries() {
        // 1..=9 digit exactness, leading-zero rejection, and >=10 digit fallback.
        for (raw, exp, rem) in [
            ("0,x", Some(0u32), ",x"),
            ("0}\n", Some(0), "}\n"),
            ("0,xxxxxxxx", Some(0), ",xxxxxxxx"),
            ("00,x", None, ""),
            ("00,xxxxxxx", None, ""),
            ("01234567,x", None, ""),
            ("7,x", Some(7), ",x"),
            ("99999,x", Some(99_999), ",x"),
            ("100000,x", Some(100_000), ",x"),
            ("99999999,x", Some(99_999_999), ",x"),
            ("100000000,x", Some(100_000_000), ",x"),
            ("107037711}\n", Some(107_037_711), "}\n"),
            ("268435455,x", Some(268_435_455), ",x"),
            ("999999999,x", Some(999_999_999), ",x"),
            ("1000000000,x", None, ""),
            (",xxxxxxxxx", None, ""),
        ] {
            let mut c = Compact(raw.as_bytes());
            assert_eq!(c.number_u32(), exp, "input={raw:?}");
            if exp.is_some() {
                assert_eq!(c.0, rem.as_bytes(), "rem for input={raw:?}");
            }
        }

        // `AsciiIe` carry boundaries across 5->6, 6->7, 7->8, 8->9, 9->10 digits.
        let mut ie = AsciiIe::new();
        for start in [
            0u32,
            8,
            99_998,
            999_998,
            9_999_998,
            99_999_998,
            107_037_705,
            999_999_998,
            u32::MAX - 2,
        ] {
            ie.sync(start);
            for step in 0..=2u32 {
                let v = start + step;
                let with_end = format!("{v}}}\ntail");
                let digits = format!("{v},\"lam\":{{}}}}\n");
                let wrong = format!("{}}}\ntail", v.wrapping_add(1));
                assert_eq!(
                    ie.match_with_end(with_end.as_bytes()),
                    Some(b"tail".as_slice())
                );
                assert_eq!(ie.match_with_end(wrong.as_bytes()), None);
                assert_eq!(
                    ie.match_digits(digits.as_bytes()),
                    Some(b",\"lam\":{}}\n".as_slice())
                );
                assert_eq!(ie.match_digits(wrong.as_bytes()), None);
                if let Some(next) = v.checked_add(1) {
                    ie.inc(next);
                }
            }
        }

        // `const` with 2 universe args (`const2`) parity between GlobalArena and DirectProgram.
        let doc = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"v\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"il\":1,\"param\":1}\n",
            "{\"il\":2,\"param\":2}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"const\":{\"name\":3,\"us\":[1,2]},\"ie\":1}\n",
            "{\"const\":{\"name\":3,\"us\":[0,0]},\"ie\":2}\n",
            "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[1,2],\"name\":3,\"type\":0}}\n",
        );
        let arena = parse_ndjson(doc.as_bytes()).expect("GlobalArena parse");
        let direct = parse_ndjson_direct(doc.as_bytes(), CheckPolicy::StrictArena)
            .expect("DirectProgram parse");
        let (o1, _) = flk_kernel::check_arena_v2(&arena, flk_kernel::decl::CheckConfig::default());
        let (o2, _) =
            flk_kernel::check_direct_program(&direct, flk_kernel::decl::CheckConfig::default());
        assert!(matches!(o1, flk_ir::types::KernelOutcome::Accepted));
        assert!(matches!(o2, flk_ir::types::KernelOutcome::Accepted));
    }
}
