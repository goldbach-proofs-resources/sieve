//! Zero-allocation fast-path decoders (`Compact`, `AsciiIe`, `fast_expr_run`, `compact_line`).
//! Any unrecognized key ordering, escape, or future version field falls back to `schema.rs`.
use super::schema::NdjsonParser;
use super::sink::NdjsonSink;
use crate::types::*;
use memchr::memchr2;

pub(super) struct Compact<'a>(pub(super) &'a [u8]);

impl<'a> Compact<'a> {
    #[inline(always)]
    pub(super) fn take(&mut self, literal: &[u8]) -> Option<()> {
        self.0 = self.0.strip_prefix(literal)?;
        Some(())
    }

    /// Called just after the opening quote. Leave escapes and invalid strings
    /// to JsonCursor, including a newline before the closing quote.
    #[inline]
    pub(super) fn unescaped_str(&mut self) -> Option<&'a str> {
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

    /// Specialized SWAR 1..=10-digit unsigned decimal parser for `u32` IDs (`0..=u32::MAX`)
    /// with strict RFC 8259 leading-zero rejection and exact overflow checks.
    ///
    /// Keeps the `< 8`-byte tail fallback `#[cold]` so inlining into `fast_expr_run`
    /// stays tiny and register-resident without bloating I-cache.
    #[inline(always)]
    pub(super) fn number_u32(&mut self) -> Option<u32> {
        let s = self.0;
        if s.len() >= 8 {
            let x = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
            let d = x.wrapping_sub(0x3030_3030_3030_3030);
            let d0 = d as u8;
            let bad = (d | d.wrapping_add(0x7676_7676_7676_7676)) & 0x8080_8080_8080_8080;
            let tz = bad.trailing_zeros();
            let n = (tz >> 3) as usize;
            if d0.wrapping_sub(1) >= 9 {
                if d0 == 0 && n == 1 {
                    self.0 = &s[1..];
                    return Some(0);
                }
                return None;
            }
            let v = d << (64 - (tz & !7));
            let v = (v.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
            let v = (v.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
            let mut value = (v as u32)
                .wrapping_mul(10_000)
                .wrapping_add((v >> 32) as u32);
            let mut used = n;
            if n == 8 {
                let d8 = s.get(8).copied().unwrap_or(0).wrapping_sub(b'0');
                if d8 <= 9 {
                    value = value * 10 + u32::from(d8);
                    used = 9;
                    let d9 = s.get(9).copied().unwrap_or(0).wrapping_sub(b'0');
                    if d9 <= 9 {
                        if s.get(10).is_some_and(u8::is_ascii_digit) {
                            return None;
                        }
                        value = value.checked_mul(10)?.checked_add(u32::from(d9))?;
                        used = 10;
                    }
                }
            }
            self.0 = &s[used..];
            return Some(value);
        }
        self.number_u32_short()
    }

    #[cold]
    #[inline(never)]
    fn number_u32_short(&mut self) -> Option<u32> {
        u32::try_from(self.number()?).ok()
    }

    #[inline(always)]
    pub(super) fn binder_u32(&mut self) -> Option<(BinderInfo, u32, u32, u32)> {
        self.take(br#"{"binderInfo":""#)?;
        let info = match *self.0.first()? {
            b'd' => {
                self.take(b"default")?;
                BinderInfo::Default
            }
            b'i' => match self.0.get(1)? {
                b'm' => {
                    self.take(b"implicit")?;
                    BinderInfo::Implicit
                }
                b'n' => {
                    self.take(b"instImplicit")?;
                    BinderInfo::InstImplicit
                }
                _ => return None,
            },
            b's' => {
                self.take(b"strictImplicit")?;
                BinderInfo::StrictImplicit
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
    pub(super) fn number(&mut self) -> Option<u64> {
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

#[derive(Clone, Copy)]
pub(super) struct AsciiIe {
    val: u32,
    tot: u8,
    head4: u32,
    tail8: u64,
    buf: [u8; 12],
}

impl AsciiIe {
    pub(super) fn new() -> Self {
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
    pub(super) fn set(&mut self, v: u32) {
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
    pub(super) fn sync(&mut self, cur: u32) {
        if self.val != cur {
            self.set(cur);
        }
    }

    #[inline(always)]
    pub(super) fn match_with_end<'b>(&self, s: &'b [u8]) -> Option<&'b [u8]> {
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
    pub(super) fn match_digits<'b>(&self, s: &'b [u8]) -> Option<&'b [u8]> {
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
    pub(super) fn inc(&mut self, next_val: u32) {
        if self.tot >= 8 {
            if ((self.tail8 >> 40) as u8) < b'9' {
                self.tail8 += 1u64 << 40;
                self.val = next_val;
                return;
            }
            // Units digit wrapped '9' -> '0'; tens digit is at byte 4 (`off + 4 >= 4`),
            // strictly disjoint from `head4` (`0..4`) for all `tot >= 8`, handling 99% of steps inline.
            if ((self.tail8 >> 32) as u8) < b'9' {
                self.tail8 = self.tail8 - (9u64 << 40) + (1u64 << 32);
                self.val = next_val;
                return;
            }
        }
        self.set(next_val);
    }
}

impl<S: NdjsonSink> NdjsonParser<S> {
    /// Outlined fast-path helper for canonical `{"in":N,"str":...}\n` and `{"in":N,"num":...}\n`
    /// so consecutive name definitions stay inside `fast_expr_run` without bloating the `app` loop.
    #[inline(never)]
    fn fast_name_step<'a>(&mut self, rest: &'a [u8]) -> Option<&'a [u8]> {
        let cur_name = self.name_map.direct_len()?;
        let after_pfx = rest.strip_prefix(br#"{"in":"#)?;
        let mut c = Compact(after_pfx);
        let id = c.number_u32()?;
        if id != cur_name {
            return None;
        }
        if c.take(br#","str":{"pre":"#).is_some() {
            let pre = c.number_u32()?;
            if pre >= cur_name {
                return None;
            }
            c.take(br#","str":""#)?;
            let name_str = c.unescaped_str()?;
            c.take(b"}}\n")?;
            let interned = self.sink.intern_name_str(NameId(pre), name_str).ok()?;
            self.name_map.set_direct_unchecked_fresh(id, interned.0);
            Some(c.0)
        } else if c.take(br#","num":{"i":"#).is_some() {
            let num = c.number()?;
            c.take(br#","pre":"#)?;
            let pre = c.number_u32()?;
            if pre >= cur_name {
                return None;
            }
            c.take(b"}}\n")?;
            let interned = self.sink.intern_name_num(NameId(pre), num).ok()?;
            self.name_map.set_direct_unchecked_fresh(id, interned.0);
            Some(c.0)
        } else {
            None
        }
    }

    /// Outlined fast-path helper for canonical `const` with >=3 universe level arguments.
    #[inline(never)]
    fn fast_const_many<'a>(
        &mut self,
        rest: &'a [u8],
        name_id: u32,
        l0: u32,
        l1: u32,
        ie: &AsciiIe,
        cur: u32,
    ) -> Option<&'a [u8]> {
        let mut c = Compact(rest);
        self.levels_scratch.clear();
        self.levels_scratch.push(LevelId(l0));
        self.levels_scratch.push(LevelId(l1));
        while c.take(b",").is_some() {
            let uk = c.number_u32()?;
            let lk = self.level_map.get_dense(u64::from(uk))?;
            self.levels_scratch.push(LevelId(lk));
        }
        c.take(br#"]},"ie":"#)?;
        let after_line = ie.match_with_end(c.0)?;
        let pushed = self
            .sink
            .push_const(NameId(name_id), &self.levels_scratch)
            .ok()?;
        debug_assert_eq!(pushed.0, cur);
        Some(after_line)
    }

    /// Register-hoisted fixed-byte template fast-path loop for consecutive canonical
    /// `app`, `ie+lam`, `forallE`, `const` (0/1/2/N universe args), and `in+str`/`in+num`
    /// lines (~98.5% of large `lean4export` v3.1.0/v3.2.0 streams).
    /// Keeps `cur`, persisted `ie_ascii`, and `rest` in registers and updates `expr_map.direct_len`
    /// once per run. Any non-canonical byte, key order, escape, overflow, or invalid ID breaks
    /// cleanly with zero partial mutation to `compact_line` / `parse_line`.
    #[inline]
    pub(super) fn fast_expr_run<'a>(&mut self, mut rest: &'a [u8]) -> (&'a [u8], usize) {
        let Some(mut cur) = self.expr_map.direct_len else {
            return (rest, 0);
        };
        let mut ie = self.ie_ascii;
        ie.sync(cur);
        let mut count = 0usize;
        while let Some(&b2) = rest.get(2) {
            if b2 == b'a' {
                // Dedicated tight inner loop for consecutive `app` runs (~75-80% of all lines).
                while let Some(after_pfx) = rest.strip_prefix(br#"{"app":{"arg":"#) {
                    let mut c = Compact(after_pfx);
                    let Some(arg) = c.number_u32() else {
                        break;
                    };
                    if c.take(br#","fn":"#).is_none() {
                        break;
                    }
                    let Some(fun) = c.number_u32() else {
                        break;
                    };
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
                if rest.get(2) == Some(&b'a') {
                    break;
                }
                continue;
            }
            match b2 {
                b'i' => match rest.get(3) {
                    Some(&b'e') => {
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
                    Some(&b'n') => {
                        let Some(after_line) = self.fast_name_step(rest) else {
                            break;
                        };
                        count += 1;
                        rest = after_line;
                    }
                    _ => break,
                },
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
                        let Some(l0) = self.level_map.get_dense(u64::from(u0)) else {
                            break;
                        };
                        if c.take(br#"]},"ie":"#).is_some() {
                            let Some(after_line) = ie.match_with_end(c.0) else {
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
                            let Some(l1) = self.level_map.get_dense(u64::from(u1)) else {
                                break;
                            };
                            if c.take(br#"]},"ie":"#).is_some() {
                                let Some(after_line) = ie.match_with_end(c.0) else {
                                    break;
                                };
                                let Some(pushed) = self.sink.push_const_2_fast(name_id, l0, l1)
                                else {
                                    break;
                                };
                                debug_assert_eq!(pushed, cur);
                                cur += 1;
                                ie.inc(cur);
                                count += 1;
                                rest = after_line;
                            } else if c.0.first() == Some(&b',') {
                                let Some(after_line) =
                                    self.fast_const_many(c.0, name_id, l0, l1, &ie, cur)
                                else {
                                    break;
                                };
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
                    } else {
                        break;
                    }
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

    #[inline(never)]
    pub(super) fn compact_line<'a>(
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
}
