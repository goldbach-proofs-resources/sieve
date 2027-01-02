//! Zero-allocation fast-path decoders (`Compact`, `AsciiIe`, `fast_expr_run`, `compact_line`).
//! Any unrecognized key ordering, escape, or future version field falls back to `schema.rs`.
use super::schema::NdjsonParser;
use super::sink::NdjsonSink;
use crate::types::*;
use memchr::memchr2;

pub(super) struct Compact<'a>(pub(super) &'a [u8]);

#[inline(always)]
pub(super) fn load_u64(s: &[u8]) -> u64 {
    let bytes: [u8; 8] = s[..8].try_into().unwrap();
    u64::from_le_bytes(bytes)
}

#[inline(always)]
pub(super) fn load_u32(s: &[u8]) -> u32 {
    let bytes: [u8; 4] = s[..4].try_into().unwrap();
    u32::from_le_bytes(bytes)
}

/// Decode 8 pre-validated little-endian ASCII digits (`'1'..='9'` followed by 7 `'0'..='9'`)
/// into `u32` with zero `tzcnt` and zero variable shift. Returns `None` on any non-digit or
/// leading `'0'`.
#[inline(always)]
pub(super) fn parse_u32_exact8(x: u64) -> Option<u32> {
    const SUB_NZ: u64 = 0x3030_3030_3030_3031;
    const ADD_9: u64 = 0x4646_4646_4646_4646;
    const MASK: u64 = 0x8080_8080_8080_8080;
    if ((x.wrapping_sub(SUB_NZ) | x.wrapping_add(ADD_9)) & MASK) != 0 {
        return None;
    }
    let d = x.wrapping_sub(0x3030_3030_3030_3030);
    let v = (d.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let v = (v.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    Some((v.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32)
}

/// Fused 2-lane exact 8-digit SWAR decoder: combines both ASCII digit & non-zero leading checks
/// into a single branch and exposes both 3-stage multiplies in one basic block for SLP vectorization.
#[inline(always)]
pub(super) fn parse_u32_exact8_pair(a: u64, b: u64) -> Option<(u32, u32)> {
    const SUB_NZ: u64 = 0x3030_3030_3030_3031;
    const ADD_9: u64 = 0x4646_4646_4646_4646;
    const MASK: u64 = 0x8080_8080_8080_8080;
    let bad = (a.wrapping_sub(SUB_NZ) | a.wrapping_add(ADD_9))
        | (b.wrapping_sub(SUB_NZ) | b.wrapping_add(ADD_9));
    if (bad & MASK) != 0 {
        return None;
    }
    let da = a.wrapping_sub(0x3030_3030_3030_3030);
    let db = b.wrapping_sub(0x3030_3030_3030_3030);
    let va = (da.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let vb = (db.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let va = (va.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    let vb = (vb.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    let ra = (va.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32;
    let rb = (vb.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32;
    Some((ra, rb))
}

/// Decode 7 pre-validated little-endian ASCII digits in the low 7 bytes of `x`
/// (`'1'..='9'` followed by 6 `'0'..='9'`) into `u32` with zero `tzcnt` and constant shift.
#[inline(always)]
pub(super) fn parse_u32_exact7(x: u64) -> Option<u32> {
    const SUB_NZ: u64 = 0x0030_3030_3030_3031;
    const ADD_9: u64 = 0x0046_4646_4646_4646;
    const MASK: u64 = 0x0080_8080_8080_8080;
    let x7 = x & 0x00ff_ffff_ffff_ffff;
    if ((x7.wrapping_sub(SUB_NZ) | x7.wrapping_add(ADD_9)) & MASK) != 0 {
        return None;
    }
    let d = x7.wrapping_sub(0x0030_3030_3030_3030) << 8;
    let v = (d.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let v = (v.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    Some((v.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32)
}

/// Fused 2-lane exact 7-digit SWAR decoder.
#[inline(always)]
pub(super) fn parse_u32_exact7_pair(a: u64, b: u64) -> Option<(u32, u32)> {
    const SUB_NZ: u64 = 0x0030_3030_3030_3031;
    const ADD_9: u64 = 0x0046_4646_4646_4646;
    const MASK: u64 = 0x0080_8080_8080_8080;
    let a7 = a & 0x00ff_ffff_ffff_ffff;
    let b7 = b & 0x00ff_ffff_ffff_ffff;
    let bad = (a7.wrapping_sub(SUB_NZ) | a7.wrapping_add(ADD_9))
        | (b7.wrapping_sub(SUB_NZ) | b7.wrapping_add(ADD_9));
    if (bad & MASK) != 0 {
        return None;
    }
    let da = a7.wrapping_sub(0x0030_3030_3030_3030) << 8;
    let db = b7.wrapping_sub(0x0030_3030_3030_3030) << 8;
    let va = (da.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let vb = (db.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let va = (va.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    let vb = (vb.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    let ra = (va.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32;
    let rb = (vb.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32;
    Some((ra, rb))
}

/// Pure-safe SWAR 1..=8-digit decimal parser over a pre-loaded 8-byte little-endian word.
/// Rejects empty runs (`n == 0`) and leading zeros (`"01"`) while accepting `"0"` in a
/// single branchless multiply path. Caller must verify the byte immediately following the
/// returned digit count (`n`) is a non-digit delimiter (which simultaneously proves there
/// is no 9th digit when `n == 8`).
#[inline(always)]
pub(super) fn parse_u32_1to8(x: u64) -> Option<(u32, usize)> {
    let d = x.wrapping_sub(0x3030_3030_3030_3030);
    let d0 = d as u8;
    let bad = (d | d.wrapping_add(0x7676_7676_7676_7676)) & 0x8080_8080_8080_8080;
    let tz = bad.trailing_zeros();
    if d0.wrapping_sub(1) >= 9 && (d0 != 0 || tz != 15) {
        return None;
    }
    let v = d << (64 - (tz & !7));
    let v = (v.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
    let v = (v.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
    let value = (v.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32;
    Some((value, (tz >> 3) as usize))
}

impl<'a> Compact<'a> {
    #[inline(always)]
    pub(super) fn take(&mut self, literal: &[u8]) -> Option<()> {
        self.0 = self.0.strip_prefix(literal)?;
        Some(())
    }

    /// Scan an unescaped, control-char-free JSON string body immediately after the opening `"`,
    /// advancing past the closing `"` and returning raw bytes without UTF-8 validation.
    #[inline]
    pub(super) fn unescaped_str_bytes(&mut self) -> Option<&'a [u8]> {
        let bytes = self.0;
        let fast_limit = bytes.len().min(32);
        let mut i = 0usize;
        while i < fast_limit {
            let b = bytes[i];
            if b == b'"' {
                self.0 = &bytes[i + 1..];
                return Some(&bytes[..i]);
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
        self.0 = &bytes[end + 1..];
        Some(&bytes[..end])
    }

    /// Called just after the opening quote. Leave escapes and invalid strings
    /// to JsonCursor, including a newline before the closing quote.
    #[inline]
    pub(super) fn unescaped_str(&mut self) -> Option<&'a str> {
        let raw = self.unescaped_str_bytes()?;
        std::str::from_utf8(raw).ok()
    }

    /// Specialized SWAR 1..=10-digit unsigned decimal parser for `u32` IDs (`0..=u32::MAX`)
    /// with strict RFC 8259 leading-zero rejection and exact overflow checks.
    ///
    /// Checks `(bad == 0) & (s[8] is digit)` branchlessly when `s.len() >= 9` so 8-digit
    /// Mathlib IDs (`10M..99.99M`) stay strictly inline without jumping into cold PGO blocks
    /// trained on `< 10M` Init/Std corpora.
    #[inline(always)]
    pub(super) fn number_u32(&mut self) -> Option<u32> {
        let s = self.0;
        if s.len() >= 9 {
            let x = load_u64(s);
            let d = x.wrapping_sub(0x3030_3030_3030_3030);
            let d0 = d as u8;
            let bad = (d | d.wrapping_add(0x7676_7676_7676_7676)) & 0x8080_8080_8080_8080;
            let tz = bad.trailing_zeros();
            if d0.wrapping_sub(1) >= 9 {
                if d0 == 0 && tz == 15 {
                    self.0 = &s[1..];
                    return Some(0);
                }
                return None;
            }
            let v = d << (64 - (tz & !7));
            let v = (v.wrapping_mul(2561) >> 8) & 0x00ff_00ff_00ff_00ff;
            let v = (v.wrapping_mul(6_553_601) >> 16) & 0x0000_ffff_0000_ffff;
            let value = (v.wrapping_mul(0x0000_2710_0000_0001) >> 32) as u32;
            if (bad == 0) & (s[8].wrapping_sub(b'0') <= 9) {
                return self.number_u32_9plus(s, value);
            }
            self.0 = &s[(tz >> 3) as usize..];
            return Some(value);
        }
        self.number_u32_short()
    }

    #[cold]
    #[inline(never)]
    fn number_u32_9plus(&mut self, s: &'a [u8], mut value: u32) -> Option<u32> {
        let d8 = s[8].wrapping_sub(b'0');
        value = value * 10 + u32::from(d8);
        let mut used = 9usize;
        let d9 = s.get(9).copied().unwrap_or(0).wrapping_sub(b'0');
        if d9 <= 9 {
            if s.get(10).is_some_and(u8::is_ascii_digit) {
                return None;
            }
            value = value.checked_mul(10)?.checked_add(u32::from(d9))?;
            used = 10;
        }
        self.0 = &s[used..];
        Some(value)
    }

    #[cold]
    #[inline(never)]
    fn number_u32_short(&mut self) -> Option<u32> {
        u32::try_from(self.number()?).ok()
    }

    #[inline(always)]
    pub(super) fn binder_u32(&mut self) -> Option<(BinderInfo, u32, u32, u32)> {
        const PFX_LO: u64 = u64::from_le_bytes(*b"{\"binder");
        const PFX_HI: u64 = u64::from_le_bytes(*b"rInfo\":\"");
        const BI_DEFAULT: u64 = u64::from_le_bytes(*b"default\"");
        const BI_IMPLICIT: u64 = u64::from_le_bytes(*b"implicit");
        const BI_INST_LO: u64 = u64::from_le_bytes(*b"instImpl");
        const BI_INST_HI: u64 = u64::from_le_bytes(*b"mplicit\"");
        const BI_STRICT_LO: u64 = u64::from_le_bytes(*b"strictIm");
        const BI_STRICT_HI: u64 = u64::from_le_bytes(*b"mplicit\"");
        const SEP_BODY: u64 = u64::from_le_bytes(*b",\"body\":");
        const SEP_NAME: u64 = u64::from_le_bytes(*b",\"name\":");
        const SEP_TYPE: u64 = u64::from_le_bytes(*b",\"type\":");

        let s = self.0;
        if s.len() >= 96 {
            let w: &[u8; 96] = s[..96].try_into().unwrap();
            if ((load_u64(&w[0..]) ^ PFX_LO) | (load_u64(&w[7..]) ^ PFX_HI)) != 0 {
                return None;
            }
            let bi0 = load_u64(&w[15..]);
            let (info, mut p) = if bi0 == BI_DEFAULT {
                (BinderInfo::Default, 23usize)
            } else if bi0 == BI_IMPLICIT && w[23] == b'"' {
                (BinderInfo::Implicit, 24usize)
            } else if bi0 == BI_INST_LO && load_u64(&w[20..]) == BI_INST_HI {
                (BinderInfo::InstImplicit, 28usize)
            } else if bi0 == BI_STRICT_LO && load_u64(&w[22..]) == BI_STRICT_HI {
                (BinderInfo::StrictImplicit, 30usize)
            } else {
                return None;
            };
            if load_u64(&w[p..]) != SEP_BODY {
                return None;
            }
            p += 8;
            let body = if load_u64(&w[p + 8..]) == SEP_NAME {
                let v = parse_u32_exact8(load_u64(&w[p..]))?;
                p += 16;
                v
            } else {
                let (mut body, n1) = parse_u32_1to8(load_u64(&w[p..]))?;
                p += n1;
                if load_u64(&w[p..]) != SEP_NAME {
                    if n1 == 8 {
                        let d8 = w[p].wrapping_sub(b'0');
                        if d8 <= 9 {
                            body = body * 10 + u32::from(d8);
                            p += 1;
                            if load_u64(&w[p..]) != SEP_NAME {
                                return if w[p].wrapping_sub(b'0') <= 9 {
                                    self.binder_u32_slow()
                                } else {
                                    None
                                };
                            }
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                p += 8;
                body
            };
            let (name, n2) = parse_u32_1to8(load_u64(&w[p..]))?;
            p += n2;
            if load_u64(&w[p..]) != SEP_TYPE {
                return if n2 == 8 && w[p].wrapping_sub(b'0') <= 9 {
                    self.binder_u32_slow()
                } else {
                    None
                };
            }
            p += 8;
            let ty = if w[p + 8] == b'}' && w[p + 7] != b'}' {
                if let Some(v) = parse_u32_exact8(load_u64(&w[p..])) {
                    p += 8;
                    v
                } else {
                    let (ty, n3) = parse_u32_1to8(load_u64(&w[p..]))?;
                    p += n3;
                    if w[p] != b'}' {
                        return None;
                    }
                    ty
                }
            } else {
                let (mut ty, n3) = parse_u32_1to8(load_u64(&w[p..]))?;
                p += n3;
                if w[p] != b'}' {
                    if n3 == 8 {
                        let d8 = w[p].wrapping_sub(b'0');
                        if d8 <= 9 {
                            ty = ty * 10 + u32::from(d8);
                            p += 1;
                            if w[p] != b'}' {
                                return if w[p].wrapping_sub(b'0') <= 9 {
                                    self.binder_u32_slow()
                                } else {
                                    None
                                };
                            }
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                }
                ty
            };
            self.0 = &s[p + 1..];
            return Some((info, body, name, ty));
        }
        self.binder_u32_slow()
    }

    #[cold]
    #[inline(never)]
    fn binder_u32_slow(&mut self) -> Option<(BinderInfo, u32, u32, u32)> {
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
            let x = load_u64(s);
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
    pub(super) val: u32,
    pub(super) head4: u32,
    pub(super) tail8: u64,
    pub(super) tot: u8,
}

impl AsciiIe {
    pub(super) fn new() -> Self {
        let mut s = Self {
            val: u32::MAX,
            head4: 0,
            tail8: 0,
            tot: 0,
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
        let mut buf = [0u8; 12];
        buf[..dlen].copy_from_slice(&tmp[pos..10]);
        buf[dlen] = b'}';
        buf[dlen + 1] = b'\n';
        let tot = dlen + 2;
        self.tot = tot as u8;
        if tot >= 8 {
            self.head4 = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            let off = tot - 8;
            self.tail8 = u64::from_le_bytes([
                buf[off],
                buf[off + 1],
                buf[off + 2],
                buf[off + 3],
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ]);
        } else {
            self.head4 = 0;
            self.tail8 = u64::from_le_bytes([
                buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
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
                let h = load_u32(s);
                let t = load_u64(&s[off..]);
                if h == self.head4 && t == self.tail8 {
                    return Some(&s[tot..]);
                }
            }
            return None;
        }
        let buf = self.tail8.to_le_bytes();
        s.strip_prefix(&buf[..tot])
    }

    #[inline(always)]
    pub(super) fn match_digits<'b>(&self, s: &'b [u8]) -> Option<&'b [u8]> {
        let tot = self.tot as usize;
        let dlen = tot - 2;
        if tot >= 8 {
            if s.len() >= tot {
                let off = tot - 8;
                let h = load_u32(s);
                let t = load_u64(&s[off..]);
                if h == self.head4 && ((t ^ self.tail8) << 16) == 0 {
                    return Some(&s[dlen..]);
                }
            }
            return None;
        }
        let buf = self.tail8.to_le_bytes();
        s.strip_prefix(&buf[..dlen])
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

/// Decoded canonical `{"in":N,"str":...}` / `{"in":N,"num":...}` record from a 64-byte window.
pub(super) enum SwarNameRec<'a> {
    AsciiStr {
        id: u32,
        pre: u32,
        #[cfg(feature = "native-io")]
        str_off: usize,
        s: crate::arena::names::AsciiNameBytes<'a>,
        adv: usize,
    },
    Str {
        id: u32,
        pre: u32,
        str_off: usize,
        str_len: usize,
        adv: usize,
    },
    Num {
        id: u32,
        pre: u32,
        num: u64,
        adv: usize,
    },
}

/// Shared word-level SWAR decoder for canonical `{"in":N,"str":{"pre":P,"str":"..."}}` and
/// `{"in":N,"num":{"i":V,"pre":P}}` name lines (used by both serial `fast_name_run` and
/// parallel `fast_name_run_slab`).
#[inline(always)]
pub(super) fn decode_name_64(rest: &[u8]) -> Option<SwarNameRec<'_>> {
    const PFX_IN: u64 = u64::from_le_bytes(*b"{\"in\":\0\0");
    const STR_PRE_0: u64 = u64::from_le_bytes(*b",\"str\":{");
    const STR_PRE_1: u64 = u64::from_le_bytes(*b"\"pre\":\0\0");
    const SEP_STR: u64 = u64::from_le_bytes(*b",\"str\":\"");
    const MASK_6: u64 = 0x0000_ffff_ffff_ffff;
    const _: () = assert!(b",\"str\":{\"pre\":".len() == 14);
    const _: () = assert!(b",\"str\":\"".len() == 8);

    let w: &[u8; 64] = rest.get(..64)?.try_into().ok()?;
    if (load_u64(&w[0..]) & MASK_6) != PFX_IN {
        return None;
    }
    let (id, n1) = parse_u32_1to8(load_u64(&w[6..]))?;
    let p1 = 6 + n1;
    if ((load_u64(&w[p1..]) ^ STR_PRE_0) | ((load_u64(&w[p1 + 8..]) ^ STR_PRE_1) & MASK_6)) == 0 {
        let p_pre = p1 + 14;
        let (pre, n2) = parse_u32_1to8(load_u64(&w[p_pre..]))?;
        let p2 = p_pre + n2;
        if load_u64(&w[p2..]) != SEP_STR {
            return None;
        }
        let s_start = p2 + 8;
        if let Some((ascii_s, q_off)) =
            crate::arena::names::AsciiNameBytes::scan_json_str_64(w, s_start)
        {
            return Some(SwarNameRec::AsciiStr {
                id,
                pre,
                #[cfg(feature = "native-io")]
                str_off: s_start,
                s: ascii_s,
                adv: q_off + 4,
            });
        }
        let mut c = Compact(&rest[s_start..]);
        let raw_bytes = c.unescaped_str_bytes()?;
        c.take(b"}}\n")?;
        return Some(SwarNameRec::Str {
            id,
            pre,
            str_off: s_start,
            str_len: raw_bytes.len(),
            adv: rest.len() - c.0.len(),
        });
    }
    let mut c = Compact(&rest[p1..]);
    c.take(br#","num":{"i":"#)?;
    let num = c.number()?;
    c.take(br#","pre":"#)?;
    let pre = c.number_u32()?;
    c.take(b"}}\n")?;
    Some(SwarNameRec::Num {
        id,
        pre,
        num,
        adv: rest.len() - c.0.len(),
    })
}

/// Shared word-level SWAR decoder for one canonical `{"app":{"arg":A,"fn":F},"ie":I}\n` line
/// with `TOT in {8, 9, 10}` (`ie` of 6, 7, or 8 digits), shared across serial and parallel runs.
#[inline(always)]
pub(super) fn decode_app_fixed_64<const TOT: usize>(
    w: &[u8; 64],
    sep_ie_word: u64,
    tail8: u64,
) -> Option<(u32, u32, usize)> {
    const PFX_LO: u64 = u64::from_le_bytes(*b"{\"app\":{");
    const PFX_HI: u64 = u64::from_le_bytes(*b":{\"arg\":");
    const SEP_FN: u64 = u64::from_le_bytes(*b",\"fn\":\0\0");
    const MASK_6: u64 = 0x0000_ffff_ffff_ffff;

    if ((load_u64(&w[0..]) ^ PFX_LO) | (load_u64(&w[6..]) ^ PFX_HI)) != 0 {
        return None;
    }
    if TOT == 10 && (load_u64(&w[22..]) & MASK_6) == SEP_FN {
        if w[36] == b'}' {
            let ie_diff = (load_u64(&w[37..]) ^ sep_ie_word) | (load_u64(&w[45..]) ^ tail8);
            if ie_diff != 0 {
                return None;
            }
            let (arg, fun) = parse_u32_exact8_pair(load_u64(&w[14..]), load_u64(&w[28..]))?;
            Some((fun, arg, 53usize))
        } else {
            let arg = parse_u32_exact8(load_u64(&w[14..]))?;
            let (fun, n2) = parse_u32_1to8(load_u64(&w[28..]))?;
            let p_sep2 = 28 + n2;
            let ie_diff = (load_u64(&w[p_sep2 + 1..]) ^ sep_ie_word)
                | (load_u64(&w[p_sep2 + 9..]) ^ tail8)
                | u64::from(w[p_sep2] ^ b'}');
            if ie_diff != 0 {
                return None;
            }
            Some((fun, arg, p_sep2 + 17))
        }
    } else if TOT == 9 && (load_u64(&w[21..]) & MASK_6) == SEP_FN {
        if w[34] == b'}' {
            let ie_diff = (load_u64(&w[34..]) ^ sep_ie_word) | (load_u64(&w[42..]) ^ tail8);
            if ie_diff != 0 {
                return None;
            }
            let (arg, fun) = parse_u32_exact7_pair(load_u64(&w[14..]), load_u64(&w[27..]))?;
            Some((fun, arg, 50usize))
        } else {
            let arg = parse_u32_exact7(load_u64(&w[14..]))?;
            let (fun, n2) = parse_u32_1to8(load_u64(&w[27..]))?;
            let p_sep2 = 27 + n2;
            let ie_diff =
                (load_u64(&w[p_sep2..]) ^ sep_ie_word) | (load_u64(&w[p_sep2 + 8..]) ^ tail8);
            if ie_diff != 0 {
                return None;
            }
            Some((fun, arg, p_sep2 + 16))
        }
    } else {
        let (arg, n1) = parse_u32_1to8(load_u64(&w[14..]))?;
        let p_sep1 = 14 + n1;
        if (load_u64(&w[p_sep1..]) & MASK_6) != SEP_FN {
            return None;
        }
        let p_fn = p_sep1 + 6;
        if TOT == 10 && w[p_fn + 8] == b'}' {
            let p_sep2 = p_fn + 8;
            let ie_diff =
                (load_u64(&w[p_sep2 + 1..]) ^ sep_ie_word) | (load_u64(&w[p_sep2 + 9..]) ^ tail8);
            if ie_diff != 0 {
                return None;
            }
            let fun = parse_u32_exact8(load_u64(&w[p_fn..]))?;
            return Some((fun, arg, p_sep2 + 17));
        }
        let (fun, n2) = if TOT == 9 && w[p_fn + 7] == b'}' {
            (parse_u32_exact7(load_u64(&w[p_fn..]))?, 7usize)
        } else {
            parse_u32_1to8(load_u64(&w[p_fn..]))?
        };
        let p_sep2 = p_fn + n2;
        let ie_diff = match TOT {
            8 => (load_u64(&w[p_sep2..]) ^ sep_ie_word) | (load_u64(&w[p_sep2 + 7..]) ^ tail8),
            9 => (load_u64(&w[p_sep2..]) ^ sep_ie_word) | (load_u64(&w[p_sep2 + 8..]) ^ tail8),
            _ => {
                (load_u64(&w[p_sep2 + 1..]) ^ sep_ie_word)
                    | (load_u64(&w[p_sep2 + 9..]) ^ tail8)
                    | u64::from(w[p_sep2] ^ b'}')
            }
        };
        if ie_diff != 0 {
            return None;
        }
        Some((fun, arg, p_sep2 + 7 + TOT))
    }
}

/// Shared word-level SWAR decoder for one canonical 9-digit `TOT = 11` `app` line,
/// shared across serial `fast_app_run_9` and parallel `fast_app_run_slab_9`.
#[inline(always)]
pub(super) fn decode_app_9_64(
    w: &[u8; 64],
    sep_ie_d01: u64,
    head_d2: u8,
    tail8: u64,
) -> Option<(u32, u32, usize)> {
    const PFX_LO: u64 = u64::from_le_bytes(*b"{\"app\":{");
    const PFX_HI: u64 = u64::from_le_bytes(*b":{\"arg\":");
    const SEP_FN: u64 = u64::from_le_bytes(*b",\"fn\":\0\0");
    const MASK_6: u64 = 0x0000_ffff_ffff_ffff;

    if ((load_u64(&w[0..]) ^ PFX_LO) | (load_u64(&w[6..]) ^ PFX_HI)) != 0 {
        return None;
    }
    if (load_u64(&w[23..]) & MASK_6) == SEP_FN {
        if w[38] == b'}' {
            let ie_diff = (load_u64(&w[39..]) ^ sep_ie_d01)
                | (load_u64(&w[48..]) ^ tail8)
                | u64::from(w[47] ^ head_d2);
            let d1 = w[22].wrapping_sub(b'0');
            let d2 = w[37].wrapping_sub(b'0');
            if ie_diff != 0 || d1.max(d2) > 9 {
                return None;
            }
            let (arg8, fun8) = parse_u32_exact8_pair(load_u64(&w[14..]), load_u64(&w[29..]))?;
            Some((
                fun8 * 10 + u32::from(d2),
                arg8 * 10 + u32::from(d1),
                56usize,
            ))
        } else if w[37] == b'}' {
            let ie_diff = (load_u64(&w[38..]) ^ sep_ie_d01)
                | (load_u64(&w[47..]) ^ tail8)
                | u64::from(w[46] ^ head_d2);
            let d1 = w[22].wrapping_sub(b'0');
            if ie_diff != 0 || d1 > 9 {
                return None;
            }
            let (arg8, fun) = parse_u32_exact8_pair(load_u64(&w[14..]), load_u64(&w[29..]))?;
            Some((fun, arg8 * 10 + u32::from(d1), 55usize))
        } else {
            let arg8 = parse_u32_exact8(load_u64(&w[14..]))?;
            let d1 = w[22].wrapping_sub(b'0');
            if d1 > 9 {
                return None;
            }
            let (fun, n2) = parse_u32_1to8(load_u64(&w[29..]))?;
            let p_sep2 = 29 + n2;
            let ie_diff = (load_u64(&w[p_sep2 + 1..]) ^ sep_ie_d01)
                | (load_u64(&w[p_sep2 + 10..]) ^ tail8)
                | u64::from((w[p_sep2] ^ b'}') | (w[p_sep2 + 9] ^ head_d2));
            if ie_diff != 0 {
                return None;
            }
            Some((fun, arg8 * 10 + u32::from(d1), p_sep2 + 18))
        }
    } else if (load_u64(&w[22..]) & MASK_6) == SEP_FN && w[37] == b'}' {
        let ie_diff = (load_u64(&w[38..]) ^ sep_ie_d01)
            | (load_u64(&w[47..]) ^ tail8)
            | u64::from(w[46] ^ head_d2);
        let d2 = w[36].wrapping_sub(b'0');
        if ie_diff != 0 || d2 > 9 {
            return None;
        }
        let (arg, fun8) = parse_u32_exact8_pair(load_u64(&w[14..]), load_u64(&w[28..]))?;
        Some((fun8 * 10 + u32::from(d2), arg, 55usize))
    } else {
        let (arg, n1) = parse_u32_1to8(load_u64(&w[14..]))?;
        let p_sep1 = 14 + n1;
        if (load_u64(&w[p_sep1..]) & MASK_6) != SEP_FN {
            return None;
        }
        let p_fn = p_sep1 + 6;
        let (fun, n2) = if w[p_fn + 9] == b'}' {
            let fun8 = parse_u32_exact8(load_u64(&w[p_fn..]))?;
            let d8 = w[p_fn + 8].wrapping_sub(b'0');
            if d8 > 9 {
                return None;
            }
            (fun8 * 10 + u32::from(d8), 9usize)
        } else if w[p_fn + 8] == b'}' {
            (parse_u32_exact8(load_u64(&w[p_fn..]))?, 8usize)
        } else {
            parse_u32_1to8(load_u64(&w[p_fn..]))?
        };
        let p_sep2 = p_fn + n2;
        let ie_diff = (load_u64(&w[p_sep2 + 1..]) ^ sep_ie_d01)
            | (load_u64(&w[p_sep2 + 10..]) ^ tail8)
            | u64::from((w[p_sep2] ^ b'}') | (w[p_sep2 + 9] ^ head_d2));
        if ie_diff != 0 {
            return None;
        }
        Some((fun, arg, p_sep2 + 18))
    }
}

impl<S: NdjsonSink> NdjsonParser<S> {
    /// Outlined fast-path loop for consecutive canonical `{"in":N,"str":...}\n` and
    /// `{"in":N,"num":...}\n` name definitions so contiguous name blocks stay out of `fast_expr_run`.
    #[inline(never)]
    fn fast_name_run<'a>(&mut self, mut rest: &'a [u8]) -> (&'a [u8], usize) {
        let Some(mut cur_name) = self.name_map.direct_len() else {
            return (rest, 0);
        };
        let mut count = 0usize;
        while rest.len() >= 64 {
            let Some(rec) = decode_name_64(rest) else {
                break;
            };
            match rec {
                SwarNameRec::AsciiStr {
                    id, pre, s, adv, ..
                } => {
                    if id != cur_name || pre >= cur_name {
                        break;
                    }
                    let Ok(interned) = self.sink.intern_name_ascii(NameId(pre), s) else {
                        break;
                    };
                    let direct_ok = self.name_map.set_direct_unchecked_fresh(id, interned.0);
                    count += 1;
                    rest = &rest[adv..];
                    if !direct_ok {
                        return (rest, count);
                    }
                    cur_name = id + 1;
                }
                SwarNameRec::Str {
                    id,
                    pre,
                    str_off,
                    str_len,
                    adv,
                } => {
                    if id != cur_name || pre >= cur_name {
                        break;
                    }
                    let Ok(name_str) = std::str::from_utf8(&rest[str_off..str_off + str_len])
                    else {
                        break;
                    };
                    let Ok(interned) = self.sink.intern_name_str(NameId(pre), name_str) else {
                        break;
                    };
                    let direct_ok = self.name_map.set_direct_unchecked_fresh(id, interned.0);
                    count += 1;
                    rest = &rest[adv..];
                    if !direct_ok {
                        return (rest, count);
                    }
                    cur_name = id + 1;
                }
                SwarNameRec::Num { id, pre, num, adv } => {
                    if id != cur_name || pre >= cur_name {
                        break;
                    }
                    let Ok(interned) = self.sink.intern_name_num(NameId(pre), num) else {
                        break;
                    };
                    let direct_ok = self.name_map.set_direct_unchecked_fresh(id, interned.0);
                    count += 1;
                    rest = &rest[adv..];
                    if !direct_ok {
                        return (rest, count);
                    }
                    cur_name = id + 1;
                }
            }
        }
        while let Some(after_pfx) = rest.strip_prefix(br#"{"in":"#) {
            let mut c = Compact(after_pfx);
            let Some(id) = c.number_u32() else {
                break;
            };
            if id != cur_name {
                break;
            }
            if c.take(br#","str":{"pre":"#).is_some() {
                let Some(pre) = c.number_u32() else {
                    break;
                };
                if pre >= cur_name || c.take(br#","str":""#).is_none() {
                    break;
                }
                let Some(name_str) = c.unescaped_str() else {
                    break;
                };
                if c.take(b"}}\n").is_none() {
                    break;
                }
                let Ok(interned) = self.sink.intern_name_str(NameId(pre), name_str) else {
                    break;
                };
                let direct_ok = self.name_map.set_direct_unchecked_fresh(id, interned.0);
                count += 1;
                rest = c.0;
                if !direct_ok {
                    return (rest, count);
                }
                cur_name = id + 1;
            } else if c.take(br#","num":{"i":"#).is_some() {
                let Some(num) = c.number() else {
                    break;
                };
                if c.take(br#","pre":"#).is_none() {
                    break;
                }
                let Some(pre) = c.number_u32() else {
                    break;
                };
                if pre >= cur_name || c.take(b"}}\n").is_none() {
                    break;
                }
                let Ok(interned) = self.sink.intern_name_num(NameId(pre), num) else {
                    break;
                };
                let direct_ok = self.name_map.set_direct_unchecked_fresh(id, interned.0);
                count += 1;
                rest = c.0;
                if !direct_ok {
                    return (rest, count);
                }
                cur_name = id + 1;
            } else {
                break;
            }
        }
        (rest, count)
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

    #[cold]
    #[inline(never)]
    fn fast_app_run_8_generic<'a>(
        &mut self,
        mut rest: &'a [u8],
        cur: &mut u32,
        ie: &mut AsciiIe,
    ) -> (&'a [u8], usize) {
        const PFX_LO: u64 = u64::from_le_bytes(*b"{\"app\":{");
        const PFX_HI: u64 = u64::from_le_bytes(*b":{\"arg\":");
        const SEP_FN: u64 = u64::from_le_bytes(*b",\"fn\":\0\0");
        const MASK_6: u64 = 0x0000_ffff_ffff_ffff;
        const SEP_IE: u64 = u64::from_le_bytes(*b"},\"ie\":\0");
        const MASK_7: u64 = 0x00ff_ffff_ffff_ffff;

        let mut c = *cur;
        let mut tot = ie.tot as usize;
        if !(8..=10).contains(&tot) {
            return (rest, 0);
        }
        let mut off = tot - 8;
        let mut head4 = ie.head4;
        let mut tail8 = ie.tail8;
        let mut count = 0usize;

        while c < 100_000_000 && rest.len() >= 64 {
            let w: &[u8; 64] = rest[..64].try_into().unwrap();
            if ((load_u64(&w[0..]) ^ PFX_LO) | (load_u64(&w[6..]) ^ PFX_HI)) != 0 {
                break;
            }
            let Some((arg, n1)) = parse_u32_1to8(load_u64(&w[14..])) else {
                break;
            };
            let p_sep1 = 14 + n1;
            if (load_u64(&w[p_sep1..]) & MASK_6) != SEP_FN {
                break;
            }
            let p_fn = p_sep1 + 6;
            let Some((fun, n2)) = parse_u32_1to8(load_u64(&w[p_fn..])) else {
                break;
            };
            if fun >= c || arg >= c {
                break;
            }
            let p_sep2 = p_fn + n2;
            if (load_u64(&w[p_sep2..]) & MASK_7) != SEP_IE {
                break;
            }
            let p_ie = p_sep2 + 7;
            if load_u32(&w[p_ie..]) != head4 || load_u64(&w[p_ie + off..]) != tail8 {
                break;
            }
            let Some(pushed) = self.sink.push_app_fast(fun, arg) else {
                break;
            };
            debug_assert_eq!(pushed, c);
            c += 1;
            count += 1;
            let adv = (p_ie + tot).min(64);
            rest = &rest[adv..];
            if ((tail8 >> 40) as u8) < b'9' {
                tail8 += 1u64 << 40;
            } else if ((tail8 >> 32) as u8) < b'9' {
                tail8 = tail8 - (9u64 << 40) + (1u64 << 32);
            } else {
                ie.set(c);
                tot = (ie.tot as usize).min(10);
                off = tot.saturating_sub(8);
                head4 = ie.head4;
                tail8 = ie.tail8;
            }
        }
        *cur = c;
        ie.val = c;
        ie.head4 = head4;
        ie.tail8 = tail8;
        (rest, count)
    }

    #[cold]
    #[inline(never)]
    fn fast_app_run_9_generic<'a>(
        &mut self,
        mut rest: &'a [u8],
        cur: &mut u32,
        ie: &mut AsciiIe,
    ) -> (&'a [u8], usize) {
        const PFX_LO: u64 = u64::from_le_bytes(*b"{\"app\":{");
        const PFX_HI: u64 = u64::from_le_bytes(*b":{\"arg\":");
        const SEP_FN: u64 = u64::from_le_bytes(*b",\"fn\":\0\0");
        const MASK_6: u64 = 0x0000_ffff_ffff_ffff;
        const SEP_IE: u64 = u64::from_le_bytes(*b"},\"ie\":\0");
        const MASK_7: u64 = 0x00ff_ffff_ffff_ffff;

        let mut c = *cur;
        let mut tot = ie.tot as usize;
        if !(8..=12).contains(&tot) {
            return (rest, 0);
        }
        let mut off = tot - 8;
        let mut head4 = ie.head4;
        let mut tail8 = ie.tail8;
        let mut count = 0usize;

        while rest.len() >= 64 {
            let w: &[u8; 64] = rest[..64].try_into().unwrap();
            if ((load_u64(&w[0..]) ^ PFX_LO) | (load_u64(&w[6..]) ^ PFX_HI)) != 0 {
                break;
            }
            let Some((mut arg, mut n1)) = parse_u32_1to8(load_u64(&w[14..])) else {
                break;
            };
            if n1 == 8 {
                let d8 = w[22].wrapping_sub(b'0');
                if d8 <= 9 {
                    arg = arg * 10 + u32::from(d8);
                    n1 = 9;
                }
            }
            let p_sep1 = 14 + n1;
            if (load_u64(&w[p_sep1..]) & MASK_6) != SEP_FN {
                break;
            }
            let p_fn = p_sep1 + 6;
            let Some((mut fun, mut n2)) = parse_u32_1to8(load_u64(&w[p_fn..])) else {
                break;
            };
            if n2 == 8 {
                let d8 = w[p_fn + 8].wrapping_sub(b'0');
                if d8 <= 9 {
                    fun = fun * 10 + u32::from(d8);
                    n2 = 9;
                }
            }
            if fun >= c || arg >= c {
                break;
            }
            let p_sep2 = p_fn + n2;
            if (load_u64(&w[p_sep2..]) & MASK_7) != SEP_IE {
                break;
            }
            let p_ie = p_sep2 + 7;
            if load_u32(&w[p_ie..]) != head4 || load_u64(&w[p_ie + off..]) != tail8 {
                break;
            }
            let Some(pushed) = self.sink.push_app_fast(fun, arg) else {
                break;
            };
            debug_assert_eq!(pushed, c);
            c += 1;
            count += 1;
            let adv = (p_ie + tot).min(64);
            rest = &rest[adv..];
            if ((tail8 >> 40) as u8) < b'9' {
                tail8 += 1u64 << 40;
            } else if ((tail8 >> 32) as u8) < b'9' {
                tail8 = tail8 - (9u64 << 40) + (1u64 << 32);
            } else {
                ie.set(c);
                tot = (ie.tot as usize).min(12);
                off = tot.saturating_sub(8);
                head4 = ie.head4;
                tail8 = ie.tail8;
            }
        }
        *cur = c;
        ie.val = c;
        ie.head4 = head4;
        ie.tail8 = tail8;
        (rest, count)
    }

    /// Const-specialized register-resident decoder for consecutive canonical
    /// `{"app":{"arg":A,"fn":F},"ie":I}\n` lines with exact `ie` suffix length `TOT`
    /// (`8` -> `100_000..1_000_000`, `9` -> `1_000_000..10_000_000`, `10` -> `10_000_000..100_000_000`).
    ///
    /// Specializing `TOT` fuses `},"ie":` with the leading `ie` digit (`sep_ie_d0`) into a single
    /// 8-byte `u64` compare, eliminates per-line slice bounds checks and `tot`/`off`/`count` spills,
    /// and removes the `c < LIMIT` loop check (reaching `LIMIT` always wraps `"99" -> "00"`).
    #[inline(never)]
    fn fast_app_run_fixed<'a, const TOT: usize, const LIMIT: u32>(
        &mut self,
        mut rest: &'a [u8],
        cur: &mut u32,
        ie: &mut AsciiIe,
    ) -> (&'a [u8], usize) {
        const SEP_IE: u64 = u64::from_le_bytes(*b"},\"ie\":\0");
        const SEP_IE_6: u64 = u64::from_le_bytes(*b",\"ie\":\0\0");

        let start_c = *cur;
        if ie.tot as usize != TOT || start_c >= LIMIT {
            return (rest, 0);
        }
        let Some(mut writer) = self.sink.direct_app_writer() else {
            return self.fast_app_run_8_generic(rest, cur, ie);
        };
        if writer.len() != start_c as usize {
            return self.fast_app_run_8_generic(rest, cur, ie);
        }
        let mut head4 = ie.head4;
        let mut tail8 = ie.tail8;
        let mut sep_ie_word = if TOT == 10 {
            SEP_IE_6 | (u64::from(head4 as u16) << 48)
        } else {
            SEP_IE | (u64::from(head4 as u8) << 56)
        };

        while rest.len() >= 64 {
            let w: &[u8; 64] = rest[..64].try_into().unwrap();
            let Some((fun, arg, adv)) = decode_app_fixed_64::<TOT>(w, sep_ie_word, tail8) else {
                break;
            };
            if !writer.push_checked(fun, arg) {
                break;
            }
            rest = &rest[adv..];
            if ((tail8 >> 40) as u8) < b'9' {
                tail8 += 1u64 << 40;
            } else if ((tail8 >> 32) as u8) < b'9' {
                tail8 = tail8 - (9u64 << 40) + (1u64 << 32);
            } else {
                let c = writer.len() as u32;
                ie.set(c);
                head4 = ie.head4;
                tail8 = ie.tail8;
                sep_ie_word = if TOT == 10 {
                    SEP_IE_6 | (u64::from(head4 as u16) << 48)
                } else {
                    SEP_IE | (u64::from(head4 as u8) << 56)
                };
                if c >= LIMIT {
                    break;
                }
            }
        }
        let end_c = writer.len() as u32;
        *cur = end_c;
        ie.val = end_c;
        ie.head4 = head4;
        ie.tail8 = tail8;
        (rest, (end_c - start_c) as usize)
    }

    #[inline(always)]
    fn fast_app_run_8<'a>(
        &mut self,
        rest: &'a [u8],
        cur: &mut u32,
        ie: &mut AsciiIe,
    ) -> (&'a [u8], usize) {
        match ie.tot {
            10 => self.fast_app_run_fixed::<10, 100_000_000>(rest, cur, ie),
            9 => self.fast_app_run_fixed::<9, 10_000_000>(rest, cur, ie),
            8 => self.fast_app_run_fixed::<8, 1_000_000>(rest, cur, ie),
            _ => (rest, 0),
        }
    }

    /// Register-hoisted `TOT = 11` (`100_000_000 <= cur < 268_435_456`) decoder for 9-digit
    /// Mathlib `app` runs, eliminating `tot`/`off`/`count`/`MASK_7` spills and `.min(64)` clamps.
    #[inline(never)]
    fn fast_app_run_9<'a>(
        &mut self,
        mut rest: &'a [u8],
        cur: &mut u32,
        ie: &mut AsciiIe,
    ) -> (&'a [u8], usize) {
        const SEP_IE_6: u64 = u64::from_le_bytes(*b",\"ie\":\0\0");
        const LIMIT: u32 = 1 << 28;

        let start_c = *cur;
        if ie.tot != 11 || !(100_000_000..LIMIT).contains(&start_c) {
            return self.fast_app_run_9_generic(rest, cur, ie);
        }
        let Some(mut writer) = self.sink.direct_app_writer() else {
            return self.fast_app_run_9_generic(rest, cur, ie);
        };
        if writer.len() != start_c as usize {
            return self.fast_app_run_9_generic(rest, cur, ie);
        }
        let mut head4 = ie.head4;
        let mut tail8 = ie.tail8;
        let mut sep_ie_d01 = SEP_IE_6 | (u64::from(head4 as u16) << 48);
        let mut head_d2 = (head4 >> 16) as u8;

        while rest.len() >= 64 {
            let w: &[u8; 64] = rest[..64].try_into().unwrap();
            let Some((fun, arg, adv)) = decode_app_9_64(w, sep_ie_d01, head_d2, tail8) else {
                break;
            };
            if !writer.push_checked(fun, arg) {
                break;
            }
            rest = &rest[adv..];
            if ((tail8 >> 40) as u8) < b'9' {
                tail8 += 1u64 << 40;
            } else if ((tail8 >> 32) as u8) < b'9' {
                tail8 = tail8 - (9u64 << 40) + (1u64 << 32);
            } else {
                let c = writer.len() as u32;
                ie.set(c);
                head4 = ie.head4;
                tail8 = ie.tail8;
                sep_ie_d01 = SEP_IE_6 | (u64::from(head4 as u16) << 48);
                head_d2 = (head4 >> 16) as u8;
                if c >= LIMIT {
                    break;
                }
            }
        }
        let end_c = writer.len() as u32;
        *cur = end_c;
        ie.val = end_c;
        ie.head4 = head4;
        ie.tail8 = tail8;
        (rest, (end_c - start_c) as usize)
    }

    /// Word-level fixed-template decoder for canonical `const` records with 0, 1, or 2 universe
    /// level arguments (`{"const":{"name":N,"us":[...]},"ie":I}\n`) when `rest.len() >= 72` and
    /// `ie.tot >= 8`, continuing inline into `fast_const_many` for `>= 3` levels. Falls back
    /// cleanly (`None`) for `>= 9`-digit IDs or short tails.
    #[inline(always)]
    fn fast_const_word<'a>(&mut self, rest: &'a [u8], ie: &AsciiIe, cur: u32) -> Option<&'a [u8]> {
        const PFX0: u64 = u64::from_le_bytes(*b"{\"const\"");
        const PFX1: u64 = u64::from_le_bytes(*b":{\"name\"");
        const SEP_US: u64 = u64::from_le_bytes(*b",\"us\":[\0");
        const MASK_7: u64 = 0x00ff_ffff_ffff_ffff;
        const CLOSE_IE: u64 = u64::from_le_bytes(*b"]},\"ie\":");

        let tot = ie.tot as usize;
        if rest.len() < 72 || !(8..=12).contains(&tot) {
            return None;
        }
        let w: &[u8; 72] = rest[..72].try_into().unwrap();
        if ((load_u64(&w[0..]) ^ PFX0) | (load_u64(&w[8..]) ^ PFX1)) != 0 || w[16] != b':' {
            return None;
        }
        let (name, n1) = parse_u32_1to8(load_u64(&w[17..]))?;
        let p_us = 17 + n1;
        if (load_u64(&w[p_us..]) & MASK_7) != SEP_US {
            return None;
        }
        let name_id = self.name_map.get_dense(u64::from(name))?;
        let p = p_us + 7;
        let off = tot - 8;
        if w[p] == b']' {
            if load_u64(&w[p..]) != CLOSE_IE {
                return None;
            }
            let p_ie = p + 8;
            if load_u32(&w[p_ie..]) != ie.head4 || load_u64(&w[p_ie + off..]) != ie.tail8 {
                return None;
            }
            let pushed = self.sink.push_const_0_fast(name_id)?;
            debug_assert_eq!(pushed, cur);
            return Some(&rest[(p_ie + tot).min(72)..]);
        }
        let (u0, m0) = parse_u32_1to8(load_u64(&w[p..]))?;
        let p1 = p + m0;
        let l0 = self.level_map.get_dense(u64::from(u0))?;
        if load_u64(&w[p1..]) == CLOSE_IE {
            let p_ie = p1 + 8;
            if load_u32(&w[p_ie..]) != ie.head4 || load_u64(&w[p_ie + off..]) != ie.tail8 {
                return None;
            }
            let pushed = self.sink.push_const_1_fast(name_id, l0)?;
            debug_assert_eq!(pushed, cur);
            return Some(&rest[(p_ie + tot).min(72)..]);
        }
        if w[p1] != b',' {
            return None;
        }
        let p_u1 = p1 + 1;
        let (u1, m1) = parse_u32_1to8(load_u64(&w[p_u1..]))?;
        let p2 = p_u1 + m1;
        let l1 = self.level_map.get_dense(u64::from(u1))?;
        if load_u64(&w[p2..]) != CLOSE_IE {
            if w[p2] == b',' {
                return self.fast_const_many(&rest[p2..], name_id, l0, l1, ie, cur);
            }
            return None;
        }
        let p_ie = p2 + 8;
        if load_u32(&w[p_ie..]) != ie.head4 || load_u64(&w[p_ie + off..]) != ie.tail8 {
            return None;
        }
        let pushed = self.sink.push_const_2_fast(name_id, l0, l1)?;
        debug_assert_eq!(pushed, cur);
        Some(&rest[(p_ie + tot).min(72)..])
    }

    /// Register-hoisted fixed-byte template fast-path loop for consecutive canonical
    /// `app`, `ie+lam`, `forallE`, `const` (0/1/2/N universe args), and `in+str`/`in+num`
    /// lines (~98.5% of large `lean4export` v3.1.0/v3.2.0 streams).
    /// Keeps `cur`, persisted `ie_ascii`, and `rest` in registers and updates `expr_map.direct_len`
    /// once per run. Any non-canonical byte, key order, escape, overflow, or invalid ID breaks
    /// cleanly with zero partial mutation to `compact_line` / `parse_line`.
    #[inline(never)]
    pub(super) fn fast_expr_run<'a>(&mut self, mut rest: &'a [u8]) -> (&'a [u8], usize) {
        let Some(mut cur) = self.expr_map.direct_len else {
            return (rest, 0);
        };
        let mut ie = self.ie_ascii;
        ie.sync(cur);
        let mut count = 0usize;
        while let Some(&b2) = rest.get(2) {
            if b2 == b'a' {
                if ie.tot >= 8 && rest.len() >= 64 {
                    while cur < 100_000_000 && rest.len() >= 64 && rest.get(2) == Some(&b'a') {
                        let (next_rest, n) = self.fast_app_run_8(rest, &mut cur, &mut ie);
                        rest = next_rest;
                        count += n;
                        if n == 0 {
                            break;
                        }
                    }
                    if cur >= 100_000_000 && rest.get(2) == Some(&b'a') && rest.len() >= 64 {
                        let (next_rest, n) = self.fast_app_run_9(rest, &mut cur, &mut ie);
                        rest = next_rest;
                        count += n;
                    }
                    if rest.get(2) != Some(&b'a') {
                        continue;
                    }
                }
                // Short-ID (`cur < 100_000`) / tail (`< 64` bytes) fallback loop for `app` runs.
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
                        let (after_run, n) = self.fast_name_run(rest);
                        if n == 0 {
                            break;
                        }
                        count += n;
                        rest = after_run;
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
                    if let Some(after_line) = self.fast_const_word(rest, &ie, cur) {
                        cur += 1;
                        ie.inc(cur);
                        count += 1;
                        rest = after_line;
                        continue;
                    }
                    let Some(after_pfx) = rest.strip_prefix(br#"{"const":{"name":"#) else {
                        break;
                    };
                    let mut c = Compact(after_pfx);
                    let Some(name) = c.number_u32() else { break };
                    let Some(name_id) = self.name_map.get_dense(u64::from(name)) else {
                        break;
                    };
                    if c.take(br#","us":["#).is_none() {
                        break;
                    }
                    if c.0.first() == Some(&b']') {
                        if c.take(br#"]},"ie":"#).is_none() {
                            break;
                        }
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
                    } else {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_u32_1to8_and_number_u32_cover_zero_8_9_10_digits_and_reject_leading_zeros() {
        type ParseCase = (&'static [u8], Option<(u32, usize)>);
        type NumCase = (&'static [u8], Option<(u32, &'static [u8])>);
        let cases: &[ParseCase] = &[
            (b"0,\"fn\":1", Some((0, 1))),
            (b"7,\"fn\":1", Some((7, 1))),
            (b"42,\"fn\":", Some((42, 2))),
            (b"9999999,", Some((9_999_999, 7))),
            (b"12345678", Some((12_345_678, 8))),
            (b"99999999", Some((99_999_999, 8))),
            (b"00,\"fn\":", None),
            (b"01,\"fn\":", None),
            (b",\"fn\":12", None),
            (b"-1,\"fn\":", None),
        ];
        for &(raw, expected) in cases {
            assert_eq!(
                parse_u32_1to8(load_u64(raw)),
                expected,
                "raw={}",
                String::from_utf8_lossy(raw)
            );
        }

        let num_cases: &[NumCase] = &[
            (b"0,\"fn\":1234", Some((0, b",\"fn\":1234"))),
            (b"01,\"fn\":123", None),
            (b"99999999,\"fn\":1", Some((99_999_999, b",\"fn\":1"))),
            (b"100000000,\"fn\":1", Some((100_000_000, b",\"fn\":1"))),
            (b"268435455,\"fn\":1", Some((268_435_455, b",\"fn\":1"))),
            (b"4294967295,\"fn\":", Some((u32::MAX, b",\"fn\":"))),
            (b"4294967296,\"fn\":", None),
            (b"10000000000,\"fn\":", None),
            // Short tail (< 9 bytes) exercises `number_u32_short`.
            (b"12345678", Some((12_345_678, b""))),
            (b"0}", Some((0, b"}"))),
            (b"00}", None),
        ];
        for &(raw, expected) in num_cases {
            let mut c = Compact(raw);
            let got = c.number_u32().map(|v| (v, c.0));
            assert_eq!(got, expected, "raw={}", String::from_utf8_lossy(raw));
        }
    }

    #[test]
    fn binder_u32_fast_and_slow_paths_match_all_binder_kinds_and_9_digit_ids() {
        let kinds = [
            ("default", BinderInfo::Default),
            ("implicit", BinderInfo::Implicit),
            ("instImplicit", BinderInfo::InstImplicit),
            ("strictImplicit", BinderInfo::StrictImplicit),
        ];
        for (label, expected_info) in kinds {
            // Long buffer (>= 96 bytes) exercises the single-check fast path.
            let long = format!(
                r#"{{"binderInfo":"{label}","body":99999999,"name":1234567,"type":88888888}},"ie":100000000}}padding_to_exceed_96_bytes"#
            );
            let mut c = Compact(long.as_bytes());
            assert_eq!(
                c.binder_u32(),
                Some((expected_info, 99_999_999, 1_234_567, 88_888_888))
            );
            assert!(c.0.starts_with(br#","ie":100000000}"#));

            // 9-digit body/type falls back cleanly to `binder_u32_slow` without losing bytes.
            let nine = format!(
                r#"{{"binderInfo":"{label}","body":100000001,"name":1234567,"type":100000002}},"ie":100000003}}padding_to_exceed_96_bytes"#
            );
            let mut c9 = Compact(nine.as_bytes());
            assert_eq!(
                c9.binder_u32(),
                Some((expected_info, 100_000_001, 1_234_567, 100_000_002))
            );
            assert!(c9.0.starts_with(br#","ie":100000003}"#));

            // Short buffer (< 96 bytes) exercises `binder_u32_slow`.
            let short = format!(r#"{{"binderInfo":"{label}","body":1,"name":2,"type":3}}"#);
            let mut cs = Compact(short.as_bytes());
            assert_eq!(cs.binder_u32(), Some((expected_info, 1, 2, 3)));
            assert!(cs.0.is_empty());
        }
    }

    #[test]
    fn fast_app_run_8_and_9_boundary_and_malformed_breaks_match_schema() {
        // Synthetic sink tracking `(fn_id, arg_id)` without allocating 100M expressions.
        struct CountSink {
            next: u32,
            apps: Vec<(u32, u32, u32)>,
        }
        impl NdjsonSink for CountSink {
            fn set_format_version(&mut self, _: Box<str>) {}
            fn intern_name_str(&mut self, _: NameId, _: &str) -> Result<NameId, KernelError> {
                Ok(NameId(0))
            }
            fn intern_name_num(&mut self, _: NameId, _: u64) -> Result<NameId, KernelError> {
                Ok(NameId(0))
            }
            fn intern_level(&mut self, _: LevelNode) -> Result<LevelId, KernelError> {
                Ok(LevelId(0))
            }
            fn push_bvar(&mut self, _: u32) -> Result<ExprId, KernelError> {
                let id = self.next;
                self.next += 1;
                Ok(ExprId(id))
            }
            fn push_sort(&mut self, _: LevelId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_const(&mut self, _: NameId, _: &[LevelId]) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_const_0_fast(&mut self, _: u32) -> Option<u32> {
                None
            }
            fn push_const_1_fast(&mut self, _: u32, _: u32) -> Option<u32> {
                None
            }
            fn push_const_2_fast(&mut self, _: u32, _: u32, _: u32) -> Option<u32> {
                None
            }
            fn push_app(&mut self, f: ExprId, a: ExprId) -> Result<ExprId, KernelError> {
                let id = self.next;
                self.next += 1;
                self.apps.push((id, f.0, a.0));
                Ok(ExprId(id))
            }
            fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
                let id = self.next;
                self.next += 1;
                self.apps.push((id, fn_id, arg_id));
                Some(id)
            }
            fn push_lam(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: BinderInfo,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_lam_fast(&mut self, _: NameId, _: u32, _: u32, _: BinderInfo) -> Option<u32> {
                None
            }
            fn push_forall(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: BinderInfo,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_forall_fast(
                &mut self,
                _: NameId,
                _: u32,
                _: u32,
                _: BinderInfo,
            ) -> Option<u32> {
                None
            }
            fn push_let(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: ExprId,
                _: bool,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_nat_u64(&mut self, _: u64) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_nat_big(&mut self, _: &num_bigint::BigUint) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_str(&mut self, _: &str) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_bytes(&mut self, _: &[u8]) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_proj(&mut self, _: NameId, _: u32, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_mdata(&mut self, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_axiom(&mut self, _: NameId, _: &[NameId], _: ExprId, _: bool) {}
            fn push_def(
                &mut self,
                _: NameId,
                _: &[NameId],
                _: ExprId,
                _: ExprId,
                _: ReducibilityHints,
                _: DefinitionSafety,
                _: &[NameId],
            ) {
            }
            fn push_thm(&mut self, _: NameId, _: &[NameId], _: ExprId, _: ExprId, _: &[NameId]) {}
            fn push_opaque(
                &mut self,
                _: NameId,
                _: &[NameId],
                _: ExprId,
                _: ExprId,
                _: bool,
                _: &[NameId],
            ) {
            }
            fn push_quot(&mut self, _: NameId, _: &[NameId], _: ExprId, _: QuotKind) {}
            fn push_inductive_block(
                &mut self,
                _: Vec<InductiveInfo>,
                _: &[u8],
                _: Vec<ConstructorInfo>,
                _: Vec<RecursorInfo>,
            ) {
            }
        }

        // Cross the 8-digit -> 9-digit boundary (99_999_998 -> 100_000_002) with >= 64 bytes lookahead.
        let mut parser = NdjsonParser::with_sink(
            CountSink {
                next: 99_999_998,
                apps: Vec::new(),
            },
            false,
            0,
            0,
            false,
        );
        parser.expr_map.direct_len = Some(99_999_998);
        let stream = concat!(
            "{\"app\":{\"arg\":0,\"fn\":99999997},\"ie\":99999998}\n",
            "{\"app\":{\"arg\":99999998,\"fn\":12345678},\"ie\":99999999}\n",
            "{\"app\":{\"arg\":99999999,\"fn\":99999998},\"ie\":100000000}\n",
            "{\"app\":{\"arg\":100000000,\"fn\":99999999},\"ie\":100000001}\n",
            "{\"app\":{\"arg\":100000001,\"fn\":100000000},\"ie\":100000002}\n",
            // Stop cleanly on forward reference (arg == cur) with >64 bytes padding.
            "{\"app\":{\"arg\":100000003,\"fn\":0},\"ie\":100000003}\n",
            "{\"bvar\":0,\"ie\":100000004}________________________________________\n"
        );
        let (rem, ran) = parser.fast_expr_run(stream.as_bytes());
        assert_eq!(ran, 5);
        assert_eq!(parser.expr_map.direct_len, Some(100_000_003));
        assert!(rem.starts_with(b"{\"app\":{\"arg\":100000003"));
        assert_eq!(
            parser.sink.apps,
            vec![
                (99_999_998, 99_999_997, 0),
                (99_999_999, 12_345_678, 99_999_998),
                (100_000_000, 99_999_998, 99_999_999),
                (100_000_001, 99_999_999, 100_000_000),
                (100_000_002, 100_000_000, 100_000_001),
            ]
        );
    }

    #[test]
    fn issue458_fast_const_word_and_direct_app_writer_parity() {
        use crate::kernel::{CheckPolicy, DirectProgramBuilder};

        // 1. Exercise `fast_const_word` (0/1/2 levels, fallback on 3 levels / malformed / OOB)
        //    with `ie >= 100_000` (tot >= 8) and >= 72 bytes lookahead.
        struct ConstSink {
            next: u32,
            consts: Vec<(u32, u32, Vec<u32>)>,
        }
        impl NdjsonSink for ConstSink {
            fn set_format_version(&mut self, _: Box<str>) {}
            fn intern_name_str(&mut self, _: NameId, _: &str) -> Result<NameId, KernelError> {
                Ok(NameId(0))
            }
            fn intern_name_num(&mut self, _: NameId, _: u64) -> Result<NameId, KernelError> {
                Ok(NameId(0))
            }
            fn intern_level(&mut self, _: LevelNode) -> Result<LevelId, KernelError> {
                Ok(LevelId(0))
            }
            fn push_bvar(&mut self, _: u32) -> Result<ExprId, KernelError> {
                let id = self.next;
                self.next += 1;
                Ok(ExprId(id))
            }
            fn push_sort(&mut self, _: LevelId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_const(&mut self, n: NameId, ls: &[LevelId]) -> Result<ExprId, KernelError> {
                let id = self.next;
                self.next += 1;
                self.consts
                    .push((id, n.0, ls.iter().map(|l| l.0).collect()));
                Ok(ExprId(id))
            }
            fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
                let id = self.next;
                self.next += 1;
                self.consts.push((id, name, vec![]));
                Some(id)
            }
            fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
                let id = self.next;
                self.next += 1;
                self.consts.push((id, name, vec![l0]));
                Some(id)
            }
            fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
                let id = self.next;
                self.next += 1;
                self.consts.push((id, name, vec![l0, l1]));
                Some(id)
            }
            fn push_app(&mut self, _: ExprId, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_app_fast(&mut self, _: u32, _: u32) -> Option<u32> {
                None
            }
            fn push_lam(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: BinderInfo,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_lam_fast(&mut self, _: NameId, _: u32, _: u32, _: BinderInfo) -> Option<u32> {
                None
            }
            fn push_forall(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: BinderInfo,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_forall_fast(
                &mut self,
                _: NameId,
                _: u32,
                _: u32,
                _: BinderInfo,
            ) -> Option<u32> {
                None
            }
            fn push_let(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: ExprId,
                _: bool,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_nat_u64(&mut self, _: u64) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_nat_big(&mut self, _: &num_bigint::BigUint) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_str(&mut self, _: &str) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_bytes(&mut self, _: &[u8]) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_proj(&mut self, _: NameId, _: u32, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_mdata(&mut self, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_axiom(&mut self, _: NameId, _: &[NameId], _: ExprId, _: bool) {}
            fn push_def(
                &mut self,
                _: NameId,
                _: &[NameId],
                _: ExprId,
                _: ExprId,
                _: ReducibilityHints,
                _: DefinitionSafety,
                _: &[NameId],
            ) {
            }
            fn push_thm(&mut self, _: NameId, _: &[NameId], _: ExprId, _: ExprId, _: &[NameId]) {}
            fn push_opaque(
                &mut self,
                _: NameId,
                _: &[NameId],
                _: ExprId,
                _: ExprId,
                _: bool,
                _: &[NameId],
            ) {
            }
            fn push_quot(&mut self, _: NameId, _: &[NameId], _: ExprId, _: QuotKind) {}
            fn push_inductive_block(
                &mut self,
                _: Vec<InductiveInfo>,
                _: &[u8],
                _: Vec<ConstructorInfo>,
                _: Vec<RecursorInfo>,
            ) {
            }
        }

        let mut parser = NdjsonParser::with_sink(
            ConstSink {
                next: 100_000,
                consts: Vec::new(),
            },
            false,
            0,
            0,
            false,
        );
        parser.expr_map.direct_len = Some(100_000);
        for i in 1..10u32 {
            parser.name_map.set_direct_unchecked_fresh(i, i);
            parser.level_map.set_direct_unchecked_fresh(i, i);
        }
        let stream = concat!(
            "{\"const\":{\"name\":3,\"us\":[]},\"ie\":100000}\n",
            "{\"const\":{\"name\":4,\"us\":[2]},\"ie\":100001}\n",
            "{\"const\":{\"name\":5,\"us\":[0,7]},\"ie\":100002}\n",
            "{\"const\":{\"name\":6,\"us\":[1,2,3]},\"ie\":100003}\n",
            // Leading zero on level breaks cleanly without partial mutation.
            "{\"const\":{\"name\":3,\"us\":[01]},\"ie\":100004}\n",
            "{\"bvar\":0,\"ie\":100005}________________________________________________________________________\n"
        );
        let (rem, ran) = parser.fast_expr_run(stream.as_bytes());
        assert_eq!(ran, 4);
        assert!(rem.starts_with(b"{\"const\":{\"name\":3,\"us\":[01]}"));
        assert_eq!(
            parser.sink.consts,
            vec![
                (100_000, 3, vec![]),
                (100_001, 4, vec![2]),
                (100_002, 5, vec![0, 7]),
                (100_003, 6, vec![1, 2, 3]),
            ]
        );

        // 2. Exercise `DirectAppWriter` on `DirectProgramBuilder` (including HIGH_USE, OOB, mdata).
        let mut builder = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
        let e0 = builder.push_bvar(0).unwrap();
        let e1 = builder.push_bvar(35).unwrap(); // triggers HIGH_USE
        {
            let mut w = builder.app_writer().expect("no mdata yet");
            assert_eq!(w.len(), 2);
            assert!(w.push_checked(e0.0, e1.0));
            assert!(w.push_checked(2, e0.0));
            assert!(!w.push_checked(99, 0));
            assert!(!w.push_checked(0, 99));
            assert_eq!(w.len(), 4);
        }
        let _m = builder.push_mdata(e0).unwrap();
        assert!(
            builder.app_writer().is_none(),
            "DirectAppWriter must disable once MData is observed"
        );
    }

    #[test]
    fn issue465_fast_app_run_fixed_boundaries_and_sub_max_writer() {
        use crate::kernel::{CheckPolicy, DirectProgramBuilder};

        // 1. Verify `fast_app_run_fixed<TOT, LIMIT>` across all 3 specialized widths
        //    (6->7 digits @ 1_000_000, 7->8 digits @ 10_000_000, 8->9 digits @ 100_000_000)
        //    and clean bailout on mismatched `sep_ie_d0` leading digit.
        struct RecSink {
            next: u32,
            apps: Vec<(u32, u32, u32)>,
        }
        impl NdjsonSink for RecSink {
            fn set_format_version(&mut self, _: Box<str>) {}
            fn intern_name_str(&mut self, _: NameId, _: &str) -> Result<NameId, KernelError> {
                Ok(NameId(0))
            }
            fn intern_name_num(&mut self, _: NameId, _: u64) -> Result<NameId, KernelError> {
                Ok(NameId(0))
            }
            fn intern_level(&mut self, _: LevelNode) -> Result<LevelId, KernelError> {
                Ok(LevelId(0))
            }
            fn push_bvar(&mut self, _: u32) -> Result<ExprId, KernelError> {
                let id = self.next;
                self.next += 1;
                Ok(ExprId(id))
            }
            fn push_sort(&mut self, _: LevelId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_const(&mut self, _: NameId, _: &[LevelId]) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_const_0_fast(&mut self, _: u32) -> Option<u32> {
                None
            }
            fn push_const_1_fast(&mut self, _: u32, _: u32) -> Option<u32> {
                None
            }
            fn push_const_2_fast(&mut self, _: u32, _: u32, _: u32) -> Option<u32> {
                None
            }
            fn push_app(&mut self, f: ExprId, a: ExprId) -> Result<ExprId, KernelError> {
                let id = self.next;
                self.next += 1;
                self.apps.push((id, f.0, a.0));
                Ok(ExprId(id))
            }
            fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
                let id = self.next;
                self.next += 1;
                self.apps.push((id, fn_id, arg_id));
                Some(id)
            }
            fn push_lam(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: BinderInfo,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_lam_fast(&mut self, _: NameId, _: u32, _: u32, _: BinderInfo) -> Option<u32> {
                None
            }
            fn push_forall(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: BinderInfo,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_forall_fast(
                &mut self,
                _: NameId,
                _: u32,
                _: u32,
                _: BinderInfo,
            ) -> Option<u32> {
                None
            }
            fn push_let(
                &mut self,
                _: NameId,
                _: ExprId,
                _: ExprId,
                _: ExprId,
                _: bool,
            ) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_nat_u64(&mut self, _: u64) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_nat_big(&mut self, _: &num_bigint::BigUint) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_str(&mut self, _: &str) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_bytes(&mut self, _: &[u8]) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_proj(&mut self, _: NameId, _: u32, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_mdata(&mut self, _: ExprId) -> Result<ExprId, KernelError> {
                self.push_bvar(0)
            }
            fn push_axiom(&mut self, _: NameId, _: &[NameId], _: ExprId, _: bool) {}
            fn push_def(
                &mut self,
                _: NameId,
                _: &[NameId],
                _: ExprId,
                _: ExprId,
                _: ReducibilityHints,
                _: DefinitionSafety,
                _: &[NameId],
            ) {
            }
            fn push_thm(&mut self, _: NameId, _: &[NameId], _: ExprId, _: ExprId, _: &[NameId]) {}
            fn push_opaque(
                &mut self,
                _: NameId,
                _: &[NameId],
                _: ExprId,
                _: ExprId,
                _: bool,
                _: &[NameId],
            ) {
            }
            fn push_quot(&mut self, _: NameId, _: &[NameId], _: ExprId, _: QuotKind) {}
            fn push_inductive_block(
                &mut self,
                _: Vec<InductiveInfo>,
                _: &[u8],
                _: Vec<ConstructorInfo>,
                _: Vec<RecursorInfo>,
            ) {
            }
        }

        for start in [999_998u32, 9_999_998, 99_999_998] {
            let mut parser = NdjsonParser::with_sink(
                RecSink {
                    next: start,
                    apps: Vec::new(),
                },
                false,
                0,
                0,
                false,
            );
            parser.expr_map.direct_len = Some(start);
            let bad_ie = start + 5; // wrong leading digit / non-sequential
            let stream = format!(
                concat!(
                    "{{\"app\":{{\"arg\":0,\"fn\":{f0}}},\"ie\":{i0}}}\n",
                    "{{\"app\":{{\"arg\":{i0},\"fn\":123}},\"ie\":{i1}}}\n",
                    "{{\"app\":{{\"arg\":{i1},\"fn\":{i0}}},\"ie\":{i2}}}\n",
                    "{{\"app\":{{\"arg\":{i2},\"fn\":{i1}}},\"ie\":{i3}}}\n",
                    "{{\"app\":{{\"arg\":0,\"fn\":0}},\"ie\":{bad}}}\n",
                    "{{\"bvar\":0,\"ie\":{pad}}}________________________________________________________________________\n"
                ),
                f0 = start - 1,
                i0 = start,
                i1 = start + 1,
                i2 = start + 2,
                i3 = start + 3,
                bad = bad_ie,
                pad = start + 4,
            );
            let (rem, ran) = parser.fast_expr_run(stream.as_bytes());
            assert_eq!(ran, 4, "start={start}");
            assert_eq!(parser.expr_map.direct_len, Some(start + 4));
            assert!(
                rem.starts_with(
                    format!("{{\"app\":{{\"arg\":0,\"fn\":0}},\"ie\":{bad_ie}}}").as_bytes()
                ),
                "start={start}: rem={:?}",
                String::from_utf8_lossy(&rem[..rem.len().min(64)])
            );
            assert_eq!(
                parser.sink.apps,
                vec![
                    (start, start - 1, 0),
                    (start + 1, 123, start),
                    (start + 2, start, start + 1),
                    (start + 3, start + 1, start + 2),
                ]
            );
        }

        // 2. Verify `DirectAppWriter::push_checked` parity + HIGH_USE + OOB rejection.
        let mut builder = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
        let e0 = builder.push_bvar(0).unwrap();
        let e1 = builder.push_bvar(40).unwrap(); // HIGH_USE
        {
            let mut w = builder.app_writer().expect("no mdata");
            assert!(w.push_checked(e0.0, e1.0));
            assert!(w.push_checked(2, e0.0));
            assert!(!w.push_checked(4, 0)); // self-ref fun == id
            assert!(!w.push_checked(0, 4)); // self-ref arg == id
            assert!(!w.push_checked(100, 0));
            assert_eq!(w.len(), 4);
        }

        // 3. Exercise the actual `fast_app_run_fixed<TOT, LIMIT>` hot loop with `DirectProgramBuilder`
        //    (`direct_app_writer() == Some(...)`):
        //    - `TOT = 8` leading-digit carry (`199_998 -> 200_001`) + mismatched `sep_ie_d0` bailout
        //    - `TOT = 8 -> 9` width transition across `LIMIT = 1_000_000` (`999_998..=1_000_002`)
        //      verifying `fast_expr_run` re-enters `fast_app_run_fixed::<9, 10_000_000>` + bailout.
        let mut direct_builder =
            DirectProgramBuilder::with_input_len(1 << 20, CheckPolicy::StrictArena);
        let _ = direct_builder.push_bvar(0).unwrap();
        let _ = direct_builder.push_bvar(40).unwrap(); // HIGH_USE at id 1
        while direct_builder.app_writer().unwrap().len() < 199_998 {
            let _ = direct_builder.push_bvar(0).unwrap();
        }
        let mut dp = NdjsonParser::with_sink(direct_builder, false, 0, 0, false);
        dp.expr_map.direct_len = Some(199_998);
        let stream_carry = concat!(
            "{\"app\":{\"arg\":0,\"fn\":1},\"ie\":199998}\n",
            "{\"app\":{\"arg\":199998,\"fn\":1},\"ie\":199999}\n",
            "{\"app\":{\"arg\":199999,\"fn\":199998},\"ie\":200000}\n",
            "{\"app\":{\"arg\":200000,\"fn\":199999},\"ie\":200001}\n",
            "{\"app\":{\"arg\":0,\"fn\":0},\"ie\":300002}\n",
            "{\"bvar\":0,\"ie\":200003}________________________________________________________________________\n"
        );
        let (rem, ran) = dp.fast_expr_run(stream_carry.as_bytes());
        assert_eq!(ran, 4);
        assert_eq!(dp.expr_map.direct_len, Some(200_002));
        assert_eq!(dp.sink.app_writer().unwrap().len(), 200_002);
        assert!(rem.starts_with(b"{\"app\":{\"arg\":0,\"fn\":0},\"ie\":300002}"));

        // Advance to `999_998` and verify contiguous `TOT = 8 -> 9` rollover across `1_000_000`.
        while dp.sink.app_writer().unwrap().len() < 999_998 {
            let _ = dp.sink.push_bvar(0).unwrap();
        }
        dp.expr_map.direct_len = Some(999_998);
        let stream_width = concat!(
            "{\"app\":{\"arg\":0,\"fn\":1},\"ie\":999998}\n",
            "{\"app\":{\"arg\":999998,\"fn\":1},\"ie\":999999}\n",
            "{\"app\":{\"arg\":999999,\"fn\":999998},\"ie\":1000000}\n",
            "{\"app\":{\"arg\":1000000,\"fn\":999999},\"ie\":1000001}\n",
            "{\"app\":{\"arg\":1000001,\"fn\":1000000},\"ie\":1000002}\n",
            "{\"app\":{\"arg\":0,\"fn\":0},\"ie\":2000003}\n",
            "{\"bvar\":0,\"ie\":1000004}________________________________________________________________________\n"
        );
        let (rem2, ran2) = dp.fast_expr_run(stream_width.as_bytes());
        assert_eq!(ran2, 5);
        assert_eq!(dp.expr_map.direct_len, Some(1_000_003));
        assert_eq!(dp.sink.app_writer().unwrap().len(), 1_000_003);
        assert!(rem2.starts_with(b"{\"app\":{\"arg\":0,\"fn\":0},\"ie\":2000003}"));
    }

    #[test]
    fn v7_parse_u32_1to8_1mul_swar_boundaries() {
        type Case<'a> = (&'a [u8], Option<(u32, usize)>);
        let cases: &[Case<'_>] = &[
            (b"0,______", Some((0, 1))),
            (b"9}______", Some((9, 1))),
            (b"10,_____", Some((10, 2))),
            (b"9999,___", Some((9_999, 4))),
            (b"10000,__", Some((10_000, 5))),
            (b"1234567,", Some((1_234_567, 7))),
            (b"99999999", Some((99_999_999, 8))),
            (b"10000001", Some((10_000_001, 8))),
            (b"00000001", None),
            (b"01,_____", None),
            (b"87654321", Some((87_654_321, 8))),
            (b",1234567", None),
            (b"a1234567", None),
        ];
        for &(buf, expected) in cases {
            let word = u64::from_le_bytes(buf.try_into().unwrap());
            assert_eq!(parse_u32_1to8(word), expected, "buf={buf:?}");
        }
    }

    #[test]
    fn v11_fast_name_run_swar_str_num_and_malformed_fallbacks() {
        use crate::kernel::{CheckPolicy, DirectProgramBuilder};

        let builder = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
        // Seed initial state (root name 0 is pre-interned as anonymous).
        let mut p = NdjsonParser::with_sink(builder, false, 0, 0, false);
        // Contiguous `in+str` (short, 8B boundary, 16B, 32B) + `in+num`, followed by an
        // escaped string (`\"`) that MUST bail out cleanly to the slow JSON parser.
        let stream = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"A\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"eightchr\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":2,\"str\":\"sixteen_chars_16\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":3,\"str\":\"thirty_two_characters_long_name_\"}}\n",
            "{\"in\":5,\"num\":{\"i\":42,\"pre\":4}}\n",
            "{\"in\":6,\"num\":{\"i\":0,\"pre\":5}}\n",
            "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"esc\\\"quote\"}}\n",
            "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"pad_line_to_exceed_64_bytes_for_swar_window_test\"}}\n"
        );
        let (rem, ran) = p.fast_name_run(stream.as_bytes());
        assert_eq!(
            ran, 6,
            "should fast-decode 4 str + 2 num names and stop before escaped quote"
        );
        assert!(rem.starts_with(b"{\"in\":7,\"str\":{\"pre\":0,\"str\":\"esc\\\"quote\"}}\n"));

        // Verify backslash, control char, invalid UTF-8, bad `pre`, and leading-zero `num` all bail cleanly.
        for bad_line in [
            b"{\"in\":7,\"str\":{\"pre\":0,\"str\":\"a\\\\b\"}}\n".as_slice(),
            b"{\"in\":7,\"str\":{\"pre\":0,\"str\":\"a\tb\"}}\n".as_slice(),
            b"{\"in\":7,\"str\":{\"pre\":0,\"str\":\"\xff\xfe\"}}\n".as_slice(),
            b"{\"in\":7,\"str\":{\"pre\":99,\"str\":\"ok\"}}\n".as_slice(),
            b"{\"in\":7,\"num\":{\"i\":01,\"pre\":0}}\n".as_slice(),
        ] {
            let mut padded = bad_line.to_vec();
            padded.extend_from_slice(
                b"{\"in\":8,\"str\":{\"pre\":0,\"str\":\"padding_bytes_exceeding_64_bytes_window\"}}\n",
            );
            let (r, n) = p.fast_name_run(&padded);
            assert_eq!(n, 0, "must bail on {bad_line:?}");
            assert_eq!(r, padded.as_slice());
        }

        // Valid unescaped UTF-8 and empty string are handled via the `unescaped_str()` fallback inside `fast_name_run`.
        let utf8_and_empty = concat!(
            "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"αβ\"}}\n",
            "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"\"}}\n",
            "{\"in\":99,\"str\":{\"pre\":0,\"str\":\"non_seq_stop_padding_over_64_bytes_window\"}}\n"
        );
        let (rem_u, ran_u) = p.fast_name_run(utf8_and_empty.as_bytes());
        assert_eq!(ran_u, 2);
        assert!(rem_u.starts_with(b"{\"in\":99,"));

        // Full end-to-end single-thread `GlobalArena` + `DirectProgram` (and parallel when `native-io`)
        // parity on the same stream, including escaped quote & UTF-8 names after the SWAR run.
        let full_ndjson = format!(
            "{{\"meta\":{{\"format\":{{\"version\":\"3.1.0\"}}}}}}\n{stream}{{\"in\":9,\"str\":{{\"pre\":0,\"str\":\"αβγ\"}}}}\n"
        );
        let arena = crate::parse::ndjson::parse_ndjson(full_ndjson.as_bytes()).unwrap();
        assert_eq!(arena.names.len(), 10);
        assert_eq!(arena.format_name(NameId(1)), "A");
        assert_eq!(
            arena.format_name(NameId(4)),
            "A.eightchr.sixteen_chars_16.thirty_two_characters_long_name_"
        );
        assert_eq!(
            arena.format_name(NameId(5)),
            "A.eightchr.sixteen_chars_16.thirty_two_characters_long_name_.42"
        );
        assert_eq!(arena.format_name(NameId(7)), "esc\"quote");
        assert_eq!(arena.format_name(NameId(9)), "αβγ");

        let mut r1 = std::io::Cursor::new(full_ndjson.as_bytes());
        let (d1, _) = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut r1,
            full_ndjson.len(),
            1 << 20,
            "v11-test",
            false,
            CheckPolicy::StrictArena,
        )
        .unwrap();
        let d1 = d1.unwrap();
        assert!(format!("{d1:?}").contains("names: 10"));

        #[cfg(feature = "native-io")]
        {
            let mut r4 = std::io::Cursor::new(full_ndjson.as_bytes());
            let (d4, _) = super::super::parallel::parse_ndjson_reader_direct_parallel(
                &mut r4,
                full_ndjson.len(),
                1 << 20,
                "v11-test",
                false,
                CheckPolicy::StrictArena,
                4,
            )
            .unwrap();
            let d4 = d4.unwrap();
            assert_eq!(format!("{d1:?}"), format!("{d4:?}"));
        }
    }

    #[test]
    fn paired_swar_exact7_and_exact8_match_single_lane_on_boundaries_and_invalid() {
        let valid8: [&[u8; 8]; 5] = [
            b"10000000",
            b"12345678",
            b"98765432",
            b"99999999",
            b"50000001",
        ];
        let bad8: [&[u8; 8]; 9] = [
            b"01234567",
            b"00000000",
            b"/1234567",
            b":1234567",
            b"1234/678",
            b"1234:678",
            b"1234567}",
            b"\xb01234567",
            b"\xff9999999",
        ];
        for &a in &valid8 {
            let wa = u64::from_le_bytes(*a);
            for &b in &valid8 {
                let wb = u64::from_le_bytes(*b);
                let ea = parse_u32_exact8(wa).unwrap();
                let eb = parse_u32_exact8(wb).unwrap();
                assert_eq!(parse_u32_exact8_pair(wa, wb), Some((ea, eb)));
            }
            for &b in &bad8 {
                let wb = u64::from_le_bytes(*b);
                assert_eq!(parse_u32_exact8_pair(wa, wb), None);
                assert_eq!(parse_u32_exact8_pair(wb, wa), None);
            }
        }

        // Exact 7-digit pair ignores byte 7 (`','`, `'}'`, `0xFF`, etc.) and matches `parse_u32_exact7`.
        let valid7: [&[u8; 8]; 4] = [b"1000000,", b"7654321}", b"9999999\xff", b"2030405\x00"];
        let bad7: [&[u8; 8]; 6] = [
            b"0123456,",
            b"0000000}",
            b"123456:,",
            b"123/567}",
            b"\x80123456,",
            b"123456\xff}",
        ];
        for &a in &valid7 {
            let wa = u64::from_le_bytes(*a);
            for &b in &valid7 {
                let wb = u64::from_le_bytes(*b);
                let ea = parse_u32_exact7(wa).unwrap();
                let eb = parse_u32_exact7(wb).unwrap();
                assert_eq!(parse_u32_exact7_pair(wa, wb), Some((ea, eb)));
            }
            for &b in &bad7 {
                let wb = u64::from_le_bytes(*b);
                assert_eq!(parse_u32_exact7_pair(wa, wb), None);
                assert_eq!(parse_u32_exact7_pair(wb, wa), None);
            }
        }
    }

    #[test]
    fn decode_app_paired_swar_paths_cover_7_8_9_digit_and_mixed_arities() {
        let mut ie7 = AsciiIe::new();
        ie7.set(1_234_567);
        let s7 = b"{\"app\":{\"arg\":1000001,\"fn\":1234566},\"ie\":1234567}\n0123456789abcdef";
        let w7: &[u8; 64] = s7[..64].try_into().unwrap();
        let sep_ie_7 = u64::from_le_bytes(*b"},\"ie\":1");
        assert_eq!(
            decode_app_fixed_64::<9>(w7, sep_ie_7, ie7.tail8),
            Some((1_234_566, 1_000_001, 50))
        );

        let mut ie8 = AsciiIe::new();
        ie8.set(12_345_678);
        let sep_ie_8 = u64::from_le_bytes(*b",\"ie\":12");
        // Both 8-digit (`TOT == 10`).
        let s8 = b"{\"app\":{\"arg\":10000001,\"fn\":12345677},\"ie\":12345678}\n0123456789ab";
        let w8: &[u8; 64] = s8[..64].try_into().unwrap();
        assert_eq!(
            decode_app_fixed_64::<10>(w8, sep_ie_8, ie8.tail8),
            Some((12_345_677, 10_000_001, 53))
        );
        // Short arg + 8-digit fn (`TOT == 10`, early-return `w[p_fn + 8] == b'}'` path).
        let s8_mix = b"{\"app\":{\"arg\":42,\"fn\":12345677},\"ie\":12345678}\n0123456789abcdef01";
        let w8_mix: &[u8; 64] = s8_mix[..64].try_into().unwrap();
        assert_eq!(
            decode_app_fixed_64::<10>(w8_mix, sep_ie_8, ie8.tail8),
            Some((12_345_677, 42, 47))
        );
        // Bad leading zero in either lane must reject cleanly.
        let s8_bad = b"{\"app\":{\"arg\":10000001,\"fn\":02345677},\"ie\":12345678}\n0123456789ab";
        let w8_bad: &[u8; 64] = s8_bad[..64].try_into().unwrap();
        assert_eq!(decode_app_fixed_64::<10>(w8_bad, sep_ie_8, ie8.tail8), None);

        // 9-digit pairs (`decode_app_9_64`: 9+9, 9+8, 8+9, and bad trailing 9th digit).
        let mut ie9 = AsciiIe::new();
        ie9.set(123_456_789);
        let sep_ie_d01 = u64::from_le_bytes(*b",\"ie\":12");
        let s99 = b"{\"app\":{\"arg\":100000001,\"fn\":123456788},\"ie\":123456789}\n012345678";
        let w99: &[u8; 64] = s99[..64].try_into().unwrap();
        assert_eq!(
            decode_app_9_64(w99, sep_ie_d01, b'3', ie9.tail8),
            Some((123_456_788, 100_000_001, 56))
        );
        let s98 = b"{\"app\":{\"arg\":100000001,\"fn\":98765432},\"ie\":123456789}\n0123456789";
        let w98: &[u8; 64] = s98[..64].try_into().unwrap();
        assert_eq!(
            decode_app_9_64(w98, sep_ie_d01, b'3', ie9.tail8),
            Some((98_765_432, 100_000_001, 55))
        );
        let s89 = b"{\"app\":{\"arg\":98765432,\"fn\":123456788},\"ie\":123456789}\n0123456789";
        let w89: &[u8; 64] = s89[..64].try_into().unwrap();
        assert_eq!(
            decode_app_9_64(w89, sep_ie_d01, b'3', ie9.tail8),
            Some((123_456_788, 98_765_432, 55))
        );
        let s99_bad = b"{\"app\":{\"arg\":10000000x,\"fn\":123456788},\"ie\":123456789}\n012345678";
        let w99_bad: &[u8; 64] = s99_bad[..64].try_into().unwrap();
        assert_eq!(decode_app_9_64(w99_bad, sep_ie_d01, b'3', ie9.tail8), None);
    }

    #[test]
    fn ascii_name_fast_path_handles_ascii_unicode_escaped_and_rejects_bad_utf8() {
        use flk_kernel::CheckPolicy;
        let mut ndjson = String::from("{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n");
        ndjson.push_str("{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Alpha\"}}\n");
        ndjson.push_str("{\"in\":2,\"str\":{\"pre\":1,\"str\":\"β_unicode\"}}\n");
        ndjson.push_str("{\"in\":3,\"str\":{\"pre\":1,\"str\":\"escaped\\\"quote\"}}\n");
        ndjson.push_str("{\"in\":4,\"str\":{\"pre\":1,\"str\":\"TrailingAscii\"}}\n");
        ndjson.push_str("{\"in\":5,\"num\":{\"i\":7,\"pre\":4}}\n");

        let mut r1 = std::io::Cursor::new(ndjson.as_bytes());
        let (d1, _) = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut r1,
            ndjson.len(),
            1 << 20,
            "ascii-name-test",
            false,
            CheckPolicy::StrictArena,
        )
        .unwrap();
        let d1 = d1.unwrap();
        assert!(format!("{d1:?}").contains("names: 6"));

        #[cfg(feature = "native-io")]
        {
            let mut r4 = std::io::Cursor::new(ndjson.as_bytes());
            let (d4, _) = super::super::parallel::parse_ndjson_reader_direct_parallel(
                &mut r4,
                ndjson.len(),
                1 << 20,
                "ascii-name-test",
                false,
                CheckPolicy::StrictArena,
                4,
            )
            .unwrap();
            let d4 = d4.unwrap();
            assert_eq!(format!("{d1:?}"), format!("{d4:?}"));
        }

        // Invalid UTF-8 bytes inside a name string must be cleanly rejected in both serial & parallel parsers,
        // including when padded >= 64 bytes so `decode_name_64` / `AsciiNameBytes::scan_json_str_64` runs.
        let mut bad = Vec::from(b"{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n".as_slice());
        bad.extend_from_slice(b"{\"in\":1,\"str\":{\"pre\":0,\"str\":\"bad\xff\xfe\"}}\n");
        bad.extend_from_slice(b"{\"in\":2,\"str\":{\"pre\":0,\"str\":\"TrailingPadRecord\"}}\n");
        let mut rb1 = std::io::Cursor::new(bad.as_slice());
        let res1 = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut rb1,
            bad.len(),
            1 << 20,
            "bad-utf8",
            false,
            CheckPolicy::StrictArena,
        );
        assert!(res1.is_err() || res1.unwrap().0.is_err());

        #[cfg(feature = "native-io")]
        {
            let mut rb4 = std::io::Cursor::new(bad.as_slice());
            let res4 = super::super::parallel::parse_ndjson_reader_direct_parallel(
                &mut rb4,
                bad.len(),
                1 << 20,
                "bad-utf8",
                false,
                CheckPolicy::StrictArena,
                4,
            );
            assert!(res4.is_err() || res4.unwrap().0.is_err());
        }
    }

    #[test]
    fn fast_name_run_exits_after_semantic_dedup_and_preserves_trust_compiler_decline() {
        use crate::kernel::decl::CheckConfig;
        use crate::kernel::{check_direct_program, CheckPolicy};
        use crate::types::KernelOutcome;

        // Case 1: duplicate ASCII name followed by child referencing the deduplicated external ID
        // (both >= 64-byte SWAR path and < 64-byte tail path).
        let dedup_child = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Alpha\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"Alpha\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":2,\"str\":\"Child\"}}\n",
            "{\"in\":4,\"num\":{\"i\":9,\"pre\":3}}\n",
            "{\"in\":5,\"num\":{\"i\":9,\"pre\":3}}\n",
            "{\"in\":6,\"str\":{\"pre\":5,\"str\":\"Leaf\"}}\n",
        );
        let arena = crate::parse::ndjson::parse_ndjson(dedup_child.as_bytes()).unwrap();
        assert_eq!(arena.names.len(), 5); // anon, Alpha, Alpha.Child, Alpha.Child.9, Alpha.Child.9.Leaf

        let mut r1 = std::io::Cursor::new(dedup_child.as_bytes());
        let (d1, _) = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut r1,
            dedup_child.len(),
            1 << 20,
            "dedup-child",
            false,
            CheckPolicy::StrictArena,
        )
        .unwrap();
        let d1 = d1.unwrap();
        assert!(format!("{d1:?}").contains("names: 5"));

        #[cfg(feature = "native-io")]
        {
            let mut r4 = std::io::Cursor::new(dedup_child.as_bytes());
            let (d4, _) = super::super::parallel::parse_ndjson_reader_direct_parallel(
                &mut r4,
                dedup_child.len(),
                1 << 20,
                "dedup-child",
                false,
                CheckPolicy::StrictArena,
                4,
            )
            .unwrap();
            let d4 = d4.unwrap();
            assert_eq!(format!("{d1:?}"), format!("{d4:?}"));
        }

        // Case 2: duplicate "Lean" followed by "Other" and child "trustCompiler" under ext id 2.
        // Must still resolve to `Lean.trustCompiler` and trigger `Declined` under `StrictArena`.
        let trust_compiler = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Lean\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"Lean\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"Other\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":2,\"str\":\"trustCompiler\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":4,\"type\":0}}\n",
        );
        let arena_tc = crate::parse::ndjson::parse_ndjson(trust_compiler.as_bytes()).unwrap();
        assert_eq!(
            arena_tc.format_name(arena_tc.decls[0].name()),
            "Lean.trustCompiler"
        );
        let mut rtc1 = std::io::Cursor::new(trust_compiler.as_bytes());
        let (dtc1, _) = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut rtc1,
            trust_compiler.len(),
            1 << 20,
            "dedup-trust-compiler",
            false,
            CheckPolicy::StrictArena,
        )
        .unwrap();
        let (out1, _) = check_direct_program(&dtc1.unwrap(), CheckConfig::default());
        assert!(
            matches!(out1, KernelOutcome::Declined(ref msg) if msg.contains("Lean.trustCompiler")),
            "expected Declined for Lean.trustCompiler (serial), got {out1:?}"
        );

        #[cfg(feature = "native-io")]
        {
            let mut rtc4 = std::io::Cursor::new(trust_compiler.as_bytes());
            let (dtc4, _) = super::super::parallel::parse_ndjson_reader_direct_parallel(
                &mut rtc4,
                trust_compiler.len(),
                1 << 20,
                "dedup-trust-compiler",
                false,
                CheckPolicy::StrictArena,
                4,
            )
            .unwrap();
            let (out4, _) = check_direct_program(&dtc4.unwrap(), CheckConfig::default());
            assert!(
                matches!(out4, KernelOutcome::Declined(ref msg) if msg.contains("Lean.trustCompiler")),
                "expected Declined for Lean.trustCompiler (parallel), got {out4:?}"
            );
        }
    }
}
