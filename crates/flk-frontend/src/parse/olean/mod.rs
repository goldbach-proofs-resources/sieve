//! Reader for Lean's little-endian, 64-bit compact-region module format.
#[cfg(feature = "native-io")]
pub mod discover;
#[cfg(feature = "native-io")]
pub mod fast;
pub mod header;
#[cfg(feature = "native-io")]
pub mod lazy;
#[cfg(feature = "native-io")]
pub mod private;
#[cfg(feature = "native-io")]
pub(crate) mod remap;

pub use header::OleanHeader;

use self::header::{fixed, invalid, word};
use crate::arena::intern::GlobalArena;
use crate::arena::names::AsciiNameBytes;
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::Arc;

type Result<T> = std::result::Result<T, KernelError>;

/// Validated `.olean` string slice preserving a zero-`from_utf8` ASCII witness when
/// `expected_chars == raw.len()` (99.9%+ of Lean `Name` segments).
enum OleanStr<'a> {
    Ascii(AsciiNameBytes<'a>),
    Utf8(&'a str),
}
fn size(b: &[u8], off: usize) -> Result<usize> {
    usize::try_from(word(b, off)?).map_err(|_| invalid("size overflow"))
}

// Consecutive little-endian fields are borrowed even when the input slice is unaligned.
#[derive(Clone, Copy, Debug)]
pub struct Fields<'a>(&'a [u8]);
impl<'a> Fields<'a> {
    pub fn iter(self) -> impl ExactSizeIterator<Item = u64> + 'a {
        self.0
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_le_bytes)
    }
    #[inline]
    fn len(self) -> usize {
        self.0.len() / 8
    }
    #[inline]
    fn at(self, i: usize) -> Result<u64> {
        word(
            self.0,
            i.checked_mul(8).ok_or_else(|| invalid("field overflow"))?,
        )
    }
    #[inline(always)]
    fn words<const N: usize>(self) -> Result<[u64; N]> {
        if self.0.len() != N * 8 {
            return Err(invalid("invalid typed constructor arity"));
        }
        let mut out = [0u64; N];
        let chunks = self.0.as_chunks::<8>().0;
        for i in 0..N {
            out[i] = u64::from_le_bytes(chunks[i]);
        }
        Ok(out)
    }
}

#[inline]
fn limbs_to_u64(limbs: &[u8]) -> Option<u64> {
    let (lo, hi) = if limbs.len() > 8 {
        (&limbs[..8], &limbs[8..])
    } else {
        (limbs, &[][..])
    };
    if hi.iter().any(|&b| b != 0) {
        return None;
    }
    let mut buf = [0u8; 8];
    buf[..lo.len()].copy_from_slice(lo);
    Some(u64::from_le_bytes(buf))
}

/// Validate a Lean 4.38+ (`.olean` v5) canonical big-natural `ByteArray` in O(1):
/// - little-endian 64-bit limbs: `len >= 8 && len % 8 == 0` (rejects negative big `Int`
///   which carries a trailing `0x01` sign byte with `len % 8 == 1`);
/// - highest 8-byte limb non-zero (canonical normalization);
/// - if `len == 8`, value `>= 2^63` (smaller naturals must use scalar tagging).
///
/// Returns `Ok(Some(v))` when it fits in `u64` (`len == 8`), or `Ok(None)` when `len > 8`.
#[inline]
fn validate_v5_bignat(limbs: &[u8]) -> Result<Option<u64>> {
    if limbs.len() < 8 || !limbs.len().is_multiple_of(8) {
        return Err(invalid("non-canonical olean v5 natural"));
    }
    let top = u64::from_le_bytes(
        limbs[limbs.len() - 8..]
            .try_into()
            .expect("8-byte top limb"),
    );
    if top == 0 {
        return Err(invalid("non-canonical olean v5 natural"));
    }
    if limbs.len() == 8 {
        if top < (1u64 << 63) {
            return Err(invalid("non-canonical olean v5 natural"));
        }
        Ok(Some(top))
    } else {
        Ok(None)
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Object<'a> {
    Scalar(u64),
    Ctor {
        tag: u8,
        fields: Fields<'a>,
        scalars: &'a [u8],
    },
    Array(Fields<'a>),
    String(&'a str),
    Mpz {
        negative: bool,
        limbs: &'a [u8],
    },
    ScalarArray(&'a [u8]),
    Thunk(Fields<'a>),
    RuntimeRef(Fields<'a>),
}
impl<'a> Object<'a> {
    fn fields(self) -> Fields<'a> {
        match self {
            Self::Ctor { fields, .. }
            | Self::Array(fields)
            | Self::Thunk(fields)
            | Self::RuntimeRef(fields) => fields,
            Self::Scalar(_) | Self::String(_) | Self::Mpz { .. } | Self::ScalarArray(_) => {
                Fields(&[])
            }
        }
    }
}
fn payload(b: &[u8], start: usize, count: usize, width: usize) -> Result<(&[u8], usize)> {
    let end = count
        .checked_mul(width)
        .and_then(|n| start.checked_add(n))
        .ok_or_else(|| invalid("object size overflow"))?;
    Ok((
        b.get(start..end)
            .ok_or_else(|| invalid("truncated payload"))?,
        end,
    ))
}
pub(super) fn decode<'a>(
    b: &'a [u8],
    addr: u64,
    h: OleanHeader<'_>,
) -> Result<(Object<'a>, usize)> {
    let head = fixed::<8>(b, 0)?;
    if head[..4] != [0; 4] {
        return Err(invalid("unexpected reference count"));
    }
    let sz = u16::from_le_bytes([head[4], head[5]]) as usize;
    let other = head[6] as usize;
    let tag = head[7];
    match tag {
        t if t <= 243 || (t == 244 && h.format_version == 1) => {
            let (f, end) = payload(b, 8, other, 8)?;
            let sc = b.get(end..sz).ok_or_else(|| invalid("invalid ctor size"))?;
            Ok((
                Object::Ctor {
                    tag,
                    fields: Fields(f),
                    scalars: sc,
                },
                sz,
            ))
        }
        246 | 248 | 249 => {
            let n = size(b, 8)?;
            if sz != 1 || size(b, 16)? != n {
                return Err(invalid("invalid compact container"));
            }
            match tag {
                246 => {
                    let (p, e) = payload(b, 24, n, 8)?;
                    Ok((Object::Array(Fields(p)), e))
                }
                248 if other != 0 => {
                    let (p, e) = payload(b, 24, n, other)?;
                    Ok((Object::ScalarArray(p), e))
                }
                249 => {
                    let (p, e) = payload(b, 32, n, 1)?;
                    let s = std::str::from_utf8(
                        p.strip_suffix(&[0])
                            .ok_or_else(|| invalid("missing string terminator"))?,
                    )
                    .map_err(|_| invalid("invalid UTF-8"))?;
                    let expected_chars = size(b, 24)?;
                    let chars_ok = if expected_chars == s.len() {
                        s.is_ascii()
                    } else if expected_chars < s.len() {
                        s.chars().count() == expected_chars
                    } else {
                        false
                    };
                    if !chars_ok {
                        return Err(invalid("invalid string length"));
                    }
                    Ok((Object::String(s), e))
                }
                _ => Err(invalid("zero element width")),
            }
        }
        250 if h.format_version < 5 => {
            let count = i32::from_le_bytes(fixed(b, 12)?);
            let abs_count = count.unsigned_abs() as usize;
            let gmp = h.flags & 1 != 0
                || (h.format_version == 1
                    && abs_count.checked_mul(8).and_then(|v| v.checked_add(24)) == Some(sz));
            let (n, width, negative) = if gmp {
                if u32::from_le_bytes(fixed(b, 8)?) != count.unsigned_abs() {
                    return Err(invalid("invalid GMP limb count"));
                }
                (abs_count, 8, count < 0)
            } else {
                (
                    u32::from_le_bytes(fixed(b, 12)?) as usize,
                    4,
                    fixed::<1>(b, 8)?[0] != 0,
                )
            };
            let (p, e) = payload(b, 24, n, width)?;
            if addr.checked_add(24) != Some(word(b, 16)?) || sz != e {
                return Err(invalid("invalid MPZ storage"));
            }
            Ok((Object::Mpz { negative, limbs: p }, e))
        }
        244 | 251..=253 => {
            let expected = if matches!(tag, 251 | 252) { 24 } else { 16 };
            if sz != expected || (expected == 24 && word(b, 16)? != 0) {
                return Err(invalid("invalid runtime reference"));
            }
            let (f, _) = payload(b, 8, 1, 8)?;
            Ok((
                if tag == 251 {
                    Object::Thunk(Fields(f))
                } else {
                    Object::RuntimeRef(Fields(f))
                },
                sz,
            ))
        }
        _ => Err(invalid("unsupported runtime tag")),
    }
}

#[derive(Debug)]
struct Segment<'a> {
    header: OleanHeader<'a>,
    bytes: &'a [u8],
    data_len: usize,
    // Zero for payload/padding, 1 pending, 2 active, 3 fully validated.
    state: Vec<u8>,
    ctors: usize,
}
impl<'a> Segment<'a> {
    #[inline(always)]
    fn index_aligned(&self, p: u64) -> Option<usize> {
        let off = p.wrapping_sub(self.header.base_addr);
        (off < self.data_len as u64).then_some((off >> 3) as usize)
    }
    #[inline(always)]
    fn is_validated(&self, i: usize) -> bool {
        self.state.is_empty() || self.state[i] == 3
    }
    fn object(&self, i: usize) -> Result<Object<'a>> {
        Ok(decode(
            &self.bytes[i * 8..self.data_len],
            self.header.base_addr + (i * 8) as u64,
            self.header,
        )?
        .0)
    }
    #[inline(always)]
    fn ctor_validated(&self, i: usize) -> Result<(u8, Fields<'a>, &'a [u8])> {
        let b = &self.bytes[i * 8..self.data_len];
        let head = fixed::<8>(b, 0)?;
        let sz = u16::from_le_bytes([head[4], head[5]]) as usize;
        let other = head[6] as usize;
        let tag = head[7];
        if tag <= 243 || (tag == 244 && self.header.format_version == 1) {
            let end = 8 + other * 8;
            let fields = b.get(8..end).ok_or_else(|| invalid("truncated payload"))?;
            let scalars = b.get(end..sz).ok_or_else(|| invalid("invalid ctor size"))?;
            Ok((tag, Fields(fields), scalars))
        } else {
            Err(invalid("expected constructor"))
        }
    }
    #[inline]
    fn fields_validated(&self, i: usize) -> Result<Fields<'a>> {
        let b = &self.bytes[i * 8..self.data_len];
        let head = fixed::<8>(b, 0)?;
        let tag = head[7];
        if tag <= 243 || (tag == 244 && self.header.format_version == 1) {
            let end = 8 + (head[6] as usize) * 8;
            return Ok(Fields(
                b.get(8..end).ok_or_else(|| invalid("truncated payload"))?,
            ));
        }
        Ok(self.object(i)?.fields())
    }
}

#[inline]
fn has_validated_prev_object(prev: &[Segment<'_>], p: u64) -> bool {
    prev.iter()
        .any(|s| s.index_aligned(p).is_some_and(|j| s.state[j] == 3))
}

const MAX_RETAINED_SCAN_BYTES: usize = 256 * 1024;
const MAX_RETAINED_SLOTS_WORDS: usize = 256 * 1024;

/// Reusable per-worker scratch buffers for `.olean` compact-region validation and lowering,
/// avoiding repeated multi-MiB heap allocations and OS zero-page faults across modules.
#[derive(Default)]
pub(super) struct DecodeScratch {
    scan_states: Vec<Vec<u8>>,
    typed_slots: Vec<Vec<u32>>,
    stack: Vec<Frame>,
    const_levels: Vec<LevelId>,
    list_ptrs: Vec<u64>,
}

impl DecodeScratch {
    #[inline]
    fn take_scan_state(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.scan_states.pop().unwrap_or_default();
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    #[inline]
    fn put_scan_state(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() > 0 && buf.capacity() <= MAX_RETAINED_SCAN_BYTES {
            buf.clear();
            self.scan_states.push(buf);
        }
    }

    #[inline]
    fn take_typed_slots(&mut self, len: usize) -> Vec<u32> {
        let mut buf = self.typed_slots.pop().unwrap_or_default();
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    #[inline]
    fn put_typed_slots(&mut self, mut buf: Vec<u32>) {
        if buf.capacity() > 0 && buf.capacity() <= MAX_RETAINED_SLOTS_WORDS {
            buf.clear();
            self.typed_slots.push(buf);
        }
    }
}

#[inline(never)]
fn decode_non_ctor_for_scan<'a>(
    rem: &'a [u8],
    addr: u64,
    header: OleanHeader<'_>,
) -> Result<(&'a [u8], usize, bool)> {
    let head = fixed::<8>(rem, 0)?;
    let tag = head[7];
    match tag {
        246 => {
            if head[..4] != [0; 4] || u16::from_le_bytes([head[4], head[5]]) != 1 {
                return Err(invalid("invalid compact container"));
            }
            let n = size(rem, 8)?;
            if size(rem, 16)? != n {
                return Err(invalid("invalid compact container"));
            }
            let (p, e) = payload(rem, 24, n, 8)?;
            Ok((p, e, false))
        }
        248 => {
            if head[..4] != [0; 4] || u16::from_le_bytes([head[4], head[5]]) != 1 || head[6] == 0 {
                return Err(invalid("invalid compact container"));
            }
            let n = size(rem, 8)?;
            if size(rem, 16)? != n {
                return Err(invalid("invalid compact container"));
            }
            let (_, e) = payload(rem, 24, n, head[6] as usize)?;
            Ok((&[][..], e, false))
        }
        249 => {
            // Validate compact String framing, NUL terminator, and char-count bound in O(1)
            // without running UTF-8 / `chars().count()` scans over unreachable docstring or
            // `EnvExtensionEntry` payloads; reachable strings are UTF-8 + char-count verified
            // on read in `OleanModule::string` / `decode`.
            if head[..4] != [0; 4] || u16::from_le_bytes([head[4], head[5]]) != 1 {
                return Err(invalid("invalid compact container"));
            }
            let n = size(rem, 8)?;
            if size(rem, 16)? != n {
                return Err(invalid("invalid compact container"));
            }
            let (p, e) = payload(rem, 32, n, 1)?;
            let Some(raw) = p.strip_suffix(&[0]) else {
                return Err(invalid("missing string terminator"));
            };
            if size(rem, 24)? > raw.len() {
                return Err(invalid("invalid string length"));
            }
            Ok((&[][..], e, false))
        }
        _ => {
            let (obj, n) = decode(rem, addr, header)?;
            let is_ctor = matches!(obj, Object::Ctor { .. });
            Ok((obj.fields().0, n, is_ctor))
        }
    }
}

#[inline(never)]
fn scan_segment<'a, const MULTI: bool>(
    prev: &[Segment<'a>],
    bytes: &'a [u8],
    header: OleanHeader<'a>,
    h: usize,
    mut state: Vec<u8>,
) -> Result<(Segment<'a>, Vec<usize>)> {
    let seg_base = header.base_addr;
    let data_len = header.data_len(bytes.len())?;
    if header.format_version >= 4 && bytes[data_len..] != [0u8; 8] {
        return Err(invalid("unsupported non-zero olean v4/v5 footer"));
    }
    let seg_len = data_len as u64;
    let words = data_len.div_ceil(8);
    if state.len() != words {
        state.clear();
        state.resize(words, 0);
    }
    let mut pending = Vec::new();
    let mut at = h + 8;
    let mut ctors = 0usize;
    while at < data_len {
        let rem = &bytes[at..data_len];
        let head = fixed::<8>(rem, 0)?;
        let tag = head[7];
        let (fields, n) = if tag <= 243 {
            if head[..4] != [0; 4] {
                return Err(invalid("unexpected reference count"));
            }
            let sz = u16::from_le_bytes([head[4], head[5]]) as usize;
            let fields_end = 8 + (head[6] as usize) * 8;
            if sz < fields_end || sz > rem.len() {
                return Err(invalid("invalid ctor size"));
            }
            ctors += 1;
            (&rem[8..fields_end], sz)
        } else {
            let (f, n, is_ctor) = decode_non_ctor_for_scan(rem, seg_base + at as u64, header)?;
            if is_ctor {
                ctors += 1;
            }
            (f, n)
        };
        let mut ready = true;
        for chunk in fields.as_chunks::<8>().0 {
            let p = u64::from_le_bytes(*chunk);
            if p & 1 != 0 {
                continue;
            }
            if p & 7 != 0 {
                return Err(invalid("pointer outside validated compact regions"));
            }
            let off = p.wrapping_sub(seg_base);
            if off < seg_len {
                ready &= state[(off >> 3) as usize] == 3;
            } else if !MULTI || !has_validated_prev_object(prev, p) {
                return Err(invalid("pointer outside validated compact regions"));
            }
        }
        let word_idx = at >> 3;
        state[word_idx] = if ready {
            3
        } else {
            pending.push(word_idx);
            1
        };
        at = at
            .checked_add(n)
            .and_then(|v| v.checked_add(7))
            .ok_or_else(|| invalid("size overflow"))?
            & !7;
    }
    if at != data_len {
        return Err(invalid("truncated object padding"));
    }
    Ok((
        Segment {
            header,
            bytes,
            data_len,
            state,
            ctors,
        },
        pending,
    ))
}

#[cold]
fn verify_pending(seg: &mut Segment<'_>, pending: Vec<usize>) -> Result<()> {
    let mut stack = Vec::new();
    for i in pending {
        if seg.state[i] == 3 {
            continue;
        }
        seg.state[i] = 2;
        stack.push((i, seg.fields_validated(i)?.iter()));
        while let Some((i, children)) = stack.last_mut() {
            let Some(p) = children.next() else {
                seg.state[*i] = 3;
                stack.pop();
                continue;
            };
            if p & 1 != 0 {
                continue;
            }
            let Some(j) = seg.index_aligned(p) else {
                continue;
            }; // earlier segments checked in scan
            match seg.state[j] {
                3 => {}
                1 => {
                    seg.state[j] = 2;
                    stack.push((j, seg.fields_validated(j)?.iter()))
                }
                2 => return Err(invalid("cycle in compact region")),
                _ => return Err(invalid("pointer does not address an object")),
            }
        }
    }
    Ok(())
}

#[derive(Debug, Default)]
struct Regions<'a> {
    parts: Vec<Segment<'a>>,
}
impl<'a> Regions<'a> {
    /// Drop per-word validation tables after every segment and root has been verified.
    /// Internal lowering paths only dereference pointers extracted from validated roots
    /// and object fields, so every reachable non-scalar pointer is already proven `state == 3`.
    fn release_validation_state_into(&mut self, scratch: &mut DecodeScratch) {
        for seg in &mut self.parts {
            let state = std::mem::take(&mut seg.state);
            scratch.put_scan_state(state);
        }
    }
    #[cfg(test)]
    fn release_validation_state(&mut self) {
        for seg in &mut self.parts {
            seg.state = Vec::new();
        }
    }
    #[inline]
    fn object(&self, p: u64) -> Result<Object<'a>> {
        if p & 1 != 0 {
            return Ok(Object::Scalar(p >> 1));
        }
        if p & 7 != 0 {
            return Err(invalid(
                "pointer does not address an aligned object in a loaded region",
            ));
        }
        for seg in self.parts.iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_validated(i) {
                    break;
                }
                return seg.object(i);
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    fn push_with_scratch(&mut self, bytes: &'a [u8], scratch: &mut DecodeScratch) -> Result<u64> {
        let (header, h) = OleanHeader::read(bytes)?;
        if let Some(first) = self.parts.first().map(|s| s.header) {
            if (
                first.format_version,
                first.flags,
                first.lean_version,
                first.git_hash,
            ) != (
                header.format_version,
                header.flags,
                header.lean_version,
                header.git_hash,
            ) {
                return Err(KernelError::new(
                    "olean_toolchain_mismatch",
                    "incompatible compact-region headers in one module",
                ));
            }
        }
        if self.parts.iter().any(|s| {
            header.base_addr < s.header.base_addr + s.bytes.len() as u64
                && s.header.base_addr < header.base_addr + bytes.len() as u64
        }) {
            return Err(invalid("overlapping compact regions"));
        }
        let root = word(bytes, h)?;
        let data_len = header.data_len(bytes.len())?;
        let state = scratch.take_scan_state(data_len.div_ceil(8));
        let (mut seg, pending) = if self.parts.is_empty() {
            scan_segment::<false>(&[], bytes, header, h, state)?
        } else {
            scan_segment::<true>(&self.parts, bytes, header, h, state)?
        };
        if !pending.is_empty() {
            verify_pending(&mut seg, pending)?;
        }
        self.parts.push(seg);
        self.object(root)?;
        Ok(root)
    }
    fn push(&mut self, bytes: &'a [u8]) -> Result<u64> {
        let mut scratch = DecodeScratch::default();
        self.push_with_scratch(bytes, &mut scratch)
    }
}
#[derive(Debug)]
pub struct OleanModule<'a> {
    pub header: OleanHeader<'a>,
    pub imports: Fields<'a>,
    pub const_names: Fields<'a>,
    pub constants: Fields<'a>,
    pub extra_const_names: Fields<'a>,
    regions: Arc<Regions<'a>>,
    budget: usize,
    import_flags: usize,
}
impl<'a> OleanModule<'a> {
    pub fn object(&self, p: u64) -> Result<Object<'a>> {
        self.regions.object(p)
    }
    #[inline]
    fn ctor(&self, p: u64) -> Result<(u8, Fields<'a>, &'a [u8])> {
        if p & 7 != 0 {
            return Err(if p & 1 != 0 {
                invalid("expected constructor")
            } else {
                invalid("pointer does not address an aligned object in a loaded region")
            });
        }
        for seg in self.regions.parts.iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_validated(i) {
                    break;
                }
                return seg.ctor_validated(i);
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    #[inline]
    fn record(&self, p: u64, tag: u8, n: usize) -> Result<(Fields<'a>, &'a [u8])> {
        let (t, f, s) = self.ctor(p)?;
        if t != tag || f.len() != n {
            return Err(invalid("unexpected record layout"));
        }
        Ok((f, s))
    }
    fn array(&self, p: u64) -> Result<Fields<'a>> {
        match self.object(p)? {
            Object::Array(f) => Ok(f),
            Object::Scalar(_)
            | Object::Ctor { .. }
            | Object::String(_)
            | Object::Mpz { .. }
            | Object::ScalarArray(_)
            | Object::Thunk(_)
            | Object::RuntimeRef(_) => Err(invalid("expected array")),
        }
    }
    #[inline]
    fn string_or_ascii(&self, p: u64) -> Result<OleanStr<'a>> {
        if p & 7 != 0 {
            return Err(if p & 1 != 0 {
                invalid("expected string")
            } else {
                invalid("pointer does not address an aligned object in a loaded region")
            });
        }
        for seg in self.regions.parts.iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_validated(i) {
                    break;
                }
                let b = &seg.bytes[i * 8..seg.data_len];
                let head = fixed::<8>(b, 0)?;
                if head[7] != 249 {
                    return Err(invalid("expected string"));
                }
                let n = size(b, 8)?;
                let end = 32usize
                    .checked_add(n)
                    .ok_or_else(|| invalid("object size overflow"))?;
                let raw = b
                    .get(32..end)
                    .and_then(|s| s.strip_suffix(&[0]))
                    .ok_or_else(|| invalid("missing string terminator"))?;
                let expected_chars = size(b, 24)?;
                if expected_chars == raw.len() {
                    // Single-pass SWAR/SIMD ASCII validation proves both UTF-8 validity and
                    // `chars().count() == raw.len()`, avoiding a double `from_utf8` + `is_ascii`
                    // scan and allowing direct `GlobalArena::intern_name_ascii`.
                    return match AsciiNameBytes::try_from_ascii(raw) {
                        Some(ascii) => Ok(OleanStr::Ascii(ascii)),
                        None => {
                            let _ =
                                std::str::from_utf8(raw).map_err(|_| invalid("invalid UTF-8"))?;
                            Err(invalid("invalid string length"))
                        }
                    };
                }
                let s = std::str::from_utf8(raw).map_err(|_| invalid("invalid UTF-8"))?;
                if expected_chars < s.len() && s.chars().count() == expected_chars {
                    return Ok(OleanStr::Utf8(s));
                }
                return Err(invalid("invalid string length"));
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    #[inline]
    fn string(&self, p: u64) -> Result<&'a str> {
        if p & 7 != 0 {
            return Err(if p & 1 != 0 {
                invalid("expected string")
            } else {
                invalid("pointer does not address an aligned object in a loaded region")
            });
        }
        for seg in self.regions.parts.iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_validated(i) {
                    break;
                }
                let b = &seg.bytes[i * 8..seg.data_len];
                let head = fixed::<8>(b, 0)?;
                if head[7] != 249 {
                    return Err(invalid("expected string"));
                }
                let n = size(b, 8)?;
                let end = 32usize
                    .checked_add(n)
                    .ok_or_else(|| invalid("object size overflow"))?;
                let raw = b
                    .get(32..end)
                    .and_then(|s| s.strip_suffix(&[0]))
                    .ok_or_else(|| invalid("missing string terminator"))?;
                let expected_chars = size(b, 24)?;
                let s = std::str::from_utf8(raw).map_err(|_| invalid("invalid UTF-8"))?;
                let chars_ok = if expected_chars == s.len() {
                    s.is_ascii()
                } else if expected_chars < s.len() {
                    s.chars().count() == expected_chars
                } else {
                    false
                };
                if !chars_ok {
                    return Err(invalid("invalid string length"));
                }
                return Ok(s);
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    #[inline]
    fn byte_array(&self, p: u64) -> Result<&'a [u8]> {
        if p & 7 != 0 {
            return Err(if p & 1 != 0 {
                invalid("expected byte array")
            } else {
                invalid("pointer does not address an aligned object in a loaded region")
            });
        }
        for seg in self.regions.parts.iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_validated(i) {
                    break;
                }
                let b = &seg.bytes[i * 8..seg.data_len];
                let head = fixed::<8>(b, 0)?;
                if head[7] != 248 || head[6] != 1 {
                    return Err(invalid("expected byte array"));
                }
                let n = size(b, 8)?;
                let end = 24usize
                    .checked_add(n)
                    .ok_or_else(|| invalid("object size overflow"))?;
                return b.get(24..end).ok_or_else(|| invalid("truncated payload"));
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    #[inline]
    fn nat(&self, p: u64) -> Result<u64> {
        if p & 1 != 0 {
            return Ok(p >> 1);
        }
        if self.header.format_version >= 5 {
            let limbs = self.byte_array(p)?;
            return match validate_v5_bignat(limbs)? {
                Some(v) => Ok(v),
                None => Err(invalid("natural exceeds u64")),
            };
        }
        match self.object(p)? {
            Object::Mpz {
                negative: false,
                limbs,
            } => limbs_to_u64(limbs).ok_or_else(|| invalid("natural exceeds u64")),
            Object::Scalar(_)
            | Object::Ctor { .. }
            | Object::Array(_)
            | Object::String(_)
            | Object::Mpz { .. }
            | Object::ScalarArray(_)
            | Object::Thunk(_)
            | Object::RuntimeRef(_) => Err(invalid("expected natural")),
        }
    }
    #[inline]
    fn small(&self, p: u64) -> Result<u32> {
        if p & 1 != 0 {
            return u32::try_from(p >> 1).map_err(|_| invalid("natural exceeds u32"));
        }
        self.nat(p)?
            .try_into()
            .map_err(|_| invalid("natural exceeds u32"))
    }
}
pub fn parse_olean_bytes(bytes: &[u8]) -> Result<OleanModule<'_>> {
    let mut regions = Regions::default();
    let root = regions.push(bytes)?;
    module_view(Arc::new(regions), root, bytes.len())
}
fn module_view<'a>(regions: Arc<Regions<'a>>, root: u64, len: usize) -> Result<OleanModule<'a>> {
    let empty = Fields(&[]);
    let mut m = OleanModule {
        header: regions.parts[0].header,
        regions,
        budget: len.saturating_mul(16),
        import_flags: 0,
        imports: empty,
        const_names: empty,
        constants: empty,
        extra_const_names: empty,
    };
    let (f, s) = m.record(root, 0, m.header.module_fields() as usize)?;
    // ModuleData gained the isModule scalar with Lean's module system.
    let import_flags = if s.is_empty() {
        1
    } else {
        flag(s, 0)?;
        3
    };
    m.import_flags = import_flags;
    m.imports = m.array(f.at(0)?)?;
    m.const_names = m.array(f.at(1)?)?;
    m.constants = m.array(f.at(2)?)?;
    m.extra_const_names = m.array(f.at(3)?)?;
    m.array(f.at(4)?)?;
    if m.const_names.iter().len() != m.constants.iter().len() {
        return Err(invalid("constant array length mismatch"));
    }
    Ok(m)
}
fn byte(s: &[u8], i: usize) -> Result<u8> {
    s.get(i)
        .copied()
        .ok_or_else(|| invalid("missing scalar field"))
}
fn flag(s: &[u8], i: usize) -> Result<bool> {
    match byte(s, i)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid("invalid boolean")),
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum Role {
    Name,
    Level,
    Expr,
}
use Role::{Expr, Level, Name};

const SPARSE_SEG: u16 = u16::MAX;
const FRAME_VISIT: u8 = u8::MAX;

#[derive(Clone, Copy)]
struct SlotLoc {
    seg: u16,
    idx: u32,
}
impl SlotLoc {
    const SPARSE: Self = Self {
        seg: SPARSE_SEG,
        idx: 0,
    };
}

#[derive(Clone, Copy)]
struct Frame {
    ptr: u64,
    word_idx: u32,
    seg_idx: u16,
    role: Role,
    /// `FRAME_VISIT` (`0xff`) for initial traversal; otherwise the validated ctor tag (`0..=11`).
    finish_tag: u8,
}
impl Frame {
    #[inline(always)]
    fn visit(role: Role, ptr: u64) -> Self {
        Self {
            ptr,
            word_idx: 0,
            seg_idx: SPARSE_SEG,
            role,
            finish_tag: FRAME_VISIT,
        }
    }
    #[inline(always)]
    fn finish(loc: SlotLoc, role: Role, ptr: u64, tag: u8) -> Self {
        Self {
            ptr,
            word_idx: loc.idx,
            seg_idx: loc.seg,
            role,
            finish_tag: tag,
        }
    }
}

// Serialized addresses are aligned and dense inside each segment. The common
// case stores one typed handle at its word offset. Preserve arbitrary u32 IDs
// and valid objects interpreted in more than one role in the overflow map.
struct SegmentSlots {
    base: u64,
    part_idx: u16,
    slots: Vec<u32>,
}

struct TypedIds {
    segments: Vec<SegmentSlots>,
    overflow: HashMap<(Role, u64), u32>,
}
impl TypedIds {
    fn new_with_scratch(m: &OleanModule<'_>, scratch: &mut DecodeScratch) -> Self {
        let mut segments: Vec<SegmentSlots> = m
            .regions
            .parts
            .iter()
            .enumerate()
            .map(|(part_idx, s)| SegmentSlots {
                base: s.header.base_addr,
                part_idx: part_idx as u16,
                slots: scratch.take_typed_slots(s.bytes.len().div_ceil(8)),
            })
            .collect();
        // Probe the largest compact region (usually `.olean.private`, then `.olean`,
        // then tiny `.olean.server`) first on every pointer lookup.
        segments.sort_by_key(|a| std::cmp::Reverse(a.slots.len()));
        Self {
            segments,
            overflow: HashMap::default(),
        }
    }
    fn recycle_into(self, scratch: &mut DecodeScratch) {
        for seg in self.segments {
            scratch.put_typed_slots(seg.slots);
        }
    }
    #[cfg(feature = "native-io")]
    fn sparse(cap: usize) -> Self {
        Self {
            segments: Vec::new(),
            overflow: HashMap::with_capacity_and_hasher(cap, Default::default()),
        }
    }
    #[inline(always)]
    fn get(&self, role: Role, ptr: u64) -> Option<u32> {
        if ptr & 7 != 0 {
            return (ptr == 1 && role != Expr).then_some(0);
        }
        for seg in &self.segments {
            let i = ptr.wrapping_sub(seg.base) >> 3;
            if i < seg.slots.len() as u64 {
                let slot = seg.slots[i as usize];
                if slot == 0 {
                    return None;
                }
                if slot & 3 == role as u32 + 1 {
                    return Some(slot >> 2);
                }
                return self.overflow.get(&(role, ptr)).copied();
            }
        }
        if self.segments.is_empty() {
            return self.overflow.get(&(role, ptr)).copied();
        }
        None
    }
    #[inline(always)]
    fn insert(&mut self, role: Role, ptr: u64, id: u32) {
        if self.segments.is_empty() {
            self.overflow.insert((role, ptr), id);
            return;
        }
        for seg in &mut self.segments {
            let i = ptr.wrapping_sub(seg.base) >> 3;
            if i < seg.slots.len() as u64 {
                let slot = &mut seg.slots[i as usize];
                if *slot == 0 && id <= u32::MAX >> 2 {
                    *slot = (id << 2) | (role as u32 + 1);
                } else {
                    // A nonzero slot with tag zero designates overflow only.
                    if *slot == 0 {
                        *slot = 4;
                    }
                    self.overflow.insert((role, ptr), id);
                }
                return;
            }
        }
        unreachable!("only validated constructor pointers are memoized")
    }
    #[inline(always)]
    fn insert_loc(&mut self, loc: SlotLoc, role: Role, ptr: u64, id: u32) {
        if loc.seg == SPARSE_SEG {
            self.insert(role, ptr, id);
            return;
        }
        let slot = &mut self.segments[loc.seg as usize].slots[loc.idx as usize];
        if *slot == 0 && id <= u32::MAX >> 2 {
            *slot = (id << 2) | (role as u32 + 1);
        } else {
            if *slot == 0 {
                *slot = 4;
            }
            self.overflow.insert((role, ptr), id);
        }
    }
}
struct Lower<'a, 'b> {
    m: &'b OleanModule<'a>,
    arena: &'b mut GlobalArena,
    ids: TypedIds,
    // Shared tails in compact lists expand into owned slices in the arena.
    remaining: usize,
    stack: Vec<Frame>,
    const_levels: Vec<LevelId>,
    list_ptrs: Vec<u64>,
}
impl<'a, 'b> Lower<'a, 'b> {
    #[cfg(feature = "native-io")]
    fn new(
        m: &'b OleanModule<'a>,
        arena: &'b mut GlobalArena,
        ids: TypedIds,
        budget: usize,
    ) -> Self {
        Self {
            m,
            arena,
            ids,
            remaining: budget,
            stack: Vec::with_capacity(64),
            const_levels: Vec::with_capacity(8),
            list_ptrs: Vec::with_capacity(8),
        }
    }
    fn new_with_scratch(
        m: &'b OleanModule<'a>,
        arena: &'b mut GlobalArena,
        ids: TypedIds,
        budget: usize,
        scratch: &mut DecodeScratch,
    ) -> Self {
        let mut stack = std::mem::take(&mut scratch.stack);
        stack.clear();
        let mut const_levels = std::mem::take(&mut scratch.const_levels);
        const_levels.clear();
        let mut list_ptrs = std::mem::take(&mut scratch.list_ptrs);
        list_ptrs.clear();
        Self {
            m,
            arena,
            ids,
            remaining: budget,
            stack,
            const_levels,
            list_ptrs,
        }
    }
    fn recycle_into(mut self, scratch: &mut DecodeScratch) {
        self.ids.recycle_into(scratch);
        if self.stack.capacity() <= 65_536 {
            self.stack.clear();
            scratch.stack = self.stack;
        }
        if self.const_levels.capacity() <= 4_096 {
            self.const_levels.clear();
            scratch.const_levels = self.const_levels;
        }
        if self.list_ptrs.capacity() <= 4_096 {
            self.list_ptrs.clear();
            scratch.list_ptrs = self.list_ptrs;
        }
    }
    #[inline(always)]
    fn charge(&mut self, n: usize) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(n)
            .ok_or_else(|| invalid("expanded module exceeds loading budget"))?;
        Ok(())
    }
    #[inline(always)]
    fn id(&self, r: Role, p: u64) -> Result<u32> {
        self.ids
            .get(r, p)
            .ok_or_else(|| invalid("typed child missing"))
    }
    #[inline]
    fn intern_binder(&mut self, tag: u8, n: u32, ty: u32, body: u32, s: &[u8]) -> Result<u32> {
        let info = match byte(s, 8)? {
            0 => BinderInfo::Default,
            1 => BinderInfo::Implicit,
            2 => BinderInfo::StrictImplicit,
            3 => BinderInfo::InstImplicit,
            _ => return Err(invalid("invalid binder info")),
        };
        Ok(if self.arena.is_uninterned_exprs() {
            if tag == 6 {
                self.arena
                    .push_uninterned_lam(NameId(n), ExprId(ty), ExprId(body), info)
                    .0
            } else {
                self.arena
                    .push_uninterned_forall(NameId(n), ExprId(ty), ExprId(body), info)
                    .0
            }
        } else if tag == 6 {
            self.arena
                .intern_lam(NameId(n), ExprId(ty), ExprId(body), info)
                .0
        } else {
            self.arena
                .intern_forall(NameId(n), ExprId(ty), ExprId(body), info)
                .0
        })
    }
    #[inline]
    fn intern_lit(&mut self, lit_ptr: u64) -> Result<u32> {
        let (lt, lf, _) = self.m.ctor(lit_ptr)?;
        if lf.len() != 1 {
            return Err(invalid("invalid literal layout"));
        }
        let val = lf.words::<1>()?[0];
        let uninterned = self.arena.is_uninterned_exprs();
        match lt {
            0 if val & 1 != 0 => Ok(if uninterned {
                self.arena.push_uninterned_nat_u64(val >> 1).0
            } else {
                self.arena.intern_nat_u64(val >> 1).0
            }),
            0 if self.m.header.format_version >= 5 => {
                let limbs = self.m.byte_array(val)?;
                match validate_v5_bignat(limbs)? {
                    Some(v) => {
                        self.charge(8)?;
                        Ok(if uninterned {
                            self.arena.push_uninterned_nat_u64(v).0
                        } else {
                            self.arena.intern_nat_u64(v).0
                        })
                    }
                    None => {
                        self.charge(limbs.len())?;
                        let big = BigUint::from_bytes_le(limbs);
                        Ok(if uninterned {
                            self.arena.push_uninterned_nat_big(&big).0
                        } else {
                            self.arena.intern_nat_big(&big).0
                        })
                    }
                }
            }
            0 => match self.m.object(val)? {
                Object::Mpz {
                    negative: false,
                    limbs,
                } => {
                    self.charge(limbs.len())?;
                    if let Some(v) = limbs_to_u64(limbs) {
                        Ok(if uninterned {
                            self.arena.push_uninterned_nat_u64(v).0
                        } else {
                            self.arena.intern_nat_u64(v).0
                        })
                    } else {
                        let big = BigUint::from_bytes_le(limbs);
                        Ok(if uninterned {
                            self.arena.push_uninterned_nat_big(&big).0
                        } else {
                            self.arena.intern_nat_big(&big).0
                        })
                    }
                }
                Object::Scalar(_)
                | Object::Ctor { .. }
                | Object::Array(_)
                | Object::String(_)
                | Object::Mpz { .. }
                | Object::ScalarArray(_)
                | Object::Thunk(_)
                | Object::RuntimeRef(_) => Err(invalid("invalid literal")),
            },
            1 => {
                let st = self.m.string(val)?;
                self.charge(st.len())?;
                Ok(if uninterned {
                    self.arena.push_uninterned_str(st).0
                } else {
                    self.arena.intern_str(st).0
                })
            }
            2 if self.m.header.format_version >= 5 => {
                let bytes = self.m.byte_array(val)?;
                self.charge(bytes.len())?;
                Ok(if uninterned {
                    self.arena.push_uninterned_bytes(bytes).0
                } else {
                    self.arena.intern_bytes(bytes).0
                })
            }
            _ => Err(invalid("invalid literal")),
        }
    }
    fn ensure_uncached(&mut self, role: Role, ptr: u64) -> Result<u32> {
        self.stack.clear();
        self.stack.push(Frame::visit(role, ptr));
        while let Some(frame) = self.stack.pop() {
            let r = frame.role;
            let p = frame.ptr;
            if frame.finish_tag == FRAME_VISIT {
                let (loc, t, f, s) = if self.ids.segments.is_empty() {
                    if self.ids.get(r, p).is_some() {
                        continue;
                    }
                    let (t, f, s) = self.m.ctor(p)?;
                    (SlotLoc::SPARSE, t, f, s)
                } else {
                    if p & 7 != 0 {
                        if p == 1 && r != Expr {
                            continue;
                        }
                        return Err(if p & 1 != 0 {
                            invalid("expected constructor")
                        } else {
                            invalid("pointer does not address an aligned object in a loaded region")
                        });
                    }
                    let mut located = None;
                    for (slot_seg, seg_slots) in self.ids.segments.iter().enumerate() {
                        let i = p.wrapping_sub(seg_slots.base) >> 3;
                        if i < seg_slots.slots.len() as u64 {
                            let idx = i as usize;
                            let slot = seg_slots.slots[idx];
                            if slot != 0
                                && (slot & 3 == r as u32 + 1
                                    || self.ids.overflow.contains_key(&(r, p)))
                            {
                                located = Some(Ok(()));
                                break;
                            }
                            located = Some(Err((slot_seg, seg_slots.part_idx as usize, idx)));
                            break;
                        }
                    }
                    let (slot_seg, part_idx, word_idx) = match located {
                        Some(Ok(())) => continue,
                        Some(Err(pos)) => pos,
                        None => {
                            return Err(invalid(
                                "pointer does not address an aligned object in a loaded region",
                            ))
                        }
                    };
                    let seg = &self.m.regions.parts[part_idx];
                    if !seg.is_validated(word_idx) {
                        return Err(invalid(
                            "pointer does not address an aligned object in a loaded region",
                        ));
                    }
                    let (t, f, s) = seg.ctor_validated(word_idx)?;
                    let loc = if slot_seg < SPARSE_SEG as usize && word_idx <= u32::MAX as usize {
                        SlotLoc {
                            seg: slot_seg as u16,
                            idx: word_idx as u32,
                        }
                    } else {
                        SlotLoc::SPARSE
                    };
                    (loc, t, f, s)
                };

                match (r, t) {
                    (Expr, 5) => {
                        let [p0, p1] = f.words::<2>()?;
                        match (self.ids.get(Expr, p0), self.ids.get(Expr, p1)) {
                            (Some(a), Some(b)) => {
                                let id = if self.arena.is_uninterned_exprs() {
                                    self.arena.push_uninterned_app(ExprId(a), ExprId(b)).0
                                } else {
                                    self.arena.intern_app(ExprId(a), ExprId(b)).0
                                };
                                self.ids.insert_loc(loc, Expr, p, id);
                            }
                            (id0, id1) => {
                                self.stack.push(Frame::finish(loc, Expr, p, 5));
                                if id0.is_none() {
                                    self.stack.push(Frame::visit(Expr, p0));
                                }
                                if id1.is_none() {
                                    self.stack.push(Frame::visit(Expr, p1));
                                }
                            }
                        }
                    }
                    (Expr, 0) => {
                        let [idx_ptr] = f.words::<1>()?;
                        let idx = self.m.small(idx_ptr)?;
                        let id = if self.arena.is_uninterned_exprs() {
                            self.arena.push_uninterned_bvar(idx).0
                        } else {
                            self.arena.intern_bvar(idx).0
                        };
                        self.ids.insert_loc(loc, Expr, p, id);
                    }
                    (Expr, 4) => {
                        let [name_ptr, lvls_ptr] = f.words::<2>()?;
                        let name_id = self.ids.get(Name, name_ptr);
                        if lvls_ptr == 1 {
                            if let Some(n) = name_id {
                                let id = if self.arena.is_uninterned_exprs() {
                                    self.arena.push_uninterned_const(NameId(n), &[]).0
                                } else {
                                    self.arena.intern_const(NameId(n), &[]).0
                                };
                                self.ids.insert_loc(loc, Expr, p, id);
                            } else {
                                self.stack.push(Frame::finish(loc, Expr, p, 4));
                                self.stack.push(Frame::visit(Name, name_ptr));
                            }
                        } else {
                            self.list_ptrs.clear();
                            let mut q = lvls_ptr;
                            while q != 1 {
                                self.charge(8)?;
                                let (lf, _) = self.m.record(q, 1, 2)?;
                                let [head, tail] = lf.words::<2>()?;
                                self.list_ptrs.push(head);
                                q = tail;
                            }
                            let mut all_cached = name_id.is_some();
                            if all_cached {
                                self.const_levels.clear();
                                for &lp in &self.list_ptrs {
                                    if let Some(lid) = self.ids.get(Level, lp) {
                                        self.const_levels.push(LevelId(lid));
                                    } else {
                                        all_cached = false;
                                        break;
                                    }
                                }
                            }
                            if all_cached {
                                let n = NameId(name_id.unwrap());
                                let id = if self.arena.is_uninterned_exprs() {
                                    self.arena.push_uninterned_const(n, &self.const_levels).0
                                } else {
                                    self.arena.intern_const(n, &self.const_levels).0
                                };
                                self.ids.insert_loc(loc, Expr, p, id);
                            } else {
                                self.stack.push(Frame::finish(loc, Expr, p, 4));
                                if name_id.is_none() {
                                    self.stack.push(Frame::visit(Name, name_ptr));
                                }
                                for &lp in &self.list_ptrs {
                                    if self.ids.get(Level, lp).is_none() {
                                        self.stack.push(Frame::visit(Level, lp));
                                    }
                                }
                            }
                        }
                    }
                    (Expr, 6 | 7) => {
                        let [p0, p1, p2] = f.words::<3>()?;
                        match (
                            self.ids.get(Name, p0),
                            self.ids.get(Expr, p1),
                            self.ids.get(Expr, p2),
                        ) {
                            (Some(n), Some(ty), Some(body)) => {
                                let id = self.intern_binder(t, n, ty, body, s)?;
                                self.ids.insert_loc(loc, Expr, p, id);
                            }
                            (id0, id1, id2) => {
                                self.stack.push(Frame::finish(loc, Expr, p, t));
                                if id0.is_none() {
                                    self.stack.push(Frame::visit(Name, p0));
                                }
                                if id1.is_none() {
                                    self.stack.push(Frame::visit(Expr, p1));
                                }
                                if id2.is_none() {
                                    self.stack.push(Frame::visit(Expr, p2));
                                }
                            }
                        }
                    }
                    (Expr, 3) => {
                        let [p0] = f.words::<1>()?;
                        if let Some(u) = self.ids.get(Level, p0) {
                            let id = if self.arena.is_uninterned_exprs() {
                                self.arena.push_uninterned_sort(LevelId(u)).0
                            } else {
                                self.arena.intern_sort(LevelId(u)).0
                            };
                            self.ids.insert_loc(loc, Expr, p, id);
                        } else {
                            self.stack.push(Frame::finish(loc, Expr, p, 3));
                            self.stack.push(Frame::visit(Level, p0));
                        }
                    }
                    (Expr, 8) => {
                        let [p0, p1, p2, p3] = f.words::<4>()?;
                        match (
                            self.ids.get(Name, p0),
                            self.ids.get(Expr, p1),
                            self.ids.get(Expr, p2),
                            self.ids.get(Expr, p3),
                        ) {
                            (Some(n), Some(ty), Some(val), Some(body)) => {
                                let nd = flag(s, 8)?;
                                let id = if self.arena.is_uninterned_exprs() {
                                    self.arena
                                        .push_uninterned_let(
                                            NameId(n),
                                            ExprId(ty),
                                            ExprId(val),
                                            ExprId(body),
                                            nd,
                                        )
                                        .0
                                } else {
                                    self.arena
                                        .intern_let(
                                            NameId(n),
                                            ExprId(ty),
                                            ExprId(val),
                                            ExprId(body),
                                            nd,
                                        )
                                        .0
                                };
                                self.ids.insert_loc(loc, Expr, p, id);
                            }
                            (id0, id1, id2, id3) => {
                                self.stack.push(Frame::finish(loc, Expr, p, 8));
                                if id0.is_none() {
                                    self.stack.push(Frame::visit(Name, p0));
                                }
                                if id1.is_none() {
                                    self.stack.push(Frame::visit(Expr, p1));
                                }
                                if id2.is_none() {
                                    self.stack.push(Frame::visit(Expr, p2));
                                }
                                if id3.is_none() {
                                    self.stack.push(Frame::visit(Expr, p3));
                                }
                            }
                        }
                    }
                    (Expr, 9) => {
                        let [lit_ptr] = f.words::<1>()?;
                        let id = self.intern_lit(lit_ptr)?;
                        self.ids.insert_loc(loc, Expr, p, id);
                    }
                    (Expr, 10) => {
                        let [_mdata, p1] = f.words::<2>()?;
                        if let Some(inner) = self.ids.get(Expr, p1) {
                            let id = if self.arena.is_uninterned_exprs() {
                                self.arena.push_uninterned_mdata(ExprId(inner)).0
                            } else {
                                self.arena.intern_mdata(ExprId(inner)).0
                            };
                            self.ids.insert_loc(loc, Expr, p, id);
                        } else {
                            self.stack.push(Frame::finish(loc, Expr, p, 10));
                            self.stack.push(Frame::visit(Expr, p1));
                        }
                    }
                    (Expr, 11) => {
                        let [p0, idx_ptr, p2] = f.words::<3>()?;
                        match (self.ids.get(Name, p0), self.ids.get(Expr, p2)) {
                            (Some(n), Some(e)) => {
                                let idx = self.m.small(idx_ptr)?;
                                let id = if self.arena.is_uninterned_exprs() {
                                    self.arena.push_uninterned_proj(NameId(n), idx, ExprId(e)).0
                                } else {
                                    self.arena.intern_proj(NameId(n), idx, ExprId(e)).0
                                };
                                self.ids.insert_loc(loc, Expr, p, id);
                            }
                            (id0, id2) => {
                                self.stack.push(Frame::finish(loc, Expr, p, 11));
                                if id0.is_none() {
                                    self.stack.push(Frame::visit(Name, p0));
                                }
                                if id2.is_none() {
                                    self.stack.push(Frame::visit(Expr, p2));
                                }
                            }
                        }
                    }
                    (Name, 1) => {
                        let [p0, p1] = f.words::<2>()?;
                        if let Some(parent) = self.ids.get(Name, p0) {
                            let id = match self.m.string_or_ascii(p1)? {
                                OleanStr::Ascii(ascii) => {
                                    self.charge(ascii.as_bytes().len())?;
                                    self.arena.intern_name_ascii(NameId(parent), ascii).0
                                }
                                OleanStr::Utf8(st) => {
                                    self.charge(st.len())?;
                                    self.arena.intern_name_str(NameId(parent), st).0
                                }
                            };
                            self.ids.insert_loc(loc, Name, p, id);
                        } else {
                            self.stack.push(Frame::finish(loc, Name, p, 1));
                            self.stack.push(Frame::visit(Name, p0));
                        }
                    }
                    (Name, 2) => {
                        let [p0, p1] = f.words::<2>()?;
                        if let Some(parent) = self.ids.get(Name, p0) {
                            let id = self
                                .arena
                                .intern_name_num(NameId(parent), self.m.nat(p1)?)
                                .0;
                            self.ids.insert_loc(loc, Name, p, id);
                        } else {
                            self.stack.push(Frame::finish(loc, Name, p, 2));
                            self.stack.push(Frame::visit(Name, p0));
                        }
                    }
                    (Level, 0) => {
                        let [] = f.words::<0>()?;
                        self.ids.insert_loc(loc, Level, p, 0);
                    }
                    (Level, 1) => {
                        let [p0] = f.words::<1>()?;
                        if let Some(u) = self.ids.get(Level, p0) {
                            let id = self.arena.intern_level(LevelNode::Succ(LevelId(u))).0;
                            self.ids.insert_loc(loc, Level, p, id);
                        } else {
                            self.stack.push(Frame::finish(loc, Level, p, 1));
                            self.stack.push(Frame::visit(Level, p0));
                        }
                    }
                    (Level, 2 | 3) => {
                        let [p0, p1] = f.words::<2>()?;
                        match (self.ids.get(Level, p0), self.ids.get(Level, p1)) {
                            (Some(u), Some(v)) => {
                                let node = if t == 2 {
                                    LevelNode::Max(LevelId(u), LevelId(v))
                                } else {
                                    LevelNode::IMax(LevelId(u), LevelId(v))
                                };
                                let id = self.arena.intern_level(node).0;
                                self.ids.insert_loc(loc, Level, p, id);
                            }
                            (id0, id1) => {
                                self.stack.push(Frame::finish(loc, Level, p, t));
                                if id0.is_none() {
                                    self.stack.push(Frame::visit(Level, p0));
                                }
                                if id1.is_none() {
                                    self.stack.push(Frame::visit(Level, p1));
                                }
                            }
                        }
                    }
                    (Level, 4) => {
                        let [p0] = f.words::<1>()?;
                        if let Some(n) = self.ids.get(Name, p0) {
                            let id = self.arena.intern_level(LevelNode::Param(NameId(n))).0;
                            self.ids.insert_loc(loc, Level, p, id);
                        } else {
                            self.stack.push(Frame::finish(loc, Level, p, 4));
                            self.stack.push(Frame::visit(Name, p0));
                        }
                    }
                    _ => {
                        return Err(invalid(
                            "unsupported name, universe or expression constructor",
                        ))
                    }
                }
                continue;
            }

            // Finish frame: all typed children are now memoized in `self.ids`.
            let loc = SlotLoc {
                seg: frame.seg_idx,
                idx: frame.word_idx,
            };
            let t = frame.finish_tag;
            let (_, f, s) = if loc.seg != SPARSE_SEG {
                let part_idx = self.ids.segments[loc.seg as usize].part_idx as usize;
                self.m.regions.parts[part_idx].ctor_validated(loc.idx as usize)?
            } else {
                self.m.ctor(p)?
            };
            let uninterned = self.arena.is_uninterned_exprs();
            let id = match (r, t) {
                (Expr, 5) => {
                    let [p0, p1] = f.words::<2>()?;
                    let a = ExprId(self.id(Expr, p0)?);
                    let b = ExprId(self.id(Expr, p1)?);
                    if uninterned {
                        self.arena.push_uninterned_app(a, b).0
                    } else {
                        self.arena.intern_app(a, b).0
                    }
                }
                (Expr, 4) => {
                    let [name_ptr, lvls_ptr] = f.words::<2>()?;
                    let n = NameId(self.id(Name, name_ptr)?);
                    if lvls_ptr == 1 {
                        if uninterned {
                            self.arena.push_uninterned_const(n, &[]).0
                        } else {
                            self.arena.intern_const(n, &[]).0
                        }
                    } else {
                        self.const_levels.clear();
                        let mut q = lvls_ptr;
                        while q != 1 {
                            self.charge(8)?;
                            let (lf, _) = self.m.record(q, 1, 2)?;
                            let [head, tail] = lf.words::<2>()?;
                            self.const_levels.push(LevelId(self.id(Level, head)?));
                            q = tail;
                        }
                        if uninterned {
                            self.arena.push_uninterned_const(n, &self.const_levels).0
                        } else {
                            self.arena.intern_const(n, &self.const_levels).0
                        }
                    }
                }
                (Expr, 6 | 7) => {
                    let [p0, p1, p2] = f.words::<3>()?;
                    let n = self.id(Name, p0)?;
                    let ty = self.id(Expr, p1)?;
                    let body = self.id(Expr, p2)?;
                    self.intern_binder(t, n, ty, body, s)?
                }
                (Expr, 3) => {
                    let [p0] = f.words::<1>()?;
                    let lvl = LevelId(self.id(Level, p0)?);
                    if uninterned {
                        self.arena.push_uninterned_sort(lvl).0
                    } else {
                        self.arena.intern_sort(lvl).0
                    }
                }
                (Expr, 8) => {
                    let [p0, p1, p2, p3] = f.words::<4>()?;
                    let nm = NameId(self.id(Name, p0)?);
                    let ty = ExprId(self.id(Expr, p1)?);
                    let val = ExprId(self.id(Expr, p2)?);
                    let body = ExprId(self.id(Expr, p3)?);
                    let nd = flag(s, 8)?;
                    if uninterned {
                        self.arena.push_uninterned_let(nm, ty, val, body, nd).0
                    } else {
                        self.arena.intern_let(nm, ty, val, body, nd).0
                    }
                }
                (Expr, 10) => {
                    let [_, p1] = f.words::<2>()?;
                    let inner = ExprId(self.id(Expr, p1)?);
                    if uninterned {
                        self.arena.push_uninterned_mdata(inner).0
                    } else {
                        self.arena.intern_mdata(inner).0
                    }
                }
                (Expr, 11) => {
                    let [p0, idx_ptr, p2] = f.words::<3>()?;
                    let nm = NameId(self.id(Name, p0)?);
                    let idx = self.m.small(idx_ptr)?;
                    let inner = ExprId(self.id(Expr, p2)?);
                    if uninterned {
                        self.arena.push_uninterned_proj(nm, idx, inner).0
                    } else {
                        self.arena.intern_proj(nm, idx, inner).0
                    }
                }
                (Name, 1) => {
                    let [p0, p1] = f.words::<2>()?;
                    let parent = NameId(self.id(Name, p0)?);
                    match self.m.string_or_ascii(p1)? {
                        OleanStr::Ascii(ascii) => {
                            self.charge(ascii.as_bytes().len())?;
                            self.arena.intern_name_ascii(parent, ascii).0
                        }
                        OleanStr::Utf8(st) => {
                            self.charge(st.len())?;
                            self.arena.intern_name_str(parent, st).0
                        }
                    }
                }
                (Name, 2) => {
                    let [p0, p1] = f.words::<2>()?;
                    self.arena
                        .intern_name_num(NameId(self.id(Name, p0)?), self.m.nat(p1)?)
                        .0
                }
                (Level, 1) => {
                    let [p0] = f.words::<1>()?;
                    self.arena
                        .intern_level(LevelNode::Succ(LevelId(self.id(Level, p0)?)))
                        .0
                }
                (Level, 2) => {
                    let [p0, p1] = f.words::<2>()?;
                    self.arena
                        .intern_level(LevelNode::Max(
                            LevelId(self.id(Level, p0)?),
                            LevelId(self.id(Level, p1)?),
                        ))
                        .0
                }
                (Level, 3) => {
                    let [p0, p1] = f.words::<2>()?;
                    self.arena
                        .intern_level(LevelNode::IMax(
                            LevelId(self.id(Level, p0)?),
                            LevelId(self.id(Level, p1)?),
                        ))
                        .0
                }
                (Level, 4) => {
                    let [p0] = f.words::<1>()?;
                    self.arena
                        .intern_level(LevelNode::Param(NameId(self.id(Name, p0)?)))
                        .0
                }
                _ => return Err(invalid("unexpected constructor")),
            };
            self.ids.insert_loc(loc, r, p, id);
        }
        self.id(role, ptr)
    }
    #[inline(always)]
    fn name(&mut self, p: u64) -> Result<NameId> {
        if let Some(id) = self.ids.get(Name, p) {
            return Ok(NameId(id));
        }
        self.ensure_uncached(Name, p).map(NameId)
    }
    #[inline(always)]
    fn expr(&mut self, p: u64) -> Result<ExprId> {
        if let Some(id) = self.ids.get(Expr, p) {
            return Ok(ExprId(id));
        }
        self.ensure_uncached(Expr, p).map(ExprId)
    }
    fn names(&mut self, mut p: u64) -> Result<Box<[NameId]>> {
        if p == 1 {
            return Ok(Box::default());
        }
        self.charge(8)?;
        let (f, _) = self.m.record(p, 1, 2)?;
        let [head, next] = f.words::<2>()?;
        let first = self.name(head)?;
        if next == 1 {
            return Ok(Box::new([first]));
        }
        let mut out = Vec::with_capacity(4);
        out.push(first);
        p = next;
        while p != 1 {
            self.charge(8)?;
            let (f, _) = self.m.record(p, 1, 2)?;
            let [head, tail] = f.words::<2>()?;
            out.push(self.name(head)?);
            p = tail;
        }
        Ok(out.into_boxed_slice())
    }
    fn decl(&mut self, p: u64) -> Result<(Decl, Option<u8>)> {
        let (t, outer, _) = self.m.ctor(p)?;
        let arity = *[1, 4, 3, 3, 1, 6, 5, 7]
            .get(t as usize)
            .ok_or_else(|| invalid("invalid ConstantInfo tag"))?;
        if outer.iter().len() != 1 {
            return Err(invalid("invalid ConstantInfo wrapper"));
        }
        let (f, s) = self.m.record(outer.at(0)?, 0, arity)?;
        let (common, _) = self.m.record(f.at(0)?, 0, 3)?;
        let name = self.name(common.at(0)?)?;
        let level_params = self.names(common.at(1)?)?;
        let ty = self.expr(common.at(2)?)?;
        let nat = |i| self.m.small(f.at(i)?);
        let mut ind_v320 = None;
        let decl = match t {
            0 => Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe: flag(s, 0)?,
            },
            1 => {
                let safety = match byte(s, 0)? {
                    0 => DefinitionSafety::Unsafe,
                    1 => DefinitionSafety::Safe,
                    2 => DefinitionSafety::Partial,
                    _ => return Err(invalid("invalid definition safety")),
                };
                let hints = match f.at(2)? {
                    1 => ReducibilityHints::Opaque,
                    3 => ReducibilityHints::Abbrev,
                    p => {
                        let (_, s) = self.m.record(p, 2, 0)?;
                        ReducibilityHints::Regular(u32::from_le_bytes(fixed(s, 0)?))
                    }
                };
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val: self.expr(f.at(1)?)?,
                    hints,
                    safety,
                    all: self.names(f.at(3)?)?,
                }
            }
            2 => Decl::Theorem {
                name,
                level_params,
                ty,
                val: self.expr(f.at(1)?)?,
                all: self.names(f.at(2)?)?,
            },
            3 => Decl::Opaque {
                name,
                level_params,
                ty,
                val: self.expr(f.at(1)?)?,
                all: self.names(f.at(2)?)?,
                is_unsafe: flag(s, 0)?,
            },
            4 => Decl::Quot {
                name,
                level_params,
                ty,
                kind: match byte(s, 0)? {
                    0 => QuotKind::Type,
                    1 => QuotKind::Ctor,
                    2 => QuotKind::Lift,
                    3 => QuotKind::Ind,
                    _ => return Err(invalid("invalid quotient kind")),
                },
            },
            5 => {
                let (num_params, num_indices, num_nested) = (nat(1)?, nat(2)?, nat(5)?);
                let is_rec = flag(s, 0)?;
                let is_unsafe = flag(s, 1)?;
                let is_reflexive = if self.m.header.format_version >= 5 {
                    let mut v320 = ind_flags::HAS_EXPLICIT_V320;
                    if flag(s, 2)? {
                        v320 |= ind_flags::IS_IMPREDICATIVE;
                    }
                    if flag(s, 3)? {
                        v320 |= ind_flags::IS_K;
                    }
                    if flag(s, 4)? {
                        v320 |= ind_flags::HAS_PROJECTIONS;
                    }
                    if flag(s, 5)? {
                        v320 |= ind_flags::HAS_ETA;
                    }
                    if flag(s, 6)? {
                        v320 |= ind_flags::HAS_LARGE_ELIM;
                    }
                    ind_v320 = Some(v320);
                    false
                } else {
                    flag(s, 2)?
                };
                Decl::Inductive(InductiveInfo {
                    name,
                    level_params,
                    ty,
                    num_params,
                    num_indices,
                    all: self.names(f.at(3)?)?,
                    ctors: self.names(f.at(4)?)?,
                    num_nested,
                    is_rec,
                    is_unsafe,
                    is_reflexive,
                })
            }
            6 => {
                let (cidx, num_params, num_fields) = (nat(2)?, nat(3)?, nat(4)?);
                Decl::Constructor(ConstructorInfo {
                    name,
                    level_params,
                    ty,
                    indep_ind: self.name(f.at(1)?)?,
                    cidx,
                    num_params,
                    num_fields,
                    is_unsafe: flag(s, 0)?,
                })
            }
            7 => {
                let (num_params, num_indices, num_motives, num_minors) =
                    (nat(2)?, nat(3)?, nat(4)?, nat(5)?);
                let mut rules = Vec::new();
                let mut rp = f.at(6)?;
                while rp != 1 {
                    self.charge(8)?;
                    let (rf, _) = self.m.record(rp, 1, 2)?;
                    let [rule, tail] = rf.words::<2>()?;
                    let (r, _) = self.m.record(rule, 0, 3)?;
                    let [ctor_p, nfields_p, rhs_p] = r.words::<3>()?;
                    rules.push(RecursorRule {
                        ctor: self.name(ctor_p)?,
                        nfields: self.m.small(nfields_p)?,
                        rhs: self.expr(rhs_p)?,
                    });
                    rp = tail;
                }
                Decl::Recursor(RecursorInfo {
                    name,
                    level_params,
                    ty,
                    all: self.names(f.at(1)?)?,
                    num_params,
                    num_indices,
                    num_motives,
                    num_minors,
                    rules: rules.into(),
                    k: flag(s, 0)?,
                    is_unsafe: flag(s, 1)?,
                })
            }
            _ => return Err(invalid("invalid ConstantInfo tag")),
        };
        Ok((decl, ind_v320))
    }
}
#[derive(Default)]
struct Block {
    types: Vec<InductiveInfo>,
    ctors: Vec<ConstructorInfo>,
    recs: Vec<RecursorInfo>,
}
#[derive(Debug)]
pub struct OleanSummary {
    pub constants: usize,
    pub expr_nodes: usize,
    pub imports: usize,
}
fn arena_for_module(
    pub_bytes: usize,
    priv_bytes: usize,
    decls: usize,
    imports: usize,
    extra_names: usize,
    total_ctors: usize,
) -> GlobalArena {
    const MAX_EXPRS_CAP: usize = 1 << 21;
    const MAX_NAMES_CAP: usize = 1 << 20;
    const MAX_LEVELS_CAP: usize = 2048;

    let names_hint = decls
        .saturating_mul(3)
        .saturating_add(imports.saturating_mul(2))
        .saturating_add(extra_names);
    if decls == 0 {
        let names_cap = names_hint.min(total_ctors).min(4096);
        return GlobalArena::with_capacity_uninterned_exprs(names_cap, 0, 0, 0);
    }
    let exprs_from_bytes = if priv_bytes == 0 {
        pub_bytes / 96
    } else {
        (priv_bytes / 44).saturating_add(pub_bytes / 128)
    };
    let exprs_cap = exprs_from_bytes
        .max(decls.saturating_mul(4))
        .min(total_ctors)
        .min(MAX_EXPRS_CAP);
    let names_cap = names_hint
        .max((priv_bytes / 1024).saturating_add(pub_bytes / 1024))
        .min(total_ctors)
        .min(MAX_NAMES_CAP);
    let levels_cap = (decls / 2).clamp(16, MAX_LEVELS_CAP).min(total_ctors);
    GlobalArena::with_capacity_uninterned_exprs(names_cap, levels_cap, exprs_cap, decls)
}

pub fn load_olean_into_arena(bytes: &[u8], arena: &mut GlobalArena) -> Result<OleanSummary> {
    let mut scratch = DecodeScratch::default();
    load_olean_into_arena_with_scratch(bytes, arena, &mut scratch)
}

pub(super) fn load_olean_into_arena_with_scratch(
    bytes: &[u8],
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
) -> Result<OleanSummary> {
    let mut regions = Regions::default();
    let root = regions.push_with_scratch(bytes, scratch)?;
    regions.release_validation_state_into(scratch);
    let m = module_view(Arc::new(regions), root, bytes.len())?;
    if arena.num_names() == 1
        && arena.num_levels() == 1
        && arena.num_exprs() == 0
        && arena.num_decls() == 0
    {
        let total_ctors = m.regions.parts.iter().map(|s| s.ctors).sum();
        let mut staged = arena_for_module(
            bytes.len(),
            0,
            m.constants.len(),
            m.imports.len(),
            m.extra_const_names.len(),
            total_ctors,
        );
        staged.copy_arena_id_from(arena);
        staged.format_version = arena.format_version.clone();
        let summary = lower_module_with_scratch(&m, &mut staged, scratch)?;
        *arena = staged;
        return Ok(summary);
    }
    let ckpt = arena.checkpoint();
    let saved_format_version = arena.format_version.clone();
    match lower_module_with_scratch(&m, arena, scratch) {
        Ok(summary) => Ok(summary),
        Err(err) => {
            arena.rollback(ckpt);
            arena.format_version = saved_format_version;
            Err(err)
        }
    }
}
fn lower_module_with_scratch(
    m: &OleanModule<'_>,
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
) -> Result<OleanSummary> {
    let mod_v320 = m.header.format_version >= 5;
    if arena.num_decls() > 0 || arena.format_version.is_some() {
        let arena_v320 = arena.format_version.as_deref() == Some("3.2.0");
        if arena_v320 != mod_v320 {
            return Err(KernelError::new(
                "olean_format_version_mismatch",
                "cannot mix .olean v5 (v3.2.0) and pre-v5 modules in one arena",
            ));
        }
    }
    let before = arena.num_exprs();
    let ids = TypedIds::new_with_scratch(m, scratch);
    let mut l = Lower::new_with_scratch(m, arena, ids, m.budget, scratch);
    let res = (|| {
        read_header(&mut l, m)?;
        let (decls, v320_flags) = decode_table(&mut l, m)?;
        append_table(l.arena, decls, v320_flags)?;
        if mod_v320 && l.arena.format_version.is_none() {
            l.arena.format_version = Some("3.2.0".into());
        }
        Ok(OleanSummary {
            constants: m.constants.len(),
            expr_nodes: l.arena.num_exprs() - before,
            imports: m.imports.len(),
        })
    })();
    l.recycle_into(scratch);
    res
}
fn read_header(l: &mut Lower<'_, '_>, m: &OleanModule<'_>) -> Result<Vec<NameId>> {
    let mut imports = Vec::with_capacity(m.imports.len());
    for import in m.imports.iter() {
        let (f, s) = m.record(import, 0, 1)?;
        imports.push(l.name(f.at(0)?)?);
        for i in 0..m.import_flags {
            flag(s, i)?;
        }
    }
    for n in m.extra_const_names.iter() {
        l.name(n)?;
    }
    Ok(imports)
}
type DecodedTable = (Vec<Decl>, Vec<(NameId, u8)>);

fn decode_table(l: &mut Lower<'_, '_>, m: &OleanModule<'_>) -> Result<DecodedTable> {
    let n = m.constants.len();
    let mut decls = Vec::with_capacity(n);
    let mut v320_flags = Vec::new();
    let mut seen = HashSet::with_capacity_and_hasher(n, Default::default());

    for (n, c) in m.const_names.iter().zip(m.constants.iter()) {
        let (d, v320) = l.decl(c)?;
        if l.name(n)? != d.name() || !seen.insert(d.name()) {
            return Err(invalid("duplicate or mismatched module constant name"));
        }
        if let Some(flags) = v320 {
            v320_flags.push((d.name(), flags));
        }
        decls.push(d);
    }
    Ok((decls, v320_flags))
}
fn append_table(
    arena: &mut GlobalArena,
    decls: Vec<Decl>,
    v320_flags: Vec<(NameId, u8)>,
) -> Result<()> {
    let mut owners = HashMap::default();
    for d in &decls {
        if let Decl::Inductive(i) = d {
            let first = *i
                .all
                .first()
                .ok_or_else(|| invalid("empty mutual inductive group"))?;
            if !i.all.contains(&i.name) {
                return Err(invalid("missing mutual inductive member"));
            }
            owners.insert(i.name, first);
        }
    }
    // Lean persists a name-indexed map. A constructor can precede its parent.
    let mut order = Vec::with_capacity(decls.len());
    let mut blocks = HashMap::<NameId, Block>::default();
    for d in decls {
        let member = match &d {
            Decl::Inductive(i) => i.name,
            Decl::Constructor(c) => c.indep_ind,
            Decl::Recursor(r) => *r
                .all
                .first()
                .ok_or_else(|| invalid("empty recursor group"))?,
            Decl::Axiom { .. }
            | Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. } => {
                order.push(Ok(d));
                continue;
            }
        };
        let key = *owners
            .get(&member)
            .ok_or_else(|| invalid("missing inductive owner"))?;
        let block = blocks.entry(key).or_insert_with(|| {
            order.push(Err(key));
            Block::default()
        });
        match d {
            Decl::Inductive(i) => block.types.push(i),
            Decl::Constructor(c) => block.ctors.push(c),
            Decl::Recursor(r) => block.recs.push(r),
            Decl::Axiom { .. }
            | Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. } => {}
        }
    }
    for item in order {
        match item {
            Ok(d) => {
                arena.push_decl(d);
            }
            Err(key) => {
                if let Some(mut b) = blocks.remove(&key) {
                    if b.types.len() <= 1 {
                        b.ctors.sort_by_key(|c| c.cidx);
                    } else {
                        let members = b.types.first().map(|i| i.all.as_ref()).unwrap_or_default();
                        let rank: HashMap<_, _> =
                            members.iter().enumerate().map(|(n, k)| (*k, n)).collect();
                        b.types.sort_by_key(|i| rank.get(&i.name).copied());
                        b.ctors
                            .sort_by_key(|c| (rank.get(&c.indep_ind).copied(), c.cidx));
                    }
                    arena.push_inductive_block(b.types, b.ctors, b.recs);
                }
            }
        }
    }
    for (name, flags) in v320_flags {
        arena.set_ind_v320_flags(name, flags);
    }
    Ok(())
}

#[cfg(feature = "native-io")]
/// Borrow both ModuleData roots, sharing the typed pointer cache and local arena.
pub(super) fn lower_private_parts_with_scratch(
    public: &[u8],
    server: Option<&[u8]>,
    private: &[u8],
    scratch: &mut DecodeScratch,
) -> Result<(GlobalArena, usize, usize)> {
    let mut regions = Regions::default();
    let public_root = regions.push_with_scratch(public, scratch)?;
    let server_root = if let Some(bytes) = server {
        Some((regions.push_with_scratch(bytes, scratch)?, bytes.len()))
    } else {
        None
    };
    let root = regions.push_with_scratch(private, scratch)?;
    let prefix = match regions.parts[0].header.format_version {
        1 => 64,
        2 => 96,
        _ => 104,
    };
    let len = regions.parts.iter().skip(1).fold(public.len(), |n, s| {
        n.saturating_add(s.bytes.len() - prefix)
    });
    let total_ctors: usize = regions.parts.iter().map(|s| s.ctors).sum();
    let pub_ctors = regions.parts[0].ctors;
    regions.release_validation_state_into(scratch);
    let regions = Arc::new(regions);
    let public_mod = module_view(regions.clone(), public_root, public.len())?;
    let private_mod = module_view(regions.clone(), root, len)?;
    if let Some((srv_root, srv_bytes_len)) = server_root {
        let srv_len = public
            .len()
            .saturating_add(srv_bytes_len.saturating_sub(prefix));
        let server_mod = module_view(regions, srv_root, srv_len)?;
        validate_server_layer(&public_mod, &server_mod, &private_mod)?;
    }
    let constants = public_mod.constants.len() + private_mod.constants.len();
    let mut arena = arena_for_module(
        public.len(),
        private.len().saturating_sub(prefix),
        public_mod.constants.len().max(private_mod.constants.len()),
        public_mod.imports.len().max(private_mod.imports.len()),
        public_mod
            .extra_const_names
            .len()
            .max(private_mod.extra_const_names.len()),
        total_ctors,
    );
    if public_mod.header.format_version >= 5 {
        arena.format_version = Some("3.2.0".into());
    }
    if let Some(upgrades) =
        lower_shared_with_scratch(&public_mod, &private_mod, &mut arena, scratch)?
    {
        return Ok((arena, constants, upgrades));
    }
    // Distinct wire objects may encode equivalent declarations, or a mutual inductive
    // block may be split/one-sided across public and private regions.
    // Preserve the multi-region (`public + server + private`) semantic comparator.
    drop(arena);
    let mut arena = arena_for_module(
        public.len(),
        0,
        public_mod.constants.len(),
        public_mod.imports.len(),
        public_mod.extra_const_names.len(),
        pub_ctors,
    );
    lower_module_with_scratch(&public_mod, &mut arena, scratch)?;
    let mut other = arena_for_module(
        public.len(),
        private.len().saturating_sub(prefix),
        private_mod.constants.len(),
        private_mod.imports.len(),
        private_mod.extra_const_names.len(),
        total_ctors,
    );
    lower_module_with_scratch(&private_mod, &mut other, scratch)?;
    let upgrades = remap::reconcile(&mut arena, other)?;
    Ok((arena, constants, upgrades))
}

/// Explicitly verify `.olean.server`'s `ModuleData` root against `.olean` and `.olean.private`:
/// every server import and constant must be accounted for in `.olean.private` (either wire-identical,
/// a public stub upgraded in `.olean.private`, or a compatible stub/identical declaration), preventing
/// silent omission or smuggling via the intermediate `.olean.server` layer.
#[cfg(feature = "native-io")]
fn validate_server_layer(
    public: &OleanModule<'_>,
    server: &OleanModule<'_>,
    private: &OleanModule<'_>,
) -> Result<()> {
    if server.imports.len() == 0
        && server.extra_const_names.len() == 0
        && server.const_names.len() == 0
    {
        return Ok(());
    }
    // Zero-allocation fast path: in Lean's compact-region multi-part saves, `.olean.server`
    // commonly shares identical import/extra/constant pointer arrays with `.olean.private` (or
    // shares a strict wire-identical prefix with `.olean` / `.olean.private`).
    if server.import_flags == private.import_flags
        && server.imports.0 == private.imports.0
        && server.extra_const_names.0 == private.extra_const_names.0
        && server.const_names.0 == private.const_names.0
        && server.constants.0 == private.constants.0
    {
        return Ok(());
    }
    let est_names = private
        .const_names
        .len()
        .saturating_mul(2)
        .saturating_add(private.imports.len().saturating_mul(2))
        .saturating_add(server.extra_const_names.len())
        .min(1 << 18);
    let mut scratch = GlobalArena::with_capacity(est_names, 0, 0, 0);
    let mut l = Lower::new(
        private,
        &mut scratch,
        TypedIds::sparse(est_names),
        private.budget,
    );
    if server.imports.len() > 0 || server.extra_const_names.len() > 0 {
        let mut priv_imports =
            HashSet::with_capacity_and_hasher(private.imports.len(), Default::default());
        if server.imports.len() > 0 {
            for import in private.imports.iter() {
                let (f, s) = private.record(import, 0, 1)?;
                priv_imports.insert(l.name(f.at(0)?)?);
                for i in 0..private.import_flags {
                    flag(s, i)?;
                }
            }
        }
        l.remaining = server.budget;
        for imp in read_header(&mut l, server)? {
            if !priv_imports.contains(&imp) {
                return Err(KernelError::new(
                    "olean_server_conflict",
                    format!(
                        "server import {} missing from .olean.private",
                        l.arena.format_name(imp)
                    ),
                ));
            }
        }
    }
    if server.const_names.len() == 0 {
        return Ok(());
    }

    let mut priv_consts: HashMap<NameId, u64> = HashMap::default();
    priv_consts.reserve(private.const_names.len());
    l.remaining = private.budget;
    for (n, p) in private.const_names.iter().zip(private.constants.iter()) {
        let name = l.name(n)?;
        if priv_consts.insert(name, p).is_some() {
            return Err(invalid("duplicate private module constant name"));
        }
    }

    let mut pub_consts: Option<HashMap<NameId, u64>> = None;
    let mut srv_seen: HashSet<NameId> = HashSet::default();
    srv_seen.reserve(server.const_names.len());
    l.remaining = private.budget.saturating_add(server.budget);
    for (n, srv_ptr) in server.const_names.iter().zip(server.constants.iter()) {
        let name = l.name(n)?;
        if !srv_seen.insert(name) {
            return Err(invalid("duplicate server module constant name"));
        }
        let Some(&priv_ptr) = priv_consts.get(&name) else {
            return Err(KernelError::new(
                "olean_server_conflict",
                format!(
                    "server constant {} missing from .olean.private",
                    l.arena.format_name(name)
                ),
            ));
        };
        if srv_ptr == priv_ptr {
            continue;
        }
        let pub_map = match &mut pub_consts {
            Some(map) => map,
            None => {
                let mut map: HashMap<NameId, u64> =
                    HashMap::with_capacity_and_hasher(public.const_names.len(), Default::default());
                let saved = l.remaining;
                l.remaining = public.budget;
                for (pn, pp) in public.const_names.iter().zip(public.constants.iter()) {
                    let pname = l.name(pn)?;
                    map.insert(pname, pp);
                }
                l.remaining = saved;
                pub_consts.insert(map)
            }
        };
        if pub_map.get(&name) == Some(&srv_ptr) {
            continue;
        }
        // Slow path: server holds a distinct constant object from both public and private.
        // Accept only if server is an Axiom stub matching private's upgraded signature, or
        // semantically identical to private's declaration.
        let (srv_decl, srv_v320) = l.decl(srv_ptr)?;
        if srv_decl.name() != name {
            return Err(invalid("mismatched server module constant name"));
        }
        let (priv_decl, priv_v320) = l.decl(priv_ptr)?;
        if priv_decl.name() != name {
            return Err(invalid("mismatched private module constant name"));
        }
        if let Decl::Axiom {
            ty,
            level_params,
            is_unsafe,
            ..
        } = &srv_decl
        {
            if let Some((new_ty, new_params, new_unsafe)) = remap::stub_signature(&priv_decl) {
                if level_params.as_ref() == new_params
                    && *is_unsafe == new_unsafe
                    && (*ty == new_ty
                        || super::equiv::expr_alpha_equiv(l.arena, *ty, l.arena, new_ty))
                {
                    continue;
                }
            }
        }
        super::equiv::compare_decl_in_arena(l.arena, &srv_decl, &priv_decl).map_err(
            |(field, _)| {
                KernelError::new(
                    "olean_server_conflict",
                    format!(
                        "{} / {field}: mismatch between .olean.server and .olean.private",
                        l.arena.format_name(srv_decl.name())
                    ),
                )
            },
        )?;
        if srv_v320 != priv_v320 {
            return Err(KernelError::new(
                "olean_server_conflict",
                format!(
                    "{} / ind_v320_flags: mismatch between .olean.server and .olean.private",
                    l.arena.format_name(srv_decl.name())
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "native-io")]
#[cfg(test)]
fn lower_shared(
    public: &OleanModule<'_>,
    full: &OleanModule<'_>,
    arena: &mut GlobalArena,
) -> Result<Option<usize>> {
    let mut scratch = DecodeScratch::default();
    lower_shared_with_scratch(public, full, arena, &mut scratch)
}

#[cfg(feature = "native-io")]
fn lower_shared_with_scratch(
    public: &OleanModule<'_>,
    full: &OleanModule<'_>,
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
) -> Result<Option<usize>> {
    let ids = TypedIds::new_with_scratch(full, scratch);
    let mut l = Lower::new_with_scratch(full, arena, ids, public.budget, scratch);
    let res = (|| -> Result<Option<usize>> {
        let _ = read_header(&mut l, public)?;
        let (decls, pub_v320) = decode_table(&mut l, public)?;
        let mut pointers: HashMap<_, _> = decls
            .iter()
            .zip(public.constants.iter())
            .map(|(d, p)| (d.name(), p))
            .collect();
        append_table(l.arena, decls, pub_v320)?;
        l.remaining = full.budget;
        // Validate private imports (including Lean 4.22+ `private import` additions) and
        // extra constant names without falling back to full double-decode when import lists differ.
        let _ = read_header(&mut l, full)?;
        let mut seen = HashSet::with_capacity_and_hasher(full.constants.len(), Default::default());
        let mut additional =
            Vec::with_capacity(full.constants.len().saturating_sub(public.constants.len()));
        let mut additional_v320 = Vec::new();
        let mut upgraded = 0;
        for (n, p) in full.const_names.iter().zip(full.constants.iter()) {
            let name = l.name(n)?;
            if !seen.insert(name) {
                return Err(invalid("duplicate private module constant name"));
            }
            let old = pointers.remove(&name);
            if old == Some(p) {
                continue;
            }
            let (d, v320) = l.decl(p)?;
            if name != d.name() {
                return Err(invalid("mismatched private module constant name"));
            }
            if old.is_some() {
                let id = l.arena.get_decl_id(name).expect("public declaration");
                let Decl::Axiom {
                    ty,
                    level_params,
                    is_unsafe,
                    ..
                } = l.arena.get_decl(id)
                else {
                    return Ok(None);
                };
                let Some((new_ty, new_params, new_unsafe)) = remap::stub_signature(&d) else {
                    return Ok(None);
                };
                let field = if level_params.as_ref() != new_params {
                    Some("level_params")
                } else if ty != &new_ty
                    && !super::equiv::expr_alpha_equiv(l.arena, *ty, l.arena, new_ty)
                {
                    Some("type")
                } else if *is_unsafe != new_unsafe {
                    Some("is_unsafe")
                } else {
                    None
                };
                if let Some(field) = field {
                    return Err(KernelError::new(
                        "olean_private_conflict",
                        format!(
                            "{} / {field}: incompatible private signature",
                            l.arena.format_name(name)
                        ),
                    ));
                }
                l.arena.push_decl(d);
                l.arena.decls.swap_remove(id.0 as usize);
                upgraded += 1;
            } else {
                // New members linked to an existing group need the full partition check.
                let shared = |n: NameId| l.arena.get_decl_id(n).is_some();
                let overlaps = match &d {
                    Decl::Inductive(i) => i.all.iter().chain(&i.ctors).copied().any(shared),
                    Decl::Constructor(c) => shared(c.indep_ind),
                    Decl::Recursor(r) => r.all.iter().copied().any(shared),
                    Decl::Axiom { .. }
                    | Decl::Definition { .. }
                    | Decl::Theorem { .. }
                    | Decl::Opaque { .. }
                    | Decl::Quot { .. } => false,
                };
                if overlaps {
                    return Ok(None);
                }
                if let Some(flags) = v320 {
                    additional_v320.push((d.name(), flags));
                }
                additional.push(d);
            }
        }
        if pointers.keys().any(|n| {
            matches!(
                l.arena.get_decl_by_name(*n),
                Some((
                    _,
                    Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
                ))
            )
        }) {
            return Ok(None);
        }
        append_table(l.arena, additional, additional_v320)?;
        Ok(Some(upgraded))
    })();
    l.recycle_into(scratch);
    res
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn string_and_mpz_are_borrowed() {
        let h = OleanHeader {
            format_version: 2,
            flags: 1,
            lean_version: Some("4.36.0"),
            git_hash: "",
            base_addr: 4096,
        };
        let mut b = vec![0, 0, 0, 0, 1, 0, 0, 249];
        for n in [3u64, 3, 1] {
            b.extend(n.to_le_bytes())
        }
        b.extend([0xc3, 0xa9, 0]);
        assert!(matches!(
            decode(&b, 4096, h).unwrap().0,
            Object::String("é")
        ));
        b[32] = 255;
        assert!(decode(&b, 4096, h).is_err());
        let mut z = vec![0, 0, 0, 0, 32, 0, 0, 250];
        z.extend(1i32.to_le_bytes());
        z.extend((-1i32).to_le_bytes());
        z.extend(4120u64.to_le_bytes());
        z.extend(u64::MAX.to_le_bytes());
        assert!(
            matches!(decode(&z,4096,h).unwrap().0,Object::Mpz{negative:true,limbs} if limbs==&z[24..])
        );
        z[16] = 0;
        assert!(decode(&z, 4096, h).is_err());
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn lower_shared_handles_private_import_without_double_decode() {
        // Minimal v2 `.olean` + `.olean.private` builder where the private region carries
        // an extra `private import` and shares the public constant's wire pointer directly.
        struct SharedWriter {
            base: u64,
            bytes: Vec<u8>,
        }
        impl SharedWriter {
            fn new(base: u64) -> Self {
                let mut bytes = vec![0u8; 96];
                bytes[..5].copy_from_slice(b"olean");
                bytes[5] = 2;
                bytes[6] = 1;
                bytes[7..11].copy_from_slice(b"4.28");
                bytes[80..88].copy_from_slice(&base.to_le_bytes());
                Self { base, bytes }
            }
            fn alloc(&mut self, obj: &[u8]) -> u64 {
                let addr = self.base + self.bytes.len() as u64;
                self.bytes.extend_from_slice(obj);
                while !self.bytes.len().is_multiple_of(8) {
                    self.bytes.push(0);
                }
                addr
            }
            fn string(&mut self, s: &str) -> u64 {
                let mut b = Vec::new();
                b.extend([0, 0, 0, 0, 1, 0, 0, 249]);
                let n = (s.len() + 1) as u64;
                b.extend(n.to_le_bytes());
                b.extend(n.to_le_bytes());
                b.extend((s.chars().count() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
                b.push(0);
                self.alloc(&b)
            }
            fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
                let mut b = Vec::new();
                let cs_sz = (8 + 8 * fields.len() + scalars.len()).next_multiple_of(8) as u16;
                b.extend([0, 0, 0, 0]);
                b.extend(cs_sz.to_le_bytes());
                b.push(fields.len() as u8);
                b.push(tag);
                for f in fields {
                    b.extend(f.to_le_bytes());
                }
                b.extend_from_slice(scalars);
                self.alloc(&b)
            }
            fn array(&mut self, items: &[u64]) -> u64 {
                let mut b = Vec::new();
                b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
                let n = items.len() as u64;
                b.extend(n.to_le_bytes());
                b.extend(n.to_le_bytes());
                for x in items {
                    b.extend(x.to_le_bytes());
                }
                self.alloc(&b)
            }
            fn name(&mut self, s: &str) -> u64 {
                let mut cur = 1u64;
                for seg in s.split('.') {
                    let sp = self.string(seg);
                    cur = self.ctor(1, &[cur, sp], &[0; 8]);
                }
                cur
            }
            fn axiom_decl(&mut self, s: &str) -> (u64, u64) {
                let name = self.name(s);
                let prop = self.ctor(3, &[1], &[0; 8]);
                let common = self.ctor(0, &[name, 1, prop], &[]);
                let val = self.ctor(0, &[common], &[0]);
                let info = self.ctor(0, &[val], &[]);
                (name, info)
            }
            fn thm_decl(&mut self, s: &str) -> (u64, u64) {
                let name = self.name(s);
                let prop = self.ctor(3, &[1], &[0; 8]);
                let common = self.ctor(0, &[name, 1, prop], &[]);
                let all = self.ctor(1, &[name, 1], &[]);
                let b0 = self.ctor(0, &[1], &[0; 8]);
                let val = self.ctor(0, &[common, b0, all], &[]);
                let info = self.ctor(2, &[val], &[]);
                (name, info)
            }
            fn finish(mut self, imports: &[(&str, bool)], entries: &[(u64, u64)]) -> Vec<u8> {
                let imp_objs: Vec<_> = imports
                    .iter()
                    .map(|&(s, exported)| {
                        let n = self.name(s);
                        self.ctor(0, &[n], &[0, u8::from(exported), 0])
                    })
                    .collect();
                let imports = self.array(&imp_objs);
                let names: Vec<_> = entries.iter().map(|&(n, _)| n).collect();
                let infos: Vec<_> = entries.iter().map(|&(_, c)| c).collect();
                let names = self.array(&names);
                let infos = self.array(&infos);
                let empty = self.array(&[]);
                let root = self.ctor(0, &[imports, names, infos, empty, empty], &[1]);
                self.bytes[88..96].copy_from_slice(&root.to_le_bytes());
                self.bytes
            }
        }

        // Public region at 0x10000: 0 imports, `pub_keep` (kept by pointer) + `pub_stub` (upgraded).
        let mut pw = SharedWriter::new(0x10000);
        let pub_keep = pw.axiom_decl("pub_keep");
        let pub_stub = pw.axiom_decl("pub_stub");
        let pub_bytes = pw.finish(&[], &[pub_keep, pub_stub]);

        // Private region at 0x40000: adds a `private import` ("PrivOnlyDep"), reuses `pub_keep`'s
        // wire pointer directly, upgrades `pub_stub` to a theorem, and adds `priv_extra`.
        let mut qw = SharedWriter::new(0x40000);
        let stub_upg = qw.thm_decl("pub_stub");
        let priv_extra = qw.axiom_decl("priv_extra");
        let priv_bytes = qw.finish(&[("PrivOnlyDep", false)], &[pub_keep, stub_upg, priv_extra]);

        let mut regions = Regions::default();
        let pub_root = regions.push(&pub_bytes).unwrap();
        let priv_root = regions.push(&priv_bytes).unwrap();
        regions.release_validation_state();
        let regions = Arc::new(regions);
        let public_mod = module_view(Arc::clone(&regions), pub_root, pub_bytes.len()).unwrap();
        let private_mod = module_view(regions, priv_root, priv_bytes.len()).unwrap();

        let mut arena = GlobalArena::new_uninterned();
        let res = lower_shared(&public_mod, &private_mod, &mut arena).unwrap();
        assert_eq!(
            res,
            Some(1),
            "lower_shared must hit directly (not return None) when .olean.private adds private imports"
        );
        assert_eq!(arena.num_decls(), 3);
        let keep_id = arena
            .get_decl_id(arena.lookup_name_path(&["pub_keep"]).unwrap())
            .unwrap();
        let stub_id = arena
            .get_decl_id(arena.lookup_name_path(&["pub_stub"]).unwrap())
            .unwrap();
        let extra_id = arena
            .get_decl_id(arena.lookup_name_path(&["priv_extra"]).unwrap())
            .unwrap();
        assert!(matches!(arena.get_decl(keep_id), Decl::Axiom { .. }));
        assert!(matches!(arena.get_decl(stub_id), Decl::Theorem { .. }));
        assert!(matches!(arena.get_decl(extra_id), Decl::Axiom { .. }));
    }

    #[test]
    fn olean_v5_rejects_tag_250_and_nonzero_footer() {
        let mut mpz = vec![0u8; 32];
        mpz[4..6].copy_from_slice(&32u16.to_le_bytes());
        mpz[7] = 250;
        mpz[8..12].copy_from_slice(&1u32.to_le_bytes());
        mpz[12..16].copy_from_slice(&1i32.to_le_bytes());
        mpz[16..24].copy_from_slice(&(0x20000u64 + 24).to_le_bytes());
        mpz[24..32].copy_from_slice(&7u64.to_le_bytes());

        let h4 = OleanHeader {
            format_version: 4,
            flags: 1,
            lean_version: Some("4.37.0"),
            git_hash: "",
            base_addr: 0x20000,
        };
        assert!(matches!(
            decode(&mpz, 0x20000, h4).unwrap().0,
            Object::Mpz {
                negative: false,
                ..
            }
        ));
        let h5 = OleanHeader {
            format_version: 5,
            flags: 0,
            lean_version: Some("4.38.0"),
            git_hash: "",
            base_addr: 0x20000,
        };
        assert_eq!(decode(&mpz, 0x20000, h5).unwrap_err().code, "olean_format");

        // Non-zero 8-byte trailing footer in v4/v5 compact region must be rejected.
        let mut region = vec![0u8; 104 + 16];
        region[..5].copy_from_slice(b"olean");
        region[5] = 5;
        region[6] = 0;
        region[7..13].copy_from_slice(b"4.38.0");
        region[80..88].copy_from_slice(&0x20000u64.to_le_bytes());
        region[88..96].copy_from_slice(&16u64.to_le_bytes());
        region[96..104].copy_from_slice(&1u64.to_le_bytes());
        // Valid empty 8B ctor at offset 104..112.
        region[104 + 4..104 + 6].copy_from_slice(&8u16.to_le_bytes());
        // Non-zero footer at last 8 bytes (112..120).
        region[112] = 1;
        let err = Regions::default().push(&region).unwrap_err();
        assert_eq!(err.code, "olean_format");
        assert!(err.detail.contains("footer"), "{err}");
    }

    #[test]
    fn olean_v5_ind_flags_bignat_bytearray_multipart_mix_and_rollback() {
        struct SyntheticOlean {
            ver: u8,
            base: u64,
            bytes: Vec<u8>,
        }
        impl SyntheticOlean {
            fn new(ver: u8, base: u64) -> Self {
                assert!(ver == 4 || ver == 5);
                let mut bytes = vec![0u8; 104];
                bytes[..5].copy_from_slice(b"olean");
                bytes[5] = ver;
                bytes[6] = 0;
                let lv = if ver == 5 { b"4.38.0" } else { b"4.37.0" };
                bytes[7..7 + lv.len()].copy_from_slice(lv);
                bytes[80..88].copy_from_slice(&base.to_le_bytes());
                // Header `size` field (bytes 88..96) is filled on `finish`.
                Self { ver, base, bytes }
            }
            fn alloc(&mut self, obj: &[u8]) -> u64 {
                let addr = self.base + self.bytes.len() as u64;
                self.bytes.extend_from_slice(obj);
                while !self.bytes.len().is_multiple_of(8) {
                    self.bytes.push(0);
                }
                addr
            }
            fn string(&mut self, s: &str) -> u64 {
                let mut b = Vec::new();
                b.extend([0, 0, 0, 0, 1, 0, 0, 249]);
                let n = (s.len() + 1) as u64;
                b.extend(n.to_le_bytes());
                b.extend(n.to_le_bytes());
                b.extend((s.chars().count() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
                b.push(0);
                self.alloc(&b)
            }
            fn byte_array(&mut self, data: &[u8]) -> u64 {
                let mut b = Vec::new();
                b.extend([0, 0, 0, 0, 1, 0, 1, 248]);
                let n = data.len() as u64;
                b.extend(n.to_le_bytes());
                b.extend(n.to_le_bytes());
                b.extend_from_slice(data);
                self.alloc(&b)
            }
            fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
                let mut b = Vec::new();
                let cs_sz = (8 + 8 * fields.len() + scalars.len()).next_multiple_of(8) as u16;
                b.extend([0, 0, 0, 0]);
                b.extend(cs_sz.to_le_bytes());
                b.push(fields.len() as u8);
                b.push(tag);
                for f in fields {
                    b.extend(f.to_le_bytes());
                }
                b.extend_from_slice(scalars);
                self.alloc(&b)
            }
            fn array(&mut self, items: &[u64]) -> u64 {
                let mut b = Vec::new();
                b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
                let n = items.len() as u64;
                b.extend(n.to_le_bytes());
                b.extend(n.to_le_bytes());
                for x in items {
                    b.extend(x.to_le_bytes());
                }
                self.alloc(&b)
            }
            fn name(&mut self, s: &str) -> u64 {
                let mut cur = 1u64;
                for seg in s.split('.') {
                    let sp = self.string(seg);
                    cur = self.ctor(1, &[cur, sp], &[0; 8]);
                }
                cur
            }
            fn sort0(&mut self) -> u64 {
                self.ctor(3, &[1], &[0; 8])
            }
            fn lit_expr(&mut self, lit_tag: u8, payload: u64) -> u64 {
                let lit = self.ctor(lit_tag, &[payload], &[]);
                self.ctor(9, &[lit], &[0; 8])
            }
            fn axiom_decl_with_ty(&mut self, s: &str, ty: u64) -> (u64, u64) {
                let name = self.name(s);
                let common = self.ctor(0, &[name, 1, ty], &[]);
                let val = self.ctor(0, &[common], &[0]);
                let info = self.ctor(0, &[val], &[]);
                (name, info)
            }
            fn ind_decl(&mut self, s: &str, scalars: &[u8]) -> (u64, u64) {
                let name = self.name(s);
                let prop = self.sort0();
                let common = self.ctor(0, &[name, 1, prop], &[]);
                let all = self.ctor(1, &[name, 1], &[]);
                // InductiveVal: [common, numParams=0, numIndices=0, all, ctors=nil, numNested=0]
                let val = self.ctor(0, &[common, 1, 1, all, 1, 1], scalars);
                let info = self.ctor(5, &[val], &[]);
                (name, info)
            }
            fn finish(mut self, entries: &[(u64, u64)]) -> Vec<u8> {
                let empty = self.array(&[]);
                let names: Vec<_> = entries.iter().map(|&(n, _)| n).collect();
                let infos: Vec<_> = entries.iter().map(|&(_, c)| c).collect();
                let names = self.array(&names);
                let infos = self.array(&infos);
                // v4/v5 ModuleData has 7 pointer fields + 1 scalar byte (`isModule`).
                let root = self.ctor(0, &[empty, names, infos, empty, empty, empty, empty], &[0]);
                let data_size = (self.bytes.len() - 96) as u64;
                self.bytes[88..96].copy_from_slice(&data_size.to_le_bytes());
                self.bytes[96..104].copy_from_slice(&root.to_le_bytes());
                // Append 8-byte zero footer for v4/v5.
                self.bytes.extend_from_slice(&[0u8; 8]);
                let _ = self.ver;
                self.bytes
            }
        }

        // 1. Canonical v5 BigNat (2^63 and 2^64+7), Literal.byteArrayVal, and InductiveVal v320 flags.
        let mut w5 = SyntheticOlean::new(5, 0x10000);
        // [isRec=0, isUnsafe=0, isImpred=1, isK=0, hasProj=1, hasEta=0, hasLargeElim=1]
        let ind_ok = w5.ind_decl("MyInd", &[0, 0, 1, 0, 1, 0, 1]);
        let ba_u64 = w5.byte_array(&(1u64 << 63).to_le_bytes());
        let e_u64 = w5.lit_expr(0, ba_u64);
        let ax_u64 = w5.axiom_decl_with_ty("AxNat63", e_u64);
        let mut limbs16 = [0u8; 16];
        limbs16[0] = 7;
        limbs16[8] = 1; // 2^64 + 7
        let ba_big = w5.byte_array(&limbs16);
        let e_big = w5.lit_expr(0, ba_big);
        let ax_big = w5.axiom_decl_with_ty("AxNatBig", e_big);
        let raw_bytes = w5.byte_array(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let e_bytes = w5.lit_expr(2, raw_bytes);
        let ax_bytes = w5.axiom_decl_with_ty("AxBytes", e_bytes);
        let v5_bytes = w5.finish(&[ind_ok, ax_u64, ax_big, ax_bytes]);

        let mut arena = GlobalArena::new();
        load_olean_into_arena(&v5_bytes, &mut arena).unwrap();
        assert_eq!(arena.format_version.as_deref(), Some("3.2.0"));
        let ind_name = arena.lookup_name_path(&["MyInd"]).unwrap();
        assert_eq!(
            arena.ind_v320_flags(ind_name),
            ind_flags::HAS_EXPLICIT_V320
                | ind_flags::IS_IMPREDICATIVE
                | ind_flags::HAS_PROJECTIONS
                | ind_flags::HAS_LARGE_ELIM
        );
        let d_u64 = arena.get_decl(
            arena
                .get_decl_id(arena.lookup_name_path(&["AxNat63"]).unwrap())
                .unwrap(),
        );
        let Decl::Axiom { ty: ty_u64, .. } = d_u64 else {
            panic!("expected axiom")
        };
        assert_eq!(arena.get_lit_nat_u64(*ty_u64), Some(1u64 << 63));
        let d_big = arena.get_decl(
            arena
                .get_decl_id(arena.lookup_name_path(&["AxNatBig"]).unwrap())
                .unwrap(),
        );
        let Decl::Axiom { ty: ty_big, .. } = d_big else {
            panic!("expected axiom")
        };
        assert_eq!(
            arena.get_lit_bignat(*ty_big),
            Some(&BigUint::from_bytes_le(&limbs16))
        );
        let d_bytes = arena.get_decl(
            arena
                .get_decl_id(arena.lookup_name_path(&["AxBytes"]).unwrap())
                .unwrap(),
        );
        let Decl::Axiom { ty: ty_bytes, .. } = d_bytes else {
            panic!("expected axiom")
        };
        assert_eq!(arena.get_lit_bytes(*ty_bytes), &[0xDE, 0xAD, 0xBE, 0xEF]);

        // 2. Reject non-canonical v5 BigNat: negative big Int (len % 8 == 1), boxed < 2^63,
        //    trailing-zero limb, and empty array.
        for bad_limbs in [
            &[0u8, 0, 0, 0, 0, 0, 0, 0x80, 0x01][..], // negative big Int (9 bytes)
            &42u64.to_le_bytes()[..],                 // < 2^63 boxed
            &[1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0][..], // zero top limb
            &[][..],                                  // empty
        ] {
            let mut wb = SyntheticOlean::new(5, 0x20000);
            let ba = wb.byte_array(bad_limbs);
            let e = wb.lit_expr(0, ba);
            let ax = wb.axiom_decl_with_ty("BadNat", e);
            let bytes = wb.finish(&[ax]);
            let mut a = GlobalArena::new();
            let err = load_olean_into_arena(&bytes, &mut a).unwrap_err();
            assert_eq!(
                err.code, "olean_format",
                "expected rejection for {bad_limbs:?}"
            );
            assert_eq!(
                a.format_version, None,
                "rollback must preserve format_version"
            );
        }

        // 3. Reject mixing v4 and v5 in load_olean_into_arena and RemapBuf::append.
        let mut w4 = SyntheticOlean::new(4, 0x30000);
        let prop4 = w4.sort0();
        let ax4 = w4.axiom_decl_with_ty("AxV4", prop4);
        let v4_bytes = w4.finish(&[ax4]);

        let err_mix1 = load_olean_into_arena(&v4_bytes, &mut arena).unwrap_err();
        assert_eq!(err_mix1.code, "olean_format_version_mismatch");
        assert_eq!(arena.format_version.as_deref(), Some("3.2.0"));

        let mut arena4 = GlobalArena::new();
        load_olean_into_arena(&v4_bytes, &mut arena4).unwrap();
        assert_eq!(arena4.format_version, None);
        let err_mix2 = load_olean_into_arena(&v5_bytes, &mut arena4).unwrap_err();
        assert_eq!(err_mix2.code, "olean_format_version_mismatch");
        assert_eq!(arena4.format_version, None);

        let mut remap_buf = remap::RemapBuf::new();
        let mut arena5_copy = GlobalArena::new();
        load_olean_into_arena(&v5_bytes, &mut arena5_copy).unwrap();
        let err_remap = match remap_buf.remap_into(&mut arena4, arena5_copy) {
            Err(e) => e,
            Ok(_) => panic!("expected olean_format_version_mismatch"),
        };
        assert_eq!(err_remap.code, "olean_format_version_mismatch");

        // 4. Atomic rollback on non-empty arena preserves format_version & ind_v320_flags.
        let mut w_bad = SyntheticOlean::new(5, 0x40000);
        // First decl sets differing v320 flags for `MyInd`; second decl duplicates `MyInd` -> decode error!
        let ind_overwrite = w_bad.ind_decl("MyInd", &[0, 0, 0, 0, 0, 0, 0]);
        let dup_name = w_bad.name("MyInd");
        let bad_dup_bytes = w_bad.finish(&[ind_overwrite, (dup_name, ind_overwrite.1)]);
        let err_dup = load_olean_into_arena(&bad_dup_bytes, &mut arena).unwrap_err();
        assert_eq!(err_dup.code, "olean_format");
        assert_eq!(
            arena.ind_v320_flags(ind_name),
            ind_flags::HAS_EXPLICIT_V320
                | ind_flags::IS_IMPREDICATIVE
                | ind_flags::HAS_PROJECTIONS
                | ind_flags::HAS_LARGE_ELIM,
            "failed load must not overwrite existing ind_v320_flags"
        );

        // 5. Multi-part v5 conflict: reconcile (.olean.private) and validate_server_layer (.olean.server)
        //    must both reject differing `ind_v320_flags`.
        #[cfg(feature = "native-io")]
        {
            let mut wp = SyntheticOlean::new(5, 0x50000);
            let ind_pub = wp.ind_decl("SharedInd", &[0, 0, 0, 0, 1, 0, 0]);
            let pub_bytes = wp.finish(&[ind_pub]);

            let mut wpriv = SyntheticOlean::new(5, 0x70000);
            let ind_priv = wpriv.ind_decl("SharedInd", &[0, 0, 0, 0, 0, 0, 0]);
            let priv_bytes = wpriv.finish(&[ind_priv]);

            let mut scratch = DecodeScratch::default();
            let err_priv =
                lower_private_parts_with_scratch(&pub_bytes, None, &priv_bytes, &mut scratch)
                    .unwrap_err();
            assert_eq!(err_priv.code, "olean_private_conflict");
            assert!(err_priv.detail.contains("ind_v320_flags"), "{err_priv}");

            // Server layer carries forged flags different from both public and private.
            let mut wsrv = SyntheticOlean::new(5, 0x90000);
            let ind_srv = wsrv.ind_decl("SharedInd", &[0, 0, 1, 1, 1, 1, 1]);
            let srv_bytes = wsrv.finish(&[ind_srv]);

            let mut wpriv_ok = SyntheticOlean::new(5, 0xB0000);
            let ind_priv_ok = wpriv_ok.ind_decl("SharedInd", &[0, 0, 0, 0, 1, 0, 0]);
            let priv_ok_bytes = wpriv_ok.finish(&[ind_priv_ok]);

            let err_srv = lower_private_parts_with_scratch(
                &pub_bytes,
                Some(&srv_bytes),
                &priv_ok_bytes,
                &mut scratch,
            )
            .unwrap_err();
            assert_eq!(err_srv.code, "olean_server_conflict");
            assert!(err_srv.detail.contains("ind_v320_flags"), "{err_srv}");
        }
    }

    #[test]
    fn issue573_olean_string_or_ascii_parity_and_rejection() {
        let parse_str_module = |raw: &[u8], expected_chars: usize| -> (Vec<u8>, u64) {
            let base = 0x10000u64;
            let mut bytes = vec![0u8; 104];
            bytes[..5].copy_from_slice(b"olean");
            bytes[5] = 5;
            bytes[6] = 0;
            bytes[7..13].copy_from_slice(b"4.38.0");
            bytes[80..88].copy_from_slice(&base.to_le_bytes());

            let str_addr = base + bytes.len() as u64;
            let n = (raw.len() + 1) as u64;
            bytes.extend([0, 0, 0, 0, 1, 0, 0, 249]);
            bytes.extend(n.to_le_bytes());
            bytes.extend(n.to_le_bytes());
            bytes.extend((expected_chars as u64).to_le_bytes());
            bytes.extend_from_slice(raw);
            bytes.push(0);
            while !bytes.len().is_multiple_of(8) {
                bytes.push(0);
            }
            bytes[96..104].copy_from_slice(&1u64.to_le_bytes());
            let sz = (bytes.len() - 96) as u64;
            bytes[88..96].copy_from_slice(&sz.to_le_bytes());
            bytes.extend([0u8; 8]); // v5 zero footer
            (bytes, str_addr)
        };
        fn make_mod(bytes: &[u8]) -> OleanModule<'_> {
            let mut regions = Regions::default();
            regions.push(bytes).unwrap();
            let header = regions.parts[0].header;
            OleanModule {
                header,
                imports: Fields(&[]),
                const_names: Fields(&[]),
                constants: Fields(&[]),
                extra_const_names: Fields(&[]),
                regions: Arc::new(regions),
                budget: 1 << 20,
                import_flags: 0,
            }
        }

        // 1. Pure ASCII -> `OleanStr::Ascii`
        let (b_ascii, p_ascii) = parse_str_module(b"Mathlib", 7);
        let m_ascii = make_mod(&b_ascii);
        match m_ascii.string_or_ascii(p_ascii).unwrap() {
            OleanStr::Ascii(a) => assert_eq!(a.as_bytes(), b"Mathlib"),
            OleanStr::Utf8(_) => panic!("expected OleanStr::Ascii for pure-ASCII string"),
        }

        // 2. Multi-byte UTF-8 -> `OleanStr::Utf8`
        let utf8 = "αβγ";
        let (b_utf8, p_utf8) = parse_str_module(utf8.as_bytes(), utf8.chars().count());
        let m_utf8 = make_mod(&b_utf8);
        match m_utf8.string_or_ascii(p_utf8).unwrap() {
            OleanStr::Utf8(s) => assert_eq!(s, utf8),
            OleanStr::Ascii(_) => panic!("expected OleanStr::Utf8 for multi-byte UTF-8"),
        }

        // 3. Invalid UTF-8 with `expected_chars == raw.len()` -> preserves exact `"invalid UTF-8"` error
        let (b_bad_utf8, p_bad_utf8) = parse_str_module(&[0xFF, 0xFE], 2);
        let m_bad_utf8 = make_mod(&b_bad_utf8);
        let err_utf8 = m_bad_utf8.string_or_ascii(p_bad_utf8).err().unwrap();
        assert!(err_utf8.detail.contains("invalid UTF-8"), "{err_utf8}");

        // 4. Valid multi-byte UTF-8 claiming `expected_chars == raw.len()` -> `"invalid string length"`
        let (b_bad_len, p_bad_len) = parse_str_module(utf8.as_bytes(), utf8.len());
        let m_bad_len = make_mod(&b_bad_len);
        let err_len = m_bad_len.string_or_ascii(p_bad_len).err().unwrap();
        assert!(
            err_len.detail.contains("invalid string length"),
            "{err_len}"
        );
    }
}
