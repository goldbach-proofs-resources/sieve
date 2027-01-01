//! Reader for Lean's little-endian, 64-bit compact-region module format.
#[cfg(feature = "native-io")]
pub mod cache;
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
    fn words_opt<const N: usize>(self) -> Option<[u64; N]> {
        if self.0.len() != N * 8 {
            return None;
        }
        let mut out = [0u64; N];
        let chunks = self.0.as_chunks::<8>().0;
        for i in 0..N {
            out[i] = u64::from_le_bytes(chunks[i]);
        }
        Some(out)
    }
    #[inline(always)]
    fn words<const N: usize>(self) -> Result<[u64; N]> {
        self.words_opt::<N>()
            .ok_or_else(|| invalid("invalid typed constructor arity"))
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
    // Dense 1-bit bitmap (1 bit per 8-byte word) of framing-validated object start offsets.
    valid_objs: Vec<u64>,
    ctors: usize,
}
impl<'a> Segment<'a> {
    #[inline(always)]
    fn index_aligned(&self, p: u64) -> Option<usize> {
        let off = p.wrapping_sub(self.header.base_addr);
        (off < self.data_len as u64).then_some((off >> 3) as usize)
    }
    #[inline(always)]
    fn is_valid_obj(&self, i: usize) -> bool {
        self.valid_objs
            .get(i >> 6)
            .is_some_and(|&w| (w >> (i & 63)) & 1 != 0)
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
    fn ctor_validated_opt(&self, i: usize) -> Option<(u8, Fields<'a>, &'a [u8])> {
        let b = self.bytes.get(i * 8..self.data_len)?;
        let head = b.first_chunk::<8>()?;
        let sz = u16::from_le_bytes([head[4], head[5]]) as usize;
        let other = head[6] as usize;
        let tag = head[7];
        if tag <= 243 || (tag == 244 && self.header.format_version == 1) {
            let end = 8 + other * 8;
            let fields = b.get(8..end)?;
            let scalars = b.get(end..sz)?;
            Some((tag, Fields(fields), scalars))
        } else {
            None
        }
    }
    #[inline(always)]
    fn ctor_validated(&self, i: usize) -> Result<(u8, Fields<'a>, &'a [u8])> {
        self.ctor_validated_opt(i)
            .ok_or_else(|| invalid("expected constructor"))
    }
}

const MAX_RETAINED_VALID_BITMAP_WORDS: usize = 32 * 1024;
const MAX_RETAINED_SLOTS_WORDS: usize = 256 * 1024;

/// Reusable per-worker scratch buffers for `.olean` compact-region validation and lowering,
/// avoiding repeated multi-MiB heap allocations and OS zero-page faults across modules.
#[derive(Default)]
pub(super) struct DecodeScratch {
    valid_bitmaps: Vec<Vec<u64>>,
    typed_slots: Vec<Vec<u32>>,
    work: Vec<Work>,
    finish: Vec<FinishFrame>,
    pending_const_lvls: Vec<LevelId>,
    uncached_lvls: Vec<(u64, u32)>,
    sparse_ptrs: Vec<u64>,
}

impl DecodeScratch {
    #[inline]
    fn take_valid_bitmap(&mut self, len: usize) -> Vec<u64> {
        let mut buf = self.valid_bitmaps.pop().unwrap_or_default();
        buf.clear();
        buf.resize(len, 0);
        buf
    }

    #[inline]
    fn put_valid_bitmap(&mut self, mut buf: Vec<u64>) {
        if buf.capacity() > 0 && buf.capacity() <= MAX_RETAINED_VALID_BITMAP_WORDS {
            buf.clear();
            self.valid_bitmaps.push(buf);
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

#[cold]
#[inline(never)]
fn decode_rare_framing(rem: &[u8], addr: u64, header: OleanHeader<'_>) -> Result<(usize, bool)> {
    let (obj, n) = decode(rem, addr, header)?;
    let is_ctor = matches!(obj, Object::Ctor { .. });
    Ok((n, is_ctor))
}

/// Linear framing-only compact-region scan: validates every object's refcount, tag,
/// size, alignment, exact segment coverage, and v4/v5 footer, and builds a dense
/// 1-bit valid-object-start bitmap (`valid_objs`). Pointer targets and cycles are
/// validated strictly on every reachable dereference from `ModuleData` roots so dead
/// `EnvExtensionEntry` / `constTrie` payloads pay zero random pointer-table probes.
#[inline(never)]
fn scan_segment<'a>(
    bytes: &'a [u8],
    header: OleanHeader<'a>,
    h: usize,
    mut valid_objs: Vec<u64>,
) -> Result<Segment<'a>> {
    let seg_base = header.base_addr;
    let data_len = header.data_len(bytes.len())?;
    if header.format_version >= 4 && bytes[data_len..] != [0u8; 8] {
        return Err(invalid("unsupported non-zero olean v4/v5 footer"));
    }
    let start = h + 8;
    if data_len < start || !data_len.is_multiple_of(8) {
        return Err(invalid("truncated object padding"));
    }
    let data = &bytes[..data_len];
    let (words, _) = data.as_chunks::<8>();
    let num_words = words.len();
    let bitmap_words = num_words.div_ceil(64);
    if valid_objs.len() != bitmap_words {
        valid_objs.clear();
        valid_objs.resize(bitmap_words, 0);
    }
    let valid_slice = valid_objs.as_mut_slice();
    let mut w = start >> 3;
    let mut ctors = 0usize;
    let mut cur_blk = w >> 6;
    let mut cur_mask = 0u64;
    while w < num_words {
        let head = u64::from_le_bytes(words[w]);
        let tag = (head >> 56) as u8;
        let blk = w >> 6;
        if blk != cur_blk {
            if let Some(slot) = valid_slice.get_mut(cur_blk) {
                *slot = cur_mask;
            }
            cur_blk = blk;
            cur_mask = 0;
        }
        cur_mask |= 1u64 << (w & 63);
        if tag <= 243 {
            if head as u32 != 0 {
                return Err(invalid("unexpected reference count"));
            }
            let sz = ((head >> 32) & 0xffff) as usize;
            let fields_end = 8 + (((head >> 48) & 0xff) as usize) * 8;
            let rem_bytes = (num_words - w) << 3;
            if sz < fields_end || sz > rem_bytes {
                return Err(invalid("invalid ctor size"));
            }
            ctors += 1;
            w += (sz + 7) >> 3;
        } else if tag == 246 {
            if (head as u32) != 0 || ((head >> 32) & 0xffff) != 1 || w + 3 > num_words {
                return Err(invalid("invalid compact container"));
            }
            let n = u64::from_le_bytes(words[w + 1]);
            let cap = u64::from_le_bytes(words[w + 2]);
            let rem_elems = (num_words - w - 3) as u64;
            if cap != n || n > rem_elems {
                return Err(invalid("invalid compact container"));
            }
            w += 3 + (n as usize);
        } else if tag == 249 {
            // Validate compact String framing, NUL terminator, and char-count bound in O(1);
            // reachable strings are UTF-8 + char-count verified on read.
            if (head as u32) != 0 || ((head >> 32) & 0xffff) != 1 || w + 4 > num_words {
                return Err(invalid("invalid compact container"));
            }
            let n = u64::from_le_bytes(words[w + 1]);
            let cap = u64::from_le_bytes(words[w + 2]);
            let expected_chars = u64::from_le_bytes(words[w + 3]);
            let rem_bytes = ((num_words - w - 4) as u64) << 3;
            if cap != n || n == 0 || n > rem_bytes {
                return Err(invalid("invalid compact container"));
            }
            let n_usize = n as usize;
            if data[(w << 3) + 32 + n_usize - 1] != 0 {
                return Err(invalid("missing string terminator"));
            }
            if expected_chars > n - 1 {
                return Err(invalid("invalid string length"));
            }
            w += 4 + ((n_usize + 7) >> 3);
        } else if tag == 248 {
            let width = (head >> 48) & 0xff;
            if (head as u32) != 0 || ((head >> 32) & 0xffff) != 1 || width == 0 || w + 3 > num_words
            {
                return Err(invalid("invalid compact container"));
            }
            let n = u64::from_le_bytes(words[w + 1]);
            let cap = u64::from_le_bytes(words[w + 2]);
            let rem_bytes = ((num_words - w - 3) as u64) << 3;
            let Some(byte_len) = n.checked_mul(width) else {
                return Err(invalid("object size overflow"));
            };
            if cap != n || byte_len > rem_bytes {
                return Err(invalid("invalid compact container"));
            }
            w += 3 + (((byte_len as usize) + 7) >> 3);
        } else {
            let at = w << 3;
            let (n, is_ctor) = decode_rare_framing(&data[at..], seg_base + at as u64, header)?;
            if is_ctor {
                ctors += 1;
            }
            w += n.div_ceil(8);
        }
    }
    if let Some(slot) = valid_slice.get_mut(cur_blk) {
        *slot = cur_mask;
    }
    Ok(Segment {
        header,
        bytes,
        data_len,
        valid_objs,
        ctors,
    })
}

fn recycle_regions(regions: Arc<Regions<'_>>, scratch: &mut DecodeScratch) {
    if let Ok(mut regions) = Arc::try_unwrap(regions) {
        for seg in &mut regions.parts {
            let bitmap = std::mem::take(&mut seg.valid_objs);
            scratch.put_valid_bitmap(bitmap);
        }
    }
}

#[derive(Debug, Default)]
struct Regions<'a> {
    parts: Vec<Segment<'a>>,
}
impl<'a> Regions<'a> {
    #[inline]
    fn object_upto(&self, p: u64, max_part: usize) -> Result<Object<'a>> {
        if p & 1 != 0 {
            return Ok(Object::Scalar(p >> 1));
        }
        if p & 7 != 0 {
            return Err(invalid(
                "pointer does not address an aligned object in a loaded region",
            ));
        }
        let end = max_part.saturating_add(1).min(self.parts.len());
        for seg in self.parts[..end].iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_valid_obj(i) {
                    break;
                }
                return seg.object(i);
            }
        }
        Err(invalid(
            "pointer does not address an aligned object in a loaded region",
        ))
    }
    #[inline]
    fn object(&self, p: u64) -> Result<Object<'a>> {
        self.object_upto(p, self.parts.len().saturating_sub(1))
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
        let bitmap_words = data_len.div_ceil(8).div_ceil(64);
        let valid_objs = scratch.take_valid_bitmap(bitmap_words);
        let seg = scan_segment(bytes, header, h, valid_objs)?;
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
    /// Highest `regions.parts` index visible to this module layer (`0` for `.olean`,
    /// `1` for `.olean.server`, `parts.len() - 1` for `.olean.private`).
    max_part: usize,
    budget: usize,
    import_flags: usize,
}
impl<'a> OleanModule<'a> {
    #[inline(always)]
    fn visible_parts(&self) -> &[Segment<'a>] {
        let end = self
            .max_part
            .saturating_add(1)
            .min(self.regions.parts.len());
        &self.regions.parts[..end]
    }
    #[cfg(feature = "native-io")]
    #[inline]
    fn ptr_in_visible_parts(&self, p: u64) -> bool {
        if p & 1 != 0 {
            return true;
        }
        if p & 7 != 0 {
            return false;
        }
        for seg in self.visible_parts().iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                return seg.is_valid_obj(i);
            }
        }
        false
    }
    #[cfg(feature = "native-io")]
    fn check_fields_visible(&self, fields: Fields<'a>) -> Result<()> {
        for p in fields.iter() {
            if !self.ptr_in_visible_parts(p) {
                return Err(invalid(
                    "pointer does not address an aligned object in a loaded region",
                ));
            }
        }
        Ok(())
    }
    pub fn object(&self, p: u64) -> Result<Object<'a>> {
        self.regions.object_upto(p, self.max_part)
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
        for seg in self.visible_parts().iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_valid_obj(i) {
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
        for seg in self.visible_parts().iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_valid_obj(i) {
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
        for seg in self.visible_parts().iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_valid_obj(i) {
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
        for seg in self.visible_parts().iter().rev() {
            if let Some(i) = seg.index_aligned(p) {
                if !seg.is_valid_obj(i) {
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
    module_view(Arc::new(regions), root, bytes.len(), 0)
}
fn module_view<'a>(
    regions: Arc<Regions<'a>>,
    root: u64,
    len: usize,
    max_part: usize,
) -> Result<OleanModule<'a>> {
    let empty = Fields(&[]);
    let max_part = max_part.min(regions.parts.len().saturating_sub(1));
    let mut m = OleanModule {
        header: regions.parts[0].header,
        regions,
        max_part,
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
#[repr(u8)]
enum Role {
    Name = 0,
    Level = 1,
    Expr = 2,
}
use Role::{Expr, Level, Name};

const SPARSE_SEG: u16 = u16::MAX;
const WORK_FINISH: u8 = 0xff;
const DST_ROOT: u8 = 4;
const DST_CONST_LVL: u8 = 5;

const SLOT_OVERFLOW_BIT: u32 = 1 << 2;
const SLOT_ACTIVE_SHIFT: u32 = 3;

#[inline(always)]
const fn role_active_bit(role: Role) -> u32 {
    1u32 << (SLOT_ACTIVE_SHIFT + role as u32)
}

#[inline(always)]
const fn role_from_tag(tag: u32) -> Role {
    match tag {
        1 => Name,
        2 => Level,
        _ => Expr,
    }
}

#[inline(always)]
const fn role_from_bits(bits: u8) -> Role {
    match bits {
        0 => Name,
        1 => Level,
        _ => Expr,
    }
}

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

/// Compact 64-bit packed object location passed in a single register across recursive
/// lowering calls: `[seg_idx: u16 (bits 48..64) | part_idx: u16 (bits 32..48) | word_idx: u32 (bits 0..32)]`.
#[derive(Clone, Copy)]
struct PackedLoc(u64);
impl PackedLoc {
    #[inline(always)]
    const fn new(seg_idx: u16, part_idx: u16, word_idx: u32) -> Self {
        Self(((seg_idx as u64) << 48) | ((part_idx as u64) << 32) | (word_idx as u64))
    }
    #[inline(always)]
    const fn seg_idx(self) -> u16 {
        (self.0 >> 48) as u16
    }
    #[inline(always)]
    const fn part_idx(self) -> usize {
        ((self.0 >> 32) & 0xffff) as usize
    }
    #[inline(always)]
    const fn word_idx(self) -> usize {
        (self.0 & 0xffff_ffff) as usize
    }
    #[inline(always)]
    const fn slot_loc(self) -> SlotLoc {
        SlotLoc {
            seg: self.seg_idx(),
            idx: self.0 as u32,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
#[repr(u8)]
enum FinishKind {
    ExprApp = 0,
    ExprConstEmpty = 1,
    ExprConstLvls = 2,
    ExprLam = 3,
    ExprForall = 4,
    ExprSort = 5,
    ExprLet = 6,
    ExprMData = 7,
    ExprProj = 8,
    NameStr = 9,
    NameNum = 10,
    LevelSucc = 11,
    LevelMax = 12,
    LevelIMax = 13,
    LevelParam = 14,
}
impl FinishKind {
    #[inline(always)]
    const fn role(self) -> Role {
        match self {
            Self::ExprApp
            | Self::ExprConstEmpty
            | Self::ExprConstLvls
            | Self::ExprLam
            | Self::ExprForall
            | Self::ExprSort
            | Self::ExprLet
            | Self::ExprMData
            | Self::ExprProj => Expr,
            Self::NameStr | Self::NameNum => Name,
            Self::LevelSucc | Self::LevelMax | Self::LevelIMax | Self::LevelParam => Level,
        }
    }
}

#[derive(Clone, Copy)]
struct Work {
    ptr: u64,
    dst_idx: u32,
    /// `WORK_FINISH` (`0xff`) to pop & finish top of `finish`;
    /// otherwise bits `0..2` = `Role`, bits `2..5` = `dst_kind` (`0..=3` = parent `kids[slot]`,
    /// `4` = `DST_ROOT`, `5` = `DST_CONST_LVL`).
    meta: u8,
}
impl Work {
    #[inline(always)]
    const fn visit_root(role: Role, ptr: u64) -> Self {
        Self {
            ptr,
            dst_idx: 0,
            meta: (DST_ROOT << 2) | (role as u8),
        }
    }
    #[inline(always)]
    const fn visit_kid(role: Role, ptr: u64, dst_idx: u32, slot: u8) -> Self {
        Self {
            ptr,
            dst_idx,
            meta: (slot << 2) | (role as u8),
        }
    }
    #[inline(always)]
    const fn visit_const_lvl(ptr: u64, lvl_idx: u32) -> Self {
        Self {
            ptr,
            dst_idx: lvl_idx,
            meta: (DST_CONST_LVL << 2) | (Level as u8),
        }
    }
    #[inline(always)]
    const fn finish() -> Self {
        Self {
            ptr: 0,
            dst_idx: 0,
            meta: WORK_FINISH,
        }
    }
}

#[derive(Clone, Copy)]
struct FinishFrame {
    kids: [u32; 4],
    dst_idx: u32,
    word_idx: u32,
    seg_idx: u16,
    kind: FinishKind,
    /// Low 4 bits: `dst_kind` (`0..=3`, `DST_ROOT`, `DST_CONST_LVL`).
    /// High 4 bits: scalar payload (`BinderInfo` `0..=3` or `non_dep` `0..=1`).
    extra_dst: u8,
}
impl FinishFrame {
    #[inline(always)]
    const fn new(
        loc: SlotLoc,
        kind: FinishKind,
        dst_idx: u32,
        dst_kind: u8,
        extra: u8,
        kids: [u32; 4],
    ) -> Self {
        Self {
            kids,
            dst_idx,
            word_idx: loc.idx,
            seg_idx: loc.seg,
            kind,
            extra_dst: (extra << 4) | dst_kind,
        }
    }
}

#[inline(always)]
fn write_back(
    finish: &mut [FinishFrame],
    pending_const_lvls: &mut [LevelId],
    root_id: &mut u32,
    dst_idx: u32,
    dst_kind: u8,
    id: u32,
) {
    if dst_kind < 4 {
        finish[dst_idx as usize].kids[dst_kind as usize] = id;
    } else if dst_kind == DST_ROOT {
        *root_id = id;
    } else {
        pending_const_lvls[dst_idx as usize] = LevelId(id);
    }
}

#[inline(always)]
const fn binder_info_from_byte(b: u8) -> BinderInfo {
    match b {
        0 => BinderInfo::Default,
        1 => BinderInfo::Implicit,
        2 => BinderInfo::StrictImplicit,
        _ => BinderInfo::InstImplicit,
    }
}

#[inline(always)]
fn push_app<const UNINTERNED: bool>(arena: &mut GlobalArena, a: ExprId, b: ExprId) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_app(a, b).0
    } else {
        arena.intern_app(a, b).0
    }
}
#[inline(always)]
fn push_bvar<const UNINTERNED: bool>(arena: &mut GlobalArena, idx: u32) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_bvar(idx).0
    } else {
        arena.intern_bvar(idx).0
    }
}
#[inline(always)]
fn push_const<const UNINTERNED: bool>(
    arena: &mut GlobalArena,
    name: NameId,
    lvls: &[LevelId],
) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_const(name, lvls).0
    } else {
        arena.intern_const(name, lvls).0
    }
}
#[inline(always)]
fn push_lam<const UNINTERNED: bool>(
    arena: &mut GlobalArena,
    name: NameId,
    ty: ExprId,
    body: ExprId,
    info: BinderInfo,
) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_lam(name, ty, body, info).0
    } else {
        arena.intern_lam(name, ty, body, info).0
    }
}
#[inline(always)]
fn push_forall<const UNINTERNED: bool>(
    arena: &mut GlobalArena,
    name: NameId,
    ty: ExprId,
    body: ExprId,
    info: BinderInfo,
) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_forall(name, ty, body, info).0
    } else {
        arena.intern_forall(name, ty, body, info).0
    }
}
#[inline(always)]
fn push_sort<const UNINTERNED: bool>(arena: &mut GlobalArena, lvl: LevelId) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_sort(lvl).0
    } else {
        arena.intern_sort(lvl).0
    }
}
#[inline(always)]
fn push_let<const UNINTERNED: bool>(
    arena: &mut GlobalArena,
    name: NameId,
    ty: ExprId,
    val: ExprId,
    body: ExprId,
    non_dep: bool,
) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_let(name, ty, val, body, non_dep).0
    } else {
        arena.intern_let(name, ty, val, body, non_dep).0
    }
}
#[inline(always)]
fn push_mdata<const UNINTERNED: bool>(arena: &mut GlobalArena, inner: ExprId) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_mdata(inner).0
    } else {
        arena.intern_mdata(inner).0
    }
}
#[inline(always)]
fn push_proj<const UNINTERNED: bool>(
    arena: &mut GlobalArena,
    name: NameId,
    idx: u32,
    inner: ExprId,
) -> u32 {
    if UNINTERNED {
        arena.push_uninterned_proj(name, idx, inner).0
    } else {
        arena.intern_proj(name, idx, inner).0
    }
}

#[cfg(all(not(debug_assertions), not(target_arch = "wasm32")))]
const MAX_LOWER_REC_DEPTH: u32 = 256;
#[cfg(any(debug_assertions, target_arch = "wasm32"))]
const MAX_LOWER_REC_DEPTH: u32 = 16;

// Serialized addresses are aligned and dense inside each segment. The common
// case stores one typed handle at its word offset (`(id << 2) | (role + 1)`).
// When `slot & 3 == 0` and `slot != 0`, upper bits track `SLOT_OVERFLOW_BIT`
// and per-role DFS-active bits (`role_active_bit`) for zero-allocation cycle detection.
struct SegmentSlots {
    base: u64,
    part_idx: u16,
    slots: Vec<u32>,
}

enum LocateOpt {
    Cached(u32),
    Uncached(PackedLoc),
    UncachedLarge(SlotLoc, usize, usize),
    Sparse,
    Cycle,
    OutOfBounds,
}

struct TypedIds {
    /// Two largest segments (e.g. `.olean.private` + `.olean` = 99%+ of lookups) stored inline
    /// to avoid `Vec` indirection and loop overhead on every child probe.
    seg0_base: u64,
    seg0_part_idx: u16,
    seg0_slots: Vec<u32>,
    seg1_base: u64,
    seg1_part_idx: u16,
    seg1_slots: Vec<u32>,
    extra: Vec<SegmentSlots>,
    sparse_mode: bool,
    overflow: HashMap<(Role, u64), u32>,
    active_sparse: HashSet<(Role, u64)>,
}
impl TypedIds {
    fn new_with_scratch(m: &OleanModule<'_>, scratch: &mut DecodeScratch) -> Self {
        let mut ordered: Vec<(usize, u64, usize)> = m
            .visible_parts()
            .iter()
            .enumerate()
            .map(|(part_idx, s)| (part_idx, s.header.base_addr, s.data_len >> 3))
            .collect();
        // Probe the largest compact region (usually `.olean.private`, then `.olean`,
        // then tiny `.olean.server`) first on every pointer lookup.
        ordered.sort_by_key(|a| std::cmp::Reverse(a.2));
        let mut it = ordered.into_iter();
        let (seg0_part_idx, seg0_base, seg0_slots) = match it.next() {
            Some((pi, base, len)) => (pi as u16, base, scratch.take_typed_slots(len)),
            None => (0, 0, Vec::new()),
        };
        let (seg1_part_idx, seg1_base, seg1_slots) = match it.next() {
            Some((pi, base, len)) => (pi as u16, base, scratch.take_typed_slots(len)),
            None => (0, 0, Vec::new()),
        };
        let extra: Vec<SegmentSlots> = it
            .map(|(pi, base, len)| SegmentSlots {
                base,
                part_idx: pi as u16,
                slots: scratch.take_typed_slots(len),
            })
            .collect();
        Self {
            seg0_base,
            seg0_part_idx,
            seg0_slots,
            seg1_base,
            seg1_part_idx,
            seg1_slots,
            extra,
            sparse_mode: false,
            overflow: HashMap::default(),
            active_sparse: HashSet::default(),
        }
    }
    fn recycle_into(self, scratch: &mut DecodeScratch) {
        scratch.put_typed_slots(self.seg0_slots);
        scratch.put_typed_slots(self.seg1_slots);
        for seg in self.extra {
            scratch.put_typed_slots(seg.slots);
        }
    }
    #[cfg(feature = "native-io")]
    fn sparse(cap: usize) -> Self {
        Self {
            seg0_base: 0,
            seg0_part_idx: 0,
            seg0_slots: Vec::new(),
            seg1_base: 0,
            seg1_part_idx: 0,
            seg1_slots: Vec::new(),
            extra: Vec::new(),
            sparse_mode: true,
            overflow: HashMap::with_capacity_and_hasher(cap, Default::default()),
            active_sparse: HashSet::default(),
        }
    }
    #[cfg(feature = "native-io")]
    fn clear_sparse(&mut self) {
        debug_assert!(self.sparse_mode);
        self.overflow.clear();
        self.active_sparse.clear();
    }
    #[inline(always)]
    fn slot_mut(&mut self, loc: SlotLoc) -> &mut u32 {
        if loc.seg == 0 {
            &mut self.seg0_slots[loc.idx as usize]
        } else if loc.seg == 1 {
            &mut self.seg1_slots[loc.idx as usize]
        } else {
            &mut self.extra[(loc.seg - 2) as usize].slots[loc.idx as usize]
        }
    }
    #[inline(always)]
    fn base_of(&self, seg: u16) -> u64 {
        if seg == 0 {
            self.seg0_base
        } else if seg == 1 {
            self.seg1_base
        } else {
            self.extra[(seg - 2) as usize].base
        }
    }
    #[inline(always)]
    fn get(&self, role: Role, ptr: u64) -> Option<u32> {
        if ptr & 7 != 0 {
            return (ptr == 1 && role != Expr).then_some(0);
        }
        let i0 = ptr.wrapping_sub(self.seg0_base) >> 3;
        if i0 < self.seg0_slots.len() as u64 {
            let slot = self.seg0_slots[i0 as usize];
            if slot & 3 == role as u32 + 1 {
                return Some(slot >> 2);
            }
            return if self.overflow.is_empty() {
                None
            } else {
                self.overflow.get(&(role, ptr)).copied()
            };
        }
        let i1 = ptr.wrapping_sub(self.seg1_base) >> 3;
        if i1 < self.seg1_slots.len() as u64 {
            let slot = self.seg1_slots[i1 as usize];
            if slot & 3 == role as u32 + 1 {
                return Some(slot >> 2);
            }
            return if self.overflow.is_empty() {
                None
            } else {
                self.overflow.get(&(role, ptr)).copied()
            };
        }
        if self.extra.is_empty() && !self.sparse_mode {
            return None;
        }
        self.get_extra_or_sparse(role, ptr)
    }
    #[cold]
    #[inline(never)]
    fn get_extra_or_sparse(&self, role: Role, ptr: u64) -> Option<u32> {
        for seg in &self.extra {
            let i = ptr.wrapping_sub(seg.base) >> 3;
            if i < seg.slots.len() as u64 {
                let slot = seg.slots[i as usize];
                if slot & 3 == role as u32 + 1 {
                    return Some(slot >> 2);
                }
                return if self.overflow.is_empty() {
                    None
                } else {
                    self.overflow.get(&(role, ptr)).copied()
                };
            }
        }
        if self.sparse_mode {
            return self.overflow.get(&(role, ptr)).copied();
        }
        None
    }
    #[inline(always)]
    fn locate_slot_check(
        &self,
        role: Role,
        ptr: u64,
        slot: u32,
        slot_seg: u16,
        part_idx: u16,
        idx: usize,
    ) -> LocateOpt {
        if slot & 3 == role as u32 + 1 {
            return LocateOpt::Cached(slot >> 2);
        }
        if slot != 0 {
            return self.locate_slot_nonzero_cold(role, ptr, slot, slot_seg, part_idx, idx as u32);
        }
        if idx <= u32::MAX as usize {
            LocateOpt::Uncached(PackedLoc::new(slot_seg, part_idx, idx as u32))
        } else {
            self.locate_large_cold(role, ptr, part_idx, idx)
        }
    }
    #[cold]
    #[inline(never)]
    fn locate_large_cold(&self, role: Role, ptr: u64, part_idx: u16, idx: usize) -> LocateOpt {
        if !self.overflow.is_empty() {
            if let Some(&cached) = self.overflow.get(&(role, ptr)) {
                return LocateOpt::Cached(cached);
            }
        }
        if !self.active_sparse.is_empty() && self.active_sparse.contains(&(role, ptr)) {
            return LocateOpt::Cycle;
        }
        LocateOpt::UncachedLarge(SlotLoc::SPARSE, part_idx as usize, idx)
    }
    #[cold]
    #[inline(never)]
    fn locate_slot_nonzero_cold(
        &self,
        role: Role,
        ptr: u64,
        slot: u32,
        slot_seg: u16,
        part_idx: u16,
        idx: u32,
    ) -> LocateOpt {
        if slot & 3 == 0 && (slot & role_active_bit(role)) != 0 {
            return LocateOpt::Cycle;
        }
        if !self.overflow.is_empty() {
            if let Some(&cached) = self.overflow.get(&(role, ptr)) {
                return LocateOpt::Cached(cached);
            }
        }
        LocateOpt::Uncached(PackedLoc::new(slot_seg, part_idx, idx))
    }
    #[inline(always)]
    fn locate_or_cached(&self, role: Role, ptr: u64) -> LocateOpt {
        let i0 = ptr.wrapping_sub(self.seg0_base) >> 3;
        if i0 < self.seg0_slots.len() as u64 {
            let idx = i0 as usize;
            return self.locate_slot_check(
                role,
                ptr,
                self.seg0_slots[idx],
                0,
                self.seg0_part_idx,
                idx,
            );
        }
        let i1 = ptr.wrapping_sub(self.seg1_base) >> 3;
        if i1 < self.seg1_slots.len() as u64 {
            let idx = i1 as usize;
            return self.locate_slot_check(
                role,
                ptr,
                self.seg1_slots[idx],
                1,
                self.seg1_part_idx,
                idx,
            );
        }
        self.locate_extra_or_sparse(role, ptr)
    }
    #[cold]
    #[inline(never)]
    fn locate_extra_or_sparse(&self, role: Role, ptr: u64) -> LocateOpt {
        if self.sparse_mode {
            return LocateOpt::Sparse;
        }
        for (k, seg) in self.extra.iter().enumerate() {
            let i = ptr.wrapping_sub(seg.base) >> 3;
            if i < seg.slots.len() as u64 {
                let idx = i as usize;
                let slot_seg_usize = k + 2;
                let loc_seg = if slot_seg_usize < SPARSE_SEG as usize {
                    slot_seg_usize as u16
                } else {
                    SPARSE_SEG
                };
                if loc_seg == SPARSE_SEG {
                    return self.locate_large_cold(role, ptr, seg.part_idx, idx);
                }
                return self.locate_slot_check(
                    role,
                    ptr,
                    seg.slots[idx],
                    loc_seg,
                    seg.part_idx,
                    idx,
                );
            }
        }
        LocateOpt::OutOfBounds
    }
    #[inline(always)]
    fn insert_leaf_packed(&mut self, loc: SlotLoc, role: Role, id: u32) {
        if loc.seg == SPARSE_SEG {
            unreachable!("packed fast path never uses sparse loc");
        }
        let slot = self.slot_mut(loc);
        if *slot == 0 && id <= u32::MAX >> 2 {
            *slot = (id << 2) | (role as u32 + 1);
        } else {
            self.insert_leaf_packed_cold(loc, role, id);
        }
    }
    #[cold]
    #[inline(never)]
    fn insert_leaf_packed_cold(&mut self, loc: SlotLoc, role: Role, id: u32) {
        let ptr = self.base_of(loc.seg) + ((loc.idx as u64) << 3);
        let slot = self.slot_mut(loc);
        if *slot & 3 == 0 {
            *slot |= SLOT_OVERFLOW_BIT;
        }
        self.overflow.insert((role, ptr), id);
    }
    #[inline(always)]
    fn insert_leaf_loc(&mut self, loc: SlotLoc, role: Role, ptr: u64, id: u32) {
        if loc.seg == SPARSE_SEG {
            self.overflow.insert((role, ptr), id);
            return;
        }
        let slot = self.slot_mut(loc);
        if *slot == 0 && id <= u32::MAX >> 2 {
            *slot = (id << 2) | (role as u32 + 1);
        } else {
            self.insert_leaf_overflow_cold(loc, role, ptr, id);
        }
    }
    #[cold]
    #[inline(never)]
    fn insert_leaf_overflow_cold(&mut self, loc: SlotLoc, role: Role, ptr: u64, id: u32) {
        let slot = self.slot_mut(loc);
        if *slot & 3 == 0 {
            *slot |= SLOT_OVERFLOW_BIT;
        }
        self.overflow.insert((role, ptr), id);
    }
    #[inline(always)]
    fn mark_active_loc(&mut self, loc: SlotLoc, role: Role, ptr: u64) {
        if loc.seg == SPARSE_SEG {
            self.active_sparse.insert((role, ptr));
            return;
        }
        let slot = self.slot_mut(loc);
        if *slot == 0 {
            *slot = role_active_bit(role);
        } else {
            self.mark_active_cold(loc, role, ptr);
        }
    }
    #[cold]
    #[inline(never)]
    fn mark_active_cold(&mut self, loc: SlotLoc, role: Role, ptr: u64) {
        let old = *self.slot_mut(loc);
        if old & 3 != 0 {
            let old_role = role_from_tag(old & 3);
            let old_id = old >> 2;
            self.overflow.insert((old_role, ptr), old_id);
            *self.slot_mut(loc) = SLOT_OVERFLOW_BIT | role_active_bit(role);
        } else {
            *self.slot_mut(loc) = old | role_active_bit(role);
        }
    }
    #[inline(always)]
    fn finish_active_loc(&mut self, loc: SlotLoc, role: Role, sparse_ptr: Option<u64>, id: u32) {
        if loc.seg == SPARSE_SEG {
            let ptr = sparse_ptr.expect("sparse finish frame ptr");
            self.active_sparse.remove(&(role, ptr));
            self.overflow.insert((role, ptr), id);
            return;
        }
        let active = role_active_bit(role);
        let slot = self.slot_mut(loc);
        if *slot == active && id <= u32::MAX >> 2 {
            *slot = (id << 2) | (role as u32 + 1);
        } else {
            self.finish_active_cold(loc, role, id);
        }
    }
    #[cold]
    #[inline(never)]
    fn finish_active_cold(&mut self, loc: SlotLoc, role: Role, id: u32) {
        let ptr = self.base_of(loc.seg) + ((loc.idx as u64) << 3);
        let slot = self.slot_mut(loc);
        *slot = (*slot & !role_active_bit(role)) | SLOT_OVERFLOW_BIT;
        self.overflow.insert((role, ptr), id);
    }
}
struct Lower<'a, 'b> {
    m: &'b OleanModule<'a>,
    parts: &'b [Segment<'a>],
    max_part: usize,
    arena: &'b mut GlobalArena,
    ids: TypedIds,
    // Shared tails in compact lists expand into owned slices in the arena.
    remaining: usize,
    // Sidecar error slot for register-return (`Option<u32>`) recursive lowering,
    // eliminating 48-byte `Result<u32, KernelError>` `sret` stack frames on every recursive node.
    err: Option<KernelError>,
    work: Vec<Work>,
    finish: Vec<FinishFrame>,
    pending_const_lvls: Vec<LevelId>,
    uncached_lvls: Vec<(u64, u32)>,
    sparse_ptrs: Vec<u64>,
    skip_theorem_bodies: bool,
    demoted_theorems: Vec<NameId>,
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
            parts: &m.regions.parts,
            max_part: m.max_part,
            arena,
            ids,
            remaining: budget,
            err: None,
            work: Vec::with_capacity(64),
            finish: Vec::with_capacity(32),
            pending_const_lvls: Vec::with_capacity(8),
            uncached_lvls: Vec::with_capacity(8),
            sparse_ptrs: Vec::new(),
            skip_theorem_bodies: false,
            demoted_theorems: Vec::new(),
        }
    }
    fn new_with_scratch(
        m: &'b OleanModule<'a>,
        arena: &'b mut GlobalArena,
        ids: TypedIds,
        budget: usize,
        scratch: &mut DecodeScratch,
    ) -> Self {
        let mut work = std::mem::take(&mut scratch.work);
        work.clear();
        let mut finish = std::mem::take(&mut scratch.finish);
        finish.clear();
        let mut pending_const_lvls = std::mem::take(&mut scratch.pending_const_lvls);
        pending_const_lvls.clear();
        let mut uncached_lvls = std::mem::take(&mut scratch.uncached_lvls);
        uncached_lvls.clear();
        let mut sparse_ptrs = std::mem::take(&mut scratch.sparse_ptrs);
        sparse_ptrs.clear();
        Self {
            m,
            parts: &m.regions.parts,
            max_part: m.max_part,
            arena,
            ids,
            remaining: budget,
            err: None,
            work,
            finish,
            pending_const_lvls,
            uncached_lvls,
            sparse_ptrs,
            skip_theorem_bodies: false,
            demoted_theorems: Vec::new(),
        }
    }
    #[cfg(feature = "native-io")]
    #[inline]
    fn set_module(&mut self, m: &'b OleanModule<'a>, budget: usize) {
        if m.max_part < self.max_part {
            // Never let cached IDs from a higher layer satisfy a lower layer.
            self.ids.clear_sparse();
        }
        self.m = m;
        self.max_part = m.max_part;
        self.remaining = budget;
    }
    #[cold]
    #[inline(never)]
    fn fail(&mut self, err: KernelError) -> Option<u32> {
        self.err = Some(err);
        None
    }
    #[cold]
    #[inline(never)]
    fn fail_msg(&mut self, reason: &'static str) -> Option<u32> {
        self.err = Some(invalid(reason));
        None
    }
    #[cold]
    #[inline(never)]
    fn take_err(&mut self) -> KernelError {
        self.err
            .take()
            .unwrap_or_else(|| invalid("olean lowering error"))
    }
    fn recycle_into(mut self, scratch: &mut DecodeScratch) {
        self.ids.recycle_into(scratch);
        if self.work.capacity() <= 65_536 {
            self.work.clear();
            scratch.work = self.work;
        }
        if self.finish.capacity() <= 65_536 {
            self.finish.clear();
            scratch.finish = self.finish;
        }
        if self.pending_const_lvls.capacity() <= 4_096 {
            self.pending_const_lvls.clear();
            scratch.pending_const_lvls = self.pending_const_lvls;
        }
        if self.uncached_lvls.capacity() <= 4_096 {
            self.uncached_lvls.clear();
            scratch.uncached_lvls = self.uncached_lvls;
        }
        if self.sparse_ptrs.capacity() <= 4_096 {
            self.sparse_ptrs.clear();
            scratch.sparse_ptrs = self.sparse_ptrs;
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
    #[inline]
    fn intern_lit<const UNINTERNED: bool>(&mut self, lit_ptr: u64) -> Result<u32> {
        let (lt, lf, _) = self.m.ctor(lit_ptr)?;
        if lf.len() != 1 {
            return Err(invalid("invalid literal layout"));
        }
        let val = lf.words::<1>()?[0];
        match lt {
            0 if val & 1 != 0 => Ok(if UNINTERNED {
                self.arena.push_uninterned_nat_u64(val >> 1).0
            } else {
                self.arena.intern_nat_u64(val >> 1).0
            }),
            0 if self.m.header.format_version >= 5 => {
                let limbs = self.m.byte_array(val)?;
                match validate_v5_bignat(limbs)? {
                    Some(v) => {
                        self.charge(8)?;
                        Ok(if UNINTERNED {
                            self.arena.push_uninterned_nat_u64(v).0
                        } else {
                            self.arena.intern_nat_u64(v).0
                        })
                    }
                    None => {
                        self.charge(limbs.len())?;
                        let big = BigUint::from_bytes_le(limbs);
                        Ok(if UNINTERNED {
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
                        Ok(if UNINTERNED {
                            self.arena.push_uninterned_nat_u64(v).0
                        } else {
                            self.arena.intern_nat_u64(v).0
                        })
                    } else {
                        let big = BigUint::from_bytes_le(limbs);
                        Ok(if UNINTERNED {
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
                Ok(if UNINTERNED {
                    self.arena.push_uninterned_str(st).0
                } else {
                    self.arena.intern_str(st).0
                })
            }
            2 if self.m.header.format_version >= 5 => {
                let bytes = self.m.byte_array(val)?;
                self.charge(bytes.len())?;
                Ok(if UNINTERNED {
                    self.arena.push_uninterned_bytes(bytes).0
                } else {
                    self.arena.intern_bytes(bytes).0
                })
            }
            _ => Err(invalid("invalid literal")),
        }
    }
    #[inline(never)]
    fn intern_name_str_opt(&mut self, parent: NameId, str_ptr: u64) -> Option<u32> {
        match self.m.string_or_ascii(str_ptr) {
            Ok(OleanStr::Ascii(ascii)) => {
                if let Err(e) = self.charge(ascii.as_bytes().len()) {
                    return self.fail(e);
                }
                Some(self.arena.intern_name_ascii(parent, ascii).0)
            }
            Ok(OleanStr::Utf8(st)) => {
                if let Err(e) = self.charge(st.len()) {
                    return self.fail(e);
                }
                Some(self.arena.intern_name_str(parent, st).0)
            }
            Err(e) => self.fail(e),
        }
    }
    #[cold]
    #[inline(never)]
    fn intern_name_num_opt(&mut self, parent: NameId, nat_ptr: u64) -> Option<u32> {
        match self.m.nat(nat_ptr) {
            Ok(n) => Some(self.arena.intern_name_num(parent, n).0),
            Err(e) => self.fail(e),
        }
    }
    #[cold]
    #[inline(never)]
    fn small_boxed_opt(&mut self, p: u64) -> Option<u32> {
        match self.m.small(p) {
            Ok(v) => Some(v),
            Err(e) => self.fail(e),
        }
    }
    #[inline(always)]
    fn small_opt(&mut self, p: u64) -> Option<u32> {
        if p & 1 != 0 {
            let v = p >> 1;
            if v <= u32::MAX as u64 {
                return Some(v as u32);
            }
            return self.fail_msg("natural exceeds u32");
        }
        self.small_boxed_opt(p)
    }
    #[inline(never)]
    fn lower_lit_opt<const UNINTERNED: bool>(&mut self, lit_ptr: u64) -> Option<u32> {
        match self.intern_lit::<UNINTERNED>(lit_ptr) {
            Ok(id) => Some(id),
            Err(e) => self.fail(e),
        }
    }
    #[cold]
    #[inline(never)]
    fn ensure_iter_opt<const UNINTERNED: bool>(&mut self, role: Role, p: u64) -> Option<u32> {
        match self.ensure_uncached_iter::<UNINTERNED>(role, p) {
            Ok(id) => Some(id),
            Err(e) => self.fail(e),
        }
    }
    #[inline(always)]
    fn resolve_name_child_opt(
        &mut self,
        parent_part: usize,
        parent_word: usize,
        p: u64,
        depth: u32,
    ) -> Option<u32> {
        if p == 1 {
            return Some(0);
        }
        if p & 7 != 0 {
            return self.fail_msg(if p & 1 != 0 {
                "expected constructor"
            } else {
                "pointer does not address an aligned object in a loaded region"
            });
        }
        match self.ids.locate_or_cached(Name, p) {
            LocateOpt::Cached(id) => Some(id),
            LocateOpt::Uncached(packed) => {
                let cp = packed.part_idx();
                let cw = packed.word_idx();
                if depth > 0 && (cp < parent_part || (cp == parent_part && cw < parent_word)) {
                    self.lower_name_uncached_opt(packed, depth - 1)
                } else {
                    self.ensure_iter_opt::<false>(Name, p)
                }
            }
            LocateOpt::UncachedLarge(..) | LocateOpt::Sparse => {
                self.ensure_iter_opt::<false>(Name, p)
            }
            LocateOpt::Cycle => self.fail_msg("cycle in compact region"),
            LocateOpt::OutOfBounds => {
                self.fail_msg("pointer does not address an aligned object in a loaded region")
            }
        }
    }
    #[inline(always)]
    fn name_opt(&mut self, p: u64, depth: u32) -> Option<u32> {
        if p == 1 {
            return Some(0);
        }
        if p & 7 != 0 {
            return self.fail_msg(if p & 1 != 0 {
                "expected constructor"
            } else {
                "pointer does not address an aligned object in a loaded region"
            });
        }
        match self.ids.locate_or_cached(Name, p) {
            LocateOpt::Cached(id) => Some(id),
            LocateOpt::Uncached(packed) => {
                if packed.part_idx() > self.max_part {
                    return self
                        .fail_msg("pointer does not address an aligned object in a loaded region");
                }
                if depth > 0 {
                    self.lower_name_uncached_opt(packed, depth - 1)
                } else {
                    self.ensure_iter_opt::<false>(Name, p)
                }
            }
            LocateOpt::UncachedLarge(..) | LocateOpt::Sparse => {
                self.ensure_iter_opt::<false>(Name, p)
            }
            LocateOpt::Cycle => self.fail_msg("cycle in compact region"),
            LocateOpt::OutOfBounds => {
                self.fail_msg("pointer does not address an aligned object in a loaded region")
            }
        }
    }
    fn lower_name_uncached_opt(&mut self, packed: PackedLoc, depth: u32) -> Option<u32> {
        let part_idx = packed.part_idx();
        debug_assert!(part_idx <= self.max_part);
        let word_idx = packed.word_idx();
        let seg = &self.parts[part_idx];
        if !seg.is_valid_obj(word_idx) {
            return self.fail_msg("pointer does not address an aligned object in a loaded region");
        }
        let Some((t, f, _)) = seg.ctor_validated_opt(word_idx) else {
            return self.fail_msg("expected constructor");
        };
        let id = match t {
            1 => {
                let Some([p0, p1]) = f.words_opt::<2>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let par = self.resolve_name_child_opt(part_idx, word_idx, p0, depth)?;
                self.intern_name_str_opt(NameId(par), p1)?
            }
            2 => {
                let Some([p0, p1]) = f.words_opt::<2>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let par = self.resolve_name_child_opt(part_idx, word_idx, p0, depth)?;
                if p1 & 1 != 0 {
                    self.arena.intern_name_num(NameId(par), p1 >> 1).0
                } else {
                    self.intern_name_num_opt(NameId(par), p1)?
                }
            }
            _ => {
                return self.fail_msg("unsupported name, universe or expression constructor");
            }
        };
        self.ids.insert_leaf_packed(packed.slot_loc(), Name, id);
        Some(id)
    }
    #[inline(always)]
    fn resolve_level_child_opt(
        &mut self,
        parent_part: usize,
        parent_word: usize,
        p: u64,
        depth: u32,
    ) -> Option<u32> {
        if p == 1 {
            return Some(0);
        }
        if p & 7 != 0 {
            return self.fail_msg(if p & 1 != 0 {
                "expected constructor"
            } else {
                "pointer does not address an aligned object in a loaded region"
            });
        }
        match self.ids.locate_or_cached(Level, p) {
            LocateOpt::Cached(id) => Some(id),
            LocateOpt::Uncached(packed) => {
                let cp = packed.part_idx();
                let cw = packed.word_idx();
                if depth > 0 && (cp < parent_part || (cp == parent_part && cw < parent_word)) {
                    self.lower_level_uncached_opt(packed, depth - 1)
                } else {
                    self.ensure_iter_opt::<false>(Level, p)
                }
            }
            LocateOpt::UncachedLarge(..) | LocateOpt::Sparse => {
                self.ensure_iter_opt::<false>(Level, p)
            }
            LocateOpt::Cycle => self.fail_msg("cycle in compact region"),
            LocateOpt::OutOfBounds => {
                self.fail_msg("pointer does not address an aligned object in a loaded region")
            }
        }
    }
    #[inline(always)]
    fn level_opt(&mut self, p: u64, depth: u32) -> Option<u32> {
        if p == 1 {
            return Some(0);
        }
        if p & 7 != 0 {
            return self.fail_msg(if p & 1 != 0 {
                "expected constructor"
            } else {
                "pointer does not address an aligned object in a loaded region"
            });
        }
        match self.ids.locate_or_cached(Level, p) {
            LocateOpt::Cached(id) => Some(id),
            LocateOpt::Uncached(packed) => {
                if packed.part_idx() > self.max_part {
                    return self
                        .fail_msg("pointer does not address an aligned object in a loaded region");
                }
                if depth > 0 {
                    self.lower_level_uncached_opt(packed, depth - 1)
                } else {
                    self.ensure_iter_opt::<false>(Level, p)
                }
            }
            LocateOpt::UncachedLarge(..) | LocateOpt::Sparse => {
                self.ensure_iter_opt::<false>(Level, p)
            }
            LocateOpt::Cycle => self.fail_msg("cycle in compact region"),
            LocateOpt::OutOfBounds => {
                self.fail_msg("pointer does not address an aligned object in a loaded region")
            }
        }
    }
    fn lower_level_uncached_opt(&mut self, packed: PackedLoc, depth: u32) -> Option<u32> {
        let part_idx = packed.part_idx();
        debug_assert!(part_idx <= self.max_part);
        let word_idx = packed.word_idx();
        let seg = &self.parts[part_idx];
        if !seg.is_valid_obj(word_idx) {
            return self.fail_msg("pointer does not address an aligned object in a loaded region");
        }
        let Some((t, f, _)) = seg.ctor_validated_opt(word_idx) else {
            return self.fail_msg("expected constructor");
        };
        let id = match t {
            0 => {
                if f.words_opt::<0>().is_none() {
                    return self.fail_msg("invalid typed constructor arity");
                }
                0
            }
            1 => {
                let Some([p0]) = f.words_opt::<1>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let u = self.resolve_level_child_opt(part_idx, word_idx, p0, depth)?;
                self.arena.intern_level(LevelNode::Succ(LevelId(u))).0
            }
            2 | 3 => {
                let Some([p0, p1]) = f.words_opt::<2>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let u = self.resolve_level_child_opt(part_idx, word_idx, p0, depth)?;
                let v = self.resolve_level_child_opt(part_idx, word_idx, p1, depth)?;
                let node = if t == 2 {
                    LevelNode::Max(LevelId(u), LevelId(v))
                } else {
                    LevelNode::IMax(LevelId(u), LevelId(v))
                };
                self.arena.intern_level(node).0
            }
            4 => {
                let Some([p0]) = f.words_opt::<1>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let n = self.name_opt(p0, depth)?;
                self.arena.intern_level(LevelNode::Param(NameId(n))).0
            }
            _ => {
                return self.fail_msg("unsupported name, universe or expression constructor");
            }
        };
        self.ids.insert_leaf_packed(packed.slot_loc(), Level, id);
        Some(id)
    }
    #[inline(never)]
    fn lower_const_lvls_opt<const UNINTERNED: bool>(
        &mut self,
        n: NameId,
        lvls_ptr: u64,
        depth: u32,
    ) -> Option<u32> {
        let mut small = [LevelId(0); 8];
        let mut len = 0usize;
        let mut spill = Vec::new();
        let mut q = lvls_ptr;
        let mut tortoise = 1u64;
        let mut power = 16usize;
        let mut steps = 0usize;
        while q != 1 {
            if q == tortoise {
                return self.fail_msg("cycle in compact region");
            }
            if steps == power {
                tortoise = q;
                power = power.saturating_mul(2);
                steps = 0;
            }
            steps += 1;
            if let Err(e) = self.charge(8) {
                return self.fail(e);
            }
            let (lf, _) = match self.m.record(q, 1, 2) {
                Ok(v) => v,
                Err(e) => return self.fail(e),
            };
            let Some([head, tail]) = lf.words_opt::<2>() else {
                return self.fail_msg("invalid typed constructor arity");
            };
            let lid = LevelId(self.level_opt(head, depth)?);
            if spill.is_empty() && len < 8 {
                small[len] = lid;
                len += 1;
            } else {
                if spill.is_empty() {
                    spill.extend_from_slice(&small[..len]);
                }
                spill.push(lid);
            }
            q = tail;
        }
        let lvls = if spill.is_empty() {
            &small[..len]
        } else {
            &spill
        };
        Some(push_const::<UNINTERNED>(self.arena, n, lvls))
    }
    #[inline(always)]
    fn resolve_expr_child_opt<const UNINTERNED: bool>(
        &mut self,
        parent_part: usize,
        parent_word: usize,
        p: u64,
        depth: u32,
    ) -> Option<u32> {
        if p & 7 != 0 {
            return self.fail_msg(if p & 1 != 0 {
                "expected constructor"
            } else {
                "pointer does not address an aligned object in a loaded region"
            });
        }
        match self.ids.locate_or_cached(Expr, p) {
            LocateOpt::Cached(id) => Some(id),
            LocateOpt::Uncached(packed) => {
                let cp = packed.part_idx();
                let cw = packed.word_idx();
                if depth > 0 && (cp < parent_part || (cp == parent_part && cw < parent_word)) {
                    self.lower_expr_uncached_opt::<UNINTERNED>(packed, depth - 1)
                } else {
                    self.ensure_iter_opt::<UNINTERNED>(Expr, p)
                }
            }
            LocateOpt::UncachedLarge(..) | LocateOpt::Sparse => {
                self.ensure_iter_opt::<UNINTERNED>(Expr, p)
            }
            LocateOpt::Cycle => self.fail_msg("cycle in compact region"),
            LocateOpt::OutOfBounds => {
                self.fail_msg("pointer does not address an aligned object in a loaded region")
            }
        }
    }
    fn lower_expr_uncached_opt<const UNINTERNED: bool>(
        &mut self,
        packed: PackedLoc,
        depth: u32,
    ) -> Option<u32> {
        let part_idx = packed.part_idx();
        debug_assert!(part_idx <= self.max_part);
        let word_idx = packed.word_idx();
        let seg = &self.parts[part_idx];
        if !seg.is_valid_obj(word_idx) {
            return self.fail_msg("pointer does not address an aligned object in a loaded region");
        }
        let Some((t, f, s)) = seg.ctor_validated_opt(word_idx) else {
            return self.fail_msg("expected constructor");
        };
        let id = match t {
            5 => {
                let Some([p0, p1]) = f.words_opt::<2>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let a = self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p0, depth)?;
                let b = self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p1, depth)?;
                push_app::<UNINTERNED>(self.arena, ExprId(a), ExprId(b))
            }
            0 => {
                let Some([idx_ptr]) = f.words_opt::<1>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let idx = self.small_opt(idx_ptr)?;
                push_bvar::<UNINTERNED>(self.arena, idx)
            }
            4 => {
                let Some([name_ptr, lvls_ptr]) = f.words_opt::<2>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let n = NameId(self.name_opt(name_ptr, depth)?);
                if lvls_ptr == 1 {
                    push_const::<UNINTERNED>(self.arena, n, &[])
                } else {
                    self.lower_const_lvls_opt::<UNINTERNED>(n, lvls_ptr, depth)?
                }
            }
            6 | 7 => {
                let Some([p0, p1, p2]) = f.words_opt::<3>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let Some(&info_byte) = s.get(8) else {
                    return self.fail_msg("missing scalar field");
                };
                if info_byte > 3 {
                    return self.fail_msg("invalid binder info");
                }
                let info = binder_info_from_byte(info_byte);
                let n = NameId(self.name_opt(p0, depth)?);
                let ty =
                    self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p1, depth)?;
                let body =
                    self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p2, depth)?;
                if t == 6 {
                    push_lam::<UNINTERNED>(self.arena, n, ExprId(ty), ExprId(body), info)
                } else {
                    push_forall::<UNINTERNED>(self.arena, n, ExprId(ty), ExprId(body), info)
                }
            }
            3 => {
                let Some([p0]) = f.words_opt::<1>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let u = self.level_opt(p0, depth)?;
                push_sort::<UNINTERNED>(self.arena, LevelId(u))
            }
            8 => {
                let Some([p0, p1, p2, p3]) = f.words_opt::<4>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let nd = match s.get(8).copied() {
                    Some(0) => false,
                    Some(1) => true,
                    Some(_) => return self.fail_msg("invalid boolean"),
                    None => return self.fail_msg("missing scalar field"),
                };
                let n = NameId(self.name_opt(p0, depth)?);
                let ty =
                    self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p1, depth)?;
                let val =
                    self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p2, depth)?;
                let body =
                    self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p3, depth)?;
                push_let::<UNINTERNED>(self.arena, n, ExprId(ty), ExprId(val), ExprId(body), nd)
            }
            9 => {
                let Some([lit_ptr]) = f.words_opt::<1>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                self.lower_lit_opt::<UNINTERNED>(lit_ptr)?
            }
            10 => {
                let Some([_mdata, p1]) = f.words_opt::<2>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let inner =
                    self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p1, depth)?;
                push_mdata::<UNINTERNED>(self.arena, ExprId(inner))
            }
            11 => {
                let Some([p0, idx_ptr, p2]) = f.words_opt::<3>() else {
                    return self.fail_msg("invalid typed constructor arity");
                };
                let idx = self.small_opt(idx_ptr)?;
                let n = NameId(self.name_opt(p0, depth)?);
                let e = self.resolve_expr_child_opt::<UNINTERNED>(part_idx, word_idx, p2, depth)?;
                push_proj::<UNINTERNED>(self.arena, n, idx, ExprId(e))
            }
            _ => {
                return self.fail_msg("unsupported name, universe or expression constructor");
            }
        };
        self.ids.insert_leaf_packed(packed.slot_loc(), Expr, id);
        Some(id)
    }
    #[cold]
    #[inline(never)]
    fn ensure_uncached_iter<const UNINTERNED: bool>(
        &mut self,
        role: Role,
        ptr: u64,
    ) -> Result<u32> {
        self.work.clear();
        self.finish.clear();
        self.pending_const_lvls.clear();
        self.sparse_ptrs.clear();
        self.work.push(Work::visit_root(role, ptr));
        let mut root_id = 0u32;

        while let Some(work) = self.work.pop() {
            if work.meta != WORK_FINISH {
                let r = role_from_bits(work.meta & 3);
                let dst_kind = work.meta >> 2;
                let dst_idx = work.dst_idx;
                let p = work.ptr;

                let (loc, t, f, s) = if self.ids.sparse_mode {
                    if let Some(cached_id) = self.ids.get(r, p) {
                        write_back(
                            &mut self.finish,
                            &mut self.pending_const_lvls,
                            &mut root_id,
                            dst_idx,
                            dst_kind,
                            cached_id,
                        );
                        continue;
                    }
                    if self.ids.active_sparse.contains(&(r, p)) {
                        return Err(invalid("cycle in compact region"));
                    }
                    let (t, f, s) = self.m.ctor(p)?;
                    (SlotLoc::SPARSE, t, f, s)
                } else {
                    if p & 7 != 0 {
                        if p == 1 && r != Expr {
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                0,
                            );
                            continue;
                        }
                        return Err(if p & 1 != 0 {
                            invalid("expected constructor")
                        } else {
                            invalid("pointer does not address an aligned object in a loaded region")
                        });
                    }
                    let (loc, part_idx, word_idx) = match self.ids.locate_or_cached(r, p) {
                        LocateOpt::Cached(cached_id) => {
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                cached_id,
                            );
                            continue;
                        }
                        LocateOpt::Uncached(packed) => {
                            (packed.slot_loc(), packed.part_idx(), packed.word_idx())
                        }
                        LocateOpt::UncachedLarge(loc, part_idx, word_idx) => {
                            (loc, part_idx, word_idx)
                        }
                        LocateOpt::Sparse => unreachable!("non-sparse mode"),
                        LocateOpt::Cycle => return Err(invalid("cycle in compact region")),
                        LocateOpt::OutOfBounds => {
                            return Err(invalid(
                                "pointer does not address an aligned object in a loaded region",
                            ))
                        }
                    };
                    if part_idx > self.max_part {
                        return Err(invalid(
                            "pointer does not address an aligned object in a loaded region",
                        ));
                    }
                    let seg = &self.m.regions.parts[part_idx];
                    if !seg.is_valid_obj(word_idx) {
                        return Err(invalid(
                            "pointer does not address an aligned object in a loaded region",
                        ));
                    }
                    let (t, f, s) = seg.ctor_validated(word_idx)?;
                    (loc, t, f, s)
                };

                match (r, t) {
                    (Expr, 5) => {
                        let [p0, p1] = f.words::<2>()?;
                        match (self.ids.get(Expr, p0), self.ids.get(Expr, p1)) {
                            (Some(a), Some(b)) => {
                                let id = push_app::<UNINTERNED>(self.arena, ExprId(a), ExprId(b));
                                self.ids.insert_leaf_loc(loc, Expr, p, id);
                                write_back(
                                    &mut self.finish,
                                    &mut self.pending_const_lvls,
                                    &mut root_id,
                                    dst_idx,
                                    dst_kind,
                                    id,
                                );
                            }
                            (id0, id1) => {
                                self.ids.mark_active_loc(loc, Expr, p);
                                if loc.seg == SPARSE_SEG {
                                    self.sparse_ptrs.push(p);
                                }
                                let fi = self.finish.len() as u32;
                                self.finish.push(FinishFrame::new(
                                    loc,
                                    FinishKind::ExprApp,
                                    dst_idx,
                                    dst_kind,
                                    0,
                                    [id0.unwrap_or(0), id1.unwrap_or(0), 0, 0],
                                ));
                                self.work.push(Work::finish());
                                if id0.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p0, fi, 0));
                                }
                                if id1.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p1, fi, 1));
                                }
                            }
                        }
                    }
                    (Expr, 0) => {
                        let [idx_ptr] = f.words::<1>()?;
                        let idx = self.m.small(idx_ptr)?;
                        let id = push_bvar::<UNINTERNED>(self.arena, idx);
                        self.ids.insert_leaf_loc(loc, Expr, p, id);
                        write_back(
                            &mut self.finish,
                            &mut self.pending_const_lvls,
                            &mut root_id,
                            dst_idx,
                            dst_kind,
                            id,
                        );
                    }
                    (Expr, 4) => {
                        let [name_ptr, lvls_ptr] = f.words::<2>()?;
                        let name_id = self.ids.get(Name, name_ptr);
                        if lvls_ptr == 1 {
                            if let Some(n) = name_id {
                                let id = push_const::<UNINTERNED>(self.arena, NameId(n), &[]);
                                self.ids.insert_leaf_loc(loc, Expr, p, id);
                                write_back(
                                    &mut self.finish,
                                    &mut self.pending_const_lvls,
                                    &mut root_id,
                                    dst_idx,
                                    dst_kind,
                                    id,
                                );
                            } else {
                                self.ids.mark_active_loc(loc, Expr, p);
                                if loc.seg == SPARSE_SEG {
                                    self.sparse_ptrs.push(p);
                                }
                                let fi = self.finish.len() as u32;
                                self.finish.push(FinishFrame::new(
                                    loc,
                                    FinishKind::ExprConstEmpty,
                                    dst_idx,
                                    dst_kind,
                                    0,
                                    [0; 4],
                                ));
                                self.work.push(Work::finish());
                                self.work.push(Work::visit_kid(Name, name_ptr, fi, 0));
                            }
                        } else {
                            let lvls_start = self.pending_const_lvls.len();
                            self.uncached_lvls.clear();
                            let mut q = lvls_ptr;
                            let mut tortoise = 1u64;
                            let mut power = 16usize;
                            let mut steps = 0usize;
                            while q != 1 {
                                if q == tortoise {
                                    return Err(invalid("cycle in compact region"));
                                }
                                if steps == power {
                                    tortoise = q;
                                    power = power.saturating_mul(2);
                                    steps = 0;
                                }
                                steps += 1;
                                self.charge(8)?;
                                let (lf, _) = self.m.record(q, 1, 2)?;
                                let [head, tail] = lf.words::<2>()?;
                                if let Some(lid) = self.ids.get(Level, head) {
                                    self.pending_const_lvls.push(LevelId(lid));
                                } else {
                                    let slot_idx = u32::try_from(self.pending_const_lvls.len())
                                        .map_err(|_| invalid("size overflow"))?;
                                    self.pending_const_lvls.push(LevelId(0));
                                    self.uncached_lvls.push((head, slot_idx));
                                }
                                q = tail;
                            }
                            if let Some(n) = name_id {
                                if self.uncached_lvls.is_empty() {
                                    let id = push_const::<UNINTERNED>(
                                        self.arena,
                                        NameId(n),
                                        &self.pending_const_lvls[lvls_start..],
                                    );
                                    self.pending_const_lvls.truncate(lvls_start);
                                    self.ids.insert_leaf_loc(loc, Expr, p, id);
                                    write_back(
                                        &mut self.finish,
                                        &mut self.pending_const_lvls,
                                        &mut root_id,
                                        dst_idx,
                                        dst_kind,
                                        id,
                                    );
                                    continue;
                                }
                            }
                            let lvls_len =
                                u32::try_from(self.pending_const_lvls.len() - lvls_start)
                                    .map_err(|_| invalid("size overflow"))?;
                            let lvls_start_u32 =
                                u32::try_from(lvls_start).map_err(|_| invalid("size overflow"))?;
                            self.ids.mark_active_loc(loc, Expr, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::ExprConstLvls,
                                dst_idx,
                                dst_kind,
                                0,
                                [name_id.unwrap_or(0), lvls_len, lvls_start_u32, 0],
                            ));
                            self.work.push(Work::finish());
                            if name_id.is_none() {
                                self.work.push(Work::visit_kid(Name, name_ptr, fi, 0));
                            }
                            for &(lp, slot_idx) in &self.uncached_lvls {
                                self.work.push(Work::visit_const_lvl(lp, slot_idx));
                            }
                        }
                    }
                    (Expr, 6 | 7) => {
                        let [p0, p1, p2] = f.words::<3>()?;
                        let info_byte = byte(s, 8)?;
                        if info_byte > 3 {
                            return Err(invalid("invalid binder info"));
                        }
                        match (
                            self.ids.get(Name, p0),
                            self.ids.get(Expr, p1),
                            self.ids.get(Expr, p2),
                        ) {
                            (Some(n), Some(ty), Some(body)) => {
                                let info = binder_info_from_byte(info_byte);
                                let id = if t == 6 {
                                    push_lam::<UNINTERNED>(
                                        self.arena,
                                        NameId(n),
                                        ExprId(ty),
                                        ExprId(body),
                                        info,
                                    )
                                } else {
                                    push_forall::<UNINTERNED>(
                                        self.arena,
                                        NameId(n),
                                        ExprId(ty),
                                        ExprId(body),
                                        info,
                                    )
                                };
                                self.ids.insert_leaf_loc(loc, Expr, p, id);
                                write_back(
                                    &mut self.finish,
                                    &mut self.pending_const_lvls,
                                    &mut root_id,
                                    dst_idx,
                                    dst_kind,
                                    id,
                                );
                            }
                            (id0, id1, id2) => {
                                self.ids.mark_active_loc(loc, Expr, p);
                                if loc.seg == SPARSE_SEG {
                                    self.sparse_ptrs.push(p);
                                }
                                let fi = self.finish.len() as u32;
                                self.finish.push(FinishFrame::new(
                                    loc,
                                    if t == 6 {
                                        FinishKind::ExprLam
                                    } else {
                                        FinishKind::ExprForall
                                    },
                                    dst_idx,
                                    dst_kind,
                                    info_byte,
                                    [id0.unwrap_or(0), id1.unwrap_or(0), id2.unwrap_or(0), 0],
                                ));
                                self.work.push(Work::finish());
                                if id0.is_none() {
                                    self.work.push(Work::visit_kid(Name, p0, fi, 0));
                                }
                                if id1.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p1, fi, 1));
                                }
                                if id2.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p2, fi, 2));
                                }
                            }
                        }
                    }
                    (Expr, 3) => {
                        let [p0] = f.words::<1>()?;
                        if let Some(u) = self.ids.get(Level, p0) {
                            let id = push_sort::<UNINTERNED>(self.arena, LevelId(u));
                            self.ids.insert_leaf_loc(loc, Expr, p, id);
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                id,
                            );
                        } else {
                            self.ids.mark_active_loc(loc, Expr, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::ExprSort,
                                dst_idx,
                                dst_kind,
                                0,
                                [0; 4],
                            ));
                            self.work.push(Work::finish());
                            self.work.push(Work::visit_kid(Level, p0, fi, 0));
                        }
                    }
                    (Expr, 8) => {
                        let [p0, p1, p2, p3] = f.words::<4>()?;
                        let nd = flag(s, 8)?;
                        match (
                            self.ids.get(Name, p0),
                            self.ids.get(Expr, p1),
                            self.ids.get(Expr, p2),
                            self.ids.get(Expr, p3),
                        ) {
                            (Some(n), Some(ty), Some(val), Some(body)) => {
                                let id = push_let::<UNINTERNED>(
                                    self.arena,
                                    NameId(n),
                                    ExprId(ty),
                                    ExprId(val),
                                    ExprId(body),
                                    nd,
                                );
                                self.ids.insert_leaf_loc(loc, Expr, p, id);
                                write_back(
                                    &mut self.finish,
                                    &mut self.pending_const_lvls,
                                    &mut root_id,
                                    dst_idx,
                                    dst_kind,
                                    id,
                                );
                            }
                            (id0, id1, id2, id3) => {
                                self.ids.mark_active_loc(loc, Expr, p);
                                if loc.seg == SPARSE_SEG {
                                    self.sparse_ptrs.push(p);
                                }
                                let fi = self.finish.len() as u32;
                                self.finish.push(FinishFrame::new(
                                    loc,
                                    FinishKind::ExprLet,
                                    dst_idx,
                                    dst_kind,
                                    u8::from(nd),
                                    [
                                        id0.unwrap_or(0),
                                        id1.unwrap_or(0),
                                        id2.unwrap_or(0),
                                        id3.unwrap_or(0),
                                    ],
                                ));
                                self.work.push(Work::finish());
                                if id0.is_none() {
                                    self.work.push(Work::visit_kid(Name, p0, fi, 0));
                                }
                                if id1.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p1, fi, 1));
                                }
                                if id2.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p2, fi, 2));
                                }
                                if id3.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p3, fi, 3));
                                }
                            }
                        }
                    }
                    (Expr, 9) => {
                        let [lit_ptr] = f.words::<1>()?;
                        let id = self.intern_lit::<UNINTERNED>(lit_ptr)?;
                        self.ids.insert_leaf_loc(loc, Expr, p, id);
                        write_back(
                            &mut self.finish,
                            &mut self.pending_const_lvls,
                            &mut root_id,
                            dst_idx,
                            dst_kind,
                            id,
                        );
                    }
                    (Expr, 10) => {
                        let [_mdata, p1] = f.words::<2>()?;
                        if let Some(inner) = self.ids.get(Expr, p1) {
                            let id = push_mdata::<UNINTERNED>(self.arena, ExprId(inner));
                            self.ids.insert_leaf_loc(loc, Expr, p, id);
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                id,
                            );
                        } else {
                            self.ids.mark_active_loc(loc, Expr, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::ExprMData,
                                dst_idx,
                                dst_kind,
                                0,
                                [0; 4],
                            ));
                            self.work.push(Work::finish());
                            self.work.push(Work::visit_kid(Expr, p1, fi, 0));
                        }
                    }
                    (Expr, 11) => {
                        let [p0, idx_ptr, p2] = f.words::<3>()?;
                        let idx = self.m.small(idx_ptr)?;
                        match (self.ids.get(Name, p0), self.ids.get(Expr, p2)) {
                            (Some(n), Some(e)) => {
                                let id =
                                    push_proj::<UNINTERNED>(self.arena, NameId(n), idx, ExprId(e));
                                self.ids.insert_leaf_loc(loc, Expr, p, id);
                                write_back(
                                    &mut self.finish,
                                    &mut self.pending_const_lvls,
                                    &mut root_id,
                                    dst_idx,
                                    dst_kind,
                                    id,
                                );
                            }
                            (id0, id2) => {
                                self.ids.mark_active_loc(loc, Expr, p);
                                if loc.seg == SPARSE_SEG {
                                    self.sparse_ptrs.push(p);
                                }
                                let fi = self.finish.len() as u32;
                                self.finish.push(FinishFrame::new(
                                    loc,
                                    FinishKind::ExprProj,
                                    dst_idx,
                                    dst_kind,
                                    0,
                                    [id0.unwrap_or(0), idx, id2.unwrap_or(0), 0],
                                ));
                                self.work.push(Work::finish());
                                if id0.is_none() {
                                    self.work.push(Work::visit_kid(Name, p0, fi, 0));
                                }
                                if id2.is_none() {
                                    self.work.push(Work::visit_kid(Expr, p2, fi, 2));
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
                            self.ids.insert_leaf_loc(loc, Name, p, id);
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                id,
                            );
                        } else {
                            self.ids.mark_active_loc(loc, Name, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::NameStr,
                                dst_idx,
                                dst_kind,
                                0,
                                [0, p1 as u32, (p1 >> 32) as u32, 0],
                            ));
                            self.work.push(Work::finish());
                            self.work.push(Work::visit_kid(Name, p0, fi, 0));
                        }
                    }
                    (Name, 2) => {
                        let [p0, p1] = f.words::<2>()?;
                        if let Some(parent) = self.ids.get(Name, p0) {
                            let id = self
                                .arena
                                .intern_name_num(NameId(parent), self.m.nat(p1)?)
                                .0;
                            self.ids.insert_leaf_loc(loc, Name, p, id);
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                id,
                            );
                        } else {
                            self.ids.mark_active_loc(loc, Name, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::NameNum,
                                dst_idx,
                                dst_kind,
                                0,
                                [0, p1 as u32, (p1 >> 32) as u32, 0],
                            ));
                            self.work.push(Work::finish());
                            self.work.push(Work::visit_kid(Name, p0, fi, 0));
                        }
                    }
                    (Level, 0) => {
                        let [] = f.words::<0>()?;
                        self.ids.insert_leaf_loc(loc, Level, p, 0);
                        write_back(
                            &mut self.finish,
                            &mut self.pending_const_lvls,
                            &mut root_id,
                            dst_idx,
                            dst_kind,
                            0,
                        );
                    }
                    (Level, 1) => {
                        let [p0] = f.words::<1>()?;
                        if let Some(u) = self.ids.get(Level, p0) {
                            let id = self.arena.intern_level(LevelNode::Succ(LevelId(u))).0;
                            self.ids.insert_leaf_loc(loc, Level, p, id);
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                id,
                            );
                        } else {
                            self.ids.mark_active_loc(loc, Level, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::LevelSucc,
                                dst_idx,
                                dst_kind,
                                0,
                                [0; 4],
                            ));
                            self.work.push(Work::finish());
                            self.work.push(Work::visit_kid(Level, p0, fi, 0));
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
                                self.ids.insert_leaf_loc(loc, Level, p, id);
                                write_back(
                                    &mut self.finish,
                                    &mut self.pending_const_lvls,
                                    &mut root_id,
                                    dst_idx,
                                    dst_kind,
                                    id,
                                );
                            }
                            (id0, id1) => {
                                self.ids.mark_active_loc(loc, Level, p);
                                if loc.seg == SPARSE_SEG {
                                    self.sparse_ptrs.push(p);
                                }
                                let fi = self.finish.len() as u32;
                                self.finish.push(FinishFrame::new(
                                    loc,
                                    if t == 2 {
                                        FinishKind::LevelMax
                                    } else {
                                        FinishKind::LevelIMax
                                    },
                                    dst_idx,
                                    dst_kind,
                                    0,
                                    [id0.unwrap_or(0), id1.unwrap_or(0), 0, 0],
                                ));
                                self.work.push(Work::finish());
                                if id0.is_none() {
                                    self.work.push(Work::visit_kid(Level, p0, fi, 0));
                                }
                                if id1.is_none() {
                                    self.work.push(Work::visit_kid(Level, p1, fi, 1));
                                }
                            }
                        }
                    }
                    (Level, 4) => {
                        let [p0] = f.words::<1>()?;
                        if let Some(n) = self.ids.get(Name, p0) {
                            let id = self.arena.intern_level(LevelNode::Param(NameId(n))).0;
                            self.ids.insert_leaf_loc(loc, Level, p, id);
                            write_back(
                                &mut self.finish,
                                &mut self.pending_const_lvls,
                                &mut root_id,
                                dst_idx,
                                dst_kind,
                                id,
                            );
                        } else {
                            self.ids.mark_active_loc(loc, Level, p);
                            if loc.seg == SPARSE_SEG {
                                self.sparse_ptrs.push(p);
                            }
                            let fi = self.finish.len() as u32;
                            self.finish.push(FinishFrame::new(
                                loc,
                                FinishKind::LevelParam,
                                dst_idx,
                                dst_kind,
                                0,
                                [0; 4],
                            ));
                            self.work.push(Work::finish());
                            self.work.push(Work::visit_kid(Name, p0, fi, 0));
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

            // Finish frame: all typed children are already resolved in `ff.kids` (or `pending_const_lvls`)
            // — zero segment re-decoding and zero `TypedIds` re-probing!
            let Some(ff) = self.finish.pop() else {
                return Err(invalid("unexpected finish frame"));
            };
            let loc = SlotLoc {
                seg: ff.seg_idx,
                idx: ff.word_idx,
            };
            let dst_kind = ff.extra_dst & 0x0f;
            let extra = ff.extra_dst >> 4;
            let id = match ff.kind {
                FinishKind::ExprApp => {
                    push_app::<UNINTERNED>(self.arena, ExprId(ff.kids[0]), ExprId(ff.kids[1]))
                }
                FinishKind::ExprConstEmpty => {
                    push_const::<UNINTERNED>(self.arena, NameId(ff.kids[0]), &[])
                }
                FinishKind::ExprConstLvls => {
                    let start = ff.kids[2] as usize;
                    let len = ff.kids[1] as usize;
                    let id = push_const::<UNINTERNED>(
                        self.arena,
                        NameId(ff.kids[0]),
                        &self.pending_const_lvls[start..start + len],
                    );
                    self.pending_const_lvls.truncate(start);
                    id
                }
                FinishKind::ExprLam => push_lam::<UNINTERNED>(
                    self.arena,
                    NameId(ff.kids[0]),
                    ExprId(ff.kids[1]),
                    ExprId(ff.kids[2]),
                    binder_info_from_byte(extra),
                ),
                FinishKind::ExprForall => push_forall::<UNINTERNED>(
                    self.arena,
                    NameId(ff.kids[0]),
                    ExprId(ff.kids[1]),
                    ExprId(ff.kids[2]),
                    binder_info_from_byte(extra),
                ),
                FinishKind::ExprSort => push_sort::<UNINTERNED>(self.arena, LevelId(ff.kids[0])),
                FinishKind::ExprLet => push_let::<UNINTERNED>(
                    self.arena,
                    NameId(ff.kids[0]),
                    ExprId(ff.kids[1]),
                    ExprId(ff.kids[2]),
                    ExprId(ff.kids[3]),
                    extra != 0,
                ),
                FinishKind::ExprMData => push_mdata::<UNINTERNED>(self.arena, ExprId(ff.kids[0])),
                FinishKind::ExprProj => push_proj::<UNINTERNED>(
                    self.arena,
                    NameId(ff.kids[0]),
                    ff.kids[1],
                    ExprId(ff.kids[2]),
                ),
                FinishKind::NameStr => {
                    let p1 = (ff.kids[1] as u64) | ((ff.kids[2] as u64) << 32);
                    let parent = NameId(ff.kids[0]);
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
                FinishKind::NameNum => {
                    let p1 = (ff.kids[1] as u64) | ((ff.kids[2] as u64) << 32);
                    self.arena
                        .intern_name_num(NameId(ff.kids[0]), self.m.nat(p1)?)
                        .0
                }
                FinishKind::LevelSucc => {
                    self.arena
                        .intern_level(LevelNode::Succ(LevelId(ff.kids[0])))
                        .0
                }
                FinishKind::LevelMax => {
                    self.arena
                        .intern_level(LevelNode::Max(LevelId(ff.kids[0]), LevelId(ff.kids[1])))
                        .0
                }
                FinishKind::LevelIMax => {
                    self.arena
                        .intern_level(LevelNode::IMax(LevelId(ff.kids[0]), LevelId(ff.kids[1])))
                        .0
                }
                FinishKind::LevelParam => {
                    self.arena
                        .intern_level(LevelNode::Param(NameId(ff.kids[0])))
                        .0
                }
            };
            let sparse_ptr = if loc.seg == SPARSE_SEG {
                self.sparse_ptrs.pop()
            } else {
                None
            };
            self.ids
                .finish_active_loc(loc, ff.kind.role(), sparse_ptr, id);
            write_back(
                &mut self.finish,
                &mut self.pending_const_lvls,
                &mut root_id,
                ff.dst_idx,
                dst_kind,
                id,
            );
        }
        Ok(root_id)
    }
    #[inline(always)]
    fn name(&mut self, p: u64) -> Result<NameId> {
        match self.name_opt(p, MAX_LOWER_REC_DEPTH) {
            Some(id) => Ok(NameId(id)),
            None => Err(self.take_err()),
        }
    }
    #[inline(always)]
    fn expr(&mut self, p: u64) -> Result<ExprId> {
        if p & 7 != 0 {
            return Err(if p & 1 != 0 {
                invalid("expected constructor")
            } else {
                invalid("pointer does not address an aligned object in a loaded region")
            });
        }
        match self.ids.locate_or_cached(Expr, p) {
            LocateOpt::Cached(id) => Ok(ExprId(id)),
            LocateOpt::Uncached(packed) => {
                if packed.part_idx() > self.max_part {
                    return Err(invalid(
                        "pointer does not address an aligned object in a loaded region",
                    ));
                }
                let res = if self.arena.is_uninterned_exprs() {
                    self.lower_expr_uncached_opt::<true>(packed, MAX_LOWER_REC_DEPTH - 1)
                } else {
                    self.lower_expr_uncached_opt::<false>(packed, MAX_LOWER_REC_DEPTH - 1)
                };
                match res {
                    Some(id) => Ok(ExprId(id)),
                    None => Err(self.take_err()),
                }
            }
            LocateOpt::UncachedLarge(..) | LocateOpt::Sparse => {
                if self.arena.is_uninterned_exprs() {
                    self.ensure_uncached_iter::<true>(Expr, p).map(ExprId)
                } else {
                    self.ensure_uncached_iter::<false>(Expr, p).map(ExprId)
                }
            }
            LocateOpt::Cycle => Err(invalid("cycle in compact region")),
            LocateOpt::OutOfBounds => Err(invalid(
                "pointer does not address an aligned object in a loaded region",
            )),
        }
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
        let mut tortoise = p;
        let mut power = 16usize;
        let mut steps = 0usize;
        p = next;
        while p != 1 {
            if p == tortoise {
                return Err(invalid("cycle in compact region"));
            }
            if steps == power {
                tortoise = p;
                power = power.saturating_mul(2);
                steps = 0;
            }
            steps += 1;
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
            2 => {
                if self.skip_theorem_bodies {
                    self.demoted_theorems.push(name);
                    Decl::Axiom {
                        name,
                        level_params,
                        ty,
                        is_unsafe: false,
                    }
                } else {
                    Decl::Theorem {
                        name,
                        level_params,
                        ty,
                        val: self.expr(f.at(1)?)?,
                        all: self.names(f.at(2)?)?,
                    }
                }
            }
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
                let mut tortoise = 1u64;
                let mut power = 16usize;
                let mut steps = 0usize;
                while rp != 1 {
                    if rp == tortoise {
                        return Err(invalid("cycle in compact region"));
                    }
                    if steps == power {
                        tortoise = rp;
                        power = power.saturating_mul(2);
                        steps = 0;
                    }
                    steps += 1;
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
    load_olean_into_arena_with_options(bytes, arena, scratch, false).map(|(sum, _)| sum)
}

pub(super) fn load_olean_into_arena_with_options(
    bytes: &[u8],
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
    skip_theorem_bodies: bool,
) -> Result<(OleanSummary, Vec<NameId>)> {
    let mut regions = Regions::default();
    let root = regions.push_with_scratch(bytes, scratch)?;
    let regions = Arc::new(regions);
    let res = (|| {
        let m = module_view(regions.clone(), root, bytes.len(), 0)?;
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
            let (summary, demoted) =
                lower_module_with_options(&m, &mut staged, scratch, skip_theorem_bodies)?;
            *arena = staged;
            return Ok((summary, demoted));
        }
        let ckpt = arena.checkpoint();
        let saved_format_version = arena.format_version.clone();
        match lower_module_with_options(&m, arena, scratch, skip_theorem_bodies) {
            Ok(out) => Ok(out),
            Err(err) => {
                arena.rollback(ckpt);
                arena.format_version = saved_format_version;
                Err(err)
            }
        }
    })();
    recycle_regions(regions, scratch);
    res
}
#[cfg(feature = "native-io")]
fn lower_module_with_scratch(
    m: &OleanModule<'_>,
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
) -> Result<OleanSummary> {
    lower_module_with_options(m, arena, scratch, false).map(|(sum, _)| sum)
}

fn lower_module_with_options(
    m: &OleanModule<'_>,
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
    skip_theorem_bodies: bool,
) -> Result<(OleanSummary, Vec<NameId>)> {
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
    l.skip_theorem_bodies = skip_theorem_bodies;
    let res = (|| {
        read_header(&mut l, m)?;
        let (decls, v320_flags) = decode_table(&mut l, m)?;
        append_table(l.arena, decls, v320_flags)?;
        if mod_v320 && l.arena.format_version.is_none() {
            l.arena.format_version = Some("3.2.0".into());
        }
        let demoted = std::mem::take(&mut l.demoted_theorems);
        Ok((
            OleanSummary {
                constants: m.constants.len(),
                expr_nodes: l.arena.num_exprs() - before,
                imports: m.imports.len(),
            },
            demoted,
        ))
    })();
    l.recycle_into(scratch);
    res
}
fn read_header(l: &mut Lower<'_, '_>, m: &OleanModule<'_>) -> Result<Vec<NameId>> {
    debug_assert_eq!(l.max_part, m.max_part);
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
    debug_assert_eq!(l.max_part, m.max_part);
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
    lower_private_parts_with_options(public, server, private, scratch, false)
        .map(|(arena, constants, upgrades, _)| (arena, constants, upgrades))
}

#[cfg(feature = "native-io")]
/// Like [`lower_private_parts_with_scratch`], optionally demoting `Decl::Theorem` proof
/// bodies into safe `Decl::Axiom` stubs (returning their `NameId`s) for already-verified
/// cached modules during incremental `.olean` checking.
pub(super) fn lower_private_parts_with_options(
    public: &[u8],
    server: Option<&[u8]>,
    private: &[u8],
    scratch: &mut DecodeScratch,
    skip_theorem_bodies: bool,
) -> Result<(GlobalArena, usize, usize, Vec<NameId>)> {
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
    let regions = Arc::new(regions);
    let res = (|| {
        let public_mod = module_view(regions.clone(), public_root, public.len(), 0)?;
        let priv_part = regions.parts.len() - 1;
        let private_mod = module_view(regions.clone(), root, len, priv_part)?;
        if let Some((srv_root, srv_bytes_len)) = server_root {
            let srv_len = public
                .len()
                .saturating_add(srv_bytes_len.saturating_sub(prefix));
            let server_mod = module_view(regions.clone(), srv_root, srv_len, 1)?;
            validate_server_layer(&public_mod, &server_mod, &private_mod)?;
        }
        let constants = public_mod.constants.len() + private_mod.constants.len();
        let mut arena = arena_for_module(
            public.len(),
            if skip_theorem_bodies {
                private.len().saturating_sub(prefix) / 3
            } else {
                private.len().saturating_sub(prefix)
            },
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
        if let Some((upgrades, demoted)) = lower_shared_with_options(
            &public_mod,
            &private_mod,
            &mut arena,
            scratch,
            skip_theorem_bodies,
        )? {
            return Ok((arena, constants, upgrades, demoted));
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
        Ok((arena, constants, upgrades, Vec::new()))
    })();
    recycle_regions(regions, scratch);
    res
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
        // Even on the fast path, ensure `.olean.server` holds no forward pointers into `.olean.private`.
        server.check_fields_visible(server.imports)?;
        server.check_fields_visible(server.extra_const_names)?;
        server.check_fields_visible(server.const_names)?;
        server.check_fields_visible(server.constants)?;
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
    // Lower server (`max_part = 1`) BEFORE private (`max_part = 2`) so no private-layer
    // pointers can ever leak through the shared sparse cache into server-layer validation.
    let mut l = Lower::new(
        server,
        &mut scratch,
        TypedIds::sparse(est_names),
        server.budget,
    );
    let srv_imports = if server.imports.len() > 0 || server.extra_const_names.len() > 0 {
        read_header(&mut l, server)?
    } else {
        Vec::new()
    };
    let mut srv_entries: Vec<(NameId, u64)> = Vec::with_capacity(server.const_names.len());
    if server.const_names.len() > 0 {
        let mut srv_seen: HashSet<NameId> = HashSet::default();
        srv_seen.reserve(server.const_names.len());
        l.remaining = server.budget;
        for (n, srv_ptr) in server.const_names.iter().zip(server.constants.iter()) {
            if !server.ptr_in_visible_parts(srv_ptr) {
                return Err(invalid(
                    "pointer does not address an aligned object in a loaded region",
                ));
            }
            let name = l.name(n)?;
            if !srv_seen.insert(name) {
                return Err(invalid("duplicate server module constant name"));
            }
            srv_entries.push((name, srv_ptr));
        }
    }

    // Advance monotonically from `server` (`max_part = 1`) to `private` (`max_part = 2`).
    l.set_module(private, private.budget);
    if !srv_imports.is_empty() {
        let mut priv_imports =
            HashSet::with_capacity_and_hasher(private.imports.len(), Default::default());
        for import in private.imports.iter() {
            let (f, s) = private.record(import, 0, 1)?;
            priv_imports.insert(l.name(f.at(0)?)?);
            for i in 0..private.import_flags {
                flag(s, i)?;
            }
        }
        for imp in srv_imports {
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
    if srv_entries.is_empty() {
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

    let mut mismatches: Vec<(NameId, u64, u64)> = Vec::new();
    for (name, srv_ptr) in srv_entries {
        let Some(&priv_ptr) = priv_consts.get(&name) else {
            return Err(KernelError::new(
                "olean_server_conflict",
                format!(
                    "server constant {} missing from .olean.private",
                    l.arena.format_name(name)
                ),
            ));
        };
        if srv_ptr != priv_ptr {
            mismatches.push((name, srv_ptr, priv_ptr));
        }
    }
    if mismatches.is_empty() {
        return Ok(());
    }

    // Filter out server entries that directly reuse public's constant pointer (`max_part = 0`).
    l.set_module(public, public.budget);
    let mut pub_map: HashMap<NameId, u64> =
        HashMap::with_capacity_and_hasher(public.const_names.len(), Default::default());
    for (pn, pp) in public.const_names.iter().zip(public.constants.iter()) {
        let pname = l.name(pn)?;
        pub_map.insert(pname, pp);
    }
    mismatches.retain(|&(name, srv_ptr, _)| pub_map.get(&name) != Some(&srv_ptr));
    if mismatches.is_empty() {
        return Ok(());
    }

    // Slow path: server holds distinct constant object(s) from both public and private.
    // Decode all server decls at `max_part = 1`, then advance monotonically to `private`
    // (`max_part = 2`) to decode and compare against private decls.
    l.set_module(server, server.budget);
    let mut srv_decls = Vec::with_capacity(mismatches.len());
    for &(name, srv_ptr, _) in &mismatches {
        let (srv_decl, srv_v320) = l.decl(srv_ptr)?;
        if srv_decl.name() != name {
            return Err(invalid("mismatched server module constant name"));
        }
        srv_decls.push((srv_decl, srv_v320));
    }

    l.set_module(private, private.budget);
    for ((name, _, priv_ptr), (srv_decl, srv_v320)) in mismatches.into_iter().zip(srv_decls) {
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
    lower_shared_with_options(public, full, arena, &mut scratch, false)
        .map(|opt| opt.map(|(u, _)| u))
}

#[cfg(feature = "native-io")]
fn lower_shared_with_options(
    public: &OleanModule<'_>,
    full: &OleanModule<'_>,
    arena: &mut GlobalArena,
    scratch: &mut DecodeScratch,
    skip_theorem_bodies: bool,
) -> Result<Option<(usize, Vec<NameId>)>> {
    let ids = TypedIds::new_with_scratch(full, scratch);
    let mut l = Lower::new_with_scratch(public, arena, ids, public.budget, scratch);
    l.skip_theorem_bodies = skip_theorem_bodies;
    let res = (|| -> Result<Option<(usize, Vec<NameId>)>> {
        let _ = read_header(&mut l, public)?;
        let (decls, pub_v320) = decode_table(&mut l, public)?;
        let mut pointers: HashMap<_, _> = decls
            .iter()
            .zip(public.constants.iter())
            .map(|(d, p)| (d.name(), p))
            .collect();
        append_table(l.arena, decls, pub_v320)?;
        l.set_module(full, full.budget);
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
            if old.is_some() && l.skip_theorem_bodies {
                // Fast path for already-verified cached modules: public `Decl::Axiom` stub
                // upgraded to `ConstantInfo::thmInfo` (tag 2) in `.olean.private`. Keep the
                // public stub in place and mark it demoted without decoding its proof body.
                if let Ok((2, outer, _)) = full.ctor(p) {
                    if outer.iter().len() == 1 {
                        if let Some(id) = l.arena.get_decl_id(name) {
                            if matches!(
                                l.arena.get_decl(id),
                                Decl::Axiom {
                                    is_unsafe: false,
                                    ..
                                }
                            ) {
                                l.demoted_theorems.push(name);
                                upgraded += 1;
                                continue;
                            }
                        }
                    }
                }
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
        let demoted = std::mem::take(&mut l.demoted_theorems);
        Ok(Some((upgraded, demoted)))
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
        let regions = Arc::new(regions);
        let public_mod = module_view(Arc::clone(&regions), pub_root, pub_bytes.len(), 0).unwrap();
        let private_mod = module_view(regions, priv_root, priv_bytes.len(), 1).unwrap();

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
                max_part: 0,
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

    #[cfg(feature = "native-io")]
    #[test]
    fn multi_segment_cross_pointers_mid_object_footer_oob_and_cycles() {
        struct MultiSegWriter {
            base: u64,
            bytes: Vec<u8>,
        }
        impl MultiSegWriter {
            fn new(base: u64) -> Self {
                let mut bytes = vec![0u8; 104];
                bytes[..5].copy_from_slice(b"olean");
                bytes[5] = 5;
                bytes[6] = 0;
                bytes[7..13].copy_from_slice(b"4.38.0");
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
                let sp = self.string(s);
                self.ctor(1, &[1, sp], &[0; 8])
            }
            fn axiom_decl(&mut self, name: u64, ty: u64) -> (u64, u64) {
                let common = self.ctor(0, &[name, 1, ty], &[]);
                let val = self.ctor(0, &[common], &[0]);
                let info = self.ctor(0, &[val], &[]);
                (name, info)
            }
            fn finish(mut self, entries: &[(u64, u64)]) -> Vec<u8> {
                let empty = self.array(&[]);
                let names: Vec<_> = entries.iter().map(|&(n, _)| n).collect();
                let infos: Vec<_> = entries.iter().map(|&(_, c)| c).collect();
                let names = self.array(&names);
                let infos = self.array(&infos);
                let root = self.ctor(0, &[empty, names, infos, empty, empty, empty, empty], &[0]);
                let data_size = (self.bytes.len() - 96) as u64;
                self.bytes[88..96].copy_from_slice(&data_size.to_le_bytes());
                self.bytes[96..104].copy_from_slice(&root.to_le_bytes());
                self.bytes.extend_from_slice(&[0u8; 8]); // v5 zero footer
                self.bytes
            }
        }

        // Build valid public segment at 0x10000 containing `PubProp` (Sort 0) and `PubApp`.
        let mut pw = MultiSegWriter::new(0x10000);
        let pub_prop = pw.ctor(3, &[1], &[0; 8]);
        let pub_app = pw.ctor(5, &[pub_prop, pub_prop], &[0; 8]);
        let pub_name = pw.name("PubAx");
        let pub_ax = pw.axiom_decl(pub_name, pub_app);
        let pub_bytes = pw.finish(&[pub_ax]);
        let pub_footer_addr = 0x10000u64 + (pub_bytes.len() - 8) as u64;

        // 1. Valid cross-segment pointer (`private` references `pub_app` in `public`) succeeds.
        {
            let mut qw = MultiSegWriter::new(0x40000);
            let priv_app = qw.ctor(5, &[pub_app, pub_prop], &[0; 8]);
            let priv_name = qw.name("PrivAx");
            let priv_ax = qw.axiom_decl(priv_name, priv_app);
            let priv_bytes = qw.finish(&[pub_ax, priv_ax]);
            let mut scratch = DecodeScratch::default();
            let (arena, _, _) =
                lower_private_parts_with_scratch(&pub_bytes, None, &priv_bytes, &mut scratch)
                    .unwrap();
            assert_eq!(arena.num_decls(), 2);
        }

        // 2. Cross-segment mid-object pointer (`pub_app + 8`) must be rejected via `valid_objs`.
        {
            let mut qw = MultiSegWriter::new(0x40000);
            let bad_app = qw.ctor(5, &[pub_app + 8, pub_prop], &[0; 8]);
            let priv_name = qw.name("PrivMidObj");
            let priv_ax = qw.axiom_decl(priv_name, bad_app);
            let priv_bytes = qw.finish(&[pub_ax, priv_ax]);
            let mut scratch = DecodeScratch::default();
            let err = lower_private_parts_with_scratch(&pub_bytes, None, &priv_bytes, &mut scratch)
                .unwrap_err();
            assert_eq!(err.code, "olean_format", "{err}");
        }

        // 3. Cross-segment pointer into v5 8-byte zero footer (`pub_footer_addr`) must be rejected
        //    without panicking.
        {
            let mut qw = MultiSegWriter::new(0x40000);
            let bad_app = qw.ctor(5, &[pub_footer_addr, pub_prop], &[0; 8]);
            let priv_name = qw.name("PrivFooterPtr");
            let priv_ax = qw.axiom_decl(priv_name, bad_app);
            let priv_bytes = qw.finish(&[pub_ax, priv_ax]);
            let mut scratch = DecodeScratch::default();
            let err = lower_private_parts_with_scratch(&pub_bytes, None, &priv_bytes, &mut scratch)
                .unwrap_err();
            assert_eq!(err.code, "olean_format", "{err}");
        }

        // 4. Cross-segment cycle (`private -> unreferenced public obj -> private`) where `public`
        //    itself is acyclic and causal, so lowering `private` (`max_part = 1`) exercises the
        //    cross-segment cycle detector directly.
        {
            let mut pw_cyc = MultiSegWriter::new(0x10000);
            let p_prop = pw_cyc.ctor(3, &[1], &[0; 8]);
            let p_orphan = pw_cyc.ctor(5, &[p_prop, p_prop], &[0; 8]);
            let p_name = pw_cyc.name("PubClean");
            let p_ax = pw_cyc.axiom_decl(p_name, p_prop);
            let mut pub_cyc = pw_cyc.finish(&[p_ax]);

            let mut qw = MultiSegWriter::new(0x40000);
            let priv_app = qw.ctor(5, &[p_orphan, p_prop], &[0; 8]);
            let priv_name = qw.name("PrivCyc");
            let priv_ax = qw.axiom_decl(priv_name, priv_app);
            let priv_bytes = qw.finish(&[p_ax, priv_ax]);
            // Patch unreferenced `p_orphan` field 0 inside `public` to point back to `priv_app`!
            let off = (p_orphan - 0x10000) as usize + 8;
            pub_cyc[off..off + 8].copy_from_slice(&priv_app.to_le_bytes());
            let mut scratch = DecodeScratch::default();
            let err = lower_private_parts_with_scratch(&pub_cyc, None, &priv_bytes, &mut scratch)
                .unwrap_err();
            assert_eq!(err.code, "olean_format", "{err}");
            assert!(
                err.detail.contains("cycle in compact region"),
                "expected cycle error, got: {err}"
            );
        }

        // 5. Acyclic forward pointer from `public` into `private` (Expr) must be rejected
        //    by layer causality (`max_part = 0` for `public`), matching standalone `--public-only`.
        {
            let mut qw = MultiSegWriter::new(0x40000);
            let priv_prop = qw.ctor(3, &[1], &[0; 8]);
            let priv_name = qw.name("PrivOnly");
            let priv_ax = qw.axiom_decl(priv_name, priv_prop);
            let priv_bytes = qw.finish(&[pub_ax, priv_ax]);

            let mut pub_fwd = pub_bytes.clone();
            // Patch `pub_app` field 0 to point forward to `priv_prop` (acyclic!).
            let off = (pub_app - 0x10000) as usize + 8;
            pub_fwd[off..off + 8].copy_from_slice(&priv_prop.to_le_bytes());
            let mut scratch = DecodeScratch::default();
            let err = lower_private_parts_with_scratch(&pub_fwd, None, &priv_bytes, &mut scratch)
                .unwrap_err();
            assert_eq!(err.code, "olean_format", "{err}");
            assert!(
                err.detail.contains("pointer does not address"),
                "expected invalid pointer error, got: {err}"
            );
        }

        // 6. Acyclic forward pointer from `public` into `server` (`part 1`) when all 3 parts
        //    (`public`, `server`, `private`) are loaded must be rejected cleanly.
        {
            let mut sw = MultiSegWriter::new(0x28000);
            let srv_prop = sw.ctor(3, &[1], &[0; 8]);
            let srv_name = sw.name("SrvOnly");
            let srv_ax = sw.axiom_decl(srv_name, srv_prop);
            let srv_bytes = sw.finish(&[pub_ax, srv_ax]);

            let mut qw = MultiSegWriter::new(0x40000);
            let priv_app = qw.ctor(5, &[srv_prop, pub_prop], &[0; 8]);
            let priv_name = qw.name("Priv3");
            let priv_ax = qw.axiom_decl(priv_name, priv_app);
            let priv_bytes = qw.finish(&[pub_ax, srv_ax, priv_ax]);

            // Valid 3-layer backward pointers (`private -> server -> public`) succeed.
            let mut scratch = DecodeScratch::default();
            let (arena, _, _) = lower_private_parts_with_scratch(
                &pub_bytes,
                Some(&srv_bytes),
                &priv_bytes,
                &mut scratch,
            )
            .unwrap();
            assert_eq!(arena.num_decls(), 3);

            // Patch `pub_app` field 0 to point forward into `srv_prop` (acyclic!).
            let mut pub_fwd_srv = pub_bytes.clone();
            let off = (pub_app - 0x10000) as usize + 8;
            pub_fwd_srv[off..off + 8].copy_from_slice(&srv_prop.to_le_bytes());
            let err = lower_private_parts_with_scratch(
                &pub_fwd_srv,
                Some(&srv_bytes),
                &priv_bytes,
                &mut scratch,
            )
            .unwrap_err();
            assert_eq!(err.code, "olean_format", "{err}");
            assert!(
                err.detail.contains("pointer does not address"),
                "expected invalid pointer error, got: {err}"
            );
        }

        // 7. Acyclic forward pointer from `public` into `private` via a non-Expr String payload
        //    (inside `Name.str`) must also be rejected (`OleanModule::visible_parts()`).
        {
            let mut qw = MultiSegWriter::new(0x40000);
            let priv_str = qw.string("PubAx");
            let priv_bytes = qw.finish(&[pub_ax]);

            let mut pub_fwd_str = pub_bytes.clone();
            // Patch `pub_name` (`Name.str(Anon, str_ptr)`) field 1 (offset +16) to `priv_str`.
            let off = (pub_name - 0x10000) as usize + 16;
            pub_fwd_str[off..off + 8].copy_from_slice(&priv_str.to_le_bytes());
            let mut scratch = DecodeScratch::default();
            let err =
                lower_private_parts_with_scratch(&pub_fwd_str, None, &priv_bytes, &mut scratch)
                    .unwrap_err();
            assert_eq!(err.code, "olean_format", "{err}");
        }

        // 8. Acyclic forward pointer from `server` (`part 1`) into `private` (`part 2`) must be
        //    rejected on BOTH the identical-array fast path and the slow validation path.
        {
            let mut qw = MultiSegWriter::new(0x40000);
            let priv_prop = qw.ctor(3, &[1], &[0; 8]);
            let priv_name = qw.name("PrivTarget");
            let priv_ax = qw.axiom_decl(priv_name, priv_prop);
            let priv_bytes = qw.finish(&[pub_ax, priv_ax]);

            // Fast-path: `server` embeds the exact same `[pub_ax, priv_ax]` pointers (pointing
            // directly into `private` at 0x40000), matching `private`'s arrays byte-for-byte.
            let sw_fast = MultiSegWriter::new(0x28000);
            let srv_fast_bytes = sw_fast.finish(&[pub_ax, priv_ax]);
            let mut scratch = DecodeScratch::default();
            let err_fast = lower_private_parts_with_scratch(
                &pub_bytes,
                Some(&srv_fast_bytes),
                &priv_bytes,
                &mut scratch,
            )
            .unwrap_err();
            assert_eq!(err_fast.code, "olean_format", "{err_fast}");

            // Slow-path: `server` defines its own `ConstantInfo` for `PrivTarget` whose `ty`
            // points forward into `priv_prop` in `private` (`part 2`).
            let mut sw_slow = MultiSegWriter::new(0x28000);
            let srv_dup_name = sw_slow.name("PrivTarget");
            let srv_fwd_ax = sw_slow.axiom_decl(srv_dup_name, priv_prop);
            let srv_slow_bytes = sw_slow.finish(&[pub_ax, srv_fwd_ax]);
            let err_slow = lower_private_parts_with_scratch(
                &pub_bytes,
                Some(&srv_slow_bytes),
                &priv_bytes,
                &mut scratch,
            )
            .unwrap_err();
            assert_eq!(err_slow.code, "olean_format", "{err_slow}");
        }
    }

    #[test]
    fn typed_ids_sparse_large_index_cycle_cache_and_uncached() {
        let mut ids = TypedIds {
            seg0_base: 0,
            seg0_part_idx: 0,
            seg0_slots: Vec::new(),
            seg1_base: 0,
            seg1_part_idx: 0,
            seg1_slots: Vec::new(),
            extra: Vec::new(),
            sparse_mode: false,
            overflow: HashMap::default(),
            active_sparse: HashSet::default(),
        };
        let ptr = 0x10_0000_0000u64;
        let part_idx = 1u16;

        // Helper exercising `locate_slot_check` directly when `idx > u32::MAX as usize` (64-bit),
        // or `locate_large_cold` directly on 32-bit targets (where `usize::MAX == u32::MAX`).
        let probe = |ids: &TypedIds, role: Role, idx: usize| -> LocateOpt {
            #[cfg(target_pointer_width = "64")]
            {
                ids.locate_slot_check(role, ptr, 0, 0, part_idx, idx)
            }
            #[cfg(not(target_pointer_width = "64"))]
            {
                ids.locate_large_cold(role, ptr, part_idx, idx)
            }
        };
        #[cfg(target_pointer_width = "64")]
        let large_idx = (u32::MAX as usize) + 7;
        #[cfg(not(target_pointer_width = "64"))]
        let large_idx = usize::MAX;

        // 1. Uncached large index returns `UncachedLarge(SlotLoc::SPARSE, part_idx, large_idx)`.
        assert!(matches!(
            probe(&ids, Expr, large_idx),
            LocateOpt::UncachedLarge(loc, p, i)
                if loc.seg == SPARSE_SEG && p == part_idx as usize && i == large_idx
        ));

        // 2. Marking active via `SlotLoc::SPARSE` makes subsequent probes return `Cycle` for the
        //    same role, while leaving other roles uncached.
        ids.mark_active_loc(SlotLoc::SPARSE, Expr, ptr);
        assert!(matches!(probe(&ids, Expr, large_idx), LocateOpt::Cycle));
        assert!(matches!(
            probe(&ids, Name, large_idx),
            LocateOpt::UncachedLarge(loc, p, i)
                if loc.seg == SPARSE_SEG && p == part_idx as usize && i == large_idx
        ));

        // 3. Finishing the active node removes it from `active_sparse` and caches its ID in
        //    `overflow`, so subsequent probes return `Cached(id)` even though `slot == 0`.
        ids.finish_active_loc(SlotLoc::SPARSE, Expr, Some(ptr), 42);
        assert!(matches!(
            probe(&ids, Expr, large_idx),
            LocateOpt::Cached(42)
        ));

        // 4. Leaf insertion via `SlotLoc::SPARSE` caches another role independently.
        ids.insert_leaf_loc(SlotLoc::SPARSE, Level, ptr, 99);
        assert!(matches!(
            probe(&ids, Level, large_idx),
            LocateOpt::Cached(99)
        ));
        assert!(matches!(
            probe(&ids, Expr, large_idx),
            LocateOpt::Cached(42)
        ));
    }
}
