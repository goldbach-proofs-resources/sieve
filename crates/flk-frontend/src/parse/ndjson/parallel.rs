//! Pure-safe bounded sliding-window parallel NDJSON parser for `DirectProgramBuilder`.
//!
//! Reads large regular NDJSON files in bounded windows (default 16 MiB, max 2 windows in
//! flight via a zero-capacity rendezvous pipeline so transient memory stays strictly bounded
//! at <= ~48 MiB even on multi-GiB streams like 6.3 GB `mathlib.ndjson`).
//!
//! - Background coordinator reads each window, enforces `max_bytes` / `max_line_bytes`
//!   (`NDJSON_LIMIT`), maintains exact streaming SHA-256 when requested, and fans out
//!   newline-aligned sub-slices across persistent scoped worker threads (spawned once per
//!   file, zero per-window thread creation or allocator churn).
//! - Workers decode canonical high-frequency records (`app`, `lam`, `forallE`, `const`,
//!   `in+str`, `in+num`, `bvar`, `sort`) into compact 16-byte `Copy` `PackedRec` slabs with
//!   zero per-line heap allocations, delegating any rare, non-canonical, escaped, or
//!   malformed line as `REC_RAW` to the authoritative strict parser.
//! - The main thread commits slabs in exact deterministic file order into
//!   `NdjsonParser<DirectProgramBuilder>`, guaranteeing identical `DirectProgram` construction,
//!   earliest-line error reporting, `EMPTY_INPUT`, `NDJSON_LIMIT`, and SHA-256 parity.

use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

use memchr::{memchr, memrchr};

use super::compact::{
    decode_app_9_64, decode_app_fixed_64, decode_name_64, load_u32, load_u64, parse_u32_1to8,
    AsciiIe, Compact, SwarNameRec,
};
use super::framer::NdjsonStreamSummary;
use super::schema::NdjsonParser;
use super::DEFAULT_MAX_NDJSON_LINE_BYTES;
use crate::kernel::{CheckPolicy, DirectProgram, DirectProgramBuilder};
use crate::types::{KernelError, NameId};

/// Minimum file size to engage the sliding-window parallel NDJSON parser (2 MiB).
pub(super) const PARALLEL_MIN_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Target raw input window size (16 MiB; max 2 windows in flight => <= ~48 MiB total transient RAM).
pub(super) const PARALLEL_WINDOW_BYTES: usize = 16 * 1024 * 1024;

const MAX_PACKED_ID: u32 = 1 << 28;
/// Largest multiple of 100 strictly below `MAX_PACKED_ID` (`268_435_456`), so the `99 -> 00`
/// carry branch in `fast_app_run_slab_9` breaks at an exact boundary without overshooting
/// `MAX_PACKED_ID` (the final 56 IDs fall through to single-line `REC_APP`).
const SLAB9_LIMIT: u32 = (MAX_PACKED_ID / 100) * 100;
const ID_MASK: u32 = MAX_PACKED_ID - 1;

const REC_APP: u32 = 0;
const REC_LAM: u32 = 1;
const REC_FORALL: u32 = 2;
const REC_CONST0: u32 = 3;
const REC_CONST1: u32 = 4;
const REC_CONST2: u32 = 5;
const REC_CONSTN: u32 = 6;
const REC_NAME_STR: u32 = 7;
const REC_NAME_NUM: u32 = 8;
const REC_BVAR: u32 = 9;
const REC_SORT: u32 = 10;
/// Raw line (`id() == REC_RAW_ID`) or run of blank lines (`id() == REC_BLANKS_ID`).
const REC_RAW: u32 = 11;
const REC_RAW_ID: u32 = 0;
const REC_BLANKS_ID: u32 = 1;
const REC_PROJ: u32 = 12;
const REC_APP_RUN: u32 = 13;
const REC_LET: u32 = 14;
const REC_NAT_INLINE: u32 = 15;

#[derive(Clone, Copy)]
struct PackedRec {
    tag_and_id: u32,
    a: u32,
    b: u32,
    c: u32,
}

const _: () = assert!(std::mem::size_of::<PackedRec>() == 16);

impl PackedRec {
    #[inline(always)]
    const fn new(tag: u32, id: u32, a: u32, b: u32, c: u32) -> Self {
        Self {
            tag_and_id: (tag << 28) | (id & ID_MASK),
            a,
            b,
            c,
        }
    }

    #[inline(always)]
    const fn tag(self) -> u32 {
        self.tag_and_id >> 28
    }

    #[inline(always)]
    const fn id(self) -> u32 {
        self.tag_and_id & ID_MASK
    }
}

#[derive(Default)]
struct WorkerSlab {
    recs: Vec<PackedRec>,
    app_pairs: Vec<(u32, u32)>,
    levels: Vec<u32>,
    lets: Vec<[u32; 4]>,
    total_exprs: u32,
}

impl WorkerSlab {
    fn reset_for_chunk(&mut self, chunk_bytes: usize) {
        self.recs.clear();
        self.app_pairs.clear();
        self.levels.clear();
        self.lets.clear();
        self.total_exprs = 0;
        let est_pairs = (chunk_bytes / 44).max(64);
        if self.app_pairs.capacity() < est_pairs {
            let _ = self.app_pairs.try_reserve(est_pairs - self.app_pairs.len());
        } else if self.app_pairs.capacity() > est_pairs.saturating_mul(4).max(8_192) {
            self.app_pairs.shrink_to(est_pairs.saturating_mul(2));
        }
        let est_recs = (chunk_bytes / 128).max(64);
        if self.recs.capacity() < est_recs {
            let _ = self.recs.try_reserve(est_recs - self.recs.len());
        } else if self.recs.capacity() > est_recs.saturating_mul(4).max(4_096) {
            self.recs.shrink_to(est_recs.saturating_mul(2));
        }
        if self.levels.capacity() > 65_536 {
            self.levels.shrink_to(4_096);
        }
        if self.lets.capacity() > 65_536 {
            self.lets.shrink_to(4_096);
        }
    }
}

/// Const-specialized register-resident decoder for consecutive canonical
/// `{"app":{"arg":A,"fn":F},"ie":I}\n` lines into 8-byte `(fun, arg)` pairs (`REC_APP_RUN`).
#[inline(never)]
fn fast_app_run_slab<'a, const TOT: usize, const LIMIT: u32>(
    mut rest: &'a [u8],
    cur_ie: &mut u32,
    ie: &mut AsciiIe,
    app_pairs: &mut Vec<(u32, u32)>,
    recs: &mut Vec<PackedRec>,
) -> &'a [u8] {
    const SEP_IE: u64 = u64::from_le_bytes(*b"},\"ie\":\0");
    const SEP_IE_6: u64 = u64::from_le_bytes(*b",\"ie\":\0\0");

    let start_c = *cur_ie;
    let mut c = start_c;
    if ie.tot as usize != TOT || c >= LIMIT {
        return rest;
    }
    let pair_start = app_pairs.len();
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
        app_pairs.push((fun, arg));
        c += 1;
        rest = &rest[adv..];
        if ((tail8 >> 40) as u8) < b'9' {
            tail8 += 1u64 << 40;
        } else if ((tail8 >> 32) as u8) < b'9' {
            tail8 = tail8 - (9u64 << 40) + (1u64 << 32);
        } else {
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
    let count = c - start_c;
    if count > 0 {
        recs.push(PackedRec::new(
            REC_APP_RUN,
            start_c,
            pair_start as u32,
            count,
            0,
        ));
    }
    *cur_ie = c;
    ie.val = c;
    ie.head4 = head4;
    ie.tail8 = tail8;
    rest
}

/// Register-hoisted `TOT = 11` (`100_000_000 <= cur_ie < SLAB9_LIMIT`) slab decoder for
/// consecutive canonical 9-digit `app` lines into compact 8-byte `(fun, arg)` `REC_APP_RUN`s.
#[inline(never)]
fn fast_app_run_slab_9<'a>(
    mut rest: &'a [u8],
    cur_ie: &mut u32,
    ie: &mut AsciiIe,
    app_pairs: &mut Vec<(u32, u32)>,
    recs: &mut Vec<PackedRec>,
) -> &'a [u8] {
    const SEP_IE_6: u64 = u64::from_le_bytes(*b",\"ie\":\0\0");

    let start_c = *cur_ie;
    let mut c = start_c;
    if ie.tot != 11 || !(100_000_000..SLAB9_LIMIT).contains(&c) {
        return rest;
    }
    let pair_start = app_pairs.len();
    let mut head4 = ie.head4;
    let mut tail8 = ie.tail8;
    let mut sep_ie_d01 = SEP_IE_6 | (u64::from(head4 as u16) << 48);
    let mut head_d2 = (head4 >> 16) as u8;

    while rest.len() >= 64 {
        let w: &[u8; 64] = rest[..64].try_into().unwrap();
        let Some((fun, arg, adv)) = decode_app_9_64(w, sep_ie_d01, head_d2, tail8) else {
            break;
        };
        app_pairs.push((fun, arg));
        c += 1;
        rest = &rest[adv..];
        if ((tail8 >> 40) as u8) < b'9' {
            tail8 += 1u64 << 40;
        } else if ((tail8 >> 32) as u8) < b'9' {
            tail8 = tail8 - (9u64 << 40) + (1u64 << 32);
        } else {
            ie.set(c);
            head4 = ie.head4;
            tail8 = ie.tail8;
            sep_ie_d01 = SEP_IE_6 | (u64::from(head4 as u16) << 48);
            head_d2 = (head4 >> 16) as u8;
            if c >= SLAB9_LIMIT {
                break;
            }
        }
    }
    let count = c - start_c;
    if count > 0 {
        recs.push(PackedRec::new(
            REC_APP_RUN,
            start_c,
            pair_start as u32,
            count,
            0,
        ));
    }
    *cur_ie = c;
    ie.val = c;
    ie.head4 = head4;
    ie.tail8 = tail8;
    rest
}

#[inline(always)]
fn push_blank(recs: &mut Vec<PackedRec>) {
    if let Some(last) = recs.last_mut() {
        if last.tag() == REC_RAW && last.id() == REC_BLANKS_ID && last.a < u32::MAX {
            last.a += 1;
            return;
        }
    }
    recs.push(PackedRec::new(REC_RAW, REC_BLANKS_ID, 1, 0, 0));
}

struct WindowJob {
    raw: Arc<Vec<u8>>,
    slabs: Vec<WorkerSlab>,
    valid_len: usize,
}

impl WindowJob {
    fn new(max_slabs: usize, initial_raw_len: usize) -> Self {
        let mut raw = Vec::new();
        if raw.try_reserve_exact(initial_raw_len).is_ok() {
            raw.resize(initial_raw_len, 0);
        }
        let mut slabs = Vec::with_capacity(max_slabs);
        for _ in 0..max_slabs {
            slabs.push(WorkerSlab::default());
        }
        Self {
            raw: Arc::new(raw),
            slabs,
            valid_len: 0,
        }
    }
}

#[inline]
fn line_limit_err(source_label: &str, max_line_bytes: usize) -> KernelError {
    KernelError::new(
        "NDJSON_LIMIT",
        format!("{source_label}: single NDJSON line exceeds limit {max_line_bytes} bytes"),
    )
}

#[inline]
fn line_oom_err(source_label: &str) -> KernelError {
    KernelError::new(
        "NDJSON_LIMIT",
        format!("{source_label}: single NDJSON line exceeds available memory"),
    )
}

#[inline]
fn stream_limit_err(source_label: &str, max_bytes: u64) -> KernelError {
    KernelError::new(
        "NDJSON_LIMIT",
        format!("{source_label}: stream exceeds limit {max_bytes} bytes"),
    )
}

fn validate_line_lengths(
    complete: &[u8],
    source_label: &str,
    max_line_bytes: usize,
) -> Result<(), KernelError> {
    if complete.len() <= max_line_bytes {
        return Ok(());
    }
    let mut pos = 0usize;
    while pos < complete.len() {
        let end = match memchr(b'\n', &complete[pos..]) {
            Some(rel) => pos + rel,
            None => complete.len(),
        };
        if end - pos > max_line_bytes {
            return Err(line_limit_err(source_label, max_line_bytes));
        }
        pos = end + 1;
    }
    Ok(())
}

/// Split `buf` cleanly on `\n` boundaries into at most `parts` non-empty ranges covering `0..buf.len()`.
fn split_window_at_newlines(buf: &[u8], parts: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(parts.max(1));
    if buf.is_empty() {
        return ranges;
    }
    if parts <= 1 || buf.len() < 4_096 {
        ranges.push((0, buf.len()));
        return ranges;
    }
    let mut start = 0usize;
    for i in 0..parts {
        if start >= buf.len() {
            break;
        }
        if i + 1 == parts {
            ranges.push((start, buf.len()));
            break;
        }
        let target = ((i + 1) * buf.len()) / parts;
        let search_from = target.max(start);
        let end = match memchr(b'\n', &buf[search_from..]) {
            Some(rel) => search_from + rel + 1,
            None => buf.len(),
        };
        if end > start {
            ranges.push((start, end));
            start = end;
        }
    }
    ranges
}

/// Parse an `ie` field followed by `}\n` using worker-local sequential `AsciiIe` prediction,
/// syncing on the first expression line or any non-sequential jump.
#[inline(always)]
fn match_or_parse_ie_end<'a>(
    c: &mut Compact<'a>,
    ie: &mut AsciiIe,
    ie_known: &mut bool,
    cur_ie: &mut u32,
) -> Option<(u32, &'a [u8])> {
    if *ie_known {
        if let Some(after) = ie.match_with_end(c.0) {
            let id = *cur_ie;
            if id < MAX_PACKED_ID {
                let next = id + 1;
                *cur_ie = next;
                ie.inc(next);
                return Some((id, after));
            }
        }
    }
    let id = c.number_u32()?;
    if id >= MAX_PACKED_ID {
        return None;
    }
    c.take(b"}\n")?;
    let next = id + 1;
    *cur_ie = next;
    ie.sync(next);
    *ie_known = true;
    Some((id, c.0))
}

/// Parse an `ie` prefix (`{"ie":ID,...`) using worker-local sequential `AsciiIe` prediction.
#[inline(always)]
fn match_or_parse_ie_prefix<'a>(
    after_pfx: &'a [u8],
    ie: &mut AsciiIe,
    ie_known: &mut bool,
    cur_ie: &mut u32,
) -> Option<(u32, &'a [u8])> {
    if *ie_known {
        if let Some(after) = ie.match_digits(after_pfx) {
            let id = *cur_ie;
            if id < MAX_PACKED_ID {
                return Some((id, after));
            }
        }
    }
    let mut c = Compact(after_pfx);
    let id = c.number_u32()?;
    if id >= MAX_PACKED_ID {
        return None;
    }
    Some((id, c.0))
}

#[inline(always)]
fn advance_ie(ie: &mut AsciiIe, ie_known: &mut bool, cur_ie: &mut u32, id: u32) {
    let next = id + 1;
    if *ie_known && id == *cur_ie {
        *cur_ie = next;
        ie.inc(next);
    } else {
        *cur_ie = next;
        ie.sync(next);
        *ie_known = true;
    }
}

/// Outlined word-level SWAR loop for consecutive canonical `{"in":N,"str":{"pre":P,"str":"..."}}`
/// name records inside parallel slab workers.
#[inline(never)]
fn fast_name_run_slab<'a>(mut rest: &'a [u8], end: usize, recs: &mut Vec<PackedRec>) -> &'a [u8] {
    while rest.len() >= 64 {
        let Some(rec) = decode_name_64(rest) else {
            break;
        };
        match rec {
            SwarNameRec::AsciiStr {
                id,
                pre,
                str_off,
                s,
                adv,
            } => {
                if id >= MAX_PACKED_ID {
                    break;
                }
                let abs_off = end - rest.len() + str_off;
                let (Ok(st), Ok(ln)) = (u32::try_from(abs_off), u32::try_from(s.as_bytes().len()))
                else {
                    break;
                };
                recs.push(PackedRec::new(REC_NAME_STR, id, pre, st, ln));
                rest = &rest[adv..];
            }
            SwarNameRec::Str {
                id,
                pre,
                str_off,
                str_len,
                adv,
            } => {
                if id >= MAX_PACKED_ID {
                    break;
                }
                let abs_off = end - rest.len() + str_off;
                let (Ok(st), Ok(ln)) = (u32::try_from(abs_off), u32::try_from(str_len)) else {
                    break;
                };
                recs.push(PackedRec::new(REC_NAME_STR, id, pre, st, ln));
                rest = &rest[adv..];
            }
            SwarNameRec::Num { id, pre, num, adv } => {
                if id >= MAX_PACKED_ID {
                    break;
                }
                recs.push(PackedRec::new(
                    REC_NAME_NUM,
                    id,
                    pre,
                    num as u32,
                    (num >> 32) as u32,
                ));
                rest = &rest[adv..];
            }
        }
    }
    rest
}

/// Parse one newline-aligned sub-slice `window[start..end]` into a compact `WorkerSlab`.
fn parse_chunk_to_slab(
    window: &[u8],
    start: usize,
    end: usize,
    slab: &mut WorkerSlab,
) -> Result<(), KernelError> {
    slab.reset_for_chunk(end.saturating_sub(start));
    let mut ie = AsciiIe::new();
    let mut ie_known = false;
    let mut cur_ie = 0u32;
    let mut total_exprs = 0u32;

    let mut rest = &window[start..end];
    let recs = &mut slab.recs;
    let app_pairs = &mut slab.app_pairs;

    while !rest.is_empty() {
        let Some(&b2) = rest.get(2) else {
            // Short trailing fragment or blank line -> raw/blank handling below.
            let line_off = end - rest.len();
            let (raw_line, next_rest) = match memchr(b'\n', rest) {
                Some(nl) => (&rest[..=nl], &rest[nl + 1..]),
                None => (rest, &[][..]),
            };
            if raw_line
                .iter()
                .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
            {
                push_blank(recs);
            } else {
                let off = u32::try_from(line_off).map_err(|_| {
                    KernelError::new(
                        "NDJSON_LIMIT",
                        "parallel NDJSON window offset exceeds 4 GiB",
                    )
                })?;
                let len = u32::try_from(raw_line.len()).map_err(|_| {
                    KernelError::new("NDJSON_LIMIT", "parallel NDJSON line length exceeds 4 GiB")
                })?;
                recs.push(PackedRec::new(REC_RAW, REC_RAW_ID, off, len, 0));
                total_exprs = total_exprs.saturating_add(1);
            }
            rest = next_rest;
            continue;
        };

        // Dedicated tight inner loop for consecutive canonical `app` lines (~75-80% of stream).
        if b2 == b'a' {
            if ie_known && rest.len() >= 64 {
                let before_len = rest.len();
                let before_ie = cur_ie;
                rest = match ie.tot {
                    10 => fast_app_run_slab::<10, 100_000_000>(
                        rest,
                        &mut cur_ie,
                        &mut ie,
                        app_pairs,
                        recs,
                    ),
                    9 => fast_app_run_slab::<9, 10_000_000>(
                        rest,
                        &mut cur_ie,
                        &mut ie,
                        app_pairs,
                        recs,
                    ),
                    8 => fast_app_run_slab::<8, 1_000_000>(
                        rest,
                        &mut cur_ie,
                        &mut ie,
                        app_pairs,
                        recs,
                    ),
                    11 if (100_000_000..SLAB9_LIMIT).contains(&cur_ie) => {
                        fast_app_run_slab_9(rest, &mut cur_ie, &mut ie, app_pairs, recs)
                    }
                    _ => rest,
                };
                if rest.len() < before_len {
                    total_exprs = total_exprs.saturating_add(cur_ie - before_ie);
                    continue;
                }
            }
            if let Some(after_pfx) = rest.strip_prefix(br#"{"app":{"arg":"#) {
                let mut c = Compact(after_pfx);
                if let Some(arg) = c.number_u32() {
                    if c.take(br#","fn":"#).is_some() {
                        if let Some(fun) = c.number_u32() {
                            if c.take(br#"},"ie":"#).is_some() {
                                if ie_known && cur_ie < MAX_PACKED_ID {
                                    if let Some(after_line) = ie.match_with_end(c.0) {
                                        let id = cur_ie;
                                        cur_ie = id + 1;
                                        ie.inc(cur_ie);
                                        recs.push(PackedRec::new(REC_APP, id, fun, arg, 0));
                                        total_exprs = total_exprs.saturating_add(1);
                                        rest = after_line;
                                        continue;
                                    }
                                }
                                if let Some((id, after_line)) = match_or_parse_ie_end(
                                    &mut c,
                                    &mut ie,
                                    &mut ie_known,
                                    &mut cur_ie,
                                ) {
                                    recs.push(PackedRec::new(REC_APP, id, fun, arg, 0));
                                    total_exprs = total_exprs.saturating_add(1);
                                    rest = after_line;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        match b2 {
            b'i' => match rest.get(3) {
                Some(&b'e') => {
                    if let Some(after_pfx) = rest.strip_prefix(br#"{"ie":"#) {
                        if let Some((id, after_ie)) =
                            match_or_parse_ie_prefix(after_pfx, &mut ie, &mut ie_known, &mut cur_ie)
                        {
                            let mut c = Compact(after_ie);
                            match c.0.get(2) {
                                Some(&b'l') => {
                                    if c.take(br#","lam":"#).is_some() {
                                        if let Some((_info, body, name, ty)) = c.binder_u32() {
                                            if c.take(b"}\n").is_some() {
                                                advance_ie(&mut ie, &mut ie_known, &mut cur_ie, id);
                                                recs.push(PackedRec::new(
                                                    REC_LAM, id, name, ty, body,
                                                ));
                                                total_exprs = total_exprs.saturating_add(1);
                                                rest = c.0;
                                                continue;
                                            }
                                        }
                                    } else if c.take(br#","letE":{"body":"#).is_some() {
                                        if let Some(body) = c.number_u32() {
                                            if c.take(br#","name":"#).is_some() {
                                                if let Some(name) = c.number_u32() {
                                                    if c.take(br#","nondep":"#).is_some()
                                                        && (c.take(b"false").is_some()
                                                            || c.take(b"true").is_some())
                                                        && c.take(br#","type":"#).is_some()
                                                    {
                                                        if let Some(ty) = c.number_u32() {
                                                            if c.take(br#","value":"#).is_some() {
                                                                if let Some(val) = c.number_u32() {
                                                                    if c.take(b"}}\n").is_some() {
                                                                        if let Ok(let_idx) =
                                                                            u32::try_from(
                                                                                slab.lets.len(),
                                                                            )
                                                                        {
                                                                            advance_ie(
                                                                                &mut ie,
                                                                                &mut ie_known,
                                                                                &mut cur_ie,
                                                                                id,
                                                                            );
                                                                            slab.lets.push([
                                                                                name, ty, val, body,
                                                                            ]);
                                                                            recs.push(
                                                                                PackedRec::new(
                                                                                    REC_LET, id,
                                                                                    let_idx, 0, 0,
                                                                                ),
                                                                            );
                                                                            total_exprs =
                                                                                total_exprs
                                                                                    .saturating_add(
                                                                                        1,
                                                                                    );
                                                                            rest = c.0;
                                                                            continue;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                Some(&b'p') if c.take(br#","proj":{"idx":"#).is_some() => {
                                    if let Some(field_idx) = c.number_u32() {
                                        if c.take(br#","struct":"#).is_some() {
                                            if let Some(struct_expr) = c.number_u32() {
                                                if c.take(br#","typeName":"#).is_some() {
                                                    if let Some(type_name) = c.number_u32() {
                                                        if c.take(b"}}\n").is_some() {
                                                            advance_ie(
                                                                &mut ie,
                                                                &mut ie_known,
                                                                &mut cur_ie,
                                                                id,
                                                            );
                                                            recs.push(PackedRec::new(
                                                                REC_PROJ,
                                                                id,
                                                                type_name,
                                                                field_idx,
                                                                struct_expr,
                                                            ));
                                                            total_exprs =
                                                                total_exprs.saturating_add(1);
                                                            rest = c.0;
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                Some(&b'n') if c.take(br#","natVal":""#).is_some() => {
                                    if let Some(val) = c.number() {
                                        if c.take(b"\"}\n").is_some() {
                                            advance_ie(&mut ie, &mut ie_known, &mut cur_ie, id);
                                            recs.push(PackedRec::new(
                                                REC_NAT_INLINE,
                                                id,
                                                val as u32,
                                                (val >> 32) as u32,
                                                0,
                                            ));
                                            total_exprs = total_exprs.saturating_add(1);
                                            rest = c.0;
                                            continue;
                                        }
                                    }
                                }
                                Some(&b's') if c.take(br#","sort":"#).is_some() => {
                                    if let Some(lvl) = c.number_u32() {
                                        if c.take(b"}\n").is_some() {
                                            advance_ie(&mut ie, &mut ie_known, &mut cur_ie, id);
                                            recs.push(PackedRec::new(REC_SORT, id, lvl, 0, 0));
                                            total_exprs = total_exprs.saturating_add(1);
                                            rest = c.0;
                                            continue;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Some(&b'n') => {
                    if rest.len() >= 64 {
                        let before = rest.len();
                        rest = fast_name_run_slab(rest, end, recs);
                        if rest.len() < before {
                            continue;
                        }
                    }
                    if let Some(after_pfx) = rest.strip_prefix(br#"{"in":"#) {
                        let mut c = Compact(after_pfx);
                        if let Some(id) = c.number_u32() {
                            if id < MAX_PACKED_ID {
                                if c.take(br#","str":{"pre":"#).is_some() {
                                    if let Some(pre) = c.number_u32() {
                                        if c.take(br#","str":""#).is_some() {
                                            let str_off = end - c.0.len();
                                            if let Some(raw_bytes) = c.unescaped_str_bytes() {
                                                if c.take(b"}}\n").is_some() {
                                                    if let (Ok(st), Ok(ln)) = (
                                                        u32::try_from(str_off),
                                                        u32::try_from(raw_bytes.len()),
                                                    ) {
                                                        recs.push(PackedRec::new(
                                                            REC_NAME_STR,
                                                            id,
                                                            pre,
                                                            st,
                                                            ln,
                                                        ));
                                                        rest = c.0;
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else if c.take(br#","num":{"i":"#).is_some() {
                                    if let Some(num) = c.number() {
                                        if c.take(br#","pre":"#).is_some() {
                                            if let Some(pre) = c.number_u32() {
                                                if c.take(b"}}\n").is_some() {
                                                    recs.push(PackedRec::new(
                                                        REC_NAME_NUM,
                                                        id,
                                                        pre,
                                                        num as u32,
                                                        (num >> 32) as u32,
                                                    ));
                                                    rest = c.0;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            },
            b'f' => {
                if let Some(after_pfx) = rest.strip_prefix(br#"{"forallE":"#) {
                    let mut c = Compact(after_pfx);
                    if let Some((_info, body, name, ty)) = c.binder_u32() {
                        if c.take(br#","ie":"#).is_some() {
                            if let Some((id, after_line)) =
                                match_or_parse_ie_end(&mut c, &mut ie, &mut ie_known, &mut cur_ie)
                            {
                                recs.push(PackedRec::new(REC_FORALL, id, name, ty, body));
                                total_exprs = total_exprs.saturating_add(1);
                                rest = after_line;
                                continue;
                            }
                        }
                    }
                }
            }
            b'c' => {
                if ie_known
                    && cur_ie < MAX_PACKED_ID
                    && (8..=12).contains(&ie.tot)
                    && rest.len() >= 72
                {
                    const PFX0: u64 = u64::from_le_bytes(*b"{\"const\"");
                    const PFX1: u64 = u64::from_le_bytes(*b":{\"name\"");
                    const SEP_US: u64 = u64::from_le_bytes(*b",\"us\":[\0");
                    const MASK_7: u64 = 0x00ff_ffff_ffff_ffff;
                    const CLOSE_IE: u64 = u64::from_le_bytes(*b"]},\"ie\":");

                    let w: &[u8; 72] = rest[..72].try_into().unwrap();
                    if ((load_u64(&w[0..]) ^ PFX0) | (load_u64(&w[8..]) ^ PFX1)) == 0
                        && w[16] == b':'
                    {
                        if let Some((name, n1)) = parse_u32_1to8(load_u64(&w[17..])) {
                            let p_us = 17 + n1;
                            if (load_u64(&w[p_us..]) & MASK_7) == SEP_US {
                                let p = p_us + 7;
                                let tot = ie.tot as usize;
                                let off = tot - 8;
                                if w[p] == b']' {
                                    if load_u64(&w[p..]) == CLOSE_IE {
                                        let p_ie = p + 8;
                                        if load_u32(&w[p_ie..]) == ie.head4
                                            && load_u64(&w[p_ie + off..]) == ie.tail8
                                        {
                                            let id = cur_ie;
                                            cur_ie = id + 1;
                                            ie.inc(cur_ie);
                                            recs.push(PackedRec::new(REC_CONST0, id, name, 0, 0));
                                            total_exprs = total_exprs.saturating_add(1);
                                            rest = &rest[(p_ie + tot).min(72)..];
                                            continue;
                                        }
                                    }
                                } else if let Some((u0, m0)) = parse_u32_1to8(load_u64(&w[p..])) {
                                    let p1 = p + m0;
                                    if load_u64(&w[p1..]) == CLOSE_IE {
                                        let p_ie = p1 + 8;
                                        if load_u32(&w[p_ie..]) == ie.head4
                                            && load_u64(&w[p_ie + off..]) == ie.tail8
                                        {
                                            let id = cur_ie;
                                            cur_ie = id + 1;
                                            ie.inc(cur_ie);
                                            recs.push(PackedRec::new(REC_CONST1, id, name, u0, 0));
                                            total_exprs = total_exprs.saturating_add(1);
                                            rest = &rest[(p_ie + tot).min(72)..];
                                            continue;
                                        }
                                    } else if w[p1] == b',' {
                                        let p_u1 = p1 + 1;
                                        if let Some((u1, m1)) = parse_u32_1to8(load_u64(&w[p_u1..]))
                                        {
                                            let p2 = p_u1 + m1;
                                            if load_u64(&w[p2..]) == CLOSE_IE {
                                                let p_ie = p2 + 8;
                                                if load_u32(&w[p_ie..]) == ie.head4
                                                    && load_u64(&w[p_ie + off..]) == ie.tail8
                                                {
                                                    let id = cur_ie;
                                                    cur_ie = id + 1;
                                                    ie.inc(cur_ie);
                                                    recs.push(PackedRec::new(
                                                        REC_CONST2, id, name, u0, u1,
                                                    ));
                                                    total_exprs = total_exprs.saturating_add(1);
                                                    rest = &rest[(p_ie + tot).min(72)..];
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(after_pfx) = rest.strip_prefix(br#"{"const":{"name":"#) {
                    let mut c = Compact(after_pfx);
                    if let Some(name) = c.number_u32() {
                        if c.take(br#","us":[]},"ie":"#).is_some() {
                            if let Some((id, after_line)) =
                                match_or_parse_ie_end(&mut c, &mut ie, &mut ie_known, &mut cur_ie)
                            {
                                recs.push(PackedRec::new(REC_CONST0, id, name, 0, 0));
                                total_exprs = total_exprs.saturating_add(1);
                                rest = after_line;
                                continue;
                            }
                        } else if c.take(br#","us":["#).is_some() {
                            if let Some(u0) = c.number_u32() {
                                if c.take(br#"]},"ie":"#).is_some() {
                                    if let Some((id, after_line)) = match_or_parse_ie_end(
                                        &mut c,
                                        &mut ie,
                                        &mut ie_known,
                                        &mut cur_ie,
                                    ) {
                                        recs.push(PackedRec::new(REC_CONST1, id, name, u0, 0));
                                        total_exprs = total_exprs.saturating_add(1);
                                        rest = after_line;
                                        continue;
                                    }
                                } else if c.take(b",").is_some() {
                                    if let Some(u1) = c.number_u32() {
                                        if c.take(br#"]},"ie":"#).is_some() {
                                            if let Some((id, after_line)) = match_or_parse_ie_end(
                                                &mut c,
                                                &mut ie,
                                                &mut ie_known,
                                                &mut cur_ie,
                                            ) {
                                                recs.push(PackedRec::new(
                                                    REC_CONST2, id, name, u0, u1,
                                                ));
                                                total_exprs = total_exprs.saturating_add(1);
                                                rest = after_line;
                                                continue;
                                            }
                                        } else if c.0.first() == Some(&b',') {
                                            let lvl_start = slab.levels.len();
                                            slab.levels.push(u0);
                                            slab.levels.push(u1);
                                            let mut ok = true;
                                            while c.take(b",").is_some() {
                                                if let Some(uk) = c.number_u32() {
                                                    slab.levels.push(uk);
                                                } else {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            let lvl_len = slab.levels.len() - lvl_start;
                                            if ok && c.take(br#"]},"ie":"#).is_some() {
                                                if let (Ok(st), Ok(ln)) = (
                                                    u32::try_from(lvl_start),
                                                    u32::try_from(lvl_len),
                                                ) {
                                                    if let Some((id, after_line)) =
                                                        match_or_parse_ie_end(
                                                            &mut c,
                                                            &mut ie,
                                                            &mut ie_known,
                                                            &mut cur_ie,
                                                        )
                                                    {
                                                        recs.push(PackedRec::new(
                                                            REC_CONSTN, id, name, st, ln,
                                                        ));
                                                        total_exprs = total_exprs.saturating_add(1);
                                                        rest = after_line;
                                                        continue;
                                                    }
                                                }
                                            }
                                            slab.levels.truncate(lvl_start);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            b'b' => {
                if let Some(after_pfx) = rest.strip_prefix(br#"{"bvar":"#) {
                    let mut c = Compact(after_pfx);
                    if let Some(idx) = c.number_u32() {
                        if c.take(br#","ie":"#).is_some() {
                            if let Some((id, after_line)) =
                                match_or_parse_ie_end(&mut c, &mut ie, &mut ie_known, &mut cur_ie)
                            {
                                recs.push(PackedRec::new(REC_BVAR, id, idx, 0, 0));
                                total_exprs = total_exprs.saturating_add(1);
                                rest = after_line;
                                continue;
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        // Fallback: delegate rare, non-canonical, escaped, or malformed line verbatim via `REC_RAW`.
        let line_off = end - rest.len();
        let (raw_line, next_rest) = match memchr(b'\n', rest) {
            Some(nl) => (&rest[..=nl], &rest[nl + 1..]),
            None => (rest, &[][..]),
        };
        if raw_line
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            push_blank(recs);
        } else {
            let off = u32::try_from(line_off).map_err(|_| {
                KernelError::new(
                    "NDJSON_LIMIT",
                    "parallel NDJSON window offset exceeds 4 GiB",
                )
            })?;
            let len = u32::try_from(raw_line.len()).map_err(|_| {
                KernelError::new("NDJSON_LIMIT", "parallel NDJSON line length exceeds 4 GiB")
            })?;
            recs.push(PackedRec::new(REC_RAW, REC_RAW_ID, off, len, 0));
            total_exprs = total_exprs.saturating_add(1);
        }
        rest = next_rest;
    }
    slab.total_exprs = total_exprs;
    Ok(())
}

/// Outlined slow/fallback single-record committer for `REC_RAW`, `REC_CONSTN`, non-ASCII names,
/// `MData`-aliased programs, gaps, and parse errors, keeping the hot `commit_slab` loop compact.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn commit_single_slow_rec(
    parser: &mut NdjsonParser<DirectProgramBuilder>,
    window: &[u8],
    slab: &WorkerSlab,
    i: &mut usize,
    app_run_offset: &mut usize,
    cur_expr: &mut Option<u32>,
    lno: &mut usize,
    non_ws: &mut bool,
) -> Result<(), KernelError> {
    let rec = slab.recs[*i];
    *i += 1;
    let tag = rec.tag();
    parser.expr_map.direct_len = *cur_expr;
    let res: Result<(), KernelError> = match tag {
        REC_APP_RUN => {
            let first_id = rec.id();
            let pair_start = rec.a as usize;
            let pair_len = rec.b as usize;
            let start_off = std::mem::take(app_run_offset);
            let pairs = &slab.app_pairs[pair_start..pair_start + pair_len];
            (|| {
                for (offset, &(fun, arg)) in pairs[start_off..].iter().enumerate() {
                    *lno += 1;
                    *non_ws = true;
                    let id = first_id + (start_off + offset) as u32;
                    let f = parser.get_expr(u64::from(fun), *lno)?;
                    let a = parser.get_expr(u64::from(arg), *lno)?;
                    let e = parser.sink.push_app(f, a)?;
                    parser.expr_map.set(u64::from(id), e.0, *lno)?;
                }
                Ok(())
            })()
        }
        REC_APP => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let f = parser.get_expr(u64::from(rec.a), *lno)?;
                let a = parser.get_expr(u64::from(rec.b), *lno)?;
                let e = parser.sink.push_app(f, a)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_LAM => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let _ = parser.get_name(u64::from(rec.a), *lno)?;
                let t = parser.get_expr(u64::from(rec.b), *lno)?;
                let b = parser.get_expr(u64::from(rec.c), *lno)?;
                let e = parser.sink.push_lam(t, b)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_FORALL => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let _ = parser.get_name(u64::from(rec.a), *lno)?;
                let t = parser.get_expr(u64::from(rec.b), *lno)?;
                let b = parser.get_expr(u64::from(rec.c), *lno)?;
                let e = parser.sink.push_forall(t, b)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_PROJ => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let tn = parser.get_name(u64::from(rec.a), *lno)?;
                let se = parser.get_expr(u64::from(rec.c), *lno)?;
                let e = parser.sink.push_proj(tn, rec.b, se)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_LET => {
            *lno += 1;
            *non_ws = true;
            let [name, ty, val, body] = slab.lets[rec.a as usize];
            (|| {
                let _ = parser.get_name(u64::from(name), *lno)?;
                let t = parser.get_expr(u64::from(ty), *lno)?;
                let v = parser.get_expr(u64::from(val), *lno)?;
                let b = parser.get_expr(u64::from(body), *lno)?;
                let e = parser.sink.push_let(t, v, b)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_NAT_INLINE => {
            *lno += 1;
            *non_ws = true;
            let val = u64::from(rec.a) | (u64::from(rec.b) << 32);
            (|| {
                let e = parser.sink.push_nat_u64(val)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_NAME_STR => {
            *lno += 1;
            *non_ws = true;
            let id = rec.id();
            let pre = rec.a;
            let str_off = rec.b as usize;
            let str_len = rec.c as usize;
            let raw = &window[str_off..str_off + str_len];
            (|| {
                if let Some(ascii) = crate::arena::names::AsciiNameBytes::try_from_ascii(raw) {
                    if let Some(cur_name) = parser.name_map.direct_len() {
                        if id == cur_name && pre < cur_name {
                            let interned = parser.sink.intern_name_ascii(NameId(pre), ascii)?;
                            parser.name_map.set_direct_unchecked_fresh(id, interned.0);
                            return Ok(());
                        }
                    }
                    let parent = parser.get_name(u64::from(pre), *lno)?;
                    let interned = parser.sink.intern_name_ascii(parent, ascii)?;
                    return parser.name_map.set(u64::from(id), interned.0, *lno);
                }
                let s = match std::str::from_utf8(raw) {
                    Ok(s) => s,
                    Err(_) => {
                        let line_start = memrchr(b'\n', &window[..str_off]).map_or(0, |p| p + 1);
                        let line_end = memchr(b'\n', &window[str_off + str_len..])
                            .map_or(window.len(), |rel| str_off + str_len + rel);
                        let line = window[line_start..line_end]
                            .strip_suffix(b"\r")
                            .unwrap_or(&window[line_start..line_end]);
                        return parser.parse_line(line, *lno);
                    }
                };
                if let Some(cur_name) = parser.name_map.direct_len() {
                    if id == cur_name && pre < cur_name {
                        let interned = parser.sink.intern_name_str(NameId(pre), s)?;
                        parser.name_map.set_direct_unchecked_fresh(id, interned.0);
                        return Ok(());
                    }
                }
                let parent = parser.get_name(u64::from(pre), *lno)?;
                let interned = parser.sink.intern_name_str(parent, s)?;
                parser.name_map.set(u64::from(id), interned.0, *lno)
            })()
        }
        REC_NAME_NUM => {
            *lno += 1;
            *non_ws = true;
            let id = rec.id();
            let pre = rec.a;
            let num = u64::from(rec.b) | (u64::from(rec.c) << 32);
            (|| {
                if let Some(cur_name) = parser.name_map.direct_len() {
                    if id == cur_name && pre < cur_name {
                        let interned = parser.sink.intern_name_num(NameId(pre), num)?;
                        parser.name_map.set_direct_unchecked_fresh(id, interned.0);
                        return Ok(());
                    }
                }
                let parent = parser.get_name(u64::from(pre), *lno)?;
                let interned = parser.sink.intern_name_num(parent, num)?;
                parser.name_map.set(u64::from(id), interned.0, *lno)
            })()
        }
        REC_CONST0 => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let n = parser.get_name(u64::from(rec.a), *lno)?;
                let e = parser.sink.push_const(n, &[])?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_CONST1 => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let l0 = parser.get_level(u64::from(rec.b), *lno)?;
                let n = parser.get_name(u64::from(rec.a), *lno)?;
                let e = parser.sink.push_const(n, &[l0])?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_CONST2 => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let l0 = parser.get_level(u64::from(rec.b), *lno)?;
                let l1 = parser.get_level(u64::from(rec.c), *lno)?;
                let n = parser.get_name(u64::from(rec.a), *lno)?;
                let e = parser.sink.push_const(n, &[l0, l1])?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_CONSTN => {
            *lno += 1;
            *non_ws = true;
            let lstart = rec.b as usize;
            let llen = rec.c as usize;
            (|| {
                parser.levels_scratch.clear();
                for &uk in &slab.levels[lstart..lstart + llen] {
                    let l = parser.get_level(u64::from(uk), *lno)?;
                    parser.levels_scratch.push(l);
                }
                let n = parser.get_name(u64::from(rec.a), *lno)?;
                let e = parser.sink.push_const(n, &parser.levels_scratch)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_BVAR => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let e = parser.sink.push_bvar(rec.a)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_SORT => {
            *lno += 1;
            *non_ws = true;
            (|| {
                let l = parser.get_level(u64::from(rec.a), *lno)?;
                let e = parser.sink.push_sort(l)?;
                parser.expr_map.set(u64::from(rec.id()), e.0, *lno)
            })()
        }
        REC_RAW => {
            if rec.id() == REC_BLANKS_ID {
                *lno += rec.a as usize;
                Ok(())
            } else {
                *lno += 1;
                let raw = &window[rec.a as usize..(rec.a as usize + rec.b as usize)];
                if let Some(res) = parser.compact_line(raw, *lno) {
                    let rem = res?;
                    debug_assert!(rem.is_empty());
                    *non_ws = true;
                    Ok(())
                } else {
                    let stripped_nl = raw.strip_suffix(b"\n").unwrap_or(raw);
                    let line = stripped_nl.strip_suffix(b"\r").unwrap_or(stripped_nl);
                    if !line
                        .iter()
                        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                    {
                        *non_ws = true;
                        parser.parse_line(line, *lno)
                    } else {
                        Ok(())
                    }
                }
            }
        }
        _ => unreachable!("unknown PackedRec tag"),
    };
    *cur_expr = parser.expr_map.direct_len;
    res
}

/// Commit a single `WorkerSlab` in exact file order into `NdjsonParser<DirectProgramBuilder>`.
///
/// Reserves `nodes` capacity upfront ONCE per slab from `slab.total_exprs` and hoists
/// `DirectSlabWriter` across all contiguous fast records in ONE single dispatch loop,
/// dropping out to `commit_single_slow_rec` only on `REC_RAW`, `REC_CONSTN`, or rare fallbacks.
fn commit_slab(
    parser: &mut NdjsonParser<DirectProgramBuilder>,
    window: &[u8],
    slab: &WorkerSlab,
    line_no: &mut usize,
    saw_non_ws: &mut bool,
) -> Result<(), KernelError> {
    parser.sink.reserve_slab_exprs(slab.total_exprs as usize);
    let mut cur_expr = parser.expr_map.direct_len;
    let mut lno = *line_no;
    let mut non_ws = *saw_non_ws;
    let recs = &slab.recs;
    let app_pairs = &slab.app_pairs;
    let lets = &slab.lets;

    let res: Result<(), KernelError> = (|| {
        let mut i = 0usize;
        let mut app_run_offset = 0usize;
        // Cold path: executes at most once per file until the mandatory leading `meta` header is
        // committed, adding zero per-record branches to the hot commit loop below.
        while parser.awaiting_meta && i < recs.len() {
            let rec = recs[i];
            match rec.tag() {
                REC_RAW if rec.id() == REC_BLANKS_ID => {
                    lno += rec.a as usize;
                    i += 1;
                }
                REC_RAW => {
                    lno += 1;
                    i += 1;
                    let raw = &window[rec.a as usize..(rec.a as usize + rec.b as usize)];
                    let stripped_nl = raw.strip_suffix(b"\n").unwrap_or(raw);
                    let line = stripped_nl.strip_suffix(b"\r").unwrap_or(stripped_nl);
                    if !line
                        .iter()
                        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
                    {
                        non_ws = true;
                        parser.expr_map.direct_len = cur_expr;
                        parser.parse_line(line, lno)?;
                        cur_expr = parser.expr_map.direct_len;
                    }
                }
                _ => {
                    lno += 1;
                    non_ws = true;
                    return Err(parser.missing_meta_header_err(lno));
                }
            }
        }
        while i < recs.len() {
            if let Some(mut cur) = cur_expr {
                if let Some(mut w) = parser.sink.slab_writer_at(cur) {
                    let name_map = &mut parser.name_map;
                    let level_map = &parser.level_map;
                    while i < recs.len() {
                        let rec = recs[i];
                        match rec.tag() {
                            REC_APP_RUN => {
                                let first_id = rec.id();
                                let pair_start = rec.a as usize;
                                let pair_len = rec.b as usize;
                                if first_id != cur {
                                    break;
                                }
                                let pairs = &app_pairs[pair_start..pair_start + pair_len];
                                let pushed = w.push_app_pairs_checked(pairs);
                                cur += pushed as u32;
                                lno += pushed;
                                if pushed > 0 {
                                    non_ws = true;
                                }
                                if pushed == pair_len {
                                    i += 1;
                                    continue;
                                }
                                app_run_offset = pushed;
                                break;
                            }
                            REC_APP => {
                                if rec.id() == cur && w.push_app_checked(rec.a, rec.b) {
                                    cur += 1;
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_LAM => {
                                if rec.id() == cur
                                    && name_map.get_dense(u64::from(rec.a)).is_some()
                                    && w.push_lam_checked(rec.b, rec.c)
                                {
                                    cur += 1;
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_FORALL => {
                                if rec.id() == cur
                                    && name_map.get_dense(u64::from(rec.a)).is_some()
                                    && w.push_forall_checked(rec.b, rec.c)
                                {
                                    cur += 1;
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_CONST0 => {
                                if rec.id() == cur {
                                    if let Some(name_id) = name_map.get_dense(u64::from(rec.a)) {
                                        if w.push_const_0_checked(name_id) {
                                            cur += 1;
                                            i += 1;
                                            lno += 1;
                                            non_ws = true;
                                            continue;
                                        }
                                    }
                                }
                                break;
                            }
                            REC_CONST1 => {
                                if rec.id() == cur {
                                    if let (Some(name_id), Some(l0)) = (
                                        name_map.get_dense(u64::from(rec.a)),
                                        level_map.get_dense(u64::from(rec.b)),
                                    ) {
                                        if w.push_const_1_checked(name_id, l0) {
                                            cur += 1;
                                            i += 1;
                                            lno += 1;
                                            non_ws = true;
                                            continue;
                                        }
                                    }
                                }
                                break;
                            }
                            REC_CONST2 => {
                                if rec.id() == cur {
                                    if let (Some(name_id), Some(l0), Some(l1)) = (
                                        name_map.get_dense(u64::from(rec.a)),
                                        level_map.get_dense(u64::from(rec.b)),
                                        level_map.get_dense(u64::from(rec.c)),
                                    ) {
                                        if w.push_const_2_checked(name_id, l0, l1) {
                                            cur += 1;
                                            i += 1;
                                            lno += 1;
                                            non_ws = true;
                                            continue;
                                        }
                                    }
                                }
                                break;
                            }
                            REC_PROJ => {
                                if rec.id() == cur {
                                    if let Some(tn) = name_map.get_dense(u64::from(rec.a)) {
                                        if w.push_proj_checked(tn, rec.b, rec.c) {
                                            cur += 1;
                                            i += 1;
                                            lno += 1;
                                            non_ws = true;
                                            continue;
                                        }
                                    }
                                }
                                break;
                            }
                            REC_LET => {
                                let [name, ty, val, body] = lets[rec.a as usize];
                                if rec.id() == cur
                                    && name_map.get_dense(u64::from(name)).is_some()
                                    && w.push_let_checked(ty, val, body)
                                {
                                    cur += 1;
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_NAT_INLINE => {
                                let val = u64::from(rec.a) | (u64::from(rec.b) << 32);
                                if rec.id() == cur && w.push_nat_u64_checked(val) {
                                    cur += 1;
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_BVAR => {
                                if rec.id() == cur && w.push_bvar_checked(rec.a) {
                                    cur += 1;
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_SORT => {
                                if rec.id() == cur {
                                    if let Some(lvl) = level_map.get_dense(u64::from(rec.a)) {
                                        if w.push_sort_checked(lvl) {
                                            cur += 1;
                                            i += 1;
                                            lno += 1;
                                            non_ws = true;
                                            continue;
                                        }
                                    }
                                }
                                break;
                            }
                            REC_NAME_STR => {
                                let id = rec.id();
                                let pre = rec.a;
                                let str_off = rec.b as usize;
                                let str_len = rec.c as usize;
                                let raw = &window[str_off..str_off + str_len];
                                if let Some(ascii) =
                                    crate::arena::names::AsciiNameBytes::try_from_ascii(raw)
                                {
                                    if name_map.direct_len() == Some(id) && pre < id {
                                        let interned = w.intern_name_ascii(NameId(pre), ascii)?;
                                        name_map.set_direct_unchecked_fresh(id, interned.0);
                                        i += 1;
                                        lno += 1;
                                        non_ws = true;
                                        continue;
                                    }
                                }
                                break;
                            }
                            REC_NAME_NUM => {
                                let id = rec.id();
                                let pre = rec.a;
                                if name_map.direct_len() == Some(id) && pre < id {
                                    let num = u64::from(rec.b) | (u64::from(rec.c) << 32);
                                    let interned = w.intern_name_num(NameId(pre), num)?;
                                    name_map.set_direct_unchecked_fresh(id, interned.0);
                                    i += 1;
                                    lno += 1;
                                    non_ws = true;
                                    continue;
                                }
                                break;
                            }
                            REC_RAW => {
                                if rec.id() == REC_BLANKS_ID {
                                    lno += rec.a as usize;
                                    i += 1;
                                    continue;
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    cur_expr = Some(cur);
                    if i >= recs.len() {
                        break;
                    }
                }
            }
            commit_single_slow_rec(
                parser,
                window,
                slab,
                &mut i,
                &mut app_run_offset,
                &mut cur_expr,
                &mut lno,
                &mut non_ws,
            )?;
        }
        Ok(())
    })();

    parser.expr_map.direct_len = cur_expr;
    *line_no = lno;
    *saw_non_ws = non_ws;
    res
}

/// Drain the remainder of `reader` into `hasher` while enforcing `max_bytes`.
fn drain_for_sha256<R: Read>(
    reader: &mut R,
    total_bytes: &mut u64,
    max_bytes: u64,
    source_label: &str,
    hasher: &mut crate::receipt::Sha256,
) -> Result<(), KernelError> {
    let mut scratch = vec![0u8; 64 * 1024];
    loop {
        let remaining_plus_one = max_bytes.saturating_sub(*total_bytes).saturating_add(1);
        let max_read = scratch
            .len()
            .min(usize::try_from(remaining_plus_one).unwrap_or(usize::MAX));
        let n = match reader.read(&mut scratch[..max_read]) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "NDJSON_IO",
                    format!("{source_label}: {e}"),
                ));
            }
        };
        let next_total = total_bytes.saturating_add(n as u64);
        if next_total > max_bytes {
            return Err(stream_limit_err(source_label, max_bytes));
        }
        *total_bytes = next_total;
        hasher.update(&scratch[..n]);
    }
}

/// Read the next window of complete lines (plus carry-line reassembly) into reusable `raw`
/// without zero-filling on every window. Returns `Ok((valid_len, eof))`.
#[allow(clippy::too_many_arguments)]
fn read_next_window<R: Read>(
    reader: &mut R,
    raw: &mut Vec<u8>,
    carry: &mut Vec<u8>,
    window_bytes: usize,
    max_bytes: u64,
    max_line_bytes: usize,
    source_label: &str,
    total_bytes: &mut u64,
    hasher: &mut Option<crate::receipt::Sha256>,
    stop_parse: &AtomicBool,
) -> Result<(usize, bool), KernelError> {
    if raw.len() > window_bytes.saturating_mul(2) && carry.len() <= window_bytes {
        raw.truncate(window_bytes);
        raw.shrink_to(window_bytes);
    }
    let mut filled = 0usize;
    if !carry.is_empty() {
        if raw.len() < carry.len() {
            let need = carry.len() - raw.len();
            if raw.try_reserve(need).is_err() {
                return Err(line_oom_err(source_label));
            }
            raw.resize(carry.len(), 0);
        }
        raw[..carry.len()].copy_from_slice(carry);
        filled = carry.len();
        carry.clear();
        if carry.capacity() > 64 * 1024 {
            carry.shrink_to(4_096);
        }
    }

    let mut eof = false;

    loop {
        if stop_parse.load(Ordering::Acquire) {
            return Ok((0, false));
        }
        if filled >= window_bytes {
            if memrchr(b'\n', &raw[..filled]).is_some() {
                break;
            }
            // Single line spanning beyond `window_bytes`: enforce `max_line_bytes` before growing.
            if filled > max_line_bytes {
                return Err(line_limit_err(source_label, max_line_bytes));
            }
        }
        let target_end = if filled < window_bytes {
            window_bytes
        } else {
            let extra = window_bytes.clamp(1, 256 * 1024);
            filled
                .saturating_add(extra)
                .min(max_line_bytes.saturating_add(1))
        };
        let stream_rem_plus_one = max_bytes.saturating_sub(*total_bytes).saturating_add(1);
        let max_read = target_end
            .saturating_sub(filled)
            .min(usize::try_from(stream_rem_plus_one).unwrap_or(usize::MAX))
            .max(1);

        let needed_len = filled.saturating_add(max_read);
        if raw.len() < needed_len {
            let grow = needed_len - raw.len();
            if raw.try_reserve(grow).is_err() {
                return Err(line_oom_err(source_label));
            }
            raw.resize(needed_len, 0);
        }

        let n = match reader.read(&mut raw[filled..filled + max_read]) {
            Ok(0) => {
                eof = true;
                break;
            }
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "NDJSON_IO",
                    format!("{source_label}: {e}"),
                ));
            }
        };

        let next_total = total_bytes.saturating_add(n as u64);
        if next_total > max_bytes {
            return Err(stream_limit_err(source_label, max_bytes));
        }
        *total_bytes = next_total;
        if let Some(h) = hasher.as_mut() {
            h.update(&raw[filled..filled + n]);
        }
        filled += n;
    }

    if filled == 0 {
        return Ok((0, eof));
    }

    if let Some(last_nl) = memrchr(b'\n', &raw[..filled]) {
        let split = last_nl + 1;
        validate_line_lengths(&raw[..split], source_label, max_line_bytes)?;
        let rem = &raw[split..filled];
        if !rem.is_empty() {
            if rem.len() > max_line_bytes {
                return Err(line_limit_err(source_label, max_line_bytes));
            }
            if eof {
                return Ok((filled, true));
            }
            if carry.try_reserve(rem.len()).is_err() {
                return Err(line_oom_err(source_label));
            }
            carry.extend_from_slice(rem);
        }
        Ok((split, eof))
    } else {
        // No newline in entire buffer (must be EOF; otherwise loop kept reading or threw line limit).
        if filled > max_line_bytes {
            return Err(line_limit_err(source_label, max_line_bytes));
        }
        Ok((filled, eof))
    }
}

/// Core bounded sliding-window parallel NDJSON parser for any `Read + Send` source.
#[allow(clippy::too_many_arguments)]
pub(super) fn parse_ndjson_reader_direct_parallel_with_window<R: Read + Send>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    max_line_bytes: usize,
    window_bytes: usize,
    source_label: &str,
    compute_sha256: bool,
    policy: CheckPolicy,
    num_threads: usize,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    let clamped_hint = size_hint.min(usize::try_from(max_bytes).unwrap_or(usize::MAX));
    let window_bytes = window_bytes.clamp(1, u32::MAX as usize);
    let max_line_bytes = max_line_bytes.min(u32::MAX as usize);
    let initial_raw_cap = if clamped_hint > 0 {
        clamped_hint.saturating_add(1).min(window_bytes)
    } else {
        window_bytes.min(64 * 1024)
    };
    let total_threads = num_threads.clamp(2, 8);
    let parse_workers = total_threads - 1;

    let mut parser = NdjsonParser::with_input_len_direct(clamped_hint, policy);
    let mut line_no = 0usize;
    let mut saw_non_ws = false;
    let mut parse_err: Option<KernelError> = None;
    let stop_parse = AtomicBool::new(false);

    let coord_res: Result<(u64, Option<String>), KernelError> = std::thread::scope(|scope| {
        let (ready_tx, ready_rx) = mpsc::sync_channel::<WindowJob>(0);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<WindowJob>(1);
        let _ = recycle_tx.send(WindowJob::new(parse_workers, initial_raw_cap));

        let stop_ref = &stop_parse;
        let coord = scope.spawn(move || -> Result<(u64, Option<String>), KernelError> {
            let mut cur_job = WindowJob::new(parse_workers, initial_raw_cap);
            let mut carry: Vec<u8> = Vec::new();
            let mut total_bytes: u64 = 0;
            let mut hasher = compute_sha256.then(crate::receipt::Sha256::new);
            let helper_count = parse_workers.saturating_sub(1);

            let res: Result<(), KernelError> = std::thread::scope(|p_scope| {
                type HelperTask = (Arc<Vec<u8>>, usize, usize, WorkerSlab);
                let mut task_txs: Vec<mpsc::SyncSender<HelperTask>> =
                    Vec::with_capacity(helper_count);
                let mut done_rxs: Vec<mpsc::Receiver<Result<WorkerSlab, KernelError>>> =
                    Vec::with_capacity(helper_count);
                for _ in 0..helper_count {
                    let (task_tx, task_rx) = mpsc::sync_channel::<HelperTask>(0);
                    let (done_tx, done_rx) =
                        mpsc::sync_channel::<Result<WorkerSlab, KernelError>>(0);
                    p_scope.spawn(move || {
                        while let Ok((raw_arc, start, end, mut slab)) = task_rx.recv() {
                            let parse_res = parse_chunk_to_slab(&raw_arc, start, end, &mut slab);
                            // Release our `Arc` clone before replying so coordinator regains
                            // unique ownership (`Arc::try_unwrap`) with zero reallocation.
                            drop(raw_arc);
                            let msg = parse_res.map(|()| slab);
                            if done_tx.send(msg).is_err() {
                                break;
                            }
                        }
                    });
                    task_txs.push(task_tx);
                    done_rxs.push(done_rx);
                }

                loop {
                    if stop_ref.load(Ordering::Acquire) {
                        if let Some(h) = hasher.as_mut() {
                            drain_for_sha256(reader, &mut total_bytes, max_bytes, source_label, h)?;
                        }
                        break;
                    }
                    let mut raw_vec = Arc::try_unwrap(cur_job.raw).unwrap_or_default();
                    let read_res = read_next_window(
                        reader,
                        &mut raw_vec,
                        &mut carry,
                        window_bytes,
                        max_bytes,
                        max_line_bytes,
                        source_label,
                        &mut total_bytes,
                        &mut hasher,
                        stop_ref,
                    );
                    let (valid_len, eof) = match read_res {
                        Ok(pair) => pair,
                        Err(e) => {
                            cur_job.raw = Arc::new(raw_vec);
                            return Err(e);
                        }
                    };
                    let raw_arc = Arc::new(raw_vec);
                    if stop_ref.load(Ordering::Acquire) {
                        cur_job.raw = raw_arc;
                        if let Some(h) = hasher.as_mut() {
                            drain_for_sha256(reader, &mut total_bytes, max_bytes, source_label, h)?;
                        }
                        break;
                    }
                    if valid_len == 0 {
                        cur_job.raw = raw_arc;
                        if eof {
                            break;
                        }
                        continue;
                    }
                    cur_job.valid_len = valid_len;
                    let ranges = split_window_at_newlines(&raw_arc[..valid_len], parse_workers);
                    let active = ranges.len();
                    for slab in &mut cur_job.slabs[active..] {
                        slab.recs.clear();
                    }
                    if active == 1 {
                        let (s, e) = ranges[0];
                        parse_chunk_to_slab(&raw_arc[..valid_len], s, e, &mut cur_job.slabs[0])?;
                    } else if active > 1 {
                        for (idx, &(s, e)) in ranges[1..active].iter().enumerate() {
                            let slab = std::mem::take(&mut cur_job.slabs[idx + 1]);
                            let _ = task_txs[idx].send((Arc::clone(&raw_arc), s, e, slab));
                        }
                        let (s0, e0) = ranges[0];
                        let mut chunk_err =
                            parse_chunk_to_slab(&raw_arc[..valid_len], s0, e0, &mut cur_job.slabs[0])
                                .err();
                        for idx in 0..(active - 1) {
                            match done_rxs[idx].recv() {
                                Ok(Ok(done_slab)) => cur_job.slabs[idx + 1] = done_slab,
                                Ok(Err(err)) => {
                                    if chunk_err.is_none() {
                                        chunk_err = Some(err);
                                    }
                                }
                                Err(_) => {
                                    if chunk_err.is_none() {
                                        chunk_err = Some(KernelError::new(
                                            "NDJSON_IO",
                                            format!(
                                                "{source_label}: parallel NDJSON parse helper exited unexpectedly"
                                            ),
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some(err) = chunk_err {
                            cur_job.raw = raw_arc;
                            return Err(err);
                        }
                    }
                    cur_job.raw = raw_arc;

                    if ready_tx.send(cur_job).is_err() {
                        if let Some(h) = hasher.as_mut() {
                            drain_for_sha256(reader, &mut total_bytes, max_bytes, source_label, h)?;
                        }
                        break;
                    }
                    if eof {
                        break;
                    }
                    match recycle_rx.recv() {
                        Ok(recycled) => cur_job = recycled,
                        Err(_) => {
                            if let Some(h) = hasher.as_mut() {
                                drain_for_sha256(
                                    reader,
                                    &mut total_bytes,
                                    max_bytes,
                                    source_label,
                                    h,
                                )?;
                            }
                            break;
                        }
                    }
                }
                drop(task_txs);
                Ok(())
            });
            res?;
            let sha256 = hasher.map(|h| crate::receipt::bytes_to_hex(&h.finalize()));
            Ok((total_bytes, sha256))
        });

        let mut committed_bytes: u64 = 0;
        while let Ok(job) = ready_rx.recv() {
            let valid = &job.raw[..job.valid_len];
            let mut failed = false;
            for slab in &job.slabs {
                if slab.recs.is_empty() {
                    continue;
                }
                if let Err(err) =
                    commit_slab(&mut parser, valid, slab, &mut line_no, &mut saw_non_ws)
                {
                    parse_err = Some(err);
                    stop_parse.store(true, Ordering::Release);
                    failed = true;
                    break;
                }
            }
            if failed {
                break;
            }
            committed_bytes = committed_bytes.saturating_add(job.valid_len as u64);
            let _ = recycle_tx.send(job);
        }
        drop(ready_rx);
        drop(recycle_tx);

        match coord.join() {
            Ok(Ok((total_bytes, sha256))) => Ok((total_bytes, sha256)),
            Ok(Err(err)) => {
                // When not computing SHA-256 and main already recorded an earlier window's
                // parse error, preserve single-threaded early-stop precedence over read-ahead
                // `NDJSON_LIMIT` from a later window.
                if parse_err.is_some() && !compute_sha256 && err.code == "NDJSON_LIMIT" {
                    Ok((committed_bytes, None))
                } else {
                    Err(err)
                }
            }
            Err(_) => Err(KernelError::new(
                "NDJSON_IO",
                format!("{source_label}: parallel NDJSON reader worker panicked"),
            )),
        }
    });

    let (bytes_read, sha256) = coord_res?;
    let summary = NdjsonStreamSummary {
        bytes_read,
        has_records: saw_non_ws,
        sha256,
    };
    let awaiting_meta = parser.awaiting_meta;
    let (sink, _) = parser.into_sink();
    let result = match parse_err {
        Some(err) => Err(err),
        None if awaiting_meta => Err(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
        None => Ok(sink.finish()),
    };
    Ok((result, summary))
}

/// Bounded sliding-window parallel NDJSON parser using default 16 MiB window and 64 MiB line limit.
pub(super) fn parse_ndjson_reader_direct_parallel<R: Read + Send>(
    reader: &mut R,
    size_hint: usize,
    max_bytes: u64,
    source_label: &str,
    compute_sha256: bool,
    policy: CheckPolicy,
    num_threads: usize,
) -> Result<(Result<DirectProgram, KernelError>, NdjsonStreamSummary), KernelError> {
    parse_ndjson_reader_direct_parallel_with_window(
        reader,
        size_hint,
        max_bytes,
        DEFAULT_MAX_NDJSON_LINE_BYTES,
        PARALLEL_WINDOW_BYTES,
        source_label,
        compute_sha256,
        policy,
        num_threads,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v9_fast_app_run_slab_9_carry_and_bailout() {
        let mut ie = AsciiIe::new();
        let mut cur_ie = 100_099_998u32;
        ie.sync(cur_ie);
        assert_eq!(ie.tot, 11);
        let stream = concat!(
            "{\"app\":{\"arg\":0,\"fn\":100099997},\"ie\":100099998}\n",
            "{\"app\":{\"arg\":100099998,\"fn\":12345678},\"ie\":100099999}\n",
            "{\"app\":{\"arg\":100099999,\"fn\":100099998},\"ie\":100100000}\n",
            "{\"app\":{\"arg\":100100000,\"fn\":100099999},\"ie\":100100001}\n",
            "{\"app\":{\"arg\":0,\"fn\":0},\"ie\":100200002}\n",
            "{\"bvar\":0,\"ie\":100100003}________________________________________________________________________\n"
        );
        let mut app_pairs = Vec::new();
        let mut recs = Vec::new();
        let rem = fast_app_run_slab_9(
            stream.as_bytes(),
            &mut cur_ie,
            &mut ie,
            &mut app_pairs,
            &mut recs,
        );
        assert_eq!(cur_ie, 100_100_002);
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0].tag(), REC_APP_RUN);
        assert_eq!(recs[0].id(), 100_099_998);
        assert_eq!(recs[0].a, 0);
        assert_eq!(recs[0].b, 4);
        assert_eq!(
            app_pairs,
            vec![
                (100_099_997, 0),
                (12_345_678, 100_099_998),
                (100_099_998, 100_099_999),
                (100_099_999, 100_100_000),
            ]
        );
        assert!(rem.starts_with(b"{\"app\":{\"arg\":0,\"fn\":0},\"ie\":100200002}"));

        // Full `parse_chunk_to_slab` integration across `99_999_999 -> 100_000_002` width jump.
        let mut slab = WorkerSlab::default();
        let chunk = concat!(
            "{\"app\":{\"arg\":1,\"fn\":2},\"ie\":99999998}\n",
            "{\"app\":{\"arg\":99999998,\"fn\":2},\"ie\":99999999}\n",
            "{\"app\":{\"arg\":99999999,\"fn\":99999998},\"ie\":100000000}\n",
            "{\"app\":{\"arg\":100000000,\"fn\":99999999},\"ie\":100000001}\n",
            "{\"app\":{\"arg\":100000001,\"fn\":100000000},\"ie\":100000002}\n",
            "{\"bvar\":0,\"ie\":100000003}________________________________________________________________________\n"
        );
        parse_chunk_to_slab(chunk.as_bytes(), 0, chunk.len(), &mut slab).unwrap();
        let run_9_count: u32 = slab
            .recs
            .iter()
            .filter(|r| r.tag() == REC_APP_RUN && r.id() >= 100_000_000)
            .map(|r| r.b)
            .sum();
        assert_eq!(run_9_count, 3);

        // `SLAB9_LIMIT` boundary: stops cleanly at `268_435_400` without overshooting `MAX_PACKED_ID`.
        let mut ie_lim = AsciiIe::new();
        let mut cur_lim = SLAB9_LIMIT - 2;
        ie_lim.sync(cur_lim);
        let lim_stream = concat!(
            "{\"app\":{\"arg\":0,\"fn\":1},\"ie\":268435398}\n",
            "{\"app\":{\"arg\":0,\"fn\":2},\"ie\":268435399}\n",
            "{\"app\":{\"arg\":0,\"fn\":3},\"ie\":268435400}\n",
            "{\"bvar\":0,\"ie\":268435401}________________________________________________________________________\n"
        );
        let mut lim_pairs = Vec::new();
        let mut lim_recs = Vec::new();
        let lim_rem = fast_app_run_slab_9(
            lim_stream.as_bytes(),
            &mut cur_lim,
            &mut ie_lim,
            &mut lim_pairs,
            &mut lim_recs,
        );
        assert_eq!(cur_lim, SLAB9_LIMIT);
        assert_eq!(lim_pairs, vec![(1, 0), (2, 0)]);
        assert_eq!(lim_recs.len(), 1);
        assert_eq!(lim_recs[0].id(), SLAB9_LIMIT - 2);
        assert_eq!(lim_recs[0].b, 2);
        assert!(lim_rem.starts_with(b"{\"app\":{\"arg\":0,\"fn\":3},\"ie\":268435400}"));
    }

    #[test]
    fn v11_fast_app_run_slab_9_mixed_widths_and_fast_name_run_slab() {
        // 1. Exercise all zero-tzcnt mixed width branches in `fast_app_run_slab_9`:
        //    (9,9), (9,8), (8,9), (8,8), (9,<8), (<8,9), (<8,<8), plus wrong `ie` bailout.
        let mut ie = AsciiIe::new();
        let mut cur_ie = 100_000_000u32;
        ie.sync(cur_ie);
        let stream = concat!(
            "{\"app\":{\"arg\":100000001,\"fn\":100000002},\"ie\":100000000}\n", // (9,9)
            "{\"app\":{\"arg\":100000001,\"fn\":12345678},\"ie\":100000001}\n",  // (9,8)
            "{\"app\":{\"arg\":12345678,\"fn\":100000002},\"ie\":100000002}\n",  // (8,9)
            "{\"app\":{\"arg\":12345678,\"fn\":87654321},\"ie\":100000003}\n",   // (8,8)
            "{\"app\":{\"arg\":100000001,\"fn\":42},\"ie\":100000004}\n",        // (9,<8)
            "{\"app\":{\"arg\":42,\"fn\":100000002},\"ie\":100000005}\n",        // (<8,9)
            "{\"app\":{\"arg\":7,\"fn\":9},\"ie\":100000006}\n",                 // (<8,<8)
            "{\"app\":{\"arg\":100000001,\"fn\":100000002},\"ie\":100000099}\n", // bad ie bailout
            "{\"bvar\":0,\"ie\":100000008}________________________________________________________________________\n"
        );
        let mut app_pairs = Vec::new();
        let mut recs = Vec::new();
        let rem = fast_app_run_slab_9(
            stream.as_bytes(),
            &mut cur_ie,
            &mut ie,
            &mut app_pairs,
            &mut recs,
        );
        assert_eq!(cur_ie, 100_000_007);
        assert_eq!(
            app_pairs,
            vec![
                (100_000_002, 100_000_001),
                (12_345_678, 100_000_001),
                (100_000_002, 12_345_678),
                (87_654_321, 12_345_678),
                (42, 100_000_001),
                (100_000_002, 42),
                (9, 7),
            ]
        );
        assert!(rem.starts_with(b"{\"app\":{\"arg\":100000001,\"fn\":100000002},\"ie\":100000099}"));

        // 2. Exercise `fast_name_run_slab` SWAR `in+str` and `in+num` + malformed bailout.
        let mut slab = WorkerSlab::default();
        let name_stream = concat!(
            "{\"in\":10,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
            "{\"in\":11,\"str\":{\"pre\":10,\"str\":\"exact_16_chars__\"}}\n",
            "{\"in\":12,\"num\":{\"i\":777,\"pre\":11}}\n",
            "{\"in\":13,\"str\":{\"pre\":0,\"str\":\"has\\\"escape\"}}\n",
            "{\"in\":14,\"str\":{\"pre\":0,\"str\":\"padding_bytes_to_exceed_64_byte_swar_window\"}}\n"
        );
        parse_chunk_to_slab(name_stream.as_bytes(), 0, name_stream.len(), &mut slab).unwrap();
        assert_eq!(slab.recs.len(), 5);
        assert_eq!(slab.recs[0].tag(), REC_NAME_STR);
        assert_eq!(slab.recs[0].id(), 10);
        assert_eq!(slab.recs[1].tag(), REC_NAME_STR);
        assert_eq!(slab.recs[1].id(), 11);
        assert_eq!(slab.recs[2].tag(), REC_NAME_NUM);
        assert_eq!(slab.recs[2].id(), 12);
        assert_eq!(slab.recs[2].b, 777);
        // Line 13 has an escaped quote -> must fall back cleanly to `REC_RAW`.
        assert_eq!(slab.recs[3].tag(), REC_RAW);
        assert_eq!(slab.recs[3].id(), REC_RAW_ID);
    }

    #[test]
    fn blueprint1_packed_proj_let_nat_inline_total_exprs_and_error_parity() {
        let mut slab = WorkerSlab::default();
        let chunk = concat!(
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"S\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
            "\n",
            "   \t\r\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"bvar\":0,\"ie\":1}\n",
            "{\"ie\":2,\"natVal\":\"0\"}\n",
            "{\"ie\":3,\"natVal\":\"4294967296\"}\n",
            "{\"ie\":4,\"proj\":{\"idx\":2,\"struct\":1,\"typeName\":1}}\n",
            "{\"ie\":5,\"letE\":{\"body\":1,\"name\":2,\"nondep\":false,\"type\":0,\"value\":2}}\n",
            "{\"ie\":6,\"letE\":{\"body\":1,\"name\":2,\"nondep\":true,\"type\":0,\"value\":3}}\n",
            // Leading zero and 20-digit natVal MUST fall back to REC_RAW for authoritative schema.rs handling.
            "{\"ie\":7,\"natVal\":\"01\"}\n",
            "{\"ie\":8,\"natVal\":\"18446744073709551615\"}\n",
            "{\"ie\":9,\"natVal\":\"999999999999999999999999999999\"}\n"
        );
        parse_chunk_to_slab(chunk.as_bytes(), 0, chunk.len(), &mut slab).unwrap();
        // 2 names + 1 blank run (2 lines) + 7 packed exprs + 3 raw exprs = 13 recs.
        assert_eq!(slab.recs.len(), 13);
        assert_eq!(slab.recs[2].tag(), REC_RAW);
        assert_eq!(slab.recs[2].id(), REC_BLANKS_ID);
        assert_eq!(slab.recs[2].a, 2);
        assert_eq!(slab.recs[3].tag(), REC_SORT);
        assert_eq!(slab.recs[4].tag(), REC_BVAR);
        assert_eq!(slab.recs[5].tag(), REC_NAT_INLINE);
        assert_eq!(slab.recs[5].a, 0);
        assert_eq!(slab.recs[5].b, 0);
        assert_eq!(slab.recs[6].tag(), REC_NAT_INLINE);
        assert_eq!(slab.recs[6].a, 0);
        assert_eq!(slab.recs[6].b, 1); // 1 << 32 == 4294967296
        assert_eq!(slab.recs[7].tag(), REC_PROJ);
        assert_eq!((slab.recs[7].a, slab.recs[7].b, slab.recs[7].c), (1, 2, 1));
        assert_eq!(slab.recs[8].tag(), REC_LET);
        assert_eq!(slab.recs[9].tag(), REC_LET);
        assert_eq!(slab.lets, vec![[2, 0, 2, 1], [2, 0, 3, 1]]);
        // Leading-zero and >=20-digit natVals fall back cleanly to REC_RAW.
        assert_eq!(slab.recs[10].tag(), REC_RAW);
        assert_eq!(slab.recs[10].id(), REC_RAW_ID);
        assert_eq!(slab.recs[11].tag(), REC_RAW);
        assert_eq!(slab.recs[12].tag(), REC_RAW);
        assert_eq!(slab.total_exprs, 10);

        // End-to-end commit parity with serial parser (including invalid leading-zero line number).
        let valid_stream = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"S\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
            "\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"bvar\":0,\"ie\":1}\n",
            "{\"ie\":2,\"natVal\":\"0\"}\n",
            "{\"ie\":3,\"natVal\":\"4294967296\"}\n",
            "{\"ie\":4,\"proj\":{\"idx\":2,\"struct\":1,\"typeName\":1}}\n",
            "{\"ie\":5,\"letE\":{\"body\":1,\"name\":2,\"nondep\":false,\"type\":0,\"value\":2}}\n",
            "{\"ie\":6,\"letE\":{\"body\":1,\"name\":2,\"nondep\":true,\"type\":0,\"value\":3}}\n",
            "{\"ie\":7,\"natVal\":\"18446744073709551615\"}\n"
        );
        let mut cursor = std::io::Cursor::new(valid_stream.as_bytes());
        let (par_res, par_sum) = parse_ndjson_reader_direct_parallel_with_window(
            &mut cursor,
            valid_stream.len(),
            1024 * 1024,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            128,
            "<test>",
            true,
            CheckPolicy::StrictArena,
            4,
        )
        .unwrap();
        let par_prog = par_res.unwrap();
        let mut ser_cursor = std::io::Cursor::new(valid_stream.as_bytes());
        let (ser_res, ser_sum) = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut ser_cursor,
            valid_stream.len(),
            1024 * 1024,
            "<test>",
            true,
            CheckPolicy::StrictArena,
        )
        .unwrap();
        let ser_prog = ser_res.unwrap();
        assert_eq!(par_prog.expr_count(), ser_prog.expr_count());
        assert_eq!(par_prog.name_count(), ser_prog.name_count());
        assert_eq!(par_sum.sha256, ser_sum.sha256);

        // Leading zero natVal error line number parity.
        let bad_stream = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "\n",
            "{\"ie\":1,\"natVal\":\"01\"}\n"
        );
        let mut b_par = std::io::Cursor::new(bad_stream.as_bytes());
        let par_err = parse_ndjson_reader_direct_parallel_with_window(
            &mut b_par,
            bad_stream.len(),
            1024 * 1024,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            64,
            "<bad>",
            false,
            CheckPolicy::StrictArena,
            4,
        )
        .unwrap()
        .0
        .unwrap_err();
        let mut b_ser = std::io::Cursor::new(bad_stream.as_bytes());
        let ser_err = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut b_ser,
            bad_stream.len(),
            1024 * 1024,
            "<bad>",
            false,
            CheckPolicy::StrictArena,
        )
        .unwrap()
        .0
        .unwrap_err();
        assert_eq!(par_err.code, ser_err.code);
        assert_eq!(par_err.detail, ser_err.detail);

        // Undefined binder name in REC_LET must fail with exact serial error parity.
        let bad_let = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"bvar\":0,\"ie\":1}\n",
            "{\"ie\":2,\"letE\":{\"body\":1,\"name\":999,\"nondep\":false,\"type\":0,\"value\":1}}\n"
        );
        let mut l_par = std::io::Cursor::new(bad_let.as_bytes());
        let l_par_err = parse_ndjson_reader_direct_parallel_with_window(
            &mut l_par,
            bad_let.len(),
            1024 * 1024,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            64,
            "<bad_let>",
            false,
            CheckPolicy::StrictArena,
            4,
        )
        .unwrap()
        .0
        .unwrap_err();
        let mut l_ser = std::io::Cursor::new(bad_let.as_bytes());
        let l_ser_err = crate::parse::ndjson::parse_ndjson_reader_direct_with_summary(
            &mut l_ser,
            bad_let.len(),
            1024 * 1024,
            "<bad_let>",
            false,
            CheckPolicy::StrictArena,
        )
        .unwrap()
        .0
        .unwrap_err();
        assert_eq!(l_par_err.code, l_ser_err.code);
        assert_eq!(l_par_err.detail, l_ser_err.detail);
    }
}
