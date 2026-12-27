//! Zero-serde, zero-unsafe streaming parser for Goldbach `"KPRF\x01"` binary proof bundles.
//!
//! Wire format matches `KProof` in `CheckLemma.lean`: a bottom-up acyclic DAG of
//! `Name`, `Level`, `Expr`, module metadata (`module` + `extras`), and `ConstantInfo`
//! declarations encoded with LEB128 varints.

use crate::arena::intern::GlobalArena;
use crate::parse::reexport::{
    merge_reexports, merge_reexports_daemon_with_demoted, ReexportMergeDelta,
};
use crate::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelError,
    LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;
use rustc_hash::{FxHashMap, FxHashSet};
#[cfg(feature = "native-io")]
use std::path::Path;
#[cfg(feature = "native-io")]
use std::time::Instant;

#[derive(Clone, Copy)]
struct ParseClock {
    #[cfg(feature = "native-io")]
    start: Instant,
}

impl ParseClock {
    #[inline]
    fn now() -> Self {
        Self {
            #[cfg(feature = "native-io")]
            start: Instant::now(),
        }
    }

    #[inline]
    fn elapsed_ms(self) -> f64 {
        #[cfg(feature = "native-io")]
        {
            self.start.elapsed().as_secs_f64() * 1000.0
        }
        #[cfg(not(feature = "native-io"))]
        {
            0.0
        }
    }
}

/// Exact 5-byte magic prefix for KProof v1 binary modules.
pub const KPROOF_MAGIC: &[u8; 5] = b"KPRF\x01";
/// Maximum allowed entries in the Name DAG table (including index 0 anonymous root).
pub const MAX_NAMES: usize = 2_000_000;
/// Maximum allowed entries in the Level DAG table (including index 0 zero root).
pub const MAX_LEVELS: usize = 500_000;
/// Maximum allowed entries in the Expr DAG table.
pub const MAX_EXPRS: usize = 50_000_000;
/// Maximum allowed constant declarations per KProof module.
pub const MAX_CONSTANTS: usize = 200_000;
/// Maximum allowed length for indexed lists and recursor rule lists.
pub const MAX_LIST_LEN: usize = 100_000;
/// Maximum allowed byte length for UTF-8 strings (`Name::Str` and `Expr::LitStr`).
pub const MAX_STR_BYTES: usize = 4 * 1024 * 1024;
/// Default maximum byte length allowed when loading a `.kproof` file from disk (256 MiB).
pub const DEFAULT_MAX_KPROOF_FILE_BYTES: u64 = 256 * 1024 * 1024;

const MAX_PREALLOC_ELEMS: usize = 65_536;
const MAX_BIGNAT_BYTES: usize = 65_536;
const MAX_GLOBAL_EXPR_SPACE: usize = 0x8000_0000;

/// Decoded module metadata header for a `"KPRF\x01"` binary proof bundle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KProofHeader {
    /// Format version byte from the 5-byte magic (`1` for `b"KPRF\x01"`).
    pub version: u8,
    /// Interned `NameId` of the module declared in this bundle.
    pub module: NameId,
    /// Dotted module name string.
    pub module_name: String,
    /// Extra/auxiliary constant names recorded in the module header.
    pub extras: Vec<NameId>,
}

/// Summary statistics produced by loading a `.kproof` bundle into `GlobalArena`.
#[derive(Clone, Debug, PartialEq)]
pub struct KProofStats {
    /// Decoded module header (`version`, `module`, `module_name`, `extras`).
    pub header: KProofHeader,
    /// Number of entries in the `.kproof` Name DAG table (including index 0).
    pub names: usize,
    /// Number of entries in the `.kproof` Level DAG table (including index 0).
    pub levels: usize,
    /// Number of entries in the `.kproof` Expr DAG table.
    pub exprs: usize,
    /// Number of constant declarations decoded from the bundle.
    pub constants: usize,
    /// Number of `InductiveBlockSpan` groups registered into `arena`.
    pub inductive_blocks: usize,
    /// Total input byte length.
    pub bytes: usize,
    /// Elapsed pure parse and arena interning time in milliseconds.
    pub parse_ms: f64,
}

enum BigNatVal {
    U64(u64),
    Big(BigUint),
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    /// Cap preallocation to what the remaining unread bytes can plausibly hold (and
    /// `MAX_PREALLOC_ELEMS` for progressive growth) so a tiny truncated header declaring
    /// `MAX_EXPRS` / `MAX_CONSTANTS` never spikes memory before EOF is hit.
    #[inline]
    fn capped_prealloc(&self, requested: usize, min_bytes_per_elem: usize) -> usize {
        let by_stream = self.remaining() / min_bytes_per_elem.max(1);
        requested
            .min(by_stream.saturating_add(1))
            .min(MAX_PREALLOC_ELEMS)
    }

    #[inline]
    fn err(&self, code: &'static str, detail: impl Into<String>) -> KernelError {
        KernelError::new(code, format!("offset {}: {}", self.pos, detail.into()))
    }

    #[inline]
    fn read_byte(&mut self) -> Result<u8, KernelError> {
        let Some(&b) = self.buf.get(self.pos) else {
            return Err(self.err("kproof_truncated", "unexpected end of kproof stream"));
        };
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, KernelError> {
        match self.read_byte()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(self.err(
                "kproof_format",
                format!("invalid boolean byte 0x{b:02x} in kproof"),
            )),
        }
    }

    #[inline]
    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], KernelError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(self.err("kproof_truncated", "length overflows offset"));
        };
        if end > self.buf.len() {
            return Err(self.err("kproof_truncated", "truncated byte slice in kproof"));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_var_u64(&mut self) -> Result<u64, KernelError> {
        let b0 = self.read_byte()?;
        if b0 < 0x80 {
            return Ok(b0 as u64);
        }
        let mut acc = (b0 & 0x7f) as u64;
        let mut shift = 7u32;
        for byte_idx in 1..10u32 {
            let b = self.read_byte()?;
            let low = (b & 0x7f) as u64;
            if byte_idx == 9 && low > 1 {
                return Err(self.err("kproof_overflow", "varint overflows u64"));
            }
            acc |= low << shift;
            if (b & 0x80) == 0 {
                return Ok(acc);
            }
            shift += 7;
        }
        Err(self.err("kproof_overflow", "varint exceeds 10-byte u64 limit"))
    }

    #[inline]
    fn read_var_u32(&mut self) -> Result<u32, KernelError> {
        let v = self.read_var_u64()?;
        u32::try_from(v)
            .map_err(|_| self.err("kproof_overflow", format!("varint {v} overflows u32")))
    }

    #[inline]
    fn read_count(&mut self, limit: usize, what: &str) -> Result<usize, KernelError> {
        let n = self.read_var_u64()?;
        if n > limit as u64 {
            return Err(self.err(
                "kproof_limit",
                format!("{what} count {n} exceeds limit {limit}"),
            ));
        }
        Ok(n as usize)
    }

    #[inline]
    fn read_big_nat(&mut self) -> Result<BigNatVal, KernelError> {
        let mut acc = 0u64;
        let mut shift = 0u32;
        for byte_idx in 0..10u32 {
            let b = self.read_byte()?;
            let low = (b & 0x7f) as u64;
            if byte_idx == 9 && (low > 1 || (b & 0x80) != 0) {
                return self.read_big_nat_slow(acc, b);
            }
            acc |= low << shift;
            if (b & 0x80) == 0 {
                return Ok(BigNatVal::U64(acc));
            }
            shift += 7;
        }
        unreachable!("loop terminates or delegates at byte_idx == 9")
    }

    #[cold]
    fn read_big_nat_slow(&mut self, acc63: u64, byte9: u8) -> Result<BigNatVal, KernelError> {
        let mut le_bytes = Vec::with_capacity(16);
        let mut bit_buf = acc63;
        let mut bits_in_buf = 63u32;
        while bits_in_buf >= 8 {
            le_bytes.push(bit_buf as u8);
            bit_buf >>= 8;
            bits_in_buf -= 8;
        }

        let mut cur = byte9;
        let mut count = 10usize;
        loop {
            bit_buf |= ((cur & 0x7f) as u64) << bits_in_buf;
            bits_in_buf += 7;
            while bits_in_buf >= 8 {
                le_bytes.push(bit_buf as u8);
                bit_buf >>= 8;
                bits_in_buf -= 8;
            }
            if (cur & 0x80) == 0 {
                if bit_buf != 0 {
                    le_bytes.push(bit_buf as u8);
                }
                return Ok(BigNatVal::Big(BigUint::from_bytes_le(&le_bytes)));
            }
            if count >= MAX_BIGNAT_BYTES {
                return Err(self.err(
                    "kproof_overflow",
                    format!("bignat varint exceeds {MAX_BIGNAT_BYTES}-byte limit"),
                ));
            }
            cur = self.read_byte()?;
            count += 1;
        }
    }

    #[inline]
    fn read_str(&mut self) -> Result<&'a str, KernelError> {
        let len = self.read_count(MAX_STR_BYTES, "string byte")?;
        let bytes = self.read_slice(len)?;
        std::str::from_utf8(bytes)
            .map_err(|_| self.err("kproof_format", "invalid UTF-8 string in kproof"))
    }

    #[inline]
    fn get_at<T: Copy>(&self, table: &[T], idx: u64, label: &str) -> Result<T, KernelError> {
        usize::try_from(idx)
            .ok()
            .and_then(|i| table.get(i).copied())
            .ok_or_else(|| {
                self.err(
                    "kproof_format",
                    format!("out-of-bounds {label} index {idx} (size {})", table.len()),
                )
            })
    }

    #[inline]
    fn read_name_idx(&mut self, names: &[NameId], label: &str) -> Result<NameId, KernelError> {
        let idx = self.read_var_u64()?;
        self.get_at(names, idx, label)
    }

    #[inline]
    fn read_level_idx(&mut self, levels: &[LevelId], label: &str) -> Result<LevelId, KernelError> {
        let idx = self.read_var_u64()?;
        self.get_at(levels, idx, label)
    }

    #[inline]
    fn read_expr_idx(&mut self, exprs: &[ExprId], label: &str) -> Result<ExprId, KernelError> {
        let idx = self.read_var_u64()?;
        self.get_at(exprs, idx, label)
    }

    #[inline]
    fn read_indexed_list<T: Copy>(
        &mut self,
        table: &[T],
        label: &str,
        out: &mut Vec<T>,
    ) -> Result<(), KernelError> {
        let len = self.read_count(MAX_LIST_LEN, label)?;
        out.clear();
        let pre = self.capped_prealloc(len, 1);
        if out.capacity() < pre {
            out.reserve(pre - out.capacity());
        }
        for _ in 0..len {
            let idx = self.read_var_u64()?;
            out.push(self.get_at(table, idx, label)?);
        }
        Ok(())
    }

    #[inline]
    fn read_binder_info(&mut self) -> Result<BinderInfo, KernelError> {
        match self.read_byte()? {
            0 => Ok(BinderInfo::Default),
            1 => Ok(BinderInfo::Implicit),
            2 => Ok(BinderInfo::StrictImplicit),
            3 => Ok(BinderInfo::InstImplicit),
            b => Err(self.err("kproof_format", format!("invalid binder info {b}"))),
        }
    }
}

/// Reusable scratch buffers for decoding repeated `.kproof` payloads in a long-lived
/// `--serve-kproof` daemon without per-request heap allocation churn.
#[derive(Default)]
pub struct KProofParseScratch {
    names: Vec<NameId>,
    levels: Vec<LevelId>,
    exprs: Vec<ExprId>,
    levels_scratch: Vec<LevelId>,
    names_scratch: Vec<NameId>,
    decls: Vec<Decl>,
    seen_names: FxHashSet<NameId>,
    rules_scratch: Vec<RecursorRule>,
}

impl KProofParseScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear_and_cap(&mut self) {
        const MAX_TABLE_CAP: usize = 65_536;
        const MAX_DECL_CAP: usize = 4_096;
        const MAX_SMALL_CAP: usize = 1_024;

        self.names.clear();
        if self.names.capacity() > MAX_TABLE_CAP {
            self.names.shrink_to(MAX_TABLE_CAP);
        }
        self.levels.clear();
        if self.levels.capacity() > MAX_TABLE_CAP {
            self.levels.shrink_to(MAX_TABLE_CAP);
        }
        self.exprs.clear();
        if self.exprs.capacity() > MAX_TABLE_CAP {
            self.exprs.shrink_to(MAX_TABLE_CAP);
        }
        self.levels_scratch.clear();
        if self.levels_scratch.capacity() > MAX_SMALL_CAP {
            self.levels_scratch.shrink_to(MAX_SMALL_CAP);
        }
        self.names_scratch.clear();
        if self.names_scratch.capacity() > MAX_SMALL_CAP {
            self.names_scratch.shrink_to(MAX_SMALL_CAP);
        }
        self.decls.clear();
        if self.decls.capacity() > MAX_DECL_CAP {
            self.decls.shrink_to(MAX_DECL_CAP);
        }
        self.seen_names.clear();
        if self.seen_names.capacity() > MAX_DECL_CAP {
            self.seen_names.shrink_to(MAX_DECL_CAP);
        }
        self.rules_scratch.clear();
        if self.rules_scratch.capacity() > MAX_SMALL_CAP {
            self.rules_scratch.shrink_to(MAX_SMALL_CAP);
        }
    }
}

#[derive(Default)]
struct InductiveBlockAcc {
    types: Vec<InductiveInfo>,
    ctors: Vec<ConstructorInfo>,
    recs: Vec<RecursorInfo>,
}

/// Read a `.kproof` file safely into memory, rejecting leaf symlinks (`O_NOFOLLOW`), non-regular
/// files (FIFOs, sockets, devices, directories), and files exceeding `max_bytes`.
#[cfg(feature = "native-io")]
pub fn read_kproof_file_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, KernelError> {
    crate::parse::olean_loader::read_regular_file_bounded(
        path,
        max_bytes,
        "kproof_io",
        "kproof_limit",
    )
}

/// Load a `.kproof` binary bundle from `path` into `arena`, enforcing that `path` is a
/// regular file within `DEFAULT_MAX_KPROOF_FILE_BYTES`.
#[cfg(feature = "native-io")]
pub fn load_kproof_file(path: &Path, arena: &mut GlobalArena) -> Result<KProofStats, KernelError> {
    load_kproof_file_with_max_bytes(path, DEFAULT_MAX_KPROOF_FILE_BYTES, arena)
}

/// Load a `.kproof` binary bundle from `path` into `arena`, rejecting symlinks (`O_NOFOLLOW`),
/// non-regular files (such as `/dev/zero`, FIFOs, sockets, or directories), and files exceeding
/// `max_bytes`.
#[cfg(feature = "native-io")]
pub fn load_kproof_file_with_max_bytes(
    path: &Path,
    max_bytes: u64,
    arena: &mut GlobalArena,
) -> Result<KProofStats, KernelError> {
    let bytes = read_kproof_file_bounded(path, max_bytes)?;
    load_kproof_bytes(&bytes, arena)
}

/// Append an in-memory `.kproof` bundle, retaining its declaration names for axiom auditing across
/// re-export merges. Any load or re-export merge failure atomically rolls back `arena` and
/// `root_names`.
pub fn load_kproof_overlay_bytes(
    bytes: &[u8],
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
) -> Result<KProofStats, KernelError> {
    let ckpt = arena.checkpoint();
    let root_names_before = root_names.len();
    let before = arena.num_decls();
    let first_block = arena.inductive_blocks.len();
    let stats = match load_kproof_bytes(bytes, arena) {
        Ok(stats) => stats,
        Err(err) => {
            arena.rollback(ckpt);
            root_names.truncate(root_names_before);
            return Err(err);
        }
    };
    root_names.extend(arena.decls[before..].iter().map(Decl::name));
    if before > 0 {
        if let Err(err) = merge_reexports(arena, before, first_block) {
            arena.rollback(ckpt);
            root_names.truncate(root_names_before);
            return Err(err);
        }
    }
    Ok(stats)
}

/// Append a bundle, retaining its declaration names for axiom auditing across re-export merges.
/// Any load or re-export merge failure atomically rolls back `arena` and `root_names`.
#[cfg(feature = "native-io")]
pub fn load_kproof_overlay(
    path: &Path,
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
) -> Result<KProofStats, KernelError> {
    let bytes = read_kproof_file_bounded(path, DEFAULT_MAX_KPROOF_FILE_BYTES)?;
    load_kproof_overlay_bytes(&bytes, arena, root_names)
}

/// Append an in-memory `.kproof` bundle onto a pre-verified base arena without permanently mutating
/// base declarations, returning any extra re-exported theorems or base-axiom upgrade undo records
/// for daemon rollback. Any load or re-export merge failure atomically rolls back `arena` and
/// `root_names`.
pub fn load_kproof_overlay_daemon_bytes(
    bytes: &[u8],
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
) -> Result<(KProofStats, ReexportMergeDelta), KernelError> {
    let mut scratch = KProofParseScratch::default();
    load_kproof_overlay_daemon_with_demoted_bytes_with_scratch(
        bytes,
        arena,
        root_names,
        None,
        &mut scratch,
    )
}

/// Reusable-scratch variant of [`load_kproof_overlay_daemon_bytes`] for `--serve-kproof` daemons.
pub fn load_kproof_overlay_daemon_bytes_with_scratch(
    bytes: &[u8],
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
    scratch: &mut KProofParseScratch,
) -> Result<(KProofStats, ReexportMergeDelta), KernelError> {
    load_kproof_overlay_daemon_with_demoted_bytes_with_scratch(
        bytes, arena, root_names, None, scratch,
    )
}

/// Like `load_kproof_overlay_daemon_bytes`, passing `demoted_theorem_slots` from `--lazy-proofs`
/// so re-exported `.kproof` theorems/axioms match non-lazy semantics without overwriting
/// demoted base theorem slots.
pub fn load_kproof_overlay_daemon_with_demoted_bytes(
    bytes: &[u8],
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
    demoted_theorem_slots: Option<&rustc_hash::FxHashSet<usize>>,
) -> Result<(KProofStats, ReexportMergeDelta), KernelError> {
    let mut scratch = KProofParseScratch::default();
    load_kproof_overlay_daemon_with_demoted_bytes_with_scratch(
        bytes,
        arena,
        root_names,
        demoted_theorem_slots,
        &mut scratch,
    )
}

/// Reusable-scratch variant of [`load_kproof_overlay_daemon_with_demoted_bytes`].
pub fn load_kproof_overlay_daemon_with_demoted_bytes_with_scratch(
    bytes: &[u8],
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
    demoted_theorem_slots: Option<&rustc_hash::FxHashSet<usize>>,
    scratch: &mut KProofParseScratch,
) -> Result<(KProofStats, ReexportMergeDelta), KernelError> {
    let ckpt = arena.checkpoint();
    let root_names_before = root_names.len();
    let before = arena.num_decls();
    let first_block = arena.inductive_blocks.len();
    let stats = match load_kproof_bytes_with_scratch(bytes, arena, scratch) {
        Ok(stats) => stats,
        Err(err) => {
            arena.rollback(ckpt);
            root_names.truncate(root_names_before);
            return Err(err);
        }
    };
    root_names.extend(arena.decls[before..].iter().map(Decl::name));
    let delta = if before > 0 {
        match merge_reexports_daemon_with_demoted(arena, before, first_block, demoted_theorem_slots)
        {
            Ok(delta) => delta,
            Err(err) => {
                arena.rollback(ckpt);
                root_names.truncate(root_names_before);
                return Err(err);
            }
        }
    } else {
        ReexportMergeDelta::default()
    };
    Ok((stats, delta))
}

/// Like `load_kproof_overlay_daemon`, passing `demoted_theorem_slots` from `--lazy-proofs`
/// so re-exported `.kproof` theorems/axioms match non-lazy semantics without overwriting
/// demoted base theorem slots.
#[cfg(feature = "native-io")]
pub fn load_kproof_overlay_daemon_with_demoted(
    path: &Path,
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
    demoted_theorem_slots: Option<&rustc_hash::FxHashSet<usize>>,
) -> Result<(KProofStats, ReexportMergeDelta), KernelError> {
    let bytes = read_kproof_file_bounded(path, DEFAULT_MAX_KPROOF_FILE_BYTES)?;
    load_kproof_overlay_daemon_with_demoted_bytes(&bytes, arena, root_names, demoted_theorem_slots)
}

/// Append a bundle onto a pre-verified base arena without permanently mutating base declarations,
/// returning any extra re-exported theorems or base-axiom upgrade undo records for daemon rollback.
/// Any load or re-export merge failure atomically rolls back `arena` and `root_names`.
#[cfg(feature = "native-io")]
pub fn load_kproof_overlay_daemon(
    path: &Path,
    arena: &mut GlobalArena,
    root_names: &mut Vec<NameId>,
) -> Result<(KProofStats, ReexportMergeDelta), KernelError> {
    load_kproof_overlay_daemon_with_demoted(path, arena, root_names, None)
}

/// Load a `"KPRF\x01"` binary bundle from in-memory `bytes` into `arena`.
///
/// Validates the entire stream before modifying an empty `arena`, interns all
/// `Name`, `Level`, and `Expr` DAG nodes via structural hash-consing, and
/// registers `InductiveBlockSpan`s for inductive/constructor/recursor groups.
pub fn load_kproof_bytes(
    bytes: &[u8],
    arena: &mut GlobalArena,
) -> Result<KProofStats, KernelError> {
    let mut scratch = KProofParseScratch::default();
    load_kproof_bytes_with_scratch(bytes, arena, &mut scratch)
}

fn init_kproof_cursor(bytes: &[u8]) -> Result<(Cursor<'_>, usize), KernelError> {
    if bytes.len() < KPROOF_MAGIC.len() || &bytes[..KPROOF_MAGIC.len()] != KPROOF_MAGIC {
        return Err(KernelError::new(
            "kproof_magic",
            "invalid kproof header magic (expected KPRF\\x01)",
        ));
    }

    let mut cursor = Cursor::new(bytes, KPROOF_MAGIC.len());
    let n_names = cursor.read_count(MAX_NAMES, "name")?;
    if n_names < 1 {
        return Err(cursor.err(
            "kproof_format",
            "kproof name table must include anonymous root",
        ));
    }
    Ok((cursor, n_names))
}

/// Reusable-scratch variant of [`load_kproof_bytes`] that preserves scratch capacities across
/// repeated `.kproof` decodes while capping retained buffers after each call.
pub fn load_kproof_bytes_with_scratch(
    bytes: &[u8],
    arena: &mut GlobalArena,
    scratch: &mut KProofParseScratch,
) -> Result<KProofStats, KernelError> {
    let start = ParseClock::now();
    let (mut cursor, n_names) = init_kproof_cursor(bytes)?;

    let is_fresh_arena = arena.num_names() == 1
        && arena.num_levels() == 1
        && arena.num_exprs() == 0
        && arena.num_decls() == 0;

    if is_fresh_arena {
        let est_names = cursor.capped_prealloc(n_names, 2).max(1);
        let est_exprs = (bytes.len() / 8).clamp(16, 1 << 22);
        let est_levels = (est_exprs / 64).clamp(16, 1 << 16);
        let est_decls = (est_exprs / 32).min(1 << 18);
        let mut staged = if arena.is_uninterned_exprs() {
            GlobalArena::with_capacity_uninterned_exprs(est_names, est_levels, est_exprs, est_decls)
        } else {
            GlobalArena::with_capacity(est_names, est_levels, est_exprs, est_decls)
        };
        staged.copy_arena_id_from(arena);
        let res = load_kproof_into(
            &mut cursor,
            n_names,
            bytes.len(),
            &mut staged,
            scratch,
            start,
        );
        scratch.clear_and_cap();
        let stats = res?;
        staged.format_version = arena.format_version.take();
        *arena = staged;
        Ok(stats)
    } else {
        let ckpt = arena.checkpoint();
        let res = load_kproof_into(&mut cursor, n_names, bytes.len(), arena, scratch, start);
        scratch.clear_and_cap();
        match res {
            Ok(stats) => Ok(stats),
            Err(err) => {
                arena.rollback(ckpt);
                Err(err)
            }
        }
    }
}

/// Decode a `"KPRF\x01"` bundle's `Name`/`Level`/`Expr` tables into `arena` and return its
/// parsed declarations **detached** without pushing them into `arena.decls` or
/// `arena.inductive_blocks`.
///
/// Used by `--serve-kproof` `check_batch` to stage multiple independent base-only candidate
/// theorems into a shared `GlobalArena` overlay while keeping `arena.decls` immutable at the
/// verified base length. On any parse error, `arena` is atomically rolled back to its entry
/// checkpoint.
pub fn decode_kproof_decls_detached_with_scratch(
    bytes: &[u8],
    arena: &mut GlobalArena,
    scratch: &mut KProofParseScratch,
) -> Result<(KProofStats, Vec<Decl>, bool), KernelError> {
    let start = ParseClock::now();
    let (mut cursor, n_names) = init_kproof_cursor(bytes)?;
    let ckpt = arena.checkpoint();
    let res = decode_kproof_into_scratch(&mut cursor, n_names, bytes.len(), arena, scratch, start);
    match res {
        Ok((stats, has_inductive_decls)) => {
            let decls = std::mem::take(&mut scratch.decls);
            scratch.clear_and_cap();
            Ok((stats, decls, has_inductive_decls))
        }
        Err(err) => {
            scratch.clear_and_cap();
            arena.rollback(ckpt);
            Err(err)
        }
    }
}

fn load_kproof_into(
    cursor: &mut Cursor<'_>,
    n_names: usize,
    total_bytes: usize,
    arena: &mut GlobalArena,
    scratch: &mut KProofParseScratch,
    start: ParseClock,
) -> Result<KProofStats, KernelError> {
    let (mut stats, has_inductive_decls) =
        decode_kproof_into_scratch(cursor, n_names, total_bytes, arena, scratch, start)?;
    let blocks_before = arena.inductive_blocks.len();
    if arena.decls.is_empty() {
        arena.decls.reserve(scratch.decls.len());
    } else {
        arena.reserve_ephemeral_decls(scratch.decls.len());
    }
    if has_inductive_decls {
        append_decls_with_inductive_blocks(arena, &mut scratch.decls)?;
    } else {
        for decl in scratch.decls.drain(..) {
            arena.push_decl(decl);
        }
    }
    stats.inductive_blocks = arena.inductive_blocks.len() - blocks_before;
    stats.parse_ms = start.elapsed_ms();
    Ok(stats)
}

fn decode_kproof_into_scratch(
    cursor: &mut Cursor<'_>,
    n_names: usize,
    total_bytes: usize,
    arena: &mut GlobalArena,
    scratch: &mut KProofParseScratch,
    start: ParseClock,
) -> Result<(KProofStats, bool), KernelError> {
    if arena
        .num_names()
        .checked_add(n_names)
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(cursor.err("kproof_limit", "GlobalArena NameId space exhausted"));
    }

    // 1. Name DAG table (index 0 is always Anonymous).
    let names = &mut scratch.names;
    names.clear();
    let names_pre = cursor.capped_prealloc(n_names, 2).max(1);
    if names.capacity() < names_pre {
        names.reserve(names_pre - names.capacity());
    }
    names.push(NameId::ANONYMOUS);
    for _ in 1..n_names {
        let tag = cursor.read_byte()?;
        let parent = cursor.read_name_idx(names, "name parent")?;
        let nid = match tag {
            1 => {
                let s = cursor.read_str()?;
                arena.intern_name_str(parent, s)
            }
            2 => {
                let n = cursor.read_var_u64()?;
                arena.intern_name_num(parent, n)
            }
            _ => {
                return Err(cursor.err("kproof_format", format!("invalid name tag {tag}")));
            }
        };
        names.push(nid);
    }

    // 2. Level DAG table (index 0 is always Zero).
    let n_levels = cursor.read_count(MAX_LEVELS, "level")?;
    if n_levels < 1 {
        return Err(cursor.err("kproof_format", "kproof level table must include zero root"));
    }
    if arena
        .num_levels()
        .checked_add(n_levels)
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(cursor.err("kproof_limit", "GlobalArena LevelId space exhausted"));
    }
    let levels = &mut scratch.levels;
    levels.clear();
    let levels_pre = cursor.capped_prealloc(n_levels, 2).max(1);
    if levels.capacity() < levels_pre {
        levels.reserve(levels_pre - levels.capacity());
    }
    if arena.levels.len() > 1 && levels_pre > 1 {
        arena.reserve_ephemeral_levels(levels_pre - 1);
    }
    levels.push(LevelId::ZERO);
    for i in 1..n_levels {
        if arena.levels.len() > 1 && arena.levels.len() == arena.levels.capacity() {
            let rem = cursor.capped_prealloc(n_levels - i, 2).max(1);
            arena.reserve_ephemeral_levels(rem);
        }
        let tag = cursor.read_byte()?;
        let node = match tag {
            1 => LevelNode::Succ(cursor.read_level_idx(levels, "level")?),
            2 => {
                let u = cursor.read_level_idx(levels, "level")?;
                let v = cursor.read_level_idx(levels, "level")?;
                LevelNode::Max(u, v)
            }
            3 => {
                let u = cursor.read_level_idx(levels, "level")?;
                let v = cursor.read_level_idx(levels, "level")?;
                LevelNode::IMax(u, v)
            }
            4 => LevelNode::Param(cursor.read_name_idx(names, "level param name")?),
            _ => {
                return Err(cursor.err("kproof_format", format!("invalid level tag {tag}")));
            }
        };
        levels.push(arena.intern_level(node));
    }

    // 3. Expr DAG table (bottom-up: each node references only indices < its own index).
    let n_exprs = cursor.read_count(MAX_EXPRS, "expr")?;
    if arena
        .num_exprs()
        .checked_add(n_exprs)
        .is_none_or(|n| n >= MAX_GLOBAL_EXPR_SPACE)
    {
        return Err(cursor.err("kproof_limit", "GlobalArena ExprId space exhausted"));
    }
    let exprs = &mut scratch.exprs;
    exprs.clear();
    let exprs_pre = cursor.capped_prealloc(n_exprs, 2);
    if exprs.capacity() < exprs_pre {
        exprs.reserve(exprs_pre - exprs.capacity());
    }
    if !arena.expr_packed.is_empty() && exprs_pre > 0 {
        arena.reserve_ephemeral_tail(exprs_pre, exprs_pre / 4, exprs_pre / 16);
    }
    let levels_scratch = &mut scratch.levels_scratch;
    levels_scratch.clear();
    let uninterned = arena.is_uninterned_exprs();
    for i in 0..n_exprs {
        if !arena.expr_packed.is_empty()
            && arena.expr_packed.len() == arena.expr_packed.capacity()
        {
            let rem = cursor.capped_prealloc(n_exprs - i, 2).max(1);
            arena.reserve_ephemeral_tail(rem, rem / 4, rem / 16);
        }
        let tag = cursor.read_byte()?;
        let eid = match tag {
            0 => {
                let idx = cursor.read_var_u32()?;
                if uninterned {
                    arena.push_uninterned_bvar(idx)
                } else {
                    arena.intern_bvar(idx)
                }
            }
            1 => {
                let lv = cursor.read_level_idx(levels, "sort level")?;
                if uninterned {
                    arena.push_uninterned_sort(lv)
                } else {
                    arena.intern_sort(lv)
                }
            }
            2 => {
                let nm = cursor.read_name_idx(names, "const name")?;
                cursor.read_indexed_list(levels, "const level", levels_scratch)?;
                if uninterned {
                    arena.push_uninterned_const(nm, levels_scratch)
                } else {
                    arena.intern_const(nm, levels_scratch)
                }
            }
            3 => {
                let f = cursor.read_expr_idx(exprs, "app fn")?;
                let a = cursor.read_expr_idx(exprs, "app arg")?;
                if uninterned {
                    arena.push_uninterned_app(f, a)
                } else {
                    arena.intern_app(f, a)
                }
            }
            4 => {
                let nm = cursor.read_name_idx(names, "lam binder")?;
                let ty = cursor.read_expr_idx(exprs, "lam type")?;
                let bd = cursor.read_expr_idx(exprs, "lam body")?;
                let bi = cursor.read_binder_info()?;
                if uninterned {
                    arena.push_uninterned_lam(nm, ty, bd, bi)
                } else {
                    arena.intern_lam(nm, ty, bd, bi)
                }
            }
            5 => {
                let nm = cursor.read_name_idx(names, "forall binder")?;
                let ty = cursor.read_expr_idx(exprs, "forall type")?;
                let bd = cursor.read_expr_idx(exprs, "forall body")?;
                let bi = cursor.read_binder_info()?;
                if uninterned {
                    arena.push_uninterned_forall(nm, ty, bd, bi)
                } else {
                    arena.intern_forall(nm, ty, bd, bi)
                }
            }
            6 => {
                let nm = cursor.read_name_idx(names, "let binder")?;
                let ty = cursor.read_expr_idx(exprs, "let type")?;
                let vl = cursor.read_expr_idx(exprs, "let val")?;
                let bd = cursor.read_expr_idx(exprs, "let body")?;
                let nd = cursor.read_bool()?;
                if uninterned {
                    arena.push_uninterned_let(nm, ty, vl, bd, nd)
                } else {
                    arena.intern_let(nm, ty, vl, bd, nd)
                }
            }
            7 => match cursor.read_big_nat()? {
                BigNatVal::U64(v) => {
                    if uninterned {
                        arena.push_uninterned_nat_u64(v)
                    } else {
                        arena.intern_nat_u64(v)
                    }
                }
                BigNatVal::Big(big) => {
                    if uninterned {
                        arena.push_uninterned_nat_big(&big)
                    } else {
                        arena.intern_nat_big(&big)
                    }
                }
            },
            8 => {
                let s = cursor.read_str()?;
                if uninterned {
                    arena.push_uninterned_str(s)
                } else {
                    arena.intern_str(s)
                }
            }
            9 => {
                let tn = cursor.read_name_idx(names, "proj type")?;
                let idx = cursor.read_var_u32()?;
                let st = cursor.read_expr_idx(exprs, "proj struct")?;
                if uninterned {
                    arena.push_uninterned_proj(tn, idx, st)
                } else {
                    arena.intern_proj(tn, idx, st)
                }
            }
            _ => {
                return Err(cursor.err(
                    "kproof_format",
                    format!("invalid or unsupported expr tag {tag} (fvar/mvar/mdata rejected)"),
                ));
            }
        };
        exprs.push(eid);
    }

    // 4. Module metadata.
    let module = cursor.read_name_idx(names, "module name")?;
    let names_scratch = &mut scratch.names_scratch;
    names_scratch.clear();
    cursor.read_indexed_list(names, "module extra", names_scratch)?;
    let extras = names_scratch.clone();

    // 5. Constant declarations.
    let n_consts = cursor.read_count(MAX_CONSTANTS, "constant")?;
    if arena
        .num_decls()
        .checked_add(n_consts)
        .is_none_or(|n| n > u32::MAX as usize)
    {
        return Err(cursor.err("kproof_limit", "GlobalArena DeclId space exhausted"));
    }

    let decl_pre = cursor.capped_prealloc(n_consts, 5);
    let decls = &mut scratch.decls;
    decls.clear();
    if decls.capacity() < decl_pre {
        decls.reserve(decl_pre - decls.capacity());
    }
    let seen_names = &mut scratch.seen_names;
    seen_names.clear();
    if seen_names.capacity() < decl_pre {
        seen_names.reserve(decl_pre - seen_names.capacity());
    }
    let mut has_inductive_decls = false;
    let rules_scratch = &mut scratch.rules_scratch;
    rules_scratch.clear();

    for _ in 0..n_consts {
        let ctag = cursor.read_byte()?;
        let c_name = cursor.read_name_idx(names, "decl name")?;
        if !seen_names.insert(c_name) {
            return Err(cursor.err(
                "kproof_format",
                format!("duplicate module constant {}", arena.format_name(c_name)),
            ));
        }
        cursor.read_indexed_list(names, "level param", names_scratch)?;
        let level_params: Box<[NameId]> = names_scratch.as_slice().into();
        let ty = cursor.read_expr_idx(exprs, "decl type")?;

        let decl = match ctag {
            0 => {
                let val = cursor.read_expr_idx(exprs, "thm value")?;
                cursor.read_indexed_list(names, "thm all", names_scratch)?;
                Decl::Theorem {
                    name: c_name,
                    level_params,
                    ty,
                    val,
                    all: names_scratch.as_slice().into(),
                }
            }
            1 => {
                let val = cursor.read_expr_idx(exprs, "defn value")?;
                let htag = cursor.read_byte()?;
                let hval = cursor.read_var_u64()?;
                let hints = match htag {
                    0 => ReducibilityHints::Opaque,
                    1 => ReducibilityHints::Abbrev,
                    2 => {
                        let height = u32::try_from(hval).map_err(|_| {
                            cursor.err(
                                "kproof_overflow",
                                format!("reducibility hint height {hval} overflows u32"),
                            )
                        })?;
                        ReducibilityHints::Regular(height)
                    }
                    _ => {
                        return Err(cursor
                            .err("kproof_format", format!("invalid reducibility hint {htag}")));
                    }
                };
                let safety = match cursor.read_byte()? {
                    0 => DefinitionSafety::Unsafe,
                    1 => DefinitionSafety::Safe,
                    2 => DefinitionSafety::Partial,
                    s => {
                        return Err(
                            cursor.err("kproof_format", format!("invalid definition safety {s}"))
                        );
                    }
                };
                cursor.read_indexed_list(names, "defn all", names_scratch)?;
                Decl::Definition {
                    name: c_name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all: names_scratch.as_slice().into(),
                }
            }
            2 => {
                let val = cursor.read_expr_idx(exprs, "opaque value")?;
                let is_unsafe = cursor.read_bool()?;
                cursor.read_indexed_list(names, "opaque all", names_scratch)?;
                Decl::Opaque {
                    name: c_name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all: names_scratch.as_slice().into(),
                }
            }
            3 => {
                let is_unsafe = cursor.read_bool()?;
                Decl::Axiom {
                    name: c_name,
                    level_params,
                    ty,
                    is_unsafe,
                }
            }
            4 => {
                has_inductive_decls = true;
                let num_params = cursor.read_var_u32()?;
                let num_indices = cursor.read_var_u32()?;
                cursor.read_indexed_list(names, "induct all", names_scratch)?;
                let all: Box<[NameId]> = names_scratch.as_slice().into();
                cursor.read_indexed_list(names, "induct ctors", names_scratch)?;
                let ctors: Box<[NameId]> = names_scratch.as_slice().into();
                let num_nested = cursor.read_var_u32()?;
                let is_rec = cursor.read_bool()?;
                let is_unsafe = cursor.read_bool()?;
                let is_reflexive = cursor.read_bool()?;
                Decl::Inductive(InductiveInfo {
                    name: c_name,
                    level_params,
                    ty,
                    num_params,
                    num_indices,
                    all,
                    ctors,
                    num_nested,
                    is_rec,
                    is_unsafe,
                    is_reflexive,
                })
            }
            5 => {
                has_inductive_decls = true;
                let indep_ind = cursor.read_name_idx(names, "ctor induct")?;
                let cidx = cursor.read_var_u32()?;
                let num_params = cursor.read_var_u32()?;
                let num_fields = cursor.read_var_u32()?;
                let is_unsafe = cursor.read_bool()?;
                Decl::Constructor(ConstructorInfo {
                    name: c_name,
                    level_params,
                    ty,
                    indep_ind,
                    cidx,
                    num_params,
                    num_fields,
                    is_unsafe,
                })
            }
            6 => {
                has_inductive_decls = true;
                cursor.read_indexed_list(names, "rec all", names_scratch)?;
                let all: Box<[NameId]> = names_scratch.as_slice().into();
                let num_params = cursor.read_var_u32()?;
                let num_indices = cursor.read_var_u32()?;
                let num_motives = cursor.read_var_u32()?;
                let num_minors = cursor.read_var_u32()?;
                let n_rules = cursor.read_count(MAX_LIST_LEN, "recursor rules")?;
                rules_scratch.clear();
                let pre = cursor.capped_prealloc(n_rules, 3);
                if rules_scratch.capacity() < pre {
                    rules_scratch.reserve(pre - rules_scratch.capacity());
                }
                for _ in 0..n_rules {
                    let ctor = cursor.read_name_idx(names, "rec rule ctor")?;
                    let nfields = cursor.read_var_u32()?;
                    let rhs = cursor.read_expr_idx(exprs, "rec rule rhs")?;
                    rules_scratch.push(RecursorRule { ctor, nfields, rhs });
                }
                let k = cursor.read_bool()?;
                let is_unsafe = cursor.read_bool()?;
                Decl::Recursor(RecursorInfo {
                    name: c_name,
                    level_params,
                    ty,
                    all,
                    num_params,
                    num_indices,
                    num_motives,
                    num_minors,
                    rules: rules_scratch.as_slice().into(),
                    k,
                    is_unsafe,
                })
            }
            7 => {
                return Err(cursor.err(
                    "kproof_format",
                    format!(
                        "quotient primitive {} cannot be declared in a kproof module",
                        arena.format_name(c_name)
                    ),
                ));
            }
            _ => {
                return Err(cursor.err("kproof_format", format!("invalid constant tag {ctag}")));
            }
        };
        decls.push(decl);
    }

    if cursor.remaining() != 0 {
        return Err(cursor.err(
            "kproof_format",
            format!(
                "trailing bytes in kproof ({} extra bytes)",
                cursor.remaining()
            ),
        ));
    }

    let module_name = arena.format_name(module);
    let parse_ms = start.elapsed_ms();
    Ok((
        KProofStats {
            header: KProofHeader {
                version: KPROOF_MAGIC[4],
                module,
                module_name,
                extras,
            },
            names: n_names,
            levels: n_levels,
            exprs: n_exprs,
            constants: n_consts,
            inductive_blocks: 0,
            bytes: total_bytes,
            parse_ms,
        },
        has_inductive_decls,
    ))
}

/// Group inductive/constructor/recursor declarations (whether consecutive or in Lean `SMap`
/// hash-bucket order) into atomic `InductiveBlockSpan` entries in `arena`.
fn append_decls_with_inductive_blocks(
    arena: &mut GlobalArena,
    decls: &mut Vec<Decl>,
) -> Result<(), KernelError> {
    let mut owners: FxHashMap<NameId, NameId> = FxHashMap::default();
    for decl in decls.iter() {
        if let Decl::Inductive(ind) = decl {
            let first = *ind.all.first().ok_or_else(|| {
                KernelError::new(
                    "kproof_format",
                    format!(
                        "empty mutual inductive group for {}",
                        arena.format_name(ind.name)
                    ),
                )
            })?;
            if !ind.all.contains(&ind.name) {
                return Err(KernelError::new(
                    "kproof_format",
                    format!(
                        "missing mutual inductive member {} in all list",
                        arena.format_name(ind.name)
                    ),
                ));
            }
            if owners.insert(ind.name, first).is_some() {
                return Err(KernelError::new(
                    "kproof_format",
                    format!(
                        "duplicate inductive declaration {}",
                        arena.format_name(ind.name)
                    ),
                ));
            }
        }
    }

    let mut order: Vec<Result<Decl, NameId>> = Vec::with_capacity(decls.len());
    let mut blocks: FxHashMap<NameId, InductiveBlockAcc> = FxHashMap::default();

    for decl in decls.drain(..) {
        let member = match &decl {
            Decl::Inductive(ind) => ind.name,
            Decl::Constructor(ctor) => ctor.indep_ind,
            Decl::Recursor(rec) => *rec.all.first().ok_or_else(|| {
                KernelError::new(
                    "kproof_format",
                    format!("empty recursor group for {}", arena.format_name(rec.name)),
                )
            })?,
            Decl::Axiom { .. }
            | Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. } => {
                order.push(Ok(decl));
                continue;
            }
        };
        let key = *owners.get(&member).ok_or_else(|| {
            KernelError::new(
                "kproof_format",
                format!(
                    "missing inductive owner {} for declaration {}",
                    arena.format_name(member),
                    arena.format_name(decl.name())
                ),
            )
        })?;
        let block = blocks.entry(key).or_insert_with(|| {
            order.push(Err(key));
            InductiveBlockAcc::default()
        });
        match decl {
            Decl::Inductive(ind) => block.types.push(ind),
            Decl::Constructor(ctor) => block.ctors.push(ctor),
            Decl::Recursor(rec) => block.recs.push(rec),
            Decl::Axiom { .. }
            | Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. } => unreachable!("non-inductive decl already pushed to order"),
        }
    }

    for item in order {
        match item {
            Ok(decl) => {
                arena.push_decl(decl);
            }
            Err(key) => {
                if let Some(mut block) = blocks.remove(&key) {
                    let members = block
                        .types
                        .first()
                        .map(|ind| ind.all.as_ref())
                        .unwrap_or_default();
                    let rank: FxHashMap<NameId, usize> = members
                        .iter()
                        .enumerate()
                        .map(|(idx, &nm)| (nm, idx))
                        .collect();
                    block.types.sort_by_key(|ind| rank.get(&ind.name).copied());
                    block
                        .ctors
                        .sort_by_key(|ctor| (rank.get(&ctor.indep_ind).copied(), ctor.cidx));
                    arena.push_inductive_block(block.types, block.ctors, block.recs);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::names::NameRef;
    use crate::kernel::decl::{check_arena, topo_sort_olean_arena};
    use crate::types::{DeclId, ExprTag, KernelOutcome};

    fn put_var_u64(buf: &mut Vec<u8>, mut n: u64) {
        while n >= 128 {
            buf.push(((n & 0x7f) as u8) | 0x80);
            n >>= 7;
        }
        buf.push(n as u8);
    }

    fn put_var_big(buf: &mut Vec<u8>, n: &BigUint) {
        if n == &BigUint::ZERO {
            buf.push(0);
            return;
        }
        let mut cur = n.clone();
        let mask = BigUint::from(0x7fu8);
        while cur >= BigUint::from(128u8) {
            let byte = (&cur & &mask).to_u64_digits().first().copied().unwrap_or(0) as u8;
            buf.push(byte | 0x80);
            cur >>= 7usize;
        }
        let last = cur.to_u64_digits().first().copied().unwrap_or(0) as u8;
        buf.push(last);
    }

    fn put_str(buf: &mut Vec<u8>, s: &str) {
        put_var_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    fn put_nat_list(buf: &mut Vec<u8>, xs: &[u64]) {
        put_var_u64(buf, xs.len() as u64);
        for &x in xs {
            put_var_u64(buf, x);
        }
    }

    struct KProofBuilder {
        name_buf: Vec<u8>,
        name_count: u64,
        level_buf: Vec<u8>,
        level_count: u64,
        expr_buf: Vec<u8>,
        expr_count: u64,
        const_buf: Vec<u8>,
        const_count: u64,
    }

    impl KProofBuilder {
        fn new() -> Self {
            Self {
                name_buf: Vec::new(),
                name_count: 1,
                level_buf: Vec::new(),
                level_count: 1,
                expr_buf: Vec::new(),
                expr_count: 0,
                const_buf: Vec::new(),
                const_count: 0,
            }
        }

        fn name_str(&mut self, parent: u64, s: &str) -> u64 {
            let idx = self.name_count;
            self.name_count += 1;
            self.name_buf.push(1);
            put_var_u64(&mut self.name_buf, parent);
            put_str(&mut self.name_buf, s);
            idx
        }

        fn name_num(&mut self, parent: u64, n: u64) -> u64 {
            let idx = self.name_count;
            self.name_count += 1;
            self.name_buf.push(2);
            put_var_u64(&mut self.name_buf, parent);
            put_var_u64(&mut self.name_buf, n);
            idx
        }

        fn level_succ(&mut self, u: u64) -> u64 {
            let idx = self.level_count;
            self.level_count += 1;
            self.level_buf.push(1);
            put_var_u64(&mut self.level_buf, u);
            idx
        }

        fn level_max(&mut self, u: u64, v: u64) -> u64 {
            let idx = self.level_count;
            self.level_count += 1;
            self.level_buf.push(2);
            put_var_u64(&mut self.level_buf, u);
            put_var_u64(&mut self.level_buf, v);
            idx
        }

        fn level_imax(&mut self, u: u64, v: u64) -> u64 {
            let idx = self.level_count;
            self.level_count += 1;
            self.level_buf.push(3);
            put_var_u64(&mut self.level_buf, u);
            put_var_u64(&mut self.level_buf, v);
            idx
        }

        fn level_param(&mut self, nm: u64) -> u64 {
            let idx = self.level_count;
            self.level_count += 1;
            self.level_buf.push(4);
            put_var_u64(&mut self.level_buf, nm);
            idx
        }

        fn expr_bvar(&mut self, k: u64) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(0);
            put_var_u64(&mut self.expr_buf, k);
            idx
        }

        fn expr_sort(&mut self, u: u64) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(1);
            put_var_u64(&mut self.expr_buf, u);
            idx
        }

        fn expr_const(&mut self, nm: u64, us: &[u64]) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(2);
            put_var_u64(&mut self.expr_buf, nm);
            put_nat_list(&mut self.expr_buf, us);
            idx
        }

        fn expr_app(&mut self, f: u64, a: u64) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(3);
            put_var_u64(&mut self.expr_buf, f);
            put_var_u64(&mut self.expr_buf, a);
            idx
        }

        fn expr_lam(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(4);
            put_var_u64(&mut self.expr_buf, nm);
            put_var_u64(&mut self.expr_buf, ty);
            put_var_u64(&mut self.expr_buf, bd);
            self.expr_buf.push(bi);
            idx
        }

        fn expr_forall(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(5);
            put_var_u64(&mut self.expr_buf, nm);
            put_var_u64(&mut self.expr_buf, ty);
            put_var_u64(&mut self.expr_buf, bd);
            self.expr_buf.push(bi);
            idx
        }

        fn expr_let(&mut self, nm: u64, ty: u64, vl: u64, bd: u64, nd: bool) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(6);
            put_var_u64(&mut self.expr_buf, nm);
            put_var_u64(&mut self.expr_buf, ty);
            put_var_u64(&mut self.expr_buf, vl);
            put_var_u64(&mut self.expr_buf, bd);
            self.expr_buf.push(u8::from(nd));
            idx
        }

        fn expr_nat_u64(&mut self, n: u64) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(7);
            put_var_u64(&mut self.expr_buf, n);
            idx
        }

        fn expr_nat_big(&mut self, n: &BigUint) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(7);
            put_var_big(&mut self.expr_buf, n);
            idx
        }

        fn expr_str(&mut self, s: &str) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(8);
            put_str(&mut self.expr_buf, s);
            idx
        }

        fn expr_proj(&mut self, tn: u64, fidx: u64, st: u64) -> u64 {
            let idx = self.expr_count;
            self.expr_count += 1;
            self.expr_buf.push(9);
            put_var_u64(&mut self.expr_buf, tn);
            put_var_u64(&mut self.expr_buf, fidx);
            put_var_u64(&mut self.expr_buf, st);
            idx
        }

        fn push_const_hdr(&mut self, tag: u8, name: u64, lps: &[u64], ty: u64) {
            self.const_count += 1;
            self.const_buf.push(tag);
            put_var_u64(&mut self.const_buf, name);
            put_nat_list(&mut self.const_buf, lps);
            put_var_u64(&mut self.const_buf, ty);
        }

        fn decl_thm(&mut self, name: u64, lps: &[u64], ty: u64, val: u64, all: &[u64]) {
            self.push_const_hdr(0, name, lps, ty);
            put_var_u64(&mut self.const_buf, val);
            put_nat_list(&mut self.const_buf, all);
        }

        #[allow(clippy::too_many_arguments)]
        fn decl_defn(
            &mut self,
            name: u64,
            lps: &[u64],
            ty: u64,
            val: u64,
            htag: u8,
            hval: u64,
            safety: u8,
            all: &[u64],
        ) {
            self.push_const_hdr(1, name, lps, ty);
            put_var_u64(&mut self.const_buf, val);
            self.const_buf.push(htag);
            put_var_u64(&mut self.const_buf, hval);
            self.const_buf.push(safety);
            put_nat_list(&mut self.const_buf, all);
        }

        fn decl_opaque(
            &mut self,
            name: u64,
            lps: &[u64],
            ty: u64,
            val: u64,
            is_unsafe: bool,
            all: &[u64],
        ) {
            self.push_const_hdr(2, name, lps, ty);
            put_var_u64(&mut self.const_buf, val);
            self.const_buf.push(u8::from(is_unsafe));
            put_nat_list(&mut self.const_buf, all);
        }

        fn decl_axiom(&mut self, name: u64, lps: &[u64], ty: u64, is_unsafe: bool) {
            self.push_const_hdr(3, name, lps, ty);
            self.const_buf.push(u8::from(is_unsafe));
        }

        #[allow(clippy::too_many_arguments)]
        fn decl_induct(
            &mut self,
            name: u64,
            lps: &[u64],
            ty: u64,
            num_params: u64,
            num_indices: u64,
            all: &[u64],
            ctors: &[u64],
            num_nested: u64,
            is_rec: bool,
            is_unsafe: bool,
            is_reflexive: bool,
        ) {
            self.push_const_hdr(4, name, lps, ty);
            put_var_u64(&mut self.const_buf, num_params);
            put_var_u64(&mut self.const_buf, num_indices);
            put_nat_list(&mut self.const_buf, all);
            put_nat_list(&mut self.const_buf, ctors);
            put_var_u64(&mut self.const_buf, num_nested);
            self.const_buf.push(u8::from(is_rec));
            self.const_buf.push(u8::from(is_unsafe));
            self.const_buf.push(u8::from(is_reflexive));
        }

        #[allow(clippy::too_many_arguments)]
        fn decl_ctor(
            &mut self,
            name: u64,
            lps: &[u64],
            ty: u64,
            induct: u64,
            cidx: u64,
            num_params: u64,
            num_fields: u64,
            is_unsafe: bool,
        ) {
            self.push_const_hdr(5, name, lps, ty);
            put_var_u64(&mut self.const_buf, induct);
            put_var_u64(&mut self.const_buf, cidx);
            put_var_u64(&mut self.const_buf, num_params);
            put_var_u64(&mut self.const_buf, num_fields);
            self.const_buf.push(u8::from(is_unsafe));
        }

        #[allow(clippy::too_many_arguments)]
        fn decl_rec(
            &mut self,
            name: u64,
            lps: &[u64],
            ty: u64,
            all: &[u64],
            num_params: u64,
            num_indices: u64,
            num_motives: u64,
            num_minors: u64,
            rules: &[(u64, u64, u64)],
            k: bool,
            is_unsafe: bool,
        ) {
            self.push_const_hdr(6, name, lps, ty);
            put_nat_list(&mut self.const_buf, all);
            put_var_u64(&mut self.const_buf, num_params);
            put_var_u64(&mut self.const_buf, num_indices);
            put_var_u64(&mut self.const_buf, num_motives);
            put_var_u64(&mut self.const_buf, num_minors);
            put_var_u64(&mut self.const_buf, rules.len() as u64);
            for &(ctor, nfields, rhs) in rules {
                put_var_u64(&mut self.const_buf, ctor);
                put_var_u64(&mut self.const_buf, nfields);
                put_var_u64(&mut self.const_buf, rhs);
            }
            self.const_buf.push(u8::from(k));
            self.const_buf.push(u8::from(is_unsafe));
        }

        fn finish(&self, module: u64, extras: &[u64]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(KPROOF_MAGIC);
            put_var_u64(&mut out, self.name_count);
            out.extend_from_slice(&self.name_buf);
            put_var_u64(&mut out, self.level_count);
            out.extend_from_slice(&self.level_buf);
            put_var_u64(&mut out, self.expr_count);
            out.extend_from_slice(&self.expr_buf);
            put_var_u64(&mut out, module);
            put_nat_list(&mut out, extras);
            put_var_u64(&mut out, self.const_count);
            out.extend_from_slice(&self.const_buf);
            out
        }
    }

    #[test]
    fn roundtrip_all_name_level_expr_and_decl_kinds() {
        let mut b = KProofBuilder::new();
        // Names: str, num, nested
        let n_mod = b.name_str(0, "TestMod");
        let n_u = b.name_str(0, "u");
        let n_v = b.name_str(0, "v");
        let n_ax = b.name_str(n_mod, "ax");
        let n_def = b.name_num(n_mod, 42);
        let n_thm = b.name_str(n_mod, "main_thm");
        let n_op = b.name_str(n_mod, "op");
        let n_ind = b.name_str(n_mod, "MyBox");
        let n_ctor0 = b.name_str(n_ind, "mk");
        let n_ctor1 = b.name_str(n_ind, "nil");
        let n_rec = b.name_str(n_ind, "rec");
        let n_unicode = b.name_str(n_mod, "α_β_🚀");

        // Levels: zero(0), succ, max, imax, param
        let l1 = b.level_succ(0);
        let lu = b.level_param(n_u);
        let lv = b.level_param(n_v);
        let lmax = b.level_max(l1, lu);
        let limax = b.level_imax(lu, lv);

        // Exprs: bvar(0), sort(1), const(2), app(3), lam(4), forallE(5), letE(6), nat(7), str(8), proj(9)
        let e_b0 = b.expr_bvar(0);
        let e_prop = b.expr_sort(0);
        let e_type = b.expr_sort(l1);
        let e_sort_imax = b.expr_sort(limax);
        let e_const = b.expr_const(n_ax, &[lmax, limax]);
        let e_app = b.expr_app(e_const, e_prop);
        let e_lam0 = b.expr_lam(n_u, e_prop, e_b0, 0);
        let e_lam1 = b.expr_lam(n_v, e_prop, e_b0, 1); // alpha-eq to e_lam0
        let e_pi2 = b.expr_forall(n_u, e_prop, e_b0, 2);
        let e_pi3 = b.expr_forall(n_v, e_type, e_sort_imax, 3);
        let e_let_dep = b.expr_let(n_u, e_type, e_prop, e_b0, false);
        let e_let_nd = b.expr_let(n_v, e_type, e_prop, e_b0, true);
        let e_nat_small = b.expr_nat_u64(u64::MAX);
        let big = BigUint::from(u64::MAX) + BigUint::from(123_456_789u64);
        let e_nat_big = b.expr_nat_big(&big);
        let e_str = b.expr_str("goldbach\tπ\u{1F680}");
        let e_proj = b.expr_proj(n_ind, 0, e_app);

        // Decls: deliberately place ctor1 before induct & ctor0, and rec in between, to test
        // SMap hash-bucket order reconstruction alongside consecutive non-inductive decls.
        b.decl_axiom(n_ax, &[n_u, n_v], e_pi3, false);
        b.decl_ctor(n_ctor1, &[n_u], e_type, n_ind, 1, 0, 0, false);
        b.decl_defn(
            n_def,
            &[n_u],
            e_pi2,
            e_lam0,
            2,
            7,
            1, // Safe
            &[n_def],
        );
        b.decl_induct(
            n_ind,
            &[n_u],
            e_type,
            0,
            0,
            &[n_ind],
            &[n_ctor0, n_ctor1],
            0,
            false,
            false,
            false,
        );
        b.decl_opaque(n_op, &[], e_type, e_nat_big, false, &[n_op]);
        b.decl_ctor(n_ctor0, &[n_u], e_type, n_ind, 0, 0, 1, false);
        b.decl_thm(n_thm, &[], e_prop, e_let_nd, &[n_thm]);
        b.decl_rec(
            n_rec,
            &[n_u],
            e_type,
            &[n_ind],
            0,
            0,
            1,
            2,
            &[(n_ctor0, 1, e_lam1), (n_ctor1, 0, e_nat_small)],
            true,
            false,
        );
        // Additional defn variants: opaque/abbrev hints, partial/unsafe safety
        let n_def_op = b.name_str(n_mod, "def_op");
        let n_def_ab = b.name_str(n_mod, "def_ab");
        b.decl_defn(n_def_op, &[], e_type, e_str, 0, 0, 2, &[n_def_op]);
        b.decl_defn(n_def_ab, &[], e_type, e_proj, 1, 0, 0, &[n_def_ab]);
        let _ = (e_let_dep, n_unicode);

        let bytes = b.finish(n_mod, &[n_ax, n_def, n_thm]);

        let mut arena = GlobalArena::new();
        let stats = load_kproof_bytes(&bytes, &mut arena).expect("valid synthetic kproof");
        assert_eq!(stats.header.version, 1);
        assert_eq!(stats.header.module_name, "TestMod");
        assert_eq!(stats.header.extras.len(), 3);
        assert_eq!(stats.names, 15);
        assert_eq!(stats.levels, 6);
        assert_eq!(stats.exprs, 16);
        assert_eq!(stats.constants, 10);
        assert_eq!(stats.inductive_blocks, 1);
        assert_eq!(stats.bytes, bytes.len());
        assert_eq!(arena.num_decls(), 10);
        assert_eq!(arena.inductive_blocks.len(), 1);

        // Verify alpha-equivalent lambdas (e_lam0 & e_lam1) collapsed in GlobalArena.
        assert_eq!(arena.num_exprs(), 15);
        assert_eq!(arena.cold_bignats, vec![big]);
        assert!((0..arena.expr_packed.len()).any(|i| {
            let e = arena.get_expr(ExprId(i as u32));
            e.tag == ExprTag::LetE && (e.flags & crate::types::expr_flags::NON_DEP_LET) == 0
        }));
        assert!((0..arena.expr_packed.len()).any(|i| {
            let e = arena.get_expr(ExprId(i as u32));
            e.tag == ExprTag::LetE && (e.flags & crate::types::expr_flags::NON_DEP_LET) != 0
        }));
        assert!(arena
            .cold_strings
            .iter()
            .any(|s| s.as_ref() == "goldbach\tπ\u{1F680}"));
        assert!(arena
            .names
            .iter()
            .any(|n| matches!(n, NameRef::Str { s, .. } if s == "α_β_🚀")));
        assert!(arena
            .names
            .iter()
            .any(|n| matches!(n, NameRef::Num { n: 42, .. })));

        // Verify inductive block grouping placed induct, sorted ctors [cidx=0, cidx=1], rec contiguously.
        let span = arena.inductive_blocks[0];
        assert_eq!(span.types_end - span.types_start, 1);
        assert_eq!(span.ctors_end - span.ctors_start, 2);
        assert_eq!(span.recs_end - span.recs_start, 1);
        match (
            arena.get_decl(DeclId(span.ctors_start)),
            arena.get_decl(DeclId(span.ctors_start + 1)),
        ) {
            (Decl::Constructor(c0), Decl::Constructor(c1)) => {
                assert_eq!(c0.cidx, 0);
                assert_eq!(c1.cidx, 1);
            }
            _ => panic!("expected sorted constructors in block"),
        }

        // Verify `hints` & `safety` variants.
        let def_name = stats.header.extras[1];
        assert_eq!(arena.format_name(def_name), "TestMod.42");
        let def_id = arena.get_decl_id(def_name).unwrap();
        match arena.get_decl(def_id) {
            Decl::Definition { hints, safety, .. } => {
                assert_eq!(*hints, ReducibilityHints::Regular(7));
                assert_eq!(*safety, DefinitionSafety::Safe);
            }
            _ => panic!("expected definition"),
        }
        let op_def_id = arena
            .get_decl_id(arena.lookup_name_path(&["TestMod", "def_op"]).unwrap())
            .unwrap();
        match arena.get_decl(op_def_id) {
            Decl::Definition { hints, safety, .. } => {
                assert_eq!(*hints, ReducibilityHints::Opaque);
                assert_eq!(*safety, DefinitionSafety::Partial);
            }
            _ => panic!("expected definition"),
        }
        let ab_def_id = arena
            .get_decl_id(arena.lookup_name_path(&["TestMod", "def_ab"]).unwrap())
            .unwrap();
        match arena.get_decl(ab_def_id) {
            Decl::Definition {
                hints, safety, val, ..
            } => {
                assert_eq!(*hints, ReducibilityHints::Abbrev);
                assert_eq!(*safety, DefinitionSafety::Unsafe);
                assert_eq!(arena.get_expr(*val).tag, ExprTag::Proj);
            }
            _ => panic!("expected definition"),
        }

        // Verify registered InductiveBlockSpans pass Role 3 span validation & topological sort.
        topo_sort_olean_arena(&mut arena).expect("inductive block spans must validate");

        // Verify file loading API round-trip too.
        let tmp_path =
            std::env::temp_dir().join(format!("flk_kproof_test_{}.kproof", std::process::id()));
        std::fs::write(&tmp_path, &bytes).unwrap();
        let mut arena_file = GlobalArena::new();
        let stats_file = load_kproof_file(&tmp_path, &mut arena_file).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(stats_file.header.module_name, "TestMod");
        assert_eq!(stats_file.constants, 10);
        assert_eq!(arena_file.num_decls(), 10);
    }

    #[test]
    fn kernel_accepts_valid_self_contained_kproof_module() {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_str(0, "ValidMod");
        let n_u = b.name_str(0, "u");
        let n_x = b.name_str(0, "x");
        let n_ax = b.name_str(n_mod, "P");
        let n_id = b.name_str(n_mod, "id_prop");
        let n_thm = b.name_str(n_mod, "main_thm");

        let e_b0 = b.expr_bvar(0);
        let e_prop = b.expr_sort(0);
        let e_ax = b.expr_const(n_ax, &[]);
        // ∀ (x : P), P
        let e_imp = b.expr_forall(n_x, e_ax, e_ax, 0);
        // λ (x : P), x
        let e_lam = b.expr_lam(n_x, e_ax, e_b0, 0);
        // id_prop applied to x inside a lambda: λ (x : P), id_prop x
        let e_id_const = b.expr_const(n_id, &[]);
        let e_app = b.expr_app(e_id_const, e_b0);
        let e_proof = b.expr_lam(n_x, e_ax, e_app, 0);

        b.decl_axiom(n_ax, &[], e_prop, false);
        b.decl_defn(n_id, &[], e_imp, e_lam, 1, 0, 1, &[n_id]);
        b.decl_thm(n_thm, &[], e_imp, e_proof, &[n_thm]);
        let _ = n_u;

        let bytes = b.finish(n_thm, &[n_ax, n_id]);
        let mut arena = GlobalArena::new();
        let stats = load_kproof_bytes(&bytes, &mut arena).unwrap();
        assert_eq!(stats.constants, 3);
        assert!(matches!(check_arena(&arena), KernelOutcome::Accepted));
    }

    #[test]
    fn consecutive_inductive_block_registers_span_and_supports_multi_load() {
        let mut b1 = KProofBuilder::new();
        let n_mod1 = b1.name_str(0, "DepMod");
        let n_ind = b1.name_str(n_mod1, "Tag");
        let n_ctor = b1.name_str(n_ind, "mk");
        let n_rec = b1.name_str(n_ind, "rec");
        let l1 = b1.level_succ(0);
        let e_type = b1.expr_sort(l1);
        b1.decl_induct(
            n_ind,
            &[],
            e_type,
            0,
            0,
            &[n_ind],
            &[n_ctor],
            0,
            false,
            false,
            false,
        );
        b1.decl_ctor(n_ctor, &[], e_type, n_ind, 0, 0, 0, false);
        b1.decl_rec(n_rec, &[], e_type, &[n_ind], 0, 0, 1, 1, &[], false, false);
        let bytes1 = b1.finish(n_mod1, &[]);

        let mut b2 = KProofBuilder::new();
        let n_mod2 = b2.name_str(0, "LeafMod");
        let n_thm = b2.name_str(n_mod2, "leaf_thm");
        let e_b0 = b2.expr_bvar(0);
        let e_prop = b2.expr_sort(0);
        let e_pi = b2.expr_forall(n_thm, e_prop, e_prop, 0);
        let e_lam = b2.expr_lam(n_thm, e_prop, e_b0, 0);
        b2.decl_thm(n_thm, &[], e_pi, e_lam, &[n_thm]);
        let bytes2 = b2.finish(n_mod2, &[]);

        let mut arena = GlobalArena::new();
        let s1 = load_kproof_bytes(&bytes1, &mut arena).unwrap();
        assert_eq!(s1.inductive_blocks, 1);
        assert_eq!(arena.inductive_blocks.len(), 1);
        let s2 = load_kproof_bytes(&bytes2, &mut arena).unwrap();
        assert_eq!(s2.inductive_blocks, 0);
        assert_eq!(arena.num_decls(), 4);
        assert_eq!(arena.inductive_blocks.len(), 1);
    }

    #[test]
    fn rejects_bad_magic_and_truncated_streams() {
        let mut arena = GlobalArena::new();
        for bad in [
            b"".as_slice(),
            b"KPRF".as_slice(),
            b"KPRF\x02".as_slice(),
            b"olean\x01".as_slice(),
            b"XPRF\x01".as_slice(),
        ] {
            let err = load_kproof_bytes(bad, &mut arena).unwrap_err();
            assert_eq!(err.code, "kproof_magic", "bad magic: {bad:?}");
        }

        // Valid minimal module truncated at every possible byte boundary must return Err cleanly.
        let mut b = KProofBuilder::new();
        let n_mod = b.name_str(0, "M");
        let e_prop = b.expr_sort(0);
        b.decl_axiom(n_mod, &[], e_prop, false);
        let valid = b.finish(n_mod, &[n_mod]);

        for cut in KPROOF_MAGIC.len()..valid.len() {
            let mut tmp_arena = GlobalArena::new();
            let err = load_kproof_bytes(&valid[..cut], &mut tmp_arena).unwrap_err();
            assert!(
                matches!(err.code, "kproof_truncated" | "kproof_format"),
                "cut={cut} returned unexpected code {}: {}",
                err.code,
                err.detail
            );
            // Atomicity on empty arena: failed load must leave arena untouched.
            assert_eq!(tmp_arena.num_names(), 1);
            assert_eq!(tmp_arena.num_levels(), 1);
            assert_eq!(tmp_arena.num_exprs(), 0);
            assert_eq!(tmp_arena.num_decls(), 0);
        }
    }

    #[test]
    fn rejects_varint_overflow_and_limits() {
        // 1. u64 varint > u64::MAX (10th byte = 0x02)
        let mut buf = Vec::from(*KPROOF_MAGIC);
        buf.extend_from_slice(&[0x80; 9]);
        buf.push(0x02);
        let mut arena = GlobalArena::new();
        assert_eq!(
            load_kproof_bytes(&buf, &mut arena).unwrap_err().code,
            "kproof_overflow"
        );

        // 2. u64 varint exceeding 10 bytes
        let mut buf = Vec::from(*KPROOF_MAGIC);
        buf.extend_from_slice(&[0x80; 11]);
        buf.push(0x00);
        assert_eq!(
            load_kproof_bytes(&buf, &mut arena).unwrap_err().code,
            "kproof_overflow"
        );

        // 3. u32 overflow on Expr::BVar
        let mut b = KProofBuilder::new();
        let n_mod = b.name_str(0, "M");
        b.expr_bvar(u64::from(u32::MAX) + 1);
        let bad_bvar = b.finish(n_mod, &[]);
        assert_eq!(
            load_kproof_bytes(&bad_bvar, &mut arena).unwrap_err().code,
            "kproof_overflow"
        );

        // 4. BigNat > MAX_BIGNAT_BYTES (65536)
        let mut bad_big = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut bad_big, 1); // 1 name (anon)
        put_var_u64(&mut bad_big, 1); // 1 level (zero)
        put_var_u64(&mut bad_big, 1); // 1 expr
        bad_big.push(7); // LitNat
        bad_big.resize(bad_big.len() + MAX_BIGNAT_BYTES, 0x80);
        bad_big.push(0x01);
        assert_eq!(
            load_kproof_bytes(&bad_big, &mut arena).unwrap_err().code,
            "kproof_overflow"
        );

        // 5. Limits: MAX_NAMES, MAX_LEVELS, MAX_EXPRS, MAX_CONSTANTS, MAX_LIST_LEN, MAX_STR_BYTES
        let mut over_names = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut over_names, (MAX_NAMES + 1) as u64);
        assert_eq!(
            load_kproof_bytes(&over_names, &mut arena).unwrap_err().code,
            "kproof_limit"
        );

        let mut zero_names = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut zero_names, 0);
        assert_eq!(
            load_kproof_bytes(&zero_names, &mut arena).unwrap_err().code,
            "kproof_format"
        );

        let mut over_levels = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut over_levels, 1);
        put_var_u64(&mut over_levels, (MAX_LEVELS + 1) as u64);
        assert_eq!(
            load_kproof_bytes(&over_levels, &mut arena)
                .unwrap_err()
                .code,
            "kproof_limit"
        );

        let mut over_exprs = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut over_exprs, 1);
        put_var_u64(&mut over_exprs, 1);
        put_var_u64(&mut over_exprs, (MAX_EXPRS + 1) as u64);
        assert_eq!(
            load_kproof_bytes(&over_exprs, &mut arena).unwrap_err().code,
            "kproof_limit"
        );

        let mut over_str = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut over_str, 2); // 2 names
        over_str.push(1);
        put_var_u64(&mut over_str, 0);
        put_var_u64(&mut over_str, (MAX_STR_BYTES + 1) as u64);
        assert_eq!(
            load_kproof_bytes(&over_str, &mut arena).unwrap_err().code,
            "kproof_limit"
        );

        let mut over_list = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut over_list, 1);
        put_var_u64(&mut over_list, 1);
        put_var_u64(&mut over_list, 0);
        put_var_u64(&mut over_list, 0); // module = anon
        put_var_u64(&mut over_list, (MAX_LIST_LEN + 1) as u64);
        assert_eq!(
            load_kproof_bytes(&over_list, &mut arena).unwrap_err().code,
            "kproof_limit"
        );

        let mut over_consts = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut over_consts, 1);
        put_var_u64(&mut over_consts, 1);
        put_var_u64(&mut over_consts, 0);
        put_var_u64(&mut over_consts, 0);
        put_var_u64(&mut over_consts, 0);
        put_var_u64(&mut over_consts, (MAX_CONSTANTS + 1) as u64);
        assert_eq!(
            load_kproof_bytes(&over_consts, &mut arena)
                .unwrap_err()
                .code,
            "kproof_limit"
        );
    }

    #[test]
    fn rejects_quot_info_fvar_mvar_trailing_bytes_and_malformed_nodes() {
        let mut arena = GlobalArena::new();

        // 1. Trailing bytes rejected
        let mut b = KProofBuilder::new();
        let n_mod = b.name_str(0, "M");
        let mut with_trailing = b.finish(n_mod, &[]);
        with_trailing.push(0x00);
        let err = load_kproof_bytes(&with_trailing, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("trailing bytes"), "{}", err.detail);

        // 2. quotInfo (constant tag 7) rejected cleanly
        let mut b_quot = KProofBuilder::new();
        let n_mod = b_quot.name_str(0, "Quot");
        let e_prop = b_quot.expr_sort(0);
        b_quot.push_const_hdr(7, n_mod, &[], e_prop);
        b_quot.const_buf.push(0); // QuotKind::Type
        let quot_bytes = b_quot.finish(n_mod, &[]);
        let err = load_kproof_bytes(&quot_bytes, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("quotient primitive"), "{}", err.detail);

        // 3. FVar/MVar/MData expr tags (>= 10) rejected cleanly
        for bad_etag in [10u8, 11u8, 12u8, 255u8] {
            let mut b_expr = KProofBuilder::new();
            let n_mod = b_expr.name_str(0, "M");
            b_expr.expr_count += 1;
            b_expr.expr_buf.push(bad_etag);
            put_var_u64(&mut b_expr.expr_buf, 0);
            let bad_bytes = b_expr.finish(n_mod, &[]);
            let err = load_kproof_bytes(&bad_bytes, &mut arena).unwrap_err();
            assert_eq!(err.code, "kproof_format");
            assert!(err.detail.contains("expr tag"), "{}", err.detail);
        }

        // 4. Out-of-bounds forward reference in DAG
        let mut b_fwd = KProofBuilder::new();
        b_fwd.name_count += 1;
        b_fwd.name_buf.push(1);
        put_var_u64(&mut b_fwd.name_buf, 1); // self-reference at index 1!
        put_str(&mut b_fwd.name_buf, "bad");
        let fwd_bytes = b_fwd.finish(0, &[]);
        assert_eq!(
            load_kproof_bytes(&fwd_bytes, &mut arena).unwrap_err().code,
            "kproof_format"
        );

        // 5. Invalid UTF-8 in string
        let mut b_utf8 = KProofBuilder::new();
        b_utf8.name_count += 1;
        b_utf8.name_buf.push(1);
        put_var_u64(&mut b_utf8.name_buf, 0);
        put_var_u64(&mut b_utf8.name_buf, 2);
        b_utf8.name_buf.extend_from_slice(&[0xff, 0xfe]);
        let utf8_bytes = b_utf8.finish(0, &[]);
        assert_eq!(
            load_kproof_bytes(&utf8_bytes, &mut arena).unwrap_err().code,
            "kproof_format"
        );

        // 6. Orphan constructor without inductive owner
        let mut b_orphan = KProofBuilder::new();
        let n_mod = b_orphan.name_str(0, "M");
        let n_missing_ind = b_orphan.name_str(n_mod, "Missing");
        let n_ctor = b_orphan.name_str(n_missing_ind, "mk");
        let e_prop = b_orphan.expr_sort(0);
        b_orphan.decl_ctor(n_ctor, &[], e_prop, n_missing_ind, 0, 0, 0, false);
        let orphan_bytes = b_orphan.finish(n_mod, &[]);
        let err = load_kproof_bytes(&orphan_bytes, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(
            err.detail.contains("missing inductive owner"),
            "{}",
            err.detail
        );
    }

    #[test]
    fn loads_real_goldbach_kproof_files_if_present() {
        let paths = [
            (
                "/root/AI4S/scratch/agy-psi/blitz/Task8e78ac21647ba04105f97cb2.kproof",
                "Conjectures.Cuts.Task8e78ac21647ba04105f97cb2",
                6481usize,
                5usize,
                101_339usize,
                487usize,
                0usize,
            ),
            (
                "/root/AI4S/scratch/agy-psi/blitz/Task670f9d4e3ff2b80ff35d23ed.kproof",
                "Conjectures.Cuts.Task670f9d4e3ff2b80ff35d23ed",
                17004usize,
                14usize,
                619_394usize,
                2684usize,
                10usize,
            ),
        ];

        for &(
            path_str,
            expected_mod,
            expected_names,
            expected_levels,
            expected_exprs,
            expected_consts,
            expected_blocks,
        ) in &paths
        {
            let path = Path::new(path_str);
            if !path.exists() {
                return;
            }
            let mut arena = GlobalArena::new();
            let stats = load_kproof_file(path, &mut arena)
                .unwrap_or_else(|e| panic!("failed loading {path_str}: {e}"));

            assert_eq!(stats.header.version, 1);
            assert_eq!(stats.header.module_name, expected_mod);
            assert_eq!(stats.names, expected_names);
            assert_eq!(stats.levels, expected_levels);
            assert_eq!(stats.exprs, expected_exprs);
            assert_eq!(stats.constants, expected_consts);
            assert_eq!(stats.inductive_blocks, expected_blocks);
            assert_eq!(arena.num_decls(), expected_consts);
            assert_eq!(arena.inductive_blocks.len(), expected_blocks);
            assert!(
                arena.get_decl_id(stats.header.module).is_some(),
                "expected module theorem {} in decl_by_name",
                stats.header.module_name
            );

            topo_sort_olean_arena(&mut arena)
                .unwrap_or_else(|e| panic!("topo_sort failed on {path_str}: {e}"));

            eprintln!(
                "[kproof real] file={} module={} bytes={} names={} levels={} exprs={} constants={} inductive_blocks={} arena_exprs={} parse_ms={:.3}",
                path.file_name().unwrap().to_string_lossy(),
                stats.header.module_name,
                stats.bytes,
                stats.names,
                stats.levels,
                stats.exprs,
                stats.constants,
                stats.inductive_blocks,
                arena.num_exprs(),
                stats.parse_ms
            );
        }
    }

    #[test]
    fn kproof_overlay_avoids_geometric_doubling_on_exact_snapshot_base() {
        let mut arena = GlobalArena::new_uninterned();
        let base_exprs = 400_000usize;
        for i in 0..base_exprs {
            arena.push_uninterned_bvar((i & 0xff) as u32);
        }
        let prop = arena.push_uninterned_sort(LevelId::ZERO);
        let base_decls = 10_000usize;
        for i in 0..base_decls {
            let nm = arena.intern_name_num(NameId::ANONYMOUS, i as u64);
            arena.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }
        arena.expr_packed.shrink_to_fit();
        arena.expr_uses.shrink_to_fit();
        arena.decls.shrink_to_fit();

        let base_expr_len = arena.expr_packed.len();
        let base_decl_len = arena.decls.len();

        let mut b = KProofBuilder::new();
        let n_mod = b.name_str(0, "OverlayExact");
        let n_ax = b.name_str(n_mod, "extra_ax");
        let e_prop = b.expr_sort(0);
        b.decl_axiom(n_ax, &[], e_prop, false);
        let bytes = b.finish(n_mod, &[]);

        let mut roots = Vec::new();
        let mut scratch = KProofParseScratch::new();
        let (stats, _delta) = load_kproof_overlay_daemon_bytes_with_scratch(
            &bytes,
            &mut arena,
            &mut roots,
            &mut scratch,
        )
        .expect("overlay on exact-capacity base should succeed");
        assert_eq!(stats.constants, 1);
        assert!(arena.expr_packed.capacity() < base_expr_len * 2);
        assert!(arena.expr_uses.capacity() < base_expr_len * 2);
        assert!(arena.decls.capacity() < base_decl_len * 2);
    }
}
