#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

//! Persistent binary `.flksnap` verified environment snapshots (`FLKSNAP\x01` & `FLKSNAP\x02`).
//!
//! Integrity & trust-boundary guarantees:
//! - 100% safe Rust (`#![forbid(unsafe_code)]`), zero external serialization crates.
//! - **Unkeyed integrity only (not cryptographic authentication)**: the 16 MiB striped
//!   FIPS 180-4 SHA-256 digests and single-level header/TOC root detect accidental corruption,
//!   truncation, and mid-load mutation, but do **not** prevent an attacker with write access
//!   from forging a new snapshot and recomputing its unkeyed SHA-256 root. Cross-host trust
//!   requires external signing/HMAC or `--verify-snapshot-inputs` against trusted `.olean`/`.kproof`
//!   files.
//! - Single-pass streaming load + inline stripe SHA-256 verification eliminates same-length
//!   verify-then-read TOCTOU windows on disk.
//! - Bounds-checked, overflow-safe, OOM-capped decoding (`MIN_SNAPSHOT_STRIPE_SIZE` floor +
//!   `try_reserve_exact` against remaining byte lengths) + full post-load table index
//!   verification in `GlobalArena`.
//! - Optional input provenance re-hashing (`verify_snapshot_inputs`) fails closed on empty
//!   provenance and detects any drift or deletion of underlying `.olean` / `.olean.private` /
//!   `.olean.server` / `.kproof` files.

use crate::arena::intern::{GlobalArena, InductiveBlockSpan, SnapshotArenaParts};
use crate::kernel::CheckPolicy;
use crate::receipt::Sha256;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, ConstructorInfo, Decl, DefinitionSafety, ExprHot, ExprId,
    ExprTag, InductiveInfo, KernelError, LevelId, LevelNode, NameId, NameNode, QuotKind,
    RecursorInfo, RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;
use std::fmt::Write as _;

#[cfg(feature = "native-io")]
use crate::parse::kproof::DEFAULT_MAX_KPROOF_FILE_BYTES;
#[cfg(feature = "native-io")]
use crate::parse::olean_loader::{
    open_regular_file_nofollow, open_regular_file_within_roots, LoadedInputDigest, OleanSearchPath,
    ResolveCache, DEFAULT_MAX_OLEAN_FILE_BYTES,
};
#[cfg(feature = "native-io")]
use crate::parse::olean_private::open_sibling;
#[cfg(feature = "native-io")]
use crate::receipt::sha256_bytes;
#[cfg(feature = "native-io")]
use std::fs::{self, File};
#[cfg(feature = "native-io")]
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(feature = "native-io")]
use std::path::{Component, Path, PathBuf};
#[cfg(feature = "native-io")]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "native-io")]
use std::sync::{mpsc, Mutex};

pub const SNAPSHOT_MAGIC: &[u8; 8] = b"FLKSNAP\x01";
pub const SNAPSHOT_FORMAT_VERSION: u32 = 1;
pub const SNAPSHOT_MAGIC_V2: &[u8; 8] = b"FLKSNAP\x02";
pub const SNAPSHOT_FORMAT_VERSION_V2: u32 = 2;
pub const MIN_SNAPSHOT_STRIPE_SIZE: usize = 64 * 1024; // 64 KiB floor prevents stripe-table OOM
pub const SNAPSHOT_STRIPE_SIZE: usize = 16 * 1024 * 1024; // 16 MiB
pub const MAX_SNAPSHOT_STRIPE_SIZE: usize = 64 * 1024 * 1024;
pub const MAX_SNAPSHOT_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
pub const MAX_SNAPSHOT_STRIPES: usize =
    (MAX_SNAPSHOT_BYTES / (MIN_SNAPSHOT_STRIPE_SIZE as u64)) as usize;
const _: () = assert!(MAX_SNAPSHOT_STRIPES > 0);
const HEADER_LEN: usize = 80;
const TOC_ENTRY_LEN: usize = 20;
const MERKLE_DOMAIN_TAG_V1: &[u8] = b"FLKSNAP_V1_ROOT";
const MERKLE_DOMAIN_TAG_V2: &[u8] = b"FLKSNAP_V2_ROOT";

pub const SNAPSHOT_FLAG_UNINTERNED_EXPRS: u32 = 1 << 0;
pub const SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS: u32 = 1 << 1;
pub const SNAPSHOT_FLAG_PUBLIC_ONLY: u32 = 1 << 2;
const KNOWN_SNAPSHOT_FLAGS_MASK: u32 =
    SNAPSHOT_FLAG_UNINTERNED_EXPRS | SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS | SNAPSHOT_FLAG_PUBLIC_ONLY;

const SEC_METADATA: u32 = 1;
const SEC_NAMES: u32 = 2;
const SEC_LEVELS: u32 = 3;
const SEC_EXPRS: u32 = 4;
const SEC_COLD: u32 = 5;
const SEC_DECLS: u32 = 6;
const SEC_IND_BLOCKS: u32 = 7;
const SEC_EXTRA_THEOREMS: u32 = 8;
const SEC_EXPRS_V2: u32 = 9;
const SEC_DECLS_V2: u32 = 10;
const SEC_LAZY_META: u32 = 11;
#[cfg(test)]
const NUM_SECTIONS: usize = 8;
const MAX_SECTION_ID: usize = 11;

type TocEntry = (u32, u64, u64);
type TocList = Vec<TocEntry>;

/// SHA-256 integrity provenance of one `.olean`, sidecar, or `.kproof` file verified to build a snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotInputProvenance {
    pub module: String,
    pub kind: String,
    pub ext: String,
    pub bytes: u64,
    pub sha256: String,
}

#[cfg(feature = "native-io")]
impl From<&LoadedInputDigest> for SnapshotInputProvenance {
    fn from(d: &LoadedInputDigest) -> Self {
        Self {
            module: d.module.clone(),
            kind: d.kind.to_string(),
            ext: d.ext.to_string(),
            bytes: d.bytes,
            sha256: d.sha256.clone(),
        }
    }
}

/// Snapshot metadata covered by the snapshot's unkeyed SHA-256 integrity root digest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SnapshotMeta {
    pub policy: CheckPolicy,
    pub flags: u32,
    pub verified_decl_len: usize,
    pub modules: Vec<String>,
    pub provenance: Vec<SnapshotInputProvenance>,
    pub merkle_root_hex: String,
    pub stripe_count: usize,
    pub payload_bytes: u64,
}

/// Persistent `--lazy-proofs` soundness metadata stored in `FLKSNAP\x02` (`SEC_LAZY_META`),
/// enabling sound `--serve-kproof`, `--kproof` overlays, and transitive axiom auditing on
/// proof-elided snapshot bases.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SnapshotLazyMeta {
    /// Strictly ascending `arena.decls` indices that were verified `Decl::Theorem`s
    /// subsequently demoted to `Decl::Axiom` when their proof bodies were stripped.
    pub demoted_theorem_slots: Vec<u32>,
    /// Strictly ascending `(decl_slot, dep_unit_starts)` lists restoring `V2Session`'s
    /// `ElidedProofDepGraph` for cross-wave cycle detection.
    pub elided_proof_deps: Vec<(u32, Vec<u32>)>,
    /// Strictly ascending `(decl_slot, dep_decl_indices)` lists restoring `LazyAxiomTracker`
    /// for transitive axiom / `sorryAx` / compiler-axiom auditing.
    pub stripped_val_deps: Vec<(u32, Vec<u32>)>,
}

/// Fully verified and reconstructed `.flksnap` snapshot.
#[derive(Debug)]
pub struct LoadedSnapshot {
    pub arena: GlobalArena,
    pub meta: SnapshotMeta,
    pub lazy_meta: Option<SnapshotLazyMeta>,
}

/// Parameters controlling snapshot encoding.
#[derive(Clone, Debug)]
pub struct SnapshotSaveOptions<'a> {
    pub policy: CheckPolicy,
    pub flags: u32,
    pub modules: &'a [String],
    pub provenance: &'a [SnapshotInputProvenance],
    pub threads: usize,
}

fn corrupt(detail: impl Into<String>) -> KernelError {
    KernelError::new("SNAPSHOT_CORRUPT", detail)
}

fn digest_to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn policy_to_u32(policy: CheckPolicy) -> u32 {
    match policy {
        CheckPolicy::StrictArena => 0,
        CheckPolicy::OleanLibrary => 1,
    }
}

fn u32_to_policy(raw: u32) -> Result<CheckPolicy, KernelError> {
    match raw {
        0 => Ok(CheckPolicy::StrictArena),
        1 => Ok(CheckPolicy::OleanLibrary),
        _ => Err(corrupt(format!("unknown snapshot policy tag {raw}"))),
    }
}

/// Compute 16 MiB (or custom `stripe_size`) SHA-256 digests over `payload`.
/// Parallelized via `std::thread::scope` when `native-io` is enabled and `stripes > 1 && threads > 1`.
fn compute_stripe_digests(payload: &[u8], stripe_size: usize, threads: usize) -> Vec<[u8; 32]> {
    let stripe_count = payload.len().div_ceil(stripe_size).max(1);
    let hash_one = |idx: usize| -> [u8; 32] {
        let start = idx.saturating_mul(stripe_size).min(payload.len());
        let end = start.saturating_add(stripe_size).min(payload.len());
        let mut h = Sha256::new();
        h.update(&payload[start..end]);
        h.finalize()
    };

    #[cfg(feature = "native-io")]
    {
        let eff = threads.clamp(1, 64).min(stripe_count);
        if eff > 1 {
            let mut out = vec![[0u8; 32]; stripe_count];
            let next = AtomicUsize::new(0);
            let out_lock = Mutex::new(&mut out);
            let mut results: Vec<Vec<(usize, [u8; 32])>> = Vec::with_capacity(eff);
            std::thread::scope(|scope| {
                let mut joins = Vec::with_capacity(eff);
                for _ in 0..eff {
                    let next = &next;
                    joins.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= stripe_count {
                                break;
                            }
                            local.push((idx, hash_one(idx)));
                        }
                        local
                    }));
                }
                let mut panic_payload = None;
                for j in joins {
                    match j.join() {
                        Ok(part) => results.push(part),
                        Err(payload) => {
                            if panic_payload.is_none() {
                                panic_payload = Some(payload);
                            }
                        }
                    }
                }
                if let Some(payload) = panic_payload {
                    std::panic::resume_unwind(payload);
                }
            });
            let dst = out_lock.into_inner().expect("stripe lock");
            for part in results {
                for (idx, dig) in part {
                    dst[idx] = dig;
                }
            }
            return out;
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = threads;
    }

    let mut out = Vec::with_capacity(stripe_count);
    for idx in 0..stripe_count {
        out.push(hash_one(idx));
    }
    out
}

/// Single-level unkeyed SHA-256 integrity digest over header prefix, TOC, and stripe digests.
/// Detects accidental corruption/truncation (not cryptographic authentication against forgery).
fn compute_integrity_root(
    version: u32,
    header_prefix: &[u8; 48],
    toc_bytes: &[u8],
    stripes: &[[u8; 32]],
) -> [u8; 32] {
    let domain_tag = match version {
        SNAPSHOT_FORMAT_VERSION => MERKLE_DOMAIN_TAG_V1,
        SNAPSHOT_FORMAT_VERSION_V2 => MERKLE_DOMAIN_TAG_V2,
        _ => unreachable!("validated snapshot version"),
    };
    let mut h = Sha256::new();
    h.update(header_prefix);
    h.update(domain_tag);
    h.update(toc_bytes);
    for d in stripes {
        h.update(d);
    }
    h.finalize()
}

// =============================================================================
// Little-Endian Streaming Sink Helpers (Memory & Direct File I/O)
// =============================================================================

trait SnapSink {
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError>;
    fn written(&self) -> u64;
}

struct VecSink {
    buf: Vec<u8>,
    start_offset: usize,
}

impl SnapSink for VecSink {
    #[inline]
    fn write_bytes(&mut self, data: &[u8]) -> Result<(), KernelError> {
        self.buf.extend_from_slice(data);
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        (self.buf.len() - self.start_offset) as u64
    }
}

#[cfg(feature = "native-io")]
struct SerialStripeSink<'a> {
    out: BufWriter<&'a mut File>,
    stripe_buf: Vec<u8>,
    stripe_size: usize,
    stripes: Vec<[u8; 32]>,
    written: u64,
}

#[cfg(feature = "native-io")]
impl<'a> SerialStripeSink<'a> {
    fn new(
        file: &'a mut File,
        stripe_size: usize,
        expected_payload: usize,
    ) -> Result<Self, KernelError> {
        let cap = stripe_size.min(expected_payload.max(64 * 1024));
        let mut stripe_buf = Vec::new();
        stripe_buf
            .try_reserve_exact(cap)
            .map_err(|_| corrupt("snapshot serial stripe buffer allocation failed"))?;
        Ok(Self {
            out: BufWriter::with_capacity(1024 * 1024, file),
            stripe_buf,
            stripe_size,
            stripes: Vec::new(),
            written: 0,
        })
    }

    fn flush_stripe(&mut self) -> Result<(), KernelError> {
        if self.stripe_buf.is_empty() {
            return Ok(());
        }
        let dig = sha256_bytes(&self.stripe_buf);
        self.stripes.push(dig);
        self.out.write_all(&self.stripe_buf).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to write snapshot payload: {e}"),
            )
        })?;
        self.stripe_buf.clear();
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<[u8; 32]>, KernelError> {
        self.flush_stripe()?;
        if self.stripes.is_empty() {
            self.stripes.push(Sha256::new().finalize());
        }
        self.out.flush().map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to flush snapshot payload: {e}"),
            )
        })?;
        Ok(self.stripes)
    }
}

#[cfg(feature = "native-io")]
impl SnapSink for SerialStripeSink<'_> {
    #[inline]
    fn write_bytes(&mut self, mut data: &[u8]) -> Result<(), KernelError> {
        self.written = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        while !data.is_empty() {
            let space = self.stripe_size - self.stripe_buf.len();
            let take = data.len().min(space);
            self.stripe_buf.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.stripe_buf.len() == self.stripe_size {
                self.flush_stripe()?;
            }
        }
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.written
    }
}

/// Pipelined multi-stripe sink: encodes into bounded 16 MiB stripe buffers on the caller thread
/// while background worker threads compute SHA-256 digests in parallel and a dedicated writer
/// thread flushes stripes sequentially to disk and recycles buffers.
#[cfg(feature = "native-io")]
struct PipelinedStripeSink<'a> {
    cur: Vec<u8>,
    stripe_size: usize,
    stripe_idx: usize,
    raw_tx: Option<mpsc::Sender<(usize, Vec<u8>)>>,
    recycle_rx: mpsc::Receiver<Vec<u8>>,
    abort: &'a AtomicBool,
    written: u64,
}

#[cfg(feature = "native-io")]
impl<'a> PipelinedStripeSink<'a> {
    fn new(
        first_buf: Vec<u8>,
        stripe_size: usize,
        raw_tx: mpsc::Sender<(usize, Vec<u8>)>,
        recycle_rx: mpsc::Receiver<Vec<u8>>,
        abort: &'a AtomicBool,
    ) -> Self {
        Self {
            cur: first_buf,
            stripe_size,
            stripe_idx: 0,
            raw_tx: Some(raw_tx),
            recycle_rx,
            abort,
            written: 0,
        }
    }

    fn flush_full_stripe(&mut self) -> Result<(), KernelError> {
        if self.abort.load(Ordering::Acquire) {
            return Err(KernelError::new(
                "SNAPSHOT_IO",
                "snapshot background writer aborted",
            ));
        }
        let idx = self.stripe_idx;
        self.stripe_idx += 1;
        let full = std::mem::take(&mut self.cur);
        if let Some(tx) = &self.raw_tx {
            if tx.send((idx, full)).is_err() {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot background hash worker closed",
                ));
            }
        }
        let mut next = self.recycle_rx.recv().map_err(|_| {
            KernelError::new("SNAPSHOT_IO", "snapshot background writer terminated early")
        })?;
        next.clear();
        self.cur = next;
        Ok(())
    }

    fn finish(mut self) -> Result<(), KernelError> {
        if !self.cur.is_empty() {
            if self.abort.load(Ordering::Acquire) {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot background writer aborted",
                ));
            }
            let idx = self.stripe_idx;
            self.stripe_idx += 1;
            let tail = std::mem::take(&mut self.cur);
            if let Some(tx) = &self.raw_tx {
                if tx.send((idx, tail)).is_err() {
                    return Err(KernelError::new(
                        "SNAPSHOT_IO",
                        "snapshot background hash worker closed",
                    ));
                }
            }
        }
        // Drop `raw_tx` so hash workers drain and terminate cleanly.
        self.raw_tx = None;
        Ok(())
    }
}

#[cfg(feature = "native-io")]
impl SnapSink for PipelinedStripeSink<'_> {
    #[inline]
    fn write_bytes(&mut self, mut data: &[u8]) -> Result<(), KernelError> {
        self.written = self
            .written
            .checked_add(data.len() as u64)
            .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
        while !data.is_empty() {
            let space = self.stripe_size - self.cur.len();
            let take = data.len().min(space);
            self.cur.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.cur.len() == self.stripe_size {
                self.flush_full_stripe()?;
            }
        }
        Ok(())
    }

    #[inline]
    fn written(&self) -> u64 {
        self.written
    }
}

struct Writer<S: SnapSink> {
    sink: S,
}

impl Writer<VecSink> {
    fn with_prefixed_vec(buf: Vec<u8>) -> Self {
        let start_offset = buf.len();
        Self {
            sink: VecSink { buf, start_offset },
        }
    }
}

impl<S: SnapSink> Writer<S> {
    #[cfg(feature = "native-io")]
    fn new(sink: S) -> Self {
        Self { sink }
    }

    #[inline]
    fn pos(&self) -> u64 {
        self.sink.written()
    }

    #[inline]
    fn push_u8(&mut self, v: u8) -> Result<(), KernelError> {
        self.sink.write_bytes(&[v])
    }

    #[inline]
    fn push_u32(&mut self, v: u32) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    #[inline]
    fn push_u64(&mut self, v: u64) -> Result<(), KernelError> {
        self.sink.write_bytes(&v.to_le_bytes())
    }

    fn push_bytes(&mut self, b: &[u8]) -> Result<(), KernelError> {
        let len = u32::try_from(b.len()).map_err(|_| corrupt("snapshot byte slice exceeds u32"))?;
        self.push_u32(len)?;
        self.sink.write_bytes(b)
    }

    fn push_str(&mut self, s: &str) -> Result<(), KernelError> {
        self.push_bytes(s.as_bytes())
    }

    fn push_name_slice(&mut self, names: &[NameId]) -> Result<(), KernelError> {
        let len = u32::try_from(names.len()).map_err(|_| corrupt("name slice exceeds u32"))?;
        self.push_u32(len)?;
        for &n in names {
            self.push_u32(n.0)?;
        }
        Ok(())
    }

    fn push_decl(&mut self, d: &Decl) -> Result<(), KernelError> {
        match d {
            Decl::Axiom {
                name,
                level_params,
                ty,
                is_unsafe,
            } => {
                self.push_u8(0)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u8(u8::from(*is_unsafe))?;
            }
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                hints,
                safety,
                all,
            } => {
                self.push_u8(1)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                match *hints {
                    ReducibilityHints::Opaque => self.push_u8(0)?,
                    ReducibilityHints::Abbrev => self.push_u8(1)?,
                    ReducibilityHints::Regular(h) => {
                        self.push_u8(2)?;
                        self.push_u32(h)?;
                    }
                }
                let s_tag = match *safety {
                    DefinitionSafety::Unsafe => 0,
                    DefinitionSafety::Safe => 1,
                    DefinitionSafety::Partial => 2,
                };
                self.push_u8(s_tag)?;
                self.push_name_slice(all)?;
            }
            Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            } => {
                self.push_u8(2)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                self.push_name_slice(all)?;
            }
            Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                is_unsafe,
                all,
            } => {
                self.push_u8(3)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                self.push_u32(val.0)?;
                self.push_u8(u8::from(*is_unsafe))?;
                self.push_name_slice(all)?;
            }
            Decl::Quot {
                name,
                level_params,
                ty,
                kind,
            } => {
                self.push_u8(4)?;
                self.push_u32(name.0)?;
                self.push_name_slice(level_params)?;
                self.push_u32(ty.0)?;
                let q_tag = match *kind {
                    QuotKind::Type => 0,
                    QuotKind::Ctor => 1,
                    QuotKind::Lift => 2,
                    QuotKind::Ind => 3,
                };
                self.push_u8(q_tag)?;
            }
            Decl::Inductive(info) => {
                self.push_u8(5)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_indices)?;
                self.push_name_slice(&info.all)?;
                self.push_name_slice(&info.ctors)?;
                self.push_u32(info.num_nested)?;
                self.push_u8(u8::from(info.is_rec))?;
                self.push_u8(u8::from(info.is_unsafe))?;
                self.push_u8(u8::from(info.is_reflexive))?;
            }
            Decl::Constructor(info) => {
                self.push_u8(6)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_u32(info.indep_ind.0)?;
                self.push_u32(info.cidx)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_fields)?;
                self.push_u8(u8::from(info.is_unsafe))?;
            }
            Decl::Recursor(info) => {
                self.push_u8(7)?;
                self.push_u32(info.name.0)?;
                self.push_name_slice(&info.level_params)?;
                self.push_u32(info.ty.0)?;
                self.push_name_slice(&info.all)?;
                self.push_u32(info.num_params)?;
                self.push_u32(info.num_indices)?;
                self.push_u32(info.num_motives)?;
                self.push_u32(info.num_minors)?;
                let nrules = u32::try_from(info.rules.len())
                    .map_err(|_| corrupt("recursor rules exceed u32"))?;
                self.push_u32(nrules)?;
                for r in info.rules.iter() {
                    self.push_u32(r.ctor.0)?;
                    self.push_u32(r.nfields)?;
                    self.push_u32(r.rhs.0)?;
                }
                self.push_u8(u8::from(info.k))?;
                self.push_u8(u8::from(info.is_unsafe))?;
            }
        }
        Ok(())
    }
}

// =============================================================================
// Bounds-Checked, OOM-Capped Reader Helpers (Memory & Streaming File)
// =============================================================================

trait SnapSource {
    fn remaining(&self) -> usize;
    /// Return a non-empty contiguous verified slice of upcoming bytes (<= `remaining()`),
    /// or an empty slice iff `remaining() == 0`.
    fn peek_slice(&mut self) -> Result<&[u8], KernelError>;
    /// Advance past `n` bytes previously returned by `peek_slice()`.
    fn consume(&mut self, n: usize);
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError>;
    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError>;
}

struct SliceSource<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceSource<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl SnapSource for SliceSource<'_> {
    #[inline]
    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    #[inline]
    fn peek_slice(&mut self) -> Result<&[u8], KernelError> {
        Ok(&self.data[self.pos..])
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        let end = self
            .pos
            .checked_add(dst.len())
            .ok_or_else(|| corrupt("snapshot read offset overflow"))?;
        if end > self.data.len() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        dst.copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(())
    }

    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| corrupt("snapshot read offset overflow"))?;
        if end > self.data.len() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        out.extend_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(out)
    }
}

/// Source of SHA-256-verified 16 MiB (or custom `stripe_size`) payload stripes read in a single
/// forward pass over the snapshot file (zero seeks, zero TOCTOU).
#[cfg(feature = "native-io")]
trait StripePuller {
    fn next_stripe(&mut self) -> Result<Option<Vec<u8>>, KernelError>;
    fn recycle_stripe(&mut self, buf: Vec<u8>);
    fn abort(&mut self);
}

#[cfg(feature = "native-io")]
fn verify_no_trailing_bytes(file: &mut File) -> Result<(), KernelError> {
    let mut extra = [0u8; 1];
    loop {
        match file.read(&mut extra) {
            Ok(0) => return Ok(()),
            Ok(_) => {
                return Err(corrupt(
                    "snapshot file grew or has trailing bytes during verification",
                ));
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed checking snapshot EOF: {e}"),
                ));
            }
        }
    }
}

/// Single-threaded single-pass stripe verifier: reads each full stripe once, hashes the entire
/// stripe in one `sha256_bytes` call (eliminating per-field I/O and SHA-256 calls), and exposes
/// contiguous verified `&[u8]` slices to the decoder.
#[cfg(feature = "native-io")]
struct SerialStripePuller {
    file: File,
    recorded_stripes: Vec<[u8; 32]>,
    stripe_size: usize,
    payload_len: usize,
    bytes_read: usize,
    stripe_idx: usize,
    full_hasher: Option<Sha256>,
    spare: Option<Vec<u8>>,
}

#[cfg(feature = "native-io")]
impl SerialStripePuller {
    fn new(
        file: File,
        recorded_stripes: Vec<[u8; 32]>,
        stripe_size: usize,
        payload_len: usize,
        full_hasher: Option<Sha256>,
    ) -> Self {
        Self {
            file,
            recorded_stripes,
            stripe_size,
            payload_len,
            bytes_read: 0,
            stripe_idx: 0,
            full_hasher,
            spare: None,
        }
    }

    fn finish(mut self) -> Result<Option<[u8; 32]>, KernelError> {
        if self.payload_len == 0 {
            let empty = Sha256::new().finalize();
            if self.recorded_stripes.len() != 1 || self.recorded_stripes[0] != empty {
                return Err(corrupt(
                    "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
                ));
            }
            self.stripe_idx = 1;
        }
        if self.stripe_idx != self.recorded_stripes.len() {
            return Err(corrupt(
                "snapshot payload stripe count mismatch after streaming verification",
            ));
        }
        verify_no_trailing_bytes(&mut self.file)?;
        Ok(self.full_hasher.map(|h| h.finalize()))
    }
}

#[cfg(feature = "native-io")]
impl StripePuller for SerialStripePuller {
    fn next_stripe(&mut self) -> Result<Option<Vec<u8>>, KernelError> {
        if self.bytes_read >= self.payload_len {
            return Ok(None);
        }
        let take = self.stripe_size.min(self.payload_len - self.bytes_read);
        let mut buf = self.spare.take().unwrap_or_default();
        if buf.capacity() < take {
            buf.clear();
            buf.try_reserve_exact(take)
                .map_err(|_| corrupt("snapshot stripe buffer allocation failed"))?;
        }
        buf.resize(take, 0);
        self.file.read_exact(&mut buf).map_err(|e| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                corrupt("snapshot truncated during streaming verification")
            } else {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed reading snapshot section: {e}"),
                )
            }
        })?;
        if let Some(fh) = &mut self.full_hasher {
            fh.update(&buf);
        }
        let actual = sha256_bytes(&buf);
        let Some(expected) = self.recorded_stripes.get(self.stripe_idx) else {
            return Err(corrupt("snapshot stripe index out of bounds"));
        };
        if actual != *expected {
            return Err(corrupt(
                "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
            ));
        }
        self.bytes_read += take;
        self.stripe_idx += 1;
        Ok(Some(buf))
    }

    fn recycle_stripe(&mut self, buf: Vec<u8>) {
        self.spare = Some(buf);
    }

    fn abort(&mut self) {
        self.spare = None;
    }
}

/// Multi-threaded bounded stripe consumer receiving SHA-256-verified stripes in strict order from
/// parallel hash workers while recycling buffers back to the sequential file reader thread.
#[cfg(feature = "native-io")]
struct ParallelStripePuller<'a> {
    verified_rx: mpsc::Receiver<Result<(usize, Vec<u8>), KernelError>>,
    recycle_tx: Option<mpsc::Sender<Vec<u8>>>,
    abort: &'a AtomicBool,
    next_expected: usize,
    stripe_count: usize,
    pending: Vec<Option<Vec<u8>>>,
}

#[cfg(feature = "native-io")]
impl<'a> ParallelStripePuller<'a> {
    fn new(
        verified_rx: mpsc::Receiver<Result<(usize, Vec<u8>), KernelError>>,
        recycle_tx: mpsc::Sender<Vec<u8>>,
        abort: &'a AtomicBool,
        stripe_count: usize,
        num_bufs: usize,
    ) -> Self {
        Self {
            verified_rx,
            recycle_tx: Some(recycle_tx),
            abort,
            next_expected: 0,
            stripe_count,
            pending: vec![None; num_bufs + 2],
        }
    }

    fn finish(mut self) -> Result<(), KernelError> {
        self.recycle_tx = None;
        if self.next_expected != self.stripe_count {
            return Err(corrupt(
                "snapshot payload stripe count mismatch after streaming verification",
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "native-io")]
impl StripePuller for ParallelStripePuller<'_> {
    fn next_stripe(&mut self) -> Result<Option<Vec<u8>>, KernelError> {
        if self.next_expected >= self.stripe_count {
            return Ok(None);
        }
        let cap = self.pending.len();
        let slot = self.next_expected % cap;
        if let Some(buf) = self.pending[slot].take() {
            self.next_expected += 1;
            return Ok(Some(buf));
        }
        loop {
            match self.verified_rx.recv() {
                Ok(Ok((idx, buf))) => {
                    if idx == self.next_expected {
                        self.next_expected += 1;
                        return Ok(Some(buf));
                    }
                    self.pending[idx % cap] = Some(buf);
                }
                Ok(Err(err)) => {
                    self.abort();
                    return Err(err);
                }
                Err(_) => {
                    self.abort();
                    return Err(corrupt("snapshot truncated during streaming verification"));
                }
            }
        }
    }

    fn recycle_stripe(&mut self, buf: Vec<u8>) {
        if let Some(tx) = &self.recycle_tx {
            let _ = tx.send(buf);
        }
    }

    fn abort(&mut self) {
        self.abort.store(true, Ordering::Release);
        self.recycle_tx = None;
        self.pending.fill(None);
    }
}

/// Forward-only buffered cursor over verified payload stripes.
#[cfg(feature = "native-io")]
struct BufferedStripeStream<P: StripePuller> {
    puller: P,
    cur: Vec<u8>,
    pos: usize,
    bytes_consumed: usize,
    payload_len: usize,
}

#[cfg(feature = "native-io")]
impl<P: StripePuller> BufferedStripeStream<P> {
    fn new(puller: P, payload_len: usize) -> Self {
        Self {
            puller,
            cur: Vec::new(),
            pos: 0,
            bytes_consumed: 0,
            payload_len,
        }
    }

    #[inline]
    fn ensure_buffered(&mut self) -> Result<(), KernelError> {
        if self.pos < self.cur.len() {
            return Ok(());
        }
        if !self.cur.is_empty() {
            let old = std::mem::take(&mut self.cur);
            self.puller.recycle_stripe(old);
            self.pos = 0;
        }
        match self.puller.next_stripe()? {
            Some(next) => {
                self.cur = next;
                self.pos = 0;
                Ok(())
            }
            None => Err(corrupt("unexpected EOF in snapshot section")),
        }
    }

    #[inline]
    fn peek_slice(&mut self, max_len: usize) -> Result<&[u8], KernelError> {
        if max_len == 0 {
            return Ok(&[]);
        }
        self.ensure_buffered()?;
        let avail = (self.cur.len() - self.pos).min(max_len);
        Ok(&self.cur[self.pos..self.pos + avail])
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos += n;
        self.bytes_consumed += n;
    }

    fn read_exact_payload(&mut self, mut dst: &mut [u8]) -> Result<(), KernelError> {
        while !dst.is_empty() {
            let avail = self.peek_slice(dst.len())?;
            let n = avail.len();
            dst[..n].copy_from_slice(avail);
            self.consume(n);
            dst = &mut dst[n..];
        }
        Ok(())
    }

    fn skip_and_verify(&mut self, mut len: usize) -> Result<(), KernelError> {
        while len > 0 {
            let n = self.peek_slice(len)?.len();
            self.consume(n);
            len -= n;
        }
        Ok(())
    }

    fn drain_remaining(mut self) -> Result<P, KernelError> {
        if self.bytes_consumed < self.payload_len {
            let rem = self.payload_len - self.bytes_consumed;
            self.skip_and_verify(rem)?;
        }
        if !self.cur.is_empty() {
            let old = std::mem::take(&mut self.cur);
            self.puller.recycle_stripe(old);
        }
        Ok(self.puller)
    }

    fn abort(&mut self) {
        self.cur.clear();
        self.pos = 0;
        self.puller.abort();
    }
}

#[cfg(feature = "native-io")]
struct BufferedSectionSource<'a, P: StripePuller> {
    stream: &'a mut BufferedStripeStream<P>,
    remaining: usize,
}

#[cfg(feature = "native-io")]
impl<'a, P: StripePuller> BufferedSectionSource<'a, P> {
    fn new(stream: &'a mut BufferedStripeStream<P>, len: usize) -> Self {
        Self {
            stream,
            remaining: len,
        }
    }
}

#[cfg(feature = "native-io")]
impl<P: StripePuller> SnapSource for BufferedSectionSource<'_, P> {
    #[inline]
    fn remaining(&self) -> usize {
        self.remaining
    }

    #[inline]
    fn peek_slice(&mut self) -> Result<&[u8], KernelError> {
        self.stream.peek_slice(self.remaining)
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.stream.consume(n);
        self.remaining -= n;
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> Result<(), KernelError> {
        if dst.len() > self.remaining {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        self.stream.read_exact_payload(dst)?;
        self.remaining -= dst.len();
        Ok(())
    }

    fn read_byte_vec(&mut self, len: usize) -> Result<Vec<u8>, KernelError> {
        if len > self.remaining {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        out.resize(len, 0);
        self.read_exact_bytes(&mut out)?;
        Ok(out)
    }
}

struct Reader<S: SnapSource> {
    src: S,
    scratch: Vec<u8>,
}

impl<'a> Reader<SliceSource<'a>> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            src: SliceSource::new(data),
            scratch: Vec::new(),
        }
    }
}

impl<S: SnapSource> Reader<S> {
    #[cfg(feature = "native-io")]
    fn from_source(src: S) -> Self {
        Self {
            src,
            scratch: Vec::new(),
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.src.remaining()
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, KernelError> {
        let avail = self.src.peek_slice()?;
        if let Some(&b) = avail.first() {
            self.src.consume(1);
            return Ok(b);
        }
        Err(corrupt("unexpected EOF in snapshot section"))
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, KernelError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(corrupt(format!("invalid boolean byte {v} in snapshot"))),
        }
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, KernelError> {
        let avail = self.src.peek_slice()?;
        if avail.len() >= 2 {
            let v = u16::from_le_bytes([avail[0], avail[1]]);
            self.src.consume(2);
            return Ok(v);
        }
        let mut b = [0u8; 2];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, KernelError> {
        let avail = self.src.peek_slice()?;
        if avail.len() >= 4 {
            let v = u32::from_le_bytes([avail[0], avail[1], avail[2], avail[3]]);
            self.src.consume(4);
            return Ok(v);
        }
        let mut b = [0u8; 4];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, KernelError> {
        let avail = self.src.peek_slice()?;
        if avail.len() >= 8 {
            let v = u64::from_le_bytes([
                avail[0], avail[1], avail[2], avail[3], avail[4], avail[5], avail[6], avail[7],
            ]);
            self.src.consume(8);
            return Ok(v);
        }
        let mut b = [0u8; 8];
        self.src.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Cap vector pre-allocation by remaining bytes divided by minimum serialized element size.
    fn alloc_vec<T>(&self, count: usize, min_bytes_per_elem: usize) -> Result<Vec<T>, KernelError> {
        let min_total = count
            .checked_mul(min_bytes_per_elem)
            .ok_or_else(|| corrupt("snapshot element count overflow"))?;
        if min_total > self.remaining() {
            return Err(corrupt(
                "snapshot section truncated relative to declared count",
            ));
        }
        let mut v = Vec::new();
        v.try_reserve_exact(count)
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        Ok(v)
    }

    fn read_bytes_into_scratch(&mut self) -> Result<&[u8], KernelError> {
        let len = self.read_u32()? as usize;
        if len > self.remaining() {
            return Err(corrupt("unexpected EOF in snapshot section"));
        }
        if self.scratch.capacity() < len {
            self.scratch.clear();
            self.scratch
                .try_reserve_exact(len)
                .map_err(|_| corrupt("snapshot allocation failed"))?;
        }
        self.scratch.resize(len, 0);
        self.src.read_exact_bytes(&mut self.scratch[..len])?;
        Ok(&self.scratch[..len])
    }

    fn read_string(&mut self) -> Result<String, KernelError> {
        let len = self.read_u32()? as usize;
        let raw = self.src.read_byte_vec(len)?;
        String::from_utf8(raw).map_err(|_| corrupt("invalid UTF-8 string in snapshot"))
    }

    fn read_boxed_str(&mut self) -> Result<Box<str>, KernelError> {
        Ok(self.read_string()?.into_boxed_str())
    }

    fn read_name_box_slice(&mut self) -> Result<Box<[NameId]>, KernelError> {
        let len = self.read_u32()? as usize;
        let mut out = self.alloc_vec(len, 4)?;
        for _ in 0..len {
            out.push(NameId(self.read_u32()?));
        }
        Ok(out.into_boxed_slice())
    }

    fn read_decl(&mut self) -> Result<Decl, KernelError> {
        match self.read_u8()? {
            0 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    is_unsafe,
                })
            }
            1 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let hints = match self.read_u8()? {
                    0 => ReducibilityHints::Opaque,
                    1 => ReducibilityHints::Abbrev,
                    2 => ReducibilityHints::Regular(self.read_u32()?),
                    t => return Err(corrupt(format!("invalid ReducibilityHints tag {t}"))),
                };
                let safety = match self.read_u8()? {
                    0 => DefinitionSafety::Unsafe,
                    1 => DefinitionSafety::Safe,
                    2 => DefinitionSafety::Partial,
                    t => return Err(corrupt(format!("invalid DefinitionSafety tag {t}"))),
                };
                let all = self.read_name_box_slice()?;
                Ok(Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all,
                })
            }
            2 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let all = self.read_name_box_slice()?;
                Ok(Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                })
            }
            3 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let val = ExprId(self.read_u32()?);
                let is_unsafe = self.read_bool()?;
                let all = self.read_name_box_slice()?;
                Ok(Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all,
                })
            }
            4 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let kind = match self.read_u8()? {
                    0 => QuotKind::Type,
                    1 => QuotKind::Ctor,
                    2 => QuotKind::Lift,
                    3 => QuotKind::Ind,
                    t => return Err(corrupt(format!("invalid QuotKind tag {t}"))),
                };
                Ok(Decl::Quot {
                    name,
                    level_params,
                    ty,
                    kind,
                })
            }
            5 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let num_params = self.read_u32()?;
                let num_indices = self.read_u32()?;
                let all = self.read_name_box_slice()?;
                let ctors = self.read_name_box_slice()?;
                let num_nested = self.read_u32()?;
                let is_rec = self.read_bool()?;
                let is_unsafe = self.read_bool()?;
                let is_reflexive = self.read_bool()?;
                Ok(Decl::Inductive(InductiveInfo {
                    name,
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
                }))
            }
            6 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let indep_ind = NameId(self.read_u32()?);
                let cidx = self.read_u32()?;
                let num_params = self.read_u32()?;
                let num_fields = self.read_u32()?;
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Constructor(ConstructorInfo {
                    name,
                    level_params,
                    ty,
                    indep_ind,
                    cidx,
                    num_params,
                    num_fields,
                    is_unsafe,
                }))
            }
            7 => {
                let name = NameId(self.read_u32()?);
                let level_params = self.read_name_box_slice()?;
                let ty = ExprId(self.read_u32()?);
                let all = self.read_name_box_slice()?;
                let num_params = self.read_u32()?;
                let num_indices = self.read_u32()?;
                let num_motives = self.read_u32()?;
                let num_minors = self.read_u32()?;
                let nrules = self.read_u32()? as usize;
                let mut rules = self.alloc_vec(nrules, 12)?;
                for _ in 0..nrules {
                    let ctor = NameId(self.read_u32()?);
                    let nfields = self.read_u32()?;
                    let rhs = ExprId(self.read_u32()?);
                    rules.push(RecursorRule { ctor, nfields, rhs });
                }
                let k = self.read_bool()?;
                let is_unsafe = self.read_bool()?;
                Ok(Decl::Recursor(RecursorInfo {
                    name,
                    level_params,
                    ty,
                    all,
                    num_params,
                    num_indices,
                    num_motives,
                    num_minors,
                    rules: rules.into_boxed_slice(),
                    k,
                    is_unsafe,
                }))
            }
            t => Err(corrupt(format!(
                "invalid Decl discriminant {t} in snapshot"
            ))),
        }
    }

    fn finish(&self) -> Result<(), KernelError> {
        if self.remaining() != 0 {
            return Err(corrupt(format!(
                "trailing {} bytes in snapshot section",
                self.remaining()
            )));
        }
        Ok(())
    }
}

fn tag_to_u8(tag: ExprTag) -> u8 {
    match tag {
        ExprTag::BVar => 0,
        ExprTag::Sort => 1,
        ExprTag::Const => 2,
        ExprTag::App => 3,
        ExprTag::Lam => 4,
        ExprTag::ForallE => 5,
        ExprTag::LetE => 6,
        ExprTag::LitNat => 7,
        ExprTag::LitStr => 8,
        ExprTag::Proj => 9,
        ExprTag::MData => 10,
        ExprTag::FVar => 11,
    }
}

fn u8_to_tag(raw: u8) -> Result<ExprTag, KernelError> {
    match raw {
        0 => Ok(ExprTag::BVar),
        1 => Ok(ExprTag::Sort),
        2 => Ok(ExprTag::Const),
        3 => Ok(ExprTag::App),
        4 => Ok(ExprTag::Lam),
        5 => Ok(ExprTag::ForallE),
        6 => Ok(ExprTag::LetE),
        7 => Ok(ExprTag::LitNat),
        8 => Ok(ExprTag::LitStr),
        9 => Ok(ExprTag::Proj),
        10 => Ok(ExprTag::MData),
        11 => Ok(ExprTag::FVar),
        _ => Err(corrupt(format!("invalid ExprTag byte {raw} in snapshot"))),
    }
}

fn binder_info_to_u8(info: BinderInfo) -> u8 {
    match info {
        BinderInfo::Default => 0,
        BinderInfo::Implicit => 1,
        BinderInfo::StrictImplicit => 2,
        BinderInfo::InstImplicit => 3,
    }
}

fn u8_to_binder_info(raw: u8) -> Result<BinderInfo, KernelError> {
    match raw {
        0 => Ok(BinderInfo::Default),
        1 => Ok(BinderInfo::Implicit),
        2 => Ok(BinderInfo::StrictImplicit),
        3 => Ok(BinderInfo::InstImplicit),
        _ => Err(corrupt(format!(
            "invalid BinderInfo byte {raw} in snapshot"
        ))),
    }
}

// =============================================================================
// Encode / Decode Core (Pure Memory, WASM32-Compatible)
// =============================================================================

/// Encode a verified `GlobalArena` and metadata into a `FLKSNAP\x01` byte buffer
/// protected by 16 MiB parallel-striped SHA-256 + header/TOC/stripe SHA-256 integrity root.
pub fn encode_snapshot_bytes(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    encode_snapshot_bytes_with_stripe_size(arena, opts, SNAPSHOT_STRIPE_SIZE)
}

/// Encode a verified `GlobalArena`, metadata, and optional `--lazy-proofs` soundness metadata
/// into a compact `FLKSNAP\x02` byte buffer (omitting recomputable semantic caches on disk and
/// persisting `ElidedProofDepGraph` + `demoted_theorem_slots` + `stripped_val_deps` when lazy).
pub fn encode_snapshot_v2_bytes(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    encode_snapshot_v2_bytes_with_stripe_size(arena, opts, lazy_meta, SNAPSHOT_STRIPE_SIZE)
}

#[inline]
fn checked_add_u64(acc: &mut u64, delta: u64) -> Result<(), KernelError> {
    *acc = acc
        .checked_add(delta)
        .ok_or_else(|| corrupt("snapshot payload length overflow"))?;
    Ok(())
}

#[inline]
fn bytes_len_u64(len: usize, what: &str) -> Result<u64, KernelError> {
    let n = u32::try_from(len).map_err(|_| corrupt(format!("{what} exceed u32")))?;
    Ok(4 + n as u64)
}

#[inline]
fn name_slice_encoded_len(names: &[NameId]) -> Result<u64, KernelError> {
    let n = u32::try_from(names.len()).map_err(|_| corrupt("name slice exceeds u32"))?;
    Ok(4 + (n as u64) * 4)
}

fn decl_encoded_len(d: &Decl) -> Result<u64, KernelError> {
    let mut n = 0u64;
    match d {
        Decl::Axiom { level_params, .. } | Decl::Quot { level_params, .. } => {
            checked_add_u64(
                &mut n,
                1 + 4 + name_slice_encoded_len(level_params)? + 4 + 1,
            )?;
        }
        Decl::Definition {
            level_params,
            hints,
            all,
            ..
        } => {
            let hints_len = match *hints {
                ReducibilityHints::Opaque | ReducibilityHints::Abbrev => 1u64,
                ReducibilityHints::Regular(_) => 5u64,
            };
            checked_add_u64(
                &mut n,
                1 + 4
                    + name_slice_encoded_len(level_params)?
                    + 4
                    + 4
                    + hints_len
                    + 1
                    + name_slice_encoded_len(all)?,
            )?;
        }
        Decl::Theorem {
            level_params, all, ..
        } => {
            checked_add_u64(
                &mut n,
                1 + 4
                    + name_slice_encoded_len(level_params)?
                    + 4
                    + 4
                    + name_slice_encoded_len(all)?,
            )?;
        }
        Decl::Opaque {
            level_params, all, ..
        } => {
            checked_add_u64(
                &mut n,
                1 + 4
                    + name_slice_encoded_len(level_params)?
                    + 4
                    + 4
                    + 1
                    + name_slice_encoded_len(all)?,
            )?;
        }
        Decl::Inductive(info) => {
            checked_add_u64(
                &mut n,
                1 + 4
                    + name_slice_encoded_len(&info.level_params)?
                    + 4
                    + 4
                    + 4
                    + name_slice_encoded_len(&info.all)?
                    + name_slice_encoded_len(&info.ctors)?
                    + 4
                    + 1
                    + 1
                    + 1,
            )?;
        }
        Decl::Constructor(info) => {
            checked_add_u64(
                &mut n,
                1 + 4 + name_slice_encoded_len(&info.level_params)? + 4 + 4 + 4 + 4 + 4 + 1,
            )?;
        }
        Decl::Recursor(info) => {
            let nrules = u32::try_from(info.rules.len())
                .map_err(|_| corrupt("recursor rules exceed u32"))?;
            checked_add_u64(
                &mut n,
                1 + 4
                    + name_slice_encoded_len(&info.level_params)?
                    + 4
                    + name_slice_encoded_len(&info.all)?
                    + 4
                    + 4
                    + 4
                    + 4
                    + 4
                    + (nrules as u64) * 12
                    + 1
                    + 1,
            )?;
        }
    }
    Ok(n)
}

#[inline]
fn expr_v2_encoded_len(e: &ExprHot) -> u64 {
    match e.tag {
        ExprTag::BVar => {
            if e.a <= u8::MAX as u32 {
                2
            } else {
                5
            }
        }
        ExprTag::Sort | ExprTag::LitStr | ExprTag::MData | ExprTag::FVar => 5,
        ExprTag::Const => {
            if e.b == 0 && e.c == 0 {
                5
            } else {
                13
            }
        }
        ExprTag::App => 9,
        ExprTag::Lam | ExprTag::ForallE | ExprTag::LetE | ExprTag::Proj => 13,
        ExprTag::LitNat => {
            if e.b == 0 && e.c == 0 {
                5
            } else {
                13
            }
        }
    }
}

fn validate_and_measure_dep_table(
    entries: &[(u32, Vec<u32>)],
    decl_count: usize,
    label: &str,
) -> Result<u64, KernelError> {
    let n_entries =
        u32::try_from(entries.len()).map_err(|_| corrupt(format!("{label} entries exceed u32")))?;
    let mut prev_slot: Option<u32> = None;
    let mut total_deps: u64 = 0;
    for (slot, deps) in entries {
        if (*slot as usize) >= decl_count {
            return Err(corrupt(format!("{label} slot {slot} out of bounds")));
        }
        if let Some(prev) = prev_slot {
            if *slot <= prev {
                return Err(corrupt(format!("{label} slots must be strictly ascending")));
            }
        }
        prev_slot = Some(*slot);
        let mut prev_dep: Option<u32> = None;
        for &dep in deps {
            if (dep as usize) >= decl_count {
                return Err(corrupt(format!("{label} dep {dep} out of bounds")));
            }
            if let Some(pd) = prev_dep {
                if dep <= pd {
                    return Err(corrupt(format!(
                        "{label} deps for slot {slot} must be strictly ascending"
                    )));
                }
            }
            prev_dep = Some(dep);
        }
        checked_add_u64(&mut total_deps, deps.len() as u64)?;
    }
    let _ = u32::try_from(total_deps).map_err(|_| corrupt(format!("{label} deps exceed u32")))?;
    let mut len = 8u64;
    checked_add_u64(&mut len, (n_entries as u64) * 8)?;
    checked_add_u64(&mut len, total_deps * 4)?;
    Ok(len)
}

fn decl_unit_span_in_arena(arena: &GlobalArena, decl_idx: usize) -> (usize, usize, bool) {
    let pos = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) <= decl_idx);
    if pos > 0 {
        let span = arena.inductive_blocks[pos - 1];
        if (span.types_start as usize) <= decl_idx && decl_idx < (span.recs_end as usize) {
            return (span.types_start as usize, span.recs_end as usize, true);
        }
    }
    (decl_idx, decl_idx + 1, false)
}

fn validate_lazy_meta_against_arena(
    lazy: &SnapshotLazyMeta,
    arena: &GlobalArena,
) -> Result<(), KernelError> {
    let decl_count = arena.decls.len();
    for &slot in &lazy.demoted_theorem_slots {
        let idx = slot as usize;
        let Some(decl) = arena.decls.get(idx) else {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} out of bounds"
            )));
        };
        if !matches!(
            decl,
            Decl::Axiom {
                is_unsafe: false,
                ..
            }
        ) {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} must point to a safe Decl::Axiom stub"
            )));
        }
        if decl_unit_span_in_arena(arena, idx).2 {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} lies inside an inductive block"
            )));
        }
    }
    for (slot, _deps) in &lazy.stripped_val_deps {
        if lazy.demoted_theorem_slots.binary_search(slot).is_err() {
            return Err(corrupt(format!(
                "stripped_val_deps key {slot} is not listed in demoted_theorem_slots"
            )));
        }
    }
    for (slot, deps) in &lazy.elided_proof_deps {
        let idx = *slot as usize;
        let Some(decl) = arena.decls.get(idx) else {
            return Err(corrupt(format!(
                "elided_proof_deps key {slot} out of bounds"
            )));
        };
        let is_demoted = lazy.demoted_theorem_slots.binary_search(slot).is_ok();
        if !is_demoted && !matches!(decl, Decl::Theorem { .. }) {
            return Err(corrupt(format!(
                "elided_proof_deps key {slot} must belong to demoted_theorem_slots or Decl::Theorem"
            )));
        }
        if decl_unit_span_in_arena(arena, idx).2 {
            return Err(corrupt(format!(
                "elided_proof_deps key {slot} lies inside an inductive block"
            )));
        }
        for &dep in deps {
            let dep_idx = dep as usize;
            if dep_idx >= decl_count {
                return Err(corrupt(format!(
                    "elided_proof_deps target {dep} out of bounds"
                )));
            }
            if dep == *slot {
                return Err(corrupt(format!(
                    "elided_proof_deps contains self-loop at slot {slot}"
                )));
            }
            if decl_unit_span_in_arena(arena, dep_idx).0 != dep_idx {
                return Err(corrupt(format!(
                    "elided_proof_deps target {dep} is not a canonical declaration unit start"
                )));
            }
        }
    }
    Ok(())
}

fn validate_and_measure_lazy_meta(
    lazy: &SnapshotLazyMeta,
    arena: &GlobalArena,
) -> Result<u64, KernelError> {
    let decl_count = arena.decls.len();
    let n_demoted = u32::try_from(lazy.demoted_theorem_slots.len())
        .map_err(|_| corrupt("demoted_theorem_slots exceed u32"))?;
    let mut prev: Option<u32> = None;
    for &slot in &lazy.demoted_theorem_slots {
        if (slot as usize) >= decl_count {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} out of bounds"
            )));
        }
        if let Some(p) = prev {
            if slot <= p {
                return Err(corrupt("demoted_theorem_slots must be strictly ascending"));
            }
        }
        prev = Some(slot);
    }
    let mut len = 4u64 + (n_demoted as u64) * 4;
    checked_add_u64(
        &mut len,
        validate_and_measure_dep_table(&lazy.elided_proof_deps, decl_count, "elided_proof_deps")?,
    )?;
    checked_add_u64(
        &mut len,
        validate_and_measure_dep_table(&lazy.stripped_val_deps, decl_count, "stripped_val_deps")?,
    )?;
    validate_lazy_meta_against_arena(lazy, arena)?;
    Ok(len)
}

fn measure_common_sections(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
) -> Result<(u64, u64, u64, u64, u64, u64), KernelError> {
    // SEC_METADATA
    let mut meta_len = 0u64;
    let _ = u32::try_from(opts.modules.len()).map_err(|_| corrupt("modules exceed u32"))?;
    checked_add_u64(&mut meta_len, 4)?;
    for m in opts.modules {
        checked_add_u64(&mut meta_len, bytes_len_u64(m.len(), "module string")?)?;
    }
    let _ = u32::try_from(opts.provenance.len()).map_err(|_| corrupt("provenance exceeds u32"))?;
    checked_add_u64(&mut meta_len, 4)?;
    for p in opts.provenance {
        checked_add_u64(
            &mut meta_len,
            bytes_len_u64(p.module.len(), "provenance module")?,
        )?;
        checked_add_u64(
            &mut meta_len,
            bytes_len_u64(p.kind.len(), "provenance kind")?,
        )?;
        checked_add_u64(&mut meta_len, bytes_len_u64(p.ext.len(), "provenance ext")?)?;
        checked_add_u64(&mut meta_len, 8)?;
        checked_add_u64(
            &mut meta_len,
            bytes_len_u64(p.sha256.len(), "provenance sha256")?,
        )?;
    }

    // SEC_NAMES
    let _ = u32::try_from(arena.names.len()).map_err(|_| corrupt("names exceed u32"))?;
    let mut names_len = 4u64;
    for node in &arena.names {
        let delta = match node {
            NameNode::Anonymous => 1u64,
            NameNode::Str { s, .. } => 1 + 4 + bytes_len_u64(s.len(), "name string")?,
            NameNode::Num { .. } => 1 + 4 + 8,
        };
        checked_add_u64(&mut names_len, delta)?;
    }

    // SEC_LEVELS
    let _ = u32::try_from(arena.levels.len()).map_err(|_| corrupt("levels exceed u32"))?;
    let mut levels_len = 4u64;
    for &lv in &arena.levels {
        let delta = match lv {
            LevelNode::Zero => 1u64,
            LevelNode::Succ(_) | LevelNode::Param(_) => 5u64,
            LevelNode::Max(_, _) | LevelNode::IMax(_, _) => 9u64,
        };
        checked_add_u64(&mut levels_len, delta)?;
    }

    // SEC_COLD (O(1) for binders & levels, cached_bignats avoids duplicate BigUint::to_bytes_be)
    let nb =
        u32::try_from(arena.cold_binders.len()).map_err(|_| corrupt("cold_binders exceed u32"))?;
    let nl =
        u32::try_from(arena.cold_levels.len()).map_err(|_| corrupt("cold_levels exceed u32"))?;
    let _ = u32::try_from(cached_bignats.len()).map_err(|_| corrupt("cold_bignats exceed u32"))?;
    let _ =
        u32::try_from(arena.cold_strings.len()).map_err(|_| corrupt("cold_strings exceed u32"))?;
    let mut cold_len = 4u64;
    checked_add_u64(&mut cold_len, (nb as u64) * 5)?;
    checked_add_u64(&mut cold_len, 4 + (nl as u64) * 4)?;
    checked_add_u64(&mut cold_len, 4)?;
    for b in cached_bignats {
        checked_add_u64(&mut cold_len, bytes_len_u64(b.len(), "bignat bytes")?)?;
    }
    checked_add_u64(&mut cold_len, 4)?;
    for s in &arena.cold_strings {
        checked_add_u64(&mut cold_len, bytes_len_u64(s.len(), "cold string")?)?;
    }

    // SEC_IND_BLOCKS (O(1))
    let nib = u32::try_from(arena.inductive_blocks.len())
        .map_err(|_| corrupt("inductive_blocks exceed u32"))?;
    let ind_len = 4u64 + (nib as u64) * 24;

    // SEC_EXTRA_THEOREMS
    let _ = u32::try_from(arena.extra_theorems.len())
        .map_err(|_| corrupt("extra_theorems exceed u32"))?;
    let mut extra_len = 4u64;
    for d in &arena.extra_theorems {
        checked_add_u64(&mut extra_len, decl_encoded_len(d)?)?;
    }

    Ok((
        meta_len, names_len, levels_len, cold_len, ind_len, extra_len,
    ))
}

fn measure_snapshot_sections_v1(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
) -> Result<(TocList, u64), KernelError> {
    let (meta_len, names_len, levels_len, cold_len, ind_len, extra_len) =
        measure_common_sections(arena, opts, cached_bignats)?;

    // SEC_EXPRS: pure O(1) arithmetic (4 + n * 18)
    let ne = u32::try_from(arena.expr_hot.len()).map_err(|_| corrupt("exprs exceed u32"))?;
    let mut exprs_len = 4u64;
    checked_add_u64(&mut exprs_len, (ne as u64) * 18)?;

    // SEC_DECLS (+ 14B DeclMeta per decl)
    let _ = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
    let mut decls_len = 4u64;
    for d in &arena.decls {
        checked_add_u64(&mut decls_len, decl_encoded_len(d)? + 14)?;
    }

    let mut toc = Vec::with_capacity(8);
    let mut off = 0u64;
    for (sec_id, len) in [
        (SEC_METADATA, meta_len),
        (SEC_NAMES, names_len),
        (SEC_LEVELS, levels_len),
        (SEC_EXPRS, exprs_len),
        (SEC_COLD, cold_len),
        (SEC_DECLS, decls_len),
        (SEC_IND_BLOCKS, ind_len),
        (SEC_EXTRA_THEOREMS, extra_len),
    ] {
        toc.push((sec_id, off, len));
        checked_add_u64(&mut off, len)?;
    }
    Ok((toc, off))
}

fn measure_snapshot_sections_v2(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<(TocList, u64), KernelError> {
    let (meta_len, names_len, levels_len, cold_len, ind_len, extra_len) =
        measure_common_sections(arena, opts, cached_bignats)?;

    // SEC_EXPRS_V2: compact tag-driven length sum
    let _ = u32::try_from(arena.expr_hot.len()).map_err(|_| corrupt("exprs exceed u32"))?;
    let mut exprs_len = 4u64;
    for e in &arena.expr_hot {
        checked_add_u64(&mut exprs_len, expr_v2_encoded_len(e))?;
    }

    // SEC_DECLS_V2 (omits zero DeclMeta)
    let _ = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
    let mut decls_len = 4u64;
    for d in &arena.decls {
        checked_add_u64(&mut decls_len, decl_encoded_len(d)?)?;
    }

    let mut toc = Vec::with_capacity(if lazy_meta.is_some() { 9 } else { 8 });
    let mut off = 0u64;
    for (sec_id, len) in [
        (SEC_METADATA, meta_len),
        (SEC_NAMES, names_len),
        (SEC_LEVELS, levels_len),
        (SEC_COLD, cold_len),
        (SEC_EXPRS_V2, exprs_len),
        (SEC_DECLS_V2, decls_len),
        (SEC_IND_BLOCKS, ind_len),
        (SEC_EXTRA_THEOREMS, extra_len),
    ] {
        toc.push((sec_id, off, len));
        checked_add_u64(&mut off, len)?;
    }
    if let Some(lazy) = lazy_meta {
        let lazy_len = validate_and_measure_lazy_meta(lazy, arena)?;
        toc.push((SEC_LAZY_META, off, lazy_len));
        checked_add_u64(&mut off, lazy_len)?;
    }
    Ok((toc, off))
}

fn write_u32_slice_batched<S: SnapSink>(
    payload: &mut Writer<S>,
    vals: &[u32],
) -> Result<(), KernelError> {
    let mut batch = [0u8; 4096];
    for chunk in vals.chunks(1024) {
        for (i, &v) in chunk.iter().enumerate() {
            batch[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 4])?;
    }
    Ok(())
}

fn write_sec_metadata<S: SnapSink>(
    payload: &mut Writer<S>,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let mod_len = u32::try_from(opts.modules.len()).map_err(|_| corrupt("modules exceed u32"))?;
    payload.push_u32(mod_len)?;
    for m in opts.modules {
        payload.push_str(m)?;
    }
    let prov_len =
        u32::try_from(opts.provenance.len()).map_err(|_| corrupt("provenance exceeds u32"))?;
    payload.push_u32(prov_len)?;
    for p in opts.provenance {
        payload.push_str(&p.module)?;
        payload.push_str(&p.kind)?;
        payload.push_str(&p.ext)?;
        payload.push_u64(p.bytes)?;
        payload.push_str(&p.sha256)?;
    }
    Ok((SEC_METADATA, start, payload.pos() - start))
}

fn write_sec_names<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let n = u32::try_from(arena.names.len()).map_err(|_| corrupt("names exceed u32"))?;
    payload.push_u32(n)?;
    for node in &arena.names {
        match node {
            NameNode::Anonymous => payload.push_u8(0)?,
            NameNode::Str { parent, s } => {
                let mut hdr = [0u8; 9];
                let slen = u32::try_from(s.len())
                    .map_err(|_| corrupt("snapshot byte slice exceeds u32"))?;
                hdr[0] = 1;
                hdr[1..5].copy_from_slice(&parent.0.to_le_bytes());
                hdr[5..9].copy_from_slice(&slen.to_le_bytes());
                payload.sink.write_bytes(&hdr)?;
                payload.sink.write_bytes(s.as_bytes())?;
            }
            NameNode::Num { parent, n } => {
                let mut rec = [0u8; 13];
                rec[0] = 2;
                rec[1..5].copy_from_slice(&parent.0.to_le_bytes());
                rec[5..13].copy_from_slice(&n.to_le_bytes());
                payload.sink.write_bytes(&rec)?;
            }
        }
    }
    Ok((SEC_NAMES, start, payload.pos() - start))
}

fn write_sec_levels<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let n = u32::try_from(arena.levels.len()).map_err(|_| corrupt("levels exceed u32"))?;
    payload.push_u32(n)?;
    let mut batch = [0u8; 4096];
    let mut used = 0usize;
    for &lv in &arena.levels {
        if used + 9 > batch.len() {
            payload.sink.write_bytes(&batch[..used])?;
            used = 0;
        }
        match lv {
            LevelNode::Zero => {
                batch[used] = 0;
                used += 1;
            }
            LevelNode::Succ(u) => {
                batch[used] = 1;
                batch[used + 1..used + 5].copy_from_slice(&u.0.to_le_bytes());
                used += 5;
            }
            LevelNode::Max(u, v) => {
                batch[used] = 2;
                batch[used + 1..used + 5].copy_from_slice(&u.0.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&v.0.to_le_bytes());
                used += 9;
            }
            LevelNode::IMax(u, v) => {
                batch[used] = 3;
                batch[used + 1..used + 5].copy_from_slice(&u.0.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&v.0.to_le_bytes());
                used += 9;
            }
            LevelNode::Param(p) => {
                batch[used] = 4;
                batch[used + 1..used + 5].copy_from_slice(&p.0.to_le_bytes());
                used += 5;
            }
        }
    }
    if used > 0 {
        payload.sink.write_bytes(&batch[..used])?;
    }
    Ok((SEC_LEVELS, start, payload.pos() - start))
}

fn write_sec_exprs_v1<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let n = u32::try_from(arena.expr_hot.len()).map_err(|_| corrupt("exprs exceed u32"))?;
    payload.push_u32(n)?;
    let mut batch = [0u8; 4096];
    for chunk in arena.expr_hot.chunks(256) {
        for (i, &e) in chunk.iter().enumerate() {
            let off = i * 16;
            batch[off] = tag_to_u8(e.tag);
            batch[off + 1] = e.flags;
            batch[off + 2..off + 4].copy_from_slice(&e.loose_bvar_range.to_le_bytes());
            batch[off + 4..off + 8].copy_from_slice(&e.a.to_le_bytes());
            batch[off + 8..off + 12].copy_from_slice(&e.b.to_le_bytes());
            batch[off + 12..off + 16].copy_from_slice(&e.c.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 16])?;
    }
    for chunk in arena.expr_uses.chunks(2048) {
        for (i, &u) in chunk.iter().enumerate() {
            batch[i * 2..i * 2 + 2].copy_from_slice(&u.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 2])?;
    }
    Ok((SEC_EXPRS, start, payload.pos() - start))
}

fn write_sec_exprs_v2<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let n = u32::try_from(arena.expr_hot.len()).map_err(|_| corrupt("exprs exceed u32"))?;
    payload.push_u32(n)?;
    let mut batch = [0u8; 4096];
    let mut used = 0usize;
    for &e in &arena.expr_hot {
        if used + 13 > batch.len() {
            payload.sink.write_bytes(&batch[..used])?;
            used = 0;
        }
        match e.tag {
            ExprTag::BVar => {
                if e.a <= u8::MAX as u32 {
                    batch[used] = 0;
                    batch[used + 1] = e.a as u8;
                    used += 2;
                } else {
                    batch[used] = 1;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    used += 5;
                }
            }
            ExprTag::Sort => {
                batch[used] = 2;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::Const => {
                if e.b == 0 && e.c == 0 {
                    batch[used] = 3;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    used += 5;
                } else {
                    batch[used] = 4;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                    batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                    used += 13;
                }
            }
            ExprTag::App => {
                batch[used] = 5;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                used += 9;
            }
            ExprTag::Lam => {
                batch[used] = 6;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::ForallE => {
                batch[used] = 7;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::LetE => {
                batch[used] = if (e.flags & expr_flags::NON_DEP_LET) != 0 {
                    9
                } else {
                    8
                };
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::LitNat => {
                if e.b == 0 && e.c == 0 {
                    batch[used] = 10;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    used += 5;
                } else {
                    batch[used] = 11;
                    batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                    batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                    batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                    used += 13;
                }
            }
            ExprTag::LitStr => {
                batch[used] = 12;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::Proj => {
                batch[used] = 13;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                batch[used + 5..used + 9].copy_from_slice(&e.b.to_le_bytes());
                batch[used + 9..used + 13].copy_from_slice(&e.c.to_le_bytes());
                used += 13;
            }
            ExprTag::MData => {
                batch[used] = 14;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
            ExprTag::FVar => {
                batch[used] = 15;
                batch[used + 1..used + 5].copy_from_slice(&e.a.to_le_bytes());
                used += 5;
            }
        }
    }
    if used > 0 {
        payload.sink.write_bytes(&batch[..used])?;
    }
    Ok((SEC_EXPRS_V2, start, payload.pos() - start))
}

fn write_sec_cold<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    cached_bignats: &[Vec<u8>],
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let nb =
        u32::try_from(arena.cold_binders.len()).map_err(|_| corrupt("cold_binders exceed u32"))?;
    payload.push_u32(nb)?;
    let mut b_batch = [0u8; 512 * 5];
    for chunk in arena.cold_binders.chunks(512) {
        for (i, &b) in chunk.iter().enumerate() {
            let off = i * 5;
            b_batch[off..off + 4].copy_from_slice(&b.name.0.to_le_bytes());
            b_batch[off + 4] = binder_info_to_u8(b.info);
        }
        payload.sink.write_bytes(&b_batch[..chunk.len() * 5])?;
    }

    let nl =
        u32::try_from(arena.cold_levels.len()).map_err(|_| corrupt("cold_levels exceed u32"))?;
    payload.push_u32(nl)?;
    let mut l_batch = [0u8; 4096];
    for chunk in arena.cold_levels.chunks(1024) {
        for (i, &lv) in chunk.iter().enumerate() {
            l_batch[i * 4..i * 4 + 4].copy_from_slice(&lv.0.to_le_bytes());
        }
        payload.sink.write_bytes(&l_batch[..chunk.len() * 4])?;
    }

    let nbig =
        u32::try_from(cached_bignats.len()).map_err(|_| corrupt("cold_bignats exceed u32"))?;
    payload.push_u32(nbig)?;
    for bytes in cached_bignats {
        payload.push_bytes(bytes)?;
    }

    let ns =
        u32::try_from(arena.cold_strings.len()).map_err(|_| corrupt("cold_strings exceed u32"))?;
    payload.push_u32(ns)?;
    for s in &arena.cold_strings {
        payload.push_str(s)?;
    }
    Ok((SEC_COLD, start, payload.pos() - start))
}

fn write_sec_ind_blocks<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let nb = u32::try_from(arena.inductive_blocks.len())
        .map_err(|_| corrupt("inductive_blocks exceed u32"))?;
    payload.push_u32(nb)?;
    let mut batch = [0u8; 128 * 24];
    for chunk in arena.inductive_blocks.chunks(128) {
        for (i, &span) in chunk.iter().enumerate() {
            let off = i * 24;
            batch[off..off + 4].copy_from_slice(&span.types_start.to_le_bytes());
            batch[off + 4..off + 8].copy_from_slice(&span.types_end.to_le_bytes());
            batch[off + 8..off + 12].copy_from_slice(&span.ctors_start.to_le_bytes());
            batch[off + 12..off + 16].copy_from_slice(&span.ctors_end.to_le_bytes());
            batch[off + 16..off + 20].copy_from_slice(&span.recs_start.to_le_bytes());
            batch[off + 20..off + 24].copy_from_slice(&span.recs_end.to_le_bytes());
        }
        payload.sink.write_bytes(&batch[..chunk.len() * 24])?;
    }
    Ok((SEC_IND_BLOCKS, start, payload.pos() - start))
}

fn write_sec_extra_theorems<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    let ne = u32::try_from(arena.extra_theorems.len())
        .map_err(|_| corrupt("extra_theorems exceed u32"))?;
    payload.push_u32(ne)?;
    for d in &arena.extra_theorems {
        payload.push_decl(d)?;
    }
    Ok((SEC_EXTRA_THEOREMS, start, payload.pos() - start))
}

fn write_dep_table<S: SnapSink>(
    payload: &mut Writer<S>,
    entries: &[(u32, Vec<u32>)],
) -> Result<(), KernelError> {
    let n_entries = entries.len() as u32;
    let total_deps: u32 = entries.iter().map(|(_, d)| d.len() as u32).sum();
    payload.push_u32(n_entries)?;
    payload.push_u32(total_deps)?;
    let mut hdr_batch = [0u8; 4096];
    for chunk in entries.chunks(512) {
        for (i, (slot, deps)) in chunk.iter().enumerate() {
            let off = i * 8;
            hdr_batch[off..off + 4].copy_from_slice(&slot.to_le_bytes());
            hdr_batch[off + 4..off + 8].copy_from_slice(&(deps.len() as u32).to_le_bytes());
        }
        payload.sink.write_bytes(&hdr_batch[..chunk.len() * 8])?;
    }
    let mut dep_batch = [0u8; 4096];
    let mut used = 0usize;
    for (_, deps) in entries {
        for &d in deps {
            if used == dep_batch.len() {
                payload.sink.write_bytes(&dep_batch)?;
                used = 0;
            }
            dep_batch[used..used + 4].copy_from_slice(&d.to_le_bytes());
            used += 4;
        }
    }
    if used > 0 {
        payload.sink.write_bytes(&dep_batch[..used])?;
    }
    Ok(())
}

fn write_sec_lazy_meta<S: SnapSink>(
    payload: &mut Writer<S>,
    lazy: &SnapshotLazyMeta,
) -> Result<(u32, u64, u64), KernelError> {
    let start = payload.pos();
    payload.push_u32(lazy.demoted_theorem_slots.len() as u32)?;
    write_u32_slice_batched(payload, &lazy.demoted_theorem_slots)?;
    write_dep_table(payload, &lazy.elided_proof_deps)?;
    write_dep_table(payload, &lazy.stripped_val_deps)?;
    Ok((SEC_LAZY_META, start, payload.pos() - start))
}

fn write_snapshot_sections_v1<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
) -> Result<Vec<(u32, u64, u64)>, KernelError> {
    let mut toc: Vec<(u32, u64, u64)> = Vec::with_capacity(8);
    toc.push(write_sec_metadata(payload, opts)?);
    toc.push(write_sec_names(payload, arena)?);
    toc.push(write_sec_levels(payload, arena)?);
    toc.push(write_sec_exprs_v1(payload, arena)?);
    toc.push(write_sec_cold(payload, arena, cached_bignats)?);

    // Section 6: DECLS + DECL_META
    {
        let start = payload.pos();
        let nd = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
        payload.push_u32(nd)?;
        for d in &arena.decls {
            payload.push_decl(d)?;
            payload.sink.write_bytes(&[0u8; 14])?;
        }
        toc.push((SEC_DECLS, start, payload.pos() - start));
    }

    toc.push(write_sec_ind_blocks(payload, arena)?);
    toc.push(write_sec_extra_theorems(payload, arena)?);
    Ok(toc)
}

fn write_snapshot_sections_v2<S: SnapSink>(
    payload: &mut Writer<S>,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<Vec<(u32, u64, u64)>, KernelError> {
    let mut toc: Vec<(u32, u64, u64)> = Vec::with_capacity(if lazy_meta.is_some() { 9 } else { 8 });
    toc.push(write_sec_metadata(payload, opts)?);
    toc.push(write_sec_names(payload, arena)?);
    toc.push(write_sec_levels(payload, arena)?);
    toc.push(write_sec_cold(payload, arena, cached_bignats)?);
    toc.push(write_sec_exprs_v2(payload, arena)?);

    // Section 10: DECLS_V2 (omits redundant zero DeclMeta)
    {
        let start = payload.pos();
        let nd = u32::try_from(arena.decls.len()).map_err(|_| corrupt("decls exceed u32"))?;
        payload.push_u32(nd)?;
        for d in &arena.decls {
            payload.push_decl(d)?;
        }
        toc.push((SEC_DECLS_V2, start, payload.pos() - start));
    }

    toc.push(write_sec_ind_blocks(payload, arena)?);
    toc.push(write_sec_extra_theorems(payload, arena)?);
    if let Some(lazy) = lazy_meta {
        toc.push(write_sec_lazy_meta(payload, lazy)?);
    }
    Ok(toc)
}

fn validate_encode_inputs(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
    version: u32,
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<u32, KernelError> {
    if !(MIN_SNAPSHOT_STRIPE_SIZE..=MAX_SNAPSHOT_STRIPE_SIZE).contains(&stripe_size) {
        return Err(corrupt("invalid snapshot stripe size"));
    }
    if arena.expr_hot.len() != arena.expr_uses.len() {
        return Err(corrupt(
            "arena expr_hot/expr_uses mismatch during snapshot encode",
        ));
    }
    let mut flags = opts.flags & KNOWN_SNAPSHOT_FLAGS_MASK;
    if arena.is_uninterned_exprs() {
        flags |= SNAPSHOT_FLAG_UNINTERNED_EXPRS;
    }
    if version == SNAPSHOT_FORMAT_VERSION_V2 {
        if lazy_meta.is_some() {
            flags |= SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS;
        } else if (flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
            return Err(corrupt(
                "FLKSNAP v2 lazy snapshot requires SnapshotLazyMeta",
            ));
        }
    }
    Ok(flags)
}

struct EncodedHeader {
    toc_bytes: Vec<u8>,
    header_prefix: [u8; 48],
    merkle_root: [u8; 32],
}

#[allow(clippy::too_many_arguments)]
fn build_toc_and_header(
    version: u32,
    flags: u32,
    policy: CheckPolicy,
    stripe_size: usize,
    verified_decl_len: usize,
    payload_len: u64,
    toc: &[(u32, u64, u64)],
    stripes: &[[u8; 32]],
) -> Result<EncodedHeader, KernelError> {
    let magic = match version {
        SNAPSHOT_FORMAT_VERSION => SNAPSHOT_MAGIC,
        SNAPSHOT_FORMAT_VERSION_V2 => SNAPSHOT_MAGIC_V2,
        _ => return Err(corrupt(format!("unsupported encode version {version}"))),
    };
    let stripe_count =
        u32::try_from(stripes.len()).map_err(|_| corrupt("stripe count exceeds u32"))?;
    let mut toc_bytes = Vec::with_capacity(toc.len() * TOC_ENTRY_LEN);
    for &(sec_id, off, len) in toc {
        toc_bytes.extend_from_slice(&sec_id.to_le_bytes());
        toc_bytes.extend_from_slice(&off.to_le_bytes());
        toc_bytes.extend_from_slice(&len.to_le_bytes());
    }
    let mut header_prefix = [0u8; 48];
    header_prefix[0..8].copy_from_slice(magic);
    header_prefix[8..12].copy_from_slice(&version.to_le_bytes());
    header_prefix[12..16].copy_from_slice(&flags.to_le_bytes());
    header_prefix[16..20].copy_from_slice(&policy_to_u32(policy).to_le_bytes());
    header_prefix[20..24].copy_from_slice(&(stripe_size as u32).to_le_bytes());
    header_prefix[24..32].copy_from_slice(&(verified_decl_len as u64).to_le_bytes());
    header_prefix[32..40].copy_from_slice(&payload_len.to_le_bytes());
    header_prefix[40..44].copy_from_slice(&(toc.len() as u32).to_le_bytes());
    header_prefix[44..48].copy_from_slice(&stripe_count.to_le_bytes());

    let merkle_root = compute_integrity_root(version, &header_prefix, &toc_bytes, stripes);
    Ok(EncodedHeader {
        toc_bytes,
        header_prefix,
        merkle_root,
    })
}

fn encode_snapshot_bytes_inner(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
    version: u32,
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    let flags = validate_encode_inputs(arena, opts, stripe_size, version, lazy_meta)?;
    let cached_bignats: Vec<Vec<u8>> = arena
        .cold_bignats
        .iter()
        .map(BigUint::to_bytes_be)
        .collect();
    let (expected_toc, payload_len) = match version {
        SNAPSHOT_FORMAT_VERSION => measure_snapshot_sections_v1(arena, opts, &cached_bignats)?,
        SNAPSHOT_FORMAT_VERSION_V2 => {
            measure_snapshot_sections_v2(arena, opts, &cached_bignats, lazy_meta)?
        }
        _ => unreachable!(),
    };
    let payload_len_usize =
        usize::try_from(payload_len).map_err(|_| corrupt("snapshot payload length overflow"))?;
    let expected_stripes = payload_len_usize.div_ceil(stripe_size).max(1);
    let toc_bytes_len = expected_toc.len() * TOC_ENTRY_LEN;
    let prefix_len = HEADER_LEN + toc_bytes_len + expected_stripes * 32;
    let total_size = prefix_len
        .checked_add(payload_len_usize)
        .ok_or_else(|| corrupt("snapshot total size overflow"))?;
    if (total_size as u64) > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }

    // Single exact-capacity allocation: reserve header/TOC/stripes prefix, write payload in-place.
    let mut out = Vec::new();
    out.try_reserve_exact(total_size)
        .map_err(|_| corrupt("snapshot output allocation failed"))?;
    out.resize(prefix_len, 0);
    let mut payload = Writer::with_prefixed_vec(out);
    let toc = match version {
        SNAPSHOT_FORMAT_VERSION => {
            write_snapshot_sections_v1(&mut payload, arena, opts, &cached_bignats)?
        }
        SNAPSHOT_FORMAT_VERSION_V2 => {
            write_snapshot_sections_v2(&mut payload, arena, opts, &cached_bignats, lazy_meta)?
        }
        _ => unreachable!(),
    };
    let actual_payload_len = payload.pos();
    let mut out = payload.sink.buf;
    if actual_payload_len != payload_len || toc != expected_toc {
        return Err(corrupt("snapshot encoded length mismatch"));
    }

    let stripes = compute_stripe_digests(&out[prefix_len..], stripe_size, opts.threads);
    if stripes.len() != expected_stripes {
        return Err(corrupt("snapshot stripe count mismatch"));
    }
    let EncodedHeader {
        toc_bytes,
        header_prefix,
        merkle_root,
    } = build_toc_and_header(
        version,
        flags,
        opts.policy,
        stripe_size,
        arena.decls.len(),
        payload_len,
        &toc,
        &stripes,
    )?;

    out[0..48].copy_from_slice(&header_prefix);
    out[48..80].copy_from_slice(&merkle_root);
    let toc_end = HEADER_LEN + toc_bytes.len();
    out[HEADER_LEN..toc_end].copy_from_slice(&toc_bytes);
    let mut soff = toc_end;
    for d in &stripes {
        out[soff..soff + 32].copy_from_slice(d);
        soff += 32;
    }

    let meta = SnapshotMeta {
        policy: opts.policy,
        flags,
        verified_decl_len: arena.decls.len(),
        modules: opts.modules.to_vec(),
        provenance: opts.provenance.to_vec(),
        merkle_root_hex: digest_to_hex(&merkle_root),
        stripe_count: stripes.len(),
        payload_bytes: payload_len,
    };
    Ok((out, meta))
}

fn encode_snapshot_bytes_with_stripe_size(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    encode_snapshot_bytes_inner(arena, opts, stripe_size, SNAPSHOT_FORMAT_VERSION, None)
}

fn encode_snapshot_v2_bytes_with_stripe_size(
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    lazy_meta: Option<&SnapshotLazyMeta>,
    stripe_size: usize,
) -> Result<(Vec<u8>, SnapshotMeta), KernelError> {
    encode_snapshot_bytes_inner(
        arena,
        opts,
        stripe_size,
        SNAPSHOT_FORMAT_VERSION_V2,
        lazy_meta,
    )
}

struct ParsedHeader {
    version: u32,
    flags: u32,
    policy: CheckPolicy,
    stripe_size: usize,
    verified_decl_len: u64,
    payload_len_u64: u64,
    payload_len: usize,
    toc_count: usize,
    stripe_count: usize,
    toc_start: usize,
    stripes_start: usize,
    payload_start: usize,
    expected_total: u64,
    header_prefix: [u8; 48],
    recorded_root: [u8; 32],
}

fn parse_snapshot_header(
    hdr: &[u8; HEADER_LEN],
    total_len: u64,
) -> Result<ParsedHeader, KernelError> {
    if total_len > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }
    let expected_version = if &hdr[0..8] == SNAPSHOT_MAGIC {
        SNAPSHOT_FORMAT_VERSION
    } else if &hdr[0..8] == SNAPSHOT_MAGIC_V2 {
        SNAPSHOT_FORMAT_VERSION_V2
    } else {
        return Err(corrupt(
            "invalid snapshot magic (expected FLKSNAP\\x01 or FLKSNAP\\x02)",
        ));
    };
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    if version != expected_version {
        return Err(corrupt(format!(
            "unsupported snapshot format version {version} (expected {expected_version})"
        )));
    }
    let flags = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if (flags & !KNOWN_SNAPSHOT_FLAGS_MASK) != 0 {
        return Err(corrupt(format!("unknown snapshot flags 0x{flags:x}")));
    }
    let policy = u32_to_policy(u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]))?;
    let stripe_size = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    if !(MIN_SNAPSHOT_STRIPE_SIZE..=MAX_SNAPSHOT_STRIPE_SIZE).contains(&stripe_size) {
        return Err(corrupt(format!(
            "invalid snapshot stripe size {stripe_size} (must be in {MIN_SNAPSHOT_STRIPE_SIZE}..={MAX_SNAPSHOT_STRIPE_SIZE})"
        )));
    }
    let verified_decl_len = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let payload_len_u64 = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    let toc_count = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]) as usize;
    let stripe_count = u32::from_le_bytes([hdr[44], hdr[45], hdr[46], hdr[47]]) as usize;

    if toc_count == 0 || toc_count > 32 {
        return Err(corrupt(format!("invalid snapshot TOC count {toc_count}")));
    }
    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| corrupt("snapshot payload length overflow"))?;
    let expected_stripes = payload_len.div_ceil(stripe_size).max(1);
    if expected_stripes > MAX_SNAPSHOT_STRIPES {
        return Err(corrupt(format!(
            "snapshot stripe count {expected_stripes} exceeds maximum {MAX_SNAPSHOT_STRIPES}"
        )));
    }
    if stripe_count != expected_stripes {
        return Err(corrupt(format!(
            "snapshot stripe count {stripe_count} does not match expected {expected_stripes}"
        )));
    }
    let toc_bytes_len = toc_count
        .checked_mul(TOC_ENTRY_LEN)
        .ok_or_else(|| corrupt("snapshot TOC size overflow"))?;
    let stripes_bytes_len = stripe_count
        .checked_mul(32)
        .ok_or_else(|| corrupt("snapshot stripe table overflow"))?;
    let toc_start = HEADER_LEN;
    let stripes_start = toc_start
        .checked_add(toc_bytes_len)
        .ok_or_else(|| corrupt("snapshot offset overflow"))?;
    let payload_start = stripes_start
        .checked_add(stripes_bytes_len)
        .ok_or_else(|| corrupt("snapshot offset overflow"))?;
    let expected_total = (payload_start as u64)
        .checked_add(payload_len_u64)
        .ok_or_else(|| corrupt("snapshot total size overflow"))?;
    if total_len != expected_total {
        return Err(corrupt(format!(
            "snapshot byte length {total_len} does not match header total {expected_total}"
        )));
    }
    let mut header_prefix = [0u8; 48];
    header_prefix.copy_from_slice(&hdr[0..48]);
    let mut recorded_root = [0u8; 32];
    recorded_root.copy_from_slice(&hdr[48..80]);

    Ok(ParsedHeader {
        version,
        flags,
        policy,
        stripe_size,
        verified_decl_len,
        payload_len_u64,
        payload_len,
        toc_count,
        stripe_count,
        toc_start,
        stripes_start,
        payload_start,
        expected_total,
        header_prefix,
        recorded_root,
    })
}

fn parse_toc_spans(
    toc_slice: &[u8],
    hdr: &ParsedHeader,
) -> Result<[Option<(usize, usize)>; MAX_SECTION_ID + 1], KernelError> {
    let mut sec_spans: [Option<(usize, usize)>; MAX_SECTION_ID + 1] = [None; MAX_SECTION_ID + 1];
    let mut toc_reader = Reader::new(toc_slice);
    for _ in 0..hdr.toc_count {
        let sec_id = toc_reader.read_u32()? as usize;
        let off_u64 = toc_reader.read_u64()?;
        let len_u64 = toc_reader.read_u64()?;
        if sec_id == 0 || sec_id > MAX_SECTION_ID {
            return Err(corrupt(format!("unknown snapshot section id {sec_id}")));
        }
        let allowed_for_version = match hdr.version {
            SNAPSHOT_FORMAT_VERSION => matches!(
                sec_id as u32,
                SEC_METADATA
                    | SEC_NAMES
                    | SEC_LEVELS
                    | SEC_EXPRS
                    | SEC_COLD
                    | SEC_DECLS
                    | SEC_IND_BLOCKS
                    | SEC_EXTRA_THEOREMS
            ),
            SNAPSHOT_FORMAT_VERSION_V2 => matches!(
                sec_id as u32,
                SEC_METADATA
                    | SEC_NAMES
                    | SEC_LEVELS
                    | SEC_COLD
                    | SEC_EXPRS_V2
                    | SEC_DECLS_V2
                    | SEC_IND_BLOCKS
                    | SEC_EXTRA_THEOREMS
                    | SEC_LAZY_META
            ),
            _ => false,
        };
        if !allowed_for_version {
            return Err(corrupt(format!(
                "section id {sec_id} not valid for snapshot version {}",
                hdr.version
            )));
        }
        if sec_spans[sec_id].is_some() {
            return Err(corrupt(format!("duplicate snapshot section id {sec_id}")));
        }
        let off = usize::try_from(off_u64).map_err(|_| corrupt("section offset overflow"))?;
        let len = usize::try_from(len_u64).map_err(|_| corrupt("section length overflow"))?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| corrupt("section end overflow"))?;
        if end > hdr.payload_len {
            return Err(corrupt(format!("snapshot section {sec_id} out of bounds")));
        }
        sec_spans[sec_id] = Some((off, len));
    }
    if hdr.version == SNAPSHOT_FORMAT_VERSION_V2 {
        let has_lazy_flag = (hdr.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;
        let has_lazy_sec = sec_spans[SEC_LAZY_META as usize].is_some();
        if has_lazy_flag && !has_lazy_sec {
            return Err(corrupt(
                "FLKSNAP v2 lazy snapshot missing required SEC_LAZY_META section",
            ));
        }
        if !has_lazy_flag && has_lazy_sec {
            return Err(corrupt(
                "unexpected SEC_LAZY_META section in non-lazy FLKSNAP v2 snapshot",
            ));
        }
    }
    // Enforce non-overlapping TOC spans uniformly across both in-memory (`decode_snapshot_bytes`)
    // and single-pass streaming file (`load_snapshot_file_inner`) loaders.
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(MAX_SECTION_ID);
    for (id, span) in sec_spans.iter().enumerate() {
        if let Some((off, len)) = *span {
            spans.push((off, len, id));
        }
    }
    spans.sort_by_key(|&(off, _, id)| (off, id));
    let mut prev_end = 0usize;
    for &(off, len, id) in &spans {
        if off < prev_end {
            return Err(corrupt(format!(
                "overlapping snapshot TOC span for section {id}"
            )));
        }
        prev_end = off + len;
    }
    Ok(sec_spans)
}

#[cfg(feature = "native-io")]
fn required_sections_for_header(hdr: &ParsedHeader) -> Vec<u32> {
    match hdr.version {
        SNAPSHOT_FORMAT_VERSION => vec![
            SEC_METADATA,
            SEC_NAMES,
            SEC_LEVELS,
            SEC_EXPRS,
            SEC_COLD,
            SEC_DECLS,
            SEC_IND_BLOCKS,
            SEC_EXTRA_THEOREMS,
        ],
        SNAPSHOT_FORMAT_VERSION_V2 => {
            let mut ids = vec![
                SEC_METADATA,
                SEC_NAMES,
                SEC_LEVELS,
                SEC_COLD,
                SEC_EXPRS_V2,
                SEC_DECLS_V2,
                SEC_IND_BLOCKS,
                SEC_EXTRA_THEOREMS,
            ];
            if (hdr.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
                ids.push(SEC_LAZY_META);
            }
            ids
        }
        _ => unreachable!(),
    }
}

fn decode_sec_metadata<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<(Vec<String>, Vec<SnapshotInputProvenance>), KernelError> {
    let nm = r.read_u32()? as usize;
    let mut modules = r.alloc_vec(nm, 4)?;
    for _ in 0..nm {
        modules.push(r.read_string()?);
    }
    let np = r.read_u32()? as usize;
    let mut provenance = r.alloc_vec(np, 24)?;
    for _ in 0..np {
        let module = r.read_string()?;
        let kind = r.read_string()?;
        let ext = r.read_string()?;
        let p_bytes = r.read_u64()?;
        let sha256 = r.read_string()?;
        provenance.push(SnapshotInputProvenance {
            module,
            kind,
            ext,
            bytes: p_bytes,
            sha256,
        });
    }
    r.finish()?;
    Ok((modules, provenance))
}

fn decode_sec_names<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<NameNode>, KernelError> {
    let n = r.read_u32()? as usize;
    let mut out = r.alloc_vec(n, 1)?;
    for _ in 0..n {
        match r.read_u8()? {
            0 => out.push(NameNode::Anonymous),
            1 => {
                let parent = NameId(r.read_u32()?);
                let s = r.read_boxed_str()?;
                out.push(NameNode::Str { parent, s });
            }
            2 => {
                let parent = NameId(r.read_u32()?);
                let num = r.read_u64()?;
                out.push(NameNode::Num { parent, n: num });
            }
            t => return Err(corrupt(format!("invalid NameNode tag {t}"))),
        }
    }
    r.finish()?;
    Ok(out)
}

fn decode_sec_levels<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<LevelNode>, KernelError> {
    let n = r.read_u32()? as usize;
    let mut out = r.alloc_vec(n, 1)?;
    while out.len() < n {
        let avail = r.src.peek_slice()?;
        if avail.len() >= 9 {
            let mut pos = 0usize;
            while out.len() < n && pos + 9 <= avail.len() {
                match avail[pos] {
                    0 => {
                        out.push(LevelNode::Zero);
                        pos += 1;
                    }
                    1 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        out.push(LevelNode::Succ(LevelId(a)));
                        pos += 5;
                    }
                    2 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        let b = u32::from_le_bytes([
                            avail[pos + 5],
                            avail[pos + 6],
                            avail[pos + 7],
                            avail[pos + 8],
                        ]);
                        out.push(LevelNode::Max(LevelId(a), LevelId(b)));
                        pos += 9;
                    }
                    3 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        let b = u32::from_le_bytes([
                            avail[pos + 5],
                            avail[pos + 6],
                            avail[pos + 7],
                            avail[pos + 8],
                        ]);
                        out.push(LevelNode::IMax(LevelId(a), LevelId(b)));
                        pos += 9;
                    }
                    4 => {
                        let a = u32::from_le_bytes([
                            avail[pos + 1],
                            avail[pos + 2],
                            avail[pos + 3],
                            avail[pos + 4],
                        ]);
                        out.push(LevelNode::Param(NameId(a)));
                        pos += 5;
                    }
                    t => return Err(corrupt(format!("invalid LevelNode tag {t}"))),
                }
            }
            r.src.consume(pos);
            continue;
        }
        match r.read_u8()? {
            0 => out.push(LevelNode::Zero),
            1 => out.push(LevelNode::Succ(LevelId(r.read_u32()?))),
            2 => {
                let a = LevelId(r.read_u32()?);
                let b = LevelId(r.read_u32()?);
                out.push(LevelNode::Max(a, b));
            }
            3 => {
                let a = LevelId(r.read_u32()?);
                let b = LevelId(r.read_u32()?);
                out.push(LevelNode::IMax(a, b));
            }
            4 => out.push(LevelNode::Param(NameId(r.read_u32()?))),
            t => return Err(corrupt(format!("invalid LevelNode tag {t}"))),
        }
    }
    r.finish()?;
    Ok(out)
}

fn decode_sec_exprs<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<(Vec<ExprHot>, Vec<u16>), KernelError> {
    let n = r.read_u32()? as usize;
    let mut hot = r.alloc_vec(n, 18)?;
    let mut uses = r.alloc_vec(n, 18)?;
    while hot.len() < n {
        let avail = r.src.peek_slice()?;
        let take = (n - hot.len()).min(avail.len() / 16);
        if take > 0 {
            let bytes = take * 16;
            for rec in avail[..bytes].as_chunks::<16>().0 {
                let tag = u8_to_tag(rec[0])?;
                hot.push(ExprHot {
                    tag,
                    flags: rec[1],
                    loose_bvar_range: u16::from_le_bytes([rec[2], rec[3]]),
                    a: u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
                    b: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
                    c: u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
                });
            }
            r.src.consume(bytes);
        } else {
            let mut rec = [0u8; 16];
            r.src.read_exact_bytes(&mut rec)?;
            let tag = u8_to_tag(rec[0])?;
            hot.push(ExprHot {
                tag,
                flags: rec[1],
                loose_bvar_range: u16::from_le_bytes([rec[2], rec[3]]),
                a: u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
                b: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
                c: u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
            });
        }
    }
    while uses.len() < n {
        let avail = r.src.peek_slice()?;
        let take = (n - uses.len()).min(avail.len() / 2);
        if take > 0 {
            let bytes = take * 2;
            for rec in avail[..bytes].as_chunks::<2>().0 {
                uses.push(u16::from_le_bytes(*rec));
            }
            r.src.consume(bytes);
        } else {
            uses.push(r.read_u16()?);
        }
    }
    r.finish()?;
    Ok((hot, uses))
}

#[inline]
fn u32_at(slice: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

const MAX_GLOBAL_EXPR_ID: usize = 0x8000_0000;

fn decode_sec_exprs_v2<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<ExprHot>, KernelError> {
    let n = r.read_u32()? as usize;
    if n >= MAX_GLOBAL_EXPR_ID {
        return Err(corrupt(
            "snapshot expr_hot count exceeds MAX_GLOBAL_EXPR_ID",
        ));
    }
    let mut hot = r.alloc_vec(n, 2)?;
    while hot.len() < n {
        let avail = r.src.peek_slice()?;
        if avail.len() >= 13 {
            let mut pos = 0usize;
            while hot.len() < n && pos + 13 <= avail.len() {
                match avail[pos] {
                    0 => {
                        hot.push(ExprHot {
                            tag: ExprTag::BVar,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: avail[pos + 1] as u32,
                            b: 0,
                            c: 0,
                        });
                        pos += 2;
                    }
                    1 => {
                        hot.push(ExprHot {
                            tag: ExprTag::BVar,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    2 => {
                        hot.push(ExprHot {
                            tag: ExprTag::Sort,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    3 => {
                        hot.push(ExprHot {
                            tag: ExprTag::Const,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    4 => {
                        hot.push(ExprHot {
                            tag: ExprTag::Const,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    5 => {
                        hot.push(ExprHot {
                            tag: ExprTag::App,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: 0,
                        });
                        pos += 9;
                    }
                    6 => {
                        hot.push(ExprHot {
                            tag: ExprTag::Lam,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    7 => {
                        hot.push(ExprHot {
                            tag: ExprTag::ForallE,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    8 => {
                        hot.push(ExprHot {
                            tag: ExprTag::LetE,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    9 => {
                        hot.push(ExprHot {
                            tag: ExprTag::LetE,
                            flags: expr_flags::NON_DEP_LET,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    10 => {
                        hot.push(ExprHot {
                            tag: ExprTag::LitNat,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    11 => {
                        hot.push(ExprHot {
                            tag: ExprTag::LitNat,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    12 => {
                        hot.push(ExprHot {
                            tag: ExprTag::LitStr,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    13 => {
                        hot.push(ExprHot {
                            tag: ExprTag::Proj,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: u32_at(avail, pos + 5),
                            c: u32_at(avail, pos + 9),
                        });
                        pos += 13;
                    }
                    14 => {
                        hot.push(ExprHot {
                            tag: ExprTag::MData,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    15 => {
                        hot.push(ExprHot {
                            tag: ExprTag::FVar,
                            flags: 0,
                            loose_bvar_range: 0,
                            a: u32_at(avail, pos + 1),
                            b: 0,
                            c: 0,
                        });
                        pos += 5;
                    }
                    t => return Err(corrupt(format!("invalid v2 ExprTag byte {t} in snapshot"))),
                }
            }
            r.src.consume(pos);
            continue;
        }
        let expr = match r.read_u8()? {
            0 => ExprHot {
                tag: ExprTag::BVar,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u8()? as u32,
                b: 0,
                c: 0,
            },
            1 => ExprHot {
                tag: ExprTag::BVar,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            2 => ExprHot {
                tag: ExprTag::Sort,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            3 => ExprHot {
                tag: ExprTag::Const,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            4 => ExprHot {
                tag: ExprTag::Const,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            5 => ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: 0,
            },
            6 => ExprHot {
                tag: ExprTag::Lam,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            7 => ExprHot {
                tag: ExprTag::ForallE,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            8 => ExprHot {
                tag: ExprTag::LetE,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            9 => ExprHot {
                tag: ExprTag::LetE,
                flags: expr_flags::NON_DEP_LET,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            10 => ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            11 => ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            12 => ExprHot {
                tag: ExprTag::LitStr,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            13 => ExprHot {
                tag: ExprTag::Proj,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: r.read_u32()?,
                c: r.read_u32()?,
            },
            14 => ExprHot {
                tag: ExprTag::MData,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            15 => ExprHot {
                tag: ExprTag::FVar,
                flags: 0,
                loose_bvar_range: 0,
                a: r.read_u32()?,
                b: 0,
                c: 0,
            },
            t => return Err(corrupt(format!("invalid v2 ExprTag byte {t} in snapshot"))),
        };
        hot.push(expr);
    }
    r.finish()?;
    Ok(hot)
}

struct DecodedColdTables {
    binders: Vec<ColdBinder>,
    levels: Vec<LevelId>,
    bignats: Vec<BigUint>,
    strings: Vec<Box<str>>,
}

fn decode_sec_cold<S: SnapSource>(r: &mut Reader<S>) -> Result<DecodedColdTables, KernelError> {
    let nb = r.read_u32()? as usize;
    let mut binders = r.alloc_vec(nb, 5)?;
    while binders.len() < nb {
        let avail = r.src.peek_slice()?;
        let take = (nb - binders.len()).min(avail.len() / 5);
        if take > 0 {
            let bytes = take * 5;
            for rec in avail[..bytes].as_chunks::<5>().0 {
                let name = NameId(u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]));
                let info = u8_to_binder_info(rec[4])?;
                binders.push(ColdBinder { name, info });
            }
            r.src.consume(bytes);
        } else {
            let name = NameId(r.read_u32()?);
            let info = u8_to_binder_info(r.read_u8()?)?;
            binders.push(ColdBinder { name, info });
        }
    }

    let nl = r.read_u32()? as usize;
    let mut clevels = r.alloc_vec(nl, 4)?;
    while clevels.len() < nl {
        let avail = r.src.peek_slice()?;
        let take = (nl - clevels.len()).min(avail.len() / 4);
        if take > 0 {
            let bytes = take * 4;
            for rec in avail[..bytes].as_chunks::<4>().0 {
                clevels.push(LevelId(u32::from_le_bytes(*rec)));
            }
            r.src.consume(bytes);
        } else {
            clevels.push(LevelId(r.read_u32()?));
        }
    }

    let nbig = r.read_u32()? as usize;
    let mut bignats = r.alloc_vec(nbig, 4)?;
    for _ in 0..nbig {
        let raw = r.read_bytes_into_scratch()?;
        bignats.push(BigUint::from_bytes_be(raw));
    }

    let ns = r.read_u32()? as usize;
    let mut strings = r.alloc_vec(ns, 4)?;
    for _ in 0..ns {
        strings.push(r.read_boxed_str()?);
    }
    r.finish()?;
    Ok(DecodedColdTables {
        binders,
        levels: clevels,
        bignats,
        strings,
    })
}

fn decode_sec_decls<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<Vec<Decl>, KernelError> {
    let nd = r.read_u32()? as usize;
    let mut ds = r.alloc_vec(nd, 16)?;
    for _ in 0..nd {
        let d = r.read_decl()?;
        let lam_arity = r.read_u16()?;
        let used_args = r.read_u64()?;
        let body_head = r.read_u32()?;
        if lam_arity != 0 || used_args != 0 || body_head != 0 {
            return Err(corrupt("snapshot decl_meta mismatch recomputed value"));
        }
        ds.push(d);
    }
    r.finish()?;
    if ds.len() as u64 != verified_decl_len {
        return Err(corrupt(format!(
            "snapshot decl count {} does not match header verified_decl_len {verified_decl_len}",
            ds.len()
        )));
    }
    Ok(ds)
}

fn decode_sec_decls_v2<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<Vec<Decl>, KernelError> {
    let nd = r.read_u32()? as usize;
    let mut ds = r.alloc_vec(nd, 14)?;
    for _ in 0..nd {
        ds.push(r.read_decl()?);
    }
    r.finish()?;
    if ds.len() as u64 != verified_decl_len {
        return Err(corrupt(format!(
            "snapshot decl count {} does not match header verified_decl_len {verified_decl_len}",
            ds.len()
        )));
    }
    Ok(ds)
}

fn decode_sec_ind_blocks<S: SnapSource>(
    r: &mut Reader<S>,
) -> Result<Vec<InductiveBlockSpan>, KernelError> {
    let nb = r.read_u32()? as usize;
    let mut out = r.alloc_vec(nb, 24)?;
    while out.len() < nb {
        let avail = r.src.peek_slice()?;
        let take = (nb - out.len()).min(avail.len() / 24);
        if take > 0 {
            let bytes = take * 24;
            for rec in avail[..bytes].as_chunks::<24>().0 {
                out.push(InductiveBlockSpan {
                    types_start: u32_at(rec, 0),
                    types_end: u32_at(rec, 4),
                    ctors_start: u32_at(rec, 8),
                    ctors_end: u32_at(rec, 12),
                    recs_start: u32_at(rec, 16),
                    recs_end: u32_at(rec, 20),
                });
            }
            r.src.consume(bytes);
        } else {
            out.push(InductiveBlockSpan {
                types_start: r.read_u32()?,
                types_end: r.read_u32()?,
                ctors_start: r.read_u32()?,
                ctors_end: r.read_u32()?,
                recs_start: r.read_u32()?,
                recs_end: r.read_u32()?,
            });
        }
    }
    r.finish()?;
    Ok(out)
}

fn decode_sec_extra_theorems<S: SnapSource>(r: &mut Reader<S>) -> Result<Vec<Decl>, KernelError> {
    let ne = r.read_u32()? as usize;
    let mut out = r.alloc_vec(ne, 12)?;
    for _ in 0..ne {
        out.push(r.read_decl()?);
    }
    r.finish()?;
    Ok(out)
}

fn read_u32_vec_bulk<S: SnapSource>(
    r: &mut Reader<S>,
    count: usize,
) -> Result<Vec<u32>, KernelError> {
    let mut out = r.alloc_vec(count, 4)?;
    while out.len() < count {
        let avail = r.src.peek_slice()?;
        let take = (count - out.len()).min(avail.len() / 4);
        if take > 0 {
            let bytes = take * 4;
            for rec in avail[..bytes].as_chunks::<4>().0 {
                out.push(u32::from_le_bytes(*rec));
            }
            r.src.consume(bytes);
        } else {
            out.push(r.read_u32()?);
        }
    }
    Ok(out)
}

fn decode_dep_table<S: SnapSource>(
    r: &mut Reader<S>,
    decl_count: usize,
    label: &str,
) -> Result<Vec<(u32, Vec<u32>)>, KernelError> {
    let n_entries = r.read_u32()? as usize;
    let total_deps = r.read_u32()? as usize;
    let hdr_bytes = n_entries
        .checked_mul(8)
        .ok_or_else(|| corrupt(format!("{label} header size overflow")))?;
    let dep_bytes = total_deps
        .checked_mul(4)
        .ok_or_else(|| corrupt(format!("{label} dep size overflow")))?;
    let total_needed = hdr_bytes
        .checked_add(dep_bytes)
        .ok_or_else(|| corrupt(format!("{label} section size overflow")))?;
    if total_needed > r.remaining() {
        return Err(corrupt(format!(
            "snapshot {label} section truncated relative to declared count"
        )));
    }

    let mut headers: Vec<(u32, u32)> = Vec::new();
    headers
        .try_reserve_exact(n_entries)
        .map_err(|_| corrupt("snapshot allocation failed"))?;
    let mut prev_slot: Option<u32> = None;
    let mut sum_deps = 0usize;
    for _ in 0..n_entries {
        let slot = r.read_u32()?;
        let len = r.read_u32()?;
        if (slot as usize) >= decl_count {
            return Err(corrupt(format!("{label} slot {slot} out of bounds")));
        }
        if let Some(prev) = prev_slot {
            if slot <= prev {
                return Err(corrupt(format!("{label} slots must be strictly ascending")));
            }
        }
        prev_slot = Some(slot);
        sum_deps = sum_deps
            .checked_add(len as usize)
            .ok_or_else(|| corrupt(format!("{label} dep count overflow")))?;
        headers.push((slot, len));
    }
    if sum_deps != total_deps {
        return Err(corrupt(format!(
            "{label} total_deps {total_deps} does not match sum of entry lengths {sum_deps}"
        )));
    }

    let flat_deps = read_u32_vec_bulk(r, total_deps)?;
    let mut out: Vec<(u32, Vec<u32>)> = Vec::new();
    out.try_reserve_exact(n_entries)
        .map_err(|_| corrupt("snapshot allocation failed"))?;
    let mut off = 0usize;
    for (slot, len) in headers {
        let end = off + len as usize;
        let slice = &flat_deps[off..end];
        let mut prev_dep: Option<u32> = None;
        for &dep in slice {
            if (dep as usize) >= decl_count {
                return Err(corrupt(format!("{label} dep {dep} out of bounds")));
            }
            if let Some(pd) = prev_dep {
                if dep <= pd {
                    return Err(corrupt(format!(
                        "{label} deps for slot {slot} must be strictly ascending"
                    )));
                }
            }
            prev_dep = Some(dep);
        }
        let mut deps = Vec::new();
        deps.try_reserve_exact(slice.len())
            .map_err(|_| corrupt("snapshot allocation failed"))?;
        deps.extend_from_slice(slice);
        out.push((slot, deps));
        off = end;
    }
    Ok(out)
}

fn decode_sec_lazy_meta<S: SnapSource>(
    r: &mut Reader<S>,
    verified_decl_len: u64,
) -> Result<SnapshotLazyMeta, KernelError> {
    let decl_count =
        usize::try_from(verified_decl_len).map_err(|_| corrupt("snapshot decl count overflow"))?;
    let n_demoted = r.read_u32()? as usize;
    let demoted_theorem_slots = read_u32_vec_bulk(r, n_demoted)?;
    let mut prev: Option<u32> = None;
    for &slot in &demoted_theorem_slots {
        if (slot as usize) >= decl_count {
            return Err(corrupt(format!(
                "demoted_theorem_slots entry {slot} out of bounds"
            )));
        }
        if let Some(p) = prev {
            if slot <= p {
                return Err(corrupt("demoted_theorem_slots must be strictly ascending"));
            }
        }
        prev = Some(slot);
    }
    let elided_proof_deps = decode_dep_table(r, decl_count, "elided_proof_deps")?;
    let stripped_val_deps = decode_dep_table(r, decl_count, "stripped_val_deps")?;
    r.finish()?;
    Ok(SnapshotLazyMeta {
        demoted_theorem_slots,
        elided_proof_deps,
        stripped_val_deps,
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_loaded_snapshot(
    hdr: &ParsedHeader,
    modules: Vec<String>,
    provenance: Vec<SnapshotInputProvenance>,
    names: Vec<NameNode>,
    levels: Vec<LevelNode>,
    expr_hot: Vec<ExprHot>,
    expr_uses: Vec<u16>,
    cold_binders: Vec<ColdBinder>,
    cold_levels: Vec<LevelId>,
    cold_bignats: Vec<BigUint>,
    cold_strings: Vec<Box<str>>,
    decls: Vec<Decl>,
    inductive_blocks: Vec<InductiveBlockSpan>,
    extra_theorems: Vec<Decl>,
    lazy_meta: Option<SnapshotLazyMeta>,
) -> Result<LoadedSnapshot, KernelError> {
    let parts = SnapshotArenaParts {
        names,
        levels,
        expr_hot,
        expr_uses,
        cold_binders,
        cold_levels,
        cold_bignats,
        cold_strings,
        decls,
        inductive_blocks,
        extra_theorems,
        uninterned_exprs: (hdr.flags & SNAPSHOT_FLAG_UNINTERNED_EXPRS) != 0,
    };
    let arena = match hdr.version {
        SNAPSHOT_FORMAT_VERSION => GlobalArena::from_snapshot_parts(parts)?,
        SNAPSHOT_FORMAT_VERSION_V2 => GlobalArena::from_snapshot_parts_recomputed(parts)?,
        _ => unreachable!(),
    };
    if let Some(lazy) = lazy_meta.as_ref() {
        validate_lazy_meta_against_arena(lazy, &arena)?;
    }
    let meta = SnapshotMeta {
        policy: hdr.policy,
        flags: hdr.flags,
        verified_decl_len: arena.decls.len(),
        modules,
        provenance,
        merkle_root_hex: digest_to_hex(&hdr.recorded_root),
        stripe_count: hdr.stripe_count,
        payload_bytes: hdr.payload_len_u64,
    };
    Ok(LoadedSnapshot {
        arena,
        meta,
        lazy_meta,
    })
}

/// Verify the unkeyed SHA-256 integrity root and all striped SHA-256 digests, then
/// bounds-check and reconstruct a `GlobalArena` from a `FLKSNAP\x01` or `FLKSNAP\x02` buffer.
///
/// Note: `.flksnap` provides unkeyed integrity against corruption/truncation, not cryptographic
/// authentication against a maliciously re-hashed snapshot.
pub fn decode_snapshot_bytes(bytes: &[u8], threads: usize) -> Result<LoadedSnapshot, KernelError> {
    if bytes.len() < HEADER_LEN {
        return Err(corrupt("snapshot truncated before header"));
    }
    let mut hdr_bytes = [0u8; HEADER_LEN];
    hdr_bytes.copy_from_slice(&bytes[..HEADER_LEN]);
    let hdr = parse_snapshot_header(&hdr_bytes, bytes.len() as u64)?;

    // 1. Verify header + TOC + stripe digest table against unkeyed integrity root FIRST.
    let toc_slice = &bytes[hdr.toc_start..hdr.stripes_start];
    let stripes_slice = &bytes[hdr.stripes_start..hdr.payload_start];
    let mut recorded_stripes = Vec::new();
    recorded_stripes
        .try_reserve_exact(hdr.stripe_count)
        .map_err(|_| corrupt("snapshot stripe table allocation failed"))?;
    for &d in stripes_slice.as_chunks::<32>().0 {
        recorded_stripes.push(d);
    }

    let actual_root = compute_integrity_root(
        hdr.version,
        &hdr.header_prefix,
        toc_slice,
        &recorded_stripes,
    );
    if actual_root != hdr.recorded_root {
        return Err(corrupt(
            "snapshot integrity root verification failed (corrupted or modified header/TOC/stripes)",
        ));
    }

    // 2. Verify all 16 MiB payload stripes in parallel BEFORE deserializing any section!
    let payload_slice = &bytes[hdr.payload_start..hdr.expected_total as usize];
    let actual_stripes = compute_stripe_digests(payload_slice, hdr.stripe_size, threads);
    if actual_stripes != recorded_stripes {
        return Err(corrupt(
            "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
        ));
    }

    // 3. Parse and validate TOC section spans.
    let sec_spans = parse_toc_spans(toc_slice, &hdr)?;
    let section = |id: u32| -> Result<&[u8], KernelError> {
        let (off, len) = sec_spans[id as usize]
            .ok_or_else(|| corrupt(format!("missing required snapshot section {id}")))?;
        Ok(&payload_slice[off..off + len])
    };

    let (modules, provenance) = decode_sec_metadata(&mut Reader::new(section(SEC_METADATA)?))?;
    let names = decode_sec_names(&mut Reader::new(section(SEC_NAMES)?))?;
    let levels = decode_sec_levels(&mut Reader::new(section(SEC_LEVELS)?))?;
    let cold = decode_sec_cold(&mut Reader::new(section(SEC_COLD)?))?;
    let (expr_hot, expr_uses, decls, lazy_meta) = match hdr.version {
        SNAPSHOT_FORMAT_VERSION => {
            let (eh, eu) = decode_sec_exprs(&mut Reader::new(section(SEC_EXPRS)?))?;
            let ds =
                decode_sec_decls(&mut Reader::new(section(SEC_DECLS)?), hdr.verified_decl_len)?;
            (eh, eu, ds, None)
        }
        SNAPSHOT_FORMAT_VERSION_V2 => {
            let eh = decode_sec_exprs_v2(&mut Reader::new(section(SEC_EXPRS_V2)?))?;
            let ds = decode_sec_decls_v2(
                &mut Reader::new(section(SEC_DECLS_V2)?),
                hdr.verified_decl_len,
            )?;
            let lm = if (hdr.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
                Some(decode_sec_lazy_meta(
                    &mut Reader::new(section(SEC_LAZY_META)?),
                    hdr.verified_decl_len,
                )?)
            } else {
                None
            };
            (eh, Vec::new(), ds, lm)
        }
        _ => unreachable!(),
    };
    let inductive_blocks = decode_sec_ind_blocks(&mut Reader::new(section(SEC_IND_BLOCKS)?))?;
    let extra_theorems = decode_sec_extra_theorems(&mut Reader::new(section(SEC_EXTRA_THEOREMS)?))?;

    assemble_loaded_snapshot(
        &hdr,
        modules,
        provenance,
        names,
        levels,
        expr_hot,
        expr_uses,
        cold.binders,
        cold.levels,
        cold.bignats,
        cold.strings,
        decls,
        inductive_blocks,
        extra_theorems,
        lazy_meta,
    )
}

// =============================================================================
// Native Streaming File I/O & Input Provenance Verification
// =============================================================================

#[cfg(feature = "native-io")]
fn create_atomic_temp_file(path: &Path) -> Result<(PathBuf, File), KernelError> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        return Err(KernelError::new(
            "SNAPSHOT_IO",
            format!(
                "output parent directory does not exist: {}",
                parent.display()
            ),
        ));
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("invalid snapshot output path: {}", path.display()),
            )
        })?;
    loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => return Ok((tmp_path, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    format!(
                        "failed to create temporary snapshot {}: {e}",
                        tmp_path.display()
                    ),
                ));
            }
        }
    }
}

/// Atomically save a verified `GlobalArena` to a `FLKSNAP\x01` file on disk using bounded
/// streaming I/O and pipelined parallel SHA-256 hashing.
#[cfg(feature = "native-io")]
pub fn save_snapshot_file(
    path: &Path,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
) -> Result<SnapshotMeta, KernelError> {
    save_snapshot_file_with_stripe_size(path, arena, opts, SNAPSHOT_STRIPE_SIZE)
}

/// Atomically save a verified `GlobalArena` (and optional `--lazy-proofs` soundness metadata)
/// to a compact `FLKSNAP\x02` file on disk using bounded streaming I/O and pipelined parallel
/// SHA-256 hashing.
#[cfg(feature = "native-io")]
pub fn save_snapshot_v2_file(
    path: &Path,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<SnapshotMeta, KernelError> {
    save_snapshot_file_inner(
        path,
        arena,
        opts,
        SNAPSHOT_STRIPE_SIZE,
        SNAPSHOT_FORMAT_VERSION_V2,
        lazy_meta,
    )
}

#[cfg(feature = "native-io")]
fn save_snapshot_file_with_stripe_size(
    path: &Path,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
) -> Result<SnapshotMeta, KernelError> {
    save_snapshot_file_inner(
        path,
        arena,
        opts,
        stripe_size,
        SNAPSHOT_FORMAT_VERSION,
        None,
    )
}

#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
fn stream_write_payload_pipelined(
    file: &mut File,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    cached_bignats: &[Vec<u8>],
    version: u32,
    lazy_meta: Option<&SnapshotLazyMeta>,
    stripe_size: usize,
    expected_stripes: usize,
) -> Result<(TocList, u64, Vec<[u8; 32]>), KernelError> {
    let num_workers = opts.threads.clamp(1, 4).min(expected_stripes);
    let num_bufs = (num_workers + 1).min(expected_stripes).max(2);
    let (recycle_tx, recycle_rx) = mpsc::channel::<Vec<u8>>();
    let (raw_tx, raw_rx) = mpsc::channel::<(usize, Vec<u8>)>();
    let (hashed_tx, hashed_rx) = mpsc::channel::<(usize, Vec<u8>, [u8; 32])>();
    let raw_rx = Mutex::new(raw_rx);
    let abort = AtomicBool::new(false);

    let mut first_buf = Vec::new();
    first_buf
        .try_reserve_exact(stripe_size)
        .map_err(|_| corrupt("snapshot pipeline stripe buffer allocation failed"))?;
    for _ in 1..num_bufs {
        let mut buf = Vec::new();
        buf.try_reserve_exact(stripe_size)
            .map_err(|_| corrupt("snapshot pipeline stripe buffer allocation failed"))?;
        let _ = recycle_tx.send(buf);
    }

    let mut enc_res: Result<(TocList, u64), KernelError> =
        Err(corrupt("snapshot encoder did not run"));
    let mut writer_res: Result<Vec<[u8; 32]>, KernelError> =
        Err(corrupt("snapshot writer did not run"));

    std::thread::scope(|scope| {
        let raw_rx_ref = &raw_rx;
        let abort_ref = &abort;

        // Spawn parallel SHA-256 hash workers.
        let mut worker_joins = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let htx = hashed_tx.clone();
            worker_joins.push(scope.spawn(move || loop {
                let item = {
                    let guard = raw_rx_ref.lock().expect("snapshot hash queue lock");
                    guard.recv()
                };
                let Ok((idx, buf)) = item else {
                    break;
                };
                if abort_ref.load(Ordering::Acquire) {
                    continue;
                }
                let dig = sha256_bytes(&buf);
                if htx.send((idx, buf, dig)).is_err() {
                    break;
                }
            }));
        }
        drop(hashed_tx);

        // Spawn single sequential writer thread that orders stripes, writes to disk, and recycles buffers.
        let writer_handle = scope.spawn(move || -> Result<Vec<[u8; 32]>, KernelError> {
            let mut out = BufWriter::with_capacity(1024 * 1024, file);
            let mut stripes = Vec::new();
            stripes
                .try_reserve_exact(expected_stripes)
                .map_err(|_| corrupt("snapshot stripe digest table allocation failed"))?;
            let cap = num_bufs + 2;
            let mut pending: Vec<Option<(Vec<u8>, [u8; 32])>> = vec![None; cap];
            let mut next_idx = 0usize;
            while let Ok((idx, buf, dig)) = hashed_rx.recv() {
                if abort_ref.load(Ordering::Acquire) {
                    continue;
                }
                if idx == next_idx {
                    let write_one = |out: &mut BufWriter<&mut File>,
                                     stripes: &mut Vec<[u8; 32]>,
                                     mut b: Vec<u8>,
                                     d: [u8; 32]|
                     -> Result<(), KernelError> {
                        out.write_all(&b).map_err(|e| {
                            KernelError::new(
                                "SNAPSHOT_IO",
                                format!("failed to write snapshot payload: {e}"),
                            )
                        })?;
                        stripes.push(d);
                        b.clear();
                        let _ = recycle_tx.send(b);
                        Ok(())
                    };
                    if let Err(err) = write_one(&mut out, &mut stripes, buf, dig) {
                        abort_ref.store(true, Ordering::Release);
                        return Err(err);
                    }
                    next_idx += 1;
                    while let Some((pb, pd)) = pending[next_idx % cap].take() {
                        if let Err(err) = write_one(&mut out, &mut stripes, pb, pd) {
                            abort_ref.store(true, Ordering::Release);
                            return Err(err);
                        }
                        next_idx += 1;
                    }
                } else {
                    pending[idx % cap] = Some((buf, dig));
                }
            }
            if abort_ref.load(Ordering::Acquire) {
                return Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot background writer aborted",
                ));
            }
            if stripes.is_empty() {
                stripes.push(Sha256::new().finalize());
            }
            out.flush().map_err(|e| {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed to flush snapshot payload: {e}"),
                )
            })?;
            Ok(stripes)
        });

        // Encode payload on caller thread into bounded 16 MiB stripes.
        enc_res = (|| {
            let mut writer = Writer::new(PipelinedStripeSink::new(
                first_buf,
                stripe_size,
                raw_tx,
                recycle_rx,
                abort_ref,
            ));
            let toc_res = match version {
                SNAPSHOT_FORMAT_VERSION => {
                    write_snapshot_sections_v1(&mut writer, arena, opts, cached_bignats)
                }
                SNAPSHOT_FORMAT_VERSION_V2 => {
                    write_snapshot_sections_v2(&mut writer, arena, opts, cached_bignats, lazy_meta)
                }
                _ => unreachable!(),
            };
            let toc = match toc_res {
                Ok(t) => t,
                Err(err) => {
                    abort_ref.store(true, Ordering::Release);
                    return Err(err);
                }
            };
            let actual_payload_len = writer.pos();
            writer.sink.finish()?;
            Ok((toc, actual_payload_len))
        })();

        let mut panic_payload = None;
        for w in worker_joins {
            if let Err(p) = w.join() {
                if panic_payload.is_none() {
                    panic_payload = Some(p);
                }
            }
        }
        match writer_handle.join() {
            Ok(res) => writer_res = res,
            Err(p) => {
                if panic_payload.is_none() {
                    panic_payload = Some(p);
                }
            }
        }
        if let Some(p) = panic_payload {
            std::panic::resume_unwind(p);
        }
    });

    match (enc_res, writer_res) {
        (Ok((toc, len)), Ok(stripes)) => Ok((toc, len, stripes)),
        (_, Err(w_err)) if w_err.code == "SNAPSHOT_IO" && !w_err.detail.contains("aborted") => {
            Err(w_err)
        }
        (Err(e_err), _) => Err(e_err),
        (_, Err(w_err)) => Err(w_err),
    }
}

#[cfg(feature = "native-io")]
fn save_snapshot_file_inner(
    path: &Path,
    arena: &GlobalArena,
    opts: &SnapshotSaveOptions<'_>,
    stripe_size: usize,
    version: u32,
    lazy_meta: Option<&SnapshotLazyMeta>,
) -> Result<SnapshotMeta, KernelError> {
    let flags = validate_encode_inputs(arena, opts, stripe_size, version, lazy_meta)?;

    // Pass 1: Fast arithmetic section sizing & single BigUint byte conversion.
    let cached_bignats: Vec<Vec<u8>> = arena
        .cold_bignats
        .iter()
        .map(BigUint::to_bytes_be)
        .collect();
    let (expected_toc, payload_len) = match version {
        SNAPSHOT_FORMAT_VERSION => measure_snapshot_sections_v1(arena, opts, &cached_bignats)?,
        SNAPSHOT_FORMAT_VERSION_V2 => {
            measure_snapshot_sections_v2(arena, opts, &cached_bignats, lazy_meta)?
        }
        _ => unreachable!(),
    };
    let payload_len_usize =
        usize::try_from(payload_len).map_err(|_| corrupt("snapshot payload length overflow"))?;
    let expected_stripes = payload_len_usize.div_ceil(stripe_size).max(1);
    let toc_bytes_len = expected_toc.len() * TOC_ENTRY_LEN;
    let prefix_len = HEADER_LEN + toc_bytes_len + expected_stripes * 32;
    let total_size = (prefix_len as u64)
        .checked_add(payload_len)
        .ok_or_else(|| corrupt("snapshot total size overflow"))?;
    if total_size > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }

    let (tmp_path, mut file) = create_atomic_temp_file(path)?;
    let write_res: Result<SnapshotMeta, KernelError> = (|| {
        // Reserve header + TOC + stripe-digest prefix; stream payload directly starting at `prefix_len`.
        file.seek(SeekFrom::Start(prefix_len as u64)).map_err(|e| {
            KernelError::new("SNAPSHOT_IO", format!("failed to seek snapshot file: {e}"))
        })?;
        let (toc, actual_payload_len, stripes) = if opts.threads > 1 && expected_stripes > 1 {
            stream_write_payload_pipelined(
                &mut file,
                arena,
                opts,
                &cached_bignats,
                version,
                lazy_meta,
                stripe_size,
                expected_stripes,
            )?
        } else {
            let mut streaming = Writer::new(SerialStripeSink::new(
                &mut file,
                stripe_size,
                payload_len_usize,
            )?);
            let toc = match version {
                SNAPSHOT_FORMAT_VERSION => {
                    write_snapshot_sections_v1(&mut streaming, arena, opts, &cached_bignats)?
                }
                SNAPSHOT_FORMAT_VERSION_V2 => write_snapshot_sections_v2(
                    &mut streaming,
                    arena,
                    opts,
                    &cached_bignats,
                    lazy_meta,
                )?,
                _ => unreachable!(),
            };
            let actual_payload_len = streaming.pos();
            let stripes = streaming.sink.finish()?;
            (toc, actual_payload_len, stripes)
        };
        if actual_payload_len != payload_len
            || stripes.len() != expected_stripes
            || toc != expected_toc
        {
            return Err(corrupt("snapshot streaming length mismatch"));
        }

        let EncodedHeader {
            toc_bytes,
            header_prefix,
            merkle_root,
        } = build_toc_and_header(
            version,
            flags,
            opts.policy,
            stripe_size,
            arena.decls.len(),
            payload_len,
            &toc,
            &stripes,
        )?;
        file.seek(SeekFrom::Start(0)).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed to rewind snapshot header: {e}"),
            )
        })?;
        {
            let mut hdr_out = BufWriter::with_capacity(prefix_len.min(256 * 1024), &mut file);
            hdr_out.write_all(&header_prefix).map_err(|e| {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed to write snapshot header: {e}"),
                )
            })?;
            hdr_out.write_all(&merkle_root).map_err(|e| {
                KernelError::new("SNAPSHOT_IO", format!("failed to write snapshot root: {e}"))
            })?;
            hdr_out.write_all(&toc_bytes).map_err(|e| {
                KernelError::new("SNAPSHOT_IO", format!("failed to write snapshot TOC: {e}"))
            })?;
            for d in &stripes {
                hdr_out.write_all(d).map_err(|e| {
                    KernelError::new(
                        "SNAPSHOT_IO",
                        format!("failed to write snapshot stripes: {e}"),
                    )
                })?;
            }
            hdr_out.flush().map_err(|e| {
                KernelError::new(
                    "SNAPSHOT_IO",
                    format!("failed to flush snapshot header: {e}"),
                )
            })?;
        }
        file.sync_all().map_err(|e| {
            KernelError::new("SNAPSHOT_IO", format!("failed to sync snapshot file: {e}"))
        })?;

        Ok(SnapshotMeta {
            policy: opts.policy,
            flags,
            verified_decl_len: arena.decls.len(),
            modules: opts.modules.to_vec(),
            provenance: opts.provenance.to_vec(),
            merkle_root_hex: digest_to_hex(&merkle_root),
            stripe_count: stripes.len(),
            payload_bytes: payload_len,
        })
    })();
    drop(file);
    let meta = match write_res {
        Ok(m) => m,
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
    };
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(KernelError::new(
            "SNAPSHOT_IO",
            format!(
                "failed to rename temporary snapshot {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            ),
        ));
    }
    Ok(meta)
}

#[cfg(feature = "native-io")]
struct DecodedSnapshotSections {
    modules: Vec<String>,
    provenance: Vec<SnapshotInputProvenance>,
    names: Vec<NameNode>,
    levels: Vec<LevelNode>,
    expr_hot: Vec<ExprHot>,
    expr_uses: Vec<u16>,
    cold: DecodedColdTables,
    decls: Vec<Decl>,
    inductive_blocks: Vec<InductiveBlockSpan>,
    extra_theorems: Vec<Decl>,
    lazy_meta: Option<SnapshotLazyMeta>,
}

#[cfg(feature = "native-io")]
fn decode_sections_from_stream<P: StripePuller>(
    stream: &mut BufferedStripeStream<P>,
    ordered: &[(usize, usize, u32)],
    hdr: &ParsedHeader,
) -> Result<DecodedSnapshotSections, KernelError> {
    let mut modules_and_prov: Option<(Vec<String>, Vec<SnapshotInputProvenance>)> = None;
    let mut names: Option<Vec<NameNode>> = None;
    let mut levels: Option<Vec<LevelNode>> = None;
    let mut exprs_v1: Option<(Vec<ExprHot>, Vec<u16>)> = None;
    let mut exprs_v2: Option<Vec<ExprHot>> = None;
    let mut cold_opt: Option<DecodedColdTables> = None;
    let mut decls_v1: Option<Vec<Decl>> = None;
    let mut decls_v2: Option<Vec<Decl>> = None;
    let mut inductive_blocks: Option<Vec<InductiveBlockSpan>> = None;
    let mut extra_theorems: Option<Vec<Decl>> = None;
    let mut lazy_meta: Option<SnapshotLazyMeta> = None;

    for &(off, len, sec_id) in ordered {
        if off > stream.bytes_consumed {
            let gap = off - stream.bytes_consumed;
            stream.skip_and_verify(gap)?;
        }
        match sec_id {
            SEC_METADATA => {
                modules_and_prov = Some(decode_sec_metadata(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_NAMES => {
                names = Some(decode_sec_names(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_LEVELS => {
                levels = Some(decode_sec_levels(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_EXPRS => {
                exprs_v1 = Some(decode_sec_exprs(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_EXPRS_V2 => {
                exprs_v2 = Some(decode_sec_exprs_v2(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_COLD => {
                cold_opt = Some(decode_sec_cold(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_DECLS => {
                decls_v1 = Some(decode_sec_decls(
                    &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                    hdr.verified_decl_len,
                )?);
            }
            SEC_DECLS_V2 => {
                decls_v2 = Some(decode_sec_decls_v2(
                    &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                    hdr.verified_decl_len,
                )?);
            }
            SEC_IND_BLOCKS => {
                inductive_blocks = Some(decode_sec_ind_blocks(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_EXTRA_THEOREMS => {
                extra_theorems = Some(decode_sec_extra_theorems(&mut Reader::from_source(
                    BufferedSectionSource::new(stream, len),
                ))?);
            }
            SEC_LAZY_META => {
                lazy_meta = Some(decode_sec_lazy_meta(
                    &mut Reader::from_source(BufferedSectionSource::new(stream, len)),
                    hdr.verified_decl_len,
                )?);
            }
            _ => unreachable!("validated section id"),
        }
    }

    let (modules, provenance) = modules_and_prov.expect("SEC_METADATA decoded");
    let names = names.expect("SEC_NAMES decoded");
    let levels = levels.expect("SEC_LEVELS decoded");
    let cold = cold_opt.expect("SEC_COLD decoded");
    let (expr_hot, expr_uses, decls) = match hdr.version {
        SNAPSHOT_FORMAT_VERSION => {
            let (eh, eu) = exprs_v1.expect("SEC_EXPRS decoded");
            let ds = decls_v1.expect("SEC_DECLS decoded");
            (eh, eu, ds)
        }
        SNAPSHOT_FORMAT_VERSION_V2 => {
            let eh = exprs_v2.expect("SEC_EXPRS_V2 decoded");
            let ds = decls_v2.expect("SEC_DECLS_V2 decoded");
            (eh, Vec::new(), ds)
        }
        _ => unreachable!(),
    };
    let inductive_blocks = inductive_blocks.expect("SEC_IND_BLOCKS decoded");
    let extra_theorems = extra_theorems.expect("SEC_EXTRA_THEOREMS decoded");

    Ok(DecodedSnapshotSections {
        modules,
        provenance,
        names,
        levels,
        expr_hot,
        expr_uses,
        cold,
        decls,
        inductive_blocks,
        extra_theorems,
        lazy_meta,
    })
}

/// Safely open and single-pass stream-verify/reconstruct a `FLKSNAP\x01` or `FLKSNAP\x02`
/// snapshot file on disk.
///
/// Every payload byte is read once in a single forward pass (zero seeks, zero TOCTOU), verifying
/// per-stripe SHA-256 digests in parallel across up to `threads` workers before decoding bounded
/// 16 MiB stripes directly from memory slices.
#[cfg(feature = "native-io")]
pub fn load_snapshot_file(path: &Path, threads: usize) -> Result<LoadedSnapshot, KernelError> {
    let (loaded, _bytes, _sha) = load_snapshot_file_inner(path, threads, false)?;
    Ok(loaded)
}

/// Like [`load_snapshot_file`], additionally returning the exact `(file_bytes, file_sha256_hex)`
/// computed over the exact bytes streamed in the same single pass (zero second read / zero TOCTOU).
#[cfg(feature = "native-io")]
pub fn load_snapshot_file_with_digest(
    path: &Path,
    threads: usize,
) -> Result<(LoadedSnapshot, u64, String), KernelError> {
    let (loaded, bytes, sha_opt) = load_snapshot_file_inner(path, threads, true)?;
    let sha = sha_opt.expect("full digest requested");
    Ok((loaded, bytes, sha))
}

#[cfg(feature = "native-io")]
fn load_snapshot_file_inner(
    path: &Path,
    threads: usize,
    compute_full_digest: bool,
) -> Result<(LoadedSnapshot, u64, Option<String>), KernelError> {
    let (mut file, file_meta) = open_regular_file_nofollow(path, "SNAPSHOT_IO")?;
    let total_len = file_meta.len();
    if total_len > MAX_SNAPSHOT_BYTES {
        return Err(corrupt("snapshot exceeds maximum allowed byte size"));
    }
    if total_len < HEADER_LEN as u64 {
        return Err(corrupt("snapshot truncated before header"));
    }
    let mut hdr_bytes = [0u8; HEADER_LEN];
    file.read_exact(&mut hdr_bytes).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            corrupt("snapshot truncated before header")
        } else {
            KernelError::new(
                "SNAPSHOT_IO",
                format!("failed reading snapshot header: {e}"),
            )
        }
    })?;
    let hdr = parse_snapshot_header(&hdr_bytes, total_len)?;

    let prefix_meta_len = hdr.payload_start - HEADER_LEN;
    let mut prefix_meta = Vec::new();
    prefix_meta
        .try_reserve_exact(prefix_meta_len)
        .map_err(|_| corrupt("snapshot TOC/stripe allocation failed"))?;
    prefix_meta.resize(prefix_meta_len, 0);
    file.read_exact(&mut prefix_meta).map_err(|e| {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            corrupt("snapshot truncated before TOC/stripes")
        } else {
            KernelError::new("SNAPSHOT_IO", format!("failed reading snapshot TOC: {e}"))
        }
    })?;
    let toc_len = hdr.stripes_start - hdr.toc_start;
    let toc_slice = &prefix_meta[..toc_len];
    let stripes_slice = &prefix_meta[toc_len..];
    let mut recorded_stripes = Vec::new();
    recorded_stripes
        .try_reserve_exact(hdr.stripe_count)
        .map_err(|_| corrupt("snapshot stripe table allocation failed"))?;
    for &d in stripes_slice.as_chunks::<32>().0 {
        recorded_stripes.push(d);
    }

    // 1. Verify header + TOC + stripe digest table against unkeyed integrity root FIRST.
    let actual_root = compute_integrity_root(
        hdr.version,
        &hdr.header_prefix,
        toc_slice,
        &recorded_stripes,
    );
    if actual_root != hdr.recorded_root {
        return Err(corrupt(
            "snapshot integrity root verification failed (corrupted or modified header/TOC/stripes)",
        ));
    }

    // 2. Parse TOC spans and enforce non-overlapping ascending order so every payload byte can be
    //    decoded and stripe-hashed in a single forward pass with zero seeks and zero TOCTOU.
    let sec_spans = parse_toc_spans(toc_slice, &hdr)?;
    let req_ids = required_sections_for_header(&hdr);
    let mut ordered: Vec<(usize, usize, u32)> = Vec::with_capacity(req_ids.len());
    for id in req_ids {
        let (off, len) = sec_spans[id as usize]
            .ok_or_else(|| corrupt(format!("missing required snapshot section {id}")))?;
        ordered.push((off, len, id));
    }
    ordered.sort_by_key(|&(off, _, id)| (off, id));
    let mut prev_end = 0usize;
    for &(off, len, id) in &ordered {
        if off < prev_end {
            return Err(corrupt(format!(
                "overlapping snapshot TOC span for section {id}"
            )));
        }
        prev_end = off + len;
    }

    let full_hasher = compute_full_digest.then(|| {
        let mut h = Sha256::new();
        h.update(&hdr_bytes);
        h.update(&prefix_meta);
        h
    });

    // 3. Single-pass streaming decode + stripe SHA-256 verification (serial or parallel pipeline).
    let eff = threads.clamp(1, 4);
    let (decoded, full_dig) = if eff <= 1 || hdr.stripe_count <= 1 || hdr.payload_len == 0 {
        let puller = SerialStripePuller::new(
            file,
            recorded_stripes,
            hdr.stripe_size,
            hdr.payload_len,
            full_hasher,
        );
        let mut stream = BufferedStripeStream::new(puller, hdr.payload_len);
        let decoded = decode_sections_from_stream(&mut stream, &ordered, &hdr)?;
        let puller = stream.drain_remaining()?;
        let dig = puller.finish()?;
        (decoded, dig)
    } else {
        let num_workers = eff.min(hdr.stripe_count);
        let num_bufs = (num_workers + 1).min(hdr.stripe_count).max(2);
        let (recycle_tx, recycle_rx) = mpsc::channel::<Vec<u8>>();
        let (raw_tx, raw_rx) = mpsc::channel::<(usize, Vec<u8>)>();
        let (verified_tx, verified_rx) = mpsc::channel::<Result<(usize, Vec<u8>), KernelError>>();
        let raw_rx = Mutex::new(raw_rx);
        let abort = AtomicBool::new(false);
        for _ in 0..num_bufs {
            let mut b = Vec::new();
            b.try_reserve_exact(hdr.stripe_size)
                .map_err(|_| corrupt("snapshot stripe buffer allocation failed"))?;
            let _ = recycle_tx.send(b);
        }

        let mut decode_res: Result<DecodedSnapshotSections, KernelError> =
            Err(corrupt("snapshot decoder did not run"));
        let mut reader_res: Result<Option<[u8; 32]>, KernelError> = Ok(None);

        std::thread::scope(|scope| {
            let raw_rx_ref = &raw_rx;
            let abort_ref = &abort;
            let stripes_ref = &recorded_stripes;
            let payload_len = hdr.payload_len;
            let stripe_size = hdr.stripe_size;
            let stripe_count = hdr.stripe_count;

            // Single sequential reader thread (zero seeks, zero TOCTOU, trailing-byte EOF check).
            let reader_err_tx = verified_tx.clone();
            let reader_handle = scope.spawn(move || -> Result<Option<[u8; 32]>, KernelError> {
                let mut file = file;
                let mut full_hasher = full_hasher;
                let mut bytes_read = 0usize;
                for stripe_idx in 0..stripe_count {
                    if abort_ref.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let Ok(mut buf) = recycle_rx.recv() else {
                        return Ok(None);
                    };
                    if abort_ref.load(Ordering::Acquire) {
                        return Ok(None);
                    }
                    let take = stripe_size.min(payload_len - bytes_read);
                    buf.resize(take, 0);
                    if let Err(e) = file.read_exact(&mut buf) {
                        let err = if e.kind() == io::ErrorKind::UnexpectedEof {
                            corrupt("snapshot truncated during streaming verification")
                        } else {
                            KernelError::new(
                                "SNAPSHOT_IO",
                                format!("failed reading snapshot section: {e}"),
                            )
                        };
                        abort_ref.store(true, Ordering::Release);
                        let _ = reader_err_tx.send(Err(err.clone()));
                        return Err(err);
                    }
                    if let Some(fh) = &mut full_hasher {
                        fh.update(&buf);
                    }
                    bytes_read += take;
                    if raw_tx.send((stripe_idx, buf)).is_err() {
                        return Ok(None);
                    }
                }
                drop(raw_tx);
                if abort_ref.load(Ordering::Acquire) {
                    return Ok(None);
                }
                verify_no_trailing_bytes(&mut file)?;
                Ok(full_hasher.map(|h| h.finalize()))
            });

            // Parallel SHA-256 verification workers.
            let mut worker_joins = Vec::with_capacity(num_workers);
            for _ in 0..num_workers {
                let vtx = verified_tx.clone();
                worker_joins.push(scope.spawn(move || loop {
                    let item = {
                        let guard = raw_rx_ref.lock().expect("snapshot verify queue lock");
                        guard.recv()
                    };
                    let Ok((idx, buf)) = item else {
                        break;
                    };
                    if abort_ref.load(Ordering::Acquire) {
                        continue;
                    }
                    let actual = sha256_bytes(&buf);
                    if actual != stripes_ref[idx] {
                        abort_ref.store(true, Ordering::Release);
                        let _ = vtx.send(Err(corrupt(
                            "snapshot payload stripe SHA-256 verification failed (corrupted or tampered payload)",
                        )));
                        continue;
                    }
                    if vtx.send(Ok((idx, buf))).is_err() {
                        break;
                    }
                }));
            }
            drop(verified_tx);

            // Caller thread decodes ordered verified stripes via slice-backed bulk loops.
            let puller = ParallelStripePuller::new(
                verified_rx,
                recycle_tx,
                abort_ref,
                stripe_count,
                num_bufs,
            );
            let mut stream = BufferedStripeStream::new(puller, payload_len);
            decode_res = match decode_sections_from_stream(&mut stream, &ordered, &hdr) {
                Ok(dec) => match stream.drain_remaining().and_then(|p| p.finish()) {
                    Ok(()) => Ok(dec),
                    Err(err) => Err(err),
                },
                Err(err) => {
                    stream.abort();
                    Err(err)
                }
            };

            let mut panic_payload = None;
            for w in worker_joins {
                if let Err(p) = w.join() {
                    if panic_payload.is_none() {
                        panic_payload = Some(p);
                    }
                }
            }
            match reader_handle.join() {
                Ok(res) => reader_res = res,
                Err(p) => {
                    if panic_payload.is_none() {
                        panic_payload = Some(p);
                    }
                }
            }
            if let Some(p) = panic_payload {
                std::panic::resume_unwind(p);
            }
        });

        let decoded = decode_res?;
        let dig = reader_res?;
        (decoded, dig)
    };

    let full_sha = full_dig.map(|dig| digest_to_hex(&dig));
    let loaded = assemble_loaded_snapshot(
        &hdr,
        decoded.modules,
        decoded.provenance,
        decoded.names,
        decoded.levels,
        decoded.expr_hot,
        decoded.expr_uses,
        decoded.cold.binders,
        decoded.cold.levels,
        decoded.cold.bignats,
        decoded.cold.strings,
        decoded.decls,
        decoded.inductive_blocks,
        decoded.extra_theorems,
        decoded.lazy_meta,
    )?;
    Ok((loaded, total_len, full_sha))
}

#[cfg(feature = "native-io")]
fn stream_verify_file_hash(
    mut file: File,
    expected_bytes: u64,
    expected_sha256: &str,
    module: &str,
    ext: &str,
    max_file_bytes: u64,
    buf: &mut [u8],
) -> Result<(), KernelError> {
    let meta = file.metadata().map_err(|e| {
        KernelError::new(
            "SNAPSHOT_INPUT_MISSING",
            format!("failed stat on {module}.{ext}: {e}"),
        )
    })?;
    if !meta.is_file() {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_MISSING",
            format!("snapshot input {module} ({ext}) is not a regular file"),
        ));
    }
    let file_len = meta.len();
    if file_len > max_file_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!("snapshot input {module} ({ext}) exceeds size limit"),
        ));
    }
    if file_len != expected_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!(
                "snapshot input {module} ({ext}) size mismatch (expected {expected_bytes} bytes)"
            ),
        ));
    }
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    loop {
        match file.read(buf) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n as u64);
                if total > expected_bytes {
                    return Err(KernelError::new(
                        "SNAPSHOT_INPUT_DRIFT",
                        format!(
                            "snapshot input {module} ({ext}) grew during verification (> {expected_bytes} bytes)"
                        ),
                    ));
                }
                hasher.update(&buf[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(KernelError::new(
                    "SNAPSHOT_INPUT_MISSING",
                    format!("failed reading snapshot input {module} ({ext}): {e}"),
                ));
            }
        }
    }
    if total != expected_bytes {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!(
                "snapshot input {module} ({ext}) size mismatch (expected {expected_bytes} bytes)"
            ),
        ));
    }
    let actual_sha = digest_to_hex(&hasher.finalize());
    if actual_sha != expected_sha256 {
        return Err(KernelError::new(
            "SNAPSHOT_INPUT_DRIFT",
            format!("snapshot input {module} ({ext}) SHA-256 digest mismatch"),
        ));
    }
    Ok(())
}

#[cfg(all(feature = "native-io", windows))]
fn windows_prefixes_equal(a: std::path::Prefix<'_>, b: std::path::Prefix<'_>) -> bool {
    use std::path::Prefix;
    match (a, b) {
        (
            Prefix::Disk(d1) | Prefix::VerbatimDisk(d1),
            Prefix::Disk(d2) | Prefix::VerbatimDisk(d2),
        ) => d1.eq_ignore_ascii_case(&d2),
        (
            Prefix::UNC(s1, sh1) | Prefix::VerbatimUNC(s1, sh1),
            Prefix::UNC(s2, sh2) | Prefix::VerbatimUNC(s2, sh2),
        ) => {
            s1.to_string_lossy()
                .eq_ignore_ascii_case(&s2.to_string_lossy())
                && sh1
                    .to_string_lossy()
                    .eq_ignore_ascii_case(&sh2.to_string_lossy())
        }
        _ => a == b,
    }
}

#[cfg(feature = "native-io")]
fn canonical_path_within_root(canon_path: &Path, canon_root: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut p_it = canon_path.components();
        let mut r_it = canon_root.components();
        for r_comp in r_it.by_ref() {
            let Some(p_comp) = p_it.next() else {
                return false;
            };
            let matched = match (p_comp, r_comp) {
                (Component::Prefix(p1), Component::Prefix(p2)) => {
                    windows_prefixes_equal(p1.kind(), p2.kind())
                }
                _ => p_comp == r_comp,
            };
            if !matched {
                return false;
            }
        }
        p_it.next().is_some()
    }
    #[cfg(not(windows))]
    {
        canon_path.starts_with(canon_root) && canon_path != canon_root
    }
}

#[cfg(feature = "native-io")]
fn open_confined_kproof_provenance(
    raw: &str,
    canonical_roots: &[PathBuf],
) -> Result<File, KernelError> {
    let unconfined = || {
        KernelError::new(
            "SNAPSHOT_INPUT_UNCONFINED",
            "snapshot .kproof provenance input is missing or outside allowed --kproof-root",
        )
    };
    if canonical_roots.is_empty() || raw.is_empty() || raw.as_bytes().contains(&0) {
        return Err(unconfined());
    }
    let req_path = Path::new(raw);
    let mut has_prefix_or_root = false;
    for comp in req_path.components() {
        match comp {
            Component::ParentDir => return Err(unconfined()),
            Component::Prefix(_) | Component::RootDir => has_prefix_or_root = true,
            Component::CurDir | Component::Normal(_) => {}
        }
    }
    let in_any_root = |resolved: &Path| {
        canonical_roots
            .iter()
            .any(|root| canonical_path_within_root(resolved, root))
    };
    if req_path.is_absolute() {
        let (_resolved, file, _meta) =
            open_regular_file_within_roots(req_path, in_any_root, "SNAPSHOT_INPUT_UNCONFINED")
                .map_err(|_| unconfined())?;
        return Ok(file);
    }
    if has_prefix_or_root {
        return Err(unconfined());
    }
    for root in canonical_roots {
        let candidate = root.join(req_path);
        if let Ok((_resolved, file, _meta)) = open_regular_file_within_roots(
            &candidate,
            |resolved| canonical_path_within_root(resolved, root),
            "SNAPSHOT_INPUT_UNCONFINED",
        ) {
            return Ok(file);
        }
    }
    Err(unconfined())
}

/// Re-hash every `.olean` / `.olean.private` / `.olean.server` file recorded in snapshot
/// provenance against the active `OleanSearchPath`. Any `.kproof` provenance record fails
/// closed because no trusted `--kproof-root` confinement directory was supplied (use
/// `verify_snapshot_inputs_with_roots` to verify snapshots containing `.kproof` provenance).
#[cfg(feature = "native-io")]
pub fn verify_snapshot_inputs(
    provenance: &[SnapshotInputProvenance],
    search: &OleanSearchPath,
    threads: usize,
) -> Result<usize, KernelError> {
    verify_snapshot_inputs_with_roots(provenance, search, &[], threads)
}

/// Re-hash every `.olean` / `.olean.private` / `.olean.server` / `.kproof` file recorded in
/// snapshot provenance against the active `OleanSearchPath` and explicit trusted `kproof_roots`
/// using a shared `ResolveCache` and bounded 64 KiB streaming SHA-256 buffers, failing closed on
/// empty provenance, unconfined `.kproof` paths, mismatched `(kind, ext)` tags, missing files,
/// or digest/size drift.
#[cfg(feature = "native-io")]
pub fn verify_snapshot_inputs_with_roots(
    provenance: &[SnapshotInputProvenance],
    search: &OleanSearchPath,
    kproof_roots: &[PathBuf],
    threads: usize,
) -> Result<usize, KernelError> {
    if provenance.is_empty() {
        return Err(KernelError::new(
            "SNAPSHOT_PROVENANCE_EMPTY",
            "snapshot contains no input provenance records to verify",
        ));
    }

    let mut canonical_kproof_roots = Vec::with_capacity(kproof_roots.len());
    for root in kproof_roots {
        let canon = fs::canonicalize(root).map_err(|e| {
            KernelError::new(
                "SNAPSHOT_INPUT_UNCONFINED",
                format!("invalid --kproof-root {}: {e}", root.display()),
            )
        })?;
        if !canon.is_dir() {
            return Err(KernelError::new(
                "SNAPSHOT_INPUT_UNCONFINED",
                format!("--kproof-root is not a directory: {}", root.display()),
            ));
        }
        canonical_kproof_roots.push(canon);
    }

    let resolve_cache = ResolveCache::new(search);
    let check_one = |p: &SnapshotInputProvenance, buf: &mut [u8]| -> Result<(), KernelError> {
        match (p.kind.as_str(), p.ext.as_str()) {
            ("kproof", "kproof") => {
                let file = open_confined_kproof_provenance(&p.module, &canonical_kproof_roots)?;
                stream_verify_file_hash(
                    file,
                    p.bytes,
                    &p.sha256,
                    "<kproof>",
                    "kproof",
                    DEFAULT_MAX_KPROOF_FILE_BYTES,
                    buf,
                )
            }
            ("olean", "olean") => {
                let (_root, _public_path, pub_file, _pub_len) =
                    resolve_cache.resolve_and_open(&p.module).map_err(|e| {
                        KernelError::new(
                            "SNAPSHOT_INPUT_MISSING",
                            format!(
                                "snapshot input module {} ({}) not found on search path: {e}",
                                p.module, p.ext
                            ),
                        )
                    })?;
                stream_verify_file_hash(
                    pub_file,
                    p.bytes,
                    &p.sha256,
                    &p.module,
                    &p.ext,
                    DEFAULT_MAX_OLEAN_FILE_BYTES,
                    buf,
                )
            }
            ("olean_private", "olean.private") | ("olean_server", "olean.server") => {
                let (_root, public_path, pub_file, _pub_len) =
                    resolve_cache.resolve_and_open(&p.module).map_err(|e| {
                        KernelError::new(
                            "SNAPSHOT_INPUT_MISSING",
                            format!(
                                "snapshot input module {} ({}) not found on search path: {e}",
                                p.module, p.ext
                            ),
                        )
                    })?;
                drop(pub_file);
                let Some((file, _)) = open_sibling(&public_path, &p.ext).map_err(|e| {
                    KernelError::new(
                        "SNAPSHOT_INPUT_MISSING",
                        format!("failed opening {} for {}: {e}", p.ext, p.module),
                    )
                })?
                else {
                    return Err(KernelError::new(
                        "SNAPSHOT_INPUT_MISSING",
                        format!(
                            "snapshot input sidecar {}.{} missing on disk",
                            p.module, p.ext
                        ),
                    ));
                };
                stream_verify_file_hash(
                    file,
                    p.bytes,
                    &p.sha256,
                    &p.module,
                    &p.ext,
                    DEFAULT_MAX_OLEAN_FILE_BYTES,
                    buf,
                )
            }
            (kind, ext) => Err(KernelError::new(
                "SNAPSHOT_INPUT_DRIFT",
                format!("unsupported snapshot provenance ({kind:?}, {ext:?})"),
            )),
        }
    };

    let eff = threads.clamp(1, 64).min(provenance.len());
    if eff <= 1 {
        let mut buf = vec![0u8; 64 * 1024];
        for p in provenance {
            check_one(p, &mut buf)?;
        }
        return Ok(provenance.len());
    }

    let next = AtomicUsize::new(0);
    let first_err: Mutex<Option<(usize, KernelError)>> = Mutex::new(None);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(eff);
        for _ in 0..eff {
            let next = &next;
            let first_err = &first_err;
            let check_one = &check_one;
            joins.push(scope.spawn(move || {
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= provenance.len() {
                        break;
                    }
                    if first_err.lock().expect("err lock").is_some() {
                        break;
                    }
                    if let Err(err) = check_one(&provenance[idx], &mut buf) {
                        let mut guard = first_err.lock().expect("err lock");
                        if guard.as_ref().is_none_or(|(prev, _)| idx < *prev) {
                            *guard = Some((idx, err));
                        }
                        break;
                    }
                }
            }));
        }
        let mut panic_payload = None;
        for j in joins {
            if let Err(payload) = j.join() {
                if panic_payload.is_none() {
                    panic_payload = Some(payload);
                }
            }
        }
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
    });
    if let Some((_, err)) = first_err.into_inner().expect("err lock") {
        return Err(err);
    }
    Ok(provenance.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::decl::CheckConfig;
    use crate::kernel::{check_arena_v2, V2Session};
    #[cfg(feature = "native-io")]
    use crate::receipt::sha256_hex;
    use crate::types::{FVarId, KernelOutcome};

    fn sample_rich_arena(uninterned: bool) -> GlobalArena {
        let mut a = if uninterned {
            GlobalArena::new_uninterned()
        } else {
            GlobalArena::new()
        };
        let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
        let n_num = a.intern_name_num(u_name, 7);
        let u_lv = a.intern_level(LevelNode::Param(u_name));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let max_lv = a.intern_level(LevelNode::Max(u_lv, l1));
        let _imax_lv = a.intern_level(LevelNode::IMax(l1, u_lv));

        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let type0 = a.push_uninterned_sort(l1);
        let sort_max = a.push_uninterned_sort(max_lv);
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        let b0 = a.push_uninterned_bvar(0);
        let lam_id = a.push_uninterned_lam(u_name, p_const, b0, BinderInfo::Implicit);
        let pi_id = a.push_uninterned_forall(n_num, p_const, p_const, BinderInfo::InstImplicit);
        let _let_e = a.push_uninterned_let(NameId::ANONYMOUS, type0, prop, b0, true);
        let _nat_small = a.push_uninterned_nat_u64(123_456_789);
        let _nat_big = a.push_uninterned_nat_big(&BigUint::from(1u128 << 100));
        let _str_lit = a.push_uninterned_str("hello-flksnap");
        let _mdata = a.push_uninterned_mdata(p_const);
        let _proj = a.push_uninterned_proj(p_name, 0, p_const);
        let _fvar = a.push_uninterned_fvar(FVarId(3));

        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let def_name = a.intern_name_str(NameId::ANONYMOUS, "my_id");
        a.push_decl(Decl::Definition {
            name: def_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([def_name]),
        });
        let thm_name = a.intern_name_str(NameId::ANONYMOUS, "my_thm");
        a.push_decl(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            all: Box::new([thm_name]),
        });
        let opq_name = a.intern_name_str(NameId::ANONYMOUS, "my_opq");
        a.push_decl(Decl::Opaque {
            name: opq_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            is_unsafe: false,
            all: Box::new([opq_name]),
        });
        let poly_name = a.intern_name_str(NameId::ANONYMOUS, "poly_ax");
        a.push_decl(Decl::Axiom {
            name: poly_name,
            level_params: Box::new([u_name]),
            ty: sort_max,
            is_unsafe: false,
        });
        a.extra_theorems.push(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            all: Box::new([thm_name]),
        });
        a
    }

    #[test]
    fn snapshot_roundtrip_all_tables_and_v2_session_restore() {
        for uninterned in [false, true] {
            let arena = sample_rich_arena(uninterned);
            let modules = vec!["Test.Base".to_string()];
            let provenance = vec![SnapshotInputProvenance {
                module: "Test.Base".to_string(),
                kind: "olean".to_string(),
                ext: "olean".to_string(),
                bytes: 1234,
                sha256: "a".repeat(64),
            }];
            let opts = SnapshotSaveOptions {
                policy: CheckPolicy::OleanLibrary,
                flags: SNAPSHOT_FLAG_PUBLIC_ONLY,
                modules: &modules,
                provenance: &provenance,
                threads: 2,
            };
            let (bytes, save_meta) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let loaded = decode_snapshot_bytes(&bytes, 2).unwrap();

            assert_eq!(loaded.meta, save_meta);
            assert_eq!(loaded.arena.names, arena.names);
            assert_eq!(loaded.arena.levels, arena.levels);
            assert_eq!(loaded.arena.expr_hot, arena.expr_hot);
            assert_eq!(loaded.arena.expr_uses, arena.expr_uses);
            assert_eq!(loaded.arena.cold_binders, arena.cold_binders);
            assert_eq!(loaded.arena.cold_levels, arena.cold_levels);
            assert_eq!(loaded.arena.cold_bignats, arena.cold_bignats);
            assert_eq!(loaded.arena.cold_strings, arena.cold_strings);
            assert_eq!(loaded.arena.decl_by_name, arena.decl_by_name);
            assert_eq!(loaded.arena.inductive_blocks, arena.inductive_blocks);
            assert_eq!(
                loaded.arena.extra_theorems.len(),
                arena.extra_theorems.len()
            );
            assert_eq!(loaded.arena.is_uninterned_exprs(), uninterned);

            // Re-verifying the restored arena and restoring a V2Session both succeed!
            let (out, _) = check_arena_v2(
                &loaded.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");

            let (session_res, _) = V2Session::from_verified_snapshot(
                &loaded.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            let session = session_res.expect("verified snapshot session restores cleanly");
            assert_eq!(session.verified_decl_len(), loaded.arena.decls.len());
        }
    }

    #[test]
    fn snapshot_rejects_single_bit_tamper_truncation_and_bad_version() {
        let arena = sample_rich_arena(true);
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &[],
            provenance: &[],
            threads: 1,
        };
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();

        // 1. Flip 1 bit in magic/header/TOC/stripe table/payload -> EVERY one rejected!
        let probe_positions = [
            0,                                             // magic
            16,                                            // policy in header
            50,                                            // merkle root
            HEADER_LEN + 2,                                // TOC
            HEADER_LEN + NUM_SECTIONS * TOC_ENTRY_LEN + 5, // stripe table
            bytes.len() - 1,                               // last byte of payload
            bytes.len() / 2,                               // middle of payload
        ];
        for pos in probe_positions {
            let mut tampered = bytes.clone();
            tampered[pos] ^= 0x01;
            let err = decode_snapshot_bytes(&tampered, 2).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT", "pos={pos}: {err}");
        }

        // 2. Truncation and trailing bytes rejected.
        let err_trunc = decode_snapshot_bytes(&bytes[..bytes.len() - 1], 1).unwrap_err();
        assert_eq!(err_trunc.code, "SNAPSHOT_CORRUPT");
        let mut extended = bytes.clone();
        extended.push(0);
        let err_ext = decode_snapshot_bytes(&extended, 1).unwrap_err();
        assert_eq!(err_ext.code, "SNAPSHOT_CORRUPT");

        // 3. Version mismatch rejected.
        let mut bad_ver = bytes;
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        let err_ver = decode_snapshot_bytes(&bad_ver, 1).unwrap_err();
        assert_eq!(err_ver.code, "SNAPSHOT_CORRUPT");
    }

    fn sample_multi_stripe_arena() -> GlobalArena {
        let mut arena = sample_rich_arena(true);
        // Add ~256 KiB of string literals so `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB) spans >= 4 stripes.
        let pad = "a".repeat(4096);
        for i in 0..64 {
            arena.intern_str(&format!("{i:04}-{pad}"));
        }
        arena
    }

    #[test]
    fn snapshot_multi_stripe_parallel_sha256_matches_single_thread() {
        let arena = sample_multi_stripe_arena();
        let opts_1t = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: 0,
            modules: &["Multi.Stripe".to_string()],
            provenance: &[],
            threads: 1,
        };
        let opts_4t = SnapshotSaveOptions {
            threads: 4,
            ..opts_1t.clone()
        };
        // Exercise multiple stripes at `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB).
        let (b1, m1) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts_1t, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        let (b4, m4) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts_4t, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        assert!(
            m1.stripe_count >= 4,
            "expected multiple stripes, got {}",
            m1.stripe_count
        );
        assert_eq!(b1, b4);
        assert_eq!(m1, m4);

        let loaded = decode_snapshot_bytes(&b4, 4).unwrap();
        assert_eq!(loaded.meta.merkle_root_hex, m1.merkle_root_hex);
        assert_eq!(loaded.arena.decls.len(), arena.decls.len());
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn snapshot_file_save_load_and_verify_inputs_detects_drift() {
        let tmp = std::env::temp_dir().join(format!(
            "flk_snap_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let olean_path = tmp.join("SnapMod.olean");
        let priv_path = tmp.join("SnapMod.olean.private");
        let snap_path = tmp.join("base.flksnap");

        let pub_bytes = b"dummy-olean-public-content";
        let priv_bytes = b"dummy-olean-private-content";
        std::fs::write(&olean_path, pub_bytes).unwrap();
        std::fs::write(&priv_path, priv_bytes).unwrap();

        let provenance = vec![
            SnapshotInputProvenance {
                module: "SnapMod".to_string(),
                kind: "olean".to_string(),
                ext: "olean".to_string(),
                bytes: pub_bytes.len() as u64,
                sha256: sha256_hex(pub_bytes),
            },
            SnapshotInputProvenance {
                module: "SnapMod".to_string(),
                kind: "olean_private".to_string(),
                ext: "olean.private".to_string(),
                bytes: priv_bytes.len() as u64,
                sha256: sha256_hex(priv_bytes),
            },
        ];
        let arena = sample_rich_arena(true);
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: 0,
            modules: &["SnapMod".to_string()],
            provenance: &provenance,
            threads: 2,
        };
        let saved = save_snapshot_file(&snap_path, &arena, &opts).unwrap();
        let loaded = load_snapshot_file(&snap_path, 2).unwrap();
        assert_eq!(loaded.meta, saved);

        let search = OleanSearchPath::new([&tmp]);
        assert_eq!(
            verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap(),
            2
        );

        // Mutate 1 byte in `.olean.private` -> MUST reject with SNAPSHOT_INPUT_DRIFT!
        let mut drifted = priv_bytes.to_vec();
        drifted[0] ^= 0xFF;
        std::fs::write(&priv_path, &drifted).unwrap();
        let err_drift = verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap_err();
        assert_eq!(err_drift.code, "SNAPSHOT_INPUT_DRIFT", "{err_drift}");

        // Delete `.olean.private` -> MUST reject with SNAPSHOT_INPUT_MISSING!
        std::fs::remove_file(&priv_path).unwrap();
        let err_missing = verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap_err();
        assert_eq!(err_missing.code, "SNAPSHOT_INPUT_MISSING", "{err_missing}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue320_snapshot_rejects_resigned_semantic_cache_forgeries_duplicate_decls_and_bad_ind_blocks(
    ) {
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &["RedTeam.Snap".to_string()],
            provenance: &[],
            threads: 1,
        };

        // 1. Tampered `expr_uses` (clear free-bvar bit on BVar(0)) re-hashed with valid integrity root.
        {
            let mut arena = sample_rich_arena(true);
            let b0_idx = arena
                .expr_hot
                .iter()
                .position(|e| e.tag == ExprTag::BVar)
                .unwrap();
            arena.expr_uses[b0_idx] = 0;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("expr_uses"), "{err}");
        }

        // 2. Tampered `loose_bvar_range` (forge open term as closed) re-hashed with valid integrity root.
        {
            let mut arena = sample_rich_arena(true);
            let b0_idx = arena
                .expr_hot
                .iter()
                .position(|e| e.tag == ExprTag::BVar)
                .unwrap();
            arena.expr_hot[b0_idx].loose_bvar_range = 0;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("loose_bvar_range"), "{err}");
        }

        // 3. Tampered `ExprHot::flags` (strip HAS_LEVEL_PARAM or HAS_FVAR) re-hashed with valid integrity root.
        {
            let mut arena = sample_rich_arena(true);
            let sort_param_idx = arena
                .expr_hot
                .iter()
                .position(|e| e.tag == ExprTag::Sort && e.flags != 0)
                .unwrap();
            arena.expr_hot[sort_param_idx].flags = 0;
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("flags"), "{err}");
        }

        // 4. Tampered v1 `decl_meta` wire bytes (forge nonzero byte in legacy 14B tail of `SEC_DECLS`),
        //    re-signed with valid stripe digest + integrity root.
        {
            let arena = sample_rich_arena(true);
            let (mut bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let mut hdr_bytes = [0u8; HEADER_LEN];
            hdr_bytes.copy_from_slice(&bytes[..HEADER_LEN]);
            let hdr = parse_snapshot_header(&hdr_bytes, bytes.len() as u64).unwrap();
            let toc_slice = &bytes[hdr.toc_start..hdr.stripes_start];
            let sec_spans = parse_toc_spans(toc_slice, &hdr).unwrap();
            let (sec_off, sec_len) = sec_spans[SEC_DECLS as usize].unwrap();
            // Last 14 bytes of SEC_DECLS are the legacy DeclMeta tail of the last declaration.
            let target_pos = hdr.payload_start + sec_off + sec_len - 12;
            bytes[target_pos] = 1;
            let new_stripes = compute_stripe_digests(
                &bytes[hdr.payload_start..hdr.expected_total as usize],
                hdr.stripe_size,
                1,
            );
            for (i, dig) in new_stripes.iter().enumerate() {
                let off = hdr.stripes_start + i * 32;
                bytes[off..off + 32].copy_from_slice(dig);
            }
            let new_root = compute_integrity_root(
                hdr.version,
                &hdr.header_prefix,
                &bytes[hdr.toc_start..hdr.stripes_start],
                &new_stripes,
            );
            bytes[48..80].copy_from_slice(&new_root);
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("decl_meta"), "{err}");
        }

        // 5. Duplicate declaration name inside `decls`.
        {
            let mut arena = sample_rich_arena(true);
            let dup = arena.decls[0].clone();
            arena.push_decl(dup);
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("duplicate declaration name"), "{err}");
        }

        // 6. Malformed `inductive_blocks` span covering an Axiom instead of Decl::Inductive.
        {
            let mut arena = sample_rich_arena(true);
            arena.inductive_blocks.push(InductiveBlockSpan {
                types_start: 0,
                types_end: 1,
                ctors_start: 1,
                ctors_end: 1,
                recs_start: 1,
                recs_end: 1,
            });
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("non-Inductive"), "{err}");
        }

        // 7. Non-theorem entry smuggled into `extra_theorems`.
        {
            let mut arena = sample_rich_arena(true);
            let ax = arena.decls[0].clone();
            arena.extra_theorems.push(ax);
            let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
            let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("non-theorem"), "{err}");
        }
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn streaming_save_load_bit_for_bit_parity_and_tamper_rejection() {
        let arena = sample_multi_stripe_arena();
        let mods = vec!["Streaming.Test".to_string()];
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS,
            modules: &mods,
            provenance: &[],
            threads: 4,
        };
        // Use `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB) to exercise multi-stripe streaming & verification.
        let (expected_bytes, expected_meta) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        assert!(expected_meta.stripe_count >= 4);

        let dir = std::env::temp_dir().join(format!("flk_snap_stream_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("parity.flksnap");
        let saved_meta =
            save_snapshot_file_with_stripe_size(&path, &arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        assert_eq!(saved_meta, expected_meta);

        let disk_bytes = fs::read(&path).unwrap();
        assert_eq!(
            disk_bytes, expected_bytes,
            "streaming save_snapshot_file must match encode_snapshot_bytes bit-for-bit"
        );

        for threads in [1usize, 4] {
            let (loaded, file_bytes, file_sha) =
                load_snapshot_file_with_digest(&path, threads).unwrap();
            assert_eq!(loaded.meta, expected_meta);
            assert_eq!(file_bytes, disk_bytes.len() as u64);
            assert_eq!(file_sha, sha256_hex(&disk_bytes));
            assert_eq!(loaded.arena.decls.len(), arena.decls.len());
            assert_eq!(loaded.arena.expr_hot.len(), arena.expr_hot.len());
            assert_eq!(loaded.arena.expr_uses, arena.expr_uses);
        }

        // Flip 1 bit in the payload and ensure single-pass streaming load rejects with SHA-256 error.
        let mut tampered = disk_bytes;
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        let bad_path = dir.join("tampered.flksnap");
        fs::write(&bad_path, &tampered).unwrap();
        for threads in [1usize, 4] {
            let err = load_snapshot_file(&bad_path, threads).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
            assert!(err.detail.contains("SHA-256"), "{err}");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ind201_tiny_stripe_size_one_rejected_before_stripe_table_allocation() {
        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(SNAPSHOT_MAGIC);
        hdr[8..12].copy_from_slice(&SNAPSHOT_FORMAT_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
        hdr[16..20].copy_from_slice(&0u32.to_le_bytes());
        // Crafted `stripe_size = 1` over a 100 MiB payload would demand 3.2 GiB stripe table!
        hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
        hdr[24..32].copy_from_slice(&0u64.to_le_bytes());
        let payload_len = 100u64 * 1024 * 1024;
        hdr[32..40].copy_from_slice(&payload_len.to_le_bytes());
        hdr[40..44].copy_from_slice(&(NUM_SECTIONS as u32).to_le_bytes());
        hdr[44..48].copy_from_slice(&(payload_len as u32).to_le_bytes());
        let total = (HEADER_LEN as u64)
            + (NUM_SECTIONS as u64) * (TOC_ENTRY_LEN as u64)
            + payload_len * 32
            + payload_len;
        let err = parse_snapshot_header(&hdr, total)
            .err()
            .expect("stripe_size=1 must fail");
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("stripe size"), "{err}");
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn ind201_verify_snapshot_inputs_rejects_empty_provenance_and_verifies_kproof() {
        assert_eq!(MAX_SNAPSHOT_STRIPES, 131_072);
        let tmp = std::env::temp_dir().join(format!(
            "flk_ind201_prov_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let trusted_root = tmp.join("trusted_kp");
        let outside_dir = tmp.join("outside_secret");
        fs::create_dir_all(&trusted_root).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        let search = OleanSearchPath::new([&tmp]);

        // 1. Empty provenance MUST fail closed instead of returning Ok(0).
        let empty_err = verify_snapshot_inputs(&[], &search, 2).unwrap_err();
        assert_eq!(empty_err.code, "SNAPSHOT_PROVENANCE_EMPTY");

        // 2. `.kproof` provenance fails closed without explicit trusted roots.
        let kp_path = trusted_root.join("delta.kproof");
        let kp_bytes = b"KPRF\x01dummy-kproof-payload";
        fs::write(&kp_path, kp_bytes).unwrap();
        let prov = vec![SnapshotInputProvenance {
            module: kp_path.to_string_lossy().into_owned(),
            kind: "kproof".to_string(),
            ext: "kproof".to_string(),
            bytes: kp_bytes.len() as u64,
            sha256: sha256_hex(kp_bytes),
        }];
        let unconfined_err = verify_snapshot_inputs(&prov, &search, 2).unwrap_err();
        assert_eq!(unconfined_err.code, "SNAPSHOT_INPUT_UNCONFINED");

        // 3. Untrusted / escaping `.kproof` paths & `..` & mismatched `kind` fail closed without oracle leak.
        let secret_path = outside_dir.join("host_secret.txt");
        let secret_bytes = b"top-secret-host-bytes-12345";
        fs::write(&secret_path, secret_bytes).unwrap();
        let secret_sha = sha256_hex(secret_bytes);
        let outside_prov = vec![SnapshotInputProvenance {
            module: secret_path.to_string_lossy().into_owned(),
            kind: "kproof".to_string(),
            ext: "kproof".to_string(),
            bytes: 1,
            sha256: "0".repeat(64),
        }];
        let outside_err = verify_snapshot_inputs_with_roots(
            &outside_prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(outside_err.code, "SNAPSHOT_INPUT_UNCONFINED");
        assert!(!outside_err.detail.contains(&secret_sha));
        assert!(!outside_err.detail.contains(&secret_bytes.len().to_string()));

        let dotdot_prov = vec![SnapshotInputProvenance {
            module: "../outside_secret/host_secret.txt".to_string(),
            kind: "kproof".to_string(),
            ext: "kproof".to_string(),
            bytes: secret_bytes.len() as u64,
            sha256: secret_sha.clone(),
        }];
        let dotdot_err = verify_snapshot_inputs_with_roots(
            &dotdot_prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(dotdot_err.code, "SNAPSHOT_INPUT_UNCONFINED");

        let bad_kind_prov = vec![SnapshotInputProvenance {
            module: kp_path.to_string_lossy().into_owned(),
            kind: "olean".to_string(),
            ext: "kproof".to_string(),
            bytes: kp_bytes.len() as u64,
            sha256: sha256_hex(kp_bytes),
        }];
        let bad_kind_err = verify_snapshot_inputs_with_roots(
            &bad_kind_prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(bad_kind_err.code, "SNAPSHOT_INPUT_DRIFT");

        // 4. Confined `.kproof` provenance verifies cleanly and catches drift without echoing actual SHA-256.
        assert_eq!(
            verify_snapshot_inputs_with_roots(
                &prov,
                &search,
                std::slice::from_ref(&trusted_root),
                2
            )
            .unwrap(),
            1
        );

        let mut drifted = kp_bytes.to_vec();
        drifted[0] ^= 0xFF;
        let drifted_sha = sha256_hex(&drifted);
        fs::write(&kp_path, &drifted).unwrap();
        let drift_err = verify_snapshot_inputs_with_roots(
            &prov,
            &search,
            std::slice::from_ref(&trusted_root),
            2,
        )
        .unwrap_err();
        assert_eq!(drift_err.code, "SNAPSHOT_INPUT_DRIFT");
        assert!(
            !drift_err.detail.contains(&drifted_sha),
            "drift error must not act as a SHA-256 oracle: {drift_err}"
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn issue388_flksnap_v2_roundtrip_compact_size_and_lazy_meta_parity() {
        let arena = sample_multi_stripe_arena();
        let mods = vec!["V2.Test".to_string()];
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS,
            modules: &mods,
            provenance: &[],
            threads: 4,
        };

        // 1. Eager v2 bytes roundtrip & verify compact encoding vs v1.
        let (v1_bytes, _) =
            encode_snapshot_bytes_with_stripe_size(&arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE)
                .unwrap();
        let (v2_bytes, v2_meta) = encode_snapshot_v2_bytes_with_stripe_size(
            &arena,
            &opts,
            None,
            MIN_SNAPSHOT_STRIPE_SIZE,
        )
        .unwrap();
        assert_eq!(&v2_bytes[0..8], SNAPSHOT_MAGIC_V2);
        assert!(
            v2_bytes.len() < v1_bytes.len(),
            "v2 ({}) should be smaller than v1 ({})",
            v2_bytes.len(),
            v1_bytes.len()
        );
        let decoded_v2 = decode_snapshot_bytes(&v2_bytes, 4).unwrap();
        assert_eq!(decoded_v2.meta, v2_meta);
        assert!(decoded_v2.lazy_meta.is_none());
        assert_eq!(decoded_v2.arena.names, arena.names);
        assert_eq!(decoded_v2.arena.levels, arena.levels);
        assert_eq!(decoded_v2.arena.expr_hot, arena.expr_hot);
        assert_eq!(decoded_v2.arena.expr_uses, arena.expr_uses);
        assert_eq!(decoded_v2.arena.cold_binders, arena.cold_binders);
        assert_eq!(decoded_v2.arena.cold_levels, arena.cold_levels);
        assert_eq!(decoded_v2.arena.cold_bignats, arena.cold_bignats);
        assert_eq!(decoded_v2.arena.cold_strings, arena.cold_strings);
        assert_eq!(decoded_v2.arena.decl_by_name, arena.decl_by_name);

        // 2. Lazy v2 roundtrip with `SnapshotLazyMeta` (elided_proof_deps + demoted_theorem_slots + stripped_val_deps).
        //    Add a safe `Decl::Axiom` stub representing a demoted theorem plus an `unsafe axiom`
        //    so we can verify both valid roundtrip and strict structural rejection of forged slots.
        let mut lazy_arena = sample_multi_stripe_arena();
        let prop = lazy_arena.intern_sort(LevelId::ZERO);
        let n_demoted = lazy_arena.intern_name_str(NameId::ANONYMOUS, "DemotedThmStub");
        let demoted_slot = lazy_arena.decls.len() as u32;
        lazy_arena.push_decl(Decl::Axiom {
            name: n_demoted,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let n_unsafe_ax = lazy_arena.intern_name_str(NameId::ANONYMOUS, "UnsafeAx");
        let unsafe_slot = lazy_arena.decls.len() as u32;
        lazy_arena.push_decl(Decl::Axiom {
            name: n_unsafe_ax,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: true,
        });
        let lazy_meta = SnapshotLazyMeta {
            demoted_theorem_slots: vec![demoted_slot],
            elided_proof_deps: vec![(demoted_slot, vec![0, 1])],
            stripped_val_deps: vec![(demoted_slot, vec![0, 1])],
        };
        let lazy_opts = SnapshotSaveOptions {
            flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS | SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            ..opts.clone()
        };
        let (lazy_bytes, lazy_save_meta) = encode_snapshot_v2_bytes_with_stripe_size(
            &lazy_arena,
            &lazy_opts,
            Some(&lazy_meta),
            MIN_SNAPSHOT_STRIPE_SIZE,
        )
        .unwrap();
        assert!(lazy_save_meta.stripe_count >= 4);
        let lazy_decoded = decode_snapshot_bytes(&lazy_bytes, 4).unwrap();
        assert_eq!(lazy_decoded.meta, lazy_save_meta);
        assert_eq!(lazy_decoded.lazy_meta.as_ref(), Some(&lazy_meta));

        // 2b. Forged `SEC_LAZY_META` invariants must fail closed:
        //   - `Decl::Theorem` (slot 2) or `unsafe axiom` (`unsafe_slot`) in `demoted_theorem_slots`
        //   - non-demoted key in `stripped_val_deps`
        //   - self-loop `(demoted_slot, [demoted_slot])` in `elided_proof_deps`
        //   - non-canonical inductive-member dep in `elided_proof_deps`
        let bad_metas = [
            SnapshotLazyMeta {
                demoted_theorem_slots: vec![2], // Decl::Theorem, not safe Axiom stub
                elided_proof_deps: vec![],
                stripped_val_deps: vec![],
            },
            SnapshotLazyMeta {
                demoted_theorem_slots: vec![unsafe_slot], // unsafe axiom forbidden
                elided_proof_deps: vec![],
                stripped_val_deps: vec![],
            },
            SnapshotLazyMeta {
                demoted_theorem_slots: vec![demoted_slot],
                elided_proof_deps: vec![],
                stripped_val_deps: vec![(0, vec![1])], // key 0 not in demoted_theorem_slots
            },
            SnapshotLazyMeta {
                demoted_theorem_slots: vec![demoted_slot],
                elided_proof_deps: vec![(demoted_slot, vec![demoted_slot])], // self-loop
                stripped_val_deps: vec![],
            },
        ];
        for bad in &bad_metas {
            let err = encode_snapshot_v2_bytes_with_stripe_size(
                &lazy_arena,
                &lazy_opts,
                Some(bad),
                MIN_SNAPSHOT_STRIPE_SIZE,
            )
            .expect_err("forged SEC_LAZY_META must be rejected");
            assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        }
        // Also verify direct `V2Session::from_verified_snapshot_with_elided_deps` rejects self-loops
        // and inductive-block slots/non-canonical inductive member deps!
        let (self_loop_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
            &lazy_decoded.arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
            &[(demoted_slot, vec![demoted_slot])],
        );
        assert!(
            matches!(self_loop_res, Err(KernelOutcome::Rejected(ref e)) if e.code == "SNAPSHOT_CORRUPT"),
            "self-loop elided dep must be rejected"
        );
        if let Some(span) = lazy_decoded.arena.inductive_blocks.first() {
            let ind_start = span.types_start;
            let (ind_key_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
                &lazy_decoded.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
                &[(ind_start, vec![0])],
            );
            assert!(
                matches!(ind_key_res, Err(KernelOutcome::Rejected(ref e)) if e.code == "SNAPSHOT_CORRUPT"),
                "inductive block slot key must be rejected"
            );
            if span.ctors_start < span.ctors_end {
                let ctor_slot = span.ctors_start;
                let (non_canon_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
                    &lazy_decoded.arena,
                    CheckConfig {
                        num_threads: 1,
                        policy: CheckPolicy::OleanLibrary,
                        ..CheckConfig::default()
                    },
                    &[(demoted_slot, vec![ctor_slot])],
                );
                assert!(
                    matches!(non_canon_res, Err(KernelOutcome::Rejected(ref e)) if e.code == "SNAPSHOT_CORRUPT"),
                    "non-canonical inductive member dep must be rejected"
                );
            }
        }

        // 3. Restoring a V2Session with persisted elided proof deps succeeds cleanly.
        let (sess_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
            &lazy_decoded.arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
            &lazy_decoded.lazy_meta.as_ref().unwrap().elided_proof_deps,
        );
        let sess = sess_res.expect("v2 lazy session restores cleanly");
        assert_eq!(sess.export_elided_proof_deps(), lazy_meta.elided_proof_deps);

        // 4. Native file bit-for-bit parity + multi-thread parallel stripe load + tamper + trailing byte rejection.
        #[cfg(feature = "native-io")]
        {
            let dir = std::env::temp_dir().join(format!(
                "flk_snap_v2_test_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&dir).unwrap();
            let path = dir.join("lazy_v2.flksnap");
            let file_meta = save_snapshot_file_inner(
                &path,
                &lazy_arena,
                &lazy_opts,
                MIN_SNAPSHOT_STRIPE_SIZE,
                SNAPSHOT_FORMAT_VERSION_V2,
                Some(&lazy_meta),
            )
            .unwrap();
            assert_eq!(file_meta, lazy_save_meta);
            let disk = fs::read(&path).unwrap();
            assert_eq!(
                disk, lazy_bytes,
                "pipelined v2 file save must match encode_snapshot_v2_bytes bit-for-bit"
            );

            for threads in [1usize, 4] {
                let (loaded, fbytes, fsha) =
                    load_snapshot_file_with_digest(&path, threads).unwrap();
                assert_eq!(loaded.meta, lazy_save_meta);
                assert_eq!(loaded.lazy_meta.as_ref(), Some(&lazy_meta));
                assert_eq!(fbytes, disk.len() as u64);
                assert_eq!(fsha, sha256_hex(&disk));
                assert_eq!(loaded.arena.expr_hot, arena.expr_hot);
                assert_eq!(loaded.arena.expr_uses, arena.expr_uses);
            }

            // Flip 1 bit in middle stripe & last stripe -> MUST reject with SHA-256 error on both 1t and 4t.
            for flip_pos in [disk.len() / 2, disk.len() - 1] {
                let mut tampered = disk.clone();
                tampered[flip_pos] ^= 0x01;
                let bad_path = dir.join(format!("tampered_{flip_pos}.flksnap"));
                fs::write(&bad_path, &tampered).unwrap();
                for threads in [1usize, 4] {
                    let err = load_snapshot_file(&bad_path, threads).unwrap_err();
                    assert_eq!(err.code, "SNAPSHOT_CORRUPT");
                    assert!(err.detail.contains("SHA-256"), "{err}");
                }
            }

            // Trailing byte rejected.
            let mut extended = disk;
            extended.push(0xAA);
            let ext_path = dir.join("extended.flksnap");
            fs::write(&ext_path, &extended).unwrap();
            for threads in [1usize, 4] {
                let err = load_snapshot_file(&ext_path, threads).unwrap_err();
                assert_eq!(err.code, "SNAPSHOT_CORRUPT", "{err}");
            }

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn issue388_flksnap_v2_rejects_bad_version_missing_lazy_meta_and_oob_lazy_indices() {
        let arena = sample_rich_arena(true);
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &[],
            provenance: &[],
            threads: 1,
        };

        // 1. Lazy flag in v2 without SnapshotLazyMeta rejected at encode time.
        let lazy_opts = SnapshotSaveOptions {
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            ..opts.clone()
        };
        let err_missing = encode_snapshot_v2_bytes(&arena, &lazy_opts, None).unwrap_err();
        assert_eq!(err_missing.code, "SNAPSHOT_CORRUPT");

        // 2. Out-of-bounds & unsorted demoted_theorem_slots / dep tables rejected.
        let oob_lazy = SnapshotLazyMeta {
            demoted_theorem_slots: vec![arena.decls.len() as u32],
            ..SnapshotLazyMeta::default()
        };
        assert_eq!(
            encode_snapshot_v2_bytes(&arena, &lazy_opts, Some(&oob_lazy))
                .unwrap_err()
                .code,
            "SNAPSHOT_CORRUPT"
        );
        let dup_lazy = SnapshotLazyMeta {
            demoted_theorem_slots: vec![1, 1],
            ..SnapshotLazyMeta::default()
        };
        assert_eq!(
            encode_snapshot_v2_bytes(&arena, &lazy_opts, Some(&dup_lazy))
                .unwrap_err()
                .code,
            "SNAPSHOT_CORRUPT"
        );
        let oob_dep = SnapshotLazyMeta {
            demoted_theorem_slots: vec![2],
            elided_proof_deps: vec![(2, vec![9999])],
            stripped_val_deps: vec![],
        };
        assert_eq!(
            encode_snapshot_v2_bytes(&arena, &lazy_opts, Some(&oob_dep))
                .unwrap_err()
                .code,
            "SNAPSHOT_CORRUPT"
        );

        // 3. Version mismatch with FLKSNAP\x02 magic rejected.
        let (mut v2_bytes, _) = encode_snapshot_v2_bytes(&arena, &opts, None).unwrap();
        v2_bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            decode_snapshot_bytes(&v2_bytes, 1).unwrap_err().code,
            "SNAPSHOT_CORRUPT"
        );
        v2_bytes[8..12].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            decode_snapshot_bytes(&v2_bytes, 1).unwrap_err().code,
            "SNAPSHOT_CORRUPT"
        );
    }
}
