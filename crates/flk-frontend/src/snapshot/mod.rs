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

use crate::arena::intern::{
    GlobalArena, InductiveBlockSpan, SnapshotArenaParts, SnapshotExprStoreBuilder,
    SnapshotStreamedPrefix,
};
use crate::arena::names::{CompactNames, NameRef};
use crate::kernel::CheckPolicy;
use crate::sha256::Sha256;
use crate::types::{
    expr_flags, BinderInfo, ColdBinder, ConstructorInfo, Decl, DefinitionSafety, ExprHot, ExprId,
    ExprTag, InductiveInfo, KernelError, LevelId, LevelNode, NameId, QuotKind, RecursorInfo,
    RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;
use std::fmt::Write as _;

#[cfg(feature = "native-io")]
use crate::fs_safe::{open_regular_file_nofollow, open_regular_file_within_roots};
#[cfg(feature = "native-io")]
use crate::parse::kproof::DEFAULT_MAX_KPROOF_FILE_BYTES;
#[cfg(feature = "native-io")]
use crate::parse::olean_loader::{
    LoadedInputDigest, OleanSearchPath, ResolveCache, DEFAULT_MAX_OLEAN_FILE_BYTES,
};
#[cfg(feature = "native-io")]
use crate::parse::olean_private::open_sibling;
#[cfg(feature = "native-io")]
use crate::sha256::sha256_bytes;
#[cfg(feature = "native-io")]
use std::fs::{self, File};
#[cfg(feature = "native-io")]
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(feature = "native-io")]
use std::path::{Component, Path, PathBuf};
#[cfg(feature = "native-io")]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

mod codec;
mod integrity;
#[cfg(feature = "native-io")]
mod provenance;
mod stream;
#[cfg(test)]
mod tests;

use codec::*;
use integrity::*;
#[cfg(feature = "native-io")]
pub use provenance::{verify_snapshot_inputs, verify_snapshot_inputs_with_roots};
#[cfg(feature = "native-io")]
use stream::*;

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

fn assemble_loaded_snapshot_from_arena(
    hdr: &ParsedHeader,
    modules: Vec<String>,
    provenance: Vec<SnapshotInputProvenance>,
    arena: GlobalArena,
    lazy_meta: Option<SnapshotLazyMeta>,
) -> Result<LoadedSnapshot, KernelError> {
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

#[allow(clippy::too_many_arguments)]
fn assemble_loaded_snapshot(
    hdr: &ParsedHeader,
    modules: Vec<String>,
    provenance: Vec<SnapshotInputProvenance>,
    names: CompactNames,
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
    assemble_loaded_snapshot_from_arena(hdr, modules, provenance, arena, lazy_meta)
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
    let inductive_blocks = decode_sec_ind_blocks(&mut Reader::new(section(SEC_IND_BLOCKS)?))?;
    let extra_theorems = decode_sec_extra_theorems(&mut Reader::new(section(SEC_EXTRA_THEOREMS)?))?;
    match hdr.version {
        SNAPSHOT_FORMAT_VERSION => {
            let (expr_hot, expr_uses) = decode_sec_exprs(&mut Reader::new(section(SEC_EXPRS)?))?;
            let decls =
                decode_sec_decls(&mut Reader::new(section(SEC_DECLS)?), hdr.verified_decl_len)?;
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
                None,
            )
        }
        SNAPSHOT_FORMAT_VERSION_V2 => {
            let prefix = SnapshotStreamedPrefix::new(
                names,
                levels,
                cold.binders,
                cold.levels,
                cold.bignats,
                cold.strings,
            )?;
            let builder =
                decode_sec_exprs_v2_streamed(&mut Reader::new(section(SEC_EXPRS_V2)?), prefix)?;
            let decls = decode_sec_decls_v2(
                &mut Reader::new(section(SEC_DECLS_V2)?),
                hdr.verified_decl_len,
            )?;
            let lazy_meta = if (hdr.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
                Some(decode_sec_lazy_meta(
                    &mut Reader::new(section(SEC_LAZY_META)?),
                    hdr.verified_decl_len,
                )?)
            } else {
                None
            };
            let arena = builder.finish_arena(
                decls,
                inductive_blocks,
                extra_theorems,
                (hdr.flags & SNAPSHOT_FLAG_UNINTERNED_EXPRS) != 0,
            )?;
            assemble_loaded_snapshot_from_arena(&hdr, modules, provenance, arena, lazy_meta)
        }
        _ => unreachable!(),
    }
}

// =============================================================================
// Native Streaming File I/O & Input Provenance Verification
// =============================================================================

#[cfg(feature = "native-io")]
fn create_atomic_temp_file(path: &Path) -> Result<(PathBuf, File), KernelError> {
    crate::fs_safe::create_atomic_temp_file(path, "SNAPSHOT_IO", "snapshot")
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
    let sha = sha_opt.ok_or_else(|| {
        KernelError::new(
            "SNAPSHOT_IO",
            "missing full SHA-256 digest after streaming snapshot read",
        )
    })?;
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
                        let Ok(guard) = raw_rx_ref.lock() else {
                            abort_ref.store(true, Ordering::Release);
                            let _ = vtx.send(Err(KernelError::new(
                                "SNAPSHOT_IO",
                                "snapshot verify queue lock poisoned",
                            )));
                            break;
                        };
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

            let mut worker_panicked = false;
            for w in worker_joins {
                if w.join().is_err() {
                    worker_panicked = true;
                }
            }
            match reader_handle.join() {
                Ok(res) => reader_res = res,
                Err(_) => {
                    worker_panicked = true;
                }
            }
            if worker_panicked && decode_res.is_ok() {
                decode_res = Err(KernelError::new(
                    "SNAPSHOT_IO",
                    "snapshot streaming verification worker panicked",
                ));
            }
        });

        let decoded = decode_res?;
        let dig = reader_res?;
        (decoded, dig)
    };

    let full_sha = full_dig.map(|dig| digest_to_hex(&dig));
    let loaded = match decoded.core {
        DecodedSnapshotCore::StreamedV2(builder) => {
            let arena = builder.finish_arena(
                decoded.decls,
                decoded.inductive_blocks,
                decoded.extra_theorems,
                (hdr.flags & SNAPSHOT_FLAG_UNINTERNED_EXPRS) != 0,
            )?;
            assemble_loaded_snapshot_from_arena(
                &hdr,
                decoded.modules,
                decoded.provenance,
                arena,
                decoded.lazy_meta,
            )?
        }
        DecodedSnapshotCore::Parts(parts) => {
            let DecodedSnapshotParts {
                names,
                levels,
                expr_hot,
                expr_uses,
                cold,
            } = *parts;
            assemble_loaded_snapshot(
                &hdr,
                decoded.modules,
                decoded.provenance,
                names,
                levels,
                expr_hot,
                expr_uses,
                cold.binders,
                cold.levels,
                cold.bignats,
                cold.strings,
                decoded.decls,
                decoded.inductive_blocks,
                decoded.extra_theorems,
                decoded.lazy_meta,
            )?
        }
    };
    Ok((loaded, total_len, full_sha))
}
