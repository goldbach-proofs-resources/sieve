#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

//! Cryptographically sound, content-addressed incremental `.olean` verification cache
//! (`--olean-cache <DIR>`).
//!
//! Trust & soundness invariants:
//! - **Zero mtime / path trust**: every module `M` is addressed by a canonical Merkle BLAKE3
//!   digest over `sieve`'s schema/version/policy/flags, `M`'s name, the exact byte digests of
//!   EVERY loaded `.olean*` part (`M.olean`, plus `M.olean.server` and `M.olean.private` unless
//!   `--public-only`), and the sorted `(imp_name, merkle(imp))` pairs of all direct imports.
//! - **Fail-closed certificates (`SIEVE_OCERT_V2`)**: stored atomically at
//!   `<cache_dir>/v2/<hex[0..2]>/<merkle_hex>.cert` with an internal BLAKE3 integrity checksum
//!   and explicit self-verification of `merkle_digest`, `module_name`, and policy/mode flags.
//!   Any missing, truncated, corrupt, or mismatched cert is silently treated as a cache MISS.
//! - **Never caches failures**: certificates are written strictly AFTER a run finishes `ACCEPTED`.
//! - **Downward-closed cached prefix**: a module is treated as cached only if its own cert AND
//!   every direct import's cert are valid; editing or deleting any upstream module/cert
//!   automatically invalidates all transitive dependents.
//! - **Multi-root soundness**: multi-root closures (`--olean A --olean B` / `sieve lake`) require
//!   a combined multi-root closure cert (`.ccert`) before taking the zero-decode fast path,
//!   preventing cross-root duplicate-constant conflicts from bypassing merge reconciliation.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashSet, VecDeque};
use std::fs;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use rustc_hash::{FxHashMap, FxHashSet};

use super::discover::{
    clamp_loader_threads, metadata, metadata_with_private, metadata_with_private_reader,
    open_regular_contained_file, read_exact_file, LoadOptions, LoadedInputDigest, Metadata,
    ModuleClosureSummary, OleanSearchPath, ResolveCache, DEFAULT_MAX_OLEAN_FILE_BYTES,
};
use super::fast::{
    discover_generic, load_and_merge_ranges_with_dirty, postorder_generic, DecodedShard,
};
use super::private::{
    available_prealloc_budget, estimate_closure_capacities_split,
    inspect_module_metadata_with_sidecars, open_sibling, read_sibling_bytes_matching_identity,
    FileIdentity, SidecarExpectation,
};
use super::{load_olean_into_arena_with_options, lower_private_parts_with_options};
use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::axiom_audit::{
    collect_sorry_declarations_with_lazy_and_seeds,
    collect_sorry_declarations_with_lazy_and_seeds_opt_extras, drain_expr_stack, ImplicitDepFlags,
    LazyAxiomTracker,
};
use crate::blake3::{blake3_bytes, blake3_reader_with_buf, Blake3};
use crate::fs_safe::{
    create_atomic_temp_file, open_regular_file_follow_symlinks, open_regular_file_nofollow,
    read_open_regular_file_bounded,
};
use crate::kernel::CheckPolicy;
use crate::parse::reexport::{ExtraTheoremOrigin, ModuleAncestors};
use crate::receipt::is_compiler_trust_axiom;
use crate::sha256::{bytes_to_hex, sha256_hex};
use crate::types::{Decl, DefinitionSafety, ExprId, KernelError, NameId};

type Result<T> = std::result::Result<T, KernelError>;

pub const OLEAN_CACHE_SCHEMA_VERSION: u32 = 2;
const CACHE_SUBDIR: &str = "v2";
const CERT_MAGIC_MODULE: &[u8; 16] = b"SIEVE_OCERT_V2\0\0";
const CERT_MAGIC_CLOSURE: &[u8; 16] = b"SIEVE_OCCRT_V2\0\0";
const MERKLE_DOMAIN_MODULE_V2: &[u8] = b"sieve-olean-cache-blake3-v2\0";
const MERKLE_DOMAIN_CLOSURE_V2: &[u8] = b"sieve-olean-closure-blake3-v2\0";
const CERT_CHECKSUM_DOMAIN_V2: &[u8] = b"sieve-ocert-checksum-blake3-v2\0";
const MAX_CERT_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CERT_LIST_ITEMS: usize = 262_144;
const MAX_CERT_STRING_BYTES: usize = 65_536;
const CERT_FIXED_HEADER_LEN: usize = 154;
const CERT_TRAILER_LEN: usize = 32;
const STREAM_HASH_BUF_BYTES: usize = 64 * 1024;
const MAX_SELF_EXE_HASH_BYTES: u64 = 512 * 1024 * 1024;

const FLAG_PUBLIC_ONLY: u8 = 1 << 0;
const FLAG_VERIFY_BUILTINS: u8 = 1 << 1;
const FLAG_STRICT_TOOLCHAIN: u8 = 1 << 2;

fn io_error(e: io::Error) -> KernelError {
    KernelError::new("olean_io", e.to_string())
}

fn format_error(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}

fn cache_build_fingerprint() -> (&'static str, &'static str) {
    let version = env!("CARGO_PKG_VERSION");
    let git_rev = option_env!("FLK_GIT_REV")
        .or(option_env!("GIT_REV"))
        .unwrap_or("unknown");
    (version, git_rev)
}

fn hash_exe_path(path: &Path) -> Option<[u8; 32]> {
    let (file, meta) = open_regular_file_follow_symlinks(path, "cache_io").ok()?;
    if meta.len() == 0 || meta.len() > MAX_SELF_EXE_HASH_BYTES {
        return None;
    }
    let mut buf = vec![0u8; STREAM_HASH_BUF_BYTES];
    let (total, digest) =
        blake3_reader_with_buf(file.take(MAX_SELF_EXE_HASH_BYTES + 1), &mut buf).ok()?;
    (total > 0 && total <= MAX_SELF_EXE_HASH_BYTES).then_some(digest)
}

fn compute_binary_build_fingerprint() -> (bool, [u8; 32]) {
    // On Linux, prefer opening `/proc/self/exe` directly so the kernel binds to the running
    // binary's actual inode even if the executable path was replaced or unlinked after launch.
    #[cfg(target_os = "linux")]
    if let Some(digest) = hash_exe_path(Path::new("/proc/self/exe")) {
        return (true, digest);
    }
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(digest) = hash_exe_path(&exe_path) {
            return (true, digest);
        }
    }
    // Fail-closed ephemeral nonce if the running binary cannot be read/hashed: prevents
    // trusting stale certs across unknown binary versions and skips persisting un-reusable certs.
    let mut h = Blake3::new();
    h.update(b"sieve-ephemeral-exe-fallback-v2\0");
    h.update(&std::process::id().to_le_bytes());
    if let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        h.update(&dur.as_nanos().to_le_bytes());
    }
    (false, h.finalize())
}

fn binary_build_fingerprint() -> (bool, [u8; 32]) {
    static FINGERPRINT: OnceLock<(bool, [u8; 32])> = OnceLock::new();
    *FINGERPRINT.get_or_init(compute_binary_build_fingerprint)
}

/// Cryptographic BLAKE3 digest of the currently executing binary (zero `build.rs`, zero
/// external dependencies), or `None` if the executable could not be read (fail-closed mode).
pub fn cache_binary_fingerprint_blake3() -> Option<[u8; 32]> {
    let (stable, digest) = binary_build_fingerprint();
    stable.then_some(digest)
}

/// Policy and mode bits folded into every `.olean` cache Merkle digest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OleanCacheKeyConfig {
    pub policy: CheckPolicy,
    pub public_only: bool,
    pub verify_builtins: bool,
    pub strict_toolchain: bool,
    pub verify_cache_rate: u32,
    pub kernel_feature_profile: &'static str,
    pub builtins_audit_compiled: bool,
}

impl OleanCacheKeyConfig {
    /// Canonical combined feature profile string folded into Merkle keys and verified on cert decode.
    pub fn canonical_feature_profile(self) -> String {
        format!(
            "{};builtins-audit={}",
            self.kernel_feature_profile, self.builtins_audit_compiled
        )
    }

    #[inline]
    fn policy_tag(self) -> u8 {
        match self.policy {
            CheckPolicy::StrictArena => 0,
            CheckPolicy::OleanLibrary => 1,
        }
    }

    #[inline]
    fn parse_policy_tag(tag: u8) -> Option<CheckPolicy> {
        match tag {
            0 => Some(CheckPolicy::StrictArena),
            1 => Some(CheckPolicy::OleanLibrary),
            _ => None,
        }
    }

    #[inline]
    fn flags_byte(self) -> u8 {
        let mut f = 0u8;
        if self.public_only {
            f |= FLAG_PUBLIC_ONLY;
        }
        if self.verify_builtins {
            f |= FLAG_VERIFY_BUILTINS;
        }
        if self.strict_toolchain {
            f |= FLAG_STRICT_TOOLCHAIN;
        }
        f
    }

    #[inline]
    fn from_tags(
        policy_tag: u8,
        flags: u8,
        verify_cache_rate: u32,
        kernel_feature_profile: &'static str,
        builtins_audit_compiled: bool,
    ) -> Option<Self> {
        if (flags & !(FLAG_PUBLIC_ONLY | FLAG_VERIFY_BUILTINS | FLAG_STRICT_TOOLCHAIN)) != 0 {
            return None;
        }
        let policy = Self::parse_policy_tag(policy_tag)?;
        Some(Self {
            policy,
            public_only: (flags & FLAG_PUBLIC_ONLY) != 0,
            verify_builtins: (flags & FLAG_VERIFY_BUILTINS) != 0,
            strict_toolchain: (flags & FLAG_STRICT_TOOLCHAIN) != 0,
            verify_cache_rate,
            kernel_feature_profile,
            builtins_audit_compiled,
        })
    }
}

/// Cryptographic BLAKE3 byte hashes of all loaded `.olean*` part files for one module.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ModulePartHashes {
    pub pub_bytes: u64,
    pub pub_hash: [u8; 32],
    pub has_server: bool,
    pub srv_bytes: u64,
    pub srv_hash: [u8; 32],
    pub has_private: bool,
    pub priv_bytes: u64,
    pub priv_hash: [u8; 32],
}

fn hash_len_prefixed_str(h: &mut Blake3, s: &str) {
    let b = s.as_bytes();
    h.update(&(b.len() as u32).to_le_bytes());
    h.update(b);
}

/// Compute the canonical Merkle content-address digest for module `module_name`.
pub fn compute_module_merkle(
    key_cfg: OleanCacheKeyConfig,
    module_name: &str,
    parts: &ModulePartHashes,
    direct_imports: &[(&str, [u8; 32])],
) -> [u8; 32] {
    let (pkg_version, git_rev) = cache_build_fingerprint();
    let (_stable, exe_blake3) = binary_build_fingerprint();
    let mut h = Blake3::new();
    h.update(MERKLE_DOMAIN_MODULE_V2);
    h.update(&OLEAN_CACHE_SCHEMA_VERSION.to_le_bytes());
    hash_len_prefixed_str(&mut h, pkg_version);
    hash_len_prefixed_str(&mut h, git_rev);
    h.update(&exe_blake3);
    hash_len_prefixed_str(&mut h, key_cfg.kernel_feature_profile);
    h.update(&[u8::from(key_cfg.builtins_audit_compiled)]);
    h.update(&[key_cfg.policy_tag(), key_cfg.flags_byte()]);
    h.update(&key_cfg.verify_cache_rate.to_le_bytes());
    hash_len_prefixed_str(&mut h, module_name);

    h.update(b"olean\0");
    h.update(&parts.pub_bytes.to_le_bytes());
    h.update(&parts.pub_hash);

    h.update(b"olean.server\0");
    h.update(&[u8::from(parts.has_server)]);
    h.update(&parts.srv_bytes.to_le_bytes());
    h.update(&parts.srv_hash);

    h.update(b"olean.private\0");
    h.update(&[u8::from(parts.has_private)]);
    h.update(&parts.priv_bytes.to_le_bytes());
    h.update(&parts.priv_hash);

    let mut sorted: Vec<(&str, [u8; 32])> = direct_imports.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
    sorted.dedup();
    h.update(&(sorted.len() as u32).to_le_bytes());
    for (imp_name, imp_digest) in sorted {
        hash_len_prefixed_str(&mut h, imp_name);
        h.update(&imp_digest);
    }
    h.finalize()
}

/// Compute the canonical Merkle digest for a multi-root closure (`--olean A --olean B` / `sieve lake`).
pub fn compute_closure_merkle(
    key_cfg: OleanCacheKeyConfig,
    roots: &[(&str, [u8; 32])],
) -> [u8; 32] {
    let (pkg_version, git_rev) = cache_build_fingerprint();
    let (_stable, exe_blake3) = binary_build_fingerprint();
    let mut h = Blake3::new();
    h.update(MERKLE_DOMAIN_CLOSURE_V2);
    h.update(&OLEAN_CACHE_SCHEMA_VERSION.to_le_bytes());
    hash_len_prefixed_str(&mut h, pkg_version);
    hash_len_prefixed_str(&mut h, git_rev);
    h.update(&exe_blake3);
    hash_len_prefixed_str(&mut h, key_cfg.kernel_feature_profile);
    h.update(&[u8::from(key_cfg.builtins_audit_compiled)]);
    h.update(&[key_cfg.policy_tag(), key_cfg.flags_byte()]);
    h.update(&key_cfg.verify_cache_rate.to_le_bytes());

    let mut sorted: Vec<(&str, [u8; 32])> = roots.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
    sorted.dedup();
    h.update(&(sorted.len() as u32).to_le_bytes());
    for (root_name, root_digest) in sorted {
        hash_len_prefixed_str(&mut h, root_name);
        h.update(&root_digest);
    }
    h.finalize()
}

/// Verified `ACCEPTED` module (or multi-root closure) cache certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OleanModuleCert {
    pub is_closure: bool,
    pub merkle_digest: [u8; 32],
    pub module_name: String,
    pub key_cfg: OleanCacheKeyConfig,
    pub own_decls: u64,
    pub own_safe_checked: u64,
    pub own_inductive_blocks: u64,
    pub own_unsafe_skipped: u64,
    pub own_trust_axioms: u64,
    pub closure_decls: u64,
    pub closure_safe_checked: u64,
    pub closure_inductive_blocks: u64,
    pub closure_unsafe_skipped: u64,
    pub closure_trust_axioms: u64,
    pub closure_total_bytes: u64,
    pub closure_modules: u64,
    pub direct_axioms: Vec<String>,
    pub transitive_axioms: Vec<String>,
    pub direct_sorry_decls: Vec<String>,
    pub transitive_sorry_decls: Vec<String>,
}

fn push_str_encoded(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn push_str_list_encoded(out: &mut Vec<u8>, list: &[String]) {
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for item in list {
        push_str_encoded(out, item);
    }
}

fn read_u32_le(data: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(data: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_str_encoded(data: &[u8], pos: &mut usize) -> Option<String> {
    let len = read_u32_le(data, pos)? as usize;
    if len > MAX_CERT_STRING_BYTES {
        return None;
    }
    let end = pos.checked_add(len)?;
    let slice = data.get(*pos..end)?;
    *pos = end;
    std::str::from_utf8(slice).ok().map(str::to_owned)
}

fn read_str_list_encoded(data: &[u8], pos: &mut usize) -> Option<Vec<String>> {
    let count = read_u32_le(data, pos)? as usize;
    if count > MAX_CERT_LIST_ITEMS {
        return None;
    }
    let remaining = data.len().saturating_sub(*pos);
    // Each encoded string needs at least 4 length bytes.
    if count.saturating_mul(4) > remaining {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count).ok()?;
    for _ in 0..count {
        out.push(read_str_encoded(data, pos)?);
    }
    Some(out)
}

fn compute_cert_checksum(payload: &[u8]) -> [u8; 32] {
    let mut h = Blake3::new();
    h.update(CERT_CHECKSUM_DOMAIN_V2);
    h.update(payload);
    h.finalize()
}

/// Encode an `OleanModuleCert` into the self-checksummed binary `SIEVE_OCERT_V2` format.
pub fn encode_cert(cert: &OleanModuleCert) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(if cert.is_closure {
        CERT_MAGIC_CLOSURE
    } else {
        CERT_MAGIC_MODULE
    });
    out.extend_from_slice(&OLEAN_CACHE_SCHEMA_VERSION.to_le_bytes());
    out.extend_from_slice(&cert.merkle_digest);
    out.push(cert.key_cfg.policy_tag());
    out.push(cert.key_cfg.flags_byte());
    out.extend_from_slice(&cert.key_cfg.verify_cache_rate.to_le_bytes());
    out.extend_from_slice(&cert.own_decls.to_le_bytes());
    out.extend_from_slice(&cert.own_safe_checked.to_le_bytes());
    out.extend_from_slice(&cert.own_inductive_blocks.to_le_bytes());
    out.extend_from_slice(&cert.own_unsafe_skipped.to_le_bytes());
    out.extend_from_slice(&cert.own_trust_axioms.to_le_bytes());
    out.extend_from_slice(&cert.closure_decls.to_le_bytes());
    out.extend_from_slice(&cert.closure_safe_checked.to_le_bytes());
    out.extend_from_slice(&cert.closure_inductive_blocks.to_le_bytes());
    out.extend_from_slice(&cert.closure_unsafe_skipped.to_le_bytes());
    out.extend_from_slice(&cert.closure_trust_axioms.to_le_bytes());
    out.extend_from_slice(&cert.closure_total_bytes.to_le_bytes());
    out.extend_from_slice(&cert.closure_modules.to_le_bytes());
    debug_assert_eq!(out.len(), CERT_FIXED_HEADER_LEN);

    push_str_encoded(&mut out, &cert.module_name);
    push_str_list_encoded(&mut out, &cert.direct_axioms);
    push_str_list_encoded(&mut out, &cert.transitive_axioms);
    push_str_list_encoded(&mut out, &cert.direct_sorry_decls);
    push_str_list_encoded(&mut out, &cert.transitive_sorry_decls);
    push_str_encoded(&mut out, &cert.key_cfg.canonical_feature_profile());

    let checksum = compute_cert_checksum(&out);
    out.extend_from_slice(&checksum);
    out
}

/// Strictly decode and cryptographically verify an `OleanModuleCert` against expected identity,
/// Merkle digest, and policy/mode flags. Returns `None` (fail-closed cache MISS) on any error.
pub fn decode_and_verify_cert(
    bytes: &[u8],
    expected_is_closure: bool,
    expected_merkle: &[u8; 32],
    expected_name: &str,
    expected_cfg: OleanCacheKeyConfig,
) -> Option<OleanModuleCert> {
    if bytes.len() < CERT_FIXED_HEADER_LEN + CERT_TRAILER_LEN {
        return None;
    }
    let payload_end = bytes.len() - CERT_TRAILER_LEN;
    let payload = &bytes[..payload_end];
    let trailer = &bytes[payload_end..];
    if compute_cert_checksum(payload) != trailer {
        return None;
    }

    let expected_magic = if expected_is_closure {
        CERT_MAGIC_CLOSURE
    } else {
        CERT_MAGIC_MODULE
    };
    if payload.get(..16)? != expected_magic {
        return None;
    }

    let mut pos = 16usize;
    let schema_version = read_u32_le(payload, &mut pos)?;
    if schema_version != OLEAN_CACHE_SCHEMA_VERSION {
        return None;
    }
    let merkle_slice = payload.get(pos..pos + 32)?;
    pos += 32;
    let mut merkle_digest = [0u8; 32];
    merkle_digest.copy_from_slice(merkle_slice);
    if &merkle_digest != expected_merkle {
        return None;
    }

    let policy_tag = *payload.get(pos)?;
    pos += 1;
    let flags = *payload.get(pos)?;
    pos += 1;
    let verify_cache_rate = read_u32_le(payload, &mut pos)?;
    let key_cfg = OleanCacheKeyConfig::from_tags(
        policy_tag,
        flags,
        verify_cache_rate,
        expected_cfg.kernel_feature_profile,
        expected_cfg.builtins_audit_compiled,
    )?;
    if key_cfg != expected_cfg {
        return None;
    }

    let own_decls = read_u64_le(payload, &mut pos)?;
    let own_safe_checked = read_u64_le(payload, &mut pos)?;
    let own_inductive_blocks = read_u64_le(payload, &mut pos)?;
    let own_unsafe_skipped = read_u64_le(payload, &mut pos)?;
    let own_trust_axioms = read_u64_le(payload, &mut pos)?;
    let closure_decls = read_u64_le(payload, &mut pos)?;
    let closure_safe_checked = read_u64_le(payload, &mut pos)?;
    let closure_inductive_blocks = read_u64_le(payload, &mut pos)?;
    let closure_unsafe_skipped = read_u64_le(payload, &mut pos)?;
    let closure_trust_axioms = read_u64_le(payload, &mut pos)?;
    let closure_total_bytes = read_u64_le(payload, &mut pos)?;
    let closure_modules = read_u64_le(payload, &mut pos)?;
    debug_assert_eq!(pos, CERT_FIXED_HEADER_LEN);

    let module_name = read_str_encoded(payload, &mut pos)?;
    if module_name != expected_name {
        return None;
    }
    let direct_axioms = read_str_list_encoded(payload, &mut pos)?;
    let transitive_axioms = read_str_list_encoded(payload, &mut pos)?;
    let direct_sorry_decls = read_str_list_encoded(payload, &mut pos)?;
    let transitive_sorry_decls = read_str_list_encoded(payload, &mut pos)?;
    let stored_profile = read_str_encoded(payload, &mut pos)?;
    if stored_profile != expected_cfg.canonical_feature_profile() {
        return None;
    }
    if pos != payload.len() {
        return None;
    }

    Some(OleanModuleCert {
        is_closure: expected_is_closure,
        merkle_digest,
        module_name,
        key_cfg,
        own_decls,
        own_safe_checked,
        own_inductive_blocks,
        own_unsafe_skipped,
        own_trust_axioms,
        closure_decls,
        closure_safe_checked,
        closure_inductive_blocks,
        closure_unsafe_skipped,
        closure_trust_axioms,
        closure_total_bytes,
        closure_modules,
        direct_axioms,
        transitive_axioms,
        direct_sorry_decls,
        transitive_sorry_decls,
    })
}

/// On-disk content-addressed `.olean` verification certificate store.
#[derive(Clone, Debug)]
pub struct OleanCacheStore {
    root_dir: PathBuf,
}

impl OleanCacheStore {
    pub fn new(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Returns `true` iff `<cache_dir>/v2` already exists and contains at least one shard entry.
    pub fn is_populated(&self) -> bool {
        let dir = self.root_dir.join(CACHE_SUBDIR);
        let Ok(mut entries) = fs::read_dir(&dir) else {
            return false;
        };
        entries.next().is_some()
    }

    pub fn cert_path(&self, merkle: &[u8; 32], is_closure: bool) -> PathBuf {
        let hex = bytes_to_hex(merkle);
        let shard = &hex[..2];
        let ext = if is_closure { "ccert" } else { "cert" };
        self.root_dir
            .join(CACHE_SUBDIR)
            .join(shard)
            .join(format!("{hex}.{ext}"))
    }

    /// Load and strictly verify a certificate from disk. Any I/O error, symlink, corruption,
    /// truncation, or metadata/Merkle mismatch returns `None` (fail-closed cache MISS).
    pub fn load_cert(
        &self,
        is_closure: bool,
        expected_merkle: &[u8; 32],
        expected_name: &str,
        expected_cfg: OleanCacheKeyConfig,
    ) -> Option<OleanModuleCert> {
        let path = self.cert_path(expected_merkle, is_closure);
        let (file, meta) = open_regular_file_nofollow(&path, "cache_io").ok()?;
        let bytes = read_open_regular_file_bounded(
            file,
            meta,
            &path,
            MAX_CERT_FILE_BYTES,
            "cache_io",
            "cache_limit",
        )
        .ok()?;
        decode_and_verify_cert(
            &bytes,
            is_closure,
            expected_merkle,
            expected_name,
            expected_cfg,
        )
    }

    /// Atomically write one certificate to disk via `O_CREAT | O_EXCL` temp file + `rename`
    /// (safe under concurrent `sieve` processes; self-checksum protects against crash/power loss
    /// without paying multi-second per-file `fsync` stalls across thousands of modules).
    pub fn save_cert_atomic(&self, cert: &OleanModuleCert) -> std::result::Result<(), String> {
        if !binary_build_fingerprint().0 {
            return Ok(());
        }
        let path = self.cert_path(&cert.merkle_digest, cert.is_closure);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create cache dir {}: {e}", parent.display()))?;
        }
        let encoded = encode_cert(cert);
        write_cache_file_atomic(&path, &encoded)
    }

    /// Atomically persist a batch of verified certificates in parallel across `threads` workers.
    pub fn save_certs_parallel(
        &self,
        certs: &[OleanModuleCert],
        threads: usize,
    ) -> std::result::Result<(), String> {
        if certs.is_empty() || !binary_build_fingerprint().0 {
            return Ok(());
        }
        // Pre-create distinct shard directories once to avoid redundant mkdir contention.
        let mut shards_created = [false; 256];
        let version_dir = self.root_dir.join(CACHE_SUBDIR);
        fs::create_dir_all(&version_dir)
            .map_err(|e| format!("failed to create cache dir {}: {e}", version_dir.display()))?;
        for cert in certs {
            let b = cert.merkle_digest[0] as usize;
            if !shards_created[b] {
                shards_created[b] = true;
                let shard_dir = version_dir.join(format!("{:02x}", cert.merkle_digest[0]));
                fs::create_dir_all(&shard_dir).map_err(|e| {
                    format!("failed to create cache shard {}: {e}", shard_dir.display())
                })?;
            }
        }

        let eff = clamp_loader_threads(threads).min(certs.len()).max(1);
        if eff <= 1 || certs.len() < 16 {
            for cert in certs {
                let path = self.cert_path(&cert.merkle_digest, cert.is_closure);
                let encoded = encode_cert(cert);
                write_cache_file_atomic(&path, &encoded)?;
            }
            return Ok(());
        }

        let chunk_len = certs.len().div_ceil(eff);
        let queue: Mutex<VecDeque<&[OleanModuleCert]>> =
            Mutex::new(certs.chunks(chunk_len).collect());
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let run_worker = || loop {
            if first_err
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some()
            {
                break;
            }
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            let Some(chunk) = next else {
                break;
            };
            for cert in chunk {
                let path = self.cert_path(&cert.merkle_digest, cert.is_closure);
                let encoded = encode_cert(cert);
                if let Err(e) = write_cache_file_atomic(&path, &encoded) {
                    let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    return;
                }
            }
        };
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(eff.saturating_sub(1));
            for _ in 1..eff {
                match std::thread::Builder::new().spawn_scoped(scope, run_worker) {
                    Ok(h) => handles.push(h),
                    Err(_) => break,
                }
            }
            run_worker();
            for h in handles {
                if h.join().is_err() {
                    let mut slot = first_err.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some("cache writer worker thread panicked".to_string());
                    }
                }
            }
        });
        match first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

fn write_cache_file_atomic(path: &Path, bytes: &[u8]) -> std::result::Result<(), String> {
    let (tmp_path, mut file) =
        create_atomic_temp_file(path, "CACHE_IO", "cache cert").map_err(|e| e.detail)?;
    let write_res = file.write_all(bytes);
    drop(file);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to write temporary cache cert {}: {e}",
            tmp_path.display()
        ));
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        // On Windows, `fs::rename` does not overwrite an existing file. Only remove and replace
        // after verifying via `symlink_metadata` (never following symlinks!) that `path` is a
        // regular file, so corrupted certs still self-heal and symlinks are never followed.
        #[cfg(windows)]
        {
            if let Ok(meta) = fs::symlink_metadata(path) {
                if !meta.file_type().is_symlink() && meta.is_file() {
                    let _ = fs::remove_file(path);
                    if fs::rename(&tmp_path, path).is_ok() {
                        return Ok(());
                    }
                }
            }
        }
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed to rename cache cert {} -> {}: {e}",
            tmp_path.display(),
            path.display()
        ));
    }
    Ok(())
}

struct StreamHashScratch {
    pub_buf: Box<[u8]>,
    priv_buf: Box<[u8]>,
    srv_buf: Box<[u8]>,
}

impl StreamHashScratch {
    fn new() -> Self {
        Self {
            pub_buf: vec![0u8; STREAM_HASH_BUF_BYTES].into_boxed_slice(),
            priv_buf: vec![0u8; STREAM_HASH_BUF_BYTES].into_boxed_slice(),
            srv_buf: vec![0u8; STREAM_HASH_BUF_BYTES].into_boxed_slice(),
        }
    }
}

thread_local! {
    static STREAM_HASH_SCRATCH: RefCell<Option<StreamHashScratch>> = const { RefCell::new(None) };
}

fn clear_thread_local_hash_scratch() {
    STREAM_HASH_SCRATCH.with(|c| {
        *c.borrow_mut() = None;
    });
}

enum SmallOrFile<'a> {
    Slice(Cursor<&'a [u8]>),
    File(BufReader<fs::File>),
}

impl Read for SmallOrFile<'_> {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Slice(c) => c.read(buf),
            Self::File(r) => r.read(buf),
        }
    }

    #[inline]
    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Slice(c) => c.read_exact(buf),
            Self::File(r) => r.read_exact(buf),
        }
    }
}

impl Seek for SmallOrFile<'_> {
    #[inline]
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::Slice(c) => c.seek(pos),
            Self::File(r) => r.seek(pos),
        }
    }

    #[inline]
    fn seek_relative(&mut self, offset: i64) -> io::Result<()> {
        match self {
            Self::Slice(c) => c.seek_relative(offset),
            Self::File(r) => r.seek_relative(offset),
        }
    }

    #[inline]
    fn stream_position(&mut self) -> io::Result<u64> {
        match self {
            Self::Slice(c) => c.stream_position(),
            Self::File(r) => r.stream_position(),
        }
    }
}

enum StreamedSource<'a> {
    InMem(&'a [u8]),
    OnDisk(fs::File),
}

impl<'a> StreamedSource<'a> {
    fn into_reader(self) -> Result<SmallOrFile<'a>> {
        match self {
            Self::InMem(slice) => Ok(SmallOrFile::Slice(Cursor::new(slice))),
            Self::OnDisk(mut file) => {
                file.seek(SeekFrom::Start(0)).map_err(io_error)?;
                Ok(SmallOrFile::File(BufReader::with_capacity(8192, file)))
            }
        }
    }
}

/// Stream-hash `file` using fixed reusable `buf` (zero heap allocation, zero per-file zero-fill):
/// - Files `<= buf.len()` (64 KiB) are read once into `buf`, hashed in-place from L1/L2 cache,
///   and returned as `StreamedSource::InMem` so metadata parsing performs zero extra syscalls.
/// - Files `> buf.len()` are streamed in L2-hot 64 KiB chunks directly into `Blake3::update`
///   without allocating a multi-MiB `Vec<u8>`, and returned as `StreamedSource::OnDisk` so
///   metadata parsing rewinds and reads only header/import bytes on demand.
fn stream_hash_exact_file<'a>(
    mut file: fs::File,
    file_len: u64,
    what: &str,
    buf: &'a mut [u8],
) -> Result<([u8; 32], StreamedSource<'a>)> {
    if file_len > DEFAULT_MAX_OLEAN_FILE_BYTES {
        return Err(format_error(&format!(
            "{what} size {file_len} exceeds limit {DEFAULT_MAX_OLEAN_FILE_BYTES} bytes"
        )));
    }
    if file_len <= buf.len() as u64 {
        let len = file_len as usize;
        let mut filled = 0usize;
        while filled < len {
            match file.read(&mut buf[filled..len]) {
                Ok(0) => {
                    return Err(io_error(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("{what} truncated during read"),
                    )));
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_error(e)),
            }
        }
        loop {
            match file.read(&mut [0u8; 1]) {
                Ok(0) => break,
                Ok(_) => {
                    return Err(KernelError::new(
                        "olean_io",
                        format!("{what} grew during read"),
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_error(e)),
            }
        }
        let digest = blake3_bytes(&buf[..len]);
        return Ok((digest, StreamedSource::InMem(&buf[..len])));
    }

    let mut hasher = Blake3::new();
    let mut total = 0u64;
    loop {
        let mut filled = 0usize;
        while filled < buf.len() {
            match file.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => {
                    filled += n;
                    total = total.saturating_add(n as u64);
                    if total > file_len {
                        return Err(KernelError::new(
                            "olean_io",
                            format!("{what} grew during read"),
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_error(e)),
            }
        }
        if filled == 0 {
            break;
        }
        hasher.update(&buf[..filled]);
        if filled < buf.len() {
            break;
        }
    }
    if total != file_len {
        return Err(io_error(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("{what} truncated during read"),
        )));
    }
    Ok((hasher.finalize(), StreamedSource::OnDisk(file)))
}

fn inspect_and_hash_module(
    cache: &ResolveCache<'_>,
    module: &str,
    include_private: bool,
) -> Result<(PathBuf, Metadata, SidecarExpectation, ModulePartHashes)> {
    let (canonical_root, path, pub_file, public_bytes) = cache.resolve_and_open(module)?;
    let public_id = Some(FileIdentity::from_metadata(
        &pub_file.metadata().map_err(io_error)?,
    ));

    STREAM_HASH_SCRATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        let scratch = slot.get_or_insert_with(StreamHashScratch::new);

        let (pub_hash, pub_src) =
            stream_hash_exact_file(pub_file, public_bytes, "module", &mut scratch.pub_buf)?;

        if !include_private {
            let meta = metadata(pub_src.into_reader()?, public_bytes)?;
            let sidecar = SidecarExpectation {
                canonical_root,
                public_bytes,
                public_id,
                has_private: false,
                has_server: false,
                private_bytes: 0,
                server_bytes: 0,
                private_id: None,
                server_id: None,
            };
            let hashes = ModulePartHashes {
                pub_bytes: public_bytes,
                pub_hash,
                has_server: false,
                srv_bytes: 0,
                srv_hash: [0u8; 32],
                has_private: false,
                priv_bytes: 0,
                priv_hash: [0u8; 32],
            };
            return Ok((path, meta, sidecar, hashes));
        }

        let priv_sidecar = open_sibling(&path, "olean.private")?;
        let has_private = priv_sidecar.is_some();
        let private_bytes = priv_sidecar.as_ref().map_or(0, |&(_, len)| len);
        let private_id = priv_sidecar
            .as_ref()
            .map(|(f, _)| f.metadata().map(|m| FileIdentity::from_metadata(&m)))
            .transpose()
            .map_err(io_error)?;

        let srv_sidecar = open_sibling(&path, "olean.server")?;
        let has_server = srv_sidecar.is_some();
        let server_bytes = srv_sidecar.as_ref().map_or(0, |&(_, len)| len);
        let server_id = srv_sidecar
            .as_ref()
            .map(|(f, _)| f.metadata().map(|m| FileIdentity::from_metadata(&m)))
            .transpose()
            .map_err(io_error)?;

        let (priv_hash, priv_src) = if let Some((priv_f, priv_len)) = priv_sidecar {
            let (h, s) =
                stream_hash_exact_file(priv_f, priv_len, "olean.private", &mut scratch.priv_buf)?;
            (h, Some(s))
        } else {
            ([0u8; 32], None)
        };

        let (srv_hash, mut srv_src) = if let Some((srv_f, srv_len)) = srv_sidecar {
            let (h, s) =
                stream_hash_exact_file(srv_f, srv_len, "olean.server", &mut scratch.srv_buf)?;
            (h, Some(s))
        } else {
            ([0u8; 32], None)
        };

        let pub_reader = (pub_src.into_reader()?, public_bytes);
        let meta = if let Some(ps) = priv_src {
            metadata_with_private_reader(
                pub_reader,
                Some((ps.into_reader()?, private_bytes)),
                || match srv_src.take() {
                    Some(ss) => Ok(Some((ss.into_reader()?, server_bytes))),
                    None => Ok(None),
                },
            )?
        } else if let Some(ss) = srv_src.take() {
            metadata_with_private_reader(
                pub_reader,
                Some((ss.into_reader()?, server_bytes)),
                || Ok(None),
            )?
        } else {
            metadata_with_private_reader::<SmallOrFile<'_>>(pub_reader, None, || Ok(None))?
        };

        let sidecar = SidecarExpectation {
            canonical_root,
            public_bytes,
            public_id,
            has_private,
            has_server,
            private_bytes,
            server_bytes,
            private_id,
            server_id,
        };
        let hashes = ModulePartHashes {
            pub_bytes: public_bytes,
            pub_hash,
            has_server,
            srv_bytes: server_bytes,
            srv_hash,
            has_private,
            priv_bytes: private_bytes,
            priv_hash,
        };
        Ok((path, meta, sidecar, hashes))
    })
}

#[derive(Clone, Debug)]
pub struct CachedModuleNode {
    pub name: String,
    pub path: PathBuf,
    pub(super) meta: Metadata,
    pub(super) sidecar: SidecarExpectation,
    pub part_hashes: Option<ModulePartHashes>,
    pub total_bytes: u64,
}

impl CachedModuleNode {
    pub fn imports(&self) -> &[String] {
        &self.meta.imports
    }
}

/// Complete discovery, Merkle digest, and cache-lookup plan for a `.olean` closure.
pub struct OleanCachePlan {
    pub root_modules: Vec<String>,
    pub key_cfg: OleanCacheKeyConfig,
    pub load_order: Vec<String>,
    pub modules: Vec<CachedModuleNode>,
    pub merkles: Vec<[u8; 32]>,
    pub closure_merkle: Option<[u8; 32]>,
    pub cached_certs: Vec<Option<OleanModuleCert>>,
    pub is_cached: Vec<bool>,
    pub closure_cert: Option<OleanModuleCert>,
    pub hits: usize,
    pub misses: usize,
    pub discovery_time: Duration,
    pub total_bytes: u64,
    pub was_populated: bool,
}

impl OleanCachePlan {
    pub fn canonical_closure_name(&self) -> String {
        let mut sorted = self.root_modules.clone();
        sorted.sort();
        sorted.dedup();
        sorted.join(",")
    }

    /// If the entire closure is verified cached, returns the authoritative root/closure
    /// certificate for zero-decode fast-path completion:
    /// - Single root: `cached_certs[root_idx]` cryptographically commits to every transitive
    ///   module in the closure via Merkle hashing, even if intermediate standalone certs were
    ///   withheld (`emit_all_dirty == false`).
    /// - Multi-root: requires all modules downward-closed cached (`misses == 0`) AND a valid
    ///   combined `.ccert` (`closure_cert`).
    pub fn all_cached_fast_path(&self) -> Option<&OleanModuleCert> {
        if self.load_order.is_empty() {
            return None;
        }
        let mut unique_roots = self.root_modules.clone();
        unique_roots.sort();
        unique_roots.dedup();
        if unique_roots.len() == 1 {
            let root = &unique_roots[0];
            let idx = self.load_order.iter().position(|n| n == root)?;
            self.cached_certs[idx].as_ref()
        } else if self.misses == 0 {
            self.closure_cert.as_ref()
        } else {
            None
        }
    }

    /// Build exact transitive module ancestor bitsets for this plan's topological import DAG.
    pub(crate) fn build_ancestors(&self) -> ModuleAncestors {
        ModuleAncestors::build(&self.load_order, |i| &self.modules[i].meta.imports)
    }

    /// Build exact transitive module ancestor bitsets plus cached-descendant witnesses for
    /// genuinely cached modules (`self.is_cached[c] == true`).
    pub(crate) fn build_ancestors_with_cached(&self) -> ModuleAncestors {
        ModuleAncestors::build_with_cached(
            &self.load_order,
            |i| &self.modules[i].meta.imports,
            &self.is_cached,
        )
    }

    /// Collect the union of `transitive_sorry_decls` from all cached modules so partial-hit
    /// incremental runs with elided cached theorem bodies still propagate `sorryAx` taint
    /// into dirty downstream declarations with 100% exactness.
    pub fn cached_sorry_seeds(&self) -> HashSet<String> {
        let mut seeds = HashSet::new();
        for (idx, cert_opt) in self.cached_certs.iter().enumerate() {
            if self.is_cached[idx] {
                if let Some(cert) = cert_opt {
                    for name in &cert.transitive_sorry_decls {
                        seeds.insert(name.clone());
                    }
                }
            }
        }
        seeds
    }

    /// Compute topological Merkle digests once `part_hashes` are populated for every module.
    pub fn finalize_merkles(&mut self) {
        let n = self.modules.len();
        let mut idx_by_name: FxHashMap<&str, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (i, m) in self.modules.iter().enumerate() {
            idx_by_name.insert(m.name.as_str(), i);
        }
        let mut merkles = vec![[0u8; 32]; n];
        let mut imp_buf: Vec<(&str, [u8; 32])> = Vec::new();
        for (i, m) in self.modules.iter().enumerate() {
            let ph = m
                .part_hashes
                .expect("module part hashes must be populated before computing merkles");
            imp_buf.clear();
            for imp in &m.meta.imports {
                if let Some(&imp_idx) = idx_by_name.get(imp.as_str()) {
                    imp_buf.push((imp.as_str(), merkles[imp_idx]));
                }
            }
            merkles[i] = compute_module_merkle(self.key_cfg, &m.name, &ph, &imp_buf);
        }
        let mut unique_roots = self.root_modules.clone();
        unique_roots.sort();
        unique_roots.dedup();
        let closure_merkle = if unique_roots.len() > 1 {
            let root_pairs: Vec<(&str, [u8; 32])> = unique_roots
                .iter()
                .filter_map(|r| {
                    idx_by_name
                        .get(r.as_str())
                        .map(|&idx| (r.as_str(), merkles[idx]))
                })
                .collect();
            Some(compute_closure_merkle(self.key_cfg, &root_pairs))
        } else {
            None
        };
        self.merkles = merkles;
        self.closure_merkle = closure_merkle;
    }
}

/// Discover the transitive `.olean` closure, compute topological Merkle content addresses,
/// and look up verified certificates in `store`.
///
/// When `store` is empty/uninitialized (`!store.is_populated()`), performs fast header-only
/// discovery and defers BLAKE3 hashing to inline decoding so cold runs read every file ONCE.
pub fn plan_cached_closure(
    search: &OleanSearchPath,
    entries: &[impl AsRef<str>],
    options: LoadOptions,
    key_cfg: OleanCacheKeyConfig,
    store: &OleanCacheStore,
    num_threads: usize,
) -> Result<OleanCachePlan> {
    let start = Instant::now();
    let threads = clamp_loader_threads(num_threads);
    let cache = ResolveCache::new(search);
    let include_private = !key_cfg.public_only;
    let was_populated = store.is_populated();

    struct DiscoveredMod {
        path: PathBuf,
        meta: Metadata,
        sidecar: SidecarExpectation,
        part_hashes: Option<ModulePartHashes>,
    }

    let mut discovered = discover_generic(
        entries,
        threads,
        |name| {
            if was_populated {
                let (path, meta, sidecar, hashes) =
                    inspect_and_hash_module(&cache, name, include_private)?;
                Ok(DiscoveredMod {
                    path,
                    meta,
                    sidecar,
                    part_hashes: Some(hashes),
                })
            } else {
                let (path, meta, sidecar) =
                    inspect_module_metadata_with_sidecars(&cache, name, include_private)?;
                Ok(DiscoveredMod {
                    path,
                    meta,
                    sidecar,
                    part_hashes: None,
                })
            }
        },
        |d| &d.meta.imports,
    );
    if was_populated {
        clear_thread_local_hash_scratch();
    }

    let load_order =
        postorder_generic(&discovered, entries, options.strict_toolchain, |d| &d.meta)?;
    let n = load_order.len();
    let mut modules = Vec::with_capacity(n);
    let mut total_bytes = 0u64;
    for name in &load_order {
        let d = discovered.remove(name).expect("discovered module")?;
        let mod_bytes = d.sidecar.total_bytes();
        total_bytes = total_bytes.saturating_add(mod_bytes);
        modules.push(CachedModuleNode {
            name: name.clone(),
            path: d.path,
            meta: d.meta,
            sidecar: d.sidecar,
            part_hashes: d.part_hashes,
            total_bytes: mod_bytes,
        });
    }
    drop(discovered);

    let root_modules: Vec<String> = entries.iter().map(|e| e.as_ref().to_owned()).collect();
    let mut plan = OleanCachePlan {
        root_modules,
        key_cfg,
        load_order,
        modules,
        merkles: Vec::new(),
        closure_merkle: None,
        cached_certs: vec![None; n],
        is_cached: vec![false; n],
        closure_cert: None,
        hits: 0,
        misses: n,
        discovery_time: Duration::ZERO,
        total_bytes,
        was_populated,
    };

    if was_populated && n > 0 {
        plan.finalize_merkles();
        // Look up module certificates in parallel across `threads`.
        let lookup_threads = threads.min(n).max(1);
        let certs: Vec<Option<OleanModuleCert>> = if lookup_threads <= 1 || n < 32 {
            (0..n)
                .map(|i| store.load_cert(false, &plan.merkles[i], &plan.load_order[i], key_cfg))
                .collect()
        } else {
            let chunk_len = n.div_ceil(lookup_threads);
            let mut out: Vec<Option<OleanModuleCert>> = vec![None; n];
            {
                type CertLookupChunk<'a> = (usize, &'a mut [Option<OleanModuleCert>]);
                let queue: Mutex<VecDeque<CertLookupChunk<'_>>> = Mutex::new(
                    out.chunks_mut(chunk_len)
                        .enumerate()
                        .map(|(ci, slice)| (ci * chunk_len, slice))
                        .collect(),
                );
                let merkles = &plan.merkles;
                let load_order = &plan.load_order;
                let run_worker = || loop {
                    let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                    let Some((base, slice)) = next else {
                        break;
                    };
                    for (off, slot) in slice.iter_mut().enumerate() {
                        let i = base + off;
                        *slot = store.load_cert(false, &merkles[i], &load_order[i], key_cfg);
                    }
                };
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(lookup_threads.saturating_sub(1));
                    for _ in 1..lookup_threads {
                        match std::thread::Builder::new().spawn_scoped(scope, run_worker) {
                            Ok(h) => handles.push(h),
                            Err(_) => break,
                        }
                    }
                    run_worker();
                    for h in handles {
                        let _ = h.join();
                    }
                });
            }
            out
        };
        plan.cached_certs = certs;

        // Propagate dirty status downward so cached set `C` is strictly downward-closed.
        let mut idx_by_name: FxHashMap<&str, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (i, name) in plan.load_order.iter().enumerate() {
            idx_by_name.insert(name.as_str(), i);
        }
        let mut hits = 0usize;
        for i in 0..n {
            let self_ok = plan.cached_certs[i].is_some();
            let imports_ok = plan.modules[i].meta.imports.iter().all(|imp| {
                idx_by_name
                    .get(imp.as_str())
                    .is_some_and(|&j| plan.is_cached[j])
            });
            if self_ok && imports_ok {
                plan.is_cached[i] = true;
                hits += 1;
            }
        }
        plan.hits = hits;
        plan.misses = n - hits;

        // Single-root cryptographic closure fast path: if the sole root's own `.cert` is verified
        // on disk, its Merkle digest already cryptographically commits to every transitive module
        // in the closure (even when intermediate standalone certs were withheld).
        let mut unique_roots = plan.root_modules.clone();
        unique_roots.sort();
        unique_roots.dedup();
        if unique_roots.len() == 1 {
            if let Some(&root_idx) = idx_by_name.get(unique_roots[0].as_str()) {
                if plan.cached_certs[root_idx].is_some() {
                    plan.hits = n;
                    plan.misses = 0;
                }
            }
        }

        if plan.misses == 0 {
            if let Some(c_merkle) = plan.closure_merkle {
                let cname = plan.canonical_closure_name();
                plan.closure_cert = store.load_cert(true, &c_merkle, &cname, key_cfg);
            }
        }
    }

    plan.discovery_time = start.elapsed();
    Ok(plan)
}

/// Ownership, demotion, and dirty-set metadata produced by [`load_cached_closure_arena`].
pub struct IncrementalArenaMeta {
    pub decl_origin_by_name: FxHashMap<NameId, usize>,
    pub decl_extra_owners: FxHashMap<NameId, Vec<usize>>,
    pub demoted_theorems: FxHashSet<NameId>,
    pub dirty_decl_names: FxHashSet<NameId>,
    pub extra_theorem_origins: Vec<ExtraTheoremOrigin>,
    pub needs_full_cached_theorems: bool,
    pub has_cross_module_axiom_collision: bool,
    pub has_non_ancestor_extra_theorems: bool,
    pub has_unverified_extra_theorems: bool,
    pub cross_module_upgrades: usize,
}

/// Load a planned `.olean` closure into one `GlobalArena`:
/// - Cached modules (`plan.is_cached[i]`) optionally elide `Decl::Theorem` proof bodies into
///   tracked safe stubs (`skip_theorem_bodies_for_cached = true`), cutting decode time & RSS;
/// - Dirty modules (`!plan.is_cached[i]`) always decode 100% of declarations and proof bodies;
/// - On completely cold caches (`!plan.was_populated`), computes exact BLAKE3 part hashes
///   inline during decode (zero second file read!) and finalizes `plan.merkles`;
/// - On populated caches (`part_hashes` already recorded during discovery), ALWAYS verifies
///   exact BLAKE3 content equality of every re-read `.olean`/`.olean.server`/`.olean.private`
///   buffer against `plan.modules[idx].part_hashes` to defeat same-size/same-mtime TOCTOU races;
/// - When `digests_out.is_some()` (`--receipt-out` / `--snapshot-out`), also records real
///   FIPS 180-4 SHA-256 provenance digests from the decoded buffers.
pub fn load_cached_closure_arena(
    plan: &mut OleanCachePlan,
    skip_theorem_bodies_for_cached: bool,
    num_threads: usize,
    digests_out: Option<&mut Vec<LoadedInputDigest>>,
) -> Result<(GlobalArena, ModuleClosureSummary, IncrementalArenaMeta)> {
    let start = Instant::now();
    let threads = clamp_loader_threads(num_threads);
    let n = plan.modules.len();
    let public_only = plan.key_cfg.public_only;
    let need_inline_hash =
        !plan.was_populated || plan.modules.iter().any(|m| m.part_hashes.is_none());
    let is_dirty: Vec<bool> = plan.is_cached.iter().map(|&c| !c).collect();

    struct LoadJob {
        path: PathBuf,
        meta: Metadata,
        sidecar: SidecarExpectation,
        expected_hashes: Option<ModulePartHashes>,
        total_bytes: u64,
        skip_theorems: bool,
    }

    let mut with_private_pub_bytes = 0u64;
    let mut with_private_priv_bytes = 0u64;
    let mut public_only_bytes = 0u64;
    let mut jobs = Vec::with_capacity(n);
    for (i, m) in plan.modules.iter().enumerate() {
        let skip_theorems = skip_theorem_bodies_for_cached && !is_dirty[i];
        if !public_only && m.sidecar.has_private {
            with_private_pub_bytes = with_private_pub_bytes.saturating_add(m.sidecar.public_bytes);
            let eff_priv = if skip_theorems {
                (m.sidecar.private_bytes / 3).saturating_add(m.sidecar.server_bytes)
            } else {
                m.sidecar
                    .private_bytes
                    .saturating_add(m.sidecar.server_bytes)
            };
            with_private_priv_bytes = with_private_priv_bytes.saturating_add(eff_priv);
        } else {
            public_only_bytes = public_only_bytes.saturating_add(m.total_bytes);
        }
        jobs.push(LoadJob {
            path: m.path.clone(),
            meta: Metadata {
                toolchain: m.meta.toolchain.clone(),
                imports: m.meta.imports.clone(),
                is_module: m.meta.is_module,
                import_flags: m.meta.import_flags,
            },
            sidecar: m.sidecar.clone(),
            expected_hashes: m.part_hashes,
            total_bytes: m.total_bytes,
            skip_theorems,
        });
    }

    let inline_hashes = need_inline_hash.then(|| Mutex::new(vec![None::<ModulePartHashes>; n]));
    let sha256_digest_slots = digests_out
        .is_some()
        .then(|| Mutex::new(vec![Vec::<LoadedInputDigest>::new(); n]));
    let prealloc_budget = available_prealloc_budget();
    let module_ancestors = plan.build_ancestors_with_cached();
    let load_order_ref = &plan.load_order;

    let merged = load_and_merge_ranges_with_dirty(
        load_order_ref,
        jobs,
        threads,
        Some(&is_dirty),
        Some(&module_ancestors),
        |job| job.total_bytes.min(usize::MAX as u64).max(4096) as usize,
        |idx, job, scratch| {
            let (resolved, pub_file, pub_len) =
                open_regular_contained_file(&job.path, &job.sidecar.canonical_root, &job.path)
                    .map_err(|_| {
                        KernelError::new(
                            "olean_changed_since_discovery",
                            "public module path became unreadable or escaped root between discovery and decode",
                        )
                    })?;
            let public_id = Some(FileIdentity::from_metadata(
                &pub_file.metadata().map_err(io_error)?,
            ));
            if resolved != job.path
                || pub_len != job.sidecar.public_bytes
                || public_id != job.sidecar.public_id
            {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "public module path, size, or file identity changed between discovery and decode",
                ));
            }
            let pub_bytes = read_exact_file(pub_file, pub_len, "module")?;
            if pub_bytes.len() as u64 != job.sidecar.public_bytes {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "public module size changed between discovery and decode",
                ));
            }

            if public_only {
                let current = metadata(Cursor::new(pub_bytes.as_slice()), pub_bytes.len() as u64)
                    .map_err(|_| {
                    KernelError::new(
                        "olean_changed_since_discovery",
                        "public module header became invalid between discovery and decode",
                    )
                })?;
                if current != job.meta {
                    return Err(KernelError::new(
                        "olean_changed_since_discovery",
                        "public module metadata changed between discovery and decode",
                    ));
                }
                let actual_ph = ModulePartHashes {
                    pub_bytes: pub_bytes.len() as u64,
                    pub_hash: blake3_bytes(&pub_bytes),
                    has_server: false,
                    srv_bytes: 0,
                    srv_hash: [0u8; 32],
                    has_private: false,
                    priv_bytes: 0,
                    priv_hash: [0u8; 32],
                };
                if let Some(expected) = job.expected_hashes {
                    if actual_ph != expected {
                        return Err(KernelError::new(
                            "olean_changed_since_discovery",
                            "public module content hash changed between discovery and decode",
                        ));
                    }
                } else if let Some(ref sink) = inline_hashes {
                    sink.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(actual_ph);
                }
                if let Some(ref sha_sink) = sha256_digest_slots {
                    let batch = vec![LoadedInputDigest {
                        module: load_order_ref[idx].clone(),
                        kind: "olean",
                        ext: "olean",
                        bytes: pub_bytes.len() as u64,
                        sha256: sha256_hex(&pub_bytes),
                    }];
                    sha_sink.lock().unwrap_or_else(|e| e.into_inner())[idx] = batch;
                }
                let len = pub_bytes.len() as u64;
                let mut local = GlobalArena::new_uninterned();
                let (stats, demoted) = load_olean_into_arena_with_options(
                    &pub_bytes,
                    &mut local,
                    scratch,
                    job.skip_theorems,
                )?;
                drop(pub_bytes);
                return Ok(DecodedShard {
                    arena: local,
                    bytes: len,
                    constants: stats.constants,
                    upgrades: 0,
                    has_private: false,
                    demoted_theorems: demoted,
                });
            }

            let private = read_sibling_bytes_matching_identity(
                &job.path,
                "olean.private",
                job.sidecar.private_id,
            )?;
            let server = read_sibling_bytes_matching_identity(
                &job.path,
                "olean.server",
                job.sidecar.server_id,
            )?;
            if private.is_some() != job.sidecar.has_private
                || server.is_some() != job.sidecar.has_server
                || private.as_ref().map_or(0, |b| b.len() as u64) != job.sidecar.private_bytes
                || server.as_ref().map_or(0, |b| b.len() as u64) != job.sidecar.server_bytes
            {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "module sidecar set, size, or file identity changed between discovery and decode",
                ));
            }
            let current = if let Some(priv_bytes) = private.as_deref() {
                metadata_with_private(
                    &pub_bytes,
                    Some((Cursor::new(priv_bytes), priv_bytes.len() as u64)),
                    || {
                        Ok(server
                            .as_deref()
                            .map(|b| (Cursor::new(b), b.len() as u64)))
                    },
                )
            } else if let Some(srv_bytes) = server.as_deref() {
                metadata_with_private(
                    &pub_bytes,
                    Some((Cursor::new(srv_bytes), srv_bytes.len() as u64)),
                    || Ok(None),
                )
            } else {
                metadata_with_private::<Cursor<&[u8]>>(&pub_bytes, None, || Ok(None))
            }
            .map_err(|_| {
                KernelError::new(
                    "olean_changed_since_discovery",
                    "module sidecar header became unreadable or drifted between discovery and decode",
                )
            })?;
            if current != job.meta {
                return Err(KernelError::new(
                    "olean_changed_since_discovery",
                    "module sidecar metadata changed between discovery and decode",
                ));
            }

            let actual_ph = ModulePartHashes {
                pub_bytes: pub_bytes.len() as u64,
                pub_hash: blake3_bytes(&pub_bytes),
                has_server: server.is_some(),
                srv_bytes: server.as_ref().map_or(0, |b| b.len() as u64),
                srv_hash: server.as_deref().map(blake3_bytes).unwrap_or([0u8; 32]),
                has_private: private.is_some(),
                priv_bytes: private.as_ref().map_or(0, |b| b.len() as u64),
                priv_hash: private.as_deref().map(blake3_bytes).unwrap_or([0u8; 32]),
            };
            if let Some(expected) = job.expected_hashes {
                if actual_ph != expected {
                    return Err(KernelError::new(
                        "olean_changed_since_discovery",
                        "module or sidecar content hash changed between discovery and decode",
                    ));
                }
            } else if let Some(ref sink) = inline_hashes {
                sink.lock().unwrap_or_else(|e| e.into_inner())[idx] = Some(actual_ph);
            }
            if let Some(ref sha_sink) = sha256_digest_slots {
                let mut batch = Vec::with_capacity(3);
                batch.push(LoadedInputDigest {
                    module: load_order_ref[idx].clone(),
                    kind: "olean",
                    ext: "olean",
                    bytes: pub_bytes.len() as u64,
                    sha256: sha256_hex(&pub_bytes),
                });
                if let Some(ref priv_bytes) = private {
                    batch.push(LoadedInputDigest {
                        module: load_order_ref[idx].clone(),
                        kind: "olean_private",
                        ext: "olean.private",
                        bytes: priv_bytes.len() as u64,
                        sha256: sha256_hex(priv_bytes),
                    });
                }
                if let Some(ref srv_bytes) = server {
                    batch.push(LoadedInputDigest {
                        module: load_order_ref[idx].clone(),
                        kind: "olean_server",
                        ext: "olean.server",
                        bytes: srv_bytes.len() as u64,
                        sha256: sha256_hex(srv_bytes),
                    });
                }
                sha_sink.lock().unwrap_or_else(|e| e.into_inner())[idx] = batch;
            }

            if let Some(private) = private {
                let (mut arena, constants, upgrades, demoted) = lower_private_parts_with_options(
                    &pub_bytes,
                    server.as_deref(),
                    &private,
                    scratch,
                    job.skip_theorems,
                )?;
                let total_bytes = (pub_bytes.len() as u64)
                    .saturating_add(private.len() as u64)
                    .saturating_add(server.as_ref().map_or(0, |v| v.len() as u64));
                drop(pub_bytes);
                drop(private);
                drop(server);
                crate::kernel::decl::topo_sort_olean_arena(&mut arena)?;
                Ok(DecodedShard {
                    arena,
                    constants,
                    upgrades,
                    has_private: true,
                    bytes: total_bytes,
                    demoted_theorems: demoted,
                })
            } else if let Some(server) = server {
                let (mut arena, constants, upgrades, demoted) = lower_private_parts_with_options(
                    &pub_bytes,
                    None,
                    &server,
                    scratch,
                    job.skip_theorems,
                )?;
                let total_bytes = (pub_bytes.len() as u64).saturating_add(server.len() as u64);
                drop(pub_bytes);
                drop(server);
                crate::kernel::decl::topo_sort_olean_arena(&mut arena)?;
                Ok(DecodedShard {
                    arena,
                    constants,
                    upgrades,
                    has_private: false,
                    bytes: total_bytes,
                    demoted_theorems: demoted,
                })
            } else {
                let total_bytes = pub_bytes.len() as u64;
                let mut arena = GlobalArena::new();
                let (stats, demoted) = load_olean_into_arena_with_options(
                    &pub_bytes,
                    &mut arena,
                    scratch,
                    job.skip_theorems,
                )?;
                drop(pub_bytes);
                crate::kernel::decl::topo_sort_olean_arena(&mut arena)?;
                Ok(DecodedShard {
                    arena,
                    constants: stats.constants,
                    upgrades: 0,
                    has_private: false,
                    bytes: total_bytes,
                    demoted_theorems: demoted,
                })
            }
        },
        |_has_private| {
            if public_only {
                let pb = usize::try_from(public_only_bytes).unwrap_or(usize::MAX);
                (
                    (pb / 512).min(4 << 20),
                    n.clamp(64, 4096),
                    (pb / 48).min(16 << 20),
                    (pb / 1600).min(2 << 20),
                )
            } else {
                estimate_closure_capacities_split(
                    n,
                    with_private_pub_bytes,
                    with_private_priv_bytes,
                    public_only_bytes,
                    prealloc_budget,
                )
            }
        },
    )?;

    if let Some(sink) = inline_hashes {
        let hashes = sink.into_inner().unwrap_or_else(|e| e.into_inner());
        for (i, h_opt) in hashes.into_iter().enumerate() {
            if plan.modules[i].part_hashes.is_none() {
                plan.modules[i].part_hashes = h_opt;
            }
        }
        plan.finalize_merkles();
    }
    if let (Some(out), Some(sha_sink)) = (digests_out, sha256_digest_slots) {
        let slots = sha_sink.into_inner().unwrap_or_else(|e| e.into_inner());
        for mut batch in slots {
            out.append(&mut batch);
        }
    }

    let loading_time = start.elapsed();

    // Build permutation-invariant `NameId -> owning module index` map BEFORE any topo sort.
    let mut decl_origin_by_name: FxHashMap<NameId, usize> =
        FxHashMap::with_capacity_and_hasher(merged.arena.decls.len(), Default::default());
    let total_decls = merged.arena.decls.len();
    for (oi, &(start_off, mod_idx)) in merged.decl_origins.iter().enumerate() {
        let end_off = merged
            .decl_origins
            .get(oi + 1)
            .map_or(total_decls, |&(next, _)| next as usize);
        for d in &merged.arena.decls[start_off as usize..end_off.min(total_decls)] {
            decl_origin_by_name.insert(d.name(), mod_idx);
        }
    }

    let summary = ModuleClosureSummary {
        modules: plan.load_order.len(),
        load_order: plan.load_order.clone(),
        total_bytes: merged.total_bytes,
        constants: merged.constants,
        unique_constants: merged.arena.num_decls(),
        expr_nodes: merged.arena.num_exprs(),
        cross_module_upgrades: merged.cross_module_upgrades,
        pre_sorted: !public_only,
        discovery_time: plan.discovery_time,
        loading_time,
        elapsed: plan.discovery_time + loading_time,
    };
    let has_unverified_extra_theorems = merged.has_non_ancestor_extra_theorems
        || merged.extra_theorem_origins.len() != merged.arena.extra_theorems.len()
        || merged
            .extra_theorem_origins
            .iter()
            .any(|orig| !orig.is_ancestor || is_dirty.get(orig.read_mod).copied().unwrap_or(true));
    let meta = IncrementalArenaMeta {
        decl_origin_by_name,
        decl_extra_owners: merged.decl_extra_owners,
        demoted_theorems: merged.demoted_theorems,
        dirty_decl_names: merged.dirty_decl_names,
        extra_theorem_origins: merged.extra_theorem_origins,
        needs_full_cached_theorems: merged.needs_full_cached_theorems,
        has_cross_module_axiom_collision: merged.has_cross_module_axiom_collision,
        has_non_ancestor_extra_theorems: merged.has_non_ancestor_extra_theorems,
        has_unverified_extra_theorems,
        cross_module_upgrades: merged.cross_module_upgrades,
    };
    Ok((merged.arena, summary, meta))
}

/// Compact per-module statistics and axiom/sorry attribution extracted before `GlobalArena`
/// consumption so verified certs can be emitted cleanly after kernel acceptance.
pub struct PendingCertBuildData {
    own_decls: Vec<u64>,
    own_safe_checked: Vec<u64>,
    own_inductive_blocks: Vec<u64>,
    own_unsafe_skipped: Vec<u64>,
    own_trust_axioms: Vec<u64>,
    direct_axioms: Vec<Vec<String>>,
    direct_sorry_decls: Vec<Vec<String>>,
    closure_extra_safe_checked: u64,
    closure_extra_sorry_decls: Vec<String>,
    exact_closure_axioms: Option<Vec<String>>,
    exact_closure_trust_axioms: Option<u64>,
    cross_module_upgrades: usize,
    has_non_ancestor_extra_theorems: bool,
    has_cross_module_axiom_collision: bool,
}

impl PendingCertBuildData {
    /// Total verified safe-checked declarations across the entire planned closure.
    pub fn total_safe_checked(&self) -> u64 {
        self.own_safe_checked
            .iter()
            .copied()
            .fold(self.closure_extra_safe_checked, u64::saturating_add)
    }
}

fn extra_theorem_mentions_sorry(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    decl: &Decl,
    sorry_names: &FxHashSet<NameId>,
) -> bool {
    let Decl::Theorem { ty, val, .. } = decl else {
        return false;
    };
    let mut visited = FxHashSet::default();
    let mut stack = Vec::with_capacity(16);
    if visited.insert(*ty) {
        stack.push(*ty);
    }
    if visited.insert(*val) {
        stack.push(*val);
    }
    let mut implicit_seen = ImplicitDepFlags::default();
    let mut hits_sorry = false;
    drain_expr_stack(
        arena,
        wk,
        &mut stack,
        &mut implicit_seen,
        |eid: ExprId| visited.insert(eid),
        |cname| {
            if sorry_names.contains(&cname) {
                hits_sorry = true;
            }
        },
    );
    hits_sorry
}

/// Extract per-module own declaration counts, axioms, and sorry declarations from `arena`
/// BEFORE consuming verification releases `arena` tables.
#[allow(clippy::too_many_arguments)]
pub fn extract_per_module_cert_data(
    arena: &GlobalArena,
    decl_origin_by_name: &FxHashMap<NameId, usize>,
    decl_extra_owners: Option<&FxHashMap<NameId, Vec<usize>>>,
    plan: &OleanCachePlan,
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_sorry_seeds: Option<&HashSet<String>>,
    cross_module_upgrades: usize,
    extra_theorem_origins: &[ExtraTheoremOrigin],
    lazy_extra_theorems_count: usize,
    has_non_ancestor_extra_theorems: bool,
    has_cross_module_axiom_collision: bool,
) -> PendingCertBuildData {
    let n = plan.modules.len();
    let policy = plan.key_cfg.policy;
    let mut own_decls = vec![0u64; n];
    let mut own_safe_checked = vec![0u64; n];
    let mut own_inductive_blocks = vec![0u64; n];
    let mut own_unsafe_skipped = vec![0u64; n];
    let mut own_trust_axioms = vec![0u64; n];
    let mut direct_axioms: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut direct_sorry: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];

    // Pre-seed cached modules with their verified own metadata so partial hits never lose
    // cached `direct_sorry_decls` or `own_safe_checked` (including cached extra theorems).
    for (i, cert_opt) in plan.cached_certs.iter().enumerate() {
        if plan.is_cached[i] {
            if let Some(c) = cert_opt {
                own_decls[i] = c.own_decls;
                own_safe_checked[i] = c.own_safe_checked;
                own_inductive_blocks[i] = c.own_inductive_blocks;
                own_unsafe_skipped[i] = c.own_unsafe_skipped;
                own_trust_axioms[i] = c.own_trust_axioms;
                for ax in &c.direct_axioms {
                    direct_axioms[i].insert(ax.clone());
                }
                for sd in &c.direct_sorry_decls {
                    direct_sorry[i].insert(sd.clone());
                }
            }
        }
    }

    // Build inductive-block membership mask so block safety matches `OwnedProgram::sync_decls`.
    let mut in_ind_block = vec![false; arena.decls.len()];
    for span in &arena.inductive_blocks {
        let start = span.types_start as usize;
        let end = (span.recs_end as usize).min(arena.decls.len());
        if start >= end {
            continue;
        }
        for slot in &mut in_ind_block[start..end] {
            *slot = true;
        }
        let owner = decl_origin_by_name
            .get(&arena.decls[start].name())
            .copied()
            .unwrap_or(0);
        if owner >= n || plan.is_cached[owner] {
            continue;
        }
        let block_len = (end - start) as u64;
        own_decls[owner] = own_decls[owner].saturating_add(block_len);
        let is_unsafe = arena.decls[start..end].iter().any(|d| match d {
            Decl::Inductive(i) => i.is_unsafe,
            Decl::Constructor(c) => c.is_unsafe,
            Decl::Recursor(r) => r.is_unsafe,
            Decl::Axiom { .. }
            | Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. } => false,
        });
        if is_unsafe && policy == CheckPolicy::OleanLibrary {
            own_unsafe_skipped[owner] = own_unsafe_skipped[owner].saturating_add(block_len);
        } else {
            own_inductive_blocks[owner] = own_inductive_blocks[owner].saturating_add(1);
            own_safe_checked[owner] = own_safe_checked[owner].saturating_add(block_len);
        }
    }

    for (idx, decl) in arena.decls.iter().enumerate() {
        if in_ind_block[idx] {
            continue;
        }
        let Some(&owner) = decl_origin_by_name.get(&decl.name()) else {
            continue;
        };
        if owner >= n || plan.is_cached[owner] {
            continue;
        }
        own_decls[owner] = own_decls[owner].saturating_add(1);
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        match decl {
            Decl::Axiom {
                name, is_unsafe, ..
            } => {
                if is_demoted {
                    own_safe_checked[owner] = own_safe_checked[owner].saturating_add(1);
                } else {
                    let formatted = arena.format_name(*name);
                    direct_axioms[owner].insert(formatted.clone());
                    if policy == CheckPolicy::OleanLibrary && is_compiler_trust_axiom(&formatted) {
                        own_trust_axioms[owner] = own_trust_axioms[owner].saturating_add(1);
                    }
                    if *is_unsafe && policy == CheckPolicy::OleanLibrary {
                        own_unsafe_skipped[owner] = own_unsafe_skipped[owner].saturating_add(1);
                    } else {
                        own_safe_checked[owner] = own_safe_checked[owner].saturating_add(1);
                    }
                }
            }
            Decl::Definition { safety, .. } => {
                if *safety == DefinitionSafety::Unsafe && policy == CheckPolicy::OleanLibrary {
                    own_unsafe_skipped[owner] = own_unsafe_skipped[owner].saturating_add(1);
                } else {
                    own_safe_checked[owner] = own_safe_checked[owner].saturating_add(1);
                }
            }
            Decl::Opaque { is_unsafe, .. } => {
                if *is_unsafe && policy == CheckPolicy::OleanLibrary {
                    own_unsafe_skipped[owner] = own_unsafe_skipped[owner].saturating_add(1);
                } else {
                    own_safe_checked[owner] = own_safe_checked[owner].saturating_add(1);
                }
            }
            Decl::Theorem { .. } | Decl::Quot { .. } => {
                own_safe_checked[owner] = own_safe_checked[owner].saturating_add(1);
            }
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {}
        }
    }

    let ancestors = plan.build_ancestors();
    let mut has_unsafe_extras = has_non_ancestor_extra_theorems;
    let mut closure_extra_safe_checked = 0u64;
    let mut extra_thm_names: FxHashSet<NameId> =
        FxHashSet::with_capacity_and_hasher(arena.extra_theorems.len(), Default::default());
    let prims = crate::parse::reexport::ImplicitPrimNames::from_arena(arena);
    let empty_extra_owners = FxHashMap::default();
    let extra_owners_ref = decl_extra_owners.unwrap_or(&empty_extra_owners);
    if !arena.extra_theorems.is_empty() {
        if extra_theorem_origins.len() != arena.extra_theorems.len() {
            has_unsafe_extras = true;
        }
        // Note: `own_decls` counts unique primary slots in `arena.decls` so closure `total`
        // matches `arena.decls.len()` exactly, whereas `own_safe_checked` counts every checked
        // `Decl` plus each attributed `extra_theorem` so closure `safe_checked` matches cold.
        for (ex_idx, ex) in arena.extra_theorems.iter().enumerate() {
            extra_thm_names.insert(ex.name());
            if let Some(orig) = extra_theorem_origins.get(ex_idx) {
                let safe_attribution = orig.read_mod < n
                    && crate::parse::reexport::decl_refs_within_ancestors(
                        arena,
                        &prims,
                        ex,
                        decl_origin_by_name,
                        extra_owners_ref,
                        &ancestors,
                        orig.read_mod,
                    );
                if safe_attribution {
                    if !plan.is_cached[orig.read_mod] {
                        own_safe_checked[orig.read_mod] =
                            own_safe_checked[orig.read_mod].saturating_add(1);
                    }
                } else {
                    has_unsafe_extras = true;
                    closure_extra_safe_checked = closure_extra_safe_checked.saturating_add(1);
                }
            } else {
                has_unsafe_extras = true;
                closure_extra_safe_checked = closure_extra_safe_checked.saturating_add(1);
            }
        }
    } else if !extra_theorem_origins.is_empty() || lazy_extra_theorems_count > 0 {
        // Cold `--lazy-proofs`: ephemeral wave `extra_theorems` were already rolled back, and
        // `lazy.rs` already checked `decl_refs_within_ancestors` for every sibling extra theorem
        // while materialized (setting `has_non_ancestor_extra_theorems` on any violation).
        for orig in extra_theorem_origins {
            if orig.read_mod < n {
                if !plan.is_cached[orig.read_mod] {
                    own_safe_checked[orig.read_mod] =
                        own_safe_checked[orig.read_mod].saturating_add(1);
                }
            } else {
                has_unsafe_extras = true;
                closure_extra_safe_checked = closure_extra_safe_checked.saturating_add(1);
            }
        }
        // Account for any rolled-back lazy extra theorems without per-module origins so
        // warm-hit `safe_checked` matches cold `--lazy-proofs` with zero drift.
        if lazy_extra_theorems_count > extra_theorem_origins.len() {
            has_unsafe_extras = true;
            closure_extra_safe_checked = closure_extra_safe_checked
                .saturating_add((lazy_extra_theorems_count - extra_theorem_origins.len()) as u64);
        }
    }

    // Compute exact sorry declarations across the entire arena (with cached sorry seeds) so
    // dirty modules' certs ALWAYS hold exact `sorry_declarations`, even when `--json` wasn't passed.
    let mut closure_extra_sorry: BTreeSet<String> = BTreeSet::new();
    let has_seeds = extra_sorry_seeds.is_some_and(|s| !s.is_empty());
    if has_seeds || crate::axiom_audit::arena_mentions_sorry_ax(arena, lazy_axioms) {
        let mut map: FxHashMap<NameId, Vec<usize>> =
            FxHashMap::with_capacity_and_hasher(arena.decls.len(), Default::default());
        for (idx, d) in arena.decls.iter().enumerate() {
            map.entry(d.name()).or_default().push(idx);
        }
        let all_roots: Vec<usize> = (0..arena.decls.len()).collect();
        let all_sorries = collect_sorry_declarations_with_lazy_and_seeds(
            arena,
            &map,
            &all_roots,
            lazy_axioms,
            &[],
            extra_sorry_seeds,
        );
        if !all_sorries.is_empty() {
            if arena.extra_theorems.is_empty() && !extra_theorem_origins.is_empty() {
                // Cold `--lazy-proofs` with rolled-back `extra_theorems` AND active sorries:
                // fail closed so no sorry from a rolled-back extra theorem can pollute an
                // innocent upstream module cert.
                has_unsafe_extras = true;
            }
            let mut sorry_set: HashSet<&str> = HashSet::with_capacity(all_sorries.len());
            for s in &all_sorries {
                sorry_set.insert(s.as_str());
            }

            // When `arena.extra_theorems` intersects `all_sorries`, compute `primary_sorries`
            // without `arena.extra_theorems` so any sorry introduced ONLY by a descendant's
            // re-exported `extra_theorem` is attributed strictly to `orig.read_mod` and NEVER
            // pollutes the innocent upstream `first_mod`!
            let extra_intersects_sorry = !extra_thm_names.is_empty()
                && extra_thm_names
                    .iter()
                    .any(|&nm| sorry_set.contains(arena.format_name(nm).as_str()));
            let primary_sorry_set: Option<HashSet<String>> = if extra_intersects_sorry {
                Some(
                    collect_sorry_declarations_with_lazy_and_seeds_opt_extras(
                        arena,
                        &map,
                        &all_roots,
                        lazy_axioms,
                        &[],
                        extra_sorry_seeds,
                        false,
                    )
                    .into_iter()
                    .collect(),
                )
            } else {
                None
            };

            let mut attributed_sorry: HashSet<String> = HashSet::with_capacity(all_sorries.len());
            let mut sorry_extra_mods: Vec<usize> = Vec::new();
            if extra_intersects_sorry {
                let wk = &prims.wk;
                // Two-pass attribution prevents upstream `extra_theorem` sorry pollution
                // (e.g. `Base(A, B) -> Mid(B := A) -> Top(A := sorryAx)`):
                // - Pass 1 only matches `primary_sorry_name_ids` (`primary_sorry_set ∪ {sorryAx}`),
                //   identifying the exact modules (`sorry_extra_mods`) that genuinely introduce
                //   sorry via an ancestor `extra_theorem`.
                // - Pass 2 handles remaining sorry ancestor `extra_theorem`s that only depend
                //   transitively on another `extra_theorem`'s sorry (`all_sorry_name_ids`),
                //   attributing directly to `orig.read_mod` ONLY if `orig.read_mod` transitively
                //   imports EVERY module in `sorry_extra_mods`; otherwise routing to
                //   `closure_extra_sorry` (which forces `emit_all_dirty = false`).
                let mut primary_sorry_name_ids: FxHashSet<NameId> = FxHashSet::default();
                let mut all_sorry_name_ids: FxHashSet<NameId> = FxHashSet::default();
                for (idx, d) in arena.decls.iter().enumerate() {
                    let is_demoted =
                        lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
                    let formatted = arena.format_name(d.name());
                    let is_sorry_ax =
                        !is_demoted && matches!(d, Decl::Axiom { .. }) && formatted == "sorryAx";
                    let is_primary_sorry = is_sorry_ax
                        || primary_sorry_set.as_ref().map_or_else(
                            || sorry_set.contains(formatted.as_str()),
                            |ps| ps.contains(&formatted),
                        );
                    if is_primary_sorry {
                        primary_sorry_name_ids.insert(d.name());
                        all_sorry_name_ids.insert(d.name());
                    } else if sorry_set.contains(formatted.as_str()) {
                        all_sorry_name_ids.insert(d.name());
                    }
                }
                let mut handled_extra = vec![false; arena.extra_theorems.len()];
                // Pass 1: Direct primary / `sorryAx`-introducing `extra_theorems`.
                for (ex_idx, ex) in arena.extra_theorems.iter().enumerate() {
                    let formatted = arena.format_name(ex.name());
                    if !sorry_set.contains(formatted.as_str()) {
                        continue;
                    }
                    // Any non-ancestor (sibling) extra theorem whose name is sorry-tainted
                    // on EITHER side disables per-module intermediate certs (P1-3 soundness).
                    if extra_theorem_origins
                        .get(ex_idx)
                        .is_none_or(|orig| !orig.is_ancestor)
                    {
                        has_unsafe_extras = true;
                        closure_extra_sorry.insert(formatted);
                        handled_extra[ex_idx] = true;
                        continue;
                    }
                    if !extra_theorem_mentions_sorry(arena, wk, ex, &primary_sorry_name_ids) {
                        continue;
                    }
                    handled_extra[ex_idx] = true;
                    if let Some(orig) = extra_theorem_origins.get(ex_idx) {
                        if orig.is_ancestor && orig.read_mod < n {
                            if !sorry_extra_mods.contains(&orig.read_mod) {
                                sorry_extra_mods.push(orig.read_mod);
                            }
                            if plan.is_cached[orig.read_mod] {
                                let already_cached =
                                    plan.cached_certs[orig.read_mod].as_ref().is_some_and(|c| {
                                        c.transitive_sorry_decls.binary_search(&formatted).is_ok()
                                            || c.transitive_sorry_decls
                                                .iter()
                                                .any(|s| s == &formatted)
                                    });
                                if already_cached {
                                    attributed_sorry.insert(formatted);
                                } else {
                                    closure_extra_sorry.insert(formatted);
                                }
                            } else {
                                direct_sorry[orig.read_mod].insert(formatted.clone());
                                attributed_sorry.insert(formatted);
                            }
                            continue;
                        }
                    }
                    closure_extra_sorry.insert(formatted);
                }
                // Pass 2: Ancestor `extra_theorems` transitively tainted by another
                // `extra_theorem`'s sorry.
                for (ex_idx, ex) in arena.extra_theorems.iter().enumerate() {
                    if handled_extra[ex_idx] {
                        continue;
                    }
                    let formatted = arena.format_name(ex.name());
                    if !sorry_set.contains(formatted.as_str()) {
                        continue;
                    }
                    if !extra_theorem_mentions_sorry(arena, wk, ex, &all_sorry_name_ids) {
                        continue;
                    }
                    if let Some(orig) = extra_theorem_origins.get(ex_idx) {
                        let imports_all_sorry_extras = orig.is_ancestor
                            && orig.read_mod < n
                            && !sorry_extra_mods.is_empty()
                            && sorry_extra_mods
                                .iter()
                                .all(|&m| ancestors.is_ancestor(m, orig.read_mod));
                        if imports_all_sorry_extras {
                            if plan.is_cached[orig.read_mod] {
                                let already_cached =
                                    plan.cached_certs[orig.read_mod].as_ref().is_some_and(|c| {
                                        c.transitive_sorry_decls.binary_search(&formatted).is_ok()
                                            || c.transitive_sorry_decls
                                                .iter()
                                                .any(|s| s == &formatted)
                                    });
                                if already_cached {
                                    attributed_sorry.insert(formatted);
                                } else {
                                    closure_extra_sorry.insert(formatted);
                                }
                            } else {
                                direct_sorry[orig.read_mod].insert(formatted.clone());
                                attributed_sorry.insert(formatted);
                            }
                            continue;
                        }
                    }
                    closure_extra_sorry.insert(formatted);
                }
            }

            for decl in &arena.decls {
                let formatted = arena.format_name(decl.name());
                if !sorry_set.contains(formatted.as_str()) {
                    continue;
                }
                let extra_only_sorry = primary_sorry_set
                    .as_ref()
                    .is_some_and(|ps| !ps.contains(&formatted));
                if extra_only_sorry && extra_thm_names.contains(&decl.name()) {
                    // Sorry originated strictly in a re-exported `extra_theorem` (already
                    // attributed to `orig.read_mod` or `closure_extra_sorry` above); do NOT
                    // pollute innocent upstream `first_mod`.
                    continue;
                }
                let Some(&owner) = decl_origin_by_name.get(&decl.name()) else {
                    closure_extra_sorry.insert(formatted);
                    continue;
                };
                if extra_only_sorry {
                    // Any transitive dependent tainted ONLY because a downstream/sibling
                    // `extra_theorem` introduced `sorryAx` MUST NOT pollute an innocent
                    // upstream or sibling module cert (e.g., `Base.base_uses_eq := eq_def`).
                    // Only attribute directly to `owner` when `owner` transitively imports
                    // EVERY module that introduced a sorry `extra_theorem`; otherwise route
                    // to `closure_extra_sorry` (which forces `emit_all_dirty = false`).
                    let owner_imports_all_sorry_extras = owner < n
                        && !sorry_extra_mods.is_empty()
                        && sorry_extra_mods
                            .iter()
                            .all(|&m| ancestors.is_ancestor(m, owner));
                    if !owner_imports_all_sorry_extras {
                        closure_extra_sorry.insert(formatted);
                        continue;
                    }
                }
                let already_cached_sorry = owner < n
                    && plan.is_cached[owner]
                    && plan.cached_certs[owner].as_ref().is_some_and(|c| {
                        c.transitive_sorry_decls.binary_search(&formatted).is_ok()
                            || c.transitive_sorry_decls.iter().any(|s| s == &formatted)
                    });
                if already_cached_sorry {
                    attributed_sorry.insert(formatted);
                    continue;
                }
                if owner >= n || plan.is_cached[owner] {
                    closure_extra_sorry.insert(formatted);
                    continue;
                }
                direct_sorry[owner].insert(formatted.clone());
                attributed_sorry.insert(formatted);
            }
            for s in all_sorries {
                if !attributed_sorry.contains(&s) {
                    closure_extra_sorry.insert(s);
                }
            }
        }
    }

    // Soundness guard (P0-1): before allowing standalone intermediate `.cert` emission
    // (`emit_all_dirty = true`) on a multi-module non-lazy closure, verify that EVERY dirty
    // module's declarations only reference constants owned within `ancestors[owner]` (defeating
    // cross-sibling / backward axiom & constant laundering into standalone intermediate certs).
    // Cold `--lazy-proofs` (`decl_extra_owners.is_none()`) performs this full check over both
    // materialized wave theorem bodies (before rollback) and surviving durable decls in `lazy.rs`.
    if n > 1
        && decl_extra_owners.is_some()
        && !has_unsafe_extras
        && !plan.key_cfg.verify_builtins
        && cross_module_upgrades == 0
        && !has_cross_module_axiom_collision
        && closure_extra_sorry.is_empty()
    {
        let mut distinct_extra_body_owners: FxHashSet<(NameId, usize)> =
            FxHashSet::with_capacity_and_hasher(arena.extra_theorems.len(), Default::default());
        for (ex_idx, ex) in arena.extra_theorems.iter().enumerate() {
            if let Some(orig) = extra_theorem_origins.get(ex_idx) {
                distinct_extra_body_owners.insert((ex.name(), orig.read_mod));
            }
        }
        let mut dirty_decls_by_owner: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut missing_owner = false;
        for (idx, decl) in arena.decls.iter().enumerate() {
            if let Some(&owner) = decl_origin_by_name.get(&decl.name()) {
                if owner >= n {
                    missing_owner = true;
                    break;
                }
                if !plan.is_cached[owner] {
                    dirty_decls_by_owner[owner].push(idx);
                }
            } else {
                missing_owner = true;
                break;
            }
            if let Some(extra_mods) = extra_owners_ref.get(&decl.name()) {
                for &em in extra_mods {
                    if em >= n {
                        missing_owner = true;
                        break;
                    }
                    // Skip modules whose distinct proof body lives in `arena.extra_theorems`
                    // (already verified against `ancestors[em]` above); check `arena.decls[idx]`
                    // against `em` iff `em` declared an identical (`subsumes`) proof body.
                    if !plan.is_cached[em]
                        && !distinct_extra_body_owners.contains(&(decl.name(), em))
                    {
                        dirty_decls_by_owner[em].push(idx);
                    }
                }
                if missing_owner {
                    break;
                }
            }
        }
        if missing_owner {
            has_unsafe_extras = true;
        } else {
            let mut visited = crate::parse::reexport::SparseExprVisited::default();
            'dirty_owner_loop: for (owner_mod, slots) in dirty_decls_by_owner.iter().enumerate() {
                if slots.is_empty() {
                    continue;
                }
                visited.clear();
                for &slot in slots {
                    if !crate::parse::reexport::decl_refs_within_ancestors_with_visited(
                        arena,
                        &prims,
                        &arena.decls[slot],
                        decl_origin_by_name,
                        extra_owners_ref,
                        &ancestors,
                        owner_mod,
                        &mut visited,
                    ) {
                        has_unsafe_extras = true;
                        break 'dirty_owner_loop;
                    }
                }
            }
        }
    }

    // When cross-module axiom upgrades or axiom collisions occurred, cached modules'
    // pre-seeded `direct_axioms` / `own_trust_axioms` may retain axioms that were upgraded
    // to theorems in the merged closure. Compute the root/closure's exact transitive axiom
    // set and trust-axiom count directly from the merged `arena` (respecting `lazy_axioms`)
    // so warm hits never falsely reject due to phantom upgraded axioms.
    let (exact_closure_axioms, exact_closure_trust_axioms) = if cross_module_upgrades > 0
        || has_cross_module_axiom_collision
    {
        let mut merged_ax: BTreeSet<String> = BTreeSet::new();
        let mut merged_trust = 0u64;
        for (idx, decl) in arena.decls.iter().enumerate() {
            let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
            if is_demoted {
                continue;
            }
            if let Decl::Axiom { name, .. } = decl {
                let formatted = arena.format_name(*name);
                merged_ax.insert(formatted.clone());
                if policy == CheckPolicy::OleanLibrary && is_compiler_trust_axiom(&formatted) {
                    merged_trust = merged_trust.saturating_add(1);
                }
            }
        }
        (Some(merged_ax.into_iter().collect()), Some(merged_trust))
    } else {
        (None, None)
    };

    PendingCertBuildData {
        own_decls,
        own_safe_checked,
        own_inductive_blocks,
        own_unsafe_skipped,
        own_trust_axioms,
        direct_axioms: direct_axioms
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect(),
        direct_sorry_decls: direct_sorry
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect(),
        closure_extra_safe_checked,
        closure_extra_sorry_decls: closure_extra_sorry.into_iter().collect(),
        exact_closure_axioms,
        exact_closure_trust_axioms,
        cross_module_upgrades,
        has_non_ancestor_extra_theorems: has_unsafe_extras,
        has_cross_module_axiom_collision,
    }
}

/// Construct verified `OleanModuleCert` entries for all newly verified dirty modules (plus
/// multi-root closure cert when applicable) using exact DAG ancestor bitsets (zero diamond
/// double-counting!). Must be invoked strictly AFTER verification returns `Accepted`.
pub fn build_certs_to_write(
    plan: &OleanCachePlan,
    data: &PendingCertBuildData,
) -> Vec<OleanModuleCert> {
    let n = plan.modules.len();
    if n == 0 || plan.merkles.len() != n {
        return Vec::new();
    }

    let mut idx_by_name: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(n, Default::default());
    for (i, name) in plan.load_order.iter().enumerate() {
        idx_by_name.insert(name.as_str(), i);
    }

    // Exact topological ancestor bitset per module: `ancestors[i]` has bit `k` set iff module `k`
    // is in `closure(i)` (including `i` itself). Eliminates all diamond double-counting in O(N^2/64).
    // Intern all distinct axiom and sorry names into dense bitsets so DAG union across thousands
    // of import edges performs bitwise ORs instead of repeated String cloning.
    let mut ax_pool: Vec<String> = Vec::new();
    let mut ax_to_id: FxHashMap<&str, usize> = FxHashMap::default();
    for list in &data.direct_axioms {
        for ax in list {
            if !ax_to_id.contains_key(ax.as_str()) {
                let id = ax_pool.len();
                ax_pool.push(ax.clone());
                ax_to_id.insert(ax.as_str(), id);
            }
        }
    }
    ax_pool.sort();
    ax_to_id.clear();
    for (id, ax) in ax_pool.iter().enumerate() {
        ax_to_id.insert(ax.as_str(), id);
    }

    let mut sd_pool: Vec<String> = Vec::new();
    let mut sd_to_id: FxHashMap<&str, usize> = FxHashMap::default();
    for list in &data.direct_sorry_decls {
        for sd in list {
            if !sd_to_id.contains_key(sd.as_str()) {
                let id = sd_pool.len();
                sd_pool.push(sd.clone());
                sd_to_id.insert(sd.as_str(), id);
            }
        }
    }
    // Include cached modules' full `transitive_sorry_decls` so sorries carried only in a
    // cached module's `transitive_sorry_decls` (e.g. from `closure_extra_sorry_decls` with
    // empty `direct_sorry_decls`) propagate monotonically across arbitrarily deep chains.
    for (i, cert_opt) in plan.cached_certs.iter().enumerate() {
        if plan.is_cached[i] {
            if let Some(c) = cert_opt {
                for sd in &c.transitive_sorry_decls {
                    if !sd_to_id.contains_key(sd.as_str()) {
                        let id = sd_pool.len();
                        sd_pool.push(sd.clone());
                        sd_to_id.insert(sd.as_str(), id);
                    }
                }
            }
        }
    }
    sd_pool.sort();
    sd_to_id.clear();
    for (id, sd) in sd_pool.iter().enumerate() {
        sd_to_id.insert(sd.as_str(), id);
    }

    let ancestors = plan.build_ancestors();
    let ax_words = ax_pool.len().div_ceil(64);
    let sd_words = sd_pool.len().div_ceil(64);
    let mut ax_bits: Vec<Vec<u64>> = vec![vec![0u64; ax_words]; n];
    let mut sd_bits: Vec<Vec<u64>> = vec![vec![0u64; sd_words]; n];

    for i in 0..n {
        for ax in &data.direct_axioms[i] {
            if let Some(&id) = ax_to_id.get(ax.as_str()) {
                ax_bits[i][id >> 6] |= 1u64 << (id & 63);
            }
        }
        for sd in &data.direct_sorry_decls[i] {
            if let Some(&id) = sd_to_id.get(sd.as_str()) {
                sd_bits[i][id >> 6] |= 1u64 << (id & 63);
            }
        }
        if plan.is_cached[i] {
            if let Some(c) = &plan.cached_certs[i] {
                for sd in &c.transitive_sorry_decls {
                    if let Some(&id) = sd_to_id.get(sd.as_str()) {
                        sd_bits[i][id >> 6] |= 1u64 << (id & 63);
                    }
                }
            }
        }
        for imp in &plan.modules[i].meta.imports {
            let Some(&j) = idx_by_name.get(imp.as_str()) else {
                continue;
            };
            debug_assert!(j < i, "load_order must be topological postorder");
            if j >= i {
                continue;
            }
            if ax_words > 0 {
                let (left, right) = ax_bits.split_at_mut(i);
                for w in 0..ax_words {
                    right[0][w] |= left[j][w];
                }
            }
            if sd_words > 0 {
                let (left, right) = sd_bits.split_at_mut(i);
                for w in 0..sd_words {
                    right[0][w] |= left[j][w];
                }
            }
        }
    }

    let materialize_bits = |bits: &[u64], pool: &[String]| -> Vec<String> {
        let mut out = Vec::new();
        for (w, &word) in bits.iter().enumerate() {
            let mut m = word;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let id = (w << 6) + tz;
                if let Some(s) = pool.get(id) {
                    out.push(s.clone());
                }
                m &= m - 1;
            }
        }
        out
    };

    let mut unique_roots = plan.root_modules.clone();
    unique_roots.sort();
    unique_roots.dedup();
    let single_root_idx = if unique_roots.len() == 1 {
        idx_by_name.get(unique_roots[0].as_str()).copied()
    } else {
        None
    };

    let mut certs = Vec::new();
    // Soundness guards:
    // - Under `--verify-builtins`, builtin completeness (e.g. `Quot` paired with `Eq` /
    //   `Quot.{mk,lift,ind}`) is checked only on the full root closure, never on individual
    //   intermediate modules, so never emit standalone intermediate certs that could accept a
    //   partial split-module closure later!
    // - If any cross-module axiom-to-theorem upgrade, unsafe extra theorem, cross-module axiom
    //   collision, or unattributed sorry occurred, only emit certs for the verified root(s).
    let emit_all_dirty = !plan.key_cfg.verify_builtins
        && data.cross_module_upgrades == 0
        && !data.has_non_ancestor_extra_theorems
        && !data.has_cross_module_axiom_collision
        && data.closure_extra_sorry_decls.is_empty();

    for i in 0..n {
        if plan.is_cached[i] {
            continue;
        }
        if !emit_all_dirty && Some(i) != single_root_idx {
            continue;
        }
        let mut c_decls = 0u64;
        let mut c_safe = 0u64;
        let mut c_inds = 0u64;
        let mut c_unsafe = 0u64;
        let mut c_trust = 0u64;
        let mut c_bytes = 0u64;
        let mut c_mods = 0u64;
        for (w, &bits) in ancestors.row(i).iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let tz = m.trailing_zeros() as usize;
                let k = (w << 6) + tz;
                c_decls = c_decls.saturating_add(data.own_decls[k]);
                c_safe = c_safe.saturating_add(data.own_safe_checked[k]);
                c_inds = c_inds.saturating_add(data.own_inductive_blocks[k]);
                c_unsafe = c_unsafe.saturating_add(data.own_unsafe_skipped[k]);
                c_trust = c_trust.saturating_add(data.own_trust_axioms[k]);
                c_bytes = c_bytes.saturating_add(plan.modules[k].total_bytes);
                c_mods = c_mods.saturating_add(1);
                m &= m - 1;
            }
        }
        let mut trans_sorry = materialize_bits(&sd_bits[i], &sd_pool);
        let mut trans_axioms = materialize_bits(&ax_bits[i], &ax_pool);
        if Some(i) == single_root_idx {
            c_safe = c_safe.saturating_add(data.closure_extra_safe_checked);
            if let Some(ref exact_ax) = data.exact_closure_axioms {
                trans_axioms = exact_ax.clone();
            }
            if let Some(exact_trust) = data.exact_closure_trust_axioms {
                c_trust = exact_trust;
            }
            if !data.closure_extra_sorry_decls.is_empty() {
                let mut merged_sd: BTreeSet<String> = trans_sorry.into_iter().collect();
                for sd in &data.closure_extra_sorry_decls {
                    merged_sd.insert(sd.clone());
                }
                trans_sorry = merged_sd.into_iter().collect();
            }
        }
        certs.push(OleanModuleCert {
            is_closure: false,
            merkle_digest: plan.merkles[i],
            module_name: plan.load_order[i].clone(),
            key_cfg: plan.key_cfg,
            own_decls: data.own_decls[i],
            own_safe_checked: data.own_safe_checked[i],
            own_inductive_blocks: data.own_inductive_blocks[i],
            own_unsafe_skipped: data.own_unsafe_skipped[i],
            own_trust_axioms: data.own_trust_axioms[i],
            closure_decls: c_decls,
            closure_safe_checked: c_safe,
            closure_inductive_blocks: c_inds,
            closure_unsafe_skipped: c_unsafe,
            closure_trust_axioms: c_trust,
            closure_total_bytes: c_bytes,
            closure_modules: c_mods,
            direct_axioms: data.direct_axioms[i].clone(),
            transitive_axioms: trans_axioms,
            direct_sorry_decls: data.direct_sorry_decls[i].clone(),
            transitive_sorry_decls: trans_sorry,
        });
    }

    if let Some(c_merkle) = plan.closure_merkle {
        if plan.closure_cert.is_none() || plan.misses > 0 {
            let mut all_ax = BTreeSet::new();
            let mut all_sd = BTreeSet::new();
            let mut c_decls = 0u64;
            let mut c_safe = data.closure_extra_safe_checked;
            let mut c_inds = 0u64;
            let mut c_unsafe = 0u64;
            let mut c_trust = 0u64;
            for k in 0..n {
                c_decls = c_decls.saturating_add(data.own_decls[k]);
                c_safe = c_safe.saturating_add(data.own_safe_checked[k]);
                c_inds = c_inds.saturating_add(data.own_inductive_blocks[k]);
                c_unsafe = c_unsafe.saturating_add(data.own_unsafe_skipped[k]);
                c_trust = c_trust.saturating_add(data.own_trust_axioms[k]);
                for ax in &data.direct_axioms[k] {
                    all_ax.insert(ax.clone());
                }
                for sd in &data.direct_sorry_decls[k] {
                    all_sd.insert(sd.clone());
                }
                if plan.is_cached[k] {
                    if let Some(c) = &plan.cached_certs[k] {
                        for sd in &c.transitive_sorry_decls {
                            all_sd.insert(sd.clone());
                        }
                    }
                }
            }
            for sd in &data.closure_extra_sorry_decls {
                all_sd.insert(sd.clone());
            }
            let closure_axioms = match data.exact_closure_axioms {
                Some(ref exact_ax) => exact_ax.clone(),
                None => all_ax.into_iter().collect(),
            };
            if let Some(exact_trust) = data.exact_closure_trust_axioms {
                c_trust = exact_trust;
            }
            certs.push(OleanModuleCert {
                is_closure: true,
                merkle_digest: c_merkle,
                module_name: plan.canonical_closure_name(),
                key_cfg: plan.key_cfg,
                own_decls: 0,
                own_safe_checked: 0,
                own_inductive_blocks: 0,
                own_unsafe_skipped: 0,
                own_trust_axioms: 0,
                closure_decls: c_decls,
                closure_safe_checked: c_safe,
                closure_inductive_blocks: c_inds,
                closure_unsafe_skipped: c_unsafe,
                closure_trust_axioms: c_trust,
                closure_total_bytes: plan.total_bytes,
                closure_modules: n as u64,
                direct_axioms: Vec::new(),
                transitive_axioms: closure_axioms,
                direct_sorry_decls: Vec::new(),
                transitive_sorry_decls: all_sd.into_iter().collect(),
            });
        }
    }

    certs
}

/// Populate `plan.modules[i].part_hashes` from collected per-module BLAKE3 part hashes (used by
/// cold `--lazy-proofs --olean-cache <DIR>` so streaming wave runs emit verified v2 Merkle certs).
/// Strictly verifies that `lazy_load_order`, per-module `lazy_module_imports`, exact file sizes,
/// sidecar presence, and module uniqueness (rejecting duplicate module entries fail-closed) all
/// match `plan` without partially mutating `plan`.
pub fn populate_plan_part_hashes(
    plan: &mut OleanCachePlan,
    parts: &[(String, ModulePartHashes)],
    lazy_load_order: &[String],
    lazy_module_imports: &[Vec<String>],
) -> bool {
    if lazy_load_order != plan.load_order.as_slice()
        || lazy_module_imports.len() != plan.modules.len()
        || parts.len() != plan.modules.len()
    {
        return false;
    }
    for (m, lazy_imps) in plan.modules.iter().zip(lazy_module_imports.iter()) {
        if m.meta.imports.as_slice() != lazy_imps.as_slice() {
            return false;
        }
    }
    let mut by_mod: FxHashMap<&str, ModulePartHashes> =
        FxHashMap::with_capacity_and_hasher(parts.len(), Default::default());
    for (name, ph) in parts {
        if by_mod.insert(name.as_str(), *ph).is_some() {
            return false;
        }
    }
    if by_mod.len() != plan.modules.len() {
        return false;
    }
    for m in &plan.modules {
        let Some(&ph) = by_mod.get(m.name.as_str()) else {
            return false;
        };
        if ph.pub_bytes != m.sidecar.public_bytes
            || ph.has_private != m.sidecar.has_private
            || ph.has_server != m.sidecar.has_server
            || ph.priv_bytes != m.sidecar.private_bytes
            || ph.srv_bytes != m.sidecar.server_bytes
            || (!ph.has_private && ph.priv_hash != [0u8; 32])
            || (!ph.has_server && ph.srv_hash != [0u8; 32])
        {
            return false;
        }
    }
    for m in &mut plan.modules {
        m.part_hashes = by_mod.get(m.name.as_str()).copied();
    }
    plan.finalize_merkles();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cfg() -> OleanCacheKeyConfig {
        OleanCacheKeyConfig {
            policy: CheckPolicy::OleanLibrary,
            public_only: false,
            verify_builtins: false,
            strict_toolchain: true,
            verify_cache_rate: 0,
            kernel_feature_profile: crate::kernel::KERNEL_FEATURE_PROFILE,
            builtins_audit_compiled: cfg!(feature = "builtins-audit"),
        }
    }

    fn sample_parts() -> ModulePartHashes {
        ModulePartHashes {
            pub_bytes: 1234,
            pub_hash: blake3_bytes(b"public olean"),
            has_server: true,
            srv_bytes: 56,
            srv_hash: blake3_bytes(b"server olean"),
            has_private: true,
            priv_bytes: 789,
            priv_hash: blake3_bytes(b"private olean"),
        }
    }

    #[test]
    fn merkle_changes_on_any_policy_part_or_upstream_bit_flip() {
        let cfg = sample_cfg();
        let p = sample_parts();
        let imp_a = blake3_bytes(b"impA");
        let imp_b = blake3_bytes(b"impB");

        let base = compute_module_merkle(cfg, "My.Mod", &p, &[("A", imp_a), ("B", imp_b)]);
        // Import order canonicalization:
        let reordered = compute_module_merkle(cfg, "My.Mod", &p, &[("B", imp_b), ("A", imp_a)]);
        assert_eq!(base, reordered);

        // Policy bit flip:
        let mut strict_cfg = cfg;
        strict_cfg.policy = CheckPolicy::StrictArena;
        assert_ne!(
            base,
            compute_module_merkle(strict_cfg, "My.Mod", &p, &[("A", imp_a), ("B", imp_b)])
        );

        // verify_builtins bit flip:
        let mut vb_cfg = cfg;
        vb_cfg.verify_builtins = true;
        assert_ne!(
            base,
            compute_module_merkle(vb_cfg, "My.Mod", &p, &[("A", imp_a), ("B", imp_b)])
        );

        // public_only bit flip:
        let mut po_cfg = cfg;
        po_cfg.public_only = true;
        assert_ne!(
            base,
            compute_module_merkle(po_cfg, "My.Mod", &p, &[("A", imp_a), ("B", imp_b)])
        );

        // 1-bit flip in private sidecar:
        let mut p2 = p;
        p2.priv_hash[0] ^= 1;
        assert_ne!(
            base,
            compute_module_merkle(cfg, "My.Mod", &p2, &[("A", imp_a), ("B", imp_b)])
        );

        // 1-bit flip in server sidecar:
        let mut p3 = p;
        p3.srv_hash[31] ^= 0x80;
        assert_ne!(
            base,
            compute_module_merkle(cfg, "My.Mod", &p3, &[("A", imp_a), ("B", imp_b)])
        );

        // 1-bit flip in upstream import digest:
        let mut imp_a2 = imp_a;
        imp_a2[15] ^= 1;
        assert_ne!(
            base,
            compute_module_merkle(cfg, "My.Mod", &p, &[("A", imp_a2), ("B", imp_b)])
        );

        // Module rename:
        assert_ne!(
            base,
            compute_module_merkle(cfg, "My.Mod2", &p, &[("A", imp_a), ("B", imp_b)])
        );

        // P0-4: Binary fingerprint is non-zero & deterministic, and changing compiled feature
        // profile (e.g. minimal-tcb vs Ring 1 or builtins-audit) changes BOTH module & closure keys!
        let fp1 = cache_binary_fingerprint_blake3().expect("running test binary must hash cleanly");
        let fp2 = cache_binary_fingerprint_blake3().expect("cached binary fingerprint");
        assert_eq!(fp1, fp2);
        assert_ne!(fp1, [0u8; 32]);

        let mut min_tcb_cfg = cfg;
        min_tcb_cfg.kernel_feature_profile =
            "minimal-tcb=true;accel-vm=false;compute-accel=false;prim-cert=false;verify-caches=false;force-iter=false;native-io=true";
        assert_ne!(
            base,
            compute_module_merkle(min_tcb_cfg, "My.Mod", &p, &[("A", imp_a), ("B", imp_b)])
        );
        assert_ne!(
            compute_closure_merkle(cfg, &[("A", imp_a), ("B", imp_b)]),
            compute_closure_merkle(min_tcb_cfg, &[("A", imp_a), ("B", imp_b)])
        );
        let mut ba_cfg = cfg;
        ba_cfg.builtins_audit_compiled = !cfg.builtins_audit_compiled;
        assert_ne!(
            base,
            compute_module_merkle(ba_cfg, "My.Mod", &p, &[("A", imp_a), ("B", imp_b)])
        );
    }

    #[test]
    fn cert_codec_roundtrip_and_tamper_rejection() {
        let cfg = sample_cfg();
        let digest = compute_module_merkle(cfg, "Init.Core", &sample_parts(), &[]);
        let cert = OleanModuleCert {
            is_closure: false,
            merkle_digest: digest,
            module_name: "Init.Core".to_string(),
            key_cfg: cfg,
            own_decls: 100,
            own_safe_checked: 98,
            own_inductive_blocks: 5,
            own_unsafe_skipped: 2,
            own_trust_axioms: 0,
            closure_decls: 250,
            closure_safe_checked: 245,
            closure_inductive_blocks: 12,
            closure_unsafe_skipped: 5,
            closure_trust_axioms: 0,
            closure_total_bytes: 99_999,
            closure_modules: 3,
            direct_axioms: vec!["propext".to_string()],
            transitive_axioms: vec!["Classical.choice".to_string(), "propext".to_string()],
            direct_sorry_decls: vec![],
            transitive_sorry_decls: vec!["Init.Demo.sorryThm".to_string()],
        };
        let encoded = encode_cert(&cert);
        let decoded = decode_and_verify_cert(&encoded, false, &digest, "Init.Core", cfg)
            .expect("valid cert must decode");
        assert_eq!(decoded, cert);

        // Wrong module name -> fail closed:
        assert!(decode_and_verify_cert(&encoded, false, &digest, "Init.Other", cfg).is_none());

        // Wrong policy -> fail closed:
        let mut strict_cfg = cfg;
        strict_cfg.policy = CheckPolicy::StrictArena;
        assert!(
            decode_and_verify_cert(&encoded, false, &digest, "Init.Core", strict_cfg).is_none()
        );

        // Wrong merkle digest -> fail closed:
        let mut wrong_digest = digest;
        wrong_digest[0] ^= 1;
        assert!(decode_and_verify_cert(&encoded, false, &wrong_digest, "Init.Core", cfg).is_none());

        // Flip any single byte anywhere in encoded cert -> fail closed:
        for idx in 0..encoded.len() {
            let mut tampered = encoded.clone();
            tampered[idx] ^= 0x01;
            assert!(
                decode_and_verify_cert(&tampered, false, &digest, "Init.Core", cfg).is_none(),
                "flipping byte {idx} must fail verification"
            );
        }

        // Truncated or extended cert -> fail closed:
        assert!(decode_and_verify_cert(
            &encoded[..encoded.len() - 1],
            false,
            &digest,
            "Init.Core",
            cfg
        )
        .is_none());
        let mut extended = encoded.clone();
        extended.push(0);
        assert!(decode_and_verify_cert(&extended, false, &digest, "Init.Core", cfg).is_none());

        // Different kernel feature profile -> fail closed even if merkle matches were checked:
        let mut other_prof = cfg;
        other_prof.kernel_feature_profile = "minimal-tcb=true;other";
        assert!(
            decode_and_verify_cert(&encoded, false, &digest, "Init.Core", other_prof).is_none()
        );
    }

    #[test]
    fn cert_counter_saturation_and_oversized_and_symlink_and_toctou_rejection() {
        use std::time::{SystemTime, UNIX_EPOCH};

        let cfg = sample_cfg();
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root =
            std::env::temp_dir().join(format!("sieve_cache_unit_{}_{}", std::process::id(), nonce));
        fs::create_dir_all(&tmp_root).unwrap();
        let store = OleanCacheStore::new(tmp_root.join("cache"));

        // Build a minimal valid v2 .olean (0 imports, 0 constants) via header + compact region.
        let mut olean = vec![0u8; 176];
        olean[0..5].copy_from_slice(b"olean");
        olean[5] = 2;
        olean[6] = 0;
        olean[7..13].copy_from_slice(b"4.18.0");
        let base_addr: u64 = 0x10_0000;
        olean[80..88].copy_from_slice(&base_addr.to_le_bytes());
        let empty_arr_addr = base_addr + 96;
        olean[96..104].copy_from_slice(&((246u64 << 56) | (1u64 << 32)).to_le_bytes());
        let root_addr = base_addr + 120;
        olean[88..96].copy_from_slice(&root_addr.to_le_bytes());
        let ctor_head: u64 = (56u64 << 32) | (5u64 << 48);
        olean[120..128].copy_from_slice(&ctor_head.to_le_bytes());
        for f in 0..5 {
            let off = 128 + f * 8;
            olean[off..off + 8].copy_from_slice(&empty_arr_addr.to_le_bytes());
        }
        olean[168] = 1; // is_module = true
        let base_meta = metadata(Cursor::new(olean.as_slice()), olean.len() as u64).unwrap();

        // 1. P1-4: u64::MAX cert counters saturate cleanly instead of overflowing in build_certs_to_write.
        let m0_parts = sample_parts();
        let m1_parts = sample_parts();
        let m0_merkle = compute_module_merkle(cfg, "M0", &m0_parts, &[]);
        let m1_merkle = compute_module_merkle(cfg, "M1", &m1_parts, &[("M0", m0_merkle)]);
        let mk_node = |name: &str, imports: Vec<String>, ph: ModulePartHashes| CachedModuleNode {
            name: name.to_string(),
            path: tmp_root.join(format!("{name}.olean")),
            meta: Metadata {
                toolchain: base_meta.toolchain.clone(),
                imports,
                is_module: false,
                import_flags: 0,
            },
            sidecar: SidecarExpectation::default(),
            part_hashes: Some(ph),
            total_bytes: u64::MAX - 1,
        };
        let plan = OleanCachePlan {
            root_modules: vec!["M0".to_string(), "M1".to_string()],
            key_cfg: cfg,
            load_order: vec!["M0".to_string(), "M1".to_string()],
            modules: vec![
                mk_node("M0", vec![], m0_parts),
                mk_node("M1", vec!["M0".to_string()], m1_parts),
            ],
            merkles: vec![m0_merkle, m1_merkle],
            closure_merkle: Some(compute_closure_merkle(
                cfg,
                &[("M0", m0_merkle), ("M1", m1_merkle)],
            )),
            cached_certs: vec![None, None],
            is_cached: vec![false, false],
            closure_cert: None,
            hits: 0,
            misses: 2,
            discovery_time: Duration::ZERO,
            total_bytes: u64::MAX,
            was_populated: true,
        };
        let huge_data = PendingCertBuildData {
            own_decls: vec![u64::MAX, 10],
            own_safe_checked: vec![u64::MAX, 5],
            own_inductive_blocks: vec![u64::MAX, 2],
            own_unsafe_skipped: vec![u64::MAX, 3],
            own_trust_axioms: vec![u64::MAX, 4],
            direct_axioms: vec![vec![], vec![]],
            direct_sorry_decls: vec![vec![], vec![]],
            closure_extra_safe_checked: 7,
            closure_extra_sorry_decls: vec![],
            exact_closure_axioms: None,
            exact_closure_trust_axioms: None,
            cross_module_upgrades: 0,
            has_non_ancestor_extra_theorems: false,
            has_cross_module_axiom_collision: false,
        };
        let built = build_certs_to_write(&plan, &huge_data);
        assert_eq!(built.len(), 3);
        let m1_cert = built
            .iter()
            .find(|c| !c.is_closure && c.module_name == "M1")
            .unwrap();
        assert_eq!(m1_cert.closure_decls, u64::MAX);
        assert_eq!(m1_cert.closure_safe_checked, u64::MAX);
        assert_eq!(m1_cert.closure_inductive_blocks, u64::MAX);
        assert_eq!(m1_cert.closure_unsafe_skipped, u64::MAX);
        assert_eq!(m1_cert.closure_trust_axioms, u64::MAX);
        assert_eq!(m1_cert.closure_total_bytes, u64::MAX);
        let ccert = built.iter().find(|c| c.is_closure).unwrap();
        assert_eq!(ccert.closure_decls, u64::MAX);
        assert_eq!(ccert.closure_safe_checked, u64::MAX);

        // 2. Oversized (>16 MiB) cert file rejected fail-closed by `OleanCacheStore::load_cert`.
        let oversize_cert = OleanModuleCert {
            is_closure: false,
            merkle_digest: m0_merkle,
            module_name: "M0".to_string(),
            key_cfg: cfg,
            own_decls: 1,
            own_safe_checked: 1,
            own_inductive_blocks: 0,
            own_unsafe_skipped: 0,
            own_trust_axioms: 0,
            closure_decls: 1,
            closure_safe_checked: 1,
            closure_inductive_blocks: 0,
            closure_unsafe_skipped: 0,
            closure_trust_axioms: 0,
            closure_total_bytes: 100,
            closure_modules: 1,
            direct_axioms: vec![],
            transitive_axioms: vec![],
            direct_sorry_decls: vec![],
            transitive_sorry_decls: vec![],
        };
        let cert_path = store.cert_path(&m0_merkle, false);
        fs::create_dir_all(cert_path.parent().unwrap()).unwrap();
        let big_file = fs::File::create(&cert_path).unwrap();
        big_file.set_len(MAX_CERT_FILE_BYTES + 1).unwrap();
        drop(big_file);
        assert!(
            store.load_cert(false, &m0_merkle, "M0", cfg).is_none(),
            "oversized (>16 MiB) cert file must fail closed"
        );
        let _ = fs::remove_file(&cert_path);

        // 3. Symlink cert path rejected fail-closed on Unix (`O_NOFOLLOW`).
        #[cfg(unix)]
        {
            let real_cert = tmp_root.join("real.cert");
            fs::write(&real_cert, encode_cert(&oversize_cert)).unwrap();
            std::os::unix::fs::symlink(&real_cert, &cert_path).unwrap();
            assert!(
                store.load_cert(false, &m0_merkle, "M0", cfg).is_none(),
                "symlink cert path must be rejected fail-closed"
            );
            let _ = fs::remove_file(&cert_path);
        }

        // 4. P0-5 TOCTOU test: if `plan.modules[0].part_hashes` disagrees with the on-disk bytes
        //    even when `FileIdentity` (inode/mtime/ctime/len) and `Metadata` match 100%,
        //    `load_cached_closure_arena` MUST fail closed with `olean_changed_since_discovery`!
        let lib_dir = tmp_root.join("lib");
        fs::create_dir_all(&lib_dir).unwrap();
        let mod_path = lib_dir.join("Solo.olean");
        fs::write(&mod_path, &olean).unwrap();

        // Populate store with a dummy shard dir so `was_populated == true` and discovery hashes files.
        fs::create_dir_all(store.root_dir().join(CACHE_SUBDIR).join("00")).unwrap();
        let search = OleanSearchPath::new(vec![lib_dir.clone()]);
        let mut toctou_plan =
            plan_cached_closure(&search, &["Solo"], LoadOptions::default(), cfg, &store, 1)
                .expect("plan Solo");
        assert!(toctou_plan.modules[0].part_hashes.is_some());
        // Simulate same-size/same-inode/same-mtime/same-metadata content change between discovery
        // and decode by perturbing the expected BLAKE3 digest in `part_hashes`!
        toctou_plan.modules[0]
            .part_hashes
            .as_mut()
            .unwrap()
            .pub_hash[0] ^= 0x5a;
        let err = load_cached_closure_arena(&mut toctou_plan, false, 1, None)
            .err()
            .expect("TOCTOU hash mismatch must fail closed");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err}");

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn stream_hash_exact_file_handles_small_boundary_and_large_streaming_files() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "sieve_stream_hash_test_{}_{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut buf = vec![0u8; STREAM_HASH_BUF_BYTES].into_boxed_slice();
        for &len in &[
            0usize,
            1024,
            STREAM_HASH_BUF_BYTES - 1,
            STREAM_HASH_BUF_BYTES,
            STREAM_HASH_BUF_BYTES + 1,
            STREAM_HASH_BUF_BYTES * 2,
            STREAM_HASH_BUF_BYTES * 2 + 13_579,
        ] {
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            fs::write(&path, &data).unwrap();
            let file = fs::File::open(&path).unwrap();
            let (digest, src) =
                stream_hash_exact_file(file, len as u64, "test_file", &mut buf).unwrap();
            assert_eq!(digest, blake3_bytes(&data), "digest mismatch for len={len}");
            if len <= STREAM_HASH_BUF_BYTES {
                assert!(matches!(src, StreamedSource::InMem(_)));
            } else {
                assert!(matches!(src, StreamedSource::OnDisk(_)));
            }
            let mut reader = src.into_reader().unwrap();
            let mut read_back = Vec::new();
            reader.read_to_end(&mut read_back).unwrap();
            assert_eq!(read_back, data, "reader rewind mismatch for len={len}");
        }
        let _ = fs::remove_file(&path);
    }
}
