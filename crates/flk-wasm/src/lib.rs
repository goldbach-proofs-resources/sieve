//! Experimental pure zero-I/O Rust `rlib` verification entrypoints for `fast-lean-kernel`.
//!
//! Compiles cleanly on `wasm32-unknown-unknown` with `#![forbid(unsafe_code)]` and zero OS I/O.
//! Note: this crate is currently a pure-Rust `rlib` (no `cdylib`, `wasm-bindgen`, or `extern "C"`
//! exports); hosts calling from Rust/WASM link it directly as a library crate.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

use flk_builtins_audit::{verify_builtins, verify_builtins_direct, BuiltinsPinWatchlist};
use flk_frontend::parse::kproof::{load_kproof_bytes, load_kproof_overlay_daemon_bytes};
use flk_frontend::parse::ndjson::{
    check_ndjson_bytes_with_config, parse_ndjson, parse_ndjson_direct,
};
use flk_frontend::parse::olean::load_olean_into_arena;
use flk_frontend::parse::reexport::{collect_arena_axioms, collect_transitive_axioms_for_roots};
use flk_frontend::receipt::is_compiler_trust_axiom;
use flk_frontend::snapshot::{decode_snapshot_bytes, SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS};
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{KernelError, KernelOutcome, NameId};
use flk_kernel::decl::{
    topo_sort_arena_range_with_upgrades, topo_sort_olean_arena, CheckConfig, CheckStats,
};
use flk_kernel::{
    check_arena_v2, check_arena_v2_consuming, check_direct_program, CheckPolicy, DirectProgram,
    V2Session,
};

/// Outcome classification matching the `fast-lean-kernel` CLI / Arena exit-code contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum VerifyStatus {
    Accepted = 0,
    Rejected = 1,
    Declined = 2,
}

/// Pure-Rust verification result suitable for WASM hosts and embedding runtimes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifyResult {
    pub status: VerifyStatus,
    pub message: String,
    pub total_decls: usize,
    pub safe_checked: usize,
}

impl VerifyResult {
    fn from_outcome(outcome: KernelOutcome, total_decls: usize, safe_checked: usize) -> Self {
        match outcome {
            KernelOutcome::Accepted => Self {
                status: VerifyStatus::Accepted,
                message: String::new(),
                total_decls,
                safe_checked,
            },
            KernelOutcome::Rejected(err) => Self {
                status: VerifyStatus::Rejected,
                message: format!("{}: {}", err.code, err.detail),
                total_decls,
                safe_checked,
            },
            KernelOutcome::Declined(reason) => Self {
                status: VerifyStatus::Declined,
                message: reason,
                total_decls,
                safe_checked,
            },
        }
    }
}

#[inline]
pub fn policy_from_strict(strict_arena: bool) -> CheckPolicy {
    if strict_arena {
        CheckPolicy::StrictArena
    } else {
        CheckPolicy::OleanLibrary
    }
}

#[inline]
pub fn check_config(strict_arena: bool, threads: usize) -> CheckConfig {
    CheckConfig {
        num_threads: threads,
        policy: policy_from_strict(strict_arena),
        ..CheckConfig::default()
    }
}

pub use flk_frontend::axiom_audit::ndjson_error_to_outcome;

/// Check a pre-parsed `DirectProgram`, optionally verify built-ins, and collect its axioms.
pub fn check_direct_and_collect_axioms(
    program: &DirectProgram,
    strict_arena: bool,
    check_builtins: bool,
    threads: usize,
) -> (KernelOutcome, CheckStats, Vec<String>) {
    let config = check_config(strict_arena, threads);
    let (mut outcome, stats) = check_direct_program(program, config);
    if check_builtins && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = verify_builtins_direct(program) {
            outcome = KernelOutcome::Rejected(err);
        }
    }
    let axioms = if matches!(outcome, KernelOutcome::Accepted) {
        program.collect_axioms()
    } else {
        Vec::new()
    };
    (outcome, stats, axioms)
}

/// Verify an in-memory `lean4export` v3.1.0 NDJSON buffer via `DirectProgram`, returning the
/// full outcome, stats, and sorted axiom list.
pub fn verify_ndjson_direct_outcome(
    bytes: &[u8],
    strict_arena: bool,
    check_builtins: bool,
    threads: usize,
) -> (KernelOutcome, CheckStats, Vec<String>) {
    if bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return (
            KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
            CheckStats::default(),
            Vec::new(),
        );
    }
    match parse_ndjson_direct(bytes, policy_from_strict(strict_arena)) {
        Ok(program) => {
            check_direct_and_collect_axioms(&program, strict_arena, check_builtins, threads)
        }
        Err(err) => (
            ndjson_error_to_outcome(err),
            CheckStats::default(),
            Vec::new(),
        ),
    }
}

/// Verify a standalone `KPRF\x01` binary proof bundle in memory, returning the outcome, stats,
/// and (when `collect_axioms` is true) arena axiom list.
pub fn verify_kproof_outcome(
    bytes: &[u8],
    check_builtins: bool,
    threads: usize,
    collect_axioms: bool,
) -> (KernelOutcome, CheckStats, Vec<String>) {
    let mut arena = GlobalArena::new_uninterned();
    if let Err(err) = load_kproof_bytes(bytes, &mut arena) {
        return (
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            Vec::new(),
        );
    }
    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        return (
            KernelOutcome::Rejected(err),
            CheckStats::default(),
            Vec::new(),
        );
    }
    let axioms = if collect_axioms {
        collect_arena_axioms(&arena)
    } else {
        Vec::new()
    };
    let config = check_config(true, threads);
    let (mut outcome, stats) = if check_builtins {
        check_arena_v2(&arena, config)
    } else {
        check_arena_v2_consuming(&mut arena, config)
    };
    if check_builtins && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = verify_builtins(&arena) {
            outcome = KernelOutcome::Rejected(err);
        }
    }
    (outcome, stats, axioms)
}

/// Verify a single self-contained `.olean` module buffer in memory.
pub fn verify_olean_outcome(
    bytes: &[u8],
    strict_arena: bool,
    check_builtins: bool,
    threads: usize,
) -> (KernelOutcome, CheckStats) {
    let mut arena = GlobalArena::new_uninterned();
    if let Err(err) = load_olean_into_arena(bytes, &mut arena) {
        return (KernelOutcome::Rejected(err), CheckStats::default());
    }
    if let Err(err) = topo_sort_olean_arena(&mut arena) {
        return (KernelOutcome::Rejected(err), CheckStats::default());
    }
    let config = check_config(strict_arena, threads);
    let (mut outcome, stats) = if check_builtins {
        check_arena_v2(&arena, config)
    } else {
        check_arena_v2_consuming(&mut arena, config)
    };
    if check_builtins && matches!(outcome, KernelOutcome::Accepted) {
        if let Err(err) = verify_builtins(&arena) {
            outcome = KernelOutcome::Rejected(err);
        }
    }
    (outcome, stats)
}

/// Verify a `lean4export` v3.1.0 NDJSON payload in memory.
pub fn verify_ndjson_bytes(bytes: &[u8], strict_arena: bool) -> VerifyResult {
    let (outcome, stats) = check_ndjson_bytes_with_config(bytes, check_config(strict_arena, 1));
    VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
}

/// Verify a standalone `KPRF\x01` binary proof bundle in memory (optionally enforcing
/// `--verify-builtins` canonical primitive pinning).
pub fn verify_kproof_bytes(bytes: &[u8], check_builtins: bool) -> VerifyResult {
    let (outcome, stats, _) = verify_kproof_outcome(bytes, check_builtins, 1, false);
    VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
}

/// Verify a single self-contained `.olean` module buffer in memory (optionally enforcing
/// `--verify-builtins` canonical primitive pinning).
pub fn verify_olean_bytes(bytes: &[u8], strict_arena: bool, check_builtins: bool) -> VerifyResult {
    let (outcome, stats) = verify_olean_outcome(bytes, strict_arena, check_builtins, 1);
    VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
}

/// Verify the keyless striped SHA-256 integrity root and structural bounds of an in-memory
/// `FLKSNAP\x01` snapshot payload.
///
/// Note: this checks snapshot integrity and arena bounds only and does **not** re-typecheck
/// declarations; accordingly `safe_checked` is always `0` while `total_decls` reports the number
/// of loaded declarations.
pub fn verify_snapshot_bytes(bytes: &[u8]) -> VerifyResult {
    match decode_snapshot_bytes(bytes, 1) {
        Ok(loaded) => VerifyResult {
            status: VerifyStatus::Accepted,
            message: String::new(),
            total_decls: loaded.arena.decls.len(),
            safe_checked: 0,
        },
        Err(err) => VerifyResult::from_outcome(KernelOutcome::Rejected(err), 0, 0),
    }
}

/// Pure-safe, zero-I/O stateful verification session shared by WASM and FFI bindings.
///
/// Holds a pre-verified base environment (`GlobalArena` + `V2Session`) so repeated `.kproof`
/// overlays verify in O(delta) time with atomic rollback and strict compiler-axiom gating.
pub struct VerifySession {
    arena: GlobalArena,
    session: V2Session,
    base_builtins_verified: bool,
    watchlist: Option<BuiltinsPinWatchlist>,
}

impl VerifySession {
    fn from_verified_arena(
        arena: GlobalArena,
        strict_arena: bool,
        check_builtins: bool,
        threads: usize,
    ) -> Result<Self, Box<(KernelOutcome, CheckStats)>> {
        let config = check_config(strict_arena, threads);
        let (res, stats) = V2Session::from_arena(&arena, config);
        match res {
            Ok(session) => {
                if check_builtins {
                    if let Err(err) = verify_builtins(&arena) {
                        return Err(Box::new((KernelOutcome::Rejected(err), stats)));
                    }
                }
                let watchlist = check_builtins.then(|| BuiltinsPinWatchlist::from_arena(&arena));
                Ok(Self {
                    arena,
                    session,
                    base_builtins_verified: check_builtins,
                    watchlist,
                })
            }
            Err(outcome) => Err(Box::new((outcome, stats))),
        }
    }

    /// Create an empty stateful session ready to check standalone `.kproof` bundles.
    pub fn new_empty(strict_arena: bool) -> Self {
        let arena = GlobalArena::new_uninterned();
        let config = check_config(strict_arena, 1);
        let (res, _) = V2Session::from_arena(&arena, config);
        let session = res.expect("empty GlobalArena must initialize V2Session");
        let watchlist = BuiltinsPinWatchlist::from_arena(&arena);
        Self {
            arena,
            session,
            base_builtins_verified: true,
            watchlist: Some(watchlist),
        }
    }

    /// Restore a stateful session from a trusted, pre-verified `FLKSNAP` snapshot payload
    /// without re-typechecking base declarations.
    pub fn from_snapshot_bytes(
        bytes: &[u8],
        decode_threads: usize,
        session_threads: usize,
    ) -> Result<Self, Box<(KernelOutcome, CheckStats)>> {
        let loaded = match decode_snapshot_bytes(bytes, decode_threads) {
            Ok(loaded) => loaded,
            Err(err) => {
                return Err(Box::new((
                    KernelOutcome::Rejected(err),
                    CheckStats::default(),
                )))
            }
        };
        if (loaded.meta.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0 {
            return Err(Box::new((
                KernelOutcome::Rejected(KernelError::new(
                    "SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON",
                    "cannot create stateful session from a --lazy-proofs snapshot (elided proofs omit axiom dependencies)",
                )),
                CheckStats::default(),
            )));
        }
        let config = CheckConfig {
            num_threads: session_threads,
            policy: loaded.meta.policy,
            ..CheckConfig::default()
        };
        let (res, stats) = V2Session::from_verified_snapshot(&loaded.arena, config);
        match res {
            Ok(session) => Ok(Self {
                arena: loaded.arena,
                session,
                base_builtins_verified: false,
                watchlist: None,
            }),
            Err(outcome) => Err(Box::new((outcome, stats))),
        }
    }

    /// Build and type-check a base session from an in-memory `lean4export` v3.1.0 NDJSON payload.
    pub fn from_ndjson_bytes(
        bytes: &[u8],
        strict_arena: bool,
        check_builtins: bool,
        threads: usize,
    ) -> Result<Self, Box<(KernelOutcome, CheckStats)>> {
        if bytes
            .iter()
            .all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        {
            return Err(Box::new((
                KernelOutcome::Rejected(KernelError::new("EMPTY_INPUT", "empty ndjson input")),
                CheckStats::default(),
            )));
        }
        let arena = match parse_ndjson(bytes) {
            Ok(arena) => arena,
            Err(err) => {
                return Err(Box::new((
                    ndjson_error_to_outcome(err),
                    CheckStats::default(),
                )))
            }
        };
        Self::from_verified_arena(arena, strict_arena, check_builtins, threads)
    }

    /// Build and type-check a base session from a single self-contained `.olean` buffer.
    pub fn from_olean_bytes(
        bytes: &[u8],
        strict_arena: bool,
        check_builtins: bool,
        threads: usize,
    ) -> Result<Self, Box<(KernelOutcome, CheckStats)>> {
        let mut arena = GlobalArena::new_uninterned();
        if let Err(err) = load_olean_into_arena(bytes, &mut arena) {
            return Err(Box::new((
                KernelOutcome::Rejected(err),
                CheckStats::default(),
            )));
        }
        if let Err(err) = topo_sort_olean_arena(&mut arena) {
            let stats = CheckStats {
                total_decls: arena.decls.len(),
                ..CheckStats::default()
            };
            return Err(Box::new((KernelOutcome::Rejected(err), stats)));
        }
        Self::from_verified_arena(arena, strict_arena, check_builtins, threads)
    }

    /// Number of declarations permanently committed in this session's base environment.
    pub fn base_decls(&self) -> usize {
        self.arena.decls.len()
    }

    /// Verify a `.kproof` overlay against the base environment and atomically roll back all
    /// delta state afterwards (whether accepted, rejected, or declined).
    pub fn check_kproof_bytes_with_axioms(
        &mut self,
        bytes: &[u8],
        check_builtins: bool,
        threads: usize,
    ) -> (KernelOutcome, CheckStats, Vec<String>) {
        // Lazily validate base built-ins once before any delta is applied so subsequent deltas
        // only need an O(delta) watchlist check.
        if check_builtins && !self.base_builtins_verified {
            if let Err(err) = verify_builtins(&self.arena) {
                let stats = CheckStats {
                    total_decls: self.arena.decls.len(),
                    ..CheckStats::default()
                };
                return (KernelOutcome::Rejected(err), stats, Vec::new());
            }
            self.base_builtins_verified = true;
            self.watchlist = Some(BuiltinsPinWatchlist::from_arena(&self.arena));
        }

        let base_ckpt = self.arena.checkpoint();
        let base_decl_len = self.arena.num_decls();
        let mut root_names: Vec<NameId> = Vec::new();
        let mut merge_delta =
            match load_kproof_overlay_daemon_bytes(bytes, &mut self.arena, &mut root_names) {
                Ok((_, delta)) => delta,
                Err(err) => {
                    self.arena.rollback(base_ckpt);
                    return (
                        KernelOutcome::Rejected(err),
                        CheckStats::default(),
                        Vec::new(),
                    );
                }
            };

        let upgraded_indices: Vec<usize> = merge_delta
            .upgraded_base_undo
            .iter()
            .map(|entry| entry.0)
            .collect();

        if let Err(err) =
            topo_sort_arena_range_with_upgrades(&mut self.arena, base_decl_len, &upgraded_indices)
        {
            merge_delta.restore_base(&mut self.arena);
            self.arena.rollback(base_ckpt);
            return (
                KernelOutcome::Rejected(err),
                CheckStats::default(),
                Vec::new(),
            );
        }

        let (mut outcome, stats) = self.session.check_delta_with_policy(
            &self.arena,
            threads,
            &merge_delta.extra_theorems,
            &upgraded_indices,
            CheckPolicy::StrictArena,
        );

        if check_builtins && matches!(outcome, KernelOutcome::Accepted) {
            let needs_check = self.watchlist.as_ref().is_none_or(|wl| {
                wl.delta_touches_builtins(
                    &self.arena,
                    base_decl_len,
                    &upgraded_indices,
                    &merge_delta.extra_theorems,
                )
            });
            if needs_check {
                if let Err(err) = verify_builtins(&self.arena) {
                    outcome = KernelOutcome::Rejected(err);
                }
            }
        }

        let mut used_axioms = if matches!(outcome, KernelOutcome::Accepted) {
            collect_transitive_axioms_for_roots(
                &self.arena,
                &root_names,
                &merge_delta.extra_theorems,
            )
        } else {
            Vec::new()
        };
        if matches!(outcome, KernelOutcome::Accepted) {
            if let Some(compiler_ax) = used_axioms
                .iter()
                .find(|a| is_compiler_trust_axiom(a))
                .cloned()
            {
                outcome =
                    KernelOutcome::Declined(format!("unsupported compiler axiom: {compiler_ax}"));
                used_axioms.clear();
            }
        }

        // Unconditional O(delta) rollback: leave the base session & arena bit-for-bit invariant.
        self.session.rollback_delta();
        merge_delta.restore_base(&mut self.arena);
        self.arena.rollback(base_ckpt);

        (outcome, stats, used_axioms)
    }
}

/// Stateful zero-I/O single-threaded verification session for WASM hosts.
pub struct WasmSession(VerifySession);

impl WasmSession {
    /// Create an empty stateful session ready to check standalone `.kproof` bundles.
    pub fn new_empty(strict_arena: bool) -> Self {
        Self(VerifySession::new_empty(strict_arena))
    }

    /// Restore a stateful session from a trusted, pre-verified `FLKSNAP\x01` snapshot payload
    /// without re-typechecking base declarations.
    pub fn from_snapshot_bytes(bytes: &[u8]) -> Result<Self, VerifyResult> {
        VerifySession::from_snapshot_bytes(bytes, 1, 1)
            .map(Self)
            .map_err(|err| {
                let (outcome, stats) = *err;
                VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
            })
    }

    /// Build and type-check a base session from an in-memory `lean4export` v3.1.0 NDJSON payload.
    pub fn from_ndjson_bytes(
        bytes: &[u8],
        strict_arena: bool,
        check_builtins: bool,
    ) -> Result<Self, VerifyResult> {
        VerifySession::from_ndjson_bytes(bytes, strict_arena, check_builtins, 1)
            .map(Self)
            .map_err(|err| {
                let (outcome, stats) = *err;
                VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
            })
    }

    /// Build and type-check a base session from a single self-contained `.olean` buffer.
    pub fn from_olean_bytes(
        bytes: &[u8],
        strict_arena: bool,
        check_builtins: bool,
    ) -> Result<Self, VerifyResult> {
        VerifySession::from_olean_bytes(bytes, strict_arena, check_builtins, 1)
            .map(Self)
            .map_err(|err| {
                let (outcome, stats) = *err;
                VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked)
            })
    }

    /// Number of declarations permanently committed in this session's base environment.
    pub fn base_decls(&self) -> usize {
        self.0.base_decls()
    }

    /// Verify a `.kproof` overlay against the base environment and atomically roll back all
    /// delta state afterwards (whether accepted, rejected, or declined).
    pub fn check_kproof_bytes(&mut self, bytes: &[u8], check_builtins: bool) -> VerifyResult {
        self.check_kproof_bytes_with_axioms(bytes, check_builtins).0
    }

    /// Like [`Self::check_kproof_bytes`], additionally returning the sorted deduplicated list of
    /// transitively referenced axioms when the `.kproof` overlay is accepted.
    pub fn check_kproof_bytes_with_axioms(
        &mut self,
        bytes: &[u8],
        check_builtins: bool,
    ) -> (VerifyResult, Vec<String>) {
        let (outcome, stats, axioms) =
            self.0
                .check_kproof_bytes_with_axioms(bytes, check_builtins, 1);
        (
            VerifyResult::from_outcome(outcome, stats.total_decls, stats.safe_checked),
            axioms,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_var_u64(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn build_kproof_theorem_using_base_axiom(
        mod_name: &str,
        base_prop_name: &str,
        base_ax_name: &str,
        thm_name: &str,
        ill_typed: bool,
    ) -> Vec<u8> {
        let mut names = Vec::new();
        let push_str = |buf: &mut Vec<u8>, parent: u64, s: &str| {
            buf.push(1);
            put_var_u64(buf, parent);
            put_var_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut names, 0, mod_name); // 1
        push_str(&mut names, 0, base_prop_name); // 2
        push_str(&mut names, 0, base_ax_name); // 3
        push_str(&mut names, 0, thm_name); // 4

        let mut exprs = Vec::new();
        // 0: Const(base_prop_name, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 2);
        put_var_u64(&mut exprs, 0);
        // 1: Const(base_ax_name, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 3);
        put_var_u64(&mut exprs, 0);
        // 2: Sort(0)
        exprs.push(1);
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        // Theorem tag = 0: name, lps=[], ty=0, val=(2 if ill_typed else 1), all=[4]
        consts.push(0);
        put_var_u64(&mut consts, 4);
        put_var_u64(&mut consts, 0); // lps len
        put_var_u64(&mut consts, 0); // ty = Const(P)
        put_var_u64(&mut consts, if ill_typed { 2 } else { 1 }); // val
        put_var_u64(&mut consts, 1); // all len
        put_var_u64(&mut consts, 4);

        let mut out = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut out, 5); // anon + 4 names
        out.extend_from_slice(&names);
        put_var_u64(&mut out, 1); // level zero only
        put_var_u64(&mut out, 3); // 3 exprs
        out.extend_from_slice(&exprs);
        put_var_u64(&mut out, 1); // module name
        put_var_u64(&mut out, 0); // extras len
        put_var_u64(&mut out, 1); // 1 constant
        out.extend_from_slice(&consts);
        out
    }

    fn minimal_empty_olean_v2() -> Vec<u8> {
        const BASE: u64 = 0x10000;
        let h = 88usize;
        let mut b = vec![0u8; h + 8];
        b[..5].copy_from_slice(b"olean");
        b[5] = 2;
        b[h - 8..h].copy_from_slice(&BASE.to_le_bytes());
        let array = BASE + b.len() as u64;
        b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        b.extend([0; 16]);
        let root = b.len();
        b[h..h + 8].copy_from_slice(&(BASE + root as u64).to_le_bytes());
        b.extend([0, 0, 0, 0, 56, 0, 5, 0]);
        for _ in 0..5 {
            b.extend(array.to_le_bytes());
        }
        b.extend([0; 8]);
        b
    }

    #[test]
    fn wasm_verify_ndjson_accepts_minimal_and_rejects_malformed() {
        let valid = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
                      {\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n\
                      {\"ie\":0,\"sort\":0}\n\
                      {\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n";
        let ok = verify_ndjson_bytes(valid, true);
        assert_eq!(ok.status, VerifyStatus::Accepted, "msg={}", ok.message);
        assert_eq!(ok.total_decls, 1);

        let bad = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
                    {\"in\":1,\"str\":{\"pre\":0,\"str\":\"Bad\"}}\n\
                    {\"ie\":0,\"sort\":0}\n\
                    {\"def\":{\"name\":1,\"levelParams\":[],\"type\":0,\"value\":0,\"hints\":\"opaque\",\"safety\":\"safe\",\"all\":[1]}}\n";
        let rej = verify_ndjson_bytes(bad, true);
        assert_eq!(rej.status, VerifyStatus::Rejected);
        assert!(!rej.message.is_empty());
    }

    #[test]
    fn wasm_verify_kproof_olean_and_snapshot_reject_corrupt_bytes_without_panicking() {
        let bad_kp = verify_kproof_bytes(b"NOT_A_KPROOF", true);
        assert_eq!(bad_kp.status, VerifyStatus::Rejected);

        let bad_olean = verify_olean_bytes(b"NOT_AN_OLEAN", true, true);
        assert_eq!(bad_olean.status, VerifyStatus::Rejected);

        let bad_snap = verify_snapshot_bytes(b"NOT_A_SNAPSHOT");
        assert_eq!(bad_snap.status, VerifyStatus::Rejected);
    }

    #[test]
    fn wasm_verify_olean_and_session_from_olean_accept_minimal_empty_module() {
        let olean = minimal_empty_olean_v2();
        let res = verify_olean_bytes(&olean, true, true);
        assert_eq!(res.status, VerifyStatus::Accepted, "msg={}", res.message);
        assert_eq!(res.total_decls, 0);

        let sess = WasmSession::from_olean_bytes(&olean, true, true)
            .expect("empty olean should build WasmSession");
        assert_eq!(sess.base_decls(), 0);
    }

    #[test]
    fn wasm_verify_snapshot_accepts_valid_snapshot_with_zero_safe_checked() {
        use flk_frontend::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
        use flk_ir::types::{Decl, LevelId, NameId};

        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });

        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &["Wasm.Test".to_string()],
            provenance: &[],
            threads: 1,
        };
        let (snap_bytes, _meta) = encode_snapshot_bytes(&arena, &opts).expect("encode snapshot");
        let res = verify_snapshot_bytes(&snap_bytes);
        assert_eq!(res.status, VerifyStatus::Accepted, "msg={}", res.message);
        assert!(res.message.is_empty());
        assert_eq!(res.total_decls, 2);
        assert_eq!(
            res.safe_checked, 0,
            "verify_snapshot_bytes checks integrity/bounds only and must report safe_checked == 0"
        );
    }

    #[test]
    fn wasm_session_ndjson_and_snapshot_check_kproof_with_atomic_rollback() {
        use flk_frontend::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
        use flk_ir::types::{Decl, LevelId, NameId};

        let base_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"axP\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"const\":{\"name\":1,\"us\":[]}}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
            "{\"axiom\":{\"name\":2,\"levelParams\":[],\"type\":1,\"isUnsafe\":false}}\n",
        )
        .as_bytes();

        let good_kp = build_kproof_theorem_using_base_axiom("M1", "P", "axP", "thm1", false);
        let bad_kp = build_kproof_theorem_using_base_axiom("M2", "P", "axP", "thm1", true);

        // 1. NDJSON-backed session
        let mut sess =
            WasmSession::from_ndjson_bytes(base_ndjson, true, true).expect("base NDJSON must load");
        assert_eq!(sess.base_decls(), 2);

        let (ok1, ax1) = sess.check_kproof_bytes_with_axioms(&good_kp, true);
        assert_eq!(ok1.status, VerifyStatus::Accepted, "msg={}", ok1.message);
        assert_eq!(ax1, vec!["P".to_string(), "axP".to_string()]);
        assert_eq!(sess.base_decls(), 2, "base must roll back after accept");

        // Ill-typed overlay with same theorem name must fail cleanly without poisoning base.
        let rej = sess.check_kproof_bytes(&bad_kp, true);
        assert_eq!(rej.status, VerifyStatus::Rejected);
        assert_eq!(sess.base_decls(), 2, "base must roll back after reject");

        // Corrupt overlay must fail cleanly without poisoning base.
        let corrupt = sess.check_kproof_bytes(b"GARBAGE", true);
        assert_eq!(corrupt.status, VerifyStatus::Rejected);
        assert_eq!(sess.base_decls(), 2);

        // Re-verifying the valid overlay after failures must still succeed identically.
        let (ok2, ax2) = sess.check_kproof_bytes_with_axioms(&good_kp, true);
        assert_eq!(ok2.status, VerifyStatus::Accepted, "msg={}", ok2.message);
        assert_eq!(ax2, ax1);
        assert_eq!(sess.base_decls(), 2);

        // 2. Snapshot-backed session
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_ax = arena.intern_name_str(NameId::ANONYMOUS, "axP");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_ax,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &["Wasm.Snap".to_string()],
            provenance: &[],
            threads: 1,
        };
        let (snap_bytes, _) = encode_snapshot_bytes(&arena, &opts).expect("encode snap");
        let mut snap_sess = WasmSession::from_snapshot_bytes(&snap_bytes)
            .expect("snapshot must restore WasmSession");
        assert_eq!(snap_sess.base_decls(), 2);
        let (ok_snap, ax_snap) = snap_sess.check_kproof_bytes_with_axioms(&good_kp, true);
        assert_eq!(
            ok_snap.status,
            VerifyStatus::Accepted,
            "msg={}",
            ok_snap.message
        );
        assert_eq!(ax_snap, vec!["P".to_string(), "axP".to_string()]);
        assert_eq!(snap_sess.base_decls(), 2);
    }

    #[test]
    fn issue391_p0_wasm_session_rejects_lazy_snapshot_and_declines_smuggled_compiler_axiom() {
        use flk_frontend::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
        use flk_ir::types::{Decl, LevelId};

        // 1. Lazy snapshot MUST be rejected fail-closed.
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["WasmLazy".to_string()],
            provenance: &[],
            threads: 1,
        };
        let (lazy_snap, _) = encode_snapshot_bytes(&arena, &opts).expect("encode lazy snap");
        let err = match WasmSession::from_snapshot_bytes(&lazy_snap) {
            Ok(_) => panic!("lazy snapshot must be rejected by WasmSession"),
            Err(err) => err,
        };
        assert_eq!(err.status, VerifyStatus::Rejected);
        assert!(
            err.message.contains("SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON"),
            "unexpected error: {}",
            err.message
        );

        // 2. OleanLibrary base containing `Lean.ofReduceBool`: `.kproof` theorem referencing it
        //    MUST be Declined with empty axioms!
        let base_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Lean\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"ofReduceBool\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"const\":{\"name\":3,\"us\":[]}}\n",
            "{\"axiom\":{\"name\":3,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
            "{\"axiom\":{\"name\":2,\"levelParams\":[],\"type\":1,\"isUnsafe\":false}}\n",
        )
        .as_bytes();
        let mut sess = WasmSession::from_ndjson_bytes(base_ndjson, false, false)
            .expect("OleanLibrary base with ofReduceBool must load");
        let mut names = Vec::new();
        let push_str = |buf: &mut Vec<u8>, parent: u64, s: &str| {
            buf.push(1);
            put_var_u64(buf, parent);
            put_var_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut names, 0, "Mod"); // 1
        push_str(&mut names, 0, "Lean"); // 2
        push_str(&mut names, 2, "ofReduceBool"); // 3
        push_str(&mut names, 0, "P"); // 4
        push_str(&mut names, 0, "SmuggleThm"); // 5

        let mut exprs = Vec::new();
        exprs.push(2);
        put_var_u64(&mut exprs, 4); // Const(P, [])
        put_var_u64(&mut exprs, 0);
        exprs.push(2);
        put_var_u64(&mut exprs, 3); // Const(Lean.ofReduceBool, [])
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        consts.push(0); // Theorem
        put_var_u64(&mut consts, 5);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 5);

        let mut kp = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut kp, 6); // anon + 5 names
        kp.extend_from_slice(&names);
        put_var_u64(&mut kp, 1); // level zero
        put_var_u64(&mut kp, 2); // 2 exprs
        kp.extend_from_slice(&exprs);
        put_var_u64(&mut kp, 1); // module name = Mod
        put_var_u64(&mut kp, 0); // extras len
        put_var_u64(&mut kp, 1); // 1 constant
        kp.extend_from_slice(&consts);

        let (res, axioms) = sess.check_kproof_bytes_with_axioms(&kp, false);
        assert_eq!(res.status, VerifyStatus::Declined, "msg={}", res.message);
        assert!(res.message.contains("Lean.ofReduceBool"));
        assert!(axioms.is_empty());
    }

    #[test]
    fn issue423_wasm_default_mode_rejects_forged_nat_add_false_and_accepts_benign_fallback() {
        let benign_prefix = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"False\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"True\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":3,\"str\":\"intro\"}}\n",
            "{\"in\":5,\"str\":{\"pre\":3,\"str\":\"rec\"}}\n",
            "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Eq\"}}\n",
            "{\"in\":7,\"str\":{\"pre\":6,\"str\":\"refl\"}}\n",
            "{\"in\":8,\"str\":{\"pre\":6,\"str\":\"rec\"}}\n",
            "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
            "{\"in\":10,\"str\":{\"pre\":9,\"str\":\"zero\"}}\n",
            "{\"in\":11,\"str\":{\"pre\":9,\"str\":\"succ\"}}\n",
            "{\"in\":12,\"str\":{\"pre\":9,\"str\":\"rec\"}}\n",
            "{\"in\":13,\"str\":{\"pre\":9,\"str\":\"add\"}}\n",
            "{\"in\":14,\"str\":{\"pre\":0,\"str\":\"isZero\"}}\n",
            "{\"in\":15,\"str\":{\"pre\":0,\"str\":\"zero_eq_add_one\"}}\n",
            "{\"in\":16,\"str\":{\"pre\":0,\"str\":\"evil\"}}\n",
            "{\"in\":17,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":18,\"str\":{\"pre\":0,\"str\":\"u_1\"}}\n",
            "{\"il\":1,\"succ\":0}\n",
            "{\"il\":2,\"param\":17}\n",
            "{\"il\":3,\"param\":18}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"sort\":1}\n",
            "{\"ie\":2,\"sort\":2}\n",
            "{\"ie\":3,\"sort\":3}\n",
            "{\"ie\":4,\"bvar\":0}\n",
            "{\"ie\":5,\"bvar\":1}\n",
            "{\"ie\":6,\"bvar\":2}\n",
            "{\"ie\":7,\"bvar\":3}\n",
            "{\"ie\":8,\"bvar\":4}\n",
            "{\"ie\":9,\"const\":{\"name\":1,\"us\":[]}}\n",
            "{\"ie\":10,\"forallE\":{\"name\":0,\"type\":9,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":11,\"app\":{\"fn\":5,\"arg\":4}}\n",
            "{\"ie\":12,\"forallE\":{\"name\":0,\"type\":9,\"body\":11,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":13,\"forallE\":{\"name\":0,\"type\":10,\"body\":12,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":1,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[1],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[],\"recs\":[{\"name\":2,\"levelParams\":[17],\"type\":13,\"all\":[1],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":0,\"rules\":[],\"k\":false,\"isUnsafe\":false}]}}\n",
            "{\"ie\":14,\"const\":{\"name\":3,\"us\":[]}}\n",
            "{\"ie\":15,\"const\":{\"name\":4,\"us\":[]}}\n",
            "{\"ie\":16,\"forallE\":{\"name\":0,\"type\":14,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":17,\"app\":{\"fn\":4,\"arg\":15}}\n",
            "{\"ie\":18,\"app\":{\"fn\":6,\"arg\":4}}\n",
            "{\"ie\":19,\"forallE\":{\"name\":0,\"type\":14,\"body\":18,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":20,\"forallE\":{\"name\":0,\"type\":17,\"body\":19,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":21,\"forallE\":{\"name\":0,\"type\":16,\"body\":20,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":22,\"lam\":{\"name\":0,\"type\":17,\"body\":4,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":23,\"lam\":{\"name\":0,\"type\":16,\"body\":22,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":3,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[3],\"ctors\":[4],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":4,\"levelParams\":[],\"type\":14,\"induct\":3,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":5,\"levelParams\":[17],\"type\":21,\"all\":[3],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":4,\"nfields\":0,\"rhs\":23}],\"k\":true,\"isUnsafe\":false}]}}\n",
            "{\"ie\":24,\"const\":{\"name\":6,\"us\":[2]}}\n",
            "{\"ie\":25,\"const\":{\"name\":7,\"us\":[2]}}\n",
            "{\"ie\":26,\"forallE\":{\"name\":0,\"type\":5,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":27,\"forallE\":{\"name\":0,\"type\":4,\"body\":26,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":28,\"forallE\":{\"name\":0,\"type\":2,\"body\":27,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":29,\"app\":{\"fn\":24,\"arg\":5}}\n",
            "{\"ie\":30,\"app\":{\"fn\":29,\"arg\":4}}\n",
            "{\"ie\":31,\"app\":{\"fn\":30,\"arg\":4}}\n",
            "{\"ie\":32,\"forallE\":{\"name\":0,\"type\":4,\"body\":31,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":33,\"forallE\":{\"name\":0,\"type\":2,\"body\":32,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":34,\"app\":{\"fn\":24,\"arg\":6}}\n",
            "{\"ie\":35,\"app\":{\"fn\":34,\"arg\":5}}\n",
            "{\"ie\":36,\"app\":{\"fn\":35,\"arg\":4}}\n",
            "{\"ie\":37,\"forallE\":{\"name\":0,\"type\":36,\"body\":3,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":38,\"forallE\":{\"name\":0,\"type\":5,\"body\":37,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":39,\"app\":{\"fn\":25,\"arg\":6}}\n",
            "{\"ie\":40,\"app\":{\"fn\":39,\"arg\":5}}\n",
            "{\"ie\":41,\"app\":{\"fn\":4,\"arg\":5}}\n",
            "{\"ie\":42,\"app\":{\"fn\":41,\"arg\":40}}\n",
            "{\"ie\":43,\"app\":{\"fn\":24,\"arg\":8}}\n",
            "{\"ie\":44,\"app\":{\"fn\":43,\"arg\":7}}\n",
            "{\"ie\":45,\"app\":{\"fn\":44,\"arg\":4}}\n",
            "{\"ie\":46,\"app\":{\"fn\":7,\"arg\":5}}\n",
            "{\"ie\":47,\"app\":{\"fn\":46,\"arg\":4}}\n",
            "{\"ie\":48,\"forallE\":{\"name\":0,\"type\":45,\"body\":47,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":49,\"forallE\":{\"name\":0,\"type\":7,\"body\":48,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":50,\"forallE\":{\"name\":0,\"type\":42,\"body\":49,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":51,\"forallE\":{\"name\":0,\"type\":38,\"body\":50,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":52,\"forallE\":{\"name\":0,\"type\":4,\"body\":51,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":53,\"forallE\":{\"name\":0,\"type\":2,\"body\":52,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":54,\"lam\":{\"name\":0,\"type\":42,\"body\":4,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":55,\"lam\":{\"name\":0,\"type\":38,\"body\":54,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":56,\"lam\":{\"name\":0,\"type\":4,\"body\":55,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":57,\"lam\":{\"name\":0,\"type\":2,\"body\":56,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":6,\"levelParams\":[17],\"type\":28,\"numParams\":2,\"numIndices\":1,\"all\":[6],\"ctors\":[7],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":7,\"levelParams\":[17],\"type\":33,\"induct\":6,\"cidx\":0,\"numParams\":2,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":8,\"levelParams\":[18,17],\"type\":53,\"all\":[6],\"numParams\":2,\"numIndices\":1,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":7,\"nfields\":0,\"rhs\":57}],\"k\":true,\"isUnsafe\":false}]}}\n",
            "{\"ie\":58,\"const\":{\"name\":9,\"us\":[]}}\n",
            "{\"ie\":59,\"const\":{\"name\":10,\"us\":[]}}\n",
            "{\"ie\":60,\"const\":{\"name\":11,\"us\":[]}}\n",
            "{\"ie\":61,\"const\":{\"name\":12,\"us\":[2]}}\n",
            "{\"ie\":62,\"forallE\":{\"name\":0,\"type\":58,\"body\":58,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":63,\"forallE\":{\"name\":0,\"type\":58,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":64,\"app\":{\"fn\":4,\"arg\":59}}\n",
            "{\"ie\":65,\"app\":{\"fn\":6,\"arg\":4}}\n",
            "{\"ie\":66,\"app\":{\"fn\":60,\"arg\":5}}\n",
            "{\"ie\":67,\"app\":{\"fn\":7,\"arg\":66}}\n",
            "{\"ie\":68,\"forallE\":{\"name\":0,\"type\":65,\"body\":67,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":69,\"forallE\":{\"name\":0,\"type\":58,\"body\":68,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":70,\"app\":{\"fn\":7,\"arg\":4}}\n",
            "{\"ie\":71,\"forallE\":{\"name\":0,\"type\":58,\"body\":70,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":72,\"forallE\":{\"name\":0,\"type\":69,\"body\":71,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":73,\"forallE\":{\"name\":0,\"type\":64,\"body\":72,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":74,\"forallE\":{\"name\":0,\"type\":63,\"body\":73,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":75,\"lam\":{\"name\":0,\"type\":69,\"body\":5,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":76,\"lam\":{\"name\":0,\"type\":64,\"body\":75,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":77,\"lam\":{\"name\":0,\"type\":63,\"body\":76,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":78,\"app\":{\"fn\":61,\"arg\":7}}\n",
            "{\"ie\":79,\"app\":{\"fn\":78,\"arg\":6}}\n",
            "{\"ie\":80,\"app\":{\"fn\":79,\"arg\":5}}\n",
            "{\"ie\":81,\"app\":{\"fn\":80,\"arg\":4}}\n",
            "{\"ie\":82,\"app\":{\"fn\":5,\"arg\":4}}\n",
            "{\"ie\":83,\"app\":{\"fn\":82,\"arg\":81}}\n",
            "{\"ie\":84,\"lam\":{\"name\":0,\"type\":58,\"body\":83,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":85,\"lam\":{\"name\":0,\"type\":69,\"body\":84,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":86,\"lam\":{\"name\":0,\"type\":64,\"body\":85,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":87,\"lam\":{\"name\":0,\"type\":63,\"body\":86,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":9,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[9],\"ctors\":[10,11],\"numNested\":0,\"isRec\":true,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":10,\"levelParams\":[],\"type\":58,\"induct\":9,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false},{\"name\":11,\"levelParams\":[],\"type\":62,\"induct\":9,\"cidx\":1,\"numParams\":0,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":12,\"levelParams\":[17],\"type\":74,\"all\":[9],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":2,\"rules\":[{\"ctor\":10,\"nfields\":0,\"rhs\":77},{\"ctor\":11,\"nfields\":1,\"rhs\":87}],\"k\":false,\"isUnsafe\":false}]}}\n",
            "{\"ie\":88,\"forallE\":{\"name\":0,\"type\":58,\"body\":62,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":89,\"lam\":{\"name\":0,\"type\":58,\"body\":59,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":90,\"lam\":{\"name\":0,\"type\":58,\"body\":89,\"binderInfo\":\"default\"}}\n",
            "{\"def\":{\"name\":13,\"levelParams\":[],\"type\":88,\"value\":90,\"hints\":{\"regular\":1},\"safety\":\"safe\",\"all\":[13]}}\n",
            "{\"ie\":91,\"const\":{\"name\":12,\"us\":[1]}}\n",
            "{\"ie\":92,\"forallE\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":93,\"lam\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":94,\"lam\":{\"name\":0,\"type\":0,\"body\":9,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":95,\"lam\":{\"name\":0,\"type\":58,\"body\":94,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":96,\"app\":{\"fn\":91,\"arg\":93}}\n",
            "{\"ie\":97,\"app\":{\"fn\":96,\"arg\":14}}\n",
            "{\"ie\":98,\"app\":{\"fn\":97,\"arg\":95}}\n",
            "{\"ie\":99,\"app\":{\"fn\":98,\"arg\":4}}\n",
            "{\"ie\":100,\"lam\":{\"name\":0,\"type\":58,\"body\":99,\"binderInfo\":\"default\"}}\n",
            "{\"def\":{\"name\":14,\"levelParams\":[],\"type\":92,\"value\":100,\"hints\":{\"regular\":2},\"safety\":\"safe\",\"all\":[14]}}\n",
            "{\"ie\":101,\"const\":{\"name\":6,\"us\":[1]}}\n",
            "{\"ie\":102,\"const\":{\"name\":7,\"us\":[1]}}\n",
            "{\"ie\":103,\"const\":{\"name\":13,\"us\":[]}}\n",
            "{\"ie\":104,\"natVal\":\"0\"}\n",
            "{\"ie\":105,\"natVal\":\"1\"}\n",
            "{\"ie\":106,\"natVal\":\"2\"}\n",
            "{\"ie\":107,\"app\":{\"fn\":103,\"arg\":4}}\n",
            "{\"ie\":108,\"app\":{\"fn\":107,\"arg\":105}}\n",
            "{\"ie\":109,\"app\":{\"fn\":101,\"arg\":58}}\n",
            "{\"ie\":110,\"app\":{\"fn\":109,\"arg\":104}}\n",
            "{\"ie\":111,\"app\":{\"fn\":110,\"arg\":108}}\n",
            "{\"ie\":112,\"forallE\":{\"name\":0,\"type\":58,\"body\":111,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":113,\"app\":{\"fn\":102,\"arg\":58}}\n",
            "{\"ie\":114,\"app\":{\"fn\":113,\"arg\":104}}\n",
            "{\"ie\":115,\"lam\":{\"name\":0,\"type\":58,\"body\":114,\"binderInfo\":\"default\"}}\n",
            "{\"thm\":{\"name\":15,\"levelParams\":[],\"type\":112,\"value\":115,\"all\":[15]}}\n",
        );
        let evil_suffix = concat!(
            "{\"ie\":116,\"const\":{\"name\":8,\"us\":[0,1]}}\n",
            "{\"ie\":117,\"const\":{\"name\":14,\"us\":[]}}\n",
            "{\"ie\":118,\"const\":{\"name\":15,\"us\":[]}}\n",
            "{\"ie\":119,\"app\":{\"fn\":110,\"arg\":4}}\n",
            "{\"ie\":120,\"app\":{\"fn\":117,\"arg\":5}}\n",
            "{\"ie\":121,\"lam\":{\"name\":0,\"type\":119,\"body\":120,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":122,\"lam\":{\"name\":0,\"type\":58,\"body\":121,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":123,\"app\":{\"fn\":118,\"arg\":105}}\n",
            "{\"ie\":124,\"app\":{\"fn\":116,\"arg\":58}}\n",
            "{\"ie\":125,\"app\":{\"fn\":124,\"arg\":104}}\n",
            "{\"ie\":126,\"app\":{\"fn\":125,\"arg\":122}}\n",
            "{\"ie\":127,\"app\":{\"fn\":126,\"arg\":15}}\n",
            "{\"ie\":128,\"app\":{\"fn\":127,\"arg\":106}}\n",
            "{\"ie\":129,\"app\":{\"fn\":128,\"arg\":123}}\n",
            "{\"thm\":{\"name\":16,\"levelParams\":[],\"type\":9,\"value\":129,\"all\":[16]}}\n",
        );
        let evil_ndjson = format!("{benign_prefix}{evil_suffix}");

        let evil_res = verify_ndjson_bytes(evil_ndjson.as_bytes(), true);
        assert_eq!(
            evil_res.status,
            VerifyStatus::Rejected,
            "WASM default mode must reject forged Nat.add -> False, got {evil_res:?}"
        );

        let benign_res = verify_ndjson_bytes(benign_prefix.as_bytes(), true);
        assert_eq!(
            benign_res.status,
            VerifyStatus::Accepted,
            "WASM default mode must accept benign theorem over custom Nat.add, got {benign_res:?}"
        );

        assert!(
            WasmSession::from_ndjson_bytes(evil_ndjson.as_bytes(), true, false).is_err(),
            "WasmSession default mode must reject forged Nat.add -> False"
        );
        let _sess = WasmSession::from_ndjson_bytes(benign_prefix.as_bytes(), true, false)
            .expect("WasmSession default mode must accept benign theorem over custom Nat.add");
        let pin_err = match WasmSession::from_ndjson_bytes(benign_prefix.as_bytes(), true, true) {
            Ok(_) => panic!("WasmSession check_builtins=true must reject forged Nat.add"),
            Err(err) => err,
        };
        assert!(
            pin_err.message.contains("BUILTIN_PIN_VIOLATION"),
            "expected BUILTIN_PIN_VIOLATION, got {pin_err:?}"
        );
    }
}
