//! Shared pure-safe (`#![forbid(unsafe_code)]`), zero-I/O verification helpers and stateful
//! [`VerifySession`] decoupled from both `flk-wasm` and `flk-ffi`.
//!
//! Compiles cleanly on `wasm32-unknown-unknown` and native targets, enabling both `flk-wasm`
//! (`cdylib` + `rlib`) and `flk-ffi` (C ABI / Python `ctypes`) to share one authoritative
//! implementation with zero crate coupling between WASM and native C FFI.

#![forbid(unsafe_code)]

use flk_builtins_audit::{verify_builtins, verify_builtins_direct, BuiltinsPinWatchlist};
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{KernelError, KernelOutcome, NameId};
use flk_kernel::decl::{
    topo_sort_arena_range_with_upgrades, topo_sort_olean_arena, CheckConfig, CheckStats,
};
use flk_kernel::{
    check_arena_v2, check_arena_v2_consuming, check_direct_program, CheckPolicy, DirectProgram,
    V2Session,
};

pub use crate::axiom_audit::ndjson_error_to_outcome;
use crate::axiom_audit::{collect_transitive_axioms_for_roots_with_lazy, LazyAxiomTracker};
use crate::parse::kproof::{load_kproof_bytes, load_kproof_overlay_daemon_with_demoted_bytes};
use crate::parse::ndjson::{
    check_ndjson_bytes_with_config, parse_ndjson_direct, parse_ndjson_with_policy,
};
use crate::parse::olean::load_olean_into_arena;
use crate::parse::reexport::collect_arena_axioms;
use crate::receipt::is_compiler_trust_axiom;
use crate::snapshot::{decode_snapshot_bytes, SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS};

/// Outcome classification matching the CLI / Arena exit-code contract.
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
    pub fn from_outcome(outcome: KernelOutcome, total_decls: usize, safe_checked: usize) -> Self {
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
    let mut axioms = if collect_axioms {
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
    if !matches!(outcome, KernelOutcome::Accepted) {
        axioms.clear();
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
/// `FLKSNAP\x01`/`FLKSNAP\x02` snapshot payload.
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
    lazy_axioms: Option<LazyAxiomTracker>,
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
                    lazy_axioms: None,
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
            lazy_axioms: None,
        }
    }

    /// Restore a stateful session from a trusted, pre-verified `FLKSNAP` snapshot payload
    /// without re-typechecking base declarations. Rejects `--lazy-proofs` snapshots by default;
    /// call [`Self::from_snapshot_bytes_with_options`] with `allow_lazy_v2 = true` to opt in to
    /// verified `FLKSNAP\x02` `--lazy-proofs` snapshots carrying `SEC_LAZY_META`.
    pub fn from_snapshot_bytes(
        bytes: &[u8],
        decode_threads: usize,
        session_threads: usize,
    ) -> Result<Self, Box<(KernelOutcome, CheckStats)>> {
        Self::from_snapshot_bytes_with_options(bytes, decode_threads, session_threads, false)
    }

    /// Restore a stateful session from a trusted, pre-verified `FLKSNAP\x01`/`FLKSNAP\x02`
    /// snapshot payload.
    ///
    /// When `allow_lazy_v2` is `true`, verified `FLKSNAP\x02` `--lazy-proofs` snapshots with
    /// complete `SEC_LAZY_META` (`elided_proof_deps` + `stripped_val_deps` +
    /// `demoted_theorem_slots`) are restored with full cross-wave cycle detection and transitive
    /// axiom tracking. Legacy v1 lazy snapshots lacking `SEC_LAZY_META` are unconditionally
    /// rejected even when `allow_lazy_v2` is `true`.
    pub fn from_snapshot_bytes_with_options(
        bytes: &[u8],
        decode_threads: usize,
        session_threads: usize,
        allow_lazy_v2: bool,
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
        let is_lazy = (loaded.meta.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS) != 0;
        let (lazy_axioms, elided_deps) = if is_lazy {
            if !allow_lazy_v2 {
                return Err(Box::new((
                    KernelOutcome::Rejected(KernelError::new(
                        "SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON",
                        "cannot create stateful session from a --lazy-proofs snapshot without opt-in verified FLKSNAP v2 lazy mode",
                    )),
                    CheckStats::default(),
                )));
            }
            let Some(lm) = loaded.lazy_meta else {
                return Err(Box::new((
                    KernelOutcome::Rejected(KernelError::new(
                        "SNAPSHOT_LAZY_V1_UNSUPPORTED",
                        "cannot create stateful session from a legacy v1 --lazy-proofs snapshot (SEC_LAZY_META elided proof dependency graph is missing)",
                    )),
                    CheckStats::default(),
                )));
            };
            let tracker = LazyAxiomTracker::from_snapshot_meta(&lm);
            (Some(tracker), lm.elided_proof_deps)
        } else {
            (None, Vec::new())
        };
        let config = CheckConfig {
            num_threads: session_threads,
            policy: loaded.meta.policy,
            ..CheckConfig::default()
        };
        let (res, stats) = if elided_deps.is_empty() {
            V2Session::from_verified_snapshot(&loaded.arena, config)
        } else {
            V2Session::from_verified_snapshot_with_elided_deps(&loaded.arena, config, &elided_deps)
        };
        match res {
            Ok(session) => Ok(Self {
                arena: loaded.arena,
                session,
                base_builtins_verified: false,
                watchlist: None,
                lazy_axioms,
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
        let arena = match parse_ndjson_with_policy(bytes, policy_from_strict(strict_arena)) {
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

    /// Whether this session is backed by a verified `--lazy-proofs` `FLKSNAP\x02` snapshot.
    pub fn is_lazy_snapshot_base(&self) -> bool {
        self.lazy_axioms.is_some()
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
        let demoted_slots = self
            .lazy_axioms
            .as_ref()
            .map(|la| &la.demoted_theorem_slots);
        let mut merge_delta = match load_kproof_overlay_daemon_with_demoted_bytes(
            bytes,
            &mut self.arena,
            &mut root_names,
            demoted_slots,
        ) {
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

        let (mut outcome, stats) = self.session.check_delta_ephemeral_with_policy(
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
            collect_transitive_axioms_for_roots_with_lazy(
                &self.arena,
                &root_names,
                &merge_delta.extra_theorems,
                self.lazy_axioms.as_ref(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot::{encode_snapshot_v2_bytes, SnapshotLazyMeta, SnapshotSaveOptions};
    use flk_ir::types::{BinderInfo, Decl, LevelId};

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

    fn push_name_str(buf: &mut Vec<u8>, parent: u64, s: &str) {
        buf.push(1);
        put_var_u64(buf, parent);
        put_var_u64(buf, s.len() as u64);
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn verify_kproof_outcome_clears_axioms_when_rejected() {
        // Standalone `.kproof` containing an axiom `Ax : Prop` plus an ill-typed theorem
        // `BadThm : Ax := Prop`. Must reject and return an empty axiom list.
        let mut names = Vec::new();
        push_name_str(&mut names, 0, "ModRej"); // 1
        push_name_str(&mut names, 0, "Ax"); // 2
        push_name_str(&mut names, 0, "BadThm"); // 3

        let mut exprs = Vec::new();
        // 0: Sort(0) = Prop
        exprs.push(1);
        put_var_u64(&mut exprs, 0);
        // 1: Const(Ax, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 2);
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        // Axiom Ax : Prop
        consts.push(3);
        put_var_u64(&mut consts, 2);
        put_var_u64(&mut consts, 0); // lps
        put_var_u64(&mut consts, 0); // ty = Prop
        consts.push(0); // is_unsafe = false
                        // Theorem BadThm : Ax := Prop (ill-typed)
        consts.push(0);
        put_var_u64(&mut consts, 3);
        put_var_u64(&mut consts, 0); // lps
        put_var_u64(&mut consts, 1); // ty = Const(Ax)
        put_var_u64(&mut consts, 0); // val = Prop (ill-typed)
        put_var_u64(&mut consts, 1); // all len
        put_var_u64(&mut consts, 3);

        let mut kp = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut kp, 4); // anon + 3 names
        kp.extend_from_slice(&names);
        put_var_u64(&mut kp, 1); // level zero
        put_var_u64(&mut kp, 2); // 2 exprs
        kp.extend_from_slice(&exprs);
        put_var_u64(&mut kp, 1); // module = ModRej
        put_var_u64(&mut kp, 0); // extras
        put_var_u64(&mut kp, 2); // 2 constants
        kp.extend_from_slice(&consts);

        let (outcome, _, axioms) = verify_kproof_outcome(&kp, false, 1, true);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(_)),
            "expected Rejected, got {outcome:?}"
        );
        assert!(
            axioms.is_empty(),
            "rejected standalone .kproof must not leak non-empty axioms: {axioms:?}"
        );
    }

    #[test]
    fn issue581_lazy_v2_overlay_accepts_non_prop_cheap_demoted_axiom_reexport() {
        // Base arena:
        // - slot 0: `sorryAx : Prop` (axiom)
        // - slot 1: `PolyThm : ∀ (P : Prop), P → P` (verified theorem demoted to Decl::Axiom)
        //   Its type ends in `BVar(1)`, which is NOT syntactically `is_prop_cheap`.
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let bvar0 = arena.intern_bvar(0);
        let bvar1 = arena.intern_bvar(1);
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_p_binder = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_h_binder = arena.intern_name_str(NameId::ANONYMOUS, "h");
        let n_poly_thm = arena.intern_name_str(NameId::ANONYMOUS, "PolyThm");
        let p_to_p = arena.intern_forall(n_h_binder, bvar0, bvar1, BinderInfo::Default);
        let poly_ty = arena.intern_forall(n_p_binder, prop, p_to_p, BinderInfo::Default);

        arena.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        }); // slot 0
        arena.push_decl(Decl::Axiom {
            name: n_poly_thm,
            level_params: Box::default(),
            ty: poly_ty,
            is_unsafe: false,
        }); // slot 1 (demoted verified theorem)

        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["LazyPolyBase".to_string()],
            provenance: &[],
            threads: 1,
        };
        let lazy_meta = SnapshotLazyMeta {
            demoted_theorem_slots: vec![1],
            elided_proof_deps: vec![(1, vec![0])],
            stripped_val_deps: vec![(1, vec![0])],
        };
        let (snap_bytes, _) =
            encode_snapshot_v2_bytes(&arena, &opts, Some(&lazy_meta)).expect("encode v2 lazy");

        // `.kproof` overlay re-exporting `PolyThm` as an imported `Decl::Axiom` stub with type
        // `∀ (P : Prop), P → P`, plus a theorem `UserPoly : ∀ (P : Prop), P → P := PolyThm`.
        let mut names = Vec::new();
        push_name_str(&mut names, 0, "OverlayPoly"); // 1
        push_name_str(&mut names, 0, "P"); // 2
        push_name_str(&mut names, 0, "h"); // 3
        push_name_str(&mut names, 0, "PolyThm"); // 4
        push_name_str(&mut names, 0, "UserPoly"); // 5

        let mut exprs = Vec::new();
        // 0: Sort(0) = Prop
        exprs.push(1);
        put_var_u64(&mut exprs, 0);
        // 1: BVar(0)
        exprs.push(0);
        put_var_u64(&mut exprs, 0);
        // 2: BVar(1)
        exprs.push(0);
        put_var_u64(&mut exprs, 1);
        // 3: ForallE(h, BVar(0), BVar(1), Default) = P -> P
        exprs.push(5);
        put_var_u64(&mut exprs, 3);
        put_var_u64(&mut exprs, 1);
        put_var_u64(&mut exprs, 2);
        exprs.push(0);
        // 4: ForallE(P, Prop, P -> P, Default) = ∀ (P : Prop), P -> P
        exprs.push(5);
        put_var_u64(&mut exprs, 2);
        put_var_u64(&mut exprs, 0);
        put_var_u64(&mut exprs, 3);
        exprs.push(0);
        // 5: Const(PolyThm, [])
        exprs.push(2);
        put_var_u64(&mut exprs, 4);
        put_var_u64(&mut exprs, 0);

        let mut consts = Vec::new();
        // Re-exported Axiom stub for PolyThm
        consts.push(3);
        put_var_u64(&mut consts, 4);
        put_var_u64(&mut consts, 0); // lps
        put_var_u64(&mut consts, 4); // ty = ∀ (P : Prop), P -> P
        consts.push(0); // is_unsafe = false
                        // Theorem UserPoly : ∀ (P : Prop), P -> P := PolyThm
        consts.push(0);
        put_var_u64(&mut consts, 5);
        put_var_u64(&mut consts, 0); // lps
        put_var_u64(&mut consts, 4); // ty
        put_var_u64(&mut consts, 5); // val = Const(PolyThm)
        put_var_u64(&mut consts, 1); // all len
        put_var_u64(&mut consts, 5);

        let mut kp = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut kp, 6); // anon + 5 names
        kp.extend_from_slice(&names);
        put_var_u64(&mut kp, 1); // level zero
        put_var_u64(&mut kp, 6); // 6 exprs
        kp.extend_from_slice(&exprs);
        put_var_u64(&mut kp, 1); // module
        put_var_u64(&mut kp, 0); // extras
        put_var_u64(&mut kp, 2); // 2 constants
        kp.extend_from_slice(&consts);

        let mut sess = VerifySession::from_snapshot_bytes_with_options(&snap_bytes, 1, 1, true)
            .expect("lazy v2 snapshot must load");
        assert!(sess.is_lazy_snapshot_base());
        assert_eq!(sess.base_decls(), 2);

        let (outcome, _stats, axioms) = sess.check_kproof_bytes_with_axioms(&kp, false, 1);
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "demoted non-is_prop_cheap Axiom re-export must be accepted, got {outcome:?}"
        );
        assert!(
            axioms.iter().any(|a| a == "sorryAx"),
            "must recover stripped sorryAx dep: {axioms:?}"
        );
        assert!(
            !axioms.iter().any(|a| a == "PolyThm"),
            "demoted verified theorem must not be reported as axiom: {axioms:?}"
        );
        assert_eq!(sess.base_decls(), 2, "base must roll back cleanly");
    }

    #[test]
    fn issue581_lazy_v2_overlay_routes_demoted_theorem_reexport_as_extra_thm_not_upgrade() {
        // Base arena:
        // - slot 0: `P : Prop`
        // - slot 1: `sorryAx : P`
        // - slot 2: `BaseThm : P` (verified theorem demoted to Decl::Axiom, stripped dep on slot 1)
        // - slot 3: `LaterAx : P` (declared AFTER slot 2!)
        //
        // Overlay re-exports `BaseThm` as a `Decl::Theorem` whose proof references `LaterAx`
        // (slot 3 > slot 2). Without `demoted_theorem_slots`, reexport.rs routes via
        // `Step::Upgrade` (mutating slot 2 in place), which fails against base prefix `0..2`
        // AND would invalidate `V2Session::cached_prim` on rollback!
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_base_thm = arena.intern_name_str(NameId::ANONYMOUS, "BaseThm");
        let n_later = arena.intern_name_str(NameId::ANONYMOUS, "LaterAx");
        let e_p = arena.intern_const(n_p, &[]);

        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        }); // slot 0
        arena.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        }); // slot 1
        arena.push_decl(Decl::Axiom {
            name: n_base_thm,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        }); // slot 2 (demoted verified theorem)
        arena.push_decl(Decl::Axiom {
            name: n_later,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        }); // slot 3 (declared after BaseThm)

        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["LazyUpgradeBase".to_string()],
            provenance: &[],
            threads: 1,
        };
        let lazy_meta = SnapshotLazyMeta {
            demoted_theorem_slots: vec![2],
            elided_proof_deps: vec![(2, vec![1])],
            stripped_val_deps: vec![(2, vec![1])],
        };
        let (snap_bytes, _) =
            encode_snapshot_v2_bytes(&arena, &opts, Some(&lazy_meta)).expect("encode v2 lazy");

        // Overlay 1: re-export `BaseThm` as `Decl::Theorem` referencing `LaterAx` (slot 3).
        let build_thm_kp = |mod_name: &str, thm_name: &str, ref_name: &str| {
            let mut names = Vec::new();
            push_name_str(&mut names, 0, mod_name); // 1
            push_name_str(&mut names, 0, "P"); // 2
            push_name_str(&mut names, 0, ref_name); // 3
            push_name_str(&mut names, 0, thm_name); // 4

            let mut exprs = Vec::new();
            // 0: Const(P, [])
            exprs.push(2);
            put_var_u64(&mut exprs, 2);
            put_var_u64(&mut exprs, 0);
            // 1: Const(ref_name, [])
            exprs.push(2);
            put_var_u64(&mut exprs, 3);
            put_var_u64(&mut exprs, 0);

            let mut consts = Vec::new();
            consts.push(0); // Theorem
            put_var_u64(&mut consts, 4);
            put_var_u64(&mut consts, 0); // lps
            put_var_u64(&mut consts, 0); // ty = P
            put_var_u64(&mut consts, 1); // val = ref_name
            put_var_u64(&mut consts, 1); // all len
            put_var_u64(&mut consts, 4);

            let mut kp = Vec::from(*b"KPRF\x01");
            put_var_u64(&mut kp, 5); // anon + 4 names
            kp.extend_from_slice(&names);
            put_var_u64(&mut kp, 1); // level zero
            put_var_u64(&mut kp, 2); // 2 exprs
            kp.extend_from_slice(&exprs);
            put_var_u64(&mut kp, 1); // module
            put_var_u64(&mut kp, 0); // extras
            put_var_u64(&mut kp, 1); // 1 constant
            kp.extend_from_slice(&consts);
            kp
        };

        let reexport_thm_kp = build_thm_kp("OverlayReexportThm", "BaseThm", "LaterAx");
        let followup_kp = build_thm_kp("OverlayFollowup", "UserAfterRollback", "BaseThm");

        // Direct invariant check: with demoted_theorem_slots={2}, overlay MUST route via
        // `Step::ExtraThm` with zero `upgraded_base_undo` (so rollback never invalidates
        // `V2Session::cached_prim`).
        let mut sess = VerifySession::from_snapshot_bytes_with_options(&snap_bytes, 1, 1, true)
            .expect("lazy v2 snapshot must load");
        assert_eq!(sess.base_decls(), 4);
        {
            let ckpt = sess.arena.checkpoint();
            let mut roots = Vec::new();
            let demoted = sess
                .lazy_axioms
                .as_ref()
                .map(|la| &la.demoted_theorem_slots);
            let (_, mut delta) = load_kproof_overlay_daemon_with_demoted_bytes(
                &reexport_thm_kp,
                &mut sess.arena,
                &mut roots,
                demoted,
            )
            .expect("overlay load with demoted slots must succeed");
            assert!(
                delta.upgraded_base_undo.is_empty(),
                "demoted theorem re-export must NOT route via Step::Upgrade: {:?}",
                delta.upgraded_base_undo
            );
            assert_eq!(
                delta.extra_theorems.len(),
                1,
                "demoted theorem re-export must route via Step::ExtraThm"
            );
            delta.restore_base(&mut sess.arena);
            sess.arena.rollback(ckpt);
        }

        // End-to-end check on VerifySession: accepts `BaseThm := LaterAx`, rolls back cleanly.
        let (outcome1, _, axioms1) =
            sess.check_kproof_bytes_with_axioms(&reexport_thm_kp, false, 1);
        assert!(
            matches!(outcome1, KernelOutcome::Accepted),
            "demoted theorem re-export referencing later base decl must be accepted: {outcome1:?}"
        );
        assert!(
            axioms1.iter().any(|a| a == "LaterAx"),
            "extra_theorem proof dependency LaterAx must be audited: {axioms1:?}"
        );
        assert_eq!(sess.base_decls(), 4, "base must roll back cleanly");

        // Follow-up overlay referencing `BaseThm` proves base slot 2 and lazy metadata remain intact.
        let (outcome2, _, axioms2) = sess.check_kproof_bytes_with_axioms(&followup_kp, false, 1);
        assert!(
            matches!(outcome2, KernelOutcome::Accepted),
            "follow-up overlay after rollback must be accepted: {outcome2:?}"
        );
        assert!(
            axioms2.iter().any(|a| a == "sorryAx"),
            "stripped dep sorryAx must remain intact after rollback: {axioms2:?}"
        );
        assert!(
            !axioms2.iter().any(|a| a == "BaseThm"),
            "BaseThm must remain classified as a demoted theorem: {axioms2:?}"
        );
        assert_eq!(sess.base_decls(), 4);
    }
}
