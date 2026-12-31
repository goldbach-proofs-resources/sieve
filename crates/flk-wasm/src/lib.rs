//! Zero-I/O WebAssembly (`cdylib` + `rlib`) verification entrypoints for `fast-lean-kernel`.
//!
//! Compiles cleanly on `wasm32-unknown-unknown` with zero OS I/O and zero `unsafe` blocks:
//! core verification crates remain `#![forbid(unsafe_code)]`, while this crate enforces
//! `#![deny(unsafe_code)]` with `#[allow(unsafe_code)]` scoped exclusively to each `#[no_mangle]`
//! WASM32 export symbol in [`wasm_abi`].

#![deny(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

pub mod wasm_abi;

pub use flk_frontend::verify::{
    check_config, check_direct_and_collect_axioms, ndjson_error_to_outcome, policy_from_strict,
    verify_kproof_bytes, verify_kproof_outcome, verify_ndjson_bytes, verify_ndjson_direct_outcome,
    verify_olean_bytes, verify_olean_outcome, verify_snapshot_bytes, VerifyResult, VerifySession,
    VerifyStatus,
};

/// Stateful zero-I/O single-threaded verification session for WASM hosts.
pub struct WasmSession(VerifySession);

impl WasmSession {
    /// Create an empty stateful session ready to check standalone `.kproof` bundles.
    pub fn new_empty(strict_arena: bool) -> Self {
        Self(VerifySession::new_empty(strict_arena))
    }

    /// Restore a stateful session from a trusted, pre-verified `FLKSNAP` snapshot payload
    /// without re-typechecking base declarations. Rejects `--lazy-proofs` snapshots by default;
    /// use [`Self::from_snapshot_bytes_with_options`] with `allow_lazy_v2 = true` to opt in to
    /// verified `FLKSNAP\x02` `--lazy-proofs` snapshots carrying `SEC_LAZY_META`.
    pub fn from_snapshot_bytes(bytes: &[u8]) -> Result<Self, VerifyResult> {
        Self::from_snapshot_bytes_with_options(bytes, false)
    }

    /// Restore a stateful session from a trusted, pre-verified `FLKSNAP\x01`/`FLKSNAP\x02`
    /// snapshot payload, optionally allowing verified `FLKSNAP\x02` `--lazy-proofs` snapshots
    /// carrying `SEC_LAZY_META` (`allow_lazy_v2 = true`). Legacy v1 lazy snapshots are always
    /// rejected.
    pub fn from_snapshot_bytes_with_options(
        bytes: &[u8],
        allow_lazy_v2: bool,
    ) -> Result<Self, VerifyResult> {
        VerifySession::from_snapshot_bytes_with_options(bytes, 1, 1, allow_lazy_v2)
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

    /// Whether this session is backed by a verified `--lazy-proofs` `FLKSNAP\x02` snapshot.
    pub fn is_lazy_snapshot_base(&self) -> bool {
        self.0.is_lazy_snapshot_base()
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
    use flk_frontend::snapshot::SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS;
    use flk_ir::arena::intern::GlobalArena;
    use flk_ir::types::NameId;
    use flk_kernel::CheckPolicy;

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

    #[test]
    fn issue574_wasm_abi_and_verified_lazy_v2_snapshot_opt_in() {
        use crate::wasm_abi::WasmAbiState;
        use flk_frontend::snapshot::{
            encode_snapshot_bytes, encode_snapshot_v2_bytes, SnapshotLazyMeta, SnapshotSaveOptions,
        };
        use flk_ir::types::{Decl, LevelId};

        // Build a base arena where slot 2 (`BaseThm : P`) was a verified theorem demoted to an
        // axiom during `--lazy-proofs`, with stripped proof dependency on slot 1 (`sorryAx`).
        let mut arena = GlobalArena::new_uninterned();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_base_thm = arena.intern_name_str(NameId::ANONYMOUS, "BaseThm");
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

        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["LazyV2".to_string()],
            provenance: &[],
            threads: 1,
        };
        let lazy_meta = SnapshotLazyMeta {
            demoted_theorem_slots: vec![2],
            elided_proof_deps: vec![(2, vec![1])],
            stripped_val_deps: vec![(2, vec![1])],
        };
        let (v2_lazy, _) =
            encode_snapshot_v2_bytes(&arena, &opts, Some(&lazy_meta)).expect("encode v2 lazy");
        let (v1_lazy, _) = encode_snapshot_bytes(&arena, &opts).expect("encode v1 lazy");

        // 1. Default opt-out rejects v2 lazy snapshot.
        let err_default = match WasmSession::from_snapshot_bytes(&v2_lazy) {
            Ok(_) => panic!("default from_snapshot_bytes must reject lazy v2"),
            Err(err) => err,
        };
        assert!(err_default
            .message
            .contains("SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON"));

        // 2. Opt-in still rejects legacy v1 lazy snapshot lacking SEC_LAZY_META.
        let err_v1 = match WasmSession::from_snapshot_bytes_with_options(&v1_lazy, true) {
            Ok(_) => panic!("allow_lazy_v2 must still reject v1 lazy snapshots"),
            Err(err) => err,
        };
        assert!(err_v1.message.contains("SNAPSHOT_LAZY_V1_UNSUPPORTED"));

        // 3. Opt-in accepts verified FLKSNAP v2 lazy snapshot and tracks transitive `sorryAx`
        //    through the stripped theorem slot while NOT reporting `BaseThm` itself as an axiom!
        let mut sess = WasmSession::from_snapshot_bytes_with_options(&v2_lazy, true)
            .expect("verified FLKSNAP v2 lazy snapshot must restore");
        assert!(sess.is_lazy_snapshot_base());
        assert_eq!(sess.base_decls(), 3);
        let kp = build_kproof_theorem_using_base_axiom("M", "P", "BaseThm", "UserThm", false);
        let (res, axioms) = sess.check_kproof_bytes_with_axioms(&kp, false);
        assert_eq!(res.status, VerifyStatus::Accepted, "msg={}", res.message);
        assert!(
            axioms.iter().any(|a| a == "sorryAx"),
            "must transitively recover stripped sorryAx dep: {axioms:?}"
        );
        assert!(
            !axioms.iter().any(|a| a == "BaseThm"),
            "demoted verified theorem must not be reported as an axiom: {axioms:?}"
        );

        // 4. Exercise pure-safe WasmAbiState handle round-trip (alloc -> write -> verify -> free).
        let mut abi = WasmAbiState::new();
        let ver_h = abi.version_alloc();
        assert!(ver_h > 0);
        assert_eq!(
            abi.buf_as_slice(ver_h).unwrap(),
            env!("CARGO_PKG_VERSION").as_bytes()
        );
        abi.buf_free(ver_h);

        let snap_h = abi.buf_alloc(v2_lazy.len() as u32);
        abi.buf_as_mut_slice(snap_h)
            .unwrap()
            .copy_from_slice(&v2_lazy);
        let sess_h = abi.session_from_snapshot(snap_h, true);
        assert!(sess_h > 0);
        assert_eq!(abi.session_base_decls(sess_h), 3);

        let kp_h = abi.buf_alloc(kp.len() as u32);
        abi.buf_as_mut_slice(kp_h).unwrap().copy_from_slice(&kp);
        let out_h = abi.session_check_kproof(sess_h, kp_h, false);
        let json = std::str::from_utf8(abi.buf_as_slice(out_h).unwrap()).unwrap();
        assert!(json.contains("\"status\":0"), "json={json}");
        assert!(json.contains("\"sorryAx\""), "json={json}");
        assert!(!json.contains("\"BaseThm\""), "json={json}");
        abi.buf_free(out_h);
        abi.buf_free(kp_h);
        abi.buf_free(snap_h);
        abi.session_free(sess_h);
    }

    #[test]
    fn issue581_wasm_abi_checks_buf_capacity_before_alloc_and_hides_rejected_kproof_axioms() {
        use crate::wasm_abi::{WasmAbiState, MAX_WASM_BUF_BYTES};

        // 1. Rejected standalone `.kproof` with an axiom must emit empty `used_axioms`.
        let mut names = Vec::new();
        let push_str = |buf: &mut Vec<u8>, parent: u64, s: &str| {
            buf.push(1);
            put_var_u64(buf, parent);
            put_var_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut names, 0, "RejWasm"); // 1
        push_str(&mut names, 0, "SecretAx"); // 2
        push_str(&mut names, 0, "BadThm"); // 3

        let mut exprs = Vec::new();
        exprs.push(1);
        put_var_u64(&mut exprs, 0); // 0: Sort(0)
        exprs.push(2);
        put_var_u64(&mut exprs, 2);
        put_var_u64(&mut exprs, 0); // 1: Const(SecretAx)

        let mut consts = Vec::new();
        consts.push(3); // Axiom SecretAx : Prop
        put_var_u64(&mut consts, 2);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 0);
        consts.push(0);
        consts.push(0); // Theorem BadThm : SecretAx := Prop (ill-typed)
        put_var_u64(&mut consts, 3);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 0);
        put_var_u64(&mut consts, 1);
        put_var_u64(&mut consts, 3);

        let mut rej_kp = Vec::from(*b"KPRF\x01");
        put_var_u64(&mut rej_kp, 4);
        rej_kp.extend_from_slice(&names);
        put_var_u64(&mut rej_kp, 1);
        put_var_u64(&mut rej_kp, 2);
        rej_kp.extend_from_slice(&exprs);
        put_var_u64(&mut rej_kp, 1);
        put_var_u64(&mut rej_kp, 0);
        put_var_u64(&mut rej_kp, 2);
        rej_kp.extend_from_slice(&consts);

        let mut abi = WasmAbiState::new();
        let kp_h = abi.buf_alloc(rej_kp.len() as u32);
        abi.buf_as_mut_slice(kp_h).unwrap().copy_from_slice(&rej_kp);
        let out_h = abi.verify_kproof(kp_h, false);
        let json = std::str::from_utf8(abi.buf_as_slice(out_h).unwrap()).unwrap();
        assert!(json.contains("\"status\":1"), "json={json}");
        assert!(json.ends_with("\"used_axioms\":[]}"), "json={json}");
        abi.buf_free(out_h);
        abi.buf_free(kp_h);

        // 2. Exhausting buffer handle slots fails immediately BEFORE allocating MAX_WASM_BUF_BYTES.
        let mut handles = Vec::new();
        loop {
            let h = abi.buf_alloc(0);
            if h == 0 {
                break;
            }
            handles.push(h);
        }
        assert_eq!(handles.len(), 4096);
        assert_eq!(
            abi.buf_alloc(MAX_WASM_BUF_BYTES as u32),
            0,
            "full handle table must fail before reserving 256 MiB"
        );
        abi.buf_free(handles.pop().unwrap());
        let reused = abi.buf_alloc(4);
        assert!(reused > 0, "freeing one handle slot must allow allocation");
        abi.buf_free(reused);
        for h in handles {
            abi.buf_free(h);
        }
    }
}
