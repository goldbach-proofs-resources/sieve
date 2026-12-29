//! Ring 0 Authoritative Trusted Computing Base (`tcb_core`).
//!
//! Contains ONLY the minimal Calculus of Inductive Constructions (CIC) type checker,
//! definitional equality, reduction, universe level algebra, inductive/quotient
//! verification, literal canonical validation, and unified `Val`-domain heap.
//!
//! Architectural invariant (enforced at compile time by `--no-default-features --features minimal-tcb`):
//! - 100% `#![forbid(unsafe_code)]`, zero I/O, `wasm32-unknown-unknown` clean.
//! - Zero dependency on Ring 1 accelerators (`compute/`, `nat_fast`, `telescope`, `copies`,
//!   parallel/locality `scheduler`, `prim_cert`), interacting strictly through the zero-size /
//!   sequential stubs exposed by `crate::accel_vm` when `accel-vm` is disabled.

pub(crate) mod capture;
pub(crate) mod check;
pub mod decl;
pub(crate) mod equality;
pub(crate) mod error;
pub(crate) mod eval;
pub(crate) mod heap;
pub(crate) mod index;
pub(crate) mod inductive;
pub(crate) mod infer;
pub mod level;
pub(crate) mod locals;
pub(crate) mod nat;
pub(crate) mod quot;
pub(crate) mod reduce;
pub(crate) mod replace;

#[cfg(test)]
mod ring0_isolation_tests {
    use crate::arena::intern::{ExprInput, GlobalArena};
    use crate::decl::CheckConfig;
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, KernelOutcome, LevelId, LevelNode, NameId,
        ReducibilityHints,
    };
    use crate::{check_arena_v2, CheckPolicy};

    #[test]
    fn issue546_ring0_tcb_core_checks_valid_and_rejects_ill_typed_standalone() {
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let c_p = a.intern_expr(ExprInput::Const {
            name: n_p,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let bv0 = a.intern_expr(ExprInput::BVar(0));
        let pi_pp = a.intern_expr(ExprInput::ForallE {
            binder_name: x_nm,
            domain_ty: c_p,
            body: c_p,
            binder_info: BinderInfo::Default,
        });
        let lam_id = a.intern_expr(ExprInput::Lam {
            binder_name: x_nm,
            domain_ty: c_p,
            body: bv0,
            binder_info: BinderInfo::Default,
        });
        let n_id = a.intern_name_str(NameId::ANONYMOUS, "idP");
        a.push_decl(Decl::Theorem {
            name: n_id,
            level_params: Box::default(),
            ty: pi_pp,
            val: lam_id,
            all: Box::new([n_id]),
        });
        a.finalize_readonly();

        let (outcome, stats) = check_arena_v2(
            &a,
            CheckConfig {
                policy: CheckPolicy::StrictArena,
                num_threads: 1,
                ..CheckConfig::default()
            },
        );
        assert!(matches!(outcome, KernelOutcome::Accepted));
        assert_eq!(stats.safe_checked, 2);

        // Ill-typed definition (`Type 0 : Prop`) must be rejected by Ring 0 alone.
        let mut bad = GlobalArena::new_uninterned();
        let prop_b = bad.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l1_b = bad.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0_b = bad.intern_expr(ExprInput::Sort(l1_b));
        let n_bad = bad.intern_name_str(NameId::ANONYMOUS, "badProp");
        bad.push_decl(Decl::Definition {
            name: n_bad,
            level_params: Box::default(),
            ty: prop_b,
            val: type0_b,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bad]),
        });
        bad.finalize_readonly();
        let (bad_outcome, _) = check_arena_v2(&bad, CheckConfig::default());
        assert!(
            matches!(bad_outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "Ring 0 must reject Type 0 : Prop, got {bad_outcome:?}"
        );

        // Exercise `nat_fast` API in both Ring 0 pure-BigUint fallback and Ring 1 `accel-vm` modes.
        assert_eq!(crate::nat_fast::gcd_u64(48, 18), 6);
        let p = crate::nat_fast::NatVal::Small(2)
            .checked_pow(&crate::nat_fast::NatVal::Small(100))
            .expect("2^100 within bit cap");
        assert_eq!(p.bit_len(), 101);
    }
}
