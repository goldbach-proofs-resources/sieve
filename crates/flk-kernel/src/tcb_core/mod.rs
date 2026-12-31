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

    #[test]
    fn issue575_ring0_minimal_tcb_handles_delta_iota_proj_and_defeq_without_ring1() {
        use crate::types::{ConstructorInfo, InductiveInfo, RecursorInfo, RecursorRule};

        let mut a = GlobalArena::new_uninterned();
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let u_n = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(u_n));
        let prop = a.intern_expr(ExprInput::Sort(l0));
        let type0 = a.intern_expr(ExprInput::Sort(l1));
        let sort_u = a.intern_expr(ExprInput::Sort(lu));

        let n_box = a.intern_name_str(NameId::ANONYMOUS, "PBox");
        let n_mk = a.intern_name_str(n_box, "mk");
        let n_rec = a.intern_name_str(n_box, "rec");
        let n_alpha = a.intern_name_str(NameId::ANONYMOUS, "α");
        let n_val = a.intern_name_str(NameId::ANONYMOUS, "val");
        let n_motive = a.intern_name_str(NameId::ANONYMOUS, "motive");
        let n_minor = a.intern_name_str(NameId::ANONYMOUS, "mk_case");
        let n_t = a.intern_name_str(NameId::ANONYMOUS, "t");
        let n_wrap = a.intern_name_str(NameId::ANONYMOUS, "wrap");
        let n_proj_def = a.intern_name_str(NameId::ANONYMOUS, "unwrap_wrap");

        let b0 = a.intern_expr(ExprInput::BVar(0));
        let b1 = a.intern_expr(ExprInput::BVar(1));
        let b2 = a.intern_expr(ExprInput::BVar(2));
        let c_box = a.intern_expr(ExprInput::Const {
            name: n_box,
            levels: &[],
        });
        let c_mk = a.intern_expr(ExprInput::Const {
            name: n_mk,
            levels: &[],
        });

        // `inductive PBox (α : Type) : Type | mk (val : α) : PBox α`
        let ind_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_alpha,
            domain_ty: type0,
            body: type0,
            binder_info: BinderInfo::Default,
        });
        let box_b1 = a.intern_expr(ExprInput::App {
            fn_id: c_box,
            arg_id: b1,
        });
        let ctor_body = a.intern_expr(ExprInput::ForallE {
            binder_name: n_val,
            domain_ty: b0,
            body: box_b1,
            binder_info: BinderInfo::Default,
        });
        let ctor_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_alpha,
            domain_ty: type0,
            body: ctor_body,
            binder_info: BinderInfo::Default,
        });

        // Recursor type: `∀ (α : Type) (motive : PBox α → Sort u), (∀ (val : α), motive (PBox.mk α val)) → ∀ (t : PBox α), motive t`
        let box_b0 = a.intern_expr(ExprInput::App {
            fn_id: c_box,
            arg_id: b0,
        });
        let motive_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_t,
            domain_ty: box_b0,
            body: sort_u,
            binder_info: BinderInfo::Default,
        });
        let mk_a = a.intern_expr(ExprInput::App {
            fn_id: c_mk,
            arg_id: b2,
        });
        let mk_a_v = a.intern_expr(ExprInput::App {
            fn_id: mk_a,
            arg_id: b0,
        });
        let mot_mk = a.intern_expr(ExprInput::App {
            fn_id: b1,
            arg_id: mk_a_v,
        });
        let minor_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_val,
            domain_ty: b1,
            body: mot_mk,
            binder_info: BinderInfo::Default,
        });
        let box_b2 = a.intern_expr(ExprInput::App {
            fn_id: c_box,
            arg_id: b2,
        });
        let mot_t = a.intern_expr(ExprInput::App {
            fn_id: b2,
            arg_id: b0,
        });
        let rec_tail = a.intern_expr(ExprInput::ForallE {
            binder_name: n_t,
            domain_ty: box_b2,
            body: mot_t,
            binder_info: BinderInfo::Default,
        });
        let rec_step3 = a.intern_expr(ExprInput::ForallE {
            binder_name: n_minor,
            domain_ty: minor_ty,
            body: rec_tail,
            binder_info: BinderInfo::Default,
        });
        let rec_step2 = a.intern_expr(ExprInput::ForallE {
            binder_name: n_motive,
            domain_ty: motive_ty,
            body: rec_step3,
            binder_info: BinderInfo::Default,
        });
        let rec_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_alpha,
            domain_ty: type0,
            body: rec_step2,
            binder_info: BinderInfo::Default,
        });
        // Rule RHS: `fun (α : Type) (motive : PBox α → Sort u) (mk_case : ...) (val : α) => mk_case val`
        let rule_app = a.intern_expr(ExprInput::App {
            fn_id: b1,
            arg_id: b0,
        });
        let rule_l4 = a.intern_expr(ExprInput::Lam {
            binder_name: n_val,
            domain_ty: b2,
            body: rule_app,
            binder_info: BinderInfo::Default,
        });
        let rule_l3 = a.intern_expr(ExprInput::Lam {
            binder_name: n_minor,
            domain_ty: minor_ty,
            body: rule_l4,
            binder_info: BinderInfo::Default,
        });
        let rule_l2 = a.intern_expr(ExprInput::Lam {
            binder_name: n_motive,
            domain_ty: motive_ty,
            body: rule_l3,
            binder_info: BinderInfo::Default,
        });
        let rule_rhs = a.intern_expr(ExprInput::Lam {
            binder_name: n_alpha,
            domain_ty: type0,
            body: rule_l2,
            binder_info: BinderInfo::Default,
        });

        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_box,
                level_params: Box::default(),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_box]),
                ctors: Box::new([n_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_mk,
                level_params: Box::default(),
                ty: ctor_ty,
                indep_ind: n_box,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([n_box]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_mk,
                    nfields: 1,
                    rhs: rule_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // `def wrap (α : Type) (val : α) : PBox α := PBox.mk α val`
        let wrap_mk_a = a.intern_expr(ExprInput::App {
            fn_id: c_mk,
            arg_id: b1,
        });
        let wrap_mk_av = a.intern_expr(ExprInput::App {
            fn_id: wrap_mk_a,
            arg_id: b0,
        });
        let wrap_l2 = a.intern_expr(ExprInput::Lam {
            binder_name: n_val,
            domain_ty: b0,
            body: wrap_mk_av,
            binder_info: BinderInfo::Default,
        });
        let wrap_val = a.intern_expr(ExprInput::Lam {
            binder_name: n_alpha,
            domain_ty: type0,
            body: wrap_l2,
            binder_info: BinderInfo::Default,
        });
        a.push_decl(Decl::Definition {
            name: n_wrap,
            level_params: Box::default(),
            ty: ctor_ty,
            val: wrap_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_wrap]),
        });

        // `def unwrap_wrap (α : Type) (val : α) : α := (wrap α val).0`
        // Exercises delta unfolding + constructor projection in Ring 0 without lazy-proj cache.
        let c_wrap = a.intern_expr(ExprInput::Const {
            name: n_wrap,
            levels: &[],
        });
        let w_a = a.intern_expr(ExprInput::App {
            fn_id: c_wrap,
            arg_id: b1,
        });
        let w_av = a.intern_expr(ExprInput::App {
            fn_id: w_a,
            arg_id: b0,
        });
        let proj_w = a.intern_expr(ExprInput::Proj {
            struct_name: n_box,
            field_idx: 0,
            struct_expr: w_av,
        });
        let unwrap_ty_body = a.intern_expr(ExprInput::ForallE {
            binder_name: n_val,
            domain_ty: b0,
            body: b1,
            binder_info: BinderInfo::Default,
        });
        let unwrap_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_alpha,
            domain_ty: type0,
            body: unwrap_ty_body,
            binder_info: BinderInfo::Default,
        });
        let unwrap_l2 = a.intern_expr(ExprInput::Lam {
            binder_name: n_val,
            domain_ty: b0,
            body: proj_w,
            binder_info: BinderInfo::Default,
        });
        let unwrap_val = a.intern_expr(ExprInput::Lam {
            binder_name: n_alpha,
            domain_ty: type0,
            body: unwrap_l2,
            binder_info: BinderInfo::Default,
        });
        a.push_decl(Decl::Definition {
            name: n_proj_def,
            level_params: Box::default(),
            ty: unwrap_ty,
            val: unwrap_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_proj_def]),
        });

        // Exercise iota + delta + projection defeq: `P : (α : Type) → α → Prop`
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_ty_inner = a.intern_expr(ExprInput::ForallE {
            binder_name: n_val,
            domain_ty: b0,
            body: prop,
            binder_info: BinderInfo::Default,
        });
        let p_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_alpha,
            domain_ty: type0,
            body: p_ty_inner,
            binder_info: BinderInfo::Default,
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: p_ty,
            is_unsafe: false,
        });
        // `thm proj_defeq (α : Type) (x : α) (h : P α x) : P α (unwrap_wrap α x) := h`
        let c_p = a.intern_expr(ExprInput::Const {
            name: n_p,
            levels: &[],
        });
        let c_unwrap = a.intern_expr(ExprInput::Const {
            name: n_proj_def,
            levels: &[],
        });
        let p_a = a.intern_expr(ExprInput::App {
            fn_id: c_p,
            arg_id: b1,
        });
        let p_a_x = a.intern_expr(ExprInput::App {
            fn_id: p_a,
            arg_id: b0,
        });
        let uw_a = a.intern_expr(ExprInput::App {
            fn_id: c_unwrap,
            arg_id: b2,
        });
        let uw_a_x = a.intern_expr(ExprInput::App {
            fn_id: uw_a,
            arg_id: b1,
        });
        let p_a2 = a.intern_expr(ExprInput::App {
            fn_id: c_p,
            arg_id: b2,
        });
        let p_a_uw = a.intern_expr(ExprInput::App {
            fn_id: p_a2,
            arg_id: uw_a_x,
        });
        let n_h = a.intern_name_str(NameId::ANONYMOUS, "h");
        let thm_ty_3 = a.intern_expr(ExprInput::ForallE {
            binder_name: n_h,
            domain_ty: p_a_x,
            body: p_a_uw,
            binder_info: BinderInfo::Default,
        });
        let thm_ty_2 = a.intern_expr(ExprInput::ForallE {
            binder_name: n_val,
            domain_ty: b0,
            body: thm_ty_3,
            binder_info: BinderInfo::Default,
        });
        let thm_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: n_alpha,
            domain_ty: type0,
            body: thm_ty_2,
            binder_info: BinderInfo::Default,
        });
        let thm_val_3 = a.intern_expr(ExprInput::Lam {
            binder_name: n_h,
            domain_ty: p_a_x,
            body: b0,
            binder_info: BinderInfo::Default,
        });
        let thm_val_2 = a.intern_expr(ExprInput::Lam {
            binder_name: n_val,
            domain_ty: b0,
            body: thm_val_3,
            binder_info: BinderInfo::Default,
        });
        let thm_val = a.intern_expr(ExprInput::Lam {
            binder_name: n_alpha,
            domain_ty: type0,
            body: thm_val_2,
            binder_info: BinderInfo::Default,
        });
        let n_thm = a.intern_name_str(NameId::ANONYMOUS, "proj_defeq");
        a.push_decl(Decl::Theorem {
            name: n_thm,
            level_params: Box::default(),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([n_thm]),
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
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "Ring 0 standalone must accept inductive + delta + proj defeq, got {outcome:?}"
        );
        assert_eq!(stats.safe_checked, 7);
    }
}
