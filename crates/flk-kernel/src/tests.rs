//! Unit and workspace tests for `flk-kernel`.

use crate::arena::intern::GlobalArena;
use crate::compute::{ComputeScratch, SharedNaturals};
use crate::decl::CheckConfig;
use crate::nat::Primitives;
use crate::scheduler::*;
use crate::session::*;
use crate::source::OwnedProgram;
use crate::tx::*;
use crate::types::{Decl, FVarId, KernelOutcome, NameId};
use crate::*;

#[test]
fn replace_scope_non_capturing_substitutes() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, prim, &nats);
    let prop = c.v(Val::Sort(0));
    let x = c.local(prop);
    let y = c.local(prop);
    let w = c.local(prop);
    let z = c.local(prop);
    let body = c.app(x, y);
    let scope = Scope(ABS | y, body);
    let replaced = c.replace_scope(scope, x, w, prop).unwrap();
    let inst = c.inst(replaced, z).unwrap();
    assert_eq!(inst, c.app(w, z));
}

#[test]
fn replace_scope_avoids_variable_capture() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, prim, &nats);
    let prop = c.v(Val::Sort(0));
    let f = c.local(prop);
    let x = c.local(prop);
    let y = c.local(prop);
    let w = c.local(prop);
    // `fun y => f x`: substituting `x := y` MUST alpha-rename binder `y` so `y` is NOT captured!
    let body = c.app(f, x);
    let scope = Scope(ABS | y, body);
    let replaced = c.replace_scope(scope, x, y, prop).unwrap();
    assert_ne!(
        replaced.0,
        ABS | y,
        "binder y must be alpha-renamed to avoid capture"
    );
    let inst = c.inst(replaced, w).unwrap();
    assert_eq!(
        inst,
        c.app(f, y),
        "instantiating renamed binder with w must preserve free y"
    );
}

#[test]
fn replace_scope_chained_capture_uses_authoritative_domain_and_scales_linearly() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, prim, &nats);
    let type0 = c.v(Val::Sort(1));
    let prop = c.v(Val::Sort(0));
    let x = c.local(type0);
    let w = c.local(type0);
    let u = c.local(type0);
    let y = c.local(x); // dependent binder: `y : x`
    let body = c.app(u, y);
    let lam = c.abstract_lam(y, body);
    let pi = c.abstract_pi(y, body);

    // 1. Chained non-capturing `[x := w]` followed by capturing `[u := y]` on both
    //    recursive and iterative paths must mint the renamed binder from the updated
    //    authoritative domain `w`, never stale `y`'s original type `x`.
    for force_iter in [false, true] {
        c.h.replaced.clear();
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };

        let lam1 = c.replace(lam, x, w).unwrap();
        let lam2 = c.replace(lam1, u, y).unwrap();
        let Val::Lam(dom, scope) = c.node(lam2) else {
            panic!("expected Val::Lam");
        };
        assert_eq!(dom, w);
        assert_ne!(scope.0 & ABS, 0);
        let renamed = scope.0 & !ABS;
        assert_ne!(renamed, y, "capturing substitution must alpha-rename y");
        let Val::Local(_, renamed_ty) = c.node(renamed) else {
            panic!("expected Val::Local for renamed binder");
        };
        assert_eq!(
            renamed_ty,
            w,
            "renamed binder must inherit authoritative substituted domain w (force_iter={force_iter})"
        );
        let fresh = c.local(dom);
        assert_eq!(c.inst(scope, fresh).unwrap(), c.app(y, fresh));

        let pi1 = c.replace(pi, x, w).unwrap();
        let pi2 = c.replace(pi1, u, y).unwrap();
        let Val::Pi(pdom, pscope) = c.node(pi2) else {
            panic!("expected Val::Pi");
        };
        assert_eq!(pdom, w);
        let prenamed = pscope.0 & !ABS;
        assert_ne!(prenamed, y);
        let Val::Local(_, prenamed_ty) = c.node(prenamed) else {
            panic!("expected Val::Local for renamed Pi binder");
        };
        assert_eq!(prenamed_ty, w);
    }

    // 2. Linear scaling on a 64-deep dependent Pi telescope `(x1 : P x0) -> ... -> (x64 : P x63) -> Prop`:
    //    non-capturing substitution `[x0 := w]` must remain O(N) instead of O(2^N).
    c.h.replaced.clear();
    c.depth = 0;
    let pred = c.local(type0);
    let x0 = c.local(type0);
    let mut vars = Vec::with_capacity(64);
    let mut prev = x0;
    for _ in 0..64 {
        let d = c.app(pred, prev);
        let v = c.local(d);
        vars.push(v);
        prev = v;
    }
    let mut tele = prop;
    for &v in vars.iter().rev() {
        tele = c.abstract_pi(v, tele);
    }
    let mut cur = c.replace(tele, x0, w).unwrap();
    let mut expected_prev = w;
    for _ in 0..64 {
        let Val::Pi(dom, sc) = c.node(cur) else {
            panic!("expected Val::Pi in dependent telescope");
        };
        assert_eq!(dom, c.app(pred, expected_prev));
        let next_local = c.local(dom);
        cur = c.inst(sc, next_local).unwrap();
        expected_prev = next_local;
    }
    assert_eq!(cur, prop);
}

#[test]
fn dual_queue_deterministic_earliest_error_across_threads() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    let mut a = GlobalArena::new_uninterned();
    let prop = a.push_uninterned_sort(LevelId::ZERO);
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.push_uninterned_sort(l1);
    let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
    let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
    let p_const = a.push_uninterned_const(p_name, &[]);
    a.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });

    // 40 declarations:
    // - index 3 is a light decl with an intentional type mismatch (`Prop : Prop` is invalid)
    // - index 35 is a HUGE heavy decl (200 nested binders -> guaranteed Queue 1 Heavy-LPT)
    //   that ALSO has a type mismatch!
    // Across all thread counts, deterministic earliest-error selection MUST report index 3!
    for i in 1..40usize {
        let name = a.intern_name_str(NameId::ANONYMOUS, &format!("d_{i}"));
        if i == 3 {
            a.push_decl(Decl::Definition {
                name,
                level_params: Box::new([]),
                ty: p_const,
                val: prop, // invalid: `Prop : Type`, not `P`
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([name]),
            });
        } else if i == 35 {
            let mut e = a.push_uninterned_bvar(0);
            for _ in 0..200 {
                e = a.push_uninterned_lam(x_name, prop, e, BinderInfo::Default);
            }
            a.push_decl(Decl::Definition {
                name,
                level_params: Box::new([]),
                ty: p_const,
                val: e, // invalid heavy decl!
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([name]),
            });
        } else {
            let ty = a.push_uninterned_sort(if i % 2 == 0 { LevelId::ZERO } else { l1 });
            let _ = type0;
            a.push_decl(Decl::Axiom {
                name,
                level_params: Box::new([]),
                ty,
                is_unsafe: false,
            });
        }
    }
    a.finalize_readonly();

    let (base_out, _) = check_arena_v2(
        &a,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let KernelOutcome::Rejected(base_err) = base_out else {
        panic!("expected Rejected on 1T, got {base_out:?}");
    };
    assert!(
        base_err.detail.contains("[decl=d_3]"),
        "expected earliest decl d_3, got: {}",
        base_err.detail
    );

    for threads in [2, 4, 8] {
        let (out, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let KernelOutcome::Rejected(err) = out else {
            panic!("expected Rejected on {threads}T, got {out:?}");
        };
        assert_eq!(err.code, base_err.code);
        assert!(
            err.detail.contains("[decl=d_3]"),
            "{threads}T must deterministically report earliest decl d_3 (not heavy d_35): {}",
            err.detail
        );
    }
}

#[test]
fn dual_queue_heavy_lpt_monotonicity_prevents_visibility_leak() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

    let mut a = GlobalArena::new_uninterned();
    let prop = a.push_uninterned_sort(LevelId::ZERO);
    let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
    let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
    let p_const = a.push_uninterned_const(p_name, &[]);
    a.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });

    let late_name = a.intern_name_str(NameId::ANONYMOUS, "late_helper");
    let late_const = a.push_uninterned_const(late_name, &[]);

    // Build 32 decls:
    // - d_10 is heavy (~180 nodes) and illegally references `late_helper` (at index 28).
    // - d_28 (`late_helper`) is even heavier (~400 nodes) so Queue 1 pops d_28 BEFORE d_10!
    // `h_max_decl` monotonicity MUST clear `checker.h` before d_10 so d_10 cannot see `late_helper`.
    for i in 1..32usize {
        if i == 10 {
            let d10 = a.intern_name_str(NameId::ANONYMOUS, "d_10");
            let mut body = late_const;
            let mut ty = p_const;
            for _ in 0..90 {
                body = a.push_uninterned_lam(x_name, prop, body, BinderInfo::Default);
                ty = a.push_uninterned_forall(x_name, prop, ty, BinderInfo::Default);
            }
            a.push_decl(Decl::Definition {
                name: d10,
                level_params: Box::new([]),
                ty,
                val: body,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([d10]),
            });
        } else if i == 28 {
            let mut body = a.push_uninterned_bvar(0);
            let mut ty = p_const;
            for _ in 0..200 {
                body = a.push_uninterned_lam(x_name, p_const, body, BinderInfo::Default);
                ty = a.push_uninterned_forall(x_name, p_const, ty, BinderInfo::Default);
            }
            a.push_decl(Decl::Definition {
                name: late_name,
                level_params: Box::new([]),
                ty,
                val: body,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([late_name]),
            });
        } else {
            let n = a.intern_name_str(NameId::ANONYMOUS, &format!("ok_{i}"));
            a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
    }
    a.finalize_readonly();

    for threads in [1, 2, 4] {
        let (out, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let KernelOutcome::Rejected(err) = out else {
            panic!("expected UNKNOWN_CONST on {threads}T, got {out:?}");
        };
        assert_eq!(err.code, "UNKNOWN_CONST", "{err}");
        assert!(err.detail.contains("[decl=d_10]"), "{err}");
    }
}

#[test]
fn single_scoped_pool_enforces_partial_to_extra_theorem_soundness_barrier() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

    let mut a = GlobalArena::new_uninterned();
    let prop = a.push_uninterned_sort(LevelId::ZERO);
    let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
    let p_const = a.push_uninterned_const(p_name, &[]);
    let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
    a.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let p_to_p = a.push_uninterned_forall(x_name, p_const, p_const, BinderInfo::Default);
    let b0 = a.push_uninterned_bvar(0);
    let id_p = a.push_uninterned_lam(x_name, p_const, b0, BinderInfo::Default);

    for i in 0..20usize {
        let n = a.intern_name_str(NameId::ANONYMOUS, &format!("ax_{i}"));
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }
    let part_name = a.intern_name_str(NameId::ANONYMOUS, "my_partial");
    let part_const = a.push_uninterned_const(part_name, &[]);
    let part_b0 = a.push_uninterned_bvar(0);
    let part_rec_app = a.push_uninterned_app(part_const, part_b0);
    let part_body = a.push_uninterned_lam(x_name, p_const, part_rec_app, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: part_name,
        level_params: Box::new([]),
        ty: p_to_p,
        val: part_body,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([part_name]),
    });
    // A valid theorem in main arena, plus an extra theorem whose proof illegally references
    // `my_partial` — MUST be rejected after Phase 2b -> Phase 3 heap clear!
    let thm_name = a.intern_name_str(NameId::ANONYMOUS, "t_extra");
    a.push_decl(Decl::Theorem {
        name: thm_name,
        level_params: Box::new([]),
        ty: p_to_p,
        val: id_p,
        all: Box::new([thm_name]),
    });
    a.extra_theorems.push(Decl::Theorem {
        name: thm_name,
        level_params: Box::new([]),
        ty: p_to_p,
        val: part_const,
        all: Box::new([thm_name]),
    });
    a.finalize_readonly();

    for threads in [1, 2, 4] {
        let (out, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        let KernelOutcome::Rejected(err) = out else {
            panic!("expected Rejected on {threads}T, got {out:?}");
        };
        assert_eq!(err.code, "UNKNOWN_CONST", "{err}");
        assert!(err.detail.contains("[decl=t_extra]"), "{err}");
    }
}

#[test]
fn v2_tx_local_ctx_infer_check_whnf_defeq_and_unbound_fvar_rejection() {
    use crate::types::{BinderInfo, LevelId, LevelNode};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let t_name = arena.intern_name_str(NameId::ANONYMOUS, "T");
    let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let t_const = arena.intern_const(t_name, &[]);
    let p_const = arena.intern_const(p_name, &[]);
    arena.push_decl(Decl::Axiom {
        name: t_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });

    let (session, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut session = session.expect("base session valid");

    {
        let mut tx = session.begin_tx(&mut arena);
        let x_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "x");
        let f_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "f");
        let y_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "y");
        let z_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "z");
        let u_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
        let t_to_t = tx
            .arena_mut()
            .intern_forall(z_name, t_const, t_const, BinderInfo::Default);
        let fv_x = tx.arena_mut().intern_fvar(FVarId(10));
        let fv_f = tx.arena_mut().intern_fvar(FVarId(11));
        let fv_y = tx.arena_mut().intern_fvar(FVarId(12));
        let fv_hp1 = tx.arena_mut().intern_fvar(FVarId(13));
        let fv_hp2 = tx.arena_mut().intern_fvar(FVarId(14));
        let fv_unbound = tx.arena_mut().intern_fvar(FVarId(999));
        let fx = tx.arena_mut().intern_app(fv_f, fv_x);
        let b0 = tx.arena_mut().intern_bvar(0);
        let f_b0 = tx.arena_mut().intern_app(fv_f, b0);
        let lam_f = tx
            .arena_mut()
            .intern_lam(z_name, t_const, f_b0, BinderInfo::Default);
        let beta_redex = tx.arena_mut().intern_app(lam_f, fv_x);

        let mut ctx = LocalCtx::new();
        ctx.push_local(FVarId(10), x_name, t_const).unwrap();
        ctx.push_local(FVarId(11), f_name, t_to_t).unwrap();
        ctx.push_local(FVarId(13), x_name, p_const).unwrap();
        ctx.push_local(FVarId(14), y_name, p_const).unwrap();
        assert_eq!(
            ctx.push_local(FVarId(10), x_name, t_const)
                .unwrap_err()
                .code,
            "DUPLICATE_FVAR"
        );
        let ckpt = ctx.checkpoint();
        ctx.push_let(FVarId(12), y_name, t_const, fx).unwrap();

        // 1. infer_expr + check_expr
        let inferred_fx = tx.infer_expr(&ctx, fx, &[]).unwrap();
        assert!(tx.is_def_eq(&ctx, inferred_fx, t_const, &[]).unwrap());
        let inferred_lam = tx.infer_expr(&ctx, lam_f, &[]).unwrap();
        assert!(tx.is_def_eq(&ctx, inferred_lam, t_to_t, &[]).unwrap());
        tx.check_expr(&ctx, fv_y, t_const, &[]).unwrap();
        assert_eq!(
            tx.check_expr(&ctx, fv_x, prop, &[]).unwrap_err().code,
            "TYPE_MISMATCH"
        );

        // 2. whnf unfolds let-binding `y := f x` and reduces beta-redex `(fun z => f z) x`
        let whnf_y = tx.whnf(&ctx, fv_y, &[]).unwrap();
        assert!(tx.is_def_eq(&ctx, whnf_y, fx, &[]).unwrap());
        assert_eq!(pretty_print_expr(tx.arena(), whnf_y, 8), "_f11 _f10");
        let whnf_beta = tx.whnf(&ctx, beta_redex, &[]).unwrap();
        assert_eq!(pretty_print_expr(tx.arena(), whnf_beta, 8), "_f11 _f10");

        // 3. is_def_eq distinguishes distinct `Type` terms and respects proof irrelevance in `Prop`
        assert!(tx.is_def_eq(&ctx, fv_y, fx, &[]).unwrap());
        assert!(tx.is_def_eq(&ctx, beta_redex, fv_y, &[]).unwrap());
        assert!(!tx.is_def_eq(&ctx, fv_x, fx, &[]).unwrap());
        assert!(tx.is_def_eq(&ctx, fv_hp1, fv_hp2, &[]).unwrap());

        // 4. Unbound FVar strictly fails with LOOSE_FVAR
        assert_eq!(
            tx.infer_expr(&ctx, fv_unbound, &[]).unwrap_err().code,
            "LOOSE_FVAR"
        );
        assert_eq!(
            tx.whnf(&ctx, fv_unbound, &[]).unwrap_err().code,
            "LOOSE_FVAR"
        );

        // 5. LocalCtx rollback removes `y`, turning `fv_y` into LOOSE_FVAR
        ctx.rollback(ckpt);
        assert_eq!(ctx.len(), 4);
        assert_eq!(
            tx.infer_expr(&ctx, fv_y, &[]).unwrap_err().code,
            "LOOSE_FVAR"
        );

        // 6. Universe-polymorphic infer_expr (`Sort u : Sort (u + 1)`)
        let u_lv = tx.arena_mut().intern_level(LevelNode::Param(u_name));
        let sort_u = tx.arena_mut().intern_sort(u_lv);
        let sort_u_ty = tx.infer_expr(&ctx, sort_u, &[u_name]).unwrap();
        assert_eq!(pretty_print_expr(tx.arena(), sort_u_ty, 8), "Type u");
        assert_eq!(
            tx.infer_expr(&ctx, sort_u, &[]).unwrap_err().code,
            "UNDECLARED_LEVEL_PARAM"
        );
    }
    // Transaction dropped without commit -> arena restored to base state.
    assert_eq!(arena.decls.len(), 2);
}

#[test]
fn v2_tx_add_decl_add_inductive_block_and_raii_rollback() {
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut arena = GlobalArena::new();
    let (session, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut session = session.expect("empty session valid");

    // Helper to build a valid `MyBool` inductive block inside any transaction.
    let build_my_bool = |tx: &mut V2Transaction<'_>| {
        let l1 = tx.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = tx.arena_mut().intern_sort(l1);
        let u_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
        let u_lv = tx.arena_mut().intern_level(LevelNode::Param(u_name));
        let sort_u = tx.arena_mut().intern_sort(u_lv);

        let mb = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "MyBool");
        let mb_f = tx.arena_mut().intern_name_str(mb, "false");
        let mb_t = tx.arena_mut().intern_name_str(mb, "true");
        let mb_rec = tx.arena_mut().intern_name_str(mb, "rec");
        let m_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "motive");
        let mf_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_false");
        let mt_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_true");
        let t_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "t");

        let mb_c = tx.arena_mut().intern_const(mb, &[]);
        let mb_fc = tx.arena_mut().intern_const(mb_f, &[]);
        let mb_tc = tx.arena_mut().intern_const(mb_t, &[]);
        let b0 = tx.arena_mut().intern_bvar(0);
        let b1 = tx.arena_mut().intern_bvar(1);
        let b3 = tx.arena_mut().intern_bvar(3);

        let motive_ty = tx
            .arena_mut()
            .intern_forall(t_name, mb_c, sort_u, BinderInfo::Default);
        // Recursor type: `∀ (motive : MyBool → Sort u) (h_false : motive MyBool.false)
        //   (h_true : motive MyBool.true) (t : MyBool), motive t`
        let m_t = tx.arena_mut().intern_app(b3, b0);
        let pi_t = tx
            .arena_mut()
            .intern_forall(t_name, mb_c, m_t, BinderInfo::Default);
        let m_true = tx.arena_mut().intern_app(b1, mb_tc);
        let pi_ht = tx
            .arena_mut()
            .intern_forall(mt_name, m_true, pi_t, BinderInfo::Default);
        let m_false = tx.arena_mut().intern_app(b0, mb_fc);
        let pi_hf = tx
            .arena_mut()
            .intern_forall(mf_name, m_false, pi_ht, BinderInfo::Default);
        let rec_ty = tx
            .arena_mut()
            .intern_forall(m_name, motive_ty, pi_hf, BinderInfo::Implicit);

        // Rule rhs for `false`: `fun motive h_false h_true => h_false` (b1)
        let rhs_f2 = tx
            .arena_mut()
            .intern_lam(mt_name, m_true, b1, BinderInfo::Default);
        let rhs_f1 = tx
            .arena_mut()
            .intern_lam(mf_name, m_false, rhs_f2, BinderInfo::Default);
        let rhs_f = tx
            .arena_mut()
            .intern_lam(m_name, motive_ty, rhs_f1, BinderInfo::Implicit);

        // Rule rhs for `true`: `fun motive h_false h_true => h_true` (b0)
        let rhs_t2 = tx
            .arena_mut()
            .intern_lam(mt_name, m_true, b0, BinderInfo::Default);
        let rhs_t1 = tx
            .arena_mut()
            .intern_lam(mf_name, m_false, rhs_t2, BinderInfo::Default);
        let rhs_t = tx
            .arena_mut()
            .intern_lam(m_name, motive_ty, rhs_t1, BinderInfo::Implicit);

        let ind = InductiveInfo {
            name: mb,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mb]),
            ctors: Box::new([mb_f, mb_t]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        };
        let c_false = ConstructorInfo {
            name: mb_f,
            level_params: Box::new([]),
            ty: mb_c,
            indep_ind: mb,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let c_true = ConstructorInfo {
            name: mb_t,
            level_params: Box::new([]),
            ty: mb_c,
            indep_ind: mb,
            cidx: 1,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        let rec = RecursorInfo {
            name: mb_rec,
            level_params: Box::new([u_name]),
            ty: rec_ty,
            all: Box::new([mb]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: mb_f,
                    nfields: 0,
                    rhs: rhs_f,
                },
                RecursorRule {
                    ctor: mb_t,
                    nfields: 0,
                    rhs: rhs_t,
                },
            ]),
            k: false,
            is_unsafe: false,
        };
        (
            mb,
            mb_f,
            mb_t,
            mb_rec,
            vec![ind],
            vec![c_false, c_true],
            vec![rec],
        )
    };

    // 1. Add inductive block + valid decl + failed decl inside a rolled-back transaction.
    {
        let mut tx = session.begin_tx(&mut arena);
        let (mb, mb_f, mb_t, mb_rec, inds, ctors, recs) = build_my_bool(&mut tx);
        let span = tx.add_inductive_block(inds, ctors, recs).unwrap();
        assert_eq!((span.types_start, span.recs_end), (0, 4));

        // Add valid definition `my_id : MyBool → MyBool := fun b => b`.
        let mb_c = tx.arena_mut().intern_const(mb, &[]);
        let b_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "b");
        let mb_to_mb = tx
            .arena_mut()
            .intern_forall(b_name, mb_c, mb_c, BinderInfo::Default);
        let b0 = tx.arena_mut().intern_bvar(0);
        let id_body = tx
            .arena_mut()
            .intern_lam(b_name, mb_c, b0, BinderInfo::Default);
        let id_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "my_id");
        tx.add_decl(Decl::Definition {
            name: id_name,
            level_params: Box::new([]),
            ty: mb_to_mb,
            val: id_body,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([id_name]),
        })
        .unwrap();

        // Failed `add_decl` rolls back cleanly without poisoning the transaction!
        let bad_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "bad_def");
        let prop = tx.arena_mut().intern_sort(LevelId::ZERO);
        let err = tx
            .add_decl(Decl::Definition {
                name: bad_name,
                level_params: Box::new([]),
                ty: mb_c,
                val: prop, // invalid!
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([bad_name]),
            })
            .unwrap_err();
        assert_eq!(err.code, "TYPE_MISMATCH");

        // Transaction is still healthy: verify `MyBool.rec` iota-reduces `MyBool.true` to `MyBool.false`!
        let l1 = tx.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
        let rec_c = tx.arena_mut().intern_const(mb_rec, &[l1]);
        let motive = tx
            .arena_mut()
            .intern_lam(b_name, mb_c, mb_c, BinderInfo::Default);
        let mb_fc = tx.arena_mut().intern_const(mb_f, &[]);
        let mb_tc = tx.arena_mut().intern_const(mb_t, &[]);
        let e1 = tx.arena_mut().intern_app(rec_c, motive);
        let e2 = tx.arena_mut().intern_app(e1, mb_tc); // h_false = true
        let e3 = tx.arena_mut().intern_app(e2, mb_fc); // h_true = false
        let not_true = tx.arena_mut().intern_app(e3, mb_tc);
        let ctx = LocalCtx::new();
        let reduced = tx.whnf(&ctx, not_true, &[]).unwrap();
        assert!(tx.is_def_eq(&ctx, reduced, mb_fc, &[]).unwrap());
        // Drop `tx` without calling `commit()` -> full RAII rollback!
    }

    // Verify zero state leaked into `arena` or `session`.
    assert_eq!(arena.decls.len(), 0);
    assert_eq!(session.verified_decl_len(), 0);

    // 2. Commit a transaction and verify persistence!
    {
        let mut tx = session.begin_tx(&mut arena);
        let (_, _, _, _, inds, ctors, recs) = build_my_bool(&mut tx);
        tx.add_inductive_block(inds, ctors, recs).unwrap();
        tx.commit();
    }
    assert_eq!(arena.decls.len(), 4);
    assert_eq!(session.verified_decl_len(), 4);
}

#[test]
fn issue321_v2_tx_rollback_naturals_rejected_delta_commit_and_unique_limit() {
    use crate::types::{DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let prop = arena.intern_sort(LevelId::ZERO);
    let a_n = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
    arena.push_decl(Decl::Axiom {
        name: a_n,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut session = session_res.expect("base session valid");

    // 1. Failed `add_decl` rolls back cleanly and `try_commit` rejects unverified decls.
    {
        let mut tx = session.begin_tx(&mut arena);
        let bad_n = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadDef");
        let err = tx
            .add_decl(Decl::Definition {
                name: bad_n,
                level_params: Box::new([]),
                ty: type0,
                val: type0, // ill-typed: Type 0 : Type 1 != Type 0
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([bad_n]),
            })
            .unwrap_err();
        assert_eq!(err.code, "TYPE_MISMATCH");
        let unverified_n = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, "Unverified");
        tx.arena_mut().push_decl(Decl::Axiom {
            name: unverified_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let err = tx.try_commit().unwrap_err();
        assert_eq!(err.code, "UNVERIFIED_TX_DECLS");
    }
    assert_eq!(arena.decls.len(), 1);
    assert_eq!(session.verified_decl_len(), 1);

    // 2. Rejected `verify_delta_with_policy` must immediately roll back `session` and block `commit()`.
    {
        let mut tx = session.begin_tx(&mut arena);
        let bad_delta = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, "BadDelta");
        tx.arena_mut().push_decl(Decl::Definition {
            name: bad_delta,
            level_params: Box::new([]),
            ty: prop,
            val: type0, // invalid!
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([bad_delta]),
        });
        let (out, _) = tx.verify_delta_with_policy(1, &[], &[], CheckPolicy::StrictArena);
        assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
        // Calling `commit()` after rejection MUST NOT commit the rejected decl!
        tx.commit();
    }
    assert_eq!(
        arena.decls.len(),
        1,
        "rejected delta must not survive commit()"
    );
    assert_eq!(session.verified_decl_len(), 1);
    assert!(session.pending_delta.is_none());

    // 3. `begin_tx` / `try_begin_tx` while `session.pending_delta.is_some()` must refuse cleanly
    //    without corrupting the pre-existing delta.
    let ok_n = arena.intern_name_str(NameId::ANONYMOUS, "PendingOk");
    let ckpt = arena.checkpoint();
    arena.push_decl(Decl::Axiom {
        name: ok_n,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let (out, _) = session.check_delta_with_policy(&arena, 1, &[], &[], CheckPolicy::StrictArena);
    assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
    assert!(session.pending_delta.is_some());
    assert_eq!(
        session.try_begin_tx(&mut arena).err().unwrap().code,
        "PENDING_DELTA"
    );
    {
        let mut tx = session.begin_tx(&mut arena);
        let err = tx
            .add_decl(Decl::Axiom {
                name: a_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            })
            .unwrap_err();
        assert_eq!(err.code, "PENDING_DELTA");
        tx.commit();
    }
    // Pre-existing pending delta is preserved untouched until explicit `rollback_delta()`.
    assert!(session.pending_delta.is_some());
    session.rollback_delta();
    arena.rollback(ckpt);
    assert_eq!(arena.decls.len(), 1);
    assert_eq!(session.verified_decl_len(), 1);

    // 4. `try_local` rejects 31-bit tag-space exhaustion cleanly without wrapping into `ABS | 0`.
    let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&arena);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, prim, &nats);
    let p_val = c.v(Val::Sort(0));
    c.h.unique = ABS - 1;
    let err = c.try_local(p_val).unwrap_err();
    assert!(matches!(err.into_outcome(), KernelOutcome::Declined(_)));

    // 5. Error paths in `evaluate` / `eval_app` must never leak `self.depth`.
    let bad_fvar = arena.intern_fvar(FVarId(777));
    let owned2 = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let view2 = owned2.view(&arena);
    let prim2 = Primitives::new(&view2);
    let mut c2 = Check::new(&view2, prim2, &nats);
    assert!(c2.eval(bad_fvar.0, 0).is_err());
    assert_eq!(c2.depth, 0, "eval error must not leak Check::depth");
}

#[test]
fn issue344_internal_owned_rollback_pending_delta_guard_and_compute_cache() {
    use crate::types::{DefinitionSafety, ExprHot, ExprTag, LevelId, LevelNode, ReducibilityHints};

    let make_base = || {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let prop = arena.intern_sort(LevelId::ZERO);
        let type0 = arena.intern_sort(l1);
        let n_base = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
        arena.push_decl(Decl::Axiom {
            name: n_base,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let mut session = V2Session::new(CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        });
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        (arena, session, prop, type0)
    };

    // 1. Ill-typed wave in `verify_wave_durable` rolls back `owned` (including `by_name`).
    {
        let (mut arena, mut session, prop, type0) = make_base();
        let base_by_name_len = session.owned.by_name.len();
        let base_exprs_len = session.owned.exprs.len();
        let n_good = arena.intern_name_str(NameId::ANONYMOUS, "GoodBeforeBad");
        let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "BadDef");
        arena.push_decl(Decl::Axiom {
            name: n_good,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Definition {
            name: n_bad,
            level_params: Box::new([]),
            ty: type0,
            val: type0,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bad]),
        });
        let out = session.verify_wave_durable(&arena, 1);
        assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
        assert!(session.failed);
        assert_eq!(session.owned.decls.len(), 1);
        assert_eq!(session.owned.synced_decls, 1);
        assert_eq!(session.owned.by_name.len(), base_by_name_len);
        assert_eq!(session.owned.exprs.len(), base_exprs_len);
        assert_eq!(session.owned.synced_exprs, base_exprs_len);
        assert!(session.owned.first_decline.is_none());
        assert_eq!(session.stats.total_decls, 1);

        session.rollback_delta();
        assert!(session.failed);
        drop(session.begin_tx(&mut arena));
        assert!(session.failed);
    }

    // 2. Declined wave (`first_decline`) rolls back `owned` and clears `first_decline`.
    {
        let (mut arena, mut session, prop, _type0) = make_base();
        let base_by_name_len = session.owned.by_name.len();
        let n_before = arena.intern_name_str(NameId::ANONYMOUS, "BeforeDecline");
        let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
        let n_trust = arena.intern_name_str(n_lean, "trustCompiler");
        arena.push_decl(Decl::Axiom {
            name: n_before,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_trust,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let out = session.verify_wave_durable(&arena, 1);
        assert!(matches!(out, KernelOutcome::Declined(_)), "{out:?}");
        assert!(session.failed);
        assert_eq!(session.owned.decls.len(), 1);
        assert_eq!(session.owned.synced_decls, 1);
        assert_eq!(session.owned.by_name.len(), base_by_name_len);
        assert!(session.owned.first_decline.is_none());
        assert_eq!(session.stats.total_decls, 1);
    }

    // 3. `sync_exprs` failure mid-wave rolls back partially synced `exprs`.
    {
        let (mut arena, mut session, _prop, _type0) = make_base();
        let base_exprs_len = session.owned.exprs.len();
        let _valid = arena.intern_bvar(0);
        arena.expr_hot.push(ExprHot {
            tag: ExprTag::Sort,
            flags: 0,
            loose_bvar_range: 0,
            a: 999,
            b: 0,
            c: 0,
        });
        let out = session.verify_wave_durable(&arena, 1);
        assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
        assert!(session.failed);
        assert_eq!(session.owned.exprs.len(), base_exprs_len);
        assert_eq!(session.owned.synced_exprs, base_exprs_len);
        assert_eq!(session.owned.decls.len(), 1);
    }

    // 4. `verify_wave*` refuses to interleave while `pending_delta` is active.
    {
        let (mut arena, mut session, prop, _type0) = make_base();
        let ckpt = arena.checkpoint();
        let n_d = arena.intern_name_str(NameId::ANONYMOUS, "PendingD");
        arena.push_decl(Decl::Axiom {
            name: n_d,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let (out, _) = session.check_delta(&arena, 1, &[], &[]);
        assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
        assert!(session.pending_delta.is_some());

        assert!(matches!(
            session.verify_wave_durable(&arena, 2),
            KernelOutcome::Rejected(ref e) if e.code == "PENDING_DELTA"
        ));
        assert!(matches!(
            session.verify_wave_theorems(&arena, 0, &[]),
            KernelOutcome::Rejected(ref e) if e.code == "PENDING_DELTA"
        ));
        assert!(matches!(
            session.verify_wave(&arena, 2, &[]),
            KernelOutcome::Rejected(ref e) if e.code == "PENDING_DELTA"
        ));
        assert!(!session.failed);
        assert!(session.pending_delta.is_some());

        session.rollback_delta();
        arena.rollback(ckpt);
        assert!(!session.failed);
        assert!(session.pending_delta.is_none());
        assert_eq!(session.owned.decls.len(), 1);
    }

    // 5. `rollback_delta()` with a pre-failed checkpoint never clears `failed`.
    {
        let (arena, mut session, _prop, _type0) = make_base();
        session.failed = true;
        let failed_ckpt = session.checkpoint(&arena);
        session.pending_delta = Some(Box::new(PendingDeltaUndo {
            ckpt: failed_ckpt,
            by_name_undo: Vec::new(),
            decl_upgrade_undo: Vec::new(),
        }));
        session.rollback_delta();
        assert!(session.failed);
        assert!(session.pending_delta.is_none());
    }

    // 6. `TxQueryCache` invalidation, `set_transparency`, and `add_decl` clear `compute`.
    {
        let mut cache = TxQueryCache {
            compute: Some(ComputeScratch::default()),
            ..TxQueryCache::default()
        };
        cache.invalidate_heap_and_ctx();
        assert!(cache.compute.is_none());
        cache.compute = Some(ComputeScratch::default());
        cache.invalidate();
        assert!(cache.compute.is_none());

        let (mut arena, mut session, prop, _type0) = make_base();
        let mut tx = session.try_begin_tx(&mut arena).unwrap();
        tx.query_cache.compute = Some(ComputeScratch::default());
        tx.set_transparency(TransparencyMode::Reducible);
        assert!(tx.query_cache.compute.is_none());

        tx.query_cache.compute = Some(ComputeScratch::default());
        let n_ok = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "OkAx");
        tx.add_decl(Decl::Axiom {
            name: n_ok,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        })
        .unwrap();
        assert!(tx.query_cache.compute.is_none());

        // Failed `add_decl` updates `expected_arena_epoch` so subsequent commit succeeds.
        let n_bad = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadAx");
        assert!(tx
            .add_decl(Decl::Definition {
                name: n_bad,
                level_params: Box::new([]),
                ty: prop,
                val: prop,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_bad]),
            })
            .is_err());
        tx.try_commit().unwrap();
        assert_eq!(session.verified_decl_len(), 2);
    }
}
