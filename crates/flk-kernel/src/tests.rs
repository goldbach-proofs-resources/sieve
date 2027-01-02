//! Unit and workspace tests for `flk-kernel`.

use crate::arena::intern::GlobalArena;
use crate::compute::{ComputeScratch, SharedNaturals};
use crate::decl::CheckConfig;
use crate::nat::Primitives;
use crate::session::*;
use crate::source::OwnedProgram;
use crate::tx::*;
use crate::types::{Decl, FVarId, KernelOutcome, NameId};
use crate::verify_cache::check_arena_v2;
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
        let base_exprs_len = session.owned.synced_exprs;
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
        assert_eq!(session.owned.synced_exprs, base_exprs_len);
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
        let base_exprs_len = session.owned.synced_exprs;
        let _valid = arena.intern_bvar(0);
        arena.push_forged_expr_hot(
            ExprHot {
                tag: ExprTag::Sort,
                flags: 0,
                loose_bvar_range: 0,
                a: 999,
                b: 0,
                c: 0,
            },
            0,
        );
        let out = session.verify_wave_durable(&arena, 1);
        assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
        assert!(session.failed);
        assert_eq!(session.owned.synced_exprs, base_exprs_len);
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

fn test_apps(
    a: &mut GlobalArena,
    mut f: crate::types::ExprId,
    args: &[crate::types::ExprId],
) -> crate::types::ExprId {
    for &arg in args {
        f = a.intern_app(f, arg);
    }
    f
}

fn test_pis(
    a: &mut GlobalArena,
    binders: &[(NameId, crate::types::ExprId, crate::types::BinderInfo)],
    mut body: crate::types::ExprId,
) -> crate::types::ExprId {
    for &(name, ty, bi) in binders.iter().rev() {
        body = a.intern_forall(name, ty, body, bi);
    }
    body
}

fn test_lams(
    a: &mut GlobalArena,
    binders: &[(NameId, crate::types::ExprId, crate::types::BinderInfo)],
    mut body: crate::types::ExprId,
) -> crate::types::ExprId {
    for &(name, ty, bi) in binders.iter().rev() {
        body = a.intern_lam(name, ty, body, bi);
    }
    body
}

#[test]
fn issue446_nested_inductive_non_recursive_index_accepted() {
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, RecursorInfo, RecursorRule,
    };

    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);

    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let na = a.intern_name_str(NameId::ANONYMOUS, "A");
    let nt = a.intern_name_str(NameId::ANONYMOUS, "t");
    let nm1 = a.intern_name_str(NameId::ANONYMOUS, "m1");
    let nm2 = a.intern_name_str(NameId::ANONYMOUS, "m2");
    let nleaf = a.intern_name_str(NameId::ANONYMOUS, "leaf");
    let nnode = a.intern_name_str(NameId::ANONYMOUS, "node");
    let nmk = a.intern_name_str(NameId::ANONYMOUS, "mk");

    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let b5 = a.intern_bvar(5);

    // 1. `inductive Tag : Type | zero : Tag`
    let n_tag = a.intern_name_str(NameId::ANONYMOUS, "Tag");
    let n_tag_zero = a.intern_name_str(n_tag, "zero");
    let n_tag_rec = a.intern_name_str(n_tag, "rec");
    let tag_c = a.intern_const(n_tag, &[]);
    let tag_zero_c = a.intern_const(n_tag_zero, &[]);
    let tag_motive_ty = a.intern_forall(nt, tag_c, sort_u, BinderInfo::Default);
    let tag_minor_ty = a.intern_app(b0, tag_zero_c);
    let tag_ret = a.intern_app(b2, b0);
    let tag_rec_ty = test_pis(
        &mut a,
        &[
            (nm1, tag_motive_ty, BinderInfo::Implicit),
            (nmk, tag_minor_ty, BinderInfo::Default),
            (nt, tag_c, BinderInfo::Default),
        ],
        tag_ret,
    );
    let tag_rule_rhs = test_lams(
        &mut a,
        &[
            (nm1, tag_motive_ty, BinderInfo::Implicit),
            (nmk, tag_minor_ty, BinderInfo::Default),
        ],
        b0,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_tag,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_tag]),
            ctors: Box::new([n_tag_zero]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_tag_zero,
            level_params: Box::new([]),
            ty: tag_c,
            indep_ind: n_tag,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_tag_rec,
            level_params: Box::new([nu]),
            ty: tag_rec_ty,
            all: Box::new([n_tag]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_tag_zero,
                nfields: 0,
                rhs: tag_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2. `inductive Box (A : Type) : Tag -> Type | mk (a : A) : Box A Tag.zero`
    let n_box = a.intern_name_str(NameId::ANONYMOUS, "Box");
    let n_box_mk = a.intern_name_str(n_box, "mk");
    let n_box_rec = a.intern_name_str(n_box, "rec");
    let box_c = a.intern_const(n_box, &[]);
    let box_mk_c = a.intern_const(n_box_mk, &[]);
    let box_ty = test_pis(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nt, tag_c, BinderInfo::Default),
        ],
        type0,
    );
    let box_a_zero = test_apps(&mut a, box_c, &[b1, tag_zero_c]);
    let box_mk_ty = test_pis(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nx, b0, BinderInfo::Default),
        ],
        box_a_zero,
    );
    let box_a_t = test_apps(&mut a, box_c, &[b1, b0]);
    let box_motive_ty = test_pis(
        &mut a,
        &[
            (nt, tag_c, BinderInfo::Default),
            (nx, box_a_t, BinderInfo::Default),
        ],
        sort_u,
    );
    let box_mk_a_x = test_apps(&mut a, box_mk_c, &[b2, b0]);
    let box_minor_body = test_apps(&mut a, b1, &[tag_zero_c, box_mk_a_x]);
    let box_minor_ty = a.intern_forall(nx, b1, box_minor_body, BinderInfo::Default);
    let box_a_t_major = test_apps(&mut a, box_c, &[b3, b0]);
    let box_ret_body = test_apps(&mut a, b3, &[b1, b0]);
    let box_rec_ty = test_pis(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nm1, box_motive_ty, BinderInfo::Implicit),
            (nmk, box_minor_ty, BinderInfo::Default),
            (nt, tag_c, BinderInfo::Default),
            (nx, box_a_t_major, BinderInfo::Default),
        ],
        box_ret_body,
    );
    let mk_app_x = a.intern_app(b1, b0);
    let box_rule_rhs = test_lams(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nm1, box_motive_ty, BinderInfo::Implicit),
            (nmk, box_minor_ty, BinderInfo::Default),
            (nx, b2, BinderInfo::Default),
        ],
        mk_app_x,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_box,
            level_params: Box::new([]),
            ty: box_ty,
            num_params: 1,
            num_indices: 1,
            all: Box::new([n_box]),
            ctors: Box::new([n_box_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_box_mk,
            level_params: Box::new([]),
            ty: box_mk_ty,
            indep_ind: n_box,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_box_rec,
            level_params: Box::new([nu]),
            ty: box_rec_ty,
            all: Box::new([n_box]),
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_box_mk,
                nfields: 1,
                rhs: box_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 3. `inductive Tree : Type | leaf : Tree | node (b : Box Tree Tag.zero) : Tree`
    let n_tree = a.intern_name_str(NameId::ANONYMOUS, "Tree");
    let n_tree_leaf = a.intern_name_str(n_tree, "leaf");
    let n_tree_node = a.intern_name_str(n_tree, "node");
    let n_tree_rec = a.intern_name_str(n_tree, "rec");
    let n_tree_rec1 = a.intern_name_str(n_tree, "rec_1");
    let tree_c = a.intern_const(n_tree, &[]);
    let tree_leaf_c = a.intern_const(n_tree_leaf, &[]);
    let tree_node_c = a.intern_const(n_tree_node, &[]);
    let tree_rec_c = a.intern_const(n_tree_rec, &[lu]);
    let tree_rec1_c = a.intern_const(n_tree_rec1, &[lu]);

    let box_tree_zero = test_apps(&mut a, box_c, &[tree_c, tag_zero_c]);
    let tree_node_ty = a.intern_forall(nx, box_tree_zero, tree_c, BinderInfo::Default);

    let m1_ty = a.intern_forall(nx, tree_c, sort_u, BinderInfo::Default);
    let box_tree_b0 = test_apps(&mut a, box_c, &[tree_c, b0]);
    let m2_ty = test_pis(
        &mut a,
        &[
            (nt, tag_c, BinderInfo::Default),
            (nx, box_tree_b0, BinderInfo::Default),
        ],
        sort_u,
    );
    let minor_leaf_ty = a.intern_app(b1, tree_leaf_c);
    let node_ih_ty = test_apps(&mut a, b2, &[tag_zero_c, b0]);
    let tree_node_b1 = a.intern_app(tree_node_c, b1);
    let node_ret_ty = a.intern_app(b4, tree_node_b1);
    let minor_node_ty = test_pis(
        &mut a,
        &[
            (nx, box_tree_zero, BinderInfo::Default),
            (nt, node_ih_ty, BinderInfo::Default),
        ],
        node_ret_ty,
    );
    let mk_ih_ty = a.intern_app(b4, b0);
    let box_mk_tree_b1 = test_apps(&mut a, box_mk_c, &[tree_c, b1]);
    let mk_ret_ty = test_apps(&mut a, b4, &[tag_zero_c, box_mk_tree_b1]);
    let minor_mk_ty = test_pis(
        &mut a,
        &[
            (nx, tree_c, BinderInfo::Default),
            (nt, mk_ih_ty, BinderInfo::Default),
        ],
        mk_ret_ty,
    );

    let common_binders = [
        (nm1, m1_ty, BinderInfo::Implicit),
        (nm2, m2_ty, BinderInfo::Implicit),
        (nleaf, minor_leaf_ty, BinderInfo::Default),
        (nnode, minor_node_ty, BinderInfo::Default),
        (nmk, minor_mk_ty, BinderInfo::Default),
    ];

    let rec0_ret = a.intern_app(b5, b0);
    let rec0_body = a.intern_forall(nx, tree_c, rec0_ret, BinderInfo::Default);
    let tree_rec_ty = test_pis(&mut a, &common_binders, rec0_body);

    let rec1_ret = test_apps(&mut a, b5, &[b1, b0]);
    let rec1_body = test_pis(
        &mut a,
        &[
            (nt, tag_c, BinderInfo::Default),
            (nx, box_tree_b0, BinderInfo::Default),
        ],
        rec1_ret,
    );
    let tree_rec1_ty = test_pis(&mut a, &common_binders, rec1_body);

    let rule_leaf_rhs = test_lams(&mut a, &common_binders, b2);
    let rec1_app = test_apps(&mut a, tree_rec1_c, &[b5, b4, b3, b2, b1, tag_zero_c, b0]);
    let node_call = test_apps(&mut a, b2, &[b0, rec1_app]);
    let rule_node_body = a.intern_lam(nx, box_tree_zero, node_call, BinderInfo::Default);
    let rule_node_rhs = test_lams(&mut a, &common_binders, rule_node_body);

    let rec0_app = test_apps(&mut a, tree_rec_c, &[b5, b4, b3, b2, b1, b0]);
    let mk_call = test_apps(&mut a, b1, &[b0, rec0_app]);
    let rule_mk_body = a.intern_lam(nx, tree_c, mk_call, BinderInfo::Default);
    let rule_mk_rhs = test_lams(&mut a, &common_binders, rule_mk_body);

    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_tree,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_tree]),
            ctors: Box::new([n_tree_leaf, n_tree_node]),
            num_nested: 1,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_tree_leaf,
                level_params: Box::new([]),
                ty: tree_c,
                indep_ind: n_tree,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_tree_node,
                level_params: Box::new([]),
                ty: tree_node_ty,
                indep_ind: n_tree,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![
            RecursorInfo {
                name: n_tree_rec,
                level_params: Box::new([nu]),
                ty: tree_rec_ty,
                all: Box::new([n_tree]),
                num_params: 0,
                num_indices: 0,
                num_motives: 2,
                num_minors: 3,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_tree_leaf,
                        nfields: 0,
                        rhs: rule_leaf_rhs,
                    },
                    RecursorRule {
                        ctor: n_tree_node,
                        nfields: 1,
                        rhs: rule_node_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            },
            RecursorInfo {
                name: n_tree_rec1,
                level_params: Box::new([nu]),
                ty: tree_rec1_ty,
                all: Box::new([n_tree]),
                num_params: 0,
                num_indices: 1,
                num_motives: 2,
                num_minors: 3,
                rules: Box::new([RecursorRule {
                    ctor: n_box_mk,
                    nfields: 1,
                    rhs: rule_mk_rhs,
                }]),
                k: false,
                is_unsafe: false,
            },
        ],
    );

    a.finalize_readonly();
    let (out, _) = check_arena_v2(&a, CheckConfig::default());
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "valid nested inductive with non-recursive index must accept, got: {out:?}"
    );
}

#[test]
fn issue446_nested_inductive_index_mentioning_outer_rejected() {
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, RecursorInfo, RecursorRule,
    };

    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);

    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let na = a.intern_name_str(NameId::ANONYMOUS, "A");
    let nt = a.intern_name_str(NameId::ANONYMOUS, "t");
    let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
    let nm1 = a.intern_name_str(NameId::ANONYMOUS, "m1");
    let nm2 = a.intern_name_str(NameId::ANONYMOUS, "m2");
    let nleaf = a.intern_name_str(NameId::ANONYMOUS, "leaf");
    let nnode = a.intern_name_str(NameId::ANONYMOUS, "node");
    let nmk = a.intern_name_str(NameId::ANONYMOUS, "mk");

    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let b5 = a.intern_bvar(5);
    let b6 = a.intern_bvar(6);

    // 1. `inductive Fam (A : Type) : (x : A) -> Type | mk (x : A) : Fam A x`
    let n_fam = a.intern_name_str(NameId::ANONYMOUS, "Fam");
    let n_fam_mk = a.intern_name_str(n_fam, "mk");
    let n_fam_rec = a.intern_name_str(n_fam, "rec");
    let fam_c = a.intern_const(n_fam, &[]);
    let fam_mk_c = a.intern_const(n_fam_mk, &[]);
    let fam_ty = test_pis(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nx, b0, BinderInfo::Default),
        ],
        type0,
    );
    let fam_a_x = test_apps(&mut a, fam_c, &[b1, b0]);
    let fam_mk_ty = test_pis(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nx, b0, BinderInfo::Default),
        ],
        fam_a_x,
    );
    let fam_motive_ty = test_pis(
        &mut a,
        &[
            (nx, b0, BinderInfo::Default),
            (nf, fam_a_x, BinderInfo::Default),
        ],
        sort_u,
    );
    let fam_mk_a_x = test_apps(&mut a, fam_mk_c, &[b2, b0]);
    let fam_minor_body = test_apps(&mut a, b1, &[b0, fam_mk_a_x]);
    let fam_minor_ty = a.intern_forall(nx, b1, fam_minor_body, BinderInfo::Default);
    let fam_a_x_major = test_apps(&mut a, fam_c, &[b3, b0]);
    let fam_ret_body = test_apps(&mut a, b3, &[b1, b0]);
    let fam_rec_ty = test_pis(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nm1, fam_motive_ty, BinderInfo::Implicit),
            (nmk, fam_minor_ty, BinderInfo::Default),
            (nx, b2, BinderInfo::Default),
            (nf, fam_a_x_major, BinderInfo::Default),
        ],
        fam_ret_body,
    );
    let fam_mk_x = a.intern_app(b1, b0);
    let fam_rule_rhs = test_lams(
        &mut a,
        &[
            (na, type0, BinderInfo::Default),
            (nm1, fam_motive_ty, BinderInfo::Implicit),
            (nmk, fam_minor_ty, BinderInfo::Default),
            (nx, b2, BinderInfo::Default),
        ],
        fam_mk_x,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_fam,
            level_params: Box::new([]),
            ty: fam_ty,
            num_params: 1,
            num_indices: 1,
            all: Box::new([n_fam]),
            ctors: Box::new([n_fam_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_fam_mk,
            level_params: Box::new([]),
            ty: fam_mk_ty,
            indep_ind: n_fam,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_fam_rec,
            level_params: Box::new([nu]),
            ty: fam_rec_ty,
            all: Box::new([n_fam]),
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_fam_mk,
                nfields: 1,
                rhs: fam_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2. Illegal inductive-inductive nesting:
    // `inductive T : Type | leaf : T | node (t : T) (f : Fam T t) : T`
    let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
    let n_t_leaf = a.intern_name_str(n_t, "leaf");
    let n_t_node = a.intern_name_str(n_t, "node");
    let n_t_rec = a.intern_name_str(n_t, "rec");
    let n_t_rec1 = a.intern_name_str(n_t, "rec_1");
    let t_c = a.intern_const(n_t, &[]);
    let t_leaf_c = a.intern_const(n_t_leaf, &[]);
    let t_node_c = a.intern_const(n_t_node, &[]);
    let t_rec_c = a.intern_const(n_t_rec, &[lu]);
    let t_rec1_c = a.intern_const(n_t_rec1, &[lu]);

    let fam_t_b0 = test_apps(&mut a, fam_c, &[t_c, b0]);
    let t_node_ty = test_pis(
        &mut a,
        &[
            (nt, t_c, BinderInfo::Default),
            (nf, fam_t_b0, BinderInfo::Default),
        ],
        t_c,
    );

    // Complete valid-looking recursors so disabling `NESTED_INDEX_OCC` would accept.
    let m1_ty = a.intern_forall(nt, t_c, sort_u, BinderInfo::Default);
    let m2_ty = test_pis(
        &mut a,
        &[
            (nt, t_c, BinderInfo::Default),
            (nf, fam_t_b0, BinderInfo::Default),
        ],
        sort_u,
    );
    let minor_leaf_ty = a.intern_app(b1, t_leaf_c);
    let node_ih_t = a.intern_app(b4, b1);
    let node_ih_f = test_apps(&mut a, b4, &[b2, b1]);
    let t_node_32 = test_apps(&mut a, t_node_c, &[b3, b2]);
    let node_ret = a.intern_app(b6, t_node_32);
    let minor_node_ty = test_pis(
        &mut a,
        &[
            (nt, t_c, BinderInfo::Default),
            (nf, fam_t_b0, BinderInfo::Default),
            (nx, node_ih_t, BinderInfo::Default),
            (na, node_ih_f, BinderInfo::Default),
        ],
        node_ret,
    );
    let mk_ih = a.intern_app(b4, b0);
    let fam_mk_t_b1 = test_apps(&mut a, fam_mk_c, &[t_c, b1]);
    let mk_ret = test_apps(&mut a, b4, &[b1, fam_mk_t_b1]);
    let minor_mk_ty = test_pis(
        &mut a,
        &[
            (nx, t_c, BinderInfo::Default),
            (na, mk_ih, BinderInfo::Default),
        ],
        mk_ret,
    );

    let common_binders = [
        (nm1, m1_ty, BinderInfo::Implicit),
        (nm2, m2_ty, BinderInfo::Implicit),
        (nleaf, minor_leaf_ty, BinderInfo::Default),
        (nnode, minor_node_ty, BinderInfo::Default),
        (nmk, minor_mk_ty, BinderInfo::Default),
    ];

    let rec0_ret = a.intern_app(b5, b0);
    let rec0_body = a.intern_forall(nt, t_c, rec0_ret, BinderInfo::Default);
    let t_rec_ty = test_pis(&mut a, &common_binders, rec0_body);

    let rec1_ret = test_apps(&mut a, b5, &[b1, b0]);
    let rec1_body = test_pis(
        &mut a,
        &[
            (nt, t_c, BinderInfo::Default),
            (nf, fam_t_b0, BinderInfo::Default),
        ],
        rec1_ret,
    );
    let t_rec1_ty = test_pis(&mut a, &common_binders, rec1_body);

    let rule_leaf_rhs = test_lams(&mut a, &common_binders, b2);
    let r0_t = test_apps(&mut a, t_rec_c, &[b6, b5, b4, b3, b2, b1]);
    let r1_tf = test_apps(&mut a, t_rec1_c, &[b6, b5, b4, b3, b2, b1, b0]);
    let node_call = test_apps(&mut a, b3, &[b1, b0, r0_t, r1_tf]);
    let rule_node_body = test_lams(
        &mut a,
        &[
            (nt, t_c, BinderInfo::Default),
            (nf, fam_t_b0, BinderInfo::Default),
        ],
        node_call,
    );
    let rule_node_rhs = test_lams(&mut a, &common_binders, rule_node_body);

    let r0_x = test_apps(&mut a, t_rec_c, &[b5, b4, b3, b2, b1, b0]);
    let mk_call = test_apps(&mut a, b1, &[b0, r0_x]);
    let rule_mk_body = a.intern_lam(nx, t_c, mk_call, BinderInfo::Default);
    let rule_mk_rhs = test_lams(&mut a, &common_binders, rule_mk_body);

    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_t,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_t]),
            ctors: Box::new([n_t_leaf, n_t_node]),
            num_nested: 1,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_t_leaf,
                level_params: Box::new([]),
                ty: t_c,
                indep_ind: n_t,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_t_node,
                level_params: Box::new([]),
                ty: t_node_ty,
                indep_ind: n_t,
                cidx: 1,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![
            RecursorInfo {
                name: n_t_rec,
                level_params: Box::new([nu]),
                ty: t_rec_ty,
                all: Box::new([n_t]),
                num_params: 0,
                num_indices: 0,
                num_motives: 2,
                num_minors: 3,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_t_leaf,
                        nfields: 0,
                        rhs: rule_leaf_rhs,
                    },
                    RecursorRule {
                        ctor: n_t_node,
                        nfields: 2,
                        rhs: rule_node_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            },
            RecursorInfo {
                name: n_t_rec1,
                level_params: Box::new([nu]),
                ty: t_rec1_ty,
                all: Box::new([n_t]),
                num_params: 0,
                num_indices: 1,
                num_motives: 2,
                num_minors: 3,
                rules: Box::new([RecursorRule {
                    ctor: n_fam_mk,
                    nfields: 1,
                    rhs: rule_mk_rhs,
                }]),
                k: false,
                is_unsafe: false,
            },
        ],
    );

    a.finalize_readonly();
    let (out, _) = check_arena_v2(&a, CheckConfig::default());
    assert!(
        matches!(out, KernelOutcome::Rejected(ref e) if e.code == "NESTED_INDEX_OCC"),
        "nested inductive index mentioning outer family must reject with NESTED_INDEX_OCC, got: {out:?}"
    );
}

#[cfg(feature = "prim-cert")]
#[test]
fn issue446_nat_sub_open_and_nat_pow_monotone_disproof_symmetric() {
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use num_bigint::BigUint;

    let build_nat_arena = |forged_pred: bool| {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let sort_u = a.intern_sort(lu);

        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let ny = a.intern_name_str(NameId::ANONYMOUS, "y");
        let nm = a.intern_name_str(NameId::ANONYMOUS, "m");
        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = a.intern_name_str(n_nat, "zero");
        let n_succ = a.intern_name_str(n_nat, "succ");
        let n_rec = a.intern_name_str(n_nat, "rec");
        let n_pred = a.intern_name_str(n_nat, "pred");
        let n_add = a.intern_name_str(n_nat, "add");
        let n_sub = a.intern_name_str(n_nat, "sub");
        let n_mul = a.intern_name_str(n_nat, "mul");
        let n_pow = a.intern_name_str(n_nat, "pow");

        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);

        let nat_c = a.intern_const(n_nat, &[]);
        let zero_c = a.intern_const(n_zero, &[]);
        let succ_c = a.intern_const(n_succ, &[]);
        let rec_u_c = a.intern_const(n_rec, &[lu]);
        let rec_1_c = a.intern_const(n_rec, &[l1]);

        let unary_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let bin_ty = a.intern_forall(nx, nat_c, unary_ty, BinderInfo::Default);

        // Canonical `Nat.rec.{u}`
        let mot_ty = a.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let mz_ty = a.intern_app(b0, zero_c);
        let ms_ih = a.intern_app(b2, b0);
        let succ_b1 = a.intern_app(succ_c, b1);
        let ms_ret = a.intern_app(b3, succ_b1);
        let ms_ty = test_pis(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, ms_ih, BinderInfo::Default),
            ],
            ms_ret,
        );
        let rec_ret = a.intern_app(b3, b0);
        let rec_binders = [
            (nm, mot_ty, BinderInfo::Implicit),
            (n_zero, mz_ty, BinderInfo::Default),
            (n_succ, ms_ty, BinderInfo::Default),
        ];
        let rec_major = a.intern_forall(nx, nat_c, rec_ret, BinderInfo::Default);
        let rec_ty = test_pis(&mut a, &rec_binders, rec_major);
        let rule_z = test_lams(&mut a, &rec_binders, b1);
        let ih = test_apps(&mut a, rec_u_c, &[b3, b2, b1, b0]);
        let rule_s_call = test_apps(&mut a, b1, &[b0, ih]);
        let rule_s_body = a.intern_lam(nx, nat_c, rule_s_call, BinderInfo::Default);
        let rule_s = test_lams(&mut a, &rec_binders, rule_s_body);

        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: n_zero,
                    level_params: Box::new([]),
                    ty: nat_c,
                    indep_ind: n_nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: n_succ,
                    level_params: Box::new([]),
                    ty: unary_ty,
                    indep_ind: n_nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: rule_z,
                    },
                    RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: rule_s,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let const_nat_motive = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let real_pred_step = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            b1,
        );
        let real_pred_body = test_apps(
            &mut a,
            rec_1_c,
            &[const_nat_motive, zero_c, real_pred_step, b0],
        );
        let real_pred_val = a.intern_lam(nx, nat_c, real_pred_body, BinderInfo::Default);
        let n_real_pred = a.intern_name_str(n_nat, "realPred");
        a.push_decl(Decl::Definition {
            name: n_real_pred,
            level_params: Box::new([]),
            ty: unary_ty,
            val: real_pred_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_real_pred]),
        });

        let pred_val = if forged_pred {
            a.intern_lam(nx, nat_c, zero_c, BinderInfo::Default)
        } else {
            real_pred_val
        };
        a.push_decl(Decl::Definition {
            name: n_pred,
            level_params: Box::new([]),
            ty: unary_ty,
            val: pred_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pred]),
        });

        let succ_b0 = a.intern_app(succ_c, b0);
        let add_step = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            succ_b0,
        );
        let add_body = test_apps(&mut a, rec_1_c, &[const_nat_motive, b1, add_step, b0]);
        let add_val = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            add_body,
        );
        a.push_decl(Decl::Definition {
            name: n_add,
            level_params: Box::new([]),
            ty: bin_ty,
            val: add_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add]),
        });

        let pred_for_sub_c = a.intern_const(if forged_pred { n_real_pred } else { n_pred }, &[]);
        let pred_b0 = a.intern_app(pred_for_sub_c, b0);
        let sub_step = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            pred_b0,
        );
        let sub_body = test_apps(&mut a, rec_1_c, &[const_nat_motive, b1, sub_step, b0]);
        let sub_val = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            sub_body,
        );
        a.push_decl(Decl::Definition {
            name: n_sub,
            level_params: Box::new([]),
            ty: bin_ty,
            val: sub_val,
            hints: ReducibilityHints::Regular(3),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_sub]),
        });

        let add_c = a.intern_const(n_add, &[]);
        let add_b0_b3 = test_apps(&mut a, add_c, &[b0, b3]);
        let mul_step = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            add_b0_b3,
        );
        let mul_body = test_apps(&mut a, rec_1_c, &[const_nat_motive, zero_c, mul_step, b0]);
        let mul_val = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            mul_body,
        );
        a.push_decl(Decl::Definition {
            name: n_mul,
            level_params: Box::new([]),
            ty: bin_ty,
            val: mul_val,
            hints: ReducibilityHints::Regular(3),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_mul]),
        });

        let mul_c = a.intern_const(n_mul, &[]);
        let one_c = a.intern_app(succ_c, zero_c);
        let mul_b0_b3 = test_apps(&mut a, mul_c, &[b0, b3]);
        let pow_step = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            mul_b0_b3,
        );
        let pow_body = test_apps(&mut a, rec_1_c, &[const_nat_motive, one_c, pow_step, b0]);
        let pow_val = test_lams(
            &mut a,
            &[
                (nx, nat_c, BinderInfo::Default),
                (ny, nat_c, BinderInfo::Default),
            ],
            pow_body,
        );
        a.push_decl(Decl::Definition {
            name: n_pow,
            level_params: Box::new([]),
            ty: bin_ty,
            val: pow_val,
            hints: ReducibilityHints::Regular(4),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pow]),
        });

        a.finalize_readonly();
        (a, n_nat, n_pred, n_add, n_sub, n_pow)
    };

    let (a, n_nat, n_pred, n_add, n_sub, n_pow) = build_nat_arena(false);
    let (out, _) = check_arena_v2(&a, CheckConfig::default());
    assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    assert_eq!(prim.nat_op(n_sub.0), Some(crate::nat::NatOp::Sub));
    assert_eq!(prim.nat_op(n_pow.0), Some(crate::nat::NatOp::Pow));
    let nats = SharedNaturals::default();

    for force_iter in [false, true] {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };

        let nat_ty = c.v(Val::Const(n_nat.0, 0));
        let x = c.local(nat_ty);
        let y = c.local(nat_ty);
        let sub_fn = c.v(Val::Const(n_sub.0, 0));
        let pred_fn = c.v(Val::Const(n_pred.0, 0));
        let add_fn = c.v(Val::Const(n_add.0, 0));
        let pow_fn = c.v(Val::Const(n_pow.0, 0));

        let big_2p64_idx = c.h.big.len() as u32;
        c.h.big.push(BigUint::from(1u64) << 64);
        let v_2p64 = c.v(Val::Big(big_2p64_idx));
        let big_2p64_plus1_idx = c.h.big.len() as u32;
        c.h.big.push((BigUint::from(1u64) << 64) + 1u64);
        let v_2p64_plus1 = c.v(Val::Big(big_2p64_plus1_idx));
        let v_max_u64 = c.v(Val::Small(u64::MAX));
        let v0 = c.v(Val::Small(0));
        let v1 = c.v(Val::Small(1));
        let v2 = c.v(Val::Small(2));
        let v3 = c.v(Val::Small(3));
        let v10 = c.v(Val::Small(10));
        let v1024 = c.v(Val::Small(1024));
        let v5000 = c.v(Val::Small(5000));
        let v4999 = c.v(Val::Small(4999));

        // Deliverable 2: open `Nat.sub` vs `Nat.pred` (both directions & nested)
        let sub_2p64 = c.app2(sub_fn, x, v_2p64);
        let sub_max = c.app2(sub_fn, x, v_max_u64);
        let pred_sub_max = c.app(pred_fn, sub_max);
        assert!(
            c.eq(sub_2p64, pred_sub_max).unwrap(),
            "force_iter={force_iter}"
        );
        assert!(
            c.eq(pred_sub_max, sub_2p64).unwrap(),
            "force_iter={force_iter}"
        );

        let sub_2p64_p1 = c.app2(sub_fn, x, v_2p64_plus1);
        let pred2_sub_max = c.app(pred_fn, pred_sub_max);
        assert!(
            c.eq(sub_2p64_p1, pred2_sub_max).unwrap(),
            "force_iter={force_iter}"
        );

        let sub_5000 = c.app2(sub_fn, x, v5000);
        let sub_4999 = c.app2(sub_fn, x, v4999);
        let pred_sub_4999 = c.app(pred_fn, sub_4999);
        assert!(
            c.eq(sub_5000, pred_sub_4999).unwrap(),
            "force_iter={force_iter}"
        );

        // Deliverable 3: `Nat.pow` O(1) monotone lower-bound disproof (no NAT_POW_LIMIT decline!)
        let pow_2_huge = c.app2(pow_fn, v2, v_2p64);
        assert!(!c.eq(pow_2_huge, v0).unwrap(), "force_iter={force_iter}");
        assert!(!c.eq(v0, pow_2_huge).unwrap(), "force_iter={force_iter}");
        assert!(!c.eq(pow_2_huge, v1).unwrap(), "force_iter={force_iter}");
        assert!(!c.eq(v1, pow_2_huge).unwrap(), "force_iter={force_iter}");
        let add_0_0 = c.app2(add_fn, v0, v0);
        assert!(
            !c.eq(pow_2_huge, add_0_0).unwrap(),
            "force_iter={force_iter}"
        );
        let big_2p100_idx = c.h.big.len() as u32;
        c.h.big.push(BigUint::from(1u64) << 100);
        let v_2p100 = c.v(Val::Big(big_2p100_idx));
        let pow_3_huge = c.app2(pow_fn, v3, v_2p64);
        assert!(
            !c.eq(pow_3_huge, v_2p100).unwrap(),
            "force_iter={force_iter}"
        );

        // Edge cases that MUST accept cleanly:
        let pow_0_huge = c.app2(pow_fn, v0, v_2p64);
        assert!(c.eq(pow_0_huge, v0).unwrap(), "force_iter={force_iter}");
        let pow_1_huge = c.app2(pow_fn, v1, v_2p64);
        assert!(c.eq(pow_1_huge, v1).unwrap(), "force_iter={force_iter}");
        let pow_0_0 = c.app2(pow_fn, v0, v0);
        assert!(c.eq(pow_0_0, v1).unwrap(), "force_iter={force_iter}");
        let pow_huge_0 = c.app2(pow_fn, pow_2_huge, v0);
        assert!(c.eq(pow_huge_0, v1).unwrap(), "force_iter={force_iter}");
        let pow_2_1 = c.app2(pow_fn, v2, v1);
        assert!(c.eq(pow_2_1, v2).unwrap(), "force_iter={force_iter}");
        let pow_2_10 = c.app2(pow_fn, v2, v10);
        assert!(c.eq(pow_2_10, v1024).unwrap(), "force_iter={force_iter}");
        let pow_x_huge = c.app2(pow_fn, x, v_2p64);
        assert!(
            c.eq(pow_x_huge, pow_x_huge).unwrap(),
            "force_iter={force_iter}"
        );
        let pow_2_y = c.app2(pow_fn, v2, y);
        assert!(c.eq(pow_2_y, pow_2_y).unwrap(), "force_iter={force_iter}");
    }

    // 2. Forged `Nat.pred _ := 0`: even with `NatOp::Sub` registered, `step_nat_sub_against_pred`
    //    must verify `Nat.sub va (succ vb) ≡ Nat.pred (Nat.sub va vb)` (which fails) and NOT step!
    let (af, nf_nat, nf_pred, _, nf_sub, _) = build_nat_arena(true);
    let owned_f = OwnedProgram::from_arena(&af, CheckPolicy::StrictArena, 1).unwrap();
    let view_f = owned_f.view(&af);
    let mut prim_f = Primitives::new(&view_f);
    prim_f.insert_op(nf_sub.0, crate::nat::NatOp::Sub);
    let mut cf = Check::new(&view_f, prim_f, &nats);
    cf.limit = view_f.decls.len() as u32;
    let nat_ty = cf.v(Val::Const(nf_nat.0, 0));
    let x = cf.local(nat_ty);
    let sub_fn = cf.v(Val::Const(nf_sub.0, 0));
    let pred_fn = cf.v(Val::Const(nf_pred.0, 0));
    let big_idx = cf.h.big.len() as u32;
    cf.h.big.push(BigUint::from(1u64) << 64);
    let v_2p64 = cf.v(Val::Big(big_idx));
    let v_max = cf.v(Val::Small(u64::MAX));
    let lhs = cf.app2(sub_fn, x, v_2p64);
    let sub_max = cf.app2(sub_fn, x, v_max);
    let rhs = cf.app(pred_fn, sub_max);
    assert!(
        !cf.eq(lhs, rhs).unwrap(),
        "Nat.sub must NOT step to forged Nat.pred"
    );
}

#[test]
fn issue446_type_ctor_chain_peel_and_prop_ctor_soundness() {
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);

    let n_n = a.intern_name_str(NameId::ANONYMOUS, "N");
    let n_o = a.intern_name_str(n_n, "O");
    let n_s = a.intern_name_str(n_n, "S");
    let n_rec = a.intern_name_str(n_n, "rec");
    let n_c = a.intern_const(n_n, &[]);
    let o_c = a.intern_const(n_o, &[]);
    let s_ty = a.intern_forall(nx, n_c, n_c, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_n]),
            ctors: Box::new([n_o, n_s]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_o,
                level_params: Box::new([]),
                ty: n_c,
                indep_ind: n_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_s,
                level_params: Box::new([]),
                ty: s_ty,
                indep_ind: n_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_rec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([n_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([
                RecursorRule {
                    ctor: n_o,
                    nfields: 0,
                    rhs: n_c,
                },
                RecursorRule {
                    ctor: n_s,
                    nfields: 1,
                    rhs: n_c,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let n_pw = a.intern_name_str(NameId::ANONYMOUS, "PWrap");
    let n_pw_mk = a.intern_name_str(n_pw, "mk");
    let n_pw_rec = a.intern_name_str(n_pw, "rec");
    let pw_c = a.intern_const(n_pw, &[]);
    let pw_mk_ty = a.intern_forall(nx, n_c, pw_c, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_pw,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_pw]),
            ctors: Box::new([n_pw_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_pw_mk,
            level_params: Box::new([]),
            ty: pw_mk_ty,
            indep_ind: n_pw,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_pw_rec,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([n_pw]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([RecursorRule {
                ctor: n_pw_mk,
                nfields: 1,
                rhs: pw_c,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let n_cdef = a.intern_name_str(NameId::ANONYMOUS, "c");
    a.push_decl(Decl::Definition {
        name: n_cdef,
        level_params: Box::new([]),
        ty: n_c,
        val: o_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_cdef]),
    });
    let n_id = a.intern_name_str(NameId::ANONYMOUS, "idN");
    let id_val = a.intern_lam(nx, n_c, b0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::new([]),
        ty: s_ty,
        val: id_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_id]),
    });

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();

    for force_iter in [false, true] {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };

        let s_fn = c.v(Val::Const(n_s.0, 0));
        let id_fn = c.v(Val::Const(n_id.0, 0));
        let mut lhs = c.v(Val::Const(n_o.0, 0));
        let mut rhs = c.v(Val::Const(n_cdef.0, 0));
        for _ in 0..5000 {
            lhs = c.app(s_fn, lhs);
            rhs = c.app(s_fn, rhs);
        }
        let app_l = c.app(id_fn, lhs);
        let app_r = c.app(id_fn, rhs);
        let before_steps = c.steps;
        assert!(c.eq(app_l, app_r).unwrap(), "force_iter={force_iter}");
        let used_steps = c.steps - before_steps;
        if cfg!(feature = "accel-vm") {
            assert!(
                used_steps < 50,
                "deep Type ctor chain peel must resolve in O(1) steps (force_iter={force_iter}, used_steps={used_steps})"
            );
        }

        // Direct non-speculative comparison (`!in_speculate`) must ALSO hit `peel_unary_type_ctor_chain`
        // rather than recursing through `eq_args` into `eq_iter` (preserving O(1) steps, purity, and UF union).
        if cfg!(feature = "accel-vm") && !force_iter && NATIVE_DEPTH_LIMIT > 0 {
            let mut c_dir = Check::new(&view, prim.clone(), &nats);
            c_dir.limit = view.decls.len() as u32;
            let s_fn = c_dir.v(Val::Const(n_s.0, 0));
            let mut d_lhs = c_dir.v(Val::Const(n_o.0, 0));
            let mut d_rhs = c_dir.v(Val::Const(n_cdef.0, 0));
            for _ in 0..5000 {
                d_lhs = c_dir.app(s_fn, d_lhs);
                d_rhs = c_dir.app(s_fn, d_rhs);
            }
            let before = c_dir.steps;
            assert!(c_dir.eq(d_lhs, d_rhs).unwrap());
            let used = c_dir.steps - before;
            assert!(
                used < 50,
                "direct non-speculative deep Type ctor chain must peel iteratively (used={used})"
            );
            if NATIVE_DEPTH_LIMIT > 0 {
                assert!(
                    !c_dir.eq_impure,
                    "direct non-speculative deep Type ctor chain peel must stay pure"
                );
                assert_eq!(
                    c_dir.h.uf_find(d_lhs),
                    c_dir.h.uf_find(d_rhs),
                    "pure direct Type ctor chain equality must populate UF union"
                );

                // Peeling a fresh Type ctor chain onto already UF-unified bases `(o, c)` must
                // hit `uf_same` immediately after peeling without unfolding `c` again.
                let o_v = c_dir.v(Val::Const(n_o.0, 0));
                let c_v = c_dir.v(Val::Const(n_cdef.0, 0));
                assert!(c_dir.h.uf_same(o_v, c_v));
                let mut u_lhs = o_v;
                let mut u_rhs = c_v;
                for _ in 0..512 {
                    u_lhs = c_dir.app(s_fn, u_lhs);
                    u_rhs = c_dir.app(s_fn, u_rhs);
                }
                let before_uf = c_dir.steps;
                assert!(c_dir.eq(u_lhs, u_rhs).unwrap());
                assert!(
                    c_dir.steps - before_uf <= 4,
                    "post-peel UF fast path must avoid re-unfolding already-unified bases (used={})",
                    c_dir.steps - before_uf
                );
            }
        }

        let pw_mk = c.v(Val::Const(n_pw_mk.0, 0));
        let o_v = c.v(Val::Const(n_o.0, 0));
        let so_v = c.app(s_fn, o_v);
        let pw1 = c.app(pw_mk, o_v);
        let pw2 = c.app(pw_mk, so_v);
        assert!(
            c.eq(pw1, pw2).unwrap(),
            "Prop constructor proof irrelevance must remain intact (force_iter={force_iter})"
        );
    }
}

#[test]
fn issue446_verify_caches_passes_and_catches_poisoned_entries() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let np = a.intern_name_str(NameId::ANONYMOUS, "P");
    let nq = a.intern_name_str(NameId::ANONYMOUS, "Q");
    let n_id = a.intern_name_str(NameId::ANONYMOUS, "idP");
    let n_thm = a.intern_name_str(NameId::ANONYMOUS, "thmP");
    let b0 = a.intern_bvar(0);
    let p_c = a.intern_const(np, &[]);
    let id_ty = a.intern_forall(nx, p_c, p_c, BinderInfo::Default);
    let id_val = a.intern_lam(nx, p_c, b0, BinderInfo::Default);
    let id_c = a.intern_const(n_id, &[]);
    let id_b0 = a.intern_app(id_c, b0);
    let thm_val = a.intern_lam(nx, p_c, id_b0, BinderInfo::Default);

    a.push_decl(Decl::Axiom {
        name: np,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: nq,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::new([]),
        ty: id_ty,
        val: id_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_id]),
    });
    a.push_decl(Decl::Theorem {
        name: n_thm,
        level_params: Box::new([]),
        ty: id_ty,
        val: thm_val,
        all: Box::new([n_thm]),
    });
    a.finalize_readonly();

    let cfg = CheckConfig {
        verify_cache_rate: 1,
        ..CheckConfig::default()
    };
    let (out, _) = check_arena_v2(&a, cfg);
    assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");

    let (sess_res, _) = V2Session::from_arena(&a, cfg);
    assert!(sess_res.is_ok(), "{:?}", sess_res.err());

    let mut dpb = DirectProgramBuilder::with_input_len(256, CheckPolicy::StrictArena);
    let dn_p = dpb.intern_name_str(NameId::ANONYMOUS, "P").unwrap();
    let dn_t = dpb.intern_name_str(NameId::ANONYMOUS, "t").unwrap();
    let de_prop = dpb.push_sort(LevelId::ZERO).unwrap();
    let de_p = dpb.push_const(dn_p, &[]).unwrap();
    let de_b0 = dpb.push_bvar(0).unwrap();
    let de_ty = dpb.push_forall(de_p, de_p).unwrap();
    let de_lam = dpb.push_lam(de_p, de_b0).unwrap();
    dpb.push_axiom(dn_p, &[], de_prop, false);
    dpb.push_thm(dn_t, &[], de_ty, de_lam);
    let dp = dpb.finish();
    let (dp_out, _) = check_direct_program(&dp, cfg);
    assert!(matches!(dp_out, KernelOutcome::Accepted), "{dp_out:?}");

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_with_verify_rate(&view, 1);
    let nats = SharedNaturals::default();

    for force_iter in [false, true] {
        // 1. Poisoned `eval` cache entry:
        {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
            let e_p = view.decls[2].ty;
            let real_v = c.eval(e_p, 0).unwrap();
            let bogus_v = c.v(Val::Const(nq.0, 0));
            assert_ne!(real_v, bogus_v);
            let key = c.eval_cache_key(e_p, 0);
            c.h.eval.put(e_p, key, bogus_v);
            let err = c
                .eval(e_p, 0)
                .expect_err("poisoned eval cache must fail closed");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
        }

        // 2. Poisoned `infer` / `known_type` cache entry (`memo[v].ty`):
        {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
            let v_p = c.v(Val::Const(np.0, 0));
            let v_q = c.v(Val::Const(nq.0, 0));
            let _ = c.infer(v_p).unwrap();
            c.h.slots[v_p as usize].memo.ty = v_q;
            let err_check = c
                .check(v_p, v_q)
                .expect_err("poisoned memo.ty must fail closed in check");
            assert!(
                matches!(err_check.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
            let err_kt = c
                .known_type(v_p)
                .expect_err("poisoned memo.ty must fail closed in known_type");
            assert!(
                matches!(err_kt.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
        }

        // 3. Poisoned `EqCache` entry claiming `P == Q`:
        {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
            let v_p = c.v(Val::Const(np.0, 0));
            let v_q = c.v(Val::Const(nq.0, 0));
            c.h.equal.put(v_p, v_q, true);
            let err = c
                .eq(v_p, v_q)
                .expect_err("poisoned EqCache entry must fail closed");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
        }

        // 4. Poisoned `uf_parent` merge claiming `P == Q`:
        {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
            let v_p = c.v(Val::Const(np.0, 0));
            let v_q = c.v(Val::Const(nq.0, 0));
            c.h.uf_union(v_p, v_q);
            let err = c
                .eq(v_p, v_q)
                .expect_err("poisoned uf_parent merge must fail closed");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
        }

        // 5. Poisoned `whnf` cache entry (`memo[v].wh`):
        {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
            let v_p = c.v(Val::Const(np.0, 0));
            let v_q = c.v(Val::Const(nq.0, 0));
            c.h.slots[v_p as usize].memo.set_wh_pure(v_q);
            let err = c
                .whnf(v_p)
                .expect_err("poisoned whnf cache entry must fail closed");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
        }

        // 6. Poisoned `checked_binders` cache entry for both `Val::Lam` and `Val::Let` (#498):
        {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
            let v_p = c.v(Val::Const(np.0, 0));
            let v_q = c.v(Val::Const(nq.0, 0));
            let v_prop = c.v(Val::Sort(0));
            // `fun (x : P) => x` actually has type `P -> P`, NOT `P -> Q`.
            let x_lam = c.local(v_p);
            let v_lam = c.abstract_lam(x_lam, x_lam);
            let x_pi = c.local(v_p);
            let bogus_lam_ty = c.abstract_pi(x_pi, v_q);
            // `let x : Prop := P in x` actually has type `Prop`, NOT `P`.
            let v_let = c.v(Val::Let(v_prop, v_p, v_p));
            let bogus_let_ty = v_p;

            let idx_lam = (v_lam.wrapping_mul(0x9e37_79b1) >> (32 - 15)) as usize;
            let idx_let = (v_let.wrapping_mul(0x9e37_79b1) >> (32 - 15)) as usize;
            c.h.checked_binders = vec![(0, 0, 0); 1 << 15];
            c.h.checked_binders[idx_lam] = (v_lam, bogus_lam_ty, c.limit);
            c.h.checked_binders[idx_let] = (v_let, bogus_let_ty, c.limit);

            let err_lam = c
                .check(v_lam, bogus_lam_ty)
                .expect_err("poisoned checked_binders entry for Val::Lam must fail closed");
            assert!(
                matches!(err_lam.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}, err={err_lam:?}"
            );

            let err_let = c
                .check(v_let, bogus_let_ty)
                .expect_err("poisoned checked_binders entry for Val::Let must fail closed");
            assert!(
                matches!(err_let.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}, err={err_let:?}"
            );
        }
    }
}

#[cfg(not(feature = "force-iter"))]
#[cfg(feature = "accel-vm")]
#[test]
fn v9_verify_caches_catches_poisoned_prefix_and_proj_step_slots() {
    use crate::accel_vm::{
        FastPrefixSlot, ProjStepSlot, SlowPrefixSlot, FAST_PREFIX_BITS, HEAD_RET_BITS,
        PROJ_STEP_BITS, SLOW_PREFIX_BITS,
    };
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, ReducibilityHints,
    };

    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);

    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = a.intern_name_str(NameId::ANONYMOUS, "y");
    let nz = a.intern_name_str(NameId::ANONYMOUS, "z");
    let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
    let n_u = a.intern_name_str(NameId::ANONYMOUS, "U");
    let n_a1 = a.intern_name_str(NameId::ANONYMOUS, "a1");
    let n_a2 = a.intern_name_str(NameId::ANONYMOUS, "a2");
    let n_b1 = a.intern_name_str(NameId::ANONYMOUS, "b1");
    let n_ffast = a.intern_name_str(NameId::ANONYMOUS, "fFast");
    let n_fslow = a.intern_name_str(NameId::ANONYMOUS, "fSlow");
    let n_pair = a.intern_name_str(NameId::ANONYMOUS, "PairT");
    let n_pair_mk = a.intern_name_str(n_pair, "mk");
    let n_pair_rec = a.intern_name_str(n_pair, "rec");
    let n_mk_pair = a.intern_name_str(NameId::ANONYMOUS, "mkPair");

    let e_t = a.intern_const(n_t, &[]);
    let e_u = a.intern_const(n_u, &[]);
    let e_a2 = a.intern_const(n_a2, &[]);
    let e_pair = a.intern_const(n_pair, &[]);
    let e_pair_mk = a.intern_const(n_pair_mk, &[]);

    for (name, ty) in [
        (n_t, type0),
        (n_u, type0),
        (n_a1, e_t),
        (n_a2, e_t),
        (n_b1, e_u),
    ] {
        a.push_decl(Decl::Axiom {
            name,
            level_params: Box::default(),
            ty,
            is_unsafe: false,
        });
    }

    // `fFast : T -> T -> T -> T` (`all_binders_fast == true`).
    let ffast_t2 = a.intern_forall(nz, e_t, e_t, BinderInfo::Default);
    let ffast_t1 = a.intern_forall(ny, e_t, ffast_t2, BinderInfo::Default);
    let ffast_ty = a.intern_forall(nx, e_t, ffast_t1, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_ffast,
        level_params: Box::default(),
        ty: ffast_ty,
        is_unsafe: false,
    });

    // `fSlow : (A : Type) -> (x : let _ : Type := A in A) -> (y : A) -> A` (`all_binders_fast == false`).
    let let_dom = a.intern_let(nx, type0, b0, b0, false);
    let fslow_t2 = a.intern_forall(nz, b1, b2, BinderInfo::Default);
    let fslow_t1 = a.intern_forall(ny, let_dom, fslow_t2, BinderInfo::Default);
    let fslow_ty = a.intern_forall(nx, type0, fslow_t1, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_fslow,
        level_params: Box::default(),
        ty: fslow_ty,
        is_unsafe: false,
    });

    // `PairT : Type`, `PairT.mk : T -> T -> PairT`, `mkPair : T -> PairT := fun x => PairT.mk x a2`.
    let pair_mk_t1 = a.intern_forall(ny, e_t, e_pair, BinderInfo::Default);
    let pair_mk_ty = a.intern_forall(nx, e_t, pair_mk_t1, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_pair,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![n_pair].into_boxed_slice(),
            ctors: vec![n_pair_mk].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_pair_mk,
            level_params: Box::default(),
            ty: pair_mk_ty,
            indep_ind: n_pair,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_pair_rec,
            level_params: Box::default(),
            ty: type0,
            all: vec![n_pair].into_boxed_slice(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );
    let mk_pair_ty = a.intern_forall(nx, e_t, e_pair, BinderInfo::Default);
    let mk_pair_app1 = a.intern_app(e_pair_mk, b0);
    let mk_pair_body = a.intern_app(mk_pair_app1, e_a2);
    let mk_pair_val = a.intern_lam(nx, e_t, mk_pair_body, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_mk_pair,
        level_params: Box::default(),
        ty: mk_pair_ty,
        val: mk_pair_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_mk_pair].into_boxed_slice(),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_with_verify_rate(&view, 1);
    let nats = SharedNaturals::default();

    // 1. `fast_prefix_cache`: legitimate hit passes under verify-caches; poisoned slot fails closed.
    {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        let v_f = c.v(Val::Const(n_ffast.0, 0));
        let v_a1 = c.v(Val::Const(n_a1.0, 0));
        let v_a2 = c.v(Val::Const(n_a2.0, 0));
        let v_b1 = c.v(Val::Const(n_b1.0, 0));

        let app3 = |c: &mut Check<'_>, f: V, a0: V, a1: V, a2: V| {
            let x1 = c.app(f, a0);
            let x2 = c.app(x1, a1);
            c.app(x2, a2)
        };
        let app_ok1 = app3(&mut c, v_f, v_a1, v_a2, v_a1);
        let app_ok2 = app3(&mut c, v_f, v_a1, v_a2, v_a2);
        assert!(c.infer(app_ok1).is_ok());
        assert!(
            c.h.accel_l1.fast_prefix_cache.is_some(),
            "fast_prefix_cache should be populated"
        );
        assert!(
            c.infer(app_ok2).is_ok(),
            "legitimate fast_prefix_cache hit must pass verification"
        );

        let app_bad = app3(&mut c, v_f, v_b1, v_a2, v_a1);
        let Val::App(_, bad_start, 3) = c.node(app_bad) else {
            panic!("expected 3-arg Val::App");
        };
        let h = ((u64::from(v_f) | (u64::from(v_b1) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(v_a2))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let pfx_idx = (h >> (64 - FAST_PREFIX_BITS)) as usize;
        let gen = c.h.accel_l1.prefix_gen;
        c.h.accel_l1.fast_prefix_cache.as_deref_mut().unwrap()[pfx_idx] = FastPrefixSlot {
            f: v_f,
            prev_start: bad_start,
            arg0: v_b1,
            prev_steps: 3,
            gen,
        };
        let err = c
            .infer(app_bad)
            .expect_err("poisoned fast_prefix_cache slot must fail closed");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH")
        );
    }

    // 2. `slow_prefix_cache`: legitimate hit passes; poisoned `envs[0]`, `envs[1]`, and bad arg fail closed.
    {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        let v_f = c.v(Val::Const(n_fslow.0, 0));
        let v_t = c.v(Val::Const(n_t.0, 0));
        let v_a1 = c.v(Val::Const(n_a1.0, 0));
        let v_a2 = c.v(Val::Const(n_a2.0, 0));
        let v_b1 = c.v(Val::Const(n_b1.0, 0));

        let app3 = |c: &mut Check<'_>, f: V, a0: V, a1: V, a2: V| {
            let x1 = c.app(f, a0);
            let x2 = c.app(x1, a1);
            c.app(x2, a2)
        };
        let app_ok1 = app3(&mut c, v_f, v_t, v_a1, v_a1);
        let app_ok2 = app3(&mut c, v_f, v_t, v_a1, v_a2);
        assert!(c.infer(app_ok1).is_ok());
        assert!(
            c.h.accel_l1.slow_prefix_cache.is_some(),
            "slow_prefix_cache should be populated"
        );
        assert!(
            c.infer(app_ok2).is_ok(),
            "legitimate slow_prefix_cache hit must pass verification"
        );

        let h_ok = ((u64::from(v_f) | (u64::from(v_t) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(v_a1))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx_ok = (h_ok >> (64 - SLOW_PREFIX_BITS)) as usize;
        let good_slot = c.h.accel_l1.slow_prefix_cache.as_deref().unwrap()[idx_ok];
        assert_ne!(good_slot.envs[0], 0);
        assert_ne!(good_slot.envs[1], 0);

        // 2a. Poison `envs[0]` while keeping `envs[1]` valid.
        c.h.slots[app_ok2 as usize].memo.ty = 0;
        c.h.accel_l1.slow_prefix_cache.as_deref_mut().unwrap()[idx_ok].envs[0] = 0;
        let err_e0 = c
            .infer(app_ok2)
            .expect_err("poisoned slow_prefix_cache envs[0] must fail closed");
        assert!(
            matches!(err_e0.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH")
        );

        // 2b. Restore `envs[0]`, poison `envs[1]`.
        c.h.slots[app_ok2 as usize].memo.ty = 0;
        c.h.accel_l1.slow_prefix_cache.as_deref_mut().unwrap()[idx_ok] = good_slot;
        c.h.accel_l1.slow_prefix_cache.as_deref_mut().unwrap()[idx_ok].envs[1] = 0;
        let err_e1 = c
            .infer(app_ok2)
            .expect_err("poisoned slow_prefix_cache envs[1] must fail closed");
        assert!(
            matches!(err_e1.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH")
        );

        // 2c. Poisoned bad arg (`b1 : U` instead of `T`).
        let app_bad = app3(&mut c, v_f, v_t, v_b1, v_a1);
        let Val::App(_, bad_start, 3) = c.node(app_bad) else {
            panic!("expected 3-arg Val::App");
        };
        let h_bad = ((u64::from(v_f) | (u64::from(v_t) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(v_b1))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx_bad = (h_bad >> (64 - SLOW_PREFIX_BITS)) as usize;
        let gen = c.h.accel_l1.prefix_gen;
        c.h.accel_l1.slow_prefix_cache.as_deref_mut().unwrap()[idx_bad] = SlowPrefixSlot {
            f: v_f,
            prev_start: bad_start,
            arg0: v_t,
            gen,
            saved_len: 3,
            _pad: 0,
            envs: good_slot.envs,
        };
        let err_bad = c
            .infer(app_bad)
            .expect_err("poisoned slow_prefix_cache bad arg must fail closed");
        assert!(
            matches!(err_bad.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH")
        );
    }

    // 3. `proj_step_cache`: legitimate hit passes; poisoned result fails closed.
    {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        let v_mk_pair = c.v(Val::Const(n_mk_pair.0, 0));
        let v_a1 = c.v(Val::Const(n_a1.0, 0));
        let v_a2 = c.v(Val::Const(n_a2.0, 0));
        let v_base = c.app(v_mk_pair, v_a1);
        let v_proj0 = c.v_proj(n_pair.0, 0, v_base);

        let w1 = c.whnf(v_proj0).expect("first projection succeeds");
        assert_eq!(w1, v_a1);
        assert!(
            c.h.accel_l1.proj_step_cache.is_some(),
            "proj_step_cache should be populated by lazy proj-def chain"
        );
        assert_eq!(
            c.h.slots[v_base as usize].memo.wh_raw(),
            0,
            "lazy proj-def chain must not force base WHNF"
        );

        // Clear `v_proj0` memo so the next `whnf` hits `proj_step_cache` legitimately.
        c.h.slots[v_proj0 as usize].memo.wh = 0;
        c.h.slots[v_proj0 as usize].memo.step = 0;
        let w2 = c
            .whnf(v_proj0)
            .expect("legitimate proj_step_cache hit must pass verification");
        assert_eq!(w2, v_a1);
        assert_eq!(
            c.h.slots[v_base as usize].memo.wh_raw(),
            0,
            "verify_proj_step_hit must preserve unforced base WHNF"
        );

        // Poison the `proj_step_cache` slot to claim field 0 is `a2` instead of `a1`.
        let h = u64::from(v_base).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ u64::from(n_pair.0).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let step_idx = (h >> (64 - PROJ_STEP_BITS)) as usize;
        let step_fidx_gen = u32::from(c.h.accel_l1.prefix_gen) << 16;
        c.h.accel_l1.proj_step_cache.as_deref_mut().unwrap()[step_idx] = ProjStepSlot {
            base: v_base,
            sname: n_pair.0,
            fidx_gen: step_fidx_gen,
            result: v_a2,
        };
        c.h.slots[v_proj0 as usize].memo.wh = 0;
        c.h.slots[v_proj0 as usize].memo.step = 0;
        let err = c
            .whnf(v_proj0)
            .expect_err("poisoned proj_step_cache slot must fail closed");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH")
        );
    }

    // 4. `head_ret_cache` (`RET_SORT_SUCC_PARAM` + `RET_POLY_CONST`): legitimate hit passes;
    //    poisoned return type fails closed; `Heap::clear()` clears `head_ret_cache`.
    {
        let mut a = GlobalArena::new();
        let n_u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let n_v = a.intern_name_str(NameId::ANONYMOUS, "v");
        let n_x = a.intern_name_str(NameId::ANONYMOUS, "x");
        let n_box = a.intern_name_str(NameId::ANONYMOUS, "Box");
        let n_f = a.intern_name_str(NameId::ANONYMOUS, "PolyBox");
        let n_g = a.intern_name_str(NameId::ANONYMOUS, "PolySort");
        let n_arg = a.intern_name_str(NameId::ANONYMOUS, "arg");
        let lu = a.intern_level(LevelNode::Param(n_u));
        let lsu = a.intern_level(LevelNode::Succ(lu));
        let s_u = a.intern_sort(lu);
        let s_su = a.intern_sort(lsu);
        let box_u = a.intern_const(n_box, &[lu]);
        // axiom Box.{u} : Sort (u + 1)
        a.decls.push(Decl::Axiom {
            name: n_box,
            level_params: vec![n_u].into_boxed_slice(),
            ty: s_su,
            is_unsafe: false,
        });
        // axiom PolyBox.{u} : Sort u -> Box.{u}
        let f_ty = a.intern_forall(n_x, s_u, box_u, BinderInfo::Default);
        a.decls.push(Decl::Axiom {
            name: n_f,
            level_params: vec![n_u].into_boxed_slice(),
            ty: f_ty,
            is_unsafe: false,
        });
        // axiom PolySort.{u} : Sort u -> Sort (u + 1)
        let g_ty = a.intern_forall(n_x, s_u, s_su, BinderInfo::Default);
        a.decls.push(Decl::Axiom {
            name: n_g,
            level_params: vec![n_u].into_boxed_slice(),
            ty: g_ty,
            is_unsafe: false,
        });
        // axiom arg.{v} : Sort v
        let lv = a.intern_level(LevelNode::Param(n_v));
        let s_v = a.intern_sort(lv);
        a.decls.push(Decl::Axiom {
            name: n_arg,
            level_params: vec![n_v].into_boxed_slice(),
            ty: s_v,
            is_unsafe: false,
        });
        let prog =
            OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).expect("build program");
        let view = prog.view(&a);
        let mut prim = Primitives::new(&view);
        prim.verify_cache_rate = 1;
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let us_v = c.h.levels.positional_params(1);
        let u_v = c.h.levels.lists.get(us_v)[0];
        assert!(
            u_v > 1,
            "positional param must exceed pre-interned Sort(0..=1)"
        );
        let us_0 = c.h.levels.intern_list(&[0]);
        let v_f_v = c.v_const(n_f.0, us_v);
        let v_g_v = c.v_const(n_g.0, us_v);
        let v_g_0 = c.v_const(n_g.0, us_0);
        let v_arg = c.v_const(n_arg.0, us_v);
        let v_arg0 = c.v_const(n_arg.0, us_0);

        // `PolySort.{0} arg.{0}` (`arg.{0} : Sort 0`) hits the `u0 == 0 => ID 2` fast path (`Sort(1)`).
        let app_g0 = c.app(v_g_0, v_arg0);
        assert_eq!(c.infer(app_g0).expect("PolySort.{0} arg.{0}"), 2);

        // `PolyBox.{v} arg` and `PolySort.{v} arg` populate and hit `head_ret_cache`.
        let app_fv = c.app(v_f_v, v_arg);
        let expected_box = c.v_const(n_box.0, us_v);
        assert_eq!(
            c.infer(app_fv).expect("first PolyBox.{v} arg"),
            expected_box
        );
        assert!(
            c.h.accel_l1.head_ret_cache.is_some(),
            "head_ret_cache should be populated by RET_POLY_CONST"
        );
        // Clear `app_fv`'s inferred memo so the second `infer` hits `head_ret_cache` legitimately.
        c.h.slots[app_fv as usize].memo.ty = 0;
        assert_eq!(
            c.infer(app_fv)
                .expect("legitimate head_ret_cache hit passes verify-caches"),
            expected_box
        );

        let app_gv = c.app(v_g_v, v_arg);
        let sv = c.h.levels.succ(u_v);
        let expected_sort = c.v(Val::Sort(sv));
        assert_eq!(
            c.infer(app_gv).expect("first PolySort.{v} arg"),
            expected_sort
        );
        c.h.slots[app_gv as usize].memo.ty = 0;
        assert_eq!(
            c.infer(app_gv)
                .expect("legitimate RET_SORT_SUCC_PARAM hit passes verify-caches"),
            expected_sort
        );

        // Poison `v_f_v`'s `head_ret_cache` entry to claim return type `Prop` (`1`) instead of `Box.{v}`.
        let slot_idx = (v_f_v.wrapping_mul(0x9e37_79b9) >> (32 - HEAD_RET_BITS)) as usize;
        c.h.accel_l1.head_ret_cache.as_deref_mut().unwrap()[slot_idx] = (v_f_v, 1);
        c.h.slots[app_fv as usize].memo.ty = 0;
        let err = c
            .infer(app_fv)
            .expect_err("poisoned head_ret_cache entry must fail closed");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH")
        );

        // `Heap::clear()` must reset `head_ret_cache` and preserve pre-interned `Sort(0)` / `Sort(1)`.
        c.h.clear();
        assert_eq!(c.h.slots.len(), 3);
        assert_eq!(c.h.slots[1].memo.ty, 2);
        assert_eq!(
            c.h.accel_l1.head_ret_cache.as_deref().unwrap()[slot_idx],
            (0, 0)
        );
    }
}

#[test]
fn issue450_v2_tx_preserves_verify_cache_rate_across_queries_and_add_decl_refresh() {
    use crate::decl::CheckConfig;
    use crate::tx::LocalCtx;
    use crate::types::{LevelId, LevelNode};
    use crate::V2Session;

    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = arena.intern_sort(LevelId::ZERO);
    let type0 = arena.intern_sort(l1);
    let n_base = arena.intern_name_str(NameId::ANONYMOUS, "BaseP");
    arena.push_decl(Decl::Axiom {
        name: n_base,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let e_base = arena.intern_const(n_base, &[]);

    // 1. Fresh `V2Session::new` with `verify_cache_rate = 1` (`cached_prim` starts as `None`).
    let mut session = V2Session::new(CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 1,
        session_budget_mib: 0,
    });
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));
    // Clear `session.cached_prim` to explicitly exercise `tx.rs:452` (`with_query_checker` fallback).
    session.cached_prim = None;

    {
        let mut tx = session.try_begin_tx(&mut arena).expect("try_begin_tx");
        let inferred = tx
            .infer_expr(&LocalCtx::new(), e_base, &[])
            .expect("query succeeds");
        assert_eq!(inferred, prop);
        assert_eq!(
            tx.query_cache
                .prim
                .as_ref()
                .expect("query populated prim")
                .2
                .verify_cache_rate,
            1,
            "with_query_checker must preserve verify_cache_rate when session.cached_prim is None"
        );

        // 2. `add_decl` touching a tracked primitive name (`Nat`) refreshes `Primitives` via `tx.rs:776`.
        let n_nat = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Nat");
        tx.add_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        })
        .expect("add_decl Nat succeeds");
        assert_eq!(
            tx.query_cache
                .prim
                .as_ref()
                .expect("add_decl updated prim")
                .2
                .verify_cache_rate,
            1,
            "add_decl primitive refresh must preserve verify_cache_rate == 1"
        );

        // Re-running a non-primitive `add_decl` after a direct `arena_mut()` epoch bump exercises
        // `tx.rs:799` (non-matching cached_epoch fallback) and must ALSO preserve verify_cache_rate
        // without spurious `*old != fresh` mismatch.
        let n_other = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "OtherQ");
        let clears_before = tx.query_cache.heap.as_ref().map_or(0, |h| h.clear_count);
        #[cfg(feature = "accel-vm")]
        let prefix_gen_before = tx
            .query_cache
            .heap
            .as_mut()
            .map(|h| {
                h.accel_l1
                    .proj_step_cache
                    .get_or_insert_with(crate::accel_vm::WorkerAccelCache::alloc_proj_step_cache);
                h.accel_l1.prefix_gen
            })
            .unwrap_or(0);
        tx.add_decl(Decl::Axiom {
            name: n_other,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        })
        .expect("add_decl OtherQ succeeds");
        assert_eq!(
            tx.query_cache
                .prim
                .as_ref()
                .expect("add_decl OtherQ prim")
                .2
                .verify_cache_rate,
            1
        );
        let clears_after = tx.query_cache.heap.as_ref().map_or(0, |h| h.clear_count);
        assert_eq!(
            clears_before, clears_after,
            "non-primitive add_decl must not spuriously wipe warm heap"
        );
        #[cfg(feature = "accel-vm")]
        {
            let prefix_gen_after = tx
                .query_cache
                .heap
                .as_ref()
                .map_or(0, |h| h.accel_l1.prefix_gen);
            assert_ne!(
                prefix_gen_before, prefix_gen_after,
                "add_decl reusing warm heap must bump prefix_gen to invalidate v9 prefix/proj caches"
            );
        }

        // 3. Prove verification is genuinely active on subsequent queries after primitive refresh:
        // warm `e_base` in `tx.query_cache.heap`, poison its `memo[v].ty`, and confirm fail-closed.
        let _ = tx
            .infer_expr(&LocalCtx::new(), e_base, &[])
            .expect("warm query");
        let heap = tx.query_cache.heap.as_mut().expect("warm heap present");
        let v_base = (1..heap.slots.len())
            .find(|&idx| matches!(heap.slots[idx].val, Val::Const(n, 0) if n == n_base.0))
            .expect("BaseP value in warm heap");
        let v_bad_ty = (1..heap.slots.len())
            .find(|&idx| {
                idx != v_base && matches!(heap.slots[idx].val, Val::Sort(1) | Val::Const(..))
            })
            .unwrap_or(v_base);
        heap.slots[v_base].memo.ty = v_bad_ty as V;
        let err = tx
            .infer_expr(&LocalCtx::new(), e_base, &[])
            .expect_err("poisoned warm heap memo must still be caught after primitive refresh");
        assert_eq!(err.code, "CACHE_VERIFY_MISMATCH");
    }
}

#[test]
fn issue447_lazy_ctor_proj_chain_transparency_and_v320_projection_guards() {
    use crate::arena::intern::ExprInput;
    use crate::source::NAME_FLAG_CTOR_DEF;
    use crate::types::{
        ind_flags, BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId,
        LevelNode, RecursorInfo, ReducibilityHints,
    };

    let mut a = GlobalArena::new();
    a.format_version = Some(Box::from("3.2.0"));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let b0 = a.intern_expr(ExprInput::BVar(0));
    let b1 = a.intern_expr(ExprInput::BVar(1));

    let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
    let n_a = a.intern_name_str(NameId::ANONYMOUS, "a0");
    let n_b = a.intern_name_str(NameId::ANONYMOUS, "b0");
    let n_c = a.intern_name_str(NameId::ANONYMOUS, "c0");
    let n_in = a.intern_name_str(NameId::ANONYMOUS, "Inner");
    let n_in_mk = a.intern_name_str(n_in, "mk");
    let n_in_rec = a.intern_name_str(n_in, "rec");
    let n_out = a.intern_name_str(NameId::ANONYMOUS, "Outer");
    let n_out_mk = a.intern_name_str(n_out, "mk");
    let n_out_rec = a.intern_name_str(n_out, "rec");
    let n_noproj = a.intern_name_str(NameId::ANONYMOUS, "NoProj");
    let n_noproj_mk = a.intern_name_str(n_noproj, "mk");
    let n_noproj_rec = a.intern_name_str(n_noproj, "rec");
    let n_build = a.intern_name_str(NameId::ANONYMOUS, "buildOuter");
    let n_build_np = a.intern_name_str(NameId::ANONYMOUS, "buildNoProj");
    let n_get_in = a.intern_name_str(NameId::ANONYMOUS, "getIn");

    let e_t = a.intern_const(n_t, &[]);
    let e_c = a.intern_const(n_c, &[]);
    let e_in = a.intern_const(n_in, &[]);
    let e_in_mk = a.intern_const(n_in_mk, &[]);
    let e_out = a.intern_const(n_out, &[]);
    let e_out_mk = a.intern_const(n_out_mk, &[]);
    let e_noproj = a.intern_const(n_noproj, &[]);
    let e_noproj_mk = a.intern_const(n_noproj_mk, &[]);

    a.set_ind_v320_flags(
        n_in,
        ind_flags::HAS_EXPLICIT_V320 | ind_flags::HAS_PROJECTIONS,
    );
    a.set_ind_v320_flags(
        n_out,
        ind_flags::HAS_EXPLICIT_V320 | ind_flags::HAS_PROJECTIONS,
    );
    a.set_ind_v320_flags(n_noproj, ind_flags::HAS_EXPLICIT_V320);

    a.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    for nc in [n_a, n_b, n_c] {
        a.push_decl(Decl::Axiom {
            name: nc,
            level_params: Box::default(),
            ty: e_t,
            is_unsafe: false,
        });
    }

    // Inner : Type, Inner.mk : T -> T -> Inner
    let ty_in_mk_1 = a.intern_forall(n_b, e_t, e_in, BinderInfo::Default);
    let ty_in_mk = a.intern_forall(n_a, e_t, ty_in_mk_1, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_in,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![n_in].into_boxed_slice(),
            ctors: vec![n_in_mk].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_in_mk,
            level_params: Box::default(),
            ty: ty_in_mk,
            indep_ind: n_in,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_in_rec,
            level_params: Box::default(),
            ty: type0,
            all: vec![n_in].into_boxed_slice(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    // Outer : Type, Outer.mk : Inner -> T -> Outer
    let ty_out_mk_1 = a.intern_forall(n_b, e_t, e_out, BinderInfo::Default);
    let ty_out_mk = a.intern_forall(n_a, e_in, ty_out_mk_1, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_out,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![n_out].into_boxed_slice(),
            ctors: vec![n_out_mk].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_out_mk,
            level_params: Box::default(),
            ty: ty_out_mk,
            indep_ind: n_out,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_out_rec,
            level_params: Box::default(),
            ty: type0,
            all: vec![n_out].into_boxed_slice(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    // NoProj : Type (recursive single-ctor inductive -> projections forbidden under v320)
    let ty_np_mk = a.intern_forall(n_a, e_t, e_noproj, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_noproj,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![n_noproj].into_boxed_slice(),
            ctors: vec![n_noproj_mk].into_boxed_slice(),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_noproj_mk,
            level_params: Box::default(),
            ty: ty_np_mk,
            indep_ind: n_noproj,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_noproj_rec,
            level_params: Box::default(),
            ty: type0,
            all: vec![n_noproj].into_boxed_slice(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    // def buildOuter (x y : T) : Outer := Outer.mk (Inner.mk x y) c0   (Regular height=1)
    let inner_1 = a.intern_app(e_in_mk, b1);
    let inner_app = a.intern_app(inner_1, b0);
    let outer_1 = a.intern_app(e_out_mk, inner_app);
    let outer_app = a.intern_app(outer_1, e_c);
    let ty_build_1 = a.intern_forall(n_b, e_t, e_out, BinderInfo::Default);
    let ty_build = a.intern_forall(n_a, e_t, ty_build_1, BinderInfo::Default);
    let val_build_1 = a.intern_lam(n_b, e_t, outer_app, BinderInfo::Default);
    let val_build = a.intern_lam(n_a, e_t, val_build_1, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_build,
        level_params: Box::default(),
        ty: ty_build,
        val: val_build,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_build].into_boxed_slice(),
    });

    // def buildNoProj (x : T) : NoProj := NoProj.mk x  (Abbrev)
    let np_body = a.intern_app(e_noproj_mk, b0);
    let ty_build_np = a.intern_forall(n_a, e_t, e_noproj, BinderInfo::Default);
    let val_build_np = a.intern_lam(n_a, e_t, np_body, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_build_np,
        level_params: Box::default(),
        ty: ty_build_np,
        val: val_build_np,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_build_np].into_boxed_slice(),
    });

    // def getIn (o : Outer) : Inner := Outer.0 o  (KIND_PROJ1)
    let ty_get_in = a.intern_forall(n_a, e_out, e_in, BinderInfo::Default);
    let proj_out_0 = a.intern_expr(ExprInput::Proj {
        struct_name: n_out,
        field_idx: 0,
        struct_expr: b0,
    });
    let val_get_in = a.intern_lam(n_a, e_out, proj_out_0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_get_in,
        level_params: Box::default(),
        ty: ty_get_in,
        val: val_get_in,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_get_in].into_boxed_slice(),
    });

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    assert_ne!(
        view.name_flag(n_build.0) & NAME_FLAG_CTOR_DEF,
        0,
        "buildOuter returning Outer.mk must carry NAME_FLAG_CTOR_DEF"
    );

    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    for force_iter in [false, true] {
        // 1. Nested projection chain `Inner.1 (getIn (buildOuter a0 b0))` reduces to `b0`
        //    under TransparencyMode::All in both recursive and iterative paths.
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let va = c.v(Val::Const(n_a.0, 0));
        let vb = c.v(Val::Const(n_b.0, 0));
        let v_build = c.v(Val::Const(n_build.0, 0));
        let v_get_in = c.v(Val::Const(n_get_in.0, 0));
        let call = c.app2(v_build, va, vb);
        let p_mid = c.app(v_get_in, call);
        let p_leaf = c.v(Val::Proj(n_in.0, 1, p_mid));
        assert_eq!(
            c.whnf(p_leaf).unwrap(),
            vb,
            "nested lazy ctor + KIND_PROJ1 chain must resolve to b0 (force_iter={force_iter})"
        );
        #[cfg(feature = "accel-vm")]
        if !force_iter && NATIVE_DEPTH_LIMIT > 0 {
            assert_eq!(
                c.h.slots[call as usize].memo.wh_raw(),
                0,
                "lazy ctor chain must bypass full whnf materialization of buildOuter"
            );
            assert!(
                c.h.accel_l1.proj_def_cache.is_some(),
                "multi-hop lazy ctor chain must populate proj_def_cache"
            );
            // Second nested projection hits multi-hop `proj_def_cache` and resolves `Inner.0 -> a0`.
            let p_leaf0 = c.v(Val::Proj(n_in.0, 0, p_mid));
            assert_eq!(c.whnf(p_leaf0).unwrap(), va);
            // Single-hop projection `Outer.1 (buildOuter a0 b0)` populates `proj_step_cache`,
            // while switching to `TransparencyMode::Reducible` must ignore `proj_step_cache`.
            let vc = c.v(Val::Const(n_c.0, 0));
            let p_out1 = c.v(Val::Proj(n_out.0, 1, call));
            assert_eq!(c.whnf(p_out1).unwrap(), vc);
            assert!(c.h.accel_l1.proj_step_cache.is_some());
            let call2 = c.app2(v_build, vb, va);
            let p_out1_all = c.v(Val::Proj(n_out.0, 1, call2));
            assert_eq!(c.whnf(p_out1_all).unwrap(), vc);
            c.transparency = TransparencyMode::Reducible;
            let p_mid2 = c.app(v_get_in, call2);
            let p_out1_all_wrap = c.v(Val::Proj(n_in.0, 0, p_mid2));
            assert_eq!(
                c.whnf(p_out1_all_wrap).unwrap(),
                p_out1_all_wrap,
                "Reducible transparency must bypass warm proj_step_cache / proj_def_cache"
            );
            c.transparency = TransparencyMode::All;
            let prev_gen = c.h.accel_l1.prefix_gen;
            c.h.clear();
            assert_ne!(
                c.h.accel_l1.prefix_gen, prev_gen,
                "Heap::clear must bump prefix_gen to invalidate proj_step_cache in O(1)"
            );
        }

        // 2. TransparencyMode::Reducible must NOT lazily unfold Regular(1) `buildOuter`.
        let mut c_red = Check::new(&view, prim.clone(), &nats);
        c_red.limit = view.decls.len() as u32;
        c_red.transparency = TransparencyMode::Reducible;
        c_red.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let va = c_red.v(Val::Const(n_a.0, 0));
        let vb = c_red.v(Val::Const(n_b.0, 0));
        let v_build = c_red.v(Val::Const(n_build.0, 0));
        let call = c_red.app2(v_build, va, vb);
        let p_out = c_red.v(Val::Proj(n_out.0, 1, call));
        let res = c_red.whnf(p_out).unwrap();
        assert_eq!(
            res, p_out,
            "Reducible transparency must not unfold Regular(1) ctor def (force_iter={force_iter})"
        );

        // 3. v320 `has_projections == false` refuses lazy ctor shortcut AND rejects `infer`
        //    with `PROJ_NOT_ALLOWED` on `NoProj`.
        let mut c_np = Check::new(&view, prim.clone(), &nats);
        c_np.limit = view.decls.len() as u32;
        c_np.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let va = c_np.v(Val::Const(n_a.0, 0));
        let v_build_np = c_np.v(Val::Const(n_build_np.0, 0));
        let np_call = c_np.app(v_build_np, va);
        let p_np = c_np.v(Val::Proj(n_noproj.0, 0, np_call));
        let err = c_np
            .infer(p_np)
            .expect_err("NoProj must fail PROJ_NOT_ALLOWED under v320");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "PROJ_NOT_ALLOWED"),
            "force_iter={force_iter}"
        );
        let _ = c_np.whnf(p_np).unwrap();
        assert_ne!(
            c_np.h.slots[np_call as usize].memo.wh_raw(),
            0,
            "v320 !has_projections must bypass lazy ctor shortcut and fall back to normal whnf (force_iter={force_iter})"
        );
    }
}

#[test]
fn issue447_prop_dom_certified_identity_wrapper_and_impurity_guard() {
    use crate::arena::intern::ExprInput;
    use crate::source::NAME_FLAG_HAS_PROP_DOM;
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    let mut a = GlobalArena::new();
    let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(u_name));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let type0 = a.intern_sort(l1);
    let sort_u = a.intern_sort(lu);
    let b0 = a.intern_expr(ExprInput::BVar(0));
    let b1 = a.intern_expr(ExprInput::BVar(1));

    let n_p = a.intern_name_str(NameId::ANONYMOUS, "MyP");
    let n_t = a.intern_name_str(NameId::ANONYMOUS, "MyT");
    let n_p1 = a.intern_name_str(NameId::ANONYMOUS, "p1");
    let n_p2 = a.intern_name_str(NameId::ANONYMOUS, "p2");
    let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "t1");
    let n_t2 = a.intern_name_str(NameId::ANONYMOUS, "t2");
    let n_idwrap = a.intern_name_str(NameId::ANONYMOUS, "MyIdWrap");
    let n_badwrap = a.intern_name_str(NameId::ANONYMOUS, "MyBadWrap");
    let n_f = a.intern_name_str(NameId::ANONYMOUS, "useAll");

    let e_p = a.intern_const(n_p, &[]);
    let e_t = a.intern_const(n_t, &[]);
    let e_t1 = a.intern_const(n_t1, &[]);

    a.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    for np in [n_p1, n_p2] {
        a.push_decl(Decl::Axiom {
            name: np,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
    }
    for nt in [n_t1, n_t2] {
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::default(),
            ty: e_t,
            is_unsafe: false,
        });
    }

    // Certified reducible identity wrapper `MyIdWrap.{u} (α : Sort u) (_ : MyT) : Sort u := α`
    let ty_wrap_1 = a.intern_forall(n_t, e_t, sort_u, BinderInfo::Default);
    let ty_wrap = a.intern_forall(u_name, sort_u, ty_wrap_1, BinderInfo::Default);
    let val_idwrap_1 = a.intern_lam(n_t, e_t, b1, BinderInfo::Default);
    let val_idwrap = a.intern_lam(u_name, sort_u, val_idwrap_1, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_idwrap,
        level_params: vec![u_name].into_boxed_slice(),
        ty: ty_wrap,
        val: val_idwrap,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_idwrap].into_boxed_slice(),
    });

    // Forged non-identity wrapper `MyBadWrap (_ : Type) (_ : MyT) : Type := MyT`
    let val_badwrap_1 = a.intern_lam(n_t, e_t, e_t, BinderInfo::Default);
    let val_badwrap = a.intern_lam(u_name, type0, val_badwrap_1, BinderInfo::Default);
    let ty_badwrap_1 = a.intern_forall(n_t, e_t, type0, BinderInfo::Default);
    let ty_badwrap = a.intern_forall(u_name, type0, ty_badwrap_1, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_badwrap,
        level_params: Box::default(),
        ty: ty_badwrap,
        val: val_badwrap,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_badwrap].into_boxed_slice(),
    });

    // axiom useAll (Q : Prop) (hq : Q) (hp_wrap : MyIdWrap.{0} MyP t1) (x : MyT) (bad : MyBadWrap MyP t1) (poly : Sort u) (pv : poly) : MyT
    let c_idwrap = a.intern_const(n_idwrap, &[LevelId::ZERO]);
    let e_idwrap_1 = a.intern_app(c_idwrap, e_p);
    let e_idwrap_p = a.intern_app(e_idwrap_1, e_t1);
    let c_badwrap = a.intern_const(n_badwrap, &[]);
    let e_badwrap_1 = a.intern_app(c_badwrap, e_p);
    let e_badwrap_p = a.intern_app(e_badwrap_1, e_t1);
    let mut ty_f = e_t;
    let n_pv = n_a_dummy(&mut a, "pv");
    ty_f = a.intern_forall(n_pv, b0, ty_f, BinderInfo::Default);
    let n_poly = n_a_dummy(&mut a, "poly");
    ty_f = a.intern_forall(n_poly, sort_u, ty_f, BinderInfo::Default);
    let n_bad = n_a_dummy(&mut a, "bad");
    ty_f = a.intern_forall(n_bad, e_badwrap_p, ty_f, BinderInfo::Default);
    let n_x = n_a_dummy(&mut a, "x");
    ty_f = a.intern_forall(n_x, e_t, ty_f, BinderInfo::Default);
    let n_hpw = n_a_dummy(&mut a, "hpw");
    ty_f = a.intern_forall(n_hpw, e_idwrap_p, ty_f, BinderInfo::Default);
    let n_hq = n_a_dummy(&mut a, "hq");
    ty_f = a.intern_forall(n_hq, b0, ty_f, BinderInfo::Default);
    let n_q = n_a_dummy(&mut a, "Q");
    ty_f = a.intern_forall(n_q, prop, ty_f, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_f,
        level_params: vec![u_name].into_boxed_slice(),
        ty: ty_f,
        is_unsafe: false,
    });

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    assert_ne!(view.name_flag(n_f.0) & NAME_FLAG_HAS_PROP_DOM, 0);
    let mask = view.prop_dom(n_f.0);
    assert_eq!(
        mask & (1 << 0),
        0,
        "arg 0 (Q : Prop) inhabits Type 0, not Prop"
    );
    assert_ne!(
        mask & (1 << 1),
        0,
        "arg 1 (hq : Q) is universe-invariant Prop via bvar_prop_arity"
    );
    assert_ne!(
        mask & (1 << 2),
        0,
        "arg 2 (MyIdWrap MyP) is universe-invariant Prop via certified identity wrapper"
    );
    assert_eq!(mask & (1 << 3), 0, "arg 3 (MyT) is Type 0");
    assert_eq!(
        mask & (1 << 4),
        0,
        "arg 4 (forged MyBadWrap) must NOT be trusted"
    );
    assert_eq!(mask & (1 << 5), 0, "arg 5 (Sort u) is universe-polymorphic");
    assert_eq!(
        mask & (1 << 6),
        0,
        "arg 6 (pv : poly) is universe-polymorphic"
    );

    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    for force_iter in [false, true] {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let l_zero = c.h.levels.lists.intern(&[0]);
        let vf = c.v(Val::Const(n_f.0, l_zero));
        let vp = c.v(Val::Const(n_p.0, 0));
        let vp1 = c.v(Val::Const(n_p1.0, 0));
        let vp2 = c.v(Val::Const(n_p2.0, 0));
        let vt = c.v(Val::Const(n_t.0, 0));
        let vt1 = c.v(Val::Const(n_t1.0, 0));
        let vt2 = c.v(Val::Const(n_t2.0, 0));
        let a1 = c.apps(vf, &[vp, vp1, vp1, vt1, vt1, vt, vt1]);
        let a2 = c.apps(vf, &[vp, vp2, vp2, vt1, vt1, vt, vt1]);
        let a_bad = c.apps(vf, &[vp, vp1, vp1, vt2, vt1, vt, vt1]);
        assert!(
            c.eq(a1, a2).unwrap(),
            "prop_dom differing proofs must compare equal (force_iter={force_iter})"
        );
        assert_ne!(
            c.h.uf_find(a1),
            c.h.uf_find(a2),
            "prop_dom skip MUST set eq_impure=true and NEVER union into uf_parent (force_iter={force_iter})"
        );
        assert!(
            !c.eq(a1, a_bad).unwrap(),
            "non-prop arg 3 difference must remain unequal (force_iter={force_iter})"
        );
    }
}

fn n_a_dummy(a: &mut GlobalArena, s: &str) -> NameId {
    a.intern_name_str(NameId::ANONYMOUS, s)
}

#[test]
fn issue447_inert_whnf_fast_forward_and_k_impurity_propagation() {
    use crate::arena::intern::ExprInput;
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut a = GlobalArena::new();
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(u));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let type0 = a.intern_sort(l1);
    let sort_u = a.intern_sort(lu);
    let b0 = a.intern_expr(ExprInput::BVar(0));

    let n_eq = a.intern_name_str(NameId::ANONYMOUS, "KEq");
    let n_eq_refl = a.intern_name_str(n_eq, "refl");
    let n_eq_rec = a.intern_name_str(n_eq, "rec");
    let n_t = a.intern_name_str(NameId::ANONYMOUS, "KT");
    let n_x = a.intern_name_str(NameId::ANONYMOUS, "kx");
    let n_h = a.intern_name_str(NameId::ANONYMOUS, "kh");
    let n_d1 = a.intern_name_str(NameId::ANONYMOUS, "d1");
    let n_d2 = a.intern_name_str(NameId::ANONYMOUS, "d2");
    let n_kdef = a.intern_name_str(NameId::ANONYMOUS, "kdef");

    let e_t = a.intern_const(n_t, &[]);
    let e_x = a.intern_const(n_x, &[]);
    let e_eq = a.intern_const(n_eq, &[]);
    let e_eq_rec = a.intern_const(n_eq_rec, &[l1]);

    // KEq : KT -> KT -> Prop (with k = true!)
    let ty_eq_1 = a.intern_forall(n_x, e_t, prop, BinderInfo::Default);
    let ty_eq = a.intern_forall(n_x, e_t, ty_eq_1, BinderInfo::Default);
    let eq_b0 = a.intern_app(e_eq, b0);
    let eq_b0_b0 = a.intern_app(eq_b0, b0);
    let ty_refl = a.intern_forall(n_x, e_t, eq_b0_b0, BinderInfo::Default);
    let eq_x = a.intern_app(e_eq, e_x);
    let e_h_ty = a.intern_app(eq_x, e_x);
    a.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_x,
        level_params: Box::default(),
        ty: e_t,
        is_unsafe: false,
    });
    // KEq.rec.{u} (a : KT) (motive : KT -> KEq a b -> Sort u) (minor : motive a (refl a)) (b : KT) (h : KEq a b) : motive b h
    let rhs_2 = a.intern_lam(n_x, sort_u, b0, BinderInfo::Default);
    let rhs_1 = a.intern_lam(n_x, sort_u, rhs_2, BinderInfo::Default);
    let rhs_rule = a.intern_lam(n_x, e_t, rhs_1, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_eq,
            level_params: Box::default(),
            ty: ty_eq,
            num_params: 1,
            num_indices: 1,
            all: vec![n_eq].into_boxed_slice(),
            ctors: vec![n_eq_refl].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_eq_refl,
            level_params: Box::default(),
            ty: ty_refl,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_eq_rec,
            level_params: vec![u].into_boxed_slice(),
            ty: type0,
            all: vec![n_eq].into_boxed_slice(),
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_eq_refl,
                nfields: 0,
                rhs: rhs_rule,
            }]
            .into_boxed_slice(),
            k: true,
            is_unsafe: false,
        }],
    );
    a.push_decl(Decl::Axiom {
        name: n_h,
        level_params: Box::default(),
        ty: e_h_ty,
        is_unsafe: false,
    });
    // d1 := kx, d2 := d1 (pure delta chain fast-forwarded against inert RHS `kx`)
    a.push_decl(Decl::Definition {
        name: n_d1,
        level_params: Box::default(),
        ty: e_t,
        val: e_x,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_d1].into_boxed_slice(),
    });
    let e_d1 = a.intern_const(n_d1, &[]);
    a.push_decl(Decl::Definition {
        name: n_d2,
        level_params: Box::default(),
        ty: e_t,
        val: e_d1,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: vec![n_d2].into_boxed_slice(),
    });
    // kdef := KEq.rec.{1} kx (fun _ _ => KT) kx kx kh  (reduces to kx ONLY via K-reduction!)
    let motive_1 = a.intern_lam(n_h, e_h_ty, e_t, BinderInfo::Default);
    let motive = a.intern_lam(n_x, e_t, motive_1, BinderInfo::Default);
    let e_h = a.intern_const(n_h, &[]);
    let mut kapp = a.intern_app(e_eq_rec, e_x);
    kapp = a.intern_app(kapp, motive);
    kapp = a.intern_app(kapp, e_x);
    kapp = a.intern_app(kapp, e_x);
    kapp = a.intern_app(kapp, e_h);
    a.push_decl(Decl::Definition {
        name: n_kdef,
        level_params: Box::default(),
        ty: e_t,
        val: kapp,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_kdef].into_boxed_slice(),
    });

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    for force_iter in [false, true] {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let vx = c.v(Val::Const(n_x.0, 0));
        let vd2 = c.v(Val::Const(n_d2.0, 0));
        let vkdef = c.v(Val::Const(n_kdef.0, 0));

        // 1. Pure inert WHNF fast-forward: `d2 ≡ kx` succeeds.
        assert!(
            c.eq(vd2, vx).unwrap(),
            "inert RHS kx must fast-forward d2 (force_iter={force_iter})"
        );
        if !force_iter && NATIVE_DEPTH_LIMIT > 0 {
            assert_eq!(
                c.h.uf_find(vd2),
                c.h.uf_find(vx),
                "pure fast-forward merges UF"
            );
        }

        // 2. K-reduced inert WHNF fast-forward: `kdef ≡ kx` succeeds AND MUST NOT merge UF!
        assert!(
            c.eq(vkdef, vx).unwrap(),
            "K-reduced kdef must equal inert kx (force_iter={force_iter})"
        );
        assert_ne!(
            c.h.uf_find(vkdef),
            c.h.uf_find(vx),
            "K-reduction via inert WHNF fast-forward MUST propagate eq_impure and never union UF (force_iter={force_iter})"
        );
    }
}

#[test]
fn issue447_raw_binder_peeling_shadowing_and_copy_v2error() {
    use crate::arena::intern::ExprInput;
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    // 1. 4-byte Copy V2Error: non-aliasing `at()` and `is_declined()`.
    assert_eq!(std::mem::size_of::<V2Error>(), 4);
    assert_eq!(std::mem::size_of::<R<V>>(), 8);
    let e1 = V2Error::invalid("TEST_ERR", "base detail");
    let e2 = e1; // Copy
    let e1_at = e1.at("DeclA");
    let e2_at = e2.at("DeclB");
    assert!(!e1.is_declined());
    assert!(V2Error::declined("limit").is_declined());
    assert!(!V2Error::BudgetExhausted.is_declined());
    assert_ne!(e1_at, e2_at);
    let k1 = e1_at.into_kernel_error();
    let k2 = e2_at.into_kernel_error();
    assert!(
        k1.detail.contains("DeclA") && !k1.detail.contains("DeclB"),
        "{k1:?}"
    );
    assert!(
        k2.detail.contains("DeclB") && !k2.detail.contains("DeclA"),
        "{k2:?}"
    );

    // 2. Unused outer binder shadowing in raw `Val::Lam` peeling (`infer` & `known_type`)
    //    and `eq_binders` raw `TAG_PI`/`TAG_LAM` telescope peeling:
    //    `fun (x0 : Type) (x1 : Type) (y : x1) => y` must have type `∀ (_ : Type) (x1 : Type), x1 → x1`
    //    and MUST NOT capture `x1` under `x0`.
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let b0 = a.intern_expr(ExprInput::BVar(0));
    let b1 = a.intern_expr(ExprInput::BVar(1));
    let b2 = a.intern_expr(ExprInput::BVar(2));
    let nx0 = a.intern_name_str(NameId::ANONYMOUS, "x0");
    let nx1 = a.intern_name_str(NameId::ANONYMOUS, "x1");
    let ny = a.intern_name_str(NameId::ANONYMOUS, "y");
    let n_thm = a.intern_name_str(NameId::ANONYMOUS, "shadowLam");

    let lam_2 = a.intern_lam(ny, b0, b0, BinderInfo::Default);
    let lam_1 = a.intern_lam(nx1, type0, lam_2, BinderInfo::Default);
    let lam_rhs = a.intern_lam(nx0, type0, lam_1, BinderInfo::Default);

    let pi_good_2 = a.intern_forall(ny, b0, b1, BinderInfo::Default);
    let pi_good_1 = a.intern_forall(nx1, type0, pi_good_2, BinderInfo::Default);
    let pi_good = a.intern_forall(nx0, type0, pi_good_1, BinderInfo::Default);

    let pi_bad_2 = a.intern_forall(ny, b1, b2, BinderInfo::Default);
    let pi_bad_1 = a.intern_forall(nx1, type0, pi_bad_2, BinderInfo::Default);
    let pi_bad_capture = a.intern_forall(nx0, type0, pi_bad_1, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_thm,
        level_params: Box::default(),
        ty: pi_good,
        val: lam_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_thm].into_boxed_slice(),
    });

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    for force_iter in [false, true] {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let v_lam = c.eval(lam_rhs.0, 0).unwrap();
        let v_good = c.eval(pi_good.0, 0).unwrap();
        let v_bad = c.eval(pi_bad_capture.0, 0).unwrap();

        let inferred = c.infer(v_lam).unwrap();
        assert!(
            c.eq(inferred, v_good).unwrap(),
            "raw Lam peel must infer `∀ (_ : Type) (x1 : Type), x1 → x1` (force_iter={force_iter})"
        );
        assert!(
            !c.eq(inferred, v_bad).unwrap(),
            "raw Lam peel must NOT capture x1 under unused outer x0 (force_iter={force_iter})"
        );

        let mut c2 = Check::new(&view, prim.clone(), &nats);
        c2.limit = view.decls.len() as u32;
        c2.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let v_lam2 = c2.eval(lam_rhs.0, 0).unwrap();
        let v_good2 = c2.eval(pi_good.0, 0).unwrap();
        let v_bad2 = c2.eval(pi_bad_capture.0, 0).unwrap();
        let kt = c2.known_type(v_lam2).unwrap();
        assert!(c2.eq(kt, v_good2).unwrap());
        assert!(!c2.eq(kt, v_bad2).unwrap());
    }
}

#[test]
fn issue465_cold_error_sentinels_root_cache_apps_from_span_and_lazy_compare_path() {
    use crate::arena::intern::ExprInput;
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    // Build a small arena with:
    // - universe-polymorphic `id.{u} : Sort u -> Sort u` (for `root_cache` across `Heap::clear`)
    // - `T : Type`, `a : T`, `b : T`, `f5 : T -> T -> T -> T -> T -> T` (for `apps_from_span 0..=5`)
    // - 4-hop delta chain `d0 := a`, `d1 := d0`, `d2 := d1`, `d3 := d2` (for `compare_opt` lazy `path0`/`path_rest`)
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let l2 = a.intern_level(LevelNode::Succ(l1));
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let type0 = a.intern_sort(l1);
    let type1 = a.intern_sort(l2);
    let b0 = a.intern_expr(ExprInput::BVar(0));

    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let nt = a.intern_name_str(NameId::ANONYMOUS, "T");
    let na = a.intern_name_str(NameId::ANONYMOUS, "a");
    let nb = a.intern_name_str(NameId::ANONYMOUS, "b");
    let nf = a.intern_name_str(NameId::ANONYMOUS, "f5");
    let npoly = a.intern_name_str(NameId::ANONYMOUS, "Poly");
    let nd0 = a.intern_name_str(NameId::ANONYMOUS, "d0");
    let nd1 = a.intern_name_str(NameId::ANONYMOUS, "d1");
    let nd2 = a.intern_name_str(NameId::ANONYMOUS, "d2");
    let nd3 = a.intern_name_str(NameId::ANONYMOUS, "d3");

    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let poly_ty = a.intern_forall(nx, sort_u, sort_u, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: npoly,
        level_params: vec![nu].into_boxed_slice(),
        ty: poly_ty,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: nt,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    let et = a.intern_const(nt, &[]);
    a.push_decl(Decl::Axiom {
        name: na,
        level_params: Box::default(),
        ty: et,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: nb,
        level_params: Box::default(),
        ty: et,
        is_unsafe: false,
    });
    let mut f5_ty = et;
    for _ in 0..5 {
        f5_ty = a.intern_forall(nx, et, f5_ty, BinderInfo::Default);
    }
    a.push_decl(Decl::Axiom {
        name: nf,
        level_params: Box::default(),
        ty: f5_ty,
        is_unsafe: false,
    });
    let ea = a.intern_const(na, &[]);
    let mut prev = ea;
    for (idx, dn) in [nd0, nd1, nd2, nd3].into_iter().enumerate() {
        a.push_decl(Decl::Definition {
            name: dn,
            level_params: Box::default(),
            ty: et,
            val: prev,
            hints: ReducibilityHints::Regular((idx + 1) as u32),
            safety: DefinitionSafety::Safe,
            all: vec![dn].into_boxed_slice(),
        });
        prev = a.intern_const(dn, &[]);
    }
    let ed3 = prev;
    let eb = a.intern_const(nb, &[]);
    let ef = a.intern_const(nf, &[]);

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();

    let mut c = Check::new(&view, prim.clone(), &nats);
    c.limit = view.decls.len() as u32;

    // 1. Cold-error sentinel parity + zero stale-error leakage on `Check::last_err`.
    let err_bvar = c.eval(b0.0, 0).expect_err("loose bvar must fail");
    assert_eq!(err_bvar.into_kernel_error().code, "LOOSE_BVAR");
    assert!(c.last_err.is_none());

    let va = c.eval(ea.0, 0).unwrap();
    let vb = c.eval(eb.0, 0).unwrap();
    let vt = c.eval(et.0, 0).unwrap();
    let vprop = c.eval(prop.0, 0).unwrap();
    let vtype1 = c.eval(type1.0, 0).unwrap();

    let err_sort = c.sort(va).expect_err("non-sort value must fail NOT_A_SORT");
    assert_eq!(err_sort.into_kernel_error().code, "NOT_A_SORT");
    assert!(c.last_err.is_none());

    let err_pi = c
        .pi(vt)
        .expect_err("non-pi type must fail FUNCTION_EXPECTED");
    assert_eq!(err_pi.into_kernel_error().code, "FUNCTION_EXPECTED");
    assert!(c.last_err.is_none());

    let err_tm = c
        .check(va, vprop)
        .expect_err("a : Prop must fail TYPE_MISMATCH");
    assert_eq!(err_tm.into_kernel_error().code, "TYPE_MISMATCH");
    assert!(c.last_err.is_none());

    // Speculative outer budget exhaustion must propagate `BudgetExhausted` without leaking `last_err`.
    let vd3 = c.eval(ed3.0, 0).unwrap();
    let vf = c.eval(ef.0, 0).unwrap();
    let fd3 = c.app(vf, vd3);
    let fb = c.app(vf, vb);
    let saved_budget = c.budget;
    c.budget = c.steps.saturating_add(1);
    let spec_res = c.speculate(fd3, fb, true);
    c.budget = saved_budget;
    assert_eq!(
        spec_res,
        if cfg!(feature = "accel-vm") && NATIVE_DEPTH_LIMIT > 0 {
            Err(V2Error::BudgetExhausted)
        } else {
            Ok(None)
        }
    );
    assert!(
        c.last_err.is_none(),
        "speculate BudgetExhausted propagation must never leave stale last_err"
    );
    // Subsequent speculative and normal checks must succeed cleanly with zero stale error state.
    assert_eq!(
        c.speculate(fd3, fb, true).unwrap(),
        if cfg!(feature = "accel-vm") && NATIVE_DEPTH_LIMIT > 0 {
            Some(false)
        } else {
            None
        }
    );
    assert!(c.last_err.is_none());
    c.check(va, vt).unwrap();
    assert!(c.check(vprop, vtype1).is_err());
    assert!(c.last_err.is_none());

    // 2. `Heap::root_cache` hit parity and clean invalidation across `Heap::clear()`.
    let poly_decl = c.decl(npoly.0).unwrap();
    let u_zero = c.h.levels.lists.intern(&[0]);
    let u_one = c.h.levels.lists.intern(&[1]);
    let r0_first = c.root(poly_decl.params, u_zero);
    let r0_hit = c.root(poly_decl.params, u_zero);
    let r1_first = c.root(poly_decl.params, u_one);
    assert_eq!(r0_first, r0_hit);
    assert_ne!(r0_first, r1_first);
    assert!(c.h.root_cache.is_some());
    c.h.clear();
    let u_zero_after = c.h.levels.lists.intern(&[0]);
    let r0_after = c.root(poly_decl.params, u_zero_after);
    assert!(
        (r0_after as usize) < c.h.env.len(),
        "root_cache must be cleared by Heap::clear() so post-clear root() returns a valid Env"
    );

    // 3. `apps_from_span` fast dispatch for arities 0..=5 matches `apps()`.
    let va2 = c.eval(ea.0, 0).unwrap();
    let vb2 = c.eval(eb.0, 0).unwrap();
    let vf2 = c.eval(ef.0, 0).unwrap();
    let all_args = [va2, vb2, va2, vb2, va2];
    let app5 = c.apps(vf2, &all_args);
    let (span_start, span_len) = c.arg_span(app5);
    assert_eq!(span_len, 5);
    for arity in 0..=5 {
        let via_slice = c.apps(vf2, &all_args[..arity]);
        let via_span = c.apps_from_span(vf2, span_start, arity);
        assert_eq!(
            via_slice, via_span,
            "apps_from_span arity {arity} must match apps()"
        );
    }

    // 4. `compare_opt` lazy `path0 + path_rest` across >2 reduction hops (`d3 -> d2 -> d1 -> d0 -> a`).
    for force_iter in [false, true] {
        let mut c2 = Check::new(&view, prim.clone(), &nats);
        c2.limit = view.decls.len() as u32;
        c2.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };
        let lhs = c2.eval(ed3.0, 0).unwrap();
        let rhs = c2.eval(ea.0, 0).unwrap();
        let rhs_b = c2.eval(eb.0, 0).unwrap();
        assert!(c2.eq(lhs, rhs).unwrap());
        assert!(!c2.eq(lhs, rhs_b).unwrap());
        assert!(c2.last_err.is_none());
    }
}

#[test]
fn v6_route_a_app_interning_parity_across_all_arities_and_splits() {
    let mut a = GlobalArena::new();
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
    let na = a.intern_name_str(NameId::ANONYMOUS, "a");
    let nb = a.intern_name_str(NameId::ANONYMOUS, "b");
    let nc = a.intern_name_str(NameId::ANONYMOUS, "c");
    a.push_decl(Decl::Axiom {
        name: nf,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    for n in [na, nb, nc] {
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
    }
    let ef = a.intern_const(nf, &[]);
    let ea = a.intern_const(na, &[]);
    let eb = a.intern_const(nb, &[]);
    let ec = a.intern_const(nc, &[]);

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, prim, &nats);
    c.limit = view.decls.len() as u32;

    let vf = c.eval(ef.0, 0).unwrap();
    let va = c.eval(ea.0, 0).unwrap();
    let vb = c.eval(eb.0, 0).unwrap();
    let vc = c.eval(ec.0, 0).unwrap();
    let pool = [va, vb, vc, va, vc, vb, vb, va, vc, vc, va, vb];

    let full_app = c.apps(vf, &pool);
    let (full_span, full_len) = c.arg_span(full_app);
    assert_eq!(full_len, pool.len());

    for arity in 1..=pool.len() {
        let slice = &pool[..arity];
        let v_apps = c.apps(vf, slice);
        let v_reg = c.reg(vf, slice);
        let v_span = c.apps_from_span(vf, full_span, arity);
        let v_reg_span = c.reg_from_span(vf, full_span, arity);
        let v_plus_one = c.reg_from_span_plus_one(vf, full_span, arity - 1, pool[arity - 1]);
        assert_eq!(v_reg, v_apps, "reg mismatch at arity {arity}");
        assert_eq!(v_span, v_apps, "apps_from_span mismatch at arity {arity}");
        assert_eq!(
            v_reg_span, v_apps,
            "reg_from_span mismatch at arity {arity}"
        );
        assert_eq!(
            v_plus_one, v_apps,
            "reg_from_span_plus_one mismatch at arity {arity}"
        );
        match arity {
            1 => assert_eq!(c.reg1(vf, slice[0]), v_apps),
            2 => assert_eq!(c.reg2(vf, slice[0], slice[1]), v_apps),
            3 => assert_eq!(c.reg_fixed::<3>(vf, slice.try_into().unwrap()), v_apps),
            4 => assert_eq!(c.reg_fixed::<4>(vf, slice.try_into().unwrap()), v_apps),
            5 => assert_eq!(c.reg_fixed::<5>(vf, slice.try_into().unwrap()), v_apps),
            6 => assert_eq!(c.reg_fixed::<6>(vf, slice.try_into().unwrap()), v_apps),
            7 => assert_eq!(c.reg_fixed::<7>(vf, slice.try_into().unwrap()), v_apps),
            8 => assert_eq!(c.reg_fixed::<8>(vf, slice.try_into().unwrap()), v_apps),
            _ => {}
        }
        // Verify `apps_extend` and `apps_from_span_extend` across every split point `1..arity`.
        for split in 1..arity {
            let prefix = c.apps(vf, &slice[..split]);
            let ext_slice = c.apps(prefix, &slice[split..]);
            let ext_span = c.apps_from_span(prefix, full_span + split, arity - split);
            assert_eq!(
                ext_slice, v_apps,
                "apps_extend mismatch at arity={arity}, split={split}"
            );
            assert_eq!(
                ext_span, v_apps,
                "apps_from_span_extend mismatch at arity={arity}, split={split}"
            );
        }
    }
}

#[cfg(feature = "accel-vm")]
#[test]
fn issue509_match_ctor_field_src_saturated_seam_under_over_saturated_and_guards() {
    use crate::types::{
        ind_flags, BinderInfo, ConstructorInfo, ExprId, InductiveInfo, LevelId, LevelNode,
        RecursorInfo,
    };

    let mut a = GlobalArena::new();
    a.format_version = Some(Box::from("3.2.0"));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");

    let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
    let n_f0 = a.intern_name_str(NameId::ANONYMOUS, "f0");
    let n_f1 = a.intern_name_str(NameId::ANONYMOUS, "f1");
    let n_f2 = a.intern_name_str(NameId::ANONYMOUS, "f2");
    let n_f3 = a.intern_name_str(NameId::ANONYMOUS, "f3");
    let n_extra = a.intern_name_str(NameId::ANONYMOUS, "extra");
    let n_quad = a.intern_name_str(NameId::ANONYMOUS, "Quad");
    let n_quad_mk = a.intern_name_str(n_quad, "mk");
    let n_quad_rec = a.intern_name_str(n_quad, "rec");
    let n_np = a.intern_name_str(NameId::ANONYMOUS, "NoProjRec");
    let n_np_mk = a.intern_name_str(n_np, "mk");
    let n_np_rec = a.intern_name_str(n_np, "rec");

    let e_t = a.intern_const(n_t, &[]);
    let e_f0 = a.intern_const(n_f0, &[]);
    let e_f1 = a.intern_const(n_f1, &[]);
    let e_f2 = a.intern_const(n_f2, &[]);
    let e_f3 = a.intern_const(n_f3, &[]);
    let e_extra = a.intern_const(n_extra, &[]);
    let e_quad = a.intern_const(n_quad, &[l1]);
    let e_quad_mk = a.intern_const(n_quad_mk, &[l1]);
    let e_quad_mk_bad_lvl = a.intern_const(n_quad_mk, &[]);
    let e_np = a.intern_const(n_np, &[]);
    let e_np_mk = a.intern_const(n_np_mk, &[]);

    a.set_ind_v320_flags(
        n_quad,
        ind_flags::HAS_EXPLICIT_V320 | ind_flags::HAS_PROJECTIONS,
    );
    a.set_ind_v320_flags(n_np, ind_flags::HAS_EXPLICIT_V320);

    a.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    for nc in [n_f0, n_f1, n_f2, n_f3, n_extra] {
        a.push_decl(Decl::Axiom {
            name: nc,
            level_params: Box::default(),
            ty: e_t,
            is_unsafe: false,
        });
    }

    // `Quad.{u} (α : Type) : Type`, `Quad.mk (α : Type) (x0 x1 x2 x3 : T) : Quad α`
    // (1 param + 4 same-type distinct fields so any off-by-one shift is immediately caught).
    let quad_ty = a.intern_forall(n_t, type0, type0, BinderInfo::Default);
    let mut mk_ty = e_quad;
    for nf in [n_f3, n_f2, n_f1, n_f0] {
        mk_ty = a.intern_forall(nf, e_t, mk_ty, BinderInfo::Default);
    }
    mk_ty = a.intern_forall(n_t, type0, mk_ty, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_quad,
            level_params: Box::new([nu]),
            ty: quad_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_quad]),
            ctors: Box::new([n_quad_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_quad_mk,
            level_params: Box::new([nu]),
            ty: mk_ty,
            indep_ind: n_quad,
            cidx: 0,
            num_params: 1,
            num_fields: 4,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_quad_rec,
            level_params: Box::new([nu]),
            ty: type0,
            all: Box::new([n_quad]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let np_mk_ty = a.intern_forall(n_f0, e_t, e_np, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_np,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_np]),
            ctors: Box::new([n_np_mk]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_np_mk,
            level_params: Box::default(),
            ty: np_mk_ty,
            indep_ind: n_np,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_np_rec,
            level_params: Box::default(),
            ty: type0,
            all: Box::new([n_np]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let app_all = |a: &mut GlobalArena, mut head: ExprId, args: &[ExprId]| {
        for &arg in args {
            head = a.intern_app(head, arg);
        }
        head
    };
    let sat_expr = app_all(&mut a, e_quad_mk, &[e_t, e_f0, e_f1, e_f2, e_f3]);
    let seam_src = app_all(&mut a, e_quad_mk, &[e_t, e_f0, e_f1]); // 3 src args + 2 extra_args
    let under_src = app_all(&mut a, e_quad_mk, &[e_t, e_f0]); // only 2 src args, 0 extra
    let over_src = app_all(&mut a, e_quad_mk, &[e_t, e_f0, e_f1, e_f2, e_f3, e_extra]); // 6 src args
    let bad_lvl_src = app_all(&mut a, e_quad_mk_bad_lvl, &[e_t, e_f0, e_f1, e_f2, e_f3]);
    let noproj_src = a.intern_app(e_np_mk, e_f0);

    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;

    // 1. Saturated constructor: first, middle, and last fields return exact distinct ExprIds.
    let expected = [e_f0.0, e_f1.0, e_f2.0, e_f3.0];
    for (idx, &exp) in expected.iter().enumerate() {
        assert_eq!(
            c.match_ctor_field_src(sat_expr.0, n_quad.0, idx as u32, 0),
            Some(Ok(exp)),
            "saturated field {idx} mismatch"
        );
    }
    assert_eq!(c.match_ctor_field_src(sat_expr.0, n_quad.0, 4, 0), None);

    // 2. Seam between last source arg (field 1 -> `e_f1`) and first extra arg (field 2 -> Err(0),
    //    field 3 -> Err(1)) when `extra_args == 2`.
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 0, 2),
        Some(Ok(e_f0.0))
    );
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 1, 2),
        Some(Ok(e_f1.0))
    );
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 2, 2),
        Some(Err(0))
    );
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 3, 2),
        Some(Err(1))
    );

    // 3. Under-saturated returns `Some(Ok)` only for present fields and `None` beyond `src_argc`.
    assert_eq!(
        c.match_ctor_field_src(under_src.0, n_quad.0, 0, 0),
        Some(Ok(e_f0.0))
    );
    assert_eq!(c.match_ctor_field_src(under_src.0, n_quad.0, 1, 0), None);

    // 4. Over-saturated (`src_argc = 6 != pred_src_argc = 5`) falls back to exact second walk.
    for (idx, &exp) in expected.iter().enumerate() {
        assert_eq!(
            c.match_ctor_field_src(over_src.0, n_quad.0, idx as u32, 0),
            Some(Ok(exp)),
            "over-saturated field {idx} mismatch"
        );
    }

    // 5. `extra_args > sat_total` (`pred_src_argc = None`): both pure-tail (`src_argc = 0`)
    //    and mixed source+tail (`src_argc = 3`) fall back to exact indexing cleanly.
    for idx in 0..4u32 {
        assert_eq!(
            c.match_ctor_field_src(e_quad_mk.0, n_quad.0, idx, 6),
            Some(Err(1 + idx as usize)),
            "extra_args > sat_total pure-tail field {idx} mismatch"
        );
    }
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 0, 6),
        Some(Ok(e_f0.0))
    );
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 1, 6),
        Some(Ok(e_f1.0))
    );
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 2, 6),
        Some(Err(0))
    );
    assert_eq!(
        c.match_ctor_field_src(seam_src.0, n_quad.0, 3, 6),
        Some(Err(1))
    );

    // 6. Level arity mismatch & v320 no-projection struct both decline cleanly (`None`).
    assert_eq!(c.match_ctor_field_src(bad_lvl_src.0, n_quad.0, 0, 0), None);
    assert_eq!(c.match_ctor_field_src(noproj_src.0, n_np.0, 0, 0), None);
}

#[test]
fn issue573_major_first_stuck_recursor_prop_mask_and_eq_impure() {
    use crate::arena::intern::ExprInput;
    use crate::source::NAME_FLAG_HAS_PROP_DOM;
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut a = GlobalArena::new();
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let v = a.intern_name_str(NameId::ANONYMOUS, "v");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let lu = a.intern_level(LevelNode::Param(u));
    let lv = a.intern_level(LevelNode::Param(v));
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let sort_u = a.intern_sort(lu);
    let sort_v = a.intern_sort(lv);
    let b0 = a.intern_expr(ExprInput::BVar(0));
    let b1 = a.intern_expr(ExprInput::BVar(1));
    let b2 = a.intern_expr(ExprInput::BVar(2));
    let b3 = a.intern_expr(ExprInput::BVar(3));

    // Base `Type 0` carrier `KT` with two distinct values `kx != ky` and pure alias `dx := kx`.
    let n_t = a.intern_name_str(NameId::ANONYMOUS, "KT");
    let n_x = a.intern_name_str(NameId::ANONYMOUS, "kx");
    let n_y = a.intern_name_str(NameId::ANONYMOUS, "ky");
    let n_dx = a.intern_name_str(NameId::ANONYMOUS, "dx");
    let e_t = a.intern_const(n_t, &[]);
    let e_x = a.intern_const(n_x, &[]);
    a.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    for n in [n_x, n_y] {
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::default(),
            ty: e_t,
            is_unsafe: false,
        });
    }
    a.push_decl(Decl::Definition {
        name: n_dx,
        level_params: Box::default(),
        ty: e_t,
        val: e_x,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_dx].into_boxed_slice(),
    });

    // Case A: Prop inductive `MySub : Prop` with `k = false` so `MySub.rec` stays stuck on axioms
    // `p1 != p2 : MySub`, and `prop_dom(MySub.rec)` has bit `major_pos = 2` set!
    let n_sub = a.intern_name_str(NameId::ANONYMOUS, "MySub");
    let n_sub_mk = a.intern_name_str(n_sub, "mk");
    let n_sub_rec = a.intern_name_str(n_sub, "rec");
    let e_sub = a.intern_const(n_sub, &[]);
    let e_sub_mk = a.intern_const(n_sub_mk, &[]);
    let sub_mot = a.intern_forall(nx, e_sub, sort_u, BinderInfo::Default);
    let sub_min = a.intern_app(b0, e_sub_mk);
    let sub_rec_ty = {
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, e_sub, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, sub_min, t, BinderInfo::Default);
        a.intern_forall(nx, sub_mot, t, BinderInfo::Default)
    };
    let sub_rhs = {
        let t = a.intern_lam(nx, sub_min, b0, BinderInfo::Default);
        a.intern_lam(nx, sub_mot, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_sub,
            level_params: Box::default(),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: vec![n_sub].into_boxed_slice(),
            ctors: vec![n_sub_mk].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_sub_mk,
            level_params: Box::default(),
            ty: e_sub,
            indep_ind: n_sub,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_sub_rec,
            level_params: vec![u].into_boxed_slice(),
            ty: sub_rec_ty,
            all: vec![n_sub].into_boxed_slice(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_sub_mk,
                nfields: 0,
                rhs: sub_rhs,
            }]
            .into_boxed_slice(),
            k: false,
            is_unsafe: false,
        }],
    );
    let n_p1 = a.intern_name_str(NameId::ANONYMOUS, "p1");
    let n_p2 = a.intern_name_str(NameId::ANONYMOUS, "p2");
    for n in [n_p1, n_p2] {
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::default(),
            ty: e_sub,
            is_unsafe: false,
        });
    }

    // Case B: Universe-polymorphic inductive `MyBox.{u} (A : Sort u) : Sort u` (`k = false`),
    // so `prop_dom(MyBox.rec)` has bit `major_pos = 3` CLEAR (`0`), yet at `u = 0` (`A = MySub`),
    // `b1, b2 : MyBox.{0} MySub : Prop` are proofs caught by `proof_argument_opt` inside the
    // major-first branch!
    let n_box = a.intern_name_str(NameId::ANONYMOUS, "MyBox");
    let n_box_mk = a.intern_name_str(n_box, "mk");
    let n_box_rec = a.intern_name_str(n_box, "rec");
    let e_box_u = a.intern_const(n_box, &[lu]);
    let e_box_mk_u = a.intern_const(n_box_mk, &[lu]);
    let box_ty = a.intern_forall(nx, sort_u, sort_u, BinderInfo::Default);
    let box_mk_ty = {
        let ret = a.intern_app(e_box_u, b1);
        let t = a.intern_forall(nx, b0, ret, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let box_mot = {
        let box_a = a.intern_app(e_box_u, b0);
        a.intern_forall(nx, box_a, sort_v, BinderInfo::Default)
    };
    let box_min = {
        let mk_p = a.intern_app(e_box_mk_u, b2);
        let mk_a = a.intern_app(mk_p, b0);
        let ret = a.intern_app(b1, mk_a);
        a.intern_forall(nx, b1, ret, BinderInfo::Default)
    };
    let box_rec_ty = {
        let box_a = a.intern_app(e_box_u, b2);
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, box_a, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, box_min, t, BinderInfo::Default);
        let t = a.intern_forall(nx, box_mot, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let box_rhs = {
        let body = a.intern_app(b1, b0);
        let t = a.intern_lam(nx, b2, body, BinderInfo::Default);
        let t = a.intern_lam(nx, box_min, t, BinderInfo::Default);
        let t = a.intern_lam(nx, box_mot, t, BinderInfo::Default);
        a.intern_lam(nx, sort_u, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_box,
            level_params: vec![u].into_boxed_slice(),
            ty: box_ty,
            num_params: 1,
            num_indices: 0,
            all: vec![n_box].into_boxed_slice(),
            ctors: vec![n_box_mk].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_box_mk,
            level_params: vec![u].into_boxed_slice(),
            ty: box_mk_ty,
            indep_ind: n_box,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_box_rec,
            level_params: vec![v, u].into_boxed_slice(),
            ty: box_rec_ty,
            all: vec![n_box].into_boxed_slice(),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_box_mk,
                nfields: 1,
                rhs: box_rhs,
            }]
            .into_boxed_slice(),
            k: false,
            is_unsafe: false,
        }],
    );
    let e_box0 = a.intern_const(n_box, &[l0]);
    let e_box0_sub = a.intern_app(e_box0, e_sub);
    let n_b1 = a.intern_name_str(NameId::ANONYMOUS, "b1");
    let n_b2 = a.intern_name_str(NameId::ANONYMOUS, "b2");
    for n in [n_b1, n_b2] {
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::default(),
            ty: e_box0_sub,
            is_unsafe: false,
        });
    }
    let n_min_fn = a.intern_name_str(NameId::ANONYMOUS, "min_fn");
    let n_dmin_fn = a.intern_name_str(NameId::ANONYMOUS, "dmin_fn");
    let min_fn_ty = a.intern_forall(nx, e_sub, e_t, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_min_fn,
        level_params: Box::default(),
        ty: min_fn_ty,
        is_unsafe: false,
    });
    let e_min_fn = a.intern_const(n_min_fn, &[]);
    a.push_decl(Decl::Definition {
        name: n_dmin_fn,
        level_params: Box::default(),
        ty: min_fn_ty,
        val: e_min_fn,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_dmin_fn].into_boxed_slice(),
    });

    // Case C: Stuck `MyBool.rec` for major-first fast refutation & pure UF merge verification.
    let n_bool = a.intern_name_str(NameId::ANONYMOUS, "MyBool");
    let n_bf = a.intern_name_str(n_bool, "false");
    let n_bt = a.intern_name_str(n_bool, "true");
    let n_brec = a.intern_name_str(n_bool, "rec");
    let e_bool = a.intern_const(n_bool, &[]);
    let e_bf = a.intern_const(n_bf, &[]);
    let e_bt = a.intern_const(n_bt, &[]);
    let bmot = a.intern_forall(nx, e_bool, sort_u, BinderInfo::Default);
    let bmin_f = a.intern_app(b0, e_bf);
    let bmin_t = a.intern_app(b1, e_bt);
    let brec_ty = {
        let ret = a.intern_app(b3, b0);
        let t = a.intern_forall(nx, e_bool, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, bmin_t, t, BinderInfo::Default);
        let t = a.intern_forall(nx, bmin_f, t, BinderInfo::Default);
        a.intern_forall(nx, bmot, t, BinderInfo::Default)
    };
    let brhs_f = {
        let t = a.intern_lam(nx, bmin_t, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, bmin_f, t, BinderInfo::Default);
        a.intern_lam(nx, bmot, t, BinderInfo::Default)
    };
    let brhs_t = {
        let t = a.intern_lam(nx, bmin_t, b0, BinderInfo::Default);
        let t = a.intern_lam(nx, bmin_f, t, BinderInfo::Default);
        a.intern_lam(nx, bmot, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_bool,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![n_bool].into_boxed_slice(),
            ctors: vec![n_bf, n_bt].into_boxed_slice(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_bf,
                level_params: Box::default(),
                ty: e_bool,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_bt,
                level_params: Box::default(),
                ty: e_bool,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_brec,
            level_params: vec![u].into_boxed_slice(),
            ty: brec_ty,
            all: vec![n_bool].into_boxed_slice(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecursorRule {
                    ctor: n_bf,
                    nfields: 0,
                    rhs: brhs_f,
                },
                RecursorRule {
                    ctor: n_bt,
                    nfields: 0,
                    rhs: brhs_t,
                },
            ]
            .into_boxed_slice(),
            k: false,
            is_unsafe: false,
        }],
    );
    let n_bx1 = a.intern_name_str(NameId::ANONYMOUS, "bx1");
    let n_bx2 = a.intern_name_str(NameId::ANONYMOUS, "bx2");
    for n in [n_bx1, n_bx2] {
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::default(),
            ty: e_bool,
            is_unsafe: false,
        });
    }
    // Deep delta chain `deep_chain_60 -> ... -> kx` so major-first refutation clearly beats
    // unfolding the earlier minor branch.
    let mut prev_e = e_x;
    let mut n_deep = n_dx;
    for i in 0..60u32 {
        let dn = a.intern_name_str(NameId::ANONYMOUS, &format!("deep_minor_{i}"));
        a.push_decl(Decl::Definition {
            name: dn,
            level_params: Box::default(),
            ty: e_t,
            val: prev_e,
            hints: ReducibilityHints::Regular(i + 1),
            safety: DefinitionSafety::Safe,
            all: vec![dn].into_boxed_slice(),
        });
        prev_e = a.intern_const(dn, &[]);
        n_deep = dn;
    }

    let sub_mot_val = a.intern_lam(nx, e_sub, e_t, BinderInfo::Default);
    let box_mot_val = a.intern_lam(nx, e_box0_sub, e_t, BinderInfo::Default);
    let bool_mot_val = a.intern_lam(nx, e_bool, e_t, BinderInfo::Default);

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    assert_ne!(
        view.name_flag(n_sub_rec.0) & NAME_FLAG_HAS_PROP_DOM,
        0,
        "MySub.rec must carry NAME_FLAG_HAS_PROP_DOM"
    );
    assert_ne!(
        view.prop_dom(n_sub_rec.0) & (1 << 2),
        0,
        "MySub.rec major premise (pos 2) must be set in prop_dom"
    );
    assert_eq!(
        view.prop_dom(n_box_rec.0) & (1 << 3),
        0,
        "polymorphic MyBox.rec major premise (pos 3) must NOT be set in static prop_dom"
    );

    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    for force_iter in [false, true] {
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };

        let l_zero = 0;
        let l_one = c.h.levels.succ(l_zero);
        let lv_1 = c.h.levels.lists.intern(&[l_one]);
        let lv_1_0 = c.h.levels.lists.intern(&[l_one, l_zero]);

        let vx = c.v(Val::Const(n_x.0, 0));
        let vy = c.v(Val::Const(n_y.0, 0));
        let vdx = c.v(Val::Const(n_dx.0, 0));
        let vsub = c.v(Val::Const(n_sub.0, 0));
        let vp1 = c.v(Val::Const(n_p1.0, 0));
        let vp2 = c.v(Val::Const(n_p2.0, 0));
        let vb1 = c.v(Val::Const(n_b1.0, 0));
        let vb2 = c.v(Val::Const(n_b2.0, 0));
        let vmin = c.v(Val::Const(n_min_fn.0, 0));
        let vdmin = c.v(Val::Const(n_dmin_fn.0, 0));
        let vbx1 = c.v(Val::Const(n_bx1.0, 0));
        let vbx2 = c.v(Val::Const(n_bx2.0, 0));
        let vdeep = c.v(Val::Const(n_deep.0, 0));

        let v_sub_rec = c.v(Val::Const(n_sub_rec.0, lv_1));
        let v_sub_mot = c.eval(sub_mot_val.0, 0).unwrap();
        let v_box_rec = c.v(Val::Const(n_box_rec.0, lv_1_0));
        let v_box_mot = c.eval(box_mot_val.0, 0).unwrap();
        let v_bool_rec = c.v(Val::Const(n_brec.0, lv_1));
        let v_bool_mot = c.eval(bool_mot_val.0, 0).unwrap();

        // Case A: `prop_mask` bit set at `major_pos = 2`.
        // `vdx != vx` ensures `known_eq_prefix = 1 < major_pos = 2`, so `eq_args_opt_from`
        // enters the major-first guard, respects `prop_mask`, and propagates `eq_impure = true`.
        let sub_a1 = c.apps(v_sub_rec, &[v_sub_mot, vdx, vp1]);
        let sub_a2 = c.apps(v_sub_rec, &[v_sub_mot, vx, vp2]);
        let sub_bad = c.apps(v_sub_rec, &[v_sub_mot, vy, vp2]);
        c.eq_impure = false;
        assert!(
            c.eq(sub_a1, sub_a2).unwrap(),
            "MySub.rec with differing Prop majors must compare equal (force_iter={force_iter})"
        );
        assert!(
            c.eq_impure,
            "MySub.rec major-premise prop_mask skip MUST propagate eq_impure=true (force_iter={force_iter})"
        );
        assert_ne!(
            c.h.uf_find(sub_a1),
            c.h.uf_find(sub_a2),
            "MySub.rec prop_mask proof-irrelevance MUST NOT union into uf_parent (force_iter={force_iter})"
        );
        assert!(
            !c.eq(sub_a1, sub_bad).unwrap(),
            "MySub.rec differing non-Prop minors must remain unequal (force_iter={force_iter})"
        );

        // Case B: `prop_mask` bit clear at `major_pos = 3`, runtime `proof_argument_opt(vb1) == true`.
        // `vdmin != vmin` ensures `known_eq_prefix = 2 < major_pos = 3`, so the major-first block
        // runs on `vb1` vs `vb2`, detects proof irrelevance, and propagates `eq_impure = true`.
        let box_a1 = c.apps(v_box_rec, &[vsub, v_box_mot, vdmin, vb1]);
        let box_a2 = c.apps(v_box_rec, &[vsub, v_box_mot, vmin, vb2]);
        c.eq_impure = false;
        assert!(
            c.eq(box_a1, box_a2).unwrap(),
            "MyBox.rec at u=0 with differing Prop majors must compare equal (force_iter={force_iter})"
        );
        assert!(
            c.eq_impure,
            "MyBox.rec major-first proof_argument_opt MUST propagate eq_impure=true (force_iter={force_iter})"
        );
        assert_ne!(
            c.h.uf_find(box_a1),
            c.h.uf_find(box_a2),
            "MyBox.rec major-first proof-irrelevance MUST NOT union into uf_parent (force_iter={force_iter})"
        );

        // Case C: Stuck `MyBool.rec` major-first fast refutation + pure UF merge when equal.
        let b_ref1 = c.apps(v_bool_rec, &[v_bool_mot, vdeep, vx, vbx1]);
        let b_ref2 = c.apps(v_bool_rec, &[v_bool_mot, vx, vx, vbx2]);
        let steps_before = c.steps;
        assert!(
            !c.eq(b_ref1, b_ref2).unwrap(),
            "MyBool.rec with differing scrutinees must compare unequal (force_iter={force_iter})"
        );
        let steps_used = c.steps - steps_before;
        if !force_iter && NATIVE_DEPTH_LIMIT > 0 {
            assert!(
                steps_used < 30,
                "major-first must refute bx1 != bx2 in O(1) without unfolding 60-step minor chain (used {steps_used} steps)"
            );
        }

        let b_eq1 = c.apps(v_bool_rec, &[v_bool_mot, vdx, vx, vbx1]);
        let b_eq2 = c.apps(v_bool_rec, &[v_bool_mot, vx, vx, vbx1]);
        c.eq_impure = false;
        assert!(
            c.eq(b_eq1, b_eq2).unwrap(),
            "pure equal MyBool.rec must compare equal (force_iter={force_iter})"
        );
        if !force_iter && NATIVE_DEPTH_LIMIT > 0 && !c.verify_bypass_eq() {
            assert!(!c.eq_impure, "pure MyBool.rec equality must remain pure");
            assert_eq!(
                c.h.uf_find(b_eq1),
                c.h.uf_find(b_eq2),
                "pure MyBool.rec equality should merge into uf_parent"
            );
        }
    }
}
