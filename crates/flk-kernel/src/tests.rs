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
    let prop = a.intern_sort(LevelId::ZERO);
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
        assert!(
            used_steps < 50,
            "deep Type ctor chain peel must resolve in O(1) steps (force_iter={force_iter}, used_steps={used_steps})"
        );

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
    let prop = a.intern_sort(LevelId::ZERO);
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
            c.h.memo[v_p as usize].ty = v_q;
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
            c.h.memo[v_p as usize].set_wh_pure(v_q);
            let err = c
                .whnf(v_p)
                .expect_err("poisoned whnf cache entry must fail closed");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CACHE_VERIFY_MISMATCH"),
                "force_iter={force_iter}"
            );
        }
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

        // 3. Prove verification is genuinely active on subsequent queries after primitive refresh:
        // warm `e_base` in `tx.query_cache.heap`, poison its `memo[v].ty`, and confirm fail-closed.
        let _ = tx
            .infer_expr(&LocalCtx::new(), e_base, &[])
            .expect("warm query");
        let heap = tx.query_cache.heap.as_mut().expect("warm heap present");
        let v_base = (1..heap.val.len())
            .find(|&idx| matches!(heap.val[idx], Val::Const(n, 0) if n == n_base.0))
            .expect("BaseP value in warm heap");
        let v_bad_ty = (1..heap.val.len())
            .find(|&idx| idx != v_base && matches!(heap.val[idx], Val::Sort(1) | Val::Const(..)))
            .unwrap_or(v_base);
        heap.memo[v_base].ty = v_bad_ty as V;
        let err = tx
            .infer_expr(&LocalCtx::new(), e_base, &[])
            .expect_err("poisoned warm heap memo must still be caught after primitive refresh");
        assert_eq!(err.code, "CACHE_VERIFY_MISMATCH");
    }
}
