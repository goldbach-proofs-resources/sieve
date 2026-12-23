//! Declarative verification of core & companion Lean 4 inductive families
//! (`Nat`, `Bool`, `List`, `Eq`, `Quot`, type annotations, `Nat.le`, `Or`, `And`, `PSigma`,
//! `Acc`, `Fin`, `BitVec`).

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{Decl, DefinitionSafety, KernelError, NameId, QuotKind};

use crate::spec::{
    check_ctor_spec, check_ind_spec, check_rec_spec, match_ty_pat, pat_any, pat_app, pat_apps,
    pat_bv, pat_c0, pat_cp, pat_lams, pat_pi, pat_pis, pat_prop, pat_sort_p, pat_type0, pat_type_p,
    CtorSpec, IndSpec, RecSpec,
};
use crate::subset::{name_matches_str_path, DeclIndex, LevelPool, PinProgram};
use crate::{pin_err, PinTc};

#[derive(Copy, Clone)]
pub(crate) struct NatFamily {
    pub(crate) nat: NameId,
    pub(crate) zero: NameId,
    pub(crate) succ: NameId,
    pub(crate) rec: Option<NameId>,
}

#[derive(Copy, Clone)]
pub(crate) struct BoolFamily {
    pub(crate) bool_n: NameId,
    pub(crate) false_n: NameId,
    pub(crate) true_n: NameId,
    pub(crate) rec: Option<NameId>,
}

#[derive(Copy, Clone)]
pub(crate) struct ListFamily {
    pub(crate) list: NameId,
    pub(crate) nil: NameId,
    pub(crate) cons: NameId,
}

pub(crate) fn check_nat_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NatFamily>, KernelError> {
    let rec_decl = idx.get_path(arena, &["Nat", "rec"]);
    if idx.get_path(arena, &["Nat"]).is_none()
        && idx.get_path(arena, &["Nat", "zero"]).is_none()
        && idx.get_path(arena, &["Nat", "succ"]).is_none()
        && rec_decl.is_none()
    {
        return Ok(None);
    }

    let (nat, _, nat_d) = idx.require_path(arena, &["Nat"], "Nat family")?;
    let (zero, _, zero_d) = idx.require_path(arena, &["Nat", "zero"], "Nat")?;
    let (succ, _, succ_d) = idx.require_path(arena, &["Nat", "succ"], "Nat")?;

    check_ind_spec(
        arena,
        pool,
        nat_d,
        &IndSpec::new(nat, "Nat", 0, 0, 0, &[zero, succ], Some(pat_type0()))
            .rec(true)
            .reflexive(false),
    )?;
    check_ctor_spec(
        arena,
        pool,
        zero_d,
        &CtorSpec::new(zero, nat, "Nat.zero", 0, 0, 0, 0, Some(pat_c0(nat))),
    )?;
    check_ctor_spec(
        arena,
        pool,
        succ_d,
        &CtorSpec::new(
            succ,
            nat,
            "Nat.succ",
            0,
            0,
            1,
            1,
            Some(pat_pi(pat_c0(nat), pat_c0(nat))),
        ),
    )?;

    let rec = if let Some((rn, _, rec_d)) = rec_decl {
        // `(m : Nat -> Sort u) -> m zero -> ((n : Nat) -> m n -> m (succ n)) -> (t : Nat) -> m t`
        let motive = pat_pi(pat_c0(nat), pat_sort_p(0));
        let minor_z = pat_app(pat_bv(0), pat_c0(zero));
        let minor_s = pat_pis(
            vec![pat_c0(nat), pat_app(pat_bv(2), pat_bv(0))],
            pat_app(pat_bv(3), pat_app(pat_c0(succ), pat_bv(1))),
        );
        let rec_ty = pat_pis(
            vec![motive, minor_z, minor_s, pat_c0(nat)],
            pat_app(pat_bv(3), pat_bv(0)),
        );
        check_rec_spec(
            arena,
            pool,
            rec_d,
            &RecSpec {
                ind: nat,
                label: "Nat.rec",
                k: false,
                level_params: 1,
                distinct_level_params: false,
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                rules: &[(zero, 0, None), (succ, 1, None)],
                ty: Some(rec_ty),
            },
        )?;
        Some(rn)
    } else {
        None
    };

    Ok(Some(NatFamily {
        nat,
        zero,
        succ,
        rec,
    }))
}

pub(crate) fn check_bool_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<BoolFamily>, KernelError> {
    let rec_decl = idx.get_path(arena, &["Bool", "rec"]);
    if idx.get_path(arena, &["Bool"]).is_none()
        && idx.get_path(arena, &["Bool", "false"]).is_none()
        && idx.get_path(arena, &["Bool", "true"]).is_none()
        && rec_decl.is_none()
    {
        return Ok(None);
    }

    let (bool_n, _, bool_d) = idx.require_path(arena, &["Bool"], "Bool family")?;
    let (false_n, _, false_d) = idx.require_path(arena, &["Bool", "false"], "Bool")?;
    let (true_n, _, true_d) = idx.require_path(arena, &["Bool", "true"], "Bool")?;

    check_ind_spec(
        arena,
        pool,
        bool_d,
        &IndSpec::struct0(bool_n, "Bool", &[false_n, true_n]),
    )?;
    for (name, decl, cidx, label) in [
        (false_n, false_d, 0, "Bool.false"),
        (true_n, true_d, 1, "Bool.true"),
    ] {
        check_ctor_spec(
            arena,
            pool,
            decl,
            &CtorSpec::new(name, bool_n, label, 0, 0, 0, cidx, Some(pat_c0(bool_n))),
        )?;
    }

    let rec = if let Some((rn, _, rec_d)) = rec_decl {
        let rec_ty = pat_pis(
            vec![
                pat_pi(pat_c0(bool_n), pat_sort_p(0)),
                pat_app(pat_bv(0), pat_c0(false_n)),
                pat_app(pat_bv(1), pat_c0(true_n)),
                pat_c0(bool_n),
            ],
            pat_app(pat_bv(3), pat_bv(0)),
        );
        check_rec_spec(
            arena,
            pool,
            rec_d,
            &RecSpec {
                ind: bool_n,
                label: "Bool.rec",
                k: false,
                level_params: 1,
                distinct_level_params: false,
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                rules: &[(false_n, 0, None), (true_n, 0, None)],
                ty: Some(rec_ty),
            },
        )?;
        Some(rn)
    } else {
        None
    };

    Ok(Some(BoolFamily {
        bool_n,
        false_n,
        true_n,
        rec,
    }))
}

pub(crate) fn check_list_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<ListFamily>, KernelError> {
    if idx.get_path(arena, &["List"]).is_none()
        && idx.get_path(arena, &["List", "nil"]).is_none()
        && idx.get_path(arena, &["List", "cons"]).is_none()
    {
        return Ok(None);
    }

    let (list, _, list_d) = idx.require_path(arena, &["List"], "List family")?;
    let (nil, _, nil_d) = idx.require_path(arena, &["List", "nil"], "List")?;
    let (cons, _, cons_d) = idx.require_path(arena, &["List", "cons"], "List")?;

    check_ind_spec(
        arena,
        pool,
        list_d,
        &IndSpec::new(
            list,
            "List",
            1,
            1,
            0,
            &[nil, cons],
            Some(pat_pi(pat_type_p(0), pat_type_p(0))),
        )
        .rec(true)
        .reflexive(false),
    )?;
    check_ctor_spec(
        arena,
        pool,
        nil_d,
        &CtorSpec::new(
            nil,
            list,
            "List.nil",
            1,
            1,
            0,
            0,
            Some(pat_pi(pat_type_p(0), pat_app(pat_cp(list, 0), pat_bv(0)))),
        ),
    )?;
    check_ctor_spec(
        arena,
        pool,
        cons_d,
        &CtorSpec::new(
            cons,
            list,
            "List.cons",
            1,
            1,
            2,
            1,
            Some(pat_pis(
                vec![
                    pat_type_p(0),
                    pat_bv(0),
                    pat_app(pat_cp(list, 0), pat_bv(1)),
                ],
                pat_app(pat_cp(list, 0), pat_bv(2)),
            )),
        ),
    )?;

    Ok(Some(ListFamily { list, nil, cons }))
}

pub(crate) fn check_eq_and_quot_family(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NameId>, KernelError> {
    let eq_rec_decl = idx.get_path(arena, &["Eq", "rec"]);
    let q_slots = [
        (QuotKind::Type, "Quot", idx.get_path(arena, &["Quot"])),
        (
            QuotKind::Ctor,
            "Quot.mk",
            idx.get_path(arena, &["Quot", "mk"]),
        ),
        (
            QuotKind::Lift,
            "Quot.lift",
            idx.get_path(arena, &["Quot", "lift"]),
        ),
        (
            QuotKind::Ind,
            "Quot.ind",
            idx.get_path(arena, &["Quot", "ind"]),
        ),
    ];
    let has_any_quot = q_slots.iter().any(|(_, _, s)| s.is_some());
    if idx.get_path(arena, &["Eq"]).is_none()
        && idx.get_path(arena, &["Eq", "refl"]).is_none()
        && eq_rec_decl.is_none()
        && !has_any_quot
    {
        return Ok(None);
    }

    let (eq_n, _, eq_d) = idx.require_path(arena, &["Eq"], "Eq/Quot family")?;
    let (refl_n, _, refl_d) = idx.require_path(arena, &["Eq", "refl"], "Eq")?;
    check_ind_spec(
        arena,
        pool,
        eq_d,
        &IndSpec::new(eq_n, "Eq", 1, 2, 1, &[refl_n], None),
    )?;
    let Decl::Inductive(eq_ind) = eq_d else {
        unreachable!()
    };
    let refl_c = check_ctor_spec(
        arena,
        pool,
        refl_d,
        &CtorSpec::new(refl_n, eq_n, "Eq.refl", 1, 2, 0, 0, None),
    )?;
    if refl_c.level_params != eq_ind.level_params
        || !name_matches_str_path(arena, refl_n, &["Eq", "refl"])
    {
        return Err(pin_err(
            "`Eq.refl` constructor metadata does not match canonical Eq.refl",
        ));
    }

    if let Some((_, _, eq_rec_d)) = eq_rec_decl {
        // `Eq.rec.{u_motive=0, u_alpha=1}`
        let motive = pat_pis(
            vec![
                pat_bv(1),
                pat_apps(pat_cp(eq_n, 1), vec![pat_bv(2), pat_bv(1), pat_bv(0)]),
            ],
            pat_sort_p(0),
        );
        let refl_minor = pat_apps(
            pat_bv(0),
            vec![
                pat_bv(1),
                pat_apps(pat_cp(refl_n, 1), vec![pat_bv(2), pat_bv(1)]),
            ],
        );
        let eq_rec_ty = pat_pis(
            vec![
                pat_sort_p(1),
                pat_bv(0),
                motive.clone(),
                refl_minor.clone(),
                pat_bv(3),
                pat_apps(pat_cp(eq_n, 1), vec![pat_bv(4), pat_bv(3), pat_bv(0)]),
            ],
            pat_apps(pat_bv(3), vec![pat_bv(1), pat_bv(0)]),
        );
        let eq_rec_rhs = pat_lams(
            vec![pat_sort_p(1), pat_bv(0), motive, refl_minor],
            pat_bv(0),
        );
        check_rec_spec(
            arena,
            pool,
            eq_rec_d,
            &RecSpec {
                ind: eq_n,
                label: "Eq.rec",
                k: true,
                level_params: 2,
                distinct_level_params: true,
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                rules: &[(refl_n, 0, Some(eq_rec_rhs))],
                ty: Some(eq_rec_ty),
            },
        )?;
    }

    let pin_prog = PinProgram::from_arena(arena)?;
    pin_prog
        .program
        .with_eval(arena, |mut ev| -> Result<(), KernelError> {
            ev.check_quotient_eq()
                .map_err(|e| pin_err(format!("`Eq` failed pin check: {}", e.detail)))?;
            if !has_any_quot {
                return Ok(());
            }
            for (expected_kind, label, slot) in q_slots {
                let Some((name, _, decl)) = slot else {
                    continue;
                };
                let Decl::Quot {
                    level_params, kind, ..
                } = decl
                else {
                    return Err(pin_err(format!(
                        "`{label}` must be a `Decl::Quot` ({expected_kind:?})"
                    )));
                };
                if *kind != expected_kind {
                    return Err(pin_err(format!(
                        "`{label}` has wrong QuotKind {kind:?}, expected {expected_kind:?}"
                    )));
                }
                if (0..level_params.len()).any(|i| level_params[i + 1..].contains(&level_params[i]))
                {
                    return Err(pin_err(format!(
                        "`{label}` has duplicate universe parameters"
                    )));
                }
                ev.check_quot_decl(name, *kind, label)
                    .map_err(|e| pin_err(e.detail))?;
            }
            Ok(())
        })?;

    Ok(Some(eq_n))
}

pub(crate) fn check_type_annotations(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(), KernelError> {
    for (name, extra_arg) in [
        ("outParam", false),
        ("semiOutParam", false),
        ("optParam", true),
        ("autoParam", true),
    ] {
        let Some((_, _, decl)) = idx.get_path(arena, &[name]) else {
            continue;
        };
        let Decl::Definition {
            level_params,
            ty,
            val,
            safety,
            ..
        } = decl
        else {
            return Err(pin_err(format!("`{name}` must be a safe definition")));
        };
        if *safety != DefinitionSafety::Safe || level_params.len() != 1 {
            return Err(pin_err(format!(
                "`{name}` must be a safe definition with 1 universe parameter"
            )));
        }
        let (ty_pat, val_pat) = if extra_arg {
            (
                pat_pis(vec![pat_sort_p(0), pat_any()], pat_sort_p(0)),
                pat_lams(vec![pat_sort_p(0), pat_any()], pat_bv(1)),
            )
        } else {
            (
                pat_pi(pat_sort_p(0), pat_sort_p(0)),
                pat_lams(vec![pat_sort_p(0)], pat_bv(0)),
            )
        };
        if !match_ty_pat(arena, pool, level_params, *ty, &ty_pat)
            || !match_ty_pat(arena, pool, level_params, *val, &val_pat)
        {
            return Err(pin_err(format!(
                "`{name}` must be a canonical identity type annotation"
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_nat_le_canonical(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    nat_n: NameId,
    succ_n: NameId,
) -> Result<NameId, KernelError> {
    let (le_n, _, le_d) = idx.require_path(arena, &["Nat", "le"], "Nat.le")?;
    let (refl_n, _, refl_d) = idx.require_path(arena, &["Nat", "le", "refl"], "Nat.le")?;
    let (step_n, _, step_d) = idx.require_path(arena, &["Nat", "le", "step"], "Nat.le")?;

    check_ind_spec(
        arena,
        pool,
        le_d,
        &IndSpec::new(
            le_n,
            "Nat.le",
            0,
            1,
            1,
            &[refl_n, step_n],
            Some(pat_pis(vec![pat_c0(nat_n), pat_c0(nat_n)], pat_prop())),
        )
        .rec(true)
        .reflexive(false),
    )?;
    check_ctor_spec(
        arena,
        pool,
        refl_d,
        &CtorSpec::new(
            refl_n,
            le_n,
            "Nat.le.refl",
            0,
            1,
            0,
            0,
            Some(pat_pi(
                pat_c0(nat_n),
                pat_apps(pat_c0(le_n), vec![pat_bv(0), pat_bv(0)]),
            )),
        ),
    )?;
    check_ctor_spec(
        arena,
        pool,
        step_d,
        &CtorSpec::new(
            step_n,
            le_n,
            "Nat.le.step",
            0,
            1,
            2,
            1,
            Some(pat_pis(
                vec![
                    pat_c0(nat_n),
                    pat_c0(nat_n),
                    pat_apps(pat_c0(le_n), vec![pat_bv(1), pat_bv(0)]),
                ],
                pat_apps(
                    pat_c0(le_n),
                    vec![pat_bv(2), pat_app(pat_c0(succ_n), pat_bv(1))],
                ),
            )),
        ),
    )?;
    Ok(le_n)
}

pub(crate) fn check_or_and_canonical(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(NameId, NameId), KernelError> {
    let (or_n, _, or_d) = idx.require_path(arena, &["Or"], "Char")?;
    let (inl_n, _, inl_d) = idx.require_path(arena, &["Or", "inl"], "Or")?;
    let (inr_n, _, inr_d) = idx.require_path(arena, &["Or", "inr"], "Or")?;

    let prop2_prop = pat_pis(vec![pat_prop(), pat_prop()], pat_prop());
    check_ind_spec(
        arena,
        pool,
        or_d,
        &IndSpec::new(
            or_n,
            "Or",
            0,
            2,
            0,
            &[inl_n, inr_n],
            Some(prop2_prop.clone()),
        ),
    )?;
    for (name, decl, cidx, field_bv, label) in [
        (inl_n, inl_d, 0, 1, "Or.inl"),
        (inr_n, inr_d, 1, 0, "Or.inr"),
    ] {
        check_ctor_spec(
            arena,
            pool,
            decl,
            &CtorSpec::new(
                name,
                or_n,
                label,
                0,
                2,
                1,
                cidx,
                Some(pat_pis(
                    vec![pat_prop(), pat_prop(), pat_bv(field_bv)],
                    pat_apps(pat_c0(or_n), vec![pat_bv(2), pat_bv(1)]),
                )),
            ),
        )?;
    }

    let (and_n, _, and_d) = idx.require_path(arena, &["And"], "Char")?;
    let (intro_n, _, intro_d) = idx.require_path(arena, &["And", "intro"], "And")?;
    check_ind_spec(
        arena,
        pool,
        and_d,
        &IndSpec::new(and_n, "And", 0, 2, 0, &[intro_n], Some(prop2_prop)),
    )?;
    check_ctor_spec(
        arena,
        pool,
        intro_d,
        &CtorSpec::new(
            intro_n,
            and_n,
            "And.intro",
            0,
            2,
            2,
            0,
            Some(pat_pis(
                vec![pat_prop(), pat_prop(), pat_bv(1), pat_bv(1)],
                pat_apps(pat_c0(and_n), vec![pat_bv(3), pat_bv(2)]),
            )),
        ),
    )?;
    Ok((or_n, and_n))
}

pub(crate) fn check_psigma_canonical(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(NameId, NameId), KernelError> {
    let (ps_n, _, ps_d) = idx.require_path(arena, &["PSigma"], "PSigma")?;
    let (mk_n, _, mk_d) = idx.require_path(arena, &["PSigma", "mk"], "PSigma")?;

    check_ind_spec(
        arena,
        pool,
        ps_d,
        &IndSpec::new(
            ps_n,
            "PSigma",
            2,
            2,
            0,
            &[mk_n],
            Some(pat_pis(
                vec![pat_sort_p(0), pat_pi(pat_bv(0), pat_sort_p(1))],
                pat_any(),
            )),
        )
        .rec(false)
        .reflexive(false),
    )?;
    check_ctor_spec(
        arena,
        pool,
        mk_d,
        &CtorSpec::new(mk_n, ps_n, "PSigma.mk", 2, 2, 2, 0, None),
    )?;
    Ok((ps_n, mk_n))
}

/// Strictly pin canonical `Acc`, `Acc.intro`, and non-K `Acc.rec`.
pub(crate) fn check_acc_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'a>,
) -> Result<(NameId, NameId, NameId), KernelError> {
    let (acc_n, _, acc_d) = idx.require_path(arena, &["Acc"], "Acc")?;
    let (intro_n, _, intro_d) = idx.require_path(arena, &["Acc", "intro"], "Acc")?;
    let (rec_n, _, rec_d) = idx.require_path(arena, &["Acc", "rec"], "Acc")?;

    let rel_pat = pat_pis(vec![pat_bv(0), pat_bv(1)], pat_prop());
    check_ind_spec(
        arena,
        pool,
        acc_d,
        &IndSpec::new(
            acc_n,
            "Acc",
            1,
            2,
            1,
            &[intro_n],
            Some(pat_pis(
                vec![pat_sort_p(0), rel_pat.clone(), pat_bv(1)],
                pat_prop(),
            )),
        )
        .rec(true),
    )?;
    // `∀ (α : Sort u) (r : α -> α -> Prop) (x : α) (h : ∀ y : α, r y x -> Acc α r y), Acc α r x`
    let h_pat = pat_pis(
        vec![pat_bv(2), pat_apps(pat_bv(2), vec![pat_bv(0), pat_bv(1)])],
        pat_apps(pat_cp(acc_n, 0), vec![pat_bv(4), pat_bv(3), pat_bv(1)]),
    );
    check_ctor_spec(
        arena,
        pool,
        intro_d,
        &CtorSpec::new(
            intro_n,
            acc_n,
            "Acc.intro",
            1,
            2,
            2,
            0,
            Some(pat_pis(
                vec![pat_sort_p(0), rel_pat, pat_bv(1), h_pat],
                pat_apps(pat_cp(acc_n, 0), vec![pat_bv(3), pat_bv(2), pat_bv(1)]),
            )),
        ),
    )?;
    check_rec_spec(
        arena,
        pool,
        rec_d,
        &RecSpec {
            ind: acc_n,
            label: "Acc.rec",
            k: false,
            level_params: 2,
            distinct_level_params: false,
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            rules: &[(intro_n, 2, None)],
            ty: None,
        },
    )?;

    // Symbolically verify `Acc.rec` iota rule at level `(1, 1)`:
    // `Acc.rec α r mot step x (Acc.intro α r x h) ≡ step x h (fun y hr => Acc.rec α r mot step y (h y hr))`
    let l1 = tc.level_one();
    let type0 = tc.mk_sort(l1);
    let prop = tc.mk_sort(0);
    let va = tc.push_local(type0);
    let r_ty = {
        let inner = tc.mk_arrow(va, prop);
        tc.mk_arrow(va, inner)
    };
    let vr = tc.push_local(r_ty);
    let acc_ar = tc.call_lvls(acc_n, &[l1], &[va, vr]);
    let vy_mot = tc.push_local(va);
    let acc_ar_y = tc.mk_app(acc_ar, vy_mot);
    let mot_inner = tc.mk_arrow(acc_ar_y, type0);
    let mot_ty = tc.mk_pi(vy_mot, mot_inner);
    let vmot = tc.push_local(mot_ty);
    let vx = tc.push_local(va);

    let vy_h = tc.push_local(va);
    let ryx = tc.apps(vr, &[vy_h, vx]);
    let acc_ar_yh = tc.mk_app(acc_ar, vy_h);
    let h_inner = tc.mk_arrow(ryx, acc_ar_yh);
    let h_ty = tc.mk_pi(vy_h, h_inner);
    let vh = tc.push_local(h_ty);

    let rec_arm = tc.call_lvls(rec_n, &[l1, l1], &[va, vr, vmot]);
    let rec_arm_ty = tc
        .infer_whnf(rec_arm)
        .map_err(|e| pin_err(format!("`Acc.rec` type check failed: {e}")))?;
    let Some((step_ty, _)) = tc.expect_forall(rec_arm_ty) else {
        return Err(pin_err("`Acc.rec` minor premise type is malformed"));
    };
    let vstep = tc.push_local(step_ty);

    let acc_pf = tc.call_lvls(intro_n, &[l1], &[va, vr, vx, vh]);
    let rec_arms = tc.mk_app(rec_arm, vstep);
    let lhs = tc.apps(rec_arms, &[vx, acc_pf]);

    let vy_lam = tc.push_local(va);
    let ryx_lam = tc.apps(vr, &[vy_lam, vx]);
    let vhr_lam = tc.push_local(ryx_lam);
    let hyhr = tc.apps(vh, &[vy_lam, vhr_lam]);
    let rec_call = tc.apps(rec_arms, &[vy_lam, hyhr]);
    let ih_lam_inner = tc.mk_lam(vhr_lam, rec_call);
    let ih_lam = tc.mk_lam(vy_lam, ih_lam_inner);
    let rhs = tc.apps(vstep, &[vx, vh, ih_lam]);

    if !tc.eq_ok(lhs, rhs) {
        return Err(pin_err(
            "`Acc.rec` violates canonical accessibility iota reduction rule",
        ));
    }
    Ok((acc_n, intro_n, rec_n))
}

pub(crate) fn check_fin_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    nat_le_n: NameId,
) -> Result<NameId, KernelError> {
    let (fin_n, _, fin_d) = idx.require_path(arena, &["Fin"], "Fin")?;
    let (mk_n, _, mk_d) = idx.require_path(arena, &["Fin", "mk"], "Fin")?;
    check_ind_spec(
        arena,
        pool,
        fin_d,
        &IndSpec::new(
            fin_n,
            "Fin",
            0,
            1,
            0,
            &[mk_n],
            Some(pat_pi(pat_c0(nat.nat), pat_type0())),
        )
        .rec(false)
        .reflexive(false),
    )?;
    let c_mk = check_ctor_spec(
        arena,
        pool,
        mk_d,
        &CtorSpec::new(mk_n, fin_n, "Fin.mk", 0, 1, 2, 0, None),
    )?;

    let nat_c = tc.mk_const(nat.nat, &[]);
    let c_ty_v = tc.eval_arena_expr(arena, c_mk.ty)?;
    let ok = (|| -> Result<bool, KernelError> {
        let Some((vn, r1)) = tc.peel_pi_eq(c_ty_v, nat_c)? else {
            return Ok(false);
        };
        let Some((vv, r2)) = tc.peel_pi_eq(r1, nat_c)? else {
            return Ok(false);
        };
        let Some((d_lt, _, ret_v)) = tc.peel_pi_any(r2)? else {
            return Ok(false);
        };
        let succ_v = tc.call(nat.succ, &[vv]);
        let expected_lt = tc.call(nat_le_n, &[succ_v, vn]);
        let expected_ret = tc.call(fin_n, &[vn]);
        Ok(tc.is_prop_type(d_lt) && tc.eq_ok(d_lt, expected_lt) && tc.eq_ok(ret_v, expected_ret))
    })()?;
    if !ok {
        return Err(pin_err(
            "`Fin.mk` fields do not match `(val : Nat) -> (isLt : val < n) -> Fin n`",
        ));
    }
    Ok(fin_n)
}

pub(crate) fn check_bitvec_canonical<'a>(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'a>,
    nat: NatFamily,
    pow_n: NameId,
    fin_n: NameId,
) -> Result<NameId, KernelError> {
    let (bv_n, _, bv_d) = idx.require_path(arena, &["BitVec"], "BitVec")?;
    let (of_fin_n, _, of_fin_d) = idx.require_path(arena, &["BitVec", "ofFin"], "BitVec")?;
    check_ind_spec(
        arena,
        pool,
        bv_d,
        &IndSpec::new(
            bv_n,
            "BitVec",
            0,
            1,
            0,
            &[of_fin_n],
            Some(pat_pi(pat_c0(nat.nat), pat_type0())),
        )
        .rec(false)
        .reflexive(false),
    )?;
    let c = check_ctor_spec(
        arena,
        pool,
        of_fin_d,
        &CtorSpec::new(of_fin_n, bv_n, "BitVec.ofFin", 0, 1, 1, 0, None),
    )?;

    let nat_c = tc.mk_const(nat.nat, &[]);
    let two_c = tc.mk_nat_u64(2);
    let c_ty_v = tc.eval_arena_expr(arena, c.ty)?;
    let ok = (|| -> Result<bool, KernelError> {
        let Some((vw, r1)) = tc.peel_pi_eq(c_ty_v, nat_c)? else {
            return Ok(false);
        };
        let Some((d_fin, _, ret_v)) = tc.peel_pi_any(r1)? else {
            return Ok(false);
        };
        let two_pow_w = tc.call(pow_n, &[two_c, vw]);
        let expected_fin = tc.call(fin_n, &[two_pow_w]);
        let expected_ret = tc.call(bv_n, &[vw]);
        Ok(tc.eq_ok(d_fin, expected_fin) && tc.eq_ok(ret_v, expected_ret))
    })()?;
    if !ok {
        return Err(pin_err(
            "`BitVec.ofFin` must have canonical signature `(w : Nat) -> Fin (2 ^ w) -> BitVec w`",
        ));
    }
    Ok(bv_n)
}
