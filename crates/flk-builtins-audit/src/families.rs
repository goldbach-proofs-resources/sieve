//! Declarative verification of core & companion Lean 4 inductive families
//! (`Nat`, `Bool`, `List`, `Eq`, `Quot`, type annotations, `Nat.le`, `Or`, `And`, `Fin`, `BitVec`).

use flk_ir::types::{KernelError, NameId, QuotKind};
use flk_kernel::audit_support::{AuditDeclKind, AuditProgramView};

use crate::spec::{
    check_ctor_spec, check_family, check_ind_spec, check_rec_spec, match_ty_pat, CtorSpec, IndSpec,
    RecSpec, TyPat as P,
};
use crate::subset::{AuditDeclIndex, LevelPool};
use crate::{pin_err, PinTc};

#[derive(Copy, Clone)]
pub(crate) struct NatFamily {
    pub(crate) nat: NameId,
    pub(crate) zero: NameId,
    pub(crate) succ: NameId,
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

fn any_present(view: &AuditProgramView<'_>, idx: &AuditDeclIndex, paths: &[&[&str]]) -> bool {
    paths.iter().any(|p| idx.get_path(view, p).is_some())
}

pub(crate) fn check_nat_family(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NatFamily>, KernelError> {
    if !any_present(
        view,
        idx,
        &[
            &["Nat"],
            &["Nat", "zero"],
            &["Nat", "succ"],
            &["Nat", "rec"],
        ],
    ) {
        return Ok(None);
    }
    let (nat, nat_d) = idx.require_path(view, &["Nat"], "Nat family")?;
    let (zero, zero_d) = idx.require_path(view, &["Nat", "zero"], "Nat")?;
    let (succ, succ_d) = idx.require_path(view, &["Nat", "succ"], "Nat")?;
    let rec_rules = [(zero, 0, None), (succ, 1, None)];
    let rec = idx.get_path(view, &["Nat", "rec"]).map(|(_, d)| {
        let minor_s = P::pis(
            [P::c0(nat), P::bv(2).app(P::bv(0))],
            P::bv(3).app(P::c0(succ).app(P::bv(1))),
        );
        let ty = P::pis(
            [
                P::pi(P::c0(nat), P::sort_p(0)),
                P::bv(0).app(P::c0(zero)),
                minor_s,
                P::c0(nat),
            ],
            P::bv(3).app(P::bv(0)),
        );
        (
            d,
            RecSpec::of(
                nat,
                "Nat.rec",
                false,
                (1, false, 0, 0, 1),
                &rec_rules,
                Some(ty),
            ),
        )
    });
    let ctors = [
        (
            zero_d,
            CtorSpec::of(zero, nat, "Nat.zero", (0, 0, 0, 0), Some(P::c0(nat))),
        ),
        (
            succ_d,
            CtorSpec::of(
                succ,
                nat,
                "Nat.succ",
                (0, 0, 1, 1),
                Some(P::pi(P::c0(nat), P::c0(nat))),
            ),
        ),
    ];
    let ind = IndSpec::of(nat, "Nat", (0, 0, 0), &[zero, succ], Some(P::type0()))
        .rec(true)
        .reflexive(false);
    check_family(view, pool, (nat_d, ind), &ctors, rec)?;
    Ok(Some(NatFamily { nat, zero, succ }))
}

pub(crate) fn check_bool_family(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<BoolFamily>, KernelError> {
    let rec_decl = idx.get_path(view, &["Bool", "rec"]);
    if !any_present(
        view,
        idx,
        &[&["Bool"], &["Bool", "false"], &["Bool", "true"]],
    ) && rec_decl.is_none()
    {
        return Ok(None);
    }
    let (bool_n, bool_d) = idx.require_path(view, &["Bool"], "Bool family")?;
    let (false_n, false_d) = idx.require_path(view, &["Bool", "false"], "Bool")?;
    let (true_n, true_d) = idx.require_path(view, &["Bool", "true"], "Bool")?;
    let rec_rules = [(false_n, 0, None), (true_n, 0, None)];
    let rec = rec_decl.map(|(_, d)| {
        let ty = P::pis(
            [
                P::pi(P::c0(bool_n), P::sort_p(0)),
                P::bv(0).app(P::c0(false_n)),
                P::bv(1).app(P::c0(true_n)),
                P::c0(bool_n),
            ],
            P::bv(3).app(P::bv(0)),
        );
        (
            d,
            RecSpec::of(
                bool_n,
                "Bool.rec",
                false,
                (1, false, 0, 0, 1),
                &rec_rules,
                Some(ty),
            ),
        )
    });
    let ctors = [
        (
            false_d,
            CtorSpec::of(
                false_n,
                bool_n,
                "Bool.false",
                (0, 0, 0, 0),
                Some(P::c0(bool_n)),
            ),
        ),
        (
            true_d,
            CtorSpec::of(
                true_n,
                bool_n,
                "Bool.true",
                (0, 0, 0, 1),
                Some(P::c0(bool_n)),
            ),
        ),
    ];
    check_family(
        view,
        pool,
        (bool_d, IndSpec::struct0(bool_n, "Bool", &[false_n, true_n])),
        &ctors,
        rec,
    )?;
    Ok(Some(BoolFamily {
        bool_n,
        false_n,
        true_n,
        rec: rec_decl.map(|(rn, _)| rn),
    }))
}

pub(crate) fn check_list_family(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<ListFamily>, KernelError> {
    if !any_present(view, idx, &[&["List"], &["List", "nil"], &["List", "cons"]]) {
        return Ok(None);
    }
    let (list, list_d) = idx.require_path(view, &["List"], "List family")?;
    let (nil, nil_d) = idx.require_path(view, &["List", "nil"], "List")?;
    let (cons, cons_d) = idx.require_path(view, &["List", "cons"], "List")?;
    let ctors = [
        (
            nil_d,
            CtorSpec::of(
                nil,
                list,
                "List.nil",
                (1, 1, 0, 0),
                Some(P::pi(P::type_p(0), P::cp(list, 0).app(P::bv(0)))),
            ),
        ),
        (
            cons_d,
            CtorSpec::of(
                cons,
                list,
                "List.cons",
                (1, 1, 2, 1),
                Some(P::pis(
                    [P::type_p(0), P::bv(0), P::cp(list, 0).app(P::bv(1))],
                    P::cp(list, 0).app(P::bv(2)),
                )),
            ),
        ),
    ];
    let ind = IndSpec::of(
        list,
        "List",
        (1, 1, 0),
        &[nil, cons],
        Some(P::pi(P::type_p(0), P::type_p(0))),
    )
    .rec(true)
    .reflexive(false);
    check_family(view, pool, (list_d, ind), &ctors, None)?;
    Ok(Some(ListFamily { list, nil, cons }))
}

pub(crate) fn check_eq_and_quot_family(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<Option<NameId>, KernelError> {
    let eq_rec_decl = idx.get_path(view, &["Eq", "rec"]);
    let q_slots = [
        (QuotKind::Type, "Quot", idx.get_path(view, &["Quot"])),
        (
            QuotKind::Ctor,
            "Quot.mk",
            idx.get_path(view, &["Quot", "mk"]),
        ),
        (
            QuotKind::Lift,
            "Quot.lift",
            idx.get_path(view, &["Quot", "lift"]),
        ),
        (
            QuotKind::Ind,
            "Quot.ind",
            idx.get_path(view, &["Quot", "ind"]),
        ),
    ];
    let has_any_quot = q_slots.iter().any(|(_, _, s)| s.is_some());
    if !any_present(view, idx, &[&["Eq"], &["Eq", "refl"]])
        && eq_rec_decl.is_none()
        && !has_any_quot
    {
        return Ok(None);
    }

    let (eq_n, eq_d) = idx.require_path(view, &["Eq"], "Eq/Quot family")?;
    let (refl_n, refl_d) = idx.require_path(view, &["Eq", "refl"], "Eq")?;
    check_ind_spec(
        view,
        pool,
        eq_d,
        &IndSpec::of(eq_n, "Eq", (1, 2, 1), &[refl_n], None),
    )?;
    let (refl_decl, _) = check_ctor_spec(
        view,
        pool,
        refl_d,
        &CtorSpec::of(refl_n, eq_n, "Eq.refl", (1, 2, 0, 0), None),
    )?;
    if refl_decl.level_params != eq_d.level_params
        || !view.name_matches_str_path(refl_n, &["Eq", "refl"])
    {
        return Err(pin_err(
            "`Eq.refl` constructor metadata does not match canonical Eq.refl",
        ));
    }

    if let Some((_, eq_rec_d)) = eq_rec_decl {
        let motive = P::pis(
            [
                P::bv(1),
                P::cp(eq_n, 1).apps([P::bv(2), P::bv(1), P::bv(0)]),
            ],
            P::sort_p(0),
        );
        let refl_minor = P::bv(0).apps([P::bv(1), P::cp(refl_n, 1).apps([P::bv(2), P::bv(1)])]);
        let eq_rec_ty = P::pis(
            [
                P::sort_p(1),
                P::bv(0),
                motive.clone(),
                refl_minor.clone(),
                P::bv(3),
                P::cp(eq_n, 1).apps([P::bv(4), P::bv(3), P::bv(0)]),
            ],
            P::bv(3).apps([P::bv(1), P::bv(0)]),
        );
        let rhs = P::lams([P::sort_p(1), P::bv(0), motive, refl_minor], P::bv(0));
        let rules = [(refl_n, 0, Some(rhs))];
        check_rec_spec(
            view,
            pool,
            eq_rec_d,
            &RecSpec::of(
                eq_n,
                "Eq.rec",
                true,
                (2, true, 2, 1, 1),
                &rules,
                Some(eq_rec_ty),
            ),
        )?;
    }

    view.with_eval(|mut ev| -> Result<(), KernelError> {
        ev.check_quotient_eq()
            .map_err(|e| pin_err(format!("`Eq` failed pin check: {}", e.detail)))?;
        if !has_any_quot {
            return Ok(());
        }
        for (expected_kind, label, slot) in q_slots {
            let Some((name, decl)) = slot else { continue };
            let AuditDeclKind::Quot(kind) = decl.kind else {
                return Err(pin_err(format!(
                    "`{label}` must be a `Decl::Quot` ({expected_kind:?})"
                )));
            };
            if kind != expected_kind {
                return Err(pin_err(format!(
                    "`{label}` has wrong QuotKind {kind:?}, expected {expected_kind:?}"
                )));
            }
            if (0..decl.level_params.len())
                .any(|i| decl.level_params[i + 1..].contains(&decl.level_params[i]))
            {
                return Err(pin_err(format!(
                    "`{label}` has duplicate universe parameters"
                )));
            }
            ev.check_quot_decl(name, kind, label)
                .map_err(|e| pin_err(e.detail))?;
        }
        Ok(())
    })?;
    Ok(Some(eq_n))
}

pub(crate) fn check_type_annotations(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(), KernelError> {
    for (name, extra_arg) in [
        ("outParam", false),
        ("semiOutParam", false),
        ("optParam", true),
        ("autoParam", true),
    ] {
        let Some((_, decl)) = idx.get_path(view, &[name]) else {
            continue;
        };
        let AuditDeclKind::Def { rhs: val } = decl.kind else {
            return Err(pin_err(format!("`{name}` must be a safe definition")));
        };
        if decl.level_params.len() != 1 {
            return Err(pin_err(format!(
                "`{name}` must be a safe definition with 1 universe parameter"
            )));
        }
        let (ty_pat, val_pat) = if extra_arg {
            (
                P::pis([P::sort_p(0), P::any()], P::sort_p(0)),
                P::lams([P::sort_p(0), P::any()], P::bv(1)),
            )
        } else {
            (
                P::pi(P::sort_p(0), P::sort_p(0)),
                P::lams([P::sort_p(0)], P::bv(0)),
            )
        };
        if !match_ty_pat(view, pool, decl.level_params, decl.ty, &ty_pat)
            || !match_ty_pat(view, pool, decl.level_params, val, &val_pat)
        {
            return Err(pin_err(format!(
                "`{name}` must be a canonical identity type annotation"
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_nat_le_canonical(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    nat_n: NameId,
    succ_n: NameId,
) -> Result<NameId, KernelError> {
    let (le_n, le_d) = idx.require_path(view, &["Nat", "le"], "Nat.le")?;
    let (refl_n, refl_d) = idx.require_path(view, &["Nat", "le", "refl"], "Nat.le")?;
    let (step_n, step_d) = idx.require_path(view, &["Nat", "le", "step"], "Nat.le")?;
    let ctors = [
        (
            refl_d,
            CtorSpec::of(
                refl_n,
                le_n,
                "Nat.le.refl",
                (0, 1, 0, 0),
                Some(P::pi(P::c0(nat_n), P::c0(le_n).apps([P::bv(0), P::bv(0)]))),
            ),
        ),
        (
            step_d,
            CtorSpec::of(
                step_n,
                le_n,
                "Nat.le.step",
                (0, 1, 2, 1),
                Some(P::pis(
                    [
                        P::c0(nat_n),
                        P::c0(nat_n),
                        P::c0(le_n).apps([P::bv(1), P::bv(0)]),
                    ],
                    P::c0(le_n).apps([P::bv(2), P::c0(succ_n).app(P::bv(1))]),
                )),
            ),
        ),
    ];
    let ind = IndSpec::of(
        le_n,
        "Nat.le",
        (0, 1, 1),
        &[refl_n, step_n],
        Some(P::pis([P::c0(nat_n), P::c0(nat_n)], P::prop())),
    )
    .rec(true)
    .reflexive(false);
    check_family(view, pool, (le_d, ind), &ctors, None)?;
    Ok(le_n)
}

pub(crate) fn check_or_and_canonical(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
) -> Result<(NameId, NameId), KernelError> {
    let (or_n, or_d) = idx.require_path(view, &["Or"], "Char")?;
    let (inl_n, inl_d) = idx.require_path(view, &["Or", "inl"], "Or")?;
    let (inr_n, inr_d) = idx.require_path(view, &["Or", "inr"], "Or")?;
    let prop2_prop = P::pis([P::prop(), P::prop()], P::prop());
    let or_ctors = [
        (
            inl_d,
            CtorSpec::of(
                inl_n,
                or_n,
                "Or.inl",
                (0, 2, 1, 0),
                Some(P::pis(
                    [P::prop(), P::prop(), P::bv(1)],
                    P::c0(or_n).apps([P::bv(2), P::bv(1)]),
                )),
            ),
        ),
        (
            inr_d,
            CtorSpec::of(
                inr_n,
                or_n,
                "Or.inr",
                (0, 2, 1, 1),
                Some(P::pis(
                    [P::prop(), P::prop(), P::bv(0)],
                    P::c0(or_n).apps([P::bv(2), P::bv(1)]),
                )),
            ),
        ),
    ];
    check_family(
        view,
        pool,
        (
            or_d,
            IndSpec::of(
                or_n,
                "Or",
                (0, 2, 0),
                &[inl_n, inr_n],
                Some(prop2_prop.clone()),
            ),
        ),
        &or_ctors,
        None,
    )?;

    let (and_n, and_d) = idx.require_path(view, &["And"], "Char")?;
    let (intro_n, intro_d) = idx.require_path(view, &["And", "intro"], "And")?;
    let and_ctor = [(
        intro_d,
        CtorSpec::of(
            intro_n,
            and_n,
            "And.intro",
            (0, 2, 2, 0),
            Some(P::pis(
                [P::prop(), P::prop(), P::bv(1), P::bv(1)],
                P::c0(and_n).apps([P::bv(3), P::bv(2)]),
            )),
        ),
    )];
    check_family(
        view,
        pool,
        (
            and_d,
            IndSpec::of(and_n, "And", (0, 2, 0), &[intro_n], Some(prop2_prop)),
        ),
        &and_ctor,
        None,
    )?;
    Ok((or_n, and_n))
}

pub(crate) fn check_fin_canonical(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    nat_le_n: NameId,
) -> Result<NameId, KernelError> {
    let (fin_n, fin_d) = idx.require_path(view, &["Fin"], "Fin")?;
    let (mk_n, mk_d) = idx.require_path(view, &["Fin", "mk"], "Fin")?;
    let ind = IndSpec::of(
        fin_n,
        "Fin",
        (0, 1, 0),
        &[mk_n],
        Some(P::pi(P::c0(nat.nat), P::type0())),
    )
    .rec(false)
    .reflexive(false);
    check_family(
        view,
        pool,
        (fin_d, ind),
        &[(
            mk_d,
            CtorSpec::of(mk_n, fin_n, "Fin.mk", (0, 1, 2, 0), None),
        )],
        None,
    )?;

    let nat_c = tc.mk_const(nat.nat, &[]);
    let c_ty_v = tc.eval_expr(mk_d.ty)?;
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
        let exp_lt = tc.call(nat_le_n, &[succ_v, vn]);
        let exp_ret = tc.call(fin_n, &[vn]);
        Ok(tc.is_prop_type(d_lt) && tc.eq_ok(d_lt, exp_lt) && tc.eq_ok(ret_v, exp_ret))
    })()?;
    if !ok {
        return Err(pin_err(
            "`Fin.mk` fields do not match `(val : Nat) -> (isLt : val < n) -> Fin n`",
        ));
    }
    Ok(fin_n)
}

pub(crate) fn check_bitvec_canonical(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    pow_n: NameId,
    fin_n: NameId,
) -> Result<NameId, KernelError> {
    let (bv_n, bv_d) = idx.require_path(view, &["BitVec"], "BitVec")?;
    let (of_fin_n, of_fin_d) = idx.require_path(view, &["BitVec", "ofFin"], "BitVec")?;
    let ind = IndSpec::of(
        bv_n,
        "BitVec",
        (0, 1, 0),
        &[of_fin_n],
        Some(P::pi(P::c0(nat.nat), P::type0())),
    )
    .rec(false)
    .reflexive(false);
    check_family(
        view,
        pool,
        (bv_d, ind),
        &[(
            of_fin_d,
            CtorSpec::of(of_fin_n, bv_n, "BitVec.ofFin", (0, 1, 1, 0), None),
        )],
        None,
    )?;

    let nat_c = tc.mk_const(nat.nat, &[]);
    let two_c = tc.mk_nat_u64(2);
    let c_ty_v = tc.eval_expr(of_fin_d.ty)?;
    let ok = (|| -> Result<bool, KernelError> {
        let Some((vw, r1)) = tc.peel_pi_eq(c_ty_v, nat_c)? else {
            return Ok(false);
        };
        let Some((d_fin, _, ret_v)) = tc.peel_pi_any(r1)? else {
            return Ok(false);
        };
        let two_pow_w = tc.call(pow_n, &[two_c, vw]);
        let exp_fin = tc.call(fin_n, &[two_pow_w]);
        let exp_ret = tc.call(bv_n, &[vw]);
        Ok(tc.eq_ok(d_fin, exp_fin) && tc.eq_ok(ret_v, exp_ret))
    })()?;
    if !ok {
        return Err(pin_err(
            "`BitVec.ofFin` must have canonical signature `(w : Nat) -> Fin (2 ^ w) -> BitVec w`",
        ));
    }
    Ok(bv_n)
}
