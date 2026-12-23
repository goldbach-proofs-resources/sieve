//! Declarative structural specification engine (`LvlPat`, `TyPat`, `IndSpec`, `CtorSpec`, `RecSpec`)
//! for canonical Lean 4 inductive, constructor, and recursor signatures directly over
//! [`AuditProgramView`].

use flk_ir::types::{KernelError, LevelId, NameId};
use flk_kernel::audit_support::{
    AuditCtor, AuditDecl, AuditDeclKind, AuditExpr, AuditExprKind, AuditProgramView,
};

use crate::pin_err;
use crate::subset::LevelPool;

#[derive(Clone, Copy, Debug)]
pub(crate) enum LvlPat {
    Zero,
    One,
    Param(usize),
    ParamSucc(usize),
}

#[derive(Clone, Debug)]
pub(crate) enum TyPat {
    Any,
    Sort(LvlPat),
    BVar(u32),
    Const(NameId, Vec<LvlPat>),
    App(Box<TyPat>, Box<TyPat>),
    Pi(Box<TyPat>, Box<TyPat>),
    Lam(Box<TyPat>, Box<TyPat>),
}

pub(crate) fn pat_any() -> TyPat {
    TyPat::Any
}

pub(crate) fn pat_prop() -> TyPat {
    TyPat::Sort(LvlPat::Zero)
}

pub(crate) fn pat_type0() -> TyPat {
    TyPat::Sort(LvlPat::One)
}

pub(crate) fn pat_sort_p(i: usize) -> TyPat {
    TyPat::Sort(LvlPat::Param(i))
}

pub(crate) fn pat_type_p(i: usize) -> TyPat {
    TyPat::Sort(LvlPat::ParamSucc(i))
}

pub(crate) fn pat_bv(idx: u32) -> TyPat {
    TyPat::BVar(idx)
}

pub(crate) fn pat_c0(name: NameId) -> TyPat {
    TyPat::Const(name, Vec::new())
}

pub(crate) fn pat_cp(name: NameId, lp_idx: usize) -> TyPat {
    TyPat::Const(name, vec![LvlPat::Param(lp_idx)])
}

pub(crate) fn pat_cz(name: NameId) -> TyPat {
    TyPat::Const(name, vec![LvlPat::Zero])
}

pub(crate) fn pat_app(f: TyPat, a: TyPat) -> TyPat {
    TyPat::App(Box::new(f), Box::new(a))
}

pub(crate) fn pat_apps(mut f: TyPat, args: Vec<TyPat>) -> TyPat {
    for a in args {
        f = pat_app(f, a);
    }
    f
}

pub(crate) fn pat_pi(dom: TyPat, body: TyPat) -> TyPat {
    TyPat::Pi(Box::new(dom), Box::new(body))
}

pub(crate) fn pat_pis(doms: Vec<TyPat>, mut ret: TyPat) -> TyPat {
    for d in doms.into_iter().rev() {
        ret = pat_pi(d, ret);
    }
    ret
}

pub(crate) fn pat_lams(doms: Vec<TyPat>, mut body: TyPat) -> TyPat {
    for d in doms.into_iter().rev() {
        body = TyPat::Lam(Box::new(d), Box::new(body));
    }
    body
}

pub(crate) fn expect_lam(
    view: &AuditProgramView<'_>,
    e: AuditExpr,
) -> Option<(AuditExpr, AuditExpr)> {
    match view.expr_kind(e)? {
        AuditExprKind::Lam(a, b) => Some((a, b)),
        AuditExprKind::Sort(_)
        | AuditExprKind::BVar(_)
        | AuditExprKind::Const { .. }
        | AuditExprKind::App(_, _)
        | AuditExprKind::Pi(_, _)
        | AuditExprKind::Other => None,
    }
}

pub(crate) fn expect_app(
    view: &AuditProgramView<'_>,
    e: AuditExpr,
) -> Option<(AuditExpr, AuditExpr)> {
    match view.expr_kind(e)? {
        AuditExprKind::App(a, b) => Some((a, b)),
        AuditExprKind::Sort(_)
        | AuditExprKind::BVar(_)
        | AuditExprKind::Const { .. }
        | AuditExprKind::Pi(_, _)
        | AuditExprKind::Lam(_, _)
        | AuditExprKind::Other => None,
    }
}

pub(crate) fn is_const_no_levels(view: &AuditProgramView<'_>, e: AuditExpr, name: NameId) -> bool {
    matches!(
        view.expr_kind(e),
        Some(AuditExprKind::Const { name: n, levels }) if n == name && levels.is_empty()
    )
}

fn match_lvl_pat(pool: &mut LevelPool<'_>, lps: &[u32], l: LevelId, pat: LvlPat) -> bool {
    let Some(lu) = pool.eval_level(l) else {
        return false;
    };
    let expected = match pat {
        LvlPat::Zero => 0,
        LvlPat::One => pool.levels.succ(0),
        LvlPat::Param(i) => {
            let Some(&p) = lps.get(i) else {
                return false;
            };
            pool.levels.param(p)
        }
        LvlPat::ParamSucc(i) => {
            let Some(&p) = lps.get(i) else {
                return false;
            };
            let pu = pool.levels.param(p);
            pool.levels.succ(pu)
        }
    };
    pool.levels.is_eq(lu, expected).unwrap_or(false)
}

pub(crate) fn match_ty_pat(
    view: &AuditProgramView<'_>,
    pool: &mut LevelPool<'_>,
    lps: &[u32],
    e: AuditExpr,
    pat: &TyPat,
) -> bool {
    let Some(kind) = view.expr_kind(e) else {
        return false;
    };
    match pat {
        TyPat::Any => true,
        TyPat::Sort(lp) => {
            matches!(kind, AuditExprKind::Sort(l) if match_lvl_pat(pool, lps, l, *lp))
        }
        TyPat::BVar(idx) => matches!(kind, AuditExprKind::BVar(b) if b == *idx),
        TyPat::Const(name, lvls) => {
            let AuditExprKind::Const { name: n, levels } = kind else {
                return false;
            };
            if n != *name || levels.len() != lvls.len() {
                return false;
            }
            levels
                .iter()
                .zip(lvls.iter())
                .all(|(&l, &p)| match_lvl_pat(pool, lps, LevelId(l), p))
        }
        TyPat::App(f, a) => {
            let AuditExprKind::App(fa, fb) = kind else {
                return false;
            };
            match_ty_pat(view, pool, lps, fa, f) && match_ty_pat(view, pool, lps, fb, a)
        }
        TyPat::Pi(d, b) => {
            let AuditExprKind::Pi(da, db) = kind else {
                return false;
            };
            match_ty_pat(view, pool, lps, da, d) && match_ty_pat(view, pool, lps, db, b)
        }
        TyPat::Lam(d, b) => {
            let AuditExprKind::Lam(da, db) = kind else {
                return false;
            };
            match_ty_pat(view, pool, lps, da, d) && match_ty_pat(view, pool, lps, db, b)
        }
    }
}

pub(crate) struct IndSpec<'a> {
    pub name: NameId,
    pub label: &'a str,
    pub level_params: usize,
    pub num_params: u32,
    pub num_indices: u32,
    pub is_rec: Option<bool>,
    pub is_reflexive: Option<bool>,
    pub ctors: &'a [NameId],
    pub ty: Option<TyPat>,
}

impl<'a> IndSpec<'a> {
    pub(crate) fn new(
        name: NameId,
        label: &'a str,
        level_params: usize,
        num_params: u32,
        num_indices: u32,
        ctors: &'a [NameId],
        ty: Option<TyPat>,
    ) -> Self {
        Self {
            name,
            label,
            level_params,
            num_params,
            num_indices,
            is_rec: None,
            is_reflexive: None,
            ctors,
            ty,
        }
    }

    pub(crate) fn struct0(name: NameId, label: &'a str, ctors: &'a [NameId]) -> Self {
        Self::new(name, label, 0, 0, 0, ctors, Some(pat_type0()))
            .rec(false)
            .reflexive(false)
    }

    pub(crate) fn rec(mut self, v: bool) -> Self {
        self.is_rec = Some(v);
        self
    }

    pub(crate) fn reflexive(mut self, v: bool) -> Self {
        self.is_reflexive = Some(v);
        self
    }
}

pub(crate) struct CtorSpec<'a> {
    pub name: NameId,
    pub ind: NameId,
    pub label: &'a str,
    pub level_params: usize,
    pub num_params: u32,
    pub num_fields: u32,
    pub cidx: u32,
    pub ty: Option<TyPat>,
}

impl<'a> CtorSpec<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        name: NameId,
        ind: NameId,
        label: &'a str,
        level_params: usize,
        num_params: u32,
        num_fields: u32,
        cidx: u32,
        ty: Option<TyPat>,
    ) -> Self {
        Self {
            name,
            ind,
            label,
            level_params,
            num_params,
            num_fields,
            cidx,
            ty,
        }
    }
}

pub(crate) struct RecSpec<'a> {
    pub ind: NameId,
    pub label: &'a str,
    pub k: bool,
    pub level_params: usize,
    pub distinct_level_params: bool,
    pub num_params: u32,
    pub num_indices: u32,
    pub num_motives: u32,
    pub rules: &'a [(NameId, u32, Option<TyPat>)],
    pub ty: Option<TyPat>,
}

pub(crate) fn check_ind_spec(
    view: &AuditProgramView<'_>,
    pool: &mut LevelPool<'_>,
    decl: AuditDecl<'_>,
    spec: &IndSpec<'_>,
) -> Result<(), KernelError> {
    let AuditDeclKind::Ind(ind) = decl.kind else {
        return Err(pin_err(format!(
            "`{}` must be an inductive type",
            spec.label
        )));
    };
    let ctors_ok = ind.ctors.len() == spec.ctors.len()
        && ind
            .ctors
            .iter()
            .zip(spec.ctors.iter())
            .all(|(&got, exp)| got == exp.0);
    let meta_ok = decl.level_params.len() == spec.level_params
        && ind.num_params == spec.num_params
        && ind.num_indices == spec.num_indices
        && ind.num_nested == 0
        && spec.is_rec.is_none_or(|r| ind.is_rec == r)
        && spec.is_reflexive.is_none_or(|r| ind.is_reflexive == r)
        && ind.all == [spec.name.0]
        && ctors_ok;
    if !meta_ok {
        return Err(pin_err(format!(
            "`{}` inductive metadata does not match canonical specification",
            spec.label
        )));
    }
    if let Some(pat) = &spec.ty {
        if !match_ty_pat(view, pool, decl.level_params, decl.ty, pat) {
            return Err(pin_err(format!(
                "`{}` type does not match canonical signature",
                spec.label
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_ctor_spec<'a>(
    view: &AuditProgramView<'_>,
    pool: &mut LevelPool<'_>,
    decl: AuditDecl<'a>,
    spec: &CtorSpec<'_>,
) -> Result<(AuditDecl<'a>, AuditCtor), KernelError> {
    let AuditDeclKind::Ctor(c) = decl.kind else {
        return Err(pin_err(format!("`{}` must be a constructor", spec.label)));
    };
    let meta_ok = decl.name == spec.name
        && c.induct == spec.ind
        && decl.level_params.len() == spec.level_params
        && c.num_params == spec.num_params
        && c.num_fields == spec.num_fields
        && c.cidx == spec.cidx;
    if !meta_ok {
        return Err(pin_err(format!(
            "`{}` constructor metadata does not match canonical specification",
            spec.label
        )));
    }
    if let Some(pat) = &spec.ty {
        if !match_ty_pat(view, pool, decl.level_params, decl.ty, pat) {
            return Err(pin_err(format!(
                "`{}` type does not match canonical signature",
                spec.label
            )));
        }
    }
    Ok((decl, c))
}

pub(crate) fn check_rec_spec(
    view: &AuditProgramView<'_>,
    pool: &mut LevelPool<'_>,
    decl: AuditDecl<'_>,
    spec: &RecSpec<'_>,
) -> Result<(), KernelError> {
    let AuditDeclKind::Rec(r) = decl.kind else {
        return Err(pin_err(format!("`{}` must be a recursor", spec.label)));
    };
    let lps_distinct = !spec.distinct_level_params
        || (0..decl.level_params.len())
            .all(|i| !decl.level_params[i + 1..].contains(&decl.level_params[i]));
    let rules_meta_ok = r.rule_count() == spec.rules.len()
        && r.rules_iter()
            .zip(spec.rules.iter())
            .all(|(got, (ctor, nfields, _))| got.ctor == *ctor && got.nfields == *nfields);
    let meta_ok = r.k == spec.k
        && decl.level_params.len() == spec.level_params
        && lps_distinct
        && r.num_params == spec.num_params
        && r.num_indices == spec.num_indices
        && r.num_motives == spec.num_motives
        && r.num_minors as usize == spec.rules.len()
        && r.all == [spec.ind.0]
        && rules_meta_ok;
    if !meta_ok {
        return Err(pin_err(format!(
            "`{}` recursor metadata does not match canonical specification",
            spec.label
        )));
    }
    if let Some(pat) = &spec.ty {
        if !match_ty_pat(view, pool, decl.level_params, decl.ty, pat) {
            return Err(pin_err(format!(
                "`{}` type does not match canonical eliminator signature",
                spec.label
            )));
        }
    }
    for (rule, (_, _, rhs_pat)) in r.rules_iter().zip(spec.rules.iter()) {
        if let Some(pat) = rhs_pat {
            if !match_ty_pat(view, pool, decl.level_params, rule.rhs, pat) {
                return Err(pin_err(format!(
                    "`{}` recursor rule RHS does not match canonical specification",
                    spec.label
                )));
            }
        }
    }
    Ok(())
}
