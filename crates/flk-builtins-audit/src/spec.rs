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

impl TyPat {
    pub(crate) fn any() -> Self {
        Self::Any
    }
    pub(crate) fn prop() -> Self {
        Self::Sort(LvlPat::Zero)
    }
    pub(crate) fn type0() -> Self {
        Self::Sort(LvlPat::One)
    }
    pub(crate) fn sort_p(i: usize) -> Self {
        Self::Sort(LvlPat::Param(i))
    }
    pub(crate) fn type_p(i: usize) -> Self {
        Self::Sort(LvlPat::ParamSucc(i))
    }
    pub(crate) fn bv(idx: u32) -> Self {
        Self::BVar(idx)
    }
    pub(crate) fn c0(name: NameId) -> Self {
        Self::Const(name, Vec::new())
    }
    pub(crate) fn cp(name: NameId, lp: usize) -> Self {
        Self::Const(name, vec![LvlPat::Param(lp)])
    }
    pub(crate) fn cz(name: NameId) -> Self {
        Self::Const(name, vec![LvlPat::Zero])
    }
    pub(crate) fn app(self, a: Self) -> Self {
        Self::App(Box::new(self), Box::new(a))
    }
    pub(crate) fn apps(mut self, args: impl IntoIterator<Item = Self>) -> Self {
        for a in args {
            self = self.app(a);
        }
        self
    }
    pub(crate) fn pi(d: Self, b: Self) -> Self {
        Self::Pi(Box::new(d), Box::new(b))
    }
    pub(crate) fn pis(doms: impl IntoIterator<Item = Self>, ret: Self) -> Self {
        let ds: Vec<_> = doms.into_iter().collect();
        ds.into_iter().rev().fold(ret, |acc, d| Self::pi(d, acc))
    }
    pub(crate) fn lams(doms: impl IntoIterator<Item = Self>, body: Self) -> Self {
        let ds: Vec<_> = doms.into_iter().collect();
        ds.into_iter()
            .rev()
            .fold(body, |acc, d| Self::Lam(Box::new(d), Box::new(acc)))
    }
}

fn match_lvl_pat(pool: &mut LevelPool<'_>, lps: &[u32], l: LevelId, pat: LvlPat) -> bool {
    let Some(lu) = pool.eval_level(l) else {
        return false;
    };
    let expected = match pat {
        LvlPat::Zero => 0,
        LvlPat::One => pool.levels.succ(0),
        LvlPat::Param(i) => match lps.get(i) {
            Some(&p) => pool.levels.param(p),
            None => return false,
        },
        LvlPat::ParamSucc(i) => match lps.get(i) {
            Some(&p) => {
                let pu = pool.levels.param(p);
                pool.levels.succ(pu)
            }
            None => return false,
        },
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
            matches!(kind, AuditExprKind::Const { name: n, levels }
                if n == *name
                    && levels.len() == lvls.len()
                    && levels.iter().zip(lvls).all(|(&l, &p)| match_lvl_pat(pool, lps, LevelId(l), p)))
        }
        TyPat::App(f, a) => matches!(kind, AuditExprKind::App(fa, fb)
            if match_ty_pat(view, pool, lps, fa, f) && match_ty_pat(view, pool, lps, fb, a)),
        TyPat::Pi(d, b) => matches!(kind, AuditExprKind::Pi(da, db)
            if match_ty_pat(view, pool, lps, da, d) && match_ty_pat(view, pool, lps, db, b)),
        TyPat::Lam(d, b) => matches!(kind, AuditExprKind::Lam(da, db)
            if match_ty_pat(view, pool, lps, da, d) && match_ty_pat(view, pool, lps, db, b)),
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
    pub ctors: Vec<NameId>,
    pub ty: Option<TyPat>,
}

impl<'a> IndSpec<'a> {
    pub(crate) fn of(
        name: NameId,
        label: &'a str,
        arity: (usize, u32, u32),
        ctors: &[NameId],
        ty: Option<TyPat>,
    ) -> Self {
        Self {
            name,
            label,
            level_params: arity.0,
            num_params: arity.1,
            num_indices: arity.2,
            is_rec: None,
            is_reflexive: None,
            ctors: ctors.to_vec(),
            ty,
        }
    }

    pub(crate) fn struct0(name: NameId, label: &'a str, ctors: &'a [NameId]) -> Self {
        Self::of(name, label, (0, 0, 0), ctors, Some(TyPat::type0()))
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
    pub(crate) fn of(
        name: NameId,
        ind: NameId,
        label: &'a str,
        shape: (usize, u32, u32, u32),
        ty: Option<TyPat>,
    ) -> Self {
        Self {
            name,
            ind,
            label,
            level_params: shape.0,
            num_params: shape.1,
            num_fields: shape.2,
            cidx: shape.3,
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

impl<'a> RecSpec<'a> {
    pub(crate) fn of(
        ind: NameId,
        label: &'a str,
        k: bool,
        shape: (usize, bool, u32, u32, u32),
        rules: &'a [(NameId, u32, Option<TyPat>)],
        ty: Option<TyPat>,
    ) -> Self {
        Self {
            ind,
            label,
            k,
            level_params: shape.0,
            distinct_level_params: shape.1,
            num_params: shape.2,
            num_indices: shape.3,
            num_motives: shape.4,
            rules,
            ty,
        }
    }
}

pub(crate) fn check_family(
    view: &AuditProgramView<'_>,
    pool: &mut LevelPool<'_>,
    ind: (AuditDecl<'_>, IndSpec<'_>),
    ctors: &[(AuditDecl<'_>, CtorSpec<'_>)],
    rec: Option<(AuditDecl<'_>, RecSpec<'_>)>,
) -> Result<(), KernelError> {
    check_ind_spec(view, pool, ind.0, &ind.1)?;
    for (decl, spec) in ctors {
        check_ctor_spec(view, pool, *decl, spec)?;
    }
    if let Some((decl, spec)) = rec {
        check_rec_spec(view, pool, decl, &spec)?;
    }
    Ok(())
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
        && ind.ctors.iter().zip(&spec.ctors).all(|(&g, e)| g == e.0);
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
    let rules_ok = r.rule_count() == spec.rules.len()
        && r.rules_iter()
            .zip(spec.rules)
            .all(|(g, (c, nf, _))| g.ctor == *c && g.nfields == *nf);
    let meta_ok = r.k == spec.k
        && decl.level_params.len() == spec.level_params
        && lps_distinct
        && r.num_params == spec.num_params
        && r.num_indices == spec.num_indices
        && r.num_motives == spec.num_motives
        && r.num_minors as usize == spec.rules.len()
        && r.all == [spec.ind.0]
        && rules_ok;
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
    for (rule, (_, _, rhs_pat)) in r.rules_iter().zip(spec.rules) {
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
