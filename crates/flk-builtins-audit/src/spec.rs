//! Declarative structural specification engine (`LvlPat`, `TyPat`, `IndSpec`, `CtorSpec`, `RecSpec`)
//! for canonical Lean 4 inductive, constructor, and recursor signatures.

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{Decl, ExprId, ExprTag, KernelError, LevelId, NameId};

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

pub(crate) fn strip_mdata(arena: &GlobalArena, mut e: ExprId) -> ExprId {
    let limit = arena.expr_hot.len().saturating_add(1);
    for _ in 0..limit {
        match arena.expr_hot.get(e.0 as usize) {
            Some(hot) if hot.tag == ExprTag::MData => e = ExprId(hot.a),
            _ => break,
        }
    }
    e
}

pub(crate) fn expect_lam(arena: &GlobalArena, e: ExprId) -> Option<(ExprId, ExprId)> {
    let hot = arena.expr_hot.get(strip_mdata(arena, e).0 as usize)?;
    (hot.tag == ExprTag::Lam).then_some((ExprId(hot.a), ExprId(hot.b)))
}

pub(crate) fn expect_app(arena: &GlobalArena, e: ExprId) -> Option<(ExprId, ExprId)> {
    let hot = arena.expr_hot.get(strip_mdata(arena, e).0 as usize)?;
    (hot.tag == ExprTag::App).then_some((ExprId(hot.a), ExprId(hot.b)))
}

pub(crate) fn is_const_no_levels(arena: &GlobalArena, e: ExprId, name: NameId) -> bool {
    arena
        .expr_hot
        .get(strip_mdata(arena, e).0 as usize)
        .is_some_and(|hot| hot.tag == ExprTag::Const && hot.a == name.0 && hot.c == 0)
}

fn match_lvl_pat(pool: &mut LevelPool<'_>, lps: &[NameId], l: LevelId, pat: LvlPat) -> bool {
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
            pool.levels.param(p.0)
        }
        LvlPat::ParamSucc(i) => {
            let Some(&p) = lps.get(i) else {
                return false;
            };
            let pu = pool.levels.param(p.0);
            pool.levels.succ(pu)
        }
    };
    pool.levels.is_eq(lu, expected).unwrap_or(false)
}

pub(crate) fn match_ty_pat(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    lps: &[NameId],
    e: ExprId,
    pat: &TyPat,
) -> bool {
    let clean = strip_mdata(arena, e);
    let Some(hot) = arena.expr_hot.get(clean.0 as usize) else {
        return false;
    };
    match pat {
        TyPat::Any => true,
        TyPat::Sort(lp) => {
            hot.tag == ExprTag::Sort && match_lvl_pat(pool, lps, LevelId(hot.a), *lp)
        }
        TyPat::BVar(idx) => hot.tag == ExprTag::BVar && hot.a == *idx,
        TyPat::Const(name, lvls) => {
            if hot.tag != ExprTag::Const || hot.a != name.0 || hot.c as usize != lvls.len() {
                return false;
            }
            if lvls.is_empty() {
                return true;
            }
            let start = hot.b as usize;
            let Some(slice) = arena.cold_levels.get(start..start + lvls.len()) else {
                return false;
            };
            slice
                .iter()
                .zip(lvls.iter())
                .all(|(&l, &p)| match_lvl_pat(pool, lps, l, p))
        }
        TyPat::App(f, a) => {
            hot.tag == ExprTag::App
                && match_ty_pat(arena, pool, lps, ExprId(hot.a), f)
                && match_ty_pat(arena, pool, lps, ExprId(hot.b), a)
        }
        TyPat::Pi(d, b) => {
            hot.tag == ExprTag::ForallE
                && match_ty_pat(arena, pool, lps, ExprId(hot.a), d)
                && match_ty_pat(arena, pool, lps, ExprId(hot.b), b)
        }
        TyPat::Lam(d, b) => {
            hot.tag == ExprTag::Lam
                && match_ty_pat(arena, pool, lps, ExprId(hot.a), d)
                && match_ty_pat(arena, pool, lps, ExprId(hot.b), b)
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
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    decl: &Decl,
    spec: &IndSpec<'_>,
) -> Result<(), KernelError> {
    let Decl::Inductive(ind) = decl else {
        return Err(pin_err(format!(
            "`{}` must be an inductive type",
            spec.label
        )));
    };
    let meta_ok = !ind.is_unsafe
        && ind.level_params.len() == spec.level_params
        && ind.num_params == spec.num_params
        && ind.num_indices == spec.num_indices
        && ind.num_nested == 0
        && spec.is_rec.is_none_or(|r| ind.is_rec == r)
        && spec.is_reflexive.is_none_or(|r| ind.is_reflexive == r)
        && ind.all.as_ref() == [spec.name]
        && ind.ctors.as_ref() == spec.ctors;
    if !meta_ok {
        return Err(pin_err(format!(
            "`{}` inductive metadata does not match canonical specification",
            spec.label
        )));
    }
    if let Some(pat) = &spec.ty {
        if !match_ty_pat(arena, pool, &ind.level_params, ind.ty, pat) {
            return Err(pin_err(format!(
                "`{}` type does not match canonical signature",
                spec.label
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_ctor_spec<'a>(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    decl: &'a Decl,
    spec: &CtorSpec<'_>,
) -> Result<&'a flk_ir::types::ConstructorInfo, KernelError> {
    let Decl::Constructor(c) = decl else {
        return Err(pin_err(format!("`{}` must be a constructor", spec.label)));
    };
    let meta_ok = !c.is_unsafe
        && c.name == spec.name
        && c.indep_ind == spec.ind
        && c.level_params.len() == spec.level_params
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
        if !match_ty_pat(arena, pool, &c.level_params, c.ty, pat) {
            return Err(pin_err(format!(
                "`{}` type does not match canonical signature",
                spec.label
            )));
        }
    }
    Ok(c)
}

pub(crate) fn check_rec_spec(
    arena: &GlobalArena,
    pool: &mut LevelPool<'_>,
    decl: &Decl,
    spec: &RecSpec<'_>,
) -> Result<(), KernelError> {
    let Decl::Recursor(r) = decl else {
        return Err(pin_err(format!("`{}` must be a recursor", spec.label)));
    };
    let lps_distinct = !spec.distinct_level_params
        || (0..r.level_params.len()).all(|i| !r.level_params[i + 1..].contains(&r.level_params[i]));
    let rules_meta_ok = r.rules.len() == spec.rules.len()
        && r.rules
            .iter()
            .zip(spec.rules.iter())
            .all(|(got, (ctor, nfields, _))| got.ctor == *ctor && got.nfields == *nfields);
    let meta_ok = !r.is_unsafe
        && r.k == spec.k
        && r.level_params.len() == spec.level_params
        && lps_distinct
        && r.num_params == spec.num_params
        && r.num_indices == spec.num_indices
        && r.num_motives == spec.num_motives
        && r.num_minors as usize == spec.rules.len()
        && r.all.as_ref() == [spec.ind]
        && rules_meta_ok;
    if !meta_ok {
        return Err(pin_err(format!(
            "`{}` recursor metadata does not match canonical specification",
            spec.label
        )));
    }
    if let Some(pat) = &spec.ty {
        if !match_ty_pat(arena, pool, &r.level_params, r.ty, pat) {
            return Err(pin_err(format!(
                "`{}` type does not match canonical eliminator signature",
                spec.label
            )));
        }
    }
    for (rule, (_, _, rhs_pat)) in r.rules.iter().zip(spec.rules.iter()) {
        if let Some(pat) = rhs_pat {
            if !match_ty_pat(arena, pool, &r.level_params, rule.rhs, pat) {
                return Err(pin_err(format!(
                    "`{}` recursor rule RHS does not match canonical specification",
                    spec.label
                )));
            }
        }
    }
    Ok(())
}
