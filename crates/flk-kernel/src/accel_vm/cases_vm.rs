//! `NAME_FLAG_CASES_CANDIDATE`-gated `EvalChosen` Decision-Tree WHNF Reducer (`CasesVm`)
//! over Two-Tier `WorkerAccelCache` (L1) + `SharedCodeStore` (L2).
//!
//! - Zero cost on the 97% of definitions without `NAME_FLAG_CASES_CANDIDATE` (1 bit test on
//!   already-loaded `name_flags` in `whnf_inner_v`, zero `by_name` or `OnceLock` probes).
//! - Direct L1 `Vec<CasesRule>` slice execution on hot hits (`*.casesOn`, `*.recOn`, `ite`,
//!   `dite`, `cond`, `match_*`), backed by L2 `SharedCodeStore` compile-once sharing across `-j N`.

use super::code_store::SharedCases;
use super::plan_vm::PLAN_CANNOT;
use crate::source::{
    DeclKind, List, Name, ProgramView, SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, LOW_USE_MASK,
    NAME_FLAG_NOT_PROOF, NAME_FLAG_TYPE_IND, OPEN_LEVELS, PARTIAL_BIT, TAG_APP, TAG_BVAR,
    TAG_CONST, TAG_LAM,
};
use crate::telescope::level_list_declared_in;
use crate::{Check, TransparencyMode, Val, NATIVE_DEPTH_LIMIT, V};

pub(crate) const MAX_CASES_ARITY: usize = 32;
pub(crate) const MAX_CASES_RULES: usize = 16;
pub(crate) const HOT_CASES_HITS: u8 = 4;

const BRANCH_PASSTHROUGH_ARG: u8 = 0;
const BRANCH_CONST_ARG: u8 = 1;
const BRANCH_EXPR: u8 = 2;
const BRANCH_EXPR_DROP_IH: u8 = 3;

/// 12-byte compiled `CasesVm` decision-tree header in L1 `WorkerAccelCache`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CasesHeader {
    pub(crate) rule_start: u32,
    pub(crate) ind_name: Name,
    pub(crate) arity: u8,
    pub(crate) major_arg: u8,
    pub(crate) rule_count: u8,
    pub(crate) ind_params: u8,
}

const _: () = assert!(std::mem::size_of::<CasesHeader>() == 12);

/// 12-byte compiled constructor branch descriptor in L1 `WorkerAccelCache`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CasesRule {
    pub(crate) ctor: Name,
    pub(crate) body_e: E,
    pub(crate) fields: u8,
    pub(crate) kind: u8,
    pub(crate) arg_idx: u8,
    pub(crate) body_open_lvls: u8,
}

const _: () = assert!(std::mem::size_of::<CasesRule>() == 12);

#[inline]
pub(crate) fn cases_vm_enabled() -> bool {
    #[cfg(feature = "native-io")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLK_NO_CASES_VM").is_none())
    }
    #[cfg(not(feature = "native-io"))]
    {
        true
    }
}

fn peel_const_call(
    p: &ProgramView<'_>,
    mut cur: E,
    out_args: &mut [E; 32],
) -> Option<(Name, List, usize)> {
    let mut rev = [0u32; 32];
    let mut n = 0usize;
    loop {
        let expr = p.node(cur).expr();
        if expr.tag() == TAG_APP {
            if n >= 32 {
                return None;
            }
            rev[n] = expr.b();
            n += 1;
            cur = expr.a();
        } else if expr.tag() == TAG_CONST {
            for i in 0..n {
                out_args[i] = rev[n - 1 - i];
            }
            return Some((expr.a(), expr.b(), n));
        } else {
            return None;
        }
    }
}

fn match_passthrough_fields(
    p: &ProgramView<'_>,
    mut cur: E,
    arity: usize,
    n_fields: usize,
    extra_ih: usize,
) -> Option<u8> {
    for expected_bv in extra_ih..(extra_ih + n_fields) {
        let expr = p.node(cur).expr();
        if expr.tag() != TAG_APP {
            return None;
        }
        let arg = p.node(expr.b()).expr();
        if arg.tag() != TAG_BVAR || arg.b() as usize != expected_bv {
            return None;
        }
        cur = expr.a();
    }
    let head = p.node(cur).expr();
    let shift = n_fields + extra_ih;
    if head.tag() != TAG_BVAR {
        return None;
    }
    let bv = head.b() as usize;
    if bv < shift || (bv - shift) >= arity {
        return None;
    }
    Some((arity - 1 - (bv - shift)) as u8)
}

fn compile_minor_branch(
    p: &ProgramView<'_>,
    ctor: Name,
    minor_e: E,
    arity: usize,
    n_fields: usize,
    has_ih: bool,
) -> Option<CasesRule> {
    if n_fields > 16 {
        return None;
    }
    let m_expr = p.node(minor_e).expr();
    if !has_ih && m_expr.tag() == TAG_BVAR {
        let bv = m_expr.b() as usize;
        if bv >= arity {
            return None;
        }
        return Some(CasesRule {
            ctor,
            body_e: 0,
            fields: n_fields as u8,
            kind: if n_fields == 0 {
                BRANCH_CONST_ARG
            } else {
                BRANCH_PASSTHROUGH_ARG
            },
            arg_idx: (arity - 1 - bv) as u8,
            body_open_lvls: 0,
        });
    }

    let need_lams = n_fields + usize::from(has_ih);
    let mut cur = minor_e;
    for _ in 0..need_lams {
        let n = p.node(cur).expr();
        if n.tag() != TAG_LAM {
            return None;
        }
        cur = n.b();
    }
    let bslot = p.node(cur);
    let bu = bslot.uses;
    let extra_ih = usize::from(has_ih);
    if has_ih && (bu & 1) != 0 {
        return None;
    }
    let total_env_vars = arity + need_lams;
    if total_env_vars > 30 || (bu & HIGH_USE) != 0 {
        return None;
    }
    let low = bu & LOW_USE_MASK;
    if low != 0 && (u32::BITS - 1 - low.leading_zeros()) as usize >= total_env_vars {
        return None;
    }

    let cexpr = bslot.expr();
    if cexpr.tag() == TAG_BVAR {
        let bv = cexpr.b() as usize;
        if bv >= need_lams && (bv - need_lams) < arity {
            return Some(CasesRule {
                ctor,
                body_e: 0,
                fields: n_fields as u8,
                kind: BRANCH_CONST_ARG,
                arg_idx: (arity - 1 - (bv - need_lams)) as u8,
                body_open_lvls: 0,
            });
        }
    }

    if n_fields > 0 {
        if let Some(arg_idx) = match_passthrough_fields(p, cur, arity, n_fields, extra_ih) {
            return Some(CasesRule {
                ctor,
                body_e: 0,
                fields: n_fields as u8,
                kind: BRANCH_PASSTHROUGH_ARG,
                arg_idx,
                body_open_lvls: 0,
            });
        }
    }

    Some(CasesRule {
        ctor,
        body_e: cur,
        fields: n_fields as u8,
        kind: if has_ih {
            BRANCH_EXPR_DROP_IH
        } else {
            BRANCH_EXPR
        },
        arg_idx: 0,
        body_open_lvls: u8::from((bu & OPEN_LEVELS) != 0),
    })
}

#[cold]
#[inline(never)]
fn build_shared_cases(
    p: &ProgramView<'_>,
    decl_ix: usize,
    rhs: E,
    d_params: List,
) -> Option<SharedCases> {
    let mut body_e = rhs;
    let mut arity = 0usize;
    while arity < MAX_CASES_ARITY {
        let n = p.node(body_e).expr();
        if n.tag() != TAG_LAM {
            break;
        }
        body_e = n.b();
        arity += 1;
    }
    if arity == 0 || arity > MAX_CASES_ARITY {
        return None;
    }
    let d_param_slice = p.decl_lists.get(d_params);

    let mut call_args = [0u32; 32];
    let (head_name, head_lvls, call_argc) = peel_const_call(p, body_e, &mut call_args)?;
    let &head_ix = p.by_name.get(head_name as usize)?;
    if head_ix >= PARTIAL_BIT || (head_ix as usize) >= decl_ix {
        return None;
    }
    let head_d = p.decls[head_ix as usize];
    if p.decl_lists.len_of(head_d.params) != p.lists.len_of(head_lvls)
        || !level_list_declared_in(p, head_lvls, d_param_slice)
    {
        return None;
    }

    let mut rec_args = [0u32; 32];
    let (rec_idx, rec_argc, rec_group) = match head_d.kind {
        DeclKind::Rec(ri) => {
            rec_args[..call_argc].copy_from_slice(&call_args[..call_argc]);
            (ri as usize, call_argc, head_d.group)
        }
        DeclKind::Def { rhs: mid_rhs, .. } => {
            let mut mid_body = mid_rhs;
            for _ in 0..call_argc {
                let mn = p.node(mid_body).expr();
                if mn.tag() != TAG_LAM {
                    return None;
                }
                mid_body = mn.b();
            }
            if p.node(mid_body).tag() == TAG_LAM {
                return None;
            }
            let mut mid_call_args = [0u32; 32];
            let (rec_name, rec_lvls, mid_argc) = peel_const_call(p, mid_body, &mut mid_call_args)?;
            let &rec_ix = p.by_name.get(rec_name as usize)?;
            if rec_ix >= PARTIAL_BIT || rec_ix >= head_ix {
                return None;
            }
            let rec_d = p.decls[rec_ix as usize];
            let DeclKind::Rec(ri) = rec_d.kind else {
                return None;
            };
            let mid_param_slice = p.decl_lists.get(head_d.params);
            if p.decl_lists.len_of(rec_d.params) != p.lists.len_of(rec_lvls)
                || !level_list_declared_in(p, rec_lvls, mid_param_slice)
            {
                return None;
            }
            let r = &p.recs[ri as usize];
            let rec_pos = r.checked_major()?;
            if mid_argc != rec_pos + 1 {
                return None;
            }
            for j in 0..mid_argc {
                let ma = p.node(mid_call_args[j]);
                let me = ma.expr();
                if me.tag() == TAG_BVAR {
                    let bv = me.b() as usize;
                    if bv >= call_argc {
                        return None;
                    }
                    rec_args[j] = call_args[call_argc - 1 - bv];
                } else if (ma.uses & (BVAR_MASK | OPEN_LEVELS)) == 0 && j != rec_pos {
                    rec_args[j] = mid_call_args[j];
                } else {
                    return None;
                }
            }
            (ri as usize, mid_argc, rec_d.group)
        }
        DeclKind::Axiom
        | DeclKind::Thm(_)
        | DeclKind::Opaque(_)
        | DeclKind::Quot(_)
        | DeclKind::Ind(_)
        | DeclKind::Ctor(_) => return None,
    };

    let r = &p.recs[rec_idx];
    let rec_pos = r.checked_major()?;
    if r.k || rec_argc != rec_pos + 1 || r.rules.is_empty() || r.rules.len() > MAX_CASES_RULES {
        return None;
    }

    let major_expr = p.node(rec_args[rec_pos]).expr();
    if major_expr.tag() != TAG_BVAR || (major_expr.b() as usize) >= arity {
        return None;
    }
    let major_arg = (arity - 1 - major_expr.b() as usize) as u8;

    let first_ctor_info = p.ctor(r.rules[0].ctor)?;
    let ind_name = first_ctor_info.induct;
    let &ind_ix = p.by_name.get(ind_name as usize)?;
    if ind_ix >= PARTIAL_BIT
        || (ind_ix as usize) >= decl_ix
        || p.decls[ind_ix as usize].group != rec_group
        || first_ctor_info.params > 64
    {
        return None;
    }
    let n_prefix = (r.params as usize)
        .checked_add(r.motives as usize)?
        .checked_add(r.minors as usize)?;

    let mut rules_buf = [CasesRule::default(); MAX_CASES_RULES];
    for (ri_idx, rule) in r.rules.iter().enumerate() {
        let cinfo = p.ctor(rule.ctor)?;
        if cinfo.induct != ind_name
            || cinfo.params != first_ctor_info.params
            || cinfo.fields != rule.fields
        {
            return None;
        }
        let &c_decl_ix = p.by_name.get(rule.ctor as usize)?;
        if c_decl_ix >= PARTIAL_BIT || (c_decl_ix as usize) >= decl_ix {
            return None;
        }
        if rule.simple_minor == u32::MAX || (rule.simple_minor as usize) >= n_prefix {
            return None;
        }
        let minor_e = rec_args[rule.simple_minor as usize];
        let has_ih = rule.rec_field != u8::MAX;
        rules_buf[ri_idx] =
            compile_minor_branch(p, rule.ctor, minor_e, arity, rule.fields as usize, has_ih)?;
    }

    Some(SharedCases {
        hdr: CasesHeader {
            rule_start: 0,
            ind_name,
            arity: arity as u8,
            major_arg,
            rule_count: r.rules.len() as u8,
            ind_params: first_ctor_info.params as u8,
        },
        rules: rules_buf[..r.rules.len()].into(),
    })
}

impl Check<'_> {
    #[inline(always)]
    fn is_rigid_non_proof_val(&self, v: V) -> bool {
        match self.node(v) {
            Val::Sort(_)
            | Val::Pi(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => true,
            Val::Local(_, ty) => match self.node(ty) {
                Val::Sort(_) => true,
                Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_TYPE_IND) != 0,
                Val::App(f, ..) => matches!(
                    self.node(f),
                    Val::Const(n, _) if (self.p.name_flag(n) & NAME_FLAG_TYPE_IND) != 0
                ),
                Val::Local(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => false,
            },
            Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_NOT_PROOF) != 0,
            Val::Proj(sname, fidx, _) => {
                fidx < 64
                    && self
                        .p
                        .ind(sname)
                        .is_some_and(|ind| (ind.not_proof_fields & (1u64 << fidx)) != 0)
            }
            Val::App(f, ..) => match self.node(f) {
                Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_NOT_PROOF) != 0,
                Val::Proj(sname, fidx, _) => {
                    fidx < 64
                        && self
                            .p
                            .ind(sname)
                            .is_some_and(|ind| (ind.not_proof_fields & (1u64 << fidx)) != 0)
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::App(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => false,
            },
            Val::Lam(..) | Val::Let(..) => false,
        }
    }

    #[cold]
    #[inline(never)]
    fn resolve_cases_l1_miss(&mut self, decl_ix: usize, rhs: E, params: List) -> u16 {
        if decl_ix >= self.h.accel_l1.by_cases.len() {
            let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
            self.h.accel_l1.by_cases.resize(need, 0);
        }
        let sharing = self.p.code_store.is_sharing_enabled();
        if sharing {
            if let Some(shared_opt) = self.p.code_store.get_cases_plan(decl_ix) {
                let local_id = match shared_opt {
                    Some(sc) => self.h.accel_l1.import_shared_cases(sc),
                    None => PLAN_CANNOT,
                };
                self.h.accel_l1.by_cases[decl_ix] = local_id;
                return local_id;
            }
            if !self
                .p
                .code_store
                .bump_or_claim_cases(decl_ix, HOT_CASES_HITS)
            {
                return 0;
            }
        } else {
            if decl_ix >= self.h.accel_l1.cases_hits_local.len() {
                let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
                self.h.accel_l1.cases_hits_local.resize(need, 0);
            }
            let next = self.h.accel_l1.cases_hits_local[decl_ix].saturating_add(1);
            self.h.accel_l1.cases_hits_local[decl_ix] = next;
            if next < HOT_CASES_HITS {
                return 0;
            }
        }
        let built = build_shared_cases(self.p, decl_ix, rhs, params);
        let local_id = if sharing {
            let published = self.p.code_store.publish_cases_plan(decl_ix, built);
            match published.and_then(Option::as_deref) {
                Some(sc) => self.h.accel_l1.import_shared_cases(sc),
                None => PLAN_CANNOT,
            }
        } else {
            match built.as_ref() {
                Some(sc) => self.h.accel_l1.import_shared_cases(sc),
                None => PLAN_CANNOT,
            }
        };
        self.h.accel_l1.by_cases[decl_ix] = local_id;
        local_id
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_cases_expr_branch(
        &mut self,
        rule: CasesRule,
        d_params: List,
        us: List,
        args_start: usize,
        arity: usize,
        fields: &[V],
    ) -> V {
        let drop_ih = usize::from(rule.kind == BRANCH_EXPR_DROP_IH);
        let n_fields = fields.len();
        let total = arity + n_fields + drop_ih;
        let bu = self.p.uses(rule.body_e);
        let need = bu & LOW_USE_MASK;
        let mut env = if rule.body_open_lvls != 0 {
            self.root(d_params, us)
        } else {
            0
        };
        if need != 0 {
            let max_bv = (u32::BITS - 1 - need.leading_zeros()) as usize;
            for bv in (0..=max_bv).rev() {
                if (need & (1u32 << bv)) != 0 {
                    let pos = total - 1 - bv;
                    let slot_v = if pos < arity {
                        self.h.args[args_start + pos]
                    } else if pos < arity + n_fields {
                        fields[pos - arity]
                    } else {
                        1
                    };
                    env = self.push(env, slot_v);
                } else {
                    let p = self.h.env[env as usize].pad;
                    env = if p != 0 { p } else { self.push_pad_miss(env) };
                }
            }
        }
        let expr = self.p.node(rule.body_e).expr();
        if expr.tag() == TAG_BVAR {
            self.slot_v(env, expr.b())
        } else {
            self.eval_loaded_non_bvar_v(rule.body_e, expr, bu, env)
        }
    }

    /// Outlined `CasesVm` WHNF step invoked ONLY when `NAME_FLAG_CASES_CANDIDATE` is set on `head_name`.
    #[inline(never)]
    pub(crate) fn try_cases_vm_step(&mut self, v: V, head_name: Name) -> Option<V> {
        if self.transparency != TransparencyMode::All
            || self.allow_partials
            || self.verify_bypass_v9_caches()
            || self.depth + 2 >= NATIVE_DEPTH_LIMIT
            || !cases_vm_enabled()
        {
            return None;
        }
        let Val::App(head, args_start_u32, args_len_u32) = self.node(v) else {
            return None;
        };
        let Val::Const(_, us) = self.node(head) else {
            return None;
        };
        let &raw_ix = self.p.by_name.get(head_name as usize)?;
        if raw_ix >= self.limit || raw_ix >= PARTIAL_BIT {
            return None;
        }
        let decl_ix = raw_ix as usize;
        let mut cid = self.h.accel_l1.lookup_cases(decl_ix);
        if cid == PLAN_CANNOT {
            return None;
        }
        let d = self.p.decls[decl_ix];
        if cid == 0 {
            let DeclKind::Def { rhs, .. } = d.kind else {
                return None;
            };
            cid = self.resolve_cases_l1_miss(decl_ix, rhs, d.params);
            if cid == 0 || cid == PLAN_CANNOT {
                return None;
            }
        }

        let hdr = self.h.accel_l1.cases_hdrs[cid as usize];
        let arity = hdr.arity as usize;
        let args_len = args_len_u32 as usize;
        if args_len < arity || self.p.decl_lists.len_of(d.params) != self.h.levels.lists.len_of(us)
        {
            return None;
        }
        let args_start = args_start_u32 as usize;
        let item = self.h.args[args_start + hdr.major_arg as usize];

        let mut fields_buf = [0u32; 16];
        let (rule, n_fields): (CasesRule, usize) = if hdr.rule_count == 1
            && !matches!(
                self.node(self.head(item)),
                Val::Const(k, _) if k == self.h.accel_l1.cases_rules[hdr.rule_start as usize].ctor
            )
            && self.structure(hdr.ind_name).is_some()
            && (self.p.v320
                || self
                    .p
                    .get(hdr.ind_name)
                    .is_some_and(|fam| self.p.returns_type(fam.ty)))
        {
            // Exact mirror of Ring 0 `iota_step` fast structure-eta shortcut: avoids
            // normalizing `major` on `Decidable`/`Prod`/`PSigma`/`Fin` and matches Ring 0
            // syntactically (`same_syntax`) without projecting fields eagerly.
            let r0 = self.h.accel_l1.cases_rules[hdr.rule_start as usize];
            let nf = r0.fields as usize;
            if nf > 16
                || self.h.slots.len().saturating_add(nf) >= self.heap_cap
                || self.h.args.len().saturating_add(nf) >= self.heap_cap
            {
                return None;
            }
            self.eq_impure = true;
            self.whnf_used_k = true;
            for (fi, slot) in fields_buf[..nf].iter_mut().enumerate() {
                *slot = self.v_proj(hdr.ind_name, fi as u32, item);
            }
            (r0, nf)
        } else {
            let skip_major_whnf = if self.p.v320 && !self.is_rigid_non_proof_val(item) {
                let ty = self.known_type_v(item);
                if ty == 0 {
                    return Some(0);
                }
                let Some(is_p) = self.prop_opt(ty) else {
                    return Some(0);
                };
                is_p
            } else {
                false
            };

            let major_whnf = if skip_major_whnf {
                item
            } else {
                let m = self.whnf_v(item);
                if m == 0 {
                    return Some(0);
                }
                m
            };

            let (ctor_name, n_fields): (Name, usize) = match self.node(major_whnf) {
                Val::Small(num)
                    if !skip_major_whnf
                        && hdr.ind_name == self.prim.nat
                        && self.prim.nat != 0
                        && self.limit > self.nat_valid_after =>
                {
                    if num == 0 {
                        (self.prim.zero, 0)
                    } else {
                        fields_buf[0] = self.v(Val::Small(num - 1));
                        (self.prim.succ, 1)
                    }
                }
                Val::Big(_) | Val::Str(_) if !skip_major_whnf => {
                    let expanded = match self.expand_literal(major_whnf) {
                        Ok(ev) => ev,
                        Err(err) => return Some(self.fail_v(err)),
                    };
                    match self.node(expanded) {
                        Val::Const(cn, _) if hdr.ind_params == 0 => (cn, 0),
                        Val::App(ch, fs, fl) => {
                            let Val::Const(cn, _) = self.node(ch) else {
                                return None;
                            };
                            let ip = hdr.ind_params as usize;
                            let flen = fl as usize;
                            if flen < ip || flen - ip > 16 {
                                return None;
                            }
                            let nf = flen - ip;
                            fields_buf[..nf].copy_from_slice(
                                &self.h.args[fs as usize + ip..fs as usize + flen],
                            );
                            (cn, nf)
                        }
                        Val::Sort(_)
                        | Val::Local(..)
                        | Val::Const(..)
                        | Val::Pi(..)
                        | Val::Lam(..)
                        | Val::Let(..)
                        | Val::Proj(..)
                        | Val::Small(_)
                        | Val::Big(_)
                        | Val::Str(_)
                        | Val::Bytes(_) => return None,
                    }
                }
                Val::Const(cn, _) => {
                    if hdr.ind_params != 0 {
                        return None;
                    }
                    (cn, 0)
                }
                Val::App(ch, fs, fl) => {
                    let Val::Const(cn, _) = self.node(ch) else {
                        return None;
                    };
                    let ip = hdr.ind_params as usize;
                    let flen = fl as usize;
                    if flen < ip || flen - ip > 16 {
                        return None;
                    }
                    let nf = flen - ip;
                    fields_buf[..nf]
                        .copy_from_slice(&self.h.args[fs as usize + ip..fs as usize + flen]);
                    (cn, nf)
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => return None,
            };

            let rbase = hdr.rule_start as usize;
            let rules = &self.h.accel_l1.cases_rules[rbase..rbase + hdr.rule_count as usize];
            let mut matched: Option<CasesRule> = None;
            for &r in rules {
                if r.ctor == ctor_name {
                    if r.fields as usize != n_fields {
                        return None;
                    }
                    matched = Some(r);
                    break;
                }
            }
            (matched?, n_fields)
        };

        let tail_start = args_start + arity;
        let tail_len = args_len - arity;
        let res = match rule.kind {
            BRANCH_CONST_ARG => {
                let fn_v = self.h.args[args_start + rule.arg_idx as usize];
                self.apply_val_to_span_v(fn_v, tail_start, tail_len)
            }
            BRANCH_PASSTHROUGH_ARG => {
                let fn_v = self.h.args[args_start + rule.arg_idx as usize];
                self.apply_val_to_slice_and_span_v(
                    fn_v,
                    &fields_buf[..n_fields],
                    tail_start,
                    tail_len,
                )
            }
            BRANCH_EXPR | BRANCH_EXPR_DROP_IH => {
                let base_res = self.eval_cases_expr_branch(
                    rule,
                    d.params,
                    us,
                    args_start,
                    arity,
                    &fields_buf[..n_fields],
                );
                if base_res == 0 {
                    0
                } else {
                    self.apply_val_to_span_v(base_res, tail_start, tail_len)
                }
            }
            _ => return None,
        };
        if res != 0 && self.verify_active() {
            if let Err(err) = self.verify_cases_vm_hit(v, res) {
                return Some(self.fail_v(err));
            }
        }
        Some(res)
    }
}
