//! Ring 1 Accept-Only Direct Inductive Recursor Verifier (`quick_ind`, `lojok 58a115e`).
//!
//! For plain single-family non-nested inductive blocks (~99.2% of Mathlib's 7,542 inductive
//! blocks), validates the inductive type, constructors, strict positivity, universe bounds,
//! Lean 4.38 flags, exported recursor type, and exported iota reduction rules **directly on
//! `SrcNode`s** using exact 2-tier de Bruijn shift verification (`Lift(near, by_near, by_far)`),
//! avoiding `Val` recursor/rule synthesis and `same_syntax` `FxHashSet` allocation.
//!
//! Strictly **accept-only**: any mutual/nested block, unfolded index/param alias, uncertified
//! wrapper, mismatch, or fuel exhaustion returns `Ok(false)` and delegates to Ring 0
//! `Check::inductive(g)`, which remains the sole rejection/diagnostic authority.

use crate::locals::merge;
use crate::source::{
    DeclKind, Group, List, Name, ProgramView, SrcNodeExt as _, BVAR_MASK, E, TAG_APP, TAG_BVAR,
    TAG_BYTES, TAG_CONST, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::types::LevelNode;
use crate::{Check, TransparencyMode, Val, R, V};

const MAX_QUICK_PARAMS: usize = 48;
const MAX_QUICK_INDICES: usize = 16;
const MAX_QUICK_CTORS: usize = 64;
const MAX_QUICK_TOTAL_FIELDS: usize = 256;
const MAX_QUICK_TOTAL_CHILDREN: usize = 32;
const MAX_QUICK_TOTAL_RET_INDICES: usize = 128;
const MAX_QUICK_CHILD_BINDERS: usize = 16;
const MAX_QUICK_APP_SPINE: usize = 320;
const QUICK_FUEL: u32 = 300_000;

#[inline]
fn quick_ind_enabled() -> bool {
    #[cfg(feature = "native-io")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLK_NO_QUICK_IND").is_none())
    }
    #[cfg(not(feature = "native-io"))]
    {
        true
    }
}

/// 2-tier order-preserving de Bruijn shift for structural `SrcNode` comparison:
/// - `bv < under`: unchanged (`bv`)
/// - `under <= bv < under + near`: shifted by `by_near` (`bv + by_near`)
/// - `bv >= under + near`: shifted by `by_far` (`bv + by_far`)
#[derive(Clone, Copy, Debug)]
struct Lift {
    near: u32,
    by_near: u32,
    by_far: u32,
}

impl Lift {
    const ID: Self = Self {
        near: 0,
        by_near: 0,
        by_far: 0,
    };

    #[inline(always)]
    fn is_id(self) -> bool {
        self.by_near == 0 && self.by_far == 0
    }

    #[inline(always)]
    fn map_bvar(self, bv: u32, under: u32) -> Option<u32> {
        if bv < under {
            Some(bv)
        } else if bv - under < self.near {
            bv.checked_add(self.by_near)
        } else {
            bv.checked_add(self.by_far)
        }
    }
}

#[derive(Clone, Copy)]
struct ChildSpec {
    field_idx: u16,
    n_binders: u16,
    binders: [E; MAX_QUICK_CHILD_BINDERS],
    indices: [E; MAX_QUICK_INDICES],
}

impl Default for ChildSpec {
    fn default() -> Self {
        Self {
            field_idx: 0,
            n_binders: 0,
            binders: [0; MAX_QUICK_CHILD_BINDERS],
            indices: [0; MAX_QUICK_INDICES],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CtorSpec {
    name: Name,
    fields_start: u16,
    n_fields: u16,
    children_start: u16,
    n_children: u16,
    ret_indices_start: u16,
}

/// True iff source level list `lvls` is literally `[Param(p_0), ..., Param(p_{k-1})]` matching
/// `expected_params` in order.
#[inline]
fn level_list_exact_params(p: &ProgramView<'_>, lvls: List, expected_params: &[u32]) -> bool {
    let slice = p.lists.get(lvls);
    if slice.len() != expected_params.len() {
        return false;
    }
    for (&l, &pname) in slice.iter().zip(expected_params.iter()) {
        if !matches!(p.levels.get(l as usize), Some(&LevelNode::Param(nm)) if nm.0 == pname) {
            return false;
        }
    }
    true
}

/// True iff `e` (or its head when `TAG_APP`) is one of the 4 type-annotation names (`outParam`,
/// `semiOutParam`, `optParam`, `autoParam`), or a redex (`TAG_LAM`/`TAG_LET`) that could reduce
/// to one. Used on recursive child binders where fallback to Ring 0 is cheap.
#[inline]
fn has_type_ann_head(p: &ProgramView<'_>, mut e: E) -> bool {
    for _ in 0..32 {
        let ex = p.node(e).expr();
        match ex.tag() {
            TAG_APP => e = ex.a(),
            TAG_CONST => return p.type_anns.contains(&Some(ex.a())),
            TAG_LAM | TAG_LET => return true,
            _ => return false,
        }
    }
    true
}

/// Conservative syntactic check: returns `Some(false)` ONLY when `ind_name` is guaranteed absent
/// from `root_e` (including inside `TAG_PROJ` struct names and `TAG_LET`s), `Some(true)` if
/// `ind_name` appears as a `TAG_CONST` or `TAG_PROJ`, or `None` on fuel/depth cutoff.
fn src_mentions_ind(
    p: &ProgramView<'_>,
    root_e: E,
    ind_name: Name,
    fuel: &mut u32,
) -> Option<bool> {
    let mut stack = [0u32; 64];
    let mut sp = 1usize;
    stack[0] = root_e;
    while sp > 0 {
        if *fuel == 0 {
            return None;
        }
        *fuel -= 1;
        sp -= 1;
        let e = stack[sp];
        let ex = p.node(e).expr();
        match ex.tag() {
            TAG_CONST => {
                if ex.a() == ind_name {
                    return Some(true);
                }
            }
            TAG_BVAR | TAG_SORT | TAG_NAT | TAG_STR | TAG_BYTES => {}
            TAG_APP | TAG_PI | TAG_LAM => {
                if sp + 2 > stack.len() {
                    return None;
                }
                stack[sp] = ex.b();
                stack[sp + 1] = ex.a();
                sp += 2;
            }
            TAG_PROJ => {
                let (sname, _) = p.projs[ex.a() as usize];
                if sname == ind_name {
                    return Some(true);
                }
                if sp + 1 > stack.len() {
                    return None;
                }
                stack[sp] = ex.b();
                sp += 1;
            }
            TAG_LET => {
                let (ty_e, val_e) = p.lets[ex.a() as usize];
                if sp + 3 > stack.len() {
                    return None;
                }
                stack[sp] = ex.b();
                stack[sp + 1] = val_e;
                stack[sp + 2] = ty_e;
                sp += 3;
            }
            _ => return None,
        }
    }
    Some(false)
}

/// Exact structural alpha-equality `lift(src_e, under) == target_e` directly on `SrcNode`s,
/// bounded by `fuel` and fixed 64-entry stack (zero heap allocation; `false` triggers fallback).
fn lifted_src_eq(
    p: &ProgramView<'_>,
    src_root: E,
    tgt_root: E,
    under_root: u32,
    lift: Lift,
    fuel: &mut u32,
) -> bool {
    if lift.is_id() && src_root == tgt_root {
        return true;
    }
    let mut stack = [(0u32, 0u32, 0u32); 64];
    let mut sp = 1usize;
    stack[0] = (src_root, tgt_root, under_root);
    while sp > 0 {
        if *fuel == 0 {
            return false;
        }
        *fuel -= 1;
        sp -= 1;
        let (se, te, under) = stack[sp];
        if se == te && (lift.is_id() || (p.node(se).uses & BVAR_MASK) == 0) {
            continue;
        }
        let snode = p.node(se);
        let tnode = p.node(te);
        let sx = snode.expr();
        let tx = tnode.expr();
        let tag = sx.tag();
        if tag != tx.tag() {
            return false;
        }
        match tag {
            TAG_BVAR => {
                let Some(expected) = lift.map_bvar(sx.b(), under) else {
                    return false;
                };
                if tx.b() != expected {
                    return false;
                }
            }
            TAG_CONST => {
                if sx.a() != tx.a() || sx.b() != tx.b() {
                    return false;
                }
            }
            TAG_SORT => {
                if sx.b() != tx.b() {
                    return false;
                }
            }
            TAG_APP => {
                if sp + 2 > stack.len() {
                    return false;
                }
                stack[sp] = (sx.b(), tx.b(), under);
                stack[sp + 1] = (sx.a(), tx.a(), under);
                sp += 2;
            }
            TAG_PI | TAG_LAM => {
                if sp + 2 > stack.len() {
                    return false;
                }
                stack[sp] = (sx.b(), tx.b(), under + 1);
                stack[sp + 1] = (sx.a(), tx.a(), under);
                sp += 2;
            }
            TAG_PROJ => {
                if sx.a() != tx.a() {
                    let (sn, sf) = p.projs[sx.a() as usize];
                    let (tn, tf) = p.projs[tx.a() as usize];
                    if sn != tn || sf != tf {
                        return false;
                    }
                }
                if sp + 1 > stack.len() {
                    return false;
                }
                stack[sp] = (sx.b(), tx.b(), under);
                sp += 1;
            }
            TAG_LET => {
                let (sty, sval) = p.lets[sx.a() as usize];
                let (tty, tval) = p.lets[tx.a() as usize];
                if sp + 3 > stack.len() {
                    return false;
                }
                stack[sp] = (sx.b(), tx.b(), under + 1);
                stack[sp + 1] = (sval, tval, under);
                stack[sp + 2] = (sty, tty, under);
                sp += 3;
            }
            TAG_NAT => {
                if sx.a() != tx.a() || sx.b() != tx.b() {
                    return false;
                }
            }
            TAG_STR => {
                if sx.b() != tx.b() && p.strings[sx.b() as usize] != p.strings[tx.b() as usize] {
                    return false;
                }
            }
            TAG_BYTES => {
                if sx.b() != tx.b()
                    && p.byte_arrays[sx.b() as usize] != p.byte_arrays[tx.b() as usize]
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Peel an exact `TAG_APP` spine into `(head_e, out[0..n])` (`n <= out.len()`).
#[inline]
fn peel_app_spine(p: &ProgramView<'_>, mut cur: E, out: &mut [E]) -> Option<(E, usize)> {
    let mut n = 0usize;
    loop {
        let ex = p.node(cur).expr();
        if ex.tag() == TAG_APP {
            if n >= out.len() {
                return None;
            }
            out[n] = ex.b();
            n += 1;
            cur = ex.a();
        } else {
            out[..n].reverse();
            return Some((cur, n));
        }
    }
}

/// Verify `e` is literally `TAG_BVAR(expected)`.
#[inline(always)]
fn is_bvar(p: &ProgramView<'_>, e: E, expected: u32) -> bool {
    let ex = p.node(e).expr();
    ex.tag() == TAG_BVAR && ex.b() == expected
}

/// Verify `e` is literally `App(Const(head_name, exact_params), BVar(param_top..), BVar(idx_top..))`.
fn match_ind_app_bvars(
    p: &ProgramView<'_>,
    e: E,
    ind_name: Name,
    ind_params: &[u32],
    params: (usize, u32),
    indices: (usize, u32),
) -> bool {
    let (nparams, param_base_bv) = params;
    let (nindices, idx_base_bv) = indices;
    let mut args = [0u32; MAX_QUICK_PARAMS + MAX_QUICK_INDICES];
    let Some((head_e, argc)) = peel_app_spine(p, e, &mut args) else {
        return false;
    };
    if argc != nparams + nindices {
        return false;
    }
    let hex = p.node(head_e).expr();
    if hex.tag() != TAG_CONST
        || hex.a() != ind_name
        || !level_list_exact_params(p, hex.b(), ind_params)
    {
        return false;
    }
    for (j, &arg) in args.iter().enumerate().take(nparams) {
        if !is_bvar(p, arg, param_base_bv + (nparams - 1 - j) as u32) {
            return false;
        }
    }
    for (j, &arg) in args[nparams..nparams + nindices].iter().enumerate() {
        if !is_bvar(p, arg, idx_base_bv + (nindices - 1 - j) as u32) {
            return false;
        }
    }
    true
}

impl Check<'_> {
    /// Mirror Ring 0 `Check::arg_local` for `outParam`/`semiOutParam`/`optParam`/`autoParam`
    /// while tracking the stripped `SrcNode` expression `e` alongside its evaluated `Val` `v`.
    /// Returns `None` (triggering Ring 0 fallback) if a type-annotation wrapper is not
    /// syntactically peelable or fails the Ring 0 definitional-identity / `Sort` check.
    #[inline]
    fn strip_type_ann_src(&mut self, mut e: E, mut v: V) -> Option<(E, V)> {
        while let Val::Const(n, _) = self.node(self.head(v)) {
            if !self.p.type_anns.contains(&Some(n)) {
                break;
            }
            let mut ann_args = [0u32; 4];
            let (head_e, argc) = peel_app_spine(self.p, e, &mut ann_args)?;
            let hex = self.p.node(head_e).expr();
            if argc == 0 || hex.tag() != TAG_CONST || hex.a() != n {
                return None;
            }
            let inner_e = ann_args[0];
            let inner_v = *self.slice(v).first()?;
            if self.sort_u(inner_v) == u32::MAX {
                self.last_err = None;
                return None;
            }
            if self.eq_opt(v, inner_v) != Some(true) {
                self.last_err = None;
                return None;
            }
            e = inner_e;
            v = inner_v;
        }
        Some((e, v))
    }

    /// Attempt accept-only zero-`Val`-recursor verification of a plain single-family non-nested
    /// inductive block `g`. Returns `Ok(true)` iff 100% verified sound; returns `Ok(false)` on
    /// any non-plain/suspicious/unfolded block so Ring 0 `Check::inductive(g)` handles it.
    pub(crate) fn try_quick_inductive(&mut self, g: Group) -> R<bool> {
        if self.allow_partials
            || self.transparency != TransparencyMode::All
            || self.verify_bypass_v9_caches()
            || !quick_ind_enabled()
        {
            return Ok(false);
        }
        let ds = &self.p.decls[g.first as usize..g.end as usize];
        if ds.len() < 2 {
            return Ok(false);
        }
        let ind_d = ds[0];
        let DeclKind::Ind(ind_idx) = ind_d.kind else {
            return Ok(false);
        };
        let rec_d = ds[ds.len() - 1];
        let DeclKind::Rec(rec_idx) = rec_d.kind else {
            return Ok(false);
        };
        let nctors = ds.len() - 2;
        if nctors > MAX_QUICK_CTORS {
            return Ok(false);
        }
        for d in &ds[1..1 + nctors] {
            if !matches!(d.kind, DeclKind::Ctor(_)) {
                return Ok(false);
            }
        }
        let ind = &self.p.inds[ind_idx as usize];
        if ind.all.len() != 1
            || ind.all[0] != ind_d.name
            || ind.nested != 0
            || ind.ctors.len() != nctors
        {
            return Ok(false);
        }
        if self.p.v320 && !ind.has_explicit_v320() {
            return Ok(false);
        }
        let nparams = ind.params as usize;
        let nindices = ind.indices as usize;
        if nparams > MAX_QUICK_PARAMS || nindices > MAX_QUICK_INDICES {
            return Ok(false);
        }
        let expected_rec_name = self.p.lookup_child_str(ind_d.name, "rec");
        if Some(rec_d.name) != expected_rec_name {
            return Ok(false);
        }
        let r = &self.p.recs[rec_idx as usize];
        if r.all.len() != 1
            || r.all[0] != ind_d.name
            || r.params as usize != nparams
            || r.indices as usize != nindices
            || r.motives != 1
            || r.minors as usize != nctors
        {
            return Ok(false);
        }

        let ind_params = self.p.decl_lists.get(ind_d.params);
        let rec_params = self.p.decl_lists.get(rec_d.params);
        if self.p.v320 {
            let large = ind.has_large_elim();
            if rec_params.get(usize::from(large)..) != Some(ind_params) {
                return Ok(false);
            }
            if large && ind_params.contains(&rec_params[0]) {
                return Ok(false);
            }
            let expected_rules = if large { nctors } else { 0 };
            if r.rules.len() != expected_rules || r.k != ind.is_k() {
                return Ok(false);
            }
        } else if r.rules.len() != nctors {
            return Ok(false);
        }

        // Step 1: Peel & type-check `ind_d.ty = Π (params) (indices), Sort(ind_lvl_src)`.
        let mut param_doms_raw = [0u32; MAX_QUICK_PARAMS];
        let mut param_doms = [0u32; MAX_QUICK_PARAMS];
        let mut index_doms = [0u32; MAX_QUICK_INDICES];
        let mut index_bodies = [0u32; MAX_QUICK_INDICES];
        let mut cur_e = ind_d.ty;
        for dom_slot in param_doms_raw.iter_mut().take(nparams) {
            let ex = self.p.node(cur_e).expr();
            if ex.tag() != TAG_PI {
                return Ok(false);
            }
            *dom_slot = ex.a();
            cur_e = ex.b();
        }
        for j in 0..nindices {
            let ex = self.p.node(cur_e).expr();
            if ex.tag() != TAG_PI {
                return Ok(false);
            }
            index_doms[j] = ex.a();
            cur_e = ex.b();
            index_bodies[j] = cur_e;
        }
        let sort_ex = self.p.node(cur_e).expr();
        if sort_ex.tag() != TAG_SORT {
            return Ok(false);
        }
        let ind_lvl_src = sort_ex.b();

        // Check `ind_d.ty` well-typedness under positional universe params (sharing Val/Memo across
        // blocks) and build shared parameter environments for constructors.
        let pos_us = self.h.levels.positional_params(ind_params.len());
        let env0 = self.root(ind_d.params, pos_us);
        let sub = if env0 != 0 {
            self.h.env[env0 as usize].sub
        } else {
            self.h.levels.bind(ind_d.params, pos_us)
        };
        let Ok(ind_level) = self.h.levels.instantiate(self.p, ind_lvl_src, sub) else {
            return Ok(false);
        };
        if self.p.v320
            && ind.is_impredicative()
            && !matches!(self.h.levels.leq(ind_level, 0), Ok(true))
        {
            return Ok(false);
        }

        let mut param_envs = [0u32; MAX_QUICK_PARAMS + 1];
        param_envs[0] = env0;
        let mut cur_env = env0;
        for pi in 0..nparams {
            let raw_e = param_doms_raw[pi];
            let d_v = self.eval_v(raw_e, cur_env);
            if d_v == 0 || self.sort_u(d_v) == u32::MAX {
                self.last_err = None;
                return Ok(false);
            }
            let Some((stripped_e, stripped_v)) = self.strip_type_ann_src(raw_e, d_v) else {
                return Ok(false);
            };
            param_doms[pi] = stripped_e;
            let x = self.eigen(
                stripped_v,
                merge(self.h.env[cur_env as usize].top, self.top(stripped_v)),
            );
            cur_env = self.push(cur_env, x);
            param_envs[pi + 1] = cur_env;
        }
        for j in 0..nindices {
            let raw_e = index_doms[j];
            let d_v = self.eval_v(raw_e, cur_env);
            if d_v == 0 || self.sort_u(d_v) == u32::MAX {
                self.last_err = None;
                return Ok(false);
            }
            let Some((stripped_e, stripped_v)) = self.strip_type_ann_src(raw_e, d_v) else {
                return Ok(false);
            };
            index_doms[j] = stripped_e;
            if j + 1 < nindices {
                if (self.p.node(index_bodies[j]).uses & 1) == 0 {
                    let p = self.h.env[cur_env as usize].pad;
                    cur_env = if p != 0 {
                        p
                    } else {
                        self.push_pad_miss(cur_env)
                    };
                } else {
                    let x = self.eigen(
                        stripped_v,
                        merge(self.h.env[cur_env as usize].top, self.top(stripped_v)),
                    );
                    cur_env = self.push(cur_env, x);
                }
            }
        }

        // Step 2: Check all constructors with `self.limit = g.first + 1`.
        self.limit = g.first + 1;
        let mut ctors = [CtorSpec::default(); MAX_QUICK_CTORS];
        let mut all_fields = [0u32; MAX_QUICK_TOTAL_FIELDS];
        let mut total_fields = 0usize;
        let mut all_children = [ChildSpec::default(); MAX_QUICK_TOTAL_CHILDREN];
        let mut total_children = 0usize;
        let mut all_ret_indices = [0u32; MAX_QUICK_TOTAL_RET_INDICES];
        let mut total_ret_indices = 0usize;
        let mut is_rec = false;
        let mut is_reflexive = false;
        let mut fuel = QUICK_FUEL;
        let mut single_ctor_all_prop_non_idx = true;
        let mut spine_buf = [0u32; MAX_QUICK_APP_SPINE];

        for (ci, &c_name) in ind.ctors.iter().enumerate() {
            let c_d = ds[1 + ci];
            if c_d.name != c_name || c_d.params != ind_d.params {
                return Ok(false);
            }
            let DeclKind::Ctor(c_idx) = c_d.kind else {
                return Ok(false);
            };
            let c_info = &self.p.ctors[c_idx as usize];
            let nfields = c_info.fields as usize;
            if c_info.induct != ind_d.name
                || c_info.params as usize != nparams
                || c_info.idx as usize != ci
                || nfields > MAX_QUICK_TOTAL_FIELDS - total_fields
                || nindices > MAX_QUICK_TOTAL_RET_INDICES - total_ret_indices
                || nparams + nfields > MAX_QUICK_APP_SPINE
            {
                return Ok(false);
            }
            let mut ce = c_d.ty;
            // Verify leading `nparams` domains match `param_doms_raw` or stripped `param_doms`.
            for pi in 0..nparams {
                let ex = self.p.node(ce).expr();
                if ex.tag() != TAG_PI {
                    return Ok(false);
                }
                let raw_ok =
                    lifted_src_eq(self.p, param_doms_raw[pi], ex.a(), 0, Lift::ID, &mut fuel);
                let strip_ok = raw_ok
                    || (param_doms[pi] != param_doms_raw[pi]
                        && lifted_src_eq(self.p, param_doms[pi], ex.a(), 0, Lift::ID, &mut fuel));
                if !strip_ok {
                    return Ok(false);
                }
                ce = ex.b();
            }

            let fields_start = total_fields;
            let children_start = total_children;
            let ret_indices_start = total_ret_indices;
            let mut c_env = param_envs[nparams];
            let mut field_is_prop = [false; MAX_QUICK_TOTAL_FIELDS];
            for fi in 0..nfields {
                let ex = self.p.node(ce).expr();
                if ex.tag() != TAG_PI {
                    return Ok(false);
                }
                let raw_fdom_e = ex.a();
                let next_ce = ex.b();

                // Type-check field domain & universe bound.
                let raw_fdom_v = self.eval_v(raw_fdom_e, c_env);
                if raw_fdom_v == 0 {
                    self.last_err = None;
                    return Ok(false);
                }
                let fl = self.sort_u(raw_fdom_v);
                if fl == u32::MAX {
                    self.last_err = None;
                    return Ok(false);
                }
                let univ_ok = if self.p.v320 {
                    ind.is_impredicative() || matches!(self.h.levels.leq(fl, ind_level), Ok(true))
                } else {
                    ind_level == 0 || matches!(self.h.levels.leq(fl, ind_level), Ok(true))
                };
                if !univ_ok {
                    return Ok(false);
                }
                let Some((fdom_e, fdom_v)) = self.strip_type_ann_src(raw_fdom_e, raw_fdom_v) else {
                    return Ok(false);
                };
                all_fields[fields_start + fi] = fdom_e;

                if !self.p.v320 && nctors == 1 && !self.h.levels.nonzero(ind_level) {
                    field_is_prop[fi] = fl == 0;
                }

                // Syntactic strict positivity & recursion check.
                let Some(mentions) = src_mentions_ind(self.p, raw_fdom_e, ind_d.name, &mut fuel)
                else {
                    return Ok(false);
                };
                if mentions {
                    if fdom_e != raw_fdom_e {
                        return Ok(false);
                    }
                    is_rec = true;
                    if total_children >= MAX_QUICK_TOTAL_CHILDREN {
                        return Ok(false);
                    }
                    let mut child = ChildSpec {
                        field_idx: fi as u16,
                        ..ChildSpec::default()
                    };
                    let mut fe = fdom_e;
                    let mut nb = 0usize;
                    loop {
                        let fex = self.p.node(fe).expr();
                        if fex.tag() != TAG_PI {
                            break;
                        }
                        if nb >= MAX_QUICK_CHILD_BINDERS || has_type_ann_head(self.p, fex.a()) {
                            return Ok(false);
                        }
                        if src_mentions_ind(self.p, fex.a(), ind_d.name, &mut fuel) != Some(false) {
                            return Ok(false);
                        }
                        child.binders[nb] = fex.a();
                        nb += 1;
                        fe = fex.b();
                    }
                    if nb > 0 {
                        is_reflexive = true;
                    }
                    child.n_binders = nb as u16;
                    let Some((theade, targc)) =
                        peel_app_spine(self.p, fe, &mut spine_buf[..nparams + nindices])
                    else {
                        return Ok(false);
                    };
                    let thex = self.p.node(theade).expr();
                    if targc != nparams + nindices
                        || thex.tag() != TAG_CONST
                        || thex.a() != ind_d.name
                        || !level_list_exact_params(self.p, thex.b(), ind_params)
                    {
                        return Ok(false);
                    }
                    let param_base = (nb + fi) as u32;
                    for (j, &arg) in spine_buf.iter().enumerate().take(nparams) {
                        if !is_bvar(self.p, arg, param_base + (nparams - 1 - j) as u32) {
                            return Ok(false);
                        }
                    }
                    for j in 0..nindices {
                        let ix_e = spine_buf[nparams + j];
                        if src_mentions_ind(self.p, ix_e, ind_d.name, &mut fuel) != Some(false) {
                            return Ok(false);
                        }
                        child.indices[j] = ix_e;
                    }
                    all_children[total_children] = child;
                    total_children += 1;
                }

                if nindices > 0 || fi + 1 < nfields {
                    if (self.p.node(next_ce).uses & 1) == 0 {
                        let p = self.h.env[c_env as usize].pad;
                        c_env = if p != 0 { p } else { self.push_pad_miss(c_env) };
                    } else {
                        let x = self.eigen(
                            fdom_v,
                            merge(self.h.env[c_env as usize].top, self.top(fdom_v)),
                        );
                        c_env = self.push(c_env, x);
                    }
                }
                ce = next_ce;
            }
            total_fields += nfields;

            // Constructor return type `ce` must be `ind_name params ret_indices` (not a Pi/Let)
            // and well-typed.
            let Some((rheade, rargc)) =
                peel_app_spine(self.p, ce, &mut spine_buf[..nparams + nindices])
            else {
                return Ok(false);
            };
            let rhex = self.p.node(rheade).expr();
            if rargc != nparams + nindices
                || rhex.tag() != TAG_CONST
                || rhex.a() != ind_d.name
                || !level_list_exact_params(self.p, rhex.b(), ind_params)
            {
                return Ok(false);
            }
            for (j, &arg) in spine_buf.iter().enumerate().take(nparams) {
                if !is_bvar(self.p, arg, (nfields + nparams - 1 - j) as u32) {
                    return Ok(false);
                }
            }
            for j in 0..nindices {
                let ix_e = spine_buf[nparams + j];
                if src_mentions_ind(self.p, ix_e, ind_d.name, &mut fuel) != Some(false) {
                    return Ok(false);
                }
                all_ret_indices[ret_indices_start + j] = ix_e;
            }
            total_ret_indices += nindices;

            // Verify constructor return type & index argument types.
            // When `nindices == 0`, `ce` is literally `Const(ind_d, exact ind_params)` applied
            // to the exact parameter `BVar`s already verified in `param_envs[nparams]`, so its
            // type is guaranteed `Sort(ind_level)` without re-evaluating/inferring the application.
            if nindices > 0 {
                let ret_v = self.eval_v(ce, c_env);
                if ret_v == 0 || self.sort_u(ret_v) == u32::MAX {
                    self.last_err = None;
                    return Ok(false);
                }
            }

            if !self.p.v320 && nctors == 1 && !self.h.levels.nonzero(ind_level) {
                for (fi, &is_prop) in field_is_prop.iter().enumerate().take(nfields) {
                    if !is_prop {
                        let fbv = (nfields - 1 - fi) as u32;
                        let in_result = (0..nindices)
                            .any(|j| is_bvar(self.p, all_ret_indices[ret_indices_start + j], fbv));
                        if !in_result {
                            single_ctor_all_prop_non_idx = false;
                            break;
                        }
                    }
                }
            }

            ctors[ci] = CtorSpec {
                name: c_name,
                fields_start: fields_start as u16,
                n_fields: nfields as u16,
                children_start: children_start as u16,
                n_children: (total_children - children_start) as u16,
                ret_indices_start: ret_indices_start as u16,
            };
        }

        // Step 3: Validate inductive flags identically to Ring 0 `Check::inductive`.
        if is_rec != ind.rec || (!self.p.v320 && is_reflexive != ind.reflexive) {
            return Ok(false);
        }
        let large: bool;
        if self.p.v320 {
            if !ind.has_projections() {
                if ind.has_eta() {
                    return Ok(false);
                }
            } else if nctors != 1
                || nindices != 0
                || ind.is_impredicative()
                || (ind.has_eta() && is_rec)
            {
                return Ok(false);
            }
            if ind.is_k() {
                let k_valid = matches!(self.h.levels.leq(ind_level, 0), Ok(true))
                    && nctors == 1
                    && ctors[0].n_fields == 0;
                if !k_valid {
                    return Ok(false);
                }
            }
            large = ind.has_large_elim();
            if large {
                if ind.is_impredicative() {
                    return Ok(false);
                }
                if !self.h.levels.nonzero(ind_level) {
                    let ok = nctors == 0 || (nctors == 1 && (ind.has_eta() || ind.is_k()));
                    if !ok {
                        return Ok(false);
                    }
                }
            }
        } else {
            large = self.h.levels.nonzero(ind_level)
                || nctors == 0
                || (nctors == 1 && single_ctor_all_prop_non_idx);
            let is_k = ind_level == 0 && nctors == 1 && ctors[0].n_fields == 0;
            if r.k != is_k || rec_params.get(usize::from(large)..) != Some(ind_params) {
                return Ok(false);
            }
            if large && ind_params.contains(&rec_params[0]) {
                return Ok(false);
            }
        }

        // Step 4: Structural comparison of exported `rec_d.ty` directly on `SrcNode`s.
        let mut rec_prefix_doms = [0u32; MAX_QUICK_PARAMS + 1 + MAX_QUICK_CTORS];
        let mut re = rec_d.ty;
        // 4a. Leading `nparams` binders.
        for pi in 0..nparams {
            let ex = self.p.node(re).expr();
            if ex.tag() != TAG_PI
                || !lifted_src_eq(self.p, param_doms[pi], ex.a(), 0, Lift::ID, &mut fuel)
            {
                return Ok(false);
            }
            rec_prefix_doms[pi] = ex.a();
            re = ex.b();
        }
        // 4b. Motive binder: `Π (indices), (t : ind params indices) -> Sort(motive_lvl)`.
        let mot_pi = self.p.node(re).expr();
        if mot_pi.tag() != TAG_PI {
            return Ok(false);
        }
        rec_prefix_doms[nparams] = mot_pi.a();
        {
            let mut me = mot_pi.a();
            for &idom in index_doms.iter().take(nindices) {
                let mex = self.p.node(me).expr();
                if mex.tag() != TAG_PI
                    || !lifted_src_eq(self.p, idom, mex.a(), 0, Lift::ID, &mut fuel)
                {
                    return Ok(false);
                }
                me = mex.b();
            }
            let maj_pi = self.p.node(me).expr();
            if maj_pi.tag() != TAG_PI
                || !match_ind_app_bvars(
                    self.p,
                    maj_pi.a(),
                    ind_d.name,
                    ind_params,
                    (nparams, nindices as u32),
                    (nindices, 0),
                )
            {
                return Ok(false);
            }
            let mret = self.p.node(maj_pi.b()).expr();
            if mret.tag() != TAG_SORT {
                return Ok(false);
            }
            let mlvl_ok = if large {
                matches!(self.p.levels.get(mret.b() as usize), Some(&LevelNode::Param(nm)) if nm.0 == rec_params[0])
            } else {
                matches!(self.p.levels.get(mret.b() as usize), Some(&LevelNode::Zero))
            };
            if !mlvl_ok {
                return Ok(false);
            }
        }
        re = mot_pi.b();

        // 4c. `nctors` minor premise binders.
        for ci in 0..nctors {
            let min_pi = self.p.node(re).expr();
            if min_pi.tag() != TAG_PI {
                return Ok(false);
            }
            rec_prefix_doms[nparams + 1 + ci] = min_pi.a();
            let c = ctors[ci];
            let fstart = c.fields_start as usize;
            let nf = c.n_fields as usize;
            let chstart = c.children_start as usize;
            let nc = c.n_children as usize;
            let rstart = c.ret_indices_start as usize;
            let mut be = min_pi.a();
            // Fields:
            for fi in 0..nf {
                let fex = self.p.node(be).expr();
                if fex.tag() != TAG_PI {
                    return Ok(false);
                }
                let lift = Lift {
                    near: fi as u32,
                    by_near: 0,
                    by_far: (1 + ci) as u32,
                };
                if !lifted_src_eq(self.p, all_fields[fstart + fi], fex.a(), 0, lift, &mut fuel) {
                    return Ok(false);
                }
                be = fex.b();
            }
            // Inductive hypotheses (children):
            for ch_i in 0..nc {
                let ih_pi = self.p.node(be).expr();
                if ih_pi.tag() != TAG_PI {
                    return Ok(false);
                }
                let ch = &all_children[chstart + ch_i];
                let nb = ch.n_binders as usize;
                let fidx = ch.field_idx as usize;
                let by_near = ((nf - fidx) + ch_i) as u32;
                let ch_lift = Lift {
                    near: fidx as u32,
                    by_near,
                    by_far: by_near + (1 + ci) as u32,
                };
                let mut ihe = ih_pi.a();
                for (bi, &bdom) in ch.binders.iter().enumerate().take(nb) {
                    let ihex = self.p.node(ihe).expr();
                    if ihex.tag() != TAG_PI
                        || !lifted_src_eq(self.p, bdom, ihex.a(), bi as u32, ch_lift, &mut fuel)
                    {
                        return Ok(false);
                    }
                    ihe = ihex.b();
                }
                // IH return: `motive child_indices... (field child_bvars...)`
                let mut ih_args = [0u32; MAX_QUICK_INDICES + 1];
                let Some((ih_head, ih_argc)) = peel_app_spine(self.p, ihe, &mut ih_args) else {
                    return Ok(false);
                };
                let mot_bv = (ci + nf + ch_i + nb) as u32;
                if ih_argc != nindices + 1 || !is_bvar(self.p, ih_head, mot_bv) {
                    return Ok(false);
                }
                for j in 0..nindices {
                    if !lifted_src_eq(
                        self.p,
                        ch.indices[j],
                        ih_args[j],
                        nb as u32,
                        ch_lift,
                        &mut fuel,
                    ) {
                        return Ok(false);
                    }
                }
                let mut fcall_args = [0u32; MAX_QUICK_CHILD_BINDERS];
                let Some((fhead, fargc)) =
                    peel_app_spine(self.p, ih_args[nindices], &mut fcall_args)
                else {
                    return Ok(false);
                };
                let field_bv = ((nf - 1 - fidx) + ch_i + nb) as u32;
                if fargc != nb || !is_bvar(self.p, fhead, field_bv) {
                    return Ok(false);
                }
                for (bi, &arg) in fcall_args.iter().enumerate().take(nb) {
                    if !is_bvar(self.p, arg, (nb - 1 - bi) as u32) {
                        return Ok(false);
                    }
                }
                be = ih_pi.b();
            }
            // Minor return: `motive ret_indices... (ctor params... fields...)`
            let mut mret_args = [0u32; MAX_QUICK_INDICES + 1];
            let Some((mret_head, mret_argc)) = peel_app_spine(self.p, be, &mut mret_args) else {
                return Ok(false);
            };
            let mot_bv = (ci + nf + nc) as u32;
            if mret_argc != nindices + 1 || !is_bvar(self.p, mret_head, mot_bv) {
                return Ok(false);
            }
            let ret_lift = Lift {
                near: nf as u32,
                by_near: nc as u32,
                by_far: (nc + 1 + ci) as u32,
            };
            for j in 0..nindices {
                if !lifted_src_eq(
                    self.p,
                    all_ret_indices[rstart + j],
                    mret_args[j],
                    0,
                    ret_lift,
                    &mut fuel,
                ) {
                    return Ok(false);
                }
            }
            let Some((chead, cargc)) =
                peel_app_spine(self.p, mret_args[nindices], &mut spine_buf[..nparams + nf])
            else {
                return Ok(false);
            };
            let chex = self.p.node(chead).expr();
            if cargc != nparams + nf
                || chex.tag() != TAG_CONST
                || chex.a() != c.name
                || !level_list_exact_params(self.p, chex.b(), ind_params)
            {
                return Ok(false);
            }
            let p_base = (nc + nf + ci + 1) as u32;
            for (j, &arg) in spine_buf.iter().enumerate().take(nparams) {
                if !is_bvar(self.p, arg, p_base + (nparams - 1 - j) as u32) {
                    return Ok(false);
                }
            }
            for (fi, &arg) in spine_buf[nparams..nparams + nf].iter().enumerate() {
                if !is_bvar(self.p, arg, (nc + nf - 1 - fi) as u32) {
                    return Ok(false);
                }
            }
            re = min_pi.b();
        }

        // 4d. `nindices` index binders + `major` binder + `motive indices... major` return.
        for (j, &idom) in index_doms.iter().enumerate().take(nindices) {
            let iex = self.p.node(re).expr();
            if iex.tag() != TAG_PI {
                return Ok(false);
            }
            let ilift = Lift {
                near: j as u32,
                by_near: 0,
                by_far: (1 + nctors) as u32,
            };
            if !lifted_src_eq(self.p, idom, iex.a(), 0, ilift, &mut fuel) {
                return Ok(false);
            }
            re = iex.b();
        }
        let maj_pi = self.p.node(re).expr();
        if maj_pi.tag() != TAG_PI
            || !match_ind_app_bvars(
                self.p,
                maj_pi.a(),
                ind_d.name,
                ind_params,
                (nparams, (nindices + 1 + nctors) as u32),
                (nindices, 0),
            )
        {
            return Ok(false);
        }
        let mut final_args = [0u32; MAX_QUICK_INDICES + 1];
        let Some((fhead, fargc)) = peel_app_spine(self.p, maj_pi.b(), &mut final_args) else {
            return Ok(false);
        };
        if fargc != nindices + 1
            || !is_bvar(self.p, fhead, (1 + nindices + nctors) as u32)
            || !is_bvar(self.p, final_args[nindices], 0)
        {
            return Ok(false);
        }
        for (j, &arg) in final_args.iter().enumerate().take(nindices) {
            if !is_bvar(self.p, arg, (1 + nindices - 1 - j) as u32) {
                return Ok(false);
            }
        }

        // Step 5: Structural comparison of every iota `rule.rhs` directly on `SrcNode`s.
        if !(self.p.v320 && !large) {
            let n_prefix = nparams + 1 + nctors;
            if n_prefix + nindices + 1 > MAX_QUICK_APP_SPINE {
                return Ok(false);
            }
            for (ci, rule) in r.rules.iter().enumerate() {
                let c = ctors[ci];
                let fstart = c.fields_start as usize;
                let nf = c.n_fields as usize;
                let chstart = c.children_start as usize;
                let nc = c.n_children as usize;
                if rule.ctor != c.name
                    || rule.fields as usize != nf
                    || nf + nc > MAX_QUICK_APP_SPINE
                {
                    return Ok(false);
                }
                let mut r_e = rule.rhs;
                for &pdom in rec_prefix_doms.iter().take(n_prefix) {
                    let lx = self.p.node(r_e).expr();
                    if lx.tag() != TAG_LAM
                        || !lifted_src_eq(self.p, pdom, lx.a(), 0, Lift::ID, &mut fuel)
                    {
                        return Ok(false);
                    }
                    r_e = lx.b();
                }
                for fi in 0..nf {
                    let lx = self.p.node(r_e).expr();
                    if lx.tag() != TAG_LAM {
                        return Ok(false);
                    }
                    let flift = Lift {
                        near: fi as u32,
                        by_near: 0,
                        by_far: (1 + nctors) as u32,
                    };
                    if !lifted_src_eq(self.p, all_fields[fstart + fi], lx.a(), 0, flift, &mut fuel)
                    {
                        return Ok(false);
                    }
                    r_e = lx.b();
                }
                // Body: `minor fields... ih_lams...`
                let Some((bhead, bargc)) = peel_app_spine(self.p, r_e, &mut spine_buf[..nf + nc])
                else {
                    return Ok(false);
                };
                let minor_bv = (nf + (nctors - 1 - ci)) as u32;
                if bargc != nf + nc || !is_bvar(self.p, bhead, minor_bv) {
                    return Ok(false);
                }
                for (fi, &arg) in spine_buf.iter().enumerate().take(nf) {
                    if !is_bvar(self.p, arg, (nf - 1 - fi) as u32) {
                        return Ok(false);
                    }
                }
                // Save IH lambda expressions into a compact stack buffer before reusing `spine_buf`.
                let mut ih_lams = [0u32; MAX_QUICK_TOTAL_CHILDREN];
                ih_lams[..nc].copy_from_slice(&spine_buf[nf..nf + nc]);
                for (ch_i, &ih_root) in ih_lams.iter().enumerate().take(nc) {
                    let ch = &all_children[chstart + ch_i];
                    let nb = ch.n_binders as usize;
                    let fidx = ch.field_idx as usize;
                    let by_near = (nf - fidx) as u32;
                    let ch_lift = Lift {
                        near: fidx as u32,
                        by_near,
                        by_far: by_near + (1 + nctors) as u32,
                    };
                    let mut ih_e = ih_root;
                    for (bi, &bdom) in ch.binders.iter().enumerate().take(nb) {
                        let lx = self.p.node(ih_e).expr();
                        if lx.tag() != TAG_LAM
                            || !lifted_src_eq(self.p, bdom, lx.a(), bi as u32, ch_lift, &mut fuel)
                        {
                            return Ok(false);
                        }
                        ih_e = lx.b();
                    }
                    // `rec params... motive minors... child_indices... (field child_bvars...)`
                    let Some((rhead, rargc)) =
                        peel_app_spine(self.p, ih_e, &mut spine_buf[..n_prefix + nindices + 1])
                    else {
                        return Ok(false);
                    };
                    let rhex = self.p.node(rhead).expr();
                    if rargc != n_prefix + nindices + 1
                        || rhex.tag() != TAG_CONST
                        || rhex.a() != rec_d.name
                        || !level_list_exact_params(self.p, rhex.b(), rec_params)
                    {
                        return Ok(false);
                    }
                    for (pi, &arg) in spine_buf.iter().enumerate().take(n_prefix) {
                        if !is_bvar(self.p, arg, (nb + nf + n_prefix - 1 - pi) as u32) {
                            return Ok(false);
                        }
                    }
                    for j in 0..nindices {
                        if !lifted_src_eq(
                            self.p,
                            ch.indices[j],
                            spine_buf[n_prefix + j],
                            nb as u32,
                            ch_lift,
                            &mut fuel,
                        ) {
                            return Ok(false);
                        }
                    }
                    let mut fcall_args = [0u32; MAX_QUICK_CHILD_BINDERS];
                    let Some((fhead, fargc)) =
                        peel_app_spine(self.p, spine_buf[n_prefix + nindices], &mut fcall_args)
                    else {
                        return Ok(false);
                    };
                    let field_bv = ((nf - 1 - fidx) + nb) as u32;
                    if fargc != nb || !is_bvar(self.p, fhead, field_bv) {
                        return Ok(false);
                    }
                    for (bi, &arg) in fcall_args.iter().enumerate().take(nb) {
                        if !is_bvar(self.p, arg, (nb - 1 - bi) as u32) {
                            return Ok(false);
                        }
                    }
                }
            }
        }

        // Step 6: Publish block (`limit = g.end`) — every component of `ind_d.ty`, `c_d.ty`,
        // `rec_d.ty`, and `rule.rhs` is verified sound. Under `--features verify-caches`,
        // cross-audit accepted blocks against Ring 0 `Check::inductive(g)` to prove zero false accepts.
        if self.verify_active() {
            self.verify_quick_ind_accept(g)?;
        }
        self.limit = g.end;
        Ok(true)
    }
}
