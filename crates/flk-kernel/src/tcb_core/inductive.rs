//! Parallel inductive block validation and eliminator reconstruction directly
//! in the unified `Val` domain.
//!
//! Validates mutual and nested inductive blocks, strict positivity (checking
//! syntactic occurrences before `whnf`), pre-reduction nested-family marking,
//! `all`-list integrity, large-elimination / K-reduction eligibility, and exact
//! `same_syntax` equality of every recursor type and iota rule.

use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use crate::level::U;
use crate::source::{
    DeclEntry, DeclKind, Group, List, Name, E, TAG_APP, TAG_BVAR, TAG_LAM, TAG_LET, TAG_PI,
    TAG_PROJ,
};
use crate::{Check, Env, SmallArgs, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, R, V};

struct Family {
    name: Name,
    levels: List,
    prefix: V,
    params: SmallArgs,
    indices: SmallArgs,
    constructors: Vec<Constructor>,
}

struct Constructor {
    name: Name,
    fields: SmallArgs,
    result: SmallArgs,
    children: Vec<Child>,
}

struct Child {
    field: V,
    target: usize,
    binders: SmallArgs,
    indices: SmallArgs,
}

#[derive(Default)]
struct NestedSyntax {
    params: Map<V, (E, Env)>,
    seen: Map<(E, Env), V>,
}

struct Block {
    syntax: NestedSyntax,
    first: u32,
    count: usize,
    recursors: usize,
    params: SmallArgs,
    level: U,
    families: Vec<Family>,
    rec: bool,
    reflexive: bool,
    is_impredicative: bool,
    is_k: bool,
    has_large_elim: bool,
}

impl Check<'_> {
    #[inline]
    fn local_type(&self, x: V) -> V {
        let Val::Local(_, t) = self.node(x) else {
            unreachable!("local_type requires Local")
        };
        t
    }

    fn arg_local(&mut self, mut ty: V) -> R<V> {
        while let Val::Const(n, _) = self.node(self.head(ty)) {
            if !self.p.type_anns.contains(&Some(n)) {
                break;
            }
            let Some(&inner) = self.slice(ty).first() else {
                break;
            };
            // Only strip when `inner` is itself a type (`Sort _`) and `ty == inner`
            // definitionally (matching Lean 4's `is_type_annotation`). A user-defined
            // non-identity function named `outParam` is kept unstripped so valid
            // inductives pass while forged recursors claiming stripped fields fail
            // `INVALID_REC_TYPE`.
            let inner_ty = self.known_type(inner)?;
            let inner_ty_whnf = self.whnf(inner_ty)?;
            if !matches!(self.node(inner_ty_whnf), Val::Sort(_)) {
                break;
            }
            if !self.eq(ty, inner)? {
                break;
            }
            ty = inner;
        }
        self.try_local(ty)
    }

    fn open_params(&mut self, mut t: V, params: &[V], check: bool) -> R<V> {
        for &x in params {
            let Val::Pi(ty, s) = self.node(t) else {
                return Err(V2Error::invalid(
                    "IND_PARAM_BINDER",
                    "expected an explicit parameter binder",
                ));
            };
            if check {
                let expected = self.local_type(x);
                if ty != expected {
                    self.sort(ty)?;
                    if !self.eq(ty, expected)? {
                        return Err(V2Error::invalid(
                            "IND_NONUNIFORM_PARAM",
                            "nonuniform parameter type",
                        ));
                    }
                }
            }
            t = self.inst(s, x)?;
        }
        Ok(t)
    }

    fn telescope(&mut self, mut t: V) -> R<(SmallArgs, V)> {
        let mut locals = SmallArgs::new();
        loop {
            t = self.whnf(t)?;
            let Val::Pi(d, s) = self.node(t) else {
                break;
            };
            let x = self.arg_local(d)?;
            locals.push(x);
            t = self.inst(s, x)?;
        }
        Ok((locals, t))
    }

    fn family(
        &mut self,
        d: DeclEntry,
        us: List,
        mut params: SmallArgs,
        first: bool,
        direct: bool,
        nested_block: Option<&Block>,
    ) -> R<(Family, U)> {
        let Some(info) = self.p.ind(d.name) else {
            return Err(V2Error::invalid("MISSING_IND", "missing inductive type"));
        };
        let ctx = self.root(d.params, us);
        let mut t = self.eval(d.ty, ctx)?;
        self.sort(t)?;
        if first {
            for _ in 0..info.params {
                let Val::Pi(ty, s) = self.node(t) else {
                    return Err(V2Error::invalid(
                        "IND_PARAM_BINDER",
                        "expected an explicit parameter binder",
                    ));
                };
                let x = self.arg_local(ty)?;
                params.push(x);
                t = self.inst(s, x)?;
            }
        } else {
            if info.params as usize != params.len() {
                return Err(V2Error::invalid(
                    "IND_PARAM_COUNT",
                    "incorrect parameter count",
                ));
            }
            t = self.open_params(t, &params, direct)?;
        }
        if let Some(b) = nested_block {
            if self.occurs(b, t, false)? {
                return Err(V2Error::invalid(
                    "NESTED_INDEX_OCC",
                    "nested inductive index type cannot mention inductive family being defined",
                ));
            }
        }
        let (indices, last) = self.telescope(t)?;
        if indices.len() != info.indices as usize {
            return Err(V2Error::invalid(
                "IND_INDEX_COUNT",
                "incorrect number of indices",
            ));
        }
        let Val::Sort(l) = self.node(last) else {
            return Err(V2Error::invalid(
                "IND_NOT_SORT",
                "expected an inductive sort",
            ));
        };
        let c = self.v(Val::Const(d.name, us));
        let prefix = self.apps(c, &params);
        Ok((
            Family {
                name: d.name,
                levels: us,
                prefix,
                params,
                indices,
                constructors: Vec::new(),
            },
            l,
        ))
    }

    fn occurs(&mut self, b: &Block, root: V, restrict_locals: bool) -> R<bool> {
        match self.node(root) {
            Val::Sort(_) | Val::Small(_) | Val::Big(_) | Val::Str(_) | Val::Bytes(_) => {
                return Ok(false)
            }
            Val::Local(_, _) => {
                if !restrict_locals || b.params.contains(&root) {
                    return Ok(false);
                }
                return Err(V2Error::invalid(
                    "NESTED_FIELD_DEP",
                    "nested occurrence depending on a field",
                ));
            }
            Val::Const(n, us) => {
                let id = self.p.by_name[n as usize];
                if (b.first..b.first + b.count as u32).contains(&id) {
                    let family = &b.families[(id - b.first) as usize];
                    if family.levels != us || !b.params.is_empty() {
                        return Err(V2Error::invalid(
                            "NONUNIFORM_REC",
                            "nonuniform recursive application",
                        ));
                    }
                    return Ok(true);
                }
                return Ok(false);
            }
            Val::App(..) | Val::Pi(..) | Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {}
        }
        let mut todo: Vec<V> = vec![root];
        let mut seen: Set<V> = Set::default();
        let before = ABS | self.h.unique;
        let mut any = false;
        while let Some(t) = todo.pop() {
            if !seen.insert(t) {
                continue;
            }
            let head = self.head(t);
            let args = self.args(t);
            let mut skip_prefix = 0usize;
            if let Val::Const(n, us) = self.node(head) {
                let id = self.p.by_name[n as usize];
                if (b.first..b.first + b.count as u32).contains(&id) {
                    any = true;
                    let family = &b.families[(id - b.first) as usize];
                    if family.levels != us || !args.starts_with(&b.params) {
                        return Err(V2Error::invalid(
                            "NONUNIFORM_REC",
                            "nonuniform recursive application",
                        ));
                    }
                    skip_prefix = b.params.len();
                }
            }
            todo.extend_from_slice(&args[skip_prefix..]);
            match self.node(head) {
                Val::Local(i, _) if restrict_locals && i <= before => {
                    if !b.params.contains(&head) {
                        return Err(V2Error::invalid(
                            "NESTED_FIELD_DEP",
                            "nested occurrence depending on a field",
                        ));
                    }
                }
                Val::Pi(d, s) | Val::Lam(d, s) => {
                    let x = self.try_local(d)?;
                    todo.push(d);
                    todo.push(self.inst(s, x)?);
                }
                Val::Let(t, x, v) => {
                    todo.push(t);
                    todo.push(x);
                    todo.push(v);
                }
                Val::Proj(n, _, x) => {
                    let id = self.p.by_name[n as usize];
                    if (b.first..b.first + b.count as u32).contains(&id) {
                        return Err(V2Error::invalid(
                            "PROJ_UNFINISHED_IND",
                            "projection of unfinished inductive",
                        ));
                    }
                    todo.push(x);
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::App(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => {}
            }
        }
        Ok(any)
    }

    fn nested_family(&mut self, b: &mut Block, n: Name, us: List, params: &[V]) -> R<usize> {
        let base = self.v(Val::Const(n, us));
        let want = self.apps(base, params);
        for (i, f) in b.families.iter().enumerate() {
            if self.same_syntax(f.prefix, want)? {
                return Ok(i);
            }
        }
        let owner = self.decl(n)?;
        let g = self.p.groups[owner.group as usize];
        if g.end > b.first {
            return Err(V2Error::invalid(
                "INVALID_NESTED_OWNER",
                "invalid nested inductive owner",
            ));
        }
        let mut found = None;
        for &d in &self.p.decls[g.first as usize..g.end as usize] {
            if !matches!(d.kind, DeclKind::Ind(_)) {
                break;
            }
            if b.families.len() >= b.recursors {
                return Err(V2Error::invalid(
                    "MISSING_RECURSOR",
                    "missing or extra recursor",
                ));
            }
            if self.p.v320 {
                if let Some(j_info) = self.p.ind(d.name) {
                    if j_info.is_k() || (b.is_impredicative && j_info.has_projections()) {
                        return Err(V2Error::invalid(
                            "BAD_IND_FLAGS",
                            format!(
                                "nested inductive {} incompatible with outer impredicative/K flags",
                                self.p.display_name(d.name)
                            ),
                        ));
                    }
                }
            }
            let (f, l) =
                self.family(d, us, SmallArgs::from_slice(params), false, false, Some(b))?;
            if !self.h.levels.eq(l, b.level)? {
                return Err(V2Error::invalid(
                    "NESTED_UNIVERSE_MISMATCH",
                    "nested inductive universe differs from outer type",
                ));
            }
            if d.name == n {
                found = Some(b.families.len());
            }
            b.families.push(f);
        }
        found.ok_or_else(|| V2Error::invalid("MISSING_NESTED", "missing nested inductive"))
    }

    fn mark_nested(
        &mut self,
        root_e: E,
        root_env: Env,
        prefix: V,
        marker: V,
        syntax: &mut NestedSyntax,
    ) -> R<V> {
        enum MarkFrame {
            CacheKey {
                e: E,
                env: Env,
            },
            AppArg {
                e: E,
                env: Env,
                arg_e: E,
            },
            AppFinish {
                e: E,
                env: Env,
                f: V,
            },
            BinderBody {
                e: E,
                env: Env,
                body_e: E,
                is_pi: bool,
            },
            BinderFinish {
                e: E,
                env: Env,
                x: V,
                is_pi: bool,
            },
            LetVal {
                e: E,
                env: Env,
                rhs_e: E,
                body_e: E,
            },
            LetBody {
                e: E,
                env: Env,
                d: V,
                body_e: E,
            },
            LetFinish {
                e: E,
                env: Env,
                x: V,
                value: V,
            },
            ProjFinish {
                e: E,
                env: Env,
                name: Name,
                idx: u32,
            },
        }

        let mut stack: Vec<MarkFrame> = Vec::new();
        let mut cur_e = root_e;
        let mut cur_env = root_env;

        'dispatch: loop {
            let mut result = if let Some(&v) = syntax.seen.get(&(cur_e, cur_env)) {
                v
            } else {
                if stack.len() >= MAX_SEMANTIC_DEPTH as usize {
                    return Err(self.semantic_depth_exceeded());
                }
                self.steps += 1;
                if self.steps >= self.budget {
                    return Err(V2Error::BudgetExhausted);
                }
                self.check_heap_capacity()?;
                let term = self.eval(cur_e, cur_env)?;
                let expr = self.p.expr(cur_e);
                let (a, b) = (expr.a(), expr.b());
                if expr.tag() == TAG_BVAR {
                    if let Some(&(raw, scope)) = syntax.params.get(&term) {
                        stack.push(MarkFrame::CacheKey {
                            e: cur_e,
                            env: cur_env,
                        });
                        cur_e = raw;
                        cur_env = scope;
                        continue 'dispatch;
                    }
                    syntax.seen.insert((cur_e, cur_env), term);
                    term
                } else if self.same_syntax(term, prefix)? {
                    let mut cur = expr;
                    while cur.tag() == TAG_APP {
                        let arg = cur.b();
                        if self.p.expr(arg).tag() != TAG_BVAR {
                            let v = self.eval(arg, cur_env)?;
                            syntax.params.entry(v).or_insert((arg, cur_env));
                        }
                        cur = self.p.expr(cur.a());
                    }
                    syntax.seen.insert((cur_e, cur_env), marker);
                    marker
                } else {
                    match expr.tag() {
                        TAG_APP => {
                            stack.push(MarkFrame::AppArg {
                                e: cur_e,
                                env: cur_env,
                                arg_e: b,
                            });
                            cur_e = a;
                            continue 'dispatch;
                        }
                        TAG_PI | TAG_LAM => {
                            stack.push(MarkFrame::BinderBody {
                                e: cur_e,
                                env: cur_env,
                                body_e: b,
                                is_pi: expr.tag() == TAG_PI,
                            });
                            cur_e = a;
                            continue 'dispatch;
                        }
                        TAG_LET => {
                            let (ty, rhs) = self.p.lets[a as usize];
                            stack.push(MarkFrame::LetVal {
                                e: cur_e,
                                env: cur_env,
                                rhs_e: rhs,
                                body_e: b,
                            });
                            cur_e = ty;
                            continue 'dispatch;
                        }
                        TAG_PROJ => {
                            let (name, idx) = self.p.projs[a as usize];
                            stack.push(MarkFrame::ProjFinish {
                                e: cur_e,
                                env: cur_env,
                                name,
                                idx,
                            });
                            cur_e = b;
                            continue 'dispatch;
                        }
                        _ => {
                            syntax.seen.insert((cur_e, cur_env), term);
                            term
                        }
                    }
                }
            };

            while let Some(frame) = stack.pop() {
                match frame {
                    MarkFrame::CacheKey { e, env } => {
                        syntax.seen.insert((e, env), result);
                    }
                    MarkFrame::AppArg { e, env, arg_e } => {
                        stack.push(MarkFrame::AppFinish { e, env, f: result });
                        cur_e = arg_e;
                        cur_env = env;
                        continue 'dispatch;
                    }
                    MarkFrame::AppFinish { e, env, f } => {
                        result = self.app(f, result);
                        syntax.seen.insert((e, env), result);
                    }
                    MarkFrame::BinderBody {
                        e,
                        env,
                        body_e,
                        is_pi,
                    } => {
                        let x = self.try_local(result)?;
                        let next = self.push(env, x);
                        stack.push(MarkFrame::BinderFinish { e, env, x, is_pi });
                        cur_e = body_e;
                        cur_env = next;
                        continue 'dispatch;
                    }
                    MarkFrame::BinderFinish { e, env, x, is_pi } => {
                        result = if is_pi {
                            self.abstract_pi(x, result)
                        } else {
                            self.abstract_lam(x, result)
                        };
                        syntax.seen.insert((e, env), result);
                    }
                    MarkFrame::LetVal {
                        e,
                        env,
                        rhs_e,
                        body_e,
                    } => {
                        stack.push(MarkFrame::LetBody {
                            e,
                            env,
                            d: result,
                            body_e,
                        });
                        cur_e = rhs_e;
                        cur_env = env;
                        continue 'dispatch;
                    }
                    MarkFrame::LetBody { e, env, d, body_e } => {
                        let x = self.try_local(d)?;
                        let next = self.push(env, x);
                        stack.push(MarkFrame::LetFinish {
                            e,
                            env,
                            x,
                            value: result,
                        });
                        cur_e = body_e;
                        cur_env = next;
                        continue 'dispatch;
                    }
                    MarkFrame::LetFinish { e, env, x, value } => {
                        result = self.replace(result, x, value)?;
                        syntax.seen.insert((e, env), result);
                    }
                    MarkFrame::ProjFinish { e, env, name, idx } => {
                        result = self.v(Val::Proj(name, idx, result));
                        syntax.seen.insert((e, env), result);
                    }
                }
            }
            return Ok(result);
        }
    }

    fn recursive_field(&mut self, b: &mut Block, t: V, x: V, source: (E, Env)) -> R<Option<Child>> {
        if !self.occurs(b, t, false)? {
            return Ok(None);
        }
        b.rec = true;
        let (binders, target) = self.telescope(t)?;
        for &y in binders.iter() {
            if self.occurs(b, self.local_type(y), false)? {
                return Err(V2Error::invalid(
                    "NEG_OCCURRENCE",
                    "negative recursive occurrence",
                ));
            }
        }
        if !self.occurs(b, target, false)? {
            return Ok(None);
        }
        // Detect reflexivity after `telescope` (`whnf`) so abbreviations/aliases like
        // `abbrev F (X : Type) := Nat -> X` applied to `T` are not missed.
        b.reflexive |= !binders.is_empty();
        let Val::Const(n, us) = self.node(self.head(target)) else {
            return Err(V2Error::invalid(
                "BAD_REC_OCC",
                "unrecognized recursive occurrence",
            ));
        };
        let Some(info) = self.p.ind(n) else {
            return Err(V2Error::invalid(
                "REC_NON_IND",
                "recursion through non-inductive type",
            ));
        };
        let args = self.args(target);
        if args.len() != (info.params + info.indices) as usize {
            return Err(V2Error::invalid(
                "UNSATURATED_REC_TYPE",
                "unsaturated recursive type",
            ));
        }
        let (params, idx) = args.split_at(info.params as usize);
        for &i in idx {
            if self.occurs(b, i, false)? {
                return Err(V2Error::invalid(
                    "REC_IN_INDEX",
                    "recursive occurrence in index",
                ));
            }
        }
        let id = self.p.by_name[n as usize];
        let index = if id >= b.first {
            if id >= b.first + b.count as u32 || params != b.params.as_ref() {
                return Err(V2Error::invalid(
                    "WRONG_REC_PARAM",
                    "wrong recursive parameter",
                ));
            }
            (id - b.first) as usize
        } else {
            for &p in params {
                self.occurs(b, p, true)?;
            }
            let head = self.head(target);
            let prefix = self.apps(head, params);
            let ty = self.known_type(prefix)?;
            let marker = self.try_local(ty)?;
            b.syntax.seen.clear();
            let marked = self.mark_nested(source.0, source.1, prefix, marker, &mut b.syntax)?;
            let (_, reduced) = self.telescope(marked)?;
            if self.head(reduced) != marker {
                return Err(V2Error::invalid(
                    "NESTED_BY_REDUCTION",
                    "nested family introduced by reduction",
                ));
            }
            self.nested_family(b, n, us, params)?
        };
        Ok(Some(Child {
            field: x,
            target: index,
            binders,
            indices: SmallArgs::from_slice(idx),
        }))
    }

    fn constructors(&mut self, b: &mut Block, index: usize, group: Group) -> R<usize> {
        let f = &b.families[index];
        let (n, us, params) = (f.name, f.levels, f.params.clone());
        let info = self
            .p
            .ind(n)
            .ok_or_else(|| V2Error::invalid("MISSING_IND_META", "family must be inductive"))?;
        let direct = index < b.count;
        let mut constructors = Vec::with_capacity(info.ctors.len());
        // Share the opened parameter-telescope environment chain across all constructors of
        // this family so each constructor avoids rebuilding `push(env, p_i)` and intermediate
        // `Val::Pi` closures during `open_params`.
        let mut shared_params_list: Option<List> = None;
        let mut shared_param_envs: SmallArgs = SmallArgs::new();

        for (pos, &name) in info.ctors.iter().enumerate() {
            let Some(c) = self.p.ctor(name) else {
                return Err(V2Error::invalid("MISSING_CTOR", "missing constructor"));
            };
            let d = self
                .p
                .get(name)
                .ok_or_else(|| V2Error::invalid("MISSING_CTOR", "ctor declaration missing"))?;
            if direct {
                let cid = self.p.by_name[name as usize];
                if cid < group.first || cid >= group.end {
                    return Err(V2Error::invalid(
                        "CTOR_WRONG_BLOCK",
                        "constructor from different block",
                    ));
                }
                if d.params != self.p.decls[group.first as usize].params {
                    return Err(V2Error::invalid(
                        "CTOR_LEVEL_MISMATCH",
                        "constructor universe mismatch",
                    ));
                }
            }
            if c.induct != n || c.params != info.params || c.idx != pos as u32 {
                return Err(V2Error::invalid(
                    "BAD_CTOR_META",
                    "bad constructor information",
                ));
            }
            if shared_params_list != Some(d.params) {
                shared_param_envs = SmallArgs::new();
                let mut cur = self.root(d.params, us);
                shared_param_envs.push(cur);
                for &p in params.iter() {
                    cur = self.push(cur, p);
                    shared_param_envs.push(cur);
                }
                shared_params_list = Some(d.params);
            }
            let env = shared_param_envs[0];

            // Fast path: peel all `params.len()` leading raw `TAG_PI` binders directly against
            // the shared `param` locals & environments, avoiding intermediate `Val::Pi`s.
            let mut raw = d.ty;
            let mut all_raw_pis = true;
            for (pi_idx, &p) in params.iter().enumerate() {
                let pi = self.p.expr(raw);
                if pi.tag() != TAG_PI {
                    all_raw_pis = false;
                    break;
                }
                if direct {
                    let dom_ty = self.eval(pi.a(), shared_param_envs[pi_idx])?;
                    let expected = self.local_type(p);
                    if dom_ty != expected {
                        self.sort(dom_ty)?;
                        if !self.eq(dom_ty, expected)? {
                            return Err(V2Error::invalid(
                                "IND_NONUNIFORM_PARAM",
                                "nonuniform parameter type",
                            ));
                        }
                    }
                }
                raw = pi.b();
            }
            let (mut ty, mut raw, mut scope) = if all_raw_pis {
                let scope = shared_param_envs[params.len()];
                (self.eval(raw, scope)?, raw, scope)
            } else {
                let mut ty = self.eval(d.ty, env)?;
                ty = self.open_params(ty, &params, direct)?;
                let (mut r, mut sc) = (d.ty, env);
                for &p in params.iter() {
                    let pi = self.p.expr(r);
                    if pi.tag() != TAG_PI {
                        return Err(V2Error::invalid(
                            "CTOR_MISSING_PARAM",
                            "missing constructor parameter",
                        ));
                    }
                    r = pi.b();
                    sc = self.push(sc, p);
                }
                (ty, r, sc)
            };

            let mut fields = SmallArgs::new();
            let mut children = Vec::new();
            while let Val::Pi(domain, s) = self.node(ty) {
                let l = self.sort(domain)?;
                let universe_ok = if self.p.v320 {
                    b.is_impredicative || self.h.levels.leq(l, b.level)?
                } else {
                    b.level == 0 || self.h.levels.leq(l, b.level)?
                };
                if !universe_ok {
                    return Err(V2Error::invalid(
                        "CTOR_UNIVERSE_TOO_HIGH",
                        "constructor field in too high a universe",
                    ));
                }
                let x = self.arg_local(domain)?;
                let pi = self.p.expr(raw);
                if pi.tag() != TAG_PI {
                    return Err(V2Error::invalid(
                        "CTOR_MISSING_FIELD",
                        "missing constructor field",
                    ));
                }
                if let Some(child) = self.recursive_field(b, domain, x, (pi.a(), scope))? {
                    children.push(child);
                }
                raw = pi.b();
                scope = self.push(scope, x);
                fields.push(x);
                ty = self.inst(s, x)?;
            }
            self.sort(ty)?;

            if fields.len() != c.fields as usize {
                return Err(V2Error::invalid(
                    "CTOR_FIELD_COUNT",
                    "constructor field count mismatch",
                ));
            }
            let args = self.args(ty);
            if !matches!(self.node(self.head(ty)), Val::Const(k, u) if k == n && u == us)
                || args.len() != (info.params + info.indices) as usize
                || !args.starts_with(&params)
            {
                return Err(V2Error::invalid(
                    "CTOR_WRONG_RETURN",
                    "constructor returns the wrong family",
                ));
            }
            let result = SmallArgs::from_slice(&args[params.len()..]);
            for &i in result.iter() {
                if self.occurs(b, i, false)? {
                    return Err(V2Error::invalid(
                        "REC_IN_CTOR_RESULT",
                        "recursive occurrence in constructor result index",
                    ));
                }
            }
            constructors.push(Constructor {
                name,
                fields,
                result,
                children,
            });
        }
        let count = constructors.len();
        b.families[index].constructors = constructors;
        Ok(count)
    }

    fn eliminates_into_type(&mut self, b: &Block) -> R<bool> {
        if self.h.levels.nonzero(b.level) {
            return Ok(true);
        }
        if b.families.len() != 1 {
            return Ok(false);
        }
        let ctors = &b.families[0].constructors;
        if ctors.is_empty() {
            return Ok(true);
        }
        if ctors.len() != 1 {
            return Ok(false);
        }
        let c = &ctors[0];
        for &x in c.fields.iter() {
            if !c.result.contains(&x) && !self.prop(self.local_type(x))? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn motive(&mut self, f: &Family, sort: V) -> R<V> {
        let ty = self.apps(f.prefix, &f.indices);
        let target = self.try_local(ty)?;
        let body = self.abstract_pi(target, sort);
        let motive = self.pis(&f.indices, body);
        self.try_local(motive)
    }

    fn branch(&mut self, f: &Family, i: usize, c: &Constructor, motives: &[V]) -> R<V> {
        let h = self.v(Val::Const(c.name, f.levels));
        let k = self.apps(h, &f.params);
        let value = self.apps(k, &c.fields);
        let target = self.apps(motives[i], &c.result);
        let mut out = self.app(target, value);
        for child in c.children.iter().rev() {
            let m = self.apps(motives[child.target], &child.indices);
            let arg = self.apps(child.field, &child.binders);
            let ih = self.app(m, arg);
            let ih = self.pis(&child.binders, ih);
            let ih = self.try_local(ih)?;
            out = self.abstract_pi(ih, out);
        }
        let ty = self.pis(&c.fields, out);
        self.try_local(ty)
    }

    fn rule_rhs(&mut self, c: &Constructor, minor: V, binders: &[V], recursors: &[V]) -> V {
        let mut args = SmallArgs::from_slice(&c.fields);
        for child in &c.children {
            let r = self.apps(recursors[child.target], &child.indices);
            let arg = self.apps(child.field, &child.binders);
            let call = self.app(r, arg);
            let ih = self.lams(&child.binders, call);
            args.push(ih);
        }
        let body = self.apps(minor, &args);
        let body = self.lams(&c.fields, body);
        self.lams(binders, body)
    }

    fn recursors(&mut self, b: Block, ds: &[DeclEntry], block_names: &[Name]) -> R<()> {
        if ds.len() != b.families.len() {
            return Err(V2Error::invalid("REC_COUNT", "missing or extra recursor"));
        }
        let params = self.p.decl_lists.get(self.p.decls[b.first as usize].params);
        let large = if self.p.v320 {
            b.has_large_elim
        } else {
            self.eliminates_into_type(&b)?
        };
        let k = if self.p.v320 {
            b.is_k
        } else {
            b.level == 0
                && b.families.len() == 1
                && b.families[0].constructors.len() == 1
                && b.families[0].constructors[0].fields.is_empty()
        };
        let rec_params = self.p.decl_lists.get(ds[0].params);
        if rec_params.get(usize::from(large)..) != Some(params) {
            return Err(V2Error::invalid(
                "REC_LEVEL_PARAMS",
                "wrong recursor universe parameters",
            ));
        }
        let level = if large {
            if params.contains(&rec_params[0]) {
                return Err(V2Error::invalid(
                    "REC_UNIVERSE_NAME",
                    "recursor motive universe parameter collides with inductive level parameters",
                ));
            }
            self.h.levels.param(rec_params[0])
        } else {
            0
        };

        let (us, env) = self.fresh(ds[0]);
        let codomain = self.v(Val::Sort(level));
        let motives: Vec<V> = b
            .families
            .iter()
            .map(|f| self.motive(f, codomain))
            .collect::<R<Vec<V>>>()?;
        let mut minors = Vec::new();
        for (i, f) in b.families.iter().enumerate() {
            for c in &f.constructors {
                minors.push(self.branch(f, i, c, &motives)?);
            }
        }

        let mut binders = b.params.to_vec();
        binders.extend_from_slice(&motives);
        binders.extend_from_slice(&minors);

        let mut recursors = Vec::with_capacity(b.families.len());
        let mut entries = Vec::with_capacity(b.families.len());
        for (i, f) in b.families.iter().enumerate() {
            let expected_name = if i < b.count {
                self.p.lookup_child_str(f.name, "rec")
            } else {
                let suffix = format!("rec_{}", i - b.count + 1);
                self.p.lookup_child_str(b.families[0].name, &suffix)
            };
            let Some(&d) = ds.iter().find(|d| Some(d.name) == expected_name) else {
                return Err(V2Error::invalid(
                    "REC_CANONICAL_NAME",
                    "expected canonical recursor name",
                ));
            };
            let DeclKind::Rec(id) = d.kind else {
                return Err(V2Error::invalid("MISSING_REC", "missing recursor"));
            };
            let r = &self.p.recs[id as usize];
            if r.all.as_ref() != block_names {
                return Err(V2Error::invalid(
                    "REC_FORGED_ALL",
                    format!(
                        "recursor `all` list mismatch for {}",
                        self.p.display_name(d.name)
                    ),
                ));
            }
            let expected_rules_len = if self.p.v320 && !large {
                0
            } else {
                f.constructors.len()
            };
            if d.params != ds[0].params
                || r.k != k
                || r.params as usize != b.params.len()
                || r.indices as usize != f.indices.len()
                || r.motives as usize != motives.len()
                || r.minors as usize != minors.len()
                || r.rules.len() != expected_rules_len
            {
                return Err(V2Error::invalid(
                    "BAD_REC_META",
                    format!(
                        "inconsistent recursor metadata for {}",
                        self.p.display_name(d.name)
                    ),
                ));
            }
            let ty = self.apps(f.prefix, &f.indices);
            let major = self.try_local(ty)?;
            let m = self.apps(motives[i], &f.indices);
            let body = self.app(m, major);
            let result = self.abstract_pi(major, body);
            let result = self.pis(&f.indices, result);
            let expected = self.pis(&binders, result);
            let actual = self.eval(d.ty, env)?;
            if !self.same_syntax(expected, actual)? {
                return Err(V2Error::invalid(
                    "INVALID_REC_TYPE",
                    format!("invalid recursor type {}", self.p.display_name(d.name)),
                ));
            }
            let h = self.v(Val::Const(d.name, us));
            recursors.push(self.apps(h, &binders));
            entries.push(r);
        }

        if !(self.p.v320 && !large) {
            let mut next = 0usize;
            for (r, f) in entries.iter().zip(&b.families) {
                for (rule, c) in r.rules.iter().zip(&f.constructors) {
                    if rule.ctor != c.name || rule.fields as usize != c.fields.len() {
                        return Err(V2Error::invalid(
                            "INVALID_REC_RULE_META",
                            "invalid rule metadata",
                        ));
                    }
                    let expected = self.rule_rhs(c, minors[next], &binders, &recursors);
                    let rhs = self.eval(rule.rhs, env)?;
                    if !self.same_syntax(expected, rhs)? {
                        return Err(V2Error::invalid(
                            "INVALID_IOTA_RULE",
                            format!("invalid iota rule for {}", self.p.display_name(c.name)),
                        ));
                    }
                    next += 1;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn inductive(&mut self, g: Group) -> R<()> {
        let ds = &self.p.decls[g.first as usize..g.end as usize];
        let count = ds
            .iter()
            .take_while(|d| matches!(d.kind, DeclKind::Ind(_)))
            .count();
        if count == 0 {
            return Err(V2Error::invalid("EMPTY_IND_BLOCK", "empty inductive block"));
        }
        let block_names: Vec<Name> = ds[..count].iter().map(|d| d.name).collect();
        let mut block_impredicative = false;
        let mut block_is_k = false;
        let mut block_large_elim = false;
        for (i, &d) in ds[..count].iter().enumerate() {
            let ind = self
                .p
                .ind(d.name)
                .ok_or_else(|| V2Error::invalid("MISSING_IND_META", "inductive header missing"))?;
            if ind.all.as_ref() != block_names.as_slice() {
                return Err(V2Error::invalid(
                    "IND_FORGED_ALL",
                    format!(
                        "inductive `all` list mismatch for {}",
                        self.p.display_name(d.name)
                    ),
                ));
            }
            if self.p.v320 {
                if !ind.has_explicit_v320() {
                    return Err(V2Error::invalid(
                        "BAD_IND_FLAGS",
                        format!(
                            "missing format 3.2.0 inductive flags for {}",
                            self.p.display_name(d.name)
                        ),
                    ));
                }
                if i == 0 {
                    block_impredicative = ind.is_impredicative();
                    block_is_k = ind.is_k();
                    block_large_elim = ind.has_large_elim();
                } else if ind.is_impredicative() != block_impredicative
                    || ind.is_k() != block_is_k
                    || ind.has_large_elim() != block_large_elim
                {
                    return Err(V2Error::invalid(
                        "BAD_IND_FLAGS",
                        format!(
                            "mutually defined inductive {} disagrees on isImpredicative/isK/hasLargeElim",
                            self.p.display_name(d.name)
                        ),
                    ));
                }
            }
        }

        let us = self.h.levels.fresh(self.p, ds[0].params);
        let mut b = Block {
            syntax: NestedSyntax::default(),
            first: g.first,
            count,
            recursors: ds
                .iter()
                .rev()
                .take_while(|d| matches!(d.kind, DeclKind::Rec(_)))
                .count(),
            params: SmallArgs::new(),
            level: 0,
            families: Vec::with_capacity(count),
            rec: false,
            reflexive: false,
            is_impredicative: block_impredicative,
            is_k: block_is_k,
            has_large_elim: block_large_elim,
        };

        for (i, &d) in ds[..count].iter().enumerate() {
            if d.params != ds[0].params {
                return Err(V2Error::invalid(
                    "IND_LEVEL_PARAMS",
                    "inconsistent universe parameters in mutual inductive block",
                ));
            }
            let (f, l) = self.family(d, us, b.params.clone(), i == 0, true, None)?;
            if i == 0 {
                b.params = f.params.clone();
                b.level = l;
                if self.p.v320 && b.is_impredicative && !self.h.levels.leq(b.level, 0)? {
                    return Err(V2Error::invalid(
                        "BAD_IND_FLAGS",
                        format!(
                            "impredicative inductive {} must live in Prop",
                            self.p.display_name(d.name)
                        ),
                    ));
                }
            } else if !self.h.levels.eq(b.level, l)? {
                return Err(V2Error::invalid(
                    "MUTUAL_UNIVERSE_MISMATCH",
                    "mutual inductive types in different universes",
                ));
            }
            b.families.push(f);
        }

        self.limit = g.first + count as u32;
        let mut ctors = 0usize;
        let mut i = 0usize;
        while i < b.families.len() {
            let n = self.constructors(&mut b, i, g)?;
            if i < count {
                ctors += n;
            }
            i += 1;
        }

        for &d in &ds[..count] {
            let ind = self.p.ind(d.name).ok_or_else(|| {
                V2Error::invalid("MISSING_IND_META", "inductive metadata missing")
            })?;
            let reflexive_bad = !self.p.v320 && b.reflexive != ind.reflexive;
            if ind.nested as usize != b.families.len() - count || b.rec != ind.rec || reflexive_bad
            {
                return Err(V2Error::invalid(
                    "BAD_IND_FLAGS",
                    format!(
                        "incorrect inductive flags for {}: nested={}, rec={}, reflexive={}",
                        self.p.display_name(d.name),
                        b.families.len() - count,
                        b.rec,
                        b.reflexive
                    ),
                ));
            }
            if self.p.v320 {
                if !ind.has_projections() {
                    if ind.has_eta() {
                        return Err(V2Error::invalid(
                            "BAD_IND_FLAGS",
                            format!(
                                "inductive {} cannot have eta without projections",
                                self.p.display_name(d.name)
                            ),
                        ));
                    }
                } else {
                    if ind.ctors.len() != 1 || ind.indices != 0 || b.is_impredicative {
                        return Err(V2Error::invalid(
                            "BAD_IND_FLAGS",
                            format!(
                                "inductive {} is ineligible for hasProjections",
                                self.p.display_name(d.name)
                            ),
                        ));
                    }
                    if ind.has_eta() && b.rec {
                        return Err(V2Error::invalid(
                            "BAD_IND_FLAGS",
                            format!(
                                "recursive inductive {} cannot have hasEta",
                                self.p.display_name(d.name)
                            ),
                        ));
                    }
                }
            }
        }

        if self.p.v320 {
            if b.is_k {
                let k_valid = b.families.len() == 1
                    && self.h.levels.leq(b.level, 0)?
                    && b.families[0].constructors.len() == 1
                    && b.families[0].constructors[0].fields.is_empty();
                if !k_valid {
                    return Err(V2Error::invalid(
                        "BAD_IND_FLAGS",
                        format!(
                            "inductive {} is ineligible for isK",
                            self.p.display_name(ds[0].name)
                        ),
                    ));
                }
            }
            if b.has_large_elim {
                if b.is_impredicative {
                    return Err(V2Error::invalid(
                        "BAD_IND_FLAGS",
                        format!(
                            "impredicative inductive {} cannot have large elimination",
                            self.p.display_name(ds[0].name)
                        ),
                    ));
                }
                if !self.h.levels.nonzero(b.level) {
                    let first_ind = self.p.ind(ds[0].name).ok_or_else(|| {
                        V2Error::invalid("MISSING_IND_META", "inductive metadata missing")
                    })?;
                    let nctors = b.families[0].constructors.len();
                    let ok = b.families.len() == 1
                        && (nctors == 0 || (nctors == 1 && (first_ind.has_eta() || b.is_k)));
                    if !ok {
                        return Err(V2Error::invalid(
                            "BAD_IND_FLAGS",
                            format!(
                                "inductive {} is ineligible for hasLargeElim",
                                self.p.display_name(ds[0].name)
                            ),
                        ));
                    }
                }
            }
        }

        if ds.len() < count + ctors
            || !ds[count..count + ctors]
                .iter()
                .all(|d| matches!(d.kind, DeclKind::Ctor(_)))
        {
            return Err(V2Error::invalid(
                "UNEXPECTED_CTORS",
                "unexpected constructors in inductive block",
            ));
        }

        self.limit = g.end;
        self.recursors(b, &ds[count + ctors..], &block_names)
    }
}

#[cfg(test)]
mod mark_nested_tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::types::{BinderInfo, Decl, LevelId, NameId};
    use crate::{CheckPolicy, OwnedProgram, Primitives, SharedNaturals};

    #[test]
    fn issue508_deep_nested_mark_nested_iterative_exceeds_native_depth() {
        // Construct a 1,250-deep nested `Pi`/`App` chain wrapping a target `Box T` prefix
        // (exceeding `NATIVE_DEPTH_LIMIT = 1024`) and run `mark_nested` on a 1 MiB stack.
        let handle = std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let mut a = GlobalArena::new();
                let prop = a.intern_sort(LevelId::ZERO);
                let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
                let n_box = a.intern_name_str(NameId::ANONYMOUS, "Box");
                let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
                let box_ty = a.intern_forall(nx, prop, prop, BinderInfo::Default);
                a.push_decl(Decl::Axiom {
                    name: n_box,
                    level_params: Box::default(),
                    ty: box_ty,
                    is_unsafe: false,
                });
                a.push_decl(Decl::Axiom {
                    name: n_t,
                    level_params: Box::default(),
                    ty: prop,
                    is_unsafe: false,
                });
                let c_box = a.intern_const(n_box, &[]);
                let c_t = a.intern_const(n_t, &[]);
                let target = a.intern_app(c_box, c_t);
                // Wrap `target` in 1,250 nested `Pi (_ : Prop), ...` binders.
                let mut deep = target;
                for _ in 0..1_250 {
                    deep = a.intern_forall(nx, prop, deep, BinderInfo::Default);
                }

                let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
                let view = owned.view(&a);
                let prim = Primitives::new(&view);
                let nats = SharedNaturals::default();
                let mut c = Check::new(&view, prim, &nats);
                c.limit = view.decls.len() as u32;

                let prefix = c.eval(target.0, 0).unwrap();
                let v_prop = c.v(Val::Sort(0));
                let marker = c.local(v_prop);
                let mut syntax = NestedSyntax::default();
                let marked = c
                    .mark_nested(deep.0, 0, prefix, marker, &mut syntax)
                    .expect("iterative mark_nested must handle depth > NATIVE_DEPTH_LIMIT");

                // Peel all 1,250 `Val::Pi` binders and confirm the innermost leaf became `marker`.
                let mut cur = marked;
                for _ in 0..1_250 {
                    let Val::Pi(_, s) = c.node(cur) else {
                        panic!("expected Val::Pi while peeling deep marked chain");
                    };
                    cur = c.inst(s, v_prop).unwrap();
                }
                assert_eq!(cur, marker);
            })
            .expect("spawn 1 MiB stack test thread");
        handle.join().expect("1 MiB stack thread panicked");
    }
}
