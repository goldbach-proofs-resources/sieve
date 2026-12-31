//! Weak-head normalization (`core`, `whnf`, `delta`, `iota`, `Quot`) in the `Val` domain.
//!
//! All reduction results are memoized directly into the flat `Heap::slots[v].memo`
//! table (`core`, `wh`, `delta`) with zero hash lookups.

use crate::heap::{
    ProjDefCacheSlot, ProjStepSlot, PROJ_DEF_BF_BIT, PROJ_DEF_BF_KNOWN_BIT, PROJ_DEF_EXTRA_BIT,
    PROJ_DEF_PEELED_MASK, PROJ_STEP_BITS,
};
use crate::nat::NatStep;
use crate::source::{
    is_def_body_binder_free, DeclEntry, DeclKind, DefFast, List, Name, RecEntry, RecRuleEntry,
    SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, NAME_FLAG_CTOR, NAME_FLAG_CTOR_DEF, NAME_FLAG_DEF,
    NAME_FLAG_IND, NAME_FLAG_QUOT_ELIM, NAME_FLAG_REC, NAME_FLAG_THM, OPEN_LEVELS, TAG_APP,
    TAG_BVAR, TAG_CONST, TAG_LAM, TAG_PROJ,
};
use crate::types::QuotKind;
use crate::{
    Check, Env, SmallArgs, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V,
};

/// Single-register 4-byte result for `core` reduction steps:
/// - `0`: cold error stored in `Check::last_err`
/// - `v` (`1 <= v < ABS`): `Done(v)`
/// - `v | ABS`: `Continue(v)`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct CoreRes(pub(crate) u32);

impl CoreRes {
    pub(crate) const ERR: Self = Self(0);

    #[inline(always)]
    pub(crate) const fn done(v: V) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub(crate) const fn cont(v: V) -> Self {
        Self(v | ABS)
    }

    #[inline(always)]
    pub(crate) const fn is_err(self) -> bool {
        self.0 == 0
    }

    #[inline(always)]
    pub(crate) const fn is_cont(self) -> bool {
        (self.0 & ABS) != 0
    }

    #[inline(always)]
    pub(crate) const fn val(self) -> V {
        self.0 & !ABS
    }
}

pub(crate) enum CoreStep {
    Done(V),
    Continue(V),
}

enum FastProjPeel {
    Proj(Name, u32, V),
    Id(V),
}

impl Check<'_> {
    /// Inline `TAG_BVAR` fast path for binder-free arguments, avoiding a recursive frame on
    /// direct parameter references.
    #[inline(always)]
    fn eval_binder_free_v(&mut self, e: E, root: Env, start: usize, arity: usize) -> V {
        let node = self.p.node(e);
        let expr = node.expr();
        if expr.tag() == TAG_BVAR {
            return self.h.args[start + arity - 1 - expr.b() as usize];
        }
        self.eval_binder_free_loaded_v(e, expr, node.uses, root, start, arity)
    }

    #[cold]
    #[inline(never)]
    fn eval_binder_free_wide_v(
        &mut self,
        mut cur_e: E,
        stack: &[V; 16],
        root: Env,
        start: usize,
        arity: usize,
    ) -> V {
        let mut rev_args = SmallArgs::from_slice(stack);
        rev_args.reverse();
        let mut cur = self.p.node(cur_e);
        loop {
            let arg = self.eval_binder_free_v(cur.b(), root, start, arity);
            if arg == 0 {
                return 0;
            }
            rev_args.push(arg);
            cur_e = cur.a();
            cur = self.p.node(cur_e);
            if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                break;
            }
        }
        if cur.tag() == TAG_CONST {
            let head = self.eval_const_head_v(cur_e, cur.expr(), cur.uses, root);
            if head == 0 {
                return 0;
            }
            rev_args.reverse();
            return self.apps_non_app(head, &rev_args);
        }
        let head = if cur.tag() == TAG_BVAR {
            self.h.args[start + arity - 1 - cur.b() as usize]
        } else {
            self.eval_binder_free_loaded_v(cur_e, cur.expr(), cur.uses, root, start, arity)
        };
        if head == 0 {
            return 0;
        }
        rev_args.reverse();
        self.apps(head, &rev_args)
    }

    /// Single-pass zero-`Binding` evaluator for build-time-classified binder-free `Def` RHS bodies
    /// and compiled telescope return types (`RET_BINDER_FREE`).
    #[inline(never)]
    pub(crate) fn eval_binder_free_loaded_v(
        &mut self,
        e: E,
        expr: crate::source::SrcExpr,
        u: u32,
        root: Env,
        start: usize,
        arity: usize,
    ) -> V {
        match expr.tag() {
            TAG_PROJ => {
                if (u & BVAR_MASK) == 0 {
                    return self.eval_loaded_non_bvar_v(
                        e,
                        expr,
                        u,
                        if (u & OPEN_LEVELS) != 0 { root } else { 0 },
                    );
                }
                let (n, idx) = self.p.projs[expr.a() as usize];
                let inner = self.eval_binder_free_v(expr.b(), root, start, arity);
                if inner == 0 {
                    return 0;
                }
                self.v_proj(n, idx, inner)
            }
            TAG_APP => {
                if (u & BVAR_MASK) == 0 {
                    return self.eval_loaded_non_bvar_v(
                        e,
                        expr,
                        u,
                        if (u & OPEN_LEVELS) != 0 { root } else { 0 },
                    );
                }
                let last = self.eval_binder_free_v(expr.b(), root, start, arity);
                if last == 0 {
                    return 0;
                }
                let mut f_e = expr.a();
                let mut cur = self.p.node(f_e);
                if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                    if cur.tag() == TAG_CONST {
                        let head = self.eval_const_head_v(f_e, cur.expr(), cur.uses, root);
                        if head == 0 {
                            return 0;
                        }
                        return self.reg1(head, last);
                    }
                    let head = if cur.tag() == TAG_BVAR {
                        self.h.args[start + arity - 1 - cur.b() as usize]
                    } else {
                        self.eval_binder_free_loaded_v(
                            f_e,
                            cur.expr(),
                            cur.uses,
                            root,
                            start,
                            arity,
                        )
                    };
                    if head == 0 {
                        return 0;
                    }
                    return self.app(head, last);
                }
                let b = self.eval_binder_free_v(cur.b(), root, start, arity);
                if b == 0 {
                    return 0;
                }
                f_e = cur.a();
                cur = self.p.node(f_e);
                if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                    if cur.tag() == TAG_CONST {
                        let head = self.eval_const_head_v(f_e, cur.expr(), cur.uses, root);
                        if head == 0 {
                            return 0;
                        }
                        return self.reg2(head, b, last);
                    }
                    let head = if cur.tag() == TAG_BVAR {
                        self.h.args[start + arity - 1 - cur.b() as usize]
                    } else {
                        self.eval_binder_free_loaded_v(
                            f_e,
                            cur.expr(),
                            cur.uses,
                            root,
                            start,
                            arity,
                        )
                    };
                    if head == 0 {
                        return 0;
                    }
                    return self.app2(head, b, last);
                }
                let c = self.eval_binder_free_v(cur.b(), root, start, arity);
                if c == 0 {
                    return 0;
                }
                f_e = cur.a();
                cur = self.p.node(f_e);
                if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                    if cur.tag() == TAG_CONST {
                        let head = self.eval_const_head_v(f_e, cur.expr(), cur.uses, root);
                        if head == 0 {
                            return 0;
                        }
                        return self.reg_fixed(head, &[c, b, last]);
                    }
                    let head = if cur.tag() == TAG_BVAR {
                        self.h.args[start + arity - 1 - cur.b() as usize]
                    } else {
                        self.eval_binder_free_loaded_v(
                            f_e,
                            cur.expr(),
                            cur.uses,
                            root,
                            start,
                            arity,
                        )
                    };
                    if head == 0 {
                        return 0;
                    }
                    return self.fixed(head, &[c, b, last]);
                }
                let d = self.eval_binder_free_v(cur.b(), root, start, arity);
                if d == 0 {
                    return 0;
                }
                f_e = cur.a();
                cur = self.p.node(f_e);
                if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                    if cur.tag() == TAG_CONST {
                        let head = self.eval_const_head_v(f_e, cur.expr(), cur.uses, root);
                        if head == 0 {
                            return 0;
                        }
                        return self.reg_fixed(head, &[d, c, b, last]);
                    }
                    let head = if cur.tag() == TAG_BVAR {
                        self.h.args[start + arity - 1 - cur.b() as usize]
                    } else {
                        self.eval_binder_free_loaded_v(
                            f_e,
                            cur.expr(),
                            cur.uses,
                            root,
                            start,
                            arity,
                        )
                    };
                    if head == 0 {
                        return 0;
                    }
                    return self.fixed(head, &[d, c, b, last]);
                }
                let mut stack = [0u32; 16];
                stack[15] = last;
                stack[14] = b;
                stack[13] = c;
                stack[12] = d;
                for at in (0..12).rev() {
                    let arg = self.eval_binder_free_v(cur.b(), root, start, arity);
                    if arg == 0 {
                        return 0;
                    }
                    stack[at] = arg;
                    f_e = cur.a();
                    cur = self.p.node(f_e);
                    if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                        if cur.tag() == TAG_CONST {
                            let head = self.eval_const_head_v(f_e, cur.expr(), cur.uses, root);
                            if head == 0 {
                                return 0;
                            }
                            return self.apps_non_app_5plus(head, &stack[at..]);
                        }
                        let head = if cur.tag() == TAG_BVAR {
                            self.h.args[start + arity - 1 - cur.b() as usize]
                        } else {
                            self.eval_binder_free_loaded_v(
                                f_e,
                                cur.expr(),
                                cur.uses,
                                root,
                                start,
                                arity,
                            )
                        };
                        if head == 0 {
                            return 0;
                        }
                        return self.apps_5plus_general(head, &stack[at..]);
                    }
                }
                self.eval_binder_free_wide_v(f_e, &stack, root, start, arity)
            }
            _ => self.eval_loaded_non_bvar_v(
                e,
                expr,
                u,
                if (u & OPEN_LEVELS) != 0 { root } else { 0 },
            ),
        }
    }

    #[cold]
    #[inline(never)]
    fn eval_binder_free_with_tail_wide_v(
        &mut self,
        e: E,
        root: Env,
        start: usize,
        arity: usize,
        tail_start: usize,
        tail_len: usize,
    ) -> V {
        let mut rev_args = SmallArgs::new();
        let mut cur_e;
        let mut cur = self.p.node(e);
        loop {
            let arg = self.eval_binder_free_v(cur.b(), root, start, arity);
            if arg == 0 {
                return 0;
            }
            rev_args.push(arg);
            cur_e = cur.a();
            cur = self.p.node(cur_e);
            if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                break;
            }
        }
        let is_const = cur.tag() == TAG_CONST;
        let head = if is_const {
            self.eval_const_head_v(cur_e, cur.expr(), cur.uses, root)
        } else if cur.tag() == TAG_BVAR {
            self.h.args[start + arity - 1 - cur.b() as usize]
        } else {
            self.eval_binder_free_loaded_v(cur_e, cur.expr(), cur.uses, root, start, arity)
        };
        if head == 0 {
            return 0;
        }
        rev_args.reverse();
        for j in 0..tail_len {
            rev_args.push(self.h.args[tail_start + j]);
        }
        if is_const {
            self.apps_non_app(head, &rev_args)
        } else {
            self.apps(head, &rev_args)
        }
    }

    /// Fused single-registration binder-free body evaluation when trailing args
    /// `self.h.args[tail_start..tail_start+tail_len]` follow an open `TAG_APP` body,
    /// avoiding an intermediate `Val::App` + `apps_from_span_extend` copy.
    fn eval_binder_free_with_tail_v(
        &mut self,
        e: E,
        root: Env,
        start: usize,
        arity: usize,
        tail_start: usize,
        tail_len: usize,
    ) -> V {
        let node = self.p.node(e);
        let expr = node.expr();
        if expr.tag() == TAG_APP && (node.uses & BVAR_MASK) != 0 {
            if tail_len < 16 {
                let mut stack = [0u32; 16];
                let tail_base = 16 - tail_len;
                stack[tail_base..16]
                    .copy_from_slice(&self.h.args[tail_start..tail_start + tail_len]);
                let mut cur_e = e;
                let mut cur = node;
                let mut at = tail_base;
                while at > 0 {
                    at -= 1;
                    let arg = self.eval_binder_free_v(cur.b(), root, start, arity);
                    if arg == 0 {
                        return 0;
                    }
                    stack[at] = arg;
                    cur_e = cur.a();
                    cur = self.p.node(cur_e);
                    if cur.tag() != TAG_APP || (cur.uses & BVAR_MASK) == 0 {
                        let args = &stack[at..];
                        if cur.tag() == TAG_CONST {
                            let head = self.eval_const_head_v(cur_e, cur.expr(), cur.uses, root);
                            if head == 0 {
                                return 0;
                            }
                            return self.apps_non_app(head, args);
                        }
                        let head = if cur.tag() == TAG_BVAR {
                            self.h.args[start + arity - 1 - cur.b() as usize]
                        } else {
                            self.eval_binder_free_loaded_v(
                                cur_e,
                                cur.expr(),
                                cur.uses,
                                root,
                                start,
                                arity,
                            )
                        };
                        if head == 0 {
                            return 0;
                        }
                        return self.apps(head, args);
                    }
                }
                // `stack[0..16]` already holds the 16 rightmost arguments (body suffix + tail)
                // in forward order and `cur_e` is the remaining open `TAG_APP` spine.
                return self.eval_binder_free_wide_v(cur_e, &stack, root, start, arity);
            }
            return self
                .eval_binder_free_with_tail_wide_v(e, root, start, arity, tail_start, tail_len);
        }
        let body = if expr.tag() == TAG_BVAR {
            self.h.args[start + arity - 1 - expr.b() as usize]
        } else {
            self.eval_binder_free_loaded_v(e, expr, node.uses, root, start, arity)
        };
        if body == 0 {
            return 0;
        }
        self.apps_from_span(body, tail_start, tail_len)
    }

    #[inline(always)]
    fn eval_binder_free(&mut self, e: E, root: Env, start: usize, arity: usize) -> R<V> {
        let v = self.eval_binder_free_v(e, root, start, arity);
        self.ok_v(v)
    }

    /// Walk-first application of a checked source expression body directly to
    /// `self.h.args[start..start+len]`, returning `V` (`0` = error in `last_err`).
    pub(crate) fn apply_source_span_v(
        &mut self,
        e: E,
        mut env: Env,
        start: usize,
        len: usize,
    ) -> V {
        let mut body_e = e;
        let mut peeled = 0usize;
        let mut body_slot = self.p.node(body_e);
        let mut body_node = body_slot.expr();
        while peeled < len && body_node.tag() == TAG_LAM {
            body_e = body_node.b();
            peeled += 1;
            body_slot = self.p.node(body_e);
            body_node = body_slot.expr();
        }
        let body_u = body_slot.uses;
        if peeled > 0 {
            if body_node.tag() == TAG_BVAR {
                let idx = body_node.b() as usize;
                let arg = if idx < peeled {
                    self.h.args[start + peeled - 1 - idx]
                } else {
                    let v = self.slot_v(env, (idx - peeled) as u32);
                    if v == 0 {
                        return 0;
                    }
                    v
                };
                return self.apps_from_span(arg, start + peeled, len - peeled);
            } else if body_node.tag() == TAG_PROJ {
                let inner = self.p.expr(body_node.b());
                if inner.tag() == TAG_BVAR {
                    let idx = inner.b() as usize;
                    if idx < peeled {
                        let (n, field) = self.p.projs[body_node.a() as usize];
                        let arg = self.h.args[start + peeled - 1 - idx];
                        let pv = self.v_proj(n, field, arg);
                        return self.apps_from_span(pv, start + peeled, len - peeled);
                    }
                }
            }
            if (body_u & BVAR_MASK) == 0 {
                let root_sub = if (body_u & OPEN_LEVELS) != 0 {
                    self.h.roots[self.h.env[env as usize].sub as usize]
                } else {
                    0
                };
                let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, root_sub);
                if body == 0 {
                    return 0;
                }
                return self.apps_from_span(body, start + peeled, len - peeled);
            }
            if (body_u & HIGH_USE) == 0 {
                let need = body_u & BVAR_MASK;
                let max_bvar = (u32::BITS - 1 - need.leading_zeros()) as usize;
                if max_bvar < peeled {
                    let mut cur_env = if (body_u & OPEN_LEVELS) != 0 {
                        self.h.roots[self.h.env[env as usize].sub as usize]
                    } else {
                        0
                    };
                    for bvar in (0..=max_bvar).rev() {
                        let slot = if (need & (1u32 << bvar)) != 0 {
                            self.h.args[start + peeled - 1 - bvar]
                        } else {
                            1
                        };
                        cur_env = self.push(cur_env, slot);
                    }
                    let body = if body_node.tag() == TAG_BVAR {
                        self.slot_v(cur_env, body_node.b())
                    } else {
                        self.eval_loaded_non_bvar_v(body_e, body_node, body_u, cur_env)
                    };
                    if body == 0 {
                        return 0;
                    }
                    return self.apps_from_span(body, start + peeled, len - peeled);
                }
            }
            let mut cur_e = e;
            for i in 0..peeled {
                let next_e = self.p.expr(cur_e).b();
                let arg = self.h.args[start + i];
                env = self.extend(env, arg, next_e);
                cur_e = next_e;
            }
        }
        let body = if body_node.tag() == TAG_BVAR {
            self.slot_v(env, body_node.b())
        } else {
            self.eval_loaded_non_bvar_v(body_e, body_node, body_u, env)
        };
        if body == 0 {
            return 0;
        }
        self.apps_from_span(body, start + peeled, len - peeled)
    }

    /// Outlined multi-lambda beta reduction for `Val::Lam(_, Scope(s0, s1))` applied to
    /// `self.h.args[start..start+len]` (`len >= 1`), peeling nested `TAG_LAM`s before ever
    /// extending `s1` so bodies whose free `BVar`s all lie within the peeled args drop `s1`
    /// without allocating intermediate `Binding`s.
    #[inline(never)]
    fn apply_lam_scope_span_v(&mut self, s0: E, s1: Env, start: usize, len: usize) -> V {
        let mut body_e = s0;
        let mut peeled = 1usize;
        let mut body_slot = self.p.node(body_e);
        let mut body_node = body_slot.expr();
        while peeled < len && body_node.tag() == TAG_LAM {
            body_e = body_node.b();
            peeled += 1;
            body_slot = self.p.node(body_e);
            body_node = body_slot.expr();
        }
        let body_u = body_slot.uses;
        if body_node.tag() == TAG_BVAR {
            let idx = body_node.b() as usize;
            let arg = if idx < peeled {
                self.h.args[start + peeled - 1 - idx]
            } else {
                let v = self.slot_v(s1, (idx - peeled) as u32);
                if v == 0 {
                    return 0;
                }
                v
            };
            return self.apps_from_span(arg, start + peeled, len - peeled);
        } else if body_node.tag() == TAG_PROJ {
            let inner = self.p.expr(body_node.b());
            if inner.tag() == TAG_BVAR {
                let idx = inner.b() as usize;
                if idx < peeled {
                    let (n, field) = self.p.projs[body_node.a() as usize];
                    let arg = self.h.args[start + peeled - 1 - idx];
                    let pv = self.v_proj(n, field, arg);
                    return self.apps_from_span(pv, start + peeled, len - peeled);
                }
            }
        }
        if (body_u & BVAR_MASK) == 0 {
            let root_sub = if (body_u & OPEN_LEVELS) != 0 {
                self.h.roots[self.h.env[s1 as usize].sub as usize]
            } else {
                0
            };
            let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, root_sub);
            if body == 0 {
                return 0;
            }
            return self.apps_from_span(body, start + peeled, len - peeled);
        }
        if (body_u & HIGH_USE) == 0 {
            let need = body_u & BVAR_MASK;
            let max_bvar = (u32::BITS - 1 - need.leading_zeros()) as usize;
            if max_bvar < peeled {
                let mut cur_env = if (body_u & OPEN_LEVELS) != 0 {
                    self.h.roots[self.h.env[s1 as usize].sub as usize]
                } else {
                    0
                };
                for bvar in (0..=max_bvar).rev() {
                    let slot = if (need & (1u32 << bvar)) != 0 {
                        self.h.args[start + peeled - 1 - bvar]
                    } else {
                        1
                    };
                    cur_env = self.push(cur_env, slot);
                }
                let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, cur_env);
                if body == 0 {
                    return 0;
                }
                return self.apps_from_span(body, start + peeled, len - peeled);
            }
        }
        let mut env = self.extend(s1, self.h.args[start], s0);
        let mut cur_e = s0;
        for j in 1..peeled {
            let next_e = self.p.expr(cur_e).b();
            let arg = self.h.args[start + j];
            env = self.extend(env, arg, next_e);
            cur_e = next_e;
        }
        let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, env);
        if body == 0 {
            return 0;
        }
        self.apps_from_span(body, start + peeled, len - peeled)
    }

    /// Apply `fn_v` to `self.h.args[start..start+len]`, directly beta-reducing unabstracted
    /// `Val::Lam` scopes without allocating an intermediate `Val::App(Val::Lam, ...)` node.
    #[inline(always)]
    pub(crate) fn apply_val_to_span_v(&mut self, fn_v: V, start: usize, len: usize) -> V {
        if len == 0 {
            return fn_v;
        }
        if let Val::Lam(_, crate::Scope(s0, s1)) = self.node(fn_v) {
            if (s0 & ABS) == 0 {
                return self.apply_lam_scope_span_v(s0, s1, start, len);
            }
        }
        self.apps_from_span(fn_v, start, len)
    }

    /// Apply `fn_v` to `fields[..]` followed by `self.h.args[tail_start..tail_start+tail_len]`.
    /// Directly beta-reduces unabstracted `Val::Lam` scopes with zero `Val::App(Val::Lam, ...)`
    /// hash-consing, and merges `fields + tail` into a single `Val::App` for non-lambda heads.
    #[inline(always)]
    pub(crate) fn apply_val_to_slice_and_span_v(
        &mut self,
        fn_v: V,
        fields: &[V],
        tail_start: usize,
        tail_len: usize,
    ) -> V {
        if fields.is_empty() {
            return self.apply_val_to_span_v(fn_v, tail_start, tail_len);
        }
        if let Val::Lam(_, crate::Scope(s0, s1)) = self.node(fn_v) {
            if (s0 & ABS) == 0 {
                return self.apply_lam_scope_slice_and_span_v(s0, s1, fields, tail_start, tail_len);
            }
        }
        self.apply_non_lam_slice_and_span_v(fn_v, fields, tail_start, tail_len)
    }

    #[inline(always)]
    fn apply_non_lam_slice_and_span_v(
        &mut self,
        fn_v: V,
        fields: &[V],
        tail_start: usize,
        tail_len: usize,
    ) -> V {
        if tail_len == 0 {
            return self.apps(fn_v, fields);
        }
        let nf = fields.len();
        let total = nf + tail_len;
        if total <= 32 {
            let mut combined = [0u32; 32];
            combined[..nf].copy_from_slice(fields);
            combined[nf..total].copy_from_slice(&self.h.args[tail_start..tail_start + tail_len]);
            self.apps(fn_v, &combined[..total])
        } else {
            let with_fields = self.apps(fn_v, fields);
            self.apps_from_span(with_fields, tail_start, tail_len)
        }
    }

    #[inline(never)]
    fn apply_lam_scope_slice_and_span_v(
        &mut self,
        s0: E,
        s1: Env,
        fields: &[V],
        tail_start: usize,
        tail_len: usize,
    ) -> V {
        let nf = fields.len();
        let total = nf + tail_len;
        let mut body_e = s0;
        let mut peeled = 1usize;
        let mut body_slot = self.p.node(body_e);
        let mut body_node = body_slot.expr();
        while peeled < total && body_node.tag() == TAG_LAM {
            body_e = body_node.b();
            peeled += 1;
            body_slot = self.p.node(body_e);
            body_node = body_slot.expr();
        }
        let finish_apply = |this: &mut Self, res: V| -> V {
            if res == 0 || peeled == total {
                return res;
            }
            if peeled >= nf {
                let drop_tail = peeled - nf;
                this.apps_from_span(res, tail_start + drop_tail, tail_len - drop_tail)
            } else {
                this.apply_non_lam_slice_and_span_v(res, &fields[peeled..], tail_start, tail_len)
            }
        };
        let body_u = body_slot.uses;
        if body_node.tag() == TAG_BVAR {
            let idx = body_node.b() as usize;
            let arg = if idx < peeled {
                let pos = peeled - 1 - idx;
                if pos < nf {
                    fields[pos]
                } else {
                    self.h.args[tail_start + (pos - nf)]
                }
            } else {
                let v = self.slot_v(s1, (idx - peeled) as u32);
                if v == 0 {
                    return 0;
                }
                v
            };
            return finish_apply(self, arg);
        } else if body_node.tag() == TAG_PROJ {
            let inner = self.p.expr(body_node.b());
            if inner.tag() == TAG_BVAR {
                let idx = inner.b() as usize;
                if idx < peeled {
                    let (n, field) = self.p.projs[body_node.a() as usize];
                    let pos = peeled - 1 - idx;
                    let arg = if pos < nf {
                        fields[pos]
                    } else {
                        self.h.args[tail_start + (pos - nf)]
                    };
                    let pv = self.v_proj(n, field, arg);
                    return finish_apply(self, pv);
                }
            }
        }
        if (body_u & BVAR_MASK) == 0 {
            let root_sub = if (body_u & OPEN_LEVELS) != 0 {
                self.h.roots[self.h.env[s1 as usize].sub as usize]
            } else {
                0
            };
            let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, root_sub);
            return finish_apply(self, body);
        }
        if (body_u & HIGH_USE) == 0 {
            let need = body_u & BVAR_MASK;
            let max_bvar = (u32::BITS - 1 - need.leading_zeros()) as usize;
            if max_bvar < peeled {
                let mut cur_env = if (body_u & OPEN_LEVELS) != 0 {
                    self.h.roots[self.h.env[s1 as usize].sub as usize]
                } else {
                    0
                };
                for bvar in (0..=max_bvar).rev() {
                    let slot = if (need & (1u32 << bvar)) != 0 {
                        let pos = peeled - 1 - bvar;
                        if pos < nf {
                            fields[pos]
                        } else {
                            self.h.args[tail_start + (pos - nf)]
                        }
                    } else {
                        1
                    };
                    cur_env = self.push(cur_env, slot);
                }
                let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, cur_env);
                return finish_apply(self, body);
            }
        }
        let mut env = self.extend(s1, fields[0], s0);
        let mut cur_e = s0;
        for j in 1..peeled {
            let next_e = self.p.expr(cur_e).b();
            let arg = if j < nf {
                fields[j]
            } else {
                self.h.args[tail_start + (j - nf)]
            };
            env = self.extend(env, arg, next_e);
            cur_e = next_e;
        }
        let body = self.eval_loaded_non_bvar_v(body_e, body_node, body_u, env);
        finish_apply(self, body)
    }

    #[inline(always)]
    pub(crate) fn apply_source_span(&mut self, e: E, env: Env, start: usize, len: usize) -> R<V> {
        let v = self.apply_source_span_v(e, env, start, len);
        self.ok_v(v)
    }

    fn apply_rule_with_slice_fields_step(
        &mut self,
        rule: RecRuleEntry,
        us: List,
        d: &DeclEntry,
        prefix: (usize, usize),
        fields: &[V],
        tail: (usize, usize),
    ) -> CoreRes {
        let (prefix_start, prefix_len) = prefix;
        let (tail_start, tail_len) = tail;
        if rule.simple_minor != u32::MAX && (rule.simple_minor as usize) < prefix_len {
            let minor = self.h.args[prefix_start + rule.simple_minor as usize];
            if rule.rec_field == u8::MAX {
                let result =
                    self.apply_val_to_slice_and_span_v(minor, fields, tail_start, tail_len);
                return if result == 0 {
                    CoreRes::ERR
                } else {
                    CoreRes::cont(result)
                };
            }
            let rf = rule.rec_field as usize;
            if rf < fields.len() {
                let rec_head = self.v_const(d.name, us);
                let ih =
                    self.reg_from_span_plus_one(rec_head, prefix_start, prefix_len, fields[rf]);
                let with_fields = self.apps(minor, fields);
                let with_ih = self.app(with_fields, ih);
                let result = self.apps_from_span(with_ih, tail_start, tail_len);
                return CoreRes::cont(result);
            }
        }
        let mut env = self.root(d.params, us);
        let mut rhs = rule.rhs;
        for i in 0..prefix_len {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                self.fail_v(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
                return CoreRes::ERR;
            }
            let arg = self.h.args[prefix_start + i];
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        for &arg in fields {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                self.fail_v(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
                return CoreRes::ERR;
            }
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        let result = self.apply_source_span_v(rhs, env, tail_start, tail_len);
        if result == 0 {
            return CoreRes::ERR;
        }
        CoreRes::cont(result)
    }

    fn apply_rule_with_slice_fields(
        &mut self,
        rule: RecRuleEntry,
        us: List,
        d: &DeclEntry,
        prefix: (usize, usize),
        fields: &[V],
        tail: (usize, usize),
    ) -> R<CoreStep> {
        let r = self.apply_rule_with_slice_fields_step(rule, us, d, prefix, fields, tail);
        if r.is_err() {
            Err(self.take_err())
        } else if r.is_cont() {
            Ok(CoreStep::Continue(r.val()))
        } else {
            Ok(CoreStep::Done(r.val()))
        }
    }

    fn apply_rule_spans_step(
        &mut self,
        rule: RecRuleEntry,
        us: List,
        d: &DeclEntry,
        prefix: (usize, usize),
        fields: (usize, usize),
        tail: (usize, usize),
    ) -> CoreRes {
        let (prefix_start, prefix_len) = prefix;
        let (fields_start, fields_len) = fields;
        let (tail_start, tail_len) = tail;
        if rule.simple_minor != u32::MAX && (rule.simple_minor as usize) < prefix_len {
            let minor = self.h.args[prefix_start + rule.simple_minor as usize];
            if rule.rec_field == u8::MAX {
                let with_fields = self.apps_from_span(minor, fields_start, fields_len);
                let result = self.apps_from_span(with_fields, tail_start, tail_len);
                return CoreRes::cont(result);
            }
            let rf = rule.rec_field as usize;
            if rf < fields_len {
                let rec_head = self.v_const(d.name, us);
                let rec_arg = self.h.args[fields_start + rf];
                let ih = self.reg_from_span_plus_one(rec_head, prefix_start, prefix_len, rec_arg);
                let with_ih = if !matches!(self.node(minor), Val::App(..)) {
                    self.reg_from_span_plus_one(minor, fields_start, fields_len, ih)
                } else {
                    let with_fields = self.apps_from_span(minor, fields_start, fields_len);
                    self.app(with_fields, ih)
                };
                let result = self.apps_from_span(with_ih, tail_start, tail_len);
                return CoreRes::cont(result);
            }
        }
        let mut env = self.root(d.params, us);
        let mut rhs = rule.rhs;
        for i in 0..prefix_len {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                self.fail_v(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
                return CoreRes::ERR;
            }
            let arg = self.h.args[prefix_start + i];
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        for i in 0..fields_len {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                self.fail_v(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
                return CoreRes::ERR;
            }
            let arg = self.h.args[fields_start + i];
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        let result = self.apply_source_span_v(rhs, env, tail_start, tail_len);
        if result == 0 {
            return CoreRes::ERR;
        }
        CoreRes::cont(result)
    }

    fn apply_rule_spans(
        &mut self,
        rule: RecRuleEntry,
        us: List,
        d: &DeclEntry,
        prefix: (usize, usize),
        fields: (usize, usize),
        tail: (usize, usize),
    ) -> R<CoreStep> {
        let r = self.apply_rule_spans_step(rule, us, d, prefix, fields, tail);
        if r.is_err() {
            Err(self.take_err())
        } else if r.is_cont() {
            Ok(CoreStep::Continue(r.val()))
        } else {
            Ok(CoreStep::Done(r.val()))
        }
    }

    /// Weak-head reduction without delta unfolding (`beta`, `zeta`, `proj`, `iota`, `quot`),
    /// returning `V` (`0` = error in `last_err`).
    #[inline(always)]
    pub(crate) fn core_v(&mut self, root: V) -> V {
        let cached = self.h.slots[root as usize].memo.core(root);
        if cached != 0 {
            self.check_core_hit(root, cached);
            return cached;
        }
        self.core_miss_v(root)
    }

    #[inline(always)]
    pub(crate) fn core(&mut self, root: V) -> R<V> {
        let v = self.core_v(root);
        self.ok_v(v)
    }

    #[inline(never)]
    fn core_miss_v(&mut self, root: V) -> V {
        match self.node(root) {
            Val::Let(..) | Val::Proj(..) | Val::App(..) => {
                if self.depth >= NATIVE_DEPTH_LIMIT {
                    let r = self.reduce_iter(root, false);
                    return self.try_v(r);
                }
                if !self.start_ok() {
                    return 0;
                }
                let v = self.core_inner_v(root);
                self.depth -= 1;
                v
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => {
                self.h.slots[root as usize].memo.set_core(root);
                root
            }
        }
    }

    #[inline(always)]
    fn record_core(&mut self, t: V, v: V) {
        self.h.slots[t as usize].memo.set_core(v);
        if v != t {
            if !self.whnf_used_k && self.transparency == crate::TransparencyMode::All {
                self.h.uf_union(t, v);
            } else {
                self.h.k_impure_core.insert(t);
            }
        }
    }

    #[inline(always)]
    fn check_core_hit(&mut self, t: V, c: V) {
        if c != t
            && !self.h.k_impure_core.is_empty()
            && self.transparency == crate::TransparencyMode::All
            && self.h.k_impure_core.contains(&t)
            && !self.h.uf_same(t, c)
        {
            self.whnf_used_k = true;
            self.eq_impure = true;
        }
    }

    #[inline(always)]
    pub(crate) fn unpack_whnf_hit(&mut self, t: V, raw: V) -> V {
        if (raw & ABS) != 0 {
            let v = raw & !ABS;
            if self.transparency == crate::TransparencyMode::All {
                if !self.h.uf_same(t, v) {
                    self.whnf_used_k = true;
                    self.eq_impure = true;
                } else {
                    // Pure E-graph subsequently proved `t ≡ v`; promote slot so future hits stay fast.
                    self.h.slots[t as usize].memo.set_wh_pure(v);
                }
            }
            v
        } else {
            raw
        }
    }

    #[inline(always)]
    fn charge_step(&mut self) -> R<()> {
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        self.check_heap_capacity()
    }

    /// Evaluate a single source subexpression `field_e` extracted from under `peeled`
    /// leading `TAG_LAM` binders of a `Def` (`d.params`, universe args `us`, bound to
    /// `self.h.args[args_start..args_start+peeled]`) without materializing sibling fields
    /// or pushing unused `Binding`s.
    fn eval_def_field_expr(
        &mut self,
        field_e: E,
        params: List,
        us: List,
        args_start: usize,
        peeled: usize,
        known_bf: Option<bool>,
    ) -> R<V> {
        let node = self.p.expr(field_e);
        if node.tag() == TAG_BVAR {
            let idx = node.b() as usize;
            if idx < peeled {
                return Ok(self.h.args[args_start + peeled - 1 - idx]);
            }
        } else if node.tag() == TAG_PROJ {
            let inner = self.p.expr(node.b());
            if inner.tag() == TAG_BVAR {
                let idx = inner.b() as usize;
                if idx < peeled {
                    let (pn, pf) = self.p.projs[node.a() as usize];
                    let arg = self.h.args[args_start + peeled - 1 - idx];
                    return Ok(self.v_proj(pn, pf, arg));
                }
            }
        }
        let u = self.p.uses(field_e);
        let root = if (u & OPEN_LEVELS) != 0 {
            self.root(params, us)
        } else {
            0
        };
        if (u & BVAR_MASK) == 0 {
            return self.eval(field_e, root);
        }
        if self.depth < NATIVE_DEPTH_LIMIT {
            let is_bf = match known_bf {
                Some(b) => b,
                None => {
                    let mut fuel = 32u8;
                    is_def_body_binder_free(self.p.nodes, field_e, peeled, 10, &mut fuel)
                }
            };
            if is_bf {
                return self.eval_binder_free(field_e, root, args_start, peeled);
            }
        }
        let mut env = root;
        if (u & HIGH_USE) == 0 && peeled > 0 {
            let need = u & BVAR_MASK;
            let max_bvar = (u32::BITS - 1 - need.leading_zeros()) as usize;
            if max_bvar < peeled {
                for bvar in (0..=max_bvar).rev() {
                    let slot = if (need & (1u32 << bvar)) != 0 {
                        self.h.args[args_start + peeled - 1 - bvar]
                    } else {
                        1
                    };
                    env = self.push(env, slot);
                }
                return self.eval(field_e, env);
            }
        }
        for i in 0..peeled {
            let arg = self.h.args[args_start + i];
            env = self.push(env, arg);
        }
        self.eval(field_e, env)
    }

    /// Inspect `expr_e` (plus `extra_args` over-applied `Val` args) to see if it is
    /// syntactically a single-constructor application of `sname`'s unique constructor
    /// eligible for projection, returning either the source `E` of field `idx` or an
    /// index into the over-applied `Val` tail (`0..extra_args`).
    #[inline]
    pub(crate) fn match_ctor_field_src(
        &self,
        expr_e: E,
        sname: Name,
        field_idx: u32,
        extra_args: usize,
    ) -> Option<Result<E, usize>> {
        let info = self.p.ind(sname)?;
        if info.ctors.len() != 1 || (self.p.v320 && !info.has_projections()) {
            return None;
        }
        let ctor_name = info.ctors[0];
        let ctor = self.p.ctor(ctor_name)?;
        if ctor.induct != sname || field_idx >= ctor.fields {
            return None;
        }
        let want_idx = (ctor.params as usize).checked_add(field_idx as usize)?;
        let ctor_decl = self.decl(ctor_name).ok()?;
        let expected_lvls = self.p.decl_lists.get(ctor_decl.params).len();
        let sat_total = (ctor.params as usize).checked_add(ctor.fields as usize)?;
        let pred_src_argc = sat_total.checked_sub(extra_args);
        let pred_rev_pos = pred_src_argc.and_then(|s| (want_idx < s).then(|| s - 1 - want_idx));

        let mut cur = expr_e;
        let mut src_argc = 0usize;
        let mut pred_cand: Option<E> = None;
        loop {
            let node = self.p.expr(cur);
            if node.tag() != TAG_APP {
                if node.tag() != TAG_CONST || node.a() != ctor_name {
                    return None;
                }
                if self.p.lists.get(node.b()).len() != expected_lvls {
                    return None;
                }
                break;
            }
            if pred_rev_pos == Some(src_argc) {
                pred_cand = Some(node.b());
            }
            src_argc += 1;
            if src_argc > crate::MAX_CALL_ARITY {
                return None;
            }
            cur = node.a();
        }
        if want_idx >= src_argc.saturating_add(extra_args) {
            return None;
        }
        if want_idx >= src_argc {
            return Some(Err(want_idx - src_argc));
        }
        if pred_src_argc == Some(src_argc) {
            return Some(Ok(pred_cand?));
        }
        // Rare over-saturated / under-saturated constructor application: relocate target arg
        // with a second zero-allocation walk using the exact measured `src_argc`.
        let rev_pos = src_argc - 1 - want_idx;
        let mut walk = expr_e;
        for _ in 0..rev_pos {
            walk = self.p.expr(walk).a();
        }
        Some(Ok(self.p.expr(walk).b()))
    }

    /// Lazy single-field extraction for `Val::Proj(sname, idx, x)` when `x` is an uncached
    /// unfoldable `Def` whose body is syntactically a constructor application (including
    /// multi-hop nested constructor bodies along `chain`), avoiding materializing sibling fields.
    fn try_lazy_proj_def_chain(
        &mut self,
        base: V,
        chain: &mut [(V, Name, u32)],
        chain_len: &mut usize,
    ) -> R<Option<V>> {
        if self.h.slots[base as usize].memo.wh_raw() != 0 {
            return Ok(None);
        }
        let head = self.head(base);
        let Val::Const(n, us) = self.node(head) else {
            return Ok(None);
        };
        if (self.p.name_flag(n) & NAME_FLAG_CTOR_DEF) == 0 {
            return Ok(None);
        }
        let Ok(d) = self.decl(n) else {
            return Ok(None);
        };
        let DeclKind::Def { rhs, .. } = d.kind else {
            return Ok(None);
        };
        if !self.can_unfold_kind(d.kind) {
            return Ok(None);
        }
        if self.p.decl_lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
            return Ok(None);
        }
        let (args_start, args_len) = self.arg_span(base);
        let (_, sname, field_idx) = chain[*chain_len - 1];
        // Fast O(1) cache lookup for first-hop extraction (both `*chain_len == 1` and multi-hop
        // `*chain_len >= 2`), skipping repeated `TAG_LAM` walks, outermost `match_ctor_field_src`,
        // and `is_def_body_binder_free`.
        let can_cache = field_idx < 65_536 && args_len < 65_536;
        let cache_key = if can_cache {
            (u64::from(n) << 32) | (u64::from(field_idx) << 16) | (args_len as u64)
        } else {
            0
        };
        let cache_idx = ((cache_key ^ u64::from(sname)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            >> (64 - crate::heap::PROJ_DEF_BITS)) as usize;
        if can_cache {
            if let Some(cache) = self.h.proj_def_cache.as_deref() {
                let slot = cache[cache_idx];
                if slot.key == cache_key && slot.sname == sname && slot.ctor_name != 0 {
                    if slot.target == u32::MAX {
                        return Ok(None);
                    }
                    if self.decl(slot.ctor_name).is_ok() {
                        *chain_len -= 1;
                        self.charge_step()?;
                        let peeled = (slot.peeled_flags & PROJ_DEF_PEELED_MASK) as usize;
                        if (slot.peeled_flags & PROJ_DEF_EXTRA_BIT) != 0 {
                            return Ok(Some(
                                self.h.args[args_start + peeled + slot.target as usize],
                            ));
                        }
                        let mut cur_e = slot.target;
                        let mut peeled_nested = false;
                        let extra_args = args_len - peeled;
                        while extra_args == 0 && *chain_len > 0 {
                            let (_, next_sname, next_fidx) = chain[*chain_len - 1];
                            let Some(Ok(next_e)) =
                                self.match_ctor_field_src(cur_e, next_sname, next_fidx, 0)
                            else {
                                break;
                            };
                            *chain_len -= 1;
                            self.charge_step()?;
                            cur_e = next_e;
                            peeled_nested = true;
                        }
                        let known_bf =
                            if !peeled_nested && (slot.peeled_flags & PROJ_DEF_BF_KNOWN_BIT) != 0 {
                                Some((slot.peeled_flags & PROJ_DEF_BF_BIT) != 0)
                            } else {
                                None
                            };
                        let val = self.eval_def_field_expr(
                            cur_e, d.params, us, args_start, peeled, known_bf,
                        )?;
                        return Ok(Some(val));
                    }
                }
            }
        }
        let mut body_e = rhs;
        let mut peeled = 0usize;
        while peeled < args_len {
            let node = self.p.expr(body_e);
            if node.tag() != TAG_LAM {
                break;
            }
            body_e = node.b();
            peeled += 1;
        }
        let extra_args = args_len - peeled;
        let Some(first_match) = self.match_ctor_field_src(body_e, sname, field_idx, extra_args)
        else {
            if can_cache {
                let cache = self
                    .h
                    .proj_def_cache
                    .get_or_insert_with(crate::Heap::alloc_proj_def_cache);
                cache[cache_idx] = ProjDefCacheSlot {
                    key: cache_key,
                    sname,
                    ctor_name: 1,
                    target: u32::MAX,
                    peeled_flags: 0,
                };
            }
            return Ok(None);
        };
        let ctor_name = self.p.ind(sname).map(|info| info.ctors[0]).unwrap_or(0);
        *chain_len -= 1;
        self.charge_step()?;
        let first_e = match first_match {
            Err(extra_off) => {
                if can_cache && ctor_name != 0 && peeled <= PROJ_DEF_PEELED_MASK as usize {
                    let cache = self
                        .h
                        .proj_def_cache
                        .get_or_insert_with(crate::Heap::alloc_proj_def_cache);
                    cache[cache_idx] = ProjDefCacheSlot {
                        key: cache_key,
                        sname,
                        ctor_name,
                        target: extra_off as u32,
                        peeled_flags: (peeled as u32) | PROJ_DEF_EXTRA_BIT,
                    };
                }
                return Ok(Some(self.h.args[args_start + peeled + extra_off]));
            }
            Ok(fe) => fe,
        };
        let mut cur_e = first_e;
        // Follow any immediately nested structure constructors in `SrcExpr` space
        // (e.g. `CommRing.mk (Semiring.mk (Monoid.mk (Mul.mk ...)))`) without allocating
        // intermediate `Val`s or evaluating skipped sibling fields.
        while extra_args == 0 && *chain_len > 0 {
            let (_, next_sname, next_fidx) = chain[*chain_len - 1];
            let Some(Ok(next_e)) = self.match_ctor_field_src(cur_e, next_sname, next_fidx, 0)
            else {
                break;
            };
            *chain_len -= 1;
            self.charge_step()?;
            cur_e = next_e;
        }
        let known_bf = if can_cache && ctor_name != 0 && peeled <= PROJ_DEF_PEELED_MASK as usize {
            if cur_e == first_e {
                let mut fuel = 32u8;
                let is_bf = is_def_body_binder_free(self.p.nodes, cur_e, peeled, 10, &mut fuel);
                let cache = self
                    .h
                    .proj_def_cache
                    .get_or_insert_with(crate::Heap::alloc_proj_def_cache);
                cache[cache_idx] = ProjDefCacheSlot {
                    key: cache_key,
                    sname,
                    ctor_name,
                    target: first_e,
                    peeled_flags: (peeled as u32)
                        | PROJ_DEF_BF_KNOWN_BIT
                        | if is_bf { PROJ_DEF_BF_BIT } else { 0 },
                };
                Some(is_bf)
            } else {
                let cache = self
                    .h
                    .proj_def_cache
                    .get_or_insert_with(crate::Heap::alloc_proj_def_cache);
                cache[cache_idx] = ProjDefCacheSlot {
                    key: cache_key,
                    sname,
                    ctor_name,
                    target: first_e,
                    peeled_flags: peeled as u32,
                };
                None
            }
        } else {
            None
        };
        let val = self.eval_def_field_expr(cur_e, d.params, us, args_start, peeled, known_bf)?;
        Ok(Some(val))
    }

    /// Peel a single uncached `DefFast::KIND_PROJ1` or `DefFast::KIND_RET_ARG` application
    /// step directly off `base` without materializing intermediate `Val::Proj` nodes.
    #[inline]
    fn peel_fast_proj_def(&mut self, base: V) -> R<Option<FastProjPeel>> {
        if self.h.slots[base as usize].memo.wh_raw() != 0 {
            return Ok(None);
        }
        let head = self.head(base);
        let Val::Const(n, us) = self.node(head) else {
            return Ok(None);
        };
        if (self.p.name_flag(n) & NAME_FLAG_DEF) == 0 {
            return Ok(None);
        }
        let Ok(d) = self.decl(n) else {
            return Ok(None);
        };
        let DeclKind::Def { fast, .. } = d.kind else {
            return Ok(None);
        };
        let fk = fast.kind();
        if fk != DefFast::KIND_PROJ1 && fk != DefFast::KIND_RET_ARG {
            return Ok(None);
        }
        if !self.can_unfold_kind(d.kind) {
            return Ok(None);
        }
        if self.p.decl_lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
            return Ok(None);
        }
        let (args_start, args_len) = self.arg_span(base);
        if args_len != fast.arity() {
            return Ok(None);
        }
        let arg = self.h.args[args_start + fast.arg_idx()];
        self.charge_step()?;
        if fk == DefFast::KIND_PROJ1 {
            let (pn, pf) = self.p.projs[fast.payload() as usize];
            Ok(Some(FastProjPeel::Proj(pn, pf, arg)))
        } else {
            Ok(Some(FastProjPeel::Id(arg)))
        }
    }

    /// Outlined iterative projection-chain resolver (`proj_end` + `KIND_PROJ1` fusion +
    /// lazy single-field constructor extraction) returning 4-byte `CoreRes`.
    #[inline(never)]
    fn reduce_proj_chain_step(&mut self, t: V, sname: Name, i: u32, x: V) -> CoreRes {
        let mut chain: [(V, Name, u32); 16] = [(0, 0, 0); 16];
        let mut chain_len = 1usize;
        chain[0] = (t, sname, i);
        let mut base = x;
        loop {
            while chain_len < chain.len() {
                if let Val::Proj(sn, fi, inner) = self.node(base) {
                    if self.h.slots[base as usize].memo.core(base) != 0 {
                        break;
                    }
                    chain[chain_len] = (base, sn, fi);
                    chain_len += 1;
                    base = inner;
                    continue;
                }
                match self.peel_fast_proj_def(base) {
                    Ok(Some(FastProjPeel::Proj(pn, pf, inner))) => {
                        chain[chain_len] = (0, pn, pf);
                        chain_len += 1;
                        base = inner;
                        continue;
                    }
                    Ok(Some(FastProjPeel::Id(inner))) => {
                        base = inner;
                        continue;
                    }
                    Ok(None) => {}
                    Err(err) => {
                        self.fail_v(err);
                        return CoreRes::ERR;
                    }
                }
                break;
            }
            if let Val::Const(k, _) = self.node(self.head(base)) {
                if (self.p.name_flag(k) & NAME_FLAG_CTOR) != 0 {
                    if let Some(ctor) = self.p.ctor(k) {
                        let (_, _, cur_i) = chain[chain_len - 1];
                        let Some(field) = self.arg_at(base, (ctor.params + cur_i) as usize) else {
                            self.fail_v(V2Error::invalid(
                                "PROJ_MISSING_FIELD",
                                "constructor field missing",
                            ));
                            return CoreRes::ERR;
                        };
                        if !self.tick_step_ok() {
                            return CoreRes::ERR;
                        }
                        chain_len -= 1;
                        base = field;
                        if chain_len == 0 {
                            return CoreRes::cont(base);
                        }
                        continue;
                    }
                }
            }
            if self.is_proj_stuck_neutral(base) {
                for &(pv, _, _) in &chain[1..chain_len] {
                    if pv != 0 && self.h.slots[pv as usize].memo.core(pv) == 0 {
                        self.h.slots[pv as usize].memo.set_core(pv);
                    }
                }
                return CoreRes::done(t);
            }
            let (_, cur_sname, cur_i) = chain[chain_len - 1];
            if self.h.slots[base as usize].memo.wh_raw() == 0 {
                let can_step_cache = self.transparency == crate::TransparencyMode::All
                    && !self.allow_partials
                    && !self.verify_bypass_v9_caches()
                    && cur_i < 65_536;
                let step_fidx_gen = (u32::from(self.h.prefix_gen) << 16) | (cur_i & 0xFFFF);
                let step_idx = if can_step_cache {
                    let h = (u64::from(base) ^ (u64::from(cur_i) << 24))
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ u64::from(cur_sname).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    (h >> (64 - PROJ_STEP_BITS)) as usize
                } else {
                    0
                };
                if can_step_cache {
                    if let Some(cache) = self.h.proj_step_cache.as_deref() {
                        let slot = cache[step_idx];
                        if slot.base == base
                            && slot.sname == cur_sname
                            && slot.fidx_gen == step_fidx_gen
                        {
                            if self.verify_active() {
                                if let Err(err) =
                                    self.verify_proj_step_hit(base, cur_sname, cur_i, slot.result)
                                {
                                    self.fail_v(err);
                                    return CoreRes::ERR;
                                }
                            }
                            if !self.tick_step_ok() {
                                return CoreRes::ERR;
                            }
                            chain_len -= 1;
                            base = slot.result;
                            if chain_len == 0 {
                                return CoreRes::cont(base);
                            }
                            continue;
                        }
                    }
                }
                let prev_base = base;
                let prev_chain_len = chain_len;
                match self.try_lazy_proj_def_chain(base, &mut chain, &mut chain_len) {
                    Ok(Some(val)) => {
                        if can_step_cache && chain_len + 1 == prev_chain_len {
                            let cache = self
                                .h
                                .proj_step_cache
                                .get_or_insert_with(crate::Heap::alloc_proj_step_cache);
                            cache[step_idx] = ProjStepSlot {
                                base: prev_base,
                                sname: cur_sname,
                                fidx_gen: step_fidx_gen,
                                result: val,
                            };
                        }
                        base = val;
                        if chain_len == 0 {
                            return CoreRes::cont(base);
                        }
                        continue;
                    }
                    Ok(None) => {}
                    Err(err) => {
                        self.fail_v(err);
                        return CoreRes::ERR;
                    }
                }
            }
            let a = self.whnf_v(base);
            if a == 0 {
                return CoreRes::ERR;
            }
            if self.p.v320 {
                if let Val::Str(si) = self.node(a) {
                    if cur_sname == self.prim.string && cur_i == 0 {
                        if let Err(err) = self.validate_string() {
                            self.fail_v(err);
                            return CoreRes::ERR;
                        }
                        if !self.tick_step_ok() {
                            return CoreRes::ERR;
                        }
                        chain_len -= 1;
                        base = self.v(Val::Bytes(si | ABS));
                        if chain_len == 0 {
                            return CoreRes::cont(base);
                        }
                        continue;
                    }
                    return CoreRes::done(t);
                } else if let Val::Bytes(bi) = self.node(a) {
                    if cur_sname == self.prim.byte_array && cur_i == 0 {
                        if !self.tick_step_ok() {
                            return CoreRes::ERR;
                        }
                        chain_len -= 1;
                        base = match self.byte_array_lit_data(bi) {
                            Ok(v) => v,
                            Err(err) => {
                                self.fail_v(err);
                                return CoreRes::ERR;
                            }
                        };
                        if chain_len == 0 {
                            return CoreRes::cont(base);
                        }
                        continue;
                    }
                    return CoreRes::done(t);
                }
            }
            let a = match self.expand_literal(a) {
                Ok(v) => v,
                Err(err) => {
                    self.fail_v(err);
                    return CoreRes::ERR;
                }
            };
            if let Val::Const(k, _) = self.node(self.head(a)) {
                if let Some(ctor) = self.p.ctor(k) {
                    let Some(field) = self.arg_at(a, (ctor.params + cur_i) as usize) else {
                        self.fail_v(V2Error::invalid(
                            "PROJ_MISSING_FIELD",
                            "constructor field missing",
                        ));
                        return CoreRes::ERR;
                    };
                    if !self.tick_step_ok() {
                        return CoreRes::ERR;
                    }
                    chain_len -= 1;
                    base = field;
                    if chain_len == 0 {
                        return CoreRes::cont(base);
                    }
                    continue;
                }
            }
            for &(pv, _, _) in &chain[1..chain_len] {
                if pv != 0 && self.h.slots[pv as usize].memo.core(pv) == 0 {
                    self.h.slots[pv as usize].memo.set_core(pv);
                }
            }
            return CoreRes::done(t);
        }
    }

    /// Single-projection wrapper for `reduce_iter_inner` (`force-iter` parity).
    fn try_lazy_proj_def(&mut self, sname: Name, field_idx: u32, base: V) -> R<Option<V>> {
        if self.h.slots[base as usize].memo.wh_raw() != 0 {
            return Ok(None);
        }
        let head = self.head(base);
        let Val::Const(n, us) = self.node(head) else {
            return Ok(None);
        };
        if (self.p.name_flag(n) & NAME_FLAG_CTOR_DEF) == 0 {
            return Ok(None);
        }
        let Ok(d) = self.decl(n) else {
            return Ok(None);
        };
        let DeclKind::Def { rhs, .. } = d.kind else {
            return Ok(None);
        };
        if !self.can_unfold_kind(d.kind) {
            return Ok(None);
        }
        if self.p.decl_lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
            return Ok(None);
        }
        let (args_start, args_len) = self.arg_span(base);
        let mut body_e = rhs;
        let mut peeled = 0usize;
        while peeled < args_len {
            let node = self.p.expr(body_e);
            if node.tag() != TAG_LAM {
                break;
            }
            body_e = node.b();
            peeled += 1;
        }
        let extra_args = args_len - peeled;
        let Some(matched) = self.match_ctor_field_src(body_e, sname, field_idx, extra_args) else {
            return Ok(None);
        };
        self.charge_step()?;
        match matched {
            Err(extra_off) => Ok(Some(self.h.args[args_start + peeled + extra_off])),
            Ok(fe) => Ok(Some(
                self.eval_def_field_expr(fe, d.params, us, args_start, peeled, None)?,
            )),
        }
    }

    /// True iff `v` is already in WHNF and can NEVER be a `Ctor` / `Str` / `Bytes`
    /// reducible by `Val::Proj` (e.g. a local typeclass variable `inst : Ring α`).
    #[inline(always)]
    fn is_proj_stuck_neutral(&self, v: V) -> bool {
        match self.node(v) {
            Val::Local(..) | Val::Sort(_) | Val::Pi(..) | Val::Lam(..) => true,
            Val::Const(k, _) => {
                (self.p.name_flag(k)
                    & (NAME_FLAG_DEF
                        | NAME_FLAG_THM
                        | NAME_FLAG_CTOR
                        | NAME_FLAG_REC
                        | NAME_FLAG_QUOT_ELIM))
                    == 0
            }
            Val::App(f, ..) => match self.node(f) {
                Val::Local(..) | Val::Sort(_) | Val::Pi(..) => true,
                Val::Const(k, _) => {
                    (self.p.name_flag(k)
                        & (NAME_FLAG_DEF
                            | NAME_FLAG_THM
                            | NAME_FLAG_CTOR
                            | NAME_FLAG_REC
                            | NAME_FLAG_QUOT_ELIM))
                        == 0
                }
                Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::App(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => false,
            },
            Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => false,
        }
    }

    fn core_inner_v(&mut self, root: V) -> V {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let mut t = root;
        let v = loop {
            if t != root {
                let c = self.h.slots[t as usize].memo.core(t);
                if c != 0 {
                    self.check_core_hit(t, c);
                    break c;
                }
            }
            match self.node(t) {
                Val::Let(_, _, b) => {
                    self.steps += 1;
                    if self.steps >= self.budget {
                        self.whnf_used_k |= saved_k;
                        return self.fail_v(V2Error::BudgetExhausted);
                    }
                    t = b;
                    continue;
                }
                Val::Proj(sname, i, x) => {
                    if let Val::Const(k, _) = self.node(self.head(x)) {
                        if (self.p.name_flag(k) & NAME_FLAG_CTOR) != 0 {
                            if let Some(ctor) = self.p.ctor(k) {
                                let Some(field) = self.arg_at(x, (ctor.params + i) as usize) else {
                                    self.whnf_used_k |= saved_k;
                                    return self.fail_v(V2Error::invalid(
                                        "PROJ_MISSING_FIELD",
                                        "constructor field missing",
                                    ));
                                };
                                self.steps += 1;
                                if self.steps >= self.budget {
                                    self.whnf_used_k |= saved_k;
                                    return self.fail_v(V2Error::BudgetExhausted);
                                }
                                t = field;
                                continue;
                            }
                        }
                    }
                    if self.is_proj_stuck_neutral(x) {
                        break t;
                    }
                    let step = self.reduce_proj_chain_step(t, sname, i, x);
                    if step.is_err() {
                        self.whnf_used_k |= saved_k;
                        return 0;
                    }
                    if !step.is_cont() {
                        break step.val();
                    }
                    t = step.val();
                    continue;
                }
                Val::App(..) => {
                    let step = self.reduce_app_step(t);
                    if step.is_err() {
                        self.whnf_used_k |= saved_k;
                        return 0;
                    }
                    if !step.is_cont() {
                        break step.val();
                    }
                    self.steps += 1;
                    if self.steps >= self.budget {
                        self.whnf_used_k |= saved_k;
                        return self.fail_v(V2Error::BudgetExhausted);
                    }
                    t = step.val();
                    continue;
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => break t,
            }
        };
        self.record_core(root, v);
        if t != root && self.h.slots[t as usize].memo.core(t) == 0 {
            self.record_core(t, v);
        }
        self.whnf_used_k |= saved_k;
        v
    }

    fn reduce_app_step(&mut self, t: V) -> CoreRes {
        let head = self.head(t);
        match self.node(head) {
            Val::Const(n, args) => {
                if let Some(&ix) = self.p.by_name.get(n as usize) {
                    if ix < self.limit
                        && (self.p.name_flag(n) & (NAME_FLAG_REC | NAME_FLAG_QUOT_ELIM)) == 0
                    {
                        return CoreRes::done(t);
                    }
                }
                let d = match self.decl(n) {
                    Ok(d) => d,
                    Err(err) => {
                        self.fail_v(err);
                        return CoreRes::ERR;
                    }
                };
                match d.kind {
                    DeclKind::Rec(i) => self.iota_step(t, d, &self.p.recs[i as usize], args),
                    DeclKind::Quot(qk @ (QuotKind::Lift | QuotKind::Ind)) => {
                        let (xs_start, xs_len) = self.arg_span(t);
                        let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                        if xs_len <= pos {
                            return CoreRes::done(t);
                        }
                        let major_q = self.h.args[xs_start + pos];
                        let q = self.whnf_v(major_q);
                        if q == 0 {
                            return CoreRes::ERR;
                        }
                        if let Val::Const(name, _) = self.node(self.head(q)) {
                            let qd = match self.decl(name) {
                                Ok(qd) => qd,
                                Err(err) => {
                                    self.fail_v(err);
                                    return CoreRes::ERR;
                                }
                            };
                            if matches!(qd.kind, DeclKind::Quot(QuotKind::Ctor)) {
                                if let [_, _, a] = *self.slice(q) {
                                    let fn_arg = self.h.args[xs_start + 3];
                                    let f = self.app(fn_arg, a);
                                    let r = self.apps_from_span(
                                        f,
                                        xs_start + pos + 1,
                                        xs_len - pos - 1,
                                    );
                                    return CoreRes::cont(r);
                                }
                            }
                        }
                        CoreRes::done(t)
                    }
                    DeclKind::Axiom
                    | DeclKind::Def { .. }
                    | DeclKind::Thm(_)
                    | DeclKind::Opaque(_)
                    | DeclKind::Quot(QuotKind::Type | QuotKind::Ctor)
                    | DeclKind::Ind(_)
                    | DeclKind::Ctor(_) => CoreRes::done(t),
                }
            }
            Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {
                let (xs_start, xs_len) = self.arg_span(t);
                let mut f = head;
                for i in 0..xs_len {
                    f = self.core_v(f);
                    if f == 0 {
                        return CoreRes::ERR;
                    }
                    let x = self.h.args[xs_start + i];
                    match self.node(f) {
                        Val::Lam(_, s) if (s.0 & ABS) == 0 => {
                            let y = self.apply_lam_scope_span_v(s.0, s.1, xs_start + i, xs_len - i);
                            if y == 0 {
                                return CoreRes::ERR;
                            }
                            return CoreRes::cont(y);
                        }
                        Val::Lam(_, s) => {
                            f = self.inst_v(s, x);
                            if f == 0 || !self.tick_step_ok() {
                                return CoreRes::ERR;
                            }
                        }
                        Val::Sort(_)
                        | Val::Local(..)
                        | Val::Const(..)
                        | Val::App(..)
                        | Val::Pi(..)
                        | Val::Let(..)
                        | Val::Proj(..)
                        | Val::Small(_)
                        | Val::Big(_)
                        | Val::Str(_)
                        | Val::Bytes(_) => {
                            let r = self.apps_from_span(f, xs_start + i, xs_len - i);
                            if r == t {
                                return CoreRes::done(t);
                            }
                            return CoreRes::cont(r);
                        }
                    }
                }
                CoreRes::cont(f)
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => CoreRes::done(t),
        }
    }

    /// Returns `(ctor_name, num_fields)` iff `n` is a non-recursive, unindexed
    /// single-constructor inductive structure eligible for structure-eta.
    #[inline]
    pub(crate) fn structure(&self, n: Name) -> Option<(Name, u32)> {
        if (self.p.name_flag(n) & NAME_FLAG_IND) == 0 {
            return None;
        }
        let info = self.p.ind(n)?;
        if self.p.v320 {
            if !info.has_eta() || info.ctors.len() != 1 {
                return None;
            }
        } else if info.all.len() != 1
            || info.nested != 0
            || info.rec
            || info.indices != 0
            || info.ctors.len() != 1
        {
            return None;
        }
        let ctor = info.ctors[0];
        let fields = self.p.ctor(ctor)?.fields;
        ((fields as usize) <= crate::MAX_CALL_ARITY).then_some((ctor, fields))
    }

    pub(crate) fn iota_step(&mut self, t: V, d: &DeclEntry, r: &RecEntry, us: List) -> CoreRes {
        if r.rules.is_empty() {
            return CoreRes::done(t);
        }
        let (xs_start, xs_len) = self.arg_span(t);
        let Some(pos) = r.checked_major() else {
            return CoreRes::done(t);
        };
        if pos >= xs_len {
            return CoreRes::done(t);
        }
        let item = self.h.args[xs_start + pos];

        // Fast structure-eta shortcut for non-recursive structures:
        // avoids normalizing `major` when its family is eligible (`has_eta` in 3.2.0 or `Type` in 3.1.0).
        if let [rule] = r.rules.as_ref() {
            let already_ctor =
                matches!(self.node(self.head(item)), Val::Const(k, _) if k == rule.ctor);
            if !r.k && !already_ctor {
                if let Some(c) = self.p.ctor(rule.ctor) {
                    if rule.fields == c.fields
                        && (c.fields as usize) <= crate::MAX_CALL_ARITY
                        && self.structure(c.induct).is_some()
                    {
                        if let Some(fam) = self.p.get(c.induct) {
                            if (self.p.v320 || self.p.returns_type(fam.ty)) && d.group == fam.group
                            {
                                let nfields = rule.fields as usize;
                                if self.h.slots.len().saturating_add(nfields) >= self.heap_cap
                                    || self.h.args.len().saturating_add(nfields) >= self.heap_cap
                                {
                                    self.fail_v(V2Error::BudgetExhausted);
                                    return CoreRes::ERR;
                                }
                                self.eq_impure = true;
                                self.whnf_used_k = true;
                                let mut fields = SmallArgs::new();
                                for i in 0..rule.fields {
                                    fields.push(self.v_proj(c.induct, i, item));
                                }
                                return self.apply_rule_with_slice_fields_step(
                                    *rule,
                                    us,
                                    d,
                                    (xs_start, pos),
                                    &fields,
                                    (xs_start + pos + 1, xs_len - pos - 1),
                                );
                            }
                        }
                    }
                }
            }
        }

        // For K-reduction (and Prop majors in Lean 4.38 / #15371), do NOT whnf proof majors.
        let skip_major_whnf = r.k
            || (self.p.v320 && {
                let ty = self.known_type_v(item);
                if ty == 0 {
                    return CoreRes::ERR;
                }
                let Some(is_p) = self.prop_opt(ty) else {
                    return CoreRes::ERR;
                };
                is_p
            });
        let mut major = if skip_major_whnf {
            item
        } else {
            let m = self.whnf_v(item);
            if m == 0 {
                return CoreRes::ERR;
            }
            match self.expand_literal(m) {
                Ok(v) => v,
                Err(err) => {
                    self.fail_v(err);
                    return CoreRes::ERR;
                }
            }
        };

        if r.rules.len() == 1
            && (r.k
                || !matches!(
                    self.node(self.head(major)),
                    Val::Const(n, _) if self.p.ctor(n).is_some()
                ))
        {
            let name = r.rules[0].ctor;
            let Some(info) = self.p.ctor(name) else {
                self.fail_v(V2Error::invalid(
                    "BAD_REC_CTOR",
                    "recursor for non-constructor",
                ));
                return CoreRes::ERR;
            };
            let ind = info.induct;
            if r.k
                || ((info.fields as usize) <= crate::MAX_CALL_ARITY
                    && self.structure(ind).is_some())
            {
                let ty = self.known_type_v(item);
                if ty == 0 {
                    return CoreRes::ERR;
                }
                let ty = self.whnf_v(ty);
                if ty == 0 {
                    return CoreRes::ERR;
                }
                if let Val::Const(owner, ls) = self.node(self.head(ty)) {
                    if owner == ind {
                        let (ty_start, ty_len) = self.arg_span(ty);
                        let ctor = self.v_const(name, ls);
                        if ty_len < info.params as usize {
                            self.fail_v(V2Error::invalid(
                                "UNSATURATED_MAJOR",
                                "unsaturated major premise type",
                            ));
                            return CoreRes::ERR;
                        }
                        let c = self.apps_from_span(ctor, ty_start, info.params as usize);
                        if !r.k {
                            let nfields = info.fields as usize;
                            if self.h.slots.len().saturating_add(nfields) >= self.heap_cap
                                || self.h.args.len().saturating_add(nfields) >= self.heap_cap
                            {
                                self.fail_v(V2Error::BudgetExhausted);
                                return CoreRes::ERR;
                            }
                        }
                        let mut projs = SmallArgs::new();
                        if r.k {
                            let ct = self.known_type_v(c);
                            if ct == 0 {
                                return CoreRes::ERR;
                            }
                            let Some(eq) = self.eq_opt(ct, ty) else {
                                return CoreRes::ERR;
                            };
                            if eq {
                                major = c;
                            }
                        } else {
                            let ok_eta = if self.p.v320 {
                                true
                            } else {
                                let Some(is_p) = self.prop_opt(ty) else {
                                    return CoreRes::ERR;
                                };
                                !is_p
                            };
                            if ok_eta {
                                for i in 0..info.fields {
                                    let p = self.v_proj(ind, i, major);
                                    projs.push(p);
                                }
                                major = self.apps(c, &projs);
                                self.eq_impure = true;
                                self.whnf_used_k = true;
                            }
                        }
                    }
                }
            }
        }

        if r.k {
            if major == item {
                if !self.p.v320 {
                    major = self.whnf_v(item);
                    if major == 0 {
                        return CoreRes::ERR;
                    }
                }
            } else {
                self.eq_impure = true;
                self.whnf_used_k = true;
            }
        }

        let Val::Const(k, _) = self.node(self.head(major)) else {
            return CoreRes::done(t);
        };
        let Some(&rule) = r.rules.iter().find(|rule| rule.ctor == k) else {
            return CoreRes::done(t);
        };
        let (f_start, f_len) = self.arg_span(major);
        let Some(f_off) = f_len.checked_sub(rule.fields as usize) else {
            return CoreRes::done(t);
        };
        self.apply_rule_spans_step(
            rule,
            us,
            d,
            (xs_start, pos.saturating_sub(r.indices as usize)),
            (f_start + f_off, rule.fields as usize),
            (xs_start + pos + 1, xs_len - pos - 1),
        )
    }

    pub(crate) fn iota(&mut self, t: V, d: &DeclEntry, r: &RecEntry, us: List) -> R<CoreStep> {
        let res = self.iota_step(t, d, r, us);
        if res.is_err() {
            Err(self.take_err())
        } else if res.is_cont() {
            Ok(CoreStep::Continue(res.val()))
        } else {
            Ok(CoreStep::Done(res.val()))
        }
    }

    #[inline(always)]
    pub(crate) fn delta_height(&self, t: V) -> Option<u32> {
        let Val::Const(n, _) = self.node(self.head(t)) else {
            return None;
        };
        if (self.p.name_flag(n) & (NAME_FLAG_DEF | NAME_FLAG_THM)) == 0 {
            return None;
        }
        let d = self.p.get(n)?;
        match d.kind {
            DeclKind::Def { height, .. } => match self.transparency {
                crate::TransparencyMode::All => Some(height),
                // Kernel IR has no `@[instance]` extension table; `Instances` matches `Default`.
                crate::TransparencyMode::Default | crate::TransparencyMode::Instances => {
                    (height > 0).then_some(height)
                }
                crate::TransparencyMode::Reducible => (height == u32::MAX).then_some(height),
            },
            DeclKind::Thm(_) => (self.transparency == crate::TransparencyMode::All).then_some(0),
            DeclKind::Axiom
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => None,
        }
    }

    /// Combined `delta_height` + verified in-scope `decl_ix` lookup (`u32::MAX` if not
    /// fast-unfoldable) so `compare_opt` passes the resolved declaration directly to
    /// `delta_v_with_decl` without re-indexing `by_name`.
    #[inline(always)]
    pub(crate) fn delta_height_decl(&self, t: V) -> (Option<u32>, u32) {
        let Val::Const(n, _) = self.node(self.head(t)) else {
            return (None, u32::MAX);
        };
        if (self.p.name_flag(n) & (NAME_FLAG_DEF | NAME_FLAG_THM)) == 0 {
            return (None, u32::MAX);
        }
        let Some(&ix) = self.p.by_name.get(n as usize) else {
            return (None, u32::MAX);
        };
        if ix >= crate::source::PARTIAL_BIT {
            return (self.delta_height(t), u32::MAX);
        }
        let Some(&d) = self.p.decls.get(ix as usize) else {
            return (None, u32::MAX);
        };
        let h = match d.kind {
            DeclKind::Def { height, .. } => match self.transparency {
                crate::TransparencyMode::All => Some(height),
                crate::TransparencyMode::Default | crate::TransparencyMode::Instances => {
                    (height > 0).then_some(height)
                }
                crate::TransparencyMode::Reducible => (height == u32::MAX).then_some(height),
            },
            DeclKind::Thm(_) => (self.transparency == crate::TransparencyMode::All).then_some(0),
            DeclKind::Axiom
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => None,
        };
        let fast_ix = if h.is_some() && ix < self.limit {
            ix
        } else {
            u32::MAX
        };
        (h, fast_ix)
    }

    #[inline(always)]
    pub(crate) fn delta_v(&mut self, t: V) -> V {
        let cached = self.h.slots[t as usize].memo.delta();
        if cached != 0 {
            return cached;
        }
        self.delta_miss_v(t)
    }

    #[inline(always)]
    pub(crate) fn delta_v_with_decl(&mut self, t: V, decl_ix: u32) -> V {
        let cached = self.h.slots[t as usize].memo.delta();
        if cached != 0 {
            return cached;
        }
        if decl_ix != u32::MAX {
            self.delta_miss_decl_v(t, decl_ix)
        } else {
            self.delta_miss_v(t)
        }
    }

    #[inline(always)]
    pub(crate) fn delta(&mut self, t: V) -> R<V> {
        let v = self.delta_v(t);
        self.ok_v(v)
    }

    #[inline(never)]
    fn delta_miss_decl_v(&mut self, t: V, decl_ix: u32) -> V {
        let Val::Const(_, us) = self.node(self.head(t)) else {
            return t;
        };
        let d = &self.p.decls[decl_ix as usize];
        self.delta_miss_resolved_v(t, decl_ix, d, us)
    }

    #[inline(never)]
    fn delta_miss_v(&mut self, t: V) -> V {
        let Val::Const(n, us) = self.node(self.head(t)) else {
            return t;
        };
        let d = match self.decl(n) {
            Ok(d) => d,
            Err(err) => return self.fail_v(err),
        };
        let raw_ix = self.p.by_name.get(n as usize).copied().unwrap_or(u32::MAX);
        let decl_ix = if raw_ix < crate::source::PARTIAL_BIT {
            raw_ix
        } else {
            u32::MAX
        };
        self.delta_miss_resolved_v(t, decl_ix, d, us)
    }

    #[inline(always)]
    fn delta_miss_resolved_v(&mut self, t: V, decl_ix: u32, d: &DeclEntry, us: List) -> V {
        match d.kind {
            DeclKind::Def { rhs, fast, .. } => {
                // Only Def/Thm-headed values have `core(t) == t` identically, so only
                // these variants may write the `ABS`-tagged `delta` slot in `Memo::step`.
                if !self.can_unfold_kind(d.kind) {
                    self.h.slots[t as usize].memo.set_delta(t);
                    return t;
                }
                let (args_start, args_len) = self.arg_span(t);
                let fk = fast.kind();
                if (fk == DefFast::KIND_PROJ1 || fk == DefFast::KIND_RET_ARG)
                    && args_len >= fast.arity()
                {
                    let arity = fast.arity();
                    let r = if fk == DefFast::KIND_PROJ1 {
                        let (pn, pf) = self.p.projs[fast.payload() as usize];
                        let arg = self.h.args[args_start + fast.arg_idx()];
                        let pv = self.v_proj(pn, pf, arg);
                        self.apps_from_span(pv, args_start + arity, args_len - arity)
                    } else {
                        let arg = self.h.args[args_start + fast.arg_idx()];
                        self.apps_from_span(arg, args_start + arity, args_len - arity)
                    };
                    if r == 0 {
                        return 0;
                    }
                    self.h.slots[t as usize].memo.set_delta(r);
                    return r;
                }
                if decl_ix != u32::MAX {
                    if let Some(r) = self.try_delta_def_plan_v(
                        decl_ix as usize,
                        rhs,
                        d.params,
                        us,
                        args_start,
                        args_len,
                        fk != DefFast::KIND_NONE,
                    ) {
                        if r == 0 {
                            return 0;
                        }
                        self.h.slots[t as usize].memo.set_delta(r);
                        return r;
                    }
                }
                let r = if fk == DefFast::KIND_BINDER_FREE
                    && args_len >= fast.arity()
                    && self.depth < NATIVE_DEPTH_LIMIT
                {
                    let arity = fast.arity();
                    if !self.tick_step_ok() {
                        return 0;
                    }
                    let root = if fast.open_levels() {
                        self.root(d.params, us)
                    } else {
                        0
                    };
                    let tail_len = args_len - arity;
                    if tail_len > 0 {
                        self.eval_binder_free_with_tail_v(
                            fast.payload(),
                            root,
                            args_start,
                            arity,
                            args_start + arity,
                            tail_len,
                        )
                    } else {
                        self.eval_binder_free_v(fast.payload(), root, args_start, arity)
                    }
                } else {
                    let root = if (self.p.uses(rhs) & OPEN_LEVELS) != 0 {
                        self.root(d.params, us)
                    } else {
                        0
                    };
                    self.apply_source_span_v(rhs, root, args_start, args_len)
                };
                if r == 0 {
                    return 0;
                }
                self.h.slots[t as usize].memo.set_delta(r);
                r
            }
            DeclKind::Thm(rhs) => {
                if !self.can_unfold_kind(d.kind) {
                    self.h.slots[t as usize].memo.set_delta(t);
                    return t;
                }
                let root = if (self.p.uses(rhs) & OPEN_LEVELS) != 0 {
                    self.root(d.params, us)
                } else {
                    0
                };
                let (args_start, args_len) = self.arg_span(t);
                let r = self.apply_source_span_v(rhs, root, args_start, args_len);
                if r == 0 {
                    return 0;
                }
                self.h.slots[t as usize].memo.set_delta(r);
                r
            }
            DeclKind::Axiom
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => t,
        }
    }

    /// Full weak-head normal form (`core` + native `Nat` + `delta`), returning `V` (`0` = error).
    #[inline(always)]
    pub(crate) fn whnf_v(&mut self, t: V) -> V {
        let cached = self.h.slots[t as usize].memo.wh_raw();
        if cached != 0 && (cached & ABS) == 0 && !self.verify_active() {
            return cached;
        }
        self.whnf_miss_v(t, cached)
    }

    #[inline(always)]
    pub(crate) fn whnf(&mut self, t: V) -> R<V> {
        let v = self.whnf_v(t);
        self.ok_v(v)
    }

    #[inline(never)]
    fn whnf_miss_v(&mut self, t: V, cached: V) -> V {
        if cached != 0 {
            let v = self.unpack_whnf_hit(t, cached);
            if self.verify_active() {
                if let Err(err) = self.verify_whnf_hit(t, v) {
                    return self.fail_v(err);
                }
            }
            return v;
        }
        match self.node(t) {
            Val::Const(..) | Val::App(..) | Val::Let(..) | Val::Proj(..) => {
                if self.depth >= NATIVE_DEPTH_LIMIT {
                    let r = self.reduce_iter(t, true);
                    return self.try_v(r);
                }
                if self.depth >= crate::MAX_NATIVE_OS_DEPTH {
                    let err = self.semantic_depth_exceeded();
                    return self.fail_v(err);
                }
                self.depth += 1;
                let v = self.whnf_inner_v(t);
                self.depth -= 1;
                v
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => {
                self.h.slots[t as usize].memo.set_wh_pure(t);
                t
            }
        }
    }

    /// Recompute `whnf(t)` bypassing both `self.h.slots[t].memo.wh` and `memo.step` without
    /// adding a second call site to `whnf_inner_v` (preserving single-caller LLVM inlining).
    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn whnf_uncached(&mut self, t: V) -> R<V> {
        let saved_wh = self.h.slots[t as usize].memo.wh;
        let saved_step = self.h.slots[t as usize].memo.step;
        self.h.slots[t as usize].memo.wh = 0;
        self.h.slots[t as usize].memo.step = 0;
        let res = self.whnf(t);
        self.h.slots[t as usize].memo.wh = saved_wh;
        self.h.slots[t as usize].memo.step = saved_step;
        res
    }

    #[inline(always)]
    fn record_whnf(&mut self, t: V, v: V) {
        if v != t && (self.whnf_used_k || self.transparency != crate::TransparencyMode::All) {
            self.h.slots[t as usize].memo.set_wh_impure(v);
        } else {
            self.h.slots[t as usize].memo.set_wh_pure(v);
            if v != t {
                self.h.uf_union(t, v);
            }
        }
    }

    #[inline]
    fn whnf_inner_v(&mut self, t: V) -> V {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let c0 = self.h.slots[t as usize].memo.core(t);
        let mut v = if c0 != 0 {
            self.check_core_hit(t, c0);
            c0
        } else {
            self.core_inner_v(t)
        };
        if v == 0 {
            self.whnf_used_k |= saved_k;
            return 0;
        }
        let mut anchor = v;
        let mut steps = 0u64;
        loop {
            let prev = self.h.slots[v as usize].memo.wh_raw();
            if prev != 0 {
                v = self.unpack_whnf_hit(v, prev);
                break;
            }
            match self.reduce_nat(v) {
                Ok(NatStep::Reduced(n)) => {
                    v = n;
                    break;
                }
                Ok(NatStep::DeferDelta) => {
                    break;
                }
                Ok(NatStep::Fallback) => {}
                Err(err) => {
                    self.whnf_used_k |= saved_k;
                    return self.fail_v(err);
                }
            }
            let cached_delta = self.h.slots[v as usize].memo.delta();
            let next = if cached_delta != 0 {
                cached_delta
            } else {
                let mut cases_next = 0;
                if let Val::App(vh, _, _) = self.node(v) {
                    if let Val::Const(vn, _) = self.node(vh) {
                        if (self.p.name_flag(vn) & crate::source::NAME_FLAG_CASES_CANDIDATE) != 0 {
                            if let Some(cnext) = self.try_cases_vm_step(v, vn) {
                                if cnext == 0 {
                                    self.whnf_used_k |= saved_k;
                                    return 0;
                                }
                                // Do NOT write multi-step `CasesVm` results into 1-step
                                // `memo.delta`: height-synchronized lazy conversion relies on
                                // `memo.delta` returning an exact 1-step syntactic delta.
                                cases_next = cnext;
                            }
                        }
                    }
                }
                if cases_next != 0 {
                    cases_next
                } else {
                    self.delta_miss_v(v)
                }
            };
            if next == 0 {
                self.whnf_used_k |= saved_k;
                return 0;
            }
            if next == v {
                break;
            }
            if !self.tick_step_ok() {
                self.whnf_used_k |= saved_k;
                return 0;
            }
            let cn = self.h.slots[next as usize].memo.core(next);
            v = if cn != 0 {
                self.check_core_hit(next, cn);
                cn
            } else {
                self.core_inner_v(next)
            };
            if v == 0 {
                self.whnf_used_k |= saved_k;
                return 0;
            }
            if v == anchor {
                break;
            }
            steps += 1;
            if steps.is_power_of_two() {
                anchor = v;
            }
        }
        self.record_whnf(t, v);
        self.whnf_used_k |= saved_k;
        v
    }

    /// Finish a recursor application once its `major` premise has been reduced.
    fn finish_iota(
        &mut self,
        t: V,
        d: &DeclEntry,
        r: &RecEntry,
        us: List,
        pos: usize,
        major: V,
    ) -> R<CoreStep> {
        let Val::Const(k, _) = self.node(self.head(major)) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(&rule) = r.rules.iter().find(|rule| rule.ctor == k) else {
            return Ok(CoreStep::Done(t));
        };
        let (f_start, f_len) = self.arg_span(major);
        let Some(f_off) = f_len.checked_sub(rule.fields as usize) else {
            return Ok(CoreStep::Done(t));
        };
        let (xs_start, xs_len) = self.arg_span(t);
        let Some(prefix_len) = pos.checked_sub(r.indices as usize) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(tail_start) = pos.checked_add(1) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(tail_len) = xs_len.checked_sub(tail_start) else {
            return Ok(CoreStep::Done(t));
        };
        self.apply_rule_spans(
            rule,
            us,
            d,
            (xs_start, prefix_len),
            (f_start + f_off, rule.fields as usize),
            (xs_start + tail_start, tail_len),
        )
    }

    /// Heap-backed iterative `core`/`whnf` fallback triggered when `self.depth >= NATIVE_DEPTH_LIMIT`.
    /// Eliminates OS-stack recursion across arbitrarily deep `Proj` / `Quot` / `App` / `iota` / `whnf` chains.
    #[cold]
    fn reduce_iter(&mut self, root: V, want_whnf: bool) -> R<V> {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let res = self.with_depth_guard(|this| this.reduce_iter_inner(root, want_whnf));
        self.whnf_used_k |= saved_k;
        res
    }

    #[cold]
    fn reduce_iter_inner(&mut self, root: V, want_whnf: bool) -> R<V> {
        enum Goal {
            Core { root: V, cur: V },
            Whnf(V),
        }

        enum Frame<'a> {
            WhnfStep {
                orig: V,
                anchor: V,
                steps: u64,
                initialized: bool,
            },
            CoreProj {
                root: V,
                cur: V,
                sname: Name,
                idx: u32,
            },
            CoreQuot {
                root: V,
                cur: V,
                pos: usize,
            },
            CoreAppHead {
                root: V,
                cur: V,
                idx: usize,
            },
            CoreIotaMajor {
                root: V,
                cur: V,
                d: &'a DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
                item: V,
            },
            CoreIotaStructType {
                root: V,
                cur: V,
                d: &'a DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
                major: V,
                ctor_name: Name,
            },
            CoreIotaKType {
                root: V,
                cur: V,
                d: &'a DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
                item: V,
                ctor_name: Name,
            },
            CoreIotaKMajor {
                root: V,
                cur: V,
                d: &'a DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
            },
        }

        let mut stack: Vec<Frame<'_>> = Vec::new();
        let mut goal = if want_whnf {
            Goal::Whnf(root)
        } else {
            Goal::Core { root, cur: root }
        };
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }

            match goal {
                Goal::Whnf(t) => {
                    let cached = self.h.slots[t as usize].memo.wh_raw();
                    if cached != 0 {
                        result = self.unpack_whnf_hit(t, cached);
                    } else if !matches!(
                        self.node(t),
                        Val::Const(..) | Val::App(..) | Val::Let(..) | Val::Proj(..)
                    ) {
                        self.h.slots[t as usize].memo.set_wh_pure(t);
                        result = t;
                    } else {
                        stack.push(Frame::WhnfStep {
                            orig: t,
                            anchor: 0,
                            steps: 0,
                            initialized: false,
                        });
                        goal = Goal::Core { root: t, cur: t };
                        continue 'dispatch;
                    }
                }
                Goal::Core {
                    root: croot,
                    mut cur,
                } => {
                    result = loop {
                        let c = self.h.slots[cur as usize].memo.core(cur);
                        if c != 0 {
                            self.check_core_hit(cur, c);
                            self.record_core(croot, c);
                            break c;
                        }
                        match self.node(cur) {
                            Val::Let(_, _, b) => {
                                self.steps += 1;
                                if self.steps >= self.budget {
                                    return Err(V2Error::BudgetExhausted);
                                }
                                cur = b;
                                continue;
                            }
                            Val::Proj(sname, idx, x) => {
                                if self.is_proj_stuck_neutral(x) {
                                    self.record_core(croot, cur);
                                    if cur != croot {
                                        self.h.slots[cur as usize].memo.set_core(cur);
                                    }
                                    break cur;
                                }
                                if let Some(field) = self.try_lazy_proj_def(sname, idx, x)? {
                                    cur = field;
                                    continue;
                                }
                                stack.push(Frame::CoreProj {
                                    root: croot,
                                    cur,
                                    sname,
                                    idx,
                                });
                                goal = Goal::Whnf(x);
                                continue 'dispatch;
                            }
                            Val::App(..) => {
                                let head = self.head(cur);
                                match self.node(head) {
                                    Val::Const(n, us) => {
                                        let d = self.decl(n)?;
                                        match d.kind {
                                            DeclKind::Rec(rec_idx) => {
                                                let r = &self.p.recs[rec_idx as usize];
                                                let (xs_start, xs_len) = self.arg_span(cur);
                                                let Some(pos) = r
                                                    .checked_major()
                                                    .filter(|&p| !r.rules.is_empty() && p < xs_len)
                                                else {
                                                    self.record_core(croot, cur);
                                                    if cur != croot {
                                                        self.h.slots[cur as usize]
                                                            .memo
                                                            .set_core(cur);
                                                    }
                                                    break cur;
                                                };
                                                let item = self.h.args[xs_start + pos];
                                                // Fast structure-eta shortcut (identical to `iota`).
                                                if let [rule] = r.rules.as_ref() {
                                                    let already_ctor = matches!(
                                                        self.node(self.head(item)),
                                                        Val::Const(k, _) if k == rule.ctor
                                                    );
                                                    if !r.k && !already_ctor {
                                                        if let Some(c) = self.p.ctor(rule.ctor) {
                                                            if rule.fields == c.fields
                                                                && (c.fields as usize)
                                                                    <= crate::MAX_CALL_ARITY
                                                                && self
                                                                    .structure(c.induct)
                                                                    .is_some()
                                                            {
                                                                if let Some(fam) =
                                                                    self.p.get(c.induct)
                                                                {
                                                                    if (self.p.v320
                                                                        || self
                                                                            .p
                                                                            .returns_type(fam.ty))
                                                                        && d.group == fam.group
                                                                    {
                                                                        let nfields =
                                                                            rule.fields as usize;
                                                                        if self
                                                                            .h
                                                                            .slots
                                                                            .len()
                                                                            .saturating_add(nfields)
                                                                            >= self.heap_cap
                                                                            || self
                                                                                .h
                                                                                .args
                                                                                .len()
                                                                                .saturating_add(
                                                                                    nfields,
                                                                                )
                                                                                >= self.heap_cap
                                                                        {
                                                                            return Err(V2Error::BudgetExhausted);
                                                                        }
                                                                        self.eq_impure = true;
                                                                        self.whnf_used_k = true;
                                                                        let mut fields =
                                                                            SmallArgs::new();
                                                                        for i in 0..rule.fields {
                                                                            fields.push(self.v(
                                                                                Val::Proj(
                                                                                    c.induct, i,
                                                                                    item,
                                                                                ),
                                                                            ));
                                                                        }
                                                                        match self.apply_rule_with_slice_fields(
                                                                            *rule,
                                                                            us,
                                                                            d,
                                                                            (xs_start, pos),
                                                                            &fields,
                                                                            (xs_start + pos + 1, xs_len - pos - 1),
                                                                        )? {
                                                                            CoreStep::Done(res) => {
                                                                                self.record_core(
                                                                                    croot, res,
                                                                                );
                                                                                if cur != croot {
                                                                                    self.record_core(
                                                                                        cur, res,
                                                                                    );
                                                                                }
                                                                                break res;
                                                                            }
                                                                            CoreStep::Continue(
                                                                                next,
                                                                            ) => {
                                                                                self.steps += 1;
                                                                                if self.steps
                                                                                    >= self.budget
                                                                                {
                                                                                    return Err(V2Error::BudgetExhausted);
                                                                                }
                                                                                cur = next;
                                                                                continue;
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                if !r.k {
                                                    let skip_whnf = self.p.v320 && {
                                                        let ty = self.known_type(item)?;
                                                        self.prop(ty)?
                                                    };
                                                    if skip_whnf {
                                                        if r.rules.len() == 1
                                                            && !matches!(
                                                                self.node(self.head(item)),
                                                                Val::Const(n, _) if self.p.ctor(n).is_some()
                                                            )
                                                        {
                                                            let ctor_name = r.rules[0].ctor;
                                                            let info =
                                                                self.p.ctor(ctor_name).ok_or_else(
                                                                    || {
                                                                        V2Error::invalid(
                                                                            "BAD_REC_CTOR",
                                                                            "recursor for non-constructor",
                                                                        )
                                                                    },
                                                                )?;
                                                            if (info.fields as usize)
                                                                <= crate::MAX_CALL_ARITY
                                                                && self
                                                                    .structure(info.induct)
                                                                    .is_some()
                                                            {
                                                                let ty = self.known_type(item)?;
                                                                stack.push(
                                                                    Frame::CoreIotaStructType {
                                                                        root: croot,
                                                                        cur,
                                                                        d,
                                                                        rec_idx,
                                                                        us,
                                                                        pos,
                                                                        major: item,
                                                                        ctor_name,
                                                                    },
                                                                );
                                                                goal = Goal::Whnf(ty);
                                                                continue 'dispatch;
                                                            }
                                                        }
                                                        match self
                                                            .finish_iota(cur, d, r, us, pos, item)?
                                                        {
                                                            CoreStep::Done(res) => {
                                                                self.record_core(croot, res);
                                                                if cur != croot {
                                                                    self.record_core(cur, res);
                                                                }
                                                                break res;
                                                            }
                                                            CoreStep::Continue(next) => {
                                                                self.charge_step()?;
                                                                cur = next;
                                                                continue;
                                                            }
                                                        }
                                                    }
                                                    stack.push(Frame::CoreIotaMajor {
                                                        root: croot,
                                                        cur,
                                                        d,
                                                        rec_idx,
                                                        us,
                                                        pos,
                                                        item,
                                                    });
                                                    goal = Goal::Whnf(item);
                                                    continue 'dispatch;
                                                }
                                                // K-reduction path: normalize major's type iteratively on our heap stack.
                                                if r.rules.len() == 1 {
                                                    let ctor_name = r.rules[0].ctor;
                                                    if self.p.ctor(ctor_name).is_none() {
                                                        return Err(V2Error::invalid(
                                                            "BAD_REC_CTOR",
                                                            "recursor for non-constructor",
                                                        ));
                                                    }
                                                    let ty = self.known_type(item)?;
                                                    stack.push(Frame::CoreIotaKType {
                                                        root: croot,
                                                        cur,
                                                        d,
                                                        rec_idx,
                                                        us,
                                                        pos,
                                                        item,
                                                        ctor_name,
                                                    });
                                                    goal = Goal::Whnf(ty);
                                                    continue 'dispatch;
                                                }
                                                stack.push(Frame::CoreIotaKMajor {
                                                    root: croot,
                                                    cur,
                                                    d,
                                                    rec_idx,
                                                    us,
                                                    pos,
                                                });
                                                goal = Goal::Whnf(item);
                                                continue 'dispatch;
                                            }
                                            DeclKind::Quot(
                                                qk @ (QuotKind::Lift | QuotKind::Ind),
                                            ) => {
                                                let (xs_start, xs_len) = self.arg_span(cur);
                                                let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                                                if xs_len <= pos {
                                                    self.record_core(croot, cur);
                                                    if cur != croot {
                                                        self.h.slots[cur as usize]
                                                            .memo
                                                            .set_core(cur);
                                                    }
                                                    break cur;
                                                }
                                                let major_q = self.h.args[xs_start + pos];
                                                stack.push(Frame::CoreQuot {
                                                    root: croot,
                                                    cur,
                                                    pos,
                                                });
                                                goal = Goal::Whnf(major_q);
                                                continue 'dispatch;
                                            }
                                            DeclKind::Axiom
                                            | DeclKind::Def { .. }
                                            | DeclKind::Thm(_)
                                            | DeclKind::Opaque(_)
                                            | DeclKind::Quot(QuotKind::Type | QuotKind::Ctor)
                                            | DeclKind::Ind(_)
                                            | DeclKind::Ctor(_) => {
                                                self.record_core(croot, cur);
                                                if cur != croot {
                                                    self.h.slots[cur as usize].memo.set_core(cur);
                                                }
                                                break cur;
                                            }
                                        }
                                    }
                                    Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {
                                        stack.push(Frame::CoreAppHead {
                                            root: croot,
                                            cur,
                                            idx: 0,
                                        });
                                        goal = Goal::Core {
                                            root: head,
                                            cur: head,
                                        };
                                        continue 'dispatch;
                                    }
                                    Val::Sort(_)
                                    | Val::Local(..)
                                    | Val::App(..)
                                    | Val::Pi(..)
                                    | Val::Small(_)
                                    | Val::Big(_)
                                    | Val::Str(_)
                                    | Val::Bytes(_) => {
                                        self.record_core(croot, cur);
                                        if cur != croot {
                                            self.h.slots[cur as usize].memo.set_core(cur);
                                        }
                                        break cur;
                                    }
                                }
                            }
                            Val::Sort(_)
                            | Val::Local(..)
                            | Val::Const(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_)
                            | Val::Bytes(_) => {
                                self.record_core(croot, cur);
                                if cur != croot {
                                    self.h.slots[cur as usize].memo.set_core(cur);
                                }
                                break cur;
                            }
                        }
                    };
                }
            }

            // Deliver `result` up the continuation stack.
            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::WhnfStep {
                        orig,
                        mut anchor,
                        mut steps,
                        initialized,
                    } => {
                        let v = result;
                        if !initialized {
                            anchor = v;
                        } else {
                            if v == anchor {
                                self.record_whnf(orig, v);
                                result = v;
                                continue;
                            }
                            steps += 1;
                            if steps.is_power_of_two() {
                                anchor = v;
                            }
                        }
                        let prev = self.h.slots[v as usize].memo.wh_raw();
                        if prev != 0 {
                            let pv = self.unpack_whnf_hit(v, prev);
                            self.record_whnf(orig, pv);
                            result = pv;
                            continue;
                        }
                        match self.reduce_nat(v)? {
                            NatStep::Reduced(n) => {
                                self.record_whnf(orig, n);
                                result = n;
                                continue;
                            }
                            NatStep::DeferDelta => {
                                self.record_whnf(orig, v);
                                result = v;
                                continue;
                            }
                            NatStep::Fallback => {}
                        }
                        let next = self.delta(v)?;
                        if next == v {
                            self.record_whnf(orig, v);
                            result = v;
                            continue;
                        }
                        self.charge_step()?;
                        stack.push(Frame::WhnfStep {
                            orig,
                            anchor,
                            steps,
                            initialized: true,
                        });
                        goal = Goal::Core {
                            root: next,
                            cur: next,
                        };
                        continue 'dispatch;
                    }
                    Frame::CoreProj {
                        root: croot,
                        cur,
                        sname,
                        idx,
                    } => {
                        if self.p.v320 {
                            if let Val::Str(si) = self.node(result) {
                                if sname == self.prim.string && idx == 0 {
                                    self.validate_string()?;
                                    let next = self.v(Val::Bytes(si | ABS));
                                    self.charge_step()?;
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: next,
                                    };
                                    continue 'dispatch;
                                }
                                self.record_core(croot, cur);
                                if cur != croot {
                                    self.h.slots[cur as usize].memo.set_core(cur);
                                }
                                result = cur;
                                continue;
                            } else if let Val::Bytes(bi) = self.node(result) {
                                if sname == self.prim.byte_array && idx == 0 {
                                    let next = self.byte_array_lit_data(bi)?;
                                    self.charge_step()?;
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: next,
                                    };
                                    continue 'dispatch;
                                }
                                self.record_core(croot, cur);
                                if cur != croot {
                                    self.h.slots[cur as usize].memo.set_core(cur);
                                }
                                result = cur;
                                continue;
                            }
                        }
                        let a = self.expand_literal(result)?;
                        if let Val::Const(k, _) = self.node(self.head(a)) {
                            if let Some(ctor) = self.p.ctor(k) {
                                let Some(field) = self.arg_at(a, (ctor.params + idx) as usize)
                                else {
                                    return Err(V2Error::invalid(
                                        "PROJ_MISSING_FIELD",
                                        "constructor field missing",
                                    ));
                                };
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: field,
                                };
                                continue 'dispatch;
                            }
                        }
                        self.record_core(croot, cur);
                        if cur != croot {
                            self.h.slots[cur as usize].memo.set_core(cur);
                        }
                        result = cur;
                    }
                    Frame::CoreQuot {
                        root: croot,
                        cur,
                        pos,
                    } => {
                        if let Val::Const(name, _) = self.node(self.head(result)) {
                            let kind = self.decl(name)?.kind;
                            if matches!(kind, DeclKind::Quot(QuotKind::Ctor)) {
                                if let [_, _, a] = *self.slice(result) {
                                    let (xs_start, xs_len) = self.arg_span(cur);
                                    let fn_arg = self.h.args[xs_start + 3];
                                    let f = self.app(fn_arg, a);
                                    let r = self.apps_from_span(
                                        f,
                                        xs_start + pos + 1,
                                        xs_len - pos - 1,
                                    );
                                    self.charge_step()?;
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: r,
                                    };
                                    continue 'dispatch;
                                }
                            }
                        }
                        self.record_core(croot, cur);
                        if cur != croot {
                            self.h.slots[cur as usize].memo.set_core(cur);
                        }
                        result = cur;
                    }
                    Frame::CoreAppHead {
                        root: croot,
                        cur,
                        idx,
                    } => {
                        let (xs_start, xs_len) = self.arg_span(cur);
                        match self.node(result) {
                            Val::Lam(_, s) if (s.0 & ABS) == 0 => {
                                let arg = self.h.args[xs_start + idx];
                                let env = self.extend(s.1, arg, s.0);
                                let y = self.apply_source_span(
                                    s.0,
                                    env,
                                    xs_start + idx + 1,
                                    xs_len - idx - 1,
                                )?;
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: y,
                                };
                                continue 'dispatch;
                            }
                            Val::Lam(_, s) => {
                                let arg = self.h.args[xs_start + idx];
                                let next_f = self.inst(s, arg)?;
                                self.charge_step()?;
                                if idx + 1 < xs_len {
                                    stack.push(Frame::CoreAppHead {
                                        root: croot,
                                        cur,
                                        idx: idx + 1,
                                    });
                                    goal = Goal::Core {
                                        root: next_f,
                                        cur: next_f,
                                    };
                                } else {
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: next_f,
                                    };
                                }
                                continue 'dispatch;
                            }
                            Val::Sort(_)
                            | Val::Local(..)
                            | Val::Const(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_)
                            | Val::Bytes(_) => {
                                let r = self.apps_from_span(result, xs_start + idx, xs_len - idx);
                                if r == cur {
                                    self.record_core(croot, cur);
                                    if cur != croot {
                                        self.h.slots[cur as usize].memo.set_core(cur);
                                    }
                                    result = cur;
                                } else {
                                    self.charge_step()?;
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: r,
                                    };
                                    continue 'dispatch;
                                }
                            }
                        }
                    }
                    Frame::CoreIotaMajor {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                        item,
                    } => {
                        let major = self.expand_literal(result)?;
                        let r = &self.p.recs[rec_idx as usize];
                        if r.rules.len() == 1
                            && !matches!(
                                self.node(self.head(major)),
                                Val::Const(n, _) if self.p.ctor(n).is_some()
                            )
                        {
                            let ctor_name = r.rules[0].ctor;
                            let info = self.p.ctor(ctor_name).ok_or_else(|| {
                                V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor")
                            })?;
                            if self.structure(info.induct).is_some() {
                                let ty = self.known_type(item)?;
                                stack.push(Frame::CoreIotaStructType {
                                    root: croot,
                                    cur,
                                    d,
                                    rec_idx,
                                    us,
                                    pos,
                                    major,
                                    ctor_name,
                                });
                                goal = Goal::Whnf(ty);
                                continue 'dispatch;
                            }
                        }
                        match self.finish_iota(cur, d, r, us, pos, major)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                    Frame::CoreIotaStructType {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                        mut major,
                        ctor_name,
                    } => {
                        let ty = result;
                        let info = self.p.ctor(ctor_name).ok_or_else(|| {
                            V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor")
                        })?;
                        let ind = info.induct;
                        if let Val::Const(owner, ls) = self.node(self.head(ty)) {
                            if owner == ind {
                                let (ty_start, ty_len) = self.arg_span(ty);
                                let ctor = self.v(Val::Const(ctor_name, ls));
                                if ty_len < info.params as usize {
                                    return Err(V2Error::invalid(
                                        "UNSATURATED_MAJOR",
                                        "unsaturated major premise type",
                                    ));
                                }
                                let c = self.apps_from_span(ctor, ty_start, info.params as usize);
                                if (info.fields as usize) <= crate::MAX_CALL_ARITY
                                    && (self.p.v320 || !self.prop(ty)?)
                                {
                                    let nfields = info.fields as usize;
                                    if self.h.slots.len().saturating_add(nfields) >= self.heap_cap
                                        || self.h.args.len().saturating_add(nfields)
                                            >= self.heap_cap
                                    {
                                        return Err(V2Error::BudgetExhausted);
                                    }
                                    self.eq_impure = true;
                                    self.whnf_used_k = true;
                                    let mut projs = SmallArgs::new();
                                    for i in 0..info.fields {
                                        let p = self.v(Val::Proj(ind, i, major));
                                        projs.push(p);
                                    }
                                    major = self.apps(c, &projs);
                                }
                            }
                        }
                        let r = &self.p.recs[rec_idx as usize];
                        match self.finish_iota(cur, d, r, us, pos, major)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                    Frame::CoreIotaKType {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                        item,
                        ctor_name,
                    } => {
                        let ty = result;
                        let info = self.p.ctor(ctor_name).ok_or_else(|| {
                            V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor")
                        })?;
                        let mut major = item;
                        if let Val::Const(owner, ls) = self.node(self.head(ty)) {
                            if owner == info.induct {
                                let (ty_start, ty_len) = self.arg_span(ty);
                                let ctor = self.v(Val::Const(ctor_name, ls));
                                if ty_len < info.params as usize {
                                    return Err(V2Error::invalid(
                                        "UNSATURATED_MAJOR",
                                        "unsaturated major premise type",
                                    ));
                                }
                                let c = self.apps_from_span(ctor, ty_start, info.params as usize);
                                let ct = self.known_type(c)?;
                                if self.eq(ct, ty)? {
                                    self.eq_impure = true;
                                    self.whnf_used_k = true;
                                    major = c;
                                }
                            }
                        }
                        if major == item && !self.p.v320 {
                            stack.push(Frame::CoreIotaKMajor {
                                root: croot,
                                cur,
                                d,
                                rec_idx,
                                us,
                                pos,
                            });
                            goal = Goal::Whnf(item);
                            continue 'dispatch;
                        }
                        let r = &self.p.recs[rec_idx as usize];
                        match self.finish_iota(cur, d, r, us, pos, major)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                    Frame::CoreIotaKMajor {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                    } => {
                        let r = &self.p.recs[rec_idx as usize];
                        match self.finish_iota(cur, d, r, us, pos, result)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                }
            }
            return Ok(result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::{CheckPolicy, Scope};

    #[test]
    fn reduce_app_abs_lambda_charges_step_budget() {
        let mut arena = GlobalArena::new();
        arena.finalize_readonly();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let l1 = c.h.levels.succ(0);
        let type0 = c.v(Val::Sort(l1));
        let mut lam = prop;
        for _ in 0..32 {
            // Abstracted binder unused in `prop` so `inst`/`replace` returns immediately via `absent`.
            let loc = c.local(type0);
            lam = c.v(Val::Lam(type0, Scope(ABS | loc, lam)));
        }
        let args = vec![prop; 32];
        let app = c.apps(lam, &args);
        c.budget = c.steps + 5;
        assert!(
            matches!(c.core(app), Err(V2Error::BudgetExhausted)),
            "ABS lambda beta reduction must respect step budget"
        );
        c.budget = u64::MAX;
        assert_eq!(c.core(app).unwrap(), prop);
        assert_eq!(c.depth, 0);
    }

    #[test]
    fn memo_16b_core_and_delta_do_not_clobber_rec_or_def() {
        use crate::types::{
            BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, NameId,
            RecursorInfo, RecursorRule, ReducibilityHints,
        };
        assert_eq!(std::mem::size_of::<crate::Memo>(), 16);

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);

        // Simple 0-param, 0-field inductive `MyUnit : Type`, ctor `MyUnit.mk`, rec `MyUnit.rec`.
        let n_unit = a.intern_name_str(NameId::ANONYMOUS, "MyUnit");
        let n_mk = a.intern_name_str(n_unit, "mk");
        let n_rec = a.intern_name_str(n_unit, "rec");
        let n_motive = a.intern_name_str(NameId::ANONYMOUS, "motive");
        let n_minor = a.intern_name_str(NameId::ANONYMOUS, "h");
        let n_t = a.intern_name_str(NameId::ANONYMOUS, "t");
        let e_unit = a.intern_const(n_unit, &[]);
        let e_mk = a.intern_const(n_mk, &[]);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let motive_ty = a.intern_forall(n_t, e_unit, type0, BinderInfo::Default);
        let minor_ty = a.intern_app(b0, e_mk);
        let b2 = a.intern_bvar(2);
        let res_ty = a.intern_app(b2, b0);
        let rec_ty_2 = a.intern_forall(n_t, e_unit, res_ty, BinderInfo::Default);
        let rec_ty_1 = a.intern_forall(n_minor, minor_ty, rec_ty_2, BinderInfo::Default);
        let rec_ty = a.intern_forall(n_motive, motive_ty, rec_ty_1, BinderInfo::Default);
        // rhs = λ motive h => h
        let rhs_inner = a.intern_lam(n_minor, minor_ty, b0, BinderInfo::Default);
        let rhs = a.intern_lam(n_motive, motive_ty, rhs_inner, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_unit,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_unit]),
                ctors: Box::new([n_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_mk,
                level_params: Box::new([]),
                ty: e_unit,
                indep_ind: n_unit,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([n_unit]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_mk,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        // Def `d : Type := Prop`
        let n_def = a.intern_name_str(NameId::ANONYMOUS, "d");
        a.push_decl(Decl::Definition {
            name: n_def,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_def]),
        });
        let _ = b1;
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        // 1. Def: delta then core, and core then delta, both preserve exact values in 16B Memo.
        let v_def = c.v(Val::Const(n_def.0, 0));
        let v_prop = c.v(Val::Sort(0));
        assert_eq!(c.core(v_def).unwrap(), v_def);
        assert_eq!(c.delta(v_def).unwrap(), v_prop);
        assert_eq!(c.core(v_def).unwrap(), v_def);
        assert_eq!(c.delta(v_def).unwrap(), v_prop);

        // 2. Rec application: calling `delta(rec_app)` BEFORE `core(rec_app)` MUST NOT write
        //    an `ABS` delta sentinel that blocks subsequent iota reduction in `core(rec_app)`!
        let v_rec = c.v(Val::Const(n_rec.0, 0));
        let v_unit = c.v(Val::Const(n_unit.0, 0));
        let v_mk = c.v(Val::Const(n_mk.0, 0));
        let l1 = c.h.levels.succ(0);
        let v_type0 = c.v(Val::Sort(l1));
        let loc_u = c.local(v_unit);
        let v_motive = c.v(Val::Lam(v_unit, Scope(ABS | loc_u, v_type0)));
        let rec_app = c.apps(v_rec, &[v_motive, v_prop, v_mk]);
        assert_eq!(c.delta(rec_app).unwrap(), rec_app);
        assert_eq!(
            c.core(rec_app).unwrap(),
            v_prop,
            "delta() on Rec must never clobber Memo::step and prevent iota reduction"
        );
    }

    #[test]
    fn def_fast_templates_match_apply_source_span_with_zero_bindings() {
        use crate::types::{
            BinderInfo, Decl, DefinitionSafety, LevelId, NameId, ReducibilityHints,
        };

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(crate::types::LevelNode::Param(u_name));
        let sort_u = a.intern_sort(lu);

        let n_x = a.intern_name_str(NameId::ANONYMOUS, "x");
        let n_y = a.intern_name_str(NameId::ANONYMOUS, "y");
        let n_f = a.intern_name_str(NameId::ANONYMOUS, "f");
        let n_s = a.intern_name_str(NameId::ANONYMOUS, "S");
        let n_k = a.intern_name_str(NameId::ANONYMOUS, "k");

        // Axiom `k.{u} : Sort u -> Sort u -> Sort u`
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let k_ty_1 = a.intern_forall(n_y, sort_u, sort_u, BinderInfo::Default);
        let k_ty = a.intern_forall(n_x, sort_u, k_ty_1, BinderInfo::Default);
        a.push_decl(Decl::Axiom {
            name: n_k,
            level_params: Box::new([u_name]),
            ty: k_ty,
            is_unsafe: false,
        });

        // 1. RetArg: `d_ret (x y : Prop) := x`
        let n_ret = a.intern_name_str(NameId::ANONYMOUS, "d_ret");
        let ret_body = a.intern_lam(n_y, prop, b1, BinderInfo::Default);
        let ret_rhs = a.intern_lam(n_x, prop, ret_body, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: n_ret,
            level_params: Box::new([]),
            ty: type0,
            val: ret_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_ret]),
        });

        // 2. Proj1: `d_proj (x y : Prop) := S.0 y`
        let n_proj = a.intern_name_str(NameId::ANONYMOUS, "d_proj");
        let p_b0 = a.intern_proj(n_s, 0, b0);
        let proj_body = a.intern_lam(n_y, prop, p_b0, BinderInfo::Default);
        let proj_rhs = a.intern_lam(n_x, prop, proj_body, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: n_proj,
            level_params: Box::new([]),
            ty: type0,
            val: proj_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_proj]),
        });

        // 3. BinderFree with universe parameter, nested App, and nested Proj:
        //    `d_bf.{u} (f x y : Sort u) := f (k.{u} (S.1 y) x) x`
        let n_bf = a.intern_name_str(NameId::ANONYMOUS, "d_bf");
        let e_ku = a.intern_const(n_k, &[lu]);
        let p_y = a.intern_proj(n_s, 1, b0);
        let k_app1 = a.intern_app(e_ku, p_y);
        let k_app2 = a.intern_app(k_app1, b1);
        let f_app1 = a.intern_app(b2, k_app2);
        let f_app2 = a.intern_app(f_app1, b1);
        let bf_l2 = a.intern_lam(n_y, sort_u, f_app2, BinderInfo::Default);
        let bf_l1 = a.intern_lam(n_x, sort_u, bf_l2, BinderInfo::Default);
        let bf_rhs = a.intern_lam(n_f, sort_u, bf_l1, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: n_bf,
            level_params: Box::new([u_name]),
            ty: type0,
            val: bf_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bf]),
        });

        let e_bf_l1 = a.intern_const(n_bf, &[l1]);
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        // Verify build-time classification tags.
        let DeclKind::Def { fast: f_ret, .. } = view.get(n_ret.0).unwrap().kind else {
            panic!("expected Def");
        };
        assert_eq!(f_ret.kind(), DefFast::KIND_RET_ARG);
        assert_eq!(f_ret.arity(), 2);
        assert_eq!(f_ret.arg_idx(), 0);

        let DeclKind::Def { fast: f_proj, .. } = view.get(n_proj.0).unwrap().kind else {
            panic!("expected Def");
        };
        assert_eq!(f_proj.kind(), DefFast::KIND_PROJ1);
        assert_eq!(f_proj.arity(), 2);
        assert_eq!(f_proj.arg_idx(), 1);

        let DeclKind::Def {
            rhs: bf_rhs_e,
            fast: f_bf,
            ..
        } = view.get(n_bf.0).unwrap().kind
        else {
            panic!("expected Def");
        };
        assert_eq!(f_bf.kind(), DefFast::KIND_BINDER_FREE);
        assert_eq!(f_bf.arity(), 3);
        assert!(f_bf.open_levels());

        // Construct local arguments and compare `delta()` vs generic `apply_source_span()`.
        let v_prop = c.v(Val::Sort(0));
        let v_l1 = c.h.levels.succ(0);
        let v_type0 = c.v(Val::Sort(v_l1));
        let vx = c.local(v_prop);
        let vy = c.local(v_prop);
        let vf = c.local(v_type0);
        let vz = c.local(v_prop);

        // Saturated + over-saturated RetArg allocates zero `Binding`s.
        let env_before = c.h.env.len();
        let v_ret = c.v(Val::Const(n_ret.0, 0));
        let app_ret = c.apps(v_ret, &[vx, vy, vz]);
        assert_eq!(c.delta(app_ret).unwrap(), c.app(vx, vz));
        assert_eq!(c.h.env.len(), env_before);

        // Saturated + over-saturated Proj1 allocates zero `Binding`s.
        let v_proj = c.v(Val::Const(n_proj.0, 0));
        let app_proj = c.apps(v_proj, &[vx, vy, vz]);
        let expected_proj = c.v(Val::Proj(n_s.0, 0, vy));
        assert_eq!(c.delta(app_proj).unwrap(), c.app(expected_proj, vz));
        assert_eq!(c.h.env.len(), env_before);

        // Saturated + over-saturated BinderFree with universe level `l1` allocates only the
        // universe-root `Binding` (zero per-argument `Binding`s) and matches `apply_source_span`.
        let v_bf = c.eval(e_bf_l1.0, 0).unwrap();
        let Val::Const(_, us) = c.node(v_bf) else {
            panic!("expected Const");
        };
        let app_bf = c.apps(v_bf, &[vf, vx, vy, vz]);
        let env_before_bf = c.h.env.len();
        let fast_res = c.delta(app_bf).unwrap();
        let env_after_bf = c.h.env.len();
        if NATIVE_DEPTH_LIMIT > 0 {
            assert!(
                env_after_bf <= env_before_bf + 1,
                "BinderFree delta must allocate at most the universe root Binding (grew by {})",
                env_after_bf - env_before_bf
            );
        }

        let d_bf = view.get(n_bf.0).unwrap();
        let root = c.root(d_bf.params, us);
        let (span_start, span_len) = c.arg_span(app_bf);
        let ref_res = c
            .apply_source_span(bf_rhs_e, root, span_start, span_len)
            .unwrap();
        assert_eq!(fast_res, ref_res);

        // Undersaturated BinderFree falls back cleanly to `apply_source_span` producing a `Val::Lam`.
        let under_bf = c.apps(v_bf, &[vf, vx]);
        let under_res = c.delta(under_bf).unwrap();
        assert!(matches!(c.node(under_res), Val::Lam(..)));
    }
}
