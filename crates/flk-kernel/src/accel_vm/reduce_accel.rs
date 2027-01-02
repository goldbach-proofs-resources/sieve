//! Ring 1 weak-head reduction accelerators: zero-allocation binder-free evaluator
//! (`eval_binder_free_*`), span-direct lambda/recursor-rule appliers (`apply_source_span*`,
//! `apply_rule_*`), and lazy projection-over-definition chain peeling (`reduce_proj_chain_step`,
//! `try_lazy_proj_def_chain`).
//!
//! Strictly compiled out under `--no-default-features --features minimal-tcb`; Ring 0 uses
//! direct textbook `eval` + `apps` + `whnf` projection rules.

use crate::accel_vm::{
    ProjDefCacheSlot, ProjStepSlot, WorkerAccelCache, PROJ_DEF_BF_BIT, PROJ_DEF_BF_KNOWN_BIT,
    PROJ_DEF_BITS, PROJ_DEF_EXTRA_BIT, PROJ_DEF_PEELED_MASK, PROJ_STEP_BITS,
};
use crate::reduce::{CoreRes, CoreStep};
use crate::source::{
    is_def_body_binder_free, DeclEntry, DeclKind, DefFast, List, Name, RecRuleEntry,
    SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, NAME_FLAG_CTOR, NAME_FLAG_CTOR_DEF, NAME_FLAG_DEF,
    NAME_FLAG_FAST_PROJ, NAME_FLAG_QUOT_ELIM, NAME_FLAG_REC, NAME_FLAG_THM, OPEN_LEVELS, TAG_APP,
    TAG_BVAR, TAG_CONST, TAG_LAM, TAG_PROJ,
};
use crate::{Check, Env, SmallArgs, V2Error, Val, ABS, NATIVE_DEPTH_LIMIT, R, V};

enum FastProjPeel {
    Proj(Name, u32, V),
    Id(V),
}

impl Check<'_> {
    /// Inline `TAG_BVAR` fast path for binder-free arguments, avoiding a recursive frame on
    /// direct parameter references.
    #[inline(always)]
    pub(crate) fn eval_binder_free_v(&mut self, e: E, root: Env, start: usize, arity: usize) -> V {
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
    pub(crate) fn eval_binder_free_with_tail_v(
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
    pub(crate) fn apply_lam_scope_span_v(&mut self, s0: E, s1: Env, start: usize, len: usize) -> V {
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

    pub(crate) fn apply_rule_with_slice_fields_step(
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

    pub(crate) fn apply_rule_with_slice_fields(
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

    pub(crate) fn apply_rule_spans_step(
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

    pub(crate) fn apply_rule_spans(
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
            >> (64 - PROJ_DEF_BITS)) as usize;
        if can_cache {
            if let Some(cache) = self.h.accel_l1.proj_def_cache.as_deref() {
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
                    .accel_l1
                    .proj_def_cache
                    .get_or_insert_with(WorkerAccelCache::alloc_proj_def_cache);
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
                        .accel_l1
                        .proj_def_cache
                        .get_or_insert_with(WorkerAccelCache::alloc_proj_def_cache);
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
                    .accel_l1
                    .proj_def_cache
                    .get_or_insert_with(WorkerAccelCache::alloc_proj_def_cache);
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
                    .accel_l1
                    .proj_def_cache
                    .get_or_insert_with(WorkerAccelCache::alloc_proj_def_cache);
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
        if (self.p.name_flag(n) & NAME_FLAG_FAST_PROJ) == 0 {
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
    pub(crate) fn reduce_proj_chain_step(&mut self, t: V, sname: Name, i: u32, x: V) -> CoreRes {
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
                let step_fidx_gen =
                    (u32::from(self.h.accel_l1.prefix_gen) << 16) | (cur_i & 0xFFFF);
                let step_idx = if can_step_cache {
                    let h = (u64::from(base) ^ (u64::from(cur_i) << 24))
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ u64::from(cur_sname).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    (h >> (64 - PROJ_STEP_BITS)) as usize
                } else {
                    0
                };
                if can_step_cache {
                    if let Some(cache) = self.h.accel_l1.proj_step_cache.as_deref() {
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
                                .accel_l1
                                .proj_step_cache
                                .get_or_insert_with(WorkerAccelCache::alloc_proj_step_cache);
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
                        if let Err(err) = self.validate_string_lit(si) {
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
    pub(crate) fn try_lazy_proj_def(
        &mut self,
        sname: Name,
        field_idx: u32,
        base: V,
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
    pub(crate) fn is_proj_stuck_neutral(&self, v: V) -> bool {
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
}
