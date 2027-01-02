//! Capture-avoiding substitution (`replace` / `replace_iter`) and local-capture checks.

use rustc_hash::FxHashSet as Set;

use crate::locals::absent;
use crate::source::{Name, E};
use crate::{Check, Env, Scope, SmallArgs, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V};

impl Check<'_> {
    /// Capture-avoiding substitution `v[local := arg]` in the `Val` domain.
    #[inline(always)]
    pub(crate) fn replace(&mut self, v: V, local: V, arg: V) -> R<V> {
        if v == local {
            return Ok(arg);
        }
        if v < local || arg == local {
            return Ok(v);
        }
        if let Val::Local(i, _) = self.node(local) {
            if absent(self.top(v), i) {
                return Ok(v);
            }
        }
        self.replace_miss(v, local, arg)
    }

    #[inline]
    fn replace_lacks_bit(&self, local: V) -> u16 {
        let len = self.h.replace_lacks_len as usize;
        for (i, &cand) in self.h.replace_lacks_locals.iter().enumerate().take(len) {
            if cand == local {
                return 1u16 << i;
            }
        }
        0
    }

    #[cold]
    #[inline(never)]
    fn record_replace_lacks(&mut self, v: V, local: V) {
        let mut bit = self.replace_lacks_bit(local);
        if bit == 0 {
            let len = self.h.replace_lacks_len as usize;
            if len >= 16 {
                return;
            }
            self.h.replace_lacks_locals[len] = local;
            self.h.replace_lacks_len = (len + 1) as u8;
            bit = 1u16 << len;
        }
        let idx = v as usize;
        if idx >= self.h.replace_lacks.len() {
            self.h.replace_lacks.resize(idx + 1, 0);
        }
        self.h.replace_lacks[idx] |= bit;
    }

    #[inline(never)]
    fn replace_miss(&mut self, v: V, local: V, arg: V) -> R<V> {
        if !self.h.replace_lacks.is_empty() {
            let bit = self.replace_lacks_bit(local);
            if bit != 0 && (self.h.replace_lacks.get(v as usize).copied().unwrap_or(0) & bit) != 0 {
                return Ok(v);
            }
        }
        let cached = self.h.replaced.get(v, local, arg);
        if cached != 0 {
            return Ok(cached);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.replace_iter(v, local, arg);
        }
        let start_steps = self.steps;
        let r = self.with_native_frame(|this| match this.node(v) {
            Val::App(f, ..) => {
                let mut xs = this.args(v);
                let g = this.replace(f, local, arg)?;
                for x in xs.iter_mut() {
                    *x = this.replace(*x, local, arg)?;
                }
                Ok(this.apps(g, &xs))
            }
            Val::Proj(n, i, x) => {
                let nx = this.replace(x, local, arg)?;
                Ok(if nx == x { v } else { this.v_proj(n, i, nx) })
            }
            Val::Lam(d, s) => {
                let nd = this.replace(d, local, arg)?;
                let ns = this.replace_scope(s, local, arg, nd)?;
                Ok(if nd == d && ns == s {
                    v
                } else {
                    this.v_lam(nd, ns)
                })
            }
            Val::Pi(d, s) => {
                let nd = this.replace(d, local, arg)?;
                let ns = this.replace_scope(s, local, arg, nd)?;
                Ok(if nd == d && ns == s {
                    v
                } else {
                    this.v_pi(nd, ns)
                })
            }
            Val::Let(d, x, b) => {
                let nd = this.replace(d, local, arg)?;
                let nx = this.replace(x, local, arg)?;
                let nb = this.replace(b, local, arg)?;
                Ok(if nd == d && nx == x && nb == b {
                    v
                } else {
                    this.v(Val::Let(nd, nx, nb))
                })
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => Ok(v),
        })?;
        if r == v
            && (!self.h.replace_lacks.is_empty() || self.steps.saturating_sub(start_steps) >= 4_096)
        {
            self.record_replace_lacks(v, local);
        }
        self.h.replaced.insert((v, local, arg), r);
        Ok(r)
    }

    #[cold]
    fn replace_iter(&mut self, root: V, local: V, arg: V) -> R<V> {
        self.with_depth_guard(|this| this.replace_iter_inner(root, local, arg))
    }

    #[cold]
    fn replace_iter_inner(&mut self, root: V, local: V, arg: V) -> R<V> {
        enum Frame {
            App {
                orig: V,
                pending: Vec<V>,
                done: Vec<V>,
            },
            Proj {
                orig: V,
                name: Name,
                idx: u32,
            },
            Let1 {
                orig: V,
                x: V,
                b: V,
            },
            Let2 {
                orig: V,
                nd: V,
                b: V,
            },
            Let3 {
                orig: V,
                nd: V,
                nx: V,
            },
            BinderDom {
                orig: V,
                is_pi: bool,
                scope: Scope,
            },
            BinderAbsBody {
                orig: V,
                is_pi: bool,
                nd: V,
                bound: V,
            },
            BinderEnv {
                orig: V,
                is_pi: bool,
                nd: V,
                body_e: E,
                root_env: Env,
                pending: Vec<V>,
                done: Vec<V>,
            },
        }

        let local_id = match self.node(local) {
            Val::Local(i, _) => Some(i),
            Val::Sort(_)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => None,
        };

        let mut stack: Vec<Frame> = Vec::with_capacity(64);
        let mut cur = root;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.tick_step()?;
            if cur == local {
                result = arg;
            } else if cur < local
                || arg == local
                || local_id.is_some_and(|i| absent(self.top(cur), i))
            {
                result = cur;
            } else {
                let cached = self.h.replaced.get(cur, local, arg);
                if cached != 0 {
                    result = cached;
                } else {
                    match self.node(cur) {
                        Val::App(f, ..) => {
                            let slice = self.slice(cur);
                            let mut pending = Vec::with_capacity(slice.len());
                            for &x in slice.iter().rev() {
                                pending.push(x);
                            }
                            let cap = slice.len() + 1;
                            stack.push(Frame::App {
                                orig: cur,
                                pending,
                                done: Vec::with_capacity(cap),
                            });
                            cur = f;
                            continue 'dispatch;
                        }
                        Val::Proj(name, idx, x) => {
                            stack.push(Frame::Proj {
                                orig: cur,
                                name,
                                idx,
                            });
                            cur = x;
                            continue 'dispatch;
                        }
                        Val::Let(d, x, b) => {
                            stack.push(Frame::Let1 { orig: cur, x, b });
                            cur = d;
                            continue 'dispatch;
                        }
                        Val::Lam(d, scope) => {
                            stack.push(Frame::BinderDom {
                                orig: cur,
                                is_pi: false,
                                scope,
                            });
                            cur = d;
                            continue 'dispatch;
                        }
                        Val::Pi(d, scope) => {
                            stack.push(Frame::BinderDom {
                                orig: cur,
                                is_pi: true,
                                scope,
                            });
                            cur = d;
                            continue 'dispatch;
                        }
                        Val::Sort(_)
                        | Val::Local(..)
                        | Val::Const(..)
                        | Val::Small(_)
                        | Val::Big(_)
                        | Val::Str(_)
                        | Val::Bytes(_) => {
                            result = cur;
                        }
                    }
                }
            }

            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::App {
                        orig,
                        mut pending,
                        mut done,
                    } => {
                        done.push(result);
                        if let Some(next_v) = pending.pop() {
                            stack.push(Frame::App {
                                orig,
                                pending,
                                done,
                            });
                            cur = next_v;
                            continue 'dispatch;
                        }
                        let r = self.apps(done[0], &done[1..]);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::Proj { orig, name, idx } => {
                        let r = self.v(Val::Proj(name, idx, result));
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::Let1 { orig, x, b } => {
                        stack.push(Frame::Let2 {
                            orig,
                            nd: result,
                            b,
                        });
                        cur = x;
                        continue 'dispatch;
                    }
                    Frame::Let2 { orig, nd, b } => {
                        stack.push(Frame::Let3 {
                            orig,
                            nd,
                            nx: result,
                        });
                        cur = b;
                        continue 'dispatch;
                    }
                    Frame::Let3 { orig, nd, nx } => {
                        let r = self.v(Val::Let(nd, nx, result));
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::BinderDom { orig, is_pi, scope } => {
                        let nd = result;
                        if (scope.0 & ABS) != 0 {
                            let y = scope.0 & !ABS;
                            if y == local {
                                let node = if is_pi {
                                    Val::Pi(nd, scope)
                                } else {
                                    Val::Lam(nd, scope)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            } else if !self.captures(arg, y) {
                                stack.push(Frame::BinderAbsBody {
                                    orig,
                                    is_pi,
                                    nd,
                                    bound: y,
                                });
                                cur = scope.1;
                                continue 'dispatch;
                            } else {
                                // Rare capture-avoiding alpha rename: delegate to `replace_scope`
                                // with the authoritative substituted outer domain `nd`.
                                let ns = self.replace_scope(scope, local, arg, nd)?;
                                let node = if is_pi {
                                    Val::Pi(nd, ns)
                                } else {
                                    Val::Lam(nd, ns)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            }
                        } else {
                            let mut env = scope.1;
                            let mut slots = Vec::new();
                            while self.h.env[env as usize].slots[0] != 0 {
                                let row = self.h.env[env as usize];
                                slots.push(row.slots[0]);
                                env = row.parent();
                            }
                            if let Some(first_slot) = slots.pop() {
                                let cap = slots.len() + 1;
                                stack.push(Frame::BinderEnv {
                                    orig,
                                    is_pi,
                                    nd,
                                    body_e: scope.0,
                                    root_env: env,
                                    pending: slots,
                                    done: Vec::with_capacity(cap),
                                });
                                cur = first_slot;
                                continue 'dispatch;
                            } else {
                                let node = if is_pi {
                                    Val::Pi(nd, scope)
                                } else {
                                    Val::Lam(nd, scope)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            }
                        }
                    }
                    Frame::BinderAbsBody {
                        orig,
                        is_pi,
                        nd,
                        bound,
                    } => {
                        let ns = Scope(ABS | bound, result);
                        let node = if is_pi {
                            Val::Pi(nd, ns)
                        } else {
                            Val::Lam(nd, ns)
                        };
                        let r = self.v(node);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::BinderEnv {
                        orig,
                        is_pi,
                        nd,
                        body_e,
                        root_env,
                        mut pending,
                        mut done,
                    } => {
                        done.push(result);
                        if let Some(next_slot) = pending.pop() {
                            stack.push(Frame::BinderEnv {
                                orig,
                                is_pi,
                                nd,
                                body_e,
                                root_env,
                                pending,
                                done,
                            });
                            cur = next_slot;
                            continue 'dispatch;
                        }
                        let mut env = root_env;
                        for &slot in &done {
                            env = self.push(env, slot);
                        }
                        let ns = Scope(body_e, env);
                        let node = if is_pi {
                            Val::Pi(nd, ns)
                        } else {
                            Val::Lam(nd, ns)
                        };
                        let r = self.v(node);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                }
            }
            return Ok(result);
        }
    }

    pub(crate) fn captures(&self, v: V, y: V) -> bool {
        if v <= y {
            return v == y;
        }
        let Val::Local(i, _) = self.node(y) else {
            unreachable!("captures expects Local")
        };
        if absent(self.top(v), i) {
            return false;
        }
        let mut todo: Vec<V> = vec![v];
        let mut seen: Set<V> = Set::default();
        while let Some(t) = todo.pop() {
            if t == y {
                return true;
            }
            if t < y || !seen.insert(t) {
                continue;
            }
            match self.node(t) {
                Val::App(f, ..) => {
                    todo.push(f);
                    todo.extend_from_slice(self.slice(t));
                }
                Val::Proj(_, _, a) => todo.push(a),
                Val::Let(d, x, b) => {
                    todo.push(d);
                    todo.push(x);
                    todo.push(b);
                }
                Val::Lam(d, s) | Val::Pi(d, s) => {
                    todo.push(d);
                    if (s.0 & ABS) != 0 {
                        if (s.0 & !ABS) != y {
                            todo.push(s.1);
                        }
                    } else {
                        let mut env = s.1;
                        while self.h.env[env as usize].slots[0] != 0 {
                            let row = self.h.env[env as usize];
                            todo.push(row.slots[0]);
                            env = row.parent();
                        }
                    }
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => {}
            }
        }
        false
    }

    /// Substitute `x := a` into binder scope `s`, given the already-substituted outer
    /// domain `nd` of the enclosing `Val::Pi(nd, s)` / `Val::Lam(nd, s)`.
    ///
    /// # Binder Domain Invariant (`ABS` scopes)
    /// For `Scope(ABS | y, body)`, the enclosing `Val::Pi(d, s)` / `Val::Lam(d, s)` owns
    /// the sole authoritative binder domain `d`. The abstracted token `y` is strictly an
    /// opaque binder placeholder that is never extracted as a typed local (`same_syntax`,
    /// `infer`, `equality`, `inductive`, and `readback` always open scopes via `inst` with
    /// a fresh local of type `d` or a checked argument of type `d`).
    ///
    /// Leaving `y` unrefreshed on the non-capturing path preserves O(N) linear substitution
    /// on deep dependent telescopes (eagerly refreshing `y` on every dependent binder causes
    /// O(2^N) blowup because `replace(s.1, y, z)` triggers recursive re-renaming at every
    /// nested binder). On the capture-avoiding path (`self.captures(a, y)`), the fresh
    /// binder `z` is created directly from the authoritative substituted domain `nd` rather
    /// than `y`'s original stored type, so chained non-capturing + capturing substitutions
    /// always keep `local_type(z) == nd`.
    pub(crate) fn replace_scope(&mut self, s: Scope, x: V, a: V, nd: V) -> R<Scope> {
        if (s.0 & ABS) != 0 {
            let y = s.0 & !ABS;
            if x == y {
                return Ok(s);
            }
            if !self.captures(a, y) {
                return Ok(Scope(s.0, self.replace(s.1, x, a)?));
            }
            let z = self.try_local(nd)?;
            let t = self.replace(s.1, y, z)?;
            return Ok(Scope(ABS | z, self.replace(t, x, a)?));
        }
        let local_id = if let Val::Local(i, _) = self.node(x) {
            Some(i)
        } else {
            None
        };
        let mut env = s.1;
        let mut args = SmallArgs::new();
        while self.h.env[env as usize].slots[0] != 0 {
            let row = self.h.env[env as usize];
            if let Some(i) = local_id {
                if absent(row.top, i) {
                    break;
                }
            }
            args.push(self.replace(row.slots[0], x, a)?);
            env = row.parent();
        }
        for &k in args.iter().rev() {
            env = self.push(env, k);
        }
        Ok(Scope(s.0, env))
    }
}

#[cfg(test)]
mod tests {
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::types::NameId;
    use crate::{Check, CheckPolicy, Val};

    #[test]
    fn v12_replace_table_rehash_overwrite_threshold_and_reg36_non_aliasing() {
        let mut a = GlobalArena::new();
        let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
        let ng = a.intern_name_str(NameId::ANONYMOUS, "g");
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);

        let f = c.v_const(nf.0, 0);
        let g = c.v_const(ng.0, 0);
        let a1 = c.v(Val::Small(1));
        let a2 = c.v(Val::Small(2));
        let a3 = c.v(Val::Small(3));
        let a4 = c.v(Val::Small(4));
        let a5 = c.v(Val::Small(5));
        let a6 = c.v(Val::Small(6));
        let a7 = c.v(Val::Small(7));
        let a8 = c.v(Val::Small(8));

        // 1. `Reg36Cache` / `Reg78Cache` non-aliasing across arities 3..=8 and clear invalidation.
        let v3 = c.reg_fixed(f, &[a1, a2, a3]);
        let v4 = c.reg_fixed(f, &[a1, a2, a3, a4]);
        let v5 = c.reg_fixed(f, &[a1, a2, a3, a4, a5]);
        let v6 = c.reg_fixed(f, &[a1, a2, a3, a4, a5, a6]);
        let v7 = c.reg_fixed(f, &[a1, a2, a3, a4, a5, a6, a7]);
        let v8 = c.reg_fixed(f, &[a1, a2, a3, a4, a5, a6, a7, a8]);
        assert!(c.h.reg36_cache.is_some());
        assert!(c.h.reg78_cache.is_allocated());
        assert_eq!(c.reg_fixed(f, &[a1, a2, a3]), v3);
        assert_eq!(c.reg_fixed(f, &[a1, a2, a3, a4]), v4);
        assert_eq!(c.reg_fixed(f, &[a1, a2, a3, a4, a5]), v5);
        assert_eq!(c.reg_fixed(f, &[a1, a2, a3, a4, a5, a6]), v6);
        assert_eq!(c.reg_fixed(f, &[a1, a2, a3, a4, a5, a6, a7]), v7);
        assert_eq!(c.reg_fixed(f, &[a1, a2, a3, a4, a5, a6, a7, a8]), v8);
        assert_ne!(v3, v4);
        assert_ne!(v4, v5);
        assert_ne!(v5, v6);
        assert_ne!(v6, v7);
        assert_ne!(v7, v8);

        // 2. `ReplaceTable` exact DAG memoization (`2^300` leaves, 300 nodes): completes in
        // linear time with zero evictions on both native and `force-iter` paths.
        let x = c.local(1);
        let mut dag = x;
        for _ in 0..300 {
            dag = c.reg2(g, dag, dag);
        }
        let steps_before = c.steps;
        let replaced = c.replace(dag, x, a1).unwrap();
        let steps_dag = c.steps - steps_before;
        assert!(c.h.replaced.len() >= 300);
        assert!(
            steps_dag < 5_000,
            "shared binary DAG replace must stay linear with exact ReplaceTable (took {steps_dag})"
        );
        // Repeated call hits `ReplaceTable` in O(1) without re-walking.
        let steps_hit_before = c.steps;
        assert_eq!(c.replace(dag, x, a1).unwrap(), replaced);
        assert_eq!(c.steps, steps_hit_before);

        // 3. `Heap::clear()` and `clear_for_reuse()` cleanly invalidate both tables.
        c.h.clear();
        assert_eq!(c.h.replaced.len(), 0);
        assert!(c.h.reg36_cache.is_some());
        assert!(c.h.reg78_cache.is_allocated());
        let f_after = c.v_const(nf.0, 0);
        let b1 = c.v(Val::Small(10));
        let b2 = c.v(Val::Small(20));
        let b3 = c.v(Val::Small(30));
        let b4 = c.v(Val::Small(40));
        let b5 = c.v(Val::Small(50));
        let b6 = c.v(Val::Small(60));
        let b7 = c.v(Val::Small(70));
        let b8 = c.v(Val::Small(80));
        let nv3 = c.reg_fixed(f_after, &[b1, b2, b3]);
        let nv7 = c.reg_fixed(f_after, &[b1, b2, b3, b4, b5, b6, b7]);
        let nv8 = c.reg_fixed(f_after, &[b1, b2, b3, b4, b5, b6, b7, b8]);
        assert_eq!(c.reg_fixed(f_after, &[b1, b2, b3]), nv3);
        assert_eq!(c.reg_fixed(f_after, &[b1, b2, b3, b4, b5, b6, b7]), nv7);
        assert_eq!(c.reg_fixed(f_after, &[b1, b2, b3, b4, b5, b6, b7, b8]), nv8);
        assert_ne!(nv7, nv8);
        c.h.clear_for_reuse();
        assert!(c.h.push_cache.is_none());
        assert!(c.h.reg36_cache.is_none());
        assert!(!c.h.reg78_cache.is_allocated());
        assert_eq!(c.h.replaced.len(), 0);

        // Verify worker-tiered `Reg78Cache` sizing (`16,384` for `-j 1..=4`, `4,096` for `-j 8`).
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut h4 = crate::heap::Heap::for_workers(4);
            h4.reg78_cache.put(0, crate::heap::Reg78Slot::default());
            assert_eq!(
                h4.reg78_cache.len(),
                1 << crate::heap::REG78_CACHE_BITS_LARGE
            );
            let mut h8 = crate::heap::Heap::for_workers(8);
            h8.reg78_cache.put(0, crate::heap::Reg78Slot::default());
            assert_eq!(
                h8.reg78_cache.len(),
                1 << crate::heap::REG78_CACHE_BITS_SMALL
            );
        }

        // 4. Direct `ReplaceTable` stress: live `rehash` growth past `MIN_CAP / 2 = 2048`,
        //    same-key overwrite without duplicating `len`, and `cap >= 65_536` 75% load switch.
        let mut tbl = crate::heap::ReplaceTable::default();
        assert_eq!(tbl.len(), 0);
        assert_eq!(tbl.get(1, 2, 3), 0);

        // Grow from empty -> 4,096 -> 8,192 (crossing 2,048).
        for i in 1u32..=2_500 {
            tbl.insert((i, 1, 2), i + 10_000);
        }
        assert_eq!(tbl.capacity(), 8_192);
        assert_eq!(tbl.len(), 2_500);
        for i in 1u32..=2_500 {
            assert_eq!(tbl.get(i, 1, 2), i + 10_000);
        }

        // Same-key overwrite updates value in place without growing `len`.
        tbl.insert((42, 1, 2), 999_999);
        assert_eq!(tbl.len(), 2_500);
        assert_eq!(tbl.get(42, 1, 2), 999_999);

        // Grow to `65_536` (at 32,768 -> 65,536 threshold is 50%: triggers at 16,385 -> 65,536?
        // Wait: cap=32,768 has threshold 16,384, so 16,385 triggers cap=65,536 where threshold
        // switches to 75% = 49,152!).
        for i in 2_501u32..=49_152 {
            tbl.insert((i, 1, 2), i + 10_000);
        }
        assert_eq!(
            tbl.capacity(),
            65_536,
            "at cap=65_536, 75% load factor must hold 49,152 entries without rehashing"
        );
        assert_eq!(tbl.len(), 49_152);
        assert_eq!(tbl.get(42, 1, 2), 999_999);
        assert_eq!(tbl.get(49_152, 1, 2), 59_152);

        // Inserting the 49,153rd entry crosses 75% and rehashes cleanly to 131,072.
        tbl.insert((49_153, 1, 2), 59_153);
        assert_eq!(tbl.capacity(), 131_072);
        assert_eq!(tbl.len(), 49_153);
        assert_eq!(tbl.get(42, 1, 2), 999_999);
        assert_eq!(tbl.get(1, 1, 2), 10_001);
        assert_eq!(tbl.get(49_153, 1, 2), 59_153);
    }
}
