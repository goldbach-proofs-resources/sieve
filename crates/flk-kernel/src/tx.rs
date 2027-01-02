//! Transactional elaborator / LSP local-context queries (`LocalCtx`, `V2Transaction`).

use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use crate::arena::intern::{ArenaCheckpoint, GlobalArena, InductiveBlockSpan};
use crate::compute::ComputeScratch;
use crate::decl::{expr_has_loose_bvar_exact, CheckStats};
use crate::nat::Primitives;
use crate::readback::{format_name, ReadbackScratch};
use crate::session::{V2Checkpoint, V2Session};
use crate::source::{DeclEntry, List, OwnedFullCheckpoint};
use crate::types::{
    ConstructorInfo, Decl, DeclId, ExprId, FVarId, InductiveInfo, KernelError, KernelOutcome,
    NameId, RecursorInfo,
};
use crate::{Check, CheckPolicy, Env, Heap, SmallArgs, TransparencyMode, V2Error, Val, R, V};

/// Single local declaration (`FVarId` hypothesis or `let`-binding) inside a `LocalCtx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalDecl {
    pub fvar_id: FVarId,
    pub user_name: NameId,
    pub ty: ExprId,
    pub let_val: Option<ExprId>,
}

/// Checkpoint token for O(delta) rollback of a `LocalCtx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalCtxCheckpoint {
    len: usize,
}

/// Ordered local context mapping free variables (`FVarId`) to their declared types
/// and optional `let`-values for elaborator / LSP queries on `V2Transaction`.
#[derive(Clone, Debug, Default)]
pub struct LocalCtx {
    decls: Vec<LocalDecl>,
    by_id: Map<FVarId, usize>,
}

impl LocalCtx {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.decls.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.decls.is_empty()
    }

    #[inline]
    pub fn decls(&self) -> &[LocalDecl] {
        &self.decls
    }

    #[inline]
    pub fn get(&self, id: FVarId) -> Option<&LocalDecl> {
        self.by_id.get(&id).map(|&idx| &self.decls[idx])
    }

    /// Push a local hypothesis `(fvar_id : ty)`. Rejects duplicate `FVarId`s.
    pub fn push_local(
        &mut self,
        fvar_id: FVarId,
        user_name: NameId,
        ty: ExprId,
    ) -> Result<(), KernelError> {
        if self.by_id.contains_key(&fvar_id) {
            return Err(KernelError::new(
                "DUPLICATE_FVAR",
                format!("duplicate local FVarId {}", fvar_id.0),
            ));
        }
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            fvar_id,
            user_name,
            ty,
            let_val: None,
        });
        self.by_id.insert(fvar_id, idx);
        Ok(())
    }

    /// Push a local `let`-binding `(fvar_id : ty := val)`. Rejects duplicate `FVarId`s.
    pub fn push_let(
        &mut self,
        fvar_id: FVarId,
        user_name: NameId,
        ty: ExprId,
        val: ExprId,
    ) -> Result<(), KernelError> {
        if self.by_id.contains_key(&fvar_id) {
            return Err(KernelError::new(
                "DUPLICATE_FVAR",
                format!("duplicate local FVarId {}", fvar_id.0),
            ));
        }
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            fvar_id,
            user_name,
            ty,
            let_val: Some(val),
        });
        self.by_id.insert(fvar_id, idx);
        Ok(())
    }

    /// Pop the most recently pushed local declaration.
    pub fn pop(&mut self) -> Option<LocalDecl> {
        let decl = self.decls.pop()?;
        self.by_id.remove(&decl.fvar_id);
        Some(decl)
    }

    #[inline]
    pub fn checkpoint(&self) -> LocalCtxCheckpoint {
        LocalCtxCheckpoint {
            len: self.decls.len(),
        }
    }

    /// Roll back all locals pushed after `ckpt`.
    pub fn rollback(&mut self, ckpt: LocalCtxCheckpoint) {
        while self.decls.len() > ckpt.len {
            if let Some(d) = self.decls.pop() {
                self.by_id.remove(&d.fvar_id);
            }
        }
    }
}

pub(crate) fn validate_tx_expr(arena: &GlobalArena, expr: ExprId) -> R<()> {
    if (expr.0 as usize) >= arena.exprs.nodes.len() {
        return Err(V2Error::invalid(
            "INVALID_EXPR",
            format!("expression id {} out of bounds", expr.0),
        ));
    }
    let loose = arena.loose_bvar_range(expr);
    if loose > 0 && (loose != u16::MAX || expr_has_loose_bvar_exact(arena, expr)) {
        return Err(V2Error::invalid(
            "LOOSE_BVAR",
            format!("expression {} contains loose bound variables", expr.0),
        ));
    }
    Ok(())
}

pub(crate) struct CachedLocalCtx {
    pub(crate) decls: Vec<LocalDecl>,
    pub(crate) level_params: Vec<NameId>,
    pub(crate) params_list: List,
    pub(crate) root_env: Env,
    pub(crate) fvar_vals: Map<u32, V>,
    pub(crate) local_to_fvar: Map<u32, FVarId>,
}

#[derive(Default)]
pub(crate) struct TxQueryCache {
    pub(crate) heap: Option<Heap>,
    pub(crate) compute: Option<ComputeScratch>,
    pub(crate) readback: ReadbackScratch,
    pub(crate) prim: Option<(usize, u64, Primitives)>,
    pub(crate) local_ctx: Option<CachedLocalCtx>,
    pub(crate) transparency: TransparencyMode,
}

impl TxQueryCache {
    pub(crate) fn invalidate(&mut self) {
        if let Some(h) = self.heap.as_mut() {
            h.clear_for_new_program();
        }
        self.compute = None;
        self.readback.prepare();
        self.prim = None;
        self.local_ctx = None;
    }

    pub(crate) fn invalidate_heap_and_ctx(&mut self) {
        if let Some(h) = self.heap.as_mut() {
            h.clear_for_new_program();
        }
        self.compute = None;
        self.local_ctx = None;
    }
}

impl Check<'_> {
    fn bind_query_level_params(&mut self, params: List) -> Env {
        if params == 0 {
            return 0;
        }
        let n = self.p.decl_lists.get(params).len();
        let mut xs = SmallArgs::new();
        for i in 1..=n {
            xs.push(self.h.levels.param(i as u32));
        }
        let args = self.h.levels.intern_list(&xs);
        self.root(params, args)
    }

    /// Incrementally synchronize `cached` with `(ctx, level_params)`, reusing the longest common
    /// prefix of already typechecked locals in O(1) for unchanged contexts and O(delta) on pushes.
    fn sync_local_ctx(
        &mut self,
        ctx: &LocalCtx,
        level_params: &[NameId],
        params_list: List,
        cached_slot: &mut Option<CachedLocalCtx>,
    ) -> R<Env> {
        let needs_reset = match cached_slot.as_ref() {
            Some(c) => c.level_params.as_slice() != level_params,
            None => true,
        };
        if needs_reset {
            self.h.clear();
            let root_env = self.bind_query_level_params(params_list);
            *cached_slot = Some(CachedLocalCtx {
                decls: Vec::with_capacity(ctx.len()),
                level_params: level_params.to_vec(),
                params_list,
                root_env,
                fvar_vals: Map::default(),
                local_to_fvar: Map::default(),
            });
        }

        let Some(cached) = cached_slot.as_mut() else {
            return Err(V2Error::declined(
                "internal error: cached local context not initialized",
            ));
        };
        let lcp = cached
            .decls
            .iter()
            .zip(ctx.decls().iter())
            .take_while(|(a, b)| a == b)
            .count();

        if lcp < cached.decls.len() {
            for removed in cached.decls.drain(lcp..) {
                if let Some(old_v) = cached.fvar_vals.remove(&removed.fvar_id.0) {
                    if removed.let_val.is_none() {
                        if let Val::Local(raw_id, _) = self.node(old_v) {
                            cached.local_to_fvar.remove(&raw_id);
                        }
                    }
                }
            }
            // Clear `ExprId -> Val` cache so removed or replaced FVars cannot hit stale entries.
            self.h.eval.clear();
            self.h.accel_l1.clear_evp();
            self.h.copies.clear();
        }

        let root_env = cached.root_env;
        let tail = &ctx.decls()[lcp..];
        let mut fvar_vals = std::mem::take(&mut cached.fvar_vals);

        if tail.is_empty() {
            self.fvar_vals = Some(fvar_vals);
            return Ok(root_env);
        }

        self.fvar_vals = Some(fvar_vals);
        let mut pushed_decls: Vec<LocalDecl> = Vec::with_capacity(tail.len());
        let mut pushed_locals: Vec<u32> = Vec::new();

        let Some(arena) = self.p.arena_ref() else {
            return Err(V2Error::declined(
                "V2Transaction requires GlobalArena-backed ProgramView",
            ));
        };
        let res: R<()> = (|| {
            for &decl in tail {
                validate_tx_expr(arena, decl.ty)?;
                let ty_e = arena.expr_wide.resolve_mdata(decl.ty.0);
                let ty_v = self.eval(ty_e, root_env)?;
                let _ = self.sort(ty_v)?;
                if let Some(val_e) = decl.let_val {
                    validate_tx_expr(arena, val_e)?;
                    let val_resolved = arena.expr_wide.resolve_mdata(val_e.0);
                    let val_v = self.eval(val_resolved, root_env)?;
                    self.check(val_v, ty_v)?;
                    let Some(fv) = self.fvar_vals.as_mut() else {
                        return Err(V2Error::declined(
                            "internal error: fvar_vals not initialized",
                        ));
                    };
                    fv.insert(decl.fvar_id.0, val_v);
                } else {
                    let lv = self.try_local(ty_v)?;
                    let Val::Local(raw_id, _) = self.node(lv) else {
                        return Err(V2Error::declined(
                            "internal error: try_local did not return Val::Local",
                        ));
                    };
                    cached.local_to_fvar.insert(raw_id, decl.fvar_id);
                    pushed_locals.push(raw_id);
                    let Some(fv) = self.fvar_vals.as_mut() else {
                        return Err(V2Error::declined(
                            "internal error: fvar_vals not initialized",
                        ));
                    };
                    fv.insert(decl.fvar_id.0, lv);
                }
                pushed_decls.push(decl);
            }
            Ok(())
        })();

        if let Err(err) = res {
            fvar_vals = self.fvar_vals.take().unwrap_or_default();
            for d in &pushed_decls {
                fvar_vals.remove(&d.fvar_id.0);
            }
            for raw_id in pushed_locals {
                cached.local_to_fvar.remove(&raw_id);
            }
            self.h.eval.clear();
            self.h.accel_l1.clear_evp();
            self.h.copies.clear();
            cached.fvar_vals = fvar_vals;
            return Err(err);
        }

        cached.decls.extend(pushed_decls);
        Ok(root_env)
    }
}

/// RAII transactional guard over `(V2Session, GlobalArena)`.
/// Automatically rolls back both `V2Session` and `GlobalArena` on `Drop` unless `commit()` is called.
pub struct V2Transaction<'a> {
    pub(crate) session: &'a mut V2Session,
    pub(crate) arena: &'a mut GlobalArena,
    pub(crate) initial_arena_id: u64,
    pub(crate) expected_arena_epoch: u64,
    pub(crate) arena_ckpt: ArenaCheckpoint,
    pub(crate) v2_ckpt: V2Checkpoint,
    pub(crate) by_name_undo: Vec<(u32, u32)>,
    pub(crate) decl_upgrade_undo: Vec<(usize, DeclEntry, u16, u8)>,
    pub(crate) preexisting_failed: bool,
    pub(crate) preexisting_pending_delta: bool,
    pub(crate) tx_delta_verified: bool,
    pub(crate) tx_delta_failed: bool,
    pub(crate) committed: bool,
    pub(crate) transparency: TransparencyMode,
    pub(crate) step_budget: u64,
    pub(crate) query_cache: TxQueryCache,
}

impl<'a> V2Transaction<'a> {
    #[inline]
    pub fn arena(&self) -> &GlobalArena {
        self.arena
    }

    /// Borrow the underlying `GlobalArena` mutably to intern query/declaration terms or stage
    /// new declarations prior to [`Self::verify_delta_with_policy`].
    ///
    /// # Append-Only Trust Boundary
    /// Callers must treat the arena as strictly append-only above the transaction checkpoint and
    /// must not mutate, reorder, replace, or truncate entries in `0..verified_decl_len`, leave
    /// unverified `extra_theorems` or `inductive_blocks` appended at commit time, swap the arena,
    /// or call [`GlobalArena::rollback`] directly (let [`V2Transaction`] manage rollback on drop).
    /// O(1) identity, `mutation_epoch`, and watermark checks reject direct `rollback`, arena
    /// replacement, and truncation below the checkpoint or verified/synced prefix without an O(N)
    /// scan over large bases; because `GlobalArena`'s `Vec` fields are `pub`, in-place overwrites
    /// inside `0..verified_decl_len` are outside this O(1) guard (matching the trust boundary of
    /// `V2Session`, whose caller owns the arena between calls).
    #[inline]
    pub fn arena_mut(&mut self) -> &mut GlobalArena {
        self.arena
    }

    /// Return the current delta-unfolding transparency mode for local queries.
    #[inline]
    pub fn transparency(&self) -> TransparencyMode {
        self.transparency
    }

    /// Set the delta-unfolding transparency mode for `infer_expr` / `check_expr` / `is_def_eq` / `whnf`.
    /// Invalidates cached query reduction memos when the mode changes.
    #[inline]
    pub fn set_transparency(&mut self, mode: TransparencyMode) {
        if self.transparency != mode {
            self.transparency = mode;
            self.query_cache.invalidate_heap_and_ctx();
        }
    }

    /// Return the configured step budget per local query (`u64::MAX` = unlimited).
    #[inline]
    pub fn step_budget(&self) -> u64 {
        self.step_budget
    }

    /// Set a per-query step budget for `infer_expr` / `check_expr` / `is_def_eq` / `whnf`.
    /// Queries exceeding this budget cleanly return `Err(KernelError { code: "BUDGET", .. })`
    /// without poisoning the transaction.
    #[inline]
    pub fn set_step_budget(&mut self, budget: u64) {
        self.step_budget = budget.max(1);
    }

    #[inline]
    fn invalidate_query_cache(&mut self) {
        self.query_cache.invalidate();
    }

    fn run_tx_query<T>(
        &mut self,
        ctx: &LocalCtx,
        level_params: &[NameId],
        f: impl FnOnce(&mut Check<'_>, Env, &Map<u32, FVarId>, &mut ReadbackScratch) -> R<T>,
    ) -> Result<T, KernelError> {
        self.ensure_tx_ready()?;
        let expr_ckpt = self.session.owned.checkpoint();
        if let Err(err) = self.session.owned.sync_exprs(self.arena) {
            self.session.owned.rollback_ephemeral(expr_ckpt);
            self.query_cache.invalidate();
            return Err(err.into_kernel_error());
        }
        // Keep `OwnedProgram`'s cached `WellKnownNames` / type annotations synchronized
        // before constructing `ProgramView`, preventing ~24 hash rescans per query when
        // new names were interned into `arena`.
        self.session.owned.refresh_well_known(self.arena);

        let decl_len = self.session.owned.decls.len();
        let arena_epoch = self.arena.mutation_epoch();
        let prim_valid = matches!(
            self.query_cache.prim.as_ref(),
            Some((cached_len, cached_epoch, _))
                if *cached_len == decl_len && *cached_epoch == arena_epoch
        );
        if !prim_valid {
            self.query_cache.invalidate_heap_and_ctx();
            self.query_cache.prim = None;
        }

        let params_list = match self.query_cache.local_ctx.as_ref() {
            Some(c) if c.level_params.as_slice() == level_params => c.params_list,
            _ => self.intern_query_level_params(level_params)?,
        };

        let program = self.session.owned.view(self.arena);
        let verify_rate = self.session.config.verify_cache_rate;
        let prim = match self.query_cache.prim.take() {
            Some((_, _, p)) => p,
            None => {
                if arena_epoch == self.expected_arena_epoch {
                    if let Some((s_len, ref s_prim)) = self.session.cached_prim {
                        if s_len == decl_len {
                            s_prim.clone()
                        } else {
                            Primitives::new_with_verify_rate(&program, verify_rate)
                        }
                    } else {
                        Primitives::new_with_verify_rate(&program, verify_rate)
                    }
                } else {
                    Primitives::new_with_verify_rate(&program, verify_rate)
                }
            }
        };

        let mut heap = self.query_cache.heap.take().unwrap_or_default();
        if heap.slots.len() > 262_144 || heap.env.len() > 262_144 || heap.big_bytes > (16 << 20) {
            heap.clear();
            self.query_cache.local_ctx = None;
        }
        let compute = self.query_cache.compute.take();
        let mut checker = Check::with_heap(&program, prim, &self.session.naturals, heap, compute);
        checker.limit = decl_len as u32;
        checker.allow_partials = false;
        checker.transparency = self.transparency;
        checker.steps = 0;
        checker.depth = 0;
        checker.budget = self.step_budget;
        checker.in_speculate = false;

        let mut cached_ctx = self.query_cache.local_ctx.take();
        let readback_scratch = &mut self.query_cache.readback;
        let res = match checker.sync_local_ctx(ctx, level_params, params_list, &mut cached_ctx) {
            Ok(root_env) => {
                let clears_after_sync = checker.h.clear_count;
                let out = if let Some(cached_ref) = cached_ctx.as_ref() {
                    f(
                        &mut checker,
                        root_env,
                        &cached_ref.local_to_fvar,
                        readback_scratch,
                    )
                } else {
                    Err(V2Error::declined(
                        "internal error: cached local context missing after sync",
                    ))
                };
                if checker.h.clear_count != clears_after_sync {
                    cached_ctx = None;
                } else if let Some(c) = cached_ctx.as_mut() {
                    c.fvar_vals = checker.fvar_vals.take().unwrap_or_default();
                }
                out
            }
            Err(e) => Err(e),
        };

        let reset_heap = match &res {
            Err(V2Error::BudgetExhausted) => true,
            Err(err) => err.is_declined(),
            Ok(_) => false,
        };
        self.query_cache.prim = Some((decl_len, arena_epoch, checker.prim));
        self.query_cache.transparency = self.transparency;
        if reset_heap {
            checker.h.clear();
            self.query_cache.heap = Some(checker.h);
            self.query_cache.compute = None;
            self.query_cache.local_ctx = None;
        } else {
            self.query_cache.heap = Some(checker.h);
            self.query_cache.compute = checker.compute;
            self.query_cache.local_ctx = cached_ctx;
        }

        res.map_err(V2Error::into_kernel_error)
    }

    #[inline]
    fn arena_prefix_lengths_intact(&self) -> bool {
        let c = self.arena_ckpt;
        let a = &*self.arena;
        c.names_len >= 1
            && a.names.len() >= c.names_len
            && a.names.bytes_len() >= c.names_bytes_len
            && c.levels_len >= 1
            && a.levels.len() >= c.levels_len
            && a.level_has_param.len() >= c.levels_len
            && a.exprs.nodes.len() >= c.exprs.nodes_len
            && a.exprs.lets.len() >= c.exprs.lets_len
            && a.exprs.projs.len() >= c.exprs.projs_len
            && a.exprs.nat64s.len() >= c.exprs.nat64s_len
            && a.exprs.lists.items.len() >= c.exprs.lists.items_len
            && a.exprs.lists.spans.len() >= c.exprs.lists.spans_len
            && a.expr_wide.binder_entries.len() >= c.wide.binder_entries_len
            && a.expr_wide.fvar_exprs.len() >= c.wide.fvar_exprs_len
            && a.expr_wide.overflow_loose.len() >= c.wide.overflow_loose_len
            && a.cold_binders.len() >= c.cold_binders_len
            && a.cold_bignats.len() >= c.cold_bignats_len
            && a.cold_strings.len() >= c.cold_strings_len
            && a.cold_bytes.len() >= c.cold_bytes_len
            && a.decls.len() >= c.decls_len
            && a.inductive_blocks.len() >= c.inductive_blocks_len
            && a.extra_theorems.len() >= c.extra_theorems_len
    }

    fn check_session_arena_identity(&mut self) -> Result<(), KernelError> {
        let was_failed = self.session.failed;
        match self.session.check_arena_identity(self.arena) {
            Ok(()) => Ok(()),
            Err(outcome) => {
                self.session.failed = was_failed;
                Err(match outcome {
                    KernelOutcome::Rejected(err) => err,
                    KernelOutcome::Declined(msg) => KernelError::new("DECLINED", msg),
                    KernelOutcome::Accepted => unreachable!(),
                })
            }
        }
    }

    fn check_arena_intact(&mut self) -> Result<(), KernelError> {
        if self.arena.mutation_epoch() != self.expected_arena_epoch
            || !self.arena_prefix_lengths_intact()
        {
            self.query_cache.invalidate();
            self.session.failed = true;
            return Err(KernelError::new(
                "ARENA_MUTATED",
                "GlobalArena was rolled back or truncated below its transaction checkpoint via arena_mut()",
            ));
        }
        if self.arena.decls.len() < self.session.verified_decl_len
            || self.arena.exprs.nodes.len() < self.session.owned.synced_exprs
        {
            self.query_cache.invalidate();
            self.session.failed = true;
            return Err(KernelError::new(
                "ARENA_MUTATED",
                "GlobalArena shrunk below the verified/synced prefix during V2Transaction",
            ));
        }
        Ok(())
    }

    fn ensure_tx_ready(&mut self) -> Result<(), KernelError> {
        self.session.ensure_verify_caches_available_err()?;
        if self.preexisting_failed || self.session.failed {
            return Err(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.preexisting_pending_delta {
            return Err(KernelError::new(
                "PENDING_DELTA",
                "cannot use V2Transaction while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        if self.tx_delta_failed {
            return Err(KernelError::new(
                "TX_DELTA_FAILED",
                "transaction delta verification failed; roll back this transaction before retrying",
            ));
        }
        if self.arena.arena_id() != self.initial_arena_id {
            self.query_cache.invalidate();
            self.session.failed = true;
            return Err(KernelError::new(
                "ARENA_MISMATCH",
                format!(
                    "arena identity {} changed during V2Transaction (expected {})",
                    self.arena.arena_id(),
                    self.initial_arena_id
                ),
            ));
        }
        self.check_session_arena_identity()?;
        self.check_arena_intact()
    }

    fn intern_query_level_params(&mut self, level_params: &[NameId]) -> Result<List, KernelError> {
        if level_params.is_empty() {
            return Ok(0);
        }
        let mut raw = SmallArgs::new();
        if level_params.len() <= 16 {
            for (i, &n) in level_params.iter().enumerate() {
                if (n.0 as usize) >= self.arena.names.len() {
                    return Err(KernelError::new(
                        "INVALID_LEVEL_PARAM",
                        format!("level parameter name {} out of bounds", n.0),
                    ));
                }
                if level_params[..i].contains(&n) {
                    return Err(KernelError::new(
                        "DUPLICATE_LEVEL_PARAM",
                        format!("duplicate level parameter {}", format_name(self.arena, n)),
                    ));
                }
                raw.push(n.0);
            }
        } else {
            let mut seen: Set<NameId> = Set::default();
            for &n in level_params {
                if (n.0 as usize) >= self.arena.names.len() {
                    return Err(KernelError::new(
                        "INVALID_LEVEL_PARAM",
                        format!("level parameter name {} out of bounds", n.0),
                    ));
                }
                if !seen.insert(n) {
                    return Err(KernelError::new(
                        "DUPLICATE_LEVEL_PARAM",
                        format!("duplicate level parameter {}", format_name(self.arena, n)),
                    ));
                }
                raw.push(n.0);
            }
        }
        Ok(self.session.owned.decl_lists_mut().intern(&raw))
    }

    /// Infer the type of `expr` under local context `ctx` and universe parameters `level_params`,
    /// reading the resulting `Val` back into `GlobalArena`.
    pub fn infer_expr(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        level_params: &[NameId],
    ) -> Result<ExprId, KernelError> {
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        let expr_resolved = self.arena.expr_wide.resolve_mdata(expr.0);
        let readback = self.run_tx_query(
            ctx,
            level_params,
            |checker, root_env, local_to_fvar, rb_scratch| {
                let v = checker.eval(expr_resolved, root_env)?;
                if checker.verify_active() {
                    checker.verify_infer_cache_if_hit(v)?;
                }
                let ty = checker.infer(v)?;
                checker.readback_val_with_scratch(ty, level_params, local_to_fvar, rb_scratch)
            },
        )?;
        Ok(readback.intern_into(self.arena))
    }

    /// Verify that `expected_ty` is a valid type (`Sort _`) and `expr : expected_ty`
    /// under `ctx` and `level_params`.
    pub fn check_expr(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        expected_ty: ExprId,
        level_params: &[NameId],
    ) -> Result<(), KernelError> {
        validate_tx_expr(self.arena, expected_ty).map_err(V2Error::into_kernel_error)?;
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        let exp_resolved = self.arena.expr_wide.resolve_mdata(expected_ty.0);
        let expr_resolved = self.arena.expr_wide.resolve_mdata(expr.0);
        self.run_tx_query(ctx, level_params, |checker, root_env, _, _| {
            let exp_v = checker.eval(exp_resolved, root_env)?;
            let _ = checker.sort(exp_v)?;
            let v = checker.eval(expr_resolved, root_env)?;
            checker.check(v, exp_v)
        })
    }

    /// Decide definitional equality `lhs ≡ rhs` under `ctx` and `level_params`.
    pub fn is_def_eq(
        &mut self,
        ctx: &LocalCtx,
        lhs: ExprId,
        rhs: ExprId,
        level_params: &[NameId],
    ) -> Result<bool, KernelError> {
        validate_tx_expr(self.arena, lhs).map_err(V2Error::into_kernel_error)?;
        validate_tx_expr(self.arena, rhs).map_err(V2Error::into_kernel_error)?;
        let lhs_resolved = self.arena.expr_wide.resolve_mdata(lhs.0);
        let rhs_resolved = self.arena.expr_wide.resolve_mdata(rhs.0);
        self.run_tx_query(ctx, level_params, |checker, root_env, _, _| {
            let lv = checker.eval(lhs_resolved, root_env)?;
            let rv = checker.eval(rhs_resolved, root_env)?;
            checker.eq(lv, rv)
        })
    }

    /// Reduce `expr` to weak-head normal form under `ctx` and `level_params`,
    /// reading the reduced value back into `GlobalArena`.
    pub fn whnf(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        level_params: &[NameId],
    ) -> Result<ExprId, KernelError> {
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        let expr_resolved = self.arena.expr_wide.resolve_mdata(expr.0);
        let readback = self.run_tx_query(
            ctx,
            level_params,
            |checker, root_env, local_to_fvar, rb_scratch| {
                let v = checker.eval(expr_resolved, root_env)?;
                let w = checker.whnf(v)?;
                checker.readback_val_with_scratch(w, level_params, local_to_fvar, rb_scratch)
            },
        )?;
        Ok(readback.intern_into(self.arena))
    }

    fn verify_appended_tx_slice(
        &mut self,
        decl_start: usize,
        sub_names_cutoff: u32,
        sub_arena_ckpt: ArenaCheckpoint,
        sub_owned_ckpt: OwnedFullCheckpoint,
        sub_by_name_len: usize,
        sub_stats: CheckStats,
    ) -> Result<(), KernelError> {
        let policy = self.session.config.policy;
        let tx_transparency = self.transparency;
        let res: Result<(), KernelError> = (|| {
            self.session
                .owned
                .sync_exprs(self.arena)
                .map_err(V2Error::into_kernel_error)?;
            let owned_decls_before = self.session.owned.decls.len();
            let delta = self
                .session
                .owned
                .sync_decls_tracked(
                    self.arena,
                    decl_start,
                    policy,
                    Some(&mut self.by_name_undo),
                    None,
                )
                .map_err(V2Error::into_kernel_error)?;

            let arena_epoch = self.arena.mutation_epoch();
            let (checked, new_prim, out_heap, out_compute, cleared_after) = {
                let program = self.session.owned.view(self.arena);
                let verify_rate = self.session.config.verify_cache_rate;
                let (new_prim, prim_or_epoch_changed, delta_touches_prim) =
                    match self.query_cache.prim.as_ref() {
                        Some((cached_len, cached_epoch, old))
                            if *cached_len == owned_decls_before
                                && *cached_epoch == arena_epoch =>
                        {
                            let unc = Primitives::new_uncertified(&program);
                            let touches = self.arena.decls[decl_start..]
                                .iter()
                                .any(|d| unc.tracks_name(d.name().0));
                            if !touches {
                                (old.clone(), false, false)
                            } else {
                                let fresh = Primitives::new_with_verify_rate(&program, verify_rate);
                                let changed = *old != fresh;
                                (fresh, changed, true)
                            }
                        }
                        _ => {
                            let unc = Primitives::new_uncertified(&program);
                            let touches = self.arena.decls[decl_start..]
                                .iter()
                                .any(|d| unc.tracks_name(d.name().0));
                            let fresh = if !touches && arena_epoch == self.expected_arena_epoch {
                                match self.session.cached_prim.as_ref() {
                                    Some((s_len, cached)) if *s_len == owned_decls_before => {
                                        cached.clone()
                                    }
                                    _ => Primitives::new_with_verify_rate(&program, verify_rate),
                                }
                            } else {
                                Primitives::new_with_verify_rate(&program, verify_rate)
                            };
                            let changed = match self.query_cache.prim.as_ref() {
                                Some((_, cached_epoch, old)) => {
                                    *old != fresh || *cached_epoch != arena_epoch
                                }
                                None => true,
                            };
                            (fresh, changed, touches)
                        }
                    };

                let mut heap = self.query_cache.heap.take().unwrap_or_default();
                let mut compute = self.query_cache.compute.take();
                // Kernel declaration checking ALWAYS runs in `TransparencyMode::All`.
                // - Clear `heap`, `compute`, and `local_ctx` whenever transparency differs, the
                //   cached `Primitives` / arena epoch changed, any newly appended declaration
                //   touches a built-in/literal companion (preventing stale `memo[v_str].ty` from
                //   bypassing `validate_string()` after e.g. a later `Char.ofNat`), or heap size
                //   exceeds the warm threshold.
                // - Otherwise retain warm base evaluations while clearing `heap.eval` and
                //   `heap.equal` in O(1) so `Env = 0` query `FVar` evaluations and pre-definition
                //   negative `EqCache` entries cannot leak across `add_decl`.
                if tx_transparency != TransparencyMode::All
                    || prim_or_epoch_changed
                    || delta_touches_prim
                    || heap.slots.len() > 262_144
                    || heap.env.len() > 262_144
                    || heap.big_bytes > (16 << 20)
                {
                    heap.clear();
                    compute = None;
                    self.query_cache.local_ctx = None;
                } else {
                    heap.eval.clear();
                    heap.equal.clear();
                    heap.unit_like.clear();
                    heap.invalidate_prefix_caches();
                }
                heap.accel_l1.clear_evp();
                heap.clear_const_eval_cache();
                heap.copies.clear();
                let mut checker = Check::with_heap(
                    &program,
                    new_prim.clone(),
                    &self.session.naturals,
                    heap,
                    compute,
                );
                let clears_before = checker.h.clear_count;
                let mut n = 0usize;
                let check_res: Result<(), KernelError> = (|| {
                    for &g in &program.groups[delta.groups_start..] {
                        n += checker.check_group(g).map_err(V2Error::into_kernel_error)?;
                    }
                    if program.first_decline.is_none() {
                        let partials = &program.compiler_partials[delta.partials_start..];
                        for &d in partials {
                            checker
                                .check_partial_type(d)
                                .map_err(V2Error::into_kernel_error)?;
                        }
                        for &d in partials {
                            checker
                                .check_partial_body(d)
                                .map_err(V2Error::into_kernel_error)?;
                        }
                        n += partials.len();
                    }
                    Ok(())
                })();
                let has_partials = program.first_decline.is_none()
                    && delta.partials_start < program.compiler_partials.len();
                if let Err(err) = check_res {
                    checker.h.clear_for_new_program();
                    self.query_cache.heap = Some(checker.h);
                    return Err(err);
                }
                // Clear cached evaluations after `allow_partials = true` OR if the transaction's
                // active transparency mode is stricter than `TransparencyMode::All`.
                // Also detect any `Heap::maybe_clear()` inside `check_group` so `CachedLocalCtx`
                // never retains dangling `Env` / `V` handles pointing into a cleared heap!
                let need_clear_after = has_partials || tx_transparency != TransparencyMode::All;
                if need_clear_after {
                    checker.h.clear();
                    checker.compute = None;
                }
                let heap_was_cleared = need_clear_after || checker.h.clear_count != clears_before;
                (n, new_prim, checker.h, checker.compute, heap_was_cleared)
            };

            if let Some(decline_name) = self.session.owned.first_decline {
                let mut h = out_heap;
                h.clear_for_new_program();
                self.query_cache.heap = Some(h);
                return Err(KernelError::new(
                    "DECLINED",
                    format!(
                        "unsupported compiler axiom: {}",
                        format_name(self.arena, decline_name)
                    ),
                ));
            }
            self.session.stats.total_decls += self.arena.decls.len() - decl_start;
            self.session.stats.safe_checked += checked;
            self.session.stats.unsafe_skipped += delta.unsafe_skipped;
            self.session.stats.trust_axioms += delta.trust_axioms;
            self.session.stats.inductive_blocks += delta.inductive_blocks;
            self.session.verified_decl_len = self.arena.decls.len();

            self.query_cache.heap = Some(out_heap);
            self.query_cache.compute = out_compute;
            self.query_cache.prim = Some((
                self.session.owned.decls.len(),
                self.arena.mutation_epoch(),
                new_prim,
            ));
            if cleared_after {
                self.query_cache.local_ctx = None;
            }
            Ok(())
        })();

        if res.is_err() {
            for decl in &self.arena.decls[decl_start..] {
                self.session.naturals.remove_name(decl.name().0);
            }
            self.session.naturals.retain_names_below(sub_names_cutoff);
            let mut tail_by_name = self.by_name_undo.split_off(sub_by_name_len);
            let mut empty_upgrades = Vec::new();
            self.session.owned.rollback_full(
                sub_owned_ckpt,
                &mut tail_by_name,
                &mut empty_upgrades,
            );
            self.session.stats = sub_stats;
            self.session.verified_decl_len = decl_start;
            self.arena.rollback(sub_arena_ckpt);
            self.expected_arena_epoch = self.arena.mutation_epoch();
            self.query_cache.invalidate();
        }
        res
    }

    /// Incrementally add and type-check a single non-inductive declaration inside this transaction.
    /// On error, atomically rolls back just this declaration so the transaction remains clean.
    pub fn add_decl(&mut self, decl: Decl) -> Result<DeclId, KernelError> {
        self.ensure_tx_ready()?;
        if matches!(
            decl,
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "ORPHAN_IND_DECL",
                "use add_inductive_block for Inductive/Constructor/Recursor declarations",
            ));
        }
        if self.session.verified_decl_len != self.arena.decls.len() {
            return Err(KernelError::new(
                "INVALID_WAVE_RANGE",
                "arena contains unverified declarations before add_decl",
            ));
        }
        let decl_start = self.arena.decls.len();
        let sub_names_cutoff = self.arena.names.len() as u32;
        let sub_arena_ckpt = self.arena.checkpoint();
        let sub_owned_ckpt = self.session.owned.full_checkpoint();
        let sub_by_name_len = self.by_name_undo.len();
        let sub_stats = self.session.stats;

        let id = self.arena.push_decl(decl);
        self.verify_appended_tx_slice(
            decl_start,
            sub_names_cutoff,
            sub_arena_ckpt,
            sub_owned_ckpt,
            sub_by_name_len,
            sub_stats,
        )?;
        Ok(id)
    }

    /// Incrementally add and type-check a complete inductive family block (`types`, `ctors`, `recs`)
    /// inside this transaction. On error, atomically rolls back just this block.
    pub fn add_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) -> Result<InductiveBlockSpan, KernelError> {
        self.ensure_tx_ready()?;
        if types.is_empty() {
            return Err(KernelError::new(
                "INVALID_IND_BLOCK_SPAN",
                "inductive block must contain at least one inductive type",
            ));
        }
        if self.session.verified_decl_len != self.arena.decls.len() {
            return Err(KernelError::new(
                "INVALID_WAVE_RANGE",
                "arena contains unverified declarations before add_inductive_block",
            ));
        }
        let decl_start = self.arena.decls.len();
        let sub_names_cutoff = self.arena.names.len() as u32;
        let sub_arena_ckpt = self.arena.checkpoint();
        let sub_owned_ckpt = self.session.owned.full_checkpoint();
        let sub_by_name_len = self.by_name_undo.len();
        let sub_stats = self.session.stats;

        let types_start = self.arena.decls.len() as u32;
        for ind in types {
            self.arena.push_decl(Decl::Inductive(ind));
        }
        let types_end = self.arena.decls.len() as u32;
        let ctors_start = types_end;
        for ctor in ctors {
            self.arena.push_decl(Decl::Constructor(ctor));
        }
        let ctors_end = self.arena.decls.len() as u32;
        let recs_start = ctors_end;
        for rec in recs {
            self.arena.push_decl(Decl::Recursor(rec));
        }
        let recs_end = self.arena.decls.len() as u32;
        let span = InductiveBlockSpan {
            types_start,
            types_end,
            ctors_start,
            ctors_end,
            recs_start,
            recs_end,
        };
        self.arena.inductive_blocks.push(span);

        self.verify_appended_tx_slice(
            decl_start,
            sub_names_cutoff,
            sub_arena_ckpt,
            sub_owned_ckpt,
            sub_by_name_len,
            sub_stats,
        )?;
        Ok(span)
    }

    pub fn verify_delta_with_policy(
        &mut self,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        if let Err(outcome) = self.session.ensure_verify_caches_available() {
            return (outcome, CheckStats::default());
        }
        if let Err(err) = self.ensure_tx_ready() {
            return (KernelOutcome::Rejected(err), CheckStats::default());
        }
        if self.tx_delta_verified || self.session.pending_delta.is_some() {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "PENDING_DELTA",
                    "verify_delta_with_policy already called in this transaction; commit or roll back first",
                )),
                CheckStats::default(),
            );
        }
        self.invalidate_query_cache();
        let (outcome, stats) = self.session.check_delta_with_policy(
            self.arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
        );
        if matches!(outcome, KernelOutcome::Accepted) {
            self.tx_delta_verified = true;
        } else {
            // Immediately undo session mutations so rejected/declined declarations can never
            // linger in `session.owned` or be committed by a subsequent `commit()`.
            self.session.rollback_delta();
            self.tx_delta_failed = true;
        }
        (outcome, stats)
    }

    /// Commit verified transaction mutations, returning an error (and rolling back on `Drop`)
    /// if the session is failed, started with an uncommitted `pending_delta`, failed delta
    /// verification, had its arena mutated/rolled back/swapped via `arena_mut()`, or has
    /// unverified arena declarations, `extra_theorems`, or `inductive_blocks`.
    pub fn try_commit(mut self) -> Result<(), KernelError> {
        self.ensure_tx_ready()?;
        if self.arena.decls.len() != self.session.verified_decl_len {
            return Err(KernelError::new(
                "UNVERIFIED_TX_DECLS",
                format!(
                    "cannot commit V2Transaction with unverified arena declarations (arena={}, verified={})",
                    self.arena.decls.len(),
                    self.session.verified_decl_len
                ),
            ));
        }
        if self.arena.extra_theorems.len() != self.arena_ckpt.extra_theorems_len {
            return Err(KernelError::new(
                "UNVERIFIED_TX_DECLS",
                format!(
                    "cannot commit V2Transaction with unverified arena extra_theorems (arena={}, baseline={})",
                    self.arena.extra_theorems.len(),
                    self.arena_ckpt.extra_theorems_len
                ),
            ));
        }
        if self.arena.inductive_blocks.len() != self.session.owned.synced_blocks {
            return Err(KernelError::new(
                "UNVERIFIED_TX_DECLS",
                format!(
                    "cannot commit V2Transaction with unverified arena inductive_blocks (arena={}, synced={})",
                    self.arena.inductive_blocks.len(),
                    self.session.owned.synced_blocks
                ),
            ));
        }
        self.session.pending_delta = None;
        self.by_name_undo.clear();
        self.decl_upgrade_undo.clear();
        self.query_cache.transparency = self.transparency;
        if let Some((cached_len, cached_epoch, ref p)) = self.query_cache.prim {
            if cached_len == self.session.owned.decls.len()
                && cached_epoch == self.arena.mutation_epoch()
            {
                self.session.cached_prim = Some((cached_len, p.clone()));
            }
        }
        let cache = std::mem::take(&mut self.query_cache);
        self.session.tx_cache = Some(Box::new(cache));
        self.committed = true;
        Ok(())
    }

    /// Commit verified transaction mutations; safely rolls back on `Drop` if any delta failed
    /// or unverified declarations are present in the arena.
    pub fn commit(self) {
        let _ = self.try_commit();
    }

    pub fn rollback(self) {
        drop(self);
    }
}

impl Drop for V2Transaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let can_rollback_arena = self.arena.arena_id() == self.initial_arena_id
                && self.arena.mutation_epoch() == self.expected_arena_epoch
                && self.arena_prefix_lengths_intact();
            let same_session_arena = self.session.arena_id == Some(self.arena.arena_id());
            let prefix_shrunk = same_session_arena
                && (self.arena.decls.len() < self.session.verified_decl_len
                    || self.arena.exprs.nodes.len() < self.session.owned.synced_exprs);

            if self.preexisting_failed || self.preexisting_pending_delta {
                // Preserve pre-existing session state (including `failed` and any uncommitted
                // `pending_delta`) untouched; only restore arena mutations made inside this
                // unusable transaction handle.
                if can_rollback_arena {
                    self.arena.rollback(self.arena_ckpt);
                } else {
                    self.session.pending_delta = None;
                    self.session.failed = true;
                }
                return;
            }
            if self.session.pending_delta.is_some() {
                self.session.rollback_delta();
            }
            let base_decls = self.v2_ckpt.verified_decl_len.min(self.arena.decls.len());
            for decl in &self.arena.decls[base_decls..] {
                self.session.naturals.remove_name(decl.name().0);
            }
            self.session.restore_checkpoint(
                self.v2_ckpt,
                &mut self.by_name_undo,
                &mut self.decl_upgrade_undo,
            );
            if !can_rollback_arena || prefix_shrunk {
                self.session.failed = true;
                return;
            }
            self.arena.rollback(self.arena_ckpt);
            self.query_cache.invalidate();
            let cache = std::mem::take(&mut self.query_cache);
            self.session.tx_cache = Some(Box::new(cache));
        }
    }
}
