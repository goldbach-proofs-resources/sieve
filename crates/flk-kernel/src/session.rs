//! Incremental multi-wave `V2Session` (`--lazy-proofs`, `.olean + .kproof`, `--serve-kproof`).

#[cfg(feature = "native-io")]
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use crate::arena::intern::GlobalArena;
use crate::compute::SharedNaturals;
use crate::decl::{
    check_header_without_dup, check_reexport_and_upgrade_cycles, check_wave_theorem_cycles,
    check_wave_theorem_cycles_with_deps, collect_unit_direct_deps,
    collect_wave_theorem_deps_indexed, decl_unit_span, map_kernel_outcome, prefix_decl_name,
    validate_extra_theorems_against_arena, CacheStats, CheckConfig, CheckStats,
    ElidedDepsCheckpoint, ElidedProofDepGraph,
};
use crate::nat::Primitives;
use crate::readback::format_name;
use crate::scheduler::{
    resolve_threads, run_compiler_partials, run_durable_wave_with_slots, run_groups,
    run_program_phases, run_theorems, run_theorems_with_slots, Timer, WorkerSlot,
};
use crate::source::{self, DeclEntry, DeclKind, OwnedFullCheckpoint, OwnedProgram, PARTIAL_BIT};
use crate::tx::{TxQueryCache, V2Transaction};
use crate::types::{Decl, ExprId, ExprTag, KernelError, KernelOutcome, NameId};
use crate::{Check, CheckPolicy, Heap, TransparencyMode, V2Error, R};

pub(crate) fn collect_reachable_items_through_durable(
    arena: &GlobalArena,
    root_unit: usize,
    min_unit: usize,
    unit_to_item: &Map<usize, usize>,
    memo: &mut Map<usize, Vec<usize>>,
    visiting: &mut Set<usize>,
) -> Vec<usize> {
    if let Some(cached) = memo.get(&root_unit) {
        return cached.clone();
    }
    if root_unit < min_unit || !visiting.insert(root_unit) {
        return Vec::new();
    }
    struct Frame {
        unit: usize,
        deps: Vec<usize>,
        next_idx: usize,
        acc: Set<usize>,
    }
    let mut stack = vec![Frame {
        unit: root_unit,
        deps: collect_unit_direct_deps(arena, root_unit, min_unit),
        next_idx: 0,
        acc: Set::default(),
    }];
    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_u = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if let Some(&item_idx) = unit_to_item.get(&dep_u) {
                frame.acc.insert(item_idx);
            } else if dep_u >= min_unit {
                if let Some(cached) = memo.get(&dep_u) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_u) {
                    let child_deps = collect_unit_direct_deps(arena, dep_u, min_unit);
                    stack.push(Frame {
                        unit: dep_u,
                        deps: child_deps,
                        next_idx: 0,
                        acc: Set::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            memo.insert(finished.unit, out.clone());
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }
    Vec::new()
}

/// Partition distinct verification units (`item_units[i]` = arena `unit_start`) into
/// dependency-ordered topological levels so every unit runs strictly AFTER all units it
/// depends on (directly or transitively through intermediate durable declarations).
pub(crate) fn partition_work_levels(arena: &GlobalArena, item_units: &[usize]) -> Vec<Vec<usize>> {
    let n = item_units.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    let mut unit_to_item: Map<usize, usize> = Map::with_capacity_and_hasher(n, Default::default());
    let mut min_unit = usize::MAX;
    for (idx, &u) in item_units.iter().enumerate() {
        unit_to_item.insert(u, idx);
        min_unit = min_unit.min(u);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];
    let mut reach_memo: Map<usize, Vec<usize>> = Map::default();
    let mut visiting: Set<usize> = Set::default();
    let mut item_deps: Set<usize> = Set::default();

    for (item_i, &u0) in item_units.iter().enumerate() {
        item_deps.clear();
        for dep_u in collect_unit_direct_deps(arena, u0, min_unit) {
            if dep_u == u0 {
                continue;
            }
            if let Some(&dep_item) = unit_to_item.get(&dep_u) {
                if dep_item != item_i {
                    item_deps.insert(dep_item);
                }
            } else if dep_u >= min_unit {
                for dep_item in collect_reachable_items_through_durable(
                    arena,
                    dep_u,
                    min_unit,
                    &unit_to_item,
                    &mut reach_memo,
                    &mut visiting,
                ) {
                    if dep_item != item_i {
                        item_deps.insert(dep_item);
                    }
                }
            }
        }
        in_deg[item_i] = item_deps.len();
        for &dep_item in &item_deps {
            succs[dep_item].push(item_i);
        }
    }

    let mut current: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let mut emitted = vec![false; n];
    while !current.is_empty() {
        let mut next: Vec<usize> = Vec::new();
        for &u in &current {
            emitted[u] = true;
            for &v in &succs[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    next.push(v);
                }
            }
        }
        levels.push(current);
        current = next;
    }
    let leftover: Vec<usize> = (0..n).filter(|&i| !emitted[i]).collect();
    if !leftover.is_empty() {
        levels.push(leftover);
    }
    levels
}

/// Compute the durable expression high-water mark (`max reachable ExprId + 1`, floored at
/// `floor`) across all durable declarations in `wave_decl_start..arena.decls.len()`, excluding
/// ephemeral `val` bodies of `wave_materialized_set`.
pub(crate) fn compute_durable_expr_hi(
    arena: &GlobalArena,
    wave_decl_start: usize,
    wave_materialized_set: &Set<usize>,
    floor: usize,
) -> usize {
    let total = arena.exprs.nodes.len();
    let mut hi = floor.min(total);
    let mut stack: Vec<ExprId> = Vec::new();
    let mut seen: Set<ExprId> = Set::default();
    for (off, decl) in arena.decls[wave_decl_start..].iter().enumerate() {
        let decl_idx = wave_decl_start + off;
        let is_ephem = wave_materialized_set.contains(&decl_idx);
        match decl {
            Decl::Axiom { ty, .. } | Decl::Quot { ty, .. } => stack.push(*ty),
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                stack.push(*ty);
                stack.push(*val);
            }
            Decl::Theorem { ty, val, .. } => {
                stack.push(*ty);
                if !is_ephem {
                    stack.push(*val);
                }
            }
            Decl::Inductive(info) => stack.push(info.ty),
            Decl::Constructor(info) => stack.push(info.ty),
            Decl::Recursor(info) => {
                stack.push(info.ty);
                for r in info.rules.iter() {
                    stack.push(r.rhs);
                }
            }
        }
    }
    while let Some(eid) = stack.pop() {
        let idx = eid.0 as usize;
        if idx >= total || idx < floor || !seen.insert(eid) {
            continue;
        }
        hi = hi.max(idx + 1);
        let e = arena.get_expr(eid);
        match e.tag {
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
            }
            ExprTag::LetE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
                stack.push(ExprId(e.c));
            }
            ExprTag::Proj => stack.push(ExprId(e.c)),
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::BVar
            | ExprTag::Sort
            | ExprTag::Const
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::LitBytes
            | ExprTag::FVar => {}
        }
    }
    hi
}

#[derive(Clone, Copy, Debug)]
pub struct V2Checkpoint {
    pub(crate) owned: OwnedFullCheckpoint,
    pub(crate) elided_deps: ElidedDepsCheckpoint,
    pub(crate) names_cutoff: u32,
    pub(crate) verified_decl_len: usize,
    pub(crate) waves_verified: usize,
    pub(crate) stats: CheckStats,
    pub(crate) failed: bool,
}

pub(crate) struct PendingDeltaUndo {
    pub(crate) ckpt: V2Checkpoint,
    pub(crate) by_name_undo: Vec<(u32, u32)>,
    pub(crate) decl_upgrade_undo: Vec<(usize, DeclEntry, u16, u8)>,
}

/// Incremental, transactional multi-wave `kernel_v2` verification session backing:
/// - `--lazy-proofs` streaming wave verification with ephemeral proof reclamation,
/// - `.olean + .kproof` overlays with axiom-to-theorem upgrades,
/// - `--serve-kproof` persistent JSONL daemon with zero-leak per-request rollback.
pub struct V2Session {
    pub(crate) config: CheckConfig,
    pub(crate) owned: OwnedProgram,
    pub(crate) naturals: SharedNaturals,
    pub(crate) elided_proof_deps: ElidedProofDepGraph,
    pub(crate) worker_slots: Vec<WorkerSlot>,
    pub(crate) arena_decl_by_name: Vec<u32>,
    pub(crate) decl_unit_start: Vec<u32>,
    pub(crate) synced_decl_index_len: usize,
    pub(crate) synced_decl_blocks_len: usize,
    pub(crate) tx_cache: Option<Box<TxQueryCache>>,
    pub(crate) cached_prim: Option<(usize, Primitives)>,
    pub(crate) reusable_heaps: Vec<Option<Heap>>,
    pub(crate) arena_id: Option<u64>,
    pub(crate) verified_decl_len: usize,
    pub(crate) waves_verified: usize,
    pub(crate) stats: CheckStats,
    pub(crate) failed: bool,
    pub(crate) pending_delta: Option<Box<PendingDeltaUndo>>,
}

/// Backwards-compatible alias for `--lazy-proofs` callers and existing tests.
pub type StreamingV2Session = V2Session;

impl V2Session {
    pub fn new(config: CheckConfig) -> Self {
        Self {
            config,
            owned: OwnedProgram::new(),
            naturals: SharedNaturals::default(),
            elided_proof_deps: ElidedProofDepGraph::default(),
            worker_slots: Vec::new(),
            arena_decl_by_name: Vec::new(),
            decl_unit_start: Vec::new(),
            synced_decl_index_len: 0,
            synced_decl_blocks_len: 0,
            tx_cache: None,
            cached_prim: None,
            reusable_heaps: Vec::new(),
            arena_id: None,
            verified_decl_len: 0,
            waves_verified: 0,
            stats: CheckStats::default(),
            failed: false,
            pending_delta: None,
        }
    }

    #[inline]
    pub(crate) fn ensure_verify_caches_available(&self) -> Result<(), KernelOutcome> {
        if self.config.verify_cache_rate != 0 && !crate::VERIFY_CACHES_COMPILED {
            return Err(KernelOutcome::Declined(
                crate::verify_cache::VERIFY_CACHES_UNAVAILABLE_MSG.to_string(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn ensure_verify_caches_available_err(&self) -> Result<(), KernelError> {
        if self.config.verify_cache_rate != 0 && !crate::VERIFY_CACHES_COMPILED {
            return Err(KernelError::new(
                "VERIFY_CACHES_UNAVAILABLE",
                crate::verify_cache::VERIFY_CACHES_UNAVAILABLE_MSG,
            ));
        }
        Ok(())
    }

    /// Verify a base `GlobalArena` once and return a persistent `V2Session` ready for
    /// incremental `.kproof` deltas / `--serve-kproof` requests with O(delta) rollback.
    pub fn from_arena(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let workers = resolve_threads(config.num_threads);
        let owned = match OwnedProgram::from_arena_unfrozen(arena, config.policy, workers) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(err.into_outcome()), stats);
            }
        };
        if !arena.extra_theorems.is_empty() {
            if let Err(outcome) = validate_extra_theorems_against_arena(
                arena,
                &arena.extra_theorems,
                arena.decls.len(),
            ) {
                stats.dag_time = setup_start.elapsed();
                return (Err(outcome), stats);
            }
            if let Err(outcome) =
                check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
            {
                stats.dag_time = setup_start.elapsed();
                return (Err(outcome), stats);
            }
        }
        stats.dag_time = setup_start.elapsed();
        stats.unsafe_skipped = owned.unsafe_skipped;
        stats.trust_axioms = owned.trust_axioms;
        stats.inductive_blocks = owned.inductive_block_count;

        let check_start = Timer::now();
        if config.verify_cache_rate != 0 && !crate::VERIFY_CACHES_COMPILED {
            return (
                Err(KernelOutcome::Declined(
                    crate::verify_cache::VERIFY_CACHES_UNAVAILABLE_MSG.to_string(),
                )),
                stats,
            );
        }
        let naturals = SharedNaturals::default();
        let (checked_res, init_prim): (R<usize>, Primitives) = {
            let program = owned.view(arena);
            let prim = Primitives::new_with_verify_rate(&program, config.verify_cache_rate);
            let res = run_program_phases(
                &program,
                &prim,
                &naturals,
                workers,
                config.session_budget_mib,
            );
            (res, prim)
        };
        stats.check_time = check_start.elapsed();

        match checked_res {
            Ok(checked) => {
                stats.safe_checked = checked;
                if let Some(decline_name) = owned.first_decline {
                    return (
                        Err(KernelOutcome::Declined(format!(
                            "unsupported compiler axiom: {}",
                            format_name(arena, decline_name)
                        ))),
                        stats,
                    );
                }
                let cached_prim = Some((owned.decls.len(), init_prim));
                let session = Self {
                    config,
                    owned,
                    naturals,
                    elided_proof_deps: ElidedProofDepGraph::default(),
                    worker_slots: Vec::new(),
                    arena_decl_by_name: Vec::new(),
                    decl_unit_start: Vec::new(),
                    synced_decl_index_len: 0,
                    synced_decl_blocks_len: 0,
                    tx_cache: None,
                    cached_prim,
                    reusable_heaps: Vec::new(),
                    arena_id: Some(arena.arena_id()),
                    verified_decl_len: arena.decls.len(),
                    waves_verified: 0,
                    stats,
                    failed: false,
                    pending_delta: None,
                };
                (Ok(session), stats)
            }
            Err(e) => (Err(e.into_outcome()), stats),
        }
    }

    /// Restore a `V2Session` from a pre-verified `.flksnap` snapshot arena **without** re-running
    /// type checking over the base declarations in `arena`.
    ///
    /// # Trust Boundary
    /// Unlike [`Self::from_arena`], this constructor only rebuilds `OwnedProgram` indices and
    /// checks `config.policy` decline axioms; it **does not** type-check `arena` or verify
    /// snapshot authenticity/integrity. Callers must pass only an arena restored from a trusted,
    /// already-verified snapshot whose policy matches `config.policy`. Passing an untrusted or
    /// unverified arena bypasses kernel verification for all base declarations; only subsequent
    /// `.kproof` deltas, `--serve-kproof` requests, and `V2Transaction` additions/queries are
    /// freshly type-checked against this restored environment.
    pub fn from_verified_snapshot(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        Self::from_verified_snapshot_with_elided_deps(arena, config, &[])
    }

    /// Like [`Self::from_verified_snapshot`], additionally restoring `ElidedProofDepGraph` edges
    /// persisted in a `--lazy-proofs` `FLKSNAP\x02` snapshot so subsequent `.kproof` overlays
    /// and `--serve-kproof` requests retain full cross-wave cycle detection soundness.
    pub fn from_verified_snapshot_with_elided_deps(
        arena: &GlobalArena,
        config: CheckConfig,
        elided_proof_deps: &[(u32, Vec<u32>)],
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let elided_graph = match ElidedProofDepGraph::from_entries(arena, elided_proof_deps) {
            Ok(g) => g,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(KernelOutcome::Rejected(err)), stats);
            }
        };
        let workers = resolve_threads(config.num_threads);
        let owned = match OwnedProgram::from_arena_unfrozen(arena, config.policy, workers) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(err.into_outcome()), stats);
            }
        };
        stats.dag_time = setup_start.elapsed();
        stats.unsafe_skipped = owned.unsafe_skipped;
        stats.trust_axioms = owned.trust_axioms;
        stats.inductive_blocks = owned.inductive_block_count;
        if let Some(decline_name) = owned.first_decline {
            return (
                Err(KernelOutcome::Declined(format!(
                    "unsupported compiler axiom: {}",
                    format_name(arena, decline_name)
                ))),
                stats,
            );
        }
        if config.verify_cache_rate != 0 && !crate::VERIFY_CACHES_COMPILED {
            return (
                Err(KernelOutcome::Declined(
                    crate::verify_cache::VERIFY_CACHES_UNAVAILABLE_MSG.to_string(),
                )),
                stats,
            );
        }
        let cached_prim = {
            let program = owned.view(arena);
            Some((
                owned.decls.len(),
                Primitives::new_with_verify_rate(&program, config.verify_cache_rate),
            ))
        };
        let session = Self {
            config,
            owned,
            naturals: SharedNaturals::default(),
            elided_proof_deps: elided_graph,
            worker_slots: Vec::new(),
            arena_decl_by_name: Vec::new(),
            decl_unit_start: Vec::new(),
            synced_decl_index_len: 0,
            synced_decl_blocks_len: 0,
            tx_cache: None,
            cached_prim,
            reusable_heaps: Vec::new(),
            arena_id: Some(arena.arena_id()),
            verified_decl_len: arena.decls.len(),
            waves_verified: 0,
            stats,
            failed: false,
            pending_delta: None,
        };
        (Ok(session), stats)
    }

    /// Export sorted, deduplicated per-slot elided theorem proof unit dependencies recorded
    /// during `--lazy-proofs` streaming verification for `FLKSNAP\x02` persistence.
    pub fn export_elided_proof_deps(&self) -> Vec<(u32, Vec<u32>)> {
        self.elided_proof_deps.export_entries()
    }

    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        CacheStats::default()
    }

    pub fn checkpoint(&self, arena: &GlobalArena) -> V2Checkpoint {
        V2Checkpoint {
            owned: self.owned.full_checkpoint(),
            elided_deps: self.elided_proof_deps.checkpoint(),
            names_cutoff: arena.names.len() as u32,
            verified_decl_len: self.verified_decl_len,
            waves_verified: self.waves_verified,
            stats: self.stats,
            failed: self.failed,
        }
    }

    pub(crate) fn restore_checkpoint(
        &mut self,
        ckpt: V2Checkpoint,
        by_name_undo: &mut Vec<(u32, u32)>,
        decl_upgrade_undo: &mut Vec<(usize, DeclEntry, u16, u8)>,
    ) {
        for &(_, old_entry, _, _) in decl_upgrade_undo.iter() {
            self.naturals.remove_name(old_entry.name);
        }
        for &(name_idx, _) in by_name_undo.iter() {
            self.naturals.remove_name(name_idx);
        }
        self.naturals.retain_names_below(ckpt.names_cutoff);
        self.owned
            .rollback_full(ckpt.owned, by_name_undo, decl_upgrade_undo);
        self.elided_proof_deps.rollback(ckpt.elided_deps);
        self.mark_worker_slots_dirty();
        self.invalidate_decl_index();
        if !decl_upgrade_undo.is_empty()
            || self
                .cached_prim
                .as_ref()
                .is_some_and(|(len, _)| *len > self.owned.decls.len())
        {
            self.cached_prim = None;
        }
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        self.verified_decl_len = ckpt.verified_decl_len;
        self.waves_verified = ckpt.waves_verified;
        self.stats = ckpt.stats;
        self.failed |= ckpt.failed;
    }

    fn ensure_worker_slots(&mut self, count: usize) {
        if self.worker_slots.len() < count {
            self.worker_slots.resize_with(count, WorkerSlot::new);
        }
    }

    pub(crate) fn mark_worker_slots_dirty(&mut self) {
        for slot in &mut self.worker_slots {
            slot.dirty = true;
        }
    }

    pub(crate) fn invalidate_decl_index(&mut self) {
        self.arena_decl_by_name.clear();
        self.decl_unit_start.clear();
        self.synced_decl_index_len = 0;
        self.synced_decl_blocks_len = 0;
    }

    pub(crate) fn sync_decl_index(&mut self, arena: &GlobalArena) {
        let decl_len = arena.decls.len();
        let blocks_len = arena.inductive_blocks.len();
        if self.synced_decl_index_len > decl_len || self.synced_decl_blocks_len > blocks_len {
            self.invalidate_decl_index();
        }
        if self.synced_decl_index_len == decl_len && self.synced_decl_blocks_len == blocks_len {
            if self.arena_decl_by_name.len() < arena.names.len() {
                self.arena_decl_by_name.resize(arena.names.len(), u32::MAX);
            }
            return;
        }
        if self.arena_decl_by_name.len() < arena.names.len() {
            self.arena_decl_by_name.resize(arena.names.len(), u32::MAX);
        }
        let old_decls = self.synced_decl_index_len;
        self.decl_unit_start.reserve(decl_len - old_decls);
        for (idx, decl) in arena
            .decls
            .iter()
            .enumerate()
            .take(decl_len)
            .skip(old_decls)
        {
            self.decl_unit_start.push(idx as u32);
            let n = decl.name().0 as usize;
            if self.arena_decl_by_name[n] == u32::MAX {
                self.arena_decl_by_name[n] = idx as u32;
            }
        }
        for &span in &arena.inductive_blocks[self.synced_decl_blocks_len..blocks_len] {
            let start = span.types_start as usize;
            let end = (span.recs_end as usize).min(self.decl_unit_start.len());
            if start < end {
                for slot in &mut self.decl_unit_start[start..end] {
                    *slot = span.types_start;
                }
            }
        }
        self.synced_decl_index_len = decl_len;
        self.synced_decl_blocks_len = blocks_len;
    }

    /// Begin an RAII transaction over `(self, arena)` that automatically rolls back both
    /// `V2Session` and `GlobalArena` on `Drop` unless `commit()` is called.
    ///
    /// If `self` has already failed (`failed == true`) or holds an uncommitted `pending_delta`,
    /// the returned transaction is marked unusable (`ensure_tx_ready` / `verify_delta_with_policy` /
    /// `try_commit` fail with `SESSION_FAILED` or `PENDING_DELTA`, `commit()` becomes a safe no-op
    /// rollback, and `Drop` preserves the pre-existing session state including `failed`).
    /// Prefer [`Self::try_begin_tx`] to reject those states eagerly.
    pub fn begin_tx<'a>(&'a mut self, arena: &'a mut GlobalArena) -> V2Transaction<'a> {
        let preexisting_failed = self.failed;
        let preexisting_pending_delta = self.pending_delta.is_some();
        let initial_arena_id = arena.arena_id();
        let expected_arena_epoch = arena.mutation_epoch();
        let arena_ckpt = arena.checkpoint();
        let v2_ckpt = self.checkpoint(arena);
        let mut query_cache = self.tx_cache.take().map(|b| *b).unwrap_or_default();
        if let Some((cached_len, cached_epoch, _)) = query_cache.prim.as_ref() {
            if *cached_len != self.owned.decls.len() || *cached_epoch != expected_arena_epoch {
                query_cache.invalidate();
            }
        } else if query_cache.local_ctx.is_some() {
            query_cache.invalidate();
        }
        if query_cache.transparency != TransparencyMode::All {
            query_cache.invalidate_heap_and_ctx();
            query_cache.transparency = TransparencyMode::All;
        }
        V2Transaction {
            session: self,
            arena,
            initial_arena_id,
            expected_arena_epoch,
            arena_ckpt,
            v2_ckpt,
            by_name_undo: Vec::new(),
            decl_upgrade_undo: Vec::new(),
            preexisting_failed,
            preexisting_pending_delta,
            tx_delta_verified: false,
            tx_delta_failed: false,
            committed: false,
            transparency: TransparencyMode::All,
            step_budget: u64::MAX,
            query_cache,
        }
    }

    /// Fallible variant of `begin_tx` that immediately rejects starting a transaction
    /// while `self` is in a failed state or holds an uncommitted `pending_delta`.
    pub fn try_begin_tx<'a>(
        &'a mut self,
        arena: &'a mut GlobalArena,
    ) -> Result<V2Transaction<'a>, KernelError> {
        self.ensure_verify_caches_available_err()?;
        if self.failed {
            return Err(KernelError::new(
                "SESSION_FAILED",
                "cannot begin V2Transaction on a streaming v2 session aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return Err(KernelError::new(
                "PENDING_DELTA",
                "cannot begin V2Transaction while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        Ok(self.begin_tx(arena))
    }

    /// Convenience wrapper over `check_delta_with_policy` using the session's configured policy.
    pub fn check_delta(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            self.config.policy,
        )
    }

    /// Verify a `.kproof` delta (newly appended decls `verified_decl_len..arena.decls.len()`,
    /// plus `upgraded_indices` and `extra_theorems`) under `wave_policy` without poisoning
    /// the committed base on error. Caller MUST invoke `rollback_delta()` before rolling
    /// back `arena` (matching `KProofDaemonBackend::rollback_after_check`).
    pub fn check_delta_with_policy(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy_impl(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
            true,
        )
    }

    /// Ephemeral daemon variant of [`Self::check_delta_with_policy`] for callers that always
    /// immediately invoke [`Self::rollback_delta`] (such as `--serve-kproof`): skips recording
    /// `ElidedProofDepGraph` theorem val dependencies that would be immediately discarded on rollback.
    pub fn check_delta_ephemeral_with_policy(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy_impl(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
            false,
        )
    }

    fn check_delta_with_policy_impl(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
        record_elided_deps: bool,
    ) -> (KernelOutcome, CheckStats) {
        if self.failed {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                )),
                CheckStats::default(),
            );
        }
        if self.pending_delta.is_some() {
            self.rollback_delta();
        }
        let wave_decl_start = self.verified_decl_len;
        let base_ckpt = self.checkpoint(arena);
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        let mut by_name_undo: Vec<(u32, u32)> = Vec::new();
        let mut decl_upgrade_undo: Vec<(usize, DeclEntry, u16, u8)> = Vec::new();

        let (outcome, delta_stats) = self.verify_delta_inner(
            arena,
            wave_decl_start,
            num_threads,
            upgraded_indices,
            extra_theorems,
            wave_policy,
            Some(&mut by_name_undo),
            Some(&mut decl_upgrade_undo),
            false,
            record_elided_deps,
        );

        // Always stash undo state so `rollback_delta()` restores the base identically whether
        // the delta request was Accepted, Rejected, or Declined.
        self.pending_delta = Some(Box::new(PendingDeltaUndo {
            ckpt: base_ckpt,
            by_name_undo,
            decl_upgrade_undo,
        }));
        (outcome, delta_stats)
    }

    /// Return certified `Primitives` for the current `self.owned` view, reusing the cached
    /// certified instance whenever no new tracked/candidate primitive was appended.
    /// When `commit_cache` is `false` (ephemeral `.kproof` deltas), the base cache is left
    /// intact so `rollback_delta()` avoids re-certifying the base environment on every query.
    fn cached_primitives(&mut self, arena: &GlobalArena, commit_cache: bool) -> Primitives {
        let cur_len = self.owned.decls.len();
        if let Some((cached_len, ref cached)) = self.cached_prim {
            if cached_len == cur_len {
                return cached.clone();
            }
            if cached_len < cur_len {
                let program = self.owned.view(arena);
                let unc = Primitives::new_uncertified(&program);
                let touches = self.owned.decls[cached_len..]
                    .iter()
                    .any(|d| unc.tracks_name(d.name));
                if !touches {
                    let out = cached.clone();
                    if commit_cache {
                        self.cached_prim = Some((cur_len, out.clone()));
                    }
                    return out;
                }
            }
        }
        let program = self.owned.view(arena);
        let prim = Primitives::new_with_verify_rate(&program, self.config.verify_cache_rate);
        if commit_cache {
            self.cached_prim = Some((cur_len, prim.clone()));
        }
        prim
    }

    /// Verify a batch of independent candidate `Decl::Theorem` proofs staged above the base
    /// checkpoint in `arena` in parallel across `num_threads` workers over one shared read-only
    /// `ProgramView`.
    ///
    /// Every candidate runs with `checker.limit = base_decls_len` and `allow_partials = false`
    /// without mutating `by_name` or `base_decls`, guaranteeing mathematical cross-candidate
    /// isolation even when multiple candidates share the same theorem name or contain malformed
    /// proofs. Unconditionally rolls back ephemeral expressions before returning.
    pub fn check_batch_theorems_parallel(
        &mut self,
        arena: &GlobalArena,
        candidate_theorems: &[Decl],
        num_threads: usize,
    ) -> Vec<KernelOutcome> {
        let count = candidate_theorems.len();
        if count == 0 {
            return Vec::new();
        }
        if let Err(outcome) = self.ensure_verify_caches_available() {
            return vec![outcome; count];
        }
        if self.failed {
            return vec![
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                ));
                count
            ];
        }
        if self.pending_delta.is_some() {
            return vec![
                KernelOutcome::Rejected(KernelError::new(
                    "PENDING_DELTA",
                    "cannot check batch while session has an uncommitted pending delta; call rollback_delta() first",
                ));
                count
            ];
        }
        let was_failed = self.failed;
        if let Err(outcome) = self.check_arena_identity(arena) {
            self.failed = was_failed;
            return vec![outcome; count];
        }
        if self.verified_decl_len != arena.decls.len() {
            return vec![
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "batch theorem check requires verified_decl_len ({}) == arena.decls.len() ({})",
                        self.verified_decl_len,
                        arena.decls.len()
                    ),
                ));
                count
            ];
        }

        let ckpt = self.owned.checkpoint();
        if let Err(err) = self.owned.sync_exprs(arena) {
            self.owned.rollback_ephemeral(ckpt);
            return vec![err.into_outcome(); count];
        }
        self.owned.refresh_well_known(arena);

        let mut outcomes: Vec<Option<KernelOutcome>> = vec![None; count];
        let mut valid_tasks: Vec<(usize, DeclEntry)> = Vec::with_capacity(count);
        for (idx, decl) in candidate_theorems.iter().enumerate() {
            match self.owned.translate_theorem_decl(arena, decl) {
                Ok(entry) => valid_tasks.push((idx, entry)),
                Err(err) => {
                    let name = format_name(arena, decl.name());
                    outcomes[idx] = Some(err.at(&name).into_outcome());
                }
            }
        }

        if !valid_tasks.is_empty() {
            let workers = resolve_threads(num_threads).min(valid_tasks.len()).max(1);
            if self.reusable_heaps.len() < workers {
                self.reusable_heaps.resize_with(workers, || None);
            }
            let prim = self.cached_primitives(arena, true);
            let program = self.owned.view(arena);

            #[cfg(feature = "native-io")]
            let use_parallel = workers > 1;
            #[cfg(not(feature = "native-io"))]
            let use_parallel = false;

            if !use_parallel {
                let heap = self.reusable_heaps[0].take().unwrap_or_default();
                let mut checker = Check::with_heap(&program, prim, &self.naturals, heap, None);
                for &(orig_idx, entry) in &valid_tasks {
                    match checker.check_extra_theorem(entry) {
                        Ok(()) => {
                            outcomes[orig_idx] = Some(KernelOutcome::Accepted);
                            if checker.h.slots.len() > 32_768 || checker.h.env.len() > 32_768 {
                                checker.h.clear_for_reuse();
                            }
                        }
                        Err(err) => {
                            outcomes[orig_idx] = Some(err.into_outcome());
                            // Clear worker heap on any failure so a failed/malicious candidate can
                            // never pollute caches for subsequent candidates on this worker.
                            checker.h.clear_for_reuse();
                        }
                    }
                }
                checker.h.clear_for_reuse();
                self.reusable_heaps[0] = Some(checker.h);
            } else {
                #[cfg(feature = "native-io")]
                {
                    const WORKER_STACK: usize = 8 * 1024 * 1024;
                    let next = AtomicUsize::new(0);
                    let worker_results: Vec<Vec<(usize, KernelOutcome)>> =
                        std::thread::scope(|scope| {
                            let mut joins = Vec::with_capacity(workers);
                            for (worker_id, heap_slot) in
                                self.reusable_heaps[..workers].iter_mut().enumerate()
                            {
                                let next = &next;
                                let valid_tasks = &valid_tasks;
                                let program = &program;
                                let prim = prim.clone();
                                let naturals = &self.naturals;
                                let join = std::thread::Builder::new()
                                    .name(format!("kernel-v2-b-{worker_id}"))
                                    .stack_size(WORKER_STACK)
                                    .spawn_scoped(scope, move || -> Vec<(usize, KernelOutcome)> {
                                        let heap = heap_slot.take().unwrap_or_default();
                                        let mut checker =
                                            Check::with_heap(program, prim, naturals, heap, None);
                                        let mut local_out = Vec::new();
                                        loop {
                                            let i = next.fetch_add(1, Ordering::Relaxed);
                                            let Some(&(orig_idx, entry)) = valid_tasks.get(i)
                                            else {
                                                break;
                                            };
                                            match checker.check_extra_theorem(entry) {
                                                Ok(()) => {
                                                    local_out
                                                        .push((orig_idx, KernelOutcome::Accepted));
                                                    if checker.h.slots.len() > 32_768
                                                        || checker.h.env.len() > 32_768
                                                    {
                                                        checker.h.clear_for_reuse();
                                                    }
                                                }
                                                Err(err) => {
                                                    local_out.push((orig_idx, err.into_outcome()));
                                                    checker.h.clear_for_reuse();
                                                }
                                            }
                                        }
                                        checker.h.clear_for_reuse();
                                        *heap_slot = Some(checker.h);
                                        local_out
                                    });
                                match join {
                                    Ok(h) => joins.push(h),
                                    Err(_) => break,
                                }
                            }
                            let mut all = Vec::with_capacity(joins.len().max(1));
                            if joins.is_empty() {
                                // Fallback if OS refused to spawn any worker thread: never skip
                                // verification of remaining tasks.
                                let mut checker = Check::new(&program, prim, &self.naturals);
                                let mut local_out = Vec::new();
                                loop {
                                    let i = next.fetch_add(1, Ordering::Relaxed);
                                    let Some(&(orig_idx, entry)) = valid_tasks.get(i) else {
                                        break;
                                    };
                                    match checker.check_extra_theorem(entry) {
                                        Ok(()) => {
                                            local_out.push((orig_idx, KernelOutcome::Accepted))
                                        }
                                        Err(err) => {
                                            local_out.push((orig_idx, err.into_outcome()));
                                            checker.h.clear_for_reuse();
                                        }
                                    }
                                }
                                all.push(local_out);
                            } else {
                                for j in joins {
                                    if let Ok(part) = j.join() {
                                        all.push(part);
                                    }
                                }
                            }
                            all
                        });
                    for part in worker_results {
                        for (orig_idx, outcome) in part {
                            outcomes[orig_idx] = Some(outcome);
                        }
                    }
                }
            }
        }

        self.owned.rollback_ephemeral(ckpt);
        outcomes
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    KernelOutcome::Declined("kernel_v2 worker thread panicked".to_string())
                })
            })
            .collect()
    }

    /// Roll back the most recent `check_delta_with_policy()` call in O(delta) time,
    /// restoring `OwnedProgram`, `by_name`, upgraded base decls, `SharedNaturals`, and
    /// `ElidedProofDepGraph` to the committed base checkpoint.
    ///
    /// When no `pending_delta` exists, this is a strict no-op and never clears `self.failed`.
    /// When a `pending_delta` is rolled back, `self.failed` is restored to its pre-delta value
    /// (preserving `true` if the session was already poisoned prior to or outside the delta).
    pub fn rollback_delta(&mut self) {
        let Some(mut undo) = self.pending_delta.take() else {
            return;
        };
        self.restore_checkpoint(
            undo.ckpt,
            &mut undo.by_name_undo,
            &mut undo.decl_upgrade_undo,
        );
    }

    #[inline]
    pub fn stats(&self) -> CheckStats {
        self.stats
    }

    #[inline]
    pub fn verified_decl_len(&self) -> usize {
        self.verified_decl_len
    }

    #[inline]
    pub fn waves_verified(&self) -> usize {
        self.waves_verified
    }

    #[inline]
    pub fn arena_id(&self) -> Option<u64> {
        self.arena_id
    }

    pub(crate) fn check_arena_identity(
        &mut self,
        arena: &GlobalArena,
    ) -> Result<(), KernelOutcome> {
        match self.arena_id {
            Some(expected) if expected != arena.arena_id() => {
                self.failed = true;
                Err(KernelOutcome::Rejected(KernelError::new(
                    "ARENA_MISMATCH",
                    format!(
                        "arena identity {} does not match streaming v2 session arena {expected}",
                        arena.arena_id()
                    ),
                )))
            }
            None => {
                self.arena_id = Some(arena.arena_id());
                Ok(())
            }
            Some(_) => Ok(()),
        }
    }

    /// Phase-A2 durable wave verification: incrementally synchronize durable declarations
    /// in `wave_decl_start..arena.decls.len()` and verify all new logical groups + compiler
    /// partials before ephemeral theorem proofs are materialized.
    ///
    /// On any error or `Declined` outcome, atomically rolls back all wave mutations to
    /// `self.owned` (including `by_name` and `first_decline`), `SharedNaturals`, and `stats`,
    /// and poisons the session (`failed = true`).
    pub fn verify_wave_durable(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
    ) -> KernelOutcome {
        if let Err(outcome) = self.ensure_verify_caches_available() {
            return outcome;
        }
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return KernelOutcome::Rejected(KernelError::new(
                "PENDING_DELTA",
                "cannot verify durable wave while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                    self.verified_decl_len,
                    arena.decls.len()
                ),
            ));
        }

        let base_ckpt = self.checkpoint(arena);
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        let mut by_name_undo: Vec<(u32, u32)> = Vec::new();
        let rollback_wave = |session: &mut Self, mut by_name_undo: Vec<(u32, u32)>| {
            for decl in &arena.decls[wave_decl_start..] {
                session.naturals.remove_name(decl.name().0);
            }
            let mut empty_upgrades = Vec::new();
            session.restore_checkpoint(base_ckpt, &mut by_name_undo, &mut empty_upgrades);
            session.failed = true;
        };

        let setup_start = Timer::now();
        let workers = resolve_threads(self.config.num_threads);
        let wave_decls = arena.decls.len() - wave_decl_start;
        self.stats.total_decls += wave_decls;

        if let Err(err) = self.owned.sync_exprs_parallel(arena, workers) {
            rollback_wave(self, by_name_undo);
            return err.into_outcome();
        }
        let prev_v320 = self.owned.v320;
        let delta = match self.owned.sync_decls_tracked(
            arena,
            wave_decl_start,
            self.config.policy,
            Some(&mut by_name_undo),
            None,
        ) {
            Ok(d) => d,
            Err(err) => {
                rollback_wave(self, by_name_undo);
                return err.into_outcome();
            }
        };
        if self.owned.v320 != prev_v320 {
            self.mark_worker_slots_dirty();
        }
        self.stats.unsafe_skipped += delta.unsafe_skipped;
        self.stats.trust_axioms += delta.trust_axioms;
        self.stats.inductive_blocks += delta.inductive_blocks;
        self.stats.dag_time += setup_start.elapsed();

        let check_start = Timer::now();
        self.ensure_worker_slots(workers);
        let prim = self.cached_primitives(arena, true);
        let checked_res: R<usize> = {
            let program = self.owned.view(arena);
            run_durable_wave_with_slots(
                &program,
                &program.groups[delta.groups_start..],
                &program.compiler_partials[delta.partials_start..],
                &prim,
                &self.naturals,
                &mut self.worker_slots,
                workers,
            )
        };
        self.stats.check_time += check_start.elapsed();

        match checked_res {
            Ok(checked) => {
                self.stats.safe_checked += checked;
                if let Some(decline_name) = self.owned.first_decline {
                    let msg = format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    );
                    rollback_wave(self, by_name_undo);
                    return KernelOutcome::Declined(msg);
                }
                self.verified_decl_len = arena.decls.len();
                KernelOutcome::Accepted
            }
            Err(e) => {
                rollback_wave(self, by_name_undo);
                e.into_outcome()
            }
        }
    }

    /// Phase-C ephemeral theorem verification: cycle-check and verify all materialized wave
    /// theorem proof bodies + `extra_theorems`, then unconditionally restore swapped slots and
    /// roll back ephemeral expressions before Phase-D arena rollback.
    pub fn verify_wave_theorems_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        self.verify_wave_theorems_with_extras_and_deps(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            None,
        )
    }

    /// Phase-C ephemeral theorem verification that optionally returns exact per-theorem
    /// declaration-index dependencies collected in the same parallel pass as cycle checking,
    /// eliminating duplicate AST traversals for CLI axiom/receipt auditing.
    pub fn verify_wave_theorems_with_extras_and_deps(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        out_exact_deps: Option<&mut Vec<(usize, Vec<usize>)>>,
    ) -> KernelOutcome {
        if let Err(outcome) = self.ensure_verify_caches_available() {
            return outcome;
        }
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return KernelOutcome::Rejected(KernelError::new(
                "PENDING_DELTA",
                "cannot verify wave theorems while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        let durable_end = self.verified_decl_len;
        if durable_end != arena.decls.len() || wave_decl_start > durable_end {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "verify_wave_theorems requires verified_decl_len ({durable_end}) == arena.decls.len() ({}) and wave_decl_start ({wave_decl_start}) <= durable_end",
                    arena.decls.len()
                ),
            ));
        }
        if materialized_theorem_slots.is_empty() && extra_theorems.is_empty() {
            if let Some(out) = out_exact_deps {
                out.clear();
            }
            for slot in &mut self.worker_slots {
                slot.compute = None;
            }
            self.waves_verified += 1;
            return KernelOutcome::Accepted;
        }

        let setup_start = Timer::now();
        for &slot in materialized_theorem_slots {
            if slot >= durable_end {
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!("materialized theorem slot {slot} exceeds durable_end {durable_end}"),
                ));
            }
            if decl_unit_span(arena, slot).2 {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(err);
            }
            match &arena.decls[slot] {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    ..
                } => {
                    if let Err(outcome) = map_kernel_outcome(
                        arena,
                        *name,
                        check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
                    ) {
                        self.stats.dag_time += setup_start.elapsed();
                        self.failed = true;
                        return outcome;
                    }
                }
                other @ Decl::Axiom { .. }
                | other @ Decl::Definition { .. }
                | other @ Decl::Opaque { .. }
                | other @ Decl::Quot { .. }
                | other @ Decl::Inductive(_)
                | other @ Decl::Constructor(_)
                | other @ Decl::Recursor(_) => {
                    let name = format_name(arena, other.name());
                    let mut err = KernelError::new(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!("materialized slot {slot} ({name}) must be a Theorem"),
                    );
                    prefix_decl_name(&mut err, &name);
                    self.stats.dag_time += setup_start.elapsed();
                    self.failed = true;
                    return KernelOutcome::Rejected(err);
                }
            }
        }

        let workers = resolve_threads(self.config.num_threads);
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, durable_end)
        {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return outcome;
        }
        self.sync_decl_index(arena);
        let wave_deps = collect_wave_theorem_deps_indexed(
            arena,
            materialized_theorem_slots,
            extra_theorems,
            workers,
            Some(&self.arena_decl_by_name),
            Some(&self.decl_unit_start),
            out_exact_deps.is_some(),
        );
        if let Err(outcome) = check_wave_theorem_cycles_with_deps(
            arena,
            materialized_theorem_slots,
            extra_theorems,
            &wave_deps,
            &self.elided_proof_deps,
            Some(&self.arena_decl_by_name),
            Some(&self.decl_unit_start),
        ) {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return outcome;
        }

        let ckpt = self.owned.checkpoint();
        if let Err(err) = self.owned.sync_exprs_ephemeral_parallel(arena, workers) {
            self.owned.rollback_ephemeral(ckpt);
            self.mark_worker_slots_dirty();
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return err.into_outcome();
        }

        let mut seen_v2: Set<usize> = Set::default();
        let mut ranked_entries: Vec<(usize, bool, DeclEntry)> =
            Vec::with_capacity(materialized_theorem_slots.len() + extra_theorems.len());

        let prep_res: R<()> = (|| {
            for &slot in materialized_theorem_slots {
                let decl = &arena.decls[slot];
                let name = decl.name();
                let raw = self
                    .owned
                    .by_name
                    .get(name.0 as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                if raw >= PARTIAL_BIT {
                    return Err(V2Error::invalid(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!(
                            "materialized theorem {} has no logical declaration slot",
                            format_name(arena, name)
                        ),
                    ));
                }
                let v2_idx = raw as usize;
                if !seen_v2.insert(v2_idx) {
                    continue;
                }
                let entry = self.owned.translate_theorem_decl(arena, decl)?;
                let mut target_entry = self.owned.decls[v2_idx];
                target_entry.kind = entry.kind;
                ranked_entries.push((v2_idx, false, target_entry));
            }
            for td in extra_theorems {
                let raw = self
                    .owned
                    .by_name
                    .get(td.name().0 as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                let v2_idx = if raw < PARTIAL_BIT {
                    raw as usize
                } else {
                    usize::MAX
                };
                let entry = self.owned.translate_theorem_decl(arena, td)?;
                ranked_entries.push((v2_idx, true, entry));
            }
            Ok(())
        })();
        // Sort in deterministic ascending topological declaration order (`v2_idx`, primaries before
        // extra re-exports) so error reporting is independent of caller slot ordering and earlier
        // failing theorems deterministically preempt dependent sibling theorems.
        ranked_entries.sort_by_key(|&(v2_idx, is_extra, _)| (v2_idx, is_extra));
        let all_entries: Vec<DeclEntry> = ranked_entries.into_iter().map(|(_, _, e)| e).collect();
        self.stats.dag_time += setup_start.elapsed();

        let check_start = Timer::now();
        self.ensure_worker_slots(workers);
        // Theorems live in `Prop` and remain opaque (`DeclKind::Axiom` stubs in `self.owned.decls`,
        // matching all earlier demoted waves), so every theorem proof in this wave is independent
        // and runs in ONE parallel pool reusing warm durable `Heap`s from `verify_wave_durable`.
        let check_res: R<()> = match prep_res {
            Ok(()) => {
                let prim = self.cached_primitives(arena, true);
                let program = self.owned.view(arena);
                run_theorems_with_slots(
                    &program,
                    &all_entries,
                    &prim,
                    &self.naturals,
                    &mut self.worker_slots,
                    workers,
                )
                .map(|_| ())
            }
            Err(e) => {
                self.mark_worker_slots_dirty();
                Err(e)
            }
        };
        self.stats.check_time += check_start.elapsed();

        // Unconditionally roll back ephemeral proof expressions before Phase-D arena rollback.
        self.owned.rollback_ephemeral(ckpt);

        match check_res {
            Ok(()) => {
                self.stats.safe_checked += extra_theorems.len();
                self.elided_proof_deps.record_precomputed(&wave_deps);
                if let Some(out) = out_exact_deps {
                    *out = wave_deps.exact_decl_deps;
                }
                self.waves_verified += 1;
                KernelOutcome::Accepted
            }
            Err(e) => {
                self.mark_worker_slots_dirty();
                self.failed = true;
                e.into_outcome()
            }
        }
    }

    /// Convenience wrapper over `verify_wave_theorems_with_extras` with no extra theorems.
    pub fn verify_wave_theorems(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_theorems_with_extras(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
        )
    }

    /// Convenience wrapper over `verify_wave_with_extras_and_policy` using the session's policy.
    pub fn verify_wave(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
            self.config.policy,
        )
    }

    /// Convenience wrapper over `verify_wave_with_extras_and_policy` with `extra_theorems`
    /// under the session's configured policy.
    pub fn verify_wave_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            self.config.policy,
        )
    }

    /// Incrementally verify newly appended wave declarations `wave_decl_start..arena.decls.len()`
    /// plus any upgraded base theorem slots (`< wave_decl_start`) and `extra_theorems` under an
    /// explicit `wave_policy` (e.g., `CheckPolicy::StrictArena` for `.kproof` overlays).
    pub fn verify_wave_with_extras_and_policy(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return KernelOutcome::Rejected(KernelError::new(
                "PENDING_DELTA",
                "cannot verify wave while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        let (outcome, _) = self.verify_delta_inner(
            arena,
            wave_decl_start,
            self.config.num_threads,
            materialized_theorem_slots,
            extra_theorems,
            wave_policy,
            None,
            None,
            true,
            true,
        );
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_delta_inner(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        num_threads: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
        by_name_undo: Option<&mut Vec<(u32, u32)>>,
        mut decl_upgrade_undo: Option<&mut Vec<(usize, DeclEntry, u16, u8)>>,
        poison_on_error: bool,
        record_elided_deps: bool,
    ) -> (KernelOutcome, CheckStats) {
        let mut delta_stats = CheckStats::default();
        if let Err(outcome) = self.ensure_verify_caches_available() {
            return (outcome, delta_stats);
        }
        if self.failed {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                )),
                delta_stats,
            );
        }
        let was_failed = self.failed;
        if let Err(outcome) = self.check_arena_identity(arena) {
            if !poison_on_error {
                self.failed = was_failed;
            }
            return (outcome, delta_stats);
        }
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        let commit_prim_cache = by_name_undo.is_none();
        if !materialized_theorem_slots.is_empty() {
            self.cached_prim = None;
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            if poison_on_error {
                self.failed = true;
            }
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                        self.verified_decl_len,
                        arena.decls.len()
                    ),
                )),
                delta_stats,
            );
        }

        let setup_start = Timer::now();
        let mut upgraded_base_indices = Vec::new();
        let mut seen_upgraded: Set<usize> = Set::default();
        let mut wave_materialized_slots = Vec::new();
        let mut wave_materialized_set: Set<usize> = Set::default();
        for &slot in materialized_theorem_slots {
            if slot >= arena.decls.len() {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (
                    KernelOutcome::Rejected(KernelError::new(
                        "INVALID_WAVE_RANGE",
                        format!(
                            "materialized theorem slot {slot} exceeds arena decl count {}",
                            arena.decls.len()
                        ),
                    )),
                    delta_stats,
                );
            }
            if decl_unit_span(arena, slot).2 {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (KernelOutcome::Rejected(err), delta_stats);
            }
            if !matches!(arena.decls[slot], Decl::Theorem { .. }) {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!("materialized slot {slot} ({name}) must be a Theorem"),
                );
                prefix_decl_name(&mut err, &name);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (KernelOutcome::Rejected(err), delta_stats);
            }
            if slot < wave_decl_start {
                if seen_upgraded.insert(slot) {
                    upgraded_base_indices.push(slot);
                }
            } else if wave_materialized_set.insert(slot) {
                wave_materialized_slots.push(slot);
            }
        }

        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, arena.decls.len())
        {
            let dt = setup_start.elapsed();
            self.stats.dag_time += dt;
            delta_stats.dag_time = dt;
            if poison_on_error {
                self.failed = true;
            }
            return (outcome, delta_stats);
        }
        if let Err(outcome) = check_wave_theorem_cycles(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            &self.elided_proof_deps,
        ) {
            let dt = setup_start.elapsed();
            self.stats.dag_time += dt;
            delta_stats.dag_time = dt;
            if poison_on_error {
                self.failed = true;
            }
            return (outcome, delta_stats);
        }

        let wave_decls = arena.decls.len() - wave_decl_start;
        self.stats.total_decls += wave_decls;
        delta_stats.total_decls = wave_decls;

        // In persistent single-phase streaming (`poison_on_error == true`), any materialized
        // theorems or extra theorems may have their proof-exclusive expressions reclaimed by
        // the caller in Phase D (`arena.rollback(proof_ckpt)`). Sync durable expressions first,
        // checkpoint before syncing ephemeral proof expressions, and unconditionally roll back
        // ephemeral expressions + restore theorem stubs after verification.
        let reclaim_ephemeral = poison_on_error
            && (!materialized_theorem_slots.is_empty() || !extra_theorems.is_empty());
        let ephem_set_opt = if wave_materialized_set.is_empty() {
            None
        } else {
            Some(&wave_materialized_set)
        };

        let (delta, ephem_ckpt) = if reclaim_ephemeral {
            let durable_expr_hi = compute_durable_expr_hi(
                arena,
                wave_decl_start,
                &wave_materialized_set,
                self.owned.synced_exprs,
            );
            if let Err(err) = self.owned.sync_exprs_up_to(arena, durable_expr_hi) {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            let delta = match self.owned.sync_decls_tracked(
                arena,
                wave_decl_start,
                wave_policy,
                by_name_undo,
                ephem_set_opt,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let dt = setup_start.elapsed();
                    self.stats.dag_time += dt;
                    delta_stats.dag_time = dt;
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (err.into_outcome(), delta_stats);
                }
            };
            let ckpt = self.owned.checkpoint();
            if let Err(err) = self.owned.sync_exprs(arena) {
                self.owned.rollback_ephemeral(ckpt);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            (delta, Some(ckpt))
        } else {
            if let Err(err) = self.owned.sync_exprs(arena) {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            let delta = match self.owned.sync_decls_tracked(
                arena,
                wave_decl_start,
                wave_policy,
                by_name_undo,
                ephem_set_opt,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let dt = setup_start.elapsed();
                    self.stats.dag_time += dt;
                    delta_stats.dag_time = dt;
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (err.into_outcome(), delta_stats);
                }
            };
            (delta, None)
        };

        self.stats.unsafe_skipped += delta.unsafe_skipped;
        self.stats.trust_axioms += delta.trust_axioms;
        self.stats.inductive_blocks += delta.inductive_blocks;
        delta_stats.unsafe_skipped = delta.unsafe_skipped;
        delta_stats.trust_axioms = delta.trust_axioms;
        delta_stats.inductive_blocks = delta.inductive_blocks;

        enum DeltaWorkItem {
            Group(source::Group),
            Theorem {
                v2_idx: usize,
                entry: DeclEntry,
                counts_safe: bool,
            },
        }

        let need_level_sched =
            !upgraded_base_indices.is_empty() || !wave_materialized_slots.is_empty();
        let mut work_items: Vec<DeltaWorkItem> = Vec::new();
        let mut work_units: Vec<usize> = Vec::new();
        let mut extra_entries: Vec<DeclEntry> = Vec::with_capacity(extra_theorems.len());

        let prep_res: R<()> = (|| {
            if need_level_sched {
                let groups_len = self.owned.groups.len();
                for gi in delta.groups_start..groups_len {
                    let g = self.owned.groups[gi];
                    let first_name = NameId(self.owned.decls[g.first as usize].name);
                    let slot = arena
                        .get_decl_id(first_name)
                        .map(|d| d.0 as usize)
                        .unwrap_or(usize::MAX);
                    if wave_materialized_set.contains(&slot) {
                        continue;
                    }
                    let unit = if slot < arena.decls.len() {
                        decl_unit_span(arena, slot).0
                    } else {
                        slot
                    };
                    work_items.push(DeltaWorkItem::Group(g));
                    work_units.push(unit);
                }
                for &slot in &wave_materialized_slots {
                    let decl = &arena.decls[slot];
                    let name = decl.name();
                    let raw = self
                        .owned
                        .by_name
                        .get(name.0 as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if raw == u32::MAX && self.owned.first_decline.is_some() {
                        continue;
                    }
                    if raw >= PARTIAL_BIT {
                        return Err(V2Error::invalid(
                            "INVALID_MATERIALIZED_THEOREM",
                            format!(
                                "materialized theorem {} has no logical declaration slot",
                                format_name(arena, name)
                            ),
                        ));
                    }
                    let v2_idx = raw as usize;
                    let entry = self.owned.translate_theorem_decl(arena, decl)?;
                    let mut target_entry = self.owned.decls[v2_idx];
                    target_entry.kind = entry.kind;
                    work_items.push(DeltaWorkItem::Theorem {
                        v2_idx,
                        entry: target_entry,
                        counts_safe: true,
                    });
                    work_units.push(slot);
                }
                for &slot in &upgraded_base_indices {
                    let decl = &arena.decls[slot];
                    let name = decl.name();
                    let raw = self
                        .owned
                        .by_name
                        .get(name.0 as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if raw >= PARTIAL_BIT {
                        return Err(V2Error::invalid(
                            "INVALID_MATERIALIZED_THEOREM",
                            format!(
                                "upgraded theorem {} has no logical declaration slot",
                                format_name(arena, name)
                            ),
                        ));
                    }
                    let v2_idx = raw as usize;
                    let entry = self.owned.translate_theorem_decl(arena, decl)?;
                    let mut target_entry = self.owned.decls[v2_idx];
                    target_entry.kind = entry.kind;
                    work_items.push(DeltaWorkItem::Theorem {
                        v2_idx,
                        entry: target_entry,
                        counts_safe: !poison_on_error,
                    });
                    work_units.push(slot);
                }
            }
            for td in extra_theorems {
                let entry = self.owned.translate_theorem_decl(arena, td)?;
                extra_entries.push(entry);
            }
            Ok(())
        })();
        let levels = if prep_res.is_ok() && need_level_sched {
            partition_work_levels(arena, &work_units)
        } else {
            Vec::new()
        };
        let dt = setup_start.elapsed();
        self.stats.dag_time += dt;
        delta_stats.dag_time = dt;
        if let Err(e) = prep_res {
            if let Some(ckpt) = ephem_ckpt {
                self.owned.rollback_ephemeral(ckpt);
            }
            if poison_on_error {
                self.failed = true;
            }
            return (e.into_outcome(), delta_stats);
        }

        let check_start = Timer::now();
        let workers = resolve_threads(num_threads);
        let mut swapped: Vec<(usize, DeclKind)> = Vec::new();
        let delta_prim = self.cached_primitives(arena, commit_prim_cache);
        let checked_res: R<usize> = (|| {
            let mut checked = 0usize;
            if !need_level_sched {
                let program = self.owned.view(arena);
                let groups = &program.groups[delta.groups_start..];
                if workers.min(groups.len()) <= 1 {
                    let heap = self
                        .reusable_heaps
                        .iter_mut()
                        .find_map(Option::take)
                        .filter(|h| !h.slots.is_empty())
                        .unwrap_or_default();
                    let mut checker =
                        Check::with_heap(&program, delta_prim.clone(), &self.naturals, heap, None);
                    let res = (|| -> R<usize> {
                        let mut n = 0usize;
                        for &g in groups {
                            n += checker.check_group(g)?;
                        }
                        Ok(n)
                    })();
                    checker.h.clear_for_reuse();
                    if let Some(slot) = self.reusable_heaps.iter_mut().find(|s| s.is_none()) {
                        *slot = Some(checker.h);
                    } else {
                        self.reusable_heaps.push(Some(checker.h));
                    }
                    checked += res?;
                } else {
                    checked += run_groups(&program, groups, &delta_prim, &self.naturals, workers)?;
                }
            } else {
                for level in levels {
                    let mut lvl_groups: Vec<source::Group> = Vec::new();
                    let mut lvl_thms: Vec<(usize, DeclEntry, bool)> = Vec::new();
                    for item_idx in level {
                        match work_items[item_idx] {
                            DeltaWorkItem::Group(g) => lvl_groups.push(g),
                            DeltaWorkItem::Theorem {
                                v2_idx,
                                entry,
                                counts_safe,
                            } => lvl_thms.push((v2_idx, entry, counts_safe)),
                        }
                    }
                    {
                        let program = self.owned.view(arena);
                        if !lvl_groups.is_empty() {
                            checked += run_groups(
                                &program,
                                &lvl_groups,
                                &delta_prim,
                                &self.naturals,
                                workers,
                            )?;
                        }
                        if !lvl_thms.is_empty() {
                            let entries: Vec<DeclEntry> =
                                lvl_thms.iter().map(|&(_, e, _)| e).collect();
                            let _ = run_theorems(
                                &program,
                                &entries,
                                &delta_prim,
                                &self.naturals,
                                workers,
                            )?;
                            for &(_, _, counts_safe) in &lvl_thms {
                                if counts_safe {
                                    checked += 1;
                                }
                            }
                        }
                    }
                    // Expose verified theorem bodies ONLY after their topological level passes.
                    for (v2_idx, entry, _) in lvl_thms {
                        let old_entry = self.owned.decls[v2_idx];
                        if !reclaim_ephemeral {
                            if let Some(undo) = decl_upgrade_undo.as_deref_mut() {
                                let old_flag = self
                                    .owned
                                    .name_flags
                                    .get(old_entry.name as usize)
                                    .copied()
                                    .unwrap_or(0);
                                let old_sa = self
                                    .owned
                                    .decl_sort_arity
                                    .get(v2_idx)
                                    .copied()
                                    .unwrap_or(crate::source::SORT_ARITY_NONE);
                                undo.push((v2_idx, old_entry, old_flag, old_sa));
                            }
                        }
                        self.owned
                            .set_decl_kind(&arena.exprs.nodes, v2_idx, entry.kind);
                        if reclaim_ephemeral {
                            swapped.push((v2_idx, old_entry.kind));
                        }
                    }
                }
            }
            if !extra_entries.is_empty() {
                let program = self.owned.view(arena);
                checked += run_theorems(
                    &program,
                    &extra_entries,
                    &delta_prim,
                    &self.naturals,
                    workers,
                )?;
            }
            if self.owned.first_decline.is_none()
                && delta.partials_start < self.owned.compiler_partials.len()
            {
                let program = self.owned.view(arena);
                checked += run_compiler_partials(
                    &program,
                    &program.compiler_partials[delta.partials_start..],
                    &delta_prim,
                    &self.naturals,
                    workers,
                )?;
            }
            Ok(checked)
        })();
        let ct = check_start.elapsed();
        self.stats.check_time += ct;
        delta_stats.check_time = ct;

        if let Some(ckpt) = ephem_ckpt {
            for (v2_idx, old_kind) in swapped.into_iter().rev() {
                self.owned
                    .set_decl_kind(&arena.exprs.nodes, v2_idx, old_kind);
            }
            self.owned.rollback_ephemeral(ckpt);
            self.mark_worker_slots_dirty();
        } else if !upgraded_base_indices.is_empty() {
            self.mark_worker_slots_dirty();
        }
        self.invalidate_decl_index();

        match checked_res {
            Ok(checked) => {
                self.stats.safe_checked += checked;
                delta_stats.safe_checked = checked;
                if let Some(decline_name) = self.owned.first_decline {
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (
                        KernelOutcome::Declined(format!(
                            "unsupported compiler axiom: {}",
                            format_name(arena, decline_name)
                        )),
                        delta_stats,
                    );
                }
                self.verified_decl_len = arena.decls.len();
                if record_elided_deps {
                    self.elided_proof_deps.record_theorem_vals(
                        arena,
                        materialized_theorem_slots,
                        extra_theorems,
                    );
                }
                self.waves_verified += 1;
                (KernelOutcome::Accepted, delta_stats)
            }
            Err(e) => {
                if poison_on_error {
                    self.failed = true;
                }
                (e.into_outcome(), delta_stats)
            }
        }
    }
}
