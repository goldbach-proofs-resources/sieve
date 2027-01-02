//! Name-Tree locality chunk scheduler, work-stealing partitions, and scoped worker pools.

#[cfg(feature = "native-io")]
use std::sync::{
    atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering},
    Condvar, Mutex,
};
use std::time::Duration;
#[cfg(feature = "native-io")]
use std::time::Instant;

use crate::arena::intern::GlobalArena;
use crate::compute::{ComputeScratch, SharedNaturals};
use crate::decl::{
    check_reexport_and_upgrade_cycles, validate_extra_theorems_against_arena, CheckConfig,
    CheckStats,
};
use crate::nat::Primitives;
use crate::readback::format_name;
#[cfg(feature = "native-io")]
use crate::source::E;
use crate::source::{
    self, DeclEntry, DeclKind, OwnedProgram, ProgramView, PARTIAL_BIT, TAG_APP, TAG_CONST, TAG_LAM,
    TAG_LET, TAG_PI, TAG_PROJ,
};
use crate::types::{KernelOutcome, NameId};
#[cfg(feature = "native-io")]
use crate::V2Error;
use crate::{Check, Heap, R};

#[derive(Clone, Copy)]
pub(crate) struct Timer {
    #[cfg(feature = "native-io")]
    start: Instant,
}

impl Timer {
    #[inline]
    pub(crate) fn now() -> Self {
        Self {
            #[cfg(feature = "native-io")]
            start: Instant::now(),
        }
    }

    #[inline]
    pub(crate) fn elapsed(self) -> Duration {
        #[cfg(feature = "native-io")]
        {
            self.start.elapsed()
        }
        #[cfg(not(feature = "native-io"))]
        {
            Duration::ZERO
        }
    }
}

#[inline]
pub(crate) fn resolve_threads(requested: usize) -> usize {
    #[cfg(feature = "native-io")]
    {
        let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
        let ceiling = hw.clamp(16, 256);
        if requested == 0 {
            hw.clamp(1, ceiling)
        } else {
            requested.clamp(1, ceiling)
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = requested;
        1
    }
}

pub(crate) fn run_groups(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    run_groups_with_budget(program, groups, prim, naturals, workers, 0)
}

pub(crate) fn run_groups_with_budget(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
) -> R<usize> {
    if groups.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(groups.len());
    if eff <= 1 {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_program_workers_with_budget(
                program.nodes.len(),
                program.decls.len(),
                1,
                session_budget_mib,
            ),
            None,
        );
        let mut checked = 0usize;
        for &g in groups {
            checked += checker.check_group(g)?;
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_groups(program, groups, prim, naturals, eff, session_budget_mib)
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

pub(crate) fn run_compiler_partials(
    program: &ProgramView<'_>,
    partials: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    run_compiler_partials_with_budget(program, partials, prim, naturals, workers, 0)
}

pub(crate) fn run_compiler_partials_with_budget(
    program: &ProgramView<'_>,
    partials: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
) -> R<usize> {
    if partials.is_empty() {
        return Ok(0);
    }
    // Pass 2a (all types) MUST complete before Pass 2b (all bodies) so cross-partial
    // references (`csimp` signatures) only observe validated `Sort` types.
    let eff = workers.min(partials.len());
    if eff <= 1 || partials.len() < 16 {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_program_workers_with_budget(
                program.nodes.len(),
                program.decls.len(),
                1,
                session_budget_mib,
            ),
            None,
        );
        for &d in partials {
            checker.check_partial_type(d)?;
        }
        for &d in partials {
            checker.check_partial_body(d)?;
        }
        return Ok(partials.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(
            program,
            partials,
            prim,
            naturals,
            eff,
            session_budget_mib,
            |c, d| c.check_partial_type(d),
        )?;
        run_parallel_entries(
            program,
            partials,
            prim,
            naturals,
            eff,
            session_budget_mib,
            |c, d| c.check_partial_body(d),
        )?;
        Ok(partials.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

pub(crate) fn run_theorems(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    run_theorems_with_budget(program, entries, prim, naturals, workers, 0)
}

pub(crate) fn run_theorems_with_budget(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
) -> R<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(entries.len());
    if eff <= 1 || entries.len() < 8 {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_program_workers_with_budget(
                program.nodes.len(),
                program.decls.len(),
                1,
                session_budget_mib,
            ),
            None,
        );
        for &d in entries {
            checker.check_extra_theorem(d)?;
        }
        return Ok(entries.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(
            program,
            entries,
            prim,
            naturals,
            eff,
            session_budget_mib,
            |c, d| c.check_extra_theorem(d),
        )?;
        Ok(entries.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Reusable per-worker `Heap` + `ComputeScratch` slot owned by `V2Session` across waves.
pub(crate) struct WorkerSlot {
    pub(crate) heap: Option<Heap>,
    pub(crate) compute: Option<ComputeScratch>,
    pub(crate) dirty: bool,
}

impl WorkerSlot {
    pub(crate) fn new() -> Self {
        Self {
            heap: None,
            compute: None,
            dirty: false,
        }
    }

    pub(crate) fn take_clean(&mut self) -> (Heap, Option<ComputeScratch>) {
        let mut heap = self.heap.take().unwrap_or_default();
        let mut compute = self.compute.take();
        if self.dirty {
            heap.clear_for_reuse();
            if let Some(c) = compute.as_mut() {
                c.clear_for_new_program();
            }
            self.dirty = false;
        }
        (heap, compute)
    }

    pub(crate) fn put_back(&mut self, heap: Heap, compute: Option<ComputeScratch>, dirty: bool) {
        self.heap = Some(heap);
        self.compute = compute;
        self.dirty = dirty;
    }
}

/// Execute a scoped pool of worker threads with an 8 MiB stack per worker,
/// unified spawn-error / barrier-abort / cooperative-cancel handling, deterministic
/// earliest-error aggregation, and panic detection.
#[cfg(feature = "native-io")]
fn run_scoped_workers<W, F>(
    name_prefix: &str,
    workers: W,
    abort_barrier: Option<&PhaseBarrier>,
    abort_cancels: &[&AtomicU32],
    work: F,
) -> R<usize>
where
    W: ExactSizeIterator,
    W::Item: Send,
    F: Fn(usize, W::Item) -> (usize, Option<(u32, V2Error)>) + Sync,
{
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let work = &work;
    std::thread::scope(|scope| {
        let mut spawn_guard = WorkerAbortGuard {
            barrier: abort_barrier,
            cancels: abort_cancels,
            armed: true,
        };
        let mut joins = Vec::with_capacity(workers.len());
        for (worker_id, item) in workers.enumerate() {
            let join = std::thread::Builder::new()
                .name(format!("{name_prefix}-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || {
                    let mut worker_guard = WorkerAbortGuard {
                        barrier: abort_barrier,
                        cancels: abort_cancels,
                        armed: true,
                    };
                    let out = work(worker_id, item);
                    worker_guard.armed = false;
                    out
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }
        spawn_guard.armed = false;

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut total_checked = 0usize;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok((n, err_opt)) => {
                    total_checked += n;
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        Ok(total_checked)
    })
}

pub(crate) fn run_durable_wave_with_slots(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    partials: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    slots: &mut [WorkerSlot],
    workers: usize,
) -> R<usize> {
    let has_partials = program.first_decline.is_none() && !partials.is_empty();
    if groups.is_empty() && !has_partials {
        return Ok(0);
    }
    let max_work = groups
        .len()
        .max(if has_partials { partials.len() } else { 0 });
    let eff = workers.min(max_work).min(slots.len()).max(1);
    if eff <= 1 {
        let (heap, compute) = slots[0].take_clean();
        let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);
        let res = (|| -> R<usize> {
            let mut checked = 0usize;
            for &g in groups {
                checked += checker.check_group(g)?;
            }
            if has_partials {
                for &d in partials {
                    checker.check_partial_type(d)?;
                }
                for &d in partials {
                    checker.check_partial_body(d)?;
                }
                // Phase 2b ran with `allow_partials = true`; clear cached partial
                // constants before subsequent logical theorem verification.
                checker.h.clear();
                if let Some(c) = checker.compute.as_mut() {
                    c.clear_for_new_program();
                }
                checked += partials.len();
            }
            Ok(checked)
        })();
        slots[0].put_back(checker.h, checker.compute, res.is_err());
        return res;
    }

    #[cfg(feature = "native-io")]
    {
        let has_groups = !groups.is_empty();
        let plan = LocalityChunkPlan::build(program, groups, eff);
        let outlier_next = AtomicUsize::new(0);
        let g_earliest_err = AtomicU32::new(u32::MAX);

        let p2a_next = AtomicUsize::new(0);
        let p2a_earliest_err = AtomicU32::new(u32::MAX);
        let p2b_next = AtomicUsize::new(0);
        let p2b_earliest_err = AtomicU32::new(u32::MAX);

        let barrier = PhaseBarrier::new(eff);
        let cancel_phases: [&AtomicU32; 3] =
            [&g_earliest_err, &p2a_earliest_err, &p2b_earliest_err];
        let res = run_scoped_workers(
            "kernel-v2-w",
            slots[..eff].iter_mut(),
            Some(&barrier),
            &cancel_phases,
            |worker_id, slot| {
                let (heap, compute) = slot.take_clean();
                let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);

                let (checked_g, err_g) = if has_groups {
                    run_locality_worker(
                        &mut checker,
                        groups,
                        &plan,
                        worker_id,
                        &outlier_next,
                        &g_earliest_err,
                    )
                } else {
                    (0, None)
                };
                if !has_partials {
                    let dirty =
                        err_g.is_some() || g_earliest_err.load(Ordering::Acquire) != u32::MAX;
                    slot.put_back(checker.h, checker.compute, dirty);
                    return (checked_g, err_g);
                }
                if has_groups {
                    if !barrier.wait() {
                        slot.put_back(checker.h, checker.compute, true);
                        return (checked_g, err_g);
                    }
                    if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                        slot.put_back(checker.h, checker.compute, true);
                        return (checked_g, err_g);
                    }
                }

                let err_2a = run_tapered_entries_worker(
                    &mut checker,
                    partials,
                    eff,
                    &p2a_next,
                    &p2a_earliest_err,
                    &|c, d| c.check_partial_type(d),
                );
                if !barrier.wait() {
                    slot.put_back(checker.h, checker.compute, true);
                    return (checked_g, err_2a);
                }
                if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                    slot.put_back(checker.h, checker.compute, true);
                    return (checked_g, err_2a);
                }

                let err_2b = run_tapered_entries_worker(
                    &mut checker,
                    partials,
                    eff,
                    &p2b_next,
                    &p2b_earliest_err,
                    &|c, d| c.check_partial_body(d),
                );
                // Phase 2b ran with `allow_partials = true`; clear cached partial
                // constants before subsequent logical theorem verification.
                checker.h.clear();
                if let Some(c) = checker.compute.as_mut() {
                    c.clear_for_new_program();
                }
                let dirty =
                    err_2b.is_some() || p2b_earliest_err.load(Ordering::Acquire) != u32::MAX;
                slot.put_back(checker.h, checker.compute, dirty);
                (checked_g, err_2b)
            },
        );
        let mut total_checked = match res {
            Ok(n) => n,
            Err(e) => {
                for s in &mut slots[..eff] {
                    s.dirty = true;
                }
                return Err(e);
            }
        };
        if has_partials {
            total_checked += partials.len();
        }
        Ok(total_checked)
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Run wave theorem verification using warm durable worker slots, then clear every used
/// worker slot in parallel right before returning so zero ephemeral `ExprId`s survive
/// `OwnedProgram::rollback_ephemeral` and peak RSS drops immediately.
pub(crate) fn run_theorems_with_slots(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    slots: &mut [WorkerSlot],
    workers: usize,
) -> R<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let eff = if entries.len() < 8 {
        1
    } else {
        workers.min(entries.len()).min(slots.len()).max(1)
    };
    for slot in &mut slots[eff..] {
        slot.compute = None;
    }
    if eff <= 1 {
        let (heap, compute) = slots[0].take_clean();
        let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);
        let res = (|| -> R<usize> {
            for &d in entries {
                checker.check_extra_theorem(d)?;
            }
            Ok(entries.len())
        })();
        if res.is_ok() {
            checker.h.clear_for_wave_reuse();
        } else {
            checker.h.clear_for_reuse();
        }
        if let Some(c) = checker.compute.as_mut() {
            c.clear_for_new_program();
        }
        slots[0].put_back(checker.h, checker.compute, res.is_err());
        return res;
    }

    #[cfg(feature = "native-io")]
    {
        let next = AtomicUsize::new(0);
        let earliest_err = AtomicU32::new(u32::MAX);
        let res = run_scoped_workers(
            "kernel-v2-t",
            slots[..eff].iter_mut(),
            None,
            &[&earliest_err],
            |_worker_id, slot| {
                let (heap, compute) = slot.take_clean();
                let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);
                let err_opt = run_tapered_entries_worker(
                    &mut checker,
                    entries,
                    eff,
                    &next,
                    &earliest_err,
                    &|c, d| c.check_extra_theorem(d),
                );
                let any_err = err_opt.is_some() || earliest_err.load(Ordering::Acquire) != u32::MAX;
                if !any_err {
                    checker.h.clear_for_wave_reuse();
                } else {
                    checker.h.clear_for_reuse();
                }
                if let Some(c) = checker.compute.as_mut() {
                    c.clear_for_new_program();
                }
                slot.put_back(checker.h, checker.compute, any_err);
                (0, err_opt)
            },
        );
        if let Err(e) = res {
            for s in &mut slots[..eff] {
                s.dirty = true;
            }
            return Err(e);
        }
        Ok(entries.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Verify an immutable `GlobalArena` using the unified single-value-domain `kernel_v2`.
/// One-shot arena verification that immediately releases `GlobalArena::expr_hot` and expression
/// lookup tables right after lowering into compact 8-byte `SrcExpr` tables, cutting peak
/// expression residency during checking from ~28 B/expr down to ~10 B/expr (`SrcExpr` + `uses`).
pub fn check_arena_v2_consuming(
    arena: &mut GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    check_arena_v2_consuming_with_post_check(arena, config, |_| Ok(()))
}

/// Like [`check_arena_v2_consuming`], additionally running a zero-copy read-only `post_check`
/// over the live [`crate::audit_support::AuditProgramView`] **strictly after** kernel verification
/// returns `Accepted` and `first_decline.is_none()`.
pub fn check_arena_v2_consuming_with_post_check(
    arena: &mut GlobalArena,
    config: CheckConfig,
    post_check: impl FnOnce(
        &crate::audit_support::AuditProgramView<'_>,
    ) -> Result<(), crate::types::KernelError>,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena_consuming(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };

    let outcome = {
        let program = owned.view(arena);
        stats.unsafe_skipped = program.unsafe_skipped;
        stats.trust_axioms = program.trust_axioms;
        stats.inductive_blocks = program.inductive_block_count;
        stats.dag_time = setup_start.elapsed();

        let check_start = Timer::now();
        let prim = Primitives::new(&program);
        let naturals = SharedNaturals::default();

        let checked_res: R<usize> = run_program_phases(
            &program,
            &prim,
            &naturals,
            workers,
            config.session_budget_mib,
        );

        stats.check_time = check_start.elapsed();
        match checked_res {
            Ok(checked) => {
                stats.safe_checked = checked;
                if let Some(decline_name) = program.first_decline {
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    ))
                } else {
                    let audit_view = crate::audit_support::AuditProgramView::new(&program);
                    if let Err(err) = post_check(&audit_view) {
                        KernelOutcome::Rejected(err)
                    } else {
                        KernelOutcome::Accepted
                    }
                }
            }
            Err(e) => e.into_outcome(),
        }
    };
    arena.release_expr_hot_and_tables();
    (outcome, stats)
}

/// Execute verification phases strictly for declarations whose `NameId` is present in
/// `only_check_names`, while exposing the full `ProgramView` (`0..limit`) and certified
/// `Primitives` for every checked declaration. Delegates to [`run_program_phases`] when
/// every group, partial, and extra theorem is selected.
pub(crate) fn run_program_subset_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
    only_check_names: &rustc_hash::FxHashSet<NameId>,
) -> R<usize> {
    if only_check_names.is_empty() {
        return Ok(0);
    }
    let dirty_groups: Vec<source::Group> = program
        .groups
        .iter()
        .copied()
        .filter(|g| {
            (g.first as usize..g.end as usize)
                .any(|i| only_check_names.contains(&NameId(program.decls[i].name)))
        })
        .collect();
    let dirty_partials: Vec<DeclEntry> = if program.first_decline.is_none() {
        program
            .compiler_partials
            .iter()
            .copied()
            .filter(|d| only_check_names.contains(&NameId(d.name)))
            .collect()
    } else {
        Vec::new()
    };
    let dirty_extras: Vec<DeclEntry> = if program.first_decline.is_none() {
        program
            .extra_theorems
            .iter()
            .copied()
            .filter(|d| only_check_names.contains(&NameId(d.name)))
            .collect()
    } else {
        Vec::new()
    };
    if dirty_groups.len() == program.groups.len()
        && dirty_partials.len() == program.compiler_partials.len()
        && dirty_extras.len() == program.extra_theorems.len()
    {
        return run_program_phases(program, prim, naturals, workers, session_budget_mib);
    }
    let mut checked = 0usize;
    checked += run_groups_with_budget(
        program,
        &dirty_groups,
        prim,
        naturals,
        workers,
        session_budget_mib,
    )?;
    checked += run_compiler_partials_with_budget(
        program,
        &dirty_partials,
        prim,
        naturals,
        workers,
        session_budget_mib,
    )?;
    checked += run_theorems_with_budget(
        program,
        &dirty_extras,
        prim,
        naturals,
        workers,
        session_budget_mib,
    )?;
    Ok(checked)
}

/// Consuming incremental verification: builds the full `ProgramView` and certified `Primitives`
/// over all declarations in `arena`, checks `first_decline` over the entire environment, and
/// type-checks strictly the declarations whose `NameId` is in `only_check_names` (plus any
/// inductive block containing a selected member). Runs `post_check` strictly after `Accepted`
/// and `first_decline.is_none()`.
pub fn check_arena_v2_subset_consuming_with_post_check(
    arena: &mut GlobalArena,
    config: CheckConfig,
    only_check_names: &rustc_hash::FxHashSet<NameId>,
    post_check: impl FnOnce(
        &crate::audit_support::AuditProgramView<'_>,
    ) -> Result<(), crate::types::KernelError>,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena_consuming(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };

    let outcome = {
        let program = owned.view(arena);
        stats.unsafe_skipped = program.unsafe_skipped;
        stats.trust_axioms = program.trust_axioms;
        stats.inductive_blocks = program.inductive_block_count;
        stats.dag_time = setup_start.elapsed();

        let check_start = Timer::now();
        let prim = Primitives::new(&program);
        let naturals = SharedNaturals::default();

        let checked_res: R<usize> = run_program_subset_phases(
            &program,
            &prim,
            &naturals,
            workers,
            config.session_budget_mib,
            only_check_names,
        );

        stats.check_time = check_start.elapsed();
        match checked_res {
            Ok(checked) => {
                stats.safe_checked = checked;
                if let Some(decline_name) = program.first_decline {
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    ))
                } else {
                    let audit_view = crate::audit_support::AuditProgramView::new(&program);
                    if let Err(err) = post_check(&audit_view) {
                        KernelOutcome::Rejected(err)
                    } else {
                        KernelOutcome::Accepted
                    }
                }
            }
            Err(e) => e.into_outcome(),
        }
    };
    arena.release_expr_hot_and_tables();
    (outcome, stats)
}

/// Non-consuming twin of [`check_arena_v2_subset_consuming_with_post_check`] (retains `arena`
/// intact for callers writing `.flksnap` snapshots).
pub fn check_arena_v2_subset(
    arena: &GlobalArena,
    config: CheckConfig,
    only_check_names: &rustc_hash::FxHashSet<NameId>,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };
    if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
        if let Err(outcome) = check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems) {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
    }
    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_subset_phases(
        &program,
        &prim,
        &naturals,
        workers,
        config.session_budget_mib,
        only_check_names,
    );

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = program.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

pub fn check_arena_v2(arena: &GlobalArena, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };
    if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
        if let Err(outcome) = check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems) {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
    }
    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(
        &program,
        &prim,
        &naturals,
        workers,
        config.session_budget_mib,
    );

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = program.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

/// Execute all verification phases (`groups`, `compiler_partials` Pass 2a + 2b, and
/// `extra_theorems`) inside a single scoped worker pool so `Check` + `Heap` + `ComputeScratch`
/// persist across phases without repeated OS thread spawn/teardown overhead.
pub(crate) fn run_program_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
) -> R<usize> {
    let has_partials = program.first_decline.is_none() && !program.compiler_partials.is_empty();
    let has_extras = program.first_decline.is_none() && !program.extra_theorems.is_empty();
    let max_work = program
        .groups
        .len()
        .max(if has_partials {
            program.compiler_partials.len()
        } else {
            0
        })
        .max(if has_extras {
            program.extra_theorems.len()
        } else {
            0
        });
    if max_work == 0 {
        return Ok(0);
    }
    let eff = workers.min(max_work);
    if eff > 1 {
        program.code_store.enable_sharing();
    }
    if eff <= 1 {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_program_workers_with_budget(
                program.nodes.len(),
                program.decls.len(),
                1,
                session_budget_mib,
            ),
            None,
        );
        let mut checked = 0usize;
        if let Some((order, _pin_end)) = try_related_order(program, &program.groups, prim) {
            let mut ok = true;
            for &gi in &order {
                match checker.check_group(program.groups[gi]) {
                    Ok(n) => checked += n,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                // Fall back to strict file order on any error to preserve deterministic
                // earliest-declaration reporting and avoid out-of-order error masking.
                checker.h.clear();
                checked = 0;
                for &g in program.groups.iter() {
                    checked += checker.check_group(g)?;
                }
            }
        } else {
            for &g in program.groups.iter() {
                checked += checker.check_group(g)?;
            }
        }
        if has_partials {
            for &d in program.compiler_partials.iter() {
                checker.check_partial_type(d)?;
            }
            for &d in program.compiler_partials.iter() {
                checker.check_partial_body(d)?;
            }
            checked += program.compiler_partials.len();
            if has_extras {
                // Phase 2a/2b ran with `allow_partials = true`; clear cached partial
                // constants before checking logical `extra_theorems`.
                checker.h.clear();
            }
        }
        if has_extras {
            for &d in program.extra_theorems.iter() {
                checker.check_extra_theorem(d)?;
            }
            checked += program.extra_theorems.len();
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_program_phases(
            program,
            prim,
            naturals,
            eff,
            session_budget_mib,
            has_partials,
            has_extras,
        )
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

#[cfg(feature = "native-io")]
struct PhaseBarrierState {
    generation: usize,
    arrived: usize,
    aborted: bool,
}

/// Abortable reusable barrier so spawn errors or panics can never deadlock waiting workers.
#[cfg(feature = "native-io")]
pub(crate) struct PhaseBarrier {
    total: usize,
    state: Mutex<PhaseBarrierState>,
    cv: Condvar,
}

#[cfg(feature = "native-io")]
impl PhaseBarrier {
    pub(crate) fn new(total: usize) -> Self {
        Self {
            total,
            state: Mutex::new(PhaseBarrierState {
                generation: 0,
                arrived: 0,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn wait(&self) -> bool {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if s.aborted {
            return false;
        }
        let generation = s.generation;
        s.arrived += 1;
        if s.arrived == self.total {
            s.arrived = 0;
            s.generation = generation.wrapping_add(1);
            self.cv.notify_all();
            return true;
        }
        while s.generation == generation && !s.aborted {
            s = match self.cv.wait(s) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        !s.aborted
    }

    pub(crate) fn abort(&self) {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        s.aborted = true;
        self.cv.notify_all();
    }
}

#[cfg(feature = "native-io")]
struct WorkerAbortGuard<'a> {
    barrier: Option<&'a PhaseBarrier>,
    cancels: &'a [&'a AtomicU32],
    armed: bool,
}

#[cfg(feature = "native-io")]
impl Drop for WorkerAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            for c in self.cancels {
                c.store(0, Ordering::Release);
            }
            if let Some(barrier) = self.barrier {
                barrier.abort();
            }
        }
    }
}

/// Additional kernel-synthesized / implicitly-inspected builtin paths not covered by
/// `Primitives::tracks_synthesized_pin_name`.
///
/// Paths that can only be invoked when explicitly named in an expression (`Nat.div.go`,
/// `Nat.modCore`, `Nat.bitwise`, `Acc`, `PSigma`, `ByteArray.getAsNat!`, `List.getLast`, etc.)
/// are excluded because `verify_no_forward_refs` guarantees no earlier group can reach them
/// and all `ComputeScratch` / `nat_sub_pred_cache` caches enforce `min_limit`.
const EXTRA_PINNED_PATHS: &[&[&str]] = &[
    &["Eq"],
    &["Bool", "rec"],
    &["BitVec"],
    &["BitVec", "ofFin"],
    &["UInt8", "ofBitVec"],
    &["ByteArray", "mk"],
    &["ByteArray", "data"],
    &["outParam"],
    &["semiOutParam"],
    &["optParam"],
    &["autoParam"],
];

/// Compute the smallest group index `pin_end <= groups.len()` strictly after every
/// kernel-synthesized literal/quotient/type-annotation builtin so every group `g >= pin_end`
/// observes identical implicit builtin visibility under `AnyPlace` scheduling.
fn compute_pin_end(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
) -> usize {
    let mut extra = [0u32; EXTRA_PINNED_PATHS.len()];
    let mut extra_len = 0usize;
    for path in EXTRA_PINNED_PATHS {
        if let Some(n) = program.lookup_path(path) {
            if n != 0 {
                extra[extra_len] = n;
                extra_len += 1;
            }
        }
    }
    let extra = &extra[..extra_len];
    let mut pin_end = 0usize;
    let utf8_valid_after = prim.utf8_encode_valid_after;
    for (gi, &g) in groups.iter().enumerate() {
        if utf8_valid_after != u32::MAX && g.first <= utf8_valid_after {
            pin_end = pin_end.max(gi + 1);
            continue;
        }
        for ix in g.first..g.end {
            let d = program.decls[ix as usize];
            let tracked =
                prim.tracks_synthesized_pin_name(d.name, matches!(d.kind, DeclKind::Ctor(_)));
            if matches!(d.kind, DeclKind::Quot(_)) || tracked || extra.contains(&d.name) {
                pin_end = gi + 1;
                break;
            }
        }
    }
    pin_end
}

/// Verify in O(nodes + groups) with zero heap allocation that:
/// 1. Every expression node in `0..=last_used` is topologically ordered (`child < id`).
/// 2. Every `TAG_CONST` and `TAG_PROJ` reachable by every safe group `g` refers strictly to
///    an earlier safe declaration (`by_name[n] < allowed_limit`), with zero forward or
///    unknown/partial references.
///
/// When true, any group `g >= pin_end` may be checked in arbitrary order without clearing
/// `Heap` between declarations (`AnyPlace` soundness theorem).
fn verify_no_forward_refs(program: &ProgramView<'_>, groups: &[source::Group]) -> bool {
    if let Some(cached) = program.no_forward_refs {
        return cached;
    }
    let nodes = program.nodes;
    let by_name = program.by_name;
    let lets = &program.lets;
    let projs = &program.projs;
    let n_nodes = nodes.len();
    let mut seen = 0usize;
    let mut latest_decl: i64 = -1;

    let advance_to = |last_e: u32, seen: &mut usize, latest_decl: &mut i64| -> bool {
        let target = (last_e as usize).saturating_add(1);
        if target > n_nodes {
            return false;
        }
        while *seen < target {
            let id = *seen;
            let node = nodes[id];
            match node.tag() {
                TAG_APP | TAG_LAM | TAG_PI => {
                    if (node.a() as usize) >= id || (node.b() as usize) >= id {
                        return false;
                    }
                }
                TAG_LET => {
                    let Some(&(ty_e, val_e)) = lets.get(node.a() as usize) else {
                        return false;
                    };
                    if (ty_e as usize) >= id || (val_e as usize) >= id || (node.b() as usize) >= id
                    {
                        return false;
                    }
                }
                TAG_CONST => {
                    let Some(&ix) = by_name.get(node.a() as usize) else {
                        return false;
                    };
                    if ix >= PARTIAL_BIT {
                        return false;
                    }
                    let ix_i64 = ix as i64;
                    if ix_i64 > *latest_decl {
                        *latest_decl = ix_i64;
                    }
                }
                TAG_PROJ => {
                    if (node.b() as usize) >= id {
                        return false;
                    }
                    let Some(&(sname, _)) = projs.get(node.a() as usize) else {
                        return false;
                    };
                    let Some(&ix) = by_name.get(sname as usize) else {
                        return false;
                    };
                    if ix >= PARTIAL_BIT {
                        return false;
                    }
                    let ix_i64 = ix as i64;
                    if ix_i64 > *latest_decl {
                        *latest_decl = ix_i64;
                    }
                }
                _ => {}
            }
            *seen += 1;
        }
        true
    };

    for &g in groups {
        let first = program.decls[g.first as usize];
        match first.kind {
            DeclKind::Ind(_) => {
                let mut ind_end = g.first;
                while ind_end < g.end
                    && matches!(program.decls[ind_end as usize].kind, DeclKind::Ind(_))
                {
                    ind_end += 1;
                }
                let mut ctor_end = ind_end;
                while ctor_end < g.end
                    && matches!(program.decls[ctor_end as usize].kind, DeclKind::Ctor(_))
                {
                    ctor_end += 1;
                }
                let mut last_ind = 0u32;
                for ix in g.first..ind_end {
                    last_ind = last_ind.max(program.decls[ix as usize].ty);
                }
                if ind_end > g.first {
                    if !advance_to(last_ind, &mut seen, &mut latest_decl) {
                        return false;
                    }
                    if latest_decl >= g.first as i64 {
                        return false;
                    }
                }
                if ctor_end > ind_end {
                    let mut last_ctor = last_ind;
                    for ix in ind_end..ctor_end {
                        last_ctor = last_ctor.max(program.decls[ix as usize].ty);
                    }
                    if !advance_to(last_ctor, &mut seen, &mut latest_decl) {
                        return false;
                    }
                    if latest_decl >= ind_end as i64 {
                        return false;
                    }
                }
                if g.end > ctor_end {
                    let mut last_rec = 0u32;
                    for ix in ctor_end..g.end {
                        let d = program.decls[ix as usize];
                        last_rec = last_rec.max(d.ty);
                        if let DeclKind::Rec(r_idx) = d.kind {
                            for rule in program.recs[r_idx as usize].rules.iter() {
                                last_rec = last_rec.max(rule.rhs);
                            }
                        }
                    }
                    if !advance_to(last_rec, &mut seen, &mut latest_decl) {
                        return false;
                    }
                    if latest_decl >= g.end as i64 {
                        return false;
                    }
                }
            }
            DeclKind::Def { rhs, .. } | DeclKind::Thm(rhs) | DeclKind::Opaque(rhs) => {
                let last = first.ty.max(rhs);
                if !advance_to(last, &mut seen, &mut latest_decl) {
                    return false;
                }
                if latest_decl >= g.first as i64 {
                    return false;
                }
            }
            DeclKind::Axiom | DeclKind::Quot(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => {
                if !advance_to(first.ty, &mut seen, &mut latest_decl) {
                    return false;
                }
                if latest_decl >= g.first as i64 {
                    return false;
                }
            }
        }
    }
    true
}

/// Stable counting-sort grouping of `holder[first..]` by nonzero `keys[gi]`, keeping
/// relative order inside each group, visiting groups in order of first mention, and
/// placing unkeyed (`key == 0`) groups last in their existing order.
fn group_instances(holder: &mut [usize], first: usize, keys: &[u32]) {
    const KEYS: usize = 1 << 20;
    let tail = holder.len().saturating_sub(first);
    if tail <= 1 {
        return;
    }
    let mut groups = vec![0u32; KEYS];
    let mut group_of = vec![0u32; tail];
    let mut next = vec![0usize; tail.min(KEYS) + 1];
    let mut used = 0usize;
    for (off, &gi) in holder[first..].iter().enumerate() {
        let key = keys[gi] as usize;
        if key == 0 || key >= KEYS {
            continue;
        }
        let g = &mut groups[key];
        if *g == 0 {
            used += 1;
            *g = used as u32;
        }
        let gid = *g;
        group_of[off] = gid;
        next[(gid - 1) as usize] += 1;
    }
    if used == 0 {
        return;
    }
    let mut start = first;
    for slot in &mut next[..used] {
        let c = *slot;
        *slot = start;
        start += c;
    }
    let mut ordered = vec![0usize; tail];
    for (off, &gi) in holder[first..].iter().enumerate() {
        let gid = group_of[off];
        let dest = if gid == 0 {
            let p = start;
            start += 1;
            p
        } else {
            let slot = &mut next[(gid - 1) as usize];
            let p = *slot;
            *slot = p + 1;
            p
        };
        ordered[dest - first] = gi;
    }
    holder[first..].copy_from_slice(&ordered);
}

/// Build a `RelatedOrder` permutation (`Name-Tree DFS + First-Instance Grouping`) for
/// `groups[pin_end..]` when `verify_no_forward_refs` succeeds.
/// Returns `Some((order, pin_end))` where `order[0..pin_end] = 0..pin_end`.
fn try_related_order(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
) -> Option<(Vec<usize>, usize)> {
    const KEYS_MASK: u32 = (1 << 20) - 1;
    let n = groups.len();
    if n < 1_024 {
        return None;
    }
    let pin_end = compute_pin_end(program, groups, prim);
    let tail = n.saturating_sub(pin_end);
    if tail < 512 {
        return None;
    }
    if !verify_no_forward_refs(program, groups) {
        return None;
    }

    let names = match program.cold {
        source::ColdNames::Arena(a) => &a.names,
        source::ColdNames::Direct(d) => &d.names,
    };
    let table = names.len();
    if table <= 1 {
        return None;
    }

    // Pass 1: count subtree sizes over the full hierarchical `CompactNames` tree.
    let mut next = vec![0u32; table];
    for &g in &groups[pin_end..] {
        let nm = program.decls[g.first as usize].name as usize;
        if nm >= table {
            return None;
        }
        next[nm] += 1;
    }
    for nm in (1..table).rev() {
        let c = next[nm];
        if c != 0 {
            let p = names.parent_of(NameId(nm as u32))?.0 as usize;
            if p >= nm {
                return None;
            }
            next[p] += c;
        }
    }
    // Pass 2: assign each subtree its contiguous DFS range in `0..tail`.
    next[0] = 0;
    for nm in 1..table {
        let size = next[nm];
        if size == 0 {
            continue;
        }
        let p = names.parent_of(NameId(nm as u32))?.0 as usize;
        let place = next[p];
        next[nm] = place;
        next[p] = place + size;
    }
    let mut at = vec![0u32; tail];
    for (gi, &g) in groups.iter().enumerate().skip(pin_end) {
        let nm = program.decls[g.first as usize].name as usize;
        let place = next[nm] as usize;
        if place >= tail || at[place] != 0 {
            return None;
        }
        at[place] = (gi + 1) as u32;
    }
    let mut holder = Vec::with_capacity(n);
    for gi in 0..pin_end {
        holder.push(gi);
    }
    for one in at {
        if one == 0 {
            return None;
        }
        holder.push((one - 1) as usize);
    }

    // Pass 3: extract first non-Prop structure/typeclass binder `(head, domain)` keys
    // and stably group by `domain` then `head`.
    let nodes = program.nodes;
    let by_name = program.by_name;
    let mut keys = vec![0u32; n];
    let mut domains = vec![0u32; n];
    let mut visits = nodes.len().max(65_536);
    for (gi, &g) in groups.iter().enumerate().skip(pin_end) {
        let mut cur = program.decls[g.first as usize].ty;
        while visits > 0 {
            visits -= 1;
            let Some(&binder) = nodes.get(cur as usize) else {
                break;
            };
            if binder.tag() != TAG_PI {
                break;
            }
            let dom = binder.a();
            let mut h_e = dom;
            let mut hops = 0u32;
            while hops < 16 {
                let Some(&hn) = nodes.get(h_e as usize) else {
                    break;
                };
                if hn.tag() == TAG_APP {
                    h_e = hn.a();
                    hops += 1;
                } else {
                    if hn.tag() == TAG_CONST {
                        let cname = hn.a();
                        if let Some(&ix) = by_name.get(cname as usize) {
                            if ix < PARTIAL_BIT {
                                if let DeclKind::Ind(ind_idx) = program.decls[ix as usize].kind {
                                    let ind = &program.inds[ind_idx as usize];
                                    if ind.ctors.len() == 1
                                        && ind.all.len() == 1
                                        && ind.indices == 0
                                        && !ind.rec
                                        && !ind.returns_prop
                                    {
                                        let dk = dom & KEYS_MASK;
                                        let hk = cname & KEYS_MASK;
                                        domains[gi] = if dk == 0 { 1 } else { dk };
                                        keys[gi] = if hk == 0 { 1 } else { hk };
                                        cur = u32::MAX;
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
            if cur == u32::MAX {
                break;
            }
            cur = binder.b();
        }
    }
    group_instances(&mut holder, pin_end, &domains);
    group_instances(&mut holder, pin_end, &keys);
    Some((holder, pin_end))
}

#[cfg(feature = "native-io")]
#[derive(Clone, Copy, Default)]
struct HeavyProofHeads {
    eq_refl: Option<u32>,
    of_decide: Option<u32>,
    decide: Option<u32>,
    bv_verify: Option<u32>,
}

#[cfg(feature = "native-io")]
#[derive(Clone, Copy)]
enum OutlierKind {
    None,
    ComputeProof,
    SmallCorpusRefl,
}

#[cfg(feature = "native-io")]
impl HeavyProofHeads {
    fn from_program(program: &ProgramView<'_>) -> Self {
        Self {
            eq_refl: program.well_known.eq_refl.map(|n| n.0),
            of_decide: program.lookup_path(&["of_decide_eq_true"]),
            decide: program.lookup_path(&["Decidable", "decide"]),
            bv_verify: program.lookup_path(&[
                "Std",
                "Tactic",
                "BVDecide",
                "Reflect",
                "Bool",
                "verifyCert",
            ]),
        }
    }

    #[inline]
    fn classify_proof(
        &self,
        program: &ProgramView<'_>,
        ty: E,
        mut rhs: E,
        delta_e: u64,
    ) -> OutlierKind {
        if self.eq_refl.is_none()
            && self.of_decide.is_none()
            && self.decide.is_none()
            && self.bv_verify.is_none()
        {
            return OutlierKind::None;
        }
        // Peel up to 8 outer lambdas, then up to 8 app spines to inspect the proof root head.
        let mut n_lams = 0u32;
        for _ in 0..8 {
            let n = program.expr(rhs);
            if n.tag() == TAG_LAM {
                rhs = n.b();
                n_lams += 1;
            } else {
                break;
            }
        }
        let mut cur = rhs;
        for _ in 0..8 {
            let n = program.expr(cur);
            match n.tag() {
                TAG_APP => cur = n.a(),
                TAG_CONST => {
                    let k = Some(n.a());
                    if k == self.of_decide || k == self.decide || k == self.bv_verify {
                        return OutlierKind::ComputeProof;
                    }
                    if k == self.eq_refl && program.groups.len() < 16_384 {
                        // On small compute-heavy corpora (e.g. `reachability`, `magma-*`),
                        // non-syntactic `Eq.refl` proofs may trigger heavy WHNF computation.
                        let tn = program.expr(ty);
                        if tn.tag() == TAG_APP {
                            let lhs_app = program.expr(tn.a());
                            if lhs_app.tag() == TAG_APP && lhs_app.b() == tn.b() {
                                return OutlierKind::None;
                            }
                        }
                        if delta_e >= 128 || n_lams == 0 {
                            return OutlierKind::SmallCorpusRefl;
                        }
                    }
                    return OutlierKind::None;
                }
                _ => return OutlierKind::None,
            }
        }
        OutlierKind::None
    }
}

/// FNV-1a 64-bit hash of a namespace segment byte slice (pure-safe, deterministic, zero-alloc).
#[cfg(feature = "native-io")]
#[inline]
fn hash_seg(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Extract `(root_key, depth2_key, is_private_fallback)` from a group's leading declaration name
/// via `CompactNames` with zero heap allocation.
///
/// For Lean 4 private declarations `_private.<Module>.0.<PubRoot>.<PubSub>...`, locates the
/// numeric `0` separator and hashes `<PubRoot>` / `<PubRoot>.<PubSub>` identically to public
/// declarations so private helper lemmas (`_proof_*`, `_simp_*`, `match_*`) cluster directly
/// with their public namespace family!
#[cfg(feature = "native-io")]
#[inline]
fn group_name_tree_keys(program: &ProgramView<'_>, g: source::Group) -> (u64, u64, bool) {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    let names = match program.cold {
        source::ColdNames::Arena(a) => &a.names,
        source::ColdNames::Direct(d) => &d.names,
    };
    let leaf = program.decls[g.first as usize].name;
    let mut chain = [0u32; 32];
    let mut len = 0usize;
    let mut cur = leaf;
    while cur != 0 && len < chain.len() {
        chain[len] = cur;
        len += 1;
        match names.parent_of(crate::types::NameId(cur)) {
            Some(p) => cur = p.0,
            None => break,
        }
    }
    if len == 0 {
        return (0, 0, false);
    }
    let top = chain[len - 1];
    let top_bytes = names.str_seg_bytes(top).map(|(_, seg)| seg);
    if top_bytes == Some(b"_private") {
        // Locate the `0` (Num) separator (`str_seg_bytes == None`) in `_private.<Mod>.0.<Pub...>`.
        for i in (1..len).rev() {
            if names.str_seg_bytes(chain[i]).is_none() {
                let pub_root = chain[i - 1];
                let Some((_, r_bytes)) = names.str_seg_bytes(pub_root) else {
                    break;
                };
                let rk = hash_seg(FNV_OFFSET, r_bytes);
                let n2k = if i >= 2 {
                    if let Some((_, s2_bytes)) = names.str_seg_bytes(chain[i - 2]) {
                        hash_seg(hash_seg(rk, b"."), s2_bytes)
                    } else {
                        rk
                    }
                } else {
                    rk
                };
                return (rk, n2k, false);
            }
        }
        return (0, 0, true);
    }
    let rk = match top_bytes {
        Some(b) => hash_seg(FNV_OFFSET, b),
        None => u64::from(top),
    };
    let n2k = if len >= 2 {
        match names.str_seg_bytes(chain[len - 2]) {
            Some((_, s2)) => hash_seg(hash_seg(rk, b"."), s2),
            None => rk,
        }
    } else {
        rk
    };
    (rk, n2k, false)
}

/// O(1)-amortized static cost estimate for a verification group (inductive block or decl).
#[cfg(feature = "native-io")]
fn estimate_group_weight(
    program: &ProgramView<'_>,
    g: source::Group,
    prev_max_e: &mut u32,
    heavy_heads: &HeavyProofHeads,
) -> (u64, Option<u64>) {
    let span = (g.end - g.first) as u64;
    let first = program.decls[g.first as usize];
    let mut cur_max_e = first.ty;
    let mut bonus = 1u64;
    let mut thm_rhs: Option<E> = None;
    match first.kind {
        DeclKind::Def { rhs, height, .. } => {
            cur_max_e = cur_max_e.max(rhs);
            bonus = (height as u64).saturating_mul(32).saturating_add(4);
        }
        DeclKind::Thm(rhs) | DeclKind::Opaque(rhs) => {
            cur_max_e = cur_max_e.max(rhs);
            thm_rhs = Some(rhs);
        }
        DeclKind::Ind(ind_idx) => {
            for ix in (g.first + 1)..g.end {
                let d = program.decls[ix as usize];
                cur_max_e = cur_max_e.max(d.ty);
                if let DeclKind::Rec(rec_idx) = d.kind {
                    for rule in program.recs[rec_idx as usize].rules.iter() {
                        cur_max_e = cur_max_e.max(rule.rhs);
                    }
                }
            }
            let ind = &program.inds[ind_idx as usize];
            bonus = 256u64
                .saturating_add(span.saturating_mul(128))
                .saturating_add(
                    ((ind.ctors.len() as u64) + (ind.params as u64) + (ind.indices as u64))
                        .saturating_mul(32),
                )
                .saturating_add((ind.nested as u64).saturating_mul(128));
        }
        DeclKind::Axiom | DeclKind::Quot(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => {}
    }
    let delta_e = cur_max_e.saturating_sub(*prev_max_e) as u64;
    *prev_max_e = (*prev_max_e).max(cur_max_e);
    let mut outlier_score = if delta_e >= 65_536 {
        Some(delta_e)
    } else {
        None
    };
    if let Some(rhs) = thm_rhs {
        match heavy_heads.classify_proof(program, first.ty, rhs, delta_e) {
            OutlierKind::ComputeProof => {
                bonus = 8192;
                outlier_score = Some(1_000_000_000u64.saturating_add(delta_e));
            }
            OutlierKind::SmallCorpusRefl => {
                bonus = 4096;
                outlier_score = Some(500_000_000u64.saturating_add(delta_e));
            }
            OutlierKind::None => {
                bonus = 4;
            }
        }
    }
    (delta_e.saturating_add(bonus), outlier_score)
}

#[cfg(feature = "native-io")]
#[repr(align(64))]
pub(crate) struct PartitionState {
    /// Lock-free packed `(head: u32) << 32 | (tail: u32)` range `[head, tail)` inside `plan.light`.
    bounds: AtomicU64,
}

#[cfg(feature = "native-io")]
impl PartitionState {
    #[inline]
    pub(crate) fn new(start: usize, end: usize) -> Self {
        let s = u32::try_from(start).expect("q2 partition start fits in u32");
        let e = u32::try_from(end).expect("q2 partition end fits in u32");
        Self {
            bounds: AtomicU64::new((u64::from(s) << 32) | u64::from(e)),
        }
    }

    #[inline(always)]
    fn unpack(raw: u64) -> (usize, usize) {
        ((raw >> 32) as usize, (raw as u32) as usize)
    }

    #[inline(always)]
    fn pack(head: usize, tail: usize) -> u64 {
        ((head as u64) << 32) | u64::from(tail as u32)
    }

    #[inline(always)]
    pub(crate) fn snapshot(&self) -> (usize, usize) {
        Self::unpack(self.bounds.load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn reset(&self, start: usize, end: usize) {
        self.bounds.store(Self::pack(start, end), Ordering::Release);
    }

    #[inline(always)]
    fn clear_empty(&self) {
        self.bounds.store(0, Ordering::Release);
    }

    /// Owner claims an ascending batch `[head, head + take)` from the front.
    #[inline]
    pub(crate) fn claim_front(&self, max_batch: usize) -> Option<(usize, usize)> {
        let mut cur = self.bounds.load(Ordering::Relaxed);
        loop {
            let (head, tail) = Self::unpack(cur);
            if head >= tail {
                return None;
            }
            let rem = tail - head;
            let take = (rem / 16).clamp(1, max_batch).min(rem);
            let next = Self::pack(head + take, tail);
            match self
                .bounds
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some((head, head + take)),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Idle thief splits and claims the upper contiguous half `[tail - take, tail)` from the
    /// busiest victim so the thief can drain its new sub-partition strictly ascending with
    /// O(log N) total `Heap::clear()` transitions instead of wiping `Heap` on every small steal.
    #[inline]
    pub(crate) fn steal_upper_half(&self) -> Option<(usize, usize)> {
        let mut cur = self.bounds.load(Ordering::Relaxed);
        loop {
            let (head, tail) = Self::unpack(cur);
            if head >= tail {
                return None;
            }
            let rem = tail - head;
            let take = rem.div_ceil(2);
            let next_tail = tail - take;
            let next = Self::pack(head, next_tail);
            match self
                .bounds
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some((next_tail, tail)),
                Err(actual) => cur = actual,
            }
        }
    }
}

/// Name-tree / neighboring-declaration locality partition plan:
/// - Groups declarations by hierarchical Name-Tree namespace (segment-hashed across both public
///   declarations and `_private.<Module>.0.<PubName>` helpers), automatically splitting dominant
///   top-level namespaces (> 50% of a worker's share) to depth 2 and packing cohesive namespace
///   families chronologically onto workers.
/// - Within every worker's partition (`ordered[start..end]`), group indices are **strictly
///   ascending** in `g.first`, eliminating intra-partition visibility-monotonicity `Heap::clear()`
///   wipes while keeping sibling lemmas, instances, and helpers co-located on one warm `Heap`.
/// - Dispatches dynamically tapered contiguous chunks (`claim_front`, up to 2,048 groups on
///   large corpora tapering smoothly down to 1 near the tail) plus forward-first upper-half
///   straggler work-stealing, with a tiny ascending-order extreme compute-outlier queue.
#[cfg(feature = "native-io")]
pub(crate) struct LocalityChunkPlan {
    pub(crate) outliers: Vec<usize>,
    pub(crate) ordered: Vec<usize>,
    pub(crate) active: Vec<PartitionState>,
    /// Unstarted whole-partition ranges dynamically claimed by workers finishing Phase A
    /// outliers (preserving whole-family Name-Tree locality when outlier proofs are skewed).
    pub(crate) pending_ranges: Vec<(usize, usize)>,
    pub(crate) next_unclaimed: AtomicUsize,
    /// Declaration index at or above which `AnyPlace` holds (zero `Heap::clear()` needed on
    /// non-monotonic `g.first`). `u32::MAX` disables `AnyPlace` (strict ascending mode).
    pub(crate) any_place_from_decl: u32,
}

#[cfg(feature = "native-io")]
impl LocalityChunkPlan {
    /// Partition `ordered` (ascending declaration order) into `workers` cohesive Name-Tree
    /// locality partitions, keeping every worker's assigned groups in **strictly ascending**
    /// `g.first` order so each worker owns entire namespace families (`List`, `BitVec`,
    /// `Std.DTreeMap`, `Lean.Grind`, `Mathlib.Algebra.*`, ...) with zero intra-partition
    /// visibility-monotonicity `Heap::clear()` wipes!
    fn build_name_tree_partitions(
        program: &ProgramView<'_>,
        groups: &[source::Group],
        ordered: &[usize],
        weights: Option<&[u64]>,
        workers: usize,
    ) -> (Vec<usize>, Vec<PartitionState>) {
        use rustc_hash::FxHashMap;

        let w_cnt = workers.max(1);
        let m = ordered.len();
        if m == 0 || w_cnt <= 1 || m < w_cnt.saturating_mul(16) {
            let mut parts = Vec::with_capacity(w_cnt);
            if m == 0 {
                for _ in 0..w_cnt {
                    parts.push(PartitionState::new(0, 0));
                }
            } else if w_cnt <= 1 || m < w_cnt {
                parts.push(PartitionState::new(0, m));
                for _ in 1..w_cnt {
                    parts.push(PartitionState::new(m, m));
                }
            } else {
                let mut start = 0usize;
                for w in 0..w_cnt {
                    let end = ((w + 1) * m) / w_cnt;
                    parts.push(PartitionState::new(start, end));
                    start = end;
                }
            }
            return (ordered.to_vec(), parts);
        }

        // Step 1: Extract segment-hashed `(root_key, ns2_key, is_private_fallback)` so public
        // declarations and `_private.<Module>.0.<PubName>` helpers share identical namespace keys.
        let mut keys: Vec<(u64, u64, bool)> = Vec::with_capacity(m);
        for &gi in ordered {
            keys.push(group_name_tree_keys(program, groups[gi]));
        }
        let mut next_public: Option<(u64, u64)> = None;
        for k in keys.iter_mut().rev() {
            if k.2 {
                if let Some((r, n2)) = next_public {
                    k.0 = r;
                    k.1 = n2;
                }
            } else {
                next_public = Some((k.0, k.1));
            }
        }

        // Step 2: Accumulate weight & count per top-1 namespace root.
        let mut root_stats: FxHashMap<u64, (u128, usize)> = FxHashMap::default();
        let mut total_w: u128 = 0;
        for (i, &(r, _, _)) in keys.iter().enumerate() {
            let wt = u128::from(weights.map_or(1, |ws| ws[ordered[i]].max(1)));
            total_w += wt;
            let e = root_stats.entry(r).or_insert((0, 0));
            e.0 += wt;
            e.1 += 1;
        }

        // Any top-1 namespace holding > 50% of a worker's share (e.g. `Std` = 46% in `std`)
        // automatically splits into its 2nd-level namespace subtrees (`Std.DTreeMap`, `Std.Time`, ...).
        let split_root_thresh = (total_w / (w_cnt as u128)).max(1) / 2;
        // Track `(weight, count, weighted_pos_sum)` per cluster for chronological ordering.
        let mut cluster_stats: FxHashMap<u64, (u128, usize, u128)> = FxHashMap::default();
        let mut item_cluster: Vec<u64> = Vec::with_capacity(m);
        for (i, &(r, n2, _)) in keys.iter().enumerate() {
            let root_w = root_stats[&r].0;
            let cid = if root_w > split_root_thresh {
                n2 ^ 0x9e37_79b9_7f4a_7c15
            } else {
                r
            };
            let wt = u128::from(weights.map_or(1, |ws| ws[ordered[i]].max(1)));
            let e = cluster_stats.entry(cid).or_insert((0, 0, 0));
            e.0 += wt;
            e.1 += 1;
            e.2 += wt.saturating_mul(i as u128);
            item_cluster.push(cid);
        }

        // Step 3: Cohesive clusters (`count >= 32` or significant weight) stay indivisible.
        let small_count_thresh = 32usize;
        let small_weight_thresh = (total_w / ((w_cnt * 64) as u128)).max(1);
        let mut big_clusters: Vec<(u64, u128, u64)> = cluster_stats
            .iter()
            .filter_map(|(&cid, &(wt, cnt, pos_sum))| {
                if cnt >= small_count_thresh || wt >= small_weight_thresh {
                    let avg_pos = (pos_sum / wt.max(1)) as u64;
                    Some((cid, wt, avg_pos))
                } else {
                    None
                }
            })
            .collect();

        // Fallback to contiguous weight-balanced macro-partitions if the corpus lacks clear
        // namespace clustering (e.g., flat anonymous/unprefixed synthetic test declarations).
        if big_clusters.len() < w_cnt {
            let mut parts = Vec::with_capacity(w_cnt);
            let mut start = 0usize;
            let mut acc = 0u128;
            let mut idx = 0usize;
            for w in 0..w_cnt {
                if w + 1 == w_cnt {
                    parts.push(PartitionState::new(start, m));
                    break;
                }
                let target = (total_w * ((w + 1) as u128)) / (w_cnt as u128);
                while idx < m && acc < target {
                    acc += u128::from(weights.map_or(1, |ws| ws[ordered[idx]].max(1)));
                    idx += 1;
                }
                parts.push(PartitionState::new(start, idx));
                start = idx;
            }
            return (ordered.to_vec(), parts);
        }

        // Pack cohesive clusters in **chronological declaration-position order** so related
        // namespaces emitted in the same module wave (`List`+`Array`+`Vector`, `BitVec`+`UInt*`,
        // `Std.DTreeMap`+`Std.TreeMap`+`Std.TreeSet`, `Ring`+`Ideal`+`Submodule`) co-locate on
        // the same worker! Fall back to LPT bin-packing only if chronological cuts would cause
        // severe weight skew (> 1.45x ideal per worker).
        big_clusters.sort_unstable_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
        let total_big_w: u128 = big_clusters.iter().map(|c| c.1).sum();
        let ideal_w = (total_big_w / (w_cnt as u128)).max(1);

        let mut chrono_bins: Vec<usize> = Vec::with_capacity(big_clusters.len());
        let mut chrono_load = vec![0u128; w_cnt];
        let mut cur_w = 0usize;
        let mut acc_w = 0u128;
        for (idx, &(_, wt, _)) in big_clusters.iter().enumerate() {
            let remaining_clusters = big_clusters.len() - idx;
            let remaining_workers = w_cnt - cur_w;
            if cur_w + 1 < w_cnt {
                let target = (total_big_w * ((cur_w + 1) as u128)) / (w_cnt as u128);
                // Advance to next worker if keeping this cluster in `cur_w` moves us farther
                // past `target` than moving it to `cur_w + 1`, or if we must reserve 1 cluster per remaining worker.
                let must_advance = remaining_clusters < remaining_workers;
                let overshoot_keep = acc_w.saturating_add(wt).saturating_sub(target);
                let undershoot_move = target.saturating_sub(acc_w);
                if must_advance || (chrono_load[cur_w] > 0 && overshoot_keep > undershoot_move) {
                    cur_w += 1;
                }
            }
            chrono_bins.push(cur_w);
            chrono_load[cur_w] += wt;
            acc_w += wt;
        }

        let max_chrono = chrono_load.iter().copied().max().unwrap_or(0);
        let mut cluster_bin: FxHashMap<u64, usize> =
            FxHashMap::with_capacity_and_hasher(big_clusters.len(), Default::default());
        if max_chrono.saturating_mul(100) <= ideal_w.saturating_mul(145) {
            for (&(cid, _, _), &b) in big_clusters.iter().zip(chrono_bins.iter()) {
                cluster_bin.insert(cid, b);
            }
        } else {
            big_clusters.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut bin_load = vec![0u128; w_cnt];
            for (cid, wt, _) in big_clusters {
                let mut best_w = 0usize;
                for w in 1..w_cnt {
                    if bin_load[w] < bin_load[best_w] {
                        best_w = w;
                    }
                }
                bin_load[best_w] += wt;
                cluster_bin.insert(cid, best_w);
            }
        }

        // Assign each group to its cluster's worker bin; tiny/singleton namespaces inherit
        // their nearest neighbor's bin (backward from next decl, then forward fallback).
        const UNASSIGNED: u16 = u16::MAX;
        let mut item_bin: Vec<u16> = Vec::with_capacity(m);
        for &cid in &item_cluster {
            if let Some(&b) = cluster_bin.get(&cid) {
                item_bin.push(b as u16);
            } else {
                item_bin.push(UNASSIGNED);
            }
        }
        let mut carry_bin = UNASSIGNED;
        for b in item_bin.iter_mut().rev() {
            if *b != UNASSIGNED {
                carry_bin = *b;
            } else if carry_bin != UNASSIGNED {
                *b = carry_bin;
            }
        }
        carry_bin = 0;
        for b in &mut item_bin {
            if *b != UNASSIGNED {
                carry_bin = *b;
            } else {
                *b = carry_bin;
            }
        }

        // Step 4: Scatter `ordered` into per-worker contiguous slices in ONE linear pass.
        // Because `ordered` is strictly ascending, each worker's slice is automatically strictly
        // ascending in `g.first`!
        let mut counts = vec![0usize; w_cnt];
        for &b in &item_bin {
            counts[b as usize] += 1;
        }
        let mut offsets = vec![0usize; w_cnt];
        let mut parts = Vec::with_capacity(w_cnt);
        let mut cursor = 0usize;
        for w in 0..w_cnt {
            offsets[w] = cursor;
            let end = cursor + counts[w];
            parts.push(PartitionState::new(cursor, end));
            cursor = end;
        }
        let mut packed = vec![0usize; m];
        for (i, &gi) in ordered.iter().enumerate() {
            let w = item_bin[i] as usize;
            let pos = offsets[w];
            packed[pos] = gi;
            offsets[w] = pos + 1;
        }
        (packed, parts)
    }

    fn finalize_plan(
        outliers: Vec<usize>,
        ordered: Vec<usize>,
        active: Vec<PartitionState>,
        any_place_from_decl: u32,
    ) -> Self {
        if !outliers.is_empty() && active.len() > 1 {
            let mut pending_ranges = Vec::with_capacity(active.len());
            let mut empty_active = Vec::with_capacity(active.len());
            for part in &active {
                let (s, e) = part.snapshot();
                if s < e {
                    pending_ranges.push((s, e));
                }
                empty_active.push(PartitionState::new(0, 0));
            }
            Self {
                outliers,
                ordered,
                active: empty_active,
                pending_ranges,
                next_unclaimed: AtomicUsize::new(0),
                any_place_from_decl,
            }
        } else {
            Self {
                outliers,
                ordered,
                active,
                pending_ranges: Vec::new(),
                next_unclaimed: AtomicUsize::new(0),
                any_place_from_decl,
            }
        }
    }

    pub(crate) fn build(
        program: &ProgramView<'_>,
        groups: &[source::Group],
        workers: usize,
    ) -> Self {
        let n = groups.len();
        let w = workers.max(1);
        if w <= 1 || n < 16 {
            let raw_ordered: Vec<usize> = (0..n).collect();
            let (ordered, active) =
                Self::build_name_tree_partitions(program, groups, &raw_ordered, None, w);
            return Self::finalize_plan(Vec::new(), ordered, active, u32::MAX);
        }

        let heavy_heads = HeavyProofHeads::from_program(program);
        let mut prev_max_e = 0u32;
        let mut weights = Vec::with_capacity(n);
        let mut candidates: Vec<(usize, u64)> = Vec::new();
        for (idx, &g) in groups.iter().enumerate() {
            let (wt, outlier) = estimate_group_weight(program, g, &mut prev_max_e, &heavy_heads);
            weights.push(wt);
            if let Some(score) = outlier {
                candidates.push((idx, score));
            }
        }
        let max_outliers = (w.saturating_mul(8)).min(n / 4).min(64);
        if candidates.is_empty() || max_outliers == 0 {
            let raw_ordered: Vec<usize> = (0..n).collect();
            let (ordered, active) =
                Self::build_name_tree_partitions(program, groups, &raw_ordered, Some(&weights), w);
            return Self::finalize_plan(Vec::new(), ordered, active, u32::MAX);
        }
        if candidates.len() > max_outliers {
            candidates.select_nth_unstable_by(max_outliers, |a, b| {
                b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            candidates.truncate(max_outliers);
        }
        // Sort extreme outliers ASCENDING by group index so workers popping outliers never
        // trigger intra-phase backward `Heap::clear()` wipes.
        candidates.sort_unstable_by_key(|&(idx, _)| idx);

        let mut is_outlier = vec![false; n];
        let mut outliers = Vec::with_capacity(candidates.len());
        for (idx, _) in candidates {
            is_outlier[idx] = true;
            outliers.push(idx);
        }
        let mut raw_ordered = Vec::with_capacity(n - outliers.len());
        for (idx, &flag) in is_outlier.iter().enumerate() {
            if !flag {
                raw_ordered.push(idx);
            }
        }
        let (ordered, active) =
            Self::build_name_tree_partitions(program, groups, &raw_ordered, Some(&weights), w);
        Self::finalize_plan(outliers, ordered, active, u32::MAX)
    }

    pub(crate) fn build_with_related(
        program: &ProgramView<'_>,
        groups: &[source::Group],
        prim: &Primitives,
        workers: usize,
    ) -> Self {
        let n = groups.len();
        let w = workers.max(1);
        let Some((related, pin_end)) = try_related_order(program, groups, prim) else {
            return Self::build(program, groups, w);
        };
        if w <= 1 || pin_end >= n {
            return Self::build(program, groups, w);
        }

        let heavy_heads = HeavyProofHeads::from_program(program);
        let mut prev_max_e = 0u32;
        let mut weights = Vec::with_capacity(n);
        let mut candidates: Vec<(usize, u64)> = Vec::new();
        let mut total_w: u128 = 0;
        let mut pin_w: u128 = 0;
        for (idx, &g) in groups.iter().enumerate() {
            let (wt, outlier) = estimate_group_weight(program, g, &mut prev_max_e, &heavy_heads);
            weights.push(wt);
            let wt_u128 = u128::from(wt.max(1));
            total_w += wt_u128;
            if idx < pin_end {
                pin_w += wt_u128;
            }
            if let Some(score) = outlier {
                candidates.push((idx, score));
            }
        }
        // If the pinned builtin prefix exceeds half the corpus weight, keep the existing
        // ascending Name-Tree partitioner so all workers stay balanced across the prefix.
        if pin_w.saturating_mul(2) > total_w {
            return Self::build(program, groups, w);
        }

        let max_outliers = (w.saturating_mul(8)).min(n / 4).min(64);
        let mut is_outlier = vec![false; n];
        let mut outliers = Vec::new();
        if !candidates.is_empty() && max_outliers > 0 {
            if candidates.len() > max_outliers {
                candidates.select_nth_unstable_by(max_outliers, |a, b| {
                    b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                candidates.truncate(max_outliers);
            }
            candidates.sort_unstable_by_key(|&(idx, _)| idx);
            outliers.reserve(candidates.len());
            for (idx, _) in candidates {
                is_outlier[idx] = true;
                outliers.push(idx);
            }
        }

        let mut ordered = Vec::with_capacity(n - outliers.len());
        let mut rem_w: u128 = 0;
        for gi in related {
            if !is_outlier[gi] {
                ordered.push(gi);
                rem_w += u128::from(weights[gi].max(1));
            }
        }
        let m = ordered.len();
        let mut active = Vec::with_capacity(w);
        let mut start = 0usize;
        let mut acc: u128 = 0;
        let mut idx = 0usize;
        for worker in 0..w {
            if worker + 1 == w {
                active.push(PartitionState::new(start, m));
                break;
            }
            let target = (rem_w * ((worker + 1) as u128)) / (w as u128);
            while idx < m && acc < target {
                acc += u128::from(weights[ordered[idx]].max(1));
                idx += 1;
            }
            active.push(PartitionState::new(start, idx));
            start = idx;
        }
        Self::finalize_plan(outliers, ordered, active, groups[pin_end].first)
    }
}

#[cfg(all(test, feature = "native-io"))]
#[derive(Clone, Copy, Debug)]
enum LocalityTestEvent {
    ClaimFront {
        s: usize,
        e: usize,
    },
    StealUpperHalf {
        victim: usize,
        s: usize,
        e: usize,
    },
    AfterReset {
        rem_s: usize,
        rem_e: usize,
        batch_s: usize,
        batch_e: usize,
    },
    EnterGroup {
        gi: usize,
    },
    FinishGroup {
        gi: usize,
        ok: bool,
    },
}

/// Worker loop for Name-Tree / Neighboring-Declaration Locality Scheduling:
/// 1. Extreme compute/giant outliers (ascending `g.first`, zero intra-phase clears).
/// 2. Own contiguous Name-Tree partition drained in tapered ascending chunks (`claim_front`,
///    strictly ascending `g.first` -> zero visibility-monotonicity `Heap::clear()` wipes).
/// 3. End-of-corpus upper-half work-stealing across remaining active partitions (preferring
///    forward steals, and guarding any backward steal with `Heap::clear()` for soundness).
#[cfg(feature = "native-io")]
pub(crate) fn run_locality_worker<'a>(
    checker: &mut Check<'a>,
    groups: &[source::Group],
    plan: &LocalityChunkPlan,
    worker_id: usize,
    outlier_next: &AtomicUsize,
    earliest_err: &'a AtomicU32,
) -> (usize, Option<(u32, V2Error)>) {
    run_locality_worker_core(
        checker,
        groups,
        plan,
        worker_id,
        outlier_next,
        earliest_err,
        #[cfg(test)]
        None,
    )
}

#[cfg(feature = "native-io")]
#[inline(always)]
fn run_locality_worker_core<'a>(
    checker: &mut Check<'a>,
    groups: &[source::Group],
    plan: &LocalityChunkPlan,
    worker_id: usize,
    outlier_next: &AtomicUsize,
    earliest_err: &'a AtomicU32,
    #[cfg(test)] hook: Option<&dyn Fn(usize, LocalityTestEvent)>,
) -> (usize, Option<(u32, V2Error)>) {
    let mut checked = 0usize;
    let mut best_err: Option<(u32, V2Error)> = None;
    let mut max_decl = 0u32;
    let any_place_from = plan.any_place_from_decl;
    let any_place = any_place_from != u32::MAX;

    // Phase A: Extreme outliers (strictly ascending `g.first`).
    let out_len = plan.outliers.len();
    if out_len > 0 {
        loop {
            let pos = outlier_next.fetch_add(1, Ordering::Relaxed);
            if pos >= out_len {
                break;
            }
            let gi = plan.outliers[pos];
            let g = groups[gi];
            let err_bound = earliest_err.load(Ordering::Acquire);
            if (any_place && err_bound != u32::MAX) || g.first >= err_bound {
                break;
            }
            if g.first < max_decl && g.first < any_place_from {
                if !checker.h.is_empty_for_visibility_reset() {
                    checker.h.clear();
                }
                max_decl = 0;
            }
            max_decl = max_decl.max(g.first);
            #[cfg(test)]
            if let Some(h) = hook {
                h(worker_id, LocalityTestEvent::EnterGroup { gi });
            }
            checker.set_cancel(
                Some(earliest_err),
                if any_place { u32::MAX - 1 } else { g.first },
            );
            match checker.check_group(g) {
                Ok(n) => {
                    checked += n;
                    #[cfg(test)]
                    if let Some(h) = hook {
                        h(worker_id, LocalityTestEvent::FinishGroup { gi, ok: true });
                    }
                }
                Err(e) => {
                    if e.is_cancelled() {
                        checker.h.clear();
                    } else {
                        earliest_err.fetch_min(g.first, Ordering::AcqRel);
                        record_earliest_err(&mut best_err, g.first, e);
                    }
                    #[cfg(test)]
                    if let Some(h) = hook {
                        h(worker_id, LocalityTestEvent::FinishGroup { gi, ok: false });
                    }
                    break;
                }
            }
        }
    }

    let ordered_len = plan.ordered.len();
    if ordered_len == 0 {
        checker.set_cancel(None, u32::MAX);
        return (checked, best_err);
    }

    // Tapered contiguous chunk ceiling: up to 256 neighboring groups on large corpora
    // (`mathlib`, `cslib`) to prevent tail-straggler starvation at 8+ cores while keeping
    // `RelatedOrder` locality intact and smoothly tapering `rem / 16` down to 1 near the tail.
    let max_owner_batch: usize = if ordered_len < 512 {
        16
    } else if ordered_len < 16_384 {
        64
    } else {
        256
    };

    let mut run_batch = |checker: &mut Check<'a>, max_decl: &mut u32, s: usize, e: usize| {
        if s >= e {
            return;
        }
        let err_bound = earliest_err.load(Ordering::Acquire);
        if any_place {
            if err_bound != u32::MAX {
                return;
            }
        } else {
            let first_decl = groups[plan.ordered[s]].first;
            if first_decl >= err_bound {
                return;
            }
            if first_decl < *max_decl {
                if !checker.h.is_empty_for_visibility_reset() {
                    checker.h.clear();
                }
                *max_decl = 0;
            }
        }
        for &gi in &plan.ordered[s..e] {
            let g = groups[gi];
            let eb = earliest_err.load(Ordering::Acquire);
            if (any_place && eb != u32::MAX) || (!any_place && g.first >= eb) {
                break;
            }
            if any_place && g.first < *max_decl && g.first < any_place_from {
                if !checker.h.is_empty_for_visibility_reset() {
                    checker.h.clear();
                }
                *max_decl = 0;
            }
            *max_decl = (*max_decl).max(g.first);
            #[cfg(test)]
            if let Some(h) = hook {
                h(worker_id, LocalityTestEvent::EnterGroup { gi });
            }
            checker.set_cancel(
                Some(earliest_err),
                if any_place { u32::MAX - 1 } else { g.first },
            );
            match checker.check_group(g) {
                Ok(n) => {
                    checked += n;
                    #[cfg(test)]
                    if let Some(h) = hook {
                        h(worker_id, LocalityTestEvent::FinishGroup { gi, ok: true });
                    }
                }
                Err(e) => {
                    if e.is_cancelled() {
                        checker.h.clear();
                    } else {
                        earliest_err.fetch_min(g.first, Ordering::AcqRel);
                        record_earliest_err(&mut best_err, g.first, e);
                    }
                    #[cfg(test)]
                    if let Some(h) = hook {
                        h(worker_id, LocalityTestEvent::FinishGroup { gi, ok: false });
                    }
                    break;
                }
            }
        }
    };

    // Phase B & C: Drain own Name-Tree partition monotonically in ascending tapered chunks;
    // when empty, first dynamically claim any unstarted whole partition (`pending_ranges`)
    // before falling back to upper-half work-stealing across running victims.
    let num_parts = plan.active.len();
    loop {
        if let Some(my_part) = plan.active.get(worker_id) {
            while let Some((s, e)) = my_part.claim_front(max_owner_batch) {
                #[cfg(test)]
                if let Some(h) = hook {
                    h(worker_id, LocalityTestEvent::ClaimFront { s, e });
                }
                let eb = earliest_err.load(Ordering::Acquire);
                if (any_place && eb != u32::MAX)
                    || (!any_place && groups[plan.ordered[s]].first >= eb)
                {
                    my_part.clear_empty();
                    break;
                }
                run_batch(checker, &mut max_decl, s, e);
            }
        }
        if plan.next_unclaimed.load(Ordering::Relaxed) < plan.pending_ranges.len() {
            let p_idx = plan.next_unclaimed.fetch_add(1, Ordering::AcqRel);
            if let Some(&(s, e)) = plan.pending_ranges.get(p_idx) {
                let eb = earliest_err.load(Ordering::Acquire);
                if (any_place && eb == u32::MAX)
                    || (!any_place && groups[plan.ordered[s]].first < eb)
                {
                    let rem = e - s;
                    let take = (rem / 16).clamp(1, max_owner_batch).min(rem);
                    if s + take < e {
                        if let Some(my_part) = plan.active.get(worker_id) {
                            my_part.reset(s + take, e);
                            #[cfg(test)]
                            if let Some(h) = hook {
                                h(
                                    worker_id,
                                    LocalityTestEvent::AfterReset {
                                        rem_s: s + take,
                                        rem_e: e,
                                        batch_s: s,
                                        batch_e: s + take,
                                    },
                                );
                            }
                        } else {
                            run_batch(checker, &mut max_decl, s, e);
                            continue;
                        }
                    }
                    run_batch(checker, &mut max_decl, s, s + take);
                    continue;
                }
                continue;
            }
        }
        if num_parts <= 1 {
            break;
        }
        let err_bound = earliest_err.load(Ordering::Acquire);
        if any_place && err_bound != u32::MAX {
            break;
        }
        let mut best_fwd_victim = None;
        let mut best_fwd_rem = 0usize;
        let mut best_any_victim = None;
        let mut best_any_rem = 0usize;
        for (v, part) in plan.active.iter().enumerate() {
            if v == worker_id {
                continue;
            }
            let (h, t) = part.snapshot();
            let rem = t.saturating_sub(h);
            if rem == 0 {
                continue;
            }
            let head_decl = groups[plan.ordered[h]].first;
            if !any_place && head_decl >= err_bound {
                continue;
            }
            let steal_decl = groups[plan.ordered[h + rem / 2]].first;
            if !any_place && steal_decl >= max_decl && steal_decl < err_bound && rem > best_fwd_rem
            {
                best_fwd_rem = rem;
                best_fwd_victim = Some(v);
            }
            if rem > best_any_rem {
                best_any_rem = rem;
                best_any_victim = Some(v);
            }
        }
        let victim = if any_place {
            match best_any_victim {
                Some(av) => av,
                None => break,
            }
        } else {
            match (best_fwd_victim, best_any_victim) {
                (Some(fv), _) if best_fwd_rem >= 2 || best_any_rem <= 2 => fv,
                (_, Some(av)) => av,
                (Some(fv), None) => fv,
                (None, None) => break,
            }
        };
        if let Some((s, e)) = plan.active[victim].steal_upper_half() {
            #[cfg(test)]
            if let Some(h) = hook {
                h(
                    worker_id,
                    LocalityTestEvent::StealUpperHalf { victim, s, e },
                );
            }
            let eb = earliest_err.load(Ordering::Acquire);
            if (!any_place && groups[plan.ordered[s]].first < eb) || (any_place && eb == u32::MAX) {
                let rem = e - s;
                let take = (rem / 16).clamp(1, max_owner_batch).min(rem);
                if s + take < e {
                    if let Some(my_part) = plan.active.get(worker_id) {
                        my_part.reset(s + take, e);
                        #[cfg(test)]
                        if let Some(h) = hook {
                            h(
                                worker_id,
                                LocalityTestEvent::AfterReset {
                                    rem_s: s + take,
                                    rem_e: e,
                                    batch_s: s,
                                    batch_e: s + take,
                                },
                            );
                        }
                    } else {
                        run_batch(checker, &mut max_decl, s, e);
                        continue;
                    }
                }
                run_batch(checker, &mut max_decl, s, s + take);
            }
        }
    }

    checker.set_cancel(None, u32::MAX);
    (checked, best_err)
}

#[cfg(all(test, feature = "native-io"))]
pub(crate) struct DualQueuePlan {
    /// Queue 1 (Heavy-LPT): indices into `groups`, sorted descending by static weight.
    pub(crate) heavy: Vec<usize>,
    /// Queue 2 (Contiguous Equal-Weight Macro-Partitions): remaining indices into `groups`, strictly ascending.
    pub(crate) light: Vec<usize>,
    /// One contiguous partition per worker covering `0..light.len()`, with lock-free tail stealing.
    pub(crate) partitions: Vec<PartitionState>,
}

#[cfg(feature = "native-io")]
#[inline]
pub(crate) fn record_earliest_err(slot: &mut Option<(u32, V2Error)>, decl_idx: u32, err: V2Error) {
    if slot.as_ref().is_none_or(|(prev, _)| decl_idx < *prev) {
        *slot = Some((decl_idx, err));
    }
}

/// Worker loop for Dual-Queue Heavy-LPT (Queue 1, 1-by-1 with `h_max_decl` monotonicity guard)
/// followed by a single `Heap::clear()` transition into Contiguous Equal-Weight Queue 2
/// with tail work-stealing (preserving strict `q2_max_decl` backward-steal visibility monotonicity).
#[cfg(all(test, feature = "native-io"))]
pub(crate) fn run_dual_queue_worker(
    checker: &mut Check<'_>,
    groups: &[source::Group],
    plan: &DualQueuePlan,
    worker_id: usize,
    q1_next: &AtomicUsize,
    earliest_err: &AtomicU32,
) -> (usize, Option<(u32, V2Error)>) {
    let mut checked = 0usize;
    let mut best_err: Option<(u32, V2Error)> = None;

    // Queue 1: Heavy-LPT (popped 1-by-1; `h_max_decl` guards non-monotonic visibility).
    let q1_len = plan.heavy.len();
    let mut h_max_decl = 0u32;
    let mut ran_q1 = false;
    if q1_len > 0 {
        loop {
            let pos = q1_next.fetch_add(1, Ordering::Relaxed);
            if pos >= q1_len {
                break;
            }
            let g = groups[plan.heavy[pos]];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                continue;
            }
            if g.first < h_max_decl {
                checker.h.clear();
            }
            h_max_decl = g.first;
            ran_q1 = true;
            match checker.check_group(g) {
                Ok(n) => checked += n,
                Err(e) => {
                    earliest_err.fetch_min(g.first, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, g.first, e);
                }
            }
        }
    }

    // Single Q1 -> Q2 transition clear before contiguous Queue 2.
    let q2_len = plan.light.len();
    if ran_q1 && q2_len > 0 {
        checker.h.clear();
    }
    if q2_len == 0 {
        return (checked, best_err);
    }

    // Queue 2: Contiguous equal-weight macro-partition per worker (strictly ascending `g.first`,
    // maximizing intra-module Heap/ValueCache locality) plus tail work-stealing on idle workers.
    let max_owner_batch: usize = if q2_len < 512 {
        16
    } else if q2_len < 16_384 {
        64
    } else {
        128
    };
    let mut q2_max_decl = 0u32;

    let mut run_batch = |checker: &mut Check<'_>, s: usize, e: usize| {
        if s >= e {
            return;
        }
        let first_decl = groups[plan.light[s]].first;
        if first_decl >= earliest_err.load(Ordering::Acquire) {
            return;
        }
        if first_decl < q2_max_decl {
            checker.h.clear();
            q2_max_decl = 0;
        }
        for &gi in &plan.light[s..e] {
            let g = groups[gi];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            q2_max_decl = g.first;
            match checker.check_group(g) {
                Ok(n) => checked += n,
                Err(e) => {
                    earliest_err.fetch_min(g.first, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, g.first, e);
                    break;
                }
            }
        }
    };

    // Drain own contiguous partition monotonically from front; when empty, split the upper half
    // off the busiest remaining partition and install it as our new contiguous ascending partition.
    let num_parts = plan.partitions.len();
    loop {
        if let Some(my_part) = plan.partitions.get(worker_id) {
            while let Some((s, e)) = my_part.claim_front(max_owner_batch) {
                if groups[plan.light[s]].first >= earliest_err.load(Ordering::Acquire) {
                    my_part.clear_empty();
                    break;
                }
                run_batch(checker, s, e);
            }
        }
        if num_parts <= 1 {
            break;
        }
        let err_bound = earliest_err.load(Ordering::Acquire);
        let mut best_victim = None;
        let mut best_rem = 0usize;
        for (v, part) in plan.partitions.iter().enumerate() {
            if v == worker_id {
                continue;
            }
            let (h, t) = part.snapshot();
            let rem = t.saturating_sub(h);
            if rem > best_rem && groups[plan.light[h]].first < err_bound {
                best_rem = rem;
                best_victim = Some(v);
            }
        }
        let Some(victim) = best_victim else {
            break;
        };
        if let Some((s, e)) = plan.partitions[victim].steal_upper_half() {
            if groups[plan.light[s]].first < earliest_err.load(Ordering::Acquire) {
                // Immediately consume at least one local ascending batch before publishing any
                // remainder back into `my_part`, eliminating single-element tail-steal ping-pong
                // livelocks and avoiding redundant atomic publish/claim round-trips on small tails.
                let rem = e - s;
                let take = (rem / 16).clamp(1, max_owner_batch).min(rem);
                if s + take < e {
                    if let Some(my_part) = plan.partitions.get(worker_id) {
                        my_part.reset(s + take, e);
                    } else {
                        run_batch(checker, s, e);
                        continue;
                    }
                }
                run_batch(checker, s, s + take);
            }
        }
    }

    (checked, best_err)
}

#[cfg(feature = "native-io")]
fn run_tapered_entries_worker<'a, F>(
    checker: &mut Check<'a>,
    entries: &[DeclEntry],
    workers: usize,
    next: &AtomicUsize,
    earliest_err: &'a AtomicU32,
    check_one: &F,
) -> Option<(u32, V2Error)>
where
    F: Fn(&mut Check<'a>, DeclEntry) -> R<()>,
{
    let count = entries.len();
    if count == 0 {
        return None;
    }
    let max_chunk = if count < 256 {
        8
    } else if count < 8_192 {
        32
    } else {
        512
    };
    let denom = workers.saturating_mul(4).max(1);
    let mut best_err: Option<(u32, V2Error)> = None;
    loop {
        let cur = next.load(Ordering::Relaxed);
        if cur >= count {
            break;
        }
        if (cur as u32) >= earliest_err.load(Ordering::Acquire) {
            break;
        }
        let remaining = count - cur;
        let chunk = (remaining / denom).clamp(1, max_chunk);
        let end = (cur + chunk).min(count);
        if next
            .compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            for (idx, &entry) in entries.iter().enumerate().take(end).skip(cur) {
                let idx_u32 = idx as u32;
                if idx_u32 >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                checker.set_cancel(Some(earliest_err), idx_u32);
                if let Err(e) = check_one(checker, entry) {
                    if e.is_cancelled() {
                        checker.h.clear();
                    } else {
                        earliest_err.fetch_min(idx_u32, Ordering::AcqRel);
                        record_earliest_err(&mut best_err, idx_u32, e);
                    }
                    break;
                }
            }
        }
    }
    checker.set_cancel(None, u32::MAX);
    best_err
}

#[cfg(feature = "native-io")]
fn run_parallel_program_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
    has_partials: bool,
    has_extras: bool,
) -> R<usize> {
    let plan = LocalityChunkPlan::build_with_related(program, &program.groups, prim, workers);
    let used_any_place = plan.any_place_from_decl != u32::MAX;
    let res = run_parallel_program_phases_with_plan(
        program,
        &plan,
        prim,
        naturals,
        workers,
        session_budget_mib,
        has_partials,
        has_extras,
    );
    if used_any_place && res.is_err() {
        let fallback_plan = LocalityChunkPlan::build(program, &program.groups, workers);
        return run_parallel_program_phases_with_plan(
            program,
            &fallback_plan,
            prim,
            naturals,
            workers,
            session_budget_mib,
            has_partials,
            has_extras,
        );
    }
    res
}

#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
fn run_parallel_program_phases_with_plan(
    program: &ProgramView<'_>,
    plan: &LocalityChunkPlan,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
    has_partials: bool,
    has_extras: bool,
) -> R<usize> {
    let outlier_next = AtomicUsize::new(0);
    let g_earliest_err = AtomicU32::new(u32::MAX);

    let p2a_next = AtomicUsize::new(0);
    let p2a_earliest_err = AtomicU32::new(u32::MAX);
    let p2b_next = AtomicUsize::new(0);
    let p2b_earliest_err = AtomicU32::new(u32::MAX);
    let p3_next = AtomicUsize::new(0);
    let p3_earliest_err = AtomicU32::new(u32::MAX);

    let need_barrier = has_partials || has_extras;
    let barrier = PhaseBarrier::new(workers);
    let cancel_phases: [&AtomicU32; 4] = [
        &g_earliest_err,
        &p2a_earliest_err,
        &p2b_earliest_err,
        &p3_earliest_err,
    ];

    let mut total_checked = run_scoped_workers(
        "kernel-v2",
        0..workers,
        Some(&barrier),
        &cancel_phases,
        |worker_id, _| {
            let mut checker = Check::with_heap(
                program,
                prim.clone(),
                naturals,
                Heap::for_program_workers_with_budget(
                    program.nodes.len(),
                    program.decls.len(),
                    workers,
                    session_budget_mib,
                ),
                None,
            );

            // Phase 1: Safe groups (Name-tree / neighboring-declaration locality scheduler).
            let (checked_g, err_g) = run_locality_worker(
                &mut checker,
                &program.groups,
                plan,
                worker_id,
                &outlier_next,
                &g_earliest_err,
            );
            if !need_barrier {
                return (checked_g, err_g);
            }
            if !barrier.wait() {
                return (checked_g, err_g);
            }
            if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                return (checked_g, err_g);
            }

            // Phase 2a & 2b: Compiler-only `partial` definitions (all types, then all bodies).
            if has_partials {
                let err_2a = run_tapered_entries_worker(
                    &mut checker,
                    &program.compiler_partials,
                    workers,
                    &p2a_next,
                    &p2a_earliest_err,
                    &|c, d| c.check_partial_type(d),
                );
                if !barrier.wait() {
                    return (checked_g, err_2a);
                }
                if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                    return (checked_g, err_2a);
                }

                let err_2b = run_tapered_entries_worker(
                    &mut checker,
                    &program.compiler_partials,
                    workers,
                    &p2b_next,
                    &p2b_earliest_err,
                    &|c, d| c.check_partial_body(d),
                );
                if !has_extras {
                    return (checked_g, err_2b);
                }
                if !barrier.wait() {
                    return (checked_g, err_2b);
                }
                if p2b_earliest_err.load(Ordering::Acquire) != u32::MAX {
                    return (checked_g, err_2b);
                }
                // Phase 2b ran with `allow_partials = true`; clear cached partial
                // constants before Phase 3 (`allow_partials = false`).
                checker.h.clear();
            }

            // Phase 3: Extra theorem proofs (logical visibility).
            let err_3 = if has_extras {
                run_tapered_entries_worker(
                    &mut checker,
                    &program.extra_theorems,
                    workers,
                    &p3_next,
                    &p3_earliest_err,
                    &|c, d| c.check_extra_theorem(d),
                )
            } else {
                None
            };
            (checked_g, err_3)
        },
    )?;
    if has_partials {
        total_checked += program.compiler_partials.len();
    }
    if has_extras {
        total_checked += program.extra_theorems.len();
    }
    Ok(total_checked)
}

#[cfg(feature = "native-io")]
pub(crate) fn run_parallel_groups(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
) -> R<usize> {
    let plan = LocalityChunkPlan::build(program, groups, workers);
    let outlier_next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);
    run_scoped_workers(
        "kernel-v2",
        0..workers,
        None,
        &[&earliest_err],
        |worker_id, _| {
            let mut checker = Check::with_heap(
                program,
                prim.clone(),
                naturals,
                Heap::for_program_workers_with_budget(
                    program.nodes.len(),
                    program.decls.len(),
                    workers,
                    session_budget_mib,
                ),
                None,
            );
            run_locality_worker(
                &mut checker,
                groups,
                &plan,
                worker_id,
                &outlier_next,
                &earliest_err,
            )
        },
    )
}

#[cfg(feature = "native-io")]
pub(crate) fn run_parallel_entries<F>(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    session_budget_mib: usize,
    check_one: F,
) -> R<()>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()> + Sync,
{
    let next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);
    let check_one = &check_one;
    run_scoped_workers(
        "kernel-v2-e",
        0..workers,
        None,
        &[&earliest_err],
        |_worker_id, _| {
            let mut checker = Check::with_heap(
                program,
                prim.clone(),
                naturals,
                Heap::for_program_workers_with_budget(
                    program.nodes.len(),
                    program.decls.len(),
                    workers,
                    session_budget_mib,
                ),
                None,
            );
            let err = run_tapered_entries_worker(
                &mut checker,
                entries,
                workers,
                &next,
                &earliest_err,
                check_one,
            );
            (0, err)
        },
    )?;
    Ok(())
}

#[cfg(all(test, feature = "native-io"))]
mod locality_scheduler_tests {
    use super::*;
    use crate::arena::intern::ExprInput;
    use crate::types::{Decl, DefinitionSafety, LevelId, NameId, ReducibilityHints};
    use crate::CheckPolicy;

    fn intern_path(a: &mut GlobalArena, segs: &[&str]) -> NameId {
        let mut cur = NameId::ANONYMOUS;
        for &seg in segs {
            cur = a.intern_name_str(cur, seg);
        }
        cur
    }

    fn intern_private_path(a: &mut GlobalArena, module: &[&str], pub_segs: &[&str]) -> NameId {
        let mut cur = a.intern_name_str(NameId::ANONYMOUS, "_private");
        for &seg in module {
            cur = a.intern_name_str(cur, seg);
        }
        cur = a.intern_name_num(cur, 0);
        for &seg in pub_segs {
            cur = a.intern_name_str(cur, seg);
        }
        cur
    }

    #[test]
    fn issue424_deterministic_earliest_reject_seq_across_thread_counts() {
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let p_name = intern_path(&mut a, &["Core", "P"]);
        let p_const = a.intern_expr(ExprInput::Const {
            name: p_name,
            levels: &[],
        });
        let q_name = intern_path(&mut a, &["Core", "Q"]);
        let q_const = a.intern_expr(ExprInput::Const {
            name: q_name,
            levels: &[],
        });
        let hp_name = intern_path(&mut a, &["Core", "hp"]);
        let hp_const = a.intern_expr(ExprInput::Const {
            name: hp_name,
            levels: &[],
        });

        for (nm, ty) in [(p_name, prop), (q_name, prop), (hp_name, p_const)] {
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty,
                is_unsafe: false,
            });
        }

        // Populate 4 distinct namespaces (`Alpha`, `Beta`, `Gamma`, `Delta`) with private helpers
        // and inject THREE distinct type mismatches at decl indices 45 (Beta), 110 (Alpha),
        // and 180 (Delta). Every thread count must deterministically report Beta's decl #45.
        let namespaces = ["Alpha", "Beta", "Gamma", "Delta"];
        let mut earliest_bad_name = String::new();
        for i in 0..240usize {
            let ns = namespaces[i % namespaces.len()];
            let priv_name =
                intern_private_path(&mut a, &["Mod", ns], &[ns, &format!("lem_{i}"), "_proof_1"]);
            a.push_decl(Decl::Theorem {
                name: priv_name,
                level_params: Box::default(),
                ty: p_const,
                val: hp_const,
                all: Box::new([priv_name]),
            });
            let pub_name = intern_path(&mut a, &[ns, &format!("lem_{i}")]);
            let is_bad = matches!(i, 45 | 110 | 180);
            if i == 45 {
                earliest_bad_name = format!("{ns}.lem_{i}");
            }
            a.push_decl(Decl::Theorem {
                name: pub_name,
                level_params: Box::default(),
                ty: if is_bad { q_const } else { p_const },
                val: hp_const,
                all: Box::new([pub_name]),
            });
        }
        a.finalize_readonly();

        for threads in [1usize, 2, 4, 8] {
            for _ in 0..3 {
                let cfg = CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                };
                let (outcome, _) = check_arena_v2(&a, cfg);
                match outcome {
                    KernelOutcome::Rejected(err) => {
                        assert_eq!(err.code, "TYPE_MISMATCH", "threads={threads}: {err:?}");
                        assert!(
                            err.detail.contains(&earliest_bad_name),
                            "threads={threads}: expected earliest failing decl `{earliest_bad_name}`, got `{}`",
                            err.detail
                        );
                    }
                    other => panic!("threads={threads}: expected Rejected, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn issue424_locality_plan_bijection_monotonicity_private_clustering_and_outliers() {
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let p_name = intern_path(&mut a, &["P"]);
        let p_const = a.intern_expr(ExprInput::Const {
            name: p_name,
            levels: &[],
        });
        let hp_name = intern_path(&mut a, &["hp"]);
        let hp_const = a.intern_expr(ExprInput::Const {
            name: hp_name,
            levels: &[],
        });
        let decide_name = intern_path(&mut a, &["Decidable", "decide"]);
        let decide_const = a.intern_expr(ExprInput::Const {
            name: decide_name,
            levels: &[],
        });

        for (nm, ty) in [(p_name, prop), (hp_name, p_const), (decide_name, p_const)] {
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty,
                is_unsafe: false,
            });
        }

        // Dominant `Std` namespace (> 50% of decls) across 3 subtrees + 3 sibling namespaces
        // to exercise automatic depth-2 splitting and `_private.*.0.*` public-key alignment.
        for i in 0..180usize {
            let sub = ["DTreeMap", "DHashMap", "Time"][i % 3];
            let priv_n =
                intern_private_path(&mut a, &["Std", sub], &["Std", sub, &format!("h_{i}")]);
            a.push_decl(Decl::Theorem {
                name: priv_n,
                level_params: Box::default(),
                ty: p_const,
                val: hp_const,
                all: Box::new([priv_n]),
            });
            let pub_n = intern_path(&mut a, &["Std", sub, &format!("t_{i}")]);
            a.push_decl(Decl::Theorem {
                name: pub_n,
                level_params: Box::default(),
                ty: p_const,
                val: hp_const,
                all: Box::new([pub_n]),
            });
        }
        for ns in ["List", "BitVec", "Nat"] {
            for i in 0..40usize {
                let nm = intern_path(&mut a, &[ns, &format!("f_{i}")]);
                a.push_decl(Decl::Theorem {
                    name: nm,
                    level_params: Box::default(),
                    ty: p_const,
                    val: hp_const,
                    all: Box::new([nm]),
                });
            }
        }
        // Inject two tail compute-proof outliers (`Decidable.decide` head).
        let mut outlier_group_indices = Vec::new();
        for k in 0..2usize {
            let nm = intern_path(&mut a, &["Tail", &format!("decide_thm_{k}")]);
            outlier_group_indices.push(a.num_decls());
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::default(),
                ty: p_const,
                val: decide_const,
                all: Box::new([nm]),
            });
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let n = view.groups.len();

        for workers in [1usize, 2, 4, 8] {
            let plan = LocalityChunkPlan::build(&view, &view.groups, workers);

            // 1. Outliers must be strictly ascending in `g.first` and promote tail compute proofs.
            for win in plan.outliers.windows(2) {
                assert!(view.groups[win[0]].first < view.groups[win[1]].first);
            }
            if workers > 1 {
                for &oi in &outlier_group_indices {
                    assert!(
                        plan.outliers.contains(&oi),
                        "workers={workers}: expected tail compute outlier {oi} in plan.outliers"
                    );
                }
            }

            // 2. Every partition slice in `plan.active` must be strictly ascending in `g.first`
            //    and the union of `outliers` + all `active` partitions must form an exact bijection over `0..n`.
            let mut seen = vec![false; n];
            for &gi in &plan.outliers {
                assert!(!seen[gi], "duplicate outlier group {gi}");
                seen[gi] = true;
            }
            let mut covered_ordered = 0usize;
            let mut ranges: Vec<(usize, usize)> = if !plan.pending_ranges.is_empty() {
                plan.pending_ranges.clone()
            } else {
                plan.active.iter().map(PartitionState::snapshot).collect()
            };
            for (h, t) in ranges.drain(..) {
                assert!(h <= t && t <= plan.ordered.len());
                covered_ordered += t - h;
                for win in plan.ordered[h..t].windows(2) {
                    assert!(
                        view.groups[win[0]].first < view.groups[win[1]].first,
                        "workers={workers}: partition not strictly ascending"
                    );
                }
                for &gi in &plan.ordered[h..t] {
                    assert!(!seen[gi], "duplicate ordered group {gi}");
                    seen[gi] = true;
                }
            }
            assert_eq!(covered_ordered, plan.ordered.len());
            assert!(
                seen.iter().all(|&b| b),
                "workers={workers}: missing group from LocalityChunkPlan"
            );

            // 3. Full verification succeeds identically at every worker count.
            let cfg = CheckConfig {
                num_threads: workers,
                ..CheckConfig::default()
            };
            let (outcome, stats) = check_arena_v2(&a, cfg);
            assert!(matches!(outcome, KernelOutcome::Accepted));
            assert_eq!(stats.safe_checked, n);
        }
    }

    #[test]
    fn issue424_tiny_corpora_and_backward_steal_visibility_soundness() {
        // 1. Tiny group counts (0, 1, 3, 7, 15) across 1, 2, 4, 8 workers must never starve or fail.
        for count in [0usize, 1, 3, 7, 15] {
            let mut a = GlobalArena::new_uninterned();
            let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
            for i in 0..count {
                let nm = intern_path(&mut a, &["Tiny", &format!("A_{i}")]);
                a.push_decl(Decl::Axiom {
                    name: nm,
                    level_params: Box::default(),
                    ty: prop,
                    is_unsafe: false,
                });
            }
            a.finalize_readonly();
            for workers in [1usize, 2, 4, 8] {
                let cfg = CheckConfig {
                    num_threads: workers,
                    ..CheckConfig::default()
                };
                let (outcome, stats) = check_arena_v2(&a, cfg);
                assert!(matches!(outcome, KernelOutcome::Accepted));
                assert_eq!(stats.safe_checked, count);
            }
        }

        // 2. Backward work-steal in `run_locality_worker` must clear warm Heap and reject forward refs.
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.intern_expr(ExprInput::Const {
            name: p_name,
            levels: &[],
        });
        let late_name = a.intern_name_str(NameId::ANONYMOUS, "late_ax");
        let late_const = a.intern_expr(ExprInput::Const {
            name: late_name,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let early_bad = a.intern_name_str(NameId::ANONYMOUS, "early_bad");
        a.push_decl(Decl::Definition {
            name: early_bad,
            level_params: Box::default(),
            ty: p_const,
            val: late_const,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([early_bad]),
        });
        a.push_decl(Decl::Axiom {
            name: late_name,
            level_params: Box::default(),
            ty: p_const,
            is_unsafe: false,
        });
        let late_ok = a.intern_name_str(NameId::ANONYMOUS, "late_ok");
        a.push_decl(Decl::Definition {
            name: late_ok,
            level_params: Box::default(),
            ty: p_const,
            val: late_const,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([late_ok]),
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut checker = Check::new(&view, Primitives::new(&view), &ns);

        let plan = LocalityChunkPlan {
            outliers: Vec::new(),
            ordered: vec![0, 1, 2, 3],
            active: vec![PartitionState::new(0, 2), PartitionState::new(2, 4)],
            pending_ranges: Vec::new(),
            next_unclaimed: AtomicUsize::new(0),
            any_place_from_decl: u32::MAX,
        };
        let outlier_next = AtomicUsize::new(0);
        let earliest_err = AtomicU32::new(u32::MAX);
        let (_, err_opt) = run_locality_worker(
            &mut checker,
            &view.groups,
            &plan,
            1,
            &outlier_next,
            &earliest_err,
        );
        let (decl_idx, err) = err_opt.expect(
            "backward steal in run_locality_worker must clear warm Heap and reject forward ref",
        );
        assert_eq!(decl_idx, 1);
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref d) if d.code == "UNKNOWN_CONST"),
            "expected UNKNOWN_CONST on forward ref"
        );
    }

    #[test]
    fn v7_any_place_checked_binders_visibility_soundness() {
        use crate::types::{BinderInfo, LevelNode};
        // Checking a lambda at a higher `limit` caches `(lam_val, ty, saved_limit)` in
        // `Heap::checked_binders`; checking the same lambda later under a lower `limit`
        // (possible under `AnyPlace`) must NOT bypass visibility checks when comparing
        // against a distinct target type that only reduces at the higher `limit`.
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l_one = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l_one));
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
        let c_t = a.intern_expr(ExprInput::Const {
            name: n_t,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let c_p = a.intern_expr(ExprInput::Const {
            name: n_p,
            levels: &[],
        });
        let pi_tp = a.intern_expr(ExprInput::ForallE {
            binder_name: x_nm,
            domain_ty: c_t,
            body: prop,
            binder_info: BinderInfo::Default,
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: pi_tp,
            is_unsafe: false,
        });

        let bv0 = a.intern_expr(ExprInput::BVar(0));
        let p_bv0 = a.intern_expr(ExprInput::App {
            fn_id: c_p,
            arg_id: bv0,
        });
        let id_lam = a.intern_expr(ExprInput::Lam {
            binder_name: x_nm,
            domain_ty: c_t,
            body: p_bv0,
            binder_info: BinderInfo::Default,
        });
        // Decl 2: `late_alias : Type 0 := T -> Prop` (only visible for `limit > 2`).
        let n_alias = a.intern_name_str(NameId::ANONYMOUS, "LateAlias");
        let c_alias = a.intern_expr(ExprInput::Const {
            name: n_alias,
            levels: &[],
        });
        a.push_decl(Decl::Definition {
            name: n_alias,
            level_params: Box::default(),
            ty: type0,
            val: pi_tp,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_alias]),
        });
        // Decl 3: `use_high : LateAlias := fun x => P x` (valid at `limit = 3`).
        let n_hi = a.intern_name_str(NameId::ANONYMOUS, "use_high");
        a.push_decl(Decl::Definition {
            name: n_hi,
            level_params: Box::default(),
            ty: c_alias,
            val: id_lam,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_hi]),
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut checker = Check::new(&view, Primitives::new(&view), &ns);
        // Check Decl 3 first (caches `id_lam` with `saved_limit = 3`).
        checker
            .check_group(view.groups[3])
            .expect("decl 3 valid at limit 3");
        // Verify `checked_binders` recorded `saved_limit == 3`.
        let lam_v = checker.eval(id_lam.0, 0).unwrap();
        let (_, saved_lim) = checker.get_checked_binder(lam_v).expect("lam cached");
        assert_eq!(saved_lim, 3);
        // Checking `id_lam` against `pi_tp` at lower `limit = 2` still succeeds cleanly via
        // normal fallback (doesn't rely on `saved_limit <= self.limit` shortcut).
        checker.limit = 2;
        let ty_v = checker.eval(pi_tp.0, 0).unwrap();
        assert!(checker.check_ok(lam_v, ty_v));
    }

    #[test]
    fn v7_related_order_deterministic_pin_end_and_error_fallback() {
        use crate::types::LevelNode;
        // 1. Build a `> 1024`-decl arena with a legacy `Def` `String.mk` late in the file and
        //    ensure `compute_pin_end` ignores the non-`Ctor` `String.mk` while `try_related_order`
        //    returns a deterministic bijection over all groups.
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l_one = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l_one));
        let n_nat = intern_path(&mut a, &["Nat"]);
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        for i in 0..1_050usize {
            let ns = format!("Mod{}", i % 13);
            let nm = intern_path(&mut a, &["Root", &ns, &format!("decl_{i}")]);
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }
        // Legacy non-ctor `String.mk` `Def` near the end should NOT push `pin_end` to the tail.
        let n_str_mk = intern_path(&mut a, &["String", "mk"]);
        a.push_decl(Decl::Definition {
            name: n_str_mk,
            level_params: Box::default(),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_str_mk]),
        });
        for i in 0..40usize {
            let nm = intern_path(&mut a, &["Tail", &format!("d_{i}")]);
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let (ord1, pin1) = try_related_order(&view, &view.groups, &prim)
            .expect("valid >1024-decl arena must activate RelatedOrder");
        let (ord2, pin2) = try_related_order(&view, &view.groups, &prim).unwrap();
        assert_eq!(pin1, pin2);
        assert_eq!(ord1, ord2, "RelatedOrder must be deterministic");
        assert_eq!(
            pin1, 1,
            "legacy Def String.mk must not pin tail declarations"
        );
        assert_eq!(ord1.len(), view.groups.len());
        let mut seen = vec![false; view.groups.len()];
        for &gi in &ord1 {
            assert!(!seen[gi]);
            seen[gi] = true;
        }
        assert!(seen.iter().all(|&b| b));

        for workers in [1usize, 4] {
            let (outcome, stats) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: workers,
                    ..CheckConfig::default()
                },
            );
            assert!(matches!(outcome, KernelOutcome::Accepted));
            assert_eq!(stats.safe_checked, view.groups.len());
        }

        // 2. Earliest-error fallback: inject two distinct type errors at decls 10 and 900;
        //    RelatedOrder must fall back and report the earliest offending declaration (`bad_early`).
        let mut bad = GlobalArena::new_uninterned();
        let prop_b = bad.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l1_b = bad.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0_b = bad.intern_expr(ExprInput::Sort(l1_b));
        let n_ax = intern_path(&mut bad, &["Base", "P"]);
        let c_ax = bad.intern_expr(ExprInput::Const {
            name: n_ax,
            levels: &[],
        });
        bad.push_decl(Decl::Axiom {
            name: n_ax,
            level_params: Box::default(),
            ty: prop_b,
            is_unsafe: false,
        });
        for i in 0..1_050usize {
            let nm = if i == 10 {
                intern_path(&mut bad, &["Z_LateNamespace", "bad_early"])
            } else if i == 900 {
                intern_path(&mut bad, &["A_EarlyNamespace", "bad_late"])
            } else {
                intern_path(&mut bad, &["M", &format!("ok_{i}")])
            };
            if i == 10 || i == 900 {
                // `Type 0` does not have type `P` (TYPE_MISMATCH), with zero forward refs.
                bad.push_decl(Decl::Definition {
                    name: nm,
                    level_params: Box::default(),
                    ty: c_ax,
                    val: type0_b,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([nm]),
                });
            } else {
                bad.push_decl(Decl::Axiom {
                    name: nm,
                    level_params: Box::default(),
                    ty: prop_b,
                    is_unsafe: false,
                });
            }
        }
        bad.finalize_readonly();
        let (outcome, _) = check_arena_v2(
            &bad,
            CheckConfig {
                num_threads: 1,
                ..CheckConfig::default()
            },
        );
        match outcome {
            KernelOutcome::Rejected(d) => {
                assert_eq!(d.code, "TYPE_MISMATCH");
                assert!(
                    d.detail.contains("bad_early"),
                    "expected earliest error bad_early, got: {}",
                    d.detail
                );
            }
            other => panic!("expected Rejected(bad_early), got {other:?}"),
        }
    }

    #[test]
    fn issue548_smart_pin_end_excludes_late_stdlib_ops_and_preserves_soundness() {
        use crate::types::LevelNode;

        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l1));
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");

        // Synthesized core prefix (groups 0..=2): `Nat`, `ByteArray`, `semiOutParam`.
        let n_nat = intern_path(&mut a, &["Nat"]);
        let c_nat = a.intern_expr(ExprInput::Const {
            name: n_nat,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let n_ba = intern_path(&mut a, &["ByteArray"]);
        let c_ba = a.intern_expr(ExprInput::Const {
            name: n_ba,
            levels: &[],
        });
        a.push_decl(Decl::Axiom {
            name: n_ba,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let n_semi = intern_path(&mut a, &["semiOutParam"]);
        a.push_decl(Decl::Axiom {
            name: n_semi,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });

        // 700 ordinary groups before late stdlib/arithmetic operations.
        for i in 0..700usize {
            let nm = intern_path(
                &mut a,
                &["Mid", &format!("Mod{}", i % 11), &format!("d_{i}")],
            );
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }

        // Late non-synthesized ops (matching Mathlib/Std/Init layout where these sit past 50%):
        // `ByteArray.getAsNat!`, `ByteArray.size`, `List.getLast`, `Nat.xor`, `Nat.div.go`.
        let ba_to_nat = a.intern_expr(ExprInput::ForallE {
            binder_name: x_nm,
            domain_ty: c_ba,
            body: c_nat,
            binder_info: crate::types::BinderInfo::Default,
        });
        let nat_to_nat = a.intern_expr(ExprInput::ForallE {
            binder_name: x_nm,
            domain_ty: c_nat,
            body: c_nat,
            binder_info: crate::types::BinderInfo::Default,
        });
        let ba_nat_to_nat = a.intern_expr(ExprInput::ForallE {
            binder_name: x_nm,
            domain_ty: c_ba,
            body: nat_to_nat,
            binder_info: crate::types::BinderInfo::Default,
        });
        let nat_bin = a.intern_expr(ExprInput::ForallE {
            binder_name: x_nm,
            domain_ty: c_nat,
            body: nat_to_nat,
            binder_info: crate::types::BinderInfo::Default,
        });
        for (path, ty) in [
            (&["ByteArray", "getAsNat!"][..], ba_nat_to_nat),
            (&["ByteArray", "size"][..], ba_to_nat),
            (&["List", "getLast"][..], prop),
            (&["Nat", "xor"][..], nat_bin),
            (&["Nat", "div", "go"][..], nat_bin),
        ] {
            let nm = intern_path(&mut a, path);
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty,
                is_unsafe: false,
            });
        }

        // 400 tail groups (total > 1024 so `RelatedOrder` + `build_with_related` activates).
        for i in 0..400usize {
            let nm = intern_path(
                &mut a,
                &["Tail", &format!("Mod{}", i % 9), &format!("t_{i}")],
            );
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let (ord, pin_end) = try_related_order(&view, &view.groups, &prim)
            .expect("RelatedOrder must activate on >1024-decl arena");
        assert_eq!(
            pin_end, 3,
            "late ByteArray.getAsNat!/ByteArray.size/List.getLast/Nat.xor/Nat.div.go must not advance pin_end"
        );
        assert_eq!(ord.len(), view.groups.len());

        let plan = LocalityChunkPlan::build_with_related(&view, &view.groups, &prim, 4);
        assert_eq!(
            plan.any_place_from_decl, view.groups[3].first,
            "multi-core AnyPlace must activate right after synthesized prefix (decl 3)"
        );

        for workers in [1usize, 4] {
            let (outcome, stats) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: workers,
                    ..CheckConfig::default()
                },
            );
            assert!(matches!(outcome, KernelOutcome::Accepted));
            assert_eq!(stats.safe_checked, view.groups.len());
        }

        // Soundness check: an ill-typed late `ByteArray.getAsNat!` under multi-core `AnyPlace`
        // must still be cleanly rejected with deterministic error reporting.
        let mut bad = GlobalArena::new_uninterned();
        let prop_b = bad.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l1_b = bad.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0_b = bad.intern_expr(ExprInput::Sort(l1_b));
        let n_nat_b = intern_path(&mut bad, &["Nat"]);
        bad.push_decl(Decl::Axiom {
            name: n_nat_b,
            level_params: Box::default(),
            ty: type0_b,
            is_unsafe: false,
        });
        for i in 0..700usize {
            let nm = intern_path(&mut bad, &["A", &format!("d_{i}")]);
            bad.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop_b,
                is_unsafe: false,
            });
        }
        let n_bad_ba = intern_path(&mut bad, &["ByteArray", "getAsNat!"]);
        bad.push_decl(Decl::Definition {
            name: n_bad_ba,
            level_params: Box::default(),
            ty: prop_b,
            val: type0_b,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bad_ba]),
        });
        for i in 0..400usize {
            let nm = intern_path(&mut bad, &["B", &format!("t_{i}")]);
            bad.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop_b,
                is_unsafe: false,
            });
        }
        bad.finalize_readonly();
        for workers in [1usize, 4] {
            let (outcome, _) = check_arena_v2(
                &bad,
                CheckConfig {
                    num_threads: workers,
                    ..CheckConfig::default()
                },
            );
            match outcome {
                KernelOutcome::Rejected(d) => {
                    assert_eq!(d.code, "TYPE_MISMATCH");
                    assert!(
                        d.detail.contains("ByteArray.getAsNat!"),
                        "expected ByteArray.getAsNat! rejection, got: {}",
                        d.detail
                    );
                }
                other => panic!("expected Rejected, got {other:?}"),
            }
        }
    }

    #[test]
    fn issue502_per_group_exact_once_and_earliest_error_across_steal_handoff_windows() {
        use std::sync::atomic::AtomicBool;
        use std::sync::{Condvar, Mutex};
        use std::time::{Duration, Instant};

        use crate::types::{
            ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode, RecursorInfo,
            RecursorRule, ReducibilityHints,
        };

        struct Gate {
            mu: Mutex<(bool, bool)>, // (open, aborted)
            cv: Condvar,
        }
        impl Gate {
            fn new(open: bool) -> Self {
                Self {
                    mu: Mutex::new((open, false)),
                    cv: Condvar::new(),
                }
            }
            fn open(&self) {
                let mut g = self.mu.lock().unwrap();
                g.0 = true;
                self.cv.notify_all();
            }
            fn abort_all(&self) {
                let mut g = self.mu.lock().unwrap();
                g.1 = true;
                self.cv.notify_all();
            }
            fn abort_if_closed(&self) {
                let mut g = self.mu.lock().unwrap();
                if !g.0 {
                    g.1 = true;
                    self.cv.notify_all();
                }
            }
            fn wait(&self, timeout: Duration) -> bool {
                let deadline = Instant::now() + timeout;
                let mut g = self.mu.lock().unwrap();
                while !g.0 && !g.1 {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return false;
                    }
                    let (ng, _) = self.cv.wait_timeout(g, rem).unwrap();
                    g = ng;
                }
                g.0 && !g.1
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum PauseMode {
            None,
            AfterStealBeforeReset,
            AfterResetBeforeFirstBatch,
            DuringFirstBatch,
        }

        fn verify_exact_once(n_groups: usize, finishes: &[(usize, bool)]) -> Result<(), String> {
            let mut counts = vec![0usize; n_groups];
            for &(gi, ok) in finishes {
                if !ok {
                    return Err(format!("group {gi} failed unexpectedly"));
                }
                counts[gi] += 1;
            }
            for (gi, &cnt) in counts.iter().enumerate() {
                if cnt != 1 {
                    return Err(format!("group {gi} completed {cnt} times (expected 1)"));
                }
            }
            Ok(())
        }

        // 1. Negative control: duplicate one group and drop an equal-sized group so total decl
        //    count matches, verifying per-group exact-once check still catches the bug.
        {
            let mut bogus: Vec<(usize, bool)> = (0..10).map(|gi| (gi, true)).collect();
            bogus[7] = (3, true); // group 3 twice, group 7 missing; total count still 10
            assert_eq!(bogus.len(), 10);
            let err = verify_exact_once(10, &bogus).unwrap_err();
            assert!(
                err.contains("completed 2 times") || err.contains("completed 0 times"),
                "unexpected negative-control error: {err}"
            );
        }

        // Helper building a mixed arena with single-decl groups, an inductive block, and an
        // optional outlier group + optional injected errors at specific group indices.
        let build_mixed_arena = |n_body_groups: usize, bad_positions: &[usize]| {
            let mut a = GlobalArena::new_uninterned();
            let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
            let p_nm = intern_path(&mut a, &["Base", "P"]);
            let p_c = a.intern_expr(ExprInput::Const {
                name: p_nm,
                levels: &[],
            });
            let q_nm = intern_path(&mut a, &["Base", "Q"]);
            let q_c = a.intern_expr(ExprInput::Const {
                name: q_nm,
                levels: &[],
            });
            let qv_nm = intern_path(&mut a, &["Base", "q_val"]);
            let qv_c = a.intern_expr(ExprInput::Const {
                name: qv_nm,
                levels: &[],
            });
            a.push_decl(Decl::Axiom {
                name: p_nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
            a.push_decl(Decl::Axiom {
                name: q_nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
            a.push_decl(Decl::Axiom {
                name: qv_nm,
                level_params: Box::default(),
                ty: q_c,
                is_unsafe: false,
            });
            // Mix in a real 1-ctor inductive block group so multi-decl groups are exercised.
            let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
            let lu = a.intern_level(LevelNode::Param(nu));
            let sort_u = a.intern_expr(ExprInput::Sort(lu));
            let ind_n = intern_path(&mut a, &["Mix", "UnitInd"]);
            let ctor_n = intern_path(&mut a, &["Mix", "UnitInd", "mk"]);
            let rec_n = intern_path(&mut a, &["Mix", "UnitInd", "rec"]);
            let ind_c = a.intern_expr(ExprInput::Const {
                name: ind_n,
                levels: &[],
            });
            let ctor_c = a.intern_expr(ExprInput::Const {
                name: ctor_n,
                levels: &[],
            });
            let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
            let b0 = a.intern_bvar(0);
            let b2 = a.intern_bvar(2);
            let mot_ty = a.intern_forall(nx, ind_c, sort_u, crate::types::BinderInfo::Default);
            let min_ty = a.intern_app(b0, ctor_c);
            let rec_ret = a.intern_app(b2, b0);
            let rec_ty = {
                let t = a.intern_forall(nx, ind_c, rec_ret, crate::types::BinderInfo::Default);
                let t = a.intern_forall(nx, min_ty, t, crate::types::BinderInfo::Default);
                a.intern_forall(nx, mot_ty, t, crate::types::BinderInfo::Default)
            };
            let rec_rhs = {
                let t = a.intern_lam(nx, min_ty, b0, crate::types::BinderInfo::Default);
                a.intern_lam(nx, mot_ty, t, crate::types::BinderInfo::Default)
            };
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: ind_n,
                    level_params: Box::default(),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([ind_n]),
                    ctors: Box::new([ctor_n]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ctor_n,
                    level_params: Box::default(),
                    ty: ind_c,
                    indep_ind: ind_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([nu]),
                    ty: rec_ty,
                    all: Box::new([ind_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: ctor_n,
                        nfields: 0,
                        rhs: rec_rhs,
                    }]),
                    k: true,
                    is_unsafe: false,
                }],
            );
            for i in 0..n_body_groups {
                let nm = intern_path(&mut a, &["Body", &format!("g_{i}")]);
                if bad_positions.contains(&i) {
                    a.push_decl(Decl::Definition {
                        name: nm,
                        level_params: Box::default(),
                        ty: p_c,
                        val: qv_c,
                        hints: ReducibilityHints::Opaque,
                        safety: DefinitionSafety::Safe,
                        all: Box::new([nm]),
                    });
                } else {
                    a.push_decl(Decl::Axiom {
                        name: nm,
                        level_params: Box::default(),
                        ty: prop,
                        is_unsafe: false,
                    });
                }
            }
            a.finalize_readonly();
            a
        };

        // 2. Deterministic 3-worker steal-handoff matrix across tail lengths {1, 2, 3, 65}
        //    and all pause points (None, AfterStealBeforeReset, AfterResetBeforeFirstBatch,
        //    DuringFirstBatch), repeated over 30 deterministic rounds.
        let timeout = Duration::from_secs(5);
        for round in 0..30usize {
            let tail_lens = if round == 0 {
                &[1usize, 2, 3, 65][..]
            } else {
                // Rotate across all 4 tail lengths every round so 30 rounds stay fast & complete.
                &[65usize, 3, 2, 1][round % 4..round % 4 + 1]
            };
            let modes = [
                PauseMode::None,
                PauseMode::AfterStealBeforeReset,
                PauseMode::AfterResetBeforeFirstBatch,
                PauseMode::DuringFirstBatch,
            ];
            for &tail_len in tail_lens {
                let a = build_mixed_arena(tail_len.saturating_sub(1), &[]);
                let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
                let view = owned.view(&a);
                let prim = Primitives::new(&view);
                let nats = SharedNaturals::default();
                let n_groups = view.groups.len();
                // Group 0 is priority outlier; remaining `tail_len + 2` groups live in `ordered`
                // (`Base.Q`, `Base.q_val`, `Mix.UnitInd`, plus `tail_len - 1` Body groups).
                let outliers = vec![0usize];
                let ordered: Vec<usize> = (1..n_groups).collect();
                let m = ordered.len();
                assert_eq!(m, tail_len + 2);

                for mode in modes {
                    // Worker 1 owns `[0, tail_len)` directly so victim remaining length is
                    // EXACTLY `tail_len` (1, 2, 3, or 65), while worker 0 gets `[tail_len, m)`
                    // (small 2-group partition it drains immediately before stealing from worker 1),
                    // and worker 2 starts empty `[m, m)` so it contests the handoff window!
                    let plan = LocalityChunkPlan {
                        outliers: outliers.clone(),
                        ordered: ordered.clone(),
                        active: vec![
                            PartitionState::new(tail_len, m),
                            PartitionState::new(0, tail_len),
                            PartitionState::new(m, m),
                        ],
                        pending_ranges: Vec::new(),
                        next_unclaimed: AtomicUsize::new(0),
                        any_place_from_decl: u32::MAX,
                    };
                    let outlier_next = AtomicUsize::new(0);
                    let earliest_err = AtomicU32::new(u32::MAX);

                    let w1_start = Gate::new(mode == PauseMode::None);
                    let w0_paused = Gate::new(false);
                    let w0_resume = Gate::new(mode == PauseMode::None);
                    let w2_start = Gate::new(mode == PauseMode::None);
                    let w0_did_steal = AtomicBool::new(false);
                    let w0_pause_armed = AtomicBool::new(mode != PauseMode::None);

                    let finishes: Mutex<Vec<(usize, bool)>> =
                        Mutex::new(Vec::with_capacity(n_groups));
                    let claim_log: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
                    let steal_log: Mutex<Vec<(usize, usize, usize, usize)>> =
                        Mutex::new(Vec::new());
                    let reset_log: Mutex<Vec<[usize; 5]>> = Mutex::new(Vec::new());

                    let hook = |wid: usize, ev: LocalityTestEvent| match ev {
                        LocalityTestEvent::StealUpperHalf { victim, s, e } => {
                            steal_log.lock().unwrap().push((wid, victim, s, e));
                            if wid == 0 && mode != PauseMode::None {
                                w0_did_steal.store(true, Ordering::Release);
                                if mode == PauseMode::AfterStealBeforeReset
                                    && w0_pause_armed.swap(false, Ordering::AcqRel)
                                {
                                    w0_paused.open();
                                    let _ = w0_resume.wait(timeout);
                                }
                            }
                        }
                        LocalityTestEvent::AfterReset {
                            rem_s,
                            rem_e,
                            batch_s,
                            batch_e,
                        } => {
                            reset_log
                                .lock()
                                .unwrap()
                                .push([wid, rem_s, rem_e, batch_s, batch_e]);
                            if wid == 0
                                && mode == PauseMode::AfterResetBeforeFirstBatch
                                && w0_pause_armed.swap(false, Ordering::AcqRel)
                            {
                                w0_paused.open();
                                let _ = w0_resume.wait(timeout);
                            }
                        }
                        LocalityTestEvent::EnterGroup { .. } => {
                            if wid == 0
                                && mode == PauseMode::DuringFirstBatch
                                && w0_did_steal.load(Ordering::Acquire)
                                && w0_pause_armed.swap(false, Ordering::AcqRel)
                            {
                                w0_paused.open();
                                let _ = w0_resume.wait(timeout);
                            }
                        }
                        LocalityTestEvent::FinishGroup { gi, ok } => {
                            finishes.lock().unwrap().push((gi, ok));
                        }
                        LocalityTestEvent::ClaimFront { s, e } => {
                            claim_log.lock().unwrap().push((wid, s, e));
                        }
                    };

                    // Coordinator guard inside `std::thread::scope` drops before `scope` joins
                    // worker threads on panic, immediately unblocking waiting workers.
                    struct Cleanup<'a>(&'a Gate, &'a Gate, &'a Gate, &'a Gate);
                    impl Drop for Cleanup<'_> {
                        fn drop(&mut self) {
                            self.0.abort_all();
                            self.1.abort_all();
                            self.2.abort_all();
                            self.3.abort_all();
                        }
                    }

                    std::thread::scope(|s| {
                        let _cleanup = Cleanup(&w1_start, &w0_paused, &w0_resume, &w2_start);
                        let h0 = s.spawn(|| {
                            let mut c = Check::new(&view, prim.clone(), &nats);
                            run_locality_worker_core(
                                &mut c,
                                &view.groups,
                                &plan,
                                0,
                                &outlier_next,
                                &earliest_err,
                                Some(&hook),
                            )
                        });
                        let h1 = s.spawn(|| {
                            assert!(w1_start.wait(timeout), "w1_start timed out");
                            let mut c = Check::new(&view, prim.clone(), &nats);
                            run_locality_worker_core(
                                &mut c,
                                &view.groups,
                                &plan,
                                1,
                                &outlier_next,
                                &earliest_err,
                                Some(&hook),
                            )
                        });
                        let h2 = s.spawn(|| {
                            assert!(w2_start.wait(timeout), "w2_start timed out");
                            let mut c = Check::new(&view, prim.clone(), &nats);
                            run_locality_worker_core(
                                &mut c,
                                &view.groups,
                                &plan,
                                2,
                                &outlier_next,
                                &earliest_err,
                                Some(&hook),
                            )
                        });

                        if mode != PauseMode::None {
                            // Wait for worker 0 to hit the targeted handoff pause point.
                            // Note: when `tail_len < 3` (`1` or `2`), `s + take == e`, so
                            // `AfterReset` is unreachable; release workers cleanly.
                            let expect_reset = tail_len >= 3;
                            if mode == PauseMode::AfterResetBeforeFirstBatch && !expect_reset {
                                w1_start.open();
                                w2_start.open();
                                w0_resume.open();
                            } else {
                                assert!(
                                    w0_paused.wait(timeout),
                                    "w0 failed to reach pause {mode:?} at tail_len={tail_len}"
                                );
                                // Release worker 1 (original partition owner) and worker 2
                                // (contending thief) while worker 0 is paused inside the window!
                                w1_start.open();
                                w2_start.open();
                                // Wait briefly via join of worker 1 & 2? No, worker 1 & 2 finish
                                // all unowned ranges immediately without waiting on worker 0!
                                let r1 = h1.join().unwrap();
                                let r2 = h2.join().unwrap();
                                assert!(
                                    r1.1.is_none(),
                                    "r1 err: {:?}",
                                    r1.1.map(|(d, e)| (d, e.into_kernel_error()))
                                );
                                assert!(
                                    r2.1.is_none(),
                                    "r2 err: {:?}",
                                    r2.1.map(|(d, e)| (d, e.into_kernel_error()))
                                );
                                // Now release worker 0 to complete its retained batch!
                                w0_resume.open();
                                let r0 = h0.join().unwrap();
                                assert!(
                                    r0.1.is_none(),
                                    "r0 err: {:?}",
                                    r0.1.map(|(d, e)| (d, e.into_kernel_error()))
                                );
                                return;
                            }
                        }
                        let r0 = h0.join().unwrap();
                        let r1 = h1.join().unwrap();
                        let r2 = h2.join().unwrap();
                        assert!(
                            r0.1.is_none(),
                            "r0 err: {:?}",
                            r0.1.map(|(d, e)| (d, e.into_kernel_error()))
                        );
                        assert!(
                            r1.1.is_none(),
                            "r1 err: {:?}",
                            r1.1.map(|(d, e)| (d, e.into_kernel_error()))
                        );
                        assert!(
                            r2.1.is_none(),
                            "r2 err: {:?}",
                            r2.1.map(|(d, e)| (d, e.into_kernel_error()))
                        );
                    });

                    let claims = claim_log.lock().unwrap();
                    let steals = steal_log.lock().unwrap();
                    assert!(
                        !claims.is_empty() || !steals.is_empty(),
                        "expected at least one claim_front or steal_upper_half interval"
                    );
                    for &(_, s, e) in claims.iter() {
                        assert!(s < e && e <= m, "invalid claim_front interval [{s}, {e})");
                    }
                    for &(_, _, s, e) in steals.iter() {
                        assert!(s < e && e <= m, "invalid steal interval [{s}, {e})");
                    }
                    drop(claims);
                    drop(steals);

                    // Verify 65-tail split arithmetic: thief takes upper half 33 ([32, 65)),
                    // retains first 2 ([32, 34)), and republishes remaining 31 ([34, 65))!
                    if tail_len == 65 && mode == PauseMode::AfterResetBeforeFirstBatch {
                        let steals = steal_log.lock().unwrap();
                        assert!(
                            steals
                                .iter()
                                .any(|&(w, v, s, e)| w == 0 && v == 1 && s == 32 && e == 65),
                            "tail_len=65 thief must steal upper half [32, 65), got {steals:?}"
                        );
                        let resets = reset_log.lock().unwrap();
                        assert!(
                            resets.iter().any(|&[w, rs, re, bs, be]| {
                                w == 0 && bs == 32 && be == 34 && rs == 34 && re == 65
                            }),
                            "tail_len=65 thief must retain [32,34) and republish [34,65), got {resets:?}"
                        );
                    }

                    let done = finishes.into_inner().unwrap();
                    verify_exact_once(n_groups, &done).unwrap_or_else(|msg| {
                        panic!("round={round} tail_len={tail_len} mode={mode:?}: {msg}")
                    });
                }
            }
        }

        // 3. Multi-error ordering test: release a LATER error (group 40) BEFORE an EARLIER error
        //    (group 10); verify every group `< 10` succeeded and reported earliest error matches
        //    serial execution identically.
        {
            let a = build_mixed_arena(50, &[6, 36]); // group indices 10 and 40 (offset by Base.P/Q/q_val + Mix.UnitInd)
            let (serial_out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: 1,
                    ..CheckConfig::default()
                },
            );
            let serial_err = match serial_out {
                KernelOutcome::Rejected(d) => d,
                other => panic!("expected serial Rejected, got {other:?}"),
            };
            assert!(serial_err.detail.contains("g_6"));

            let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
            let view = owned.view(&a);
            let prim = Primitives::new(&view);
            let nats = SharedNaturals::default();
            let n_groups = view.groups.len();
            let ordered: Vec<usize> = (0..n_groups).collect();

            let plan = LocalityChunkPlan {
                outliers: Vec::new(),
                ordered,
                active: vec![
                    PartitionState::new(0, 25),
                    PartitionState::new(25, n_groups),
                ],
                pending_ranges: Vec::new(),
                next_unclaimed: AtomicUsize::new(0),
                any_place_from_decl: u32::MAX,
            };
            let outlier_next = AtomicUsize::new(0);
            let earliest_err = AtomicU32::new(u32::MAX);
            let late_err_published = Gate::new(false);
            let worker0_checked_late_err = Gate::new(false);
            struct SingleCleanup<'a>(&'a Gate);
            impl Drop for SingleCleanup<'_> {
                fn drop(&mut self) {
                    self.0.abort_all();
                }
            }
            struct AbortIfClosed<'a>(&'a Gate);
            impl Drop for AbortIfClosed<'_> {
                fn drop(&mut self) {
                    self.0.abort_if_closed();
                }
            }
            let finishes: Mutex<Vec<(usize, bool)>> = Mutex::new(Vec::new());
            let entered_early_err = AtomicBool::new(false);

            let hook = |_wid: usize, ev: LocalityTestEvent| match ev {
                LocalityTestEvent::EnterGroup { gi } => {
                    if gi == 10 {
                        entered_early_err.store(true, Ordering::Release);
                    }
                }
                LocalityTestEvent::FinishGroup { gi, ok } => {
                    finishes.lock().unwrap().push((gi, ok));
                    if gi == 9 && ok {
                        // Hold worker 0 strictly BEFORE entering group 10 (before `run_batch`
                        // checks `g.first >= earliest_err`) until worker 1 has published
                        // group 40's later error into `earliest_err`.
                        assert!(
                            late_err_published.wait(timeout),
                            "late error failed to publish first"
                        );
                        assert_eq!(
                            earliest_err.load(Ordering::Acquire),
                            view.groups[40].first,
                            "earliest_err must already reflect group 40 before worker 0 proceeds to group 10"
                        );
                        worker0_checked_late_err.open();
                    } else if gi == 40 && !ok {
                        late_err_published.open();
                        // Hold worker 1 from stealing `[10..25)` and overwriting `earliest_err`
                        // with group 10 before worker 0 observes group 40's `earliest_err`.
                        assert!(
                            worker0_checked_late_err.wait(timeout),
                            "worker 0 failed to observe group 40 earliest_err"
                        );
                    }
                }
                _ => {}
            };

            let mut best: Option<(u32, V2Error)> = None;
            std::thread::scope(|s| {
                let _late_cleanup = SingleCleanup(&late_err_published);
                let _checked_cleanup = SingleCleanup(&worker0_checked_late_err);
                let h0 = s.spawn(|| {
                    let _h0_abort = AbortIfClosed(&worker0_checked_late_err);
                    let mut c = Check::new(&view, prim.clone(), &nats);
                    run_locality_worker_core(
                        &mut c,
                        &view.groups,
                        &plan,
                        0,
                        &outlier_next,
                        &earliest_err,
                        Some(&hook),
                    )
                });
                let h1 = s.spawn(|| {
                    let _h1_abort = AbortIfClosed(&late_err_published);
                    let mut c = Check::new(&view, prim.clone(), &nats);
                    run_locality_worker_core(
                        &mut c,
                        &view.groups,
                        &plan,
                        1,
                        &outlier_next,
                        &earliest_err,
                        Some(&hook),
                    )
                });
                let (_, e0) = h0.join().unwrap();
                let (_, e1) = h1.join().unwrap();
                for err in [e0, e1].into_iter().flatten() {
                    record_earliest_err(&mut best, err.0, err.1);
                }
            });

            assert!(
                entered_early_err.load(Ordering::Acquire),
                "worker 0 must still enter earlier group 10 after later group 40 published earliest_err"
            );
            let (err_decl, err) = best.expect("must report earliest error");
            assert_eq!(err_decl, view.groups[10].first);
            let ke = err.into_kernel_error();
            assert_eq!(ke.code, serial_err.code);
            assert_eq!(ke.detail, serial_err.detail);

            // Every group strictly before serial first error (0..10) must have succeeded!
            let done = finishes.into_inner().unwrap();
            for gi in 0..10 {
                assert!(
                    done.contains(&(gi, true)),
                    "group {gi} before earliest error must complete with Ok, done={done:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::{ExprInput, GlobalArena};
    use crate::source::OwnedProgram;
    use crate::types::{Decl, LevelId, LevelNode, NameId};
    use crate::CheckPolicy;

    fn intern_path(a: &mut GlobalArena, segs: &[&str]) -> NameId {
        let mut cur = NameId::ANONYMOUS;
        for &s in segs {
            cur = a.intern_name_str(cur, s);
        }
        cur
    }

    #[test]
    fn issue589_compute_pin_end_advances_past_utf8_encode_valid_after() {
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l1));

        let n_nat = intern_path(&mut a, &["Nat"]);
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let n_ba = intern_path(&mut a, &["ByteArray"]);
        a.push_decl(Decl::Axiom {
            name: n_ba,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let n_semi = intern_path(&mut a, &["semiOutParam"]);
        a.push_decl(Decl::Axiom {
            name: n_semi,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        for i in 0..1_100usize {
            let nm = intern_path(
                &mut a,
                &["Mod", &format!("Sub{}", i % 7), &format!("d_{i}")],
            );
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let mut prim = Primitives::new(&view);
        assert_eq!(prim.utf8_encode_valid_after, u32::MAX);
        assert_eq!(
            compute_pin_end(&view, &view.groups, &prim),
            3,
            "uncertified utf8_encode_valid_after (u32::MAX) must keep pin_end at synthesized prefix"
        );

        // When `prim.utf8_encode_valid_after` points to a later declaration `view.groups[50].first`,
        // `compute_pin_end`, `try_related_order`, and `LocalityChunkPlan::build_with_related` MUST
        // advance `pin_end` strictly past `utf8_encode_valid_after` so `AnyPlace` cannot reuse
        // cached `memo[Val::Str].ty` from a group `> utf8_encode_valid_after` on an earlier group.
        prim.utf8_encode_valid_after = view.groups[50].first;
        assert_eq!(
            compute_pin_end(&view, &view.groups, &prim),
            51,
            "compute_pin_end must advance strictly past prim.utf8_encode_valid_after"
        );
        let (ord, pin_end) = try_related_order(&view, &view.groups, &prim)
            .expect("RelatedOrder must still activate on >1024-decl arena");
        assert_eq!(pin_end, 51);
        assert_eq!(&ord[..51], &(0..51).collect::<Vec<_>>()[..]);

        #[cfg(feature = "native-io")]
        {
            let plan = LocalityChunkPlan::build_with_related(&view, &view.groups, &prim, 4);
            assert_eq!(
                plan.any_place_from_decl, view.groups[51].first,
                "AnyPlace boundary must sit strictly after prim.utf8_encode_valid_after"
            );
        }
    }

    #[cfg(feature = "native-io")]
    fn build_issue596_nat_rec_arena(
        include_bad_early_proj: bool,
        include_heavy_tail_thm: bool,
    ) -> (GlobalArena, NameId, NameId, NameId) {
        use crate::types::{
            BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelNode, RecursorInfo,
            RecursorRule, ReducibilityHints,
        };
        let mut a = GlobalArena::new_uninterned();
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = a.intern_level(LevelNode::Param(u));
        let lv = a.intern_level(LevelNode::Param(v));
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.intern_sort(l0);
        let type0 = a.intern_sort(l1);
        let su = a.intern_sort(lu);
        let sv = a.intern_sort(lv);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);

        // Eq.{u}
        let eq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let eq_refl = a.intern_name_str(eq, "refl");
        let eq_rec = a.intern_name_str(eq, "rec");
        let eq_u = a.intern_const(eq, &[lu]);
        let eq_refl_u = a.intern_const(eq_refl, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        let eq_refl_ty = {
            let app = a.intern_app(eq_u, b1);
            let app = a.intern_app(app, b0);
            let app = a.intern_app(app, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, app, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        let motive_eq_ty = {
            let eq_axy = a.intern_app(eq_u, b2);
            let eq_axy = a.intern_app(eq_axy, b1);
            let eq_axy = a.intern_app(eq_axy, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, eq_axy, sv, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, b1, t, BinderInfo::Default)
        };
        let minor_eq_ty = {
            let r = a.intern_app(eq_refl_u, b2);
            let r = a.intern_app(r, b1);
            let m = a.intern_app(b0, b1);
            a.intern_app(m, r)
        };
        let eq_rec_ty = {
            let tgt = a.intern_app(b3, b1);
            let tgt = a.intern_app(tgt, b0);
            let eq_h = a.intern_app(eq_u, b4);
            let eq_h = a.intern_app(eq_h, b3);
            let eq_h = a.intern_app(eq_h, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, eq_h, tgt, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b3, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, minor_eq_ty, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, motive_eq_ty, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        let eq_rec_rhs = {
            let t = a.intern_lam(NameId::ANONYMOUS, minor_eq_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, motive_eq_ty, t, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_lam(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: eq,
                level_params: vec![u].into_boxed_slice(),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: vec![eq].into_boxed_slice(),
                ctors: vec![eq_refl].into_boxed_slice(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: eq_refl,
                level_params: vec![u].into_boxed_slice(),
                ty: eq_refl_ty,
                indep_ind: eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: eq_rec,
                level_params: vec![v, u].into_boxed_slice(),
                ty: eq_rec_ty,
                all: vec![eq].into_boxed_slice(),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecursorRule {
                    ctor: eq_refl,
                    nfields: 0,
                    rhs: eq_rec_rhs,
                }]
                .into_boxed_slice(),
                k: true,
                is_unsafe: false,
            }],
        );

        // Nat : Type 0
        let nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero = a.intern_name_str(nat, "zero");
        let succ = a.intern_name_str(nat, "succ");
        let rec = a.intern_name_str(nat, "rec");
        let nc = a.intern_const(nat, &[]);
        let zc = a.intern_const(zero, &[]);
        let sc = a.intern_const(succ, &[]);
        let rc = a.intern_const(rec, &[lu]);
        let nat_to_nat = a.intern_forall(NameId::ANONYMOUS, nc, nc, BinderInfo::Default);
        let motive_ty = a.intern_forall(NameId::ANONYMOUS, nc, su, BinderInfo::Default);
        let z_ty = a.intern_app(b0, zc);
        let s_motive_n = a.intern_app(b2, b0);
        let s_succ_n = a.intern_app(sc, b1);
        let s_motive_sn = a.intern_app(b3, s_succ_n);
        let s_inner = a.intern_forall(
            NameId::ANONYMOUS,
            s_motive_n,
            s_motive_sn,
            BinderInfo::Default,
        );
        let s_ty = a.intern_forall(NameId::ANONYMOUS, nc, s_inner, BinderInfo::Default);
        let t_ret = a.intern_app(b3, b0);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, nc, t_ret, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, s_ty, rec_ty, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, z_ty, rec_ty, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, motive_ty, rec_ty, BinderInfo::Default);
        let rhs0 = a.intern_lam(NameId::ANONYMOUS, s_ty, b1, BinderInfo::Default);
        let rhs0 = a.intern_lam(NameId::ANONYMOUS, z_ty, rhs0, BinderInfo::Default);
        let rhs0 = a.intern_lam(NameId::ANONYMOUS, motive_ty, rhs0, BinderInfo::Default);
        let rec_call = a.intern_app(rc, b3);
        let rec_call = a.intern_app(rec_call, b2);
        let rec_call = a.intern_app(rec_call, b1);
        let rec_call = a.intern_app(rec_call, b0);
        let s_call = a.intern_app(b1, b0);
        let s_call = a.intern_app(s_call, rec_call);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, nc, s_call, BinderInfo::Default);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, s_ty, rhs1, BinderInfo::Default);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, z_ty, rhs1, BinderInfo::Default);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, motive_ty, rhs1, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![nat].into_boxed_slice(),
                ctors: vec![zero, succ].into_boxed_slice(),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: zero,
                    level_params: Box::default(),
                    ty: nc,
                    indep_ind: nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ,
                    level_params: Box::default(),
                    ty: nat_to_nat,
                    indep_ind: nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec,
                level_params: vec![u].into_boxed_slice(),
                ty: rec_ty,
                all: vec![nat].into_boxed_slice(),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecursorRule {
                        ctor: zero,
                        nfields: 0,
                        rhs: rhs0,
                    },
                    RecursorRule {
                        ctor: succ,
                        nfields: 1,
                        rhs: rhs1,
                    },
                ]
                .into_boxed_slice(),
                k: false,
                is_unsafe: false,
            }],
        );

        // Simple 1-field structure `BoxNat` so we can form a genuine `PROJ_NAME_MISMATCH`.
        let box_n = a.intern_name_str(NameId::ANONYMOUS, "BoxNat");
        let box_mk = a.intern_name_str(box_n, "mk");
        let box_rec = a.intern_name_str(box_n, "rec");
        let box_c = a.intern_const(box_n, &[]);
        let box_mk_c = a.intern_const(box_mk, &[]);
        let box_mk_ty = a.intern_forall(NameId::ANONYMOUS, nc, box_c, BinderInfo::Default);
        let box_mot_ty = a.intern_forall(NameId::ANONYMOUS, box_c, su, BinderInfo::Default);
        let box_mk_b0 = a.intern_app(box_mk_c, b0);
        let box_min_ret = a.intern_app(b1, box_mk_b0);
        let box_min_ty = a.intern_forall(NameId::ANONYMOUS, nc, box_min_ret, BinderInfo::Default);
        let box_rec_ty = {
            let ret = a.intern_app(b2, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, box_c, ret, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, box_min_ty, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, box_mot_ty, t, BinderInfo::Default)
        };
        let box_rec_rhs = {
            let call = a.intern_app(b1, b0);
            let t = a.intern_lam(NameId::ANONYMOUS, nc, call, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, box_min_ty, t, BinderInfo::Default);
            a.intern_lam(NameId::ANONYMOUS, box_mot_ty, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![box_n].into_boxed_slice(),
                ctors: vec![box_mk].into_boxed_slice(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: box_mk,
                level_params: Box::default(),
                ty: box_mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: box_rec,
                level_params: vec![u].into_boxed_slice(),
                ty: box_rec_ty,
                all: vec![box_n].into_boxed_slice(),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecursorRule {
                    ctor: box_mk,
                    nfields: 1,
                    rhs: box_rec_rhs,
                }]
                .into_boxed_slice(),
                k: false,
                is_unsafe: false,
            }],
        );

        // Unaccelerated linear Nat iterator `MySlow.iter : Nat -> Nat -> Nat`
        // (`MySlow.iter n x = x + n` via `Nat.rec`, taking O(n) steps in both NbE and Compute).
        let slow_iter = intern_path(&mut a, &["MySlow", "iter"]);
        let slow_iter_ty = a.intern_forall(NameId::ANONYMOUS, nc, nat_to_nat, BinderInfo::Default);
        let rec1 = a.intern_const(rec, &[l1]);
        let mot_const_nat = a.intern_lam(NameId::ANONYMOUS, nc, nc, BinderInfo::Default);
        let succ_ih = a.intern_app(sc, b0);
        let step_lam = a.intern_lam(NameId::ANONYMOUS, nc, succ_ih, BinderInfo::Default);
        let step_lam = a.intern_lam(NameId::ANONYMOUS, nc, step_lam, BinderInfo::Default);
        let iter_body = a.intern_app(rec1, mot_const_nat);
        let iter_body = a.intern_app(iter_body, b0); // base = x
        let iter_body = a.intern_app(iter_body, step_lam);
        let iter_body = a.intern_app(iter_body, b1); // major = n
        let iter_val = a.intern_lam(NameId::ANONYMOUS, nc, iter_body, BinderInfo::Default);
        let iter_val = a.intern_lam(NameId::ANONYMOUS, nc, iter_val, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: slow_iter,
            level_params: Box::default(),
            ty: slow_iter_ty,
            val: iter_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![slow_iter].into_boxed_slice(),
        });

        // Exponential blowup def `MySlow.exp : Nat -> Nat` (`exp 0 = 1`, `exp (n+1) = iter (exp n) (exp n)`)
        // so `exp 30` takes >2^30 steps if uncancelled!
        let slow_exp = intern_path(&mut a, &["MySlow", "exp"]);
        let slow_iter_c = a.intern_const(slow_iter, &[]);
        let exp_step_body = a.intern_app(slow_iter_c, b0);
        let exp_step_body = a.intern_app(exp_step_body, b0);
        let exp_step = a.intern_lam(NameId::ANONYMOUS, nc, exp_step_body, BinderInfo::Default);
        let exp_step = a.intern_lam(NameId::ANONYMOUS, nc, exp_step, BinderInfo::Default);
        let n1 = a.intern_nat_u64(1);
        let exp_body = a.intern_app(rec1, mot_const_nat);
        let exp_body = a.intern_app(exp_body, n1);
        let exp_body = a.intern_app(exp_body, exp_step);
        let exp_body = a.intern_app(exp_body, b0);
        let exp_val = a.intern_lam(NameId::ANONYMOUS, nc, exp_body, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: slow_exp,
            level_params: Box::default(),
            ty: nat_to_nat,
            val: exp_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: vec![slow_exp].into_boxed_slice(),
        });

        if include_bad_early_proj {
            // Early invalid declaration with `PROJ_NAME_MISMATCH`: projects `Eq` off `BoxNat.mk 0`.
            let bad_n = intern_path(&mut a, &["BadEarly", "projMismatch"]);
            let box0 = a.intern_app(box_mk_c, zc);
            let bad_proj = a.intern_proj(eq, 0, box0);
            a.push_decl(Decl::Definition {
                name: bad_n,
                level_params: Box::default(),
                ty: nc,
                val: bad_proj,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: vec![bad_n].into_boxed_slice(),
            });
        }

        // Pad with filler decls so `LocalityChunkPlan::build` splits across multiple workers.
        let p_ax = intern_path(&mut a, &["Pad", "P"]);
        let p_c = a.intern_const(p_ax, &[]);
        let hp_ax = intern_path(&mut a, &["Pad", "hp"]);
        let hp_c = a.intern_const(hp_ax, &[]);
        a.push_decl(Decl::Axiom {
            name: p_ax,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: hp_ax,
            level_params: Box::default(),
            ty: p_c,
            is_unsafe: false,
        });
        for i in 0..48usize {
            let nm = intern_path(&mut a, &["Pad", &format!("ok_{i}")]);
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::default(),
                ty: p_c,
                val: hp_c,
                all: vec![nm].into_boxed_slice(),
            });
        }

        if include_heavy_tail_thm {
            // Tail outlier `Eq.refl` theorem invoking `MySlow.exp 30`: without cancellation a
            // sibling worker promoted into `plan.outliers` spins for tens of seconds!
            let slow_exp_c = a.intern_const(slow_exp, &[]);
            let n30 = a.intern_nat_u64(30);
            let lhs = a.intern_app(slow_exp_c, n30);
            let eq1 = a.intern_const(eq, &[l1]);
            let thm_ty = a.intern_app(eq1, nc);
            let thm_ty = a.intern_app(thm_ty, lhs);
            let thm_ty = a.intern_app(thm_ty, zc);
            let refl1 = a.intern_const(eq_refl, &[l1]);
            let thm_val = a.intern_app(refl1, nc);
            let thm_val = a.intern_app(thm_val, zc);
            let tail_n = intern_path(&mut a, &["Tail", "heavySpin"]);
            a.push_decl(Decl::Theorem {
                name: tail_n,
                level_params: Box::default(),
                ty: thm_ty,
                val: thm_val,
                all: vec![tail_n].into_boxed_slice(),
            });
        }

        a.finalize_readonly();
        (a, slow_iter, slow_exp, nat)
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn issue596_check_cancels_via_check_heap_capacity_slow_and_respects_bound() {
        let (arena, slow_iter, _, _) = build_issue596_nat_rec_arena(false, false);
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let naturals = SharedNaturals::default();

        // `MySlow.iter 8000 0` crosses the 16,384-step `check_heap_capacity_slow` boundary
        // while finishing cleanly in ~3 ms when uncancelled.
        let earliest = AtomicU32::new(50);
        let mut checker = Check::new(&view, prim.clone(), &naturals);
        checker.limit = view.decls.len() as u32;
        let iter_v = checker.v(crate::Val::Const(slow_iter.0, 0));
        let n8000 = checker.v(crate::Val::Small(8_000));
        let z0 = checker.v(crate::Val::Small(0));
        let call = checker.apps(iter_v, &[n8000, z0]);

        // Later declaration (`cancel_bound = 100 >= earliest 50`) MUST cancel promptly.
        checker.set_cancel(Some(&earliest), 100);
        let res = checker.whnf(call);
        assert_eq!(
            res,
            Err(V2Error::CANCELLED),
            "later worker (bound 100 >= earliest 50) must cancel via check_heap_capacity_slow"
        );

        // Earlier declaration (`cancel_bound = 10 < earliest 50`) MUST NOT cancel!
        let mut checker_early = Check::new(&view, prim, &naturals);
        checker_early.limit = view.decls.len() as u32;
        let iter_v2 = checker_early.v(crate::Val::Const(slow_iter.0, 0));
        let n8000_2 = checker_early.v(crate::Val::Small(8_000));
        let z0_2 = checker_early.v(crate::Val::Small(0));
        let call2 = checker_early.apps(iter_v2, &[n8000_2, z0_2]);
        checker_early.set_cancel(Some(&earliest), 10);
        assert!(
            checker_early.whnf(call2).is_ok(),
            "earlier worker (bound 10 < earliest 50) must NOT be cancelled"
        );
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn issue596_compute_machine_cancels_promptly_only_for_later_decls() {
        let (arena, slow_iter, _, _) = build_issue596_nat_rec_arena(false, false);
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let naturals = SharedNaturals::default();

        // `MySlow.iter 30_000 0` crosses the 65,536-fuel `check_fuel_or_cancel` boundary
        // while finishing cleanly in a few milliseconds when uncancelled.
        let earliest = AtomicU32::new(50);
        let mut checker = Check::new(&view, prim.clone(), &naturals);
        checker.limit = view.decls.len() as u32;
        let iter_v = checker.v(crate::Val::Const(slow_iter.0, 0));
        let n30k = checker.v(crate::Val::Small(30_000));
        let z0 = checker.v(crate::Val::Small(0));
        let call = checker.apps(iter_v, &[n30k, z0]);

        // Later declaration (`cancel_bound = 100 >= earliest 50`) MUST cancel inside compute::Machine.
        checker.set_cancel(Some(&earliest), 100);
        let res = checker.compute(call);
        assert_eq!(
            res,
            Err(V2Error::CANCELLED),
            "compute::Machine must cancel when earliest <= cancel_bound"
        );

        // Earlier declaration (`cancel_bound = 10 < earliest 50`) MUST NOT cancel and must return 30_000!
        let mut checker_early = Check::new(&view, prim, &naturals);
        checker_early.limit = view.decls.len() as u32;
        let iter_v2 = checker_early.v(crate::Val::Const(slow_iter.0, 0));
        let n30k_2 = checker_early.v(crate::Val::Small(30_000));
        let z0_2 = checker_early.v(crate::Val::Small(0));
        let call2 = checker_early.apps(iter_v2, &[n30k_2, z0_2]);
        checker_early.set_cancel(Some(&earliest), 10);
        let got = checker_early
            .compute(call2)
            .expect("earlier worker must not cancel in compute");
        assert_eq!(
            got.map(|v| checker_early.node(v)),
            Some(crate::Val::Small(30_000))
        );
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn issue596_parallel_worker_cancels_spinning_sibling_and_preserves_earliest_error() {
        let (arena, _, _, _) = build_issue596_nat_rec_arena(true, true);

        // 1. CLI parallel path (`check_arena_v2`) across -j 1, 2, 4 must reject promptly with
        //    `PROJ_NAME_MISMATCH` on `BadEarly.projMismatch` (never hang, never report CANCELLED).
        for threads in [1usize, 2, 4] {
            let start = Instant::now();
            let cfg = CheckConfig {
                num_threads: threads,
                ..CheckConfig::default()
            };
            let (outcome, _) = check_arena_v2(&arena, cfg);
            let elapsed = start.elapsed();
            assert!(
                elapsed < Duration::from_secs(3),
                "threads={threads}: parallel verification hung for {elapsed:?}"
            );
            match outcome {
                KernelOutcome::Rejected(err) => {
                    assert_eq!(err.code, "PROJ_NAME_MISMATCH", "threads={threads}: {err:?}");
                    assert!(
                        err.detail.contains("BadEarly.projMismatch"),
                        "threads={threads}: expected BadEarly.projMismatch, got {}",
                        err.detail
                    );
                }
                other => panic!("threads={threads}: expected PROJ_NAME_MISMATCH, got {other:?}"),
            }
        }

        // 2. `V2Session` multi-worker `--serve-kproof` ephemeral delta path must also reject
        //    promptly and cleanly roll back!
        let (mut base_arena, _, slow_exp, _) = build_issue596_nat_rec_arena(false, false);
        let base_cfg = CheckConfig {
            num_threads: 2,
            ..CheckConfig::default()
        };
        let (sess_res, _) = crate::V2Session::from_arena(&base_arena, base_cfg);
        let mut session = sess_res.expect("valid base arena must create V2Session");
        let base_ckpt = base_arena.checkpoint();

        // Append an invalid early delta decl + padding + spinning heavy tail theorem to base_arena.
        let eq = base_arena.lookup_name_path(&["Eq"]).unwrap();
        let eq_refl = base_arena.lookup_name_path(&["Eq", "refl"]).unwrap();
        let nat = base_arena.lookup_name_path(&["Nat"]).unwrap();
        let zero = base_arena.lookup_name_path(&["Nat", "zero"]).unwrap();
        let box_mk = base_arena.lookup_name_path(&["BoxNat", "mk"]).unwrap();
        let pad_p = base_arena.lookup_name_path(&["Pad", "P"]).unwrap();
        let pad_hp = base_arena.lookup_name_path(&["Pad", "hp"]).unwrap();
        let l1 = base_arena.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let nc = base_arena.intern_const(nat, &[]);
        let zc = base_arena.intern_const(zero, &[]);
        let box_mk_c = base_arena.intern_const(box_mk, &[]);
        let box0 = base_arena.intern_app(box_mk_c, zc);
        let bad_proj = base_arena.intern_proj(eq, 0, box0);
        let bad_delta = intern_path(&mut base_arena, &["DeltaBad", "projMismatch"]);
        base_arena.push_decl(Decl::Definition {
            name: bad_delta,
            level_params: Box::default(),
            ty: nc,
            val: bad_proj,
            hints: crate::types::ReducibilityHints::Regular(1),
            safety: crate::types::DefinitionSafety::Safe,
            all: vec![bad_delta].into_boxed_slice(),
        });
        let p_c = base_arena.intern_const(pad_p, &[]);
        let hp_c = base_arena.intern_const(pad_hp, &[]);
        for i in 0..24usize {
            let nm = intern_path(&mut base_arena, &["DeltaPad", &format!("ok_{i}")]);
            base_arena.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::default(),
                ty: p_c,
                val: hp_c,
                all: vec![nm].into_boxed_slice(),
            });
        }
        let slow_exp_c = base_arena.intern_const(slow_exp, &[]);
        let n30 = base_arena.intern_nat_u64(30);
        let lhs = base_arena.intern_app(slow_exp_c, n30);
        let eq1 = base_arena.intern_const(eq, &[l1]);
        let thm_ty = base_arena.intern_app(eq1, nc);
        let thm_ty = base_arena.intern_app(thm_ty, lhs);
        let thm_ty = base_arena.intern_app(thm_ty, zc);
        let refl1 = base_arena.intern_const(eq_refl, &[l1]);
        let thm_val = base_arena.intern_app(refl1, nc);
        let thm_val = base_arena.intern_app(thm_val, zc);
        let delta_tail = intern_path(&mut base_arena, &["DeltaTail", "heavySpin"]);
        base_arena.push_decl(Decl::Theorem {
            name: delta_tail,
            level_params: Box::default(),
            ty: thm_ty,
            val: thm_val,
            all: vec![delta_tail].into_boxed_slice(),
        });

        for threads in [2usize, 4] {
            let start = Instant::now();
            let (outcome, _) = session.check_delta_ephemeral_with_policy(
                &base_arena,
                threads,
                &[],
                &[],
                CheckPolicy::StrictArena,
            );
            let elapsed = start.elapsed();
            session.rollback_delta();
            assert!(
                elapsed < Duration::from_secs(3),
                "V2Session threads={threads}: hung for {elapsed:?}"
            );
            match outcome {
                KernelOutcome::Rejected(err) => {
                    assert_eq!(err.code, "PROJ_NAME_MISMATCH");
                    assert!(err.detail.contains("DeltaBad.projMismatch"));
                }
                other => panic!(
                    "V2Session threads={threads}: expected PROJ_NAME_MISMATCH, got {other:?}"
                ),
            }
        }
        base_arena.rollback(base_ckpt);
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn issue600_run_scoped_workers_panic_takes_precedence_over_later_best_err() {
        for panic_worker in [0usize, 1usize] {
            let cancel = AtomicU32::new(u32::MAX);
            let barrier = PhaseBarrier::new(2);
            let res = run_scoped_workers(
                "issue600-panic-test",
                0..2usize,
                Some(&barrier),
                &[&cancel],
                |wid, _| {
                    if wid == panic_worker {
                        panic!("simulated worker panic");
                    } else {
                        (
                            1,
                            Some((
                                100,
                                V2Error::invalid("LATER_ERR", "later decl must not mask panic"),
                            )),
                        )
                    }
                },
            );
            let err = res.expect_err("worker panic must return Err");
            match err.into_outcome() {
                KernelOutcome::Declined(msg) => {
                    assert!(
                        msg.contains("kernel_v2 worker thread panicked"),
                        "panic_worker={panic_worker}: unexpected declined msg: {msg}"
                    );
                }
                other => panic!(
                    "panic_worker={panic_worker}: expected Declined(panicked), got {other:?}"
                ),
            }
            assert_eq!(
                cancel.load(Ordering::Acquire),
                0,
                "panic_worker={panic_worker}: WorkerAbortGuard must cancel siblings"
            );
            assert!(
                !barrier.wait(),
                "panic_worker={panic_worker}: WorkerAbortGuard must abort barrier"
            );
        }
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn issue600_slot_runners_mark_all_used_slots_dirty_on_failure() {
        let (arena, _, _, _) = build_issue596_nat_rec_arena(true, false);
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 4).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let naturals = SharedNaturals::default();
        let mut slots: Vec<WorkerSlot> = (0..4).map(|_| WorkerSlot::new()).collect();
        let res =
            run_durable_wave_with_slots(&view, &view.groups, &[], &prim, &naturals, &mut slots, 4);
        assert!(res.is_err(), "arena with BadEarly.projMismatch must fail");
        for (i, slot) in slots.iter().enumerate() {
            assert!(
                slot.dirty,
                "slot {i} must be marked dirty when run_durable_wave_with_slots returns Err"
            );
        }

        // Also verify `run_theorems_with_slots` marks all `slots[..eff]` dirty on partial failure.
        let mut thm_arena = build_issue596_nat_rec_arena(false, false).0;
        let pad_p = thm_arena.lookup_name_path(&["Pad", "P"]).unwrap();
        let pad_hp = thm_arena.lookup_name_path(&["Pad", "hp"]).unwrap();
        let zero = thm_arena.lookup_name_path(&["Nat", "zero"]).unwrap();
        let p_c = thm_arena.intern_const(pad_p, &[]);
        let hp_c = thm_arena.intern_const(pad_hp, &[]);
        let zc = thm_arena.intern_const(zero, &[]);
        let mut extras = Vec::new();
        for i in 0..16usize {
            let nm = intern_path(&mut thm_arena, &["WaveThm", &format!("t_{i}")]);
            // Make one late theorem ill-typed (`0 : Pad.P`) while all others pass fast.
            let val = if i == 12 { zc } else { hp_c };
            extras.push(Decl::Theorem {
                name: nm,
                level_params: Box::default(),
                ty: p_c,
                val,
                all: vec![nm].into_boxed_slice(),
            });
        }
        thm_arena.extra_theorems = extras;
        thm_arena.finalize_readonly();
        let owned_t = OwnedProgram::from_arena(&thm_arena, CheckPolicy::StrictArena, 4).unwrap();
        let view_t = owned_t.view(&thm_arena);
        let prim_t = Primitives::new(&view_t);
        let mut slots_t: Vec<WorkerSlot> = (0..4).map(|_| WorkerSlot::new()).collect();
        let res_t = run_theorems_with_slots(
            &view_t,
            &view_t.extra_theorems,
            &prim_t,
            &naturals,
            &mut slots_t,
            4,
        );
        assert!(res_t.is_err(), "bad extra theorem must fail");
        for (i, slot) in slots_t.iter().enumerate() {
            assert!(
                slot.dirty,
                "slot {i} must be marked dirty when run_theorems_with_slots returns Err"
            );
        }
    }
}
