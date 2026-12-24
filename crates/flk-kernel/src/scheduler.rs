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
use crate::source::{self, DeclEntry, OwnedProgram, ProgramView};
#[cfg(feature = "native-io")]
use crate::source::{DeclKind, E, TAG_APP, TAG_CONST, TAG_LAM};
use crate::types::KernelOutcome;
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
    if groups.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(groups.len());
    if eff <= 1 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        let mut checked = 0usize;
        for &g in groups {
            checked += checker.check_group(g)?;
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_groups(program, groups, prim, naturals, eff)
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
    if partials.is_empty() {
        return Ok(0);
    }
    // Pass 2a (all types) MUST complete before Pass 2b (all bodies) so cross-partial
    // references (`csimp` signatures) only observe validated `Sort` types.
    let eff = workers.min(partials.len());
    if eff <= 1 || partials.len() < 16 {
        let mut checker = Check::new(program, prim.clone(), naturals);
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
        run_parallel_entries(program, partials, prim, naturals, eff, |c, d| {
            c.check_partial_type(d)
        })?;
        run_parallel_entries(program, partials, prim, naturals, eff, |c, d| {
            c.check_partial_body(d)
        })?;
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
    if entries.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(entries.len());
    if eff <= 1 || entries.len() < 8 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in entries {
            checker.check_extra_theorem(d)?;
        }
        return Ok(entries.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(program, entries, prim, naturals, eff, |c, d| {
            c.check_extra_theorem(d)
        })?;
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
            heap.clear_for_wave_reuse();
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
/// unified spawn-error / barrier-abort handling, deterministic earliest-error
/// aggregation, and panic detection.
#[cfg(feature = "native-io")]
fn run_scoped_workers<W, F>(
    name_prefix: &str,
    workers: W,
    abort_barrier: Option<&PhaseBarrier>,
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
        let mut spawn_guard = abort_barrier.map(|barrier| BarrierAbortGuard {
            barrier,
            armed: true,
        });
        let mut joins = Vec::with_capacity(workers.len());
        for (worker_id, item) in workers.enumerate() {
            let join = std::thread::Builder::new()
                .name(format!("{name_prefix}-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || work(worker_id, item))
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }
        if let Some(guard) = spawn_guard.as_mut() {
            guard.armed = false;
        }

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
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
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
        let mut total_checked = run_scoped_workers(
            "kernel-v2-w",
            slots[..eff].iter_mut(),
            Some(&barrier),
            |worker_id, slot| {
                let mut guard = BarrierAbortGuard {
                    barrier: &barrier,
                    armed: true,
                };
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
                    slot.put_back(checker.h, checker.compute, err_g.is_some());
                    guard.armed = false;
                    return (checked_g, err_g);
                }
                if has_groups {
                    if !barrier.wait() {
                        slot.put_back(checker.h, checker.compute, true);
                        guard.armed = false;
                        return (checked_g, err_g);
                    }
                    if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                        slot.put_back(checker.h, checker.compute, true);
                        guard.armed = false;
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
                    guard.armed = false;
                    return (checked_g, err_2a);
                }
                if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                    slot.put_back(checker.h, checker.compute, true);
                    guard.armed = false;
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
                slot.put_back(checker.h, checker.compute, err_2b.is_some());
                guard.armed = false;
                (checked_g, err_2b)
            },
        )?;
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
        checker.h.clear_for_wave_reuse();
        slots[0].put_back(checker.h, None, false);
        return res;
    }

    #[cfg(feature = "native-io")]
    {
        let next = AtomicUsize::new(0);
        let earliest_err = AtomicU32::new(u32::MAX);
        run_scoped_workers(
            "kernel-v2-t",
            slots[..eff].iter_mut(),
            None,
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
                checker.h.clear_for_wave_reuse();
                slot.put_back(checker.h, None, false);
                (0, err_opt)
            },
        )?;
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
    if !arena.extra_theorems.is_empty() {
        let should_validate = config.policy == crate::CheckPolicy::OleanLibrary
            || {
                let wk = crate::arena::intern::WellKnownNames::from_arena(arena);
                !arena
                .decls
                .iter()
                .any(|d| matches!(d, crate::types::Decl::Axiom { name, .. } if wk.is_decline_axiom(*name)))
            };
        if should_validate {
            if let Err(outcome) = validate_extra_theorems_against_arena(
                arena,
                &arena.extra_theorems,
                arena.decls.len(),
            ) {
                stats.dag_time = setup_start.elapsed();
                return (outcome, stats);
            }
            if let Err(outcome) =
                check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
            {
                stats.dag_time = setup_start.elapsed();
                return (outcome, stats);
            }
        }
    }
    let owned = match OwnedProgram::from_arena_consuming(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };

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
            let audit_view = crate::audit_support::AuditProgramView::new(&program);
            if let Err(err) = post_check(&audit_view) {
                return (KernelOutcome::Rejected(err), stats);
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
    if eff <= 1 {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_workers_with_budget(1, session_budget_mib),
            None,
        );
        let mut checked = 0usize;
        for &g in program.groups.iter() {
            checked += checker.check_group(g)?;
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
struct BarrierAbortGuard<'a> {
    barrier: &'a PhaseBarrier,
    armed: bool,
}

#[cfg(feature = "native-io")]
impl Drop for BarrierAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.abort();
        }
    }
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
            return Self {
                outliers: Vec::new(),
                ordered,
                active,
            };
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
        let max_outliers = (w.saturating_mul(2)).min(n / 4).min(16);
        if candidates.is_empty() || max_outliers == 0 {
            let raw_ordered: Vec<usize> = (0..n).collect();
            let (ordered, active) =
                Self::build_name_tree_partitions(program, groups, &raw_ordered, Some(&weights), w);
            return Self {
                outliers: Vec::new(),
                ordered,
                active,
            };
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
        Self {
            outliers,
            ordered,
            active,
        }
    }
}

/// Worker loop for Name-Tree / Neighboring-Declaration Locality Scheduling:
/// 1. Extreme compute/giant outliers (ascending `g.first`, zero intra-phase clears).
/// 2. Own contiguous Name-Tree partition drained in tapered ascending chunks (`claim_front`,
///    strictly ascending `g.first` -> zero visibility-monotonicity `Heap::clear()` wipes).
/// 3. End-of-corpus upper-half work-stealing across remaining active partitions (preferring
///    forward steals, and guarding any backward steal with `Heap::clear()` for soundness).
#[cfg(feature = "native-io")]
pub(crate) fn run_locality_worker(
    checker: &mut Check<'_>,
    groups: &[source::Group],
    plan: &LocalityChunkPlan,
    worker_id: usize,
    outlier_next: &AtomicUsize,
    earliest_err: &AtomicU32,
) -> (usize, Option<(u32, V2Error)>) {
    let mut checked = 0usize;
    let mut best_err: Option<(u32, V2Error)> = None;
    let mut max_decl = 0u32;

    // Phase A: Extreme outliers (strictly ascending `g.first`).
    let out_len = plan.outliers.len();
    if out_len > 0 {
        loop {
            let pos = outlier_next.fetch_add(1, Ordering::Relaxed);
            if pos >= out_len {
                break;
            }
            let g = groups[plan.outliers[pos]];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            if g.first < max_decl {
                checker.h.clear();
            }
            max_decl = g.first;
            match checker.check_group(g) {
                Ok(n) => checked += n,
                Err(e) => {
                    earliest_err.fetch_min(g.first, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, g.first, e);
                    break;
                }
            }
        }
    }

    let ordered_len = plan.ordered.len();
    if ordered_len == 0 {
        return (checked, best_err);
    }

    // Tapered contiguous chunk ceiling: up to 2,048 neighboring groups on large corpora
    // (`mathlib`, `cslib`), scaling down cleanly on medium/small corpora while `claim_front`
    // (`rem / 16`) tapers smoothly to 1 near each partition's tail.
    let max_owner_batch: usize = if ordered_len < 512 {
        16
    } else if ordered_len < 16_384 {
        64
    } else if ordered_len < 128_000 {
        512
    } else {
        2_048
    };

    let mut run_batch = |checker: &mut Check<'_>, max_decl: &mut u32, s: usize, e: usize| {
        if s >= e {
            return;
        }
        let first_decl = groups[plan.ordered[s]].first;
        if first_decl >= earliest_err.load(Ordering::Acquire) {
            return;
        }
        if first_decl < *max_decl {
            checker.h.clear();
            *max_decl = 0;
        }
        for &gi in &plan.ordered[s..e] {
            let g = groups[gi];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            *max_decl = g.first;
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

    // Phase B & C: Drain own Name-Tree partition monotonically in ascending tapered chunks,
    // then steal upper halves from the busiest remaining victim (preferring forward steals).
    let num_parts = plan.active.len();
    loop {
        if let Some(my_part) = plan.active.get(worker_id) {
            while let Some((s, e)) = my_part.claim_front(max_owner_batch) {
                if groups[plan.ordered[s]].first >= earliest_err.load(Ordering::Acquire) {
                    my_part.clear_empty();
                    break;
                }
                run_batch(checker, &mut max_decl, s, e);
            }
        }
        if num_parts <= 1 {
            break;
        }
        let err_bound = earliest_err.load(Ordering::Acquire);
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
            if head_decl >= err_bound {
                continue;
            }
            if head_decl >= max_decl && rem > best_fwd_rem {
                best_fwd_rem = rem;
                best_fwd_victim = Some(v);
            }
            if rem > best_any_rem {
                best_any_rem = rem;
                best_any_victim = Some(v);
            }
        }
        let victim = match (best_fwd_victim, best_any_victim) {
            (Some(fv), _) if best_fwd_rem >= 2 || best_any_rem <= 2 => fv,
            (_, Some(av)) => av,
            (Some(fv), None) => fv,
            (None, None) => break,
        };
        if let Some((s, e)) = plan.active[victim].steal_upper_half() {
            if groups[plan.ordered[s]].first < earliest_err.load(Ordering::Acquire) {
                let rem = e - s;
                let take = (rem / 16).clamp(1, max_owner_batch).min(rem);
                if s + take < e {
                    if let Some(my_part) = plan.active.get(worker_id) {
                        my_part.reset(s + take, e);
                    } else {
                        run_batch(checker, &mut max_decl, s, e);
                        continue;
                    }
                }
                run_batch(checker, &mut max_decl, s, s + take);
            }
        }
    }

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
fn run_tapered_entries_worker<F>(
    checker: &mut Check<'_>,
    entries: &[DeclEntry],
    workers: usize,
    next: &AtomicUsize,
    earliest_err: &AtomicU32,
    check_one: &F,
) -> Option<(u32, V2Error)>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()>,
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
                if let Err(e) = check_one(checker, entry) {
                    earliest_err.fetch_min(idx_u32, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, idx_u32, e);
                    break;
                }
            }
        }
    }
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
    let plan = LocalityChunkPlan::build(program, &program.groups, workers);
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

    let mut total_checked =
        run_scoped_workers("kernel-v2", 0..workers, Some(&barrier), |worker_id, _| {
            let mut guard = BarrierAbortGuard {
                barrier: &barrier,
                armed: true,
            };
            let mut checker = Check::with_heap(
                program,
                prim.clone(),
                naturals,
                Heap::for_workers_with_budget(workers, session_budget_mib),
                None,
            );

            // Phase 1: Safe groups (Name-tree / neighboring-declaration locality scheduler).
            let (checked_g, err_g) = run_locality_worker(
                &mut checker,
                &program.groups,
                &plan,
                worker_id,
                &outlier_next,
                &g_earliest_err,
            );
            if !need_barrier {
                guard.armed = false;
                return (checked_g, err_g);
            }
            if !barrier.wait() {
                guard.armed = false;
                return (checked_g, err_g);
            }
            if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                guard.armed = false;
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
                    guard.armed = false;
                    return (checked_g, err_2a);
                }
                if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                    guard.armed = false;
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
                    guard.armed = false;
                    return (checked_g, err_2b);
                }
                if !barrier.wait() {
                    guard.armed = false;
                    return (checked_g, err_2b);
                }
                if p2b_earliest_err.load(Ordering::Acquire) != u32::MAX {
                    guard.armed = false;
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
            guard.armed = false;
            (checked_g, err_3)
        })?;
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
) -> R<usize> {
    let plan = LocalityChunkPlan::build(program, groups, workers);
    let outlier_next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);
    run_scoped_workers("kernel-v2", 0..workers, None, |worker_id, _| {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_workers(workers),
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
    })
}

#[cfg(feature = "native-io")]
pub(crate) fn run_parallel_entries<F>(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    check_one: F,
) -> R<()>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()> + Sync,
{
    let next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);
    let check_one = &check_one;
    run_scoped_workers("kernel-v2-e", 0..workers, None, |_worker_id, _| {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_workers(workers),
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
    })?;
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
            for part in &plan.active {
                let (h, t) = part.snapshot();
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
}
