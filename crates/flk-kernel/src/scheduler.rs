//! Dual-queue Heavy-LPT / contiguous work-stealing scheduler and scoped worker pools.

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
        let plan = DualQueuePlan::build(program, groups, eff);
        let q1_next = AtomicUsize::new(0);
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
                    run_dual_queue_worker(
                        &mut checker,
                        groups,
                        &plan,
                        worker_id,
                        &q1_next,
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
    // Lowering and pre-validation are complete; drop 16B `expr_hot` + hash tables before checking!
    arena.release_expr_hot_and_tables();

    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(&program, &prim, &naturals, workers);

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

    let checked_res: R<usize> = run_program_phases(&program, &prim, &naturals, workers);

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
        let mut checker =
            Check::with_heap(program, prim.clone(), naturals, Heap::for_workers(1), None);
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
        run_parallel_program_phases(program, prim, naturals, eff, has_partials, has_extras)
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
    fn compute_proof_bonus(
        &self,
        program: &ProgramView<'_>,
        ty: E,
        mut rhs: E,
        delta_e: u64,
    ) -> u64 {
        if self.eq_refl.is_none()
            && self.of_decide.is_none()
            && self.decide.is_none()
            && self.bv_verify.is_none()
        {
            return 4;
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
                        return 8192;
                    }
                    if k == self.eq_refl {
                        if delta_e >= 256 || n_lams == 0 {
                            // Keep computational `rfl` theorems (ground or large-delta) in Queue 1
                            // while preventing trivial syntactic `x = x` theorems from thrashing Q1.
                            let tn = program.expr(ty);
                            if tn.tag() == TAG_APP {
                                let lhs_app = program.expr(tn.a());
                                if lhs_app.tag() == TAG_APP && lhs_app.b() == tn.b() {
                                    return 4;
                                }
                            }
                            return 4096;
                        }
                        // Quantified `fun ... => Eq.refl _` theorems with non-syntactic Eq types
                        // on small compute-heavy corpora (e.g. reachability) still benefit from Q1
                        // when their body references definitions; otherwise keep them in Q2.
                        if program.groups.len() < 16_384 {
                            return 4096;
                        }
                    }
                    return 4;
                }
                _ => return 4,
            }
        }
        4
    }
}

/// O(1)-amortized static cost estimate for a verification group (inductive block or decl).
#[cfg(feature = "native-io")]
fn estimate_group_weight(
    program: &ProgramView<'_>,
    g: source::Group,
    prev_max_e: &mut u32,
    heavy_heads: &HeavyProofHeads,
) -> u64 {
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
    if let Some(rhs) = thm_rhs {
        bonus = heavy_heads.compute_proof_bonus(program, first.ty, rhs, delta_e);
    }
    delta_e.saturating_add(bonus)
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

#[cfg(feature = "native-io")]
pub(crate) struct DualQueuePlan {
    /// Queue 1 (Heavy-LPT): indices into `groups`, sorted descending by static weight.
    pub(crate) heavy: Vec<usize>,
    /// Queue 2 (Contiguous Equal-Weight Macro-Partitions): remaining indices into `groups`, strictly ascending.
    pub(crate) light: Vec<usize>,
    /// One contiguous partition per worker covering `0..light.len()`, with lock-free tail stealing.
    pub(crate) partitions: Vec<PartitionState>,
}

#[cfg(feature = "native-io")]
impl DualQueuePlan {
    fn make_partitions(
        light: &[usize],
        weights: Option<&[u64]>,
        workers: usize,
    ) -> Vec<PartitionState> {
        let w_cnt = workers.max(1);
        let q2_len = light.len();
        let mut parts = Vec::with_capacity(w_cnt);
        if q2_len == 0 {
            for _ in 0..w_cnt {
                parts.push(PartitionState::new(0, 0));
            }
            return parts;
        }
        if w_cnt == 1 || q2_len < w_cnt {
            parts.push(PartitionState::new(0, q2_len));
            for _ in 1..w_cnt {
                parts.push(PartitionState::new(q2_len, q2_len));
            }
            return parts;
        }
        let Some(ws) = weights else {
            let mut start = 0usize;
            for w in 0..w_cnt {
                let end = ((w + 1) * q2_len) / w_cnt;
                parts.push(PartitionState::new(start, end));
                start = end;
            }
            return parts;
        };
        let total_w: u128 = light.iter().map(|&gi| u128::from(ws[gi].max(1))).sum();
        let mut start = 0usize;
        let mut acc = 0u128;
        let mut idx = 0usize;
        for w in 0..w_cnt {
            if w + 1 == w_cnt {
                parts.push(PartitionState::new(start, q2_len));
                break;
            }
            let target = (total_w * ((w + 1) as u128)) / (w_cnt as u128);
            while idx < q2_len && acc < target {
                acc += u128::from(ws[light[idx]].max(1));
                idx += 1;
            }
            parts.push(PartitionState::new(start, idx));
            start = idx;
        }
        parts
    }

    pub(crate) fn build(
        program: &ProgramView<'_>,
        groups: &[source::Group],
        workers: usize,
    ) -> Self {
        let n = groups.len();
        if workers <= 1 || n < 16 {
            let light: Vec<usize> = (0..n).collect();
            let partitions = Self::make_partitions(&light, None, workers);
            return Self {
                heavy: Vec::new(),
                light,
                partitions,
            };
        }
        let mut weights = Vec::with_capacity(n);
        let mut prev_max_e = 0u32;
        let mut sum = 0u64;
        let heavy_heads = HeavyProofHeads::from_program(program);
        for &g in groups {
            let w = estimate_group_weight(program, g, &mut prev_max_e, &heavy_heads);
            weights.push(w);
            sum = sum.saturating_add(w);
        }
        let avg = sum / (n as u64);
        let heavy_threshold = avg.saturating_mul(2).max(32);
        let k_max = (workers.saturating_mul(16))
            .min(n / 4)
            .max(workers.saturating_mul(2))
            .min(256)
            .min(n);

        let mut heavy_pairs: Vec<(usize, u64)> = Vec::new();
        for (idx, &w) in weights.iter().enumerate() {
            if w >= heavy_threshold {
                heavy_pairs.push((idx, w));
            }
        }
        if heavy_pairs.is_empty() {
            let light: Vec<usize> = (0..n).collect();
            let partitions = Self::make_partitions(&light, Some(&weights), workers);
            return Self {
                heavy: Vec::new(),
                light,
                partitions,
            };
        }
        if heavy_pairs.len() > k_max {
            heavy_pairs
                .select_nth_unstable_by(k_max, |a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            heavy_pairs.truncate(k_max);
        }
        heavy_pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut is_heavy = vec![false; n];
        let mut heavy = Vec::with_capacity(heavy_pairs.len());
        for (idx, _) in heavy_pairs {
            is_heavy[idx] = true;
            heavy.push(idx);
        }
        let mut light = Vec::with_capacity(n - heavy.len());
        for (idx, &h) in is_heavy.iter().enumerate() {
            if !h {
                light.push(idx);
            }
        }
        let partitions = Self::make_partitions(&light, Some(&weights), workers);
        Self {
            heavy,
            light,
            partitions,
        }
    }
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
#[cfg(feature = "native-io")]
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
    has_partials: bool,
    has_extras: bool,
) -> R<usize> {
    let plan = DualQueuePlan::build(program, &program.groups, workers);
    let q1_next = AtomicUsize::new(0);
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
                Heap::for_workers(workers),
                None,
            );

            // Phase 1: Safe groups (Dual-Queue Heavy-LPT + Contiguous Equal-Weight Q2).
            let (checked_g, err_g) = run_dual_queue_worker(
                &mut checker,
                &program.groups,
                &plan,
                worker_id,
                &q1_next,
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
    let plan = DualQueuePlan::build(program, groups, workers);
    let q1_next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);
    run_scoped_workers("kernel-v2", 0..workers, None, |worker_id, _| {
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_workers(workers),
            None,
        );
        run_dual_queue_worker(
            &mut checker,
            groups,
            &plan,
            worker_id,
            &q1_next,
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
