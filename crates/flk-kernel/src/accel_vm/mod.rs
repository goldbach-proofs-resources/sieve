//! Ring 1 Optional Acceleration Subsystem (`accel_vm`).
//!
//! Strictly separated from Ring 0 (`crate::tcb_core`): every module here is compiled out
//! under `--no-default-features --features minimal-tcb`, replaced by minimal Ring 0 stubs
//! (zero-sized caches, pure `num_bigint::BigUint` fallback, and strict sequential checking).
//!
//! - `compute/`: demand-driven call-by-need scalar evaluator & structural separator (`compute-accel`).
//! - `code_store`: Two-tier lock-free L1 (`WorkerAccelCache`) / L2 (`SharedCodeStore`) bytecode cache (`accel-vm`).
//! - `plan_vm`: Hot-gated register-machine bytecode compiler & executor for `DEF_PLAN` and `RET_PLAN` (`accel-vm`).
//! - `cases_vm`: `NAME_FLAG_CASES_CANDIDATE`-gated decision-tree WHNF reducer for `casesOn`/`recOn`/`ite`/`cond` (`accel-vm`).
//! - `quick_ind`: Accept-only direct `SrcNode` inductive recursor verifier (`accel-vm`).
//! - `nat_fast`: Karatsuba/NTT/Lehmer-GCD big-integer arithmetic (`accel-vm`; moved out of `flk-ir`).
//! - `prim_cert`: bounded symbolic primitive certifier (`prim-cert`, implied by `accel-vm` and `flk-builtins-audit`).
//! - `telescope`: compiled `Pi` telescope matcher (`TelePatNode`, `SharedTele`) & `GroupFact` prefix cache (`accel-vm`).
//! - `copies`: alpha-isomorphic binder copy canonicalizer (`accel-vm`).
//! - `scheduler`: `RelatedOrder` + `GroupInstances` + `LocalityChunkPlan` + `AnyPlace` parallel pool (`accel-vm`).

pub(crate) mod compute;

#[cfg(feature = "accel-vm")]
pub(crate) mod cases_vm;
#[cfg(feature = "accel-vm")]
pub(crate) mod code_store;
#[cfg(feature = "accel-vm")]
pub(crate) mod copies;
#[cfg(feature = "accel-vm")]
pub(crate) mod eq_accel;
#[cfg(feature = "accel-vm")]
pub(crate) mod nat_accel;
#[cfg(any(feature = "accel-vm", feature = "compute-accel"))]
pub mod nat_fast;
#[cfg(feature = "accel-vm")]
pub(crate) mod plan_vm;
#[cfg(feature = "prim-cert")]
pub(crate) mod prim_cert;
#[cfg(feature = "accel-vm")]
pub(crate) mod quick_ind;
#[cfg(feature = "accel-vm")]
pub(crate) mod reduce_accel;
#[cfg(feature = "accel-vm")]
pub(crate) mod scheduler;
#[cfg(feature = "accel-vm")]
pub(crate) mod telescope;

#[cfg(feature = "accel-vm")]
#[allow(unused_imports)]
pub(crate) use self::code_store::{
    FastPrefixSlot, ProjDefCacheSlot, ProjStepSlot, SharedCodeStore, SlowPrefixSlot,
    WorkerAccelCache, FAST_PREFIX_BITS, FAST_PREFIX_LEN, HEAD_RET_BITS, HEAD_RET_LEN,
    PROJ_DEF_BF_BIT, PROJ_DEF_BF_KNOWN_BIT, PROJ_DEF_BITS, PROJ_DEF_EXTRA_BIT, PROJ_DEF_LEN,
    PROJ_DEF_PEELED_MASK, PROJ_STEP_BITS, PROJ_STEP_LEN, SLOW_PREFIX_BITS, SLOW_PREFIX_LEN,
};

/// Pure-`num_bigint` Ring 0 fallback for `nat_fast` when neither `accel-vm` nor
/// `compute-accel` is enabled.
#[cfg(not(any(feature = "accel-vm", feature = "compute-accel")))]
pub mod nat_fast {
    use num_bigint::BigUint;
    use num_traits::{One, ToPrimitive, Zero};

    /// Unified native `Nat` bit-width cap (`16,777,216` bits = `2 MiB`).
    pub const MAX_NAT_RESULT_BITS: u64 = 1 << 24;

    #[derive(Clone, Debug, Eq, PartialEq)]
    pub enum NatVal {
        Small(u64),
        Big(BigUint),
    }

    #[inline]
    pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    #[inline]
    pub fn add_big_small_ref(big: &BigUint, k: u64) -> BigUint {
        big + k
    }

    #[inline]
    pub fn sub_big_small_ref(big: &BigUint, k: u64) -> NatVal {
        let rhs = BigUint::from(k);
        if *big <= rhs {
            NatVal::Small(0)
        } else {
            NatVal::from_biguint(big - rhs)
        }
    }

    pub fn shift_left_big_u32_checked(big: &BigUint, bits: u32) -> Option<BigUint> {
        if big.is_zero() {
            return Some(BigUint::zero());
        }
        if big.bits().checked_add(u64::from(bits))? > MAX_NAT_RESULT_BITS {
            return None;
        }
        Some(big << (bits as usize))
    }

    impl NatVal {
        #[inline]
        pub fn from_biguint(b: BigUint) -> Self {
            match b.to_u64() {
                Some(v) => Self::Small(v),
                None => Self::Big(b),
            }
        }

        #[inline]
        pub fn to_biguint(&self) -> BigUint {
            match self {
                Self::Small(v) => BigUint::from(*v),
                Self::Big(b) => b.clone(),
            }
        }

        #[inline]
        pub fn bit_len(&self) -> u64 {
            match self {
                Self::Small(0) => 0,
                Self::Small(v) => u64::from(64 - v.leading_zeros()),
                Self::Big(b) => b.bits(),
            }
        }

        #[inline]
        pub fn beq(&self, other: &Self) -> bool {
            self == other
        }

        #[inline]
        pub fn ble(&self, other: &Self) -> bool {
            match (self, other) {
                (Self::Small(a), Self::Small(b)) => a <= b,
                (Self::Small(_), Self::Big(_)) => true,
                (Self::Big(_), Self::Small(_)) => false,
                (Self::Big(a), Self::Big(b)) => a <= b,
            }
        }

        pub fn add(&self, other: &Self) -> Self {
            Self::from_biguint(self.to_biguint() + other.to_biguint())
        }

        pub fn sub(&self, other: &Self) -> Self {
            let a = self.to_biguint();
            let b = other.to_biguint();
            if a <= b {
                Self::Small(0)
            } else {
                Self::from_biguint(a - b)
            }
        }

        pub fn mul(&self, other: &Self) -> Self {
            Self::from_biguint(self.to_biguint() * other.to_biguint())
        }

        pub fn div(&self, other: &Self) -> Self {
            let b = other.to_biguint();
            if b.is_zero() {
                Self::Small(0)
            } else {
                Self::from_biguint(self.to_biguint() / b)
            }
        }

        pub fn mod_(&self, other: &Self) -> Self {
            let b = other.to_biguint();
            if b.is_zero() {
                self.clone()
            } else {
                Self::from_biguint(self.to_biguint() % b)
            }
        }

        pub fn gcd(&self, other: &Self) -> Self {
            let mut a = self.to_biguint();
            let mut b = other.to_biguint();
            while !b.is_zero() {
                let r = &a % &b;
                a = b;
                b = r;
            }
            Self::from_biguint(a)
        }

        pub fn land(&self, other: &Self) -> Self {
            Self::from_biguint(self.to_biguint() & other.to_biguint())
        }

        pub fn lor(&self, other: &Self) -> Self {
            Self::from_biguint(self.to_biguint() | other.to_biguint())
        }

        pub fn xor(&self, other: &Self) -> Self {
            Self::from_biguint(self.to_biguint() ^ other.to_biguint())
        }

        pub fn shift_right(&self, other: &Self) -> Self {
            let shift = match other {
                Self::Small(k) => *k,
                Self::Big(_) => return Self::Small(0),
            };
            if shift >= self.bit_len() {
                return Self::Small(0);
            }
            Self::from_biguint(self.to_biguint() >> (shift as usize))
        }

        pub fn checked_pow(&self, exp: &Self) -> Option<Self> {
            let e = match exp {
                Self::Small(k) => u32::try_from(*k).ok()?,
                Self::Big(_) => return None,
            };
            if e == 0 {
                return Some(Self::Small(1));
            }
            let mut base = self.to_biguint();
            if base.is_zero() {
                return Some(Self::Small(0));
            }
            if base.is_one() {
                return Some(Self::Small(1));
            }
            let mut res = BigUint::one();
            let mut rem = e;
            loop {
                if (rem & 1) != 0 {
                    if res.bits().saturating_add(base.bits()).saturating_sub(1)
                        > MAX_NAT_RESULT_BITS
                    {
                        return None;
                    }
                    res *= &base;
                    if res.bits() > MAX_NAT_RESULT_BITS {
                        return None;
                    }
                }
                rem >>= 1;
                if rem == 0 {
                    break;
                }
                if base.bits().saturating_mul(2).saturating_sub(1) > MAX_NAT_RESULT_BITS {
                    return None;
                }
                base = &base * &base;
                if base.bits() > MAX_NAT_RESULT_BITS {
                    return None;
                }
            }
            Some(Self::from_biguint(res))
        }
    }
}

/// Zero-size Ring 0 stub for `copies` when `accel-vm` is compiled out.
#[cfg(not(feature = "accel-vm"))]
pub(crate) mod copies {
    #[derive(Default)]
    pub(crate) struct CopyCache;

    impl CopyCache {
        pub(crate) const DEFAULT_MEMO_BITS: u32 = 0;
        pub(crate) const DEFAULT_DEDUP_BITS: u32 = 0;
        #[inline(always)]
        pub(crate) fn with_bits(_memo_bits: u32, _dedup_bits: u32) -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn clear(&mut self) {}

        #[inline(always)]
        pub(crate) fn drop_storage(&mut self) {}
    }
}

/// Zero-size Ring 0 stub for `telescope` when `accel-vm` is compiled out.
#[cfg(not(feature = "accel-vm"))]
pub(crate) mod telescope {
    #[derive(Default)]
    pub(crate) struct TelescopeTable;

    impl TelescopeTable {
        #[inline(always)]
        pub(crate) fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn clear(&mut self) {}
    }
}

/// Zero-size Ring 0 stubs for `SharedCodeStore`, `WorkerAccelCache`, `PlanVm`, `CasesVm`,
/// and `quick_ind` when `accel-vm` is compiled out (`--no-default-features --features minimal-tcb`).
#[cfg(not(feature = "accel-vm"))]
mod ring0_vm_stubs {
    use crate::source::{Group, List, Name, E};
    use crate::{Check, R, V};

    #[derive(Default)]
    pub(crate) struct SharedCodeStore;

    impl SharedCodeStore {
        #[inline(always)]
        pub(crate) const fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn reset_all(&mut self) {}
    }

    #[derive(Default)]
    pub(crate) struct WorkerAccelCache;

    impl WorkerAccelCache {
        pub(crate) const DEFAULT_EVP_BITS: u32 = 0;

        #[inline(always)]
        pub(crate) const fn with_evp_bits(_evp_target_bits: u32) -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn invalidate_prefix_caches(&mut self) {}

        #[inline(always)]
        pub(crate) fn clear_evp(&mut self) {}

        #[inline(always)]
        pub(crate) fn clear_ephemeral(&mut self) {}

        #[inline(always)]
        pub(crate) fn drop_storage(&mut self) {}

        #[inline(always)]
        pub(crate) fn drop_caches_keep_plans(&mut self, _evp_target_bits: u32) {}

        #[inline(always)]
        pub(crate) fn drop_ephemeral_keep_durable(&mut self, _evp_target_bits: u32) {}

        #[inline(always)]
        pub(crate) fn clear_plans(&mut self) {}
    }

    impl Check<'_> {
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn try_delta_def_plan_v(
            &mut self,
            _decl_ix: usize,
            _rhs: E,
            _params: List,
            _us: List,
            _args_start: usize,
            _args_len: usize,
            _is_bf_fast: bool,
        ) -> Option<V> {
            None
        }

        #[inline(always)]
        pub(crate) fn try_cases_vm_step(&mut self, _v: V, _head_name: Name) -> Option<V> {
            None
        }

        #[inline(always)]
        pub(crate) fn try_quick_inductive(&mut self, _g: Group) -> R<bool> {
            Ok(false)
        }
    }
}

#[cfg(not(feature = "accel-vm"))]
pub(crate) use self::ring0_vm_stubs::{SharedCodeStore, WorkerAccelCache};

/// Minimal Ring 0 `prim_cert` stub when `prim-cert` is compiled out.
#[cfg(not(feature = "prim-cert"))]
pub(crate) mod prim_cert {
    use crate::source::{ProgramView, E};

    #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
    pub struct CertifiedNatOps;

    #[inline]
    pub(crate) fn expr_is_closed_bvars(p: &ProgramView<'_>, e: E) -> bool {
        let u = p.uses(e);
        (u & crate::source::BVAR_MASK) == 0
    }
}

/// Strict sequential Ring 0 scheduler when `accel-vm` is compiled out (`minimal-tcb`).
/// Zero `RelatedOrder`, zero `GroupInstances`, zero `LocalityChunkPlan`, zero `AnyPlace`,
/// and zero work-stealing threads: every declaration is checked strictly in file order.
#[cfg(not(feature = "accel-vm"))]
pub(crate) mod scheduler {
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
    use crate::types::KernelOutcome;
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
    pub(crate) fn resolve_threads(_requested: usize) -> usize {
        1
    }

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
                heap.clear_for_new_program();
                if let Some(c) = compute.as_mut() {
                    c.clear_for_new_program();
                }
                self.dirty = false;
            }
            (heap, compute)
        }

        pub(crate) fn put_back(
            &mut self,
            mut heap: Heap,
            mut compute: Option<ComputeScratch>,
            dirty: bool,
        ) {
            if dirty {
                heap.clear_for_new_program();
                if let Some(c) = compute.as_mut() {
                    c.clear_for_new_program();
                }
            }
            self.heap = Some(heap);
            self.compute = compute;
            self.dirty = false;
        }
    }

    pub(crate) fn run_groups(
        program: &ProgramView<'_>,
        groups: &[source::Group],
        prim: &Primitives,
        naturals: &SharedNaturals,
        _workers: usize,
    ) -> R<usize> {
        if groups.is_empty() {
            return Ok(0);
        }
        let mut checker = Check::new(program, prim.clone(), naturals);
        let mut checked = 0usize;
        for &g in groups {
            checked += checker.check_group(g)?;
        }
        Ok(checked)
    }

    pub(crate) fn run_compiler_partials(
        program: &ProgramView<'_>,
        partials: &[DeclEntry],
        prim: &Primitives,
        naturals: &SharedNaturals,
        _workers: usize,
    ) -> R<usize> {
        if partials.is_empty() {
            return Ok(0);
        }
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in partials {
            checker.check_partial_type(d)?;
        }
        for &d in partials {
            checker.check_partial_body(d)?;
        }
        Ok(partials.len())
    }

    pub(crate) fn run_theorems(
        program: &ProgramView<'_>,
        entries: &[DeclEntry],
        prim: &Primitives,
        naturals: &SharedNaturals,
        _workers: usize,
    ) -> R<usize> {
        if entries.is_empty() {
            return Ok(0);
        }
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in entries {
            checker.check_extra_theorem(d)?;
        }
        Ok(entries.len())
    }

    pub(crate) fn run_durable_wave_with_slots(
        program: &ProgramView<'_>,
        groups: &[source::Group],
        partials: &[DeclEntry],
        prim: &Primitives,
        naturals: &SharedNaturals,
        slots: &mut [WorkerSlot],
        _workers: usize,
    ) -> R<usize> {
        let has_partials = program.first_decline.is_none() && !partials.is_empty();
        if groups.is_empty() && !has_partials {
            return Ok(0);
        }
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
                checker.h.clear();
                if let Some(c) = checker.compute.as_mut() {
                    c.clear_for_new_program();
                }
                checked += partials.len();
            }
            Ok(checked)
        })();
        slots[0].put_back(checker.h, checker.compute, res.is_err());
        res
    }

    pub(crate) fn run_theorems_with_slots(
        program: &ProgramView<'_>,
        entries: &[DeclEntry],
        prim: &Primitives,
        naturals: &SharedNaturals,
        slots: &mut [WorkerSlot],
        _workers: usize,
    ) -> R<usize> {
        if entries.is_empty() {
            return Ok(0);
        }
        let (heap, compute) = slots[0].take_clean();
        let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);
        let res = (|| -> R<usize> {
            for &d in entries {
                checker.check_extra_theorem(d)?;
            }
            Ok(entries.len())
        })();
        checker.h.clear_for_wave_reuse();
        slots[0].put_back(checker.h, None, res.is_err());
        res
    }

    pub(crate) fn run_program_phases(
        program: &ProgramView<'_>,
        prim: &Primitives,
        naturals: &SharedNaturals,
        _workers: usize,
        session_budget_mib: usize,
    ) -> R<usize> {
        let has_partials = program.first_decline.is_none() && !program.compiler_partials.is_empty();
        let has_extras = program.first_decline.is_none() && !program.extra_theorems.is_empty();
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
                checker.h.clear();
            }
        }
        if has_extras {
            for &d in program.extra_theorems.iter() {
                checker.check_extra_theorem(d)?;
            }
            checked += program.extra_theorems.len();
        }
        Ok(checked)
    }

    pub fn check_arena_v2_consuming(
        arena: &mut GlobalArena,
        config: CheckConfig,
    ) -> (KernelOutcome, CheckStats) {
        check_arena_v2_consuming_with_post_check(arena, config, |_| Ok(()))
    }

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
        let owned = match OwnedProgram::from_arena_consuming(arena, config.policy, 1) {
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
            let checked_res =
                run_program_phases(&program, &prim, &naturals, 1, config.session_budget_mib);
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

    pub(crate) fn run_program_subset_phases(
        program: &ProgramView<'_>,
        prim: &Primitives,
        naturals: &SharedNaturals,
        _workers: usize,
        session_budget_mib: usize,
        only_check_names: &rustc_hash::FxHashSet<crate::types::NameId>,
    ) -> R<usize> {
        if only_check_names.is_empty() {
            return Ok(0);
        }
        let dirty_groups: Vec<source::Group> = program
            .groups
            .iter()
            .copied()
            .filter(|g| {
                (g.first as usize..g.end as usize).any(|i| {
                    only_check_names.contains(&crate::types::NameId(program.decls[i].name))
                })
            })
            .collect();
        let dirty_partials: Vec<DeclEntry> = if program.first_decline.is_none() {
            program
                .compiler_partials
                .iter()
                .copied()
                .filter(|d| only_check_names.contains(&crate::types::NameId(d.name)))
                .collect()
        } else {
            Vec::new()
        };
        let dirty_extras: Vec<DeclEntry> = if program.first_decline.is_none() {
            program
                .extra_theorems
                .iter()
                .copied()
                .filter(|d| only_check_names.contains(&crate::types::NameId(d.name)))
                .collect()
        } else {
            Vec::new()
        };
        if dirty_groups.is_empty() && dirty_partials.is_empty() && dirty_extras.is_empty() {
            return Ok(0);
        }
        let mut checker = Check::with_heap(
            program,
            prim.clone(),
            naturals,
            Heap::for_workers_with_budget(1, session_budget_mib),
            None,
        );
        let mut checked = 0usize;
        for &g in &dirty_groups {
            checked += checker.check_group(g)?;
        }
        if !dirty_partials.is_empty() {
            for &d in &dirty_partials {
                checker.check_partial_type(d)?;
            }
            for &d in &dirty_partials {
                checker.check_partial_body(d)?;
            }
            checked += dirty_partials.len();
            if !dirty_extras.is_empty() {
                checker.h.clear();
            }
        }
        if !dirty_extras.is_empty() {
            for &d in &dirty_extras {
                checker.check_extra_theorem(d)?;
            }
            checked += dirty_extras.len();
        }
        Ok(checked)
    }

    pub fn check_arena_v2_subset_consuming_with_post_check(
        arena: &mut GlobalArena,
        config: CheckConfig,
        only_check_names: &rustc_hash::FxHashSet<crate::types::NameId>,
        post_check: impl FnOnce(
            &crate::audit_support::AuditProgramView<'_>,
        ) -> Result<(), crate::types::KernelError>,
    ) -> (KernelOutcome, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let owned = match OwnedProgram::from_arena_consuming(arena, config.policy, 1) {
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
            let checked_res = run_program_subset_phases(
                &program,
                &prim,
                &naturals,
                1,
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

    pub fn check_arena_v2_subset(
        arena: &GlobalArena,
        config: CheckConfig,
        only_check_names: &rustc_hash::FxHashSet<crate::types::NameId>,
    ) -> (KernelOutcome, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let owned = match OwnedProgram::from_arena(arena, config.policy, 1) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (err.into_outcome(), stats);
            }
        };
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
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
        let program = owned.view(arena);
        stats.unsafe_skipped = program.unsafe_skipped;
        stats.trust_axioms = program.trust_axioms;
        stats.inductive_blocks = program.inductive_block_count;
        stats.dag_time = setup_start.elapsed();

        let check_start = Timer::now();
        let prim = Primitives::new(&program);
        let naturals = SharedNaturals::default();
        let checked_res = run_program_subset_phases(
            &program,
            &prim,
            &naturals,
            1,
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
        let owned = match OwnedProgram::from_arena(arena, config.policy, 1) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (err.into_outcome(), stats);
            }
        };
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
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
        let program = owned.view(arena);
        stats.unsafe_skipped = program.unsafe_skipped;
        stats.trust_axioms = program.trust_axioms;
        stats.inductive_blocks = program.inductive_block_count;
        stats.dag_time = setup_start.elapsed();

        let check_start = Timer::now();
        let prim = Primitives::new(&program);
        let naturals = SharedNaturals::default();
        let checked_res =
            run_program_phases(&program, &prim, &naturals, 1, config.session_budget_mib);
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
}

#[cfg(all(test, feature = "accel-vm"))]
mod tests {
    use crate::arena::intern::GlobalArena;
    use crate::decl::CheckConfig;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
        LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{check_arena_v2, CheckPolicy, Heap, V2Session};

    /// Builds `MyBool` + `MyBool.rec` + `MyBool.casesOn` + 1-hop `myCond` wrapper and `n`
    /// theorems `MyEq (myCond flag f0 t0) expected := MyEq.refl expected`, driving `CasesVm`
    /// well past `HOT_CASES_HITS`. When `bad`, the last theorem claims the wrong branch.
    fn build_cases_arena(n: u32, bad: bool) -> GlobalArena {
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let lu = a.intern_level(LevelNode::Param(u_nm));
        let prop = a.intern_sort(l0);
        let type0 = a.intern_sort(l1);
        let sort_u = a.intern_sort(lu);
        let bv: Vec<ExprId> = (0..4).map(|i| a.intern_bvar(i)).collect();

        let n_mb = a.intern_name_str(NameId::ANONYMOUS, "MyBool");
        let n_f0 = a.intern_name_str(n_mb, "f0");
        let n_t0 = a.intern_name_str(n_mb, "t0");
        let n_rec = a.intern_name_str(n_mb, "rec");
        let c_mb = a.intern_const(n_mb, &[]);
        let c_f0 = a.intern_const(n_f0, &[]);
        let c_t0 = a.intern_const(n_t0, &[]);

        let mot_ty = a.intern_forall(x_nm, c_mb, sort_u, bi);
        let mot_f0 = a.intern_app(bv[0], c_f0);
        let mot_t0 = a.intern_app(bv[1], c_t0);
        let mot_b = a.intern_app(bv[3], bv[0]);
        let rec_p3 = a.intern_forall(x_nm, c_mb, mot_b, bi);
        let rec_p2 = a.intern_forall(x_nm, mot_t0, rec_p3, bi);
        let rec_p1 = a.intern_forall(x_nm, mot_f0, rec_p2, bi);
        let rec_ty = a.intern_forall(x_nm, mot_ty, rec_p1, BinderInfo::Implicit);
        let rhs_f2 = a.intern_lam(x_nm, mot_t0, bv[1], bi);
        let rhs_f1 = a.intern_lam(x_nm, mot_f0, rhs_f2, bi);
        let rhs_f = a.intern_lam(x_nm, mot_ty, rhs_f1, BinderInfo::Implicit);
        let rhs_t2 = a.intern_lam(x_nm, mot_t0, bv[0], bi);
        let rhs_t1 = a.intern_lam(x_nm, mot_f0, rhs_t2, bi);
        let rhs_t = a.intern_lam(x_nm, mot_ty, rhs_t1, BinderInfo::Implicit);
        let ctor = |name: NameId, cidx: u32| ConstructorInfo {
            name,
            level_params: Box::new([]),
            ty: c_mb,
            indep_ind: n_mb,
            cidx,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_mb,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_mb]),
                ctors: Box::new([n_f0, n_t0]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ctor(n_f0, 0), ctor(n_t0, 1)],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::new([u_nm]),
                ty: rec_ty,
                all: Box::new([n_mb]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_f0,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                    RecursorRule {
                        ctor: n_t0,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let n_cases = a.intern_name_str(n_mb, "casesOn");
        let c_rec_u = a.intern_const(n_rec, &[lu]);
        let cm_hf = a.intern_app(bv[1], c_f0);
        let cm_ht = a.intern_app(bv[2], c_t0);
        let cm_ret = a.intern_app(bv[3], bv[2]);
        let cases_p3 = a.intern_forall(x_nm, cm_ht, cm_ret, bi);
        let cases_p2 = a.intern_forall(x_nm, cm_hf, cases_p3, bi);
        let cases_p1 = a.intern_forall(x_nm, c_mb, cases_p2, bi);
        let cases_ty = a.intern_forall(x_nm, mot_ty, cases_p1, BinderInfo::Implicit);
        let r1 = a.intern_app(c_rec_u, bv[3]);
        let r2 = a.intern_app(r1, bv[1]);
        let r3 = a.intern_app(r2, bv[0]);
        let r4 = a.intern_app(r3, bv[2]);
        let cv3 = a.intern_lam(x_nm, cm_ht, r4, bi);
        let cv2 = a.intern_lam(x_nm, cm_hf, cv3, bi);
        let cv1 = a.intern_lam(x_nm, c_mb, cv2, bi);
        let cases_val = a.intern_lam(x_nm, mot_ty, cv1, BinderInfo::Implicit);
        a.push_decl(Decl::Definition {
            name: n_cases,
            level_params: Box::new([u_nm]),
            ty: cases_ty,
            val: cases_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_cases]),
        });

        let n_cond = a.intern_name_str(NameId::ANONYMOUS, "myCond");
        let c_cases1 = a.intern_const(n_cases, &[l1]);
        let const_mot = a.intern_lam(x_nm, c_mb, c_mb, bi);
        let cond_t3 = a.intern_forall(x_nm, c_mb, c_mb, bi);
        let cond_t2 = a.intern_forall(x_nm, c_mb, cond_t3, bi);
        let cond_ty = a.intern_forall(x_nm, c_mb, cond_t2, bi);
        let ca0 = a.intern_app(c_cases1, const_mot);
        let ca1 = a.intern_app(ca0, bv[2]);
        let ca2 = a.intern_app(ca1, bv[0]);
        let ca3 = a.intern_app(ca2, bv[1]);
        let cond_v3 = a.intern_lam(x_nm, c_mb, ca3, bi);
        let cond_v2 = a.intern_lam(x_nm, c_mb, cond_v3, bi);
        let cond_val = a.intern_lam(x_nm, c_mb, cond_v2, bi);
        a.push_decl(Decl::Definition {
            name: n_cond,
            level_params: Box::new([]),
            ty: cond_ty,
            val: cond_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_cond]),
        });

        let n_eq = a.intern_name_str(NameId::ANONYMOUS, "MyEq");
        let n_refl = a.intern_name_str(n_eq, "refl");
        let c_eq = a.intern_const(n_eq, &[]);
        let eq_t1 = a.intern_forall(x_nm, c_mb, prop, bi);
        let eq_ty = a.intern_forall(x_nm, c_mb, eq_t1, bi);
        a.push_decl(Decl::Axiom {
            name: n_eq,
            level_params: Box::new([]),
            ty: eq_ty,
            is_unsafe: false,
        });
        let eq_x = a.intern_app(c_eq, bv[0]);
        let eq_xx = a.intern_app(eq_x, bv[0]);
        let refl_ty = a.intern_forall(x_nm, c_mb, eq_xx, bi);
        a.push_decl(Decl::Axiom {
            name: n_refl,
            level_params: Box::new([]),
            ty: refl_ty,
            is_unsafe: false,
        });

        let c_cond = a.intern_const(n_cond, &[]);
        let c_refl = a.intern_const(n_refl, &[]);
        for i in 0..n {
            let is_t = (i & 1) == 0;
            let flag = if is_t { c_t0 } else { c_f0 };
            let mut expected = if is_t { c_f0 } else { c_t0 };
            if bad && i + 1 == n {
                expected = if is_t { c_t0 } else { c_f0 };
            }
            let l1a = a.intern_app(c_cond, flag);
            let l2a = a.intern_app(l1a, c_f0);
            let lhs = a.intern_app(l2a, c_t0);
            let eq_l = a.intern_app(c_eq, lhs);
            let thm_ty = a.intern_app(eq_l, expected);
            let thm_pf = a.intern_app(c_refl, expected);
            let nm = a.intern_name_num(n_cond, u64::from(i));
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty: thm_ty,
                val: thm_pf,
                all: Box::new([nm]),
            });
        }
        a.finalize_readonly();
        a
    }

    #[test]
    fn two_ring_cases_vm_shared_code_store_sound_across_threads_and_verify_caches() {
        let good = build_cases_arena(24, false);
        let bad = build_cases_arena(24, true);
        for threads in [1usize, 4] {
            for verify_cache_rate in [0u32, 1] {
                let cfg = CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    verify_cache_rate,
                    ..CheckConfig::default()
                };
                let (out, stats) = check_arena_v2(&good, cfg);
                assert!(
                    matches!(out, KernelOutcome::Accepted),
                    "{threads}T/verify={verify_cache_rate}: {out:?}"
                );
                assert!(stats.safe_checked >= 24);
                let (out_bad, _) = check_arena_v2(&bad, cfg);
                assert!(
                    matches!(out_bad, KernelOutcome::Rejected(_)),
                    "{threads}T/verify={verify_cache_rate} must reject wrong branch: {out_bad:?}"
                );
            }
        }
    }

    /// Drives `PlanVm` (`DEF_PLAN` with DAG CSE, open/closed `Pi`/`Lam`, and over-application)
    /// plus `TelePatNode` `RET_EXPR` promotion + `RET_PLAN` past hot thresholds across 1T/4T
    /// and `--verify-caches` (`verify_cache_rate = 1`).
    fn build_plan_vm_and_tele_pat_arena(n: u32, bad: bool) -> GlobalArena {
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let lu = a.intern_level(LevelNode::Param(u_nm));
        let lsu = a.intern_level(LevelNode::Succ(lu));
        let prop = a.intern_sort(l0);
        let sort_u = a.intern_sort(lu);
        let sort_su = a.intern_sort(lsu);
        let bv: Vec<ExprId> = (0..5).map(|i| a.intern_bvar(i)).collect();

        // `P : Sort u -> Prop`, `MyFalse : Prop`
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "Pred");
        let p_ty = a.intern_forall(x_nm, sort_u, prop, bi);
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::new([u_nm]),
            ty: p_ty,
            is_unsafe: false,
        });
        let n_f = a.intern_name_str(NameId::ANONYMOUS, "MyFalse");
        a.push_decl(Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let c_f = a.intern_const(n_f, &[]);

        // `MyNot (p : Prop) : Prop := p -> MyFalse` (open `Pi` body -> `PLAN_PI_CLOSED_BODY`/`OPEN_BODY`)
        let n_not = a.intern_name_str(NameId::ANONYMOUS, "MyNot");
        let not_ty = a.intern_forall(x_nm, prop, prop, bi);
        let not_body = a.intern_forall(x_nm, bv[0], c_f, bi);
        let not_val = a.intern_lam(x_nm, prop, not_body, bi);
        a.push_decl(Decl::Definition {
            name: n_not,
            level_params: Box::new([]),
            ty: not_ty,
            val: not_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_not]),
        });
        let c_not = a.intern_const(n_not, &[]);

        // `PairNot.{u} (A : Sort u) (f : A -> Prop) : Prop := ∀ (x : A), MyNot (f x) -> MyNot (f x)`
        // (exercises DAG CSE on `f x`, `PLAN_APP_CONST1`, and `PLAN_PI_OPEN_BODY`)
        let n_pnot = a.intern_name_str(NameId::ANONYMOUS, "PairNot");
        let f_dom = a.intern_forall(x_nm, bv[0], prop, bi);
        let pnot_ty1 = a.intern_forall(x_nm, f_dom, prop, bi);
        let pnot_ty = a.intern_forall(x_nm, sort_u, pnot_ty1, bi);
        let fx = a.intern_app(bv[1], bv[0]);
        let nfx = a.intern_app(c_not, fx);
        let fx_s = a.intern_app(bv[2], bv[1]);
        let nfx_s = a.intern_app(c_not, fx_s);
        let inner_pi = a.intern_forall(x_nm, nfx, nfx_s, bi);
        let outer_pi = a.intern_forall(x_nm, bv[1], inner_pi, bi);
        let pnot_v1 = a.intern_lam(x_nm, f_dom, outer_pi, bi);
        let pnot_val = a.intern_lam(x_nm, sort_u, pnot_v1, bi);
        a.push_decl(Decl::Definition {
            name: n_pnot,
            level_params: Box::new([u_nm]),
            ty: pnot_ty,
            val: pnot_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_pnot]),
        });
        let c_pnot_u = a.intern_const(n_pnot, &[lu]);

        // `mkPairNot.{u} (A : Sort u) (f : A -> Prop) (h : ∀ x : A, MyNot (f x) -> MyNot (f x)) : PairNot.{u} A f`
        // Compound nested arrow domain + `RET_EXPR` (`PairNot.{u} A f`) -> drives `TelePatNode` promotion
        // at >= 8 calls and `RET_PLAN` at >= 16 calls!
        let n_mk = a.intern_name_str(NameId::ANONYMOUS, "mkPairNot");
        let ret_app1 = a.intern_app(c_pnot_u, bv[2]);
        let ret_app = a.intern_app(ret_app1, bv[1]);
        let mk_t2 = a.intern_forall(x_nm, outer_pi, ret_app, bi);
        let mk_t1 = a.intern_forall(x_nm, f_dom, mk_t2, bi);
        let mk_ty = a.intern_forall(x_nm, sort_u, mk_t1, bi);
        a.push_decl(Decl::Axiom {
            name: n_mk,
            level_params: Box::new([u_nm]),
            ty: mk_ty,
            is_unsafe: false,
        });

        let n_a = a.intern_name_str(NameId::ANONYMOUS, "TyA");
        a.push_decl(Decl::Axiom {
            name: n_a,
            level_params: Box::new([u_nm]),
            ty: sort_u,
            is_unsafe: false,
        });
        let n_q = a.intern_name_str(NameId::ANONYMOUS, "PredQ");
        let c_a_u = a.intern_const(n_a, &[lu]);
        let q_ty = a.intern_forall(x_nm, c_a_u, prop, bi);
        a.push_decl(Decl::Axiom {
            name: n_q,
            level_params: Box::new([u_nm]),
            ty: q_ty,
            is_unsafe: false,
        });

        let c_mk1 = a.intern_const(n_mk, &[l1]);
        let c_a1 = a.intern_const(n_a, &[l1]);
        let c_q1 = a.intern_const(n_q, &[l1]);
        let c_pnot1 = a.intern_const(n_pnot, &[l1]);
        let _ = sort_su;

        // Proof term `fun (x : TyA.{1}) (h : MyNot (PredQ.{1} x)) => h`
        let qx = a.intern_app(c_q1, bv[0]);
        let nqx = a.intern_app(c_not, qx);
        let id_h = a.intern_lam(x_nm, nqx, bv[0], bi);
        let good_h = a.intern_lam(x_nm, c_a1, id_h, bi);

        let target_pnot1 = a.intern_app(c_pnot1, c_a1);
        let target_pnot = a.intern_app(target_pnot1, c_q1);
        let mk_call1 = a.intern_app(c_mk1, c_a1);
        let mk_call2 = a.intern_app(mk_call1, c_q1);
        let mk_call = a.intern_app(mk_call2, good_h);

        // Also exercise unfolding `PairNot.{1} TyA.{1} PredQ.{1}` and `MyNot` directly in theorem types:
        let qx_s = a.intern_app(c_q1, bv[1]);
        let nqx_s = a.intern_app(c_not, qx_s);
        let unfold_goal_inner = a.intern_forall(x_nm, nqx, nqx_s, bi);
        let unfold_goal = a.intern_forall(x_nm, c_a1, unfold_goal_inner, bi);

        // Use distinct `PredQ_i : TyA.{1} -> Prop` per theorem so `memo.wh` does NOT deduplicate
        // `PairNot.{1} TyA.{1} PredQ_i` and `PairNot` genuinely hits `HOT_DEF_UNFOLDS` (8),
        // compiling & executing `DEF_PLAN` with `PLAN_PI_OPEN_BODY`!
        let _ = (c_q1, mk_call, target_pnot, unfold_goal);
        for i in 0..n {
            let n_qi = a.intern_name_num(n_q, u64::from(i));
            a.push_decl(Decl::Axiom {
                name: n_qi,
                level_params: Box::new([u_nm]),
                ty: q_ty,
                is_unsafe: false,
            });
            let c_qi = a.intern_const(n_qi, &[l1]);
            let qx_i = a.intern_app(c_qi, bv[0]);
            let nqx_i = a.intern_app(c_not, qx_i);
            let id_h_i = a.intern_lam(x_nm, nqx_i, bv[0], bi);
            let good_h_i = a.intern_lam(x_nm, c_a1, id_h_i, bi);

            let tp1 = a.intern_app(c_pnot1, c_a1);
            let tp_i = a.intern_app(tp1, c_qi);
            let mc1 = a.intern_app(c_mk1, c_a1);
            let mc2 = a.intern_app(mc1, c_qi);
            let mc_i = a.intern_app(mc2, good_h_i);

            let qx_si = a.intern_app(c_qi, bv[1]);
            let nqx_si = a.intern_app(c_not, qx_si);
            let ugi = a.intern_forall(x_nm, nqx_i, nqx_si, bi);
            let ug_i = a.intern_forall(x_nm, c_a1, ugi, bi);

            let nm = a.intern_name_num(n_pnot, u64::from(i));
            let is_last_bad = bad && i + 1 == n;
            let ty = if is_last_bad {
                c_f
            } else if (i & 1) == 0 {
                ug_i
            } else {
                tp_i
            };
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty,
                val: mc_i,
                all: Box::new([nm]),
            });
        }
        a.finalize_readonly();
        a
    }

    #[test]
    fn issue544_plan_vm_def_plan_and_ret_plan_cse_binders_and_verify_caches() {
        let good = build_plan_vm_and_tele_pat_arena(32, false);
        let bad = build_plan_vm_and_tele_pat_arena(32, true);
        for threads in [1usize, 4] {
            for verify_cache_rate in [0u32, 1] {
                let cfg = CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    verify_cache_rate,
                    ..CheckConfig::default()
                };
                let (out, stats) = check_arena_v2(&good, cfg);
                assert!(
                    matches!(out, KernelOutcome::Accepted),
                    "{threads}T/verify={verify_cache_rate}: {out:?}"
                );
                assert!(stats.safe_checked >= 32);
                let (out_bad, _) = check_arena_v2(&bad, cfg);
                assert!(
                    matches!(out_bad, KernelOutcome::Rejected(_)),
                    "{threads}T/verify={verify_cache_rate} must reject ill-typed theorem: {out_bad:?}"
                );
            }
        }
    }

    /// Tests `quick_ind` accept-only soundness: accepts valid recursive `MyNat` (and matches Ring 0
    /// under `verify_cache_rate = 1`), and safely falls back to Ring 0 to reject forged recursor
    /// iota rule RHS.
    #[test]
    fn issue544_quick_ind_accepts_recursive_ind_and_rejects_forged_iota_rule() {
        let build_my_nat = |forge_rule: bool| -> GlobalArena {
            let mut a = GlobalArena::new_uninterned();
            let bi = BinderInfo::Default;
            let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
            let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
            let l0 = LevelId::ZERO;
            let l1 = a.intern_level(LevelNode::Succ(l0));
            let lu = a.intern_level(LevelNode::Param(u_nm));
            let type0 = a.intern_sort(l1);
            let sort_u = a.intern_sort(lu);
            let bv: Vec<ExprId> = (0..5).map(|i| a.intern_bvar(i)).collect();

            let n_nat = a.intern_name_str(NameId::ANONYMOUS, "MyNat");
            let n_zero = a.intern_name_str(n_nat, "zero");
            let n_succ = a.intern_name_str(n_nat, "succ");
            let n_rec = a.intern_name_str(n_nat, "rec");
            let c_nat = a.intern_const(n_nat, &[]);
            let c_zero = a.intern_const(n_zero, &[]);
            let c_succ = a.intern_const(n_succ, &[]);
            let c_rec_u = a.intern_const(n_rec, &[lu]);

            let succ_ty = a.intern_forall(x_nm, c_nat, c_nat, bi);
            let mot_ty = a.intern_forall(x_nm, c_nat, sort_u, bi);
            let m_zero = a.intern_app(bv[0], c_zero);
            let m_n = a.intern_app(bv[2], bv[0]);
            let s_n = a.intern_app(c_succ, bv[1]);
            let m_sn = a.intern_app(bv[3], s_n);
            let m_sn_body = a.intern_forall(x_nm, m_n, m_sn, bi);
            let m_succ = a.intern_forall(x_nm, c_nat, m_sn_body, bi);
            let m_t = a.intern_app(bv[3], bv[0]);
            let r_p3 = a.intern_forall(x_nm, c_nat, m_t, bi);
            let r_p2 = a.intern_forall(x_nm, m_succ, r_p3, bi);
            let r_p1 = a.intern_forall(x_nm, m_zero, r_p2, bi);
            let rec_ty = a.intern_forall(x_nm, mot_ty, r_p1, BinderInfo::Implicit);

            // zero rule: fun motive hz hs => hz
            let rz2 = a.intern_lam(x_nm, m_succ, bv[1], bi);
            let rz1 = a.intern_lam(x_nm, m_zero, rz2, bi);
            let rhs_zero = a.intern_lam(x_nm, mot_ty, rz1, BinderInfo::Implicit);

            // succ rule: fun motive hz hs n => hs n (MyNat.rec.{u} motive hz hs n)
            // When `forge_rule`, return `hz` instead of `hs n (rec ...)`.
            let rec_ih1 = a.intern_app(c_rec_u, bv[3]);
            let rec_ih2 = a.intern_app(rec_ih1, bv[2]);
            let rec_ih3 = a.intern_app(rec_ih2, bv[1]);
            let rec_ih = a.intern_app(rec_ih3, bv[0]);
            let hs_n = a.intern_app(bv[1], bv[0]);
            let succ_body = if forge_rule {
                bv[2]
            } else {
                a.intern_app(hs_n, rec_ih)
            };
            let rs3 = a.intern_lam(x_nm, c_nat, succ_body, bi);
            let rs2 = a.intern_lam(x_nm, m_succ, rs3, bi);
            let rs1 = a.intern_lam(x_nm, m_zero, rs2, bi);
            let rhs_succ = a.intern_lam(x_nm, mot_ty, rs1, BinderInfo::Implicit);

            a.push_inductive_block(
                vec![InductiveInfo {
                    name: n_nat,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n_nat]),
                    ctors: Box::new([n_zero, n_succ]),
                    num_nested: 0,
                    is_rec: true,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![
                    ConstructorInfo {
                        name: n_zero,
                        level_params: Box::new([]),
                        ty: c_nat,
                        indep_ind: n_nat,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: false,
                    },
                    ConstructorInfo {
                        name: n_succ,
                        level_params: Box::new([]),
                        ty: succ_ty,
                        indep_ind: n_nat,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 1,
                        is_unsafe: false,
                    },
                ],
                vec![RecursorInfo {
                    name: n_rec,
                    level_params: Box::new([u_nm]),
                    ty: rec_ty,
                    all: Box::new([n_nat]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: Box::new([
                        RecursorRule {
                            ctor: n_zero,
                            nfields: 0,
                            rhs: rhs_zero,
                        },
                        RecursorRule {
                            ctor: n_succ,
                            nfields: 1,
                            rhs: rhs_succ,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            a.finalize_readonly();
            a
        };

        let good = build_my_nat(false);
        let forged = build_my_nat(true);
        for verify_cache_rate in [0u32, 1] {
            let cfg = CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                verify_cache_rate,
                ..CheckConfig::default()
            };
            let (out_ok, _) = check_arena_v2(&good, cfg);
            assert!(
                matches!(out_ok, KernelOutcome::Accepted),
                "verify={verify_cache_rate}: {out_ok:?}"
            );
            let (out_bad, _) = check_arena_v2(&forged, cfg);
            assert!(
                matches!(out_bad, KernelOutcome::Rejected(_)),
                "forged recursor rule must be rejected (verify={verify_cache_rate}): {out_bad:?}"
            );
        }
    }

    #[test]
    fn issue544_presize_for_program_and_tx_rollback_clears_code_store() {
        // 1. Small program and dead-AST (1 decl, 10M nodes) stay at default initial capacity;
        //    real large library pre-sizes DenseIndex in a single init().
        let h_small = Heap::for_program_workers_with_budget(1_000, 100, 1, 0);
        let h_dead_ast = Heap::for_program_workers_with_budget(10_000_000, 1, 1, 0);
        let h_large = Heap::for_program_workers_with_budget(1_000_000, 10_000, 1, 0);
        assert_eq!(h_small.ids.capacity(), 2048);
        assert_eq!(h_dead_ast.ids.capacity(), 2048);
        #[cfg(feature = "native-io")]
        assert!(h_large.ids.capacity() > h_small.ids.capacity());
        #[cfg(not(feature = "native-io"))]
        assert_eq!(h_large.ids.capacity(), 2048);
        assert_eq!(h_large.val_limit, h_small.val_limit);

        // 2. SharedCodeStore allocates lazily and preserves `sharing_enabled` across `reset_all`.
        let mut store = super::SharedCodeStore::new();
        assert!(!store.is_allocated());
        assert!(!store.is_sharing_enabled());
        store.enable_sharing();
        assert!(store.is_sharing_enabled());
        assert!(!store.is_allocated());
        store.reset_all();
        assert!(store.is_sharing_enabled());
        assert!(!store.is_allocated());
        let _ = store.publish_def_plan(0, None);
        assert!(store.is_allocated());
        assert!(store.get_def_plan(0).is_some());
        store.reset_all();
        assert!(store.is_sharing_enabled());
        assert!(!store.is_allocated());
        assert!(store.get_def_plan(0).is_none());

        // 3. V2Transaction rollback resets SharedCodeStore & WorkerAccelCache cleanly.
        let mut arena = GlobalArena::new_uninterned();
        let mut session = V2Session::new(CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        });
        {
            let mut tx = session.begin_tx(&mut arena);
            let bi = BinderInfo::Default;
            let x_nm = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "x");
            let prop = tx.arena_mut().intern_sort(LevelId::ZERO);
            let bv0 = tx.arena_mut().intern_bvar(0);
            let n_id = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "IdProp");
            let id_ty = tx.arena_mut().intern_forall(x_nm, prop, prop, bi);
            let id_val = tx.arena_mut().intern_lam(x_nm, prop, bv0, bi);
            tx.add_decl(Decl::Definition {
                name: n_id,
                level_params: Box::new([]),
                ty: id_ty,
                val: id_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_id]),
            })
            .expect("IdProp accepted");
            tx.rollback();
        }

        // After rollback, a new transaction can safely define `IdProp` with a different type.
        {
            let mut tx2 = session.begin_tx(&mut arena);
            let l1 = tx2.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = tx2.arena_mut().intern_sort(l1);
            let n_id2 = tx2.arena_mut().intern_name_str(NameId::ANONYMOUS, "IdProp");
            tx2.add_decl(Decl::Axiom {
                name: n_id2,
                level_params: Box::new([]),
                ty: type0,
                is_unsafe: false,
            })
            .expect("redefined IdProp after rollback must not hit stale code_store");
            tx2.commit();
        }
    }

    #[test]
    fn pr552_p0_ephemeral_rollback_and_plan_vm_no_cross_request_poisoning() {
        // Reproduces the exact 2-request V2Session (num_threads = 2) PlanVm + CopyCache +
        // rollback_ephemeral exploit:
        // Base has `def D (n : Nat) : Prop := ∀ (x : MyNat n), (∀ (y : Nat), EqNat n y)`?
        // Specifically `outer_mask == 0` and `(bu & BVAR_MASK) == 1`:
        // `def D (n : Nat) : Prop := ∀ (x : MyNat n), (∀ (y : Nat), Rel x y)` where `Rel` takes
        // `x` (`BVar(1)` inside inner Pi => `BVar(0)` of outer Pi) and `y` (`BVar(0)`).
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.push_uninterned_sort(l0);
        let type0 = a.push_uninterned_sort(l1);
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let y_nm = a.intern_name_str(NameId::ANONYMOUS, "y");
        let bv0 = a.push_uninterned_bvar(0);
        let bv1 = a.push_uninterned_bvar(1);

        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "MyNat");
        let n_zero = a.intern_name_str(NameId::ANONYMOUS, "MyZero");
        let n_false = a.intern_name_str(NameId::ANONYMOUS, "MyFalse");
        let n_true = a.intern_name_str(NameId::ANONYMOUS, "MyTrue");
        let n_true_intro = a.intern_name_str(NameId::ANONYMOUS, "MyTrueIntro");
        let n_fam = a.intern_name_str(NameId::ANONYMOUS, "Fam");
        let n_rel = a.intern_name_str(NameId::ANONYMOUS, "Rel");
        let n_d = a.intern_name_str(NameId::ANONYMOUS, "D");
        let n_boom = a.intern_name_str(NameId::ANONYMOUS, "boom");

        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let c_nat = a.push_uninterned_const(n_nat, &[]);
        a.push_decl(Decl::Axiom {
            name: n_zero,
            level_params: Box::new([]),
            ty: c_nat,
            is_unsafe: false,
        });
        let c_zero = a.push_uninterned_const(n_zero, &[]);
        a.push_decl(Decl::Axiom {
            name: n_false,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let c_false = a.push_uninterned_const(n_false, &[]);
        a.push_decl(Decl::Axiom {
            name: n_true,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let c_true = a.push_uninterned_const(n_true, &[]);
        a.push_decl(Decl::Axiom {
            name: n_true_intro,
            level_params: Box::new([]),
            ty: c_true,
            is_unsafe: false,
        });
        let c_true_intro = a.push_uninterned_const(n_true_intro, &[]);

        // `Fam : MyNat -> Type`
        let fam_ty = a.push_uninterned_forall(x_nm, c_nat, type0, bi);
        a.push_decl(Decl::Axiom {
            name: n_fam,
            level_params: Box::new([]),
            ty: fam_ty,
            is_unsafe: false,
        });
        let c_fam = a.push_uninterned_const(n_fam, &[]);

        // `Rel : MyNat -> MyNat -> Prop`
        let rel_ty1 = a.push_uninterned_forall(y_nm, c_nat, prop, bi);
        let rel_ty = a.push_uninterned_forall(x_nm, c_nat, rel_ty1, bi);
        a.push_decl(Decl::Axiom {
            name: n_rel,
            level_params: Box::new([]),
            ty: rel_ty,
            is_unsafe: false,
        });
        let c_rel = a.push_uninterned_const(n_rel, &[]);

        // `def D (n : MyNat) : Prop := ∀ (x : MyNat), (∀ (y : MyNat), Rel x y)`
        // Wait: wrap `Fam n` in outer domain so `n` is used and `D` compiles to `PLAN_PI_CLOSED_BODY`:
        // `def D (n : MyNat) : Prop := ∀ (f : Fam n), (∀ (x : MyNat), Rel x x)`?
        // Actually `(bu & BVAR_MASK) == 1` requires inner `Pi` body to reference outer `x` (`BVar(0)`):
        // `def D (n : MyNat) : Prop := (∀ (x : MyNat), (∀ (y : MyNat), Rel x y))` ignoring `n` (still arity 1!).
        let rel_x_y = a.push_uninterned_app(c_rel, bv1);
        let rel_x_y = a.push_uninterned_app(rel_x_y, bv0);
        let inner_pi = a.push_uninterned_forall(y_nm, c_nat, rel_x_y, bi);
        let outer_pi = a.push_uninterned_forall(x_nm, c_nat, inner_pi, bi);
        let d_ty = a.push_uninterned_forall(x_nm, c_nat, prop, bi);
        let d_val = a.push_uninterned_lam(x_nm, c_nat, outer_pi, bi);
        a.push_decl(Decl::Definition {
            name: n_d,
            level_params: Box::new([]),
            ty: d_ty,
            val: d_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_d]),
        });
        let c_d = a.push_uninterned_const(n_d, &[]);
        let d_zero = a.push_uninterned_app(c_d, c_zero);

        // `boom : D MyZero -> MyFalse`
        let boom_ty = a.push_uninterned_forall(x_nm, d_zero, c_false, bi);
        a.push_decl(Decl::Axiom {
            name: n_boom,
            level_params: Box::new([]),
            ty: boom_ty,
            is_unsafe: false,
        });
        let c_boom = a.push_uninterned_const(n_boom, &[]);

        // Establish durable session with `num_threads = 2` (enables L2 SharedCodeStore).
        let (sess_res, _) = V2Session::from_arena(
            &a,
            CheckConfig {
                num_threads: 2,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = sess_res.expect("base session valid");
        let base_ckpt = a.checkpoint();
        let base_expr_len = a.exprs.nodes.len();

        // Request 1: allocate alpha-equiv ephemeral `inner_pi` & `outer_pi` at `>= base_expr_len`,
        // evaluate them first (warming CopyCache), then unfold `D MyZero` 12 times to compile &
        // publish `D`'s `SharedPlan`, then roll back ephemeral arena mutations.
        let mut req1_thms = Vec::new();
        let y_ephem = a.intern_name_str(NameId::ANONYMOUS, "y_ephem");
        let ephem_rel_x = a.push_uninterned_app(c_rel, bv1);
        let ephem_rel_xy = a.push_uninterned_app(ephem_rel_x, bv0);
        let ephem_inner = a.push_uninterned_forall(y_ephem, c_nat, ephem_rel_xy, bi);
        let ephem_outer = a.push_uninterned_forall(x_nm, c_nat, ephem_inner, bi);
        let ephem_slot = ephem_inner.0 as usize;
        assert!(ephem_slot >= base_expr_len);

        // First theorem forces CopyCache on `ephem_outer` / `ephem_inner`.
        let n_warm = a.intern_name_str(NameId::ANONYMOUS, "Req1Warm");
        let warm_ty = a.push_uninterned_forall(x_nm, ephem_outer, ephem_outer, bi);
        let warm_pf = a.push_uninterned_lam(x_nm, ephem_outer, bv0, bi);
        req1_thms.push(Decl::Theorem {
            name: n_warm,
            level_params: Box::new([]),
            ty: warm_ty,
            val: warm_pf,
            all: Box::new([n_warm]),
        });
        // 12 theorems unfolding `D n` under a fresh `(n : MyNat)` binder (distinct Val::Local per
        // theorem so `memo.wh` doesn't deduplicate) past `HOT_DEF_UNFOLDS` (8), compiling &
        // publishing `D`'s L2 `SharedPlan`.
        for i in 0..12u32 {
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("Req1Unfold{i}"));
            let d_bv = a.push_uninterned_app(c_d, bv1);
            let inner_ty = a.push_uninterned_forall(x_nm, ephem_outer, d_bv, bi);
            let full_ty = a.push_uninterned_forall(x_nm, c_nat, inner_ty, bi);
            let inner_pf = a.push_uninterned_lam(x_nm, ephem_outer, bv0, bi);
            let full_pf = a.push_uninterned_lam(x_nm, c_nat, inner_pf, bi);
            req1_thms.push(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty: full_ty,
                val: full_pf,
                all: Box::new([nm]),
            });
        }
        let out1 = session.check_batch_theorems_parallel(&a, &req1_thms, 2);
        assert!(
            out1.iter().all(|o| matches!(o, KernelOutcome::Accepted)),
            "req1={out1:?}"
        );
        a.rollback(base_ckpt);

        // Request 2a: arena shrunk below `ephem_slot`; unfolding `D MyZero` MUST NOT panic OOB.
        assert!(a.exprs.nodes.len() <= ephem_slot);
        let mut req2a = Vec::new();
        for i in 0..4u32 {
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("Req2aOk{i}"));
            let ty = a.push_uninterned_forall(x_nm, d_zero, outer_pi, bi);
            let pf = a.push_uninterned_lam(x_nm, d_zero, bv0, bi);
            req2a.push(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty,
                val: pf,
                all: Box::new([nm]),
            });
        }
        let out2a = session.check_batch_theorems_parallel(&a, &req2a, 2);
        assert!(
            out2a.iter().all(|o| matches!(o, KernelOutcome::Accepted)),
            "req2a={out2a:?}"
        );

        // Request 2b: overwrite `ephem_slot` with `MyTrue`, then submit `boom (fun _ => MyTrueIntro) : MyFalse`.
        while a.exprs.nodes.len() <= ephem_slot {
            let _ = a.push_uninterned_const(n_true, &[]);
        }
        let fake_d_pf = a.push_uninterned_lam(x_nm, c_nat, c_true_intro, bi);
        let unsound_pf = a.push_uninterned_app(c_boom, fake_d_pf);
        let n_unsound = a.intern_name_str(NameId::ANONYMOUS, "UnsoundFalse");
        let req2b = vec![Decl::Theorem {
            name: n_unsound,
            level_params: Box::new([]),
            ty: c_false,
            val: unsound_pf,
            all: Box::new([n_unsound]),
        }];
        let out2b = session.check_batch_theorems_parallel(&a, &req2b, 2);
        assert!(
            out2b.len() == 1 && matches!(out2b[0], KernelOutcome::Rejected(_)),
            "poisoned cross-request proof of MyFalse MUST be rejected, got {out2b:?}"
        );
        let _ = c_fam;
    }

    #[test]
    fn pr552_p1_cases_vm_preserves_1step_delta_for_height_sync_prop_irrel() {
        // Reproduces the exact height-synchronized proof-irrelevance conversion bug:
        // - `MyTrue : Prop | intro : MyTrue`
        // - `MyPropInd : Prop | mk (p : MyTrue) : MyPropInd` (1-field Prop inductive, non-K, large elim!)
        // - `myWrap (h : MyPropInd) (x : MyNat) : MyNat := MyPropInd.casesOn (fun _ => MyNat) h (fun _ => x)`
        //   (height 2 > height 1 of `MyPropInd.casesOn`).
        // Warm `CasesVm` on `myWrap (MyPropInd.mk MyTrue.intro) x`, then check definitional equality
        // between `a = myWrap (MyPropInd.mk MyTrue.intro) x` (after whnf!) and
        // `b = MyPropInd.casesOn (fun _ => MyNat) h_local (fun _ => x)` where `h_local : MyPropInd`.
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(u_nm));
        let prop = a.push_uninterned_sort(l0);
        let type0 = a.push_uninterned_sort(l1);
        let sort_u = a.push_uninterned_sort(lu);
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let bv: Vec<ExprId> = (0..6).map(|i| a.push_uninterned_bvar(i)).collect();

        // MyNat : Type, EqNat : MyNat -> MyNat -> Prop, EqNat.refl : ∀ n, EqNat n n
        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "MyNat");
        let n_eq = a.intern_name_str(NameId::ANONYMOUS, "EqNat");
        let n_refl = a.intern_name_str(NameId::ANONYMOUS, "EqNatRefl");
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let c_nat = a.push_uninterned_const(n_nat, &[]);
        let eq_ty1 = a.push_uninterned_forall(x_nm, c_nat, prop, bi);
        let eq_ty = a.push_uninterned_forall(x_nm, c_nat, eq_ty1, bi);
        a.push_decl(Decl::Axiom {
            name: n_eq,
            level_params: Box::new([]),
            ty: eq_ty,
            is_unsafe: false,
        });
        let c_eq = a.push_uninterned_const(n_eq, &[]);
        let eq_b0_b0 = {
            let t = a.push_uninterned_app(c_eq, bv[0]);
            a.push_uninterned_app(t, bv[0])
        };
        let refl_ty = a.push_uninterned_forall(x_nm, c_nat, eq_b0_b0, bi);
        a.push_decl(Decl::Axiom {
            name: n_refl,
            level_params: Box::new([]),
            ty: refl_ty,
            is_unsafe: false,
        });
        let c_refl = a.push_uninterned_const(n_refl, &[]);

        // `inductive MyTrue : Prop | intro : MyTrue`
        let n_mt = a.intern_name_str(NameId::ANONYMOUS, "MyTrue");
        let n_mt_intro = a.intern_name_str(n_mt, "intro");
        let n_mt_rec = a.intern_name_str(n_mt, "rec");
        let c_mt = a.push_uninterned_const(n_mt, &[]);
        let c_mt_intro_e = a.push_uninterned_const(n_mt_intro, &[]);
        let mt_rec_ty = {
            let motive_ty = a.push_uninterned_forall(x_nm, c_mt, sort_u, bi);
            let m_t = a.push_uninterned_app(bv[0], c_mt_intro_e);
            let ret = a.push_uninterned_app(bv[2], bv[0]);
            let t1 = a.push_uninterned_forall(x_nm, c_mt, ret, bi);
            let t2 = a.push_uninterned_forall(x_nm, m_t, t1, bi);
            a.push_uninterned_forall(x_nm, motive_ty, t2, bi)
        };
        let mt_rule_rhs = {
            let motive_ty = a.push_uninterned_forall(x_nm, c_mt, sort_u, bi);
            let m_t = a.push_uninterned_app(bv[0], c_mt_intro_e);
            let l1_e = a.push_uninterned_lam(x_nm, m_t, bv[0], bi);
            a.push_uninterned_lam(x_nm, motive_ty, l1_e, bi)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_mt,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_mt]),
                ctors: Box::new([n_mt_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_mt_intro,
                level_params: Box::new([]),
                ty: c_mt,
                indep_ind: n_mt,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_mt_rec,
                level_params: Box::new([u_nm]),
                ty: mt_rec_ty,
                all: Box::new([n_mt]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_mt_intro,
                    nfields: 0,
                    rhs: mt_rule_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        let c_mt_intro = a.push_uninterned_const(n_mt_intro, &[]);

        // `inductive MyPropInd : Prop | mk (p : MyTrue) : MyPropInd` (non-K, large elim!)
        let n_pi = a.intern_name_str(NameId::ANONYMOUS, "MyPropInd");
        let n_pi_mk = a.intern_name_str(n_pi, "mk");
        let n_pi_rec = a.intern_name_str(n_pi, "rec");
        let c_pi = a.push_uninterned_const(n_pi, &[]);
        let c_pi_mk = a.push_uninterned_const(n_pi_mk, &[]);
        let pi_mk_ty = a.push_uninterned_forall(x_nm, c_mt, c_pi, bi);
        let pi_rec_ty = {
            let motive_ty = a.push_uninterned_forall(x_nm, c_pi, sort_u, bi);
            let mk_p = a.push_uninterned_app(c_pi_mk, bv[0]);
            let m_mk_p = a.push_uninterned_app(bv[1], mk_p);
            let minor_ty = a.push_uninterned_forall(x_nm, c_mt, m_mk_p, bi);
            let ret = a.push_uninterned_app(bv[2], bv[0]);
            let t1 = a.push_uninterned_forall(x_nm, c_pi, ret, bi);
            let t2 = a.push_uninterned_forall(x_nm, minor_ty, t1, bi);
            a.push_uninterned_forall(x_nm, motive_ty, t2, bi)
        };
        let pi_rule_rhs = {
            let motive_ty = a.push_uninterned_forall(x_nm, c_pi, sort_u, bi);
            let mk_p = a.push_uninterned_app(c_pi_mk, bv[0]);
            let m_mk_p = a.push_uninterned_app(bv[1], mk_p);
            let minor_ty = a.push_uninterned_forall(x_nm, c_mt, m_mk_p, bi);
            let body = a.push_uninterned_app(bv[1], bv[0]);
            let l_p = a.push_uninterned_lam(x_nm, c_mt, body, bi);
            let l_minor = a.push_uninterned_lam(x_nm, minor_ty, l_p, bi);
            a.push_uninterned_lam(x_nm, motive_ty, l_minor, bi)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_pi,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_pi]),
                ctors: Box::new([n_pi_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_pi_mk,
                level_params: Box::new([]),
                ty: pi_mk_ty,
                indep_ind: n_pi,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_pi_rec,
                level_params: Box::new([u_nm]),
                ty: pi_rec_ty,
                all: Box::new([n_pi]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_pi_mk,
                    nfields: 1,
                    rhs: pi_rule_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // `def MyPropInd.casesOn.{u} (motive : MyPropInd -> Sort u) (t : MyPropInd) (mk : ∀ p : MyTrue, motive (mk p)) : motive t := MyPropInd.rec.{u} motive mk t`
        let n_cases = a.intern_name_str(n_pi, "casesOn");
        let c_pi_rec_u = a.push_uninterned_const(n_pi_rec, &[lu]);
        let cases_ty = {
            let motive_ty = a.push_uninterned_forall(x_nm, c_pi, sort_u, bi);
            let mk_p = a.push_uninterned_app(c_pi_mk, bv[0]);
            let m_mk_p = a.push_uninterned_app(bv[2], mk_p);
            let minor_ty = a.push_uninterned_forall(x_nm, c_mt, m_mk_p, bi);
            let ret = a.push_uninterned_app(bv[2], bv[1]);
            let t_minor = a.push_uninterned_forall(x_nm, minor_ty, ret, bi);
            let t_t = a.push_uninterned_forall(x_nm, c_pi, t_minor, bi);
            a.push_uninterned_forall(x_nm, motive_ty, t_t, bi)
        };
        let cases_val = {
            let motive_ty = a.push_uninterned_forall(x_nm, c_pi, sort_u, bi);
            let mk_p = a.push_uninterned_app(c_pi_mk, bv[0]);
            let m_mk_p = a.push_uninterned_app(bv[2], mk_p);
            let minor_ty = a.push_uninterned_forall(x_nm, c_mt, m_mk_p, bi);
            let app1 = a.push_uninterned_app(c_pi_rec_u, bv[2]);
            let app2 = a.push_uninterned_app(app1, bv[0]);
            let body = a.push_uninterned_app(app2, bv[1]);
            let l_minor = a.push_uninterned_lam(x_nm, minor_ty, body, bi);
            let l_t = a.push_uninterned_lam(x_nm, c_pi, l_minor, bi);
            a.push_uninterned_lam(x_nm, motive_ty, l_t, bi)
        };
        a.push_decl(Decl::Definition {
            name: n_cases,
            level_params: Box::new([u_nm]),
            ty: cases_ty,
            val: cases_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_cases]),
        });
        let c_cases_1 = a.push_uninterned_const(n_cases, &[l1]);

        // `def myWrap (h : MyPropInd) (x : MyNat) : MyNat := MyPropInd.casesOn.{1} (fun _ => MyNat) h (fun _ => x)` (height = 2!)
        let n_wrap = a.intern_name_str(NameId::ANONYMOUS, "myWrap");
        let wrap_ty = {
            let t1 = a.push_uninterned_forall(x_nm, c_nat, c_nat, bi);
            a.push_uninterned_forall(x_nm, c_pi, t1, bi)
        };
        let wrap_val = {
            let mot = a.push_uninterned_lam(x_nm, c_pi, c_nat, bi);
            let minor = a.push_uninterned_lam(x_nm, c_mt, bv[1], bi);
            let e1 = a.push_uninterned_app(c_cases_1, mot);
            let e2 = a.push_uninterned_app(e1, bv[1]);
            let body = a.push_uninterned_app(e2, minor);
            let l_x = a.push_uninterned_lam(x_nm, c_nat, body, bi);
            a.push_uninterned_lam(x_nm, c_pi, l_x, bi)
        };
        a.push_decl(Decl::Definition {
            name: n_wrap,
            level_params: Box::new([]),
            ty: wrap_ty,
            val: wrap_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_wrap]),
        });
        let c_wrap = a.push_uninterned_const(n_wrap, &[]);
        let mk_intro = a.push_uninterned_app(c_pi_mk, c_mt_intro);

        // 16 theorems warming `CasesVm` on `myWrap` (height 2), each ALSO forcing `whnf(a)` first
        // (`EqNat a x`) and then checking `EqNat a b` where `b = MyPropInd.casesOn (fun _ => MyNat) h_local (fun _ => x)`.
        for i in 0..16u32 {
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("PropIrrelHeightSync{i}"));
            // Under `(h_local : MyPropInd) (x : MyNat)`:
            // `a = myWrap (MyPropInd.mk MyTrue.intro) x` (x = BVar(0), h_local = BVar(1))
            let a_expr = {
                let e1 = a.push_uninterned_app(c_wrap, mk_intro);
                a.push_uninterned_app(e1, bv[0])
            };
            let b_expr = {
                let mot = a.push_uninterned_lam(x_nm, c_pi, c_nat, bi);
                let minor = a.push_uninterned_lam(x_nm, c_mt, bv[1], bi);
                let e1 = a.push_uninterned_app(c_cases_1, mot);
                let e2 = a.push_uninterned_app(e1, bv[1]);
                a.push_uninterned_app(e2, minor)
            };
            // `let _w : EqNat a x := EqNatRefl x; (EqNatRefl b : EqNat a b)`
            // Note `EqNat a x` forces `whnf(a)` through `CasesVm`; THEN `EqNat a b` compares
            // `a` (height 2) with `b` (height 1) which MUST unfold `a` by 1 step to `casesOn`!
            let eq_a_x = {
                let t = a.push_uninterned_app(c_eq, a_expr);
                a.push_uninterned_app(t, bv[0])
            };
            let eq_a_b = {
                let t = a.push_uninterned_app(c_eq, a_expr);
                a.push_uninterned_app(t, b_expr)
            };
            let refl_x = a.push_uninterned_app(c_refl, bv[0]);
            // Shift `b_expr` under 1 `let` binder (`x = BVar(1)`, `h_local = BVar(2)`):
            let b_shifted = {
                let mot = a.push_uninterned_lam(x_nm, c_pi, c_nat, bi);
                let minor = a.push_uninterned_lam(x_nm, c_mt, bv[2], bi);
                let e1 = a.push_uninterned_app(c_cases_1, mot);
                let e2 = a.push_uninterned_app(e1, bv[2]);
                a.push_uninterned_app(e2, minor)
            };
            let refl_b = a.push_uninterned_app(c_refl, b_shifted);
            let let_pf = a.push_uninterned_let(x_nm, eq_a_x, refl_x, refl_b, false);
            let pf_x = a.push_uninterned_lam(x_nm, c_nat, let_pf, bi);
            let pf = a.push_uninterned_lam(x_nm, c_pi, pf_x, bi);
            let ty_x = a.push_uninterned_forall(x_nm, c_nat, eq_a_b, bi);
            let ty = a.push_uninterned_forall(x_nm, c_pi, ty_x, bi);
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty,
                val: pf,
                all: Box::new([nm]),
            });
        }
        a.finalize_readonly();

        for threads in [1usize, 4] {
            for verify_cache_rate in [0u32, 1] {
                let cfg = CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    verify_cache_rate,
                    ..CheckConfig::default()
                };
                let (out, _) = check_arena_v2(&a, cfg);
                assert!(
                    matches!(out, KernelOutcome::Accepted),
                    "height-sync prop-irrel CasesVm must accept (threads={threads}, verify={verify_cache_rate}): {out:?}"
                );
            }
        }
    }

    #[test]
    fn pr552_quick_ind_huge_ctor_fields_and_univ_violation_rejected() {
        let bi = BinderInfo::Default;
        // 1. Forged `c_info.fields = u32::MAX` must NOT wrap/panic (32-bit wasm32 or 64-bit)
        //    and must fall back cleanly to Ring 0 rejection.
        {
            let mut a = GlobalArena::new_uninterned();
            let l0 = LevelId::ZERO;
            let l1 = a.intern_level(LevelNode::Succ(l0));
            let type0 = a.push_uninterned_sort(l1);
            let n_ind = a.intern_name_str(NameId::ANONYMOUS, "HugeFieldsInd");
            let n_mk = a.intern_name_str(n_ind, "mk");
            let n_rec = a.intern_name_str(n_ind, "rec");
            let c_ind = a.push_uninterned_const(n_ind, &[]);
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: n_ind,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n_ind]),
                    ctors: Box::new([n_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: n_mk,
                    level_params: Box::new([]),
                    ty: c_ind,
                    indep_ind: n_ind,
                    cidx: 0,
                    num_params: 0,
                    num_fields: u32::MAX,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: n_rec,
                    level_params: Box::new([]),
                    ty: type0,
                    all: Box::new([n_ind]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            a.finalize_readonly();
            let (out, _) = check_arena_v2(&a, CheckConfig::default());
            assert!(
                matches!(out, KernelOutcome::Rejected(_)),
                "forged u32::MAX ctor fields must reject cleanly without panic: {out:?}"
            );
        }

        // 2. Field universe > inductive universe (`Type 0` inductive storing a `Type 1` field)
        //    must be rejected by quick_ind -> Ring 0 (also kills quick_ind `univ_ok` mutation!).
        {
            let mut a = GlobalArena::new_uninterned();
            let l0 = LevelId::ZERO;
            let l1 = a.intern_level(LevelNode::Succ(l0));
            let l2 = a.intern_level(LevelNode::Succ(l1));
            let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
            let lu = a.intern_level(LevelNode::Param(u_nm));
            let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
            let type0 = a.push_uninterned_sort(l1);
            let type1 = a.push_uninterned_sort(l2);
            let sort_u = a.push_uninterned_sort(lu);
            let bv0 = a.push_uninterned_bvar(0);
            let bv1 = a.push_uninterned_bvar(1);
            let bv2 = a.push_uninterned_bvar(2);

            let n_ind = a.intern_name_str(NameId::ANONYMOUS, "BadUnivInd");
            let n_mk = a.intern_name_str(n_ind, "mk");
            let n_rec = a.intern_name_str(n_ind, "rec");
            let c_ind = a.push_uninterned_const(n_ind, &[]);
            let c_mk = a.push_uninterned_const(n_mk, &[]);
            // `mk : Type 0 -> BadUnivInd` (field domain `Type 0 : Type 1`, level 2 > ind_level 1!)
            let mk_ty = a.push_uninterned_forall(x_nm, type0, c_ind, bi);
            let rec_ty = {
                let mot_ty = a.push_uninterned_forall(x_nm, c_ind, sort_u, bi);
                let mk_x = a.push_uninterned_app(c_mk, bv0);
                let m_mk_x = a.push_uninterned_app(bv1, mk_x);
                let minor_ty = a.push_uninterned_forall(x_nm, type0, m_mk_x, bi);
                let ret = a.push_uninterned_app(bv2, bv0);
                let t1 = a.push_uninterned_forall(x_nm, c_ind, ret, bi);
                let t2 = a.push_uninterned_forall(x_nm, minor_ty, t1, bi);
                a.push_uninterned_forall(x_nm, mot_ty, t2, bi)
            };
            let rule_rhs = {
                let mot_ty = a.push_uninterned_forall(x_nm, c_ind, sort_u, bi);
                let mk_x = a.push_uninterned_app(c_mk, bv0);
                let m_mk_x = a.push_uninterned_app(bv1, mk_x);
                let minor_ty = a.push_uninterned_forall(x_nm, type0, m_mk_x, bi);
                let body = a.push_uninterned_app(bv1, bv0);
                let l_x = a.push_uninterned_lam(x_nm, type0, body, bi);
                let l_min = a.push_uninterned_lam(x_nm, minor_ty, l_x, bi);
                a.push_uninterned_lam(x_nm, mot_ty, l_min, bi)
            };
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: n_ind,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n_ind]),
                    ctors: Box::new([n_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: n_mk,
                    level_params: Box::new([]),
                    ty: mk_ty,
                    indep_ind: n_ind,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: n_rec,
                    level_params: Box::new([u_nm]),
                    ty: rec_ty,
                    all: Box::new([n_ind]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: n_mk,
                        nfields: 1,
                        rhs: rule_rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let _ = type1;
            a.finalize_readonly();
            let (out, _) = check_arena_v2(&a, CheckConfig::default());
            assert!(
                matches!(out, KernelOutcome::Rejected(_)),
                "Type 0 inductive with Type 0 field (Sort 2 > Sort 1) must be rejected: {out:?}"
            );
        }
    }

    #[test]
    fn pr552_tele_pat_binder_k0_start0_no_debug_underflow() {
        // Exercises promoted `TelePatNode` matching binder `k == 0` when `start == 0` (the very
        // first `Val::App` allocated after `Heap::clear()`), verifying zero debug underflow on
        // `reg_top = (start + k).wrapping_sub(1)`.
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.push_uninterned_sort(l0);
        let type0 = a.push_uninterned_sort(l1);
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let bv0 = a.push_uninterned_bvar(0);

        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "N");
        let n_id = a.intern_name_str(NameId::ANONYMOUS, "n_id");
        let n_f = a.intern_name_str(NameId::ANONYMOUS, "TakeArrow");
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let c_nat = a.push_uninterned_const(n_nat, &[]);
        let arr_nn = a.push_uninterned_forall(x_nm, c_nat, c_nat, bi);
        a.push_decl(Decl::Axiom {
            name: n_id,
            level_params: Box::new([]),
            ty: arr_nn,
            is_unsafe: false,
        });
        let c_id = a.push_uninterned_const(n_id, &[]);
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let c_p = a.push_uninterned_const(n_p, &[]);
        // `TakeArrow : (N -> N) -> P` — binder `k == 0` has non-atomic domain `N -> N`
        // (`OP_FALLBACK` initially, promoted to `PAT_ARROW` after `HOT_PROMOTE_CALLS` calls!).
        let f_ty = a.push_uninterned_forall(x_nm, arr_nn, c_p, bi);
        a.push_decl(Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: f_ty,
            is_unsafe: false,
        });
        let c_f = a.push_uninterned_const(n_f, &[]);
        // 12 distinct `n_id_i : N -> N` axioms so `memo.ty` doesn't deduplicate `TakeArrow n_id_i`,
        // genuinely driving `TakeArrow` past `HOT_PROMOTE_CALLS` (8) into `PAT_ARROW`!
        let mut warm_calls = Vec::new();
        for i in 0..12u32 {
            let ni = a.intern_name_str(NameId::ANONYMOUS, &format!("n_id_{i}"));
            a.push_decl(Decl::Axiom {
                name: ni,
                level_params: Box::new([]),
                ty: arr_nn,
                is_unsafe: false,
            });
            let ci = a.push_uninterned_const(ni, &[]);
            warm_calls.push(a.push_uninterned_app(c_f, ci));
        }
        let call_f = a.push_uninterned_app(c_f, c_id);
        let _ = bv0;

        let owned =
            crate::source::OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = crate::nat::Primitives::new_with_verify_rate(&view, 1);
        let naturals = crate::compute::SharedNaturals::default();
        let mut c = crate::Check::new(&view, prim, &naturals);
        c.limit = view.decls.len() as u32;

        // Warm past `HOT_PROMOTE_CALLS` (8) so `TakeArrow` genuinely promotes to `PAT_ARROW` on binder `k == 0`.
        for call in warm_calls {
            let v = c.eval(call.0, 0).unwrap();
            let ty = c.infer(v).unwrap();
            let exp_p = c.eval(c_p.0, 0).unwrap();
            assert!(c.eq(ty, exp_p).unwrap());
        }
        #[cfg(not(feature = "force-iter"))]
        {
            let f_ix = view.by_name[n_f.0 as usize] as usize;
            let tid = c.h.telescopes.by_decl[f_ix] as usize;
            assert!(
                tid != 0 && c.h.telescopes.headers[tid].all_binders_fast == 1,
                "TakeArrow must be promoted to TelePatNode fast binders"
            );
        }
        // Clear Heap (keeping `telescopes` with promoted `PAT_ARROW` intact!) so the very next
        // `Val::App` allocates at `start == 0` with `k == 0`!
        c.h.clear();
        assert_eq!(c.h.args.len(), 0);
        let v0 = c.eval(call_f.0, 0).unwrap();
        let crate::Val::App(_, start0, _) = c.node(v0) else {
            panic!("expected Val::App");
        };
        assert_eq!(
            start0, 0,
            "first Val::App after Heap::clear() must start at 0"
        );
        let ty0 = c.infer(v0).unwrap();
        let exp_p0 = c.eval(c_p.0, 0).unwrap();
        assert!(c.eq(ty0, exp_p0).unwrap());
    }

    #[test]
    fn pr552_plan_vm_rejects_mismatched_univ_arity_on_hot_def() {
        // Warms polymorphic `PolyWrap.{u} (α : Sort u) : Sort u := α` (or compound body with
        // `LVL_PARAM1` / `PLAN_SORT`) past `HOT_DEF_UNFOLDS`, then invokes it with `0` universe
        // arguments (`us = []`) to verify `len_of(params) != len_of(us)` prevents unchecked `us[0]` panic.
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let lu = a.intern_level(LevelNode::Param(u_nm));
        let lsu = a.intern_level(LevelNode::Succ(lu));
        let prop = a.push_uninterned_sort(l0);
        let type0 = a.push_uninterned_sort(l1);
        let sort_u = a.push_uninterned_sort(lu);
        let sort_su = a.push_uninterned_sort(lsu);
        let bv0 = a.push_uninterned_bvar(0);

        let n_box = a.intern_name_str(NameId::ANONYMOUS, "PolyBox");
        let box_ty = a.push_uninterned_forall(x_nm, sort_u, sort_u, bi);
        a.push_decl(Decl::Axiom {
            name: n_box,
            level_params: Box::new([u_nm]),
            ty: box_ty,
            is_unsafe: false,
        });
        let c_box_u = a.push_uninterned_const(n_box, &[lu]);
        let c_box_1 = a.push_uninterned_const(n_box, &[l1]);

        // `def PolyWrap.{u} (α : Sort u) : Sort u := PolyBox.{u} (PolyBox.{u} α)`
        // (compiles to `DEF_PLAN` with `PLAN_APP_CONST1` + `LVL_PARAM1` reading `us[0]`).
        let n_wrap = a.intern_name_str(NameId::ANONYMOUS, "PolyWrap");
        let wrap_ty = a.push_uninterned_forall(x_nm, sort_u, sort_u, bi);
        let b_inner = a.push_uninterned_app(c_box_u, bv0);
        let b_outer = a.push_uninterned_app(c_box_u, b_inner);
        let wrap_val = a.push_uninterned_lam(x_nm, sort_u, b_outer, bi);
        a.push_decl(Decl::Definition {
            name: n_wrap,
            level_params: Box::new([u_nm]),
            ty: wrap_ty,
            val: wrap_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_wrap]),
        });
        let _ = sort_su;

        let c_wrap_1 = a.push_uninterned_const(n_wrap, &[l1]);

        // Warm `PolyWrap` past `HOT_DEF_UNFOLDS` (8) via 12 distinct `ArgTy{i} : Type 0`
        // so `memo.wh` doesn't deduplicate and `PolyWrap` genuinely compiles into a `DEF_PLAN`.
        for i in 0..12u32 {
            let n_arg = a.intern_name_str(NameId::ANONYMOUS, &format!("ArgTy{i}"));
            a.push_decl(Decl::Axiom {
                name: n_arg,
                level_params: Box::new([]),
                ty: type0,
                is_unsafe: false,
            });
            let c_arg = a.push_uninterned_const(n_arg, &[]);
            let call_w = a.push_uninterned_app(c_wrap_1, c_arg);
            let exp_in = a.push_uninterned_app(c_box_1, c_arg);
            let exp_out = a.push_uninterned_app(c_box_1, exp_in);
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("WarmPoly{i}"));
            let ty = a.push_uninterned_forall(x_nm, call_w, exp_out, bi);
            let pf = a.push_uninterned_lam(x_nm, call_w, bv0, bi);
            a.push_decl(Decl::Definition {
                name: nm,
                level_params: Box::new([]),
                ty,
                val: pf,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([nm]),
            });
        }
        let owned =
            crate::source::OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = crate::nat::Primitives::new(&view);
        let naturals = crate::compute::SharedNaturals::default();
        let mut c = crate::Check::new(&view, prim, &naturals);
        for &g in &view.groups {
            c.check_group(g).expect("warm groups valid");
        }
        #[cfg(not(feature = "force-iter"))]
        {
            let wrap_ix = view.by_name[n_wrap.0 as usize] as usize;
            let pid = c.h.accel_l1.lookup_def(wrap_ix);
            assert!(
                pid != 0 && pid != super::plan_vm::PLAN_CANNOT,
                "PolyWrap must be compiled into L1 DEF_PLAN (got pid={pid})"
            );
        }
        c.limit = view.decls.len() as u32;
        // Directly construct a malformed `Val::App(Val::Const(PolyWrap, []), [Prop])`
        // (bypassing `eval`'s arity check) to test `try_delta_def_plan_v`'s defense-in-depth
        // `len_of(params) != len_of(us)` guard: must NOT panic OOB on `us[0]`.
        let bad_h = c.v_const(n_wrap.0, 0);
        let bad_v = c.app(bad_h, 1); // Val 1 is Sort(0)
        let _ = c.whnf(bad_v);
        let _ = prop;
    }

    #[test]
    fn pr552_tele_pat_rejects_wrong_mono_const_in_arrow_domain() {
        // Warms `TakeDepArrow : (α : Type) -> (N -> α) -> P` so binder `k = 1` has open domain
        // `N -> BVar(0)` (compiling to `PAT_ARROW(PAT_MONO_CONST(N), PAT_BVAR(0))`, NOT `PAT_CLOSED`!),
        // then checks `TakeDepArrow N m_to_n : P` where `m_to_n : M -> N` (wrong mono constant!).
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.push_uninterned_sort(l0);
        let type0 = a.push_uninterned_sort(l1);
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let bv0 = a.push_uninterned_bvar(0);
        let bv1 = a.push_uninterned_bvar(1);

        let n_n = a.intern_name_str(NameId::ANONYMOUS, "N");
        let n_m = a.intern_name_str(NameId::ANONYMOUS, "M");
        let n_m_to_n = a.intern_name_str(NameId::ANONYMOUS, "m_to_n");
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let n_f = a.intern_name_str(NameId::ANONYMOUS, "TakeDepArrow");
        for n in [n_n, n_m] {
            a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: type0,
                is_unsafe: false,
            });
        }
        let c_n = a.push_uninterned_const(n_n, &[]);
        let c_m = a.push_uninterned_const(n_m, &[]);
        let arr_nn = a.push_uninterned_forall(x_nm, c_n, c_n, bi);
        let arr_mn = a.push_uninterned_forall(x_nm, c_m, c_n, bi);
        a.push_decl(Decl::Axiom {
            name: n_m_to_n,
            level_params: Box::new([]),
            ty: arr_mn,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let c_m_to_n = a.push_uninterned_const(n_m_to_n, &[]);
        let c_p = a.push_uninterned_const(n_p, &[]);
        // `TakeDepArrow : ∀ (α : Type 0), (N -> α) -> P` (under `α = BVar(0)` -> under `_ : N`, `α = BVar(1)`)
        let dom_n_to_a = a.push_uninterned_forall(x_nm, c_n, bv1, bi);
        let f_ty_inner = a.push_uninterned_forall(x_nm, dom_n_to_a, c_p, bi);
        let f_ty = a.push_uninterned_forall(x_nm, type0, f_ty_inner, bi);
        a.push_decl(Decl::Axiom {
            name: n_f,
            level_params: Box::new([]),
            ty: f_ty,
            is_unsafe: false,
        });
        let c_f = a.push_uninterned_const(n_f, &[]);
        let c_f_n = a.push_uninterned_app(c_f, c_n);
        let bad_call = a.push_uninterned_app(c_f_n, c_m_to_n);
        let _ = bv0;

        for i in 0..12u32 {
            let ni = a.intern_name_str(NameId::ANONYMOUS, &format!("n_id_{i}"));
            a.push_decl(Decl::Axiom {
                name: ni,
                level_params: Box::new([]),
                ty: arr_nn,
                is_unsafe: false,
            });
            let ci = a.push_uninterned_const(ni, &[]);
            let good_call = a.push_uninterned_app(c_f_n, ci);
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("GoodArrow{i}"));
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty: c_p,
                val: good_call,
                all: Box::new([nm]),
            });
        }
        let n_bad = a.intern_name_str(NameId::ANONYMOUS, "BadArrow");
        a.push_decl(Decl::Theorem {
            name: n_bad,
            level_params: Box::new([]),
            ty: c_p,
            val: bad_call,
            all: Box::new([n_bad]),
        });
        let owned =
            crate::source::OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = crate::nat::Primitives::new(&view);
        let naturals = crate::compute::SharedNaturals::default();
        let mut c = crate::Check::new(&view, prim, &naturals);
        for &g in &view.groups[..view.groups.len() - 1] {
            c.check_group(g).expect("warm GoodArrow groups valid");
        }
        #[cfg(not(feature = "force-iter"))]
        {
            let f_ix = view.by_name[n_f.0 as usize] as usize;
            let tid = c.h.telescopes.by_decl[f_ix] as usize;
            assert!(
                tid != 0 && c.h.telescopes.headers[tid].all_binders_fast == 1,
                "TakeDepArrow must be promoted to TelePatNode fast binders before BadArrow"
            );
        }
        let res = c.check_group(*view.groups.last().unwrap());
        assert!(
            res.is_err(),
            "TelePatNode PAT_MONO_CONST must reject M -> N when N -> N expected: {res:?}"
        );
    }

    #[test]
    fn wave3_plan_vm_unified_regs_constn_valn_and_tele_pat_succ_param1() {
        let mut a = GlobalArena::new_uninterned();
        let bi = BinderInfo::Default;
        let x_nm = a.intern_name_str(NameId::ANONYMOUS, "x");
        let u_nm = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v_nm = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lv_u = a.intern_level(LevelNode::Param(u_nm));
        let lv_v = a.intern_level(LevelNode::Param(v_nm));
        let lv_sv = a.intern_level(LevelNode::Succ(lv_v));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let l2 = a.intern_level(LevelNode::Succ(l1));
        let type0 = a.intern_sort(l1);
        let sort_sv = a.intern_sort(lv_sv);
        let bv: Vec<ExprId> = (0..8).map(|i| a.intern_bvar(i)).collect();

        // Axiom T : Type 0, and 5-arg constant F5 : T -> T -> T -> T -> T -> T (exercises PLAN_APP_CONSTN).
        let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
        a.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let c_t = a.intern_const(n_t, &[]);
        let mut f5_ty = c_t;
        for _ in 0..5 {
            f5_ty = a.intern_forall(x_nm, c_t, f5_ty, bi);
        }
        let n_f5 = a.intern_name_str(NameId::ANONYMOUS, "F5");
        a.push_decl(Decl::Axiom {
            name: n_f5,
            level_params: Box::new([]),
            ty: f5_ty,
            is_unsafe: false,
        });
        let c_f5 = a.intern_const(n_f5, &[]);

        // `def d_wide (g : T -> T -> T -> T) (x0 x1 x2 x3 x4 : T) : T := F5 (g x0 x1 x2) x1 x2 x3 x4`
        // Exercises both `PLAN_APP_VALN` (`g x0 x1 x2`, arity 3) and `PLAN_APP_CONSTN` (`F5 ...`, arity 5)
        // over unified `plan_regs`.
        let g_ty1 = a.intern_forall(x_nm, c_t, c_t, bi);
        let g_ty2 = a.intern_forall(x_nm, c_t, g_ty1, bi);
        let g_ty = a.intern_forall(x_nm, c_t, g_ty2, bi);
        let mut dw_ty = c_t;
        for _ in 0..5 {
            dw_ty = a.intern_forall(x_nm, c_t, dw_ty, bi);
        }
        dw_ty = a.intern_forall(x_nm, g_ty, dw_ty, bi);
        let g1 = a.intern_app(bv[5], bv[4]);
        let g2 = a.intern_app(g1, bv[3]);
        let g_call = a.intern_app(g2, bv[2]);
        let f1 = a.intern_app(c_f5, g_call);
        let f2 = a.intern_app(f1, bv[3]);
        let f3 = a.intern_app(f2, bv[2]);
        let f4 = a.intern_app(f3, bv[1]);
        let f5_call = a.intern_app(f4, bv[0]);
        let mut dw_rhs = f5_call;
        for _ in 0..5 {
            dw_rhs = a.intern_lam(x_nm, c_t, dw_rhs, bi);
        }
        dw_rhs = a.intern_lam(x_nm, g_ty, dw_rhs, bi);
        let n_dw = a.intern_name_str(NameId::ANONYMOUS, "d_wide");
        a.push_decl(Decl::Definition {
            name: n_dw,
            level_params: Box::new([]),
            ty: dw_ty,
            val: dw_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_dw]),
        });
        let c_dw = a.intern_const(n_dw, &[]);

        // `axiom PolyBox.{u, v} : Sort (v + 1) -> Type 0`
        // `axiom UsePoly.{u, v} (A : Sort (v + 1)) (h : PolyBox.{u, v} A) : T`
        // Exercises `TelePatNode` `pat_waiting` + `LVL_SUCC_PARAM1` referencing param index 1 (`v`).
        let n_pbox = a.intern_name_str(NameId::ANONYMOUS, "PolyBox");
        let pbox_ty = a.intern_forall(x_nm, sort_sv, type0, bi);
        a.push_decl(Decl::Axiom {
            name: n_pbox,
            level_params: Box::new([u_nm, v_nm]),
            ty: pbox_ty,
            is_unsafe: false,
        });
        let c_pbox_uv = a.intern_const(n_pbox, &[lv_u, lv_v]);
        let pbox_a = a.intern_app(c_pbox_uv, bv[0]);
        let use_poly_inner = a.intern_forall(x_nm, pbox_a, c_t, bi);
        let use_poly_ty = a.intern_forall(x_nm, sort_sv, use_poly_inner, bi);
        let n_use_poly = a.intern_name_str(NameId::ANONYMOUS, "UsePoly");
        a.push_decl(Decl::Axiom {
            name: n_use_poly,
            level_params: Box::new([u_nm, v_nm]),
            ty: use_poly_ty,
            is_unsafe: false,
        });

        let n_g = a.intern_name_str(NameId::ANONYMOUS, "g0");
        a.push_decl(Decl::Axiom {
            name: n_g,
            level_params: Box::new([]),
            ty: g_ty,
            is_unsafe: false,
        });
        let c_g = a.intern_const(n_g, &[]);
        let n_v0 = a.intern_name_str(NameId::ANONYMOUS, "v0");
        a.push_decl(Decl::Axiom {
            name: n_v0,
            level_params: Box::new([]),
            ty: c_t,
            is_unsafe: false,
        });
        let c_v0 = a.intern_const(n_v0, &[]);

        // `def EqT (a b : T) : Prop := ∀ (P : T -> Prop), P a -> P b`
        let prop = a.intern_sort(LevelId::ZERO);
        let p_pred_ty = a.intern_forall(x_nm, c_t, prop, bi);
        let pa = a.intern_app(bv[0], bv[2]);
        let pb = a.intern_app(bv[1], bv[2]);
        let eqt_inner = a.intern_forall(x_nm, pa, pb, bi);
        let eqt_body = a.intern_forall(x_nm, p_pred_ty, eqt_inner, bi);
        let eqt_ty1 = a.intern_forall(x_nm, c_t, prop, bi);
        let eqt_ty = a.intern_forall(x_nm, c_t, eqt_ty1, bi);
        let eqt_rhs1 = a.intern_lam(x_nm, c_t, eqt_body, bi);
        let eqt_rhs = a.intern_lam(x_nm, c_t, eqt_rhs1, bi);
        let n_eqt = a.intern_name_str(NameId::ANONYMOUS, "EqT");
        a.push_decl(Decl::Definition {
            name: n_eqt,
            level_params: Box::new([]),
            ty: eqt_ty,
            val: eqt_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_eqt]),
        });
        let c_eqt = a.intern_const(n_eqt, &[]);

        // Build 16 theorems unfolding `d_wide` (triggers `PlanVm` `DEF_PLAN` compilation & execution
        // with `PLAN_APP_VALN` + `PLAN_APP_CONSTN`) and 16 calls to `UsePoly.{0, 1}` (triggers
        // `TelePatNode` promotion with `LVL_SUCC_PARAM1` at param index 1).
        let mut dw_app = a.intern_app(c_dw, c_g);
        for _ in 0..5 {
            dw_app = a.intern_app(dw_app, c_v0);
        }
        let ge1 = a.intern_app(c_g, c_v0);
        let ge2 = a.intern_app(ge1, c_v0);
        let g_exp = a.intern_app(ge2, c_v0);
        let mut f5_exp = a.intern_app(c_f5, g_exp);
        for _ in 0..4 {
            f5_exp = a.intern_app(f5_exp, c_v0);
        }
        let eq1 = a.intern_app(c_eqt, dw_app);
        let eq_goal = a.intern_app(eq1, f5_exp);
        let p_f5 = a.intern_app(bv[0], f5_exp);
        let refl_inner = a.intern_lam(x_nm, p_f5, bv[0], bi);
        let refl_val = a.intern_lam(x_nm, p_pred_ty, refl_inner, bi);

        let c_pbox_01 = a.intern_const(n_pbox, &[LevelId::ZERO, l1]);
        let hb_ty = a.intern_app(c_pbox_01, type0);
        let n_hb = a.intern_name_str(NameId::ANONYMOUS, "hb");
        a.push_decl(Decl::Axiom {
            name: n_hb,
            level_params: Box::new([]),
            ty: hb_ty,
            is_unsafe: false,
        });
        let c_hb = a.intern_const(n_hb, &[]);
        let c_use_poly_01 = a.intern_const(n_use_poly, &[LevelId::ZERO, l1]);
        let use1 = a.intern_app(c_use_poly_01, type0);
        let use_call = a.intern_app(use1, c_hb);
        let _ = l2;

        for i in 0..16u64 {
            let nm_d = a.intern_name_num(n_dw, i);
            a.push_decl(Decl::Theorem {
                name: nm_d,
                level_params: Box::new([]),
                ty: eq_goal,
                val: refl_val,
                all: Box::new([nm_d]),
            });
            let nm_p = a.intern_name_num(n_use_poly, i);
            a.push_decl(Decl::Definition {
                name: nm_p,
                level_params: Box::new([]),
                ty: c_t,
                val: use_call,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([nm_p]),
            });
        }
        a.finalize_readonly();

        for threads in [1usize, 4] {
            for verify_cache_rate in [0u32, 1] {
                let (out, stats) = check_arena_v2(
                    &a,
                    CheckConfig {
                        num_threads: threads,
                        policy: CheckPolicy::StrictArena,
                        verify_cache_rate,
                        ..CheckConfig::default()
                    },
                );
                assert!(
                    matches!(out, KernelOutcome::Accepted),
                    "wave3 plan_vm/tele_pat test failed (threads={threads}, verify={verify_cache_rate}): {out:?}"
                );
                assert!(stats.safe_checked >= 32);
            }
        }
    }
}
