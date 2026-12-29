//! Ring 1 Optional Acceleration Subsystem (`accel_vm`).
//!
//! Strictly separated from Ring 0 (`crate::tcb_core`): every module here is compiled out
//! under `--no-default-features --features minimal-tcb`, replaced by minimal Ring 0 stubs
//! (zero-sized caches, pure `num_bigint::BigUint` fallback, and strict sequential checking).
//!
//! - `compute/`: demand-driven call-by-need scalar evaluator & structural separator (`compute-accel`).
//! - `nat_fast`: Karatsuba/NTT/Lehmer-GCD big-integer arithmetic (`accel-vm`; moved out of `flk-ir`).
//! - `prim_cert`: bounded symbolic primitive certifier (`prim-cert`, implied by `accel-vm` and `flk-builtins-audit`).
//! - `telescope`: compiled `Pi` telescope matcher & `GroupFact` prefix cache (`accel-vm`).
//! - `copies`: alpha-isomorphic binder copy canonicalizer (`accel-vm`).
//! - `scheduler`: `RelatedOrder` + `GroupInstances` + `LocalityChunkPlan` + `AnyPlace` parallel pool (`accel-vm`).

pub(crate) mod compute;

#[cfg(feature = "accel-vm")]
pub(crate) mod copies;
#[cfg(feature = "accel-vm")]
pub mod nat_fast;
#[cfg(feature = "prim-cert")]
pub(crate) mod prim_cert;
#[cfg(feature = "accel-vm")]
pub(crate) mod scheduler;
#[cfg(feature = "accel-vm")]
pub(crate) mod telescope;

/// Pure-`num_bigint` Ring 0 fallback for `nat_fast` when `accel-vm` is compiled out.
#[cfg(not(feature = "accel-vm"))]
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
    use crate::source::{PagedHighUses, ProgramView, SrcNode, E};

    pub(crate) const DEFAULT_COPY_BUDGET: u32 = 0;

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

        #[inline(always)]
        pub(crate) fn resolve(&mut self, _p: &ProgramView<'_>, _e: E, _budget: u32) -> Option<E> {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn exact_mask61(_nodes: &[SrcNode], _uses_hi: &PagedHighUses, _e: E) -> Option<u64> {
        None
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
