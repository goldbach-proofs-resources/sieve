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
pub mod nat_fast;
#[cfg(feature = "accel-vm")]
pub(crate) mod plan_vm;
#[cfg(feature = "prim-cert")]
pub(crate) mod prim_cert;
#[cfg(feature = "accel-vm")]
pub(crate) mod quick_ind;
#[cfg(feature = "accel-vm")]
pub(crate) mod scheduler;
#[cfg(feature = "accel-vm")]
pub(crate) mod telescope;

#[cfg(feature = "accel-vm")]
pub(crate) use self::code_store::{SharedCodeStore, WorkerAccelCache};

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
        #[inline(always)]
        pub(crate) const fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub(crate) fn clear(&mut self) {}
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

        for i in 0..n {
            let nm = a.intern_name_num(n_pnot, u64::from(i));
            let is_last_bad = bad && i + 1 == n;
            let ty = if is_last_bad {
                c_f
            } else if (i & 1) == 0 {
                unfold_goal
            } else {
                target_pnot
            };
            a.push_decl(Decl::Theorem {
                name: nm,
                level_params: Box::new([]),
                ty,
                val: mk_call,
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
        // 1. Small program stays at default initial capacity; large program pre-sizes DenseIndex.
        let h_small = Heap::for_program_workers_with_budget(1_000, 1, 0);
        let h_large = Heap::for_program_workers_with_budget(1_000_000, 1, 0);
        assert_eq!(h_small.ids.capacity(), 2048);
        assert!(h_large.ids.capacity() > h_small.ids.capacity());
        assert_eq!(h_large.val_limit, h_small.val_limit);

        // 2. V2Transaction rollback resets SharedCodeStore & WorkerAccelCache cleanly.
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
}
