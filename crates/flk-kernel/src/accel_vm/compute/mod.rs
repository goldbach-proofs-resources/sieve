//! Isolated demand-driven call-by-need scalar evaluator and structural
//! separator for `kernel_v2`.
//!
//! Soundness invariants:
//! - Scalar evaluation only returns concrete `Val::Small` / `Val::Big` or `Bool.true` / `Bool.false`.
//! - Any unfamiliar, open, stuck, erased-proof, or over-budget term cleanly returns `Ok(None)`,
//!   handing control back to the general checker with zero state pollution.
//! - Binary typeclass wrapper shortcuts (e.g., `HAdd.hAdd`) NEVER trust names alone:
//!   every wrapper is dynamically verified via symbolic probes against the registered definitions
//!   strictly below `self.limit`.
//! - Stdlib shortcuts (`ite`, `dite`, `List.length`, `List.get`, `List.get?` / `List.get?Internal`,
//!   `List.getLast`, `List.concat`, `List.set`, `Nat.log2`) NEVER trust names alone (#342): every
//!   shortcut is gated by strict canonical inductive/constructor structural checks PLUS universal
//!   symbolic induction probes over opaque cells strictly below `self.limit`.
//! - Structural separation (`separated`) ONLY returns `true` (provably unequal) when both sides
//!   reduce in one shared GC'd machine to distinct `Nat` literals, distinct `Bool` constructors,
//!   or distinct constructors of a syntactically non-`Prop` inductive (`returns_type == true`).
//!   For open terms, substitution separation is ONLY permitted when EVERY reachable `Val::Local`
//!   has closed type `Nat` or `Bool` (zero dependent hypotheses, sound by CIC substitution congruence).
//! - Uses `crate::nat_fast` for big-integer arithmetic and enforces the same `MAX_BITS` /
//!   `shift_count` / `power_count` limits as `nat.rs`.

#[cfg(feature = "compute-accel")]
mod bignat_slab;
#[cfg(feature = "compute-accel")]
mod disjoint;
#[cfg(feature = "compute-accel")]
mod gc;
#[cfg(feature = "compute-accel")]
mod machine;
#[cfg(feature = "compute-accel")]
mod nat_ops;
#[cfg(feature = "compute-accel")]
mod state;
#[cfg(feature = "compute-accel")]
mod stdlib_probe;
#[cfg(feature = "compute-accel")]
mod template;
#[cfg(feature = "compute-accel")]
#[cfg(test)]
mod tests;

#[cfg(feature = "compute-accel")]
pub(crate) use self::state::{ComputeScratch, SharedNaturals};

#[cfg(not(feature = "compute-accel"))]
mod stub {
    use crate::source::Name;
    use crate::{Check, R, V};

    #[derive(Default)]
    pub(crate) struct SharedNaturals {
        _priv: (),
    }

    impl SharedNaturals {
        #[inline]
        pub(crate) fn retain_names_below(&self, _cutoff: u32) {}

        #[inline]
        pub(crate) fn remove_name(&self, _name: Name) {}
    }

    #[derive(Default)]
    pub(crate) struct ComputeScratch {
        _priv: (),
    }

    impl ComputeScratch {
        #[inline]
        pub(crate) fn clear_for_new_program(&mut self) {}
    }

    impl Check<'_> {
        #[inline]
        pub(crate) fn compute(&mut self, _root: V) -> R<Option<V>> {
            let _ = self.naturals;
            Ok(None)
        }

        #[inline]
        pub(crate) fn separated(&mut self, _a: V, _b: V) -> R<bool> {
            Ok(false)
        }
    }
}

#[cfg(not(feature = "compute-accel"))]
pub(crate) use self::stub::{ComputeScratch, SharedNaturals};

#[cfg(all(test, not(feature = "compute-accel")))]
mod minimal_tcb_tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::{Check, CheckPolicy, Val};

    #[test]
    fn compute_accel_disabled_returns_noop_without_error() {
        let arena = GlobalArena::new_uninterned();
        let prog = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = prog.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut check = Check::new(&view, prim, &nats);
        let a = check.v(Val::Small(1));
        let b = check.v(Val::Small(2));
        assert_eq!(check.compute(a).unwrap(), None);
        assert!(!check.separated(a, b).unwrap());
    }
}
