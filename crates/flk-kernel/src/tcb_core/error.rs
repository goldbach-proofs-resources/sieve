//! Cold kernel error type (`V2Error`) and stack-inline `SmallArgs` buffer.

use std::num::NonZeroU32;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

use crate::decl::prefix_decl_name;
use crate::types::{KernelError, KernelOutcome};
use crate::V;

/// Stack-inline small argument list (zero unsafe, zero external crates).
#[derive(Clone, Debug)]
pub(crate) enum SmallArgs {
    Inline { buf: [V; 8], len: u8 },
    Heap(Vec<V>),
}

impl Default for SmallArgs {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallArgs {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self::Inline {
            buf: [0; 8],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn from_slice(xs: &[V]) -> Self {
        if xs.len() <= 8 {
            let mut buf = [0u32; 8];
            buf[..xs.len()].copy_from_slice(xs);
            Self::Inline {
                buf,
                len: xs.len() as u8,
            }
        } else {
            Self::Heap(xs.to_vec())
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, v: V) {
        if let Self::Inline { buf, len } = self {
            let l = *len as usize;
            if l < 8 {
                buf[l] = v;
                *len = (l + 1) as u8;
                return;
            }
        }
        self.push_slow(v);
    }

    #[cold]
    #[inline(never)]
    fn push_slow(&mut self, v: V) {
        match self {
            Self::Inline { buf, .. } => {
                let mut vec = Vec::with_capacity(16);
                vec.extend_from_slice(buf);
                vec.push(v);
                *self = Self::Heap(vec);
            }
            Self::Heap(vec) => vec.push(v),
        }
    }

    #[inline]
    pub(crate) fn to_vec(&self) -> Vec<V> {
        self.deref().to_vec()
    }
}

impl Deref for SmallArgs {
    type Target = [V];

    #[inline(always)]
    fn deref(&self) -> &[V] {
        match self {
            Self::Inline { buf, len } => &buf[..(*len as usize)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl DerefMut for SmallArgs {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [V] {
        match self {
            Self::Inline { buf, len } => &mut buf[..(*len as usize)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct V2Diagnostic {
    pub(crate) code: &'static str,
    pub(crate) detail: String,
}

#[derive(Clone, Debug)]
pub(crate) enum V2ErrorKind {
    Invalid(V2Diagnostic),
    Declined(String),
}

const ERR_SLAB_BITS: u32 = 14;
const ERR_SLAB_CAP: usize = 1usize << ERR_SLAB_BITS;
const ERR_IDX_MASK: u32 = (ERR_SLAB_CAP as u32) - 1;
const ERR_DECLINED_BIT: u32 = 1u32 << 31;
const ERR_GEN_MASK: u32 = !(ERR_DECLINED_BIT | ERR_IDX_MASK);
const ERR_GEN_MAX: u32 = ERR_GEN_MASK >> ERR_SLAB_BITS;
/// Reserved `generation == 0` token (never produced by `ErrSlab::alloc`, which uses
/// `1..=ERR_GEN_MAX`) representing cooperative parallel-worker cancellation.
const ERR_CANCELLED_RAW: u32 = ERR_DECLINED_BIT;

struct ErrSlot {
    generation: u32,
    kind: V2ErrorKind,
}

struct ErrSlab {
    slots: Vec<Option<ErrSlot>>,
    next: usize,
    /// Monotonic 17-bit nonzero generation counter (`1..=ERR_GEN_MAX`), preventing stale
    /// tokens from ever reading another thread's overwritten diagnostic on ring wraparound.
    generation: u32,
}

impl ErrSlab {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            next: 0,
            generation: 1,
        }
    }

    fn alloc(&mut self, kind: V2ErrorKind) -> V2Error {
        let is_declined = matches!(kind, V2ErrorKind::Declined(_));
        if self.slots.is_empty() {
            self.slots.resize_with(ERR_SLAB_CAP, || None);
        }
        let chosen = self.next;
        let generation = self.generation;
        self.slots[chosen] = Some(ErrSlot { generation, kind });
        let next = (chosen + 1) & (ERR_SLAB_CAP - 1);
        self.next = next;
        if next == 0 {
            self.generation = if generation >= ERR_GEN_MAX {
                1
            } else {
                generation + 1
            };
        }
        let mut raw = (generation << ERR_SLAB_BITS) | (chosen as u32);
        if is_declined {
            raw |= ERR_DECLINED_BIT;
        }
        let id = NonZeroU32::new(raw).expect("nonzero generation guarantees nonzero slab token");
        V2Error::Diagnostic(id)
    }

    fn lookup(&self, id: NonZeroU32) -> Option<V2ErrorKind> {
        let raw = id.get();
        let idx = (raw & ERR_IDX_MASK) as usize;
        let expected_gen = (raw & ERR_GEN_MASK) >> ERR_SLAB_BITS;
        self.slots
            .get(idx)
            .and_then(|slot| slot.as_ref())
            .filter(|slot| slot.generation == expected_gen)
            .map(|slot| slot.kind.clone())
    }

    fn decode_outcome(&self, err: V2Error) -> KernelOutcome {
        if err.is_cancelled() {
            return KernelOutcome::Declined("verification cancelled".into());
        }
        match err {
            V2Error::Diagnostic(id) => match self.lookup(id) {
                Some(V2ErrorKind::Invalid(d)) => {
                    KernelOutcome::Rejected(KernelError::new(d.code, d.detail))
                }
                Some(V2ErrorKind::Declined(s)) => KernelOutcome::Declined(s),
                None => {
                    if (id.get() & ERR_DECLINED_BIT) != 0 {
                        KernelOutcome::Declined("kernel diagnostic evicted".into())
                    } else {
                        KernelOutcome::Rejected(KernelError::new(
                            "KERNEL_ERROR",
                            "kernel diagnostic evicted",
                        ))
                    }
                }
            },
            V2Error::BudgetExhausted => {
                KernelOutcome::Declined("speculation budget exhausted".into())
            }
        }
    }
}

static ERR_SLAB: Mutex<ErrSlab> = Mutex::new(ErrSlab::new());

/// Zero-`Drop`, 4-byte `Copy` cold error token (`0` = `BudgetExhausted`, nonzero `u32` =
/// `[31: is_declined | 30..14: 17-bit nonzero generation | 13..0: 14-bit ring slot]`). Keeps
/// `R<V>`, `R<()>`, and `R<bool>` strictly `<= 8` bytes so every hot kernel call returns
/// in registers with zero `sret` stack pointer traffic and zero drop landing pads on the
/// happy path, while pinning `Rejected` vs `Declined` immutably in the token itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum V2Error {
    Diagnostic(NonZeroU32),
    BudgetExhausted,
}

impl V2Error {
    /// Zero-lock, zero-slab-allocation sentinel for cooperative parallel worker cancellation.
    /// Disjoint from `BudgetExhausted` so speculative `eq()` frames never swallow cancellation,
    /// while preserving `size_of::<V2Error>() == 4`.
    #[cfg_attr(not(feature = "native-io"), allow(dead_code))]
    pub(crate) const CANCELLED: Self =
        Self::Diagnostic(NonZeroU32::new(ERR_CANCELLED_RAW).expect("nonzero cancel sentinel"));

    #[inline(always)]
    pub(crate) fn is_cancelled(self) -> bool {
        self == Self::CANCELLED
    }

    #[cold]
    #[inline(never)]
    fn alloc_slab(kind: V2ErrorKind) -> Self {
        let mut slab = ERR_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        slab.alloc(kind)
    }

    #[cold]
    #[inline(never)]
    fn lookup_slab(id: NonZeroU32) -> Option<V2ErrorKind> {
        let slab = ERR_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        slab.lookup(id)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn invalid(code: &'static str, detail: impl Into<String>) -> Self {
        Self::alloc_slab(V2ErrorKind::Invalid(V2Diagnostic {
            code,
            detail: detail.into(),
        }))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn declined(detail: impl Into<String>) -> Self {
        Self::alloc_slab(V2ErrorKind::Declined(detail.into()))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn is_declined(self) -> bool {
        match self {
            Self::BudgetExhausted => false,
            Self::Diagnostic(id) => (id.get() & ERR_DECLINED_BIT) != 0,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at(self, decl_name: &str) -> Self {
        if self.is_cancelled() {
            return Self::CANCELLED;
        }
        match self {
            Self::Diagnostic(id) => match Self::lookup_slab(id) {
                Some(V2ErrorKind::Invalid(mut d)) => {
                    let mut err = KernelError::new(d.code, std::mem::take(&mut d.detail));
                    prefix_decl_name(&mut err, decl_name);
                    d.detail = err.detail;
                    Self::alloc_slab(V2ErrorKind::Invalid(d))
                }
                Some(V2ErrorKind::Declined(msg)) => {
                    Self::alloc_slab(V2ErrorKind::Declined(format!("[decl={decl_name}] {msg}")))
                }
                None => {
                    if (id.get() & ERR_DECLINED_BIT) != 0 {
                        Self::declined(format!("[decl={decl_name}] kernel diagnostic evicted"))
                    } else {
                        Self::invalid(
                            "KERNEL_ERROR",
                            format!("[decl={decl_name}] kernel diagnostic evicted"),
                        )
                    }
                }
            },
            Self::BudgetExhausted => Self::BudgetExhausted,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn from_outcome(outcome: KernelOutcome) -> Self {
        match outcome {
            KernelOutcome::Rejected(e) => Self::invalid(e.code, e.detail),
            KernelOutcome::Declined(s) => Self::declined(s),
            KernelOutcome::Accepted => {
                Self::invalid("INTERNAL", "unexpected Accepted outcome in error path")
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_outcome(self) -> KernelOutcome {
        if self.is_cancelled() {
            return KernelOutcome::Declined("verification cancelled".into());
        }
        let slab = ERR_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        slab.decode_outcome(self)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_kernel_error(self) -> KernelError {
        if self.is_cancelled() {
            return KernelError::new("CANCELLED", "verification cancelled");
        }
        match self {
            Self::Diagnostic(id) => match Self::lookup_slab(id) {
                Some(V2ErrorKind::Invalid(d)) => KernelError::new(d.code, d.detail),
                Some(V2ErrorKind::Declined(msg)) => KernelError::new("DECLINED", msg),
                None => {
                    if (id.get() & ERR_DECLINED_BIT) != 0 {
                        KernelError::new("DECLINED", "kernel diagnostic evicted")
                    } else {
                        KernelError::new("KERNEL_ERROR", "kernel diagnostic evicted")
                    }
                }
            },
            Self::BudgetExhausted => KernelError::new("BUDGET", "budget exhausted"),
        }
    }
}

pub(crate) type R<T> = Result<T, V2Error>;

const _: () = assert!(std::mem::size_of::<V2Error>() == 4);
const _: () = assert!(std::mem::size_of::<R<V>>() == 8);
const _: () = assert!(std::mem::size_of::<R<()>>() <= 8);
const _: () = assert!(std::mem::size_of::<R<bool>>() <= 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_error_slab_wraparound_preserves_verdict_and_never_aliases_other_errors() {
        // Test full ring wraparound on a private ErrSlab so running in parallel with other
        // multi-threaded tests never evicts live diagnostics from the process-global ERR_SLAB.
        let mut slab = ErrSlab::new();
        let orig_rej = slab.alloc(V2ErrorKind::Invalid(V2Diagnostic {
            code: "ORIG_REJECT",
            detail: "original reject detail".into(),
        }));
        let orig_dec = slab.alloc(V2ErrorKind::Declined("original decline detail".into()));
        assert!(!orig_rej.is_declined());
        assert!(orig_dec.is_declined());

        // Overwrite the entire 16,384-slot ring with opposite verdicts.
        for i in 0..(ERR_SLAB_CAP + 8) {
            let _ = slab.alloc(V2ErrorKind::Declined(format!("overwrite decline {i}")));
            let _ = slab.alloc(V2ErrorKind::Invalid(V2Diagnostic {
                code: "OVERWRITE_ERR",
                detail: format!("overwrite reject {i}"),
            }));
        }

        // Evicted tokens MUST keep their exact original verdict (`Rejected` vs `Declined`)
        // and MUST NOT alias the overwriting slot's diagnostic text.
        assert!(!orig_rej.is_declined());
        assert!(orig_dec.is_declined());
        match slab.decode_outcome(orig_rej) {
            KernelOutcome::Rejected(e) => {
                assert_eq!(e.code, "KERNEL_ERROR");
                assert!(e.detail.contains("evicted"));
            }
            other => panic!("evicted reject flipped verdict: {other:?}"),
        }
        match slab.decode_outcome(orig_dec) {
            KernelOutcome::Declined(msg) => {
                assert!(msg.contains("evicted"));
            }
            other => panic!("evicted decline flipped verdict: {other:?}"),
        }

        // Smoke-check live global slab round-trip without evicting sibling tests.
        let live_rej = V2Error::invalid("LIVE_REJECT", "live detail");
        match live_rej.into_outcome() {
            KernelOutcome::Rejected(e) => {
                assert_eq!(e.code, "LIVE_REJECT");
                assert_eq!(e.detail, "live detail");
            }
            other => panic!("unexpected live reject outcome: {other:?}"),
        }
    }

    #[test]
    fn small_args_inline_to_heap_push_slow_preserves_order() {
        let mut args = SmallArgs::new();
        for i in 1..=32u32 {
            args.push(i);
            assert_eq!(args.len(), i as usize);
            let expected: Vec<u32> = (1..=i).collect();
            assert_eq!(&*args, expected.as_slice());
            if i <= 8 {
                assert!(matches!(args, SmallArgs::Inline { .. }));
            } else {
                assert!(matches!(args, SmallArgs::Heap(_)));
            }
        }
    }

    #[test]
    fn issue596_v2_error_cancelled_sentinel_disjoint_and_zero_lock() {
        assert_eq!(std::mem::size_of::<V2Error>(), 4);
        assert!(V2Error::CANCELLED.is_cancelled());
        assert!(!V2Error::BudgetExhausted.is_cancelled());
        let rej = V2Error::invalid("TEST_ERR", "detail");
        assert!(!rej.is_cancelled());
        let dec = V2Error::declined("declined");
        assert!(!dec.is_cancelled());
        assert_eq!(V2Error::CANCELLED.at("Some.Decl"), V2Error::CANCELLED);
        assert!(matches!(
            V2Error::CANCELLED.into_outcome(),
            KernelOutcome::Declined(_)
        ));
        assert_eq!(V2Error::CANCELLED.into_kernel_error().code, "CANCELLED");
    }
}
