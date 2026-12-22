//! Cold kernel error type (`V2Error`) and stack-inline `SmallArgs` buffer.

use std::ops::{Deref, DerefMut};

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
        match self {
            Self::Inline { buf, len } => {
                let l = *len as usize;
                if l < 8 {
                    buf[l] = v;
                    *len = (l + 1) as u8;
                } else {
                    let mut vec = Vec::with_capacity(16);
                    vec.extend_from_slice(buf);
                    vec.push(v);
                    *self = Self::Heap(vec);
                }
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

/// Thin 1-word cold error type (`BudgetExhausted` uses the `Box` null-pointer niche)
/// so `R<V> = Result<V, V2Error>` fits in 2 registers (`<= 16` bytes on 64-bit).
#[derive(Clone, Debug)]
pub(crate) enum V2Error {
    Boxed(Box<V2ErrorKind>),
    BudgetExhausted,
}

impl V2Error {
    #[cold]
    #[inline(never)]
    pub(crate) fn invalid(code: &'static str, detail: impl Into<String>) -> Self {
        Self::Boxed(Box::new(V2ErrorKind::Invalid(V2Diagnostic {
            code,
            detail: detail.into(),
        })))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn declined(detail: impl Into<String>) -> Self {
        Self::Boxed(Box::new(V2ErrorKind::Declined(detail.into())))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at(self, decl_name: &str) -> Self {
        match self {
            Self::Boxed(mut kind) => {
                match &mut *kind {
                    V2ErrorKind::Invalid(d) => {
                        let mut err = KernelError::new(d.code, std::mem::take(&mut d.detail));
                        prefix_decl_name(&mut err, decl_name);
                        d.detail = err.detail;
                    }
                    V2ErrorKind::Declined(msg) => {
                        *msg = format!("[decl={decl_name}] {msg}");
                    }
                }
                Self::Boxed(kind)
            }
            Self::BudgetExhausted => Self::BudgetExhausted,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_outcome(self) -> KernelOutcome {
        match self {
            Self::Boxed(kind) => match *kind {
                V2ErrorKind::Invalid(d) => {
                    KernelOutcome::Rejected(KernelError::new(d.code, d.detail))
                }
                V2ErrorKind::Declined(s) => KernelOutcome::Declined(s),
            },
            Self::BudgetExhausted => KernelOutcome::Declined("speculation budget exhausted".into()),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_kernel_error(self) -> KernelError {
        match self {
            Self::Boxed(kind) => match *kind {
                V2ErrorKind::Invalid(d) => KernelError::new(d.code, d.detail),
                V2ErrorKind::Declined(msg) => KernelError::new("DECLINED", msg),
            },
            Self::BudgetExhausted => KernelError::new("BUDGET", "budget exhausted"),
        }
    }
}

pub(crate) type R<T> = Result<T, V2Error>;

const _: () = assert!(std::mem::size_of::<V2Error>() == std::mem::size_of::<usize>());
const _: () = assert!(std::mem::size_of::<R<V>>() <= 16);
