//! Bounded, lazy, pure-safe order-preserving alpha-isomorphism cache (`CopyCache`).
//!
//! Resolves `Some(fc)` for small-to-medium open `Lam`/`Pi` expressions evaluated by the
//! checker so alpha-isomorphic open binders share identical `Scope(fc_body, cap_env)` and
//! value-keyed `EvpCache` hits across the entire program, while returning `None` for giant
//! one-off proof lambdas so they neither burn walk instructions nor pollute `EvpCache`.
//!
//! Design properties:
//! - **Zero startup cost & zero `OwnedProgram` footprint**: no eager scan during `freeze()`.
//! - **Fixed L3-resident memory**: 2-way MRU direct-mapped `memo` (`e -> Some(fc) | None`,
//!   16 bytes per bucket) + 3-way cache-line-aligned inline-key `dedup` (`CopyBucket3`,
//!   `keep-first` way 0 + two rolling ways, 64 bytes per bucket). Lazily allocated only when
//!   open binders with `<= 4` free vars are evaluated.
//! - **100% exact structural matching**: every dedup hit checks the full inline key
//!   `(kind, fa, fb, ra, rb)` verbatim — never hash-only.
//! - **O(1) OS stack**: recursion depth is strictly bounded by the small node budget (`<= 64`).

use crate::source::{
    PagedHighUses, ProgramView, SrcExpr, SrcNode, BVAR_MASK, E, HIGH_USE, HIGH_USE_HI_OVERFLOW,
    LOW_USE_MASK, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_LAM, TAG_PI, TAG_PROJ,
};
use crate::{Check, Env, V};

/// Maximum distinct free variables tracked by `CopyCache` (`rel_a` and `rel_b` each
/// fit in 30 bits, leaving bits 30..32 of `ra_kind` for the 2-bit node kind and bit 30
/// of `rb` for `Lam`/`Pi`'s `uses_bvar0` flag).
pub(crate) const MAX_COPY_VARS: u32 = 30;

/// Default maximum new AST nodes walked per open binder resolution.
pub(crate) const DEFAULT_COPY_BUDGET: u32 = 24;

const KIND_APP: u32 = 0 << 30;
const KIND_LAM: u32 = 1 << 30;
const KIND_PI: u32 = 2 << 30;
const KIND_PROJ: u32 = 3 << 30;
const MAX_PROJ_FIDX: u32 = (1u32 << 30) - 1;

/// Extract the exact 61-bit loose-BVar bitmask of `e` if it has no `BVar >= 61`, else `None`.
#[inline(always)]
pub(crate) fn exact_mask61(nodes: &[SrcNode], uses_hi: &PagedHighUses, e: E) -> Option<u64> {
    let u = nodes[e as usize].uses;
    if (u & HIGH_USE) == 0 {
        Some(u64::from(u & LOW_USE_MASK))
    } else {
        let hi = uses_hi.get(e);
        if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
            Some(u64::from(u & LOW_USE_MASK) | (u64::from(hi) << 30))
        } else {
            None
        }
    }
}

/// Fast-path 30-bit relative masks `(rel_a, rel_b)` for `ma, mb < (1 << 30)`.
/// Handles `99%+` of Lean AST nodes (closed operand, identical masks, single-BVar operand,
/// contiguous union mask, disjoint ordered masks) in O(1) without any bit loop.
#[inline(always)]
fn rel_masks_low30(ma: u32, mb: u32) -> (u32, u32) {
    if ma == 0 {
        return (0, (1u32 << mb.count_ones()) - 1);
    }
    if mb == 0 {
        return ((1u32 << ma.count_ones()) - 1, 0);
    }
    if ma == mb {
        let all = (1u32 << ma.count_ones()) - 1;
        return (all, all);
    }
    if (mb & (mb - 1)) == 0 {
        let below = (ma & (mb - 1)).count_ones();
        if (ma & mb) != 0 {
            return ((1u32 << ma.count_ones()) - 1, 1u32 << below);
        }
        let rb = 1u32 << below;
        return (((1u32 << (ma.count_ones() + 1)) - 1) ^ rb, rb);
    }
    if (ma & (ma - 1)) == 0 {
        let below = (mb & (ma - 1)).count_ones();
        if (mb & ma) != 0 {
            return (1u32 << below, (1u32 << mb.count_ones()) - 1);
        }
        let ra = 1u32 << below;
        return (ra, ((1u32 << (mb.count_ones() + 1)) - 1) ^ ra);
    }
    let m = ma | mb;
    let tz = m.trailing_zeros();
    let s = m >> tz;
    if (s & (s + 1)) == 0 {
        return (ma >> tz, mb >> tz);
    }
    if ma < (mb & mb.wrapping_neg()) {
        let ca = ma.count_ones();
        let cb = mb.count_ones();
        return ((1u32 << ca) - 1, ((1u32 << cb) - 1) << ca);
    }
    if mb < (ma & ma.wrapping_neg()) {
        let ca = ma.count_ones();
        let cb = mb.count_ones();
        return (((1u32 << ca) - 1) << cb, (1u32 << cb) - 1);
    }
    rel_masks_low30_slow(ma, mb, m)
}

#[inline(never)]
fn rel_masks_low30_slow(ma: u32, mb: u32, mut m: u32) -> (u32, u32) {
    let mut ra = 0u32;
    let mut rb = 0u32;
    let mut bit = 1u32;
    while m != 0 {
        let lsb = m & m.wrapping_neg();
        if (ma & lsb) != 0 {
            ra |= bit;
        }
        if (mb & lsb) != 0 {
            rb |= bit;
        }
        bit <<= 1;
        m ^= lsb;
    }
    (ra, rb)
}

/// Exact 61-bit relative masks `(rel_a, rel_b)` with `popcount(ma | mb) <= 30`.
#[inline]
fn rel_masks_u64(ma: u64, mb: u64) -> (u32, u32) {
    if (ma | mb) < (1u64 << 30) {
        return rel_masks_low30(ma as u32, mb as u32);
    }
    if ma == 0 {
        return (0, (1u32 << mb.count_ones()) - 1);
    }
    if mb == 0 {
        return ((1u32 << ma.count_ones()) - 1, 0);
    }
    if ma == mb {
        let all = (1u32 << ma.count_ones()) - 1;
        return (all, all);
    }
    if (mb & (mb - 1)) == 0 {
        let below = (ma & (mb - 1)).count_ones();
        if (ma & mb) != 0 {
            return ((1u32 << ma.count_ones()) - 1, 1u32 << below);
        }
        let rb = 1u32 << below;
        return (((1u32 << (ma.count_ones() + 1)) - 1) ^ rb, rb);
    }
    if (ma & (ma - 1)) == 0 {
        let below = (mb & (ma - 1)).count_ones();
        if (mb & ma) != 0 {
            return (1u32 << below, (1u32 << mb.count_ones()) - 1);
        }
        let ra = 1u32 << below;
        return (ra, ((1u32 << (mb.count_ones() + 1)) - 1) ^ ra);
    }
    let mut m = ma | mb;
    let tz = m.trailing_zeros();
    let s = m >> tz;
    if (s & (s + 1)) == 0 {
        return ((ma >> tz) as u32, (mb >> tz) as u32);
    }
    let mut ra = 0u32;
    let mut rb = 0u32;
    let mut bit = 1u32;
    while m != 0 {
        let lsb = m & m.wrapping_neg();
        if (ma & lsb) != 0 {
            ra |= bit;
        }
        if (mb & lsb) != 0 {
            rb |= bit;
        }
        bit <<= 1;
        m ^= lsb;
    }
    (ra, rb)
}

/// 20-byte exact-key dedup slot; 3 ways + 4-byte pad form one 64B cache-line bucket.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CopySlot {
    fa: E,
    fb: E,
    ra_kind: u32,
    rb: u32,
    rep_plus1: E,
}

const _: () = assert!(std::mem::size_of::<CopySlot>() == 20);

/// Cache-line-aligned 3-way dedup bucket (`64B`, zero cache-line splits, power-of-2 stride).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
struct CopyBucket3 {
    slots: [CopySlot; 3],
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<CopyBucket3>() == 64);

/// 8-byte 2-way MRU memo slot:
/// - `e == u32::MAX`: empty slot
/// - `fc_raw == u32::MAX`: cached `None` (exceeded budget or ineligible; skip `EvpCache`)
/// - `fc_raw != u32::MAX`: cached `Some(fc_raw)`
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CopyMemo {
    e: E,
    fc_raw: E,
}

impl Default for CopyMemo {
    fn default() -> Self {
        Self {
            e: u32::MAX,
            fc_raw: u32::MAX,
        }
    }
}

const _: () = assert!(std::mem::size_of::<CopyMemo>() == 8);

const COPY_NONE: E = u32::MAX;
const COPY_MISS: E = u32::MAX - 1;

#[inline(always)]
fn hash_copy_slot(fa: E, fb: E, ra_kind: u32, rb: u32) -> u32 {
    let k0 = u64::from(fa) | (u64::from(fb) << 32);
    let k1 = u64::from(ra_kind) | (u64::from(rb) << 32);
    let mut h = k0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= k1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 31;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    (h >> 32) as u32
}

#[inline(always)]
fn hash_expr_id(e: E) -> u32 {
    (u64::from(e).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32
}

macro_rules! define_copy_storage {
    ($name:ident, $elem:ty, $default_expr:expr) => {
        #[cfg(target_pointer_width = "64")]
        #[repr(u8)]
        enum $name {
            B13(Box<[$elem; 1 << 13]>) = 32 - 13,
            B14(Box<[$elem; 1 << 14]>) = 32 - 14,
            B15(Box<[$elem; 1 << 15]>) = 32 - 15,
            B16(Box<[$elem; 1 << 16]>) = 32 - 16,
            B17(Box<[$elem; 1 << 17]>) = 32 - 17,
            B18(Box<[$elem; 1 << 18]>) = 32 - 18,
            B19(Box<[$elem; 1 << 19]>) = 32 - 19,
            B20(Box<[$elem; 1 << 20]>) = 32 - 20,
            B21(Box<[$elem; 1 << 21]>) = 32 - 21,
        }

        #[cfg(not(target_pointer_width = "64"))]
        #[repr(u8)]
        enum $name {
            B13(Box<[$elem; 1 << 13]>) = 32 - 13,
            B14(Box<[$elem; 1 << 14]>) = 32 - 14,
            B15(Box<[$elem; 1 << 15]>) = 32 - 15,
            B16(Box<[$elem; 1 << 16]>) = 32 - 16,
            B17(Box<[$elem; 1 << 17]>) = 32 - 17,
            B18(Box<[$elem; 1 << 18]>) = 32 - 18,
        }

        impl $name {
            fn alloc<const N: usize>() -> Box<[$elem; N]> {
                vec![$default_expr; N]
                    .into_boxed_slice()
                    .try_into()
                    .expect("fixed CopyCache bucket count")
            }

            fn new_bits(bits: u32) -> Self {
                #[cfg(target_pointer_width = "64")]
                match bits {
                    0..=13 => Self::B13(Self::alloc::<{ 1 << 13 }>()),
                    14 => Self::B14(Self::alloc::<{ 1 << 14 }>()),
                    15 => Self::B15(Self::alloc::<{ 1 << 15 }>()),
                    16 => Self::B16(Self::alloc::<{ 1 << 16 }>()),
                    17 => Self::B17(Self::alloc::<{ 1 << 17 }>()),
                    18 => Self::B18(Self::alloc::<{ 1 << 18 }>()),
                    19 => Self::B19(Self::alloc::<{ 1 << 19 }>()),
                    20 => Self::B20(Self::alloc::<{ 1 << 20 }>()),
                    _ => Self::B21(Self::alloc::<{ 1 << 21 }>()),
                }
                #[cfg(not(target_pointer_width = "64"))]
                match bits {
                    0..=13 => Self::B13(Self::alloc::<{ 1 << 13 }>()),
                    14 => Self::B14(Self::alloc::<{ 1 << 14 }>()),
                    15 => Self::B15(Self::alloc::<{ 1 << 15 }>()),
                    16 => Self::B16(Self::alloc::<{ 1 << 16 }>()),
                    17 => Self::B17(Self::alloc::<{ 1 << 17 }>()),
                    _ => Self::B18(Self::alloc::<{ 1 << 18 }>()),
                }
            }

            #[inline(always)]
            fn get_mut(&mut self, hash: u32) -> &mut $elem {
                #[cfg(target_pointer_width = "64")]
                match self {
                    Self::B13(a) => &mut a[(hash >> (32 - 13)) as usize],
                    Self::B14(a) => &mut a[(hash >> (32 - 14)) as usize],
                    Self::B15(a) => &mut a[(hash >> (32 - 15)) as usize],
                    Self::B16(a) => &mut a[(hash >> (32 - 16)) as usize],
                    Self::B17(a) => &mut a[(hash >> (32 - 17)) as usize],
                    Self::B18(a) => &mut a[(hash >> (32 - 18)) as usize],
                    Self::B19(a) => &mut a[(hash >> (32 - 19)) as usize],
                    Self::B20(a) => &mut a[(hash >> (32 - 20)) as usize],
                    Self::B21(a) => &mut a[(hash >> (32 - 21)) as usize],
                }
                #[cfg(not(target_pointer_width = "64"))]
                match self {
                    Self::B13(a) => &mut a[(hash >> (32 - 13)) as usize],
                    Self::B14(a) => &mut a[(hash >> (32 - 14)) as usize],
                    Self::B15(a) => &mut a[(hash >> (32 - 15)) as usize],
                    Self::B16(a) => &mut a[(hash >> (32 - 16)) as usize],
                    Self::B17(a) => &mut a[(hash >> (32 - 17)) as usize],
                    Self::B18(a) => &mut a[(hash >> (32 - 18)) as usize],
                }
            }

            fn clear(&mut self) {
                #[cfg(target_pointer_width = "64")]
                match self {
                    Self::B13(a) => a.fill($default_expr),
                    Self::B14(a) => a.fill($default_expr),
                    Self::B15(a) => a.fill($default_expr),
                    Self::B16(a) => a.fill($default_expr),
                    Self::B17(a) => a.fill($default_expr),
                    Self::B18(a) => a.fill($default_expr),
                    Self::B19(a) => a.fill($default_expr),
                    Self::B20(a) => a.fill($default_expr),
                    Self::B21(a) => a.fill($default_expr),
                }
                #[cfg(not(target_pointer_width = "64"))]
                match self {
                    Self::B13(a) => a.fill($default_expr),
                    Self::B14(a) => a.fill($default_expr),
                    Self::B15(a) => a.fill($default_expr),
                    Self::B16(a) => a.fill($default_expr),
                    Self::B17(a) => a.fill($default_expr),
                    Self::B18(a) => a.fill($default_expr),
                }
            }
        }
    };
}

define_copy_storage!(CopyMemoStorage, [CopyMemo; 2], [CopyMemo::default(); 2]);
define_copy_storage!(CopyDedupStorage, CopyBucket3, CopyBucket3::default());

impl CopyMemoStorage {
    #[inline(always)]
    fn get(&self, hash: u32) -> &[CopyMemo; 2] {
        #[cfg(target_pointer_width = "64")]
        match self {
            Self::B13(a) => &a[(hash >> (32 - 13)) as usize],
            Self::B14(a) => &a[(hash >> (32 - 14)) as usize],
            Self::B15(a) => &a[(hash >> (32 - 15)) as usize],
            Self::B16(a) => &a[(hash >> (32 - 16)) as usize],
            Self::B17(a) => &a[(hash >> (32 - 17)) as usize],
            Self::B18(a) => &a[(hash >> (32 - 18)) as usize],
            Self::B19(a) => &a[(hash >> (32 - 19)) as usize],
            Self::B20(a) => &a[(hash >> (32 - 20)) as usize],
            Self::B21(a) => &a[(hash >> (32 - 21)) as usize],
        }
        #[cfg(not(target_pointer_width = "64"))]
        match self {
            Self::B13(a) => &a[(hash >> (32 - 13)) as usize],
            Self::B14(a) => &a[(hash >> (32 - 14)) as usize],
            Self::B15(a) => &a[(hash >> (32 - 15)) as usize],
            Self::B16(a) => &a[(hash >> (32 - 16)) as usize],
            Self::B17(a) => &a[(hash >> (32 - 17)) as usize],
            Self::B18(a) => &a[(hash >> (32 - 18)) as usize],
        }
    }
}

struct CopyTables {
    memo: CopyMemoStorage,
    dedup: CopyDedupStorage,
    first_bvar: E,
}

impl CopyTables {
    #[inline(always)]
    fn memo_get_raw(&self, e: E) -> E {
        let b = self.memo.get(hash_expr_id(e));
        if b[0].e == e {
            return b[0].fc_raw;
        }
        if b[1].e == e {
            return b[1].fc_raw;
        }
        COPY_MISS
    }

    #[inline(always)]
    fn memo_put(&mut self, e: E, fc_raw: E) {
        let b = self.memo.get_mut(hash_expr_id(e));
        if b[0].e != e {
            b[1] = b[0];
        }
        b[0] = CopyMemo { e, fc_raw };
    }

    #[inline(always)]
    fn intern_key(&mut self, e: E, fa: E, fb: E, ra_kind: u32, rb: u32) -> E {
        let bucket = &mut self
            .dedup
            .get_mut(hash_copy_slot(fa, fb, ra_kind, rb))
            .slots;
        let s0 = bucket[0];
        if s0.rep_plus1 != 0 && s0.fa == fa && s0.fb == fb && s0.ra_kind == ra_kind && s0.rb == rb {
            return s0.rep_plus1 - 1;
        }
        let s1 = bucket[1];
        if s1.rep_plus1 != 0 && s1.fa == fa && s1.fb == fb && s1.ra_kind == ra_kind && s1.rb == rb {
            return s1.rep_plus1 - 1;
        }
        let s2 = bucket[2];
        if s2.rep_plus1 != 0 && s2.fa == fa && s2.fb == fb && s2.ra_kind == ra_kind && s2.rb == rb {
            return s2.rep_plus1 - 1;
        }
        let new_slot = CopySlot {
            fa,
            fb,
            ra_kind,
            rb,
            rep_plus1: e + 1,
        };
        if s0.rep_plus1 == 0 {
            bucket[0] = new_slot;
        } else if s1.rep_plus1 == 0 {
            bucket[1] = new_slot;
        } else {
            bucket[2] = new_slot;
        }
        e
    }

    /// Inline fast path for child resolution: handles closed terms, `TAG_BVAR`, and `memo` hits
    /// without pushing a recursive `resolve_rec_inner` frame.
    #[inline(always)]
    fn resolve_child_loaded(
        &mut self,
        p: &ProgramView<'_>,
        e: E,
        node: &SrcNode,
        rem: &mut u32,
    ) -> E {
        if (node.uses & BVAR_MASK) == 0 {
            return e;
        }
        if node.tag() == TAG_BVAR {
            return if node.b() < 61 {
                if self.first_bvar == COPY_NONE {
                    self.first_bvar = e;
                }
                self.first_bvar
            } else {
                COPY_NONE
            };
        }
        let raw = self.memo_get_raw(e);
        if raw != COPY_MISS {
            return raw;
        }
        if *rem == 0 {
            return COPY_NONE;
        }
        self.resolve_rec_inner(p, e, node, rem)
    }

    fn resolve_rec_inner(&mut self, p: &ProgramView<'_>, e: E, node: &SrcNode, rem: &mut u32) -> E {
        if *rem == 0 {
            return COPY_NONE;
        }
        *rem -= 1;

        let u = node.uses;
        if (u & HIGH_USE) != 0 {
            let hi = p.uses_hi.get(e);
            if (hi & HIGH_USE_HI_OVERFLOW) != 0 {
                self.memo_put(e, COPY_NONE);
                return COPY_NONE;
            }
            let m_e = u64::from(u & LOW_USE_MASK) | (u64::from(hi) << 30);
            if m_e == 0 || m_e.count_ones() > MAX_COPY_VARS {
                self.memo_put(e, COPY_NONE);
                return COPY_NONE;
            }
        }
        let tag = node.tag();
        let fc = match tag {
            TAG_APP => {
                let a = node.a();
                let b = node.b();
                if a >= e || b >= e {
                    return COPY_NONE;
                }
                let na = p.node(a);
                let ua = na.uses;
                let fa = self.resolve_child_loaded(p, a, na, rem);
                if fa == COPY_NONE {
                    return COPY_NONE;
                }
                let nb = p.node(b);
                let ub = nb.uses;
                let fb = self.resolve_child_loaded(p, b, nb, rem);
                if fb == COPY_NONE {
                    return COPY_NONE;
                }
                let (ra, rb) = if (u & HIGH_USE) == 0 {
                    rel_masks_low30(ua & LOW_USE_MASK, ub & LOW_USE_MASK)
                } else {
                    let Some(ma) = exact_mask61(p.nodes, p.uses_hi, a) else {
                        return COPY_NONE;
                    };
                    let Some(mb) = exact_mask61(p.nodes, p.uses_hi, b) else {
                        return COPY_NONE;
                    };
                    rel_masks_u64(ma, mb)
                };
                self.intern_key(e, fa, fb, ra | KIND_APP, rb)
            }
            TAG_LAM | TAG_PI => {
                let a = node.a();
                let b = node.b();
                if a >= e || b >= e {
                    return COPY_NONE;
                }
                let na = p.node(a);
                let ua = na.uses;
                let fa = self.resolve_child_loaded(p, a, na, rem);
                if fa == COPY_NONE {
                    return COPY_NONE;
                }
                let nb = p.node(b);
                let ub = nb.uses;
                let fb = self.resolve_child_loaded(p, b, nb, rem);
                if fb == COPY_NONE {
                    return COPY_NONE;
                }
                let kind_bits = if tag == TAG_LAM { KIND_LAM } else { KIND_PI };
                let (ra, rb) = if (u & HIGH_USE) == 0 && (ub & HIGH_USE) == 0 {
                    let ma = ua & LOW_USE_MASK;
                    let mb_raw = ub & LOW_USE_MASK;
                    let (ra, rb0) = rel_masks_low30(ma, mb_raw >> 1);
                    (ra, rb0 | ((mb_raw & 1) << 30))
                } else {
                    let Some(ma) = exact_mask61(p.nodes, p.uses_hi, a) else {
                        return COPY_NONE;
                    };
                    let Some(mb_raw) = exact_mask61(p.nodes, p.uses_hi, b) else {
                        return COPY_NONE;
                    };
                    let (ra, rb0) = rel_masks_u64(ma, mb_raw >> 1);
                    (ra, rb0 | (((mb_raw & 1) as u32) << 30))
                };
                self.intern_key(e, fa, fb, ra | kind_bits, rb)
            }
            TAG_PROJ => {
                let b = node.b();
                let (sname, fidx) = p.projs[node.a() as usize];
                if b >= e || fidx > MAX_PROJ_FIDX {
                    return COPY_NONE;
                }
                let nb = p.node(b);
                let fb = self.resolve_child_loaded(p, b, nb, rem);
                if fb == COPY_NONE {
                    return COPY_NONE;
                }
                self.intern_key(e, fb, sname, fidx | KIND_PROJ, 0)
            }
            _ => {
                // `TAG_LET` stays self-canonical so outer binders referencing the same `Let` node
                // can still canonicalize when its `exact_mask61` is valid.
                self.memo_put(e, e);
                return e;
            }
        };
        self.memo_put(e, fc);
        fc
    }
}

/// Compact, bounded, program-scoped alpha-isomorphism cache for open binders.
/// Survives `Heap::clear_tables()` across declarations; cleared only on program
/// invalidation (`clear_for_new_program`/`clear_for_reuse`) or `V2Transaction` rollback.
pub(crate) struct CopyCache {
    tables: Option<CopyTables>,
    memo_bits: u32,
    dedup_bits: u32,
}

impl Default for CopyCache {
    fn default() -> Self {
        Self::with_bits(Self::DEFAULT_MEMO_BITS, Self::DEFAULT_DEDUP_BITS)
    }
}

impl CopyCache {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const DEFAULT_MEMO_BITS: u32 = 16;
    #[cfg(target_arch = "wasm32")]
    pub(crate) const DEFAULT_MEMO_BITS: u32 = 14;

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const DEFAULT_DEDUP_BITS: u32 = 16;
    #[cfg(target_arch = "wasm32")]
    pub(crate) const DEFAULT_DEDUP_BITS: u32 = 14;

    pub(crate) fn with_bits(memo_bits: u32, dedup_bits: u32) -> Self {
        Self {
            tables: None,
            memo_bits,
            dedup_bits,
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_tables(&mut self, exprs_len: usize) -> &mut CopyTables {
        let cap_bits = (exprs_len / 8)
            .max(1)
            .next_power_of_two()
            .trailing_zeros()
            .max(13);
        let mbits = self.memo_bits.min(cap_bits);
        let dbits = self.dedup_bits.min(cap_bits);
        self.tables.insert(CopyTables {
            memo: CopyMemoStorage::new_bits(mbits),
            dedup: CopyDedupStorage::new_bits(dbits),
            first_bvar: COPY_NONE,
        })
    }

    /// Clear all cached mappings while keeping allocated backing storage for reuse.
    pub(crate) fn clear(&mut self) {
        if let Some(t) = &mut self.tables {
            t.memo.clear();
            t.dedup.clear();
            t.first_bvar = COPY_NONE;
        }
    }

    /// Release all backing storage on program invalidation or session drop.
    pub(crate) fn drop_storage(&mut self) {
        self.tables = None;
    }

    /// Resolve a canonical order-preserving alpha-isomorphic representative for an open
    /// binder `e` within `budget` newly walked AST nodes. Returns `None` when `e` exceeds
    /// `budget` or is ineligible (`> 30` free vars or `BVar >= 61`).
    #[inline(always)]
    pub(crate) fn resolve(&mut self, p: &ProgramView<'_>, e: E, budget: u32) -> Option<E> {
        if let Some(t) = &self.tables {
            let raw = t.memo_get_raw(e);
            if raw != COPY_MISS {
                return (raw != COPY_NONE).then_some(raw);
            }
        }
        self.resolve_miss(p, e, budget)
    }

    #[inline(never)]
    fn resolve_miss(&mut self, p: &ProgramView<'_>, root_e: E, budget: u32) -> Option<E> {
        if budget == 0 {
            return None;
        }
        let t = match &mut self.tables {
            Some(t) => t,
            None => self.alloc_tables(p.nodes.len()),
        };
        let node = p.node(root_e);
        if (node.uses & BVAR_MASK) == 0 {
            return Some(root_e);
        }
        if node.tag() == TAG_BVAR {
            return if node.b() < 61 {
                if t.first_bvar == COPY_NONE {
                    t.first_bvar = root_e;
                }
                Some(t.first_bvar)
            } else {
                t.memo_put(root_e, COPY_NONE);
                None
            };
        }
        let mut rem = budget.min(64);
        let fc = t.resolve_rec_inner(p, root_e, node, &mut rem);
        if fc == COPY_NONE {
            t.memo_put(root_e, COPY_NONE);
            None
        } else {
            Some(fc)
        }
    }
}

/// Direct-mapped 32-byte `EvpCache` slot (2 slots per 64B cache line) storing
/// `(fc, sub, vals[0..4]) -> V` for compact `<= 4`-var open binders canonicalized
/// by `CopyCache`. Uses a 32-bit generation counter for O(1) instant `clear()`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EvpSlot {
    pub(crate) vals: [V; 4],
    pub(crate) fc: E,
    pub(crate) sub: u32,
    pub(crate) val: V,
    pub(crate) gen: u32,
}

const _: () = assert!(std::mem::size_of::<EvpSlot>() == 32);

/// Lazily allocated, direct-mapped value-keyed cross-copy binder evaluation cache (`evp`).
pub(crate) struct EvpCache {
    slots: Vec<EvpSlot>,
    mask: usize,
    gen: u32,
    target_bits: u32,
}

impl Default for EvpCache {
    fn default() -> Self {
        Self::with_bits(Self::DEFAULT_BITS)
    }
}

impl EvpCache {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const DEFAULT_BITS: u32 = 16;
    #[cfg(target_arch = "wasm32")]
    pub(crate) const DEFAULT_BITS: u32 = 14;

    pub(crate) fn with_bits(target_bits: u32) -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            gen: 1,
            target_bits,
        }
    }

    #[cold]
    #[inline(never)]
    fn ensure_alloc(&mut self, exprs_len: usize) {
        let cap_bits = (exprs_len / 8)
            .max(1)
            .next_power_of_two()
            .trailing_zeros()
            .max(13);
        let len = 1usize << self.target_bits.min(cap_bits);
        self.slots = vec![EvpSlot::default(); len];
        self.mask = len - 1;
        self.gen = 1;
    }

    #[inline(always)]
    fn hash_small(fc: E, sub: u32, vals: [V; 4]) -> usize {
        let k0 = u64::from(fc) | (u64::from(sub) << 32);
        let k1 = u64::from(vals[0]) | (u64::from(vals[1]) << 32);
        let k2 = u64::from(vals[2]) | (u64::from(vals[3]) << 32);
        let mut h = k0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= k1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= k2.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (h >> 32) as usize
    }

    /// Probe the `<= 4`-variable value-keyed slot. Returns `(slot_idx, cached_val_or_0)`.
    #[inline(always)]
    pub(crate) fn probe_small(
        &mut self,
        fc: E,
        sub: u32,
        vals: [V; 4],
        exprs_len: usize,
    ) -> (usize, V) {
        if self.slots.is_empty() {
            self.ensure_alloc(exprs_len);
        }
        let idx = Self::hash_small(fc, sub, vals) & self.mask;
        let s = &self.slots[idx];
        if s.gen == self.gen && s.fc == fc && s.sub == sub && s.vals == vals {
            (idx, s.val)
        } else {
            (idx, 0)
        }
    }

    #[inline(always)]
    pub(crate) fn put_at(&mut self, idx: usize, fc: E, sub: u32, vals: [V; 4], val: V) {
        debug_assert!(idx < self.slots.len());
        self.slots[idx] = EvpSlot {
            vals,
            fc,
            sub,
            val,
            gen: self.gen,
        };
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        if self.gen == u32::MAX {
            self.slots.fill(EvpSlot::default());
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    pub(crate) fn drop_storage(&mut self) {
        self.slots = Vec::new();
        self.mask = 0;
        self.gen = 1;
    }
}

impl Check<'_> {
    /// Extract up to 4 free-variable values from `env` according to `m` (where
    /// `0 < m.count_ones() <= 4` and `m < (1 << 61)`), in ascending de Bruijn order.
    /// Returns `None` if any referenced slot is unbound (`0`, i.e., loose BVar).
    #[inline(always)]
    fn extract_reads_4(&self, env: Env, m: u64) -> Option<[V; 4]> {
        let mut out = [0u32; 4];
        let mut k = 0usize;
        if m < 256 {
            let slots = &self.h.env[env as usize].slots;
            let mut rem = m as u32;
            while rem != 0 {
                let v = slots[rem.trailing_zeros() as usize];
                if v == 0 {
                    return None;
                }
                out[k] = v;
                k += 1;
                rem &= rem - 1;
            }
            return Some(out);
        }
        let mut cur = env;
        let mut rem = m;
        loop {
            let low = (rem as u32) & 0xFF;
            if low != 0 {
                let slots = &self.h.env[cur as usize].slots;
                let mut b = low;
                while b != 0 {
                    let v = slots[b.trailing_zeros() as usize];
                    if v == 0 {
                        return None;
                    }
                    out[k] = v;
                    k += 1;
                    b &= b - 1;
                }
            }
            rem >>= 8;
            if rem == 0 {
                break;
            }
            cur = self.h.env[cur as usize].out8;
        }
        Some(out)
    }

    /// Fast 1..=4-variable environment builder from already-extracted values `vals[..n_vars]`
    /// using `Binding::pad` for zero-hash placeholder slots.
    #[inline]
    fn env_of_small(&mut self, m: u64, vals: &[V; 4], n_vars: usize, sub: u32) -> Env {
        debug_assert!((1..=4).contains(&n_vars) && m.count_ones() as usize == n_vars);
        let hi_bit = 63 - m.leading_zeros();
        let mut out = self.h.roots[sub as usize];
        let mut idx = n_vars;
        for pos in (0..=hi_bit).rev() {
            if (m & (1u64 << pos)) != 0 {
                idx -= 1;
                out = self.push(out, vals[idx]);
            } else {
                let p = self.h.env[out as usize].pad;
                out = if p != 0 { p } else { self.push_pad_miss(out) };
            }
        }
        debug_assert_eq!(idx, 0);
        out
    }

    /// For a closed binder (whose body depends ONLY on `BVar(0)`), canonicalize nested
    /// binder bodies differing only in inner binder names/`BinderInfo` so `Scope(fc_b, root)`
    /// hash-conses to the exact same `Val::Lam`/`Val::Pi` with zero environment remapping.
    #[inline]
    pub(crate) fn canonical_closed_binder_body(&mut self, b: E) -> E {
        if self.verify_bypass_evp() {
            return b;
        }
        let bnode = self.p.node(b);
        if (bnode.uses & BVAR_MASK) != 1 {
            return b;
        }
        if !matches!(bnode.tag(), TAG_LAM | TAG_PI) {
            return b;
        }
        if let Some(fc_b) = self.h.copies.resolve(self.p, b, DEFAULT_COPY_BUDGET) {
            if fc_b != b && (self.p.uses(fc_b) & BVAR_MASK) == 1 {
                return fc_b;
            }
        }
        b
    }

    /// Canonicalize a compact open `TAG_LAM` or `TAG_PI` expression via bounded `CopyCache`
    /// paired with value-keyed `EvpCache` (`<= 4` free vars). Returns `u32::MAX` when bypassed
    /// (giant one-off proof lambdas), `0` on error (stored in `self.last_err`), or valid `V >= 1`.
    #[inline(never)]
    pub(crate) fn eval_open_binder_v(
        &mut self,
        e: E,
        env: Env,
        cache_key: u64,
        eval_slot_idx: u32,
        node: SrcExpr,
        u: u32,
    ) -> V {
        let m_e = if (u & HIGH_USE) == 0 {
            u64::from(u & LOW_USE_MASK)
        } else {
            match self.p.exact_mask61(e) {
                Some(m) => m,
                None => return u32::MAX,
            }
        };
        if m_e == 0 {
            return u32::MAX;
        }
        let n_vars = m_e.count_ones();
        if n_vars > 4 {
            return u32::MAX;
        }
        let Some(fc) = self.h.copies.resolve(self.p, e, DEFAULT_COPY_BUDGET) else {
            return u32::MAX;
        };
        let sub = if (u & OPEN_LEVELS) != 0 {
            self.h.env[env as usize].sub
        } else {
            0
        };
        let Some(vals) = self.extract_reads_4(env, m_e) else {
            return u32::MAX;
        };
        let (evp_slot_idx, cached) =
            self.h
                .accel_l1
                .evp
                .probe_small(fc, sub, vals, self.p.nodes.len());
        if cached != 0 {
            if self.verify_active() {
                if let Err(err) = self.verify_eval_hit(e, env, cached) {
                    return self.fail_v(err);
                }
            }
            self.h.eval.put_slot(eval_slot_idx, cache_key, cached);
            return cached;
        }

        let (target_e, target_node, target_env) = if fc == e {
            (e, node, env)
        } else if let Some(m_fc) = self.p.exact_mask61(fc) {
            if m_fc.count_ones() != n_vars {
                return u32::MAX;
            }
            let env_fc = if m_e == m_fc {
                env
            } else if m_e > m_fc && {
                let by = m_e.trailing_zeros().wrapping_sub(m_fc.trailing_zeros());
                by < 64 && (m_e >> by) == m_fc
            } {
                let by = m_e.trailing_zeros() - m_fc.trailing_zeros();
                self.outer(env, by)
            } else {
                self.env_of_small(m_fc, &vals, n_vars as usize, sub)
            };
            (fc, self.p.expr(fc), env_fc)
        } else {
            (e, node, env)
        };

        if !self.tick_step_ok() {
            return 0;
        }
        self.depth += 1;
        let dom = self.eval_v(target_node.a(), target_env);
        let v = if dom == 0 {
            0
        } else {
            match self.capture(target_node.b(), target_env) {
                Ok(scope) => {
                    if node.tag() == TAG_LAM {
                        self.v_lam(dom, scope)
                    } else {
                        self.v_pi(dom, scope)
                    }
                }
                Err(err) => self.fail_v(err),
            }
        };
        self.depth -= 1;
        if v == 0 {
            return 0;
        }
        self.record_memo_src(v, target_e);
        self.h.accel_l1.evp.put_at(evp_slot_idx, fc, sub, vals, v);
        self.h.eval.put_slot(eval_slot_idx, cache_key, v);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::CopyCache;
    use crate::arena::intern::{ExprInput, GlobalArena};
    use crate::types::{BinderInfo, LevelId, LevelNode, NameId};
    use crate::{CheckPolicy, OwnedProgram};

    #[test]
    fn v5_first_copy_exact_alpha_isomorphism_and_negative_distinctions() {
        let mut a = GlobalArena::new();
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
        let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
        let ns = a.intern_name_str(NameId::ANONYMOUS, "S");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lv = a.intern_level(LevelNode::Param(nv));

        let prop = a.intern_sort(LevelId::ZERO);
        let f_u = a.intern_const(nf, &[lu]);
        let f_v = a.intern_const(nf, &[lv]);
        let f0 = a.intern_const(nf, &[]);

        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b5 = a.intern_bvar(5);
        let b35 = a.intern_bvar(35);
        let b62 = a.intern_bvar(62);
        let b63 = a.intern_expr(ExprInput::BVar(63));

        let f0_b0 = a.intern_app(f0, b0);
        let app1 = a.intern_app(f0_b0, b2);
        let f0_b1 = a.intern_app(f0, b1);
        let app2 = a.intern_app(f0_b1, b35);
        let f0_b2 = a.intern_app(f0, b2);
        let app_rev = a.intern_app(f0_b2, b0);
        let app_dup = a.intern_app(f0_b1, b1);
        let app_u = a.intern_app(f_u, b0);
        let app_v = a.intern_app(f_v, b1);
        let app_u2 = a.intern_app(f_u, b5);

        let b0_b2 = a.intern_app(b0, b2);
        let b0_b35 = a.intern_app(b0, b35);
        let b1_b2 = a.intern_app(b1, b2);
        let lam_bound1 = a.intern_lam(nu, prop, b0_b2, BinderInfo::Default);
        let lam_bound2 = a.intern_lam(nv, prop, b0_b35, BinderInfo::Implicit);
        let lam_free = a.intern_lam(nu, prop, b1_b2, BinderInfo::Default);
        let pi_bound1 = a.intern_forall(nu, prop, b0_b2, BinderInfo::Default);

        let proj1 = a.intern_proj(ns, 0, b0);
        let proj2 = a.intern_proj(ns, 0, b35);
        let proj_f1 = a.intern_proj(ns, 1, b35);

        let app_wide1 = a.intern_app(f0, b62);
        let app_wide2 = a.intern_app(f0, b63);

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let mut cache = CopyCache::default();

        assert_eq!(cache.resolve(&p, app2.0, 32), cache.resolve(&p, app1.0, 32));
        assert!(cache.resolve(&p, app1.0, 32).is_some());
        assert_ne!(
            cache.resolve(&p, app_rev.0, 32),
            cache.resolve(&p, app1.0, 32)
        );
        assert_ne!(
            cache.resolve(&p, app_dup.0, 32),
            cache.resolve(&p, app1.0, 32)
        );
        assert_ne!(
            cache.resolve(&p, app_v.0, 32),
            cache.resolve(&p, app_u.0, 32)
        );
        assert_eq!(
            cache.resolve(&p, app_u2.0, 32),
            cache.resolve(&p, app_u.0, 32)
        );

        assert_eq!(
            cache.resolve(&p, lam_bound2.0, 32),
            cache.resolve(&p, lam_bound1.0, 32)
        );
        assert_ne!(
            cache.resolve(&p, lam_free.0, 32),
            cache.resolve(&p, lam_bound1.0, 32)
        );
        assert_ne!(
            cache.resolve(&p, pi_bound1.0, 32),
            cache.resolve(&p, lam_bound1.0, 32)
        );

        assert_eq!(
            cache.resolve(&p, proj2.0, 32),
            cache.resolve(&p, proj1.0, 32)
        );
        assert_ne!(
            cache.resolve(&p, proj_f1.0, 32),
            cache.resolve(&p, proj1.0, 32)
        );

        assert_eq!(cache.resolve(&p, app_wide1.0, 32), None);
        assert_eq!(cache.resolve(&p, app_wide2.0, 32), None);

        // 5. Budget abort caches `None` without corrupting subsequent calls; `clear` resets cleanly.
        cache.clear();
        assert_eq!(cache.resolve(&p, app1.0, 0), None);
        cache.clear();
        assert_eq!(cache.resolve(&p, app1.0, 1), None);
        cache.clear();
        assert_eq!(cache.resolve(&p, app1.0, 32), Some(app1.0));
        cache.drop_storage();
        assert_eq!(cache.resolve(&p, app2.0, 32), Some(app2.0));
    }

    #[test]
    fn v12_copy_bucket3_three_way_retention_and_budget_bail() {
        use super::{CopyBucket3, CopySlot, CopyTables, DEFAULT_COPY_BUDGET};
        use crate::arena::intern::GlobalArena;
        use crate::types::NameId;
        use crate::{CheckPolicy, OwnedProgram};

        assert_eq!(DEFAULT_COPY_BUDGET, 24);
        assert_eq!(std::mem::size_of::<CopySlot>(), 20);
        assert_eq!(std::mem::size_of::<CopyBucket3>(), 64);
        assert_eq!(std::mem::align_of::<CopyBucket3>(), 64);

        // Verify 3-way retention inside a single bucket (way 0 keep-first, way 1 keep-first,
        // way 2 MRU overwrite) across 4 colliding keys targeting the same bucket.
        let mut t = CopyTables {
            memo: super::CopyMemoStorage::new_bits(13),
            dedup: super::CopyDedupStorage::new_bits(13),
            first_bvar: super::COPY_NONE,
        };
        let target_b = super::hash_copy_slot(1, 2, 0, 0) >> (32 - 13);
        let mut keys = vec![(1u32, 2u32, 0u32, 0u32)];
        let mut cand = 3u32;
        while keys.len() < 4 {
            if (super::hash_copy_slot(cand, 2, 0, 0) >> (32 - 13)) == target_b {
                keys.push((cand, 2, 0, 0));
            }
            cand += 1;
        }
        assert_eq!(
            t.intern_key(10, keys[0].0, keys[0].1, keys[0].2, keys[0].3),
            10
        );
        assert_eq!(
            t.intern_key(20, keys[1].0, keys[1].1, keys[1].2, keys[1].3),
            20
        );
        assert_eq!(
            t.intern_key(30, keys[2].0, keys[2].1, keys[2].2, keys[2].3),
            30
        );
        // All 3 ways hit cleanly.
        assert_eq!(
            t.intern_key(99, keys[0].0, keys[0].1, keys[0].2, keys[0].3),
            10
        );
        assert_eq!(
            t.intern_key(99, keys[1].0, keys[1].1, keys[1].2, keys[1].3),
            20
        );
        assert_eq!(
            t.intern_key(99, keys[2].0, keys[2].1, keys[2].2, keys[2].3),
            30
        );
        // 4th colliding key overwrites way 2 while keeping ways 0 & 1 intact.
        assert_eq!(
            t.intern_key(40, keys[3].0, keys[3].1, keys[3].2, keys[3].3),
            40
        );
        assert_eq!(
            t.intern_key(99, keys[0].0, keys[0].1, keys[0].2, keys[0].3),
            10
        );
        assert_eq!(
            t.intern_key(99, keys[1].0, keys[1].1, keys[1].2, keys[1].3),
            20
        );
        assert_eq!(
            t.intern_key(99, keys[3].0, keys[3].1, keys[3].2, keys[3].3),
            40
        );

        // Verify a chain exceeding DEFAULT_COPY_BUDGET bails cleanly with None.
        let mut a = GlobalArena::new();
        let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
        let f0 = a.intern_const(nf, &[]);
        let mut e = a.intern_bvar(0);
        for _ in 0..30 {
            e = a.intern_app(f0, e);
        }
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let mut cache = CopyCache::default();
        assert_eq!(cache.resolve(&p, e.0, DEFAULT_COPY_BUDGET), None);
    }

    #[test]
    fn evp_cache_o1_clear_generation_wraparound_and_exact_key_match() {
        use super::EvpCache;

        let mut evp = EvpCache::with_bits(8);
        // Empty clear is a no-op and stays lazily unallocated.
        evp.clear();
        assert!(evp.slots.is_empty());

        let vals = [11, 22, 0, 0];
        let (idx, hit) = evp.probe_small(7, 3, vals, 1024);
        assert_eq!(hit, 0);
        evp.put_at(idx, 7, 3, vals, 99);
        assert_eq!(evp.probe_small(7, 3, vals, 1024).1, 99);
        // Distinct sub, fc, or vals must miss.
        assert_eq!(evp.probe_small(7, 4, vals, 1024).1, 0);
        assert_eq!(evp.probe_small(8, 3, vals, 1024).1, 0);
        assert_eq!(evp.probe_small(7, 3, [11, 23, 0, 0], 1024).1, 0);

        // O(1) clear invalidates prior generation without zeroing slots.
        evp.clear();
        assert_eq!(evp.probe_small(7, 3, vals, 1024).1, 0);

        // Generation wraparound at `u32::MAX` zeroes storage and resets generation to 1.
        let (idx2, _) = evp.probe_small(7, 3, vals, 1024);
        evp.put_at(idx2, 7, 3, vals, 123);
        evp.gen = u32::MAX;
        evp.clear();
        assert_eq!(evp.gen, 1);
        assert_eq!(evp.probe_small(7, 3, vals, 1024).1, 0);

        evp.drop_storage();
        assert!(evp.slots.is_empty());
    }
}
