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
//!   16 bytes per bucket) + 2-way inline-key `dedup` (`keep-first` way 0 + `keep-recent`
//!   way 1, 40 bytes per bucket). Total footprint `<= 28 MiB` on `-j 1`, `<= 7 MiB/worker`
//!   on `-j 4`, and lazily allocated only when open binders are evaluated.
//! - **100% exact structural matching**: every dedup hit checks the full inline key
//!   `(kind, fa, fb, ra, rb)` verbatim — never hash-only.
//! - **O(1) OS stack**: recursion depth is strictly bounded by the small node budget (`<= 64`).

use crate::source::{
    PagedHighUses, ProgramView, SrcExpr, BVAR_MASK, E, HIGH_USE, HIGH_USE_HI_OVERFLOW,
    LOW_USE_MASK, TAG_APP, TAG_BVAR, TAG_LAM, TAG_PI, TAG_PROJ,
};

/// Maximum distinct free variables tracked by `CopyCache` (`rel_a` and `rel_b` each
/// fit in 30 bits, leaving bits 30..32 of `ra_kind` for the 2-bit node kind and bit 30
/// of `rb` for `Lam`/`Pi`'s `uses_bvar0` flag).
pub(crate) const MAX_COPY_VARS: u32 = 30;

/// Default maximum new AST nodes walked per open binder resolution.
pub(crate) const DEFAULT_COPY_BUDGET: u32 = 12;

const KIND_APP: u32 = 0 << 30;
const KIND_LAM: u32 = 1 << 30;
const KIND_PI: u32 = 2 << 30;
const KIND_PROJ: u32 = 3 << 30;
const MAX_PROJ_FIDX: u32 = (1u32 << 30) - 1;

/// Extract the exact 61-bit loose-BVar bitmask of `e` if it has no `BVar >= 61`, else `None`.
#[inline(always)]
pub(crate) fn exact_mask61(uses: &[u32], uses_hi: &PagedHighUses, e: E) -> Option<u64> {
    let u = uses[e as usize];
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

/// 20-byte exact-key dedup slot (2 ways = 40 bytes, fits inside a single 64B cache line).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CopySlot {
    fa: E,
    fb: E,
    ra_kind: u32,
    rb: u32,
    rep_plus1: E,
}

const _: () = assert!(std::mem::size_of::<CopySlot>() == 20);

/// 8-byte 2-way MRU memo slot:
/// - `e == u32::MAX`: empty slot
/// - `fc_raw == u32::MAX`: cached `None` (exceeded budget or ineligible; skip `EvpCache`)
/// - `fc_raw != u32::MAX`: cached `Some(fc_raw)`
#[repr(C)]
#[derive(Clone, Copy)]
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

#[inline(always)]
fn hash_copy_slot(fa: E, fb: E, ra_kind: u32, rb: u32) -> usize {
    let k0 = u64::from(fa) | (u64::from(fb) << 32);
    let k1 = u64::from(ra_kind) | (u64::from(rb) << 32);
    let mut h = k0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= k1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 31;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    (h >> 32) as usize
}

#[inline(always)]
fn hash_expr_id(e: E) -> usize {
    (u64::from(e).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize
}

/// Compact, bounded, program-scoped alpha-isomorphism cache for open binders.
/// Survives `Heap::clear_tables()` across declarations; cleared only on program
/// invalidation (`clear_for_new_program`/`clear_for_reuse`) or `V2Transaction` rollback.
pub(crate) struct CopyCache {
    memo: Vec<[CopyMemo; 2]>,
    memo_mask: usize,
    dedup: Vec<[CopySlot; 2]>,
    dedup_mask: usize,
    first_bvar: E,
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
            memo: Vec::new(),
            memo_mask: 0,
            dedup: Vec::new(),
            dedup_mask: 0,
            first_bvar: u32::MAX,
            memo_bits,
            dedup_bits,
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
        let mbits = self.memo_bits.min(cap_bits);
        let dbits = self.dedup_bits.min(cap_bits);
        let mlen = 1usize << mbits;
        self.memo = vec![[CopyMemo::default(); 2]; mlen];
        self.memo_mask = mlen - 1;
        let dlen = 1usize << dbits;
        self.dedup = vec![[CopySlot::default(); 2]; dlen];
        self.dedup_mask = dlen - 1;
        self.first_bvar = u32::MAX;
    }

    #[inline(always)]
    fn memo_get(&self, e: E) -> Option<Option<E>> {
        let b = self.memo[hash_expr_id(e) & self.memo_mask];
        if b[0].e == e {
            return Some(if b[0].fc_raw == u32::MAX {
                None
            } else {
                Some(b[0].fc_raw)
            });
        }
        if b[1].e == e {
            return Some(if b[1].fc_raw == u32::MAX {
                None
            } else {
                Some(b[1].fc_raw)
            });
        }
        None
    }

    #[inline(always)]
    fn memo_put(&mut self, e: E, fc_raw: E) {
        let b = &mut self.memo[hash_expr_id(e) & self.memo_mask];
        if b[0].e != e {
            b[1] = b[0];
        }
        b[0] = CopyMemo { e, fc_raw };
    }

    /// Clear all cached mappings while keeping allocated backing storage for reuse.
    pub(crate) fn clear(&mut self) {
        if !self.memo.is_empty() {
            self.memo.fill([CopyMemo::default(); 2]);
        }
        if !self.dedup.is_empty() {
            self.dedup.fill([CopySlot::default(); 2]);
        }
        self.first_bvar = u32::MAX;
    }

    /// Release all backing storage on program invalidation or session drop.
    pub(crate) fn drop_storage(&mut self) {
        self.memo = Vec::new();
        self.memo_mask = 0;
        self.dedup = Vec::new();
        self.dedup_mask = 0;
        self.first_bvar = u32::MAX;
    }

    /// Resolve a canonical order-preserving alpha-isomorphic representative for an open
    /// binder `e` within `budget` newly walked AST nodes. Returns `None` when `e` exceeds
    /// `budget` or is ineligible (`> 30` free vars or `BVar >= 61`).
    #[inline(always)]
    pub(crate) fn resolve(&mut self, p: &ProgramView<'_>, e: E, budget: u32) -> Option<E> {
        if !self.memo.is_empty() {
            if let Some(hit) = self.memo_get(e) {
                return hit;
            }
        }
        self.resolve_miss(p, e, budget)
    }

    #[inline(always)]
    fn intern_key(&mut self, e: E, fa: E, fb: E, ra_kind: u32, rb: u32) -> E {
        let bidx = hash_copy_slot(fa, fb, ra_kind, rb) & self.dedup_mask;
        let bucket = &mut self.dedup[bidx];
        let s0 = bucket[0];
        if s0.rep_plus1 != 0 && s0.fa == fa && s0.fb == fb && s0.ra_kind == ra_kind && s0.rb == rb {
            return s0.rep_plus1 - 1;
        }
        let s1 = bucket[1];
        if s1.rep_plus1 != 0 && s1.fa == fa && s1.fb == fb && s1.ra_kind == ra_kind && s1.rb == rb {
            return s1.rep_plus1 - 1;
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
        } else {
            bucket[1] = new_slot;
        }
        e
    }

    #[inline(never)]
    fn resolve_miss(&mut self, p: &ProgramView<'_>, root_e: E, budget: u32) -> Option<E> {
        if budget == 0 {
            return None;
        }
        if self.memo.is_empty() {
            self.ensure_alloc(p.exprs.len());
        }
        let mut rem = budget.min(64);
        match self.resolve_rec_inner(p, root_e, &mut rem, false) {
            Some(fc) => Some(fc),
            None => {
                self.memo_put(root_e, u32::MAX);
                None
            }
        }
    }

    #[inline(always)]
    fn resolve_rec(&mut self, p: &ProgramView<'_>, e: E, rem: &mut u32) -> Option<E> {
        self.resolve_rec_inner(p, e, rem, true)
    }

    fn resolve_rec_inner(
        &mut self,
        p: &ProgramView<'_>,
        e: E,
        rem: &mut u32,
        check_memo: bool,
    ) -> Option<E> {
        let u = p.uses[e as usize];
        if (u & BVAR_MASK) == 0 {
            return Some(e);
        }
        let node = SrcExpr::from_raw(p.exprs[e as usize]);
        let tag = node.tag();
        if tag == TAG_BVAR {
            return if node.b() < 61 {
                if self.first_bvar == u32::MAX {
                    self.first_bvar = e;
                }
                Some(self.first_bvar)
            } else {
                None
            };
        }
        if check_memo {
            if let Some(hit) = self.memo_get(e) {
                return hit;
            }
        }
        if *rem == 0 {
            return None;
        }
        *rem -= 1;

        if (u & HIGH_USE) != 0 {
            let hi = p.uses_hi.get(e);
            if (hi & HIGH_USE_HI_OVERFLOW) != 0 {
                self.memo_put(e, u32::MAX);
                return None;
            }
            let m_e = u64::from(u & LOW_USE_MASK) | (u64::from(hi) << 30);
            if m_e == 0 || m_e.count_ones() > MAX_COPY_VARS {
                self.memo_put(e, u32::MAX);
                return None;
            }
        }
        let fc = match tag {
            TAG_APP => {
                let a = node.a();
                let b = node.b();
                if a >= e || b >= e {
                    return None;
                }
                let fa = self.resolve_rec(p, a, rem)?;
                let fb = self.resolve_rec(p, b, rem)?;
                let (ra, rb) = if (u & HIGH_USE) == 0 {
                    rel_masks_low30(
                        p.uses[a as usize] & LOW_USE_MASK,
                        p.uses[b as usize] & LOW_USE_MASK,
                    )
                } else {
                    let ma = exact_mask61(p.uses, p.uses_hi, a)?;
                    let mb = exact_mask61(p.uses, p.uses_hi, b)?;
                    rel_masks_u64(ma, mb)
                };
                self.intern_key(e, fa, fb, ra | KIND_APP, rb)
            }
            TAG_LAM | TAG_PI => {
                let a = node.a();
                let b = node.b();
                if a >= e || b >= e {
                    return None;
                }
                let fa = self.resolve_rec(p, a, rem)?;
                let fb = self.resolve_rec(p, b, rem)?;
                let kind_bits = if tag == TAG_LAM { KIND_LAM } else { KIND_PI };
                let ub = p.uses[b as usize];
                let (ra, rb) = if (u & HIGH_USE) == 0 && (ub & HIGH_USE) == 0 {
                    let ma = p.uses[a as usize] & LOW_USE_MASK;
                    let mb_raw = ub & LOW_USE_MASK;
                    let (ra, rb0) = rel_masks_low30(ma, mb_raw >> 1);
                    (ra, rb0 | ((mb_raw & 1) << 30))
                } else {
                    let ma = exact_mask61(p.uses, p.uses_hi, a)?;
                    let mb_raw = exact_mask61(p.uses, p.uses_hi, b)?;
                    let (ra, rb0) = rel_masks_u64(ma, mb_raw >> 1);
                    (ra, rb0 | (((mb_raw & 1) as u32) << 30))
                };
                self.intern_key(e, fa, fb, ra | kind_bits, rb)
            }
            TAG_PROJ => {
                let b = node.b();
                let (sname, fidx) = p.projs[node.a() as usize];
                if b >= e || fidx > MAX_PROJ_FIDX {
                    return None;
                }
                let fb = self.resolve_rec(p, b, rem)?;
                self.intern_key(e, fb, sname, fidx | KIND_PROJ, 0)
            }
            _ => {
                // `TAG_LET` stays self-canonical so outer binders referencing the same `Let` node
                // can still canonicalize when its `exact_mask61` is valid.
                self.memo_put(e, e);
                return Some(e);
            }
        };
        self.memo_put(e, fc);
        Some(fc)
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
}
