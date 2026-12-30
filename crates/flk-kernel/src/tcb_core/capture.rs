//! Exact `uses`-guided closure environment trimming for `kernel_v2`.
//!
//! Keeps only the free de Bruijn slots actually referenced by a binder body,
//! replacing unused intermediate slots with canonical placeholder `V = 1` and
//! preserving the exact universe substitution root. For bodies referencing
//! `BVar(k)` with `k >= 30` (`HIGH_USE`), resolves bits `30..=60` in O(1) from
//! `PagedHighUses` and falls back to the exact sparse-word bitset on the source
//! DAG only when `k >= 61` (`HIGH_USE_HI_OVERFLOW`).

use rustc_hash::FxHashMap as Map;

use crate::source::{
    ProgramView, BVAR_MASK, E, HIGH_USE, HIGH_USE_HI_OVERFLOW, LOW_USE_MASK, OPEN_LEVELS, TAG_APP,
    TAG_BVAR, TAG_LAM, TAG_LET, TAG_PI, TAG_PROJ,
};
use crate::{Check, Env, Scope, V2Error, R, V};

#[derive(Clone, Copy)]
struct Word {
    base: u32,
    bits: u32,
}

impl Word {
    #[inline]
    fn singleton(slot: u32) -> Self {
        let bit = slot % u32::BITS;
        Self {
            base: slot - bit,
            bits: 1u32 << bit,
        }
    }

    fn slots(mut self) -> impl Iterator<Item = usize> {
        std::iter::from_fn(move || {
            if self.bits == 0 {
                return None;
            }
            let i = self.base + self.bits.trailing_zeros();
            self.bits &= self.bits - 1;
            Some(i as usize)
        })
    }
}

#[derive(Clone)]
enum WordMask {
    Inline { words: [Word; 2], len: u8 },
    Heap(Vec<Word>),
}

impl WordMask {
    #[inline]
    fn new() -> Self {
        Self::Inline {
            words: [Word { base: 0, bits: 0 }; 2],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Word] {
        match self {
            Self::Inline { words, len } => &words[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, w: Word) {
        match self {
            Self::Inline { words, len } => {
                let l = *len as usize;
                for existing in &mut words[..l] {
                    if existing.base == w.base {
                        existing.bits |= w.bits;
                        return;
                    }
                }
                if l < 2 {
                    words[l] = w;
                    *len = (l + 1) as u8;
                    if *len == 2 && words[0].base > words[1].base {
                        words.swap(0, 1);
                    }
                } else {
                    let mut v = Vec::with_capacity(4);
                    v.extend_from_slice(words);
                    v.push(w);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(w),
        }
    }

    fn normalize(&mut self) {
        if let Self::Heap(v) = self {
            v.sort_unstable_by_key(|w| w.base);
            v.dedup_by(|later, earlier| {
                if earlier.base != later.base {
                    return false;
                }
                earlier.bits |= later.bits;
                true
            });
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const FREE_TABLE_BITS: u32 = 16;
#[cfg(target_arch = "wasm32")]
const FREE_TABLE_BITS: u32 = 15;
const FREE_TABLE_LEN: usize = 1 << FREE_TABLE_BITS;
const FREE_DEPTH_LIMIT: u16 = 192;
pub(crate) const FREE_NATIVE_DEPTH: u16 = if cfg!(debug_assertions) {
    24
} else if cfg!(target_arch = "wasm32") {
    48
} else {
    64
};
const FREE_BUDGET_LIMIT: u32 = 1024;

#[inline(always)]
fn free_bucket(e: E) -> usize {
    (e.wrapping_mul(0x9e37_79b1) >> (32 - FREE_TABLE_BITS)) as usize
}

/// Packed 40-byte 2-way set-associative free-bvar bucket (zero padding; `32,768` buckets =
/// `65,536` entries in `1.25 MiB`), cutting direct-mapped conflict re-walks in `free_mask_rec`
/// while shrinking the table below the previous `1.5 MiB` direct-mapped footprint.
#[derive(Clone, Copy, Default)]
pub(crate) struct FreeSlot {
    lo0: u64,
    hi0: u64,
    lo1: u64,
    hi1: u64,
    /// `0` means empty; occupied ways store `e + 1`.
    k0: E,
    k1: E,
}

const _: () = assert!(std::mem::size_of::<FreeSlot>() == 40);

impl FreeSlot {
    #[inline(always)]
    fn get(&self, e: E) -> Option<u128> {
        let want = e + 1;
        if self.k0 == want {
            Some(u128::from(self.lo0) | (u128::from(self.hi0) << 64))
        } else if self.k1 == want {
            Some(u128::from(self.lo1) | (u128::from(self.hi1) << 64))
        } else {
            None
        }
    }

    #[inline(always)]
    fn set(&mut self, e: E, mask: u128) {
        let want = e + 1;
        if self.k0 != want {
            self.k1 = self.k0;
            self.lo1 = self.lo0;
            self.hi1 = self.hi0;
            self.k0 = want;
        }
        self.lo0 = mask as u64;
        self.hi0 = (mask >> 64) as u64;
    }
}

#[derive(Clone, Copy)]
struct FreeFrame {
    e: E,
    depth: u16,
    children: [(E, bool); 3],
    next_child: u8,
    child_len: u8,
    acc: u128,
}

#[derive(Default)]
pub(crate) struct Captures {
    // Lazily allocated 24B-slot direct-mapped free-bvar bitset table for depths < 126
    // (zero bytes until first HIGH_USE encounter; 768 KiB when allocated).
    // Free slots depend solely on immutable `SrcExpr`, so this survives `Heap::clear()`
    // within one immutable `ProgramView` and is explicitly dropped by `clear_all()` when
    // a `V2Transaction` invalidates or rolls back the underlying arena.
    pub(crate) free: Vec<FreeSlot>,
    free_stack: Vec<FreeFrame>,
    // Sparse-word fallback for rare terms with binder depth >= 126.
    masks: Map<E, u32>,
    wide: Vec<WordMask>,
    pending: Vec<E>,
    slots: Vec<V>,
}

const SPARSE: u32 = 1 << 31;
/// Budget/depth exhausted in `free_mask_iter`: retain `env` conservatively.
const MASK_RETAIN_ENV: u128 = 1u128 << 127;
/// Term references `BVar(k)` with `k >= 126`: fall back to exact sparse-word resolution.
const MASK_WIDE_BVAR: u128 = 1u128 << 126;
const MASK_FLAGS: u128 = MASK_RETAIN_ENV | MASK_WIDE_BVAR;

#[inline(always)]
fn shift_under_binder(m: u128) -> u128 {
    (m & MASK_FLAGS) | ((m & !MASK_FLAGS) >> 1)
}

impl Captures {
    #[cold]
    #[inline(never)]
    fn init_free_table(&mut self) {
        self.free = vec![FreeSlot::default(); FREE_TABLE_LEN];
    }

    /// Bounds the rare `>= 126`-depth sparse fallback tables and scratch stacks across
    /// `Heap::clear()` while keeping the direct-mapped `free` table and moderate-sized
    /// `masks`/`wide` warm within one immutable `ProgramView`.
    pub(crate) fn clear_sparse(&mut self) {
        if self.masks.len() > 32_768 || self.wide.len() > 8_192 {
            self.masks = Map::default();
            self.wide = Vec::new();
        }
        if self.free_stack.capacity() > 512 {
            self.free_stack = Vec::new();
        }
        if self.pending.capacity() > 4_096 {
            self.pending = Vec::new();
        }
        if self.slots.capacity() > 4_096 {
            self.slots = Vec::new();
        }
    }

    /// Full invalidation used when a `Heap` may be reused against a mutated/rolled-back
    /// `GlobalArena` (e.g., `V2Transaction` invalidation) so stale `ExprId` masks never leak.
    pub(crate) fn clear_all(&mut self) {
        self.free = Vec::new();
        self.free_stack = Vec::new();
        self.masks = Map::default();
        self.wide = Vec::new();
        self.pending = Vec::new();
        self.slots = Vec::new();
    }

    fn resolve(&mut self, p: &ProgramView<'_>, root: E) {
        let mut pending = std::mem::take(&mut self.pending);
        pending.push(root);
        'visit: while let Some(&e) = pending.last() {
            let node = p.expr(e);
            let (a, b) = (node.a(), node.b());
            let mut children = [(0u32, false); 3];
            let child_len = match node.tag() {
                TAG_APP => {
                    children[0] = (a, false);
                    children[1] = (b, false);
                    2
                }
                TAG_PI | TAG_LAM => {
                    children[0] = (a, false);
                    children[1] = (b, true);
                    2
                }
                TAG_PROJ => {
                    children[0] = (b, false);
                    1
                }
                TAG_LET => {
                    let (ty, val) = p.lets[a as usize];
                    children[0] = (ty, false);
                    children[1] = (val, false);
                    children[2] = (b, true);
                    3
                }
                TAG_BVAR => 0,
                _ => 0,
            };
            let slice = &children[..child_len];
            let mut bits = 0;
            let mut sparse = false;
            if node.tag() == TAG_BVAR {
                if b < 31 {
                    bits = 1 << b;
                } else {
                    sparse = true;
                }
            }
            for &(child, bind) in slice {
                let uses = p.uses(child);
                let code = if uses & HIGH_USE == 0 {
                    uses & LOW_USE_MASK
                } else if let Some(&code) = self.masks.get(&child) {
                    code
                } else {
                    pending.push(child);
                    continue 'visit;
                };
                // An out-of-line index cannot be shifted like a bitmask.
                // Resolve every child first, then merge sparse words below.
                sparse |= code & SPARSE != 0;
                bits |= code >> u32::from(bind);
            }
            if sparse {
                bits = self.resolve_sparse(p, node, slice);
            }
            self.masks.insert(e, bits);
            pending.pop();
        }
        self.pending = pending;
    }

    fn resolve_sparse(
        &mut self,
        p: &ProgramView<'_>,
        node: crate::source::SrcExpr,
        children: &[(E, bool)],
    ) -> u32 {
        let mut mask = WordMask::new();
        if node.tag() == TAG_BVAR {
            mask.push(Word::singleton(node.b()));
        }
        for &(child, bind) in children {
            let uses = p.uses(child);
            let code = if uses & HIGH_USE == 0 {
                uses & LOW_USE_MASK
            } else {
                self.masks[&child]
            };
            let short = [Word {
                base: 0,
                bits: code,
            }];
            let words = if code & SPARSE == 0 {
                &short[..]
            } else {
                self.wide[(code & !SPARSE) as usize].as_slice()
            };
            for &Word { base, bits } in words {
                if bind && base != 0 && (bits & 1) != 0 {
                    mask.push(Word::singleton(base - 1));
                }
                let shifted = bits >> u32::from(bind);
                if shifted != 0 {
                    mask.push(Word {
                        base,
                        bits: shifted,
                    });
                }
            }
        }
        mask.normalize();
        match mask.as_slice() {
            [] => 0,
            [Word { base: 0, bits }] if *bits < SPARSE => *bits,
            _ => {
                let index = self.wide.len();
                assert!(index < SPARSE as usize);
                self.wide.push(mask);
                SPARSE | index as u32
            }
        }
    }
}

impl Check<'_> {
    #[inline(always)]
    fn exact_known_mask(p: &ProgramView<'_>, e: E) -> Option<u128> {
        let small = p.uses(e) & BVAR_MASK;
        if (small & HIGH_USE) == 0 {
            return Some(u128::from(small));
        }
        let hi = p.uses_hi.get(e);
        if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
            return Some(u128::from(small & LOW_USE_MASK) | (u128::from(hi) << 30));
        }
        None
    }

    #[inline(always)]
    fn free_step(
        p: &ProgramView<'_>,
        free: &mut [FreeSlot],
        e: E,
        depth: u16,
        budget: &mut u32,
    ) -> Result<u128, FreeFrame> {
        if let Some(exact) = Self::exact_known_mask(p, e) {
            return Ok(exact);
        }
        let bucket = free_bucket(e);
        if let Some(cached) = free[bucket].get(e) {
            return Ok(cached);
        }
        if depth == 0 || *budget == 0 {
            return Ok(MASK_RETAIN_ENV);
        }
        *budget -= 1;
        let node = p.expr(e);
        let (a, b) = (node.a(), node.b());
        match node.tag() {
            TAG_BVAR => {
                let m = if b < 126 { 1u128 << b } else { MASK_WIDE_BVAR };
                free[bucket].set(e, m);
                Ok(m)
            }
            TAG_APP => Err(FreeFrame {
                e,
                depth,
                children: [(a, false), (b, false), (0, false)],
                next_child: 0,
                child_len: 2,
                acc: 0,
            }),
            TAG_PI | TAG_LAM => Err(FreeFrame {
                e,
                depth,
                children: [(a, false), (b, true), (0, false)],
                next_child: 0,
                child_len: 2,
                acc: 0,
            }),
            TAG_PROJ => Err(FreeFrame {
                e,
                depth,
                children: [(b, false), (0, false), (0, false)],
                next_child: 0,
                child_len: 1,
                acc: 0,
            }),
            TAG_LET => {
                let (t, x) = p.lets[a as usize];
                Err(FreeFrame {
                    e,
                    depth,
                    children: [(t, false), (x, false), (b, true)],
                    next_child: 0,
                    child_len: 3,
                    acc: 0,
                })
            }
            _ => {
                free[bucket].set(e, 0);
                Ok(0)
            }
        }
    }

    /// Iterative explicit-stack free-variable bitmask computation (O(1) OS stack),
    /// invoked directly under `force-iter` or seamlessly when native recursion hits
    /// `FREE_NATIVE_DEPTH` (24 in debug, 48 on wasm32, 64 in 64-bit release).
    #[cfg_attr(not(feature = "force-iter"), cold)]
    #[inline(never)]
    fn free_mask_iter_inner(
        p: &ProgramView<'_>,
        captures: &mut Captures,
        root: E,
        max_depth: u16,
        budget: &mut u32,
    ) -> u128 {
        let free = &mut captures.free;
        let first = match Self::free_step(p, free, root, max_depth, budget) {
            Ok(m) => return m,
            Err(frame) => frame,
        };
        let stack = &mut captures.free_stack;
        stack.clear();
        stack.push(first);
        while let Some(frame) = stack.last_mut() {
            if frame.next_child < frame.child_len {
                let idx = frame.next_child as usize;
                frame.next_child += 1;
                let (child, bind) = frame.children[idx];
                let child_depth = frame.depth - 1;
                match Self::free_step(p, free, child, child_depth, budget) {
                    Ok(m) => {
                        frame.acc |= if bind { shift_under_binder(m) } else { m };
                        if (frame.acc & MASK_RETAIN_ENV) != 0 {
                            if *budget > 0 {
                                let cache_floor = max_depth.saturating_sub(FREE_NATIVE_DEPTH);
                                for f in stack.iter() {
                                    if f.depth >= cache_floor {
                                        free[free_bucket(f.e)].set(f.e, MASK_RETAIN_ENV);
                                    }
                                }
                            }
                            stack.clear();
                            return MASK_RETAIN_ENV;
                        }
                    }
                    Err(child_frame) => {
                        stack.push(child_frame);
                    }
                }
            } else {
                let done = stack.pop().expect("non-empty free_stack");
                let m = done.acc;
                if (m & MASK_RETAIN_ENV) == 0 {
                    let bucket = free_bucket(done.e);
                    free[bucket].set(done.e, m);
                }
                if let Some(parent) = stack.last_mut() {
                    let bind = parent.children[(parent.next_child - 1) as usize].1;
                    parent.acc |= if bind { shift_under_binder(m) } else { m };
                    if (parent.acc & MASK_RETAIN_ENV) != 0 {
                        stack.clear();
                        return MASK_RETAIN_ENV;
                    }
                } else {
                    return m;
                }
            }
        }
        MASK_RETAIN_ENV
    }

    /// Bounded native recursion (`<= FREE_NATIVE_DEPTH`: 24 debug / 48 wasm32 / 64 release) that
    /// memoizes every `TAG_APP` / `TAG_PI` / `TAG_LAM` / `TAG_LET` node on the way out so shared
    /// DAG spines never re-walk subtrees quadratically, seamlessly falling back to
    /// `free_mask_iter_inner` on deeper trees so 1 MiB stacks remain overflow-proof.
    #[cfg(not(feature = "force-iter"))]
    fn free_mask_rec(
        p: &ProgramView<'_>,
        captures: &mut Captures,
        e: E,
        rem_native: u16,
        budget: &mut u32,
    ) -> u128 {
        if let Some(exact) = Self::exact_known_mask(p, e) {
            return exact;
        }
        let bucket = free_bucket(e);
        if let Some(cached) = captures.free[bucket].get(e) {
            return cached;
        }
        if *budget == 0 {
            return MASK_RETAIN_ENV;
        }
        if rem_native == 0 {
            return Self::free_mask_iter_inner(
                p,
                captures,
                e,
                FREE_DEPTH_LIMIT - FREE_NATIVE_DEPTH,
                budget,
            );
        }
        *budget -= 1;
        let node = p.expr(e);
        let (a, b) = (node.a(), node.b());
        let next_rem = rem_native - 1;
        let v = match node.tag() {
            TAG_BVAR => {
                if b < 126 {
                    1u128 << b
                } else {
                    MASK_WIDE_BVAR
                }
            }
            TAG_APP => {
                let mut acc = 0u128;
                let mut cur_a = a;
                let mut cur_b = b;
                loop {
                    let mb = if let Some(exact) = Self::exact_known_mask(p, cur_b) {
                        exact
                    } else {
                        let m = Self::free_mask_rec(p, captures, cur_b, next_rem, budget);
                        if (m & MASK_RETAIN_ENV) != 0 {
                            return MASK_RETAIN_ENV;
                        }
                        m
                    };
                    acc |= mb;
                    if let Some(exact) = Self::exact_known_mask(p, cur_a) {
                        acc |= exact;
                        break;
                    }
                    let abkt = free_bucket(cur_a);
                    if let Some(cached) = captures.free[abkt].get(cur_a) {
                        if (cached & MASK_RETAIN_ENV) != 0 {
                            return MASK_RETAIN_ENV;
                        }
                        acc |= cached;
                        break;
                    }
                    let anode = p.expr(cur_a);
                    if anode.tag() == TAG_APP {
                        if *budget == 0 {
                            return MASK_RETAIN_ENV;
                        }
                        *budget -= 1;
                        cur_a = anode.a();
                        cur_b = anode.b();
                        continue;
                    }
                    let ma = Self::free_mask_rec(p, captures, cur_a, next_rem, budget);
                    if (ma & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    acc |= ma;
                    break;
                }
                acc
            }
            TAG_PROJ => {
                if let Some(exact) = Self::exact_known_mask(p, b) {
                    exact
                } else {
                    let m = Self::free_mask_rec(p, captures, b, next_rem, budget);
                    if (m & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    m
                }
            }
            TAG_PI | TAG_LAM => {
                let ma = if let Some(exact) = Self::exact_known_mask(p, a) {
                    exact
                } else {
                    let m = Self::free_mask_rec(p, captures, a, next_rem, budget);
                    if (m & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    m
                };
                let mb = if let Some(exact) = Self::exact_known_mask(p, b) {
                    exact
                } else {
                    let m = Self::free_mask_rec(p, captures, b, next_rem, budget);
                    if (m & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    m
                };
                ma | shift_under_binder(mb)
            }
            TAG_LET => {
                let (t, x) = p.lets[a as usize];
                let mt = if let Some(exact) = Self::exact_known_mask(p, t) {
                    exact
                } else {
                    let m = Self::free_mask_rec(p, captures, t, next_rem, budget);
                    if (m & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    m
                };
                let mx = if let Some(exact) = Self::exact_known_mask(p, x) {
                    exact
                } else {
                    let m = Self::free_mask_rec(p, captures, x, next_rem, budget);
                    if (m & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    m
                };
                let mb = if let Some(exact) = Self::exact_known_mask(p, b) {
                    exact
                } else {
                    let m = Self::free_mask_rec(p, captures, b, next_rem, budget);
                    if (m & MASK_RETAIN_ENV) != 0 {
                        return MASK_RETAIN_ENV;
                    }
                    m
                };
                mt | mx | shift_under_binder(mb)
            }
            _ => 0,
        };
        if (v & MASK_RETAIN_ENV) == 0 {
            captures.free[bucket].set(e, v);
        }
        v
    }

    #[inline(never)]
    fn free_mask(&mut self, root: E) -> u128 {
        let mut budget = FREE_BUDGET_LIMIT;
        #[cfg(feature = "force-iter")]
        let mask = Self::free_mask_iter_inner(
            self.p,
            &mut self.h.captures,
            root,
            FREE_DEPTH_LIMIT,
            &mut budget,
        );
        #[cfg(not(feature = "force-iter"))]
        let mask = Self::free_mask_rec(
            self.p,
            &mut self.h.captures,
            root,
            FREE_NATIVE_DEPTH,
            &mut budget,
        );
        // Soundness: if `root` itself exhausted the full `(FREE_DEPTH_LIMIT, FREE_BUDGET_LIMIT)`
        // cap, memoize `MASK_RETAIN_ENV` for `root` (conservatively retaining `env` is always
        // sound) so repeated `capture(root, env)` calls return in O(1) instead of re-burning
        // 4,096 tree visits on every miss!
        if (mask & MASK_RETAIN_ENV) != 0 {
            let bucket = free_bucket(root);
            self.h.captures.free[bucket].set(root, MASK_RETAIN_ENV);
        }
        mask
    }

    #[cfg(test)]
    pub(crate) fn free_mask_for_test(&mut self, root: E) -> u128 {
        if self.h.captures.free.is_empty() {
            self.h.captures.init_free_table();
        }
        self.h.captures.free.fill(FreeSlot::default());
        self.free_mask(root)
    }

    #[cfg(test)]
    pub(crate) fn free_mask_iter_for_test(&mut self, root: E) -> u128 {
        if self.h.captures.free.is_empty() {
            self.h.captures.init_free_table();
        }
        self.h.captures.free.fill(FreeSlot::default());
        let mut budget = FREE_BUDGET_LIMIT;
        Self::free_mask_iter_inner(
            self.p,
            &mut self.h.captures,
            root,
            FREE_DEPTH_LIMIT,
            &mut budget,
        )
    }

    #[inline(always)]
    pub(crate) fn capture(&mut self, e: E, env: Env) -> R<Scope> {
        if env == 0 {
            return Ok(Scope(e, 0));
        }
        let needs = self.p.uses(e);
        let top = &self.h.env[env as usize];
        let sub = if (needs & OPEN_LEVELS) != 0 {
            top.sub
        } else {
            0
        };
        let root = self.h.roots[sub as usize];
        if top.slots[0] == 0 || (needs & BVAR_MASK) < 2 {
            return Ok(Scope(e, root));
        }
        self.capture_slow(e, env, root, needs)
    }

    #[inline(never)]
    fn capture_slow(&mut self, e: E, env: Env, root: Env, needs: u32) -> R<Scope> {
        if (needs & HIGH_USE) == 0 {
            let fields = (needs & LOW_USE_MASK) >> 1;
            if fields < 256 {
                return self.capture_mask_fast8(e, env, root, fields);
            }
            return self.capture_mask_u32::<29>(e, env, root, fields);
        }
        let hi = self.p.uses_hi.get(e);
        if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
            let mask64 = u64::from(needs & LOW_USE_MASK) | (u64::from(hi) << 30);
            let fields = mask64 >> 1;
            if fields < 256 {
                return self.capture_mask_fast8(e, env, root, fields as u32);
            }
            return self.capture_mask_u64::<60>(e, env, root, fields);
        }
        if self.h.captures.free.is_empty() {
            self.h.captures.init_free_table();
        }
        let bucket = free_bucket(e);
        let mask = match self.h.captures.free[bucket].get(e) {
            Some(cached) => cached,
            None => self.free_mask(e),
        };
        if (mask & MASK_RETAIN_ENV) != 0 {
            return Ok(Scope(e, env));
        }
        if (mask & MASK_WIDE_BVAR) == 0 {
            let shifted = mask >> 1;
            if shifted == 0 {
                return Ok(Scope(e, root));
            }
            if shifted < 256 {
                return self.capture_mask_fast8(e, env, root, shifted as u32);
            }
            if shifted <= u128::from(u32::MAX) {
                return self.capture_mask_u32::<32>(e, env, root, shifted as u32);
            }
            if shifted <= u128::from(u64::MAX) {
                return self.capture_mask_u64::<64>(e, env, root, shifted as u64);
            }
            return self.capture_mask_u128::<126>(e, env, root, shifted);
        }
        self.capture_wide_fallback(e, env, root)
    }

    #[cold]
    #[inline(never)]
    fn capture_wide_fallback(&mut self, e: E, env: Env, root: Env) -> R<Scope> {
        let captures = &mut self.h.captures;
        let code = match captures.masks.get(&e) {
            Some(&code) => code,
            None => {
                captures.resolve(self.p, e);
                captures.masks[&e]
            }
        };
        if (code & SPARSE) != 0 {
            return self.capture_sparse(e, env, root, code);
        }
        let fields = code >> 1;
        if fields == 0 {
            return Ok(Scope(e, root));
        }
        if fields < 256 {
            return self.capture_mask_fast8(e, env, root, fields);
        }
        self.capture_mask_u32::<31>(e, env, root, fields)
    }

    #[cold]
    #[inline(never)]
    fn capture_loose_bvar_err() -> V2Error {
        V2Error::invalid("LOOSE_BVAR", "escaping bound variable")
    }

    /// Zero-array, single-`Binding`-load fast path when all captured slots lie in `0..8`
    /// (`fields in 1..256`), avoiding stack zero-init (`%zmm0` / `vzeroupper`) and `Env` walks.
    #[inline(always)]
    fn capture_mask_fast8(&mut self, e: E, env: Env, root: Env, fields: u32) -> R<Scope> {
        debug_assert!(fields != 0 && fields < 256);
        let len = (u32::BITS - fields.leading_zeros()) as usize;
        let row = self.h.env[env as usize];
        if row.slots[len - 1] == 0 {
            return Err(Self::capture_loose_bvar_err());
        }
        let old = if len <= 4 {
            row.out[len - 1]
        } else if len == 8 {
            row.out8
        } else {
            self.h.env[row.out[3] as usize].out[len - 5]
        };
        let (last, mut scope) = if old != root {
            (len, root)
        } else {
            let mut l = 0usize;
            for j in (0..len - 1).rev() {
                if (fields & (1u32 << j)) == 0 && row.slots[j] != 1 {
                    l = j + 1;
                    break;
                }
            }
            if l == 0 {
                return Ok(Scope(e, env));
            }
            let sc = if l <= 4 {
                row.out[l - 1]
            } else {
                self.h.env[row.out[3] as usize].out[l - 5]
            };
            (l, sc)
        };
        for j in (0..last).rev() {
            if (fields & (1u32 << j)) == 0 {
                let p = self.h.env[scope as usize].pad;
                scope = if p != 0 { p } else { self.push_pad_miss(scope) };
            } else {
                let slot = row.slots[j];
                if slot == 1 {
                    let p = self.h.env[scope as usize].pad;
                    scope = if p != 0 { p } else { self.push_pad_miss(scope) };
                } else {
                    scope = self.push(scope, slot);
                }
            }
        }
        Ok(Scope(e, scope))
    }

    #[inline(never)]
    fn capture_mask_u32<const N: usize>(
        &mut self,
        e: E,
        env: Env,
        root: Env,
        mut fields: u32,
    ) -> R<Scope> {
        let mut scope = root;
        let mut old = env;
        let mut xs = [0u32; N];
        let mut len = 0usize;
        let mut last = 0usize;
        while fields >= 128 && len + 8 <= N {
            let row = &self.h.env[old as usize];
            if row.slots[7] == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            let s0 = if (fields & 1) == 0 { 1 } else { row.slots[0] };
            let s1 = if (fields & 2) == 0 { 1 } else { row.slots[1] };
            let s2 = if (fields & 4) == 0 { 1 } else { row.slots[2] };
            let s3 = if (fields & 8) == 0 { 1 } else { row.slots[3] };
            let s4 = if (fields & 16) == 0 { 1 } else { row.slots[4] };
            let s5 = if (fields & 32) == 0 { 1 } else { row.slots[5] };
            let s6 = if (fields & 64) == 0 { 1 } else { row.slots[6] };
            let s7 = if (fields & 128) == 0 { 1 } else { row.slots[7] };
            xs[len] = s0;
            xs[len + 1] = s1;
            xs[len + 2] = s2;
            xs[len + 3] = s3;
            xs[len + 4] = s4;
            xs[len + 5] = s5;
            xs[len + 6] = s6;
            xs[len + 7] = s7;
            if s7 != row.slots[7] {
                last = len + 8;
                scope = row.out8;
            } else if s6 != row.slots[6] {
                last = len + 7;
                scope = self.h.env[row.out[3] as usize].out[2];
            } else if s5 != row.slots[5] {
                last = len + 6;
                scope = self.h.env[row.out[3] as usize].out[1];
            } else if s4 != row.slots[4] {
                last = len + 5;
                scope = self.h.env[row.out[3] as usize].out[0];
            } else if s3 != row.slots[3] {
                last = len + 4;
                scope = row.out[3];
            } else if s2 != row.slots[2] {
                last = len + 3;
                scope = row.out[2];
            } else if s1 != row.slots[1] {
                last = len + 2;
                scope = row.out[1];
            } else if s0 != row.slots[0] {
                last = len + 1;
                scope = row.out[0];
            }
            len += 8;
            old = row.out8;
            fields >>= 8;
        }
        while fields >= 8 && len + 4 <= N {
            let row = &self.h.env[old as usize];
            if row.slots[3] == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            debug_assert!(row.slots[0] != 0 && row.slots[1] != 0 && row.slots[2] != 0);
            let s0 = if (fields & 1) == 0 { 1 } else { row.slots[0] };
            let s1 = if (fields & 2) == 0 { 1 } else { row.slots[1] };
            let s2 = if (fields & 4) == 0 { 1 } else { row.slots[2] };
            let s3 = if (fields & 8) == 0 { 1 } else { row.slots[3] };
            xs[len] = s0;
            xs[len + 1] = s1;
            xs[len + 2] = s2;
            xs[len + 3] = s3;
            if s3 != row.slots[3] {
                last = len + 4;
                scope = row.out[3];
            } else if s2 != row.slots[2] {
                last = len + 3;
                scope = row.out[2];
            } else if s1 != row.slots[1] {
                last = len + 2;
                scope = row.out[1];
            } else if s0 != row.slots[0] {
                last = len + 1;
                scope = row.out[0];
            }
            len += 4;
            old = row.out[3];
            fields >>= 4;
        }
        while fields != 0 {
            let row = &self.h.env[old as usize];
            let rslot = row.slots[0];
            let parent = row.out[0];
            if rslot == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            let slot = if (fields & 1) == 0 { 1 } else { rslot };
            xs[len] = slot;
            len += 1;
            if slot != rslot {
                last = len;
                scope = parent;
            }
            old = parent;
            fields >>= 1;
        }
        if old != root {
            last = len;
            scope = root;
        } else if last == 0 {
            return Ok(Scope(e, env));
        }
        for &slot in xs[..last].iter().rev() {
            if slot == 1 {
                let p = self.h.env[scope as usize].pad;
                if p != 0 {
                    scope = p;
                    continue;
                }
            }
            scope = self.push(scope, slot);
        }
        Ok(Scope(e, scope))
    }

    #[inline(never)]
    fn capture_mask_u64<const N: usize>(
        &mut self,
        e: E,
        env: Env,
        root: Env,
        mut fields: u64,
    ) -> R<Scope> {
        let mut scope = root;
        let mut old = env;
        let mut xs = [0u32; N];
        let mut len = 0usize;
        let mut last = 0usize;
        while fields >= 128 && len + 8 <= N {
            let row = &self.h.env[old as usize];
            if row.slots[7] == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            let s0 = if (fields & 1) == 0 { 1 } else { row.slots[0] };
            let s1 = if (fields & 2) == 0 { 1 } else { row.slots[1] };
            let s2 = if (fields & 4) == 0 { 1 } else { row.slots[2] };
            let s3 = if (fields & 8) == 0 { 1 } else { row.slots[3] };
            let s4 = if (fields & 16) == 0 { 1 } else { row.slots[4] };
            let s5 = if (fields & 32) == 0 { 1 } else { row.slots[5] };
            let s6 = if (fields & 64) == 0 { 1 } else { row.slots[6] };
            let s7 = if (fields & 128) == 0 { 1 } else { row.slots[7] };
            xs[len] = s0;
            xs[len + 1] = s1;
            xs[len + 2] = s2;
            xs[len + 3] = s3;
            xs[len + 4] = s4;
            xs[len + 5] = s5;
            xs[len + 6] = s6;
            xs[len + 7] = s7;
            if s7 != row.slots[7] {
                last = len + 8;
                scope = row.out8;
            } else if s6 != row.slots[6] {
                last = len + 7;
                scope = self.h.env[row.out[3] as usize].out[2];
            } else if s5 != row.slots[5] {
                last = len + 6;
                scope = self.h.env[row.out[3] as usize].out[1];
            } else if s4 != row.slots[4] {
                last = len + 5;
                scope = self.h.env[row.out[3] as usize].out[0];
            } else if s3 != row.slots[3] {
                last = len + 4;
                scope = row.out[3];
            } else if s2 != row.slots[2] {
                last = len + 3;
                scope = row.out[2];
            } else if s1 != row.slots[1] {
                last = len + 2;
                scope = row.out[1];
            } else if s0 != row.slots[0] {
                last = len + 1;
                scope = row.out[0];
            }
            len += 8;
            old = row.out8;
            fields >>= 8;
        }
        while fields >= 8 && len + 4 <= N {
            let row = &self.h.env[old as usize];
            if row.slots[3] == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            debug_assert!(row.slots[0] != 0 && row.slots[1] != 0 && row.slots[2] != 0);
            let s0 = if (fields & 1) == 0 { 1 } else { row.slots[0] };
            let s1 = if (fields & 2) == 0 { 1 } else { row.slots[1] };
            let s2 = if (fields & 4) == 0 { 1 } else { row.slots[2] };
            let s3 = if (fields & 8) == 0 { 1 } else { row.slots[3] };
            xs[len] = s0;
            xs[len + 1] = s1;
            xs[len + 2] = s2;
            xs[len + 3] = s3;
            if s3 != row.slots[3] {
                last = len + 4;
                scope = row.out[3];
            } else if s2 != row.slots[2] {
                last = len + 3;
                scope = row.out[2];
            } else if s1 != row.slots[1] {
                last = len + 2;
                scope = row.out[1];
            } else if s0 != row.slots[0] {
                last = len + 1;
                scope = row.out[0];
            }
            len += 4;
            old = row.out[3];
            fields >>= 4;
        }
        while fields != 0 {
            let row = &self.h.env[old as usize];
            let rslot = row.slots[0];
            let parent = row.out[0];
            if rslot == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            let slot = if (fields & 1) == 0 { 1 } else { rslot };
            xs[len] = slot;
            len += 1;
            if slot != rslot {
                last = len;
                scope = parent;
            }
            old = parent;
            fields >>= 1;
        }
        if old != root {
            last = len;
            scope = root;
        } else if last == 0 {
            return Ok(Scope(e, env));
        }
        for &slot in xs[..last].iter().rev() {
            if slot == 1 {
                let p = self.h.env[scope as usize].pad;
                if p != 0 {
                    scope = p;
                    continue;
                }
            }
            scope = self.push(scope, slot);
        }
        Ok(Scope(e, scope))
    }

    #[inline(never)]
    fn capture_mask_u128<const N: usize>(
        &mut self,
        e: E,
        env: Env,
        root: Env,
        mut fields: u128,
    ) -> R<Scope> {
        let mut scope = root;
        let mut old = env;
        let mut xs = [0u32; N];
        let mut len = 0usize;
        let mut last = 0usize;
        while fields >= 128 && len + 8 <= N {
            let row = &self.h.env[old as usize];
            if row.slots[7] == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            let s0 = if (fields & 1) == 0 { 1 } else { row.slots[0] };
            let s1 = if (fields & 2) == 0 { 1 } else { row.slots[1] };
            let s2 = if (fields & 4) == 0 { 1 } else { row.slots[2] };
            let s3 = if (fields & 8) == 0 { 1 } else { row.slots[3] };
            let s4 = if (fields & 16) == 0 { 1 } else { row.slots[4] };
            let s5 = if (fields & 32) == 0 { 1 } else { row.slots[5] };
            let s6 = if (fields & 64) == 0 { 1 } else { row.slots[6] };
            let s7 = if (fields & 128) == 0 { 1 } else { row.slots[7] };
            xs[len] = s0;
            xs[len + 1] = s1;
            xs[len + 2] = s2;
            xs[len + 3] = s3;
            xs[len + 4] = s4;
            xs[len + 5] = s5;
            xs[len + 6] = s6;
            xs[len + 7] = s7;
            if s7 != row.slots[7] {
                last = len + 8;
                scope = row.out8;
            } else if s6 != row.slots[6] {
                last = len + 7;
                scope = self.h.env[row.out[3] as usize].out[2];
            } else if s5 != row.slots[5] {
                last = len + 6;
                scope = self.h.env[row.out[3] as usize].out[1];
            } else if s4 != row.slots[4] {
                last = len + 5;
                scope = self.h.env[row.out[3] as usize].out[0];
            } else if s3 != row.slots[3] {
                last = len + 4;
                scope = row.out[3];
            } else if s2 != row.slots[2] {
                last = len + 3;
                scope = row.out[2];
            } else if s1 != row.slots[1] {
                last = len + 2;
                scope = row.out[1];
            } else if s0 != row.slots[0] {
                last = len + 1;
                scope = row.out[0];
            }
            len += 8;
            old = row.out8;
            fields >>= 8;
        }
        while fields != 0 {
            let row = &self.h.env[old as usize];
            let rslot = row.slots[0];
            let parent = row.out[0];
            if rslot == 0 {
                return Err(Self::capture_loose_bvar_err());
            }
            let slot = if (fields & 1) == 0 { 1 } else { rslot };
            xs[len] = slot;
            len += 1;
            if slot != rslot {
                last = len;
                scope = parent;
            }
            old = parent;
            fields >>= 1;
        }
        if old != root {
            last = len;
            scope = root;
        } else if last == 0 {
            return Ok(Scope(e, env));
        }
        for &slot in xs[..last].iter().rev() {
            if slot == 1 {
                let p = self.h.env[scope as usize].pad;
                if p != 0 {
                    scope = p;
                    continue;
                }
            }
            scope = self.push(scope, slot);
        }
        Ok(Scope(e, scope))
    }

    fn capture_sparse(&mut self, e: E, env: Env, root: Env, code: u32) -> R<Scope> {
        let captures = &mut self.h.captures;
        let words = captures.wide[(code & !SPARSE) as usize].as_slice();
        let xs = &mut captures.slots;
        xs.clear();
        let mut scope = root;
        let mut old = env;
        let mut last = 0usize;
        // Slot 0 belongs to the binder being built; slot i > 0 maps to
        // position i - 1 in the surrounding environment.
        for i in words.iter().copied().flat_map(Word::slots) {
            while xs.len() + 8 < i {
                let row = &self.h.env[old as usize];
                if row.slots[7] == 0 {
                    return Err(Self::capture_loose_bvar_err());
                }
                xs.extend_from_slice(&[1; 8]);
                let next_old = row.out8;
                if row.slots[7] != 1 {
                    last = xs.len();
                    scope = next_old;
                } else if row.slots[6] != 1 {
                    last = xs.len() - 1;
                    scope = self.h.env[row.out[3] as usize].out[2];
                } else if row.slots[5] != 1 {
                    last = xs.len() - 2;
                    scope = self.h.env[row.out[3] as usize].out[1];
                } else if row.slots[4] != 1 {
                    last = xs.len() - 3;
                    scope = self.h.env[row.out[3] as usize].out[0];
                } else if row.slots[3] != 1 {
                    last = xs.len() - 4;
                    scope = row.out[3];
                } else if row.slots[2] != 1 {
                    last = xs.len() - 5;
                    scope = row.out[2];
                } else if row.slots[1] != 1 {
                    last = xs.len() - 6;
                    scope = row.out[1];
                } else if row.slots[0] != 1 {
                    last = xs.len() - 7;
                    scope = row.out[0];
                }
                old = next_old;
            }
            while xs.len() < i {
                let row = &self.h.env[old as usize];
                if row.slots[0] == 0 {
                    return Err(Self::capture_loose_bvar_err());
                }
                let slot = if xs.len() + 1 == i { row.slots[0] } else { 1 };
                xs.push(slot);
                old = row.parent();
                if slot != row.slots[0] {
                    last = xs.len();
                    scope = old;
                }
            }
        }
        if old != root {
            last = xs.len();
            scope = root;
        } else if last == 0 {
            return Ok(Scope(e, env));
        }
        self.check_env_room(last)?;
        for i in (0..last).rev() {
            let slot = self.h.captures.slots[i];
            if slot == 1 {
                let p = self.h.env[scope as usize].pad;
                if p != 0 {
                    scope = p;
                    continue;
                }
            }
            scope = self.push(scope, slot);
        }
        Ok(Scope(e, scope))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::{ExprInput, GlobalArena};
    use crate::types::{BinderInfo, LevelId, NameId};
    use crate::{CheckPolicy, OwnedProgram, Primitives, SharedNaturals, Val};

    #[test]
    fn projected_scopes_match_explicit_slots_across_word_boundaries() {
        let mut arena = GlobalArena::new();
        let ty = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let mut cases = Vec::new();
        for slots in [
            &[14u32][..],
            &[30],
            &[31],
            &[32],
            &[63],
            &[64],
            &[95],
            &[96],
            &[0, 1, 3, 14, 17, 30, 31, 32, 63, 64, 96],
            &[1, 32, 64, 128, 160],
        ] {
            let mut body = ty;
            for &slot in slots.iter().rev() {
                let arg_id = arena.intern_expr(ExprInput::BVar(slot));
                body = arena.intern_expr(ExprInput::App {
                    fn_id: body,
                    arg_id,
                });
            }
            for depth in 0..=slots.last().copied().unwrap() + 1 {
                let remaining: Vec<_> = slots
                    .iter()
                    .filter_map(|s| s.checked_sub(depth + 1))
                    .collect();
                cases.push((body.0, remaining));
                body = arena.intern_expr(ExprInput::Lam {
                    binder_name: NameId::ANONYMOUS,
                    domain_ty: ty,
                    body,
                    binder_info: BinderInfo::Default,
                });
            }
        }
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        for offset in [20, 500] {
            let mut rows = vec![0];
            for i in 0..165 {
                let x = c.v(Val::Small(offset + i));
                rows.push(c.push(*rows.last().unwrap(), x));
            }
            for (body, slots) in &cases {
                let len = slots.last().map_or(0, |n| *n + 1);
                let env = rows[165];
                let mut expected = 0;
                for i in (0..len).rev() {
                    let v = if slots.contains(&i) {
                        c.slot(env, i).unwrap()
                    } else {
                        1
                    };
                    expected = c.push(expected, v);
                }
                assert_eq!(c.capture(*body, env).unwrap(), Scope(*body, expected));
                if len > 1 {
                    assert!(c.capture(*body, rows[len as usize - 1]).is_err());
                }
            }
            c.h.clear();
        }
    }

    #[test]
    fn capture_sparse_declines_cleanly_when_env_room_exceeded() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let b140 = arena.intern_expr(ExprInput::BVar(140));
        let wide = arena.intern_expr(ExprInput::App {
            fn_id: prop,
            arg_id: b140,
        });
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        let mut env = 0;
        for i in 0..145u64 {
            let x = c.v(Val::Small(100 + i));
            env = c.push(env, x);
        }
        // Set tight override cap right above current env len so the 140-binding sparse push
        // declines cleanly instead of crossing the heap limit.
        c.heap_cap_override = Some(c.h.env.len() + 32);
        let err = c
            .capture(wide.0, env)
            .expect_err("capture_sparse exceeding env cap must decline cleanly");
        assert!(
            matches!(
                err.into_outcome(),
                crate::types::KernelOutcome::Declined(ref msg) if msg.contains("heap capacity")
            ),
            "expected Declined(heap capacity)"
        );
    }

    #[test]
    fn deep_spine_free_mask_memoizes_retain_env_along_deep_frames() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        // Use `BVar(100)` (`>= 93` so `HIGH_USE_HI_OVERFLOW` is set and `exact_known_mask`
        // returns `None`, yet `< 126` so shallow nodes resolve to exact `1u128 << 100`).
        let b100 = arena.intern_expr(ExprInput::BVar(100));
        let mut spine = Vec::with_capacity(usize::from(FREE_DEPTH_LIMIT) + 40);
        let mut cur = b100;
        spine.push(cur.0);
        for _ in 0..(usize::from(FREE_DEPTH_LIMIT) + 32) {
            cur = arena.intern_expr(ExprInput::App {
                fn_id: prop,
                arg_id: cur,
            });
            spine.push(cur.0);
        }
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        let root = *spine.last().unwrap();
        assert_eq!(c.free_mask_iter_for_test(root), MASK_RETAIN_ENV);

        // Top frames (`k <= FREE_NATIVE_DEPTH` steps from `root`, so
        // `f.depth >= FREE_DEPTH_LIMIT - FREE_NATIVE_DEPTH`) are memoized with `MASK_RETAIN_ENV`.
        let deep_mid = spine[spine.len() - 1 - 4];
        let slot = c.h.captures.free[free_bucket(deep_mid)];
        assert_eq!(slot.get(deep_mid), Some(MASK_RETAIN_ENV));

        // Shallow sub-expression (`depth == 2` from leaf) still resolves to exact bit 100.
        let shallow = spine[2];
        assert_eq!(c.free_mask_iter_for_test(shallow), 1u128 << 100);
    }
}
