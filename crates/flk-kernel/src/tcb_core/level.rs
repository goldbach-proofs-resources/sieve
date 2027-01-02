//! Worker-local canonical universe level pool and universal decision procedure.
//!
//! Each worker interns normalized universe levels independently of the global
//! arena numbering. `leq(a, b)` decides universal inequality over all free
//! universe parameters, including guarded `IMax` case splits without Cartesian
//! blowup on independent right-hand guards.

use rustc_hash::FxHashMap as Map;

use crate::source::{List, Lists, Name, ProgramView};
use crate::types::{KernelError, LevelNode};
use crate::{V2Error, NATIVE_DEPTH_LIMIT, R};

pub type U = u32;

// Maximum interned DAG depth accepted by `leq` so `HIGH_VALUE` remains strictly
// above any finite offset encountered during comparison.
const MAX_LEVEL_DEPTH: u16 = 8192;
// Maximum simultaneous undecided `IMax` guard assumptions on the DFS trail.
const MAX_IMAX_SPLIT_DEPTH: usize = 512;
// Maximum total `IMax` case-split branches explored across a single `leq` call.
const MAX_IMAX_SPLIT_BRANCHES: usize = 16_384;
// Exceeds the maximum finite offset at the comparison depth limit (8192).
const HIGH_VALUE: u32 = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum KLevel {
    Zero,
    Succ(U),
    Max(U, U),
    IMax(U, U),
    Param(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LevelView {
    Zero,
    Succ(U),
    Max(U, U),
    IMax(U, U),
    Param(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PosState {
    Zero,
    Positive,
    Undecided(u32),
}

#[derive(Default)]
struct Form {
    min: u32,
    args: Vec<(u32, u32)>,
}

impl Form {
    fn clear(&mut self) {
        self.min = 0;
        self.args.clear();
    }
}

enum DecideStep {
    Split(Name),
    Done(bool),
}

#[derive(Default)]
struct DecideScratch {
    known: Vec<(Name, bool)>,
    left: Form,
    right: Form,
    shared_rhs: Form,
    seen: Map<U, u32>,
    pos_seen: Map<U, PosState>,
    flat_stack: Vec<(U, u32)>,
    pos_stack: Vec<(U, bool)>,
    pos_chain: Vec<U>,
    max_stack: Vec<(U, U, bool)>,
    rhs_max_atoms: Map<U, u64>,
    rhs_max_stack: Vec<(U, u64)>,
    branches: usize,
}

/// Compact 32 KiB direct-mapped generation-tagged cache for `Levels::leq(a, b) -> bool`.
/// Avoids hashbrown `reserve_rehash` churn and gives O(1) generation-bump `clear()`.
struct LevelLeqCache {
    slots: Option<Box<[u64; Self::SLOTS]>>,
    gen_tag: u64,
    dirty: bool,
}

impl Default for LevelLeqCache {
    fn default() -> Self {
        Self {
            slots: None,
            gen_tag: Self::GEN_STEP,
            dirty: false,
        }
    }
}

impl LevelLeqCache {
    #[cfg(not(target_arch = "wasm32"))]
    const BITS: u32 = 15;
    #[cfg(target_arch = "wasm32")]
    const BITS: u32 = 12;
    const SLOTS: usize = 1 << Self::BITS;
    const GEN_SHIFT: u32 = 53;
    const GEN_STEP: u64 = 1u64 << Self::GEN_SHIFT;
    const MAX_U: u32 = 1 << 26;
    const OOB_MASK: u32 = !(Self::MAX_U - 1);

    #[inline(always)]
    fn pos(key_bits: u64) -> usize {
        ((key_bits ^ (key_bits >> 26)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::BITS))
            as usize
    }

    #[cold]
    #[inline(never)]
    fn alloc_slots() -> Box<[u64; Self::SLOTS]> {
        vec![0u64; Self::SLOTS]
            .into_boxed_slice()
            .try_into()
            .expect("fixed LevelLeqCache size")
    }

    #[inline(always)]
    fn get(&self, a: U, b: U) -> Option<bool> {
        let slots = self.slots.as_deref()?;
        if !self.dirty || ((a | b) & Self::OOB_MASK) != 0 {
            return None;
        }
        let key_bits = (u64::from(a) << 27) | (u64::from(b) << 1);
        let tag = self.gen_tag | key_bits;
        let slot = slots[Self::pos(key_bits)];
        if (slot & !1) == tag {
            Some((slot & 1) != 0)
        } else {
            None
        }
    }

    #[inline(always)]
    fn put(&mut self, a: U, b: U, res: bool) {
        if ((a | b) & Self::OOB_MASK) != 0 {
            return;
        }
        let slots = self.slots.get_or_insert_with(Self::alloc_slots);
        self.dirty = true;
        let key_bits = (u64::from(a) << 27) | (u64::from(b) << 1);
        slots[Self::pos(key_bits)] = self.gen_tag | key_bits | u64::from(res);
    }

    #[inline]
    fn clear(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.gen_tag = self.gen_tag.wrapping_add(Self::GEN_STEP);
        if self.gen_tag == 0 {
            if let Some(slots) = self.slots.as_deref_mut() {
                slots.fill(0);
            }
            self.gen_tag = Self::GEN_STEP;
        }
    }
}

const SUBS_FAST_BITS: u32 = 14;
const SUBS_FAST_LEN: usize = 1 << SUBS_FAST_BITS;
const LISTS_FAST_BITS: u32 = 16;
const LISTS_FAST_LEN: usize = 1 << LISTS_FAST_BITS;
#[cfg(not(target_arch = "wasm32"))]
const PARAM_PERM_BITS: u32 = 12;
#[cfg(target_arch = "wasm32")]
const PARAM_PERM_BITS: u32 = 10;
const PARAM_PERM_LEN: usize = 1 << PARAM_PERM_BITS;
const PERM_GENERAL: u32 = u32::MAX;
const PERM_IDENTITY: u32 = 0x8000_0000;

const SUCC_FAST_CAP: usize = 4_096;

pub struct Levels {
    nodes: Vec<KLevel>,
    depth: Vec<u16>,
    nz: Vec<bool>,
    succ_of: Vec<U>,
    ids: Map<KLevel, U>,
    pub(crate) lists: Lists,
    /// Highest non-singleton span ID observed in `self.lists` (exact `spans.len() - 1`),
    /// bounding `self.lists` growth across repeated `Heap::clear()` resets.
    lists_high_water: u32,
    pos_params: [List; 16],
    subs: Vec<(List, List)>,
    subs_map: Map<(List, List), u32>,
    subs_fast: Option<Box<[(u64, u32); SUBS_FAST_LEN]>>,
    done: Map<(U, u32), U>,
    lists_done: Map<(List, u32), List>,
    lists_fast: Option<Box<[(u64, List); LISTS_FAST_LEN]>>,
    param_perm_cache: Option<Box<[(u64, u32); PARAM_PERM_LEN]>>,
    le: LevelLeqCache,
    scratch: DecideScratch,
}

impl Default for Levels {
    fn default() -> Self {
        Self::new()
    }
}

impl Levels {
    pub fn new() -> Self {
        let mut s = Self {
            nodes: Vec::with_capacity(64),
            depth: Vec::with_capacity(64),
            nz: Vec::with_capacity(64),
            succ_of: Vec::with_capacity(64),
            ids: Map::default(),
            lists: Lists::new(),
            lists_high_water: 0,
            pos_params: [0; 16],
            subs: Vec::with_capacity(16),
            subs_map: Map::default(),
            subs_fast: None,
            done: Map::default(),
            lists_done: Map::default(),
            lists_fast: None,
            param_perm_cache: None,
            le: LevelLeqCache::default(),
            scratch: DecideScratch::default(),
        };
        s.intern(KLevel::Zero, false); // 0 = Zero
        s.succ(0); // 1 = Succ(Zero)
        s.lists.ensure_singletons(2);
        s.bind(0, 0); // sub 0 = empty substitution
        s
    }

    #[cfg(any(test, feature = "accel-vm"))]
    pub(crate) const LIST_ZERO1: List = flk_ir::src_ir::SINGLETON_BIT;
    #[cfg(any(test, feature = "accel-vm"))]
    pub(crate) const LIST_ONE1: List = flk_ir::src_ir::SINGLETON_BIT | 1;

    /// Zero-load fast path for extracting `us[idx]` when `us` is a `SINGLETON_BIT` list.
    #[cfg(any(test, feature = "accel-vm"))]
    #[inline(always)]
    pub(crate) fn list_elem(&self, us: List, idx: usize) -> u32 {
        if (us & flk_ir::src_ir::SINGLETON_BIT) != 0 {
            debug_assert_eq!(idx, 0);
            us & !flk_ir::src_ir::SINGLETON_BIT
        } else {
            self.lists.get(us)[idx]
        }
    }

    /// Zero-load fast path for checking whether `act_us` is the singleton `[u0]`.
    #[cfg(any(test, feature = "accel-vm"))]
    #[inline(always)]
    pub(crate) fn is_singleton_list(&self, act_us: List, u0: u32) -> bool {
        if (u0 as usize) < flk_ir::src_ir::SINGLETON_CAP {
            act_us == (flk_ir::src_ir::SINGLETON_BIT | u0)
        } else {
            let s = self.lists.get(act_us);
            s.len() == 1 && s[0] == u0
        }
    }

    /// True when `Levels` intern pools (`nodes`/`subs`/`lists`) have grown beyond their reusable
    /// warm cap and require a full reset on the next `Heap::clear()`. Oversized memo maps
    /// (`done`/`lists_done`) are trimmed non-destructively by [`Self::trim_memo_caches`].
    #[inline]
    pub(crate) fn should_clear_on_heap_reset(&self) -> bool {
        self.nodes.len() > 262_144 || self.subs.len() > 131_072 || self.lists_high_water > 262_144
    }

    #[inline(always)]
    fn record_list_id(&mut self, id: List) -> List {
        if (id & flk_ir::src_ir::SINGLETON_BIT) == 0 && id > self.lists_high_water {
            self.lists_high_water = id;
        }
        id
    }

    #[inline(always)]
    pub(crate) fn intern_list(&mut self, slice: &[u32]) -> List {
        let id = self.lists.intern(slice);
        self.record_list_id(id)
    }

    #[inline(always)]
    pub(crate) fn intern_singleton(&mut self, l0: u32) -> List {
        let id = self.lists.intern_singleton(l0);
        self.record_list_id(id)
    }

    #[inline(always)]
    pub(crate) fn intern_pair(&mut self, l0: u32, l1: u32) -> List {
        let id = self.lists.intern_pair(l0, l1);
        self.record_list_id(id)
    }

    /// Non-destructively trim oversized memoization maps (`done`/`lists_done`) on
    /// `Heap::clear()` without discarding interned `nodes`, `lists`, `subs`, or fast caches.
    #[inline]
    pub(crate) fn trim_memo_caches(&mut self) {
        if self.done.len() > 524_288 {
            self.done = Map::default();
        }
        if self.lists_done.len() > 524_288 {
            self.lists_done = Map::default();
        }
    }

    #[cfg(all(test, feature = "accel-vm"))]
    pub(crate) fn nodes_len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.depth.clear();
        self.nz.clear();
        self.succ_of.clear();
        self.pos_params = [0; 16];
        if self.ids.capacity() > 65_536 {
            self.ids = Map::default();
        } else {
            self.ids.clear();
        }
        self.lists.clear();
        self.lists_high_water = 0;
        self.subs.clear();
        if self.subs_map.capacity() > 65_536 {
            self.subs_map = Map::default();
        } else {
            self.subs_map.clear();
        }
        if let Some(cache) = self.subs_fast.as_deref_mut() {
            cache.fill((u64::MAX, 0));
        }
        if self.done.capacity() > 65_536 {
            self.done = Map::default();
        } else {
            self.done.clear();
        }
        if self.lists_done.capacity() > 65_536 {
            self.lists_done = Map::default();
        } else {
            self.lists_done.clear();
        }
        if let Some(cache) = self.lists_fast.as_deref_mut() {
            cache.fill((u64::MAX, 0));
        }
        if let Some(cache) = self.param_perm_cache.as_deref_mut() {
            cache.fill((u64::MAX, 0));
        }
        self.le.clear();
        if self.scratch.seen.capacity() > 1_024
            || self.scratch.known.capacity() > 256
            || self.scratch.left.args.capacity() > 256
            || self.scratch.right.args.capacity() > 256
            || self.scratch.rhs_max_atoms.capacity() > 1_024
            || self.scratch.rhs_max_stack.capacity() > 256
        {
            self.scratch = DecideScratch::default();
        } else {
            self.scratch.known.clear();
            self.scratch.left.clear();
            self.scratch.right.clear();
            self.scratch.seen.clear();
            self.scratch.rhs_max_atoms.clear();
            self.scratch.rhs_max_stack.clear();
            self.scratch.branches = 0;
        }
        self.intern(KLevel::Zero, false); // 0 = Zero
        self.succ(0); // 1 = Succ(Zero)
        self.lists.ensure_singletons(2);
        self.bind(0, 0); // sub 0 = empty substitution
    }

    #[cfg(all(feature = "accel-vm", any(feature = "native-io", test)))]
    #[inline(always)]
    pub(crate) fn is_empty_for_reset(&self) -> bool {
        self.nodes.len() <= 2 && self.subs.len() <= 1
    }

    #[inline]
    pub(crate) fn view_node(&self, u: U) -> LevelView {
        match self.nodes[u as usize] {
            KLevel::Zero => LevelView::Zero,
            KLevel::Succ(a) => LevelView::Succ(a),
            KLevel::Max(a, b) => LevelView::Max(a, b),
            KLevel::IMax(a, b) => LevelView::IMax(a, b),
            KLevel::Param(p) => LevelView::Param(p),
        }
    }

    #[inline]
    fn intern(&mut self, k: KLevel, nz: bool) -> U {
        if let Some(&id) = self.ids.get(&k) {
            return id;
        }
        let id = self.nodes.len() as U;
        let below = match k {
            KLevel::Succ(a) => self.depth[a as usize],
            KLevel::Max(a, b) | KLevel::IMax(a, b) => {
                self.depth[a as usize].max(self.depth[b as usize])
            }
            KLevel::Zero | KLevel::Param(_) => 0,
        };
        self.depth.push(below.saturating_add(1));
        self.nodes.push(k);
        self.nz.push(nz);
        self.ids.insert(k, id);
        id
    }

    #[inline(always)]
    pub fn nonzero(&self, x: U) -> bool {
        self.nz[x as usize]
    }

    #[inline]
    pub fn param(&mut self, n: u32) -> U {
        self.intern(KLevel::Param(n), false)
    }

    #[inline]
    pub fn succ(&mut self, l: U) -> U {
        if let Some(&s) = self.succ_of.get(l as usize) {
            if s != 0 {
                return s;
            }
        }
        self.succ_miss(l)
    }

    #[inline(never)]
    fn succ_miss(&mut self, l: U) -> U {
        let id = self.intern(KLevel::Succ(l), true);
        let idx = l as usize;
        if idx < SUCC_FAST_CAP {
            if idx >= self.succ_of.len() {
                self.succ_of.resize(idx + 1, 0);
            }
            self.succ_of[idx] = id;
        }
        id
    }

    /// Return the canonical positional universe argument list `[Param(1), ..., Param(n)]`,
    /// reusing the cached list ID for `n in 1..=16` within this `Levels` epoch.
    #[inline]
    pub(crate) fn positional_params(&mut self, n: usize) -> List {
        if n == 0 {
            return 0;
        }
        if n <= self.pos_params.len() {
            let cached = self.pos_params[n - 1];
            if cached != 0 {
                return cached;
            }
            let list = self.build_positional_params(n);
            self.pos_params[n - 1] = list;
            return list;
        }
        self.build_positional_params(n)
    }

    #[inline(never)]
    fn build_positional_params(&mut self, n: usize) -> List {
        let mut xs = crate::SmallArgs::new();
        for i in 1..=n {
            xs.push(self.param(i as u32));
        }
        self.intern_list(&xs)
    }

    pub fn max(&mut self, mut a: U, mut b: U) -> U {
        const MAX_SUCC_PEEL: u32 = 32;
        let (a0, b0) = (a, b);
        let mut k = 0u32;
        let mut res = loop {
            if a == 0 || a == b {
                return b0;
            }
            if b == 0 {
                return a0;
            }
            if a == 1 && self.nonzero(b) {
                return b0;
            }
            if b == 1 && self.nonzero(a) {
                return a0;
            }
            match (self.nodes[a as usize], self.nodes[b as usize]) {
                (KLevel::Succ(x), _) if x == b => return a0,
                (_, KLevel::Succ(y)) if y == a => return b0,
                (KLevel::Succ(x), KLevel::Succ(y)) if k < MAX_SUCC_PEEL => {
                    a = x;
                    b = y;
                    k += 1;
                }
                _ => {
                    let nz = self.nonzero(a) || self.nonzero(b);
                    break self.intern(KLevel::Max(a.min(b), a.max(b)), nz);
                }
            }
        };
        for _ in 0..k {
            res = self.succ(res);
        }
        res
    }

    pub fn imax(&mut self, mut a: U, mut b: U) -> U {
        // Iteratively flatten right-nested `IMax(a, IMax(bx, by))` into `IMax(max(a, bx), by)`:
        // both equal `0` when `by = 0` and `max(a, bx, by)` when `by > 0`. Prevents exponential
        // case-split blowup on long right-nested `imax` chains.
        loop {
            if a == 0 || b == 0 || a == b {
                return b;
            }
            if self.nonzero(b) {
                return self.max(a, b);
            }
            if let KLevel::IMax(bx, by) = self.nodes[b as usize] {
                a = self.max(a, bx);
                b = by;
                continue;
            }
            return self.intern(KLevel::IMax(a, b), false);
        }
    }

    #[cold]
    #[inline(never)]
    fn alloc_subs_fast() -> Box<[(u64, u32); SUBS_FAST_LEN]> {
        vec![(u64::MAX, 0); SUBS_FAST_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed subs_fast size")
    }

    #[cold]
    #[inline(never)]
    fn alloc_lists_fast() -> Box<[(u64, List); LISTS_FAST_LEN]> {
        vec![(u64::MAX, 0); LISTS_FAST_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed lists_fast size")
    }

    #[cold]
    #[inline(never)]
    fn alloc_param_perm_cache() -> Box<[(u64, u32); PARAM_PERM_LEN]> {
        vec![(u64::MAX, 0); PARAM_PERM_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed param_perm_cache size")
    }

    /// Classify a source level list `xs` against a declaration parameter list `params`:
    /// - `PERM_IDENTITY`: `xs == [Param(p_0), ..., Param(p_{k-1})]` with strictly distinct
    ///   first-occurrence matches (`apply` returns `vs` in O(1), zero interning/hash-map work).
    /// - Packed `1..=4` pure-param permutation (`len << 28 | i0 | i1<<7 | i2<<14 | i3<<21`):
    ///   `apply` reads `vs[i_k]` directly without touching `done`/`lists_done`.
    /// - `PERM_GENERAL`: non-param, undeclared param, out-of-range index, or `len > 4` non-id.
    #[inline]
    fn classify_param_perm(p: &ProgramView<'_>, params: List, xs: List) -> u32 {
        let slice = p.lists.get(xs);
        let n = slice.len();
        if n == 0 {
            return PERM_GENERAL;
        }
        let p_slice = p.decl_lists.get(params);
        if n > 4 {
            if n != p_slice.len() {
                return PERM_GENERAL;
            }
            for (i, &l) in slice.iter().enumerate() {
                let Some(&LevelNode::Param(nm)) = p.levels.get(l as usize) else {
                    return PERM_GENERAL;
                };
                if p_slice.iter().position(|&m| m == nm.0) != Some(i) {
                    return PERM_GENERAL;
                }
            }
            return PERM_IDENTITY;
        }
        let mut packed = (n as u32) << 28;
        let mut is_id = n == p_slice.len();
        for (j, &l) in slice.iter().enumerate() {
            let Some(&LevelNode::Param(nm)) = p.levels.get(l as usize) else {
                return PERM_GENERAL;
            };
            let Some(pos) = p_slice.iter().position(|&m| m == nm.0) else {
                return PERM_GENERAL;
            };
            if pos != j {
                is_id = false;
            }
            if pos >= 128 {
                return PERM_GENERAL;
            }
            packed |= (pos as u32) << (7 * j);
        }
        if is_id {
            PERM_IDENTITY
        } else {
            packed
        }
    }

    #[inline]
    pub(crate) fn bind(&mut self, params: List, us: List) -> u32 {
        if params == 0 && us == 0 && !self.subs.is_empty() {
            return 0;
        }
        let key = (u64::from(params) << 32) | u64::from(us);
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - SUBS_FAST_BITS)) as usize;
        if let Some(cache) = self.subs_fast.as_deref() {
            let (k, v) = cache[idx];
            if k == key {
                return v;
            }
        }
        self.bind_miss(params, us, key, idx)
    }

    #[inline(never)]
    fn bind_miss(&mut self, params: List, us: List, key: u64, idx: usize) -> u32 {
        let s = if let Some(&s) = self.subs_map.get(&(params, us)) {
            s
        } else {
            let s = self.subs.len() as u32;
            self.subs.push((params, us));
            self.subs_map.insert((params, us), s);
            s
        };
        let cache = self.subs_fast.get_or_insert_with(Self::alloc_subs_fast);
        cache[idx] = (key, s);
        s
    }

    pub(crate) fn fresh(&mut self, p: &ProgramView<'_>, params: List) -> List {
        if params == 0 {
            return 0;
        }
        let mut args = Vec::with_capacity(p.decl_lists.get(params).len());
        for &n in p.decl_lists.get(params) {
            args.push(self.param(n));
        }
        self.intern_list(&args)
    }

    #[cold]
    #[inline(never)]
    fn level_arity_err() -> V2Error {
        V2Error::invalid("LEVEL_ARITY", "universe parameter arity mismatch")
    }

    pub(crate) fn instantiate(&mut self, p: &ProgramView<'_>, l: U, s: u32) -> R<U> {
        if l == 0 {
            return Ok(0);
        }
        if let Some(&v) = self.done.get(&(l, s)) {
            return Ok(v);
        }
        self.instantiate_inner(p, l, s, 0)
    }

    fn instantiate_inner(&mut self, p: &ProgramView<'_>, l: U, s: u32, depth: u32) -> R<U> {
        if l == 0 {
            return Ok(0);
        }
        if let Some(&v) = self.done.get(&(l, s)) {
            return Ok(v);
        }
        if depth >= NATIVE_DEPTH_LIMIT {
            return self.instantiate_iter(p, l, s);
        }
        let Some(&node) = p.levels.get(l as usize) else {
            return Err(V2Error::invalid("INVALID_LEVEL", "missing universe level"));
        };
        let v = match node {
            LevelNode::Zero => 0,
            LevelNode::Param(name) => {
                let (xs, vs) = self.subs[s as usize];
                let Some(i) = p.decl_lists.get(xs).iter().position(|&m| m == name.0) else {
                    return Err(V2Error::invalid(
                        "UNDECLARED_LEVEL_PARAM",
                        format!("undeclared universe {}", p.display_name(name.0)),
                    ));
                };
                self.lists
                    .get(vs)
                    .get(i)
                    .copied()
                    .ok_or_else(Self::level_arity_err)?
            }
            LevelNode::Succ(x) => {
                let a = self.instantiate_inner(p, x.0, s, depth + 1)?;
                self.succ(a)
            }
            LevelNode::Max(x, y) => {
                let a = self.instantiate_inner(p, x.0, s, depth + 1)?;
                let b = self.instantiate_inner(p, y.0, s, depth + 1)?;
                self.max(a, b)
            }
            LevelNode::IMax(x, y) => {
                let a = self.instantiate_inner(p, x.0, s, depth + 1)?;
                let b = self.instantiate_inner(p, y.0, s, depth + 1)?;
                self.imax(a, b)
            }
        };
        self.done.insert((l, s), v);
        Ok(v)
    }

    #[cold]
    fn instantiate_iter(&mut self, p: &ProgramView<'_>, root: U, s: u32) -> R<U> {
        let mut stack: Vec<(U, bool)> = vec![(root, false)];
        while let Some((l, post)) = stack.pop() {
            if l == 0 || self.done.contains_key(&(l, s)) {
                continue;
            }
            let Some(&node) = p.levels.get(l as usize) else {
                return Err(V2Error::invalid("INVALID_LEVEL", "missing universe level"));
            };
            if !post {
                stack.push((l, true));
                match node {
                    LevelNode::Zero | LevelNode::Param(_) => {}
                    LevelNode::Succ(x) => {
                        if x.0 != 0 && !self.done.contains_key(&(x.0, s)) {
                            stack.push((x.0, false));
                        }
                    }
                    LevelNode::Max(x, y) | LevelNode::IMax(x, y) => {
                        if y.0 != 0 && !self.done.contains_key(&(y.0, s)) {
                            stack.push((y.0, false));
                        }
                        if x.0 != 0 && !self.done.contains_key(&(x.0, s)) {
                            stack.push((x.0, false));
                        }
                    }
                }
            } else {
                let v = match node {
                    LevelNode::Zero => 0,
                    LevelNode::Param(name) => {
                        let (xs, vs) = self.subs[s as usize];
                        let Some(i) = p.decl_lists.get(xs).iter().position(|&m| m == name.0) else {
                            return Err(V2Error::invalid(
                                "UNDECLARED_LEVEL_PARAM",
                                format!("undeclared universe {}", p.display_name(name.0)),
                            ));
                        };
                        self.lists
                            .get(vs)
                            .get(i)
                            .copied()
                            .ok_or_else(Self::level_arity_err)?
                    }
                    LevelNode::Succ(x) => {
                        let a = if x.0 == 0 { 0 } else { self.done[&(x.0, s)] };
                        self.succ(a)
                    }
                    LevelNode::Max(x, y) => {
                        let a = if x.0 == 0 { 0 } else { self.done[&(x.0, s)] };
                        let b = if y.0 == 0 { 0 } else { self.done[&(y.0, s)] };
                        self.max(a, b)
                    }
                    LevelNode::IMax(x, y) => {
                        let a = if x.0 == 0 { 0 } else { self.done[&(x.0, s)] };
                        let b = if y.0 == 0 { 0 } else { self.done[&(y.0, s)] };
                        self.imax(a, b)
                    }
                };
                self.done.insert((l, s), v);
            }
        }
        Ok(if root == 0 { 0 } else { self.done[&(root, s)] })
    }

    #[inline]
    pub(crate) fn apply(&mut self, p: &ProgramView<'_>, xs: List, s: u32) -> R<List> {
        if xs == 0 {
            return Ok(0);
        }
        let key = (u64::from(xs) << 32) | u64::from(s);
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - LISTS_FAST_BITS)) as usize;
        if let Some(cache) = self.lists_fast.as_deref() {
            let (k, v) = cache[idx];
            if k == key {
                return Ok(v);
            }
        }
        self.apply_miss(p, xs, s, key, idx)
    }

    #[inline(never)]
    fn apply_miss(
        &mut self,
        p: &ProgramView<'_>,
        xs: List,
        s: u32,
        key: u64,
        idx: usize,
    ) -> R<List> {
        let (params, vs) = self.subs[s as usize];
        let perm_key = (u64::from(params) << 32) | u64::from(xs);
        let perm_idx =
            (perm_key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - PARAM_PERM_BITS)) as usize;
        let perm = if let Some(pcache) = self.param_perm_cache.as_deref() {
            let (pk, pv) = pcache[perm_idx];
            if pk == perm_key {
                pv
            } else {
                let pv = Self::classify_param_perm(p, params, xs);
                if let Some(pcache) = self.param_perm_cache.as_deref_mut() {
                    pcache[perm_idx] = (perm_key, pv);
                }
                pv
            }
        } else {
            let pv = Self::classify_param_perm(p, params, xs);
            let pcache = self
                .param_perm_cache
                .get_or_insert_with(Self::alloc_param_perm_cache);
            pcache[perm_idx] = (perm_key, pv);
            pv
        };
        if perm != PERM_GENERAL {
            let r = if perm == PERM_IDENTITY {
                if self.lists.get(vs).len() != p.decl_lists.get(params).len() {
                    return Err(Self::level_arity_err());
                }
                vs
            } else {
                let len = perm >> 28;
                let vs_slice = self.lists.get(vs);
                match len {
                    1 => {
                        let u0 = vs_slice
                            .get((perm & 0x7F) as usize)
                            .copied()
                            .ok_or_else(Self::level_arity_err)?;
                        self.intern_singleton(u0)
                    }
                    2 => {
                        let u0 = vs_slice
                            .get((perm & 0x7F) as usize)
                            .copied()
                            .ok_or_else(Self::level_arity_err)?;
                        let u1 = vs_slice
                            .get(((perm >> 7) & 0x7F) as usize)
                            .copied()
                            .ok_or_else(Self::level_arity_err)?;
                        self.intern_pair(u0, u1)
                    }
                    3 => {
                        let buf = [
                            vs_slice
                                .get((perm & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                            vs_slice
                                .get(((perm >> 7) & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                            vs_slice
                                .get(((perm >> 14) & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                        ];
                        self.intern_list(&buf)
                    }
                    _ => {
                        let buf = [
                            vs_slice
                                .get((perm & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                            vs_slice
                                .get(((perm >> 7) & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                            vs_slice
                                .get(((perm >> 14) & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                            vs_slice
                                .get(((perm >> 21) & 0x7F) as usize)
                                .copied()
                                .ok_or_else(Self::level_arity_err)?,
                        ];
                        self.intern_list(&buf)
                    }
                }
            };
            let cache = self.lists_fast.get_or_insert_with(Self::alloc_lists_fast);
            cache[idx] = (key, r);
            return Ok(r);
        }
        if let Some(&r) = self.lists_done.get(&(xs, s)) {
            let cache = self.lists_fast.get_or_insert_with(Self::alloc_lists_fast);
            cache[idx] = (key, r);
            return Ok(r);
        }
        let slice = p.lists.get(xs);
        let r = match slice {
            [] => 0,
            &[l0] => {
                let u0 = self.instantiate(p, l0, s)?;
                self.intern_singleton(u0)
            }
            &[l0, l1] => {
                let u0 = self.instantiate(p, l0, s)?;
                let u1 = self.instantiate(p, l1, s)?;
                self.intern_pair(u0, u1)
            }
            _ if slice.len() <= 8 => {
                let mut out = [0u32; 8];
                for (i, &l) in slice.iter().enumerate() {
                    out[i] = self.instantiate(p, l, s)?;
                }
                self.intern_list(&out[..slice.len()])
            }
            _ => {
                let mut vec = Vec::with_capacity(slice.len());
                for &l in slice {
                    vec.push(self.instantiate(p, l, s)?);
                }
                self.intern_list(&vec)
            }
        };
        self.lists_done.insert((xs, s), r);
        let cache = self.lists_fast.get_or_insert_with(Self::alloc_lists_fast);
        cache[idx] = (key, r);
        Ok(r)
    }

    #[inline(always)]
    pub(crate) fn same_args(&mut self, x: List, y: List) -> R<bool> {
        if x == y {
            return Ok(true);
        }
        self.same_args_slow(x, y)
    }

    #[inline(never)]
    fn same_args_slow(&mut self, x: List, y: List) -> R<bool> {
        let n = self.lists.get(x).len();
        if self.lists.get(y).len() != n {
            return Ok(false);
        }
        for i in 0..n {
            let a = self.lists.get(x)[i];
            let b = self.lists.get(y)[i];
            if !self.eq(a, b)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn is_eq(&mut self, a: U, b: U) -> Result<bool, KernelError> {
        self.eq(a, b).map_err(V2Error::into_kernel_error)
    }

    pub fn is_leq(&mut self, a: U, b: U) -> Result<bool, KernelError> {
        self.leq(a, b).map_err(V2Error::into_kernel_error)
    }

    #[inline(always)]
    pub(crate) fn eq(&mut self, a: U, b: U) -> R<bool> {
        if a == b {
            return Ok(true);
        }
        self.eq_slow(a, b)
    }

    #[inline(never)]
    fn eq_slow(&mut self, a: U, b: U) -> R<bool> {
        if a == 0 || b == 0 {
            return Ok(false);
        }
        if self.nonzero(a) != self.nonzero(b) {
            return Ok(false);
        }
        Ok(self.leq(a, b)? && self.leq(b, a)?)
    }

    pub(crate) fn leq(&mut self, mut a: U, mut b: U) -> R<bool> {
        loop {
            if a == b || a == 0 {
                return Ok(true);
            }
            if b == 0 {
                return Ok(false);
            }
            match (self.nodes[a as usize], self.nodes[b as usize]) {
                (KLevel::Succ(x), KLevel::Succ(y)) => {
                    a = x;
                    b = y;
                }
                _ => break,
            }
        }
        if let Some(r) = self.le.get(a, b) {
            return Ok(r);
        }
        if self.depth[a as usize].max(self.depth[b as usize]) > MAX_LEVEL_DEPTH {
            return Err(V2Error::declined("universe comparison depth limit"));
        }
        let r = match (self.nodes[a as usize], self.nodes[b as usize]) {
            (KLevel::Succ(_), KLevel::Succ(_)) => unreachable!("Succ pair peeled above"),
            (KLevel::Max(x, y), _) => return self.leq_max_iter(a, x, y, b),
            (
                KLevel::Zero | KLevel::Succ(_) | KLevel::IMax(..) | KLevel::Param(_),
                KLevel::Zero
                | KLevel::Succ(_)
                | KLevel::Max(..)
                | KLevel::IMax(..)
                | KLevel::Param(_),
            ) => {
                let mut scratch = std::mem::take(&mut self.scratch);
                scratch.branches = 0;
                let res = self.leq_non_max(a, b, &mut scratch);
                self.scratch = scratch;
                res?
            }
        };
        self.le.put(a, b, r);
        Ok(r)
    }

    #[inline]
    fn leq_non_max(&self, a: U, b: U, scratch: &mut DecideScratch) -> R<bool> {
        match (self.nodes[a as usize], self.nodes[b as usize]) {
            (KLevel::Succ(_), KLevel::Succ(_)) => unreachable!("Succ pair peeled above"),
            (KLevel::Max(..), _) => unreachable!("Max LHS peeled above"),
            (_, KLevel::Succ(y)) if a == y => Ok(true),
            (_, KLevel::Max(x, y)) if a == x || a == y => Ok(true),
            (_, KLevel::IMax(_, y)) if a == y => Ok(true),
            (
                KLevel::Zero | KLevel::Succ(_) | KLevel::IMax(..) | KLevel::Param(_),
                KLevel::Zero
                | KLevel::Succ(_)
                | KLevel::Max(..)
                | KLevel::IMax(..)
                | KLevel::Param(_),
            ) => self.decide(a, b, scratch),
        }
    }

    #[inline]
    fn cache_open_leq_false(&mut self, stack: &[(U, U, bool)]) {
        // Every post-order frame still on the stack is a strict `Max`-conjunction
        // ancestor of the failing obligation, so all of them are provably false.
        for &(pa, pb, is_post) in stack {
            if is_post {
                self.le.put(pa, pb, false);
            }
        }
    }

    #[inline]
    fn form_leq(left: &Form, right: &Form) -> bool {
        left.min <= right.min
            && left
                .args
                .iter()
                .all(|(x, k)| right.args.iter().any(|(y, j)| x == y && j >= k))
    }

    /// Peel top-level `Max` / `Succ` structure of `root` into `out[base] = max_add`,
    /// establishing the tautological lower bound `base + max_add <= root` for every entry.
    /// Uses DAG `(node, add)` deduplication (`prev >= add` skip) and a step cap so shared
    /// `Max` DAGs never blow up exponentially.
    fn collect_max_atoms(
        &self,
        root: U,
        out: &mut Map<U, u64>,
        stack: &mut Vec<(U, u64)>,
        seen: &mut Map<U, u32>,
    ) {
        const MAX_ATOM_STEPS: usize = 4_096;
        out.clear();
        stack.clear();
        stack.push((root, 0));
        let mut inline_seen = [(0u32, 0u32); 16];
        let mut inline_len = 0usize;
        let mut using_map = false;
        let mut steps = 0usize;
        while let Some((mut cur, mut add)) = stack.pop() {
            loop {
                steps += 1;
                if steps > MAX_ATOM_STEPS {
                    stack.clear();
                    return;
                }
                match self.nodes[cur as usize] {
                    KLevel::Succ(x) => {
                        cur = x;
                        add += 1;
                    }
                    KLevel::Max(x, y) => {
                        let add32 = add.min(u32::MAX as u64) as u32;
                        if using_map {
                            if seen.get(&cur).is_some_and(|&prev| prev >= add32) {
                                break;
                            }
                            seen.insert(cur, add32);
                        } else {
                            let mut found = false;
                            let mut skip = false;
                            for entry in &mut inline_seen[..inline_len] {
                                if entry.0 == cur {
                                    found = true;
                                    if entry.1 >= add32 {
                                        skip = true;
                                    } else {
                                        entry.1 = add32;
                                    }
                                    break;
                                }
                            }
                            if skip {
                                break;
                            }
                            if !found {
                                if inline_len < 16 {
                                    inline_seen[inline_len] = (cur, add32);
                                    inline_len += 1;
                                } else {
                                    seen.clear();
                                    for &(k, v) in &inline_seen {
                                        seen.insert(k, v);
                                    }
                                    seen.insert(cur, add32);
                                    using_map = true;
                                }
                            }
                        }
                        stack.push((y, add));
                        cur = x;
                    }
                    KLevel::Zero | KLevel::IMax(..) | KLevel::Param(_) => {
                        out.entry(cur)
                            .and_modify(|prev| {
                                if add > *prev {
                                    *prev = add;
                                }
                            })
                            .or_insert(add);
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    fn rhs_atoms_dominate(&self, mut a: U, atoms: &Map<U, u64>) -> bool {
        let mut add = 0u64;
        while let KLevel::Succ(x) = self.nodes[a as usize] {
            a = x;
            add += 1;
        }
        atoms.get(&a).is_some_and(|&rhs_add| add <= rhs_add)
    }

    fn leq_max_iter(&mut self, root_a: U, x: U, y: U, root_b: U) -> R<bool> {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.branches = 0;
        let mut stack = std::mem::take(&mut scratch.max_stack);
        stack.clear();
        stack.push((root_a, root_b, true));
        stack.push((y, root_b, false));
        stack.push((x, root_b, false));
        // Lazily flattened `root_b` form under `known = []` (`None` = uncomputed,
        // `Some(true)` = `shared_rhs` valid & IMax-free, `Some(false)` = has undecided IMax).
        let mut shared_rhs_state: Option<bool> = None;
        let mut rhs_atoms_ready = false;
        let rhs_is_max = matches!(self.nodes[root_b as usize], KLevel::Max(..));
        let res = (|| {
            while let Some((mut a, mut b, post)) = stack.pop() {
                if post {
                    self.le.put(a, b, true);
                    continue;
                }
                let mut done_true = false;
                loop {
                    if a == b || a == 0 {
                        done_true = true;
                        break;
                    }
                    if b == 0 {
                        self.cache_open_leq_false(&stack);
                        return Ok(false);
                    }
                    match (self.nodes[a as usize], self.nodes[b as usize]) {
                        (KLevel::Succ(sx), KLevel::Succ(sy)) => {
                            a = sx;
                            b = sy;
                        }
                        _ => break,
                    }
                }
                if done_true {
                    continue;
                }
                if let Some(r) = self.le.get(a, b) {
                    if r {
                        continue;
                    }
                    self.cache_open_leq_false(&stack);
                    return Ok(false);
                }
                if self.depth[a as usize].max(self.depth[b as usize]) > MAX_LEVEL_DEPTH {
                    return Err(V2Error::declined("universe comparison depth limit"));
                }
                if let KLevel::Max(mx, my) = self.nodes[a as usize] {
                    stack.push((a, b, true));
                    stack.push((my, b, false));
                    stack.push((mx, b, false));
                    continue;
                }
                let r = if b == root_b {
                    match (self.nodes[a as usize], self.nodes[b as usize]) {
                        (_, KLevel::Succ(sy)) if a == sy => true,
                        (_, KLevel::Max(mx, my)) if a == mx || a == my => true,
                        (_, KLevel::IMax(_, my)) if a == my => true,
                        _ => {
                            let mut hit_atom = false;
                            if rhs_is_max {
                                if !rhs_atoms_ready {
                                    let mut atoms = std::mem::take(&mut scratch.rhs_max_atoms);
                                    let mut astack = std::mem::take(&mut scratch.rhs_max_stack);
                                    let mut aseen = std::mem::take(&mut scratch.seen);
                                    self.collect_max_atoms(
                                        root_b,
                                        &mut atoms,
                                        &mut astack,
                                        &mut aseen,
                                    );
                                    scratch.rhs_max_atoms = atoms;
                                    scratch.rhs_max_stack = astack;
                                    scratch.seen = aseen;
                                    rhs_atoms_ready = true;
                                }
                                hit_atom = self.rhs_atoms_dominate(a, &scratch.rhs_max_atoms);
                            }
                            if hit_atom {
                                true
                            } else {
                                if shared_rhs_state.is_none() {
                                    scratch.shared_rhs.clear();
                                    let mut need_b = None;
                                    let mut shared_rhs = std::mem::take(&mut scratch.shared_rhs);
                                    self.flatten(
                                        root_b,
                                        0,
                                        &[],
                                        &mut shared_rhs,
                                        &mut need_b,
                                        &mut scratch,
                                    )?;
                                    scratch.shared_rhs = shared_rhs;
                                    shared_rhs_state = Some(need_b.is_none());
                                }
                                if shared_rhs_state == Some(true) {
                                    scratch.left.clear();
                                    let mut need_a = None;
                                    let mut left = std::mem::take(&mut scratch.left);
                                    self.flatten(a, 0, &[], &mut left, &mut need_a, &mut scratch)?;
                                    let res_opt = if need_a.is_none() {
                                        Some(Self::form_leq(&left, &scratch.shared_rhs))
                                    } else {
                                        None
                                    };
                                    scratch.left = left;
                                    match res_opt {
                                        Some(ans) => ans,
                                        None => self.decide(a, b, &mut scratch)?,
                                    }
                                } else {
                                    self.decide(a, b, &mut scratch)?
                                }
                            }
                        }
                    }
                } else {
                    self.leq_non_max(a, b, &mut scratch)?
                };
                self.le.put(a, b, r);
                if !r {
                    self.cache_open_leq_false(&stack);
                    return Ok(false);
                }
            }
            Ok(true)
        })();
        stack.clear();
        scratch.max_stack = stack;
        self.scratch = scratch;
        res
    }

    fn decide(&self, a: U, b: U, scratch: &mut DecideScratch) -> R<bool> {
        scratch.known.clear();
        loop {
            if scratch.known.len() > MAX_IMAX_SPLIT_DEPTH {
                return Err(V2Error::declined("universe case split depth limit"));
            }
            match self.decide_step(a, b, scratch)? {
                DecideStep::Split(var) => {
                    scratch.branches += 1;
                    if scratch.branches > MAX_IMAX_SPLIT_BRANCHES {
                        return Err(V2Error::declined("universe case split branch limit"));
                    }
                    scratch.known.push((var, false));
                }
                DecideStep::Done(false) => return Ok(false),
                DecideStep::Done(true) => loop {
                    match scratch.known.pop() {
                        Some((var, false)) => {
                            scratch.branches += 1;
                            if scratch.branches > MAX_IMAX_SPLIT_BRANCHES {
                                return Err(V2Error::declined("universe case split branch limit"));
                            }
                            scratch.known.push((var, true));
                            break;
                        }
                        Some((_, true)) => continue,
                        None => return Ok(true),
                    }
                },
            }
        }
    }

    fn decide_step(&self, a: U, b: U, scratch: &mut DecideScratch) -> R<DecideStep> {
        let known = std::mem::take(&mut scratch.known);
        let mut left = std::mem::take(&mut scratch.left);
        let mut right = std::mem::take(&mut scratch.right);
        left.clear();
        right.clear();
        let mut need: Option<Name> = None;
        self.flatten(a, 0, &known, &mut left, &mut need, scratch)?;
        if let Some(var) = need {
            scratch.known = known;
            scratch.left = left;
            scratch.right = right;
            return Ok(DecideStep::Split(var));
        }
        self.flatten(b, 0, &known, &mut right, &mut need, scratch)?;
        let r = if need.is_some() {
            let mut seen = std::mem::take(&mut scratch.seen);
            seen.clear();
            let res = if self.at(b, &known, None, &mut seen)? < left.min {
                false
            } else {
                let mut ok = true;
                for &(n, k) in &left.args {
                    seen.clear();
                    if self.at(b, &known, Some(n), &mut seen)? < HIGH_VALUE + k {
                        ok = false;
                        break;
                    }
                }
                ok
            };
            scratch.seen = seen;
            res
        } else {
            Self::form_leq(&left, &right)
        };
        scratch.known = known;
        scratch.left = left;
        scratch.right = right;
        Ok(DecideStep::Done(r))
    }

    fn at(
        &self,
        root: U,
        known: &[(Name, bool)],
        high: Option<Name>,
        seen: &mut Map<U, u32>,
    ) -> R<u32> {
        let mut stack: Vec<(U, bool)> = vec![(root, false)];
        let mut chain: Vec<U> = Vec::new();
        while let Some((a, post)) = stack.pop() {
            if seen.contains_key(&a) {
                continue;
            }
            if !post {
                let mut cur = a;
                chain.clear();
                loop {
                    if seen.contains_key(&cur) {
                        let mut v = seen[&cur];
                        for &node_id in chain.iter().rev() {
                            v += 1;
                            seen.insert(node_id, v);
                        }
                        break;
                    }
                    match self.nodes[cur as usize] {
                        KLevel::Succ(x) => {
                            chain.push(cur);
                            cur = x;
                        }
                        KLevel::Zero => {
                            seen.insert(cur, 0);
                            let mut v = 0;
                            for &node_id in chain.iter().rev() {
                                v += 1;
                                seen.insert(node_id, v);
                            }
                            break;
                        }
                        KLevel::Param(n) => {
                            let mut v = u32::from(known.contains(&(n, true)))
                                + if high == Some(n) { HIGH_VALUE } else { 0 };
                            seen.insert(cur, v);
                            for &node_id in chain.iter().rev() {
                                v += 1;
                                seen.insert(node_id, v);
                            }
                            break;
                        }
                        KLevel::Max(x, y) | KLevel::IMax(x, y) => {
                            for &node_id in &chain {
                                stack.push((node_id, true));
                            }
                            stack.push((cur, true));
                            if !seen.contains_key(&y) {
                                stack.push((y, false));
                            }
                            if !seen.contains_key(&x) {
                                stack.push((x, false));
                            }
                            break;
                        }
                    }
                }
            } else {
                let v = match self.nodes[a as usize] {
                    KLevel::Zero => 0,
                    KLevel::Param(n) => {
                        u32::from(known.contains(&(n, true)))
                            + if high == Some(n) { HIGH_VALUE } else { 0 }
                    }
                    KLevel::Succ(x) => seen[&x] + 1,
                    KLevel::Max(x, y) => seen[&x].max(seen[&y]),
                    KLevel::IMax(x, y) => {
                        let r = seen[&y];
                        if r == 0 {
                            0
                        } else {
                            r.max(seen[&x])
                        }
                    }
                };
                seen.insert(a, v);
            }
        }
        Ok(seen[&root])
    }

    fn positive(
        &self,
        root: U,
        known: &[(Name, bool)],
        seen: &mut Map<U, PosState>,
        stack: &mut Vec<(U, bool)>,
        imax_chain: &mut Vec<U>,
    ) -> R<PosState> {
        // Fast inline leaf/nonzero check before touching `seen` HashMap.
        if root == 0 {
            return Ok(PosState::Zero);
        }
        if self.nonzero(root) {
            return Ok(PosState::Positive);
        }
        if let Some(&st) = seen.get(&root) {
            return Ok(st);
        }
        if let KLevel::Param(n) = self.nodes[root as usize] {
            return Ok(match known.iter().find(|x| x.0 == n) {
                None => PosState::Undecided(n),
                Some((_, false)) => PosState::Zero,
                Some((_, true)) => PosState::Positive,
            });
        }
        stack.clear();
        stack.push((root, false));
        while let Some((mut a, post)) = stack.pop() {
            if seen.contains_key(&a) {
                continue;
            }
            if !post {
                imax_chain.clear();
                loop {
                    if a == 0 {
                        for &id in imax_chain.iter() {
                            seen.insert(id, PosState::Zero);
                        }
                        seen.insert(0, PosState::Zero);
                        break;
                    }
                    if self.nonzero(a) {
                        for &id in imax_chain.iter() {
                            seen.insert(id, PosState::Positive);
                        }
                        seen.insert(a, PosState::Positive);
                        break;
                    }
                    if let Some(&st) = seen.get(&a) {
                        for &id in imax_chain.iter() {
                            seen.insert(id, st);
                        }
                        break;
                    }
                    match self.nodes[a as usize] {
                        KLevel::Zero => {
                            for &id in imax_chain.iter() {
                                seen.insert(id, PosState::Zero);
                            }
                            seen.insert(a, PosState::Zero);
                            break;
                        }
                        KLevel::Succ(_) => {
                            for &id in imax_chain.iter() {
                                seen.insert(id, PosState::Positive);
                            }
                            seen.insert(a, PosState::Positive);
                            break;
                        }
                        KLevel::Param(n) => {
                            let st = match known.iter().find(|x| x.0 == n) {
                                None => PosState::Undecided(n),
                                Some((_, false)) => PosState::Zero,
                                Some((_, true)) => PosState::Positive,
                            };
                            for &id in imax_chain.iter() {
                                seen.insert(id, st);
                            }
                            seen.insert(a, st);
                            break;
                        }
                        KLevel::IMax(_, y) => {
                            imax_chain.push(a);
                            a = y;
                        }
                        KLevel::Max(x, y) => {
                            for &id in imax_chain.iter() {
                                stack.push((id, true));
                            }
                            stack.push((a, true));
                            if !seen.contains_key(&y) {
                                stack.push((y, false));
                            }
                            if !seen.contains_key(&x) {
                                stack.push((x, false));
                            }
                            break;
                        }
                    }
                }
            } else {
                let r = match self.nodes[a as usize] {
                    KLevel::Zero => PosState::Zero,
                    KLevel::Succ(_) => PosState::Positive,
                    KLevel::Param(n) => match known.iter().find(|x| x.0 == n) {
                        None => PosState::Undecided(n),
                        Some((_, false)) => PosState::Zero,
                        Some((_, true)) => PosState::Positive,
                    },
                    KLevel::IMax(_, y) => seen[&y],
                    KLevel::Max(x, y) => match seen[&x] {
                        PosState::Positive => PosState::Positive,
                        PosState::Zero => seen[&y],
                        PosState::Undecided(nx) => match seen[&y] {
                            PosState::Positive => PosState::Positive,
                            PosState::Zero => PosState::Undecided(nx),
                            PosState::Undecided(ny) => PosState::Undecided(nx.max(ny)),
                        },
                    },
                };
                seen.insert(a, r);
            }
        }
        Ok(seen[&root])
    }

    fn flatten(
        &self,
        root: U,
        root_add: u32,
        known: &[(Name, bool)],
        out: &mut Form,
        need: &mut Option<Name>,
        scratch: &mut DecideScratch,
    ) -> R<()> {
        let mut inline_seen = [(0u32, 0u32); 16];
        let mut inline_len = 0usize;
        let mut using_map = false;
        let mut pos_ready = false;

        let mut stack = std::mem::take(&mut scratch.flat_stack);
        stack.clear();
        let mut a = root;
        let mut add = root_add;
        let res = 'outer: loop {
            loop {
                match self.nodes[a as usize] {
                    KLevel::Zero => {
                        out.min = out.min.max(add);
                        break;
                    }
                    KLevel::Param(n) => {
                        match known.iter().find(|x| x.0 == n) {
                            Some((_, false)) => out.min = out.min.max(add),
                            k => {
                                let off = add + u32::from(k.is_some());
                                out.args.push((n, off));
                                out.min = out.min.max(off);
                            }
                        }
                        break;
                    }
                    KLevel::Succ(x) => {
                        a = x;
                        add += 1;
                    }
                    KLevel::Max(x, y) => {
                        if using_map {
                            if scratch.seen.get(&a).is_some_and(|&n| n >= add) {
                                break;
                            }
                            scratch.seen.insert(a, add);
                        } else {
                            let mut found = false;
                            let mut skip = false;
                            for entry in &mut inline_seen[..inline_len] {
                                if entry.0 == a {
                                    found = true;
                                    if entry.1 >= add {
                                        skip = true;
                                    } else {
                                        entry.1 = add;
                                    }
                                    break;
                                }
                            }
                            if skip {
                                break;
                            }
                            if !found {
                                if inline_len < 16 {
                                    inline_seen[inline_len] = (a, add);
                                    inline_len += 1;
                                } else {
                                    scratch.seen.clear();
                                    for &(k, v) in &inline_seen {
                                        scratch.seen.insert(k, v);
                                    }
                                    scratch.seen.insert(a, add);
                                    using_map = true;
                                }
                            }
                        }
                        stack.push((y, add));
                        a = x;
                    }
                    KLevel::IMax(x, y) => {
                        if using_map {
                            if scratch.seen.get(&a).is_some_and(|&n| n >= add) {
                                break;
                            }
                            scratch.seen.insert(a, add);
                        } else {
                            let mut found = false;
                            let mut skip = false;
                            for entry in &mut inline_seen[..inline_len] {
                                if entry.0 == a {
                                    found = true;
                                    if entry.1 >= add {
                                        skip = true;
                                    } else {
                                        entry.1 = add;
                                    }
                                    break;
                                }
                            }
                            if skip {
                                break;
                            }
                            if !found {
                                if inline_len < 16 {
                                    inline_seen[inline_len] = (a, add);
                                    inline_len += 1;
                                } else {
                                    scratch.seen.clear();
                                    for &(k, v) in &inline_seen {
                                        scratch.seen.insert(k, v);
                                    }
                                    scratch.seen.insert(a, add);
                                    using_map = true;
                                }
                            }
                        }
                        if !pos_ready {
                            scratch.pos_seen.clear();
                            pos_ready = true;
                        }
                        let st = match self.positive(
                            y,
                            known,
                            &mut scratch.pos_seen,
                            &mut scratch.pos_stack,
                            &mut scratch.pos_chain,
                        ) {
                            Ok(st) => st,
                            Err(err) => break 'outer Err(err),
                        };
                        match st {
                            PosState::Positive => {
                                stack.push((y, add));
                                a = x;
                            }
                            PosState::Undecided(guard) => {
                                *need = Some(guard);
                                break 'outer Ok(());
                            }
                            PosState::Zero => {
                                out.min = out.min.max(add);
                                break;
                            }
                        }
                    }
                }
            }
            if let Some((na, nadd)) = stack.pop() {
                a = na;
                add = nadd;
            } else {
                break Ok(());
            }
        };
        stack.clear();
        scratch.flat_stack = stack;
        res
    }
}

const SRC_LEVEL_EVAL_STEP_CAP: usize = 65_536;

/// Bounded iterative evaluator for a source `LevelNode` DAG into a fresh `Levels` pool.
/// Returns `None` on out-of-bounds indices, cycles, undeclared level parameters (when not in
/// `allowed_params`), or DAGs exceeding `SRC_LEVEL_EVAL_STEP_CAP` visits.
#[cold]
#[inline(never)]
fn eval_src_level_in_scratch(
    levels: &[LevelNode],
    allowed_params: &[Name],
    root: u32,
    scratch: &mut Levels,
) -> Option<U> {
    if (root as usize) >= levels.len() {
        return None;
    }
    let mut vals: Map<u32, U> = Map::default();
    let mut visiting: rustc_hash::FxHashSet<u32> = rustc_hash::FxHashSet::default();
    let mut stack: Vec<(u32, bool)> = vec![(root, false)];
    let mut steps = 0usize;
    while let Some((cur, post)) = stack.pop() {
        steps += 1;
        if steps > SRC_LEVEL_EVAL_STEP_CAP {
            return None;
        }
        if vals.contains_key(&cur) {
            continue;
        }
        let node = *levels.get(cur as usize)?;
        if !post {
            if !visiting.insert(cur) {
                return None;
            }
            match node {
                LevelNode::Zero => {
                    visiting.remove(&cur);
                    vals.insert(cur, 0);
                }
                LevelNode::Param(nm) => {
                    if !allowed_params.contains(&nm.0) {
                        return None;
                    }
                    visiting.remove(&cur);
                    let u = scratch.param(nm.0);
                    vals.insert(cur, u);
                }
                LevelNode::Succ(a) => {
                    stack.push((cur, true));
                    stack.push((a.0, false));
                }
                LevelNode::Max(a, b) | LevelNode::IMax(a, b) => {
                    stack.push((cur, true));
                    stack.push((b.0, false));
                    stack.push((a.0, false));
                }
            }
        } else {
            visiting.remove(&cur);
            let u = match node {
                LevelNode::Succ(a) => scratch.succ(*vals.get(&a.0)?),
                LevelNode::Max(a, b) => scratch.max(*vals.get(&a.0)?, *vals.get(&b.0)?),
                LevelNode::IMax(a, b) => scratch.imax(*vals.get(&a.0)?, *vals.get(&b.0)?),
                LevelNode::Zero | LevelNode::Param(_) => unreachable!(),
            };
            vals.insert(cur, u);
        }
    }
    vals.get(&root).copied()
}

/// True iff source universe level `l` is semantically equal (under Ring 0 `Levels::eq`)
/// to constant level `expected` (`0` = `Prop`, `1` = `Type 0`, ...) over `allowed_params`.
#[inline]
pub(crate) fn src_level_eq_const(
    levels: &[LevelNode],
    allowed_params: &[Name],
    l: u32,
    expected: u32,
) -> bool {
    match (expected, levels.get(l as usize).copied()) {
        (0, Some(LevelNode::Zero)) => return true,
        (0, Some(LevelNode::Succ(_) | LevelNode::Param(_)) | None) => return false,
        (1, Some(LevelNode::Succ(inner)))
            if matches!(levels.get(inner.0 as usize), Some(LevelNode::Zero)) =>
        {
            return true;
        }
        (1, Some(LevelNode::Zero | LevelNode::Param(_)) | None) => return false,
        (_, None) => return false,
        _ => {}
    }
    src_level_eq_const_slow(levels, allowed_params, l, expected)
}

#[cold]
#[inline(never)]
fn src_level_eq_const_slow(
    levels: &[LevelNode],
    allowed_params: &[Name],
    l: u32,
    expected: u32,
) -> bool {
    let mut scratch = Levels::new();
    let Some(lv) = eval_src_level_in_scratch(levels, allowed_params, l, &mut scratch) else {
        return false;
    };
    let mut target = 0u32;
    for _ in 0..expected {
        target = scratch.succ(target);
    }
    scratch.eq(lv, target).unwrap_or(false)
}

/// True iff source universe level `l` is semantically equal (under Ring 0 `Levels::eq`)
/// to `Param(param_name) + offset` over `allowed_params`.
#[cfg_attr(not(feature = "prim-cert"), allow(dead_code))]
#[inline]
pub(crate) fn src_level_eq_param_plus(
    levels: &[LevelNode],
    allowed_params: &[Name],
    l: u32,
    param_name: Name,
    offset: u32,
) -> bool {
    match (offset, levels.get(l as usize).copied()) {
        (0, Some(LevelNode::Param(p))) if p.0 == param_name => {
            return allowed_params.contains(&param_name);
        }
        (1, Some(LevelNode::Succ(inner)))
            if matches!(
                levels.get(inner.0 as usize),
                Some(LevelNode::Param(p)) if p.0 == param_name
            ) =>
        {
            return allowed_params.contains(&param_name);
        }
        (_, Some(LevelNode::Zero) | None) => return false,
        _ => {}
    }
    src_level_eq_param_plus_slow(levels, allowed_params, l, param_name, offset)
}

#[cfg_attr(not(feature = "prim-cert"), allow(dead_code))]
#[cold]
#[inline(never)]
fn src_level_eq_param_plus_slow(
    levels: &[LevelNode],
    allowed_params: &[Name],
    l: u32,
    param_name: Name,
    offset: u32,
) -> bool {
    if !allowed_params.contains(&param_name) {
        return false;
    }
    let mut scratch = Levels::new();
    let Some(lv) = eval_src_level_in_scratch(levels, allowed_params, l, &mut scratch) else {
        return false;
    };
    let mut target = scratch.param(param_name);
    for _ in 0..offset {
        target = scratch.succ(target);
    }
    scratch.eq(lv, target).unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_imax_guards_avoid_cartesian_blowup() {
        let mut l = Levels::new();
        let (mut a, mut b, mut c) = (0, 0, 0);
        for i in 0..20u32 {
            let x = l.param(3 * i + 1);
            let y = l.param(3 * i + 2);
            let z = l.param(3 * i + 3);
            let yz = l.max(y, z);
            let u = l.imax(x, yz);
            let xy = l.imax(x, y);
            let xz = l.imax(x, z);
            let v = l.max(xy, xz);
            a = l.max(a, u);
            b = l.max(b, v);
            c = l.max(c, if i == 19 { xy } else { v });
        }
        assert!(l.eq(a, b).unwrap());
        assert!(!l.eq(a, c).unwrap());
    }

    #[test]
    fn leq_matches_concrete_grid_assignments() {
        let mut l = Levels::new();
        let a = l.param(1);
        let b = l.param(2);
        let c = l.param(3);
        let grid = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 64];
        let mut rows = vec![Vec::new(); 4];
        for x in grid {
            for y in grid {
                for z in grid {
                    for (r, v) in rows.iter_mut().zip([0, x, y, z]) {
                        r.push(v);
                    }
                }
            }
        }
        let mut levels: Vec<(U, Vec<u32>)> = [0, a, b, c].into_iter().zip(rows).collect();
        let mut seed = 1u32;
        let mut pick = |n: usize| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed as usize) >> 8) % n
        };
        for _ in 0..6 {
            let n = levels.len();
            for _ in 0..16 {
                let (x, v) = &levels[pick(n)];
                let (y, w) = &levels[pick(n)];
                let pair = match pick(4) {
                    0 => (l.succ(*x), v.iter().map(|a| a + 1).collect()),
                    1 => (
                        l.max(*x, *y),
                        v.iter().zip(w).map(|(&a, &b)| a.max(b)).collect(),
                    ),
                    _ => (
                        l.imax(*x, *y),
                        v.iter()
                            .zip(w)
                            .map(|(&a, &b)| if b == 0 { 0 } else { a.max(b) })
                            .collect(),
                    ),
                };
                levels.push(pair);
            }
        }
        for (a, x) in &levels {
            for (b, y) in &levels {
                let expected = x.iter().zip(y).all(|(a, b)| a <= b);
                assert_eq!(l.leq(*a, *b).unwrap(), expected);
            }
        }
    }

    #[test]
    fn v8_positional_params_succ_of_and_shared_max_rhs_invariants() {
        let mut l = Levels::new();
        // #521: `succ(0) == 1` and repeated `succ(u)` match both within and beyond `SUCC_FAST_CAP`.
        assert_eq!(l.succ(0), 1);
        let p1 = l.param(1);
        let s_p1 = l.succ(p1);
        assert_eq!(l.succ(p1), s_p1);
        assert!(l.nonzero(s_p1));

        // #500: `positional_params` matches manual `[param(1)..=param(n)]` for 0, 1..=17 and
        // resets cleanly across `Levels::clear()`.
        assert_eq!(l.positional_params(0), 0);
        for n in [1usize, 2, 8, 9, 16, 17] {
            let cached_a = l.positional_params(n);
            let cached_b = l.positional_params(n);
            assert_eq!(cached_a, cached_b);
            let got = l.lists.get(cached_a).to_vec();
            let expected: Vec<U> = (1..=n).map(|i| l.param(i as u32)).collect();
            assert_eq!(got, expected);
        }

        // #488: wide Max LHS against Max/IMax RHS matches leaf-by-leaf comparison.
        let u = l.param(10);
        let v = l.param(11);
        let w = l.param(12);
        let su = l.succ(u);
        let sv = l.succ(v);
        let sw = l.succ(w);
        let ssu = l.succ(su);
        let rhs_vw = l.max(sv, sw);
        let rhs_max = l.max(su, rhs_vw);
        let lhs_w1 = l.max(w, 1);
        let lhs_vw1 = l.max(v, lhs_w1);
        let lhs_ok = l.max(u, lhs_vw1);
        let lhs_bad = l.max(lhs_ok, ssu);
        assert!(l.leq(lhs_ok, rhs_max).unwrap());
        assert!(!l.leq(lhs_bad, rhs_max).unwrap());

        // Clear invalidates both `succ_of` and `pos_params` without leaking stale IDs.
        let old_p1 = l.param(99);
        let _ = l.succ(old_p1);
        l.clear();
        assert_eq!(l.succ(0), 1);
        let after_2 = l.positional_params(2);
        let got_after = l.lists.get(after_2).to_vec();
        let exp_after = vec![l.param(1), l.param(2)];
        assert_eq!(got_after, exp_after);
    }

    #[test]
    fn v12_trim_memo_caches_and_param_perm_cache_duplicate_param_safety() {
        use crate::arena::intern::GlobalArena;
        use crate::types::{LevelNode, NameId};
        use crate::{CheckPolicy, OwnedProgram};

        let mut a2 = GlobalArena::new();
        let nu2 = a2.intern_name_str(NameId::ANONYMOUS, "u");
        let nv2 = a2.intern_name_str(NameId::ANONYMOUS, "v");
        let nw2 = a2.intern_name_str(NameId::ANONYMOUS, "w");
        let nz2 = a2.intern_name_str(NameId::ANONYMOUS, "z");
        let nt2 = a2.intern_name_str(NameId::ANONYMOUS, "t");
        let lu2 = a2.intern_level(LevelNode::Param(nu2));
        let lv2 = a2.intern_level(LevelNode::Param(nv2));
        let lw2 = a2.intern_level(LevelNode::Param(nw2));
        let lz2 = a2.intern_level(LevelNode::Param(nz2));
        let lt2 = a2.intern_level(LevelNode::Param(nt2));
        let lsu2 = a2.intern_level(LevelNode::Succ(lu2));
        let prop2 = a2.intern_sort(crate::types::LevelId::ZERO);

        let d1 = a2.intern_name_str(NameId::ANONYMOUS, "D1");
        let d_dist = a2.intern_name_str(NameId::ANONYMOUS, "D_dist");
        let d3 = a2.intern_name_str(NameId::ANONYMOUS, "D3");
        let d4 = a2.intern_name_str(NameId::ANONYMOUS, "D4");
        let d5 = a2.intern_name_str(NameId::ANONYMOUS, "D5");
        for (nm, ps) in [
            (d1, &[nu2][..]),
            (d_dist, &[nu2, nv2][..]),
            (d3, &[nu2, nv2, nw2][..]),
            (d4, &[nu2, nv2, nw2, nz2][..]),
            (d5, &[nu2, nv2, nw2, nz2, nt2][..]),
        ] {
            a2.push_decl(crate::types::Decl::Axiom {
                name: nm,
                level_params: ps.to_vec().into_boxed_slice(),
                ty: prop2,
                is_unsafe: false,
            });
        }
        let r1_u = a2.intern_const(d1, &[lu2]);
        let r1_v = a2.intern_const(d1, &[lv2]);
        let r1_w = a2.intern_const(d1, &[lw2]);
        let r_id = a2.intern_const(d_dist, &[lu2, lv2]);
        let r_swap = a2.intern_const(d_dist, &[lv2, lu2]);
        let r_dup = a2.intern_const(d_dist, &[lu2, lu2]);
        let r_succ = a2.intern_const(d_dist, &[lsu2, lv2]);
        let r3_id = a2.intern_const(d3, &[lu2, lv2, lw2]);
        let r3_perm = a2.intern_const(d3, &[lw2, lu2, lv2]);
        let r4_id = a2.intern_const(d4, &[lu2, lv2, lw2, lz2]);
        let r4_perm = a2.intern_const(d4, &[lz2, lw2, lv2, lu2]);
        let r5_id = a2.intern_const(d5, &[lu2, lv2, lw2, lz2, lt2]);
        let r5_perm = a2.intern_const(d5, &[lt2, lu2, lv2, lw2, lz2]);

        let mut owned2 = OwnedProgram::from_arena(&a2, CheckPolicy::StrictArena, 1).unwrap();
        // Synthesize duplicate declared parameter list `[u, u]` directly in `owned2.lists`
        // (normally rejected by `from_arena`) to verify `classify_param_perm` soundness guard.
        let params_dup = owned2.decl_lists_mut().intern(&[nu2.0, nu2.0]);
        let p2 = owned2.view(&a2);
        let params1 = p2.get(d1.0).unwrap().params;
        let params_dist = p2.get(d_dist.0).unwrap().params;
        let params3 = p2.get(d3.0).unwrap().params;
        let params4 = p2.get(d4.0).unwrap().params;
        let params5 = p2.get(d5.0).unwrap().params;

        let xs1_u = p2.expr(r1_u.0).b();
        let xs1_v = p2.expr(r1_v.0).b();
        let xs1_w = p2.expr(r1_w.0).b();
        let xs_id = p2.expr(r_id.0).b();
        let xs_swap = p2.expr(r_swap.0).b();
        let xs_dup = p2.expr(r_dup.0).b();
        let xs_succ = p2.expr(r_succ.0).b();
        let xs3_id = p2.expr(r3_id.0).b();
        let xs3_perm = p2.expr(r3_perm.0).b();
        let xs4_id = p2.expr(r4_id.0).b();
        let xs4_perm = p2.expr(r4_perm.0).b();
        let xs5_id = p2.expr(r5_id.0).b();
        let xs5_perm = p2.expr(r5_perm.0).b();

        let mut lvls = Levels::new();
        let k1 = lvls.param(100);
        let k2 = lvls.param(200);
        let k3 = lvls.param(300);
        let k4 = lvls.param(400);
        let k5 = lvls.param(500);
        let us1 = lvls.intern_singleton(k1);
        let us2 = lvls.intern_pair(k1, k2);
        let us3 = lvls.intern_list(&[k1, k2, k3]);
        let us4 = lvls.intern_list(&[k1, k2, k3, k4]);
        let us5 = lvls.intern_list(&[k1, k2, k3, k4, k5]);
        let sub1 = lvls.bind(params1, us1);
        let sub_dist = lvls.bind(params_dist, us2);
        let sub_dup = lvls.bind(params_dup, us2);
        let sub3 = lvls.bind(params3, us3);
        let sub4 = lvls.bind(params4, us4);
        let sub5 = lvls.bind(params5, us5);

        // 1. Arity 1: identity `[u] -> [k1]` and projection from 2-param `[u, v] -> [v] = [k2]`.
        assert_eq!(lvls.apply(&p2, xs1_u, sub1).unwrap(), us1);
        assert_eq!(lvls.apply(&p2, xs1_u, sub1).unwrap(), us1);
        let us_k2 = lvls.intern_singleton(k2);
        assert_eq!(lvls.apply(&p2, xs1_v, sub_dist).unwrap(), us_k2);
        assert_eq!(lvls.apply(&p2, xs1_v, sub_dist).unwrap(), us_k2);

        // 2. Arity 2: identity `[u, v]`, swap `[v, u]`, repeated arg `[u, u]`, and
        //    duplicate declared params `params = [u, u]` (must NOT classify `[u, u]` as identity!).
        assert_eq!(lvls.apply(&p2, xs_id, sub_dist).unwrap(), us2);
        assert_eq!(lvls.apply(&p2, xs_id, sub_dist).unwrap(), us2);
        let us_swap = lvls.intern_pair(k2, k1);
        let us_k1k1 = lvls.intern_pair(k1, k1);
        assert_eq!(lvls.apply(&p2, xs_swap, sub_dist).unwrap(), us_swap);
        assert_eq!(lvls.apply(&p2, xs_swap, sub_dist).unwrap(), us_swap);
        assert_eq!(lvls.apply(&p2, xs_dup, sub_dist).unwrap(), us_k1k1);
        assert_eq!(lvls.apply(&p2, xs_dup, sub_dist).unwrap(), us_k1k1);
        assert_ne!(
            Levels::classify_param_perm(&p2, params_dup, xs_dup),
            PERM_IDENTITY,
            "duplicate declared params [u, u] must never classify [u, u] as PERM_IDENTITY"
        );
        assert_eq!(lvls.apply(&p2, xs_dup, sub_dup).unwrap(), us_k1k1);
        assert_eq!(lvls.apply(&p2, xs_dup, sub_dup).unwrap(), us_k1k1);

        // 3. Arities 3, 4, and 5+: identity + permutation paths (miss + cache hit).
        let us3_perm = lvls.intern_list(&[k3, k1, k2]);
        assert_eq!(lvls.apply(&p2, xs3_id, sub3).unwrap(), us3);
        assert_eq!(lvls.apply(&p2, xs3_perm, sub3).unwrap(), us3_perm);
        assert_eq!(lvls.apply(&p2, xs3_perm, sub3).unwrap(), us3_perm);

        let us4_perm = lvls.intern_list(&[k4, k3, k2, k1]);
        assert_eq!(lvls.apply(&p2, xs4_id, sub4).unwrap(), us4);
        assert_eq!(lvls.apply(&p2, xs4_perm, sub4).unwrap(), us4_perm);
        assert_eq!(lvls.apply(&p2, xs4_perm, sub4).unwrap(), us4_perm);

        let us5_perm = lvls.intern_list(&[k5, k1, k2, k3, k4]);
        assert_eq!(
            Levels::classify_param_perm(&p2, params5, xs5_id),
            PERM_IDENTITY
        );
        assert_eq!(
            Levels::classify_param_perm(&p2, params5, xs5_perm),
            PERM_GENERAL
        );
        assert_eq!(lvls.apply(&p2, xs5_id, sub5).unwrap(), us5);
        assert_eq!(lvls.apply(&p2, xs5_perm, sub5).unwrap(), us5_perm);
        assert_eq!(lvls.apply(&p2, xs5_perm, sub5).unwrap(), us5_perm);

        // 4. Non-param `[succ u, v]` and undeclared level param `[w]` under `[u, v]`.
        let sk1 = lvls.succ(k1);
        let us_succ = lvls.intern_pair(sk1, k2);
        assert_eq!(lvls.apply(&p2, xs_succ, sub_dist).unwrap(), us_succ);
        let err = lvls
            .apply(&p2, xs1_w, sub_dist)
            .expect_err("undeclared level param must fail with UNDECLARED_LEVEL_PARAM");
        assert_eq!(err.into_kernel_error().code, "UNDECLARED_LEVEL_PARAM");

        // 5. `should_clear_on_heap_reset` stays false on normal sizes, trips when `lists`
        //    grows beyond 262,144 spans, and resets cleanly on `clear()`; `trim_memo_caches`
        //    preserves existing `nodes`/`subs`/`lists`.
        assert!(!lvls.should_clear_on_heap_reset());
        let nodes_before = lvls.nodes.len();
        let subs_before = lvls.subs.len();
        let hw_before = lvls.lists_high_water;
        assert!(hw_before > 0);
        lvls.trim_memo_caches();
        assert_eq!(lvls.nodes.len(), nodes_before);
        assert_eq!(lvls.subs.len(), subs_before);
        assert_eq!(lvls.lists_high_water, hw_before);
        assert_eq!(lvls.apply(&p2, xs_swap, sub_dist).unwrap(), us_swap);

        lvls.lists_high_water = 262_144;
        assert!(!lvls.should_clear_on_heap_reset());
        lvls.lists_high_water = 262_145;
        assert!(lvls.should_clear_on_heap_reset());
        lvls.clear();
        assert_eq!(lvls.lists_high_water, 0);
        assert!(!lvls.should_clear_on_heap_reset());
    }

    #[test]
    fn singleton_list_constants_and_fast_accessors_survive_new_and_clear() {
        let mut lvls = Levels::new();
        for _ in 0..2 {
            // `LIST_ZERO1` and `LIST_ONE1` are pre-initialized and canonical without extra interning.
            assert_eq!(lvls.lists.get(Levels::LIST_ZERO1), &[0]);
            assert_eq!(lvls.lists.get(Levels::LIST_ONE1), &[1]);
            assert_eq!(lvls.intern_singleton(0), Levels::LIST_ZERO1);
            assert_eq!(lvls.intern_singleton(1), Levels::LIST_ONE1);
            assert_eq!(lvls.list_elem(Levels::LIST_ZERO1, 0), 0);
            assert_eq!(lvls.list_elem(Levels::LIST_ONE1, 0), 1);
            assert!(lvls.is_singleton_list(Levels::LIST_ZERO1, 0));
            assert!(!lvls.is_singleton_list(Levels::LIST_ZERO1, 1));
            assert!(lvls.is_singleton_list(Levels::LIST_ONE1, 1));
            assert!(!lvls.is_singleton_list(0, 0));

            let u2 = lvls.succ(1);
            let s2 = lvls.intern_singleton(u2);
            let p12 = lvls.intern_pair(1, u2);
            assert_eq!(lvls.list_elem(s2, 0), u2);
            assert_eq!(lvls.list_elem(p12, 0), 1);
            assert_eq!(lvls.list_elem(p12, 1), u2);
            assert!(lvls.is_singleton_list(s2, u2));
            assert!(!lvls.is_singleton_list(p12, 1));
            assert!(!lvls.is_singleton_list(p12, u2));

            lvls.clear();
        }
    }

    #[test]
    fn imax_right_nested_flatten_and_rhs_max_atoms_soundness() {
        let mut lvls = Levels::new();
        let ps: Vec<U> = (1..=48u32).map(|i| lvls.param(i)).collect();

        // 1. Deep right-nested `imax(u0, imax(u1, ... imax(u46, u47)))` flattens canonically
        //    to `imax(max(u0, ..., u46), u47)` without exponential case splitting.
        let mut right_chain = *ps.last().unwrap();
        for &u in ps[..ps.len() - 1].iter().rev() {
            right_chain = lvls.imax(u, right_chain);
        }
        let mut max_prefix = ps[ps.len() - 2];
        for &u in ps[..ps.len() - 2].iter().rev() {
            max_prefix = lvls.max(u, max_prefix);
        }
        let expected_flat = lvls.imax(max_prefix, *ps.last().unwrap());
        assert_eq!(right_chain, expected_flat);
        assert!(lvls.leq(right_chain, expected_flat).unwrap());
        assert!(lvls.leq(expected_flat, right_chain).unwrap());

        // Soundness: dropping the trailing `u47` guard makes it NOT <= `right_chain`
        // (when `u47 = 0`, `right_chain = 0` while `max_prefix` can be nonzero).
        assert!(!lvls.leq(max_prefix, right_chain).unwrap());
        // Adding a fresh parameter `w` on LHS must be rejected.
        let w = lvls.param(999);
        let stronger = lvls.imax(w, right_chain);
        assert!(!lvls.leq(stronger, right_chain).unwrap());
        assert!(lvls.leq(right_chain, stronger).unwrap());

        // 2. Large `Max` tree with mixed `Succ` offsets exercises `rhs_max_atoms` fast path.
        let mut rhs = lvls.succ(ps[0]);
        for (idx, &u) in ps.iter().enumerate().skip(1) {
            let mut term = u;
            for _ in 0..(idx % 4) {
                term = lvls.succ(term);
            }
            rhs = lvls.max(rhs, term);
        }
        let mut lhs_ok = ps[0];
        for (idx, &u) in ps.iter().enumerate().rev() {
            let mut term = u;
            for _ in 0..(idx % 4) {
                term = lvls.succ(term);
            }
            lhs_ok = lvls.max(lhs_ok, term);
        }
        assert!(lvls.leq(lhs_ok, rhs).unwrap());

        // Exceeding RHS `Succ` offset by +1 on one atom must be rejected.
        let mut too_high = ps[3];
        for _ in 0..4 {
            too_high = lvls.succ(too_high);
        }
        let lhs_bad = lvls.max(lhs_ok, too_high);
        assert!(!lvls.leq(lhs_bad, rhs).unwrap());

        // 3. `Levels::clear()` resets oversized `rhs_max_atoms` / `rhs_max_stack`.
        lvls.scratch.rhs_max_atoms.reserve(2_048);
        lvls.scratch.rhs_max_stack.reserve(512);
        lvls.clear();
        assert_eq!(lvls.scratch.rhs_max_atoms.capacity(), 0);
        assert_eq!(lvls.scratch.rhs_max_stack.capacity(), 0);
    }

    #[test]
    fn collect_max_atoms_deduplicates_shared_40_deep_max_dags() {
        // Repro 1: `d_{i+1} = max(max(d_i, w_i), max(d_i, z_i))` for 40 layers (2^40 paths).
        let mut lvls = Levels::new();
        let u = lvls.param(1);
        let v = lvls.param(2);
        let x = lvls.param(3);
        let mut d = lvls.max(u, v);
        for i in 0..40u32 {
            let w = lvls.param(100 + 2 * i);
            let z = lvls.param(101 + 2 * i);
            let l = lvls.max(d, w);
            let r = lvls.max(d, z);
            d = lvls.max(l, r);
        }
        let lhs_false = lvls.max(u, x);
        let lhs_true = lvls.max(u, v);
        assert!(!lvls.leq(lhs_false, d).unwrap());
        assert!(lvls.leq(lhs_true, d).unwrap());

        // Repro 2: 2-param `d_{i+1} = max(d_i, succ(succ(d_i)))` for 40 layers (increasing offsets).
        let mut lvls2 = Levels::new();
        let u2 = lvls2.param(1);
        let v2 = lvls2.param(2);
        let x2 = lvls2.param(3);
        let mut d2 = lvls2.max(u2, v2);
        for _ in 0..40 {
            let s1 = lvls2.succ(d2);
            let s2 = lvls2.succ(s1);
            d2 = lvls2.max(d2, s2);
        }
        let lhs2_false = lvls2.max(u2, x2);
        assert!(!lvls2.leq(lhs2_false, d2).unwrap());
        let mut u2_plus_80 = u2;
        for _ in 0..80 {
            u2_plus_80 = lvls2.succ(u2_plus_80);
        }
        let lhs2_true = lvls2.max(u2_plus_80, v2);
        assert!(lvls2.leq(lhs2_true, d2).unwrap());
        let u2_plus_81 = lvls2.succ(u2_plus_80);
        let lhs2_too_high = lvls2.max(u2_plus_81, v2);
        assert!(!lvls2.leq(lhs2_too_high, d2).unwrap());
    }

    #[test]
    fn issue589_level_instantiate_and_apply_valid_arity_accepts() {
        use crate::arena::intern::GlobalArena;
        use crate::types::{Decl, LevelId, LevelNode, NameId};
        use crate::{CheckPolicy, OwnedProgram};

        let mut a = GlobalArena::new();
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = a.intern_level(LevelNode::Param(u));
        let lv = a.intern_level(LevelNode::Param(v));
        let prop = a.intern_sort(LevelId::ZERO);
        let d2 = a.intern_name_str(NameId::ANONYMOUS, "D2");
        a.push_decl(Decl::Axiom {
            name: d2,
            level_params: Box::new([u, v]),
            ty: prop,
            is_unsafe: false,
        });
        let c_id = a.intern_const(d2, &[lu, lv]);
        let c_swap = a.intern_const(d2, &[lv, lu]);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let params2 = p.get(d2.0).unwrap().params;
        let xs_id = p.expr(c_id.0).b();
        let xs_swap = p.expr(c_swap.0).b();

        let mut lvls = Levels::new();
        let k1 = lvls.param(10);
        let k2 = lvls.param(20);
        let us2 = lvls.intern_pair(k1, k2);
        let sub = lvls.bind(params2, us2);
        assert_eq!(lvls.instantiate(&p, lv.0, sub).unwrap(), k2);
        assert_eq!(lvls.apply(&p, xs_id, sub).unwrap(), us2);
        let sw = lvls.apply(&p, xs_swap, sub).unwrap();
        assert_eq!(lvls.lists.get(sw), &[k2, k1]);
    }

    #[test]
    fn issue589_level_instantiate_and_apply_reject_arity_mismatch_without_panic() {
        use crate::arena::intern::GlobalArena;
        use crate::types::{Decl, LevelId, LevelNode, NameId};
        use crate::{CheckPolicy, OwnedProgram};

        let mut a = GlobalArena::new();
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = a.intern_level(LevelNode::Param(u));
        let lv = a.intern_level(LevelNode::Param(v));
        // Build a deep level `Succ^(NATIVE_DEPTH_LIMIT + 8)(v)` to also hit `instantiate_iter`.
        let mut deep_v = lv;
        for _ in 0..(NATIVE_DEPTH_LIMIT + 8) {
            deep_v = a.intern_level(LevelNode::Succ(deep_v));
        }
        let prop = a.intern_sort(LevelId::ZERO);
        let d2 = a.intern_name_str(NameId::ANONYMOUS, "D2");
        a.push_decl(Decl::Axiom {
            name: d2,
            level_params: Box::new([u, v]),
            ty: prop,
            is_unsafe: false,
        });
        let c_id = a.intern_const(d2, &[lu, lv]);
        let c_p1 = a.intern_const(d2, &[lv]);
        let c_p2 = a.intern_const(d2, &[lv, lu]);
        let c_p3 = a.intern_const(d2, &[lu, lv, lu]);
        let c_p4 = a.intern_const(d2, &[lu, lu, lu, lv]);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let params2 = p.get(d2.0).unwrap().params;

        let mut lvls = Levels::new();
        let k1 = lvls.param(10);
        let us1 = lvls.intern_singleton(k1);
        let us3 = lvls.intern_list(&[k1, k1, k1]);
        let sub_empty = lvls.bind(params2, 0);
        let sub_short = lvls.bind(params2, us1);
        let sub_long = lvls.bind(params2, us3);

        for (label, res) in [
            (
                "instantiate_inner_empty",
                lvls.instantiate(&p, lu.0, sub_empty),
            ),
            (
                "instantiate_inner_short",
                lvls.instantiate(&p, lv.0, sub_short),
            ),
            (
                "instantiate_iter_short",
                lvls.instantiate(&p, deep_v.0, sub_short),
            ),
        ] {
            let err = res
                .expect_err(&format!("{label} must fail with LEVEL_ARITY"))
                .into_kernel_error();
            assert_eq!(err.code, "LEVEL_ARITY", "{label}: {err:?}");
        }
        for (label, c, sub) in [
            ("apply_id_short", c_id, sub_short),
            ("apply_id_long", c_id, sub_long),
            ("apply_perm1_short", c_p1, sub_short),
            ("apply_perm2_short", c_p2, sub_short),
            ("apply_perm3_short", c_p3, sub_short),
            ("apply_perm4_short", c_p4, sub_short),
        ] {
            let xs = p.expr(c.0).b();
            let err = lvls
                .apply(&p, xs, sub)
                .expect_err(&format!("{label} must fail with LEVEL_ARITY"))
                .into_kernel_error();
            assert_eq!(err.code, "LEVEL_ARITY", "{label}: {err:?}");
        }
    }

    #[test]
    fn issue596_src_level_eq_const_and_param_plus_semantics() {
        use crate::types::LevelId;

        let u_name: Name = 10;
        let v_name: Name = 11;
        // Build level DAG:
        // 0: Zero
        // 1: Succ(0) = 1
        // 2: Succ(1) = 2
        // 3: Param(u)
        // 4: Param(v)
        // 5: Max(1, 0)         == 1
        // 6: Max(0, 1)         == 1
        // 7: Max(1, 1)         == 1
        // 8: IMax(0, 1)        == 1
        // 9: IMax(1, 1)        == 1
        // 10: Max(0, 0)        == 0
        // 11: Succ(Max(0, 0))  == 1
        // 12: IMax(u, 0)       == 0
        // 13: Succ(IMax(u, 0)) == 1 (only when u is declared)
        // 14: Max(u, 1)        != 1
        // 15: IMax(u, 1)       == Max(u, 1) != 1 (for u >= 2)
        // 16: IMax(1, u)       != 1 (0 when u = 0, 2 when u = 2)
        // 17: Max(1, 2)        == 2 != 1
        // 18: Succ(u)          == u + 1
        // 19: Max(Succ(u), 0)  == u + 1
        // 20: Max(Succ(u), 1)  == u + 1
        // 21: IMax(u, Succ(u)) == u + 1
        // 22: Max(Succ(u), v)  != u + 1
        // 23: IMax(0, u)       == u != 0
        // 24: IMax(1, 0)       == 0
        let levels = vec![
            LevelNode::Zero,                                // 0
            LevelNode::Succ(LevelId(0)),                    // 1
            LevelNode::Succ(LevelId(1)),                    // 2
            LevelNode::Param(crate::types::NameId(u_name)), // 3
            LevelNode::Param(crate::types::NameId(v_name)), // 4
            LevelNode::Max(LevelId(1), LevelId(0)),         // 5
            LevelNode::Max(LevelId(0), LevelId(1)),         // 6
            LevelNode::Max(LevelId(1), LevelId(1)),         // 7
            LevelNode::IMax(LevelId(0), LevelId(1)),        // 8
            LevelNode::IMax(LevelId(1), LevelId(1)),        // 9
            LevelNode::Max(LevelId(0), LevelId(0)),         // 10
            LevelNode::Succ(LevelId(10)),                   // 11
            LevelNode::IMax(LevelId(3), LevelId(0)),        // 12
            LevelNode::Succ(LevelId(12)),                   // 13
            LevelNode::Max(LevelId(3), LevelId(1)),         // 14
            LevelNode::IMax(LevelId(3), LevelId(1)),        // 15
            LevelNode::IMax(LevelId(1), LevelId(3)),        // 16
            LevelNode::Max(LevelId(1), LevelId(2)),         // 17
            LevelNode::Succ(LevelId(3)),                    // 18
            LevelNode::Max(LevelId(18), LevelId(0)),        // 19
            LevelNode::Max(LevelId(18), LevelId(1)),        // 20
            LevelNode::IMax(LevelId(3), LevelId(18)),       // 21
            LevelNode::Max(LevelId(18), LevelId(4)),        // 22
            LevelNode::IMax(LevelId(0), LevelId(3)),        // 23
            LevelNode::IMax(LevelId(1), LevelId(0)),        // 24
        ];

        // Type 0 (Level 1) positive closed forms:
        for id in [1u32, 5, 6, 7, 8, 9, 11] {
            assert!(
                src_level_eq_const(&levels, &[], id, 1),
                "level id {id} must semantically equal Type 0 (Sort 1)"
            );
        }
        // `succ (imax u 0)` equals 1 ONLY when `u` is in `allowed_params`:
        assert!(!src_level_eq_const(&levels, &[], 13, 1));
        assert!(src_level_eq_const(&levels, &[u_name], 13, 1));

        // Non-Type-0 forms must NEVER falsely match Level 1:
        for id in [0u32, 2, 3, 4, 10, 12, 14, 15, 16, 17, 18, 23, 24, 999] {
            assert!(
                !src_level_eq_const(&levels, &[], id, 1),
                "level id {id} must NOT equal Sort 1 (closed)"
            );
            assert!(
                !src_level_eq_const(&levels, &[u_name, v_name], id, 1),
                "level id {id} must NOT equal Sort 1 (with params u, v)"
            );
        }

        // Prop (Level 0) semantics:
        for id in [0u32, 10, 24] {
            assert!(src_level_eq_const(&levels, &[], id, 0));
        }
        assert!(!src_level_eq_const(&levels, &[], 12, 0));
        assert!(src_level_eq_const(&levels, &[u_name], 12, 0));
        for id in [1u32, 2, 3, 5, 14, 15, 23] {
            assert!(!src_level_eq_const(&levels, &[u_name], id, 0));
        }

        // `Type u` (`Param(u) + 1`) semantics:
        for id in [18u32, 19, 20, 21] {
            assert!(src_level_eq_param_plus(&levels, &[u_name], id, u_name, 1));
            assert!(!src_level_eq_param_plus(&levels, &[], id, u_name, 1));
        }
        for id in [0u32, 1, 3, 4, 5, 14, 15, 22] {
            assert!(!src_level_eq_param_plus(
                &levels,
                &[u_name, v_name],
                id,
                u_name,
                1
            ));
        }

        // Cyclic malformed level table must return false without hanging or overflowing stack.
        let cyclic = vec![LevelNode::Zero, LevelNode::Max(LevelId(1), LevelId(0))];
        assert!(!src_level_eq_const(&cyclic, &[], 1, 1));
    }

    #[test]
    fn max_normalizes_common_succ_and_one_with_nonzero_soundly() {
        let mut lvls = Levels::new();
        let u = lvls.param(1);
        let v = lvls.param(2);
        let su = lvls.succ(u);
        let sv = lvls.succ(v);
        let ssu = lvls.succ(su);
        let ssv = lvls.succ(sv);

        // `max(Succ(u), Succ(v))` canonically interns to the exact same ID as `Succ(max(u, v))`.
        let m_uv = lvls.max(u, v);
        let s_m_uv = lvls.succ(m_uv);
        assert_eq!(lvls.max(su, sv), s_m_uv);
        assert_eq!(lvls.max(sv, su), s_m_uv);

        // Multi-layer peel: `max(Succ^2(u), Succ^2(v)) == Succ^2(max(u, v))`.
        let ss_m_uv = lvls.succ(s_m_uv);
        assert_eq!(lvls.max(ssu, ssv), ss_m_uv);

        // `max(1, x) == x` whenever `nonzero(x)` (both direct `Succ` and nonzero `Max`),
        // and `max(2, u + 2) == u + 2`.
        assert_eq!(lvls.max(1, su), su);
        assert_eq!(lvls.max(su, 1), su);
        let nz_max = lvls.max(su, v);
        assert!(lvls.nonzero(nz_max));
        assert_eq!(lvls.max(1, nz_max), nz_max);
        assert_eq!(lvls.max(nz_max, 1), nz_max);
        let c2 = lvls.succ(1);
        assert_eq!(lvls.max(c2, ssu), ssu);
        assert_eq!(lvls.max(ssu, c2), ssu);

        // Soundness: `max(1, u)` must NOT collapse to `u` because `u` may be `0`.
        let m_1_u = lvls.max(1, u);
        assert_ne!(m_1_u, u);
        assert_eq!(lvls.max(u, 1), m_1_u);
        assert!(lvls.nonzero(m_1_u));
        assert!(!lvls.eq(m_1_u, u).unwrap());
        assert!(lvls.leq(u, m_1_u).unwrap());
        assert!(!lvls.leq(m_1_u, u).unwrap());

        // `imax(u, v)` is NOT guaranteed nonzero, so `max(1, imax(u, v)) != imax(u, v)`.
        let im_uv = lvls.imax(u, v);
        assert!(!lvls.nonzero(im_uv));
        let m_1_im = lvls.max(1, im_uv);
        assert_ne!(m_1_im, im_uv);
        assert!(!lvls.eq(m_1_im, im_uv).unwrap());
    }

    #[test]
    fn max_succ_peel_bounded_prevents_quadratic_dag_blowup() {
        let mut lvls = Levels::new();
        let u = lvls.param(1);
        let v = lvls.param(2);

        // 1. Common `Succ` peeling still normalizes `k <= 32` canonically:
        //    `max(Succ^k(u), Succ^k(v)) == Succ^k(max(u, v))`.
        let m_uv = lvls.max(u, v);
        let (mut uk, mut vk, mut mk) = (u, v, m_uv);
        for k in 1..=32u32 {
            uk = lvls.succ(uk);
            vk = lvls.succ(vk);
            mk = lvls.succ(mk);
            if k == 1 || k == 16 || k == 32 {
                assert_eq!(lvls.max(uk, vk), mk, "k={k} must normalize canonically");
            }
        }

        // 2. Simplifications returning `a0`/`b0` allocate ZERO extra nodes, even past `k = 32`.
        let (mut u50, mut v50, mut m50) = (u, v, m_uv);
        let mut c20 = 0u32;
        let mut u20 = u;
        for i in 1..=50u32 {
            u50 = lvls.succ(u50);
            v50 = lvls.succ(v50);
            m50 = lvls.succ(m50);
            if i <= 20 {
                c20 = lvls.succ(c20);
                u20 = lvls.succ(u20);
            }
        }
        let u51 = lvls.succ(u50);
        let c21 = lvls.succ(c20);
        let u21 = lvls.succ(u20);
        let before_zero_alloc = lvls.nodes.len();
        assert_eq!(lvls.max(u50, u50), u50);
        assert_eq!(lvls.max(u50, u51), u51);
        assert_eq!(lvls.max(u51, u50), u51);
        assert_eq!(lvls.max(c20, u20), u20);
        assert_eq!(lvls.max(u20, c20), u20);
        assert_eq!(lvls.max(c21, u21), u21);
        assert_eq!(lvls.max(u21, c21), u21);
        assert_eq!(
            lvls.nodes.len(),
            before_zero_alloc,
            "direct a0/b0 simplifications must allocate zero extra nodes"
        );
        // Past the 32-step peel cap, `max(Succ^50(u), Succ^50(v))` remains semantically equal.
        let m_u50_v50 = lvls.max(u50, v50);
        assert!(lvls.eq(m_u50_v50, m50).unwrap());

        // 3. Adversarial 3N-node DAG (`N = 8,000`):
        //    `a_0 = u, a_{i+1} = Succ(a_i)`; `b_0 = v, b_{i+1} = Succ(b_i)`;
        //    `m_j = Max(a_N, b_j)` for `j = 1..=N`.
        //    Unbounded peeling allocates ~N^2 / 2 = 32,000,000 nodes; capped peeling stays linear.
        let mut dag = Levels::new();
        let du = dag.param(1);
        let dv = dag.param(2);
        const N: usize = 8_000;
        let mut a_cur = du;
        let mut bs = Vec::with_capacity(N + 1);
        bs.push(dv);
        for _ in 0..N {
            a_cur = dag.succ(a_cur);
            let next_b = dag.succ(*bs.last().unwrap());
            bs.push(next_b);
        }
        let a_n = a_cur;
        for &bj in &bs[1..] {
            let _ = dag.max(a_n, bj);
        }
        assert!(
            dag.nodes.len() < 300_000,
            "3N-node Succ-Max DAG blew up to {} nodes (expected < 300_000)",
            dag.nodes.len()
        );
    }
}
