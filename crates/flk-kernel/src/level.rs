//! Worker-local canonical universe level pool and universal decision procedure.
//!
//! Each worker interns normalized universe levels independently of the global
//! arena numbering. `leq(a, b)` decides universal inequality over all free
//! universe parameters, including guarded `IMax` case splits without Cartesian
//! blowup on independent right-hand guards.

use rustc_hash::FxHashMap as Map;

use super::source::{List, Lists, Name, ProgramView};
use super::{V2Error, NATIVE_DEPTH_LIMIT, R};
use crate::types::{KernelError, LevelNode};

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
        s.bind(0, 0); // sub 0 = empty substitution
        s
    }

    /// True when `Levels` intern pools (`nodes`/`subs`) have grown beyond their reusable
    /// warm cap and require a full reset on the next `Heap::clear()`. Oversized memo maps
    /// (`done`/`lists_done`) are trimmed non-destructively by [`Self::trim_memo_caches`].
    #[inline]
    pub(crate) fn should_clear_on_heap_reset(&self) -> bool {
        self.nodes.len() > 262_144 || self.subs.len() > 131_072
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

    #[cfg(test)]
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
        {
            self.scratch = DecideScratch::default();
        } else {
            self.scratch.known.clear();
            self.scratch.left.clear();
            self.scratch.right.clear();
            self.scratch.seen.clear();
            self.scratch.branches = 0;
        }
        self.intern(KLevel::Zero, false); // 0 = Zero
        self.succ(0); // 1 = Succ(Zero)
        self.bind(0, 0); // sub 0 = empty substitution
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
        self.lists.intern(&xs)
    }

    pub fn max(&mut self, a: U, b: U) -> U {
        if a == 0 || a == b {
            return b;
        }
        if b == 0 {
            return a;
        }
        if let KLevel::Succ(x) = self.nodes[a as usize] {
            if x == b {
                return a;
            }
        }
        if let KLevel::Succ(x) = self.nodes[b as usize] {
            if x == a {
                return b;
            }
        }
        let nz = self.nonzero(a) || self.nonzero(b);
        self.intern(KLevel::Max(a.min(b), a.max(b)), nz)
    }

    pub fn imax(&mut self, a: U, b: U) -> U {
        if a == 0 || b == 0 || a == b {
            return b;
        }
        if self.nonzero(b) {
            return self.max(a, b);
        }
        self.intern(KLevel::IMax(a, b), false)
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
        let p_slice = p.lists.get(params);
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
        let mut args = Vec::with_capacity(p.lists.get(params).len());
        for &n in p.lists.get(params) {
            args.push(self.param(n));
        }
        self.lists.intern(&args)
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
                let Some(i) = p.lists.get(xs).iter().position(|&m| m == name.0) else {
                    return Err(V2Error::invalid(
                        "UNDECLARED_LEVEL_PARAM",
                        format!("undeclared universe {}", p.display_name(name.0)),
                    ));
                };
                self.lists.get(vs)[i]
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
                        let Some(i) = p.lists.get(xs).iter().position(|&m| m == name.0) else {
                            return Err(V2Error::invalid(
                                "UNDECLARED_LEVEL_PARAM",
                                format!("undeclared universe {}", p.display_name(name.0)),
                            ));
                        };
                        self.lists.get(vs)[i]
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
                vs
            } else {
                let len = perm >> 28;
                let vs_slice = self.lists.get(vs);
                match len {
                    1 => {
                        let u0 = vs_slice[(perm & 0x7F) as usize];
                        self.lists.intern_singleton(u0)
                    }
                    2 => {
                        let u0 = vs_slice[(perm & 0x7F) as usize];
                        let u1 = vs_slice[((perm >> 7) & 0x7F) as usize];
                        self.lists.intern_pair(u0, u1)
                    }
                    3 => {
                        let buf = [
                            vs_slice[(perm & 0x7F) as usize],
                            vs_slice[((perm >> 7) & 0x7F) as usize],
                            vs_slice[((perm >> 14) & 0x7F) as usize],
                        ];
                        self.lists.intern(&buf)
                    }
                    _ => {
                        let buf = [
                            vs_slice[(perm & 0x7F) as usize],
                            vs_slice[((perm >> 7) & 0x7F) as usize],
                            vs_slice[((perm >> 14) & 0x7F) as usize],
                            vs_slice[((perm >> 21) & 0x7F) as usize],
                        ];
                        self.lists.intern(&buf)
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
                self.lists.intern_singleton(u0)
            }
            &[l0, l1] => {
                let u0 = self.instantiate(p, l0, s)?;
                let u1 = self.instantiate(p, l1, s)?;
                self.lists.intern_pair(u0, u1)
            }
            _ if slice.len() <= 8 => {
                let mut out = [0u32; 8];
                for (i, &l) in slice.iter().enumerate() {
                    out[i] = self.instantiate(p, l, s)?;
                }
                self.lists.intern(&out[..slice.len()])
            }
            _ => {
                let mut vec = Vec::with_capacity(slice.len());
                for &l in slice {
                    vec.push(self.instantiate(p, l, s)?);
                }
                self.lists.intern(&vec)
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
        let lu2 = a2.intern_level(LevelNode::Param(nu2));
        let lv2 = a2.intern_level(LevelNode::Param(nv2));
        let lsu2 = a2.intern_level(LevelNode::Succ(lu2));
        let prop2 = a2.intern_sort(crate::types::LevelId::ZERO);

        let d_dist = a2.intern_name_str(NameId::ANONYMOUS, "D_dist");
        a2.push_decl(crate::types::Decl::Axiom {
            name: d_dist,
            level_params: Box::new([nu2, nv2]),
            ty: prop2,
            is_unsafe: false,
        });
        let r_id = a2.intern_const(d_dist, &[lu2, lv2]);
        let r_swap = a2.intern_const(d_dist, &[lv2, lu2]);
        let r_dup = a2.intern_const(d_dist, &[lu2, lu2]);
        let r_succ = a2.intern_const(d_dist, &[lsu2, lv2]);

        let owned2 = OwnedProgram::from_arena(&a2, CheckPolicy::StrictArena, 1).unwrap();
        let p2 = owned2.view(&a2);
        let params_dist = p2.get(d_dist.0).unwrap().params;
        let xs_id = p2.expr(r_id.0).b();
        let xs_swap = p2.expr(r_swap.0).b();
        let xs_dup = p2.expr(r_dup.0).b();
        let xs_succ = p2.expr(r_succ.0).b();

        let mut lvls = Levels::new();
        let k1 = lvls.param(100);
        let k2 = lvls.param(200);
        let us = lvls.lists.intern(&[k1, k2]);
        let sub_dist = lvls.bind(params_dist, us);

        // 1. Identity fast path `[u, v] -> [k1, k2]`, twice (miss + param_perm_cache hit).
        assert_eq!(lvls.apply(&p2, xs_id, sub_dist).unwrap(), us);
        assert_eq!(lvls.apply(&p2, xs_id, sub_dist).unwrap(), us);

        // 2. Permutation `[v, u] -> [k2, k1]` and repeated arg `[u, u] -> [k1, k1]`
        // (must NOT falsely classify `[u, u]` as `PERM_IDENTITY`!).
        let us_swap = lvls.lists.intern(&[k2, k1]);
        let us_k1k1 = lvls.lists.intern(&[k1, k1]);
        assert_eq!(lvls.apply(&p2, xs_swap, sub_dist).unwrap(), us_swap);
        assert_eq!(lvls.apply(&p2, xs_swap, sub_dist).unwrap(), us_swap);
        assert_eq!(lvls.apply(&p2, xs_dup, sub_dist).unwrap(), us_k1k1);
        assert_eq!(lvls.apply(&p2, xs_dup, sub_dist).unwrap(), us_k1k1);

        // 3. Non-param `[succ u, v]` falls through to general instantiation `[succ k1, k2]`.
        let sk1 = lvls.succ(k1);
        let us_succ = lvls.lists.intern(&[sk1, k2]);
        assert_eq!(lvls.apply(&p2, xs_succ, sub_dist).unwrap(), us_succ);

        // 4. `should_clear_on_heap_reset` is false on normal sizes, and `trim_memo_caches`
        // preserves existing `nodes`/`subs` without invalidating cached `U`/`List` handles.
        assert!(!lvls.should_clear_on_heap_reset());
        let nodes_before = lvls.nodes.len();
        let subs_before = lvls.subs.len();
        lvls.trim_memo_caches();
        assert_eq!(lvls.nodes.len(), nodes_before);
        assert_eq!(lvls.subs.len(), subs_before);
        assert_eq!(lvls.apply(&p2, xs_swap, sub_dist).unwrap(), us_swap);
    }
}
