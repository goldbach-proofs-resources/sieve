//! Tier-1 Global Immutable Arena (Role 1 Exclusive Territory).
//!
//! Provides 16-byte cache-aligned hot expression storage with full structural Hash-Consing
//! for `Name`, `Level`, and `Expr`. Expression Hash-Consing strictly ignores `BinderName`
//! and `BinderInfo` so alpha-equivalent expressions share the exact same `ExprId`.

use crate::types::*;
use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap, FxHashSet, FxHasher};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_arena_id() -> u64 {
    let id = NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed);
    assert!(
        id != 0 && id != u64::MAX,
        "GlobalArena identity counter exhausted"
    );
    id
}

// Re-verify frozen 16-byte cache-line layout invariant.
const _: () = assert!(std::mem::size_of::<ExprHot>() == 16);

/// Compact 16-bit free de Bruijn variable bitmask + open universe-level bit,
/// stored parallel to `GlobalArena::expr_hot`.
///
/// - Bits `0..14`: exact presence of free `BVar(0..14)`.
/// - Bit `14` (`HIGH`): presence of any free `BVar(k)` with `k >= 14` (sticky under binders).
/// - Bit `15` (`OPEN_LEVELS`): expression transitively references a `LevelNode::Param`.
pub mod expr_uses {
    pub const HIGH: u16 = 1 << 14;
    pub const OPEN_LEVELS: u16 = 1 << 15;
    pub const LOW_MASK: u16 = (1 << 14) - 1;
    pub const UNKNOWN: u16 = u16::MAX;

    #[inline(always)]
    pub const fn bvar(idx: u32) -> u16 {
        if idx < 14 {
            1u16 << idx
        } else {
            HIGH
        }
    }

    #[inline(always)]
    pub const fn under_binder(body_uses: u16) -> u16 {
        let high = body_uses & HIGH;
        ((body_uses & LOW_MASK) >> 1) | (high >> 1) | high | (body_uses & OPEN_LEVELS)
    }

    /// Exact `loose_bvar_range` when `uses & HIGH == 0` (all free `BVar` indices `< 14`).
    #[inline(always)]
    pub const fn exact_loose_range(uses: u16) -> u16 {
        let low = uses & LOW_MASK;
        if low == 0 {
            0
        } else {
            16 - (low.leading_zeros() as u16)
        }
    }
}

const EMPTY_SLOT: u32 = u32::MAX;
// Reserve the all-ones index so a packed entry can never equal EMPTY_SLOT.
const PACKED_ID_MASK: u32 = 0x00ff_ffff;
const MAX_GLOBAL_EXPR_ID: usize = 0x8000_0000;
const PROP_FLAGS: u8 = expr_flags::HAS_FVAR | expr_flags::HAS_LEVEL_PARAM;

/// Four bytes per slot: initially a 24-bit index and an 8-bit hash fingerprint.
/// Growing IDs progressively take fingerprint bits, up to a full 32-bit index.
/// Fingerprints only reject candidates;
/// every possible match still uses exact structural equality in the arena.
#[derive(Clone, Debug)]
struct InternTable {
    slots: Vec<u32>,
    len: usize,
    id_mask: u32,
    // Unless EMPTY_SLOT, IDs are exactly dense_start..dense_start + len,
    // each present once. Only consecutive appends and tail removals preserve it.
    dense_start: u32,
}

impl Default for InternTable {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            id_mask: PACKED_ID_MASK,
            dense_start: EMPTY_SLOT,
        }
    }
}

impl InternTable {
    fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::default();
        }
        // Maintain <= 70% load factor.
        let min_slots = (expected_items.saturating_mul(10) / 7)
            .saturating_add(1)
            .max(64);
        let cap = min_slots
            .checked_next_power_of_two()
            .expect("InternTable capacity overflow");
        Self {
            slots: vec![EMPTY_SLOT; cap],
            ..Self::default()
        }
    }

    #[inline]
    fn record_insert(&mut self, id: u32) {
        if self.len == 0 {
            self.dense_start = id;
        } else if id.checked_sub(self.len as u32) != Some(self.dense_start) {
            // A sparse or repeated ID invalidates the range even if a future
            // insertion would make max - min + 1 equal to the entry count.
            self.dense_start = EMPTY_SLOT;
        }
        self.len += 1;
    }

    #[inline]
    fn find(&self, hash: u64, eq: impl FnMut(u32) -> bool) -> Option<u32> {
        self.find_or_slot(hash, eq).ok()
    }

    /// Probe once, returning `Ok(id)` on hit or `Err(empty_slot_idx)` on miss
    /// (`Err(usize::MAX)` when the table is still empty).
    #[inline]
    fn find_or_slot(&self, hash: u64, mut eq: impl FnMut(u32) -> bool) -> Result<u32, usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return Err(usize::MAX);
        }
        let mask = cap - 1;
        let fingerprint_mask = !self.id_mask;
        let fingerprint = ((hash >> 32) as u32) & fingerprint_mask;
        let mut idx = (hash as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                return Err(idx);
            }
            if slot & fingerprint_mask == fingerprint && eq(slot & self.id_mask) {
                return Ok(slot & self.id_mask);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Insert `id` directly into the `empty_idx` returned by `find_or_slot`, avoiding a second
    /// linear probe on the common path when neither `widen_ids` nor `grow` is required.
    #[inline]
    fn insert_at_or_grow(
        &mut self,
        empty_idx: usize,
        hash: u64,
        id: u32,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if id < self.id_mask
            && empty_idx < self.slots.len()
            && (self.len + 1) * 10 < self.slots.len() * 7
        {
            debug_assert_eq!(self.slots[empty_idx], EMPTY_SLOT);
            self.slots[empty_idx] = id | (((hash >> 32) as u32) & !self.id_mask);
            self.record_insert(id);
            return;
        }
        self.insert_unique(hash, id, rehash_fn);
    }

    #[inline]
    fn drop_storage(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn insert_unique(&mut self, hash: u64, id: u32, rehash_fn: impl Fn(u32) -> u64) {
        if id >= self.id_mask {
            self.widen_ids(id);
        }
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            let new_cap = (self.slots.len() * 2).max(64);
            self.grow(new_cap, rehash_fn);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            if self.slots[idx] == EMPTY_SLOT {
                self.slots[idx] = id | (((hash >> 32) as u32) & !self.id_mask);
                self.record_insert(id);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn widen_ids(&mut self, id: u32) {
        // Include an extra index value so an all-ones packed ID can never
        // collide with EMPTY_SLOT, even if its fingerprint is also all ones.
        let new_mask = u32::MAX >> id.saturating_add(1).leading_zeros();
        debug_assert!(new_mask > self.id_mask);
        if self.len != 0 {
            // Keep the original ID and the remaining high fingerprint bits.
            // No arena-node reads or rehashing are needed for this conversion.
            let keep = self.id_mask | !new_mask;
            for slot in &mut self.slots {
                if *slot != EMPTY_SLOT {
                    *slot &= keep;
                }
            }
        }
        self.id_mask = new_mask;
    }

    #[cold]
    fn grow(&mut self, new_cap: usize, rehash_fn: impl Fn(u32) -> u64) {
        debug_assert!(new_cap.is_power_of_two());
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        let mask = new_cap - 1;
        let mut reinsert = |id: u32| {
            let h = rehash_fn(id);
            let mut idx = (h as usize) & mask;
            while new_slots[idx] != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = id | (((h >> 32) as u32) & !self.id_mask);
        };

        // Consecutive IDs let us read the arena sequentially, without first
        // scanning the old table or chasing a random arena node per slot.
        if self.dense_start != EMPTY_SLOT {
            for offset in 0..self.len as u32 {
                reinsert(self.dense_start + offset);
            }
        } else {
            for &slot in &self.slots {
                if slot != EMPTY_SLOT {
                    reinsert(slot & self.id_mask);
                }
            }
        }
        self.slots = new_slots;
    }

    #[inline]
    fn clear_slots(&mut self) {
        self.slots.fill(EMPTY_SLOT);
        self.len = 0;
        self.id_mask = PACKED_ID_MASK;
        self.dense_start = EMPTY_SLOT;
    }

    /// Remove `id` (hashed at `hash`) using backward-shift deletion so open-addressing
    /// probe chains remain intact with zero tombstones.
    fn remove(&mut self, hash: u64, id: u32, rehash_fn: impl Fn(u32) -> u64) -> bool {
        let cap = self.slots.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == EMPTY_SLOT {
                return false;
            }
            if slot & self.id_mask == id {
                break;
            }
            pos = (pos + 1) & mask;
        }

        let mut gap = pos;
        let mut cur = (gap + 1) & mask;
        loop {
            let s = self.slots[cur];
            if s == EMPTY_SLOT {
                self.slots[gap] = EMPTY_SLOT;
                break;
            }
            let home = (rehash_fn(s & self.id_mask) as usize) & mask;
            if ((gap.wrapping_sub(home)) & mask) < ((cur.wrapping_sub(home)) & mask) {
                self.slots[gap] = s;
                gap = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.len -= 1;
        if id.checked_sub(self.len as u32) != Some(self.dense_start) {
            self.dense_start = EMPTY_SLOT;
        }
        true
    }

    #[cold]
    fn maybe_shrink_after_rollback(&mut self, rehash_fn: impl Fn(u32) -> u64) {
        if self.slots.len() > 65_536 && self.len.saturating_mul(8) < self.slots.len() {
            let target_cap = if self.len == 0 {
                64
            } else {
                ((self.len * 10) / 7 + 1).max(64).next_power_of_two()
            };
            if target_cap < self.slots.len() {
                self.grow(target_cap, rehash_fn);
            }
        }
    }

    fn rollback_range(
        &mut self,
        start_base: usize,
        ckpt_len: usize,
        old_len: usize,
        indexed: impl Fn(usize) -> bool,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if old_len <= ckpt_len || self.len == 0 {
            return;
        }
        if ckpt_len <= start_base {
            self.clear_slots();
        } else {
            let delta = old_len - ckpt_len;
            // Rebuilding scans the ID range, including any implicit entries.
            if delta.saturating_mul(2) >= old_len - start_base {
                self.clear_slots();
                for id in start_base..ckpt_len {
                    if !indexed(id) {
                        continue;
                    }
                    let h = rehash_fn(id as u32);
                    self.insert_unique(h, id as u32, &rehash_fn);
                }
            } else {
                // Pop the suffix in reverse so a dense prefix stays dense.
                for id in (ckpt_len..old_len).rev() {
                    if !indexed(id) {
                        continue;
                    }
                    let h = rehash_fn(id as u32);
                    self.remove(h, id as u32, &rehash_fn);
                }
            }
        }
        self.maybe_shrink_after_rollback(rehash_fn);
    }
}

/// SplitMix64 finalizer ensuring uniform entropy in low bits for power-of-2 masking.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn dec_loose(r: u16) -> u16 {
    if r == u16::MAX {
        u16::MAX
    } else {
        r.saturating_sub(1)
    }
}

#[inline]
fn hash_name_str(parent: NameId, s: &str) -> u64 {
    let mut h = FxHasher::default();
    1u8.hash(&mut h);
    parent.0.hash(&mut h);
    s.as_bytes().hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_name_num(parent: NameId, n: u64) -> u64 {
    let mut h = FxHasher::default();
    2u8.hash(&mut h);
    parent.0.hash(&mut h);
    n.hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_name_node(node: &NameNode) -> u64 {
    match node {
        NameNode::Anonymous => 0,
        NameNode::Str { parent, s } => hash_name_str(*parent, s),
        NameNode::Num { parent, n } => hash_name_num(*parent, *n),
    }
}

#[inline]
fn hash_level_node(node: LevelNode) -> u64 {
    let mut h = FxHasher::default();
    node.hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_expr_u32_1(tag: ExprTag, a: u32) -> u64 {
    mix64(((tag as u64) << 32) | (a as u64))
}

#[inline]
fn hash_expr_u32_2(tag: ExprTag, a: u32, b: u32) -> u64 {
    let lo = ((a as u64) << 32) | (b as u64);
    mix64(lo ^ (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
fn hash_expr_u32_3(tag: ExprTag, a: u32, b: u32, c: u32) -> u64 {
    let ab = ((a as u64) << 32) | (b as u64);
    let tc = ((tag as u64) << 32) | (c as u64);
    mix64(ab ^ mix64(tc))
}

#[inline]
fn hash_expr_const(name: NameId, levels: &[LevelId]) -> u64 {
    match levels {
        [] => hash_expr_u32_1(ExprTag::Const, name.0),
        [l0] => hash_expr_u32_2(ExprTag::Const, name.0, l0.0),
        [l0, l1] => hash_expr_u32_3(ExprTag::Const, name.0, l0.0, l1.0),
        _ => {
            let mut h = FxHasher::default();
            (ExprTag::Const as u8).hash(&mut h);
            name.0.hash(&mut h);
            levels.len().hash(&mut h);
            for &l in levels {
                l.0.hash(&mut h);
            }
            mix64(h.finish())
        }
    }
}

#[inline]
fn hash_expr_let(ty: ExprId, value: ExprId, body: ExprId, non_dep: bool) -> u64 {
    let ab = ((ty.0 as u64) << 32) | (value.0 as u64);
    let tc = (((ExprTag::LetE as u64) << 33) | ((non_dep as u64) << 32)) | (body.0 as u64);
    mix64(ab ^ mix64(tc))
}

#[inline]
fn hash_expr_nat_u64(v: u64) -> u64 {
    mix64(v ^ (ExprTag::LitNat as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
fn hash_expr_nat_big(v: &BigUint) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitNat as u8).hash(&mut h);
    1u8.hash(&mut h);
    v.hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_expr_str(s: &str) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitStr as u8).hash(&mut h);
    s.as_bytes().hash(&mut h);
    mix64(h.finish())
}

#[inline]
fn hash_expr_bytes(b: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitBytes as u8).hash(&mut h);
    b.hash(&mut h);
    mix64(h.finish())
}

/// Exact slice bounds in `GlobalArena::decls` corresponding to one atomic NDJSON `inductive` block.
/// Enables Role 3 to validate mutual/nested inductive blocks, forged `all` lists, and orphan recursors.
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct InductiveBlockSpan {
    pub types_start: u32,
    pub types_end: u32,
    pub ctors_start: u32,
    pub ctors_end: u32,
    pub recs_start: u32,
    pub recs_end: u32,
}

/// Zero-copy input descriptor for `GlobalArena::intern_expr`.
#[derive(Clone, Debug)]
pub enum ExprInput<'a> {
    BVar(u32),
    Sort(LevelId),
    Const {
        name: NameId,
        levels: &'a [LevelId],
    },
    App {
        fn_id: ExprId,
        arg_id: ExprId,
    },
    Lam {
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    },
    ForallE {
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    },
    LetE {
        binder_name: NameId,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    },
    LitNatU64(u64),
    LitNatBig(&'a BigUint),
    LitStr(&'a str),
    LitBytes(&'a [u8]),
    Proj {
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    },
    MData {
        inner: ExprId,
    },
    FVar(FVarId),
}

macro_rules! for_each_well_known {
    ($mac:ident) => {
        $mac! {
            nat => &["Nat"],
            nat_zero => &["Nat", "zero"],
            nat_succ => &["Nat", "succ"],
            nat_add => &["Nat", "add"],
            nat_sub => &["Nat", "sub"],
            nat_mul => &["Nat", "mul"],
            nat_pow => &["Nat", "pow"],
            nat_gcd => &["Nat", "gcd"],
            nat_mod => &["Nat", "mod"],
            nat_div => &["Nat", "div"],
            nat_beq => &["Nat", "beq"],
            nat_ble => &["Nat", "ble"],
            nat_land => &["Nat", "land"],
            nat_lor => &["Nat", "lor"],
            nat_xor => &["Nat", "xor"],
            nat_shift_left => &["Nat", "shiftLeft"],
            nat_shift_right => &["Nat", "shiftRight"],

            bool_ => &["Bool"],
            bool_true => &["Bool", "true"],
            bool_false => &["Bool", "false"],

            string => &["String"],
            string_of_list => &["String", "ofList"],
            string_mk => &["String", "mk"],
            byte_array => &["ByteArray"],
            byte_array_size => &["ByteArray", "size"],
            byte_array_get_as_nat => &["ByteArray", "getAsNat!"],
            array_mk => &["Array", "mk"],
            uint8 => &["UInt8"],
            uint8_of_nat => &["UInt8", "ofNat"],
            list => &["List"],
            list_nil => &["List", "nil"],
            list_cons => &["List", "cons"],
            char_ => &["Char"],
            char_of_nat => &["Char", "ofNat"],

            eq => &["Eq"],
            eq_refl => &["Eq", "refl"],

            decidable => &["Decidable"],
            decidable_intro => &["Decidable", "intro"],
            fin_mk => &["Fin", "mk"],
            option_none => &["Option", "none"],
            option_some => &["Option", "some"],
            list_rec => &["List", "rec"],
            list_brec_on => &["List", "brecOn"],
            pprod_mk => &["PProd", "mk"],
            punit_unit => &["PUnit", "unit"],

            lean_of_reduce_bool => &["Lean", "ofReduceBool"],
            lean_of_reduce_nat => &["Lean", "ofReduceNat"],
            lean_trust_compiler => &["Lean", "trustCompiler"],
        }
    };
}

macro_rules! define_well_known_struct {
    ($($field:ident => $path:expr,)*) => {
        /// Pre-resolved `NameId` table for Lean 4 kernel well-known constants (O(1) lookup, zero arena mutation).
        #[derive(Copy, Clone, Debug, Default)]
        pub struct WellKnownNames {
            $(pub $field: Option<NameId>,)*
        }

        impl WellKnownNames {
            /// Resolve all well-known names via a generic hierarchical path lookup closure.
            pub fn from_lookup(mut lookup: impl FnMut(&[&str]) -> Option<NameId>) -> Self {
                Self {
                    $($field: lookup($path),)*
                }
            }

            /// Resolve all well-known names against `arena` using read-only O(1) hash lookups.
            pub fn from_arena(arena: &GlobalArena) -> Self {
                Self::from_lookup(|path| arena.lookup_name_path(path))
            }

            /// Incrementally fill only missing (`None`) well-known names from `arena`.
            /// Once a prelude has populated these entries, subsequent waves perform zero lookups.
            pub fn refresh_from_arena(&mut self, arena: &GlobalArena) {
                $(
                    if self.$field.is_none() {
                        self.$field = arena.lookup_name_path($path);
                    }
                )*
            }

            #[inline]
            pub fn is_decline_axiom(&self, name: NameId) -> bool {
                let n = Some(name);
                n == self.lean_of_reduce_bool
                    || n == self.lean_of_reduce_nat
                    || n == self.lean_trust_compiler
            }
        }
    };
}

for_each_well_known!(define_well_known_struct);

/// These constructors are identified by their tag and two ordered child
/// IDs. Binder annotations are retained only on the first insertion.
#[derive(Clone, Copy)]
#[doc(hidden)]
pub enum BinaryExpr {
    App,
    Lam(ColdBinder),
    Forall(ColdBinder),
}

impl BinaryExpr {
    #[inline]
    #[doc(hidden)]
    pub fn tag(self) -> ExprTag {
        match self {
            Self::App => ExprTag::App,
            Self::Lam(_) => ExprTag::Lam,
            Self::Forall(_) => ExprTag::ForallE,
        }
    }

    #[inline]
    #[doc(hidden)]
    pub fn record(
        self,
        left: ExprId,
        right: ExprId,
        a: ExprHot,
        b: ExprHot,
        binders: &mut Vec<ColdBinder>,
    ) -> ExprHot {
        let (range, c) = match self {
            Self::App => (b.loose_bvar_range, 0),
            Self::Lam(binder) | Self::Forall(binder) => {
                let index = binders.len() as u32;
                binders.push(binder);
                (dec_loose(b.loose_bvar_range), index)
            }
        };
        ExprHot {
            tag: self.tag(),
            flags: (a.flags | b.flags) & PROP_FLAGS,
            loose_bvar_range: a.loose_bvar_range.max(range),
            a: left.0,
            b: right.0,
            c,
        }
    }
}

/// Exact watermarks for `GlobalArena::checkpoint` / `GlobalArena::rollback`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArenaCheckpoint {
    pub names_len: usize,
    pub levels_len: usize,
    pub exprs_len: usize,
    pub cold_binders_len: usize,
    pub cold_levels_len: usize,
    pub cold_bignats_len: usize,
    pub cold_strings_len: usize,
    pub cold_bytes_len: usize,
    pub decls_len: usize,
    pub inductive_blocks_len: usize,
    pub extra_theorems_len: usize,
}

/// Owned persistent tables extracted from a binary `.flksnap` snapshot for
/// bounds-checked reconstruction via `GlobalArena::from_snapshot_parts`.
#[derive(Debug)]
pub struct SnapshotArenaParts {
    pub names: Vec<NameNode>,
    pub levels: Vec<LevelNode>,
    pub expr_hot: Vec<ExprHot>,
    pub expr_uses: Vec<u16>,
    pub cold_binders: Vec<ColdBinder>,
    pub cold_levels: Vec<LevelId>,
    pub cold_bignats: Vec<BigUint>,
    pub cold_strings: Vec<Box<str>>,
    pub decls: Vec<Decl>,
    pub inductive_blocks: Vec<InductiveBlockSpan>,
    pub extra_theorems: Vec<Decl>,
    pub uninterned_exprs: bool,
}

/// Global immutable environment tables populated by `EnvSource` (NDJSON or `.olean`).
#[derive(Debug)]
pub struct GlobalArena {
    pub names: Vec<NameNode>,
    pub levels: Vec<LevelNode>,
    pub expr_hot: Vec<ExprHot>,
    /// Parallel 16-bit free-bvar & open-level bitmask (`expr_uses::*`) per expression.
    pub expr_uses: Vec<u16>,
    pub cold_binders: Vec<ColdBinder>,
    pub cold_levels: Vec<LevelId>,
    pub cold_bignats: Vec<BigUint>,
    pub cold_strings: Vec<Box<str>>,
    pub cold_bytes: Vec<Box<[u8]>>,
    pub decls: Vec<Decl>,
    pub decl_by_name: FxHashMap<NameId, DeclId>,
    /// Per-level flag: true iff the `LevelNode` transitively contains any `LevelNode::Param`.
    pub level_has_param: Vec<bool>,
    /// Block grouping spans for atomic `inductive` declarations (parallel to NDJSON inductive lines).
    pub inductive_blocks: Vec<InductiveBlockSpan>,
    /// Optional per-inductive 3.2.0 feature flags (`ind_flags::*`) keyed by inductive `NameId`.
    pub ind_v320_flags: FxHashMap<NameId, u8>,
    /// Re-exported `Decl::Theorem` copies with identical signature to a primary declaration in
    /// `decls` but a distinct proof body (`val`) that must still be type-checked and axiom-audited.
    pub extra_theorems: Vec<Decl>,
    /// Optional export format version from `"meta"."format"."version"`.
    pub format_version: Option<Box<str>>,

    // Compact 4-byte-per-slot open-addressing hash-cons tables.
    name_table: InternTable,
    level_table: InternTable,
    expr_table: InternTable,
    // Binary expressions immediately following their newest child have a unique
    // implicit slot. Only trust positions assigned by intern_pair or push_uninterned_*,
    // never a raw record appended to the public expr_hot vector.
    adjacent_pairs: Vec<u64>,
    /// Monotonically assigned, non-reusable identity for cross-arena cache isolation.
    arena_id: u64,
    /// Monotonically incremented on rollback/replacement so cross-call caches invalidate stale IDs.
    mutation_epoch: u64,
    /// `true` iff uninterned expressions (`push_raw_expr`) were appended without populating
    /// `expr_table`. Any subsequent `intern_*` call lazily indexes `expr_table` on demand so
    /// structural hash-consing holds even on arenas produced by uninterned NDJSON parsing.
    has_uninterned_exprs: bool,
    /// `true` when constructed in pure uninterned expression mode (skipping `expr_table` and
    /// `adjacent_pairs` so expression pushes and ephemeral proof rollbacks run in strict O(1)
    /// `Vec::truncate`).
    skip_expr_side_caches: bool,
}

impl Default for GlobalArena {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalArena {
    pub fn new() -> Self {
        Self::with_capacity(0, 0, 0, 0)
    }

    /// Allocate a `GlobalArena` with zero global expression hash-cons table or side caches.
    /// Ideal for `.olean` / streaming wave lowering where pointer sharing is handled per-module
    /// and ephemeral proof rollback runs in O(1) `Vec::truncate()`.
    pub fn new_uninterned() -> Self {
        Self::with_capacity_uninterned_exprs(0, 0, 0, 0)
    }

    /// Returns `true` when this arena skips global `expr_table` & side-cache indexing.
    #[inline]
    pub fn is_uninterned_exprs(&self) -> bool {
        self.skip_expr_side_caches
    }

    /// Bulk-append all expressions and cold expression tables from `src` into an uninterned
    /// `self` with zero `BigUint` / `Box<str>` clones and a single `memcpy` for `expr_uses`.
    /// Returns the base `ExprId` offset so every source `ExprId(i)` maps to `ExprId(base + i)`.
    pub fn append_uninterned_exprs_bulk(
        &mut self,
        src: &mut GlobalArena,
        name_map: &[NameId],
        level_map: &[LevelId],
    ) -> Result<u32, crate::types::KernelError> {
        self.append_uninterned_exprs_split_bulk(
            &mut src.expr_hot,
            &mut src.expr_uses,
            &mut src.cold_binders,
            &mut src.cold_levels,
            &mut src.cold_bignats,
            &mut src.cold_strings,
            0,
            0,
            name_map,
            level_map,
        )
    }

    /// Bulk-append a pre-split proof-tail expression chunk into an uninterned `self` with zero
    /// `BigUint` / `Box<str>` clones and a single `extend_from_slice` for `expr_uses`.
    ///
    /// Child `ExprId`s strictly below `persist_exprs_len` are remapped to `persist_base + id`
    /// (referencing the module's persistent expression prefix already appended in Phase A), while
    /// child `ExprId`s `>= persist_exprs_len` are remapped to `tail_base + (id - persist_exprs_len)`.
    /// Returns `tail_base` so any root `ExprId(r)` in the split space maps in O(1).
    #[allow(clippy::too_many_arguments)]
    pub fn append_uninterned_exprs_split_bulk(
        &mut self,
        src_expr_hot: &mut Vec<ExprHot>,
        src_expr_uses: &mut Vec<u16>,
        src_cold_binders: &mut Vec<ColdBinder>,
        src_cold_levels: &mut Vec<LevelId>,
        src_cold_bignats: &mut Vec<BigUint>,
        src_cold_strings: &mut Vec<Box<str>>,
        persist_exprs_len: u32,
        persist_base: u32,
        name_map: &[NameId],
        level_map: &[LevelId],
    ) -> Result<u32, crate::types::KernelError> {
        debug_assert!(self.skip_expr_side_caches);
        if src_expr_hot.len() != src_expr_uses.len() {
            return Err(crate::types::KernelError::new(
                "olean_format",
                "split proof tail expr_hot/expr_uses length mismatch",
            ));
        }
        let new_expr_len = self
            .expr_hot
            .len()
            .checked_add(src_expr_hot.len())
            .ok_or_else(|| {
                crate::types::KernelError::new("olean_format", "expression count overflow")
            })?;
        if new_expr_len >= MAX_GLOBAL_EXPR_ID {
            return Err(crate::types::KernelError::new(
                "olean_format",
                "GlobalArena ExprId space exhausted (>= 2^31)",
            ));
        }
        let tail_base = self.expr_hot.len() as u32;
        if src_expr_hot.is_empty() {
            return Ok(tail_base);
        }
        let base_binder = u32::try_from(self.cold_binders.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_binders overflow"))?;
        let base_level = u32::try_from(self.cold_levels.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_levels overflow"))?;
        let base_bignat = u32::try_from(self.cold_bignats.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_bignats overflow"))?;
        let base_str = u32::try_from(self.cold_strings.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_strings overflow"))?;
        if self
            .cold_binders
            .len()
            .checked_add(src_cold_binders.len())
            .is_none_or(|n| n > u32::MAX as usize)
            || self
                .cold_levels
                .len()
                .checked_add(src_cold_levels.len())
                .is_none_or(|n| n > u32::MAX as usize)
            || self
                .cold_bignats
                .len()
                .checked_add(src_cold_bignats.len())
                .is_none_or(|n| n >= u32::MAX as usize)
            || self
                .cold_strings
                .len()
                .checked_add(src_cold_strings.len())
                .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err(crate::types::KernelError::new(
                "olean_format",
                "cold table index space exhausted",
            ));
        }

        for b in src_cold_binders.iter_mut() {
            b.name = name_map[b.name.0 as usize];
        }
        self.cold_binders.append(src_cold_binders);

        for l in src_cold_levels.iter_mut() {
            *l = level_map[l.0 as usize];
        }
        self.cold_levels.append(src_cold_levels);

        self.cold_bignats.append(src_cold_bignats);
        self.cold_strings.append(src_cold_strings);

        #[inline(always)]
        fn remap_split_expr(
            id: u32,
            persist_exprs_len: u32,
            persist_base: u32,
            tail_base: u32,
        ) -> u32 {
            if id < persist_exprs_len {
                persist_base + id
            } else {
                tail_base + (id - persist_exprs_len)
            }
        }

        for e in src_expr_hot.iter_mut() {
            match e.tag {
                ExprTag::BVar | ExprTag::FVar => {}
                ExprTag::Sort => {
                    e.a = level_map[e.a as usize].0;
                }
                ExprTag::Const => {
                    e.a = name_map[e.a as usize].0;
                    if e.c > 0 {
                        e.b += base_level;
                    }
                }
                ExprTag::App => {
                    e.a = remap_split_expr(e.a, persist_exprs_len, persist_base, tail_base);
                    e.b = remap_split_expr(e.b, persist_exprs_len, persist_base, tail_base);
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    e.a = remap_split_expr(e.a, persist_exprs_len, persist_base, tail_base);
                    e.b = remap_split_expr(e.b, persist_exprs_len, persist_base, tail_base);
                    e.c += base_binder;
                }
                ExprTag::LetE => {
                    e.a = remap_split_expr(e.a, persist_exprs_len, persist_base, tail_base);
                    e.b = remap_split_expr(e.b, persist_exprs_len, persist_base, tail_base);
                    e.c = remap_split_expr(e.c, persist_exprs_len, persist_base, tail_base);
                }
                ExprTag::LitNat => {
                    if e.c > 0 {
                        e.c += base_bignat;
                    }
                }
                ExprTag::LitStr => {
                    e.a += base_str;
                }
                ExprTag::LitBytes => {
                    return Err(crate::types::KernelError::new(
                        "olean_format",
                        "LitBytes unsupported in split bulk append",
                    ));
                }
                ExprTag::MData => {
                    e.a = remap_split_expr(e.a, persist_exprs_len, persist_base, tail_base);
                }
                ExprTag::Proj => {
                    e.a = name_map[e.a as usize].0;
                    e.c = remap_split_expr(e.c, persist_exprs_len, persist_base, tail_base);
                }
            }
        }
        self.expr_hot.append(src_expr_hot);
        self.expr_uses.extend_from_slice(src_expr_uses);
        src_expr_uses.clear();
        self.has_uninterned_exprs = true;
        Ok(tail_base)
    }

    /// Reserve capacity for an ephemeral wave proof tail with bounded headroom (avoiding both
    /// 2x geometric Vec doubling AND wave-by-wave single-element realloc churn).
    pub fn reserve_ephemeral_tail(
        &mut self,
        extra_exprs: usize,
        extra_binders: usize,
        extra_levels: usize,
    ) {
        let need_e = self.expr_hot.len().saturating_add(extra_exprs);
        if self.expr_hot.capacity() < need_e {
            self.expr_hot
                .reserve_exact(extra_exprs.saturating_add(262_144));
        }
        let need_u = self.expr_uses.len().saturating_add(extra_exprs);
        if self.expr_uses.capacity() < need_u {
            self.expr_uses
                .reserve_exact(extra_exprs.saturating_add(262_144));
        }
        let need_b = self.cold_binders.len().saturating_add(extra_binders);
        if self.cold_binders.capacity() < need_b {
            self.cold_binders
                .reserve_exact(extra_binders.saturating_add(65_536));
        }
        let need_l = self.cold_levels.len().saturating_add(extra_levels);
        if self.cold_levels.capacity() < need_l {
            self.cold_levels
                .reserve_exact(extra_levels.saturating_add(65_536));
        }
    }

    /// Reconstruct a `GlobalArena` directly from validated binary snapshot sections,
    /// verifying all internal table bounds and cached semantic bits (`flags`,
    /// `loose_bvar_range`, `expr_uses`, `decl_meta`) and rebuilding `name_table`,
    /// `level_table`, `level_has_param`, and `decl_by_name` in linear time.
    pub fn from_snapshot_parts(
        parts: SnapshotArenaParts,
    ) -> Result<Self, crate::types::KernelError> {
        Self::from_snapshot_parts_inner(parts, true)
    }

    /// Reconstruct a `GlobalArena` from compact `FLKSNAP\x02` snapshot sections where
    /// redundant semantic caches (`ExprHot::flags`, `ExprHot::loose_bvar_range`, `expr_uses`,
    /// `decl_meta`) are omitted on disk and recomputed bottom-up while enforcing all table
    /// and DAG bounds identically to [`Self::from_snapshot_parts`].
    pub fn from_snapshot_parts_recomputed(
        parts: SnapshotArenaParts,
    ) -> Result<Self, crate::types::KernelError> {
        Self::from_snapshot_parts_inner(parts, false)
    }

    fn from_snapshot_parts_inner(
        mut parts: SnapshotArenaParts,
        verify_cached_bits: bool,
    ) -> Result<Self, crate::types::KernelError> {
        use crate::types::KernelError;
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);

        if parts.names.is_empty() || !matches!(parts.names[0], NameNode::Anonymous) {
            return Err(bad("snapshot names table missing root Anonymous entry"));
        }
        if parts.levels.is_empty() || parts.levels[0] != LevelNode::Zero {
            return Err(bad("snapshot levels table missing root Zero entry"));
        }
        if parts.names.len() > u32::MAX as usize
            || parts.levels.len() > u32::MAX as usize
            || parts.expr_hot.len() >= MAX_GLOBAL_EXPR_ID
            || parts.decls.len() > u32::MAX as usize
            || parts.cold_binders.len() > u32::MAX as usize
            || parts.cold_levels.len() > u32::MAX as usize
            || parts.cold_bignats.len() >= u32::MAX as usize
            || parts.cold_strings.len() > u32::MAX as usize
        {
            return Err(bad("snapshot table exceeds u32 index capacity"));
        }
        if verify_cached_bits {
            if parts.expr_hot.len() != parts.expr_uses.len() {
                return Err(bad("snapshot expr_hot/expr_uses length mismatch"));
            }
        } else {
            parts.expr_uses.clear();
            parts
                .expr_uses
                .try_reserve_exact(parts.expr_hot.len())
                .map_err(|_| bad("snapshot expr_uses allocation failed"))?;
        }

        // Validate & index names (`parent < i` guarantees acyclic names).
        let mut name_table = InternTable::with_capacity(parts.names.len());
        for (i, n) in parts.names.iter().enumerate() {
            match n {
                NameNode::Anonymous => {
                    if i != 0 {
                        return Err(bad("duplicate Anonymous name in snapshot"));
                    }
                }
                NameNode::Str { parent, .. } | NameNode::Num { parent, .. } => {
                    if (parent.0 as usize) >= i {
                        return Err(bad("out-of-order or out-of-bounds name parent in snapshot"));
                    }
                    let h = hash_name_node(n);
                    let names = &parts.names;
                    let empty_idx =
                        match name_table.find_or_slot(h, |slot| &names[slot as usize] == n) {
                            Ok(_) => return Err(bad("duplicate name entry in snapshot")),
                            Err(idx) => idx,
                        };
                    name_table.insert_at_or_grow(empty_idx, h, i as u32, |slot| {
                        hash_name_node(&names[slot as usize])
                    });
                }
            }
        }

        // Validate & index levels (`child < i` guarantees acyclic levels).
        let mut level_table = InternTable::with_capacity(parts.levels.len());
        let mut level_has_param = Vec::with_capacity(parts.levels.len());
        for (i, &lv) in parts.levels.iter().enumerate() {
            let has_param = match lv {
                LevelNode::Zero => {
                    if i != 0 {
                        return Err(bad("duplicate Zero level in snapshot"));
                    }
                    false
                }
                LevelNode::Succ(u) => {
                    if (u.0 as usize) >= i {
                        return Err(bad("invalid Succ level index in snapshot"));
                    }
                    level_has_param[u.0 as usize]
                }
                LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                    if (u.0 as usize) >= i || (v.0 as usize) >= i {
                        return Err(bad("invalid Max/IMax level index in snapshot"));
                    }
                    level_has_param[u.0 as usize] || level_has_param[v.0 as usize]
                }
                LevelNode::Param(n) => {
                    if (n.0 as usize) >= parts.names.len() {
                        return Err(bad("invalid level param name index in snapshot"));
                    }
                    true
                }
            };
            level_has_param.push(has_param);
            if i > 0 {
                let h = hash_level_node(lv);
                let levels = &parts.levels;
                let empty_idx =
                    match level_table.find_or_slot(h, |slot| levels[slot as usize] == lv) {
                        Ok(_) => return Err(bad("duplicate level entry in snapshot")),
                        Err(idx) => idx,
                    };
                level_table.insert_at_or_grow(empty_idx, h, i as u32, |slot| {
                    hash_level_node(levels[slot as usize])
                });
            }
        }

        // Validate cold_binders and cold_levels references.
        for b in &parts.cold_binders {
            if (b.name.0 as usize) >= parts.names.len() {
                return Err(bad("invalid cold_binder name index in snapshot"));
            }
        }
        for &lv in &parts.cold_levels {
            if (lv.0 as usize) >= parts.levels.len() {
                return Err(bad("invalid cold_levels entry in snapshot"));
            }
        }

        // Validate expr_hot child/table indices AND bottom-up recompute/verify
        // `flags`, `loose_bvar_range`, and `expr_uses` so tampered semantic cache
        // bits can never violate downstream kernel invariants.
        let n_names = parts.names.len();
        let n_levels = parts.levels.len();
        let n_binders = parts.cold_binders.len();
        let n_clevels = parts.cold_levels.len();
        let n_bignats = parts.cold_bignats.len();
        let n_strings = parts.cold_strings.len();
        for i in 0..parts.expr_hot.len() {
            let e = parts.expr_hot[i];
            let (expected_flags, expected_loose, expected_uses) = match e.tag {
                ExprTag::BVar => (
                    0u8,
                    e.a.saturating_add(1).min(u16::MAX as u32) as u16,
                    expr_uses::bvar(e.a),
                ),
                ExprTag::FVar => (expr_flags::HAS_FVAR, 0u16, 0u16),
                ExprTag::Sort => {
                    if (e.a as usize) >= n_levels {
                        return Err(bad("invalid Sort level index in snapshot"));
                    }
                    let has_param = level_has_param[e.a as usize];
                    (
                        if has_param {
                            expr_flags::HAS_LEVEL_PARAM
                        } else {
                            0
                        },
                        0u16,
                        if has_param { expr_uses::OPEN_LEVELS } else { 0 },
                    )
                }
                ExprTag::Const => {
                    if (e.a as usize) >= n_names {
                        return Err(bad("invalid Const name index in snapshot"));
                    }
                    let start = e.b as usize;
                    let end = start
                        .checked_add(e.c as usize)
                        .ok_or_else(|| bad("Const cold_levels span overflow in snapshot"))?;
                    if end > n_clevels {
                        return Err(bad("invalid Const cold_levels span in snapshot"));
                    }
                    let has_param = parts.cold_levels[start..end]
                        .iter()
                        .any(|lv| level_has_param[lv.0 as usize]);
                    (
                        if has_param {
                            expr_flags::HAS_LEVEL_PARAM
                        } else {
                            0
                        },
                        0u16,
                        if has_param { expr_uses::OPEN_LEVELS } else { 0 },
                    )
                }
                ExprTag::App => {
                    if (e.a as usize) >= i || (e.b as usize) >= i {
                        return Err(bad("invalid App child index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    let fb = parts.expr_hot[e.b as usize];
                    (
                        (fa.flags | fb.flags) & PROP_FLAGS,
                        fa.loose_bvar_range.max(fb.loose_bvar_range),
                        parts.expr_uses[e.a as usize] | parts.expr_uses[e.b as usize],
                    )
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    if (e.a as usize) >= i || (e.b as usize) >= i || (e.c as usize) >= n_binders {
                        return Err(bad("invalid Lam/ForallE index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    let fb = parts.expr_hot[e.b as usize];
                    (
                        (fa.flags | fb.flags) & PROP_FLAGS,
                        fa.loose_bvar_range.max(dec_loose(fb.loose_bvar_range)),
                        parts.expr_uses[e.a as usize]
                            | expr_uses::under_binder(parts.expr_uses[e.b as usize]),
                    )
                }
                ExprTag::LetE => {
                    if (e.a as usize) >= i || (e.b as usize) >= i || (e.c as usize) >= i {
                        return Err(bad("invalid LetE child index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    let fb = parts.expr_hot[e.b as usize];
                    let fc = parts.expr_hot[e.c as usize];
                    (
                        ((fa.flags | fb.flags | fc.flags) & PROP_FLAGS)
                            | (e.flags & expr_flags::NON_DEP_LET),
                        fa.loose_bvar_range
                            .max(fb.loose_bvar_range)
                            .max(dec_loose(fc.loose_bvar_range)),
                        parts.expr_uses[e.a as usize]
                            | parts.expr_uses[e.b as usize]
                            | expr_uses::under_binder(parts.expr_uses[e.c as usize]),
                    )
                }
                ExprTag::LitNat => {
                    if e.c > 0 && ((e.c - 1) as usize) >= n_bignats {
                        return Err(bad("invalid LitNat bignat index in snapshot"));
                    }
                    (0u8, 0u16, 0u16)
                }
                ExprTag::LitStr => {
                    if (e.a as usize) >= n_strings {
                        return Err(bad("invalid LitStr string index in snapshot"));
                    }
                    (0u8, 0u16, 0u16)
                }
                ExprTag::LitBytes => {
                    return Err(bad("LitBytes unsupported in snapshot arena parts"));
                }
                ExprTag::MData => {
                    if (e.a as usize) >= i {
                        return Err(bad("invalid MData child index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    (
                        fa.flags & PROP_FLAGS,
                        fa.loose_bvar_range,
                        parts.expr_uses[e.a as usize],
                    )
                }
                ExprTag::Proj => {
                    if (e.a as usize) >= n_names || (e.c as usize) >= i {
                        return Err(bad("invalid Proj index in snapshot"));
                    }
                    let fc = parts.expr_hot[e.c as usize];
                    (
                        fc.flags & PROP_FLAGS,
                        fc.loose_bvar_range,
                        parts.expr_uses[e.c as usize],
                    )
                }
            };
            if verify_cached_bits {
                if e.flags != expected_flags {
                    return Err(bad("snapshot expr_hot flags mismatch recomputed value"));
                }
                if e.loose_bvar_range != expected_loose {
                    return Err(bad(
                        "snapshot expr_hot loose_bvar_range mismatch recomputed value",
                    ));
                }
                if parts.expr_uses[i] != expected_uses {
                    return Err(bad("snapshot expr_uses mismatch recomputed value"));
                }
            } else {
                parts.expr_hot[i].flags = expected_flags;
                parts.expr_hot[i].loose_bvar_range = expected_loose;
                parts.expr_uses.push(expected_uses);
            }
        }

        // Validate declarations & rebuild `decl_by_name`.
        let n_exprs = parts.expr_hot.len();
        let validate_decl = |d: &Decl| -> Result<(), KernelError> {
            let check_name = |n: NameId| {
                if (n.0 as usize) >= n_names {
                    Err(bad("invalid Decl name index in snapshot"))
                } else {
                    Ok(())
                }
            };
            let check_expr = |e: ExprId| {
                if (e.0 as usize) >= n_exprs {
                    Err(bad("invalid Decl expr index in snapshot"))
                } else {
                    Ok(())
                }
            };
            match d {
                Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    ..
                }
                | Decl::Quot {
                    name,
                    level_params,
                    ty,
                    ..
                } => {
                    check_name(*name)?;
                    for &p in level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(*ty)?;
                }
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                    ..
                }
                | Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                }
                | Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                    ..
                } => {
                    check_name(*name)?;
                    for &p in level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(*ty)?;
                    check_expr(*val)?;
                    for &a in all.iter() {
                        check_name(a)?;
                    }
                }
                Decl::Inductive(info) => {
                    check_name(info.name)?;
                    for &p in info.level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(info.ty)?;
                    for &a in info.all.iter() {
                        check_name(a)?;
                    }
                    for &c in info.ctors.iter() {
                        check_name(c)?;
                    }
                }
                Decl::Constructor(info) => {
                    check_name(info.name)?;
                    for &p in info.level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(info.ty)?;
                    check_name(info.indep_ind)?;
                }
                Decl::Recursor(info) => {
                    check_name(info.name)?;
                    for &p in info.level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(info.ty)?;
                    for &a in info.all.iter() {
                        check_name(a)?;
                    }
                    for r in info.rules.iter() {
                        check_name(r.ctor)?;
                        check_expr(r.rhs)?;
                    }
                }
            }
            Ok(())
        };

        let mut decl_by_name =
            FxHashMap::with_capacity_and_hasher(parts.decls.len(), Default::default());
        for (i, d) in parts.decls.iter().enumerate() {
            validate_decl(d)?;
            if decl_by_name.insert(d.name(), DeclId(i as u32)).is_some() {
                return Err(bad("duplicate declaration name in snapshot"));
            }
        }
        for d in &parts.extra_theorems {
            if !matches!(d, Decl::Theorem { .. }) {
                return Err(bad("non-theorem entry in snapshot extra_theorems"));
            }
            validate_decl(d)?;
        }

        // Validate monotonic inductive blocks and exact declaration variant spans.
        let mut prev_end = 0u32;
        let n_decls_u32 = parts.decls.len() as u32;
        for span in &parts.inductive_blocks {
            if span.types_start < prev_end
                || span.types_start >= span.types_end
                || span.types_end != span.ctors_start
                || span.ctors_start > span.ctors_end
                || span.ctors_end != span.recs_start
                || span.recs_start > span.recs_end
                || span.recs_end > n_decls_u32
            {
                return Err(bad(
                    "invalid or non-monotonic inductive_blocks span in snapshot",
                ));
            }
            for idx in span.types_start..span.types_end {
                if !matches!(parts.decls[idx as usize], Decl::Inductive(_)) {
                    return Err(bad(
                        "non-Inductive decl inside snapshot inductive_blocks types span",
                    ));
                }
            }
            for idx in span.ctors_start..span.ctors_end {
                if !matches!(parts.decls[idx as usize], Decl::Constructor(_)) {
                    return Err(bad(
                        "non-Constructor decl inside snapshot inductive_blocks ctors span",
                    ));
                }
            }
            for idx in span.recs_start..span.recs_end {
                if !matches!(parts.decls[idx as usize], Decl::Recursor(_)) {
                    return Err(bad(
                        "non-Recursor decl inside snapshot inductive_blocks recs span",
                    ));
                }
            }
            prev_end = span.recs_end;
        }

        Ok(Self {
            names: parts.names,
            levels: parts.levels,
            expr_hot: parts.expr_hot,
            expr_uses: parts.expr_uses,
            cold_binders: parts.cold_binders,
            cold_levels: parts.cold_levels,
            cold_bignats: parts.cold_bignats,
            cold_strings: parts.cold_strings,
            cold_bytes: Vec::new(),
            decls: parts.decls,
            decl_by_name,
            level_has_param,
            inductive_blocks: parts.inductive_blocks,
            ind_v320_flags: FxHashMap::default(),
            extra_theorems: parts.extra_theorems,
            format_version: None,
            name_table,
            level_table,
            expr_table: InternTable::default(),
            adjacent_pairs: Vec::new(),
            arena_id: alloc_arena_id(),
            mutation_epoch: 0,
            has_uninterned_exprs: true,
            skip_expr_side_caches: parts.uninterned_exprs,
        })
    }

    /// Release `expr_hot`, cold binder/level tables, declaration tables, and all expression
    /// lookup tables once expressions and declarations have been lowered into `OwnedProgram`
    /// for one-shot consuming verification.
    pub fn release_expr_hot_and_tables(&mut self) {
        self.drop_expr_intern_tables();
        self.expr_hot = Vec::new();
        self.cold_binders = Vec::new();
        self.cold_levels = Vec::new();
        self.decls = Vec::new();
        self.decl_by_name = FxHashMap::default();
        self.inductive_blocks = Vec::new();
        self.ind_v320_flags = FxHashMap::default();
        self.extra_theorems = Vec::new();
    }

    /// Fast iterative structural alpha-equivalence within the same `GlobalArena`
    /// (modulo `BinderName`, `BinderInfo`, and `MData`; `NameId` and `LevelId` are already interned).
    pub fn expr_alpha_equiv_same_arena(&self, lhs: ExprId, rhs: ExprId) -> bool {
        let strip = |mut id: ExprId| -> Option<ExprId> {
            let mut hops = 0usize;
            loop {
                let e = self.expr_hot.get(id.0 as usize)?;
                if e.tag != ExprTag::MData {
                    return Some(id);
                }
                id = ExprId(e.a);
                hops += 1;
                if hops > self.expr_hot.len() {
                    return None;
                }
            }
        };
        let (Some(l0), Some(r0)) = (strip(lhs), strip(rhs)) else {
            return false;
        };
        if l0 == r0 {
            return true;
        }
        let mut stack: Vec<(ExprId, ExprId)> = vec![(l0, r0)];
        let mut seen: FxHashSet<(ExprId, ExprId)> = FxHashSet::default();
        while let Some((raw_a, raw_b)) = stack.pop() {
            let (Some(a), Some(b)) = (strip(raw_a), strip(raw_b)) else {
                return false;
            };
            if a == b || !seen.insert((a, b)) {
                continue;
            }
            let ea = self.expr_hot[a.0 as usize];
            let eb = self.expr_hot[b.0 as usize];
            if ea.tag != eb.tag {
                return false;
            }
            match ea.tag {
                ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {
                    if ea.a != eb.a {
                        return false;
                    }
                }
                ExprTag::Const => {
                    if ea.a != eb.a
                        || ea.c != eb.c
                        || self.get_const_levels_from_hot(ea) != self.get_const_levels_from_hot(eb)
                    {
                        return false;
                    }
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    stack.push((ExprId(ea.b), ExprId(eb.b)));
                    stack.push((ExprId(ea.a), ExprId(eb.a)));
                }
                ExprTag::LetE => {
                    if (ea.flags & expr_flags::NON_DEP_LET) != (eb.flags & expr_flags::NON_DEP_LET)
                    {
                        return false;
                    }
                    stack.push((ExprId(ea.c), ExprId(eb.c)));
                    stack.push((ExprId(ea.b), ExprId(eb.b)));
                    stack.push((ExprId(ea.a), ExprId(eb.a)));
                }
                ExprTag::LitNat => {
                    if ea.c == 0 && eb.c == 0 {
                        if ea.a != eb.a || ea.b != eb.b {
                            return false;
                        }
                    } else if ea.c != 0 && eb.c != 0 {
                        let Some(la) = self.cold_bignats.get((ea.c - 1) as usize) else {
                            return false;
                        };
                        let Some(lb) = self.cold_bignats.get((eb.c - 1) as usize) else {
                            return false;
                        };
                        if la != lb {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                ExprTag::LitStr => {
                    let Some(sa) = self.cold_strings.get(ea.a as usize) else {
                        return false;
                    };
                    let Some(sb) = self.cold_strings.get(eb.a as usize) else {
                        return false;
                    };
                    if sa != sb {
                        return false;
                    }
                }
                ExprTag::LitBytes => {
                    let Some(ba) = self.cold_bytes.get(ea.a as usize) else {
                        return false;
                    };
                    let Some(bb) = self.cold_bytes.get(eb.a as usize) else {
                        return false;
                    };
                    if ba != bb {
                        return false;
                    }
                }
                ExprTag::Proj => {
                    if ea.a != eb.a || ea.b != eb.b {
                        return false;
                    }
                    stack.push((ExprId(ea.c), ExprId(eb.c)));
                }
                ExprTag::MData => return false,
            }
        }
        true
    }

    pub fn with_capacity(
        names_cap: usize,
        levels_cap: usize,
        exprs_cap: usize,
        decls_cap: usize,
    ) -> Self {
        Self::with_capacity_inner(names_cap, levels_cap, exprs_cap, decls_cap, true)
    }

    /// Allocate a `GlobalArena` whose expression storage skips global `expr_table` pre-allocation
    /// (for NDJSON exports that already DAG-share expressions by `ie` ID).
    pub fn with_capacity_uninterned_exprs(
        names_cap: usize,
        levels_cap: usize,
        exprs_cap: usize,
        decls_cap: usize,
    ) -> Self {
        Self::with_capacity_inner(names_cap, levels_cap, exprs_cap, decls_cap, false)
    }

    fn with_capacity_inner(
        names_cap: usize,
        levels_cap: usize,
        exprs_cap: usize,
        decls_cap: usize,
        reserve_expr_table: bool,
    ) -> Self {
        let mut names = Vec::with_capacity(names_cap.max(1));
        names.push(NameNode::Anonymous);

        let mut levels = Vec::with_capacity(levels_cap.max(1));
        levels.push(LevelNode::Zero);

        let mut level_has_param = Vec::with_capacity(levels_cap.max(1));
        level_has_param.push(false);

        Self {
            names,
            levels,
            expr_hot: Vec::with_capacity(exprs_cap),
            expr_uses: Vec::with_capacity(exprs_cap),
            cold_binders: Vec::with_capacity(exprs_cap / 6),
            cold_levels: Vec::with_capacity(exprs_cap / 12),
            cold_bignats: Vec::new(),
            cold_strings: Vec::new(),
            cold_bytes: Vec::new(),
            decls: Vec::with_capacity(decls_cap),
            decl_by_name: FxHashMap::with_capacity_and_hasher(decls_cap, Default::default()),
            level_has_param,
            inductive_blocks: Vec::new(),
            ind_v320_flags: FxHashMap::default(),
            extra_theorems: Vec::new(),
            format_version: None,
            name_table: InternTable::with_capacity(names_cap),
            level_table: InternTable::with_capacity(levels_cap),
            // Most application and binder nodes in topological exports
            // use their implicit slot. This is only a reservation hint.
            expr_table: if reserve_expr_table {
                InternTable::with_capacity(exprs_cap / 5)
            } else {
                InternTable::default()
            },
            adjacent_pairs: if reserve_expr_table {
                Vec::with_capacity(exprs_cap / 64 + 1)
            } else {
                Vec::new()
            },
            arena_id: alloc_arena_id(),
            mutation_epoch: 0,
            has_uninterned_exprs: false,
            skip_expr_side_caches: !reserve_expr_table,
        }
    }

    /// Stable, unique identity for this arena instance (preserved across moves and rollbacks).
    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.arena_id
    }

    /// Monotonic mutation epoch (incremented on rollback or staged replacement).
    #[inline]
    pub fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    /// Preserve the logical arena identity when replacing an empty staged arena in place.
    #[inline]
    #[doc(hidden)]
    pub fn copy_arena_id_from(&mut self, other: &GlobalArena) {
        self.arena_id = other.arena_id;
        self.mutation_epoch = other.mutation_epoch.wrapping_add(1);
    }

    // -------------------------------------------------------------------------
    // Name Interning & Queries
    // -------------------------------------------------------------------------

    /// Intern a hierarchical `NameNode` with structural Hash-Consing.
    pub fn intern_name(&mut self, node: NameNode) -> NameId {
        match node {
            NameNode::Anonymous => NameId::ANONYMOUS,
            NameNode::Str { parent, s } => self.intern_name_str_boxed(parent, s),
            NameNode::Num { parent, n } => self.intern_name_num(parent, n),
        }
    }

    /// Zero-allocation-on-hit interning for `NameNode::Str`.
    pub fn intern_name_str(&mut self, parent: NameId, s: &str) -> NameId {
        debug_assert!((parent.0 as usize) < self.names.len());
        let h = hash_name_str(parent, s);
        let names = &self.names;
        let empty_idx = match self.name_table.find_or_slot(h, |slot| {
            matches!(
                &names[slot as usize],
                NameNode::Str { parent: p, s: existing } if *p == parent && existing.as_ref() == s
            )
        }) {
            Ok(id) => return NameId(id),
            Err(idx) => idx,
        };
        let id = self.names.len() as u32;
        self.names.push(NameNode::Str {
            parent,
            s: s.into(),
        });
        let names = &self.names;
        self.name_table.insert_at_or_grow(empty_idx, h, id, |slot| {
            hash_name_node(&names[slot as usize])
        });
        NameId(id)
    }

    fn intern_name_str_boxed(&mut self, parent: NameId, s: Box<str>) -> NameId {
        debug_assert!((parent.0 as usize) < self.names.len());
        let h = hash_name_str(parent, &s);
        let names = &self.names;
        let empty_idx = match self.name_table.find_or_slot(h, |slot| {
            matches!(
                &names[slot as usize],
                NameNode::Str { parent: p, s: existing } if *p == parent && *existing == s
            )
        }) {
            Ok(id) => return NameId(id),
            Err(idx) => idx,
        };
        let id = self.names.len() as u32;
        self.names.push(NameNode::Str { parent, s });
        let names = &self.names;
        self.name_table.insert_at_or_grow(empty_idx, h, id, |slot| {
            hash_name_node(&names[slot as usize])
        });
        NameId(id)
    }

    /// Intern `NameNode::Num`.
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> NameId {
        debug_assert!((parent.0 as usize) < self.names.len());
        let h = hash_name_num(parent, n);
        let names = &self.names;
        let empty_idx = match self.name_table.find_or_slot(h, |slot| {
            matches!(
                names[slot as usize],
                NameNode::Num { parent: p, n: existing } if p == parent && existing == n
            )
        }) {
            Ok(id) => return NameId(id),
            Err(idx) => idx,
        };
        let id = self.names.len() as u32;
        self.names.push(NameNode::Num { parent, n });
        let names = &self.names;
        self.name_table.insert_at_or_grow(empty_idx, h, id, |slot| {
            hash_name_node(&names[slot as usize])
        });
        NameId(id)
    }

    #[inline]
    pub fn get_name(&self, id: NameId) -> &NameNode {
        &self.names[id.0 as usize]
    }

    /// Read-only O(1) lookup for a hierarchical `NameNode::Str` without mutating the arena.
    #[inline]
    pub fn lookup_name_str(&self, parent: NameId, s: &str) -> Option<NameId> {
        let h = hash_name_str(parent, s);
        let names = &self.names;
        self.name_table
            .find(h, |slot| {
                matches!(
                    &names[slot as usize],
                    NameNode::Str { parent: p, s: existing } if *p == parent && existing.as_ref() == s
                )
            })
            .map(NameId)
    }

    /// Read-only hierarchical path lookup (e.g. `&["Nat", "add"]`).
    pub fn lookup_name_path(&self, path: &[&str]) -> Option<NameId> {
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = self.lookup_name_str(cur, seg)?;
        }
        Some(cur)
    }

    /// Format a hierarchical `NameId` as a dot-separated string (for diagnostics).
    pub fn format_name(&self, id: NameId) -> String {
        if id == NameId::ANONYMOUS {
            return "[anonymous]".to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        let mut cur = id;
        while cur != NameId::ANONYMOUS {
            match &self.names[cur.0 as usize] {
                NameNode::Anonymous => break,
                NameNode::Str { parent, s } => {
                    parts.push(s.to_string());
                    cur = *parent;
                }
                NameNode::Num { parent, n } => {
                    parts.push(n.to_string());
                    cur = *parent;
                }
            }
        }
        parts.reverse();
        parts.join(".")
    }

    // -------------------------------------------------------------------------
    // Level Interning & Queries
    // -------------------------------------------------------------------------

    /// Intern a universe `LevelNode` with structural Hash-Consing and `has_param` tracking.
    pub fn intern_level(&mut self, node: LevelNode) -> LevelId {
        if node == LevelNode::Zero {
            return LevelId::ZERO;
        }
        let h = hash_level_node(node);
        let levels = &self.levels;
        let empty_idx = match self
            .level_table
            .find_or_slot(h, |slot| levels[slot as usize] == node)
        {
            Ok(id) => return LevelId(id),
            Err(idx) => idx,
        };

        let has_param = match node {
            LevelNode::Zero => false,
            LevelNode::Succ(u) => self.level_has_param[u.0 as usize],
            LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                self.level_has_param[u.0 as usize] || self.level_has_param[v.0 as usize]
            }
            LevelNode::Param(_) => true,
        };

        let id = self.levels.len() as u32;
        self.levels.push(node);
        self.level_has_param.push(has_param);
        let levels = &self.levels;
        self.level_table
            .insert_at_or_grow(empty_idx, h, id, |slot| {
                hash_level_node(levels[slot as usize])
            });
        LevelId(id)
    }

    #[inline]
    pub fn get_level(&self, id: LevelId) -> LevelNode {
        self.levels[id.0 as usize]
    }

    #[inline]
    pub fn level_has_param(&self, id: LevelId) -> bool {
        self.level_has_param[id.0 as usize]
    }

    // -------------------------------------------------------------------------
    // Expression Interning & Queries (Alpha-Equivalence Hash-Consing!)
    // -------------------------------------------------------------------------

    /// Rehash an already-interned `ExprHot` using the exact alpha-equivalence hash key.
    #[inline]
    fn rehash_expr_slot(
        expr_hot: &[ExprHot],
        cold_levels: &[LevelId],
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        cold_bytes: &[Box<[u8]>],
        slot: u32,
    ) -> u64 {
        let hot = expr_hot[slot as usize];
        match hot.tag {
            ExprTag::BVar => hash_expr_u32_1(ExprTag::BVar, hot.a),
            ExprTag::Sort => hash_expr_u32_1(ExprTag::Sort, hot.a),
            ExprTag::Const => {
                let start = hot.b as usize;
                let end = start + (hot.c as usize);
                hash_expr_const(NameId(hot.a), &cold_levels[start..end])
            }
            ExprTag::App => hash_expr_u32_2(ExprTag::App, hot.a, hot.b),
            // BinderName & BinderInfo (hot.c) are strictly ignored!
            ExprTag::Lam => hash_expr_u32_2(ExprTag::Lam, hot.a, hot.b),
            ExprTag::ForallE => hash_expr_u32_2(ExprTag::ForallE, hot.a, hot.b),
            ExprTag::LetE => hash_expr_let(
                ExprId(hot.a),
                ExprId(hot.b),
                ExprId(hot.c),
                (hot.flags & expr_flags::NON_DEP_LET) != 0,
            ),
            ExprTag::LitNat => {
                if hot.c == 0 {
                    let v = ((hot.b as u64) << 32) | (hot.a as u64);
                    hash_expr_nat_u64(v)
                } else {
                    hash_expr_nat_big(&cold_bignats[(hot.c - 1) as usize])
                }
            }
            ExprTag::LitStr => hash_expr_str(&cold_strings[hot.a as usize]),
            ExprTag::LitBytes => hash_expr_bytes(&cold_bytes[hot.a as usize]),
            ExprTag::Proj => hash_expr_u32_3(ExprTag::Proj, hot.a, hot.b, hot.c),
            ExprTag::MData => hash_expr_u32_1(ExprTag::MData, hot.a),
            ExprTag::FVar => hash_expr_u32_1(ExprTag::FVar, hot.a),
        }
    }

    #[inline]
    fn push_new_expr_at(&mut self, empty_idx: usize, hash: u64, hot: ExprHot, uses: u16) -> ExprId {
        assert!(
            self.expr_hot.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        let id = self.expr_hot.len() as u32;
        self.expr_hot.push(hot);
        self.expr_uses.push(uses);
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        let cold_bytes = &self.cold_bytes;
        self.expr_table
            .insert_at_or_grow(empty_idx, hash, id, |slot| {
                Self::rehash_expr_slot(
                    expr_hot,
                    cold_levels,
                    cold_bignats,
                    cold_strings,
                    cold_bytes,
                    slot,
                )
            });
        ExprId(id)
    }

    #[inline]
    fn expr_slots_struct_eq(
        expr_hot: &[ExprHot],
        cold_levels: &[LevelId],
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        cold_bytes: &[Box<[u8]>],
        s1: u32,
        s2: u32,
    ) -> bool {
        let e1 = expr_hot[s1 as usize];
        let e2 = expr_hot[s2 as usize];
        if e1.tag != e2.tag {
            return false;
        }
        match e1.tag {
            ExprTag::BVar | ExprTag::Sort | ExprTag::MData | ExprTag::FVar => e1.a == e2.a,
            ExprTag::Const => {
                if e1.a != e2.a || e1.c != e2.c {
                    return false;
                }
                let st1 = e1.b as usize;
                let st2 = e2.b as usize;
                let len = e1.c as usize;
                cold_levels[st1..st1 + len] == cold_levels[st2..st2 + len]
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => e1.a == e2.a && e1.b == e2.b,
            ExprTag::LetE => {
                e1.a == e2.a
                    && e1.b == e2.b
                    && e1.c == e2.c
                    && ((e1.flags & expr_flags::NON_DEP_LET) != 0)
                        == ((e2.flags & expr_flags::NON_DEP_LET) != 0)
            }
            ExprTag::LitNat => {
                if e1.c == 0 && e2.c == 0 {
                    e1.a == e2.a && e1.b == e2.b
                } else if e1.c != 0 && e2.c != 0 {
                    cold_bignats[(e1.c - 1) as usize] == cold_bignats[(e2.c - 1) as usize]
                } else {
                    false
                }
            }
            ExprTag::LitStr => cold_strings[e1.a as usize] == cold_strings[e2.a as usize],
            ExprTag::LitBytes => cold_bytes[e1.a as usize] == cold_bytes[e2.a as usize],
            ExprTag::Proj => e1.a == e2.a && e1.b == e2.b && e1.c == e2.c,
        }
    }

    #[cold]
    fn ensure_expr_table_indexed(&mut self) {
        if !self.has_uninterned_exprs {
            return;
        }
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        let cold_bytes = &self.cold_bytes;
        for id in 0..expr_hot.len() as u32 {
            let idx = id as usize;
            let is_adj = self
                .adjacent_pairs
                .get(idx / 64)
                .is_some_and(|w| (w & (1 << (idx % 64))) != 0);
            if is_adj {
                continue;
            }
            let h = Self::rehash_expr_slot(
                expr_hot,
                cold_levels,
                cold_bignats,
                cold_strings,
                cold_bytes,
                id,
            );
            if let Err(empty_idx) = self.expr_table.find_or_slot(h, |slot| {
                Self::expr_slots_struct_eq(
                    expr_hot,
                    cold_levels,
                    cold_bignats,
                    cold_strings,
                    cold_bytes,
                    slot,
                    id,
                )
            }) {
                self.expr_table.insert_at_or_grow(empty_idx, h, id, |slot| {
                    Self::rehash_expr_slot(
                        expr_hot,
                        cold_levels,
                        cold_bignats,
                        cold_strings,
                        cold_bytes,
                        slot,
                    )
                });
            }
        }
        self.has_uninterned_exprs = false;
        self.skip_expr_side_caches = false;
    }

    #[inline(always)]
    fn push_raw_expr(&mut self, hot: ExprHot, uses: u16) -> ExprId {
        assert!(
            self.expr_hot.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        let id = self.expr_hot.len() as u32;
        self.expr_hot.push(hot);
        self.expr_uses.push(uses);
        self.has_uninterned_exprs = true;
        ExprId(id)
    }

    /// Reclaim excessive geometric-growth tail capacity on primary arena vectors without
    /// altering logical contents or interning tables.
    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        shrink_vec(&mut self.expr_hot);
        shrink_vec(&mut self.expr_uses);
        shrink_vec(&mut self.cold_binders);
        shrink_vec(&mut self.cold_levels);
        shrink_vec(&mut self.names);
        shrink_vec(&mut self.levels);
        shrink_vec(&mut self.level_has_param);
        shrink_vec(&mut self.decls);
        let map_slack = (self.decl_by_name.len() / 8).max(1024);
        if self.decl_by_name.capacity() > self.decl_by_name.len().saturating_add(map_slack) {
            self.decl_by_name.shrink_to_fit();
        }
    }

    /// Finalize a one-shot read-only arena before typechecking: drop `level_table`
    /// (never queried after parsing) without triggering multi-GB serial `realloc`/`memcpy`
    /// shrink stalls on large `.olean` closures.
    pub fn finalize_readonly(&mut self) {
        self.level_table.drop_storage();
    }

    /// Drop expression-level interning lookup tables (`expr_table`, `adjacent_pairs`)
    /// that are never queried by `kernel_v2`, `audit_axioms`, or receipt collection
    /// once parsing is complete.
    pub fn drop_expr_intern_tables(&mut self) {
        self.expr_table.drop_storage();
        self.adjacent_pairs = Vec::new();
    }

    /// Free-bvar & open-level bitmask (`expr_uses::*`) for `id`, with conservative fallback
    /// (`expr_uses::UNKNOWN`) if `id` bypassed `GlobalArena` constructors.
    #[inline(always)]
    pub fn get_expr_uses(&self, id: ExprId) -> u16 {
        self.expr_uses
            .get(id.0 as usize)
            .copied()
            .unwrap_or(expr_uses::UNKNOWN)
    }

    // -------------------------------------------------------------------------
    // Direct Uninterned Expression Append (Zero Global Hash-Consing for NDJSON)
    // -------------------------------------------------------------------------

    #[inline]
    fn mark_adjacent_if_next(&mut self, left: ExprId, right: ExprId, id: ExprId) {
        let next = left.0.max(right.0) as usize + 1;
        let idx = id.0 as usize;
        if next == idx {
            let word = idx / 64;
            if word >= self.adjacent_pairs.len() {
                self.adjacent_pairs.resize(word + 1, 0);
            }
            self.adjacent_pairs[word] |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    pub fn push_uninterned_bvar(&mut self, idx: u32) -> ExprId {
        let loose = idx.saturating_add(1).min(u16::MAX as u32) as u16;
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::BVar,
                flags: 0,
                loose_bvar_range: loose,
                a: idx,
                b: 0,
                c: 0,
            },
            expr_uses::bvar(idx),
        )
    }

    #[inline]
    pub fn push_uninterned_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        let has_param = self.level_has_param[level.0 as usize];
        let flags = if has_param {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let uses = if has_param { expr_uses::OPEN_LEVELS } else { 0 };
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::Sort,
                flags,
                loose_bvar_range: 0,
                a: level.0,
                b: 0,
                c: 0,
            },
            uses,
        )
    }

    #[inline]
    pub fn push_uninterned_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        debug_assert!((name.0 as usize) < self.names.len());
        let mut has_param = false;
        for &l in levels {
            if self.level_has_param[l.0 as usize] {
                has_param = true;
                break;
            }
        }
        let (start, len) = if levels.is_empty() {
            (0u32, 0u32)
        } else {
            let end = self
                .cold_levels
                .len()
                .checked_add(levels.len())
                .expect("GlobalArena cold_levels length overflow");
            assert!(
                end <= u32::MAX as usize,
                "GlobalArena cold_levels exceeds u32::MAX ({end})"
            );
            let start = self.cold_levels.len() as u32;
            let len = levels.len() as u32;
            self.cold_levels.extend_from_slice(levels);
            (start, len)
        };
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::Const,
                flags: if has_param {
                    expr_flags::HAS_LEVEL_PARAM
                } else {
                    0
                },
                loose_bvar_range: 0,
                a: name.0,
                b: start,
                c: len,
            },
            if has_param { expr_uses::OPEN_LEVELS } else { 0 },
        )
    }

    #[inline(always)]
    pub fn push_uninterned_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        // Hot path: derive both `flags` (`HAS_LEVEL_PARAM`) and `loose_bvar_range` purely from
        // the 2-byte `expr_uses` array (8x smaller than `expr_hot`), avoiding two random DRAM
        // cache misses per `app` line. Only read `expr_hot` on the rare `BVar >= 14` cold path.
        let uses = self.expr_uses[fn_id.0 as usize] | self.expr_uses[arg_id.0 as usize];
        let flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let loose_bvar_range = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            self.expr_hot[fn_id.0 as usize]
                .loose_bvar_range
                .max(self.expr_hot[arg_id.0 as usize].loose_bvar_range)
        };
        let id = self.push_raw_expr(
            ExprHot {
                tag: ExprTag::App,
                flags,
                loose_bvar_range,
                a: fn_id.0,
                b: arg_id.0,
                c: 0,
            },
            uses,
        );
        if !self.skip_expr_side_caches {
            self.mark_adjacent_if_next(fn_id, arg_id, id);
        }
        id
    }

    #[inline]
    pub fn push_uninterned_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        let uses = self.expr_uses[domain_ty.0 as usize]
            | expr_uses::under_binder(self.expr_uses[body.0 as usize]);
        let flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let loose_bvar_range = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            self.expr_hot[domain_ty.0 as usize]
                .loose_bvar_range
                .max(dec_loose(self.expr_hot[body.0 as usize].loose_bvar_range))
        };
        let idx = self.cold_binders.len() as u32;
        self.cold_binders.push(ColdBinder {
            name: binder_name,
            info: binder_info,
        });
        let id = self.push_raw_expr(
            ExprHot {
                tag: ExprTag::Lam,
                flags,
                loose_bvar_range,
                a: domain_ty.0,
                b: body.0,
                c: idx,
            },
            uses,
        );
        if !self.skip_expr_side_caches {
            self.mark_adjacent_if_next(domain_ty, body, id);
        }
        id
    }

    #[inline]
    pub fn push_uninterned_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        let uses = self.expr_uses[domain_ty.0 as usize]
            | expr_uses::under_binder(self.expr_uses[body.0 as usize]);
        let flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let loose_bvar_range = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            self.expr_hot[domain_ty.0 as usize]
                .loose_bvar_range
                .max(dec_loose(self.expr_hot[body.0 as usize].loose_bvar_range))
        };
        let idx = self.cold_binders.len() as u32;
        self.cold_binders.push(ColdBinder {
            name: binder_name,
            info: binder_info,
        });
        let id = self.push_raw_expr(
            ExprHot {
                tag: ExprTag::ForallE,
                flags,
                loose_bvar_range,
                a: domain_ty.0,
                b: body.0,
                c: idx,
            },
            uses,
        );
        if !self.skip_expr_side_caches {
            self.mark_adjacent_if_next(domain_ty, body, id);
        }
        id
    }

    #[inline]
    pub fn push_uninterned_let(
        &mut self,
        _binder_name: NameId,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> ExprId {
        let uses = self.expr_uses[ty.0 as usize]
            | self.expr_uses[value.0 as usize]
            | expr_uses::under_binder(self.expr_uses[body.0 as usize]);
        let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        if non_dep {
            flags |= expr_flags::NON_DEP_LET;
        }
        let loose = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            self.expr_hot[ty.0 as usize]
                .loose_bvar_range
                .max(self.expr_hot[value.0 as usize].loose_bvar_range)
                .max(dec_loose(self.expr_hot[body.0 as usize].loose_bvar_range))
        };
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::LetE,
                flags,
                loose_bvar_range: loose,
                a: ty.0,
                b: value.0,
                c: body.0,
            },
            uses,
        )
    }

    #[inline]
    pub fn push_uninterned_nat_u64(&mut self, v: u64) -> ExprId {
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: v as u32,
                b: (v >> 32) as u32,
                c: 0,
            },
            0,
        )
    }

    #[inline]
    pub fn push_uninterned_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.push_uninterned_nat_u64(small);
        }
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: 0,
                b: 0,
                c: idx + 1,
            },
            0,
        )
    }

    #[inline]
    pub fn push_uninterned_str(&mut self, s: &str) -> ExprId {
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::LitStr,
                flags: 0,
                loose_bvar_range: 0,
                a: idx,
                b: 0,
                c: 0,
            },
            0,
        )
    }

    #[inline]
    pub fn push_uninterned_bytes(&mut self, b: &[u8]) -> ExprId {
        let idx = self.cold_bytes.len() as u32;
        self.cold_bytes.push(b.into());
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::LitBytes,
                flags: 0,
                loose_bvar_range: 0,
                a: idx,
                b: 0,
                c: 0,
            },
            0,
        )
    }

    #[inline]
    pub fn push_uninterned_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> ExprId {
        let uses = self.expr_uses[struct_expr.0 as usize];
        let flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let loose_bvar_range = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            self.expr_hot[struct_expr.0 as usize].loose_bvar_range
        };
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::Proj,
                flags,
                loose_bvar_range,
                a: struct_name.0,
                b: field_idx,
                c: struct_expr.0,
            },
            uses,
        )
    }

    #[inline]
    pub fn push_uninterned_mdata(&mut self, inner: ExprId) -> ExprId {
        let uses = self.expr_uses[inner.0 as usize];
        let flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let loose_bvar_range = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            self.expr_hot[inner.0 as usize].loose_bvar_range
        };
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::MData,
                flags,
                loose_bvar_range,
                a: inner.0,
                b: 0,
                c: 0,
            },
            uses,
        )
    }

    #[inline]
    pub fn push_uninterned_fvar(&mut self, fvar: FVarId) -> ExprId {
        self.push_raw_expr(
            ExprHot {
                tag: ExprTag::FVar,
                flags: expr_flags::HAS_FVAR,
                loose_bvar_range: 0,
                a: fvar.0,
                b: 0,
                c: 0,
            },
            0,
        )
    }

    /// Unified entry point for interning any expression node.
    pub fn intern_expr(&mut self, input: ExprInput<'_>) -> ExprId {
        match input {
            ExprInput::BVar(idx) => self.intern_bvar(idx),
            ExprInput::Sort(lvl) => self.intern_sort(lvl),
            ExprInput::Const { name, levels } => self.intern_const(name, levels),
            ExprInput::App { fn_id, arg_id } => self.intern_app(fn_id, arg_id),
            ExprInput::Lam {
                binder_name,
                domain_ty,
                body,
                binder_info,
            } => self.intern_lam(binder_name, domain_ty, body, binder_info),
            ExprInput::ForallE {
                binder_name,
                domain_ty,
                body,
                binder_info,
            } => self.intern_forall(binder_name, domain_ty, body, binder_info),
            ExprInput::LetE {
                binder_name,
                ty,
                value,
                body,
                non_dep,
            } => self.intern_let(binder_name, ty, value, body, non_dep),
            ExprInput::LitNatU64(v) => self.intern_nat_u64(v),
            ExprInput::LitNatBig(v) => self.intern_nat_big(v),
            ExprInput::LitStr(s) => self.intern_str(s),
            ExprInput::LitBytes(b) => self.intern_bytes(b),
            ExprInput::Proj {
                struct_name,
                field_idx,
                struct_expr,
            } => self.intern_proj(struct_name, field_idx, struct_expr),
            ExprInput::MData { inner } => self.intern_mdata(inner),
            ExprInput::FVar(fvar) => self.intern_fvar(fvar),
        }
    }

    pub fn intern_bvar(&mut self, idx: u32) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::BVar, idx);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::BVar && e.a == idx
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let loose = idx.saturating_add(1).min(u16::MAX as u32) as u16;
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::BVar,
                flags: 0,
                loose_bvar_range: loose,
                a: idx,
                b: 0,
                c: 0,
            },
            expr_uses::bvar(idx),
        )
    }

    pub fn intern_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::Sort, level.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::Sort && e.a == level.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let has_param = self.level_has_param[level.0 as usize];
        let flags = if has_param {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        let uses = if has_param { expr_uses::OPEN_LEVELS } else { 0 };
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::Sort,
                flags,
                loose_bvar_range: 0,
                a: level.0,
                b: 0,
                c: 0,
            },
            uses,
        )
    }

    pub fn intern_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        debug_assert!((name.0 as usize) < self.names.len());
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_const(name, levels);
        let expr_hot = &self.expr_hot;
        let cold_levels = &self.cold_levels;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            if e.tag != ExprTag::Const || e.a != name.0 || (e.c as usize) != levels.len() {
                return false;
            }
            let start = e.b as usize;
            &cold_levels[start..start + levels.len()] == levels
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };

        let mut flags = 0u8;
        for &l in levels {
            if self.level_has_param[l.0 as usize] {
                flags |= expr_flags::HAS_LEVEL_PARAM;
                break;
            }
        }
        let end = self
            .cold_levels
            .len()
            .checked_add(levels.len())
            .expect("GlobalArena cold_levels length overflow");
        assert!(
            end <= u32::MAX as usize,
            "GlobalArena cold_levels exceeds u32::MAX ({end})"
        );
        let start = self.cold_levels.len() as u32;
        let len = levels.len() as u32;
        self.cold_levels.extend_from_slice(levels);
        let uses = if flags != 0 {
            expr_uses::OPEN_LEVELS
        } else {
            0
        };
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::Const,
                flags,
                loose_bvar_range: 0,
                a: name.0,
                b: start,
                c: len,
            },
            uses,
        )
    }

    #[inline]
    fn adjacent_pair(
        &self,
        index: usize,
        tag: ExprTag,
        left: ExprId,
        right: ExprId,
    ) -> Option<ExprId> {
        if self.adjacent_pairs.get(index / 64)? & (1 << (index % 64)) == 0 {
            return None;
        }
        let e = self.expr_hot.get(index)?;
        (e.tag == tag && e.a == left.0 && e.b == right.0).then_some(ExprId(index as u32))
    }

    #[inline]
    fn intern_pair(&mut self, kind: BinaryExpr, left: ExprId, right: ExprId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        // Child IDs precede every parent. If the newest child is the
        // current tail, this pair cannot already have a parent of this tag.
        // Otherwise check the unique adjacent candidate before hashing.
        let next = left.0.max(right.0) as usize + 1;
        let tag = kind.tag();
        let probe = if next == self.expr_hot.len() {
            None
        } else {
            if let Some(id) = self.adjacent_pair(next, tag, left, right) {
                return id;
            }
            let h = hash_expr_u32_2(tag, left.0, right.0);
            let exprs = &self.expr_hot;
            match self.expr_table.find_or_slot(h, |slot| {
                let e = exprs[slot as usize];
                e.tag == tag && e.a == left.0 && e.b == right.0
            }) {
                Ok(id) => return ExprId(id),
                Err(idx) => Some((idx, h)),
            }
        };
        let hot = kind.record(
            left,
            right,
            self.expr_hot[left.0 as usize],
            self.expr_hot[right.0 as usize],
            &mut self.cold_binders,
        );
        let left_uses = self.get_expr_uses(left);
        let right_uses = self.get_expr_uses(right);
        let uses = match kind {
            BinaryExpr::App => left_uses | right_uses,
            BinaryExpr::Lam(_) | BinaryExpr::Forall(_) => {
                left_uses | expr_uses::under_binder(right_uses)
            }
        };
        if let Some((idx, h)) = probe {
            return self.push_new_expr_at(idx, h, hot, uses);
        }
        assert!(
            next < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        if next / 64 >= self.adjacent_pairs.len() {
            self.adjacent_pairs.resize(next / 64 + 1, 0);
        }
        self.adjacent_pairs[next / 64] |= 1 << (next % 64);
        self.expr_hot.push(hot);
        self.expr_uses.push(uses);
        ExprId(next as u32)
    }

    pub fn intern_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        self.intern_pair(BinaryExpr::App, fn_id, arg_id)
    }

    /// Intern `Lam` ignoring binder name and info for equality.
    pub fn intern_lam(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        self.intern_pair(
            BinaryExpr::Lam(ColdBinder {
                name: binder_name,
                info: binder_info,
            }),
            domain_ty,
            body,
        )
    }

    /// Intern `ForallE` ignoring binder name and info for equality.
    pub fn intern_forall(
        &mut self,
        binder_name: NameId,
        domain_ty: ExprId,
        body: ExprId,
        binder_info: BinderInfo,
    ) -> ExprId {
        self.intern_pair(
            BinaryExpr::Forall(ColdBinder {
                name: binder_name,
                info: binder_info,
            }),
            domain_ty,
            body,
        )
    }

    /// Intern `LetE`. Hash-Consing strictly ignores `binder_name`; preserves `non_dep` flag.
    pub fn intern_let(
        &mut self,
        _binder_name: NameId,
        ty: ExprId,
        value: ExprId,
        body: ExprId,
        non_dep: bool,
    ) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_let(ty, value, body, non_dep);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LetE
                && e.a == ty.0
                && e.b == value.0
                && e.c == body.0
                && ((e.flags & expr_flags::NON_DEP_LET) != 0) == non_dep
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let t = self.expr_hot[ty.0 as usize];
        let v = self.expr_hot[value.0 as usize];
        let b = self.expr_hot[body.0 as usize];
        let mut flags = (t.flags | v.flags | b.flags) & PROP_FLAGS;
        if non_dep {
            flags |= expr_flags::NON_DEP_LET;
        }
        let loose = t
            .loose_bvar_range
            .max(v.loose_bvar_range)
            .max(dec_loose(b.loose_bvar_range));
        let uses = self.get_expr_uses(ty)
            | self.get_expr_uses(value)
            | expr_uses::under_binder(self.get_expr_uses(body));
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::LetE,
                flags,
                loose_bvar_range: loose,
                a: ty.0,
                b: value.0,
                c: body.0,
            },
            uses,
        )
    }

    /// Intern an inline `u64` natural number literal (`c == 0`).
    pub fn intern_nat_u64(&mut self, v: u64) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let lo = v as u32;
        let hi = (v >> 32) as u32;
        let h = hash_expr_nat_u64(v);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitNat && e.c == 0 && e.a == lo && e.b == hi
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: lo,
                b: hi,
                c: 0,
            },
            0,
        )
    }

    /// Intern an arbitrary-precision `BigUint` natural literal.
    /// Automatically canonicalizes values `<= u64::MAX` to the inline `u64` representation.
    pub fn intern_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.intern_nat_u64(small);
        }
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_nat_big(v);
        let expr_hot = &self.expr_hot;
        let cold_bignats = &self.cold_bignats;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitNat && e.c != 0 && &cold_bignats[(e.c - 1) as usize] == v
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::LitNat,
                flags: 0,
                loose_bvar_range: 0,
                a: 0,
                b: 0,
                c: idx + 1,
            },
            0,
        )
    }

    /// Zero-allocation-on-hit interning for string literal expressions.
    pub fn intern_str(&mut self, s: &str) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_str(s);
        let expr_hot = &self.expr_hot;
        let cold_strings = &self.cold_strings;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitStr && cold_strings[e.a as usize].as_ref() == s
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::LitStr,
                flags: 0,
                loose_bvar_range: 0,
                a: idx,
                b: 0,
                c: 0,
            },
            0,
        )
    }

    /// Zero-allocation-on-hit interning for byte array literal expressions (`lean4export` 3.2.0).
    pub fn intern_bytes(&mut self, b: &[u8]) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_bytes(b);
        let expr_hot = &self.expr_hot;
        let cold_bytes = &self.cold_bytes;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::LitBytes && cold_bytes[e.a as usize].as_ref() == b
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bytes.len() as u32;
        self.cold_bytes.push(b.into());
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::LitBytes,
                flags: 0,
                loose_bvar_range: 0,
                a: idx,
                b: 0,
                c: 0,
            },
            0,
        )
    }

    pub fn intern_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_3(ExprTag::Proj, struct_name.0, field_idx, struct_expr.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::Proj
                && e.a == struct_name.0
                && e.b == field_idx
                && e.c == struct_expr.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let s = self.expr_hot[struct_expr.0 as usize];
        let uses = self.get_expr_uses(struct_expr);
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::Proj,
                flags: s.flags & PROP_FLAGS,
                loose_bvar_range: s.loose_bvar_range,
                a: struct_name.0,
                b: field_idx,
                c: struct_expr.0,
            },
            uses,
        )
    }

    pub fn intern_mdata(&mut self, inner: ExprId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::MData, inner.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::MData && e.a == inner.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let e = self.expr_hot[inner.0 as usize];
        let uses = self.get_expr_uses(inner);
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::MData,
                flags: e.flags & PROP_FLAGS,
                loose_bvar_range: e.loose_bvar_range,
                a: inner.0,
                b: 0,
                c: 0,
            },
            uses,
        )
    }

    /// Intern a kernel-internal local free variable (`FVarId`).
    pub fn intern_fvar(&mut self, fvar: FVarId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::FVar, fvar.0);
        let expr_hot = &self.expr_hot;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let e = expr_hot[slot as usize];
            e.tag == ExprTag::FVar && e.a == fvar.0
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        self.push_new_expr_at(
            empty_idx,
            h,
            ExprHot {
                tag: ExprTag::FVar,
                flags: expr_flags::HAS_FVAR,
                loose_bvar_range: 0,
                a: fvar.0,
                b: 0,
                c: 0,
            },
            0,
        )
    }

    // -------------------------------------------------------------------------
    // Fast Hot/Cold Expression Query Methods
    // -------------------------------------------------------------------------

    #[inline]
    pub fn get_expr(&self, id: ExprId) -> ExprHot {
        self.expr_hot[id.0 as usize]
    }

    #[inline]
    pub fn get_expr_ref(&self, id: ExprId) -> &ExprHot {
        &self.expr_hot[id.0 as usize]
    }

    #[inline]
    pub fn get_const_levels(&self, id: ExprId) -> &[LevelId] {
        let hot = self.expr_hot[id.0 as usize];
        self.get_const_levels_from_hot(hot)
    }

    #[inline]
    pub fn get_const_levels_from_hot(&self, hot: ExprHot) -> &[LevelId] {
        debug_assert_eq!(hot.tag, ExprTag::Const);
        let start = hot.b as usize;
        let len = hot.c as usize;
        &self.cold_levels[start..start + len]
    }

    #[inline]
    pub fn get_binder(&self, cold_idx: u32) -> ColdBinder {
        self.cold_binders[cold_idx as usize]
    }

    #[inline]
    pub fn get_expr_binder(&self, id: ExprId) -> Option<ColdBinder> {
        let hot = self.expr_hot[id.0 as usize];
        match hot.tag {
            ExprTag::Lam | ExprTag::ForallE => Some(self.cold_binders[hot.c as usize]),
            ExprTag::BVar
            | ExprTag::Sort
            | ExprTag::Const
            | ExprTag::App
            | ExprTag::LetE
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::LitBytes
            | ExprTag::Proj
            | ExprTag::MData
            | ExprTag::FVar => None,
        }
    }

    #[inline]
    pub fn get_lit_nat_u64(&self, id: ExprId) -> Option<u64> {
        let hot = self.expr_hot[id.0 as usize];
        if hot.tag == ExprTag::LitNat && hot.c == 0 {
            Some(((hot.b as u64) << 32) | (hot.a as u64))
        } else {
            None
        }
    }

    #[inline]
    pub fn get_lit_bignat(&self, id: ExprId) -> Option<&BigUint> {
        let hot = self.expr_hot[id.0 as usize];
        if hot.tag == ExprTag::LitNat && hot.c != 0 {
            Some(&self.cold_bignats[(hot.c - 1) as usize])
        } else {
            None
        }
    }

    #[inline]
    pub fn get_lit_str(&self, id: ExprId) -> &str {
        let hot = self.expr_hot[id.0 as usize];
        debug_assert_eq!(hot.tag, ExprTag::LitStr);
        &self.cold_strings[hot.a as usize]
    }

    #[inline]
    pub fn get_lit_bytes(&self, id: ExprId) -> &[u8] {
        let hot = self.expr_hot[id.0 as usize];
        debug_assert_eq!(hot.tag, ExprTag::LitBytes);
        &self.cold_bytes[hot.a as usize]
    }

    #[inline]
    pub fn set_ind_v320_flags(&mut self, name: NameId, flags: u8) {
        if flags != 0 {
            self.ind_v320_flags.insert(name, flags);
        }
    }

    #[inline]
    pub fn ind_v320_flags(&self, name: NameId) -> u8 {
        self.ind_v320_flags.get(&name).copied().unwrap_or(0)
    }

    #[inline]
    pub fn expr_has_level_param(&self, id: ExprId) -> bool {
        (self.expr_hot[id.0 as usize].flags & expr_flags::HAS_LEVEL_PARAM) != 0
    }

    #[inline]
    pub fn expr_is_closed(&self, id: ExprId) -> bool {
        self.expr_hot[id.0 as usize].loose_bvar_range == 0
    }

    #[inline]
    pub fn loose_bvar_range(&self, id: ExprId) -> u16 {
        self.expr_hot[id.0 as usize].loose_bvar_range
    }

    // -------------------------------------------------------------------------
    // Declarations & Precomputed `used_args`
    // -------------------------------------------------------------------------

    /// Append a declaration and index its first occurrence in `decl_by_name`.
    pub fn push_decl(&mut self, decl: Decl) -> DeclId {
        let id = DeclId(self.decls.len() as u32);
        let name = decl.name();
        self.decls.push(decl);
        // Keep the first occurrence so Role 3 (`decl.rs`) can detect duplicate decl names cleanly.
        self.decl_by_name.entry(name).or_insert(id);
        id
    }

    /// Append an atomic `inductive` declaration block (`types`, `ctors`, `recs`) and record its span.
    pub fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) -> InductiveBlockSpan {
        let types_start = self.decls.len() as u32;
        for t in types {
            self.push_decl(Decl::Inductive(t));
        }
        let types_end = self.decls.len() as u32;

        let ctors_start = types_end;
        for c in ctors {
            self.push_decl(Decl::Constructor(c));
        }
        let ctors_end = self.decls.len() as u32;

        let recs_start = ctors_end;
        for r in recs {
            self.push_decl(Decl::Recursor(r));
        }
        let recs_end = self.decls.len() as u32;

        let span = InductiveBlockSpan {
            types_start,
            types_end,
            ctors_start,
            ctors_end,
            recs_start,
            recs_end,
        };
        self.inductive_blocks.push(span);
        span
    }

    #[inline]
    pub fn get_decl(&self, id: DeclId) -> &Decl {
        &self.decls[id.0 as usize]
    }

    #[inline]
    pub fn get_decl_id(&self, name: NameId) -> Option<DeclId> {
        self.decl_by_name.get(&name).copied()
    }

    #[inline]
    pub fn get_decl_by_name(&self, name: NameId) -> Option<(DeclId, &Decl)> {
        let id = self.decl_by_name.get(&name).copied()?;
        Some((id, &self.decls[id.0 as usize]))
    }

    #[inline]
    pub fn num_names(&self) -> usize {
        self.names.len()
    }

    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    pub fn num_exprs(&self) -> usize {
        self.expr_hot.len()
    }

    #[inline]
    pub fn num_decls(&self) -> usize {
        self.decls.len()
    }

    // -------------------------------------------------------------------------
    // Incremental Checkpoint & Zero-Leak Rollback
    // -------------------------------------------------------------------------

    /// Capture exact watermarks across all primary tables and cold pools.
    #[inline]
    pub fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint {
            names_len: self.names.len(),
            levels_len: self.levels.len(),
            exprs_len: self.expr_hot.len(),
            cold_binders_len: self.cold_binders.len(),
            cold_levels_len: self.cold_levels.len(),
            cold_bignats_len: self.cold_bignats.len(),
            cold_strings_len: self.cold_strings.len(),
            cold_bytes_len: self.cold_bytes.len(),
            decls_len: self.decls.len(),
            inductive_blocks_len: self.inductive_blocks.len(),
            extra_theorems_len: self.extra_theorems.len(),
        }
    }

    /// Roll back `GlobalArena` to `ckpt`, purging all interned entries `>= ckpt`
    /// without tombstones or dangling references.
    pub fn rollback(&mut self, ckpt: ArenaCheckpoint) {
        assert!(
            ckpt.names_len >= 1 && ckpt.names_len <= self.names.len(),
            "ArenaCheckpoint names_len ({}) out of bounds (1..={})",
            ckpt.names_len,
            self.names.len()
        );
        assert!(
            ckpt.levels_len >= 1
                && ckpt.levels_len <= self.levels.len()
                && ckpt.levels_len <= self.level_has_param.len(),
            "ArenaCheckpoint levels_len ({}) out of bounds (1..={})",
            ckpt.levels_len,
            self.levels.len()
        );
        assert!(
            ckpt.exprs_len <= self.expr_hot.len(),
            "ArenaCheckpoint exprs_len ({}) out of bounds (<= {})",
            ckpt.exprs_len,
            self.expr_hot.len()
        );
        assert!(
            ckpt.cold_binders_len <= self.cold_binders.len(),
            "ArenaCheckpoint cold_binders_len ({}) out of bounds (<= {})",
            ckpt.cold_binders_len,
            self.cold_binders.len()
        );
        assert!(
            ckpt.cold_levels_len <= self.cold_levels.len(),
            "ArenaCheckpoint cold_levels_len ({}) out of bounds (<= {})",
            ckpt.cold_levels_len,
            self.cold_levels.len()
        );
        assert!(
            ckpt.cold_bignats_len <= self.cold_bignats.len(),
            "ArenaCheckpoint cold_bignats_len ({}) out of bounds (<= {})",
            ckpt.cold_bignats_len,
            self.cold_bignats.len()
        );
        assert!(
            ckpt.cold_strings_len <= self.cold_strings.len(),
            "ArenaCheckpoint cold_strings_len ({}) out of bounds (<= {})",
            ckpt.cold_strings_len,
            self.cold_strings.len()
        );
        assert!(
            ckpt.cold_bytes_len <= self.cold_bytes.len(),
            "ArenaCheckpoint cold_bytes_len ({}) out of bounds (<= {})",
            ckpt.cold_bytes_len,
            self.cold_bytes.len()
        );
        assert!(
            ckpt.decls_len <= self.decls.len(),
            "ArenaCheckpoint decls_len ({}) out of bounds (<= {})",
            ckpt.decls_len,
            self.decls.len()
        );
        assert!(
            ckpt.inductive_blocks_len <= self.inductive_blocks.len(),
            "ArenaCheckpoint inductive_blocks_len ({}) out of bounds (<= {})",
            ckpt.inductive_blocks_len,
            self.inductive_blocks.len()
        );
        assert!(
            ckpt.extra_theorems_len <= self.extra_theorems.len(),
            "ArenaCheckpoint extra_theorems_len ({}) out of bounds (<= {})",
            ckpt.extra_theorems_len,
            self.extra_theorems.len()
        );

        let old_names_len = self.names.len();
        let names = &self.names;
        self.name_table.rollback_range(
            1,
            ckpt.names_len,
            old_names_len,
            |_| true,
            |slot| hash_name_node(&names[slot as usize]),
        );

        let old_levels_len = self.levels.len();
        let levels = &self.levels;
        self.level_table.rollback_range(
            1,
            ckpt.levels_len,
            old_levels_len,
            |_| true,
            |slot| hash_level_node(levels[slot as usize]),
        );

        let old_exprs_len = self.expr_hot.len();
        if self.skip_expr_side_caches
            && self.expr_table.len == 0
            && self.expr_table.slots.is_empty()
        {
            // Pure uninterned mode: O(1) rollback with zero hash-table or side-cache scanning.
            debug_assert!(self.adjacent_pairs.is_empty());
        } else {
            let expr_hot = &self.expr_hot;
            let cold_levels = &self.cold_levels;
            let cold_bignats = &self.cold_bignats;
            let cold_strings = &self.cold_strings;
            let cold_bytes = &self.cold_bytes;
            let adjacent = &mut self.adjacent_pairs;
            self.expr_table.rollback_range(
                0,
                ckpt.exprs_len,
                old_exprs_len,
                |id| {
                    !adjacent
                        .get(id / 64)
                        .is_some_and(|word| word & (1 << (id % 64)) != 0)
                },
                |slot| {
                    Self::rehash_expr_slot(
                        expr_hot,
                        cold_levels,
                        cold_bignats,
                        cold_strings,
                        cold_bytes,
                        slot,
                    )
                },
            );
            adjacent.truncate(ckpt.exprs_len.div_ceil(64));
            if let Some(word) = adjacent.get_mut(ckpt.exprs_len / 64) {
                *word &= (1 << (ckpt.exprs_len % 64)) - 1;
            }
        }

        let old_decls_len = self.decls.len();
        if old_decls_len > ckpt.decls_len {
            if ckpt.decls_len == 0 {
                self.decl_by_name.clear();
                self.ind_v320_flags.clear();
            } else {
                let delta = old_decls_len - ckpt.decls_len;
                if delta.saturating_mul(2) >= self.decl_by_name.len() {
                    self.decl_by_name
                        .retain(|_, did| (did.0 as usize) < ckpt.decls_len);
                    if !self.ind_v320_flags.is_empty() {
                        let decl_by_name = &self.decl_by_name;
                        self.ind_v320_flags
                            .retain(|name, _| decl_by_name.contains_key(name));
                    }
                } else {
                    for idx in ckpt.decls_len..old_decls_len {
                        let name = self.decls[idx].name();
                        if let Some(&did) = self.decl_by_name.get(&name) {
                            if (did.0 as usize) >= ckpt.decls_len {
                                self.decl_by_name.remove(&name);
                                self.ind_v320_flags.remove(&name);
                            }
                        }
                    }
                }
            }
        }

        self.names.truncate(ckpt.names_len);
        self.levels.truncate(ckpt.levels_len);
        self.level_has_param.truncate(ckpt.levels_len);
        self.expr_hot.truncate(ckpt.exprs_len);
        self.expr_uses.truncate(ckpt.exprs_len);
        self.cold_binders.truncate(ckpt.cold_binders_len);
        self.cold_levels.truncate(ckpt.cold_levels_len);
        self.cold_bignats.truncate(ckpt.cold_bignats_len);
        self.cold_strings.truncate(ckpt.cold_strings_len);
        self.cold_bytes.truncate(ckpt.cold_bytes_len);
        self.decls.truncate(ckpt.decls_len);
        self.inductive_blocks.truncate(ckpt.inductive_blocks_len);
        self.extra_theorems.truncate(ckpt.extra_theorems_len);
        #[inline]
        fn maybe_shrink_vec<T>(v: &mut Vec<T>, base_len: usize, slack: usize) {
            // Retain modest headroom (+50% + slack) so normal consecutive waves avoid realloc
            // ping-pong and allocator huge-segment fragmentation, while reclaiming outlier spikes.
            let max_cap = base_len.saturating_add(base_len / 2).saturating_add(slack);
            if v.capacity() > max_cap {
                let target = base_len.saturating_add(base_len / 4).saturating_add(slack);
                v.shrink_to(target);
            }
        }

        maybe_shrink_vec(&mut self.names, ckpt.names_len, 16_384);
        maybe_shrink_vec(&mut self.levels, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.level_has_param, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.expr_hot, ckpt.exprs_len, 65_536);
        maybe_shrink_vec(&mut self.expr_uses, ckpt.exprs_len, 65_536);
        maybe_shrink_vec(&mut self.adjacent_pairs, ckpt.exprs_len.div_ceil(64), 1024);
        maybe_shrink_vec(&mut self.cold_binders, ckpt.cold_binders_len, 16_384);
        maybe_shrink_vec(&mut self.cold_levels, ckpt.cold_levels_len, 16_384);
        maybe_shrink_vec(&mut self.cold_bignats, ckpt.cold_bignats_len, 4_096);
        maybe_shrink_vec(&mut self.cold_strings, ckpt.cold_strings_len, 4_096);
        maybe_shrink_vec(&mut self.cold_bytes, ckpt.cold_bytes_len, 4_096);
        maybe_shrink_vec(&mut self.decls, ckpt.decls_len, 4_096);
        maybe_shrink_vec(&mut self.inductive_blocks, ckpt.inductive_blocks_len, 4_096);
        maybe_shrink_vec(&mut self.extra_theorems, ckpt.extra_theorems_len, 4_096);

        let decl_map_max = ckpt
            .decls_len
            .saturating_add(ckpt.decls_len / 2)
            .saturating_add(4_096);
        if self.decl_by_name.capacity() > decl_map_max {
            let decl_map_target = ckpt
                .decls_len
                .saturating_add(ckpt.decls_len / 4)
                .saturating_add(4_096);
            self.decl_by_name.shrink_to(decl_map_target);
        }

        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_grow_reads_ids_in_order_even_across_fingerprint_widening() {
        let hash = |id: u32| mix64(u64::from(id));
        let first = PACKED_ID_MASK - 16;
        let end = PACKED_ID_MASK + 16;
        let mut table = InternTable::default();
        for id in first..end {
            table.insert_unique(hash(id), id, hash);
        }
        let next = std::cell::Cell::new(first);
        table.grow(128, |id| {
            assert_eq!(id, next.get());
            next.set(id + 1);
            hash(id)
        });
        assert_eq!(next.get(), end);
        for id in first..end {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
    }

    #[test]
    fn grow_does_not_invent_ids_when_a_duplicate_hides_a_hole() {
        let hash = |id: u32| mix64(u64::from(id));
        let mut table = InternTable::default();
        // A repeated ID paired with a hole defeats a min/max/count test.
        for id in [1, 2, 2, 4] {
            let empty = table.find_or_slot(hash(id), |_| false).unwrap_err();
            table.insert_at_or_grow(empty, hash(id), id, hash);
        }
        table.grow(128, |id| {
            assert_ne!(id, 3);
            hash(id)
        });
        let mut ids: Vec<_> = table
            .slots
            .iter()
            .copied()
            .filter(|&slot| slot != EMPTY_SLOT)
            .map(|slot| slot & table.id_mask)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, [1, 2, 2, 4]);

        table.clear_slots();
        for id in 0..32 {
            table.insert_unique(hash(id), id, hash);
        }
        table.rollback_range(0, 27, 32, |_| true, hash);
        assert_eq!(table.dense_start, 0);
        assert!(table.remove(hash(4), 4, hash));
        assert_eq!(table.dense_start, EMPTY_SLOT);
    }

    #[test]
    fn implicit_pairs_preserve_order_tag_and_first_binder() {
        let mut arena = GlobalArena::new();
        let x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let y = arena.intern_name_str(NameId::ANONYMOUS, "y");
        let dom = arena.intern_sort(LevelId::ZERO);
        let mut pairs = Vec::new();
        for i in 0..384 {
            let b = arena.intern_bvar(i);
            let lam = arena.intern_lam(x, dom, b, BinderInfo::Default);
            let pi = arena.intern_forall(y, dom, b, BinderInfo::Implicit);
            let app = arena.intern_app(dom, b);
            let rev = arena.intern_app(b, dom);
            assert_eq!(lam.0, b.0 + 1);
            assert_eq!(arena.get_expr(lam).loose_bvar_range, i as u16);
            assert_eq!(arena.get_expr(app).loose_bvar_range, i as u16 + 1);
            assert_eq!(rev.0, lam.0 + 3);
            pairs.push((b, lam, pi, app, rev));
        }
        let mark = arena.checkpoint();
        for (b, lam, pi, app, rev) in pairs.into_iter().rev() {
            assert_eq!(arena.intern_lam(y, dom, b, BinderInfo::Implicit), lam);
            assert_eq!(arena.intern_forall(x, dom, b, BinderInfo::Default), pi);
            assert_eq!(arena.intern_app(dom, b), app);
            assert_eq!(arena.intern_app(b, dom), rev);
            assert_eq!(arena.get_expr_binder(lam).unwrap().name, x);
            assert_eq!(
                arena.get_expr_binder(pi).unwrap().info,
                BinderInfo::Implicit
            );
        }
        assert_eq!(arena.checkpoint(), mark);
    }

    #[test]
    fn implicit_pairs_rollback_masks_reused_and_unregistered_positions() {
        for n in [63, 64, 65, 127, 128, 129] {
            let mut arena = GlobalArena::new();
            let first = arena.intern_bvar(0);
            let kept = arena.intern_app(first, first);
            let other = arena.intern_app(first, kept);
            let hashed = arena.intern_app(kept, first);
            let mut tail = hashed;
            while arena.num_exprs() < n {
                tail = arena.intern_app(tail, first);
            }
            let mark = arena.checkpoint();
            for extra in [1, 2 * n] {
                let gone = arena.intern_app(tail, first);
                let raw = arena.get_expr(gone);
                let _ = arena.intern_app(first, tail);
                for i in 0..extra {
                    let _ = arena.intern_nat_u64(i as u64);
                }
                arena.rollback(mark);
                assert_eq!(arena.intern_app(first, first), kept);
                assert_eq!(arena.intern_app(first, kept), other);
                assert_eq!(arena.intern_app(kept, first), hashed);
                assert_eq!(arena.checkpoint(), mark);
                assert_eq!(arena.expr_table.len, 2);
                // A public vector append must not inherit a discarded adjacent_pairs bit.
                arena.expr_hot.push(raw);
                assert!(arena
                    .adjacent_pair(gone.0 as usize, ExprTag::App, tail, first)
                    .is_none());
                arena.expr_hot.pop();
                let new = arena.intern_forall(NameId::ANONYMOUS, tail, first, BinderInfo::Default);
                assert_eq!(new, gone);
                assert_eq!(
                    arena.adjacent_pair(gone.0 as usize, ExprTag::App, tail, first),
                    None
                );
                assert_eq!(
                    arena.adjacent_pair(gone.0 as usize, ExprTag::ForallE, tail, first),
                    Some(new)
                );
                arena.rollback(mark);
            }
        }
    }

    #[test]
    fn packed_fingerprints_filter_candidates_but_still_check_exact_ids() {
        // All keys collide in the same probe chain; several have the exact
        // same full hash. Fingerprints must never be treated as equality.
        let hash = |id: u32| ((id as u64 % 4) << 56) | 63;
        let mut table = InternTable::default();
        for id in 0..32 {
            table.insert_unique(hash(id), id, hash);
        }
        let mut comparisons = 0;
        assert_eq!(
            table.find((9u64 << 56) | 63, |_| {
                comparisons += 1;
                false
            }),
            None
        );
        assert_eq!(
            comparisons, 0,
            "different fingerprints must not read arena nodes"
        );
        for id in 0..32 {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
        assert!(table.remove(hash(16), 16, hash));
        table.grow(256, hash);
        for id in 0..32 {
            assert_eq!(
                table.find(hash(id), |candidate| candidate == id),
                (id != 16).then_some(id)
            );
        }
    }

    #[test]
    fn packed_table_widens_without_truncation_and_recompacts_after_rollback() {
        let hash = |id: u32| (0xffu64 << 56) | ((id as u64) << 6) | 63;
        let mut table = InternTable::default();
        let ids = [
            0,
            1,
            2,
            PACKED_ID_MASK - 1,
            PACKED_ID_MASK,
            PACKED_ID_MASK + 1,
            0x7fff_fffe,
            0x7fff_ffff,
            0x8000_0012,
            u32::MAX - 1,
        ];
        for &id in &ids[..4] {
            table.insert_unique(hash(id), id, hash);
        }
        assert_eq!(table.id_mask, PACKED_ID_MASK);
        assert!(table.slots.contains(&0xffff_fffe)); // Valid, not the empty sentinel.
        for &id in &ids[4..6] {
            table.insert_unique(hash(id), id, hash);
        }
        assert_eq!(table.id_mask, 0x01ff_ffff); // Seven fingerprint bits remain.
        for &id in &ids[..6] {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
        table.insert_unique(hash(ids[6]), ids[6], hash);
        assert_eq!(table.id_mask, 0x7fff_ffff); // One fingerprint bit remains.
        for &id in &ids[7..] {
            table.insert_unique(hash(id), id, hash);
        }
        assert_eq!(table.id_mask, u32::MAX);
        table.grow(128, hash);
        for &id in &ids {
            assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
        }
        assert!(table.remove(hash(0x8000_0012), 0x8000_0012, hash));
        assert_eq!(table.find(hash(0x8000_0012), |id| id == 0x8000_0012), None);
        table.rollback_range(0, 3, u32::MAX as usize, |_| true, hash);
        assert_eq!(table.id_mask, PACKED_ID_MASK);
        assert_eq!(table.len, 3);
        for &id in &ids {
            assert_eq!(
                table.find(hash(id), |candidate| candidate == id),
                (id < 3).then_some(id)
            );
        }
    }

    #[test]
    fn expr_hot_is_strictly_16_bytes() {
        assert_eq!(std::mem::size_of::<ExprHot>(), 16);
    }

    #[test]
    fn name_and_level_hash_consing() {
        let mut arena = GlobalArena::new();
        assert_eq!(arena.get_name(NameId::ANONYMOUS), &NameNode::Anonymous);
        assert_eq!(arena.get_level(LevelId::ZERO), LevelNode::Zero);
        assert!(!arena.level_has_param(LevelId::ZERO));

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_nat2 = arena.intern_name(NameNode::Str {
            parent: NameId::ANONYMOUS,
            s: "Nat".into(),
        });
        assert_eq!(n_nat, n_nat2);

        let n_add = arena.intern_name_str(n_nat, "add");
        let n_num = arena.intern_name_num(n_add, 42);
        let n_num2 = arena.intern_name_num(n_add, 42);
        assert_eq!(n_num, n_num2);
        assert_eq!(arena.format_name(n_num), "Nat.add.42");

        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let l1_dup = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        assert_eq!(l1, l1_dup);
        assert!(!arena.level_has_param(l1));

        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(n_u));
        assert!(arena.level_has_param(lu));
        let lmax = arena.intern_level(LevelNode::Max(l1, lu));
        let limax = arena.intern_level(LevelNode::IMax(lu, LevelId::ZERO));
        assert!(arena.level_has_param(lmax));
        assert!(arena.level_has_param(limax));
        assert_eq!(arena.intern_level(LevelNode::Max(l1, lu)), lmax);
    }

    #[test]
    fn expr_alpha_equiv_ignores_binder_name_and_info() {
        let mut arena = GlobalArena::new();
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);

        let lam_x = arena.intern_lam(nx, prop, b0, BinderInfo::Default);
        let lam_y = arena.intern_lam(ny, prop, b0, BinderInfo::Implicit);
        let lam_z = arena.intern_expr(ExprInput::Lam {
            binder_name: NameId::ANONYMOUS,
            domain_ty: prop,
            body: b0,
            binder_info: BinderInfo::InstImplicit,
        });
        assert_eq!(lam_x, lam_y);
        assert_eq!(lam_x, lam_z);
        // Only one cold binder should have been allocated for all 3 alpha-eq lambdas.
        assert_eq!(arena.cold_binders.len(), 1);

        let pi_x = arena.intern_forall(nx, prop, b0, BinderInfo::StrictImplicit);
        let pi_y = arena.intern_forall(ny, prop, b0, BinderInfo::Default);
        assert_eq!(pi_x, pi_y);
        assert_ne!(lam_x, pi_x);

        let let_x = arena.intern_let(nx, prop, prop, b0, false);
        let let_y = arena.intern_let(ny, prop, prop, b0, false);
        assert_eq!(let_x, let_y);
        let let_nondep = arena.intern_let(nx, prop, prop, b0, true);
        assert_ne!(let_x, let_nondep);
        assert_ne!(
            arena.get_expr(let_nondep).flags & expr_flags::NON_DEP_LET,
            0
        );
    }

    #[test]
    fn loose_bvar_range_and_has_level_param_flags() {
        let mut arena = GlobalArena::new();
        let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(nu));
        let sort_u = arena.intern_sort(lu);
        let sort_0 = arena.intern_sort(LevelId::ZERO);

        assert!(arena.expr_has_level_param(sort_u));
        assert!(!arena.expr_has_level_param(sort_0));
        assert!(arena.expr_is_closed(sort_u));

        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        assert_eq!(arena.loose_bvar_range(b0), 1);
        assert_eq!(arena.loose_bvar_range(b1), 2);

        // `fun (_ : Sort u) => #1` has loose_bvar_range = max(0, 2 - 1) = 1 and HAS_LEVEL_PARAM.
        let lam1 = arena.intern_lam(NameId::ANONYMOUS, sort_u, b1, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(lam1), 1);
        assert!(arena.expr_has_level_param(lam1));
        assert!(!arena.expr_is_closed(lam1));

        // Wrap in another lambda -> now closed!
        let lam2 = arena.intern_lam(NameId::ANONYMOUS, sort_0, lam1, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(lam2), 0);
        assert!(arena.expr_is_closed(lam2));
        assert!(arena.expr_has_level_param(lam2));

        // Sticky u16::MAX saturation check.
        let b_huge = arena.intern_bvar(70_000);
        assert_eq!(arena.loose_bvar_range(b_huge), u16::MAX);
        let lam_huge = arena.intern_lam(NameId::ANONYMOUS, sort_0, b_huge, BinderInfo::Default);
        assert_eq!(arena.loose_bvar_range(lam_huge), u16::MAX);

        // NON_DEP_LET must NOT propagate upward to enclosing App.
        let let_nd = arena.intern_let(NameId::ANONYMOUS, sort_0, sort_0, b0, true);
        let app_nd = arena.intern_app(let_nd, sort_0);
        assert_eq!(arena.get_expr(app_nd).flags & expr_flags::NON_DEP_LET, 0);

        // Const level params propagation & slice query.
        let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let c1 = arena.intern_const(nf, &[LevelId::ZERO, lu]);
        let c2 = arena.intern_const(nf, &[LevelId::ZERO, lu]);
        assert_eq!(c1, c2);
        assert!(arena.expr_has_level_param(c1));
        assert_eq!(arena.get_const_levels(c1), &[LevelId::ZERO, lu]);
    }

    #[test]
    fn literals_bignat_canonicalization_and_used_args() {
        let mut arena = GlobalArena::new();
        let n_small = arena.intern_nat_u64(42);
        let n_big_small = arena.intern_nat_big(&BigUint::from(42u32));
        assert_eq!(n_small, n_big_small);
        assert_eq!(arena.get_lit_nat_u64(n_small), Some(42));
        assert_eq!(arena.get_lit_bignat(n_small), None);

        let huge = BigUint::parse_bytes(b"18446744073709551616", 10).unwrap();
        let n_huge = arena.intern_nat_big(&huge);
        let n_huge2 = arena.intern_nat_big(&huge);
        assert_eq!(n_huge, n_huge2);
        assert_eq!(arena.get_lit_nat_u64(n_huge), None);
        assert_eq!(arena.get_lit_bignat(n_huge), Some(&huge));

        let s1 = arena.intern_str("hello");
        let s2 = arena.intern_str("hello");
        assert_eq!(s1, s2);
        assert_eq!(arena.get_lit_str(s1), "hello");

        // Test `used_args`: `fun (a : Prop) (b : a) (c : Prop) => a`
        // arg 0 = a (bvar 2), arg 1 = b (bvar 1, unused), arg 2 = c (bvar 0, unused).
        let prop = arena.intern_sort(LevelId::ZERO);
        let b0 = arena.intern_bvar(0);
        let b2 = arena.intern_bvar(2);
        let l2 = arena.intern_lam(NameId::ANONYMOUS, prop, b2, BinderInfo::Default);
        let l1 = arena.intern_lam(NameId::ANONYMOUS, b0, l2, BinderInfo::Default);
        let l0 = arena.intern_lam(NameId::ANONYMOUS, prop, l1, BinderInfo::Default);

        let nf = arena.intern_name_str(NameId::ANONYMOUS, "const_fn");
        let did = arena.push_decl(Decl::Definition {
            name: nf,
            level_params: Box::new([]),
            ty: prop,
            val: l0,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([nf]),
        });
        assert_eq!(arena.get_decl_id(nf), Some(did));
        assert_eq!(arena.get_decl(did).name(), nf);
    }

    #[test]
    fn rehash_stress_many_exprs() {
        let mut arena = GlobalArena::new();
        let mut ids = Vec::new();
        for i in 0..500u32 {
            ids.push(arena.intern_bvar(i));
        }
        for i in 0..500u32 {
            assert_eq!(arena.intern_bvar(i), ids[i as usize]);
        }
    }

    #[test]
    fn checkpoint_and_rollback_five_rounds_zero_leak_and_id_reproducibility() {
        let mut arena = GlobalArena::new();
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_add = arena.intern_name_str(n_nat, "add");
        let n_base_42 = arena.intern_name_num(n_nat, 42);
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let lu = arena.intern_level(LevelNode::Param(n_u));
        let lmax = arena.intern_level(LevelNode::Max(l1, lu));

        let b0 = arena.intern_bvar(0);
        let sort_0 = arena.intern_sort(LevelId::ZERO);
        let c_nat = arena.intern_const(n_nat, &[l1]);
        let app_base = arena.intern_app(c_nat, sort_0);
        let lam_base = arena.intern_lam(n_u, sort_0, b0, BinderInfo::Default);
        let pi_base = arena.intern_forall(n_u, sort_0, b0, BinderInfo::Implicit);
        let let_base = arena.intern_let(n_u, sort_0, sort_0, b0, true);
        let nat_u64_base = arena.intern_nat_u64(77);
        let big_base_val = BigUint::parse_bytes(b"99999999999999999999999999", 10).unwrap();
        let nat_big_base = arena.intern_nat_big(&big_base_val);
        let str_base = arena.intern_str("base_str");
        let proj_base = arena.intern_proj(n_nat, 0, c_nat);
        let mdata_base = arena.intern_mdata(app_base);
        let fvar_base = arena.intern_fvar(FVarId(3));

        let base_decl_id = arena.push_decl(Decl::Definition {
            name: n_add,
            level_params: Box::new([]),
            ty: sort_0,
            val: lam_base,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_add]),
        });
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_nat,
                level_params: Box::new([]),
                ty: sort_0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );

        let ckpt = arena.checkpoint();
        let base_wk = WellKnownNames::from_arena(&arena);
        let base_decl_by_name_len = arena.decl_by_name.len();
        assert_eq!(arena.name_table.len, ckpt.names_len - 1);
        assert_eq!(arena.level_table.len, ckpt.levels_len - 1);
        assert_eq!(arena.expr_table.len + 1, ckpt.exprs_len); // app_base is implicit
        assert_eq!(base_wk.nat, Some(n_nat));
        assert_eq!(base_wk.nat_add, Some(n_add));
        assert_eq!(base_wk.lean_trust_compiler, None);

        type RollbackRoundIds = (
            NameId,
            NameId,
            LevelId,
            ExprId,
            ExprId,
            ExprId,
            ExprId,
            DeclId,
        );
        let big_new_val = BigUint::parse_bytes(b"123456789012345678901234567890", 10).unwrap();
        let mut first_round_ids: Option<RollbackRoundIds> = None;

        for round in 0..5u32 {
            // Intern fresh names, including a well-known name and numeric segments.
            let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
            let n_trust = arena.intern_name_str(n_lean, "trustCompiler");
            let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TmpLemma");
            let n_tmp_num = arena.intern_name_num(n_tmp, 99);
            let l2 = arena.intern_level(LevelNode::Succ(l1));
            let l_tmp = arena.intern_level(LevelNode::IMax(l2, lmax));

            let e_const = arena.intern_const(n_tmp_num, &[l_tmp, l2]);
            let e_lam = arena.intern_lam(n_tmp, sort_0, e_const, BinderInfo::Default);
            let e_big = arena.intern_nat_big(&big_new_val);
            let e_str = arena.intern_str("ephemeral_kproof_str");
            let e_app = arena.intern_app(e_lam, e_str);

            // Duplicate base decl name must NOT overwrite base `decl_by_name` entry.
            let _dup_did = arena.push_decl(Decl::Axiom {
                name: n_add,
                level_params: Box::new([]),
                ty: sort_0,
                is_unsafe: false,
            });
            let d_tmp = arena.push_decl(Decl::Definition {
                name: n_tmp_num,
                level_params: Box::new([]),
                ty: sort_0,
                val: e_app,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_tmp_num]),
            });
            arena.push_inductive_block(
                vec![InductiveInfo {
                    name: n_tmp,
                    level_params: Box::new([]),
                    ty: sort_0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n_tmp]),
                    ctors: Box::new([]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![],
                vec![],
            );

            // Also intern extra round-specific symbol on odd rounds to exercise varied probe chains.
            if round % 2 == 1 {
                let extra = format!("Extra_{round}");
                let n_extra = arena.intern_name_str(NameId::ANONYMOUS, &extra);
                let _ = arena.intern_str(&extra);
                let _ = arena.intern_const(n_extra, &[l_tmp]);
            }

            let wk_during = WellKnownNames::from_arena(&arena);
            assert_eq!(wk_during.lean_trust_compiler, Some(n_trust));
            assert_eq!(arena.get_decl_id(n_tmp_num), Some(d_tmp));
            assert_eq!(arena.get_decl_id(n_add), Some(base_decl_id));

            let tuple = (
                n_trust, n_tmp_num, l_tmp, e_const, e_lam, e_big, e_str, d_tmp,
            );
            if let Some(expected) = first_round_ids {
                assert_eq!(tuple, expected, "round {round} must reproduce exact IDs");
            } else {
                first_round_ids = Some(tuple);
            }

            arena.rollback(ckpt);

            // Verify exact watermarks and zero stale table entries.
            assert_eq!(arena.checkpoint(), ckpt);
            assert_eq!(arena.names.len(), ckpt.names_len);
            assert_eq!(arena.levels.len(), ckpt.levels_len);
            assert_eq!(arena.level_has_param.len(), ckpt.levels_len);
            assert_eq!(arena.expr_hot.len(), ckpt.exprs_len);
            assert_eq!(arena.cold_binders.len(), ckpt.cold_binders_len);
            assert_eq!(arena.cold_levels.len(), ckpt.cold_levels_len);
            assert_eq!(arena.cold_bignats.len(), ckpt.cold_bignats_len);
            assert_eq!(arena.cold_strings.len(), ckpt.cold_strings_len);
            assert_eq!(arena.decls.len(), ckpt.decls_len);
            assert_eq!(arena.inductive_blocks.len(), ckpt.inductive_blocks_len);
            assert_eq!(arena.name_table.len, ckpt.names_len - 1);
            assert_eq!(arena.level_table.len, ckpt.levels_len - 1);
            assert_eq!(arena.expr_table.len + 1, ckpt.exprs_len); // app_base is implicit
            assert_eq!(arena.decl_by_name.len(), base_decl_by_name_len);

            // Rolled-back names/exprs/decls must be invisible (no dangling slots).
            assert_eq!(arena.lookup_name_path(&["Lean", "trustCompiler"]), None);
            assert_eq!(arena.lookup_name_str(NameId::ANONYMOUS, "TmpLemma"), None);
            assert!(!arena
                .cold_strings
                .iter()
                .any(|s| s.as_ref() == "ephemeral_kproof_str"));
            assert!(!arena.cold_bignats.contains(&big_new_val));
            assert_eq!(arena.get_decl_id(n_tmp_num), None);
            assert_eq!(arena.get_decl_id(n_add), Some(base_decl_id));
            let wk_after = WellKnownNames::from_arena(&arena);
            assert_eq!(wk_after.lean_trust_compiler, None);
            assert_eq!(wk_after.nat, base_wk.nat);
            assert_eq!(wk_after.nat_add, base_wk.nat_add);

            // All base entries must remain intact and resolve to their original IDs without growing.
            assert_eq!(arena.lookup_name_path(&["Nat", "add"]), Some(n_add));
            assert_eq!(arena.intern_name_num(n_nat, 42), n_base_42);
            assert_eq!(arena.intern_level(LevelNode::Max(l1, lu)), lmax);
            assert_eq!(arena.intern_const(n_nat, &[l1]), c_nat);
            assert_eq!(arena.intern_app(c_nat, sort_0), app_base);
            assert_eq!(
                arena.intern_lam(n_u, sort_0, b0, BinderInfo::Default),
                lam_base
            );
            assert_eq!(
                arena.intern_forall(n_u, sort_0, b0, BinderInfo::Implicit),
                pi_base
            );
            assert_eq!(arena.intern_let(n_u, sort_0, sort_0, b0, true), let_base);
            assert_eq!(arena.intern_nat_u64(77), nat_u64_base);
            assert_eq!(arena.intern_nat_big(&big_base_val), nat_big_base);
            assert_eq!(arena.intern_str("base_str"), str_base);
            assert_eq!(arena.intern_proj(n_nat, 0, c_nat), proj_base);
            assert_eq!(arena.intern_mdata(app_base), mdata_base);
            assert_eq!(arena.get_expr(fvar_base).tag, ExprTag::FVar);
            assert_eq!(arena.checkpoint(), ckpt);
        }

        // Idempotent rollback when already at checkpoint.
        arena.rollback(ckpt);
        assert_eq!(arena.checkpoint(), ckpt);
    }

    #[test]
    fn checkpoint_rollback_empty_bulk_shrink_and_probe_chain_integrity() {
        // 1. Empty checkpoint -> bulk intern (triggers grow + shrink) -> rollback to empty.
        let mut empty_arena = GlobalArena::new();
        let empty_ckpt = empty_arena.checkpoint();
        for i in 0..50_000u32 {
            let n = empty_arena.intern_name_str(NameId::ANONYMOUS, &format!("bulk_{i}"));
            let _ = empty_arena.intern_bvar(i);
            let _ = empty_arena.intern_level(LevelNode::Param(n));
        }
        empty_arena.rollback(empty_ckpt);
        assert_eq!(empty_arena.checkpoint(), empty_ckpt);
        assert_eq!(empty_arena.name_table.len, 0);
        assert_eq!(empty_arena.level_table.len, 0);
        assert_eq!(empty_arena.expr_table.len, 0);
        assert_eq!(
            empty_arena.lookup_name_str(NameId::ANONYMOUS, "bulk_0"),
            None
        );

        // 2. Dense base + interleaved probes -> partial O(delta) backward-shift rollback.
        let mut arena = GlobalArena::new();
        let mut base_names = Vec::new();
        let mut base_exprs = Vec::new();
        for i in 0..300u32 {
            let n = arena.intern_name_str(NameId::ANONYMOUS, &format!("keep_{i}"));
            let e = arena.intern_nat_u64(i as u64);
            base_names.push(n);
            base_exprs.push(e);
        }
        let ckpt = arena.checkpoint();
        for i in 300..360u32 {
            let _ = arena.intern_name_str(NameId::ANONYMOUS, &format!("drop_{i}"));
            let _ = arena.intern_nat_u64(i as u64);
        }
        arena.rollback(ckpt);
        assert_eq!(arena.name_table.len, 300);
        assert_eq!(arena.expr_table.len, 300);
        for (i, (&n, &e)) in base_names.iter().zip(&base_exprs).enumerate() {
            assert_eq!(
                arena.lookup_name_str(NameId::ANONYMOUS, &format!("keep_{i}")),
                Some(n)
            );
            assert_eq!(arena.intern_nat_u64(i as u64), e);
        }
        assert_eq!(arena.checkpoint(), ckpt);
        for i in 300..360u32 {
            assert_eq!(
                arena.lookup_name_str(NameId::ANONYMOUS, &format!("drop_{i}")),
                None
            );
        }
        assert_eq!(arena.intern_nat_u64(300), ExprId(300));
    }
}
