//! Tier-1 Global Immutable Arena backed directly by unified [`ExprStore`] (`flk_ir::src_ir`).
//!
//! Stores canonical 12-byte [`SrcNode`]s, exact 61-bit [`PagedHighUses`], deduplicated [`Lists`],
//! and `lets`/`projs`/`nat64s` directly inside `GlobalArena::exprs`, enabling zero-copy borrowing
//! by `flk_kernel::ProgramView` with zero expression re-translation and O(delta) rollback.

mod bulk;
mod hash;
mod table;
#[cfg(test)]
mod tests;
mod unpack;

pub use self::bulk::{SnapshotExprStoreBuilder, SnapshotStreamedPrefix};
pub(in crate::arena) use table::{mix64, InternTable};

use self::hash::{
    hash_expr_bytes, hash_expr_const, hash_expr_let, hash_expr_nat_big, hash_expr_nat_u64,
    hash_expr_str, hash_expr_u32_1, hash_expr_u32_2, hash_expr_u32_3, hash_level_node,
};
use super::names::{CompactNames, NameRef};
use crate::src_ir::{
    uses_bvar, uses_under_binder, ExprStore, ExprStoreCheckpoint, List, SrcNode, HIGH_USE,
    MAX_28BIT, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR,
    TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_INVALID, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ,
    TAG_SORT, TAG_STR,
};
use crate::types::*;
use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::FxHashMap;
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

// Re-verify 12-byte SrcNode and 16-byte ExprHot layout invariants.
const _: () = assert!(std::mem::size_of::<SrcNode>() == 12);
const _: () = assert!(std::mem::size_of::<ExprHot>() == 16);

/// Legacy 16-bit `expr_uses` bit constants preserved for `FLKSNAP v2` wire codec compatibility.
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

/// Maximum valid `GlobalArena` expression ID (strictly below `2^28`, matching `SrcNode` 28-bit IDs).
pub const MAX_GLOBAL_EXPR_ID: usize = MAX_28BIT;
const PROP_FLAGS: u8 = expr_flags::HAS_FVAR | expr_flags::HAS_LEVEL_PARAM;

/// Exact slice bounds in `GlobalArena::decls` corresponding to one atomic NDJSON `inductive` block.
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

/// Binary expression constructor descriptor (binder annotations retained on first insertion).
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
    fn src_tag(self) -> u32 {
        match self {
            Self::App => TAG_APP,
            Self::Lam(_) => TAG_LAM,
            Self::Forall(_) => TAG_PI,
        }
    }
}

/// Exact watermarks for `GlobalArena::checkpoint` / `GlobalArena::rollback`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArenaCheckpoint {
    pub names_len: usize,
    pub names_bytes_len: usize,
    pub levels_len: usize,
    pub exprs: ExprStoreCheckpoint,
    pub wide: WideCheckpoint,
    pub cold_binders_len: usize,
    pub cold_bignats_len: usize,
    pub cold_strings_len: usize,
    pub cold_bytes_len: usize,
    pub decls_len: usize,
    pub inductive_blocks_len: usize,
    pub extra_theorems_len: usize,
}

impl ArenaCheckpoint {
    #[inline]
    pub fn exprs_len(&self) -> usize {
        self.exprs.nodes_len
    }
}

/// Owned persistent tables extracted from a binary `.flksnap` snapshot for
/// bounds-checked reconstruction via `GlobalArena::from_snapshot_parts`.
#[derive(Debug)]
pub struct SnapshotArenaParts {
    pub names: CompactNames,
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

/// Global immutable environment tables populated by `.olean`, `.kproof`, `.flksnap`, or tests.
/// Expressions live directly in [`ExprStore`] (`SrcNode` + `PagedHighUses` + `Lists`) so
/// `flk_kernel::ProgramView` borrows them zero-copy.
#[derive(Debug)]
pub struct GlobalArena {
    pub names: CompactNames,
    pub levels: Vec<LevelNode>,
    /// Canonical unified hot expression store borrowed zero-copy by `V2Session` / `ProgramView`.
    pub exprs: ExprStore,
    /// Cold metadata side tables (binder names/info, `LetE` non-dep bits, `FVar` index, `MData` aliases).
    pub expr_wide: WideStore,
    /// Cold overflow binders (only populated when `binder.name.0 >= 2^29`).
    pub cold_binders: Vec<ColdBinder>,
    pub cold_bignats: Vec<BigUint>,
    pub cold_strings: Vec<Box<str>>,
    pub cold_bytes: Vec<Box<[u8]>>,
    pub decls: Vec<Decl>,
    pub decl_by_name: FxHashMap<NameId, DeclId>,
    /// Per-level flag: true iff the `LevelNode` transitively contains any `LevelNode::Param`.
    pub level_has_param: Vec<bool>,
    /// Block grouping spans for atomic `inductive` declarations.
    pub inductive_blocks: Vec<InductiveBlockSpan>,
    /// Optional per-inductive 3.2.0 feature flags (`ind_flags::*`) keyed by inductive `NameId`.
    pub ind_v320_flags: FxHashMap<NameId, u8>,
    /// Re-exported `Decl::Theorem` copies with identical signature to a primary declaration in
    /// `decls` but a distinct proof body (`val`) that must still be type-checked and axiom-audited.
    pub extra_theorems: Vec<Decl>,
    /// Optional export format version from `"meta"."format"."version"`.
    pub format_version: Option<Box<str>>,

    level_table: InternTable,
    expr_table: InternTable,
    adjacent_pairs: Vec<u64>,
    arena_id: u64,
    mutation_epoch: u64,
    has_uninterned_exprs: bool,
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

    pub fn new_uninterned() -> Self {
        Self::with_capacity_uninterned_exprs(0, 0, 0, 0)
    }

    #[inline]
    pub fn is_uninterned_exprs(&self) -> bool {
        self.skip_expr_side_caches
    }

    pub fn with_capacity(
        names_cap: usize,
        levels_cap: usize,
        exprs_cap: usize,
        decls_cap: usize,
    ) -> Self {
        Self::with_capacity_inner(names_cap, levels_cap, exprs_cap, decls_cap, true)
    }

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
        let names = CompactNames::with_capacity(names_cap);
        let mut levels = Vec::with_capacity(levels_cap.max(1));
        levels.push(LevelNode::Zero);
        let mut level_has_param = Vec::with_capacity(levels_cap.max(1));
        level_has_param.push(false);

        Self {
            names,
            levels,
            exprs: ExprStore::with_capacity(exprs_cap, levels_cap.max(1)),
            expr_wide: WideStore::with_expr_capacity(exprs_cap),
            cold_binders: Vec::new(),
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
            level_table: InternTable::with_capacity(levels_cap),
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

    #[inline]
    pub fn arena_id(&self) -> u64 {
        self.arena_id
    }

    #[inline]
    pub fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    #[inline]
    #[doc(hidden)]
    pub fn copy_arena_id_from(&mut self, other: &GlobalArena) {
        self.arena_id = other.arena_id;
        self.mutation_epoch = other.mutation_epoch.wrapping_add(1);
    }

    // -------------------------------------------------------------------------
    // Name Interning & Queries
    // -------------------------------------------------------------------------

    #[inline]
    pub fn intern_name(&mut self, node: NameNode) -> NameId {
        self.names.intern_node(node)
    }

    #[inline]
    pub fn intern_name_str(&mut self, parent: NameId, s: &str) -> NameId {
        self.names.intern_str(parent, s)
    }

    #[inline]
    pub fn intern_name_ascii(
        &mut self,
        parent: NameId,
        s: crate::arena::names::AsciiNameBytes<'_>,
    ) -> NameId {
        self.names.intern_ascii(parent, s)
    }

    #[inline]
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> NameId {
        self.names.intern_num(parent, n)
    }

    #[inline]
    pub fn get_name(&self, id: NameId) -> NameRef<'_> {
        self.names.get(id).expect("NameId out of bounds")
    }

    #[inline]
    pub fn get_name_node(&self, id: NameId) -> Option<NameNode> {
        self.names.get_node(id)
    }

    #[inline]
    pub fn lookup_name_str(&self, parent: NameId, s: &str) -> Option<NameId> {
        self.names.lookup_str(parent, s)
    }

    #[inline]
    pub fn lookup_name_path(&self, path: &[&str]) -> Option<NameId> {
        self.names.lookup_path(path)
    }

    #[inline]
    pub fn format_name(&self, id: NameId) -> String {
        self.names.format_name(id)
    }

    // -------------------------------------------------------------------------
    // Level Interning & Queries
    // -------------------------------------------------------------------------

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
    // Direct Uninterned Expression Append (Zero Global Hash-Consing)
    // -------------------------------------------------------------------------

    #[inline(always)]
    fn resolve_child(&self, id: ExprId) -> u32 {
        self.expr_wide.resolve_mdata(id.0)
    }

    #[inline(always)]
    fn node_uses_hi(&self, id: u32) -> (u32, u32) {
        let u = self.exprs.nodes[id as usize].uses;
        let hi = if (u & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(id)
        } else {
            0
        };
        (u, hi)
    }

    #[inline]
    fn intern_const_level_list(&mut self, levels: &[LevelId]) -> List {
        match levels {
            [] => 0,
            [l0] => self.exprs.lists.intern_singleton(l0.0),
            [l0, l1] => self.exprs.lists.intern_pair(l0.0, l1.0),
            _ => {
                let mut stack = [0u32; 16];
                if levels.len() <= stack.len() {
                    for (dst, &src) in stack.iter_mut().zip(levels.iter()) {
                        *dst = src.0;
                    }
                    self.exprs.lists.intern(&stack[..levels.len()])
                } else {
                    let v: Vec<u32> = levels.iter().map(|l| l.0).collect();
                    self.exprs.lists.intern(&v)
                }
            }
        }
    }

    #[inline(always)]
    fn push_raw_node(&mut self, node: SrcNode, hi: u32, has_fvar: bool) -> ExprId {
        let id = self.exprs.nodes.len();
        assert!(
            id < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^28)"
        );
        self.exprs.nodes.push(node);
        let id_u32 = id as u32;
        if hi != 0 {
            self.exprs.uses_hi.set(id_u32, hi);
            if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                Self::record_overflow_loose(&self.exprs, &mut self.expr_wide, id_u32);
            }
        }
        if has_fvar {
            self.expr_wide.fvar_exprs.push(id_u32);
        }
        self.has_uninterned_exprs = true;
        ExprId(id_u32)
    }

    #[inline]
    pub fn push_uninterned_bvar(&mut self, idx: u32) -> ExprId {
        let (lo, hi) = uses_bvar(idx);
        self.push_raw_node(SrcNode::new(TAG_BVAR, 0, idx, lo), hi, false)
    }

    #[inline]
    pub fn push_uninterned_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        let lo = if self.level_has_param[level.0 as usize] {
            OPEN_LEVELS
        } else {
            0
        };
        self.push_raw_node(SrcNode::new(TAG_SORT, 0, level.0, lo), 0, false)
    }

    #[inline]
    pub fn push_uninterned_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        debug_assert!((name.0 as usize) < self.names.len());
        assert!(
            (name.0 as usize) < MAX_28BIT,
            "GlobalArena Const NameId exceeds 28-bit limit"
        );
        let mut has_param = false;
        for &l in levels {
            if self.level_has_param[l.0 as usize] {
                has_param = true;
                break;
            }
        }
        let list_id = self.intern_const_level_list(levels);
        let lo = if has_param { OPEN_LEVELS } else { 0 };
        self.push_raw_node(SrcNode::new(TAG_CONST, name.0, list_id, lo), 0, false)
    }

    #[inline(always)]
    pub fn push_uninterned_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        let a = self.resolve_child(fn_id);
        let b = self.resolve_child(arg_id);
        let (ua, ha) = self.node_uses_hi(a);
        let (ub, hb) = self.node_uses_hi(b);
        let lo = ua | ub;
        let hi = ha | hb;
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ExprId(a)) || self.expr_has_fvar(ExprId(b)));
        let id = self.push_raw_node(SrcNode::new(TAG_APP, a, b, lo), hi, has_fvar);
        if !self.skip_expr_side_caches {
            self.mark_adjacent_if_next(ExprId(a), ExprId(b), id);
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
        let a = self.resolve_child(domain_ty);
        let b = self.resolve_child(body);
        let (ua, ha) = self.node_uses_hi(a);
        let (ub, hb) = self.node_uses_hi(b);
        let (blo, bhi) = uses_under_binder(ub, hb);
        let lo = ua | blo;
        let hi = ha | bhi;
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ExprId(a)) || self.expr_has_fvar(ExprId(b)));
        let next_id = self.exprs.nodes.len() as u32;
        self.expr_wide.push_binder(
            next_id,
            ColdBinder {
                name: binder_name,
                info: binder_info,
            },
            &mut self.cold_binders,
        );
        let id = self.push_raw_node(SrcNode::new(TAG_LAM, a, b, lo), hi, has_fvar);
        if !self.skip_expr_side_caches {
            self.mark_adjacent_if_next(ExprId(a), ExprId(b), id);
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
        let a = self.resolve_child(domain_ty);
        let b = self.resolve_child(body);
        let (ua, ha) = self.node_uses_hi(a);
        let (ub, hb) = self.node_uses_hi(b);
        let (blo, bhi) = uses_under_binder(ub, hb);
        let lo = ua | blo;
        let hi = ha | bhi;
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ExprId(a)) || self.expr_has_fvar(ExprId(b)));
        let next_id = self.exprs.nodes.len() as u32;
        self.expr_wide.push_binder(
            next_id,
            ColdBinder {
                name: binder_name,
                info: binder_info,
            },
            &mut self.cold_binders,
        );
        let id = self.push_raw_node(SrcNode::new(TAG_PI, a, b, lo), hi, has_fvar);
        if !self.skip_expr_side_caches {
            self.mark_adjacent_if_next(ExprId(a), ExprId(b), id);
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
        let ty_c = self.resolve_child(ty);
        let val_c = self.resolve_child(value);
        let body_c = self.resolve_child(body);
        let (ut, ht) = self.node_uses_hi(ty_c);
        let (uv, hv) = self.node_uses_hi(val_c);
        let (ub, hb) = self.node_uses_hi(body_c);
        let (blo, bhi) = uses_under_binder(ub, hb);
        let lo = ut | uv | blo;
        let hi = ht | hv | bhi;
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ExprId(ty_c))
                || self.expr_has_fvar(ExprId(val_c))
                || self.expr_has_fvar(ExprId(body_c)));
        let let_idx = self.exprs.lets.len() as u32;
        assert!(
            (let_idx as usize) < MAX_28BIT,
            "GlobalArena LetE table exceeds 28-bit limit"
        );
        self.exprs.lets.push((ty_c, val_c));
        self.expr_wide.mark_let_non_dep(let_idx, non_dep);
        self.push_raw_node(SrcNode::new(TAG_LET, let_idx, body_c, lo), hi, has_fvar)
    }

    #[inline]
    pub fn push_uninterned_nat_u64(&mut self, v: u64) -> ExprId {
        let node = if v <= u32::MAX as u64 {
            SrcNode::new(TAG_NAT, NAT_INLINE_U32, v as u32, 0)
        } else {
            let idx = self.exprs.nat64s.len() as u32;
            self.exprs.nat64s.push(v);
            SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx, 0)
        };
        self.push_raw_node(node, 0, false)
    }

    #[inline]
    pub fn push_uninterned_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.push_uninterned_nat_u64(small);
        }
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_raw_node(SrcNode::new(TAG_NAT, NAT_COLD_BIG, idx, 0), 0, false)
    }

    #[inline]
    pub fn push_uninterned_str(&mut self, s: &str) -> ExprId {
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_raw_node(SrcNode::new(TAG_STR, 0, idx, 0), 0, false)
    }

    #[inline]
    pub fn push_uninterned_bytes(&mut self, b: &[u8]) -> ExprId {
        let idx = self.cold_bytes.len() as u32;
        self.cold_bytes.push(b.into());
        self.push_raw_node(SrcNode::new(TAG_BYTES, 0, idx, 0), 0, false)
    }

    #[inline]
    pub fn push_uninterned_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> ExprId {
        let se = self.resolve_child(struct_expr);
        let (lo, hi) = self.node_uses_hi(se);
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(ExprId(se));
        let proj_idx = self.exprs.projs.len() as u32;
        assert!(
            (proj_idx as usize) < MAX_28BIT,
            "GlobalArena Proj table exceeds 28-bit limit"
        );
        self.exprs.projs.push((struct_name.0, field_idx));
        self.push_raw_node(SrcNode::new(TAG_PROJ, proj_idx, se, lo), hi, has_fvar)
    }

    #[inline]
    pub fn push_uninterned_mdata(&mut self, inner: ExprId) -> ExprId {
        let canon = self.resolve_child(inner);
        let (node, hi, has_fvar) = if (canon as usize) < self.exprs.nodes.len() {
            let n = self.exprs.nodes[canon as usize];
            let hi = if (n.uses & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(canon)
            } else {
                0
            };
            let fv = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(ExprId(canon));
            (n, hi, fv)
        } else {
            (SrcNode::new(TAG_INVALID, 0, inner.0, 0), 0, false)
        };
        let next_id = self.exprs.nodes.len() as u32;
        self.expr_wide.record_mdata(next_id);
        self.expr_wide
            .mdata_aliases
            .insert(next_id, (inner.0, canon));
        self.push_raw_node(node, hi, has_fvar)
    }

    #[inline]
    pub fn push_uninterned_fvar(&mut self, fvar: FVarId) -> ExprId {
        self.push_raw_node(SrcNode::new(TAG_FVAR, 0, fvar.0, 0), 0, true)
    }

    // -------------------------------------------------------------------------
    // Expression Interning (Alpha-Equivalence Hash-Consing!)
    // -------------------------------------------------------------------------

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
        let nodes = &self.exprs.nodes;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_BVAR && n.b() == idx
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let (lo, hi) = uses_bvar(idx);
        self.push_new_node_at(empty_idx, h, SrcNode::new(TAG_BVAR, 0, idx, lo), hi, false)
    }

    pub fn intern_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::Sort, level.0);
        let nodes = &self.exprs.nodes;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_SORT && n.b() == level.0
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let lo = if self.level_has_param[level.0 as usize] {
            OPEN_LEVELS
        } else {
            0
        };
        self.push_new_node_at(
            empty_idx,
            h,
            SrcNode::new(TAG_SORT, 0, level.0, lo),
            0,
            false,
        )
    }

    pub fn intern_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        debug_assert!((name.0 as usize) < self.names.len());
        assert!(
            (name.0 as usize) < MAX_28BIT,
            "GlobalArena Const NameId exceeds 28-bit limit"
        );
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_const(name, levels);
        let nodes = &self.exprs.nodes;
        let lists = &self.exprs.lists;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_CONST
                    && n.a() == name.0
                    && ConstLevels::from_u32_slice(lists.get(n.b())) == levels
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };

        let mut has_param = false;
        for &l in levels {
            if self.level_has_param[l.0 as usize] {
                has_param = true;
                break;
            }
        }
        let list_id = self.intern_const_level_list(levels);
        let lo = if has_param { OPEN_LEVELS } else { 0 };
        self.push_new_node_at(
            empty_idx,
            h,
            SrcNode::new(TAG_CONST, name.0, list_id, lo),
            0,
            false,
        )
    }

    #[inline]
    fn adjacent_pair(&self, index: usize, stag: u32, left: u32, right: u32) -> Option<ExprId> {
        if self.adjacent_pairs.get(index / 64)? & (1 << (index % 64)) == 0 {
            return None;
        }
        let n = *self.exprs.nodes.get(index)?;
        if !self.expr_wide.mdata_aliases.is_empty()
            && self.expr_wide.mdata_aliases.contains_key(&(index as u32))
        {
            return None;
        }
        (n.tag() == stag && n.a() == left && n.b() == right).then_some(ExprId(index as u32))
    }

    #[inline]
    fn intern_pair(&mut self, kind: BinaryExpr, left_raw: ExprId, right_raw: ExprId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let left = self.resolve_child(left_raw);
        let right = self.resolve_child(right_raw);
        let next = left.max(right) as usize + 1;
        let tag = kind.tag();
        let stag = kind.src_tag();
        let probe = if next == self.exprs.nodes.len() {
            None
        } else {
            if let Some(id) = self.adjacent_pair(next, stag, left, right) {
                return id;
            }
            let h = hash_expr_u32_2(tag, left, right);
            let nodes = &self.exprs.nodes;
            let mdata = &self.expr_wide.mdata_aliases;
            match self.expr_table.find_or_slot(h, |slot| {
                !mdata.contains_key(&slot) && {
                    let n = nodes[slot as usize];
                    n.tag() == stag && n.a() == left && n.b() == right
                }
            }) {
                Ok(id) => return ExprId(id),
                Err(idx) => Some((idx, h)),
            }
        };

        let (ua, ha) = self.node_uses_hi(left);
        let (ub, hb) = self.node_uses_hi(right);
        let (lo, hi, binder) = match kind {
            BinaryExpr::App => (ua | ub, ha | hb, None),
            BinaryExpr::Lam(cb) | BinaryExpr::Forall(cb) => {
                let (blo, bhi) = uses_under_binder(ub, hb);
                (ua | blo, ha | bhi, Some(cb))
            }
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ExprId(left)) || self.expr_has_fvar(ExprId(right)));
        let next_id = self.exprs.nodes.len() as u32;
        if let Some(cb) = binder {
            self.expr_wide
                .push_binder(next_id, cb, &mut self.cold_binders);
        }
        let node = SrcNode::new(stag, left, right, lo);
        if let Some((idx, h)) = probe {
            return self.push_new_node_at(idx, h, node, hi, has_fvar);
        }
        assert!(
            next < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^28)"
        );
        if next / 64 >= self.adjacent_pairs.len() {
            self.adjacent_pairs.resize(next / 64 + 1, 0);
        }
        self.adjacent_pairs[next / 64] |= 1 << (next % 64);
        self.exprs.nodes.push(node);
        if hi != 0 {
            self.exprs.uses_hi.set(next_id, hi);
            if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                Self::record_overflow_loose(&self.exprs, &mut self.expr_wide, next_id);
            }
        }
        if has_fvar {
            self.expr_wide.fvar_exprs.push(next_id);
        }
        ExprId(next_id)
    }

    pub fn intern_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        self.intern_pair(BinaryExpr::App, fn_id, arg_id)
    }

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
        let ty_c = self.resolve_child(ty);
        let val_c = self.resolve_child(value);
        let body_c = self.resolve_child(body);
        let h = hash_expr_let(ExprId(ty_c), ExprId(val_c), ExprId(body_c), non_dep);
        let nodes = &self.exprs.nodes;
        let lets = &self.exprs.lets;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !expr_wide.mdata_aliases.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_LET
                    && n.b() == body_c
                    && lets[n.a() as usize] == (ty_c, val_c)
                    && expr_wide.let_is_non_dep(n.a()) == non_dep
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let (ut, ht) = self.node_uses_hi(ty_c);
        let (uv, hv) = self.node_uses_hi(val_c);
        let (ub, hb) = self.node_uses_hi(body_c);
        let (blo, bhi) = uses_under_binder(ub, hb);
        let lo = ut | uv | blo;
        let hi = ht | hv | bhi;
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ExprId(ty_c))
                || self.expr_has_fvar(ExprId(val_c))
                || self.expr_has_fvar(ExprId(body_c)));
        let let_idx = self.exprs.lets.len() as u32;
        assert!(
            (let_idx as usize) < MAX_28BIT,
            "GlobalArena LetE table exceeds 28-bit limit"
        );
        self.exprs.lets.push((ty_c, val_c));
        self.expr_wide.mark_let_non_dep(let_idx, non_dep);
        self.push_new_node_at(
            empty_idx,
            h,
            SrcNode::new(TAG_LET, let_idx, body_c, lo),
            hi,
            has_fvar,
        )
    }

    pub fn intern_nat_u64(&mut self, v: u64) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_nat_u64(v);
        let nodes = &self.exprs.nodes;
        let nat64s = &self.exprs.nat64s;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_NAT
                    && match n.a() {
                        NAT_INLINE_U32 => u64::from(n.b()) == v,
                        NAT_TABLE_U64 => nat64s[n.b() as usize] == v,
                        _ => false,
                    }
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let node = if v <= u32::MAX as u64 {
            SrcNode::new(TAG_NAT, NAT_INLINE_U32, v as u32, 0)
        } else {
            let idx = self.exprs.nat64s.len() as u32;
            self.exprs.nat64s.push(v);
            SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx, 0)
        };
        self.push_new_node_at(empty_idx, h, node, 0, false)
    }

    pub fn intern_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.intern_nat_u64(small);
        }
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_nat_big(v);
        let nodes = &self.exprs.nodes;
        let cold_bignats = &self.cold_bignats;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_NAT && n.a() == NAT_COLD_BIG && &cold_bignats[n.b() as usize] == v
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_new_node_at(
            empty_idx,
            h,
            SrcNode::new(TAG_NAT, NAT_COLD_BIG, idx, 0),
            0,
            false,
        )
    }

    pub fn intern_str(&mut self, s: &str) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_str(s);
        let nodes = &self.exprs.nodes;
        let cold_strings = &self.cold_strings;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_STR && cold_strings[n.b() as usize].as_ref() == s
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_new_node_at(empty_idx, h, SrcNode::new(TAG_STR, 0, idx, 0), 0, false)
    }

    pub fn intern_bytes(&mut self, b: &[u8]) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_bytes(b);
        let nodes = &self.exprs.nodes;
        let cold_bytes = &self.cold_bytes;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_BYTES && cold_bytes[n.b() as usize].as_ref() == b
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bytes.len() as u32;
        self.cold_bytes.push(b.into());
        self.push_new_node_at(empty_idx, h, SrcNode::new(TAG_BYTES, 0, idx, 0), 0, false)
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
        let se = self.resolve_child(struct_expr);
        let h = hash_expr_u32_3(ExprTag::Proj, struct_name.0, field_idx, se);
        let nodes = &self.exprs.nodes;
        let projs = &self.exprs.projs;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_PROJ
                    && n.b() == se
                    && projs[n.a() as usize] == (struct_name.0, field_idx)
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let (lo, hi) = self.node_uses_hi(se);
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(ExprId(se));
        let proj_idx = self.exprs.projs.len() as u32;
        assert!(
            (proj_idx as usize) < MAX_28BIT,
            "GlobalArena Proj table exceeds 28-bit limit"
        );
        self.exprs.projs.push((struct_name.0, field_idx));
        self.push_new_node_at(
            empty_idx,
            h,
            SrcNode::new(TAG_PROJ, proj_idx, se, lo),
            hi,
            has_fvar,
        )
    }

    pub fn intern_mdata(&mut self, inner: ExprId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::MData, inner.0);
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            mdata
                .get(&slot)
                .is_some_and(|&(raw_in, _)| raw_in == inner.0)
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let canon = self.resolve_child(inner);
        let (node, hi, has_fvar) = if (canon as usize) < self.exprs.nodes.len() {
            let n = self.exprs.nodes[canon as usize];
            let hi = if (n.uses & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(canon)
            } else {
                0
            };
            let fv = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(ExprId(canon));
            (n, hi, fv)
        } else {
            (SrcNode::new(TAG_INVALID, 0, inner.0, 0), 0, false)
        };
        let next_id = self.exprs.nodes.len() as u32;
        self.expr_wide.record_mdata(next_id);
        self.expr_wide
            .mdata_aliases
            .insert(next_id, (inner.0, canon));
        self.push_new_node_at(empty_idx, h, node, hi, has_fvar)
    }

    pub fn intern_fvar(&mut self, fvar: FVarId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::FVar, fvar.0);
        let nodes = &self.exprs.nodes;
        let mdata = &self.expr_wide.mdata_aliases;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            !mdata.contains_key(&slot) && {
                let n = nodes[slot as usize];
                n.tag() == TAG_FVAR && n.b() == fvar.0
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        self.push_new_node_at(empty_idx, h, SrcNode::new(TAG_FVAR, 0, fvar.0, 0), 0, true)
    }

    // -------------------------------------------------------------------------
    // Declarations
    // -------------------------------------------------------------------------

    pub fn push_decl(&mut self, decl: Decl) -> DeclId {
        let id = DeclId(self.decls.len() as u32);
        let name = decl.name();
        self.decls.push(decl);
        self.decl_by_name.entry(name).or_insert(id);
        id
    }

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
        self.exprs.nodes.len()
    }

    #[inline]
    pub fn num_decls(&self) -> usize {
        self.decls.len()
    }

    // -------------------------------------------------------------------------
    // Incremental Checkpoint & Zero-Leak Rollback
    // -------------------------------------------------------------------------

    #[inline]
    pub fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint {
            names_len: self.names.len(),
            names_bytes_len: self.names.bytes_len(),
            levels_len: self.levels.len(),
            exprs: self.exprs.checkpoint(),
            wide: self.expr_wide.checkpoint(self.exprs.lets.len()),
            cold_binders_len: self.cold_binders.len(),
            cold_bignats_len: self.cold_bignats.len(),
            cold_strings_len: self.cold_strings.len(),
            cold_bytes_len: self.cold_bytes.len(),
            decls_len: self.decls.len(),
            inductive_blocks_len: self.inductive_blocks.len(),
            extra_theorems_len: self.extra_theorems.len(),
        }
    }

    pub fn rollback(&mut self, ckpt: ArenaCheckpoint) {
        assert!(
            ckpt.names_len >= 1 && ckpt.names_len <= self.names.len(),
            "ArenaCheckpoint names_len ({}) out of bounds (1..={})",
            ckpt.names_len,
            self.names.len()
        );
        assert!(
            ckpt.names_bytes_len <= self.names.bytes_len(),
            "ArenaCheckpoint names_bytes_len ({}) out of bounds (<= {})",
            ckpt.names_bytes_len,
            self.names.bytes_len()
        );
        assert!(
            ckpt.levels_len >= 1
                && ckpt.levels_len <= self.levels.len()
                && ckpt.levels_len <= self.level_has_param.len(),
            "ArenaCheckpoint levels_len ({}) out of bounds (1..={})",
            ckpt.levels_len,
            self.levels.len()
        );
        self.exprs.assert_checkpoint_valid(ckpt.exprs);
        self.expr_wide.assert_checkpoint_valid(ckpt.wide);
        assert!(
            ckpt.cold_binders_len <= self.cold_binders.len(),
            "ArenaCheckpoint cold_binders_len ({}) out of bounds (<= {})",
            ckpt.cold_binders_len,
            self.cold_binders.len()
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

        self.names.rollback(ckpt.names_len, ckpt.names_bytes_len);

        let old_levels_len = self.levels.len();
        let levels = &self.levels;
        self.level_table.rollback_range(
            1,
            ckpt.levels_len,
            old_levels_len,
            |_| true,
            |slot| hash_level_node(levels[slot as usize]),
        );

        let ckpt_exprs_len = ckpt.exprs.nodes_len;
        let old_exprs_len = self.exprs.nodes.len();
        if self.skip_expr_side_caches
            && self.expr_table.len == 0
            && self.expr_table.slots.is_empty()
        {
            debug_assert!(self.adjacent_pairs.is_empty());
        } else {
            let exprs = &self.exprs;
            let expr_wide = &self.expr_wide;
            let cold_bignats = &self.cold_bignats;
            let cold_strings = &self.cold_strings;
            let cold_bytes = &self.cold_bytes;
            let adjacent = &mut self.adjacent_pairs;
            self.expr_table.rollback_range(
                0,
                ckpt_exprs_len,
                old_exprs_len,
                |id| {
                    !adjacent
                        .get(id / 64)
                        .is_some_and(|word| word & (1 << (id % 64)) != 0)
                },
                |slot| {
                    Self::rehash_expr_slot(
                        exprs,
                        expr_wide,
                        cold_bignats,
                        cold_strings,
                        cold_bytes,
                        slot,
                    )
                },
            );
            adjacent.truncate(ckpt_exprs_len.div_ceil(64));
            if let Some(word) = adjacent.get_mut(ckpt_exprs_len / 64) {
                *word &= (1 << (ckpt_exprs_len % 64)) - 1;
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

        self.levels.truncate(ckpt.levels_len);
        self.level_has_param.truncate(ckpt.levels_len);
        self.exprs.rollback(ckpt.exprs);
        self.expr_wide.rollback(ckpt.wide, ckpt_exprs_len);
        self.cold_binders.truncate(ckpt.cold_binders_len);
        self.cold_bignats.truncate(ckpt.cold_bignats_len);
        self.cold_strings.truncate(ckpt.cold_strings_len);
        self.cold_bytes.truncate(ckpt.cold_bytes_len);
        self.decls.truncate(ckpt.decls_len);
        self.inductive_blocks.truncate(ckpt.inductive_blocks_len);
        self.extra_theorems.truncate(ckpt.extra_theorems_len);

        #[inline]
        fn maybe_shrink_vec<T>(v: &mut Vec<T>, base_len: usize, slack: usize) {
            let max_cap = base_len.saturating_add(base_len / 2).saturating_add(slack);
            if v.capacity() > max_cap {
                let target = base_len.saturating_add(base_len / 4).saturating_add(slack);
                v.shrink_to(target);
            }
        }

        maybe_shrink_vec(&mut self.levels, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.level_has_param, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.adjacent_pairs, ckpt_exprs_len.div_ceil(64), 1024);
        maybe_shrink_vec(&mut self.cold_binders, ckpt.cold_binders_len, 16_384);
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
