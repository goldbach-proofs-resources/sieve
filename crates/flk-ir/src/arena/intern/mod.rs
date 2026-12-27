//! Tier-1 Global Immutable Arena (Role 1 Exclusive Territory).
//!
//! Provides compact 8-byte [`PackedExpr`] hot expression storage + append-only [`WideStore`]
//! side tables with full structural Hash-Consing for `Name`, `Level`, and `Expr`. Expression
//! Hash-Consing strictly ignores `BinderName` and `BinderInfo` so alpha-equivalent expressions
//! share the exact same `ExprId`.

mod bulk;
mod hash;
mod table;
#[cfg(test)]
mod tests;
mod unpack;

pub(in crate::arena) use table::{mix64, InternTable};

use self::hash::{
    dec_loose, hash_expr_bytes, hash_expr_const, hash_expr_let, hash_expr_nat_big,
    hash_expr_nat_u64, hash_expr_str, hash_expr_u32_1, hash_expr_u32_2, hash_expr_u32_3,
    hash_level_node,
};
use super::names::{CompactNames, NameRef};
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

// Re-verify 8-byte PackedExpr and 16-byte ExprHot layout invariants.
const _: () = assert!(std::mem::size_of::<PackedExpr>() == 8);
const _: () = assert!(std::mem::size_of::<ExprHot>() == 16);

/// Compact 16-bit free de Bruijn variable bitmask + open universe-level bit,
/// stored parallel to `GlobalArena::expr_packed`.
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

const MAX_GLOBAL_EXPR_ID: usize = 0x8000_0000;
const PROP_FLAGS: u8 = expr_flags::HAS_FVAR | expr_flags::HAS_LEVEL_PARAM;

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
    fn packed_tag(self) -> u32 {
        match self {
            Self::App => packed_tag::APP,
            Self::Lam(_) => packed_tag::LAM,
            Self::Forall(_) => packed_tag::PI,
        }
    }
}

/// Exact watermarks for `GlobalArena::checkpoint` / `GlobalArena::rollback`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArenaCheckpoint {
    pub names_len: usize,
    pub names_bytes_len: usize,
    pub levels_len: usize,
    pub exprs_len: usize,
    pub wide: WideCheckpoint,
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

/// Global immutable environment tables populated by `EnvSource` (NDJSON or `.olean`).
#[derive(Debug)]
pub struct GlobalArena {
    pub names: CompactNames,
    pub levels: Vec<LevelNode>,
    /// Compact 8-byte [`PackedExpr`] nodes (`bits 0..28 = a`, `bits 28..32 = tag`, `bits 32..64 = b`).
    /// Stored as raw `Vec<u64>` so one-shot consuming verification moves ownership into
    /// `OwnedProgram::exprs` in O(1) without `unsafe` or a second allocation.
    pub expr_packed: Vec<u64>,
    /// Append-only side tables for wide/cold expression payloads outside [`PackedExpr`].
    pub expr_wide: WideStore,
    /// Parallel 16-bit free-bvar & open-level bitmask (`expr_uses::*`) per expression.
    pub expr_uses: Vec<u16>,
    /// Cold overflow binders (only populated when `binder.name.0 >= 2^29` or for `TAG_WIDE`).
    pub cold_binders: Vec<ColdBinder>,
    /// Cold universe level slices (only populated for `Const` with `len >= 2` or `LevelId >= 2^31`).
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
    level_table: InternTable,
    expr_table: InternTable,
    // Binary expressions immediately following their newest child have a unique
    // implicit slot. Only trust positions assigned by intern_pair or push_uninterned_*,
    // never a raw record appended to the public expr_packed vector.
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
        let names = CompactNames::with_capacity(names_cap);

        let mut levels = Vec::with_capacity(levels_cap.max(1));
        levels.push(LevelNode::Zero);

        let mut level_has_param = Vec::with_capacity(levels_cap.max(1));
        level_has_param.push(false);

        Self {
            names,
            levels,
            expr_packed: Vec::with_capacity(exprs_cap),
            expr_wide: WideStore::with_expr_capacity(exprs_cap),
            expr_uses: Vec::with_capacity(exprs_cap),
            cold_binders: Vec::new(),
            cold_levels: Vec::with_capacity(exprs_cap / 24),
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
    #[inline]
    pub fn intern_name(&mut self, node: NameNode) -> NameId {
        self.names.intern_node(node)
    }

    /// Zero-allocation-on-hit interning for `NameNode::Str`.
    #[inline]
    pub fn intern_name_str(&mut self, parent: NameId, s: &str) -> NameId {
        self.names.intern_str(parent, s)
    }

    /// Intern `NameNode::Num`.
    #[inline]
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> NameId {
        self.names.intern_num(parent, n)
    }

    /// Zero-copy borrowed view of an interned `NameId`.
    #[inline]
    pub fn get_name(&self, id: NameId) -> NameRef<'_> {
        self.names.get(id).expect("NameId out of bounds")
    }

    /// Owned `NameNode` lookup (allocates only for `Str` segments).
    #[inline]
    pub fn get_name_node(&self, id: NameId) -> Option<NameNode> {
        self.names.get_node(id)
    }

    /// Read-only O(1) lookup for a hierarchical `NameNode::Str` without mutating the arena.
    #[inline]
    pub fn lookup_name_str(&self, parent: NameId, s: &str) -> Option<NameId> {
        self.names.lookup_str(parent, s)
    }

    /// Read-only hierarchical path lookup (e.g. `&["Nat", "add"]`).
    #[inline]
    pub fn lookup_name_path(&self, path: &[&str]) -> Option<NameId> {
        self.names.lookup_path(path)
    }

    /// Format a hierarchical `NameId` as a dot-separated string (for diagnostics).
    #[inline]
    pub fn format_name(&self, id: NameId) -> String {
        self.names.format_name(id)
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

    #[inline]
    pub fn push_uninterned_bvar(&mut self, idx: u32) -> ExprId {
        let uses = expr_uses::bvar(idx);
        let high_loose = if (uses & expr_uses::HIGH) != 0 {
            Some(idx.saturating_add(1).min(u16::MAX as u32) as u16)
        } else {
            None
        };
        self.push_raw_packed(
            PackedExpr::new(packed_tag::BVAR, 0, idx),
            uses,
            high_loose,
            false,
        )
    }

    #[inline]
    pub fn push_uninterned_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        let has_param = self.level_has_param[level.0 as usize];
        let uses = if has_param { expr_uses::OPEN_LEVELS } else { 0 };
        self.push_raw_packed(
            PackedExpr::new(packed_tag::SORT, 0, level.0),
            uses,
            None,
            false,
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
        let packed = self.encode_const_packed(name, levels, has_param);
        let uses = if has_param { expr_uses::OPEN_LEVELS } else { 0 };
        self.push_raw_packed(packed, uses, None, false)
    }

    #[inline(always)]
    pub fn push_uninterned_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> ExprId {
        // Hot path: derive `uses` purely from the 2-byte `expr_uses` array (4x smaller than
        // `expr_packed`, 8x smaller than legacy `expr_hot`); only touch `high_loose` on BVar >= 14.
        let uses = self.expr_uses[fn_id.0 as usize] | self.expr_uses[arg_id.0 as usize];
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(
                self.loose_bvar_range(fn_id)
                    .max(self.loose_bvar_range(arg_id)),
            )
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(fn_id) || self.expr_has_fvar(arg_id));
        let next_id = self.expr_packed.len() as u32;
        let packed = self.encode_binary_packed(
            next_id,
            packed_tag::APP,
            None,
            fn_id,
            arg_id,
            uses,
            high_loose,
            has_fvar,
        );
        let id = self.push_raw_packed(packed, uses, high_loose, has_fvar);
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
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(
                self.loose_bvar_range(domain_ty)
                    .max(dec_loose(self.loose_bvar_range(body))),
            )
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(domain_ty) || self.expr_has_fvar(body));
        let next_id = self.expr_packed.len() as u32;
        let packed = self.encode_binary_packed(
            next_id,
            packed_tag::LAM,
            Some(ColdBinder {
                name: binder_name,
                info: binder_info,
            }),
            domain_ty,
            body,
            uses,
            high_loose,
            has_fvar,
        );
        let id = self.push_raw_packed(packed, uses, high_loose, has_fvar);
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
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(
                self.loose_bvar_range(domain_ty)
                    .max(dec_loose(self.loose_bvar_range(body))),
            )
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(domain_ty) || self.expr_has_fvar(body));
        let next_id = self.expr_packed.len() as u32;
        let packed = self.encode_binary_packed(
            next_id,
            packed_tag::PI,
            Some(ColdBinder {
                name: binder_name,
                info: binder_info,
            }),
            domain_ty,
            body,
            uses,
            high_loose,
            has_fvar,
        );
        let id = self.push_raw_packed(packed, uses, high_loose, has_fvar);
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
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(
                self.loose_bvar_range(ty)
                    .max(self.loose_bvar_range(value))
                    .max(dec_loose(self.loose_bvar_range(body))),
            )
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ty) || self.expr_has_fvar(value) || self.expr_has_fvar(body));
        let let_idx = self.expr_wide.push_let(ty.0, value.0, non_dep);
        let packed = if let_idx < packed_tag::MAX_28BIT {
            PackedExpr::new(packed_tag::LET, let_idx, body.0)
        } else {
            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                expr_flags::HAS_LEVEL_PARAM
            } else {
                0
            };
            if has_fvar {
                flags |= expr_flags::HAS_FVAR;
            }
            if non_dep {
                flags |= expr_flags::NON_DEP_LET;
            }
            let ov = self.expr_wide.overflow.len() as u32;
            self.expr_wide.overflow.push(ExprHot {
                tag: ExprTag::LetE,
                flags,
                loose_bvar_range: high_loose.unwrap_or_else(|| expr_uses::exact_loose_range(uses)),
                a: ty.0,
                b: value.0,
                c: body.0,
            });
            PackedExpr::new(packed_tag::WIDE, 0, ov)
        };
        self.push_raw_packed(packed, uses, high_loose, has_fvar)
    }

    #[inline]
    pub fn push_uninterned_nat_u64(&mut self, v: u64) -> ExprId {
        let packed = if v <= u32::MAX as u64 {
            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_INLINE_U32, v as u32)
        } else {
            let idx = self.expr_wide.nat64s.len() as u32;
            self.expr_wide.nat64s.push(v);
            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_TABLE_U64, idx)
        };
        self.push_raw_packed(packed, 0, None, false)
    }

    #[inline]
    pub fn push_uninterned_nat_big(&mut self, v: &BigUint) -> ExprId {
        if let Some(small) = v.to_u64() {
            return self.push_uninterned_nat_u64(small);
        }
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_raw_packed(
            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_COLD_BIG, idx),
            0,
            None,
            false,
        )
    }

    #[inline]
    pub fn push_uninterned_str(&mut self, s: &str) -> ExprId {
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_raw_packed(PackedExpr::new(packed_tag::STR, 0, idx), 0, None, false)
    }

    #[inline]
    pub fn push_uninterned_bytes(&mut self, b: &[u8]) -> ExprId {
        let idx = self.cold_bytes.len() as u32;
        self.cold_bytes.push(b.into());
        self.push_raw_packed(PackedExpr::new(packed_tag::BYTES, 0, idx), 0, None, false)
    }

    #[inline]
    pub fn push_uninterned_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> ExprId {
        let uses = self.expr_uses[struct_expr.0 as usize];
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(self.loose_bvar_range(struct_expr))
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(struct_expr);
        let proj_idx = self.expr_wide.projs.len() as u32;
        self.expr_wide.projs.push((struct_name.0, field_idx));
        let packed = if proj_idx < packed_tag::MAX_28BIT {
            PackedExpr::new(packed_tag::PROJ, proj_idx, struct_expr.0)
        } else {
            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                expr_flags::HAS_LEVEL_PARAM
            } else {
                0
            };
            if has_fvar {
                flags |= expr_flags::HAS_FVAR;
            }
            let ov = self.expr_wide.overflow.len() as u32;
            self.expr_wide.overflow.push(ExprHot {
                tag: ExprTag::Proj,
                flags,
                loose_bvar_range: high_loose.unwrap_or_else(|| expr_uses::exact_loose_range(uses)),
                a: struct_name.0,
                b: field_idx,
                c: struct_expr.0,
            });
            PackedExpr::new(packed_tag::WIDE, 0, ov)
        };
        self.push_raw_packed(packed, uses, high_loose, has_fvar)
    }

    #[inline]
    pub fn push_uninterned_mdata(&mut self, inner: ExprId) -> ExprId {
        let uses = self.expr_uses[inner.0 as usize];
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(self.loose_bvar_range(inner))
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(inner);
        let next_id = self.expr_packed.len() as u32;
        self.expr_wide.record_mdata(next_id);
        self.push_raw_packed(
            PackedExpr::new(packed_tag::MDATA, 0, inner.0),
            uses,
            high_loose,
            has_fvar,
        )
    }

    #[inline]
    pub fn push_uninterned_fvar(&mut self, fvar: FVarId) -> ExprId {
        self.push_raw_packed(PackedExpr::new(packed_tag::FVAR, 0, fvar.0), 0, None, true)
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
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            if p.tag() == packed_tag::BVAR {
                p.b() == idx
            } else if p.tag() == packed_tag::WIDE {
                let e = expr_wide.overflow[p.b() as usize];
                e.tag == ExprTag::BVar && e.a == idx
            } else {
                false
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let uses = expr_uses::bvar(idx);
        let high_loose = if (uses & expr_uses::HIGH) != 0 {
            Some(idx.saturating_add(1).min(u16::MAX as u32) as u16)
        } else {
            None
        };
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::BVAR, 0, idx),
            uses,
            high_loose,
            false,
        )
    }

    pub fn intern_sort(&mut self, level: LevelId) -> ExprId {
        debug_assert!((level.0 as usize) < self.levels.len());
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::Sort, level.0);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            if p.tag() == packed_tag::SORT {
                p.b() == level.0
            } else if p.tag() == packed_tag::WIDE {
                let e = expr_wide.overflow[p.b() as usize];
                e.tag == ExprTag::Sort && e.a == level.0
            } else {
                false
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let has_param = self.level_has_param[level.0 as usize];
        let uses = if has_param { expr_uses::OPEN_LEVELS } else { 0 };
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::SORT, 0, level.0),
            uses,
            None,
            false,
        )
    }

    pub fn intern_const(&mut self, name: NameId, levels: &[LevelId]) -> ExprId {
        debug_assert!((name.0 as usize) < self.names.len());
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_const(name, levels);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let cold_levels = &self.cold_levels;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::CONST => {
                    p.a() == name.0
                        && Self::const_levels_of_packed(p, expr_wide, cold_levels) == levels
                }
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::Const
                        && e.a == name.0
                        && (e.c as usize) == levels.len()
                        && &cold_levels[e.b as usize..e.b as usize + levels.len()] == levels
                }
                _ => false,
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
        let packed = self.encode_const_packed(name, levels, has_param);
        let uses = if has_param { expr_uses::OPEN_LEVELS } else { 0 };
        self.push_new_packed_at(empty_idx, h, packed, uses, None, false)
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
        let raw = *self.expr_packed.get(index)?;
        let p = PackedExpr::from_raw(raw);
        let ptag = match tag {
            ExprTag::App => packed_tag::APP,
            ExprTag::Lam => packed_tag::LAM,
            ExprTag::ForallE => packed_tag::PI,
            ExprTag::BVar
            | ExprTag::Sort
            | ExprTag::Const
            | ExprTag::LetE
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::Proj
            | ExprTag::MData
            | ExprTag::FVar
            | ExprTag::LitBytes => return None,
        };
        let matched = if p.tag() == ptag {
            p.a() == left.0 && p.b() == right.0
        } else if p.tag() == packed_tag::WIDE {
            let e = self.expr_wide.overflow[p.b() as usize];
            e.tag == tag && e.a == left.0 && e.b == right.0
        } else {
            false
        };
        matched.then_some(ExprId(index as u32))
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
        let ptag = kind.packed_tag();
        let probe = if next == self.expr_packed.len() {
            None
        } else {
            if let Some(id) = self.adjacent_pair(next, tag, left, right) {
                return id;
            }
            let h = hash_expr_u32_2(tag, left.0, right.0);
            let expr_packed = &self.expr_packed;
            let expr_wide = &self.expr_wide;
            match self.expr_table.find_or_slot(h, |slot| {
                let p = PackedExpr::from_raw(expr_packed[slot as usize]);
                if p.tag() == ptag {
                    p.a() == left.0 && p.b() == right.0
                } else if p.tag() == packed_tag::WIDE {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == tag && e.a == left.0 && e.b == right.0
                } else {
                    false
                }
            }) {
                Ok(id) => return ExprId(id),
                Err(idx) => Some((idx, h)),
            }
        };
        let left_uses = self.get_expr_uses(left);
        let right_uses = self.get_expr_uses(right);
        let (uses, binder) = match kind {
            BinaryExpr::App => (left_uses | right_uses, None),
            BinaryExpr::Lam(cb) | BinaryExpr::Forall(cb) => {
                (left_uses | expr_uses::under_binder(right_uses), Some(cb))
            }
        };
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            let r_loose = match kind {
                BinaryExpr::App => self.loose_bvar_range(right),
                BinaryExpr::Lam(_) | BinaryExpr::Forall(_) => {
                    dec_loose(self.loose_bvar_range(right))
                }
            };
            Some(self.loose_bvar_range(left).max(r_loose))
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(left) || self.expr_has_fvar(right));
        let next_id = self.expr_packed.len() as u32;
        let packed = self.encode_binary_packed(
            next_id, ptag, binder, left, right, uses, high_loose, has_fvar,
        );
        if let Some((idx, h)) = probe {
            return self.push_new_packed_at(idx, h, packed, uses, high_loose, has_fvar);
        }
        assert!(
            next < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        if next / 64 >= self.adjacent_pairs.len() {
            self.adjacent_pairs.resize(next / 64 + 1, 0);
        }
        self.adjacent_pairs[next / 64] |= 1 << (next % 64);
        self.expr_packed.push(packed.raw());
        self.expr_uses.push(uses);
        if let Some(lr) = high_loose {
            self.expr_wide.high_loose.push((next as u32, lr));
        }
        if has_fvar {
            self.expr_wide.fvar_exprs.push(next as u32);
        }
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
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::LET => {
                    p.b() == body.0
                        && expr_wide.lets[p.a() as usize] == (ty.0, value.0)
                        && expr_wide.let_is_non_dep(p.a()) == non_dep
                }
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::LetE
                        && e.a == ty.0
                        && e.b == value.0
                        && e.c == body.0
                        && ((e.flags & expr_flags::NON_DEP_LET) != 0) == non_dep
                }
                _ => false,
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let uses = self.get_expr_uses(ty)
            | self.get_expr_uses(value)
            | expr_uses::under_binder(self.get_expr_uses(body));
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(
                self.loose_bvar_range(ty)
                    .max(self.loose_bvar_range(value))
                    .max(dec_loose(self.loose_bvar_range(body))),
            )
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty()
            && (self.expr_has_fvar(ty) || self.expr_has_fvar(value) || self.expr_has_fvar(body));
        let let_idx = self.expr_wide.push_let(ty.0, value.0, non_dep);
        let packed = if let_idx < packed_tag::MAX_28BIT {
            PackedExpr::new(packed_tag::LET, let_idx, body.0)
        } else {
            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                expr_flags::HAS_LEVEL_PARAM
            } else {
                0
            };
            if has_fvar {
                flags |= expr_flags::HAS_FVAR;
            }
            if non_dep {
                flags |= expr_flags::NON_DEP_LET;
            }
            let ov = self.expr_wide.overflow.len() as u32;
            self.expr_wide.overflow.push(ExprHot {
                tag: ExprTag::LetE,
                flags,
                loose_bvar_range: high_loose.unwrap_or_else(|| expr_uses::exact_loose_range(uses)),
                a: ty.0,
                b: value.0,
                c: body.0,
            });
            PackedExpr::new(packed_tag::WIDE, 0, ov)
        };
        self.push_new_packed_at(empty_idx, h, packed, uses, high_loose, has_fvar)
    }

    /// Intern an inline `u64` natural number literal.
    pub fn intern_nat_u64(&mut self, v: u64) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_nat_u64(v);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::NAT => match p.a() {
                    packed_tag::NAT_INLINE_U32 => u64::from(p.b()) == v,
                    packed_tag::NAT_TABLE_U64 => expr_wide.nat64s[p.b() as usize] == v,
                    _ => false,
                },
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::LitNat
                        && e.c == 0
                        && (((e.b as u64) << 32) | (e.a as u64)) == v
                }
                _ => false,
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let packed = if v <= u32::MAX as u64 {
            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_INLINE_U32, v as u32)
        } else {
            let idx = self.expr_wide.nat64s.len() as u32;
            self.expr_wide.nat64s.push(v);
            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_TABLE_U64, idx)
        };
        self.push_new_packed_at(empty_idx, h, packed, 0, None, false)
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
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let cold_bignats = &self.cold_bignats;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::NAT => {
                    p.a() == packed_tag::NAT_COLD_BIG && &cold_bignats[p.b() as usize] == v
                }
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::LitNat && e.c != 0 && &cold_bignats[(e.c - 1) as usize] == v
                }
                _ => false,
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bignats.len() as u32;
        self.cold_bignats.push(v.clone());
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_COLD_BIG, idx),
            0,
            None,
            false,
        )
    }

    /// Zero-allocation-on-hit interning for string literal expressions.
    pub fn intern_str(&mut self, s: &str) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_str(s);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let cold_strings = &self.cold_strings;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::STR => cold_strings[p.b() as usize].as_ref() == s,
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::LitStr && cold_strings[e.a as usize].as_ref() == s
                }
                _ => false,
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_strings.len() as u32;
        self.cold_strings.push(s.into());
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::STR, 0, idx),
            0,
            None,
            false,
        )
    }

    /// Zero-allocation-on-hit interning for byte array literal expressions (`lean4export` 3.2.0).
    pub fn intern_bytes(&mut self, b: &[u8]) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_bytes(b);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let cold_bytes = &self.cold_bytes;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::BYTES => cold_bytes[p.b() as usize].as_ref() == b,
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::LitBytes && cold_bytes[e.a as usize].as_ref() == b
                }
                _ => false,
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let idx = self.cold_bytes.len() as u32;
        self.cold_bytes.push(b.into());
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::BYTES, 0, idx),
            0,
            None,
            false,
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
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            match p.tag() {
                packed_tag::PROJ => {
                    p.b() == struct_expr.0
                        && expr_wide.projs[p.a() as usize] == (struct_name.0, field_idx)
                }
                packed_tag::WIDE => {
                    let e = expr_wide.overflow[p.b() as usize];
                    e.tag == ExprTag::Proj
                        && e.a == struct_name.0
                        && e.b == field_idx
                        && e.c == struct_expr.0
                }
                _ => false,
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let uses = self.get_expr_uses(struct_expr);
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(self.loose_bvar_range(struct_expr))
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(struct_expr);
        let proj_idx = self.expr_wide.projs.len() as u32;
        self.expr_wide.projs.push((struct_name.0, field_idx));
        let packed = if proj_idx < packed_tag::MAX_28BIT {
            PackedExpr::new(packed_tag::PROJ, proj_idx, struct_expr.0)
        } else {
            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                expr_flags::HAS_LEVEL_PARAM
            } else {
                0
            };
            if has_fvar {
                flags |= expr_flags::HAS_FVAR;
            }
            let ov = self.expr_wide.overflow.len() as u32;
            self.expr_wide.overflow.push(ExprHot {
                tag: ExprTag::Proj,
                flags,
                loose_bvar_range: high_loose.unwrap_or_else(|| expr_uses::exact_loose_range(uses)),
                a: struct_name.0,
                b: field_idx,
                c: struct_expr.0,
            });
            PackedExpr::new(packed_tag::WIDE, 0, ov)
        };
        self.push_new_packed_at(empty_idx, h, packed, uses, high_loose, has_fvar)
    }

    pub fn intern_mdata(&mut self, inner: ExprId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::MData, inner.0);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            if p.tag() == packed_tag::MDATA {
                p.b() == inner.0
            } else if p.tag() == packed_tag::WIDE {
                let e = expr_wide.overflow[p.b() as usize];
                e.tag == ExprTag::MData && e.a == inner.0
            } else {
                false
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        let uses = self.get_expr_uses(inner);
        let high_loose = if (uses & expr_uses::HIGH) == 0 {
            None
        } else {
            Some(self.loose_bvar_range(inner))
        };
        let has_fvar = !self.expr_wide.fvar_exprs.is_empty() && self.expr_has_fvar(inner);
        let next_id = self.expr_packed.len() as u32;
        self.expr_wide.record_mdata(next_id);
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::MDATA, 0, inner.0),
            uses,
            high_loose,
            has_fvar,
        )
    }

    /// Intern a kernel-internal local free variable (`FVarId`).
    pub fn intern_fvar(&mut self, fvar: FVarId) -> ExprId {
        if self.has_uninterned_exprs {
            self.ensure_expr_table_indexed();
        }
        let h = hash_expr_u32_1(ExprTag::FVar, fvar.0);
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let empty_idx = match self.expr_table.find_or_slot(h, |slot| {
            let p = PackedExpr::from_raw(expr_packed[slot as usize]);
            if p.tag() == packed_tag::FVAR {
                p.b() == fvar.0
            } else if p.tag() == packed_tag::WIDE {
                let e = expr_wide.overflow[p.b() as usize];
                e.tag == ExprTag::FVar && e.a == fvar.0
            } else {
                false
            }
        }) {
            Ok(id) => return ExprId(id),
            Err(idx) => idx,
        };
        self.push_new_packed_at(
            empty_idx,
            h,
            PackedExpr::new(packed_tag::FVAR, 0, fvar.0),
            0,
            None,
            true,
        )
    }

    // -------------------------------------------------------------------------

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
        self.expr_packed.len()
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
            names_bytes_len: self.names.bytes_len(),
            levels_len: self.levels.len(),
            exprs_len: self.expr_packed.len(),
            wide: self.expr_wide.checkpoint(),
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
        assert!(
            ckpt.exprs_len <= self.expr_packed.len(),
            "ArenaCheckpoint exprs_len ({}) out of bounds (<= {})",
            ckpt.exprs_len,
            self.expr_packed.len()
        );
        self.expr_wide.assert_checkpoint_valid(ckpt.wide);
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

        let old_exprs_len = self.expr_packed.len();
        if self.skip_expr_side_caches
            && self.expr_table.len == 0
            && self.expr_table.slots.is_empty()
        {
            // Pure uninterned mode: O(1) rollback with zero hash-table or side-cache scanning.
            debug_assert!(self.adjacent_pairs.is_empty());
        } else {
            let expr_packed = &self.expr_packed;
            let expr_wide = &self.expr_wide;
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
                        expr_packed,
                        expr_wide,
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

        self.levels.truncate(ckpt.levels_len);
        self.level_has_param.truncate(ckpt.levels_len);
        self.expr_packed.truncate(ckpt.exprs_len);
        self.expr_wide.rollback(ckpt.wide, ckpt.exprs_len);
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

        maybe_shrink_vec(&mut self.levels, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.level_has_param, ckpt.levels_len, 16_384);
        maybe_shrink_vec(&mut self.expr_packed, ckpt.exprs_len, 65_536);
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
