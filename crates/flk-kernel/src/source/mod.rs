//! Compact hot/cold `ProgramView` adapter over `GlobalArena`.
//!
//! - **Hot view**: 8-byte `SrcExpr(u32, u32)` nodes (8 per 64B cache line),
//!   transparent `MData` dereferencing, zero-copy `&[u16]` `uses` bitmask,
//!   deduplicated flat `Lists`, and dense `by_name: Vec<u32>` table.
//! - **Cold view**: Retains `&'a GlobalArena` untouched so binder names,
//!   `BinderInfo`, `MData`, and hierarchical `NameNode`s remain available for
//!   diagnostics, LSP, and future elaborator integration.

mod classify;
mod expr;
mod lower;
mod program;
mod subset;
mod sync;
#[cfg(test)]
mod tests;

pub(crate) use classify::*;
pub(crate) use expr::*;
pub(crate) use lower::*;

use std::ops::Deref;

use num_bigint::BigUint;
use rustc_hash::FxHashMap;

use super::direct::DirectCold;
use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::types::{LevelNode, NameId};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Group {
    pub(crate) first: u32,
    pub(crate) end: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnedCheckpoint {
    pub(crate) exprs_len: usize,
    lets_len: usize,
    projs_len: usize,
    nat64s_len: usize,
    lists: ListsCheckpoint,
    cached_well_known: WellKnownNames,
    cached_type_anns: [Option<Name>; 4],
    cached_wk_names_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnedFullCheckpoint {
    expr: OwnedCheckpoint,
    decls_len: usize,
    partials_len: usize,
    inds_len: usize,
    ctors_len: usize,
    recs_len: usize,
    groups_len: usize,
    by_name_len: usize,
    extra_theorems_len: usize,
    first_decline: Option<NameId>,
    unsafe_skipped: usize,
    trust_axioms: usize,
    inductive_block_count: usize,
    synced_decls: usize,
    synced_blocks: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SyncWaveDelta {
    pub(crate) groups_start: usize,
    pub(crate) partials_start: usize,
    pub(crate) unsafe_skipped: usize,
    pub(crate) trust_axioms: usize,
    pub(crate) inductive_blocks: usize,
}

/// Owned, incrementally extendable hot source tables for `kernel_v2`.
/// Shared by both one-shot `check_arena_v2` and multi-wave `StreamingV2Session`.
pub(crate) struct OwnedProgram {
    pub(crate) nodes: Vec<SrcNode>,
    pub(crate) uses_hi: PagedHighUses,
    pub(crate) lets: Vec<(E, E)>,
    pub(crate) projs: Vec<(Name, u32)>,
    pub(crate) nat64s: Vec<u64>,
    pub(crate) lists: Lists,
    pub(crate) decls: Vec<DeclEntry>,
    pub(crate) compiler_partials: Vec<DeclEntry>,
    pub(crate) inds: Vec<IndEntry>,
    pub(crate) ctors: Vec<CtorEntry>,
    pub(crate) recs: Vec<RecEntry>,
    pub(crate) groups: Vec<Group>,
    /// 5-state dense lookup indexed by `NameId`:
    /// - `u32::MAX`: unseen / unregistered
    /// - `SKIPPED_UNSAFE`: duplicate-checked unsafe decl skipped under `OleanLibrary`
    /// - `SKIPPED_PARTIAL`: partial decl omitted from subset programs (`from_arena_subset`)
    /// - `PARTIAL_BIT | pidx`: `compiler_partials[pidx]` (`pidx < SKIPPED_PARTIAL & !PARTIAL_BIT`)
    /// - `0..PARTIAL_BIT`: logical `decls[idx]`
    pub(crate) by_name: Vec<u32>,
    /// 2-byte declaration class & fast-path flags indexed by `Name`, kept strictly synced with `by_name`.
    pub(crate) name_flags: Vec<u16>,
    /// Per-declaration encoded syntactic `Sort` return arity (`decls[i]` -> `SORT_ARITY_*`).
    pub(crate) decl_sort_arity: Vec<u8>,
    /// Per-declaration 64-bit universe-invariant `Prop` parameter mask (`decls[i]`).
    pub(crate) decl_prop_dom: Vec<u64>,
    pub(crate) extra_theorems: Vec<DeclEntry>,
    pub(crate) first_decline: Option<NameId>,
    pub(crate) unsafe_skipped: usize,
    pub(crate) trust_axioms: usize,
    pub(crate) inductive_block_count: usize,
    pub(crate) synced_exprs: usize,
    pub(crate) synced_decls: usize,
    pub(crate) synced_blocks: usize,
    pub(crate) has_any_mdata: bool,
    /// Compact 1-bit-per-expr bitset of all synced `ExprTag::MData` nodes (`0..synced_exprs`),
    /// eliminating random DRAM reads into `arena.expr_hot` across incremental waves.
    pub(crate) mdata_bits: Vec<u64>,
    /// Resolved non-`MData` inner target for each synced `ExprTag::MData` node.
    pub(crate) mdata_target: FxHashMap<u32, u32>,
    pub(crate) cached_well_known: WellKnownNames,
    pub(crate) cached_type_anns: [Option<Name>; 4],
    pub(crate) cached_wk_names_len: usize,
    /// True when the program uses Lean `v4.38` (`lean4export 3.2.0`) semantics.
    pub(crate) v320: bool,
    /// Precomputed global `NamesOnlyEarlierConstants` certificate (`Some(true)` iff every
    /// `TAG_CONST`/`TAG_PROJ` reachable from every safe group strictly precedes its
    /// visibility limit and all nodes are DAG-ordered). `None` when not precomputed.
    pub(crate) no_forward_refs: Option<bool>,
}

/// Cold name/metadata backend for `ProgramView`: either a full `GlobalArena`
/// (used by `.olean` / `.kproof` / `V2Session` / `V2Transaction`) or compact
/// `DirectCold` tables decoded straight from NDJSON without `GlobalArena`.
#[derive(Clone, Copy)]
pub(crate) enum ColdNames<'a> {
    Arena(&'a GlobalArena),
    Direct(&'a DirectCold),
}

pub(crate) struct ProgramView<'a> {
    pub(crate) owned: &'a OwnedProgram,
    pub(crate) cold: ColdNames<'a>,
    /// Direct slice caches eliminating double indirection through `owned` on the hottest reads.
    pub(crate) nodes: &'a [SrcNode],
    pub(crate) decls: &'a [DeclEntry],
    pub(crate) by_name: &'a [u32],
    pub(crate) name_flags: &'a [u16],
    pub(crate) decl_sort_arity: &'a [u8],
    pub(crate) decl_prop_dom: &'a [u64],
    pub(crate) uses_hi: &'a PagedHighUses,
    pub(crate) big: &'a [BigUint],
    pub(crate) strings: &'a [Box<str>],
    pub(crate) byte_arrays: &'a [Box<[u8]>],
    pub(crate) levels: &'a [LevelNode],
    pub(crate) well_known: WellKnownNames,
    pub(crate) type_anns: [Option<Name>; 4],
}

impl Deref for ProgramView<'_> {
    type Target = OwnedProgram;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.owned
    }
}
