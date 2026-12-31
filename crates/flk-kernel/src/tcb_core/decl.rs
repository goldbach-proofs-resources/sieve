//! Top-level Declaration Checker Entry Points & Header Validation (Ring 0).
//!
//! Untrusted `.olean` topological sorting and incremental wave dependency orchestration live
//! outside Ring 0 in [`crate::topo`] and are re-exported here for API compatibility.

use crate::arena::intern::GlobalArena;
use crate::readback::format_name;
use crate::types::{ExprId, ExprTag, KernelError, KernelOutcome, NameId};
use crate::{check_arena_v2, CheckPolicy, V2Session};
use rustc_hash::{FxHashMap, FxHashSet};
use std::time::Duration;

#[allow(unused_imports)]
pub(crate) use crate::topo::{
    check_reexport_and_upgrade_cycles, check_wave_theorem_cycles,
    check_wave_theorem_cycles_with_deps, collect_unit_direct_deps,
    collect_wave_theorem_deps_indexed, decl_unit_span, validate_extra_theorems_against_arena,
    ElidedDepsCheckpoint, ElidedProofDepGraph, WaveTheoremDeps,
};
pub use crate::topo::{
    topo_sort_arena_range, topo_sort_arena_range_with_upgrades, topo_sort_olean_arena,
    validate_inductive_block_spans,
};

/// Backwards-compatible alias for streaming `.olean` sessions (backed by `V2Session`).
pub type StreamingOleanSession = V2Session;

/// Configuration for `check_arena_with_config`, `check_file_with_config`, and
/// `check_ndjson_bytes_with_config`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckConfig {
    /// Worker thread count (`0` = auto-detect all available cores, `1` = single-threaded).
    pub num_threads: usize,
    /// Policy governing `unsafe`/`partial` declarations and compiler-trust axioms.
    pub policy: CheckPolicy,
    /// Retained for API compatibility (`0` or positive); `kernel` uses flat per-worker memos.
    pub cache_shard_limit: usize,
    /// Cross-audit cache verification sample rate (`0` = disabled, `1` = verify every cache hit,
    /// `N > 1` = verify 1 out of every `N` cache hits).
    pub verify_cache_rate: u32,
    /// Optional memory budget in MiB for worker heaps and alpha-isomorphic `CopyTable` sharing
    /// (`0` = default compact tier, `> 0` = budgeted high-throughput session strategy).
    pub session_budget_mib: usize,
}

impl Default for CheckConfig {
    fn default() -> Self {
        Self {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        }
    }
}

/// Summary cache statistics retained for `--json` and `CheckStats` API compatibility.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    /// New resident entries, including reinsertions after eviction.
    pub inserts: u64,
    pub evictions: u64,
}

/// Summary statistics returned by `*_with_config` entry points.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckStats {
    pub total_decls: usize,
    pub safe_checked: usize,
    pub inductive_blocks: usize,
    pub unsafe_skipped: usize,
    pub trust_axioms: usize,
    pub dag_nodes: usize,
    pub dag_edges: usize,
    pub ideal_weighted_speedup: f64,
    pub cache_stats: CacheStats,
    pub dag_time: Duration,
    pub check_time: Duration,
}

pub fn check_arena(arena: &GlobalArena) -> KernelOutcome {
    check_arena_with_config(arena, CheckConfig::default()).0
}

pub fn check_arena_parallel(arena: &GlobalArena, num_threads: usize) -> KernelOutcome {
    check_arena_with_config(
        arena,
        CheckConfig {
            num_threads,
            ..CheckConfig::default()
        },
    )
    .0
}

pub fn check_arena_with_config(
    arena: &GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    check_arena_v2(arena, config)
}

pub fn check_arena_chunk_parallel(
    arena: &GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    check_arena_v2(arena, config)
}

#[inline]
pub(crate) fn map_kernel_outcome(
    arena: &GlobalArena,
    name: NameId,
    res: Result<(), KernelError>,
) -> Result<(), KernelOutcome> {
    match res {
        Ok(()) => Ok(()),
        Err(e) if e.code == "UNIMPLEMENTED" => Err(KernelOutcome::Declined(e.detail)),
        Err(mut e) => {
            prefix_decl_name(&mut e, &format_name(arena, name));
            Err(KernelOutcome::Rejected(e))
        }
    }
}

#[inline]
pub(crate) fn prefix_decl_name(err: &mut KernelError, name: &str) {
    let tag = format!("[decl={name}] ");
    if !err.detail.starts_with(&tag) {
        err.detail = format!("{tag}{}", err.detail);
    }
}

/// Exact iterative closedness check for expressions whose `u16` `loose_bvar_range`
/// saturated at `u16::MAX` (65,535+ nested binders). Returns `true` iff any `BVar(idx)`
/// escapes the enclosing binder depth (`idx >= depth`).
#[cold]
pub(crate) fn expr_has_loose_bvar_exact(arena: &GlobalArena, root: ExprId) -> bool {
    let mut stack: Vec<(ExprId, u32)> = vec![(root, 0)];
    // Memoizes the smallest binder depth at which a node was already proven closed.
    // If a node has no escaping BVar at depth `d`, it also has none at any depth >= `d`.
    let mut min_closed_depth: FxHashMap<ExprId, u32> = FxHashMap::default();
    while let Some((e, depth)) = stack.pop() {
        let Some(hot) = arena.try_get_expr(e) else {
            continue;
        };
        if hot.loose_bvar_range == 0 {
            continue;
        }
        if hot.loose_bvar_range != u16::MAX && u32::from(hot.loose_bvar_range) <= depth {
            continue;
        }
        if let Some(&d_prev) = min_closed_depth.get(&e) {
            if d_prev <= depth {
                continue;
            }
        }
        min_closed_depth.insert(e, depth);
        match hot.tag {
            ExprTag::BVar => {
                if hot.a >= depth {
                    return true;
                }
            }
            ExprTag::Sort
            | ExprTag::Const
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::LitBytes
            | ExprTag::FVar => {}
            ExprTag::App => {
                stack.push((ExprId(hot.a), depth));
                stack.push((ExprId(hot.b), depth));
            }
            ExprTag::Lam | ExprTag::ForallE => {
                stack.push((ExprId(hot.a), depth));
                stack.push((ExprId(hot.b), depth.saturating_add(1)));
            }
            ExprTag::LetE => {
                stack.push((ExprId(hot.a), depth));
                stack.push((ExprId(hot.b), depth));
                stack.push((ExprId(hot.c), depth.saturating_add(1)));
            }
            ExprTag::Proj => {
                stack.push((ExprId(hot.c), depth));
            }
            ExprTag::MData => {
                stack.push((ExprId(hot.a), depth));
            }
        }
    }
    false
}

pub(crate) fn check_header_without_dup(
    arena: &GlobalArena,
    name: NameId,
    level_params: &[NameId],
    exprs: &[ExprId],
) -> Result<(), KernelError> {
    if level_params.len() > 1 {
        if level_params.len() <= 16 {
            for (i, &lp) in level_params.iter().enumerate() {
                if level_params[..i].contains(&lp) {
                    return Err(KernelError::new(
                        "DUP_LEVEL_PARAM",
                        format!(
                            "duplicate level parameter {} in {}",
                            format_name(arena, lp),
                            format_name(arena, name)
                        ),
                    ));
                }
            }
        } else {
            let mut seen_lps =
                FxHashSet::with_capacity_and_hasher(level_params.len(), Default::default());
            for &lp in level_params {
                if !seen_lps.insert(lp) {
                    return Err(KernelError::new(
                        "DUP_LEVEL_PARAM",
                        format!(
                            "duplicate level parameter {} in {}",
                            format_name(arena, lp),
                            format_name(arena, name)
                        ),
                    ));
                }
            }
        }
    }
    for &e in exprs {
        if (e.0 as usize) >= arena.exprs.nodes.len() {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    e.0,
                    format_name(arena, name)
                ),
            ));
        }
        let loose = arena.loose_bvar_range(e);
        if loose != 0 && (loose != u16::MAX || expr_has_loose_bvar_exact(arena, e)) {
            return Err(KernelError::new(
                "LOOSE_BVAR",
                format!(
                    "expression in {} contains loose BVar (range={})",
                    format_name(arena, name),
                    loose
                ),
            ));
        }
        if arena.expr_has_fvar(e) {
            return Err(KernelError::new(
                "LOOSE_FVAR",
                format!(
                    "expression in {} contains free variable (FVar)",
                    format_name(arena, name),
                ),
            ));
        }
        if level_params.is_empty() && arena.expr_has_level_param(e) {
            return Err(KernelError::new(
                "UNDECLARED_LEVEL_PARAM",
                format!(
                    "expression in {} references a universe parameter not declared in level_params",
                    format_name(arena, name),
                ),
            ));
        }
    }
    Ok(())
}
