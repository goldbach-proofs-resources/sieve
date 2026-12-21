//! Zero-I/O re-export reconciliation and transitive axiom audit helpers over `GlobalArena`.

use crate::arena::intern::GlobalArena;
use crate::types::{Decl, DeclId, ExprId, ExprTag, KernelError, LevelId, NameId};
use rustc_hash::{FxHashMap, FxHashSet};

type Result<T> = std::result::Result<T, KernelError>;

fn format_error(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}

pub(crate) fn decl_type(d: &Decl) -> ExprId {
    match d {
        Decl::Axiom { ty, .. }
        | Decl::Definition { ty, .. }
        | Decl::Theorem { ty, .. }
        | Decl::Opaque { ty, .. }
        | Decl::Quot { ty, .. } => *ty,
        Decl::Inductive(v) => v.ty,
        Decl::Constructor(v) => v.ty,
        Decl::Recursor(v) => v.ty,
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(super) enum PropCheck {
    IsProp,
    NotProp,
    UnknownHead,
}

#[derive(Copy, Clone, Debug)]
#[cfg(feature = "native-io")]
pub(super) struct DeferredPropCheck {
    pub(super) name: NameId,
    pub(super) ty: ExprId,
    pub(super) module: usize,
}

// Lean.Environment.subsumesInfo checks axioms with isPropCheap. A repeated
// safe header for a hidden definition is not by itself evidence of proof irrelevance.
pub(super) fn check_prop_cheap(a: &GlobalArena, ty: ExprId, before: usize) -> PropCheck {
    let mut head = a.get_expr(ty);
    while head.tag == ExprTag::ForallE {
        head = a.get_expr(ExprId(head.b));
    }
    let mut argc = 0;
    while head.tag == ExprTag::App {
        argc += 1;
        head = a.get_expr(ExprId(head.a));
    }
    if head.tag != ExprTag::Const {
        return PropCheck::NotProp;
    }
    let Some(id) = a.get_decl_id(NameId(head.a)) else {
        return PropCheck::UnknownHead;
    };
    if id.0 as usize >= before {
        return PropCheck::UnknownHead;
    }
    let mut pred = a.get_expr(decl_type(a.get_decl(id)));
    for _ in 0..argc {
        if pred.tag != ExprTag::ForallE {
            return PropCheck::NotProp;
        }
        pred = a.get_expr(ExprId(pred.b));
    }
    if pred.tag == ExprTag::Sort && LevelId(pred.a) == LevelId::ZERO {
        PropCheck::IsProp
    } else {
        PropCheck::NotProp
    }
}

fn is_prop_cheap(a: &GlobalArena, ty: ExprId, before: usize) -> bool {
    check_prop_cheap(a, ty, before) == PropCheck::IsProp
}

#[cfg(feature = "native-io")]
fn origin_of(origins: &[(u32, usize)], idx: usize) -> usize {
    let pos = origins.partition_point(|&(start, _)| (start as usize) <= idx);
    debug_assert!(pos > 0);
    origins[pos - 1].1
}

#[inline]
fn expr_eq(a: &GlobalArena, x: ExprId, y: ExprId) -> bool {
    x == y || super::equiv::expr_alpha_equiv(a, x, a, y)
}

fn same_theorem_signature(a: &GlobalArena, first: &Decl, second: &Decl) -> bool {
    if !expr_eq(a, decl_type(first), decl_type(second)) {
        return false;
    }
    matches!(
        (first, second),
        (
            Decl::Theorem {
                level_params: p,
                all,
                ..
            },
            Decl::Theorem {
                level_params: q,
                all: others,
                ..
            },
        ) if p == q && all == others
    )
}

fn push_extra_theorem_dedup(a: &GlobalArena, extras: &mut Vec<Decl>, decl: &Decl) {
    let Decl::Theorem {
        name,
        level_params,
        ty,
        val,
        all,
    } = decl
    else {
        return;
    };
    let already_present = extras.iter().any(|ex| {
        matches!(
            ex,
            Decl::Theorem {
                name: en,
                level_params: elp,
                ty: ety,
                val: eval,
                all: eall,
            } if en == name
                && elp == level_params
                && expr_eq(a, *ety, *ty)
                && expr_eq(a, *eval, *val)
                && eall == all
        )
    });
    if !already_present {
        extras.push(decl.clone());
    }
}

fn subsumes(a: &GlobalArena, first: &Decl, second: &Decl, before: usize) -> bool {
    if !expr_eq(a, decl_type(first), decl_type(second)) {
        return false;
    }
    match (first, second) {
        (
            Decl::Theorem {
                level_params: p,
                val: v1,
                all,
                ..
            },
            Decl::Theorem {
                level_params: q,
                val: v2,
                all: others,
                ..
            },
        ) => p == q && all == others && expr_eq(a, *v1, *v2),
        (
            Decl::Theorem {
                level_params: p,
                all,
                ..
            },
            Decl::Axiom {
                name,
                level_params: q,
                is_unsafe: false,
                ..
            },
        ) => p == q && all.as_ref() == [*name],
        (
            Decl::Axiom {
                level_params: p,
                is_unsafe: x,
                ty,
                ..
            },
            Decl::Axiom {
                level_params: q,
                is_unsafe: y,
                ..
            },
        ) => p == q && x == y && is_prop_cheap(a, *ty, before),
        _ => false,
    }
}

/// Rollback-safe metadata produced when merging a `.kproof` overlay onto a pre-verified base.
#[derive(Clone, Debug, Default)]
pub struct ReexportMergeDelta {
    /// Re-exported theorems matching a verified base theorem's signature but carrying a distinct
    /// proof body (`val`) that must still be type-checked and axiom-audited without mutating base.
    pub extra_theorems: Vec<Decl>,
    /// Base `Axiom` slots temporarily upgraded to `Theorem` by the overlay, stored as
    /// `(base_decl_idx, original_decl)` for exact restoration on rollback.
    pub upgraded_base_undo: Vec<(usize, Decl)>,
}

impl ReexportMergeDelta {
    /// Restore any temporarily upgraded base declarations back to their pre-overlay state.
    pub fn restore_base(&mut self, a: &mut GlobalArena) {
        for (idx, decl) in self.upgraded_base_undo.drain(..).rev() {
            if idx < a.decls.len() {
                a.decls[idx] = decl;
            }
        }
    }

    /// Smallest upgraded base `DeclId` (if any), used to tighten session cache invalidation.
    pub fn min_upgraded_decl_id(&self) -> Option<u32> {
        self.upgraded_base_undo
            .iter()
            .map(|(idx, _)| *idx as u32)
            .min()
    }
}

/// Like `merge_reexports`, but preserves `a.decls[..start]` for daemon rollback safety:
/// - Validates all suffix decisions in a pure read-only pass before mutating `a` (100% atomic on Err).
/// - Identical base theorems/axioms are dropped without mutating `a.decls[..start]`.
/// - Re-exported theorems with a different proof term are collected in `extra_theorems`.
/// - Base `Axiom` -> `Theorem` upgrades are recorded in `upgraded_base_undo`.
#[cfg(test)]
pub(crate) fn merge_reexports_daemon(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
) -> Result<ReexportMergeDelta> {
    merge_reexports_daemon_with_demoted(a, start, first_block, None)
}

/// Like `merge_reexports`, preserving `a.decls[..start]` for daemon rollback safety, and
/// additionally accepting `demoted_theorem_slots` (base slots whose original `Decl::Theorem`
/// proof bodies were verified and demoted to `Decl::Axiom` stubs by `--lazy-proofs`) so `.kproof`
/// re-exports preserve exact parity with non-lazy mode.
pub(crate) fn merge_reexports_daemon_with_demoted(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
    demoted_theorem_slots: Option<&FxHashSet<usize>>,
) -> Result<ReexportMergeDelta> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        return Ok(ReexportMergeDelta::default());
    }
    enum Step {
        Keep,
        Upgrade { orig_first: usize },
        ExtraThm,
        Drop,
    }
    // Phase 1: Pure read-only validation so any conflict leaves `a` completely untouched.
    let mut winner: FxHashMap<usize, usize> = FxHashMap::default();
    let mut steps = Vec::with_capacity(end - start);
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let Some(first_id) = a.get_decl_id(name) else {
            return Err(format_error("missing declaration index"));
        };
        let first = first_id.0 as usize;
        if first == read {
            steps.push(Step::Keep);
            write += 1;
        } else {
            let cur = winner.get(&first).copied().unwrap_or(first);
            if first >= start {
                if subsumes(a, &a.decls[read], &a.decls[cur], read) {
                    winner.insert(first, read);
                    steps.push(Step::Upgrade { orig_first: first });
                } else if subsumes(a, &a.decls[cur], &a.decls[read], read) {
                    steps.push(Step::Drop);
                } else {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        a.format_name(name),
                    ));
                }
            } else if demoted_theorem_slots.is_some_and(|s| s.contains(&first)) {
                match (&a.decls[cur], &a.decls[read]) {
                    (
                        Decl::Axiom {
                            level_params: p,
                            ty: base_ty,
                            is_unsafe: false,
                            ..
                        },
                        Decl::Theorem {
                            level_params: q,
                            ty: overlay_ty,
                            ..
                        },
                    ) if p == q && expr_eq(a, *base_ty, *overlay_ty) => {
                        steps.push(Step::ExtraThm);
                    }
                    (
                        Decl::Axiom {
                            level_params: p,
                            ty: base_ty,
                            is_unsafe: false,
                            ..
                        },
                        Decl::Axiom {
                            level_params: q,
                            ty: overlay_ty,
                            is_unsafe: false,
                            ..
                        },
                    ) if p == q && expr_eq(a, *base_ty, *overlay_ty) => {
                        steps.push(Step::Drop);
                    }
                    _ => {
                        return Err(KernelError::new(
                            "olean_duplicate_constant",
                            a.format_name(name),
                        ));
                    }
                }
            } else if subsumes(a, &a.decls[cur], &a.decls[read], read) {
                steps.push(Step::Drop);
            } else if same_theorem_signature(a, &a.decls[cur], &a.decls[read]) {
                steps.push(Step::ExtraThm);
            } else if subsumes(a, &a.decls[read], &a.decls[cur], read) {
                winner.insert(first, read);
                steps.push(Step::Upgrade { orig_first: first });
            } else {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    a.format_name(name),
                ));
            }
        }
    }
    boundaries.push(write as u32);

    // Phase 2: Infallible in-place commit.
    let mut delta = ReexportMergeDelta::default();
    let mut upgraded_seen = FxHashSet::default();
    let mut commit_write = start;
    for (offset, step) in steps.into_iter().enumerate() {
        let read = start + offset;
        match step {
            Step::Keep => {
                let name = a.decls[read].name();
                a.decls.swap(read, commit_write);
                a.decl_by_name.insert(name, DeclId(commit_write as u32));
                commit_write += 1;
            }
            Step::Upgrade { orig_first } => {
                let slot = if orig_first < start {
                    if upgraded_seen.insert(orig_first) {
                        delta
                            .upgraded_base_undo
                            .push((orig_first, a.decls[orig_first].clone()));
                    }
                    orig_first
                } else {
                    boundaries[orig_first - start] as usize
                };
                a.decls.swap(slot, read);
            }
            Step::ExtraThm => {
                delta.extra_theorems.push(a.decls[read].clone());
            }
            Step::Drop => {}
        }
    }
    debug_assert_eq!(commit_write, write);
    a.decls.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    Ok(delta)
}

// Compact only the newly appended suffix. Moving a canonical theorem into the
// previous slot preserves DeclIds already referenced by earlier modules.
// Uses a two-phase validate-then-commit pass so any error leaves `a` untouched.
pub(crate) fn merge_reexports(a: &mut GlobalArena, start: usize, first_block: usize) -> Result<()> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        return Ok(());
    }
    enum Step {
        Keep,
        Upgrade { orig_first: usize },
        ExtraThm,
        Drop,
    }
    // Phase 1: Pure read-only validation so any conflict leaves `a` completely untouched.
    let mut winner: FxHashMap<usize, usize> = FxHashMap::default();
    let mut steps = Vec::with_capacity(end - start);
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let first = a
            .get_decl_id(name)
            .ok_or_else(|| format_error("missing declaration index"))?
            .0 as usize;
        if first == read {
            steps.push(Step::Keep);
            write += 1;
        } else {
            let cur = winner.get(&first).copied().unwrap_or(first);
            if subsumes(a, &a.decls[read], &a.decls[cur], read) {
                winner.insert(first, read);
                steps.push(Step::Upgrade { orig_first: first });
            } else if subsumes(a, &a.decls[cur], &a.decls[read], read) {
                steps.push(Step::Drop);
            } else if same_theorem_signature(a, &a.decls[cur], &a.decls[read]) {
                steps.push(Step::ExtraThm);
            } else {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    a.format_name(name),
                ));
            }
        }
    }
    boundaries.push(write as u32);

    // Phase 2: Infallible in-place commit.
    let mut commit_write = start;
    for (offset, step) in steps.into_iter().enumerate() {
        let read = start + offset;
        match step {
            Step::Keep => {
                let name = a.decls[read].name();
                a.decls.swap(read, commit_write);
                a.decl_by_name.insert(name, DeclId(commit_write as u32));
                commit_write += 1;
            }
            Step::Upgrade { orig_first } => {
                let slot = if orig_first < start {
                    orig_first
                } else {
                    boundaries[orig_first - start] as usize
                };
                a.decls.swap(slot, read);
            }
            Step::ExtraThm => {
                let extra = a.decls[read].clone();
                let mut extras = std::mem::take(&mut a.extra_theorems);
                push_extra_theorem_dedup(a, &mut extras, &extra);
                a.extra_theorems = extras;
            }
            Step::Drop => {}
        }
    }
    debug_assert_eq!(commit_write, write);
    a.decls.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    Ok(())
}

/// Associative re-export reconciliation for contiguous sub-range merges.
///
/// Matches `merge_reexports` identically while preserving exact originating module
/// indices and deferring `isPropCheap` checks whose head predicate has not yet appeared
/// in a non-prefix sub-range `[l..r)` with `l > 0`.
#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_reexports_range(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
    dst_is_global_prefix: bool,
    dst_origins: &mut Vec<(u32, usize)>,
    src_origins: &[(u32, usize)],
    deferred: &mut Vec<DeferredPropCheck>,
    upgraded_from_axiom: &mut Vec<DeferredPropCheck>,
) -> std::result::Result<usize, (usize, KernelError)> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        dst_origins.reserve(src_origins.len());
        for &(off, module) in src_origins {
            dst_origins.push((off + start as u32, module));
        }
        return Ok(0);
    }
    let mut cross_module_upgrades = 0usize;
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let read_mod = origin_of(src_origins, read - start);
        let first = a
            .get_decl_id(name)
            .ok_or_else(|| (read_mod, format_error("missing declaration index")))?
            .0 as usize;
        if first == read {
            a.decls.swap(read, write);
            a.decl_by_name.insert(name, DeclId(write as u32));
            write += 1;
        } else if subsumes(a, &a.decls[read], &a.decls[first], read) {
            cross_module_upgrades += 1;
            if !dst_is_global_prefix
                && matches!(a.decls[first], Decl::Axiom { .. })
                && matches!(a.decls[read], Decl::Theorem { .. })
            {
                let first_mod = if first < start {
                    origin_of(dst_origins, first)
                } else {
                    origin_of(src_origins, first - start)
                };
                upgraded_from_axiom.push(DeferredPropCheck {
                    name,
                    ty: decl_type(&a.decls[first]),
                    module: first_mod,
                });
            }
            a.decls.swap(first, read);
        } else if subsumes(a, &a.decls[first], &a.decls[read], read) {
            // Subsumed (identical proof body, theorem subsuming axiom, or matching Prop axiom).
        } else if same_theorem_signature(a, &a.decls[first], &a.decls[read]) {
            let extra = a.decls[read].clone();
            let mut extras = std::mem::take(&mut a.extra_theorems);
            push_extra_theorem_dedup(a, &mut extras, &extra);
            a.extra_theorems = extras;
        } else {
            let defer_axiom = !dst_is_global_prefix
                && expr_eq(a, decl_type(&a.decls[first]), decl_type(&a.decls[read]))
                && matches!(
                    (&a.decls[first], &a.decls[read]),
                    (
                        Decl::Axiom {
                            level_params: p,
                            is_unsafe: x,
                            ty,
                            ..
                        },
                        Decl::Axiom {
                            level_params: q,
                            is_unsafe: y,
                            ..
                        },
                    ) if p == q
                        && x == y
                        && check_prop_cheap(a, *ty, read) == PropCheck::UnknownHead
                );
            if defer_axiom {
                deferred.push(DeferredPropCheck {
                    name,
                    ty: decl_type(&a.decls[read]),
                    module: read_mod,
                });
            } else {
                return Err((
                    read_mod,
                    KernelError::new("olean_duplicate_constant", a.format_name(name)),
                ));
            }
        }
    }
    boundaries.push(write as u32);
    a.decls.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    let src_len = (end - start) as u32;
    for (idx, &(off, module)) in src_origins.iter().enumerate() {
        let next_off = src_origins.get(idx + 1).map_or(src_len, |&(next, _)| next);
        let new_start = boundaries[off as usize];
        let new_end = boundaries[next_off as usize];
        if new_start < new_end {
            dst_origins.push((new_start, module));
        }
    }
    Ok(cross_module_upgrades)
}

/// Return sorted, deduplicated display names of all `Decl::Axiom` declarations in `arena`.
pub fn collect_arena_axioms(arena: &GlobalArena) -> Vec<String> {
    let mut axioms: Vec<String> = arena
        .decls
        .iter()
        .filter_map(|decl| match decl {
            Decl::Axiom { name, .. } => Some(arena.format_name(*name)),
            Decl::Definition { .. }
            | Decl::Theorem { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. }
            | Decl::Inductive(_)
            | Decl::Constructor(_)
            | Decl::Recursor(_) => None,
        })
        .collect();
    axioms.sort_unstable();
    axioms.dedup();
    axioms
}

/// Collect sorted, deduplicated display names of all `Decl::Axiom` declarations transitively
/// reachable from `root_names` and `extra_theorems` in `arena`, including implicit kernel
/// dependencies (`LitNat -> Nat`, `LitStr -> String/List/Char/Nat`, `Nat.beq`/`Nat.ble -> Bool`)
/// and base re-export proofs stored in `arena.extra_theorems`.
pub fn collect_transitive_axioms_for_roots(
    arena: &GlobalArena,
    root_names: &[NameId],
    extra_theorems: &[Decl],
) -> Vec<String> {
    let wk = crate::arena::intern::WellKnownNames::from_arena(arena);
    let mut base_extra_by_name: FxHashMap<NameId, Vec<&Decl>> = FxHashMap::default();
    for ex in &arena.extra_theorems {
        base_extra_by_name.entry(ex.name()).or_default().push(ex);
    }

    let mut visited_decls: FxHashSet<usize> = FxHashSet::default();
    let mut visited_base_extra_names: FxHashSet<NameId> = FxHashSet::default();
    let mut visited_exprs: FxHashSet<u32> = FxHashSet::default();
    let mut decl_stack: Vec<usize> = Vec::new();
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut axioms: Vec<String> = Vec::new();

    let push_name = |name: NameId, visited: &mut FxHashSet<usize>, stack: &mut Vec<usize>| {
        if let Some(did) = arena.get_decl_id(name) {
            let idx = did.0 as usize;
            if idx < arena.decls.len() && visited.insert(idx) {
                stack.push(idx);
            }
        }
    };
    let push_expr = |eid: ExprId, visited: &mut FxHashSet<u32>, stack: &mut Vec<ExprId>| {
        if (eid.0 as usize) < arena.expr_hot.len() && visited.insert(eid.0) {
            stack.push(eid);
        }
    };

    for &root in root_names {
        push_name(root, &mut visited_decls, &mut decl_stack);
    }

    let seed_decl = |decl: &Decl,
                     axioms: &mut Vec<String>,
                     visited_decls: &mut FxHashSet<usize>,
                     decl_stack: &mut Vec<usize>,
                     visited_exprs: &mut FxHashSet<u32>,
                     expr_stack: &mut Vec<ExprId>| {
        match decl {
            Decl::Axiom { name, ty, .. } => {
                axioms.push(arena.format_name(*name));
                push_expr(*ty, visited_exprs, expr_stack);
            }
            Decl::Definition { ty, val, .. }
            | Decl::Theorem { ty, val, .. }
            | Decl::Opaque { ty, val, .. } => {
                push_expr(*ty, visited_exprs, expr_stack);
                push_expr(*val, visited_exprs, expr_stack);
            }
            Decl::Quot { ty, .. } => {
                push_expr(*ty, visited_exprs, expr_stack);
            }
            Decl::Inductive(info) => {
                push_expr(info.ty, visited_exprs, expr_stack);
                for &nm in info.all.iter().chain(info.ctors.iter()) {
                    push_name(nm, visited_decls, decl_stack);
                }
            }
            Decl::Constructor(info) => {
                push_expr(info.ty, visited_exprs, expr_stack);
                push_name(info.indep_ind, visited_decls, decl_stack);
            }
            Decl::Recursor(info) => {
                push_expr(info.ty, visited_exprs, expr_stack);
                for &nm in info.all.iter() {
                    push_name(nm, visited_decls, decl_stack);
                }
                for rule in info.rules.iter() {
                    push_name(rule.ctor, visited_decls, decl_stack);
                    push_expr(rule.rhs, visited_exprs, expr_stack);
                }
            }
        }
    };

    for ex in extra_theorems {
        seed_decl(
            ex,
            &mut axioms,
            &mut visited_decls,
            &mut decl_stack,
            &mut visited_exprs,
            &mut expr_stack,
        );
    }

    loop {
        while let Some(didx) = decl_stack.pop() {
            let decl = &arena.decls[didx];
            seed_decl(
                decl,
                &mut axioms,
                &mut visited_decls,
                &mut decl_stack,
                &mut visited_exprs,
                &mut expr_stack,
            );
            let dname = decl.name();
            if !base_extra_by_name.is_empty() && visited_base_extra_names.insert(dname) {
                if let Some(extras) = base_extra_by_name.get(&dname) {
                    for &ex in extras {
                        seed_decl(
                            ex,
                            &mut axioms,
                            &mut visited_decls,
                            &mut decl_stack,
                            &mut visited_exprs,
                            &mut expr_stack,
                        );
                    }
                }
            }
        }
        let Some(eid) = expr_stack.pop() else {
            break;
        };
        let hot = arena.get_expr(eid);
        match hot.tag {
            ExprTag::Const => {
                let cname = NameId(hot.a);
                push_name(cname, &mut visited_decls, &mut decl_stack);
                if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                    for n in [wk.bool_, wk.bool_true, wk.bool_false]
                        .into_iter()
                        .flatten()
                    {
                        push_name(n, &mut visited_decls, &mut decl_stack);
                    }
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                push_expr(ExprId(hot.a), &mut visited_exprs, &mut expr_stack);
                push_expr(ExprId(hot.b), &mut visited_exprs, &mut expr_stack);
            }
            ExprTag::LetE => {
                push_expr(ExprId(hot.a), &mut visited_exprs, &mut expr_stack);
                push_expr(ExprId(hot.b), &mut visited_exprs, &mut expr_stack);
                push_expr(ExprId(hot.c), &mut visited_exprs, &mut expr_stack);
            }
            ExprTag::Proj => {
                push_name(NameId(hot.a), &mut visited_decls, &mut decl_stack);
                push_expr(ExprId(hot.c), &mut visited_exprs, &mut expr_stack);
            }
            ExprTag::MData => {
                push_expr(ExprId(hot.a), &mut visited_exprs, &mut expr_stack);
            }
            ExprTag::LitNat => {
                for n in [wk.nat, wk.nat_zero, wk.nat_succ].into_iter().flatten() {
                    push_name(n, &mut visited_decls, &mut decl_stack);
                }
            }
            ExprTag::LitStr => {
                for n in [
                    wk.string,
                    wk.string_of_list,
                    wk.string_mk,
                    wk.list,
                    wk.list_nil,
                    wk.list_cons,
                    wk.char_,
                    wk.char_of_nat,
                    wk.nat,
                    wk.nat_zero,
                    wk.nat_succ,
                ]
                .into_iter()
                .flatten()
                {
                    push_name(n, &mut visited_decls, &mut decl_stack);
                }
            }
            ExprTag::BVar | ExprTag::FVar | ExprTag::Sort => {}
        }
    }

    axioms.sort_unstable();
    axioms.dedup();
    axioms
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BinderInfo, LevelId};

    #[test]
    fn issue391_p1_transitive_axioms_cover_lit_nat_lit_str_nat_beq_and_base_extra_theorems() {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let n_sorry = a.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_bool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_str = a.intern_name_str(NameId::ANONYMOUS, "String");
        let n_beq = a.intern_name_str(n_nat, "beq");
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let n_lit_nat_thm = a.intern_name_str(NameId::ANONYMOUS, "LitNatThm");
        let n_lit_str_thm = a.intern_name_str(NameId::ANONYMOUS, "LitStrThm");
        let n_beq_thm = a.intern_name_str(NameId::ANONYMOUS, "BeqThm");
        let n_reexp_thm = a.intern_name_str(NameId::ANONYMOUS, "ReexpThm");
        let n_user = a.intern_name_str(NameId::ANONYMOUS, "UserThm");

        let e_sorry = a.intern_const(n_sorry, &[]);
        let e_p = a.intern_const(n_p, &[]);
        let e_beq = a.intern_const(n_beq, &[]);
        let e_lit_nat = a.intern_nat_u64(42);
        let e_lit_str = a.intern_str("hi");

        a.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        // Forged/axiom-tainted `Nat`, `String`, and `Bool` types to verify implicit reachability.
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_str,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_bool,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Theorem {
            name: n_beq,
            level_params: Box::default(),
            ty: e_p,
            val: e_p,
            all: Box::new([n_beq]),
        });
        a.push_decl(Decl::Theorem {
            name: n_lit_nat_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_lit_nat,
            all: Box::new([n_lit_nat_thm]),
        });
        a.push_decl(Decl::Theorem {
            name: n_lit_str_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_lit_str,
            all: Box::new([n_lit_str_thm]),
        });
        a.push_decl(Decl::Theorem {
            name: n_beq_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_beq,
            all: Box::new([n_beq_thm]),
        });
        // Base `ReexpThm` has clean primary proof `P`, but an alternate proof in
        // `arena.extra_theorems` referencing `sorryAx`!
        let b0 = a.intern_bvar(0);
        let lam_p = a.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
        a.push_decl(Decl::Theorem {
            name: n_reexp_thm,
            level_params: Box::default(),
            ty: e_p,
            val: lam_p,
            all: Box::new([n_reexp_thm]),
        });
        a.extra_theorems.push(Decl::Theorem {
            name: n_reexp_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_sorry,
            all: Box::new([n_reexp_thm]),
        });
        let e_reexp = a.intern_const(n_reexp_thm, &[]);
        a.push_decl(Decl::Theorem {
            name: n_user,
            level_params: Box::default(),
            ty: e_p,
            val: e_reexp,
            all: Box::new([n_user]),
        });

        let ax_nat = collect_transitive_axioms_for_roots(&a, &[n_lit_nat_thm], &[]);
        assert!(
            ax_nat.iter().any(|x| x == "Nat"),
            "LitNat must reach Nat: {ax_nat:?}"
        );

        let ax_str = collect_transitive_axioms_for_roots(&a, &[n_lit_str_thm], &[]);
        assert!(
            ax_str.iter().any(|x| x == "String"),
            "LitStr must reach String: {ax_str:?}"
        );
        assert!(
            ax_str.iter().any(|x| x == "Nat"),
            "LitStr must reach Nat: {ax_str:?}"
        );

        let ax_beq = collect_transitive_axioms_for_roots(&a, &[n_beq_thm], &[]);
        assert!(
            ax_beq.iter().any(|x| x == "Bool"),
            "Nat.beq must reach Bool: {ax_beq:?}"
        );

        let ax_reexp = collect_transitive_axioms_for_roots(&a, &[n_user], &[]);
        assert!(
            ax_reexp.iter().any(|x| x == "sorryAx"),
            "arena.extra_theorems must be traversed for reachable roots: {ax_reexp:?}"
        );
    }
}
