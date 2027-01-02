//! Unified transitive axiom-closure engine, `PagedBitset`, `LazyAxiomTracker`, `sorryAx`
//! reachability analysis, and canonical NDJSON error classification (zero unsafe, WASM32 clean).
//!
//! Serves CLI (`--kproof`, `--olean`, `--lazy-proofs`, `--serve-kproof`, `check_batch`),
//! `flk-wasm`, and `flk-ffi` from a single authoritative implementation so axiom auditing and
//! implicit kernel dependencies (`LitNat`, `LitStr`, `Nat.beq`/`Nat.ble`, `rule.ctor`) never drift.

use std::collections::HashSet;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::kernel::audit_support::{AuditDeclKind, AuditExpr, AuditFullExprKind, AuditProgramView};
#[cfg(feature = "native-io")]
use crate::parse::olean_lazy::LazyWaveContext;
use crate::snapshot::SnapshotLazyMeta;
use crate::types::{Decl, ExprId, ExprTag, KernelError, KernelOutcome, NameId};

/// Classify a `parse_ndjson*` / `DirectNdjsonStream` error into a `KernelOutcome`.
///
/// Format/resource limits (`UNIMPLEMENTED`, `DECLINED_LIMIT`, `UNSUPPORTED_FORMAT`) map to
/// `KernelOutcome::Declined` (exit 2); all malformed or invalid payloads map to `Rejected` (exit 1).
#[inline]
pub fn ndjson_error_to_outcome(err: KernelError) -> KernelOutcome {
    if err.code == "UNIMPLEMENTED"
        || err.code == "DECLINED_LIMIT"
        || err.code == "UNSUPPORTED_FORMAT"
    {
        KernelOutcome::Declined(err.detail)
    } else {
        KernelOutcome::Rejected(err)
    }
}

#[derive(Default)]
pub struct ImplicitDepFlags {
    pub lit_nat: bool,
    pub lit_str: bool,
    pub lit_bytes: bool,
    pub nat_cmp: bool,
}

fn enqueue_implicit_lit_nat(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [wk.nat, wk.nat_zero, wk.nat_succ].into_iter().flatten() {
        on_name(n);
    }
}

fn enqueue_implicit_lit_str(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [
        wk.string,
        wk.string_of_list,
        wk.string_mk,
        wk.byte_array,
        wk.array_mk,
        wk.uint8,
        wk.uint8_of_nat,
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
        on_name(n);
    }
}

fn enqueue_implicit_lit_bytes(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [
        wk.byte_array,
        wk.array_mk,
        wk.uint8,
        wk.uint8_of_nat,
        wk.list,
        wk.list_nil,
        wk.list_cons,
        wk.nat,
        wk.nat_zero,
        wk.nat_succ,
    ]
    .into_iter()
    .flatten()
    {
        on_name(n);
    }
}

fn enqueue_implicit_nat_cmp(wk: &WellKnownNames, on_name: &mut impl FnMut(NameId)) {
    for n in [wk.bool_, wk.bool_true, wk.bool_false]
        .into_iter()
        .flatten()
    {
        on_name(n);
    }
}

/// Unified expression-graph traversal for transitive axiom closure and lazy-proof dependency
/// capture. Includes implicit kernel dependencies for `ExprTag::LitNat`, `ExprTag::LitStr`, and
/// native `Nat.beq`/`Nat.ble` reductions (`Bool`/`Bool.true`/`Bool.false`).
pub fn drain_expr_stack(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    expr_stack: &mut Vec<ExprId>,
    implicit_seen: &mut ImplicitDepFlags,
    mut mark_expr: impl FnMut(ExprId) -> bool,
    mut on_name: impl FnMut(NameId),
) {
    let expr_len = arena.num_exprs();
    let mut push = |eid: ExprId, stack: &mut Vec<ExprId>| {
        if (eid.0 as usize) < expr_len && mark_expr(eid) {
            stack.push(eid);
        }
    };
    while let Some(eid) = expr_stack.pop() {
        if (eid.0 as usize) >= expr_len {
            continue;
        }
        let hot = arena.get_expr(eid);
        match hot.tag {
            ExprTag::Const => {
                let cname = NameId(hot.a);
                on_name(cname);
                if !implicit_seen.nat_cmp
                    && (Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble)
                {
                    implicit_seen.nat_cmp = true;
                    enqueue_implicit_nat_cmp(wk, &mut on_name);
                }
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                push(ExprId(hot.a), expr_stack);
                push(ExprId(hot.b), expr_stack);
            }
            ExprTag::LetE => {
                push(ExprId(hot.a), expr_stack);
                push(ExprId(hot.b), expr_stack);
                push(ExprId(hot.c), expr_stack);
            }
            ExprTag::Proj => {
                on_name(NameId(hot.a));
                push(ExprId(hot.c), expr_stack);
            }
            ExprTag::MData => {
                push(ExprId(hot.a), expr_stack);
            }
            ExprTag::LitNat => {
                if !implicit_seen.lit_nat {
                    implicit_seen.lit_nat = true;
                    enqueue_implicit_lit_nat(wk, &mut on_name);
                }
            }
            ExprTag::LitStr => {
                if !implicit_seen.lit_str {
                    implicit_seen.lit_str = true;
                    enqueue_implicit_lit_str(wk, &mut on_name);
                }
            }
            ExprTag::LitBytes => {
                if !implicit_seen.lit_bytes {
                    implicit_seen.lit_bytes = true;
                    enqueue_implicit_lit_bytes(wk, &mut on_name);
                }
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
        }
    }
}

/// Tracks verified theorem slots stripped during `--lazy-proofs` along with their captured
/// proof-body declaration dependencies so transitive axiom auditing remains exact after stripping.
pub struct LazyAxiomTracker {
    pub track_theorem_val_deps: bool,
    pub demoted_theorem_slots: FxHashSet<usize>,
    pub stripped_val_deps: FxHashMap<usize, Vec<usize>>,
}

impl LazyAxiomTracker {
    pub fn new(track_theorem_val_deps: bool) -> Self {
        Self {
            track_theorem_val_deps,
            demoted_theorem_slots: FxHashSet::default(),
            stripped_val_deps: FxHashMap::default(),
        }
    }

    /// Capture verified theorem slots and (when subgraph auditing is active) merge the exact
    /// per-theorem declaration-index dependencies precomputed in parallel during
    /// `V2Session::verify_wave_theorems_with_extras_and_deps`.
    #[cfg(feature = "native-io")]
    pub fn record_wave_precomputed(
        &mut self,
        arena: &GlobalArena,
        ctx: &LazyWaveContext<'_>,
        exact_deps: Vec<(usize, Vec<usize>)>,
    ) {
        for &slot in ctx.materialized_theorem_slots {
            self.demoted_theorem_slots.insert(slot);
        }
        for extra in ctx.extra_theorems {
            if let Some(did) = arena.get_decl_id(extra.name()) {
                self.demoted_theorem_slots.insert(did.0 as usize);
            }
        }
        if !self.track_theorem_val_deps {
            return;
        }
        for (slot, mut deps) in exact_deps {
            if deps.is_empty() {
                continue;
            }
            let entry = self.stripped_val_deps.entry(slot).or_default();
            if entry.is_empty() {
                deps.sort_unstable();
                deps.dedup();
                *entry = deps;
            } else {
                entry.extend(deps);
                entry.sort_unstable();
                entry.dedup();
            }
        }
    }

    pub fn export_snapshot_meta(
        &self,
        elided_proof_deps: Vec<(u32, Vec<u32>)>,
    ) -> SnapshotLazyMeta {
        let mut demoted_theorem_slots: Vec<u32> = self
            .demoted_theorem_slots
            .iter()
            .map(|&s| u32::try_from(s).expect("decl slot fits in u32"))
            .collect();
        demoted_theorem_slots.sort_unstable();
        demoted_theorem_slots.dedup();

        let mut stripped_val_deps: Vec<(u32, Vec<u32>)> = self
            .stripped_val_deps
            .iter()
            .filter_map(|(&slot, deps)| {
                if deps.is_empty() {
                    return None;
                }
                let mut out: Vec<u32> = deps
                    .iter()
                    .map(|&d| u32::try_from(d).expect("dep slot fits in u32"))
                    .collect();
                out.sort_unstable();
                out.dedup();
                Some((u32::try_from(slot).expect("decl slot fits in u32"), out))
            })
            .collect();
        stripped_val_deps.sort_unstable_by_key(|(slot, _)| *slot);

        SnapshotLazyMeta {
            demoted_theorem_slots,
            elided_proof_deps,
            stripped_val_deps,
        }
    }

    pub fn from_snapshot_meta(meta: &SnapshotLazyMeta) -> Self {
        let mut demoted_theorem_slots = FxHashSet::with_capacity_and_hasher(
            meta.demoted_theorem_slots.len(),
            Default::default(),
        );
        for &slot in &meta.demoted_theorem_slots {
            demoted_theorem_slots.insert(slot as usize);
        }
        let mut stripped_val_deps =
            FxHashMap::with_capacity_and_hasher(meta.stripped_val_deps.len(), Default::default());
        for (slot, deps) in &meta.stripped_val_deps {
            stripped_val_deps.insert(
                *slot as usize,
                deps.iter().map(|&d| d as usize).collect::<Vec<usize>>(),
            );
        }
        Self {
            track_theorem_val_deps: true,
            demoted_theorem_slots,
            stripped_val_deps,
        }
    }
}

/// Sparse two-level paged bitset (4096 bits / 512 B per page) with O(touched) reset.
/// Eliminates the O(arena.expr_hot.len()) (~400 MiB on Mathlib) per-daemon / per-worker
/// generation-array allocation while keeping dense local traversals cache-hot.
#[derive(Default)]
pub struct PagedBitset {
    /// Maps `page_idx = idx >> 12` -> slot in `pages` (`u32::MAX` = untouched).
    dir: Vec<u32>,
    /// Reusable pool of 4096-bit pages (`[u64; 64]`).
    pages: Vec<[u64; 64]>,
    /// `(dir_idx, page_slot)` entries dirtied during the current traversal.
    dirty: Vec<(u32, u32)>,
    /// Distinct elements inserted since the last reset.
    count: usize,
}

impl PagedBitset {
    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub fn insert(&mut self, idx: usize) -> bool {
        let page_idx = idx >> 12;
        let word_idx = (idx >> 6) & 63;
        let bit = 1u64 << (idx & 63);
        if page_idx >= self.dir.len() {
            self.dir.resize(page_idx + 1, u32::MAX);
        }
        let slot = match self.dir[page_idx] {
            u32::MAX => {
                let s = self.dirty.len();
                if s == self.pages.len() {
                    self.pages.push([0u64; 64]);
                }
                self.dir[page_idx] = s as u32;
                self.dirty.push((page_idx as u32, s as u32));
                s
            }
            s => s as usize,
        };
        let w = &mut self.pages[slot][word_idx];
        if (*w & bit) != 0 {
            return false;
        }
        *w |= bit;
        self.count += 1;
        true
    }

    pub fn clear_and_cap(&mut self) {
        for &(dir_idx, slot) in &self.dirty {
            self.pages[slot as usize] = [0u64; 64];
            self.dir[dir_idx as usize] = u32::MAX;
        }
        self.dirty.clear();
        self.count = 0;
        const MAX_POOLED_PAGES: usize = 256; // 128 KiB warm cap
        if self.pages.len() > MAX_POOLED_PAGES {
            self.pages.truncate(MAX_POOLED_PAGES);
            self.pages.shrink_to(MAX_POOLED_PAGES);
        }
        const MAX_DIR_CAP: usize = 65_536; // covers 268M exprs in 256 KiB
        if self.dir.capacity() > MAX_DIR_CAP {
            self.dir.clear();
            self.dir.shrink_to(0);
        }
    }
}

/// Single shared transitive axiom-closure engine used by one-shot CLI (`--kproof`,
/// `--olean`, `--lazy-proofs`, NDJSON), incremental `--serve-kproof` daemon auditing,
/// parallel `check_batch` workers, `flk-wasm`, and `flk-ffi`.
///
/// `extra_decls` optionally supplies detached candidate declarations indexed virtually at
/// `arena.decls.len() .. arena.decls.len() + extra_decls.len()` without mutating `arena.decls`.
#[allow(clippy::too_many_arguments)]
pub fn collect_transitive_axioms_core(
    arena: &GlobalArena,
    extra_decls: &[Decl],
    wk: &WellKnownNames,
    roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    visited_decls: &mut PagedBitset,
    visited_exprs: &mut PagedBitset,
    mut for_each_decl_by_name: impl FnMut(NameId, &mut dyn FnMut(usize)),
    mut for_each_extra_theorem: impl FnMut(NameId, &mut dyn FnMut(ExprId, ExprId)),
) -> Vec<String> {
    let base_decls_len = arena.decls.len();
    let total_decls_len = base_decls_len + extra_decls.len();
    let expr_len = arena.num_exprs();

    let mut decl_stack: Vec<usize> = Vec::with_capacity(roots.len());
    let mut expr_stack: Vec<ExprId> = Vec::new();
    let mut implicit_seen = ImplicitDepFlags::default();
    let mut used_axioms = Vec::new();
    let mut seen_axiom_names = HashSet::new();

    let push_decl = |idx: usize, visited: &mut PagedBitset, stack: &mut Vec<usize>| {
        if idx < total_decls_len && visited.insert(idx) {
            stack.push(idx);
        }
    };

    let push_expr = |eid: ExprId, visited: &mut PagedBitset, stack: &mut Vec<ExprId>| {
        let idx = eid.0 as usize;
        if idx < expr_len && visited.insert(idx) {
            stack.push(eid);
        }
    };

    for &root in roots {
        push_decl(root, visited_decls, &mut decl_stack);
    }

    while let Some(decl_idx) = decl_stack.pop() {
        let decl = if decl_idx < base_decls_len {
            &arena.decls[decl_idx]
        } else {
            &extra_decls[decl_idx - base_decls_len]
        };
        match decl {
            Decl::Axiom { name, ty, .. } => {
                let is_demoted_theorem =
                    lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&decl_idx));
                if is_demoted_theorem {
                    push_expr(*ty, visited_exprs, &mut expr_stack);
                    if let Some(deps) =
                        lazy_axioms.and_then(|la| la.stripped_val_deps.get(&decl_idx))
                    {
                        for &dep_idx in deps {
                            push_decl(dep_idx, visited_decls, &mut decl_stack);
                        }
                    }
                    for_each_extra_theorem(*name, &mut |extra_ty, extra_val| {
                        push_expr(extra_ty, visited_exprs, &mut expr_stack);
                        push_expr(extra_val, visited_exprs, &mut expr_stack);
                    });
                } else {
                    let formatted = arena.format_name(*name);
                    if seen_axiom_names.insert(formatted.clone()) {
                        used_axioms.push(formatted);
                    }
                    push_expr(*ty, visited_exprs, &mut expr_stack);
                }
            }
            Decl::Theorem { name, ty, val, .. } => {
                push_expr(*ty, visited_exprs, &mut expr_stack);
                push_expr(*val, visited_exprs, &mut expr_stack);
                if let Some(deps) = lazy_axioms.and_then(|la| la.stripped_val_deps.get(&decl_idx)) {
                    for &dep_idx in deps {
                        push_decl(dep_idx, visited_decls, &mut decl_stack);
                    }
                }
                for_each_extra_theorem(*name, &mut |extra_ty, extra_val| {
                    push_expr(extra_ty, visited_exprs, &mut expr_stack);
                    push_expr(extra_val, visited_exprs, &mut expr_stack);
                });
            }
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                push_expr(*ty, visited_exprs, &mut expr_stack);
                push_expr(*val, visited_exprs, &mut expr_stack);
            }
            Decl::Quot { ty, .. } => {
                push_expr(*ty, visited_exprs, &mut expr_stack);
            }
            Decl::Inductive(info) => {
                push_expr(info.ty, visited_exprs, &mut expr_stack);
                for &sibling_name in &info.all {
                    for_each_decl_by_name(sibling_name, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                }
                for &ctor_name in &info.ctors {
                    for_each_decl_by_name(ctor_name, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                }
            }
            Decl::Constructor(info) => {
                push_expr(info.ty, visited_exprs, &mut expr_stack);
                for_each_decl_by_name(info.indep_ind, &mut |idx| {
                    push_decl(idx, visited_decls, &mut decl_stack);
                });
            }
            Decl::Recursor(info) => {
                push_expr(info.ty, visited_exprs, &mut expr_stack);
                for &ind_name in &info.all {
                    for_each_decl_by_name(ind_name, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                }
                for rule in &info.rules {
                    for_each_decl_by_name(rule.ctor, &mut |idx| {
                        push_decl(idx, visited_decls, &mut decl_stack);
                    });
                    push_expr(rule.rhs, visited_exprs, &mut expr_stack);
                }
            }
        }

        drain_expr_stack(
            arena,
            wk,
            &mut expr_stack,
            &mut implicit_seen,
            |eid| {
                let idx = eid.0 as usize;
                idx < expr_len && visited_exprs.insert(idx)
            },
            |name| {
                for_each_decl_by_name(name, &mut |idx| {
                    push_decl(idx, visited_decls, &mut decl_stack);
                });
            },
        );
    }

    used_axioms.sort();
    used_axioms
}

pub fn collect_transitive_axioms_with_lazy(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
) -> Vec<String> {
    let mut extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> = FxHashMap::default();
    for extra in arena.extra_theorems.iter().chain(extra_theorems.iter()) {
        if let Decl::Theorem { name, ty, val, .. } = extra {
            extra_theorems_by_name
                .entry(*name)
                .or_default()
                .push((*ty, *val));
        }
    }

    let wk = WellKnownNames::from_arena(arena);
    let mut visited_decls = PagedBitset::default();
    let mut visited_exprs = PagedBitset::default();
    collect_transitive_axioms_core(
        arena,
        &[],
        &wk,
        roots,
        lazy_axioms,
        &mut visited_decls,
        &mut visited_exprs,
        |name, push| {
            if let Some(indices) = name_to_decls.get(&name) {
                for &idx in indices {
                    push(idx);
                }
            }
        },
        |name, push| {
            if let Some(extras) = extra_theorems_by_name.get(&name) {
                for &(extra_ty, extra_val) in extras {
                    push(extra_ty, extra_val);
                }
            }
        },
    )
}

/// Collect sorted, deduplicated display names of all `Decl::Axiom` declarations transitively
/// reachable from `root_names` and `extra_theorems` in `arena`, including implicit kernel
/// dependencies (`LitNat`, `LitStr`, `Nat.beq`/`Nat.ble`, `rule.ctor`) and base re-export proofs
/// stored in `arena.extra_theorems`.
pub fn collect_transitive_axioms_for_roots(
    arena: &GlobalArena,
    root_names: &[NameId],
    extra_theorems: &[Decl],
) -> Vec<String> {
    collect_transitive_axioms_for_roots_with_lazy(arena, root_names, extra_theorems, None)
}

/// Like [`collect_transitive_axioms_for_roots`], additionally honoring `lazy_axioms` for
/// proof-elided `FLKSNAP\x02` bases so stripped theorem slots are not reported as axioms while
/// their captured proof-body dependencies remain transitively audited.
pub fn collect_transitive_axioms_for_roots_with_lazy(
    arena: &GlobalArena,
    root_names: &[NameId],
    extra_theorems: &[Decl],
    lazy_axioms: Option<&LazyAxiomTracker>,
) -> Vec<String> {
    let mut base_extra_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> = FxHashMap::default();
    for ex in &arena.extra_theorems {
        if let Decl::Theorem { name, ty, val, .. } = ex {
            base_extra_by_name
                .entry(*name)
                .or_default()
                .push((*ty, *val));
        }
    }

    let base_len = arena.decls.len();
    let mut roots: Vec<usize> = Vec::with_capacity(root_names.len() + extra_theorems.len());
    for &root in root_names {
        if let Some(did) = arena.get_decl_id(root) {
            let idx = did.0 as usize;
            if idx < base_len {
                roots.push(idx);
            }
        }
    }
    for i in 0..extra_theorems.len() {
        roots.push(base_len + i);
    }

    let wk = WellKnownNames::from_arena(arena);
    let mut visited_decls = PagedBitset::default();
    let mut visited_exprs = PagedBitset::default();
    collect_transitive_axioms_core(
        arena,
        extra_theorems,
        &wk,
        &roots,
        lazy_axioms,
        &mut visited_decls,
        &mut visited_exprs,
        |name, push| {
            if let Some(did) = arena.get_decl_id(name) {
                let idx = did.0 as usize;
                if idx < base_len {
                    push(idx);
                }
            }
        },
        |name, push| {
            if let Some(extras) = base_extra_by_name.get(&name) {
                for &(extra_ty, extra_val) in extras {
                    push(extra_ty, extra_val);
                }
            }
        },
    )
}

/// Collect sorted, deduplicated display names of all `Decl::Axiom` declarations in `arena`,
/// excluding verified theorem slots stripped by `--lazy-proofs`.
pub fn collect_all_arena_axioms(
    arena: &GlobalArena,
    lazy_axioms: Option<&LazyAxiomTracker>,
) -> Vec<String> {
    let mut used = Vec::new();
    let mut seen = HashSet::new();
    for (idx, decl) in arena.decls.iter().enumerate() {
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        if !is_demoted {
            if let Decl::Axiom { name, .. } = decl {
                let formatted = arena.format_name(*name);
                if seen.insert(formatted.clone()) {
                    used.push(formatted);
                }
            }
        }
    }
    used.sort();
    used
}

/// Collect sorted, deduplicated display names of all `Decl::Axiom` declarations in `arena`.
pub fn collect_all_axioms(arena: &GlobalArena) -> Vec<String> {
    collect_all_arena_axioms(arena, None)
}

/// Fast O(N_expr) pre-check: returns `true` iff any expression or stripped lazy dependency in
/// `arena` references an un-demoted `sorryAx` axiom.
pub fn arena_mentions_sorry_ax(
    arena: &GlobalArena,
    lazy_axioms: Option<&LazyAxiomTracker>,
) -> bool {
    let mut sorry_slots: Vec<usize> = Vec::new();
    let mut sorry_name_ids: Vec<u32> = Vec::new();
    for (idx, decl) in arena.decls.iter().enumerate() {
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        if !is_demoted {
            if let Decl::Axiom { name, .. } = decl {
                if arena.format_name(*name) == "sorryAx" {
                    sorry_slots.push(idx);
                    if !sorry_name_ids.contains(&name.0) {
                        sorry_name_ids.push(name.0);
                    }
                }
            }
        }
    }
    if sorry_slots.is_empty() {
        return false;
    }
    if arena.exprs.nodes.iter().enumerate().any(|(i, &node)| {
        if !arena.expr_wide.mdata_aliases.is_empty()
            && arena.expr_wide.mdata_aliases.contains_key(&(i as u32))
        {
            return false;
        }
        match node.tag() {
            flk_ir::src_ir::TAG_CONST => sorry_name_ids.contains(&node.a()),
            flk_ir::src_ir::TAG_PROJ => arena
                .exprs
                .projs
                .get(node.a() as usize)
                .is_some_and(|&(sname, _)| sorry_name_ids.contains(&sname)),
            _ => false,
        }
    }) {
        return true;
    }
    if let Some(la) = lazy_axioms {
        if la
            .stripped_val_deps
            .values()
            .any(|deps| deps.iter().any(|d| sorry_slots.contains(d)))
        {
            return true;
        }
    }
    false
}

/// Collect sorted, deduplicated display names of all declarations in `scope_roots` that
/// transitively depend on `sorryAx`.
pub fn collect_sorry_declarations_with_lazy(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    scope_roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
) -> Vec<String> {
    collect_sorry_declarations_with_lazy_and_seeds(
        arena,
        name_to_decls,
        scope_roots,
        lazy_axioms,
        extra_theorems,
        None,
    )
}

/// Like [`collect_sorry_declarations_with_lazy`], additionally seeding reverse reachability
/// with pre-computed `sorry_declarations` names from cached modules whose theorem bodies were
/// elided during incremental `.olean` verification, ensuring dirty dependents of cached sorry
/// theorems remain 100% accurately flagged.
pub fn collect_sorry_declarations_with_lazy_and_seeds(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    scope_roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    extra_sorry_seeds: Option<&HashSet<String>>,
) -> Vec<String> {
    collect_sorry_declarations_with_lazy_and_seeds_opt_extras(
        arena,
        name_to_decls,
        scope_roots,
        lazy_axioms,
        extra_theorems,
        extra_sorry_seeds,
        true,
    )
}

/// Like [`collect_sorry_declarations_with_lazy_and_seeds`], additionally controlling whether
/// `arena.extra_theorems` edges are included (used to distinguish primary-module sorry taint
/// from re-exported `extra_theorem` sorry taint when attributing per-module cache certs).
pub fn collect_sorry_declarations_with_lazy_and_seeds_opt_extras(
    arena: &GlobalArena,
    name_to_decls: &FxHashMap<NameId, Vec<usize>>,
    scope_roots: &[usize],
    lazy_axioms: Option<&LazyAxiomTracker>,
    extra_theorems: &[Decl],
    extra_sorry_seeds: Option<&HashSet<String>>,
    include_arena_extras: bool,
) -> Vec<String> {
    let has_seeds = extra_sorry_seeds.is_some_and(|s| !s.is_empty());
    if arena.decls.is_empty()
        || scope_roots.is_empty()
        || (!has_seeds && !arena_mentions_sorry_ax(arena, lazy_axioms))
    {
        return Vec::new();
    }

    let mut sorry_seed_indices = Vec::new();
    let mut is_sorry_ax = vec![false; arena.decls.len()];
    for (idx, decl) in arena.decls.iter().enumerate() {
        let is_demoted = lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
        let mut is_root_sorry_ax = false;
        if !is_demoted {
            if let Decl::Axiom { name, .. } = decl {
                if arena.format_name(*name) == "sorryAx" {
                    is_sorry_ax[idx] = true;
                    is_root_sorry_ax = true;
                    sorry_seed_indices.push(idx);
                }
            }
        }
        if !is_root_sorry_ax {
            if let Some(seeds) = extra_sorry_seeds {
                if seeds.contains(&arena.format_name(decl.name())) {
                    sorry_seed_indices.push(idx);
                }
            }
        }
    }
    if sorry_seed_indices.is_empty() {
        return Vec::new();
    }

    let mut extra_theorems_by_name: FxHashMap<NameId, Vec<(ExprId, ExprId)>> = FxHashMap::default();
    if include_arena_extras {
        for extra in &arena.extra_theorems {
            if let Decl::Theorem { name, ty, val, .. } = extra {
                extra_theorems_by_name
                    .entry(*name)
                    .or_default()
                    .push((*ty, *val));
            }
        }
    }
    for extra in extra_theorems {
        if let Decl::Theorem { name, ty, val, .. } = extra {
            extra_theorems_by_name
                .entry(*name)
                .or_default()
                .push((*ty, *val));
        }
    }

    let wk = WellKnownNames::from_arena(arena);
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); arena.decls.len()];
    let mut expr_stamp = vec![0u32; arena.num_exprs()];
    let mut dep_stamp = vec![0u32; arena.decls.len()];
    let mut expr_stack: Vec<ExprId> = Vec::new();

    for (idx, decl) in arena.decls.iter().enumerate() {
        let stamp = (idx as u32).saturating_add(1);
        expr_stack.clear();

        let push_expr = |eid: ExprId, stamps: &mut [u32], stack: &mut Vec<ExprId>| {
            if let Some(slot) = stamps.get_mut(eid.0 as usize) {
                if *slot != stamp {
                    *slot = stamp;
                    stack.push(eid);
                }
            }
        };
        let add_name_deps = |target: NameId, rev: &mut [Vec<usize>], dstamp: &mut [u32]| {
            if let Some(indices) = name_to_decls.get(&target) {
                for &dep_idx in indices {
                    if dep_idx != idx && dep_idx < rev.len() && dstamp[dep_idx] != stamp {
                        dstamp[dep_idx] = stamp;
                        rev[dep_idx].push(idx);
                    }
                }
            }
        };

        match decl {
            Decl::Axiom { name, ty, .. } => {
                let is_demoted =
                    lazy_axioms.is_some_and(|la| la.demoted_theorem_slots.contains(&idx));
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
                if is_demoted {
                    if let Some(deps) = lazy_axioms.and_then(|la| la.stripped_val_deps.get(&idx)) {
                        for &dep_idx in deps {
                            if dep_idx != idx
                                && dep_idx < rev_adj.len()
                                && dep_stamp[dep_idx] != stamp
                            {
                                dep_stamp[dep_idx] = stamp;
                                rev_adj[dep_idx].push(idx);
                            }
                        }
                    }
                    if let Some(extras) = extra_theorems_by_name.get(name) {
                        for &(ety, eval) in extras {
                            push_expr(ety, &mut expr_stamp, &mut expr_stack);
                            push_expr(eval, &mut expr_stamp, &mut expr_stack);
                        }
                    }
                }
            }
            Decl::Theorem { name, ty, val, .. } => {
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
                push_expr(*val, &mut expr_stamp, &mut expr_stack);
                if let Some(deps) = lazy_axioms.and_then(|la| la.stripped_val_deps.get(&idx)) {
                    for &dep_idx in deps {
                        if dep_idx != idx && dep_idx < rev_adj.len() && dep_stamp[dep_idx] != stamp
                        {
                            dep_stamp[dep_idx] = stamp;
                            rev_adj[dep_idx].push(idx);
                        }
                    }
                }
                if let Some(extras) = extra_theorems_by_name.get(name) {
                    for &(ety, eval) in extras {
                        push_expr(ety, &mut expr_stamp, &mut expr_stack);
                        push_expr(eval, &mut expr_stamp, &mut expr_stack);
                    }
                }
            }
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
                push_expr(*val, &mut expr_stamp, &mut expr_stack);
            }
            Decl::Quot { ty, .. } => {
                push_expr(*ty, &mut expr_stamp, &mut expr_stack);
            }
            Decl::Inductive(info) => {
                push_expr(info.ty, &mut expr_stamp, &mut expr_stack);
                for &sib in &info.all {
                    add_name_deps(sib, &mut rev_adj, &mut dep_stamp);
                }
                for &ctor in &info.ctors {
                    add_name_deps(ctor, &mut rev_adj, &mut dep_stamp);
                }
            }
            Decl::Constructor(info) => {
                push_expr(info.ty, &mut expr_stamp, &mut expr_stack);
                add_name_deps(info.indep_ind, &mut rev_adj, &mut dep_stamp);
            }
            Decl::Recursor(info) => {
                push_expr(info.ty, &mut expr_stamp, &mut expr_stack);
                for &ind_n in &info.all {
                    add_name_deps(ind_n, &mut rev_adj, &mut dep_stamp);
                }
                for rule in &info.rules {
                    add_name_deps(rule.ctor, &mut rev_adj, &mut dep_stamp);
                    push_expr(rule.rhs, &mut expr_stamp, &mut expr_stack);
                }
            }
        }

        let mut implicit_seen = ImplicitDepFlags::default();
        drain_expr_stack(
            arena,
            &wk,
            &mut expr_stack,
            &mut implicit_seen,
            |eid| match expr_stamp.get_mut(eid.0 as usize) {
                Some(slot) if *slot != stamp => {
                    *slot = stamp;
                    true
                }
                _ => false,
            },
            |target_name| {
                add_name_deps(target_name, &mut rev_adj, &mut dep_stamp);
            },
        );
    }

    let mut reaches_sorry = vec![false; arena.decls.len()];
    let mut queue = Vec::new();
    for &s_idx in &sorry_seed_indices {
        reaches_sorry[s_idx] = true;
        queue.push(s_idx);
    }
    while let Some(cur) = queue.pop() {
        for &parent in &rev_adj[cur] {
            if !reaches_sorry[parent] {
                reaches_sorry[parent] = true;
                queue.push(parent);
            }
        }
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for &root in scope_roots {
        if root < reaches_sorry.len() && reaches_sorry[root] && !is_sorry_ax[root] {
            let formatted = arena.format_name(arena.decls[root].name());
            if seen.insert(formatted.clone()) {
                out.push(formatted);
            }
        }
    }
    out.sort();
    out
}

/// Zero-copy `AuditProgramView` expression traversal for transitive axiom closure and `sorryAx`
/// reachability (used by `DirectProgram` NDJSON auditing without instantiating `GlobalArena`).
fn drain_expr_stack_view(
    view: &AuditProgramView<'_>,
    wk: &WellKnownNames,
    expr_stack: &mut Vec<AuditExpr>,
    implicit_seen: &mut ImplicitDepFlags,
    mut mark_expr: impl FnMut(AuditExpr) -> bool,
    mut on_name: impl FnMut(NameId),
) {
    let expr_len = view.expr_count();
    let mut push = |e: AuditExpr, stack: &mut Vec<AuditExpr>| {
        if e.index() < expr_len && mark_expr(e) {
            stack.push(e);
        }
    };
    while let Some(e) = expr_stack.pop() {
        let Some(kind) = view.expr_full_kind(e) else {
            continue;
        };
        match kind {
            AuditFullExprKind::Const { name, .. } => {
                on_name(name);
                if !implicit_seen.nat_cmp && (Some(name) == wk.nat_beq || Some(name) == wk.nat_ble)
                {
                    implicit_seen.nat_cmp = true;
                    enqueue_implicit_nat_cmp(wk, &mut on_name);
                }
            }
            AuditFullExprKind::App(a, b)
            | AuditFullExprKind::Lam(a, b)
            | AuditFullExprKind::Pi(a, b) => {
                push(a, expr_stack);
                push(b, expr_stack);
            }
            AuditFullExprKind::Let { ty, val, body } => {
                push(ty, expr_stack);
                push(val, expr_stack);
                push(body, expr_stack);
            }
            AuditFullExprKind::Proj {
                struct_name,
                struct_expr,
                ..
            } => {
                on_name(struct_name);
                push(struct_expr, expr_stack);
            }
            AuditFullExprKind::LitNatU64(_) | AuditFullExprKind::LitNatBig(_) => {
                if !implicit_seen.lit_nat {
                    implicit_seen.lit_nat = true;
                    enqueue_implicit_lit_nat(wk, &mut on_name);
                }
            }
            AuditFullExprKind::LitStr(_) => {
                if !implicit_seen.lit_str {
                    implicit_seen.lit_str = true;
                    enqueue_implicit_lit_str(wk, &mut on_name);
                }
            }
            AuditFullExprKind::LitBytes(_) => {
                if !implicit_seen.lit_bytes {
                    implicit_seen.lit_bytes = true;
                    enqueue_implicit_lit_bytes(wk, &mut on_name);
                }
            }
            AuditFullExprKind::BVar(_)
            | AuditFullExprKind::Sort(_)
            | AuditFullExprKind::FVar(_)
            | AuditFullExprKind::Invalid => {}
        }
    }
}

/// Collect sorted, deduplicated display names of all axioms transitively reachable from `roots`
/// directly over `AuditProgramView<'_>` (no `GlobalArena` required).
pub fn collect_transitive_axioms_view(
    view: &AuditProgramView<'_>,
    roots: &[usize],
    skipped_unsafe_axioms: &[u32],
) -> Vec<String> {
    let decl_count = view.decl_count();
    let expr_len = view.expr_count();
    let wk = view.well_known();

    let mut visited_decls = PagedBitset::default();
    let mut visited_exprs = PagedBitset::default();
    let mut decl_stack: Vec<usize> = Vec::with_capacity(roots.len());
    let mut expr_stack: Vec<AuditExpr> = Vec::new();
    let mut implicit_seen = ImplicitDepFlags::default();
    let mut used_axioms = Vec::new();
    let mut seen_axiom_names = HashSet::new();
    let skipped_set: FxHashSet<u32> = skipped_unsafe_axioms.iter().copied().collect();

    let push_decl = |idx: usize, visited: &mut PagedBitset, stack: &mut Vec<usize>| {
        if idx < decl_count && visited.insert(idx) {
            stack.push(idx);
        }
    };
    let push_expr = |e: AuditExpr, visited: &mut PagedBitset, stack: &mut Vec<AuditExpr>| {
        if e.index() < expr_len && visited.insert(e.index()) {
            stack.push(e);
        }
    };

    for &root in roots {
        push_decl(root, &mut visited_decls, &mut decl_stack);
    }

    while let Some(decl_idx) = decl_stack.pop() {
        let Some(decl) = view.decl_at(decl_idx) else {
            continue;
        };
        push_expr(decl.ty, &mut visited_exprs, &mut expr_stack);
        match decl.kind {
            AuditDeclKind::Axiom => {
                let formatted = view.format_name(decl.name);
                if seen_axiom_names.insert(formatted.clone()) {
                    used_axioms.push(formatted);
                }
            }
            AuditDeclKind::Def { rhs }
            | AuditDeclKind::Thm { rhs }
            | AuditDeclKind::Opaque { rhs } => {
                push_expr(rhs, &mut visited_exprs, &mut expr_stack);
            }
            AuditDeclKind::Quot(_) => {}
            AuditDeclKind::Ind(ind) => {
                for &sib in ind.all {
                    view.for_each_decl_index_by_name(NameId(sib), |idx| {
                        push_decl(idx, &mut visited_decls, &mut decl_stack);
                    });
                }
                for &ctor in ind.ctors {
                    view.for_each_decl_index_by_name(NameId(ctor), |idx| {
                        push_decl(idx, &mut visited_decls, &mut decl_stack);
                    });
                }
            }
            AuditDeclKind::Ctor(c) => {
                view.for_each_decl_index_by_name(c.induct, |idx| {
                    push_decl(idx, &mut visited_decls, &mut decl_stack);
                });
            }
            AuditDeclKind::Rec(r) => {
                for &ind_n in r.all {
                    view.for_each_decl_index_by_name(NameId(ind_n), |idx| {
                        push_decl(idx, &mut visited_decls, &mut decl_stack);
                    });
                }
                for rule in r.rules_iter() {
                    view.for_each_decl_index_by_name(rule.ctor, |idx| {
                        push_decl(idx, &mut visited_decls, &mut decl_stack);
                    });
                    push_expr(rule.rhs, &mut visited_exprs, &mut expr_stack);
                }
            }
        }

        drain_expr_stack_view(
            view,
            &wk,
            &mut expr_stack,
            &mut implicit_seen,
            |e| e.index() < expr_len && visited_exprs.insert(e.index()),
            |name| {
                let mut found = false;
                view.for_each_decl_index_by_name(name, |idx| {
                    found = true;
                    push_decl(idx, &mut visited_decls, &mut decl_stack);
                });
                if !found && skipped_set.contains(&name.0) {
                    let formatted = view.format_name(name);
                    if seen_axiom_names.insert(formatted.clone()) {
                        used_axioms.push(formatted);
                    }
                }
            },
        );
    }

    used_axioms.sort();
    used_axioms
}

/// Fast O(N_expr) pre-check on `AuditProgramView`: true iff any expression mentions `sorryAx`
/// (including `unsafe axiom sorryAx` entries recorded in `skipped_unsafe_axioms`).
pub fn view_mentions_sorry_ax(view: &AuditProgramView<'_>, skipped_unsafe_axioms: &[u32]) -> bool {
    let mut sorry_name_ids: Vec<u32> = Vec::new();
    for idx in 0..view.decl_count() {
        if let Some(decl) = view.decl_at(idx) {
            if matches!(decl.kind, AuditDeclKind::Axiom)
                && view.format_name(decl.name) == "sorryAx"
                && !sorry_name_ids.contains(&decl.name.0)
            {
                sorry_name_ids.push(decl.name.0);
            }
        }
    }
    for &nid in skipped_unsafe_axioms {
        if view.format_name(NameId(nid)) == "sorryAx" && !sorry_name_ids.contains(&nid) {
            sorry_name_ids.push(nid);
        }
    }
    if sorry_name_ids.is_empty() {
        return false;
    }
    view.any_expr_mentions_names(&sorry_name_ids)
}

/// Collect sorted, deduplicated display names of all declarations in `scope_roots` that
/// transitively depend on `sorryAx` directly over `AuditProgramView<'_>` (including
/// `unsafe axiom sorryAx` recorded in `skipped_unsafe_axioms`).
pub fn collect_sorry_declarations_view(
    view: &AuditProgramView<'_>,
    scope_roots: &[usize],
    skipped_unsafe_axioms: &[u32],
) -> Vec<String> {
    let decl_count = view.decl_count();
    if decl_count == 0
        || scope_roots.is_empty()
        || !view_mentions_sorry_ax(view, skipped_unsafe_axioms)
    {
        return Vec::new();
    }

    let mut sorry_ax_indices = Vec::new();
    let mut is_sorry_ax = vec![false; decl_count];
    for (idx, is_sorry) in is_sorry_ax.iter_mut().enumerate() {
        if let Some(decl) = view.decl_at(idx) {
            if matches!(decl.kind, AuditDeclKind::Axiom) && view.format_name(decl.name) == "sorryAx"
            {
                *is_sorry = true;
                sorry_ax_indices.push(idx);
            }
        }
    }
    let mut skipped_sorry_names: Vec<u32> = Vec::new();
    for &nid in skipped_unsafe_axioms {
        if view.format_name(NameId(nid)) == "sorryAx" && !skipped_sorry_names.contains(&nid) {
            skipped_sorry_names.push(nid);
        }
    }
    if sorry_ax_indices.is_empty() && skipped_sorry_names.is_empty() {
        return Vec::new();
    }

    let wk = view.well_known();
    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); decl_count];
    let mut expr_stamp = vec![0u32; view.expr_count()];
    let mut dep_stamp = vec![0u32; decl_count];
    let mut expr_stack: Vec<AuditExpr> = Vec::new();
    let mut direct_sorry_roots: Vec<usize> = Vec::new();

    for (idx, &is_sorry) in is_sorry_ax.iter().enumerate() {
        let Some(decl) = view.decl_at(idx) else {
            continue;
        };
        let stamp = (idx as u32).saturating_add(1);
        expr_stack.clear();
        let mut touches_skipped_sorry = false;

        let push_expr = |e: AuditExpr, stamps: &mut [u32], stack: &mut Vec<AuditExpr>| {
            if let Some(slot) = stamps.get_mut(e.index()) {
                if *slot != stamp {
                    *slot = stamp;
                    stack.push(e);
                }
            }
        };
        let mut add_name_dep = |target: NameId, rev: &mut [Vec<usize>], dstamp: &mut [u32]| {
            if !skipped_sorry_names.is_empty() && skipped_sorry_names.contains(&target.0) {
                touches_skipped_sorry = true;
            }
            view.for_each_decl_index_by_name(target, |dep_idx| {
                if dep_idx != idx && dep_idx < rev.len() && dstamp[dep_idx] != stamp {
                    dstamp[dep_idx] = stamp;
                    rev[dep_idx].push(idx);
                }
            });
        };

        push_expr(decl.ty, &mut expr_stamp, &mut expr_stack);
        match decl.kind {
            AuditDeclKind::Axiom | AuditDeclKind::Quot(_) => {}
            AuditDeclKind::Def { rhs }
            | AuditDeclKind::Thm { rhs }
            | AuditDeclKind::Opaque { rhs } => {
                push_expr(rhs, &mut expr_stamp, &mut expr_stack);
            }
            AuditDeclKind::Ind(ind) => {
                for &sib in ind.all {
                    add_name_dep(NameId(sib), &mut rev_adj, &mut dep_stamp);
                }
                for &ctor in ind.ctors {
                    add_name_dep(NameId(ctor), &mut rev_adj, &mut dep_stamp);
                }
            }
            AuditDeclKind::Ctor(c) => {
                add_name_dep(c.induct, &mut rev_adj, &mut dep_stamp);
            }
            AuditDeclKind::Rec(r) => {
                for &ind_n in r.all {
                    add_name_dep(NameId(ind_n), &mut rev_adj, &mut dep_stamp);
                }
                for rule in r.rules_iter() {
                    add_name_dep(rule.ctor, &mut rev_adj, &mut dep_stamp);
                    push_expr(rule.rhs, &mut expr_stamp, &mut expr_stack);
                }
            }
        }

        let mut implicit_seen = ImplicitDepFlags::default();
        drain_expr_stack_view(
            view,
            &wk,
            &mut expr_stack,
            &mut implicit_seen,
            |e| match expr_stamp.get_mut(e.index()) {
                Some(slot) if *slot != stamp => {
                    *slot = stamp;
                    true
                }
                _ => false,
            },
            |target_name| {
                add_name_dep(target_name, &mut rev_adj, &mut dep_stamp);
            },
        );
        if touches_skipped_sorry && !is_sorry {
            direct_sorry_roots.push(idx);
        }
    }

    let mut reaches_sorry = vec![false; decl_count];
    let mut queue = Vec::new();
    for &s_idx in &sorry_ax_indices {
        reaches_sorry[s_idx] = true;
        queue.push(s_idx);
    }
    for &d_idx in &direct_sorry_roots {
        if !reaches_sorry[d_idx] {
            reaches_sorry[d_idx] = true;
            queue.push(d_idx);
        }
    }
    while let Some(cur) = queue.pop() {
        for &parent in &rev_adj[cur] {
            if !reaches_sorry[parent] {
                reaches_sorry[parent] = true;
                queue.push(parent);
            }
        }
    }

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for &root in scope_roots {
        if root < reaches_sorry.len() && reaches_sorry[root] && !is_sorry_ax[root] {
            if let Some(decl) = view.decl_at(root) {
                let formatted = view.format_name(decl.name);
                if seen.insert(formatted.clone()) {
                    out.push(formatted);
                }
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LevelId, RecursorInfo, RecursorRule};

    #[test]
    fn recursor_rule_ctor_propagates_axioms_and_sorry_in_unified_engine() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_ctor = arena.intern_name_str(NameId::ANONYMOUS, "MyCtor");
        let n_rec = arena.intern_name_str(NameId::ANONYMOUS, "MyRec");
        let e_sorry = arena.intern_const(n_sorry, &[]);

        arena.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        // A declaration named MyCtor whose type mentions sorryAx (reachable only via rule.ctor).
        arena.push_decl(Decl::Axiom {
            name: n_ctor,
            level_params: Box::new([]),
            ty: e_sorry,
            is_unsafe: false,
        });
        let rec_idx = arena.decls.len();
        arena.push_decl(Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_ctor,
                nfields: 0,
                rhs: prop,
            }]),
            k: false,
            is_unsafe: false,
        }));

        let mut name_to_decls: FxHashMap<NameId, Vec<usize>> = FxHashMap::default();
        for (i, d) in arena.decls.iter().enumerate() {
            name_to_decls.entry(d.name()).or_default().push(i);
        }

        let axioms =
            collect_transitive_axioms_with_lazy(&arena, &name_to_decls, &[rec_idx], None, &[]);
        assert!(
            axioms.iter().any(|a| a == "sorryAx"),
            "rule.ctor must propagate transitive axioms, got {axioms:?}"
        );
        assert!(
            axioms.iter().any(|a| a == "MyCtor"),
            "rule.ctor target itself must be visited, got {axioms:?}"
        );

        let sorry_decls =
            collect_sorry_declarations_with_lazy(&arena, &name_to_decls, &[rec_idx], None, &[]);
        assert!(
            sorry_decls.iter().any(|d| d == "MyRec"),
            "rule.ctor must propagate sorryAx reachability, got {sorry_decls:?}"
        );
    }

    #[test]
    fn transitive_axiom_closure_traverses_let_bindings() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_ax_ty = arena.intern_name_str(NameId::ANONYMOUS, "LetTyAx");
        let n_ax_val = arena.intern_name_str(NameId::ANONYMOUS, "LetValAx");
        let n_ax_body = arena.intern_name_str(NameId::ANONYMOUS, "LetBodyAx");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_thm = arena.intern_name_str(NameId::ANONYMOUS, "LetThm");

        for n in [n_ax_ty, n_ax_val, n_ax_body] {
            arena.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        let e_ty = arena.intern_const(n_ax_ty, &[]);
        let e_val = arena.intern_const(n_ax_val, &[]);
        let e_body = arena.intern_const(n_ax_body, &[]);
        let e_let = arena.intern_let(n_x, e_ty, e_val, e_body, false);
        let thm_idx = arena.decls.len();
        arena.push_decl(Decl::Theorem {
            name: n_thm,
            level_params: Box::new([]),
            ty: prop,
            val: e_let,
            all: Box::new([]),
        });

        let mut name_to_decls: FxHashMap<NameId, Vec<usize>> = FxHashMap::default();
        for (i, d) in arena.decls.iter().enumerate() {
            name_to_decls.entry(d.name()).or_default().push(i);
        }

        let axioms =
            collect_transitive_axioms_with_lazy(&arena, &name_to_decls, &[thm_idx], None, &[]);
        assert_eq!(axioms, vec!["LetBodyAx", "LetTyAx", "LetValAx"]);
    }

    #[test]
    fn ndjson_error_classification_maps_limits_to_declined() {
        for code in ["UNIMPLEMENTED", "DECLINED_LIMIT", "UNSUPPORTED_FORMAT"] {
            assert!(matches!(
                ndjson_error_to_outcome(KernelError::new(code, "limit")),
                KernelOutcome::Declined(_)
            ));
        }
        assert!(matches!(
            ndjson_error_to_outcome(KernelError::new("PARSE_ERROR", "bad")),
            KernelOutcome::Rejected(_)
        ));
    }
}
