//! Direct streaming `OwnedProgram` + compact `DirectCold` representation for NDJSON.
//!
//! Eliminates intermediate `GlobalArena` dual residency (`expr_hot`, `cold_binders`,
//! `cold_levels`, `decls`/`decl_meta`/`decl_by_name`, per-name `Box<str>` allocations,
//! and the `OwnedProgram::from_arena` lowering pass) while preserving exact kernel
//! verification semantics, name deduplication, `MData` canonical stripping, and error codes.

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use rustc_hash::{FxHashMap, FxHashSet};

use super::audit_support::{
    AuditExtraCtor, AuditExtraDecls, AuditExtraInd, AuditExtraRec, AuditProgramView,
};
use super::compute::SharedNaturals;
use super::decl::{CheckConfig, CheckStats};
use super::index::{fold, mix, Index};
use super::nat::Primitives;
use super::source::{
    check_decl_all, check_dup_level_params, check_name_available, intern_name_list, register_name,
    uses_bvar, uses_under_binder, ColdNames, DeclEntry, DeclKind, DefFast, ExprStore, Group, List,
    Lists, Name, NameAccess, OwnedProgram, PagedHighUses, ProgramExprs, ProgramView, RecRuleEntry,
    SrcExpr, SrcNode, SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, HIGH_USE_HI_OVERFLOW, LOW_USE_MASK,
    MAX_28BIT, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64, OPEN_LEVELS, PARTIAL_BIT,
    SKIPPED_PARTIAL, SKIPPED_UNSAFE, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_LAM, TAG_LET,
    TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use super::{resolve_threads, run_program_phases, CheckPolicy, Timer, V2Error, R};
use crate::arena::intern::WellKnownNames;
use crate::arena::names::CompactNames;
use crate::types::{
    ConstructorInfo, DefinitionSafety, ExprId, InductiveInfo, KernelError, KernelOutcome, LevelId,
    LevelNode, NameId, QuotKind, RecursorInfo, ReducibilityHints,
};

#[inline]
fn hash_level_node(node: LevelNode) -> u32 {
    match node {
        LevelNode::Zero => 1,
        LevelNode::Succ(u) => mix(0x1f12_3bb5, u.0),
        LevelNode::Max(u, v) => mix(fold(0x3a92_6f13, u.0), v.0),
        LevelNode::IMax(u, v) => mix(fold(0x5c4b_7e29, u.0), v.0),
        LevelNode::Param(n) => mix(0x7a8d_9c3b, n.0),
    }
}

/// All hierarchical name paths queried via `ProgramView::lookup_path` during verification.
const SPECIAL_PATHS: &[&[&str]] = &[
    &["Eq"],
    &["Eq", "refl"],
    &["Quot"],
    &["Quot", "mk"],
    &["Quot", "lift"],
    &["Quot", "ind"],
    &["String", "ofByteArray"],
    &["String", "utf8EncodeChar"],
    &["ByteArray"],
    &["ByteArray", "size"],
    &["ByteArray", "getAsNat!"],
    &["ByteArray", "IsValidUTF8"],
    &["Array"],
    &["Array", "mk"],
    &["UInt8"],
    &["UInt8", "ofBitVec"],
    &["UInt8", "ofNat"],
    &["UInt32"],
    &["UInt32", "ofBitVec"],
    &["BitVec"],
    &["BitVec", "ofFin"],
    &["Bool", "rec"],
    &["Bool", "or"],
    &["Bool", "and"],
    &["PSigma"],
    &["PSigma", "mk"],
    &["Acc"],
    &["Acc", "intro"],
    &["Acc", "rec"],
    &["Nat", "pred"],
    &["Nat", "div", "go"],
    &["Nat", "modCore"],
    &["Nat", "modCore", "go"],
    &["Nat", "bitwise"],
    &["of_decide_eq_true"],
    &["Decidable", "decide"],
    &["Std", "Tactic", "BVDecide", "Reflect", "Bool", "verifyCert"],
    &["outParam"],
    &["semiOutParam"],
    &["optParam"],
    &["autoParam"],
    &["ite"],
    &["dite"],
    &["Nat", "rec"],
    &["Nat", "log2"],
    &["List", "rec"],
    &["List", "brecOn"],
    &["List", "length"],
    &["List", "get"],
    &["List", "get!"],
    &["List", "get!Internal"],
    &["List", "get?"],
    &["List", "get?Internal"],
    &["List", "getLast"],
    &["List", "append"],
    &["List", "concat"],
    &["List", "flatMap"],
    &["List", "toByteArray"],
    &["List", "toByteArray", "loop"],
    &["List", "utf8Encode"],
    &["List", "set"],
    &["Decidable"],
    &["Decidable", "intro"],
    &["Decidable", "isFalse"],
    &["Decidable", "isTrue"],
    &["Decidable", "rec"],
    &["Option"],
    &["Option", "none"],
    &["Option", "some"],
    &["Fin"],
    &["Fin", "mk"],
    &["PProd"],
    &["PProd", "mk"],
    &["PUnit", "unit"],
];

/// Compact cold tables paired with `OwnedProgram` for direct NDJSON verification.
pub(crate) struct DirectCold {
    pub(crate) names: CompactNames,
    pub(crate) levels: Vec<LevelNode>,
    pub(crate) bignats: Vec<BigUint>,
    pub(crate) strings: Vec<Box<str>>,
    pub(crate) byte_arrays: Vec<Box<[u8]>>,
    pub(crate) well_known: WellKnownNames,
    pub(crate) type_anns: [Option<Name>; 4],
}

impl DirectCold {
    #[inline]
    pub(crate) fn lookup_child_str(&self, parent: Name, s: &str) -> Option<Name> {
        self.names.lookup_str(NameId(parent), s).map(|n| n.0)
    }

    #[inline]
    pub(crate) fn lookup_path(&self, path: &[&str]) -> Option<Name> {
        self.names.lookup_path(path).map(|n| n.0)
    }

    #[cold]
    pub(crate) fn format_name(&self, id: Name) -> String {
        self.names.format_name(NameId(id))
    }
}

/// Self-contained verification program streamed directly from NDJSON into `OwnedProgram`
/// + `DirectCold`, avoiding `GlobalArena` dual residency and `OwnedProgram::from_arena`.
pub struct DirectProgram {
    pub(crate) owned: OwnedProgram,
    pub(crate) cold: DirectCold,
    pub(crate) policy: CheckPolicy,
    pub(crate) total_decls: usize,
    pub(crate) invalid_ind_block_err: Option<V2Error>,
    pub(crate) first_validation_err: Option<(usize, V2Error)>,
    pub(crate) pending_high_roots: Vec<(usize, NameId, E)>,
    pub(crate) skipped_unsafe_axioms: Vec<Name>,
    pub(crate) audit_extra: Option<Box<AuditExtraDecls>>,
    pub(crate) format_version: Option<Box<str>>,
}

impl std::fmt::Debug for DirectProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectProgram")
            .field("total_decls", &self.total_decls)
            .field("exprs", &self.owned.owned_exprs().nodes.len())
            .field("names", &self.cold.names.len())
            .field("policy", &self.policy)
            .finish()
    }
}

impl DirectProgram {
    #[inline]
    pub fn total_decls(&self) -> usize {
        self.total_decls
    }

    #[inline]
    pub fn expr_count(&self) -> usize {
        self.owned.owned_exprs().nodes.len()
    }

    #[inline]
    pub fn name_count(&self) -> usize {
        self.cold.names.len()
    }

    #[inline]
    pub fn format_version(&self) -> Option<&str> {
        self.format_version.as_deref()
    }

    pub(crate) fn view(&self) -> ProgramView<'_> {
        let store = self.owned.owned_exprs();
        ProgramView {
            owned: &self.owned,
            cold: ColdNames::Direct(&self.cold),
            nodes: &store.nodes,
            uses_hi: &store.uses_hi,
            lets: &store.lets,
            projs: &store.projs,
            nat64s: &store.nat64s,
            lists: &store.lists,
            decl_lists: &store.lists,
            decls: &self.owned.decls,
            by_name: &self.owned.by_name,
            name_flags: &self.owned.name_flags,
            decl_sort_arity: &self.owned.decl_sort_arity,
            decl_prop_dom: &self.owned.decl_prop_dom,
            code_store: &self.owned.code_store,
            big: &self.cold.bignats,
            strings: &self.cold.strings,
            byte_arrays: &self.cold.byte_arrays,
            levels: &self.cold.levels,
            well_known: self.cold.well_known,
            type_anns: self.cold.type_anns,
        }
    }

    /// Run a zero-copy read-only audit callback directly over this `DirectProgram`'s
    /// `ProgramView<'_>` without allocating or copying a temporary `GlobalArena`.
    ///
    /// Fails closed if the program recorded any deferred inductive-block, validation,
    /// or compiler-axiom decline error.
    pub fn with_audit_view<R>(
        &self,
        f: impl FnOnce(&AuditProgramView<'_>) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        if let Some(err) = self.invalid_ind_block_err {
            return Err(err.into_kernel_error());
        }
        if let Some((_, err)) = self.first_validation_err {
            return Err(err.into_kernel_error());
        }
        if let Some(decline_name) = self.owned.first_decline {
            return Err(KernelError::new(
                "DECLINED",
                format!(
                    "unsupported compiler axiom: {}",
                    self.cold.names.format_name(decline_name)
                ),
            ));
        }
        let view = self.view();
        let audit_view = AuditProgramView::new(&view);
        f(&audit_view)
    }

    /// Run a zero-copy read-only callback over this `DirectProgram`'s `AuditProgramView<'_>`
    /// regardless of deferred validation errors (used for axiom/sorry/receipt reporting on both
    /// accepted and rejected NDJSON inputs without instantiating `GlobalArena`).
    pub fn with_raw_audit_view<R>(&self, f: impl FnOnce(&AuditProgramView<'_>) -> R) -> R {
        let view = self.view();
        let audit_view = AuditProgramView::new_with_extra(&view, self.audit_extra.as_deref());
        f(&audit_view)
    }

    /// Name IDs of `unsafe axiom` declarations skipped under `CheckPolicy::OleanLibrary`.
    #[inline]
    pub fn skipped_unsafe_axioms(&self) -> &[u32] {
        &self.skipped_unsafe_axioms
    }

    /// Return sorted, deduplicated display names of all `DeclKind::Axiom` declarations
    /// (including `unsafe axiom`s skipped under `OleanLibrary`, any compiler-trust decline
    /// axiom under `StrictArena`, and axioms parsed after a deferred validation/decline error)
    /// registered in this `DirectProgram`.
    pub fn collect_axioms(&self) -> Vec<String> {
        let extra_decls: &[DeclEntry] = self
            .audit_extra
            .as_deref()
            .map_or(&[], |e| e.decls.as_slice());
        let mut axioms: Vec<String> = self
            .owned
            .decls
            .iter()
            .chain(extra_decls.iter())
            .filter(|d| matches!(d.kind, DeclKind::Axiom))
            .map(|d| self.cold.names.format_name(NameId(d.name)))
            .chain(
                self.skipped_unsafe_axioms
                    .iter()
                    .map(|&n| self.cold.names.format_name(NameId(n))),
            )
            .chain(
                self.owned
                    .first_decline
                    .iter()
                    .map(|&n| self.cold.names.format_name(n)),
            )
            .collect();
        axioms.sort_unstable();
        axioms.dedup();
        axioms
    }
}

/// Strict O(V + E) iterative post-order fallback computing the minimum number of enclosing
/// binders required to close each overflow `SrcExpr` subgraph (0 = closed, `u64(i) + 1` for
/// `BVar(i)`). Invoked only when the fast L2 direct-mapped walk exceeds `FAST_STEP_LIMIT`,
/// guaranteeing every reachable overflow node is expanded at most once even on binder-diamond
/// DAGs where top-down `(e, depth)` caching would re-expand at decreasing depths.
#[cold]
#[inline(never)]
fn src_expr_has_loose_bvar_postorder(
    nodes: &[SrcNode],
    lets: &[(E, E)],
    uses_hi: &PagedHighUses,
    root: E,
    memo: &mut FxHashMap<E, u64>,
) -> bool {
    #[inline(always)]
    fn quick_needed(nodes: &[SrcNode], uses_hi: &PagedHighUses, e: E) -> Option<u64> {
        let node = nodes[e as usize];
        let u = node.uses;
        if (u & BVAR_MASK) == 0 {
            return Some(0);
        }
        if (u & HIGH_USE) == 0 {
            let low = u & LOW_USE_MASK;
            return Some(u64::from(u32::BITS - low.leading_zeros()));
        }
        let hi = uses_hi.get(e);
        debug_assert_ne!(hi, 0, "HIGH_USE bit set with empty uses_hi");
        if hi == 0 {
            let low = u & LOW_USE_MASK;
            return Some(u64::from(u32::BITS - low.leading_zeros()));
        }
        if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
            return Some(u64::from(30 + (u32::BITS - hi.leading_zeros())));
        }
        if node.tag() == TAG_BVAR {
            return Some(u64::from(node.b()) + 1);
        }
        None
    }

    #[inline(always)]
    fn child_needed(
        nodes: &[SrcNode],
        uses_hi: &PagedHighUses,
        memo: &FxHashMap<E, u64>,
        e: E,
    ) -> u64 {
        if let Some(v) = quick_needed(nodes, uses_hi, e) {
            v
        } else {
            memo.get(&e).copied().unwrap_or(0)
        }
    }

    memo.clear();
    if let Some(v) = quick_needed(nodes, uses_hi, root) {
        return v > 0;
    }

    let mut stack: Vec<(E, bool)> = Vec::with_capacity(128);
    stack.push((root, false));
    while let Some((e, post)) = stack.pop() {
        if memo.contains_key(&e) {
            continue;
        }
        let node = nodes[e as usize];
        if !post {
            if let Some(v) = quick_needed(nodes, uses_hi, e) {
                memo.insert(e, v);
                continue;
            }
            stack.push((e, true));
            let mut push_child = |c: E| {
                if quick_needed(nodes, uses_hi, c).is_none() && !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            };
            match node.tag() {
                TAG_APP | TAG_LAM | TAG_PI => {
                    push_child(node.b());
                    push_child(node.a());
                }
                TAG_LET => {
                    let (ty, val) = lets[node.a() as usize];
                    push_child(node.b());
                    push_child(val);
                    push_child(ty);
                }
                TAG_PROJ => {
                    push_child(node.b());
                }
                _ => {}
            }
        } else {
            let needed = match node.tag() {
                TAG_APP => {
                    let a = child_needed(nodes, uses_hi, memo, node.a());
                    let b = child_needed(nodes, uses_hi, memo, node.b());
                    a.max(b)
                }
                TAG_LAM | TAG_PI => {
                    let dom = child_needed(nodes, uses_hi, memo, node.a());
                    let body = child_needed(nodes, uses_hi, memo, node.b()).saturating_sub(1);
                    dom.max(body)
                }
                TAG_LET => {
                    let (ty, val) = lets[node.a() as usize];
                    let ty_n = child_needed(nodes, uses_hi, memo, ty);
                    let val_n = child_needed(nodes, uses_hi, memo, val);
                    let body_n = child_needed(nodes, uses_hi, memo, node.b()).saturating_sub(1);
                    ty_n.max(val_n).max(body_n)
                }
                TAG_PROJ => child_needed(nodes, uses_hi, memo, node.b()),
                _ => 0,
            };
            memo.insert(e, needed);
        }
    }
    memo.get(&root).copied().unwrap_or(0) > 0
}

/// Exact iterative loose-BVar reachability check over `SrcExpr` + `uses` when `HIGH_USE` is set.
///
/// Fast path uses a compact L2-resident direct-mapped cache (`[u64; 16384]` = 128 KiB per worker)
/// storing `(e << 32) | depth` across proven-closed declaration roots. If a single root exceeds
/// `FAST_STEP_LIMIT` (e.g., an adversarial binder-diamond DAG), it restarts in a cold iterative
/// post-order `min_binders_needed` pass memoized in `fallback_memo` for strict O(V + E) time.
#[allow(clippy::too_many_arguments)]
fn src_expr_has_loose_bvar_exact_with_scratch(
    nodes: &[SrcNode],
    lets: &[(E, E)],
    uses_hi: &PagedHighUses,
    root: E,
    stack: &mut Vec<(E, u32)>,
    dm_cache: &mut [u64; 1 << 14],
    fallback_memo: &mut FxHashMap<E, u64>,
) -> bool {
    const DM_MASK: usize = (1 << 14) - 1;
    const FAST_STEP_LIMIT: u32 = 4_096;

    stack.clear();
    stack.push((root, 0));
    let mut steps = 0u32;

    while let Some((mut e, mut depth)) = stack.pop() {
        loop {
            let node = nodes[e as usize];
            let u = node.uses;
            if (u & BVAR_MASK) == 0 {
                break;
            }
            if (u & HIGH_USE) == 0 {
                let low = u & LOW_USE_MASK;
                let exact = u32::BITS - low.leading_zeros();
                if exact <= depth {
                    break;
                }
                dm_cache.fill(u64::MAX);
                return true;
            }
            let hi = uses_hi.get(e);
            if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
                let exact = 30 + (u32::BITS - hi.leading_zeros());
                if exact <= depth {
                    break;
                }
                dm_cache.fill(u64::MAX);
                return true;
            }
            if node.tag() == TAG_BVAR {
                if node.b() >= depth {
                    dm_cache.fill(u64::MAX);
                    return true;
                }
                break;
            }
            let slot_idx = ((e.wrapping_mul(0x9e37_79b1)) >> 18) as usize & DM_MASK;
            let entry = dm_cache[slot_idx];
            if (entry >> 32) as u32 == e && (entry as u32) <= depth {
                break;
            }
            steps += 1;
            if steps >= FAST_STEP_LIMIT {
                let loose =
                    src_expr_has_loose_bvar_postorder(nodes, lets, uses_hi, root, fallback_memo);
                if loose {
                    dm_cache.fill(u64::MAX);
                }
                return loose;
            }
            dm_cache[slot_idx] = ((e as u64) << 32) | u64::from(depth);
            match node.tag() {
                TAG_APP => {
                    let a = node.a();
                    let b = node.b();
                    if (nodes[b as usize].uses & BVAR_MASK) != 0 {
                        stack.push((b, depth));
                    }
                    e = a;
                }
                TAG_LAM | TAG_PI => {
                    let dom = node.a();
                    let body = node.b();
                    if (nodes[dom as usize].uses & BVAR_MASK) != 0 {
                        stack.push((dom, depth));
                    }
                    e = body;
                    depth = depth.saturating_add(1);
                }
                TAG_LET => {
                    let (ty, val) = lets[node.a() as usize];
                    if (nodes[ty as usize].uses & BVAR_MASK) != 0 {
                        stack.push((ty, depth));
                    }
                    if (nodes[val as usize].uses & BVAR_MASK) != 0 {
                        stack.push((val, depth));
                    }
                    e = node.b();
                    depth = depth.saturating_add(1);
                }
                TAG_PROJ => {
                    e = node.b();
                }
                _ => break,
            }
        }
    }
    false
}

/// Join all parallel `verify_pending_high_roots` worker threads and propagate the first
/// worker panic (if any) via `resume_unwind`, so a panicking soundness shard can never
/// be silently treated as `None` (no loose BVar).
#[cfg(feature = "native-io")]
fn join_high_root_workers(
    handles: Vec<std::thread::ScopedJoinHandle<'_, Option<(usize, NameId)>>>,
) -> Option<(usize, NameId)> {
    let mut best: Option<(usize, NameId)> = None;
    let mut first_panic: Option<Box<dyn std::any::Any + Send>> = None;
    for h in handles {
        match h.join() {
            Ok(Some(hit)) => {
                if best.is_none_or(|b| hit.0 < b.0) {
                    best = Some(hit);
                }
            }
            Ok(None) => {}
            Err(payload) => {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
            }
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
    best
}

/// Validate all deferred `HIGH_USE` declaration roots (those with `seq <= max_seq`),
/// returning the earliest `(seq, V2Error)` in declaration order if any root has a loose BVar.
fn verify_pending_high_roots(
    program: &DirectProgram,
    max_seq: usize,
    workers: usize,
) -> Option<(usize, V2Error)> {
    let slice_end = program
        .pending_high_roots
        .partition_point(|&(seq, _, _)| seq <= max_seq);
    let pending = &program.pending_high_roots[..slice_end];
    if pending.is_empty() {
        return None;
    }

    let store = program.owned.owned_exprs();
    let nodes = &store.nodes;
    let lets = &store.lets;
    let uses_hi = &store.uses_hi;

    let check_slice = |items: &[(usize, NameId, E)]| -> Option<(usize, NameId)> {
        let mut stack: Vec<(E, u32)> = Vec::with_capacity(128);
        let mut dm_cache: Box<[u64; 1 << 14]> = vec![u64::MAX; 1 << 14]
            .into_boxed_slice()
            .try_into()
            .expect("fixed dm_cache size");
        let mut fallback_memo: FxHashMap<E, u64> = FxHashMap::default();
        for &(seq, decl_name, root) in items {
            if src_expr_has_loose_bvar_exact_with_scratch(
                nodes,
                lets,
                uses_hi,
                root,
                &mut stack,
                &mut dm_cache,
                &mut fallback_memo,
            ) {
                return Some((seq, decl_name));
            }
        }
        None
    };

    let earliest: Option<(usize, NameId)> = {
        #[cfg(feature = "native-io")]
        {
            if workers > 1 && pending.len() >= 1_024 {
                let eff = workers.min(16).min(pending.len() / 256).max(1);
                let chunk_len = pending.len().div_ceil(eff);
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(eff);
                    for chunk in pending.chunks(chunk_len) {
                        handles.push(scope.spawn(move || check_slice(chunk)));
                    }
                    join_high_root_workers(handles)
                })
            } else {
                check_slice(pending)
            }
        }
        #[cfg(not(feature = "native-io"))]
        {
            let _ = workers;
            check_slice(pending)
        }
    };

    earliest.map(|(seq, decl_name)| {
        (
            seq,
            V2Error::invalid(
                "LOOSE_BVAR",
                format!(
                    "expression in {} contains loose BVar",
                    program.cold.format_name(decl_name.0)
                ),
            ),
        )
    })
}

/// Iterative DAG reachability check for `OleanLibrary` compiler-partial detection.
fn src_expr_mentions_const(nodes: &[SrcNode], lets: &[(E, E)], root: E, target: Name) -> bool {
    let mut stack = vec![root];
    let mut seen: FxHashSet<E> = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&node) = nodes.get(id as usize) else {
            continue;
        };
        match node.tag() {
            TAG_CONST => {
                if node.a() == target {
                    return true;
                }
            }
            TAG_PROJ => stack.push(node.b()),
            TAG_APP | TAG_LAM | TAG_PI => {
                stack.push(node.a());
                stack.push(node.b());
            }
            TAG_LET => {
                let (ty, val) = lets[node.a() as usize];
                stack.push(ty);
                stack.push(val);
                stack.push(node.b());
            }
            _ => {}
        }
    }
    false
}

#[inline(always)]
fn capped_app_growth_extra(id: usize) -> usize {
    id.max(1_024).min(MAX_28BIT - id)
}

/// Zero-overhead direct `App` writer holding mutable borrows to `OwnedProgram::{nodes,uses_hi}`
/// across an entire canonical `app` run, hoisting `has_mdata` and unifying `fun/arg < cur` with
/// the fused `SrcNode` slice lookup and single `Vec::push`.
pub struct DirectAppWriter<'a> {
    nodes: &'a mut Vec<SrcNode>,
    uses_hi: &'a mut PagedHighUses,
}

impl DirectAppWriter<'_> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[cold]
    #[inline(never)]
    fn push_checked_grow(&mut self, id: usize, fun: u32, arg: u32, u: u32) -> bool {
        if id >= MAX_28BIT {
            return false;
        }
        let extra = capped_app_growth_extra(id);
        if self.nodes.try_reserve_exact(extra).is_err() {
            return false;
        }
        debug_assert!(self.nodes.capacity() <= MAX_28BIT);
        self.nodes.push(SrcNode::new(TAG_APP, fun, arg, u));
        if (u & HIGH_USE) != 0 {
            let uf = self.nodes[fun as usize].uses;
            let ua = self.nodes[arg as usize].uses;
            DirectProgramBuilder::propagate_high_use_app(self.uses_hi, id as E, fun, arg, uf, ua);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn push_checked_high_use(&mut self, id: E, fun: u32, arg: u32) {
        let uf = self.nodes[fun as usize].uses;
        let ua = self.nodes[arg as usize].uses;
        DirectProgramBuilder::propagate_high_use_app(self.uses_hi, id, fun, arg, uf, ua);
    }

    /// Push one `App(fun, arg)` node if `fun < len`, `arg < len`, and `len < MAX_28BIT`.
    /// Relies on `app_writer()` invariant `self.nodes.capacity() <= MAX_28BIT` (preserved by
    /// `push_checked_grow`), folding `id < MAX_28BIT` into the single `id == capacity()` check.
    #[inline(always)]
    pub fn push_checked(&mut self, fun: u32, arg: u32) -> bool {
        let id = self.nodes.len();
        if (fun.max(arg) as usize) >= id {
            return false;
        }
        let u = self.nodes[fun as usize].uses | self.nodes[arg as usize].uses;
        if id == self.nodes.capacity() {
            return self.push_checked_grow(id, fun, arg, u);
        }
        self.nodes.push(SrcNode::new(TAG_APP, fun, arg, u));
        if (u & HIGH_USE) != 0 {
            self.push_checked_high_use(id as E, fun, arg);
        }
        true
    }

    /// Push a contiguous slice of `(fun, arg)` pairs (each checked against current `len`
    /// and `MAX_28BIT`), returning the number of pairs pushed before any forward-ref or
    /// capacity stop.
    #[inline]
    pub fn push_pairs_checked(&mut self, pairs: &[(u32, u32)]) -> usize {
        let mut pushed = 0usize;
        for &(fun, arg) in pairs {
            if !self.push_checked(fun, arg) {
                break;
            }
            pushed += 1;
        }
        pushed
    }
}

/// Slab-scoped direct expression & name writer hoisted once per parallel NDJSON slab
/// (invariant: `!has_mdata` and `nodes.capacity() <= MAX_28BIT`), eliminating per-`REC_APP_RUN`
/// `app_writer()` setup and redundant `has_mdata` / `capacity` / `len` checks across all fast
/// record types while keeping ONE single commit loop.
pub struct DirectSlabWriter<'a> {
    nodes: &'a mut Vec<SrcNode>,
    uses_hi: &'a mut PagedHighUses,
    lists: &'a mut Lists,
    lets: &'a mut Vec<(E, E)>,
    projs: &'a mut Vec<(Name, u32)>,
    nat64s: &'a mut Vec<u64>,
    names: &'a mut CompactNames,
    level_has_param: &'a [bool],
    first_name_expr: &'a mut Vec<u32>,
}

impl DirectSlabWriter<'_> {
    #[inline(always)]
    fn record_name_expr(&mut self, name: u32, id: u32) {
        let idx = name as usize;
        if idx >= self.first_name_expr.len() {
            let new_len = self.names.len();
            if idx >= new_len {
                return;
            }
            self.first_name_expr.resize(new_len, 0);
        }
        let slot = &mut self.first_name_expr[idx];
        if *slot == 0 {
            *slot = id + 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn push_app_grow(&mut self, id: usize, fun: u32, arg: u32, u: u32) -> bool {
        if id >= MAX_28BIT {
            return false;
        }
        let extra = capped_app_growth_extra(id);
        if self.nodes.try_reserve_exact(extra).is_err() {
            return false;
        }
        debug_assert!(self.nodes.capacity() <= MAX_28BIT);
        self.nodes.push(SrcNode::new(TAG_APP, fun, arg, u));
        if (u & HIGH_USE) != 0 {
            self.push_app_high_use(id as E, fun, arg);
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn push_app_high_use(&mut self, id: E, fun: u32, arg: u32) {
        let uf = self.nodes[fun as usize].uses;
        let ua = self.nodes[arg as usize].uses;
        DirectProgramBuilder::propagate_high_use_app(self.uses_hi, id, fun, arg, uf, ua);
    }

    #[inline(always)]
    pub fn push_app_checked(&mut self, fun: u32, arg: u32) -> bool {
        let id = self.nodes.len();
        if (fun.max(arg) as usize) >= id {
            return false;
        }
        let u = self.nodes[fun as usize].uses | self.nodes[arg as usize].uses;
        if id == self.nodes.capacity() {
            return self.push_app_grow(id, fun, arg, u);
        }
        self.nodes.push(SrcNode::new(TAG_APP, fun, arg, u));
        if (u & HIGH_USE) != 0 {
            self.push_app_high_use(id as E, fun, arg);
        }
        true
    }

    #[inline]
    pub fn push_app_pairs_checked(&mut self, pairs: &[(u32, u32)]) -> usize {
        let mut pushed = 0usize;
        for &(fun, arg) in pairs {
            if !self.push_app_checked(fun, arg) {
                break;
            }
            pushed += 1;
        }
        pushed
    }

    #[cold]
    #[inline(never)]
    fn push_binder_high_use(
        &mut self,
        tag: u32,
        id: usize,
        domain_ty: u32,
        body: u32,
        ud: u32,
        ub: u32,
    ) {
        let hb = if (ub & HIGH_USE) != 0 {
            self.uses_hi.get(body)
        } else {
            0
        };
        let (blo, bhi) = uses_under_binder(ub, hb);
        let uses = ud | blo;
        self.nodes.push(SrcNode::new(tag, domain_ty, body, uses));
        if (uses & HIGH_USE) != 0 {
            let hd = if (ud & HIGH_USE) != 0 {
                self.uses_hi.get(domain_ty)
            } else {
                0
            };
            self.uses_hi.set(id as E, hd | bhi);
        }
    }

    #[inline(always)]
    pub fn push_lam_checked(&mut self, domain_ty: u32, body: u32) -> bool {
        let id = self.nodes.len();
        if (domain_ty.max(body) as usize) >= id || id == self.nodes.capacity() {
            return false;
        }
        let ud = self.nodes[domain_ty as usize].uses;
        let ub = self.nodes[body as usize].uses;
        if ((ud | ub) & HIGH_USE) != 0 {
            self.push_binder_high_use(TAG_LAM, id, domain_ty, body, ud, ub);
            return true;
        }
        let uses = ud | ((ub & LOW_USE_MASK) >> 1) | (ub & OPEN_LEVELS);
        self.nodes
            .push(SrcNode::new(TAG_LAM, domain_ty, body, uses));
        true
    }

    #[inline(always)]
    pub fn push_forall_checked(&mut self, domain_ty: u32, body: u32) -> bool {
        let id = self.nodes.len();
        if (domain_ty.max(body) as usize) >= id || id == self.nodes.capacity() {
            return false;
        }
        let ud = self.nodes[domain_ty as usize].uses;
        let ub = self.nodes[body as usize].uses;
        if ((ud | ub) & HIGH_USE) != 0 {
            self.push_binder_high_use(TAG_PI, id, domain_ty, body, ud, ub);
            return true;
        }
        let uses = ud | ((ub & LOW_USE_MASK) >> 1) | (ub & OPEN_LEVELS);
        self.nodes.push(SrcNode::new(TAG_PI, domain_ty, body, uses));
        true
    }

    #[inline(always)]
    pub fn push_const_0_checked(&mut self, name: u32) -> bool {
        let id = self.nodes.len();
        if id == self.nodes.capacity() || (name as usize) >= self.names.len() {
            return false;
        }
        self.record_name_expr(name, id as u32);
        self.nodes.push(SrcNode::new(TAG_CONST, name, 0, 0));
        true
    }

    #[inline(always)]
    pub fn push_const_1_checked(&mut self, name: u32, l0: u32) -> bool {
        let id = self.nodes.len();
        if id == self.nodes.capacity()
            || (name as usize) >= self.names.len()
            || (l0 as usize) >= self.level_has_param.len()
        {
            return false;
        }
        let has_param = self.level_has_param[l0 as usize];
        let Ok(list_id) = self
            .lists
            .try_intern_singleton_bounded(l0, u32::MAX as usize)
        else {
            return false;
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.record_name_expr(name, id as u32);
        self.nodes
            .push(SrcNode::new(TAG_CONST, name, list_id, uses));
        true
    }

    #[inline(always)]
    pub fn push_const_2_checked(&mut self, name: u32, l0: u32, l1: u32) -> bool {
        let id = self.nodes.len();
        if id == self.nodes.capacity()
            || (name as usize) >= self.names.len()
            || (l0 as usize) >= self.level_has_param.len()
            || (l1 as usize) >= self.level_has_param.len()
        {
            return false;
        }
        let has_param = self.level_has_param[l0 as usize] || self.level_has_param[l1 as usize];
        let Ok(list_id) = self
            .lists
            .try_intern_pair_bounded(l0, l1, u32::MAX as usize)
        else {
            return false;
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.record_name_expr(name, id as u32);
        self.nodes
            .push(SrcNode::new(TAG_CONST, name, list_id, uses));
        true
    }

    #[cold]
    #[inline(never)]
    fn push_proj_high_use(&mut self, id: E, struct_expr: u32) {
        let hi = self.uses_hi.get(struct_expr);
        if hi != 0 {
            self.uses_hi.set(id, hi);
        }
    }

    #[inline(always)]
    pub fn push_proj_checked(
        &mut self,
        struct_name: u32,
        field_idx: u32,
        struct_expr: u32,
    ) -> bool {
        let id = self.nodes.len();
        let proj_idx = self.projs.len();
        if id == self.nodes.capacity()
            || (struct_name as usize) >= self.names.len()
            || (struct_expr as usize) >= id
            || proj_idx >= MAX_28BIT
        {
            return false;
        }
        let uses = self.nodes[struct_expr as usize].uses;
        self.nodes
            .push(SrcNode::new(TAG_PROJ, proj_idx as u32, struct_expr, uses));
        if (uses & HIGH_USE) != 0 {
            self.push_proj_high_use(id as E, struct_expr);
        }
        self.record_name_expr(struct_name, id as u32);
        self.projs.push((struct_name, field_idx));
        true
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn push_let_high_use(
        &mut self,
        id: usize,
        let_idx: u32,
        ty: u32,
        val: u32,
        body: u32,
        ut: u32,
        uv: u32,
        ub: u32,
    ) {
        let hb = if (ub & HIGH_USE) != 0 {
            self.uses_hi.get(body)
        } else {
            0
        };
        let (blo, bhi) = uses_under_binder(ub, hb);
        let uses = ut | uv | blo;
        self.nodes.push(SrcNode::new(TAG_LET, let_idx, body, uses));
        if (uses & HIGH_USE) != 0 {
            let ht = if (ut & HIGH_USE) != 0 {
                self.uses_hi.get(ty)
            } else {
                0
            };
            let hv = if (uv & HIGH_USE) != 0 {
                self.uses_hi.get(val)
            } else {
                0
            };
            let hi = ht | hv | bhi;
            if hi != 0 {
                self.uses_hi.set(id as E, hi);
            }
        }
        self.lets.push((ty, val));
    }

    #[inline(always)]
    pub fn push_let_checked(&mut self, ty: u32, val: u32, body: u32) -> bool {
        let id = self.nodes.len();
        let let_idx = self.lets.len();
        if id == self.nodes.capacity()
            || (ty.max(val).max(body) as usize) >= id
            || let_idx >= MAX_28BIT
        {
            return false;
        }
        let ut = self.nodes[ty as usize].uses;
        let uv = self.nodes[val as usize].uses;
        let ub = self.nodes[body as usize].uses;
        if ((ut | uv | ub) & HIGH_USE) != 0 {
            self.push_let_high_use(id, let_idx as u32, ty, val, body, ut, uv, ub);
            return true;
        }
        let uses = ut | uv | ((ub & LOW_USE_MASK) >> 1) | (ub & OPEN_LEVELS);
        self.nodes
            .push(SrcNode::new(TAG_LET, let_idx as u32, body, uses));
        self.lets.push((ty, val));
        true
    }

    #[inline(always)]
    pub fn push_nat_u64_checked(&mut self, v: u64) -> bool {
        let id = self.nodes.len();
        if id == self.nodes.capacity() {
            return false;
        }
        if v <= u64::from(u32::MAX) {
            self.nodes
                .push(SrcNode::new(TAG_NAT, NAT_INLINE_U32, v as u32, 0));
            return true;
        }
        let Ok(idx64) = u32::try_from(self.nat64s.len()) else {
            return false;
        };
        self.nodes
            .push(SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx64, 0));
        self.nat64s.push(v);
        true
    }

    #[inline(always)]
    pub fn push_bvar_checked(&mut self, idx: u32) -> bool {
        let id = self.nodes.len();
        if id == self.nodes.capacity() {
            return false;
        }
        let (lo, hi) = uses_bvar(idx);
        self.nodes.push(SrcNode::new(TAG_BVAR, 0, idx, lo));
        if hi != 0 {
            self.uses_hi.set(id as E, hi);
        }
        true
    }

    #[inline(always)]
    pub fn push_sort_checked(&mut self, level: u32) -> bool {
        let id = self.nodes.len();
        if id == self.nodes.capacity() {
            return false;
        }
        let Some(&has_param) = self.level_has_param.get(level as usize) else {
            return false;
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.nodes.push(SrcNode::new(TAG_SORT, 0, level, uses));
        true
    }

    #[inline(always)]
    pub fn intern_name_ascii(
        &mut self,
        parent: NameId,
        s: crate::arena::names::AsciiNameBytes<'_>,
    ) -> Result<NameId, KernelError> {
        self.names.try_intern_ascii(parent, s, MAX_28BIT)
    }

    #[inline(always)]
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        self.names.try_intern_num(parent, n, MAX_28BIT)
    }
}

/// Streaming builder populated directly by `flk-frontend::parse::ndjson` without
/// materializing `GlobalArena`.
pub struct DirectProgramBuilder {
    exprs: ExprStore,
    owned: OwnedProgram,
    names: CompactNames,
    levels: Vec<LevelNode>,
    level_has_param: Vec<bool>,
    first_name_expr: Vec<u32>,
    level_index: Index,
    bignats: Vec<BigUint>,
    strings: Vec<Box<str>>,
    byte_arrays: Vec<Box<[u8]>>,
    mdata_alias: FxHashMap<u32, u32>,
    has_mdata: bool,
    lvl_buf: Vec<u32>,
    policy: CheckPolicy,
    total_decls: usize,
    invalid_ind_block_err: Option<V2Error>,
    first_validation_err: Option<(usize, V2Error)>,
    pending_high_roots: Vec<(usize, NameId, E)>,
    skipped_unsafe_axioms: Vec<Name>,
    audit_extra: Option<Box<AuditExtraDecls>>,
    prealloc_failed: bool,
    format_version: Option<Box<str>>,
}

impl NameAccess for CompactNames {
    #[inline]
    fn name_count(&self) -> usize {
        self.len()
    }

    #[inline]
    fn format_name_str(&self, name: NameId) -> String {
        self.format_name(name)
    }

    #[inline]
    fn is_reserved_quot(&self, name: NameId) -> bool {
        self.is_reserved_quot_name(name)
    }
}

impl DirectProgramBuilder {
    pub fn with_input_len(byte_len: usize, policy: CheckPolicy) -> Self {
        // Heuristic pre-sizing: lean4export NDJSON averages 56.2–61.4 B/expr across
        // init/std/cedar/con-leche/navier-stokes-euler/cslib/mathlib. Using `/ 55`
        // prevents 2x Vec realloc doubling near EOF while keeping virtual slack <= 7%.
        // All large reservations use `try_reserve` and short-circuit on the first failure
        // so adversarial sparse/whitespace inputs never OOM upfront or leave partially
        // over-reserved sibling tables behind.
        let est_exprs = (byte_len / 55).min(1 << 27);
        let est_names = (est_exprs / 24).clamp(16, 1 << 23);
        let est_levels = (est_exprs / 64).clamp(16, 1 << 16);
        let est_decls = (est_exprs / 140).clamp(16, 1 << 20);

        let mut owned = OwnedProgram::new_owned();
        let mut exprs = ExprStore::new();
        exprs.lists = Lists::with_singletons(est_levels.min(4_096));
        let mut levels = Vec::new();
        let mut level_has_param = Vec::new();
        let mut first_name_expr = Vec::new();

        let mut prealloc_failed = false;
        let mut try_res = |res: Result<(), std::collections::TryReserveError>| {
            if res.is_err() {
                prealloc_failed = true;
                false
            } else {
                true
            }
        };
        let _ = try_res(exprs.nodes.try_reserve(est_exprs))
            && try_res(owned.decls.try_reserve(est_decls))
            && try_res(owned.groups.try_reserve(est_decls))
            && try_res(owned.by_name.try_reserve(est_names))
            && try_res(first_name_expr.try_reserve(est_names))
            && try_res(levels.try_reserve(est_levels.max(1)))
            && try_res(level_has_param.try_reserve(est_levels.max(1)));

        levels.push(LevelNode::Zero);
        level_has_param.push(false);

        let names = if prealloc_failed {
            CompactNames::try_with_capacity(0, false).0
        } else {
            let (names, names_failed) =
                CompactNames::try_with_capacity(est_names, byte_len >= 65_536);
            if names_failed {
                prealloc_failed = true;
            }
            names
        };

        let level_index = if !prealloc_failed && byte_len >= 65_536 {
            let idx = Index::with_capacity(est_levels);
            if est_levels > 0 && idx.is_empty_storage() {
                prealloc_failed = true;
            }
            idx
        } else {
            Index::default()
        };

        Self {
            owned,
            exprs,
            names,
            levels,
            level_has_param,
            first_name_expr,
            level_index,
            bignats: Vec::new(),
            strings: Vec::new(),
            byte_arrays: Vec::new(),
            mdata_alias: FxHashMap::default(),
            has_mdata: false,
            lvl_buf: Vec::with_capacity(16),
            policy,
            total_decls: 0,
            invalid_ind_block_err: None,
            first_validation_err: None,
            pending_high_roots: Vec::new(),
            skipped_unsafe_axioms: Vec::new(),
            audit_extra: None,
            prealloc_failed,
            format_version: None,
        }
    }

    #[inline]
    pub fn prealloc_failed(&self) -> bool {
        self.prealloc_failed
    }

    #[inline]
    pub fn set_format_version(&mut self, ver: Box<str>) {
        self.owned.v320 = ver.as_ref() == "3.2.0";
        self.format_version = Some(ver);
    }

    #[inline(always)]
    pub fn has_mdata(&self) -> bool {
        self.has_mdata
    }

    #[inline(always)]
    fn resolve_mdata(&self, id: u32) -> u32 {
        if !self.has_mdata {
            return id;
        }
        self.mdata_alias.get(&id).copied().unwrap_or(id)
    }

    #[inline]
    pub fn intern_name_str(&mut self, parent: NameId, s: &str) -> Result<NameId, KernelError> {
        self.names.try_intern_str(parent, s, MAX_28BIT)
    }

    #[inline]
    pub fn intern_name_ascii(
        &mut self,
        parent: NameId,
        s: crate::arena::names::AsciiNameBytes<'_>,
    ) -> Result<NameId, KernelError> {
        self.names.try_intern_ascii(parent, s, MAX_28BIT)
    }

    #[inline]
    pub fn intern_name_num(&mut self, parent: NameId, n: u64) -> Result<NameId, KernelError> {
        self.names.try_intern_num(parent, n, MAX_28BIT)
    }

    #[inline]
    pub fn intern_level(&mut self, node: LevelNode) -> Result<LevelId, KernelError> {
        let has_param = match node {
            LevelNode::Zero => return Ok(LevelId::ZERO),
            LevelNode::Succ(u) => *self.level_has_param.get(u.0 as usize).ok_or_else(|| {
                KernelError::new(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in Level::Succ", u.0),
                )
            })?,
            LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                let hu = *self.level_has_param.get(u.0 as usize).ok_or_else(|| {
                    KernelError::new(
                        "INVALID_LEVEL",
                        format!("LevelId({}) out of bounds in Level::Max/IMax", u.0),
                    )
                })?;
                let hv = *self.level_has_param.get(v.0 as usize).ok_or_else(|| {
                    KernelError::new(
                        "INVALID_LEVEL",
                        format!("LevelId({}) out of bounds in Level::Max/IMax", v.0),
                    )
                })?;
                hu || hv
            }
            LevelNode::Param(n) => {
                if (n.0 as usize) >= self.names.len() {
                    return Err(KernelError::new(
                        "INVALID_NAME",
                        format!("NameId({}) out of bounds in Level::Param", n.0),
                    ));
                }
                true
            }
        };
        let hash = hash_level_node(node);
        let next_id = self.levels.len();
        if next_id >= u32::MAX as usize {
            let levels = &self.levels;
            if let Some(existing) = self.level_index.lookup(hash, |id| levels[id] == node) {
                return Ok(LevelId(existing));
            }
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                "universe level table exceeds 32-bit capacity",
            ));
        }
        let levels = &self.levels;
        if let Some(existing) = self
            .level_index
            .register_small(next_id, hash, |id| levels[id] == node)
        {
            return Ok(LevelId(existing));
        }
        self.levels.push(node);
        self.level_has_param.push(has_param);
        Ok(LevelId(next_id as u32))
    }

    #[inline(always)]
    fn push_expr_raw(
        &mut self,
        src: SrcExpr,
        uses: u32,
        uses_hi: u32,
    ) -> Result<ExprId, KernelError> {
        let id = self.exprs.nodes.len();
        if id >= MAX_28BIT {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                format!("expression count {id} exceeds 28-bit index limit"),
            ));
        }
        self.exprs
            .nodes
            .push(SrcNode::from_expr(flk_ir::src_ir::SrcExpr(src.raw()), uses));
        if uses_hi != 0 {
            self.exprs.uses_hi.set(id as E, uses_hi);
        }
        Ok(ExprId(id as u32))
    }

    #[inline]
    pub fn push_bvar(&mut self, idx: u32) -> Result<ExprId, KernelError> {
        let (lo, hi) = uses_bvar(idx);
        self.push_expr_raw(SrcExpr::new(TAG_BVAR, 0, idx), lo, hi)
    }

    #[inline]
    pub fn push_sort(&mut self, level: LevelId) -> Result<ExprId, KernelError> {
        let Some(&has_param) = self.level_has_param.get(level.0 as usize) else {
            return Err(KernelError::new(
                "INVALID_LEVEL",
                format!("LevelId({}) out of bounds in Sort expr", level.0),
            ));
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.push_expr_raw(SrcExpr::new(TAG_SORT, 0, level.0), uses, 0)
    }

    #[inline]
    pub fn push_const(&mut self, name: NameId, levels: &[LevelId]) -> Result<ExprId, KernelError> {
        if (name.0 as usize) >= self.names.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("NameId({}) out of bounds in Const expr", name.0),
            ));
        }
        let mut has_param = false;
        for &l in levels {
            let Some(&hp) = self.level_has_param.get(l.0 as usize) else {
                return Err(KernelError::new(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in Const expr", l.0),
                ));
            };
            has_param |= hp;
        }
        let list_id = if levels.is_empty() {
            0
        } else if levels.len() == 1 {
            self.exprs
                .lists
                .try_intern_singleton_bounded(levels[0].0, u32::MAX as usize)
                .map_err(|msg| KernelError::new("DECLINED_LIMIT", msg))?
        } else if levels.len() == 2 {
            self.exprs
                .lists
                .try_intern_pair_bounded(levels[0].0, levels[1].0, u32::MAX as usize)
                .map_err(|msg| KernelError::new("DECLINED_LIMIT", msg))?
        } else {
            self.lvl_buf.clear();
            for &l in levels {
                self.lvl_buf.push(l.0);
            }
            self.exprs
                .lists
                .try_intern_bounded(&self.lvl_buf, u32::MAX as usize)
                .map_err(|msg| KernelError::new("DECLINED_LIMIT", msg))?
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        let id = self.push_expr_raw(SrcExpr::new(TAG_CONST, name.0, list_id), uses, 0)?;
        self.record_name_expr(name.0, id.0);
        Ok(id)
    }

    #[inline(always)]
    fn record_name_expr(&mut self, name: u32, id: u32) {
        let idx = name as usize;
        if idx >= self.first_name_expr.len() {
            let new_len = self.names.len();
            if idx >= new_len {
                return;
            }
            self.first_name_expr.resize(new_len, 0);
        }
        let slot = &mut self.first_name_expr[idx];
        if *slot == 0 {
            *slot = id + 1;
        }
    }

    fn compute_no_forward_refs(&self) -> bool {
        let n_decls = self.owned.decls.len();
        if n_decls == 0 || self.owned.groups.is_empty() {
            return true;
        }
        let n_nodes = self.exprs.nodes.len() as u32;
        let mut reach = vec![0u32; n_decls + 1];
        let mut total_looked = 0u32;
        for &g in &self.owned.groups {
            let first = self.owned.decls[g.first as usize];
            match first.kind {
                DeclKind::Ind(_) => {
                    let mut ind_end = g.first;
                    while ind_end < g.end
                        && matches!(self.owned.decls[ind_end as usize].kind, DeclKind::Ind(_))
                    {
                        ind_end += 1;
                    }
                    let mut ctor_end = ind_end;
                    while ctor_end < g.end
                        && matches!(self.owned.decls[ctor_end as usize].kind, DeclKind::Ctor(_))
                    {
                        ctor_end += 1;
                    }
                    let mut last_ind = 0u32;
                    for ix in g.first..ind_end {
                        let e = self.owned.decls[ix as usize].ty;
                        if e >= n_nodes {
                            return false;
                        }
                        last_ind = last_ind.max(e + 1);
                    }
                    if ind_end > g.first {
                        let r = &mut reach[g.first as usize];
                        if last_ind > *r {
                            *r = last_ind;
                        }
                        total_looked = total_looked.max(last_ind);
                    }
                    if ctor_end > ind_end {
                        let mut last_ctor = 0u32;
                        for ix in ind_end..ctor_end {
                            let e = self.owned.decls[ix as usize].ty;
                            if e >= n_nodes {
                                return false;
                            }
                            last_ctor = last_ctor.max(e + 1);
                        }
                        let r = &mut reach[ind_end as usize];
                        if last_ctor > *r {
                            *r = last_ctor;
                        }
                        total_looked = total_looked.max(last_ctor);
                    }
                    if g.end > ctor_end {
                        let mut last_rec = 0u32;
                        for ix in ctor_end..g.end {
                            let d = self.owned.decls[ix as usize];
                            if d.ty >= n_nodes {
                                return false;
                            }
                            last_rec = last_rec.max(d.ty + 1);
                            if let DeclKind::Rec(r_idx) = d.kind {
                                for rule in self.owned.recs[r_idx as usize].rules.iter() {
                                    if rule.rhs >= n_nodes {
                                        return false;
                                    }
                                    last_rec = last_rec.max(rule.rhs + 1);
                                }
                            }
                        }
                        let r = &mut reach[g.end as usize];
                        if last_rec > *r {
                            *r = last_rec;
                        }
                        total_looked = total_looked.max(last_rec);
                    }
                }
                DeclKind::Def { rhs, .. } | DeclKind::Thm(rhs) | DeclKind::Opaque(rhs) => {
                    if g.end != g.first + 1 {
                        return false;
                    }
                    let last = first.ty.max(rhs);
                    if last >= n_nodes {
                        return false;
                    }
                    let end = last + 1;
                    let r = &mut reach[g.first as usize];
                    if end > *r {
                        *r = end;
                    }
                    total_looked = total_looked.max(end);
                }
                DeclKind::Axiom | DeclKind::Quot(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => {
                    if g.end != g.first + 1 {
                        return false;
                    }
                    if first.ty >= n_nodes {
                        return false;
                    }
                    let end = first.ty + 1;
                    let r = &mut reach[g.first as usize];
                    if end > *r {
                        *r = end;
                    }
                    total_looked = total_looked.max(end);
                }
            }
        }
        for i in 1..reach.len() {
            if reach[i - 1] > reach[i] {
                reach[i] = reach[i - 1];
            }
        }
        let by_name = &self.owned.by_name;
        for (name, &first_plus1) in self.first_name_expr.iter().enumerate() {
            if first_plus1 == 0 {
                continue;
            }
            let first_e = first_plus1 - 1;
            if first_e >= total_looked {
                continue;
            }
            let Some(&ix) = by_name.get(name) else {
                return false;
            };
            if ix >= PARTIAL_BIT || (ix as usize) >= n_decls {
                return false;
            }
            if first_e < reach[ix as usize] {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    pub fn push_const_0_fast(&mut self, name: u32) -> Option<u32> {
        let id = self.exprs.nodes.len();
        if id >= MAX_28BIT || (name as usize) >= self.names.len() {
            return None;
        }
        self.record_name_expr(name, id as u32);
        self.exprs.nodes.push(SrcNode::new(TAG_CONST, name, 0, 0));
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_const_1_fast(&mut self, name: u32, l0: u32) -> Option<u32> {
        let id = self.exprs.nodes.len();
        if id >= MAX_28BIT
            || (name as usize) >= self.names.len()
            || (l0 as usize) >= self.level_has_param.len()
        {
            return None;
        }
        let has_param = self.level_has_param[l0 as usize];
        let Ok(list_id) = self
            .exprs
            .lists
            .try_intern_singleton_bounded(l0, u32::MAX as usize)
        else {
            return None;
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.record_name_expr(name, id as u32);
        self.exprs
            .nodes
            .push(SrcNode::new(TAG_CONST, name, list_id, uses));
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_const_2_fast(&mut self, name: u32, l0: u32, l1: u32) -> Option<u32> {
        let id = self.exprs.nodes.len();
        if id >= MAX_28BIT
            || (name as usize) >= self.names.len()
            || (l0 as usize) >= self.level_has_param.len()
            || (l1 as usize) >= self.level_has_param.len()
        {
            return None;
        }
        let has_param = self.level_has_param[l0 as usize] || self.level_has_param[l1 as usize];
        let Ok(list_id) = self
            .exprs
            .lists
            .try_intern_pair_bounded(l0, l1, u32::MAX as usize)
        else {
            return None;
        };
        let uses = if has_param { OPEN_LEVELS } else { 0 };
        self.record_name_expr(name, id as u32);
        self.exprs
            .nodes
            .push(SrcNode::new(TAG_CONST, name, list_id, uses));
        Some(id as u32)
    }

    /// Upfront per-slab `nodes` reservation strictly bounded to `MAX_28BIT` so
    /// `DirectSlabWriter` preserves `nodes.capacity() <= MAX_28BIT` with zero mid-slab
    /// reallocations and zero extra cost when `with_input_len` already fits the slab.
    #[inline]
    pub fn reserve_slab_exprs(&mut self, additional: usize) {
        let len = self.exprs.nodes.len();
        let rem_cap = self.exprs.nodes.capacity().saturating_sub(len);
        if additional > rem_cap && len < MAX_28BIT {
            let want = additional.min(MAX_28BIT - len);
            let target_cap = len
                .saturating_add(want)
                .max(len.saturating_mul(2))
                .min(MAX_28BIT);
            let _ = self.exprs.nodes.try_reserve_exact(target_cap - len);
        }
    }

    #[inline(always)]
    pub fn slab_writer_at(&mut self, cur_len: u32) -> Option<DirectSlabWriter<'_>> {
        if self.has_mdata
            || self.exprs.nodes.capacity() > MAX_28BIT
            || self.exprs.nodes.len() != cur_len as usize
        {
            return None;
        }
        Some(DirectSlabWriter {
            nodes: &mut self.exprs.nodes,
            uses_hi: &mut self.exprs.uses_hi,
            lists: &mut self.exprs.lists,
            lets: &mut self.exprs.lets,
            projs: &mut self.exprs.projs,
            nat64s: &mut self.exprs.nat64s,
            names: &mut self.names,
            level_has_param: &self.level_has_param,
            first_name_expr: &mut self.first_name_expr,
        })
    }

    #[inline(always)]
    pub fn app_writer(&mut self) -> Option<DirectAppWriter<'_>> {
        if self.has_mdata || self.exprs.nodes.capacity() > MAX_28BIT {
            return None;
        }
        Some(DirectAppWriter {
            nodes: &mut self.exprs.nodes,
            uses_hi: &mut self.exprs.uses_hi,
        })
    }

    #[cold]
    #[inline(never)]
    fn propagate_high_use_app(
        uses_hi: &mut PagedHighUses,
        id: E,
        fn_id: u32,
        arg_id: u32,
        uf: u32,
        ua: u32,
    ) {
        let hf = if (uf & HIGH_USE) != 0 {
            uses_hi.get(fn_id)
        } else {
            0
        };
        let ha = if (ua & HIGH_USE) != 0 {
            uses_hi.get(arg_id)
        } else {
            0
        };
        uses_hi.set(id, hf | ha);
    }

    #[inline(always)]
    pub fn push_app_fast(&mut self, fn_id: u32, arg_id: u32) -> Option<u32> {
        let id = self.exprs.nodes.len();
        if self.has_mdata || id >= MAX_28BIT || (fn_id.max(arg_id) as usize) >= id {
            return None;
        }
        let uf = self.exprs.nodes[fn_id as usize].uses;
        let ua = self.exprs.nodes[arg_id as usize].uses;
        let uses = uf | ua;
        self.exprs
            .nodes
            .push(SrcNode::new(TAG_APP, fn_id, arg_id, uses));
        if (uses & HIGH_USE) != 0 {
            Self::propagate_high_use_app(&mut self.exprs.uses_hi, id as E, fn_id, arg_id, uf, ua);
        }
        Some(id as u32)
    }

    #[cold]
    #[inline(never)]
    fn push_binder_high_use_fast(
        &mut self,
        tag: u32,
        id: usize,
        domain_ty: u32,
        body: u32,
        ud: u32,
        ub: u32,
    ) -> u32 {
        let hb = if (ub & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(body)
        } else {
            0
        };
        let (blo, bhi) = uses_under_binder(ub, hb);
        let uses = ud | blo;
        self.exprs
            .nodes
            .push(SrcNode::new(tag, domain_ty, body, uses));
        if (uses & HIGH_USE) != 0 {
            let hd = if (ud & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(domain_ty)
            } else {
                0
            };
            self.exprs.uses_hi.set(id as E, hd | bhi);
        }
        id as u32
    }

    #[inline(always)]
    pub fn push_lam_fast(&mut self, domain_ty: u32, body: u32) -> Option<u32> {
        let id = self.exprs.nodes.len();
        if self.has_mdata || id >= MAX_28BIT || (domain_ty.max(body) as usize) >= id {
            return None;
        }
        let ud = self.exprs.nodes[domain_ty as usize].uses;
        let ub = self.exprs.nodes[body as usize].uses;
        if ((ud | ub) & HIGH_USE) != 0 {
            return Some(self.push_binder_high_use_fast(TAG_LAM, id, domain_ty, body, ud, ub));
        }
        let uses = ud | ((ub & LOW_USE_MASK) >> 1) | (ub & OPEN_LEVELS);
        self.exprs
            .nodes
            .push(SrcNode::new(TAG_LAM, domain_ty, body, uses));
        Some(id as u32)
    }

    #[inline(always)]
    pub fn push_forall_fast(&mut self, domain_ty: u32, body: u32) -> Option<u32> {
        let id = self.exprs.nodes.len();
        if self.has_mdata || id >= MAX_28BIT || (domain_ty.max(body) as usize) >= id {
            return None;
        }
        let ud = self.exprs.nodes[domain_ty as usize].uses;
        let ub = self.exprs.nodes[body as usize].uses;
        if ((ud | ub) & HIGH_USE) != 0 {
            return Some(self.push_binder_high_use_fast(TAG_PI, id, domain_ty, body, ud, ub));
        }
        let uses = ud | ((ub & LOW_USE_MASK) >> 1) | (ub & OPEN_LEVELS);
        self.exprs
            .nodes
            .push(SrcNode::new(TAG_PI, domain_ty, body, uses));
        Some(id as u32)
    }

    #[inline]
    pub fn push_app(&mut self, fn_id: ExprId, arg_id: ExprId) -> Result<ExprId, KernelError> {
        let f = self.resolve_mdata(fn_id.0);
        let a = self.resolve_mdata(arg_id.0);
        let n = self.exprs.nodes.len();
        if (f as usize) >= n || (a as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}) out of bounds in App expr",
                    fn_id.0, arg_id.0
                ),
            ));
        }
        let uf = self.exprs.nodes[f as usize].uses;
        let ua = self.exprs.nodes[a as usize].uses;
        let uses = uf | ua;
        let hi = if (uses & HIGH_USE) != 0 {
            let hf = if (uf & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(f)
            } else {
                0
            };
            let ha = if (ua & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(a)
            } else {
                0
            };
            hf | ha
        } else {
            0
        };
        self.push_expr_raw(SrcExpr::new(TAG_APP, f, a), uses, hi)
    }

    #[inline]
    pub fn push_lam(&mut self, domain_ty: ExprId, body: ExprId) -> Result<ExprId, KernelError> {
        let d = self.resolve_mdata(domain_ty.0);
        let b = self.resolve_mdata(body.0);
        let n = self.exprs.nodes.len();
        if (d as usize) >= n || (b as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}) out of bounds in Lam expr",
                    domain_ty.0, body.0
                ),
            ));
        }
        let ud = self.exprs.nodes[d as usize].uses;
        let ub = self.exprs.nodes[b as usize].uses;
        let hb = if (ub & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(b)
        } else {
            0
        };
        let (blo, bhi) = uses_under_binder(ub, hb);
        let uses = ud | blo;
        let hi = if (uses & HIGH_USE) != 0 {
            let hd = if (ud & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(d)
            } else {
                0
            };
            hd | bhi
        } else {
            0
        };
        self.push_expr_raw(SrcExpr::new(TAG_LAM, d, b), uses, hi)
    }

    #[inline]
    pub fn push_forall(&mut self, domain_ty: ExprId, body: ExprId) -> Result<ExprId, KernelError> {
        let d = self.resolve_mdata(domain_ty.0);
        let b = self.resolve_mdata(body.0);
        let n = self.exprs.nodes.len();
        if (d as usize) >= n || (b as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}) out of bounds in Forall expr",
                    domain_ty.0, body.0
                ),
            ));
        }
        let ud = self.exprs.nodes[d as usize].uses;
        let ub = self.exprs.nodes[b as usize].uses;
        let hb = if (ub & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(b)
        } else {
            0
        };
        let (blo, bhi) = uses_under_binder(ub, hb);
        let uses = ud | blo;
        let hi = if (uses & HIGH_USE) != 0 {
            let hd = if (ud & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(d)
            } else {
                0
            };
            hd | bhi
        } else {
            0
        };
        self.push_expr_raw(SrcExpr::new(TAG_PI, d, b), uses, hi)
    }

    #[inline]
    pub fn push_let(
        &mut self,
        ty: ExprId,
        val: ExprId,
        body: ExprId,
    ) -> Result<ExprId, KernelError> {
        let t = self.resolve_mdata(ty.0);
        let v = self.resolve_mdata(val.0);
        let b = self.resolve_mdata(body.0);
        let n = self.exprs.nodes.len();
        if (t as usize) >= n || (v as usize) >= n || (b as usize) >= n {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!(
                    "ExprId({}, {}, {}) out of bounds in Let expr",
                    ty.0, val.0, body.0
                ),
            ));
        }
        let let_idx = self.exprs.lets.len();
        if let_idx >= MAX_28BIT {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                "Let node count exceeds 28-bit limit",
            ));
        }
        let ut = self.exprs.nodes[t as usize].uses;
        let uv = self.exprs.nodes[v as usize].uses;
        let ub = self.exprs.nodes[b as usize].uses;
        let hb = if (ub & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(b)
        } else {
            0
        };
        let (blo, bhi) = uses_under_binder(ub, hb);
        let uses = ut | uv | blo;
        let hi = if (uses & HIGH_USE) != 0 {
            let ht = if (ut & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(t)
            } else {
                0
            };
            let hv = if (uv & HIGH_USE) != 0 {
                self.exprs.uses_hi.get(v)
            } else {
                0
            };
            ht | hv | bhi
        } else {
            0
        };
        let id = self.push_expr_raw(SrcExpr::new(TAG_LET, let_idx as u32, b), uses, hi)?;
        self.exprs.lets.push((t, v));
        Ok(id)
    }

    #[inline]
    pub fn push_nat_u64(&mut self, v: u64) -> Result<ExprId, KernelError> {
        if v <= u64::from(u32::MAX) {
            self.push_expr_raw(SrcExpr::new(TAG_NAT, NAT_INLINE_U32, v as u32), 0, 0)
        } else {
            let idx64 = u32::try_from(self.exprs.nat64s.len())
                .map_err(|_| KernelError::new("DECLINED_LIMIT", "nat64 literal table overflow"))?;
            let id = self.push_expr_raw(SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64), 0, 0)?;
            self.exprs.nat64s.push(v);
            Ok(id)
        }
    }

    #[inline]
    pub fn push_nat_big(&mut self, v: &BigUint) -> Result<ExprId, KernelError> {
        if let Some(small) = v.to_u64() {
            return self.push_nat_u64(small);
        }
        let big_idx = u32::try_from(self.bignats.len())
            .map_err(|_| KernelError::new("DECLINED_LIMIT", "bignat literal table overflow"))?;
        let id = self.push_expr_raw(SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx), 0, 0)?;
        self.bignats.push(v.clone());
        Ok(id)
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) -> Result<ExprId, KernelError> {
        let str_idx = u32::try_from(self.strings.len())
            .map_err(|_| KernelError::new("DECLINED_LIMIT", "string literal table overflow"))?;
        let id = self.push_expr_raw(SrcExpr::new(TAG_STR, 0, str_idx), 0, 0)?;
        self.strings.push(s.into());
        Ok(id)
    }

    #[inline]
    pub fn push_bytes(&mut self, b: &[u8]) -> Result<ExprId, KernelError> {
        let bytes_idx = u32::try_from(self.byte_arrays.len())
            .map_err(|_| KernelError::new("DECLINED_LIMIT", "byteArray literal table overflow"))?;
        let id = self.push_expr_raw(SrcExpr::new(TAG_BYTES, 0, bytes_idx), 0, 0)?;
        self.byte_arrays.push(b.into());
        Ok(id)
    }

    #[inline]
    pub fn push_proj(
        &mut self,
        struct_name: NameId,
        field_idx: u32,
        struct_expr: ExprId,
    ) -> Result<ExprId, KernelError> {
        if (struct_name.0 as usize) >= self.names.len() {
            return Err(KernelError::new(
                "INVALID_NAME",
                format!("NameId({}) out of bounds in Proj expr", struct_name.0),
            ));
        }
        let se = self.resolve_mdata(struct_expr.0);
        if (se as usize) >= self.exprs.nodes.len() {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!("ExprId({}) out of bounds in Proj expr", struct_expr.0),
            ));
        }
        let proj_idx = self.exprs.projs.len();
        if proj_idx >= MAX_28BIT {
            return Err(KernelError::new(
                "DECLINED_LIMIT",
                "Proj node count exceeds 28-bit limit",
            ));
        }
        let uses = self.exprs.nodes[se as usize].uses;
        let hi = if (uses & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(se)
        } else {
            0
        };
        let id = self.push_expr_raw(SrcExpr::new(TAG_PROJ, proj_idx as u32, se), uses, hi)?;
        self.record_name_expr(struct_name.0, id.0);
        self.exprs.projs.push((struct_name.0, field_idx));
        Ok(id)
    }

    #[inline]
    pub fn push_mdata(&mut self, inner: ExprId) -> Result<ExprId, KernelError> {
        let canon = self.resolve_mdata(inner.0);
        if (canon as usize) >= self.exprs.nodes.len() {
            return Err(KernelError::new(
                "INVALID_EXPR",
                format!("ExprId({}) out of bounds in MData expr", inner.0),
            ));
        }
        let node = self.exprs.nodes[canon as usize];
        let hi = if (node.uses & HIGH_USE) != 0 {
            self.exprs.uses_hi.get(canon)
        } else {
            0
        };
        let id = self.push_expr_raw(node.expr(), node.uses, hi)?;
        self.mdata_alias.insert(id.0, canon);
        self.has_mdata = true;
        Ok(id)
    }

    #[inline]
    fn record_validation_err(&mut self, err: V2Error) {
        if self.first_validation_err.is_none() {
            self.first_validation_err = Some((self.total_decls, err));
        }
    }

    #[inline]
    fn check_decl_capacity(&mut self) -> bool {
        if self.total_decls >= PARTIAL_BIT as usize {
            self.record_validation_err(V2Error::invalid(
                "TOO_MANY_DECLS",
                format!(
                    "declaration count {} exceeds 31-bit capacity",
                    self.total_decls
                ),
            ));
            return false;
        }
        true
    }

    #[inline]
    fn check_name_available(&mut self, name: NameId, is_quot: bool) -> R<()> {
        check_name_available(&self.names, &mut self.owned.by_name, name, is_quot)
    }

    #[inline]
    fn register_name(&mut self, name: NameId, encoded_id: u32, is_quot: bool) -> R<()> {
        register_name(
            &self.names,
            &mut self.owned.by_name,
            name,
            encoded_id,
            is_quot,
            &mut None,
        )
    }

    #[inline]
    fn register_name_with_undo(
        &mut self,
        name: NameId,
        encoded_id: u32,
        is_quot: bool,
        undo: &mut Vec<(u32, u32)>,
    ) -> R<()> {
        register_name(
            &self.names,
            &mut self.owned.by_name,
            name,
            encoded_id,
            is_quot,
            &mut Some(undo),
        )
    }

    #[inline]
    fn check_decl_root_expr(
        &mut self,
        decl_name: NameId,
        level_params: &[NameId],
        expr: ExprId,
    ) -> R<E> {
        let e = self.resolve_mdata(expr.0);
        let Some(node) = self.exprs.nodes.get(e as usize) else {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    expr.0,
                    self.names.format_name(decl_name)
                ),
            ));
        };
        let u = node.uses;
        if (u & BVAR_MASK) != 0 {
            if (u & HIGH_USE) == 0 || (self.exprs.uses_hi.get(e) & HIGH_USE_HI_OVERFLOW) == 0 {
                return Err(V2Error::invalid(
                    "LOOSE_BVAR",
                    format!(
                        "expression in {} contains loose BVar",
                        self.names.format_name(decl_name)
                    ),
                ));
            }
            // Sticky `>= 61` bit reached root: defer exact DFS check to `verify_pending_high_roots`
            // (preserving declaration-order error precedence).
            self.pending_high_roots
                .push((self.total_decls, decl_name, e));
        }
        if level_params.is_empty() && (u & OPEN_LEVELS) != 0 {
            return Err(V2Error::invalid(
                "UNDECLARED_LEVEL_PARAM",
                format!(
                    "expression in {} references undeclared universe parameter",
                    self.names.format_name(decl_name)
                ),
            ));
        }
        Ok(e)
    }

    #[inline]
    fn intern_name_list(&mut self, ns: &[NameId]) -> List {
        intern_name_list(&mut self.exprs.lists, &mut self.lvl_buf, ns)
    }

    #[inline]
    fn audit_resolve_expr(&self, expr: ExprId) -> E {
        let e = self.resolve_mdata(expr.0);
        if (e as usize) < self.exprs.nodes.len() {
            e
        } else {
            u32::MAX
        }
    }

    #[cold]
    fn record_audit_extra_decl(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        kind: DeclKind,
    ) {
        if (name.0 as usize) >= self.names.len() {
            return;
        }
        let ty_src = self.audit_resolve_expr(ty);
        let params = self.intern_name_list(level_params);
        let extra = self
            .audit_extra
            .get_or_insert_with(|| Box::new(AuditExtraDecls::default()));
        let idx = extra.decls.len();
        extra.decls.push(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind,
            group: u32::MAX,
        });
        extra.by_name.entry(name.0).or_default().push(idx);
    }

    #[cold]
    fn record_audit_extra_inductive_block(
        &mut self,
        types: &[InductiveInfo],
        ctors: &[ConstructorInfo],
        recs: &[RecursorInfo],
        skip_first: usize,
    ) {
        let mut seen = 0usize;
        for info in types {
            if seen < skip_first {
                seen += 1;
                continue;
            }
            seen += 1;
            if (info.name.0 as usize) >= self.names.len() {
                continue;
            }
            let ty_src = self.audit_resolve_expr(info.ty);
            let params = self.intern_name_list(&info.level_params);
            let extra = self
                .audit_extra
                .get_or_insert_with(|| Box::new(AuditExtraDecls::default()));
            let ind_idx = extra.inds.len() as u32;
            extra.inds.push(AuditExtraInd {
                params: info.num_params,
                indices: info.num_indices,
                nested: info.num_nested,
                rec: info.is_rec,
                reflexive: info.is_reflexive,
                ctors: info.ctors.iter().map(|n| n.0).collect(),
                all: info.all.iter().map(|n| n.0).collect(),
            });
            let idx = extra.decls.len();
            extra.decls.push(DeclEntry {
                name: info.name.0,
                params,
                ty: ty_src,
                kind: DeclKind::Ind(ind_idx),
                group: u32::MAX,
            });
            extra.by_name.entry(info.name.0).or_default().push(idx);
        }
        for info in ctors {
            if seen < skip_first {
                seen += 1;
                continue;
            }
            seen += 1;
            if (info.name.0 as usize) >= self.names.len() {
                continue;
            }
            let ty_src = self.audit_resolve_expr(info.ty);
            let params = self.intern_name_list(&info.level_params);
            let extra = self
                .audit_extra
                .get_or_insert_with(|| Box::new(AuditExtraDecls::default()));
            let ctor_idx = extra.ctors.len() as u32;
            extra.ctors.push(AuditExtraCtor {
                induct: info.indep_ind.0,
                idx: info.cidx,
                params: info.num_params,
                fields: info.num_fields,
            });
            let idx = extra.decls.len();
            extra.decls.push(DeclEntry {
                name: info.name.0,
                params,
                ty: ty_src,
                kind: DeclKind::Ctor(ctor_idx),
                group: u32::MAX,
            });
            extra.by_name.entry(info.name.0).or_default().push(idx);
        }
        for info in recs {
            if seen < skip_first {
                seen += 1;
                continue;
            }
            seen += 1;
            if (info.name.0 as usize) >= self.names.len() {
                continue;
            }
            let ty_src = self.audit_resolve_expr(info.ty);
            let params = self.intern_name_list(&info.level_params);
            let rules: Box<[RecRuleEntry]> = info
                .rules
                .iter()
                .map(|r| RecRuleEntry {
                    ctor: r.ctor.0,
                    fields: r.nfields,
                    rhs: self.audit_resolve_expr(r.rhs),
                    simple_minor: u32::MAX,
                    rec_field: u8::MAX,
                })
                .collect();
            let extra = self
                .audit_extra
                .get_or_insert_with(|| Box::new(AuditExtraDecls::default()));
            let rec_idx = extra.recs.len() as u32;
            extra.recs.push(AuditExtraRec {
                params: info.num_params,
                indices: info.num_indices,
                motives: info.num_motives,
                minors: info.num_minors,
                k: info.k,
                all: info.all.iter().map(|n| n.0).collect(),
                rules,
            });
            let idx = extra.decls.len();
            extra.decls.push(DeclEntry {
                name: info.name.0,
                params,
                ty: ty_src,
                kind: DeclKind::Rec(rec_idx),
                group: u32::MAX,
            });
            extra.by_name.entry(info.name.0).or_default().push(idx);
        }
    }

    #[inline]
    fn run_decl_push(
        &mut self,
        f: impl FnOnce(&mut Self) -> R<()>,
        on_unadmitted: impl FnOnce(&mut Self),
    ) {
        self.total_decls += 1;
        if !self.check_decl_capacity() {
            return;
        }
        if self.first_validation_err.is_some() || self.owned.first_decline.is_some() {
            on_unadmitted(self);
            return;
        }
        if let Err(err) = f(self) {
            self.record_validation_err(err);
            on_unadmitted(self);
        }
    }

    pub fn push_axiom(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        is_unsafe: bool,
    ) {
        self.run_decl_push(
            |s| {
                if s.names.is_decline_axiom(name) {
                    match s.policy {
                        CheckPolicy::StrictArena => {
                            s.owned.first_decline = Some(name);
                            s.record_audit_extra_decl(name, level_params, ty, DeclKind::Axiom);
                            return Ok(());
                        }
                        CheckPolicy::OleanLibrary => {
                            s.owned.trust_axioms += 1;
                        }
                    }
                }
                if is_unsafe {
                    return match s.policy {
                        CheckPolicy::StrictArena => {
                            s.skipped_unsafe_axioms.push(name.0);
                            Err(V2Error::invalid(
                                "UNSAFE_AXIOM",
                                format!("unsafe axiom: {}", s.names.format_name(name)),
                            ))
                        }
                        CheckPolicy::OleanLibrary => {
                            s.register_name(name, SKIPPED_UNSAFE, false)?;
                            s.owned.unsafe_skipped += 1;
                            s.skipped_unsafe_axioms.push(name.0);
                            s.record_audit_extra_decl(name, level_params, ty, DeclKind::Axiom);
                            Ok(())
                        }
                    };
                }
                s.check_name_available(name, false)?;
                check_dup_level_params(&s.names, name, level_params)?;
                let ty_src = s.check_decl_root_expr(name, level_params, ty)?;
                let params = s.intern_name_list(level_params);
                let new_id = s.owned.decls.len() as u32;
                s.register_name(name, new_id, false)?;
                s.owned
                    .push_single_decl(name, params, ty_src, DeclKind::Axiom);
                Ok(())
            },
            |s| s.record_audit_extra_decl(name, level_params, ty, DeclKind::Axiom),
        );
    }

    pub fn push_def(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
    ) {
        self.push_def_with_all(name, level_params, ty, val, hints, safety, &[name]);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_def_with_all(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: &[NameId],
    ) {
        self.run_decl_push(
            |s| {
                match (s.policy, safety) {
                    (CheckPolicy::StrictArena, DefinitionSafety::Safe)
                    | (CheckPolicy::OleanLibrary, DefinitionSafety::Safe) => {}
                    (
                        CheckPolicy::StrictArena,
                        DefinitionSafety::Unsafe | DefinitionSafety::Partial,
                    ) => {
                        return Err(V2Error::invalid(
                            "UNSAFE_DEF",
                            format!(
                                "non-safe definition {} ({safety:?})",
                                s.names.format_name(name)
                            ),
                        ));
                    }
                    (CheckPolicy::OleanLibrary, DefinitionSafety::Unsafe) => {
                        s.register_name(name, SKIPPED_UNSAFE, false)?;
                        s.owned.unsafe_skipped += 1;
                        let val_src = s.audit_resolve_expr(val);
                        s.record_audit_extra_decl(
                            name,
                            level_params,
                            ty,
                            DeclKind::Def {
                                rhs: val_src,
                                height: 0,
                                fast: DefFast::NONE,
                            },
                        );
                        return Ok(());
                    }
                    (CheckPolicy::OleanLibrary, DefinitionSafety::Partial) => {
                        let val_resolved = s.resolve_mdata(val.0);
                        let is_compiler = s.names.is_last_seg_str(name, "_unsafe_rec")
                            || src_expr_mentions_const(
                                &s.exprs.nodes,
                                &s.exprs.lets,
                                val_resolved,
                                name.0,
                            );
                        if is_compiler {
                            let pidx = s.owned.compiler_partials.len() as u32;
                            if pidx >= (SKIPPED_PARTIAL & !PARTIAL_BIT) {
                                return Err(V2Error::invalid(
                                    "TOO_MANY_DECLS",
                                    "compiler partial count exceeds 31-bit capacity",
                                ));
                            }
                            s.check_name_available(name, false)?;
                            check_dup_level_params(&s.names, name, level_params)?;
                            let ty_src = s.check_decl_root_expr(name, level_params, ty)?;
                            let val_src = s.check_decl_root_expr(name, level_params, val)?;
                            let params = s.intern_name_list(level_params);
                            s.register_name(name, PARTIAL_BIT | pidx, false)?;
                            s.owned.compiler_partials.push(DeclEntry {
                                name: name.0,
                                params,
                                ty: ty_src,
                                kind: DeclKind::Opaque(val_src),
                                group: u32::MAX,
                            });
                            return Ok(());
                        }
                    }
                }

                s.check_name_available(name, false)?;
                check_dup_level_params(&s.names, name, level_params)?;
                check_decl_all(&s.names, name, all)?;
                let ty_src = s.check_decl_root_expr(name, level_params, ty)?;
                let val_src = s.check_decl_root_expr(name, level_params, val)?;
                let params = s.intern_name_list(level_params);
                let kind = OwnedProgram::build_def_kind(&s.exprs.nodes, val_src, hints, safety);
                let new_id = s.owned.decls.len() as u32;
                s.register_name(name, new_id, false)?;
                s.owned.push_single_decl(name, params, ty_src, kind);
                Ok(())
            },
            |s| {
                let val_src = s.audit_resolve_expr(val);
                s.record_audit_extra_decl(
                    name,
                    level_params,
                    ty,
                    DeclKind::Def {
                        rhs: val_src,
                        height: 0,
                        fast: DefFast::NONE,
                    },
                );
            },
        );
    }

    pub fn push_thm(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, val: ExprId) {
        self.push_thm_with_all(name, level_params, ty, val, &[name]);
    }

    pub fn push_thm_with_all(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        all: &[NameId],
    ) {
        self.run_decl_push(
            |s| {
                s.check_name_available(name, false)?;
                check_dup_level_params(&s.names, name, level_params)?;
                check_decl_all(&s.names, name, all)?;
                let ty_src = s.check_decl_root_expr(name, level_params, ty)?;
                let val_src = s.check_decl_root_expr(name, level_params, val)?;
                let params = s.intern_name_list(level_params);
                let new_id = s.owned.decls.len() as u32;
                s.register_name(name, new_id, false)?;
                s.owned
                    .push_single_decl(name, params, ty_src, DeclKind::Thm(val_src));
                Ok(())
            },
            |s| {
                let val_src = s.audit_resolve_expr(val);
                s.record_audit_extra_decl(name, level_params, ty, DeclKind::Thm(val_src));
            },
        );
    }

    pub fn push_opaque(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
    ) {
        self.push_opaque_with_all(name, level_params, ty, val, is_unsafe, &[name]);
    }

    pub fn push_opaque_with_all(
        &mut self,
        name: NameId,
        level_params: &[NameId],
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: &[NameId],
    ) {
        self.run_decl_push(
            |s| {
                if is_unsafe {
                    return match s.policy {
                        CheckPolicy::StrictArena => Err(V2Error::invalid(
                            "UNSAFE_OPAQUE",
                            format!("unsafe opaque: {}", s.names.format_name(name)),
                        )),
                        CheckPolicy::OleanLibrary => {
                            s.register_name(name, SKIPPED_UNSAFE, false)?;
                            s.owned.unsafe_skipped += 1;
                            let val_src = s.audit_resolve_expr(val);
                            s.record_audit_extra_decl(
                                name,
                                level_params,
                                ty,
                                DeclKind::Opaque(val_src),
                            );
                            Ok(())
                        }
                    };
                }
                s.check_name_available(name, false)?;
                check_dup_level_params(&s.names, name, level_params)?;
                check_decl_all(&s.names, name, all)?;
                let ty_src = s.check_decl_root_expr(name, level_params, ty)?;
                let val_src = s.check_decl_root_expr(name, level_params, val)?;
                let params = s.intern_name_list(level_params);
                let new_id = s.owned.decls.len() as u32;
                s.register_name(name, new_id, false)?;
                s.owned
                    .push_single_decl(name, params, ty_src, DeclKind::Opaque(val_src));
                Ok(())
            },
            |s| {
                let val_src = s.audit_resolve_expr(val);
                s.record_audit_extra_decl(name, level_params, ty, DeclKind::Opaque(val_src));
            },
        );
    }

    pub fn push_quot(&mut self, name: NameId, level_params: &[NameId], ty: ExprId, kind: QuotKind) {
        self.run_decl_push(
            |s| {
                s.check_name_available(name, true)?;
                check_dup_level_params(&s.names, name, level_params)?;
                let ty_src = s.check_decl_root_expr(name, level_params, ty)?;
                let params = s.intern_name_list(level_params);
                let new_id = s.owned.decls.len() as u32;
                s.register_name(name, new_id, true)?;
                s.owned
                    .push_single_decl(name, params, ty_src, DeclKind::Quot(kind));
                Ok(())
            },
            |s| s.record_audit_extra_decl(name, level_params, ty, DeclKind::Quot(kind)),
        );
    }

    pub fn push_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        self.push_inductive_block_with_flags(types, &[], ctors, recs);
    }

    pub fn push_inductive_block_with_flags(
        &mut self,
        types: Vec<InductiveInfo>,
        type_flags: &[u8],
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        let block_len = types.len() + ctors.len() + recs.len();
        self.total_decls = self.total_decls.saturating_add(block_len);
        if types.is_empty() {
            if self.invalid_ind_block_err.is_none() {
                self.invalid_ind_block_err = Some(V2Error::invalid(
                    "INVALID_IND_BLOCK_SPAN",
                    "malformed, overlapping, or unsorted inductive block span",
                ));
            }
            return;
        }
        if !self.check_decl_capacity() {
            return;
        }
        if self.first_validation_err.is_some() || self.owned.first_decline.is_some() {
            self.record_audit_extra_inductive_block(&types, &ctors, &recs, 0);
            return;
        }
        let decls_before = self.owned.decls.len();
        let inds_before = self.owned.inds.len();
        let ctors_before = self.owned.ctors.len();
        let recs_before = self.owned.recs.len();
        let groups_before = self.owned.groups.len();
        let mut by_name_undo: Vec<(u32, u32)> = Vec::with_capacity(block_len);
        if let Err(err) = self.try_push_inductive_block(
            &types,
            type_flags,
            &ctors,
            &recs,
            block_len,
            &mut by_name_undo,
        ) {
            for (name_id, prev) in by_name_undo.into_iter().rev() {
                self.owned.by_name[name_id as usize] = prev;
            }
            self.owned.decls.truncate(decls_before);
            self.owned.inds.truncate(inds_before);
            self.owned.ctors.truncate(ctors_before);
            self.owned.recs.truncate(recs_before);
            self.owned.groups.truncate(groups_before);
            self.record_validation_err(err);
            self.record_audit_extra_inductive_block(&types, &ctors, &recs, 0);
        }
    }

    fn try_push_inductive_block(
        &mut self,
        types: &[InductiveInfo],
        type_flags: &[u8],
        ctors: &[ConstructorInfo],
        recs: &[RecursorInfo],
        block_len: usize,
        by_name_undo: &mut Vec<(u32, u32)>,
    ) -> R<()> {
        let first_unsafe = types
            .iter()
            .find(|t| t.is_unsafe)
            .map(|t| t.name)
            .or_else(|| ctors.iter().find(|c| c.is_unsafe).map(|c| c.name))
            .or_else(|| recs.iter().find(|r| r.is_unsafe).map(|r| r.name));
        if let Some(uname) = first_unsafe {
            return match self.policy {
                CheckPolicy::StrictArena => Err(V2Error::invalid(
                    "UNSAFE_IND",
                    format!(
                        "unsafe inductive declaration: {}",
                        self.names.format_name(uname)
                    ),
                )),
                CheckPolicy::OleanLibrary => {
                    for name in types
                        .iter()
                        .map(|t| t.name)
                        .chain(ctors.iter().map(|c| c.name))
                        .chain(recs.iter().map(|r| r.name))
                    {
                        self.register_name_with_undo(name, SKIPPED_UNSAFE, false, by_name_undo)?;
                    }
                    self.owned.unsafe_skipped += block_len;
                    self.record_audit_extra_inductive_block(types, ctors, recs, 0);
                    Ok(())
                }
            };
        }

        let group_id = self.owned.groups.len() as u32;
        let group_first = self.owned.decls.len() as u32;

        for (ti, info) in types.iter().enumerate() {
            let new_id = self.owned.decls.len() as u32;
            self.register_name_with_undo(info.name, new_id, false, by_name_undo)?;
            check_dup_level_params(&self.names, info.name, &info.level_params)?;
            let ty = self.check_decl_root_expr(info.name, &info.level_params, info.ty)?;
            let params = self.intern_name_list(&info.level_params);
            let flags = type_flags.get(ti).copied().unwrap_or(0);
            let entry = self.owned.build_ind_entry(
                &self.exprs.nodes,
                &self.levels,
                info,
                ty,
                params,
                group_id,
                flags,
            );
            self.owned.decls.push(entry);
        }
        for info in ctors {
            let new_id = self.owned.decls.len() as u32;
            self.register_name_with_undo(info.name, new_id, false, by_name_undo)?;
            check_dup_level_params(&self.names, info.name, &info.level_params)?;
            let ty = self.check_decl_root_expr(info.name, &info.level_params, info.ty)?;
            let params = self.intern_name_list(&info.level_params);
            let entry = self.owned.build_ctor_entry(info, ty, params, group_id);
            self.owned.decls.push(entry);
        }
        for info in recs {
            let new_id = self.owned.decls.len() as u32;
            self.register_name_with_undo(info.name, new_id, false, by_name_undo)?;
            check_dup_level_params(&self.names, info.name, &info.level_params)?;
            let ty = self.check_decl_root_expr(info.name, &info.level_params, info.ty)?;
            let params = self.intern_name_list(&info.level_params);
            let mut rule_rhss = Vec::with_capacity(info.rules.len());
            for rule in info.rules.iter() {
                rule_rhss.push(self.check_decl_root_expr(
                    info.name,
                    &info.level_params,
                    rule.rhs,
                )?);
            }
            let entry = self.owned.build_rec_entry(
                &self.exprs.nodes,
                &self.exprs.lists,
                &self.levels,
                info,
                ty,
                params,
                &rule_rhss,
                group_id,
            );
            self.owned.decls.push(entry);
        }

        let group_end = self.owned.decls.len() as u32;
        self.owned.groups.push(Group {
            first: group_first,
            end: group_end,
        });
        self.owned.inductive_block_count += 1;
        Ok(())
    }

    pub fn finish(mut self) -> DirectProgram {
        // Drop parse-only intern tables & scratch before freezing / checking.
        self.level_index.drop_storage();
        self.level_has_param = Vec::new();
        self.mdata_alias = FxHashMap::default();
        self.lvl_buf = Vec::new();

        // Only shrink tables when preallocation partially failed or actual parsed length is
        // vastly smaller than reserved capacity (e.g. adversarial whitespace-heavy or inflated
        // size_hint inputs). Checking each buffer independently avoids duplicate 2x realloc
        // copies on close-fit large corpora while still reclaiming every over-reserved table
        // (including `groups`, `uses`, `names`, `decls`, `by_name`, and `levels`).
        let shrink_nodes = self.prealloc_failed
            || self.exprs.nodes.capacity() > self.exprs.nodes.len().saturating_mul(4).max(4_096);
        let shrink_names = self.prealloc_failed || self.names.has_excess_capacity();
        let shrink_decls = self.prealloc_failed
            || self.owned.decls.capacity() > self.owned.decls.len().saturating_mul(4).max(4_096);
        let shrink_groups = self.prealloc_failed
            || self.owned.groups.capacity() > self.owned.groups.len().saturating_mul(4).max(4_096);
        let shrink_levels = self.prealloc_failed
            || self.levels.capacity() > self.levels.len().saturating_mul(4).max(4_096);

        let well_known = WellKnownNames::from_lookup(|path| self.names.lookup_path(path));
        let type_anns = [
            self.names.lookup_path(&["outParam"]).map(|n| n.0),
            self.names.lookup_path(&["semiOutParam"]).map(|n| n.0),
            self.names.lookup_path(&["optParam"]).map(|n| n.0),
            self.names.lookup_path(&["autoParam"]).map(|n| n.0),
        ];
        // Collect all inductive-block declaration names whose leaf segment is `"rec"` or `"rec_*"`
        // plus every prefix along `SPECIAL_PATHS`, then drop the full parse-time dedup table.
        let mut keep_ids: Vec<u32> = Vec::with_capacity(64);
        for &path in SPECIAL_PATHS {
            let mut cur = NameId::ANONYMOUS;
            for &seg in path {
                let Some(next) = self.names.lookup_str(cur, seg) else {
                    break;
                };
                keep_ids.push(next.0);
                cur = next;
            }
        }
        for d in &self.owned.decls {
            if matches!(
                d.kind,
                DeclKind::Ind(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
            ) {
                if let Some((_, seg)) = self.names.str_seg_bytes(d.name) {
                    if seg == b"rec" || seg.starts_with(b"rec_") {
                        keep_ids.push(d.name);
                    }
                }
            }
        }
        self.names.finalize_special_index(&keep_ids, shrink_names);

        // Ensure `by_name` covers every interned name ID so `ProgramView::get` stays dense.
        let target_names = self.names.len().max(1);
        if self.owned.by_name.len() < target_names {
            self.owned.by_name.resize(target_names, u32::MAX);
        }
        self.owned.no_forward_refs = Some(self.compute_no_forward_refs());
        self.first_name_expr = Vec::new();
        self.owned.synced_exprs = self.exprs.nodes.len();
        self.owned.exprs = ProgramExprs::Owned(self.exprs);
        self.owned.rebuild_name_flags(&self.levels);
        let shrink_by_name = self.prealloc_failed
            || self.owned.by_name.capacity()
                > self.owned.by_name.len().saturating_mul(4).max(4_096);

        self.owned.synced_decls = self.total_decls;
        self.owned.synced_blocks = self.owned.inductive_block_count;
        self.owned.cached_well_known = well_known;
        self.owned.cached_type_anns = type_anns;
        self.owned.cached_wk_names_len = self.names.len();
        self.owned.freeze();

        if shrink_nodes {
            self.owned.owned_exprs_mut().nodes.shrink_to_fit();
        }
        if shrink_decls {
            self.owned.decls.shrink_to_fit();
            self.owned.decl_sort_arity.shrink_to_fit();
            self.owned.decl_prop_dom.shrink_to_fit();
        }
        if shrink_groups {
            self.owned.groups.shrink_to_fit();
        }
        if shrink_by_name {
            self.owned.by_name.shrink_to_fit();
        }
        if shrink_levels {
            self.levels.shrink_to_fit();
        }

        let cold = DirectCold {
            names: self.names,
            levels: self.levels,
            bignats: self.bignats,
            strings: self.strings,
            byte_arrays: self.byte_arrays,
            well_known,
            type_anns,
        };
        DirectProgram {
            owned: self.owned,
            cold,
            policy: self.policy,
            total_decls: self.total_decls,
            invalid_ind_block_err: self.invalid_ind_block_err,
            first_validation_err: self.first_validation_err,
            pending_high_roots: self.pending_high_roots,
            skipped_unsafe_axioms: self.skipped_unsafe_axioms,
            audit_extra: self.audit_extra,
            format_version: self.format_version,
        }
    }
}

/// Verify a `DirectProgram` decoded straight from NDJSON without `GlobalArena`.
pub fn check_direct_program(
    program: &DirectProgram,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: program.total_decls,
        ..CheckStats::default()
    };
    if program.policy != config.policy {
        return (
            KernelOutcome::Declined(format!(
                "DirectProgram policy mismatch: built with {:?}, checked with {:?}",
                program.policy, config.policy
            )),
            stats,
        );
    }
    let setup_start = Timer::now();
    if let Some(err) = program.invalid_ind_block_err {
        stats.dag_time = setup_start.elapsed();
        return (err.into_outcome(), stats);
    }

    let workers = resolve_threads(config.num_threads);
    let max_seq = program
        .first_validation_err
        .as_ref()
        .map_or(usize::MAX, |(seq, _)| *seq);
    if let Some((_, err)) = verify_pending_high_roots(program, max_seq, workers) {
        stats.dag_time = setup_start.elapsed();
        return (err.into_outcome(), stats);
    }
    if let Some((_, err)) = program.first_validation_err {
        stats.dag_time = setup_start.elapsed();
        return (err.into_outcome(), stats);
    }

    let view = program.view();
    stats.unsafe_skipped = view.unsafe_skipped;
    stats.trust_axioms = view.trust_axioms;
    stats.inductive_blocks = view.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    if config.verify_cache_rate != 0 && !crate::VERIFY_CACHES_COMPILED {
        return (
            KernelOutcome::Declined(crate::verify_cache::VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
            stats,
        );
    }
    let prim = Primitives::new_with_verify_rate(&view, config.verify_cache_rate);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> =
        run_program_phases(&view, &prim, &naturals, workers, config.session_budget_mib);

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = view.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        view.display_name(decline_name.0)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "native-io", panic = "unwind"))]
    #[test]
    fn direct_high_root_worker_panic_propagates_via_resume_unwind() {
        let res = std::panic::catch_unwind(|| {
            std::thread::scope(|scope| {
                let h1 = scope.spawn(|| Some((42usize, NameId::ANONYMOUS)));
                let h2 = scope.spawn(|| -> Option<(usize, NameId)> {
                    panic!("simulated high-root soundness shard panic");
                });
                let h3 = scope.spawn(|| None);
                join_high_root_workers(vec![h1, h2, h3])
            })
        });
        assert!(
            res.is_err(),
            "join_high_root_workers MUST propagate worker panics instead of swallowing them as None"
        );
    }

    #[test]
    fn direct_builder_inflated_hint_and_partial_prealloc_shrink_all_tables() {
        // 1. Inflated input hint (64 MiB) for a tiny 1-expr program must shrink ALL tables,
        // including `groups`, `uses`, `names`, `decls`, `by_name`, and `levels`.
        let mut b =
            DirectProgramBuilder::with_input_len(64 * 1024 * 1024, CheckPolicy::StrictArena);
        let n = b.intern_name_str(NameId::ANONYMOUS, "A").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n, &[], prop, false);
        let prog = b.finish();
        assert!(
            prog.owned.owned_exprs().nodes.capacity() <= 1024,
            "nodes capacity not shrunk: {}",
            prog.owned.owned_exprs().nodes.capacity()
        );
        assert!(
            prog.cold.names.capacity() <= 1024,
            "names.nodes capacity not shrunk: {}",
            prog.cold.names.capacity()
        );
        assert!(
            prog.cold.names.bytes_capacity() <= 1024,
            "names.bytes capacity not shrunk: {}",
            prog.cold.names.bytes_capacity()
        );
        assert!(
            prog.owned.decls.capacity() <= 1024,
            "decls capacity not shrunk: {}",
            prog.owned.decls.capacity()
        );
        assert!(
            prog.owned.groups.capacity() <= 1024,
            "groups capacity not shrunk: {}",
            prog.owned.groups.capacity()
        );
        assert!(
            prog.owned.by_name.capacity() <= 1024,
            "by_name capacity not shrunk: {}",
            prog.owned.by_name.capacity()
        );
        assert!(
            prog.cold.levels.capacity() <= 1024,
            "levels capacity not shrunk: {}",
            prog.cold.levels.capacity()
        );

        // 2. Even if `exprs` is small/not over-reserved while `groups` / `uses` / `names`
        // were over-reserved (simulating partial preallocation failure), `finish()` must
        // still shrink every over-reserved table.
        let mut b2 = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        b2.exprs.nodes.reserve(16_384);
        b2.owned.groups.reserve(16_384);
        b2.owned.decls.reserve(16_384);
        b2.owned.by_name.reserve(16_384);
        b2.names.reserve(16_384, 65_536);
        let n2 = b2.intern_name_str(NameId::ANONYMOUS, "B").unwrap();
        let prop2 = b2.push_sort(LevelId::ZERO).unwrap();
        b2.push_axiom(n2, &[], prop2, false);
        let prog2 = b2.finish();
        assert!(prog2.owned.owned_exprs().nodes.capacity() <= 1024);
        assert!(prog2.owned.groups.capacity() <= 1024);
        assert!(prog2.owned.decls.capacity() <= 1024);
        assert!(prog2.owned.by_name.capacity() <= 1024);
        assert!(prog2.cold.names.capacity() <= 1024);
        assert!(prog2.cold.names.bytes_capacity() <= 1024);
    }

    #[test]
    fn direct_builder_public_api_rejects_forged_and_oob_ids_without_panic() {
        let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let valid_name = b.intern_name_str(NameId::ANONYMOUS, "A").unwrap();
        let valid_expr = b.push_sort(LevelId::ZERO).unwrap();

        // 1. Forged 28-bit aliasing NameId (`1 << 28` masks to 0 = ANONYMOUS in SrcExpr!)
        let alias_name = NameId(1 << 28);
        let err_const = b
            .push_const(alias_name, &[])
            .expect_err("28-bit aliasing NameId must be rejected by push_const");
        assert_eq!(err_const.code, "INVALID_NAME");

        // 2. OOB NameId in intern_name_str / intern_name_num / intern_level(Param) / push_proj
        assert_eq!(
            b.intern_name_str(NameId(99), "x").unwrap_err().code,
            "INVALID_NAME"
        );
        assert_eq!(
            b.intern_name_num(NameId(99), 1).unwrap_err().code,
            "INVALID_NAME"
        );
        assert_eq!(
            b.intern_level(LevelNode::Param(NameId(99)))
                .unwrap_err()
                .code,
            "INVALID_NAME"
        );
        assert_eq!(
            b.push_proj(NameId(99), 0, valid_expr).unwrap_err().code,
            "INVALID_NAME"
        );

        // 3. OOB LevelId in intern_level / push_sort / push_const (even after a Param level)
        let u_param = b.intern_level(LevelNode::Param(valid_name)).unwrap();
        assert_eq!(
            b.intern_level(LevelNode::Succ(LevelId(99)))
                .unwrap_err()
                .code,
            "INVALID_LEVEL"
        );
        assert_eq!(
            b.intern_level(LevelNode::Max(LevelId::ZERO, LevelId(99)))
                .unwrap_err()
                .code,
            "INVALID_LEVEL"
        );
        assert_eq!(b.push_sort(LevelId(99)).unwrap_err().code, "INVALID_LEVEL");
        assert_eq!(
            b.push_const(valid_name, &[u_param, LevelId(99)])
                .unwrap_err()
                .code,
            "INVALID_LEVEL"
        );

        // 4. OOB ExprId in push_app_fast / push_app / push_lam / push_forall / push_let / push_proj / push_mdata
        assert_eq!(b.push_app_fast(0, 99), None);
        assert_eq!(b.push_app_fast(99, 0), None);
        assert_eq!(
            b.push_app(valid_expr, ExprId(99)).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_lam(valid_expr, ExprId(99)).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_forall(ExprId(99), valid_expr).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_let(valid_expr, valid_expr, ExprId(99))
                .unwrap_err()
                .code,
            "INVALID_EXPR"
        );
        assert_eq!(
            b.push_proj(valid_name, 0, ExprId(99)).unwrap_err().code,
            "INVALID_EXPR"
        );
        assert_eq!(b.push_mdata(ExprId(99)).unwrap_err().code, "INVALID_EXPR");

        // 5. Huge forged NameId in push_axiom must NOT allocate 16 GiB in by_name; must reject cleanly.
        b.push_axiom(NameId(u32::MAX - 1), &[], valid_expr, false);
        let prog = b.finish();
        let (outcome, _) = check_direct_program(&prog, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
            "expected INVALID_NAME for forged decl NameId, got {outcome:?}"
        );
    }

    #[test]
    fn direct_fast_push_and_max_loose_parity_low_and_high_use() {
        let mut fast = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let mut slow = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        for b in [&mut fast, &mut slow] {
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let n_f = b.intern_name_str(NameId::ANONYMOUS, "f").unwrap();
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let l_1 = b.intern_level(LevelNode::Succ(LevelId::ZERO)).unwrap();
            assert_eq!(n_f.0, 2);
            assert_eq!(l_u.0, 1);
            assert_eq!(l_1.0, 2);
        }

        // Push identical leaf expressions on both builders.
        let mut ids_fast = Vec::new();
        let mut ids_slow = Vec::new();
        for idx in [0u32, 1, 7, 13, 14, 25, 260] {
            ids_fast.push(fast.push_bvar(idx).unwrap().0);
            ids_slow.push(slow.push_bvar(idx).unwrap().0);
        }
        // Zero-level & 1-level constants (closed and open-level).
        let c0_f = fast.push_const_0_fast(2).unwrap();
        let c0_s = slow.push_const(NameId(2), &[]).unwrap().0;
        assert_eq!(c0_f, c0_s);
        let c1_open_f = fast.push_const_1_fast(2, 1).unwrap();
        let c1_open_s = slow.push_const(NameId(2), &[LevelId(1)]).unwrap().0;
        assert_eq!(c1_open_f, c1_open_s);
        let c1_closed_f = fast.push_const_1_fast(2, 2).unwrap();
        let c1_closed_s = slow.push_const(NameId(2), &[LevelId(2)]).unwrap().0;
        assert_eq!(c1_closed_f, c1_closed_s);

        // App / Lam / Forall combining low-use (<14) and high-use (>=14, saturated 255) children.
        for &(a, b) in &[
            (ids_fast[0], ids_fast[3]), // BVar(0), BVar(13) -> !HIGH_USE
            (ids_fast[3], ids_fast[4]), // BVar(13), BVar(14) -> HIGH_USE
            (ids_fast[1], ids_fast[5]), // BVar(1), BVar(25) -> HIGH_USE
            (ids_fast[2], ids_fast[6]), // BVar(7), BVar(260) -> saturated 255
            (c0_f, c1_open_f),          // closed + open levels
        ] {
            let af = fast.push_app_fast(a, b).unwrap();
            let as_ = slow.push_app(ExprId(a), ExprId(b)).unwrap().0;
            assert_eq!(af, as_);
            let lf = fast.push_lam_fast(a, af).unwrap();
            let ls = slow.push_lam(ExprId(a), ExprId(as_)).unwrap().0;
            assert_eq!(lf, ls);
            let pf = fast.push_forall_fast(b, lf).unwrap();
            let ps = slow.push_forall(ExprId(b), ExprId(ls)).unwrap().0;
            assert_eq!(pf, ps);
        }

        // OOB name/level on fast paths must cleanly return None without mutating state.
        assert_eq!(fast.push_const_0_fast(999), None);
        assert_eq!(fast.push_const_1_fast(2, 999), None);
        assert_eq!(fast.push_lam_fast(999, 0), None);
        assert_eq!(fast.push_forall_fast(0, 999), None);

        assert_eq!(fast.exprs.nodes, slow.exprs.nodes);
        assert_eq!(fast.exprs.uses_hi, slow.exprs.uses_hi);
    }

    #[test]
    fn issue391_p1_p2_direct_collect_axioms_includes_unsafe_and_audit_extract_fails_closed() {
        // 1. OleanLibrary mode must still report skipped `unsafe axiom`s in `collect_axioms()`,
        //    and MUST NOT misreport `unsafe opaque` or `unsafe def` as axioms.
        let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::OleanLibrary);
        let n_sorry = b.intern_name_str(NameId::ANONYMOUS, "sorryAx").unwrap();
        let n_p = b.intern_name_str(NameId::ANONYMOUS, "P").unwrap();
        let n_uop = b.intern_name_str(NameId::ANONYMOUS, "UnsafeOp").unwrap();
        let n_udef = b.intern_name_str(NameId::ANONYMOUS, "UnsafeDef").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n_p, &[], prop, false);
        b.push_axiom(n_sorry, &[], prop, true);
        b.push_opaque(n_uop, &[], prop, prop, true);
        b.push_def(
            n_udef,
            &[],
            prop,
            prop,
            crate::types::ReducibilityHints::Opaque,
            crate::types::DefinitionSafety::Unsafe,
        );
        let prog = b.finish();
        assert_eq!(
            prog.collect_axioms(),
            vec!["P".to_string(), "sorryAx".to_string()]
        );

        // 2. Deferred validation error must cause `with_audit_view` to fail closed.
        let mut bad = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_bad = bad.intern_name_str(NameId::ANONYMOUS, "BadUnsafe").unwrap();
        let prop2 = bad.push_sort(LevelId::ZERO).unwrap();
        bad.push_axiom(n_bad, &[], prop2, true); // records UNSAFE_AXIOM deferred error
        let bad_prog = bad.finish();
        let err = bad_prog
            .with_audit_view(|_| Ok(()))
            .expect_err("deferred validation error must fail closed in with_audit_view");
        assert_eq!(err.code, "UNSAFE_AXIOM");

        // 3. Deferred decline axiom must also fail closed in `with_audit_view`.
        let mut dec = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_lean = dec.intern_name_str(NameId::ANONYMOUS, "Lean").unwrap();
        let n_tc = dec.intern_name_str(n_lean, "trustCompiler").unwrap();
        let prop3 = dec.push_sort(LevelId::ZERO).unwrap();
        dec.push_axiom(n_tc, &[], prop3, false);
        let dec_prog = dec.finish();
        let err_dec = dec_prog
            .with_audit_view(|_| Ok(()))
            .expect_err("deferred decline axiom must fail closed in with_audit_view");
        assert_eq!(err_dec.code, "DECLINED");
    }

    #[test]
    fn v7_compute_no_forward_refs_and_app_writer_capacity_invariants() {
        // 1. Valid DAG program with only earlier constant references -> `no_forward_refs == Some(true)`.
        let mut ok = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_p = ok.intern_name_str(NameId::ANONYMOUS, "P").unwrap();
        let n_q = ok.intern_name_str(NameId::ANONYMOUS, "Q").unwrap();
        let prop = ok.push_sort(LevelId::ZERO).unwrap();
        ok.push_axiom(n_p, &[], prop, false);
        let c_p = ok.push_const(n_p, &[]).unwrap();
        ok.push_def(
            n_q,
            &[],
            prop,
            c_p,
            crate::types::ReducibilityHints::Opaque,
            crate::types::DefinitionSafety::Safe,
        );
        let ok_prog = ok.finish();
        assert_eq!(ok_prog.owned.no_forward_refs, Some(true));

        // 2. Forward reference (`Early` references `Late`) -> `no_forward_refs == Some(false)`.
        let mut fwd = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_early = fwd.intern_name_str(NameId::ANONYMOUS, "Early").unwrap();
        let n_late = fwd.intern_name_str(NameId::ANONYMOUS, "Late").unwrap();
        let prop_f = fwd.push_sort(LevelId::ZERO).unwrap();
        let c_late = fwd.push_const(n_late, &[]).unwrap();
        fwd.push_def(
            n_early,
            &[],
            prop_f,
            c_late,
            crate::types::ReducibilityHints::Opaque,
            crate::types::DefinitionSafety::Safe,
        );
        fwd.push_axiom(n_late, &[], prop_f, false);
        let fwd_prog = fwd.finish();
        assert_eq!(fwd_prog.owned.no_forward_refs, Some(false));

        // 3. Self reference (`SelfDef` references itself) -> `no_forward_refs == Some(false)`.
        let mut self_ref = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let n_self = self_ref
            .intern_name_str(NameId::ANONYMOUS, "SelfDef")
            .unwrap();
        let prop_s = self_ref.push_sort(LevelId::ZERO).unwrap();
        let c_self = self_ref.push_const(n_self, &[]).unwrap();
        self_ref.push_def(
            n_self,
            &[],
            prop_s,
            c_self,
            crate::types::ReducibilityHints::Opaque,
            crate::types::DefinitionSafety::Safe,
        );
        let self_prog = self_ref.finish();
        assert_eq!(self_prog.owned.no_forward_refs, Some(false));

        // 4. `DirectAppWriter` enforces `nodes.capacity() <= MAX_28BIT` across growth boundaries.
        let mut aw = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
        let b0 = aw.push_bvar(0).unwrap();
        let b40 = aw.push_bvar(40).unwrap();
        {
            let mut w = aw.app_writer().expect("app_writer available");
            for k in 0..512u32 {
                let prev = if k == 0 { b0.0 } else { k + 1 };
                assert!(w.push_checked(prev, b40.0));
            }
            assert_eq!(w.len(), 514);
        }
        assert!(aw.exprs.nodes.capacity() <= MAX_28BIT);

        // 5. `capped_app_growth_extra` never panics near `MAX_28BIT` (`MAX_28BIT - 1_024 < id < MAX_28BIT`),
        //    always returns `extra >= 1`, and strictly preserves `id + extra <= MAX_28BIT`.
        assert_eq!(capped_app_growth_extra(0), 1_024);
        assert_eq!(capped_app_growth_extra(512), 1_024);
        assert_eq!(capped_app_growth_extra(1_024), 1_024);
        assert_eq!(capped_app_growth_extra(8_192), 8_192);
        assert_eq!(capped_app_growth_extra(MAX_28BIT / 2), MAX_28BIT / 2);
        assert_eq!(capped_app_growth_extra(MAX_28BIT - 1_025), 1_025);
        assert_eq!(capped_app_growth_extra(MAX_28BIT - 1_024), 1_024);
        assert_eq!(capped_app_growth_extra(MAX_28BIT - 1_023), 1_023);
        assert_eq!(capped_app_growth_extra(MAX_28BIT - 1), 1);
        for id in (MAX_28BIT - 1_030)..MAX_28BIT {
            let extra = capped_app_growth_extra(id);
            assert_eq!(extra, MAX_28BIT - id);
            assert!(extra >= 1 && id + extra == MAX_28BIT);
        }
    }

    #[test]
    fn issue486_postorder_loose_bvar_diamond_linear_and_exact() {
        // Build adversarial binder-diamond DAG where top-down `(e, depth)` caching would
        // re-expand shared subgraphs at decreasing depths:
        //   X_0 = BVar(61)
        //   X_{i+1} = App(Lam(Prop, X_i), X_i)
        // Wrapped in 62 Pis -> closed (false); wrapped in 61 Pis -> loose (true).
        for &n in &[64usize, 256usize] {
            let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
            let prop = b.push_sort(LevelId::ZERO).unwrap();
            let mut cur = b.push_bvar(61).unwrap();
            for _ in 0..n {
                let lam = b.push_lam(prop, cur).unwrap();
                cur = b.push_app(lam, cur).unwrap();
            }
            let mut closed = cur;
            for _ in 0..62 {
                closed = b.push_forall(prop, closed).unwrap();
            }
            let mut loose = cur;
            for _ in 0..61 {
                loose = b.push_forall(prop, loose).unwrap();
            }
            // Also verify `Let` binder semantics (ty/val not shifted, body shifted by 1) and
            // `BVar(u32::MAX)` (must not overflow `u64::from(i) + 1`).
            let bmax = b.push_bvar(u32::MAX).unwrap();
            let let_closed = b.push_let(prop, prop, closed).unwrap();
            let let_loose_val = b.push_let(prop, loose, prop).unwrap();
            let let_bmax = b.push_let(prop, prop, bmax).unwrap();

            let prog = b.finish();
            let store = prog.owned.owned_exprs();
            let mut stack = Vec::new();
            let mut dm_cache: Box<[u64; 1 << 14]> = vec![u64::MAX; 1 << 14]
                .into_boxed_slice()
                .try_into()
                .unwrap();
            let mut memo = FxHashMap::default();
            assert!(!src_expr_has_loose_bvar_exact_with_scratch(
                &store.nodes,
                &store.lets,
                &store.uses_hi,
                closed.0,
                &mut stack,
                &mut dm_cache,
                &mut memo,
            ));
            assert!(src_expr_has_loose_bvar_exact_with_scratch(
                &store.nodes,
                &store.lets,
                &store.uses_hi,
                loose.0,
                &mut stack,
                &mut dm_cache,
                &mut memo,
            ));
            assert!(!src_expr_has_loose_bvar_exact_with_scratch(
                &store.nodes,
                &store.lets,
                &store.uses_hi,
                let_closed.0,
                &mut stack,
                &mut dm_cache,
                &mut memo,
            ));
            assert!(src_expr_has_loose_bvar_exact_with_scratch(
                &store.nodes,
                &store.lets,
                &store.uses_hi,
                let_loose_val.0,
                &mut stack,
                &mut dm_cache,
                &mut memo,
            ));
            assert!(src_expr_has_loose_bvar_postorder(
                &store.nodes,
                &store.lets,
                &store.uses_hi,
                let_bmax.0,
                &mut memo,
            ));
            // Verify post-order visited each reachable overflow node at most once.
            assert!(memo.len() <= 2 * n + 100);
        }
    }

    #[test]
    fn failed_decl_and_inductive_validation_never_leaves_dangling_by_name() {
        let assert_by_name_consistent = |prog: &DirectProgram| {
            let n_decls = prog.owned.decls.len() as u32;
            let n_partials = prog.owned.compiler_partials.len() as u32;
            for (name_id, &enc) in prog.owned.by_name.iter().enumerate() {
                if enc == u32::MAX || enc == SKIPPED_UNSAFE || enc == SKIPPED_PARTIAL {
                    continue;
                }
                if (enc & PARTIAL_BIT) != 0 {
                    let pidx = enc & !PARTIAL_BIT;
                    assert!(
                        pidx < n_partials,
                        "dangling partial index {pidx} >= {n_partials} for name {name_id}"
                    );
                } else {
                    assert!(
                        enc < n_decls,
                        "dangling decl index {enc} >= {n_decls} for name {name_id}"
                    );
                }
            }
        };

        // 1. Inductive block whose constructor fails validation (issue #563):
        //    must roll back all block registrations/entries and never panic in `finish()`.
        {
            let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let n_ind = b.intern_name_str(NameId::ANONYMOUS, "BadInd").unwrap();
            let n_mk = b.intern_name_str(n_ind, "mk").unwrap();
            let n_rec = b.intern_name_str(n_ind, "rec").unwrap();
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let e_prop = b.push_sort(LevelId::ZERO).unwrap();
            let e_sort_u = b.push_sort(l_u).unwrap();
            let e_ind = b.push_const(n_ind, &[]).unwrap();
            let e_ctor_ty = b.push_forall(e_sort_u, e_ind).unwrap();

            b.push_inductive_block(
                vec![InductiveInfo {
                    name: n_ind,
                    level_params: Box::new([]),
                    ty: e_prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n_ind]),
                    ctors: Box::new([n_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: n_mk,
                    level_params: Box::new([]),
                    ty: e_ctor_ty,
                    indep_ind: n_ind,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: n_rec,
                    level_params: Box::new([]),
                    ty: e_prop,
                    all: Box::new([n_ind]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let prog = b.finish();
            assert_by_name_consistent(&prog);
            assert!(prog.owned.decls.is_empty());
            assert!(prog.owned.inds.is_empty());
            assert!(prog.owned.ctors.is_empty());
            assert!(prog.owned.recs.is_empty());
            assert!(prog.owned.groups.is_empty());
            let (out, _) = super::check_direct_program(&prog, CheckConfig::default());
            match out {
                KernelOutcome::Rejected(err) => assert_eq!(err.code, "UNDECLARED_LEVEL_PARAM"),
                other => panic!("expected UNDECLARED_LEVEL_PARAM rejection, got {other:?}"),
            }
        }

        // 2. Single-decl validation failures (Axiom, Def, compiler-partial Def, Thm,
        //    Opaque, Quot) must leave zero dangling `by_name` entries and preserve `DUP_DECL`
        //    precedence over `UNDECLARED_LEVEL_PARAM`.
        let kinds = ["axiom", "def", "partial_def", "thm", "opaque", "quot"];
        for kind in kinds {
            let policy = if kind == "partial_def" {
                CheckPolicy::OleanLibrary
            } else {
                CheckPolicy::StrictArena
            };
            let mut b = DirectProgramBuilder::with_input_len(0, policy);
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let n_good = b.intern_name_str(NameId::ANONYMOUS, "Good").unwrap();
            let n_bad = if kind == "partial_def" {
                b.intern_name_str(NameId::ANONYMOUS, "_unsafe_rec").unwrap()
            } else {
                b.intern_name_str(NameId::ANONYMOUS, "Bad").unwrap()
            };
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let e_prop = b.push_sort(LevelId::ZERO).unwrap();
            let e_bad = b.push_sort(l_u).unwrap();
            b.push_axiom(n_good, &[], e_prop, false);
            match kind {
                "axiom" => b.push_axiom(n_bad, &[], e_bad, false),
                "def" => b.push_def(
                    n_bad,
                    &[],
                    e_bad,
                    e_prop,
                    ReducibilityHints::Opaque,
                    DefinitionSafety::Safe,
                ),
                "partial_def" => b.push_def(
                    n_bad,
                    &[],
                    e_bad,
                    e_prop,
                    ReducibilityHints::Opaque,
                    DefinitionSafety::Partial,
                ),
                "thm" => b.push_thm(n_bad, &[], e_bad, e_prop),
                "opaque" => b.push_opaque(n_bad, &[], e_bad, e_prop, false),
                "quot" => b.push_quot(n_bad, &[], e_bad, QuotKind::Type),
                _ => unreachable!(),
            }
            let prog = b.finish();
            assert_by_name_consistent(&prog);
            assert_eq!(
                prog.owned.by_name[n_bad.0 as usize],
                u32::MAX,
                "kind={kind}"
            );
            let (out, _) = super::check_direct_program(
                &prog,
                CheckConfig {
                    policy,
                    ..CheckConfig::default()
                },
            );
            match out {
                KernelOutcome::Rejected(err) => {
                    assert_eq!(err.code, "UNDECLARED_LEVEL_PARAM", "kind={kind}");
                }
                other => panic!("kind={kind}: expected UNDECLARED_LEVEL_PARAM, got {other:?}"),
            }
        }

        // 3. Error precedence: duplicate name with unbound level param still reports DUP_DECL.
        {
            let mut b = DirectProgramBuilder::with_input_len(0, CheckPolicy::StrictArena);
            let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
            let n_dup = b.intern_name_str(NameId::ANONYMOUS, "Dup").unwrap();
            let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
            let e_prop = b.push_sort(LevelId::ZERO).unwrap();
            let e_bad = b.push_sort(l_u).unwrap();
            b.push_axiom(n_dup, &[], e_prop, false);
            b.push_axiom(n_dup, &[], e_bad, false);
            let prog = b.finish();
            assert_by_name_consistent(&prog);
            let (out, _) = super::check_direct_program(&prog, CheckConfig::default());
            match out {
                KernelOutcome::Rejected(err) => assert_eq!(err.code, "DUP_DECL"),
                other => panic!("expected DUP_DECL, got {other:?}"),
            }
        }
    }
}
