//! Static metadata classifiers for definitions, inductive types, constructors, recursors,
//! `Sort` return arities, universe-invariant `Prop` argument masks, and non-proof fields.

use super::expr::{
    List, Lists, Name, SrcNode, BVAR_MASK, E, OPEN_LEVELS, PARTIAL_BIT, TAG_APP, TAG_BVAR,
    TAG_CONST, TAG_LAM, TAG_PI, TAG_PROJ, TAG_SORT,
};
use crate::types::{ind_flags, LevelNode, NameId, QuotKind};

/// Pre-classified single-step `delta()` fast-path template for `DeclKind::Def`, computed
/// once at `OwnedProgram` / `DirectProgramBuilder` build time so `delta()` skips `root()`,
/// `TAG_LAM` peeling, `Binding` / `Heap::eids` allocation, and `ValueCache` pollution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DefFast {
    /// - Bits `30..32`: kind (`0 = None`, `1 = Proj1`, `2 = RetArg`, `3 = BinderFree`)
    /// - Bit `29`: `open_levels` (`uses[body_e] & OPEN_LEVELS != 0` for fast kinds)
    /// - Bits `16..29`: `arity` (`0..=8191`, number of leading `TAG_LAM`s)
    /// - Bits `0..16`: `arg_idx` (argument index `0..arity` for `Proj1`/`RetArg`)
    meta: u32,
    /// `proj_idx` into `projs` for `Proj1`, or `body_e: E` for `BinderFree`.
    payload: u32,
}

const _: () = assert!(std::mem::size_of::<DefFast>() == 8);

impl DefFast {
    pub(crate) const NONE: Self = Self {
        meta: 0,
        payload: 0,
    };
    pub(crate) const KIND_NONE: u32 = 0;
    pub(crate) const KIND_PROJ1: u32 = 1;
    pub(crate) const KIND_RET_ARG: u32 = 2;
    pub(crate) const KIND_BINDER_FREE: u32 = 3;
    const OPEN_BIT: u32 = 1 << 29;

    #[inline(always)]
    pub(crate) const fn kind(self) -> u32 {
        self.meta >> 30
    }

    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    #[inline(always)]
    pub(crate) const fn open_levels(self) -> bool {
        (self.meta & Self::OPEN_BIT) != 0
    }

    #[inline(always)]
    pub(crate) const fn arity(self) -> usize {
        ((self.meta >> 16) & 0x1fff) as usize
    }

    #[inline(always)]
    pub(crate) const fn arg_idx(self) -> usize {
        (self.meta & 0xffff) as usize
    }

    #[inline(always)]
    pub(crate) const fn payload(self) -> u32 {
        self.payload
    }

    #[inline]
    const fn proj1(arity: u16, arg_idx: u16, proj_idx: u32) -> Self {
        Self {
            meta: (Self::KIND_PROJ1 << 30) | ((arity as u32) << 16) | (arg_idx as u32),
            payload: proj_idx,
        }
    }

    #[inline]
    const fn ret_arg(arity: u16, arg_idx: u16) -> Self {
        Self {
            meta: (Self::KIND_RET_ARG << 30) | ((arity as u32) << 16) | (arg_idx as u32),
            payload: 0,
        }
    }

    #[inline]
    const fn binder_free(arity: u16, body: E, open_levels: bool) -> Self {
        let open = if open_levels { Self::OPEN_BIT } else { 0 };
        Self {
            meta: (Self::KIND_BINDER_FREE << 30) | open | ((arity as u32) << 16),
            payload: body,
        }
    }
}

pub(crate) fn is_def_body_binder_free(
    nodes: &[SrcNode],
    e: E,
    arity: usize,
    depth: u8,
    fuel: &mut u8,
) -> bool {
    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;
    let Some(&node) = nodes.get(e as usize) else {
        return false;
    };
    if (node.uses & BVAR_MASK) == 0 {
        return true;
    }
    match node.tag() {
        TAG_BVAR => (node.b() as usize) < arity,
        TAG_PROJ => depth > 0 && is_def_body_binder_free(nodes, node.b(), arity, depth - 1, fuel),
        TAG_APP => {
            if depth == 0 {
                return false;
            }
            let mut cur = node;
            loop {
                if !is_def_body_binder_free(nodes, cur.b(), arity, depth - 1, fuel) {
                    return false;
                }
                let next_e = cur.a();
                let Some(&next) = nodes.get(next_e as usize) else {
                    return false;
                };
                if (next.uses & BVAR_MASK) == 0 {
                    return true;
                }
                if next.tag() == TAG_APP {
                    if *fuel == 0 {
                        return false;
                    }
                    *fuel -= 1;
                    cur = next;
                    continue;
                }
                return is_def_body_binder_free(nodes, next_e, arity, depth - 1, fuel);
            }
        }
        _ => false,
    }
}

/// Classify a `Def` RHS once at build time into a zero-overhead `DefFast` template.
pub(crate) fn classify_def_fast(nodes: &[SrcNode], rhs: E) -> DefFast {
    const MAX_ARITY: usize = 8191;
    let mut body_e = rhs;
    let mut arity = 0usize;
    while arity < MAX_ARITY {
        let Some(&node) = nodes.get(body_e as usize) else {
            return DefFast::NONE;
        };
        if node.tag() != TAG_LAM {
            break;
        }
        body_e = node.b();
        arity += 1;
    }
    if arity == 0 {
        return DefFast::NONE;
    }
    let Some(&node) = nodes.get(body_e as usize) else {
        return DefFast::NONE;
    };
    if node.tag() == TAG_BVAR {
        let idx = node.b() as usize;
        if idx < arity {
            return DefFast::ret_arg(arity as u16, (arity - 1 - idx) as u16);
        }
        return DefFast::NONE;
    }
    if node.tag() == TAG_PROJ {
        if let Some(&inner) = nodes.get(node.b() as usize) {
            if inner.tag() == TAG_BVAR {
                let idx = inner.b() as usize;
                if idx < arity {
                    return DefFast::proj1(arity as u16, (arity - 1 - idx) as u16, node.a());
                }
            }
        }
    }
    let open_levels = (node.uses & OPEN_LEVELS) != 0;
    let mut fuel = 32u8;
    if is_def_body_binder_free(nodes, body_e, arity, 10, &mut fuel) {
        return DefFast::binder_free(arity as u16, body_e, open_levels);
    }
    DefFast::NONE
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum DeclKind {
    Axiom,
    Def { rhs: E, height: u32, fast: DefFast },
    Thm(E),
    Opaque(E),
    Quot(QuotKind),
    Ind(u32),
    Ctor(u32),
    Rec(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DeclEntry {
    pub(crate) name: Name,
    pub(crate) params: List,
    pub(crate) ty: E,
    pub(crate) kind: DeclKind,
    pub(crate) group: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct IndEntry {
    pub(crate) params: u32,
    pub(crate) indices: u32,
    pub(crate) nested: u32,
    pub(crate) rec: bool,
    pub(crate) reflexive: bool,
    /// Explicit Lean `v4.38` (`lean4export 3.2.0`) inductive flags bitmask (`ind_flags::*`).
    pub(crate) v320_flags: u8,
    /// True iff `ty` is syntactically `∀ (params + indices binders), Sort(0)`.
    pub(crate) returns_prop: bool,
    /// True iff `ty` is syntactically `∀ (params + indices binders), Sort(l)` with `l` syntactically non-zero.
    pub(crate) returns_type: bool,
    /// Bit `i` (`i < 64`) is set for single-constructor structures iff field `i`'s type
    /// syntactically ends in a WHNF-rigid non-`Pi` type (`Sort(_)` or fully-applied `Ind` with
    /// `returns_type`), guaranteeing `Proj(ind, i, _)` and any application of it is never a proof.
    pub(crate) not_proof_fields: u64,
    pub(crate) ctors: Box<[Name]>,
    pub(crate) all: Box<[Name]>,
}

impl IndEntry {
    #[inline(always)]
    pub(crate) fn has_explicit_v320(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_EXPLICIT_V320) != 0
    }

    #[inline(always)]
    pub(crate) fn is_impredicative(&self) -> bool {
        (self.v320_flags & ind_flags::IS_IMPREDICATIVE) != 0
    }

    #[inline(always)]
    pub(crate) fn is_k(&self) -> bool {
        (self.v320_flags & ind_flags::IS_K) != 0
    }

    #[inline(always)]
    pub(crate) fn has_projections(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_PROJECTIONS) != 0
    }

    #[inline(always)]
    pub(crate) fn has_eta(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_ETA) != 0
    }

    #[inline(always)]
    pub(crate) fn has_large_elim(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_LARGE_ELIM) != 0
    }
}

const LEVEL_WALK_FAST_LIMIT: u32 = 32;
// Memo encoding for depth-bounded level DAG predicates:
// - `0`: proven `false` (independent of depth)
// - `1`: proven `true` (independent of depth)
// - `2 + d`: truncated at depth `>= d` (so any visit at `depth >= d` returns `false`)
const LEVEL_MEMO_FALSE: u8 = 0;
const LEVEL_MEMO_TRUE: u8 = 1;
const LEVEL_MEMO_CUT_BASE: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelPredRes {
    Exact(bool),
    DepthCut,
}

fn level_is_always_zero_walk(
    levels: &[LevelNode],
    l: u32,
    depth: usize,
    steps: &mut u32,
    memo: &mut Option<rustc_hash::FxHashMap<u32, u8>>,
) -> LevelPredRes {
    if depth > 64 {
        return LevelPredRes::DepthCut;
    }
    if let Some(m) = memo.as_ref() {
        if let Some(&tag) = m.get(&l) {
            if tag == LEVEL_MEMO_TRUE {
                return LevelPredRes::Exact(true);
            }
            if tag == LEVEL_MEMO_FALSE {
                return LevelPredRes::Exact(false);
            }
            if depth >= (tag - LEVEL_MEMO_CUT_BASE) as usize {
                return LevelPredRes::DepthCut;
            }
        }
    }
    *steps = steps.saturating_add(1);
    if *steps > LEVEL_WALK_FAST_LIMIT && memo.is_none() {
        *memo = Some(rustc_hash::FxHashMap::default());
    }
    let res = match levels.get(l as usize).copied() {
        Some(LevelNode::Zero) => LevelPredRes::Exact(true),
        Some(LevelNode::Max(a, b)) => {
            if a.0 == b.0 {
                level_is_always_zero_walk(levels, a.0, depth + 1, steps, memo)
            } else {
                match level_is_always_zero_walk(levels, a.0, depth + 1, steps, memo) {
                    LevelPredRes::Exact(true) => {
                        level_is_always_zero_walk(levels, b.0, depth + 1, steps, memo)
                    }
                    LevelPredRes::Exact(false) => LevelPredRes::Exact(false),
                    LevelPredRes::DepthCut => LevelPredRes::DepthCut,
                }
            }
        }
        Some(LevelNode::IMax(_, b)) => {
            level_is_always_zero_walk(levels, b.0, depth + 1, steps, memo)
        }
        Some(LevelNode::Succ(_) | LevelNode::Param(_)) | None => LevelPredRes::Exact(false),
    };
    if let Some(m) = memo.as_mut() {
        match res {
            LevelPredRes::Exact(true) => {
                m.insert(l, LEVEL_MEMO_TRUE);
            }
            LevelPredRes::Exact(false) => {
                m.insert(l, LEVEL_MEMO_FALSE);
            }
            LevelPredRes::DepthCut => {
                let tag = LEVEL_MEMO_CUT_BASE + (depth as u8);
                m.entry(l)
                    .and_modify(|e| {
                        if *e >= LEVEL_MEMO_CUT_BASE && tag < *e {
                            *e = tag;
                        }
                    })
                    .or_insert(tag);
            }
        }
    }
    res
}

pub(crate) fn level_is_always_zero(levels: &[LevelNode], l: u32, depth: usize) -> bool {
    let mut steps = 0u32;
    let mut memo = None;
    matches!(
        level_is_always_zero_walk(levels, l, depth, &mut steps, &mut memo),
        LevelPredRes::Exact(true)
    )
}

fn level_inst_is_always_zero_walk(
    levels: &[LevelNode],
    l: u32,
    params: &[u32],
    args: &[u32],
    depth: usize,
    steps: &mut u32,
    memo: &mut Option<rustc_hash::FxHashMap<u32, u8>>,
) -> LevelPredRes {
    if depth > 64 {
        return LevelPredRes::DepthCut;
    }
    if let Some(m) = memo.as_ref() {
        if let Some(&tag) = m.get(&l) {
            if tag == LEVEL_MEMO_TRUE {
                return LevelPredRes::Exact(true);
            }
            if tag == LEVEL_MEMO_FALSE {
                return LevelPredRes::Exact(false);
            }
            if depth >= (tag - LEVEL_MEMO_CUT_BASE) as usize {
                return LevelPredRes::DepthCut;
            }
        }
    }
    *steps = steps.saturating_add(1);
    if *steps > LEVEL_WALK_FAST_LIMIT && memo.is_none() {
        *memo = Some(rustc_hash::FxHashMap::default());
    }
    let res = match levels.get(l as usize).copied() {
        Some(LevelNode::Zero) => LevelPredRes::Exact(true),
        Some(LevelNode::Max(a, b)) => {
            if a.0 == b.0 {
                level_inst_is_always_zero_walk(levels, a.0, params, args, depth + 1, steps, memo)
            } else {
                match level_inst_is_always_zero_walk(
                    levels,
                    a.0,
                    params,
                    args,
                    depth + 1,
                    steps,
                    memo,
                ) {
                    LevelPredRes::Exact(true) => level_inst_is_always_zero_walk(
                        levels,
                        b.0,
                        params,
                        args,
                        depth + 1,
                        steps,
                        memo,
                    ),
                    LevelPredRes::Exact(false) => LevelPredRes::Exact(false),
                    LevelPredRes::DepthCut => LevelPredRes::DepthCut,
                }
            }
        }
        Some(LevelNode::IMax(_, b)) => {
            level_inst_is_always_zero_walk(levels, b.0, params, args, depth + 1, steps, memo)
        }
        Some(LevelNode::Param(p)) => {
            let zero = params
                .iter()
                .position(|&q| q == p.0)
                .and_then(|pos| args.get(pos).copied())
                .is_some_and(|arg_l| level_is_always_zero(levels, arg_l, 0));
            LevelPredRes::Exact(zero)
        }
        Some(LevelNode::Succ(_)) | None => LevelPredRes::Exact(false),
    };
    if let Some(m) = memo.as_mut() {
        match res {
            LevelPredRes::Exact(true) => {
                m.insert(l, LEVEL_MEMO_TRUE);
            }
            LevelPredRes::Exact(false) => {
                m.insert(l, LEVEL_MEMO_FALSE);
            }
            LevelPredRes::DepthCut => {
                let tag = LEVEL_MEMO_CUT_BASE + (depth as u8);
                m.entry(l)
                    .and_modify(|e| {
                        if *e >= LEVEL_MEMO_CUT_BASE && tag < *e {
                            *e = tag;
                        }
                    })
                    .or_insert(tag);
            }
        }
    }
    res
}

pub(super) fn level_inst_is_always_zero(
    levels: &[LevelNode],
    l: u32,
    params: &[u32],
    args: &[u32],
    depth: usize,
) -> bool {
    let mut steps = 0u32;
    let mut memo = None;
    matches!(
        level_inst_is_always_zero_walk(levels, l, params, args, depth, &mut steps, &mut memo),
        LevelPredRes::Exact(true)
    )
}

fn level_syntactically_nonzero_walk(
    levels: &[LevelNode],
    l: u32,
    depth: usize,
    steps: &mut u32,
    memo: &mut Option<rustc_hash::FxHashMap<u32, u8>>,
) -> LevelPredRes {
    if depth > 64 {
        return LevelPredRes::DepthCut;
    }
    if let Some(m) = memo.as_ref() {
        if let Some(&tag) = m.get(&l) {
            if tag == LEVEL_MEMO_TRUE {
                return LevelPredRes::Exact(true);
            }
            if tag == LEVEL_MEMO_FALSE {
                return LevelPredRes::Exact(false);
            }
            if depth >= (tag - LEVEL_MEMO_CUT_BASE) as usize {
                return LevelPredRes::DepthCut;
            }
        }
    }
    *steps = steps.saturating_add(1);
    if *steps > LEVEL_WALK_FAST_LIMIT && memo.is_none() {
        *memo = Some(rustc_hash::FxHashMap::default());
    }
    let res = match levels.get(l as usize).copied() {
        Some(LevelNode::Succ(_)) => LevelPredRes::Exact(true),
        Some(LevelNode::Max(a, b)) => {
            if a.0 == b.0 {
                level_syntactically_nonzero_walk(levels, a.0, depth + 1, steps, memo)
            } else {
                match level_syntactically_nonzero_walk(levels, a.0, depth + 1, steps, memo) {
                    LevelPredRes::Exact(true) => LevelPredRes::Exact(true),
                    LevelPredRes::Exact(false) => {
                        level_syntactically_nonzero_walk(levels, b.0, depth + 1, steps, memo)
                    }
                    LevelPredRes::DepthCut => {
                        match level_syntactically_nonzero_walk(levels, b.0, depth + 1, steps, memo)
                        {
                            LevelPredRes::Exact(true) => LevelPredRes::Exact(true),
                            LevelPredRes::Exact(false) | LevelPredRes::DepthCut => {
                                LevelPredRes::DepthCut
                            }
                        }
                    }
                }
            }
        }
        Some(LevelNode::IMax(_, b)) => {
            level_syntactically_nonzero_walk(levels, b.0, depth + 1, steps, memo)
        }
        Some(LevelNode::Zero | LevelNode::Param(_)) | None => LevelPredRes::Exact(false),
    };
    if let Some(m) = memo.as_mut() {
        match res {
            LevelPredRes::Exact(true) => {
                m.insert(l, LEVEL_MEMO_TRUE);
            }
            LevelPredRes::Exact(false) => {
                m.insert(l, LEVEL_MEMO_FALSE);
            }
            LevelPredRes::DepthCut => {
                let tag = LEVEL_MEMO_CUT_BASE + (depth as u8);
                m.entry(l)
                    .and_modify(|e| {
                        if *e >= LEVEL_MEMO_CUT_BASE && tag < *e {
                            *e = tag;
                        }
                    })
                    .or_insert(tag);
            }
        }
    }
    res
}

pub(crate) fn level_syntactically_nonzero(levels: &[LevelNode], l: u32, depth: usize) -> bool {
    let mut steps = 0u32;
    let mut memo = None;
    matches!(
        level_syntactically_nonzero_walk(levels, l, depth, &mut steps, &mut memo),
        LevelPredRes::Exact(true)
    )
}

/// Classify whether an inductive family type `ty` syntactically ends in `Sort(0)` (`returns_prop`)
/// or a syntactically non-zero `Sort(l)` (`returns_type`) after peeling exact `expected_pis`
/// (`num_params + num_indices`) `Pi` binders. Conservative: returns `(false, false)` otherwise.
pub(crate) fn classify_ind_sort(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    mut e: E,
    expected_pis: u32,
) -> (bool, bool) {
    let mut n_pis = 0u32;
    while n_pis < expected_pis {
        let Some(&node) = nodes.get(e as usize) else {
            return (false, false);
        };
        if node.tag() != TAG_PI {
            return (false, false);
        }
        e = node.b();
        n_pis += 1;
    }
    let Some(&node) = nodes.get(e as usize) else {
        return (false, false);
    };
    if node.tag() != TAG_SORT {
        return (false, false);
    }
    let lvl = node.b();
    let returns_prop = matches!(levels.get(lvl as usize), Some(LevelNode::Zero));
    let returns_type = !returns_prop && level_syntactically_nonzero(levels, lvl, 0);
    (returns_prop, returns_type)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CtorEntry {
    pub(crate) induct: Name,
    pub(crate) idx: u32,
    pub(crate) params: u32,
    pub(crate) fields: u32,
}

/// 2-byte per-`Name` declaration class & fast-path flags for O(1) L1-cache dispatch in
/// `delta_height`, `structure`, `proof_argument`, `reduce_app`, `infer_app`, and `compare`.
pub(crate) const NAME_FLAG_DEF: u16 = 1 << 0;
pub(crate) const NAME_FLAG_THM: u16 = 1 << 1;
pub(crate) const NAME_FLAG_IND: u16 = 1 << 2;
pub(crate) const NAME_FLAG_CTOR: u16 = 1 << 3;
pub(crate) const NAME_FLAG_REC: u16 = 1 << 4;
pub(crate) const NAME_FLAG_QUOT_ELIM: u16 = 1 << 5;
pub(crate) const NAME_FLAG_HAS_PROP_DOM: u16 = 1 << 6;
/// Set on `DeclKind::Def` whose body (after peeling leading `Lam` and `App` spines)
/// has a `DeclKind::Ctor` head, gating `reduce.rs::try_lazy_proj_def_chain` in O(1).
pub(crate) const NAME_FLAG_CTOR_DEF: u16 = 1 << 7;
/// Set on `DeclKind::Ctor` whose inductive family syntactically returns a nonzero `Sort` (`returns_type`).
pub(crate) const NAME_FLAG_TYPE_CTOR: u16 = 1 << 8;
/// Set on `DeclKind::Ctor` whose inductive family is an eta-eligible single-ctor structure.
pub(crate) const NAME_FLAG_STRUCT_CTOR: u16 = 1 << 9;
/// Set on `DeclKind::Rec` whose first rule's inductive family syntactically returns a nonzero `Sort`.
pub(crate) const NAME_FLAG_REC_TYPE_FAM: u16 = 1 << 10;
/// Set on declarations whose well-typed applications are guaranteed never to be proofs (`: Prop`):
/// `Ind`, `TYPE_CTOR`, `Quot::Type`, and `Def`/`Axiom`/`Opaque` whose type syntactically ends
/// (after peeling `Pi`s) in `Sort(_)` or a fully-applied `Ind` with `returns_type`.
pub(crate) const NAME_FLAG_NOT_PROOF: u16 = 1 << 11;
/// Set on declarations whose fully-applied or partially-applied type syntactically returns
/// a nonzero `Sort` (`Sort(>=1)`): `DeclKind::Ind` with `returns_type`, and `Def`/`Axiom`/`Opaque`
/// whose `decl_sort_arity` carries `SORT_ARITY_TYPE_BIT` (never `Prop`, never universe-polymorphic).
pub(crate) const NAME_FLAG_TYPE_IND: u16 = 1 << 12;
/// Set on `DeclKind::Def` whose body peels `1..=32` `Lam`s to an `App` spine headed by a
/// `DeclKind::Rec` (directly or via 1-hop `casesOn` wrapper), gating `CasesVm` in O(1).
pub(crate) const NAME_FLAG_CASES_CANDIDATE: u16 = 1 << 13;
/// Set on `DeclKind::Def` with `>= 1` leading `Lam`s whose peeled body either ignores all
/// parameters (`uses & BVAR_MASK == 0`, constant function) or returns a single parameter
/// directly (`TAG_BVAR`, e.g. `id`/`outParam`/`Function.const`), so `can_speculate_app_from`
/// unfolds in O(1) instead of speculating on unread arguments.
pub(crate) const NAME_FLAG_DEF_TRIVIAL: u16 = 1 << 14;
/// Set on `DeclKind::Def` classified as `DefFast::KIND_PROJ1 | DefFast::KIND_RET_ARG`,
/// gating `reduce_accel.rs::peel_fast_proj_def` in O(1) without loading `by_name`/`decls`.
pub(crate) const NAME_FLAG_FAST_PROJ: u16 = 1 << 15;

/// Encoded per-declaration syntactic sort return classification (`OwnedProgram::decl_sort_arity`):
/// - `SORT_ARITY_NONE` (`0xFF`): unknown / universe-polymorphic / `>= 127` binders / `Thm` / `Ctor` / `Rec`
/// - `0..=126`: `d.ty` is syntactically `Π x_0 .. x_{k-1}, Sort(0)` (universe-invariant `Prop`)
/// - `SORT_ARITY_TYPE_BIT | k` (`k <= 126`): `d.ty` is syntactically `Π x_0 .. x_{k-1}, Sort(l)` with `l > 0`
pub(crate) const SORT_ARITY_NONE: u8 = u8::MAX;
pub(crate) const SORT_ARITY_TYPE_BIT: u8 = 0x80;
pub(crate) const SORT_ARITY_MASK: u8 = 0x7F;

pub(crate) fn classify_decl_sort_arity(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    ty: E,
    kind: DeclKind,
) -> u8 {
    if matches!(
        kind,
        DeclKind::Thm(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
    ) {
        return SORT_ARITY_NONE;
    }
    let mut e = ty;
    let mut n_pis = 0u8;
    loop {
        let Some(&node) = nodes.get(e as usize) else {
            return SORT_ARITY_NONE;
        };
        if node.tag() == TAG_PI {
            if n_pis >= 126 {
                return SORT_ARITY_NONE;
            }
            e = node.b();
            n_pis += 1;
        } else {
            break;
        }
    }
    let Some(&node) = nodes.get(e as usize) else {
        return SORT_ARITY_NONE;
    };
    if node.tag() != TAG_SORT {
        return SORT_ARITY_NONE;
    }
    let lvl = node.b();
    if level_is_always_zero(levels, lvl, 0) {
        n_pis
    } else if level_syntactically_nonzero(levels, lvl, 0) {
        SORT_ARITY_TYPE_BIT | n_pis
    } else {
        SORT_ARITY_NONE
    }
}

/// If `e` is syntactically a type `Π x_0 .. x_{k-1}, Sort(0)` (modulo certified reducible
/// `DefFast::KIND_RET_ARG` identity wrappers like `autoParam`/`optParam`/`outParam`),
/// return `k` (`0..=126`); otherwise return `SORT_ARITY_NONE`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pi_sort0_arity(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    lists: &Lists,
    decl_lists: &Lists,
    decls: &[DeclEntry],
    by_name: &[u32],
    mut e: E,
    depth: usize,
) -> u8 {
    if depth > 8 {
        return SORT_ARITY_NONE;
    }
    let mut n_pis = 0u8;
    loop {
        let Some(&node) = nodes.get(e as usize) else {
            return SORT_ARITY_NONE;
        };
        match node.tag() {
            TAG_PI => {
                if n_pis >= 126 {
                    return SORT_ARITY_NONE;
                }
                e = node.b();
                n_pis += 1;
            }
            TAG_SORT => {
                return if level_is_always_zero(levels, node.b(), 0) {
                    n_pis
                } else {
                    SORT_ARITY_NONE
                };
            }
            TAG_APP => {
                // Unwrap certified reducible identity wrappers (`fun α ... => α`, e.g. `outParam`).
                let mut rev_args = [0u32; 8];
                let mut arity = 0usize;
                let mut cur_e = e;
                let head = loop {
                    let Some(&n) = nodes.get(cur_e as usize) else {
                        return SORT_ARITY_NONE;
                    };
                    if n.tag() == TAG_APP {
                        if arity < 8 {
                            rev_args[arity] = n.b();
                        }
                        arity += 1;
                        cur_e = n.a();
                    } else {
                        break n;
                    }
                };
                if head.tag() != TAG_CONST || arity > 8 {
                    return SORT_ARITY_NONE;
                }
                let Some(&idx) = by_name.get(head.a() as usize) else {
                    return SORT_ARITY_NONE;
                };
                if idx >= PARTIAL_BIT {
                    return SORT_ARITY_NONE;
                }
                let Some(&d) = decls.get(idx as usize) else {
                    return SORT_ARITY_NONE;
                };
                if lists.len_of(head.b()) != decl_lists.len_of(d.params) {
                    return SORT_ARITY_NONE;
                }
                if let DeclKind::Def {
                    height: u32::MAX,
                    fast,
                    ..
                } = d.kind
                {
                    if fast.kind() == DefFast::KIND_RET_ARG {
                        let fa = fast.arity();
                        let fidx = fast.arg_idx();
                        if arity == fa && fidx < fa {
                            let inner_e = rev_args[fa - 1 - fidx];
                            let inner = pi_sort0_arity(
                                nodes,
                                levels,
                                lists,
                                decl_lists,
                                decls,
                                by_name,
                                inner_e,
                                depth + 1,
                            );
                            if inner != SORT_ARITY_NONE {
                                return n_pis
                                    .checked_add(inner)
                                    .filter(|&s| s <= 126)
                                    .unwrap_or(SORT_ARITY_NONE);
                            }
                        }
                    }
                }
                return SORT_ARITY_NONE;
            }
            _ => return SORT_ARITY_NONE,
        }
    }
}

/// True iff syntactic domain expression `e` (under `bvar_prop_arity.len()` outer `TAG_PI` binders
/// plus `inner_pis` already-peeled inner `TAG_PI` binders) is mathematically guaranteed to inhabit
/// `Prop` (`Sort 0`) for ALL universe level instantiations and ALL well-typed outer arguments.
#[allow(clippy::too_many_arguments)]
pub(super) fn expr_is_always_prop(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    lists: &Lists,
    decl_lists: &Lists,
    decls: &[DeclEntry],
    by_name: &[u32],
    decl_sort_arity: &[u8],
    bvar_prop_arity: &[u8],
    max_decl_idx: usize,
    mut e: E,
    mut inner_pis: usize,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    let mut pi_hops = 0usize;
    while pi_hops < 64 {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_PI {
            e = node.b();
            inner_pis += 1;
            pi_hops += 1;
        } else {
            break;
        }
    }
    let mut rev_args = [0u32; 32];
    let mut arity = 0usize;
    let head = loop {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_APP {
            if arity < 32 {
                rev_args[arity] = node.b();
            }
            arity += 1;
            e = node.a();
        } else {
            break node;
        }
    };
    match head.tag() {
        TAG_CONST => {
            let Some(&idx) = by_name.get(head.a() as usize) else {
                return false;
            };
            if idx >= PARTIAL_BIT || (idx as usize) >= max_decl_idx {
                return false;
            }
            let ix = idx as usize;
            let Some(&d) = decls.get(ix) else {
                return false;
            };
            let head_lvls = lists.get(head.b());
            let decl_params = decl_lists.get(d.params);
            if head_lvls.len() != decl_params.len() {
                return false;
            }
            let sa = decl_sort_arity.get(ix).copied().unwrap_or(SORT_ARITY_NONE);
            if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) == 0 && arity == usize::from(sa)
            {
                return true;
            }
            // Instantiate universe-polymorphic `Sort`-returning constants (e.g. `autoParam.{0} P _`,
            // `optParam.{0} P _`, `outParam.{0} P`) at their explicit call-site level args.
            if sa == SORT_ARITY_NONE
                && !head_lvls.is_empty()
                && arity <= 32
                && !matches!(
                    d.kind,
                    DeclKind::Thm(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
                )
            {
                let mut cur = d.ty;
                let mut ok = true;
                for _ in 0..arity {
                    let Some(&n) = nodes.get(cur as usize) else {
                        ok = false;
                        break;
                    };
                    if n.tag() != TAG_PI {
                        ok = false;
                        break;
                    }
                    cur = n.b();
                }
                if ok {
                    if let Some(&tail) = nodes.get(cur as usize) {
                        if tail.tag() == TAG_SORT
                            && level_inst_is_always_zero(
                                levels,
                                tail.b(),
                                decl_params,
                                head_lvls,
                                0,
                            )
                        {
                            return true;
                        }
                    }
                }
            }
            if let DeclKind::Def {
                height: u32::MAX,
                fast,
                ..
            } = d.kind
            {
                if fast.kind() == DefFast::KIND_RET_ARG {
                    let fa = fast.arity();
                    let fidx = fast.arg_idx();
                    if arity == fa && arity <= 32 && fidx < fa {
                        let inner_e = rev_args[fa - 1 - fidx];
                        return expr_is_always_prop(
                            nodes,
                            levels,
                            lists,
                            decl_lists,
                            decls,
                            by_name,
                            decl_sort_arity,
                            bvar_prop_arity,
                            max_decl_idx,
                            inner_e,
                            inner_pis,
                            depth + 1,
                        );
                    }
                }
            }
            false
        }
        TAG_BVAR => {
            let bidx = head.b() as usize;
            if bidx < inner_pis {
                return false;
            }
            let shifted = bidx - inner_pis;
            if shifted >= bvar_prop_arity.len() {
                return false;
            }
            let outer = bvar_prop_arity.len() - 1 - shifted;
            let pa = bvar_prop_arity[outer];
            pa != SORT_ARITY_NONE && arity == usize::from(pa)
        }
        _ => false,
    }
}

/// Single-pass RHS head classifier for `DeclKind::Def`, computing both:
/// - `NAME_FLAG_CTOR_DEF` (body heads a `DeclKind::Ctor`, gating `try_lazy_proj_def_chain`), and
/// - `NAME_FLAG_CASES_CANDIDATE` (body peels `1..=32` `Lam`s to an `App` spine of `1..=32` args
///   headed by a `DeclKind::Rec` directly or via 1-hop `Def` wrapper, gating `CasesVm`).
pub(super) fn classify_def_rhs_flags(
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    mut e: E,
) -> u16 {
    let mut lams = 0usize;
    while lams < 128 {
        let Some(&node) = nodes.get(e as usize) else {
            return 0;
        };
        if node.tag() != TAG_LAM {
            break;
        }
        e = node.b();
        lams += 1;
    }
    let trivial_flag = if lams > 0 {
        if let Some(&bnode) = nodes.get(e as usize) {
            if (bnode.uses & BVAR_MASK) == 0
                || (bnode.tag() == TAG_BVAR && (bnode.b() as usize) < lams)
            {
                NAME_FLAG_DEF_TRIVIAL
            } else {
                0
            }
        } else {
            0
        }
    } else {
        0
    };
    let mut app_hops = 0usize;
    while app_hops < 128 {
        let Some(&node) = nodes.get(e as usize) else {
            return trivial_flag;
        };
        if node.tag() == TAG_APP {
            e = node.a();
            app_hops += 1;
            continue;
        }
        if node.tag() != TAG_CONST {
            return trivial_flag;
        }
        let Some(&idx) = by_name.get(node.a() as usize) else {
            return trivial_flag;
        };
        if idx >= PARTIAL_BIT || (idx as usize) >= decls.len() {
            return trivial_flag;
        }
        let extra = match decls[idx as usize].kind {
            DeclKind::Ctor(_) => NAME_FLAG_CTOR_DEF,
            DeclKind::Rec(_) if (1..=32).contains(&lams) && (1..=32).contains(&app_hops) => {
                NAME_FLAG_CASES_CANDIDATE
            }
            DeclKind::Def { rhs: mid_rhs, .. }
                if (1..=32).contains(&lams) && (1..=32).contains(&app_hops) =>
            {
                let mut me = mid_rhs;
                let mut mlams = 0usize;
                while mlams < 33 {
                    let Some(&mn) = nodes.get(me as usize) else {
                        return trivial_flag;
                    };
                    if mn.tag() != TAG_LAM {
                        break;
                    }
                    me = mn.b();
                    mlams += 1;
                }
                if !(1..=32).contains(&mlams) {
                    return trivial_flag;
                }
                let mut mapps = 0usize;
                while mapps < 33 {
                    let Some(&mn) = nodes.get(me as usize) else {
                        return trivial_flag;
                    };
                    if mn.tag() == TAG_APP {
                        me = mn.a();
                        mapps += 1;
                        continue;
                    }
                    if mn.tag() == TAG_CONST && mapps > 0 {
                        if let Some(&rix) = by_name.get(mn.a() as usize) {
                            if rix < PARTIAL_BIT
                                && (rix as usize) < decls.len()
                                && matches!(decls[rix as usize].kind, DeclKind::Rec(_))
                            {
                                return trivial_flag | NAME_FLAG_CASES_CANDIDATE;
                            }
                        }
                    }
                    break;
                }
                0
            }
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Rec(_) => 0,
        };
        return trivial_flag | extra;
    }
    trivial_flag
}

/// Precompute the 64-bit universe-invariant `Prop` parameter bitmask for declaration type `ty`.
/// Bit `i` (`0 <= i < 64`) is `1` iff parameter `i`'s domain is guaranteed to inhabit `Sort 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_decl_prop_dom(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    lists: &Lists,
    decl_lists: &Lists,
    decls: &[DeclEntry],
    by_name: &[u32],
    decl_sort_arity: &[u8],
    max_decl_idx: usize,
    mut ty: E,
) -> u64 {
    let mut bvar_prop_arity = [SORT_ARITY_NONE; 64];
    let mut mask = 0u64;
    for i in 0..64 {
        let Some(&node) = nodes.get(ty as usize) else {
            break;
        };
        if node.tag() != TAG_PI {
            break;
        }
        let dom = node.a();
        if expr_is_always_prop(
            nodes,
            levels,
            lists,
            decl_lists,
            decls,
            by_name,
            decl_sort_arity,
            &bvar_prop_arity[..i],
            max_decl_idx,
            dom,
            0,
            0,
        ) {
            mask |= 1u64 << i;
        }
        bvar_prop_arity[i] =
            pi_sort0_arity(nodes, levels, lists, decl_lists, decls, by_name, dom, 0);
        ty = node.b();
    }
    mask
}

/// True iff `ty` (after peeling leading `Pi` binders) syntactically ends in a WHNF-rigid
/// non-`Pi` type whose sort is guaranteed nonzero: either `Sort(l)` for any `l` (since
/// `Sort(l) : Sort(l+1)` with `l+1 >= 1`) or a fully-applied `Ind` with `ind.returns_type`.
/// Neither `Sort(_)` nor a fully-applied `Ind` can reduce to a `Pi` type, so no well-typed
/// application of a declaration with this type can ever be a proof (`: Prop`).
pub(super) fn ty_syntactically_not_proof(
    mut e: E,
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    inds: &[IndEntry],
) -> bool {
    let mut hops = 0usize;
    while hops < 256 {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_PI {
            e = node.b();
            hops += 1;
        } else {
            break;
        }
    }
    let Some(&node) = nodes.get(e as usize) else {
        return false;
    };
    if node.tag() == TAG_SORT {
        return true;
    }
    let mut cur = e;
    let mut arity = 0u32;
    while arity < 256 {
        let Some(&n) = nodes.get(cur as usize) else {
            return false;
        };
        match n.tag() {
            TAG_APP => {
                cur = n.a();
                arity += 1;
            }
            TAG_CONST => {
                let name = n.a() as usize;
                let Some(&ind_ix) = by_name.get(name) else {
                    return false;
                };
                if ind_ix >= PARTIAL_BIT {
                    return false;
                }
                let Some(DeclKind::Ind(ii)) = decls.get(ind_ix as usize).map(|d| d.kind) else {
                    return false;
                };
                let Some(ind) = inds.get(ii as usize) else {
                    return false;
                };
                return ind.returns_type && ind.params.checked_add(ind.indices) == Some(arity);
            }
            _ => return false,
        }
    }
    false
}

/// Compute `IndEntry::not_proof_fields` bitmask for a single-constructor structure `ind`:
/// bit `i < 64` is set iff field `i`'s domain type satisfies `ty_syntactically_not_proof`.
pub(super) fn compute_ind_not_proof_fields(
    ind: &IndEntry,
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    inds: &[IndEntry],
) -> u64 {
    if ind.ctors.len() != 1 {
        return 0;
    }
    let ctor_name = ind.ctors[0] as usize;
    let Some(&ctor_ix) = by_name.get(ctor_name) else {
        return 0;
    };
    if ctor_ix >= PARTIAL_BIT {
        return 0;
    }
    let Some(ctor_decl) = decls.get(ctor_ix as usize) else {
        return 0;
    };
    let DeclKind::Ctor(_) = ctor_decl.kind else {
        return 0;
    };
    let mut e = ctor_decl.ty;
    for _ in 0..ind.params {
        let Some(&node) = nodes.get(e as usize) else {
            return 0;
        };
        if node.tag() != TAG_PI {
            return 0;
        }
        e = node.b();
    }
    let mut mask = 0u64;
    for fidx in 0..64u32 {
        let Some(&node) = nodes.get(e as usize) else {
            break;
        };
        if node.tag() != TAG_PI {
            break;
        }
        if ty_syntactically_not_proof(node.a(), nodes, decls, by_name, inds) {
            mask |= 1u64 << fidx;
        }
        e = node.b();
    }
    mask
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decl_kind_flag(
    kind: DeclKind,
    ty: E,
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    inds: &[IndEntry],
    ctors: &[CtorEntry],
    recs: &[RecEntry],
    v320: bool,
) -> u16 {
    match kind {
        DeclKind::Def { rhs, fast, .. } => {
            let mut flags = NAME_FLAG_DEF | classify_def_rhs_flags(nodes, decls, by_name, rhs);
            if matches!(fast.kind(), DefFast::KIND_PROJ1 | DefFast::KIND_RET_ARG) {
                flags |= NAME_FLAG_FAST_PROJ;
            }
            if ty_syntactically_not_proof(ty, nodes, decls, by_name, inds) {
                flags |= NAME_FLAG_NOT_PROOF;
            }
            flags
        }
        DeclKind::Thm(_) => NAME_FLAG_THM,
        DeclKind::Ind(ii) => {
            if inds.get(ii as usize).is_some_and(|ind| ind.returns_type) {
                NAME_FLAG_IND | NAME_FLAG_NOT_PROOF | NAME_FLAG_TYPE_IND
            } else {
                NAME_FLAG_IND | NAME_FLAG_NOT_PROOF
            }
        }
        DeclKind::Ctor(ci) => {
            let mut flags = NAME_FLAG_CTOR;
            if let Some(c) = ctors.get(ci as usize) {
                if let Some(&ind_ix) = by_name.get(c.induct as usize) {
                    if ind_ix < PARTIAL_BIT {
                        if let Some(DeclKind::Ind(ii)) = decls.get(ind_ix as usize).map(|d| d.kind)
                        {
                            if let Some(ind) = inds.get(ii as usize) {
                                if ind.returns_type {
                                    flags |= NAME_FLAG_TYPE_CTOR | NAME_FLAG_NOT_PROOF;
                                }
                                let is_struct = if v320 {
                                    ind.has_eta() && ind.ctors.len() == 1
                                } else {
                                    ind.all.len() == 1
                                        && ind.nested == 0
                                        && !ind.rec
                                        && ind.indices == 0
                                        && ind.ctors.len() == 1
                                };
                                if is_struct && (c.fields as usize) <= crate::MAX_CALL_ARITY {
                                    flags |= NAME_FLAG_STRUCT_CTOR;
                                }
                            }
                        }
                    }
                }
            }
            flags
        }
        DeclKind::Rec(ri) => {
            let mut flags = NAME_FLAG_REC;
            if let Some(rec) = recs.get(ri as usize) {
                if let Some(rule) = rec.rules.first() {
                    if let Some(&c_ix) = by_name.get(rule.ctor as usize) {
                        if c_ix < PARTIAL_BIT {
                            if let Some(DeclKind::Ctor(ci)) =
                                decls.get(c_ix as usize).map(|d| d.kind)
                            {
                                if let Some(c) = ctors.get(ci as usize) {
                                    if let Some(&ind_ix) = by_name.get(c.induct as usize) {
                                        if ind_ix < PARTIAL_BIT {
                                            if let Some(DeclKind::Ind(ii)) =
                                                decls.get(ind_ix as usize).map(|d| d.kind)
                                            {
                                                if let Some(ind) = inds.get(ii as usize) {
                                                    if ind.returns_type {
                                                        flags |= NAME_FLAG_REC_TYPE_FAM;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            flags
        }
        DeclKind::Quot(QuotKind::Lift | QuotKind::Ind) => NAME_FLAG_QUOT_ELIM,
        DeclKind::Quot(QuotKind::Type) => NAME_FLAG_NOT_PROOF,
        DeclKind::Quot(QuotKind::Ctor) => 0,
        DeclKind::Axiom | DeclKind::Opaque(_) => {
            if ty_syntactically_not_proof(ty, nodes, decls, by_name, inds) {
                NAME_FLAG_NOT_PROOF
            } else {
                0
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RecRuleEntry {
    pub(crate) ctor: Name,
    pub(crate) fields: u32,
    pub(crate) rhs: E,
    /// When `rhs` is syntactically:
    /// - `λ p_0 .. p_{P-1} f_0 .. f_{F-1} => p_m f_0 .. f_{F-1}` (`rec_field == u8::MAX`), OR
    /// - `λ p_0 .. p_{P-1} f_0 .. f_{F-1} => p_m f_0 .. f_{F-1} (Rec.{params} p_0 .. p_{P-1} f_r)`
    ///   for a non-indexed recursor (`rec_field == r < F`),
    ///   stores `m` (< `P`); otherwise `u32::MAX`.
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) simple_minor: u32,
    /// Field index `r` passed to the single recursive `Rec` call (`u8::MAX` if non-recursive or complex).
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) rec_field: u8,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_rec_rule_shape(
    nodes: &[SrcNode],
    lists: &Lists,
    levels: &[LevelNode],
    rec_name: Name,
    rec_level_params: &[NameId],
    num_indices: u32,
    rhs: E,
    n_prefix: u32,
    n_fields: u32,
) -> (u32, u8) {
    let Some(total_lams) = n_prefix.checked_add(n_fields) else {
        return (u32::MAX, u8::MAX);
    };
    let mut cur = rhs;
    for _ in 0..total_lams {
        let Some(&node) = nodes.get(cur as usize) else {
            return (u32::MAX, u8::MAX);
        };
        if node.tag() != TAG_LAM {
            return (u32::MAX, u8::MAX);
        }
        cur = node.b();
    }
    let body_root = cur;

    // 1. Try standard non-recursive shape: `p_m f_0 .. f_{F-1}`.
    let check_head_and_fields = |mut c: E| -> u32 {
        for expected_bvar in 0..n_fields {
            let Some(&node) = nodes.get(c as usize) else {
                return u32::MAX;
            };
            if node.tag() != TAG_APP {
                return u32::MAX;
            }
            let Some(&arg) = nodes.get(node.b() as usize) else {
                return u32::MAX;
            };
            if arg.tag() != TAG_BVAR || arg.b() != expected_bvar {
                return u32::MAX;
            }
            c = node.a();
        }
        let Some(&head) = nodes.get(c as usize) else {
            return u32::MAX;
        };
        if head.tag() != TAG_BVAR {
            return u32::MAX;
        }
        let bvar_idx = head.b();
        if bvar_idx < n_fields || bvar_idx >= total_lams {
            return u32::MAX;
        }
        total_lams - 1 - bvar_idx
    };

    let nonrec_minor = check_head_and_fields(body_root);
    if nonrec_minor != u32::MAX {
        return (nonrec_minor, u8::MAX);
    }

    // 2. Try standard 1-recursive-field non-indexed shape (e.g. `Nat.succ`, `List.cons`):
    //    `p_m f_0 .. f_{F-1} (rec_name.{rec_level_params} p_0 .. p_{P-1} f_r)`.
    if num_indices != 0 || n_fields == 0 || n_fields > u32::from(u8::MAX) {
        return (u32::MAX, u8::MAX);
    }
    let Some(&outer) = nodes.get(body_root as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if outer.tag() != TAG_APP {
        return (u32::MAX, u8::MAX);
    }
    let minor_idx = check_head_and_fields(outer.a());
    if minor_idx == u32::MAX {
        return (u32::MAX, u8::MAX);
    }
    // Verify `outer.b()` is `rec_name.{rec_level_params} p_0 .. p_{P-1} f_r`.
    let Some(&ih) = nodes.get(outer.b() as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if ih.tag() != TAG_APP {
        return (u32::MAX, u8::MAX);
    }
    let Some(&rf_node) = nodes.get(ih.b() as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if rf_node.tag() != TAG_BVAR || rf_node.b() >= n_fields {
        return (u32::MAX, u8::MAX);
    }
    let rec_field = (n_fields - 1 - rf_node.b()) as u8;
    let mut rc = ih.a();
    for p_from_end in 0..n_prefix {
        let Some(&r_node) = nodes.get(rc as usize) else {
            return (u32::MAX, u8::MAX);
        };
        if r_node.tag() != TAG_APP {
            return (u32::MAX, u8::MAX);
        }
        let Some(&a_node) = nodes.get(r_node.b() as usize) else {
            return (u32::MAX, u8::MAX);
        };
        if a_node.tag() != TAG_BVAR || a_node.b() != n_fields + p_from_end {
            return (u32::MAX, u8::MAX);
        }
        rc = r_node.a();
    }
    let Some(&head_node) = nodes.get(rc as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if head_node.tag() != TAG_CONST || head_node.a() != rec_name {
        return (u32::MAX, u8::MAX);
    }
    let us = lists.get(head_node.b());
    if us.len() != rec_level_params.len() {
        return (u32::MAX, u8::MAX);
    }
    for (&lid, &lp_name) in us.iter().zip(rec_level_params.iter()) {
        if !matches!(levels.get(lid as usize), Some(LevelNode::Param(n)) if *n == lp_name) {
            return (u32::MAX, u8::MAX);
        }
    }
    (minor_idx, rec_field)
}

#[derive(Clone, Debug)]
pub(crate) struct RecEntry {
    #[cfg_attr(not(feature = "compute-accel"), allow(dead_code))]
    pub(crate) name: Name,
    pub(crate) params: u32,
    pub(crate) indices: u32,
    pub(crate) motives: u32,
    pub(crate) minors: u32,
    /// Precomputed `params + motives + minors + indices` (`u64` never overflows four `u32`s),
    /// eliminating LLVM's 256-bit `vpmovzxdq %ymm0` horizontal sum in `checked_major()` that
    /// previously emitted 221 `vzeroupper`s across PGO `eq_miss_opt`, while aligning `RecEntry`
    /// to an exact 64-byte power-of-two stride (`shl $6`, zero `imul $0x38`).
    pub(crate) major: u64,
    pub(crate) k: bool,
    pub(crate) rules: Box<[RecRuleEntry]>,
    pub(crate) all: Box<[Name]>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<RecEntry>() == 64);

impl RecEntry {
    #[inline(always)]
    pub(crate) fn checked_major(&self) -> Option<usize> {
        usize::try_from(self.major).ok()
    }
}
