//! Top-level Declaration Checker Entry Points, Topological Ordering & Cycle Guards.

use crate::arena::intern::{GlobalArena, InductiveBlockSpan, WellKnownNames};
use crate::readback::format_name;
use crate::source::is_compiler_partial;
use crate::types::{
    Decl, DeclId, DefinitionSafety, ExprId, ExprTag, KernelError, KernelOutcome, NameId, QuotKind,
};
use crate::{check_arena_v2, CheckPolicy, V2Session};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Duration;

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

#[derive(Clone, Copy)]
enum UnitSpan {
    Single(u32),
    Block(InductiveBlockSpan),
}

struct DirtyBitset {
    bits: Vec<u64>,
    dirty: Vec<u32>,
}

impl DirtyBitset {
    fn new(len: usize, dirty_cap: usize) -> Self {
        Self {
            bits: vec![0u64; len.div_ceil(64)],
            dirty: Vec::with_capacity(dirty_cap),
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        for w in self.dirty.drain(..) {
            self.bits[w as usize] = 0;
        }
    }

    #[inline(always)]
    fn insert(&mut self, idx: usize) -> bool {
        let w = idx >> 6;
        let m = 1u64 << (idx & 63);
        let slot = &mut self.bits[w];
        if (*slot & m) != 0 {
            return false;
        }
        if *slot == 0 {
            self.dirty.push(w as u32);
        }
        *slot |= m;
        true
    }
}

#[inline(always)]
fn quot_kind_rank(kind: QuotKind) -> usize {
    match kind {
        QuotKind::Type => 0,
        QuotKind::Ctor => 1,
        QuotKind::Lift => 2,
        QuotKind::Ind => 3,
    }
}

#[inline(always)]
fn wk_str_lit_names(wk: &WellKnownNames) -> [Option<NameId>; 7] {
    [
        wk.string,
        wk.string_of_list,
        wk.string_mk,
        wk.list,
        wk.char_,
        wk.char_of_nat,
        wk.nat,
    ]
}

#[inline(always)]
fn wk_bytes_lit_names(wk: &WellKnownNames) -> [Option<NameId>; 6] {
    [
        wk.byte_array,
        wk.array_mk,
        wk.uint8,
        wk.uint8_of_nat,
        wk.list,
        wk.nat,
    ]
}

#[inline]
fn lookup_decl_id_indexed(
    arena: &GlobalArena,
    arena_decl_by_name: Option<&[u32]>,
    cname: NameId,
) -> Option<usize> {
    if let Some(by_name) = arena_decl_by_name {
        let raw = by_name.get(cname.0 as usize).copied().unwrap_or(u32::MAX);
        (raw != u32::MAX).then_some(raw as usize)
    } else {
        arena.get_decl_id(cname).map(|did| did.0 as usize)
    }
}

#[inline]
fn lookup_unit_start_indexed(
    arena: &GlobalArena,
    decl_unit_start: Option<&[u32]>,
    did: usize,
) -> usize {
    if let Some(units) = decl_unit_start {
        units[did] as usize
    } else {
        decl_unit_span(arena, did).0
    }
}

fn push_decl_dep_roots(
    arena: &GlobalArena,
    decl: &Decl,
    skip_theorem_val: bool,
    stack: &mut Vec<ExprId>,
) {
    match decl {
        Decl::Axiom { ty, is_unsafe, .. } => {
            if !*is_unsafe {
                stack.push(*ty);
            }
        }
        Decl::Quot { ty, .. } => stack.push(*ty),
        Decl::Definition {
            ty, val, safety, ..
        } => match safety {
            DefinitionSafety::Safe => stack.extend([*ty, *val]),
            DefinitionSafety::Partial if !is_compiler_partial(arena, decl) => {
                stack.extend([*ty, *val]);
            }
            DefinitionSafety::Partial | DefinitionSafety::Unsafe => {}
        },
        Decl::Opaque {
            ty, val, is_unsafe, ..
        } => {
            if !*is_unsafe {
                stack.extend([*ty, *val]);
            }
        }
        Decl::Theorem { ty, val, .. } => {
            stack.push(*ty);
            if !skip_theorem_val {
                stack.push(*val);
            }
        }
        Decl::Inductive(info) => {
            if !info.is_unsafe {
                stack.push(info.ty);
            }
        }
        Decl::Constructor(info) => {
            if !info.is_unsafe {
                stack.push(info.ty);
            }
        }
        Decl::Recursor(info) => {
            if !info.is_unsafe {
                stack.push(info.ty);
                stack.extend(info.rules.iter().map(|r| r.rhs));
            }
        }
    }
}

fn push_unit_dep_roots(arena: &GlobalArena, unit: UnitSpan, stack: &mut Vec<ExprId>) {
    match unit {
        UnitSpan::Single(d_idx) => {
            let decl = &arena.decls[d_idx as usize];
            if !matches!(
                decl,
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
            ) {
                push_decl_dep_roots(arena, decl, false, stack);
            }
        }
        UnitSpan::Block(span) => {
            let u_start = span.types_start as usize;
            let u_end = span.recs_end as usize;
            if !unit_is_unsafe_block(arena, u_start, u_end, true) {
                for decl in &arena.decls[u_start..u_end] {
                    push_decl_dep_roots(arena, decl, false, stack);
                }
            }
        }
    }
}

#[inline]
fn visit_expr_dep_names(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    stack: &mut Vec<ExprId>,
    mut mark_compound: impl FnMut(usize) -> bool,
    mut on_name: impl FnMut(NameId),
) -> (bool, bool, bool, bool) {
    let num_exprs = arena.expr_packed.len();
    let mut saw_lit_nat = false;
    let mut saw_lit_str = false;
    let mut saw_lit_bytes = false;
    let mut saw_nat_cmp = false;

    while let Some(eid) = stack.pop() {
        let idx = eid.0 as usize;
        if idx >= num_exprs {
            continue;
        }
        let p = crate::types::PackedExpr::from_raw(arena.expr_packed[idx]);
        match p.tag() {
            crate::types::packed_tag::BVAR
            | crate::types::packed_tag::SORT
            | crate::types::packed_tag::FVAR => {}
            crate::types::packed_tag::NAT => saw_lit_nat = true,
            crate::types::packed_tag::STR => saw_lit_str = true,
            crate::types::packed_tag::BYTES => saw_lit_bytes = true,
            crate::types::packed_tag::CONST => {
                let cname = NameId(p.a());
                on_name(cname);
                if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                    saw_nat_cmp = true;
                }
            }
            crate::types::packed_tag::PROJ => {
                if mark_compound(idx) {
                    if let Some(&(sname, _)) = arena.expr_wide.projs.get(p.a() as usize) {
                        on_name(NameId(sname));
                    }
                    stack.push(ExprId(p.b()));
                }
            }
            crate::types::packed_tag::MDATA => {
                if mark_compound(idx) {
                    stack.push(ExprId(p.b()));
                }
            }
            crate::types::packed_tag::APP
            | crate::types::packed_tag::LAM
            | crate::types::packed_tag::PI => {
                if mark_compound(idx) {
                    stack.push(ExprId(p.a()));
                    stack.push(ExprId(p.b()));
                }
            }
            crate::types::packed_tag::LET => {
                if mark_compound(idx) {
                    if let Some(&(ty, val)) = arena.expr_wide.lets.get(p.a() as usize) {
                        stack.push(ExprId(ty));
                        stack.push(ExprId(val));
                    }
                    stack.push(ExprId(p.b()));
                }
            }
            crate::types::packed_tag::WIDE => {
                let Some(&e) = arena.expr_wide.overflow.get(p.b() as usize) else {
                    continue;
                };
                match e.tag {
                    ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
                    ExprTag::LitNat => saw_lit_nat = true,
                    ExprTag::LitStr => saw_lit_str = true,
                    ExprTag::LitBytes => saw_lit_bytes = true,
                    ExprTag::Const => {
                        let cname = NameId(e.a);
                        on_name(cname);
                        if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                            saw_nat_cmp = true;
                        }
                    }
                    ExprTag::Proj => {
                        if mark_compound(idx) {
                            on_name(NameId(e.a));
                            stack.push(ExprId(e.c));
                        }
                    }
                    ExprTag::MData => {
                        if mark_compound(idx) {
                            stack.push(ExprId(e.a));
                        }
                    }
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        if mark_compound(idx) {
                            stack.push(ExprId(e.a));
                            stack.push(ExprId(e.b));
                        }
                    }
                    ExprTag::LetE => {
                        if mark_compound(idx) {
                            stack.push(ExprId(e.a));
                            stack.push(ExprId(e.b));
                            stack.push(ExprId(e.c));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    (saw_lit_nat, saw_lit_str, saw_lit_bytes, saw_nat_cmp)
}

#[inline]
fn emit_implicit_wk_deps(
    wk: &WellKnownNames,
    (saw_lit_nat, saw_lit_str, saw_lit_bytes, saw_nat_cmp): (bool, bool, bool, bool),
    mut on_name: impl FnMut(NameId),
) {
    if saw_lit_nat {
        if let Some(n) = wk.nat {
            on_name(n);
        }
    }
    if saw_lit_str {
        for n in wk_str_lit_names(wk).into_iter().flatten() {
            on_name(n);
        }
    }
    if saw_lit_bytes {
        for n in wk_bytes_lit_names(wk).into_iter().flatten() {
            on_name(n);
        }
    }
    if saw_nat_cmp {
        if let Some(n) = wk.bool_ {
            on_name(n);
        }
    }
}

fn emit_reordered_units(
    arena: &mut GlobalArena,
    base_decl_len: usize,
    first_block: usize,
    units: &[UnitSpan],
    emit_order: &[usize],
) {
    let mut decl_slots: Vec<Option<Decl>> = arena.decls.drain(base_decl_len..).map(Some).collect();
    arena.inductive_blocks.truncate(first_block);

    if base_decl_len == 0 {
        arena.decl_by_name.clear();
    } else {
        for decl in decl_slots.iter().flatten() {
            let name = decl.name();
            if let Some(&existing) = arena.decl_by_name.get(&name) {
                if (existing.0 as usize) >= base_decl_len {
                    arena.decl_by_name.remove(&name);
                }
            }
        }
    }

    for &u_idx in emit_order {
        match units[u_idx] {
            UnitSpan::Single(old_idx) => {
                let new_id = DeclId(arena.decls.len() as u32);
                let rel = old_idx as usize - base_decl_len;
                let decl = decl_slots[rel].take().expect("single decl emitted once");
                arena.decl_by_name.entry(decl.name()).or_insert(new_id);
                arena.decls.push(decl);
            }
            UnitSpan::Block(span) => {
                let types_start = arena.decls.len() as u32;
                let types_len = span.types_end - span.types_start;
                let ctors_len = span.ctors_end - span.ctors_start;
                let recs_len = span.recs_end - span.recs_start;
                for old_idx in span.types_start..span.recs_end {
                    let new_id = DeclId(arena.decls.len() as u32);
                    let rel = old_idx as usize - base_decl_len;
                    let decl = decl_slots[rel].take().expect("block decl emitted once");
                    arena.decl_by_name.entry(decl.name()).or_insert(new_id);
                    arena.decls.push(decl);
                }
                let types_end = types_start + types_len;
                let ctors_end = types_end + ctors_len;
                let recs_end = ctors_end + recs_len;
                arena.inductive_blocks.push(InductiveBlockSpan {
                    types_start,
                    types_end,
                    ctors_start: types_end,
                    ctors_end,
                    recs_start: ctors_end,
                    recs_end,
                });
            }
        }
    }
}

/// Reorder declarations in an `.olean`-loaded `GlobalArena` into a deterministic topological
/// order over atomic declaration units (single decls and inductive blocks) in place.
///
/// Lean 4 stores module constants in `SMap` hash-bucket order, and `.olean.private` reconciliation
/// appends private helper declarations after upgraded public declarations. This pass restores
/// dependency order for `.olean` verification while preserving strict soundness: any cyclic
/// malicious `.olean` cannot be topologically ordered and will still be rejected by prefix checks.
///
/// NEVER call this on `.ndjson` Arena inputs (which require strict sequential declaration order).
pub fn topo_sort_olean_arena(arena: &mut GlobalArena) -> Result<(), KernelError> {
    validate_inductive_block_spans(arena)?;
    if arena.decls.len() <= 1 {
        return Ok(());
    }

    let mut units: Vec<UnitSpan> = Vec::with_capacity(arena.decls.len());
    // Dense 1-based lookup (`0` = absent, `u_idx + 1` = owning unit) indexed by `NameId`.
    let mut unit_of_name: Vec<u32> = vec![0u32; arena.names.len()];
    let mut quot_units: [Option<u32>; 4] = [None; 4];

    let mut block_idx = 0usize;
    let mut decl_idx = 0usize;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                let u_idx = units.len() as u32;
                let encoded = u_idx + 1;
                for d in span.types_start..span.recs_end {
                    let ni = arena.decls[d as usize].name().0 as usize;
                    if let Some(slot) = unit_of_name.get_mut(ni) {
                        if *slot == 0 {
                            *slot = encoded;
                        }
                    }
                }
                units.push(UnitSpan::Block(span));
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            }
        }
        let u_idx = units.len() as u32;
        let encoded = u_idx + 1;
        let decl = &arena.decls[decl_idx];
        if let Some(slot) = unit_of_name.get_mut(decl.name().0 as usize) {
            if *slot == 0 {
                *slot = encoded;
            }
        }
        if let Decl::Quot { kind, .. } = decl {
            quot_units[quot_kind_rank(*kind)] = Some(u_idx);
        }
        units.push(UnitSpan::Single(decl_idx as u32));
        decl_idx += 1;
    }

    let num_units = units.len();
    let wk = WellKnownNames::from_arena(arena);
    let unit_enc = |opt: Option<NameId>| -> u32 {
        opt.and_then(|n| unit_of_name.get(n.0 as usize).copied())
            .unwrap_or(0)
    };
    let nat_u = unit_enc(wk.nat);
    let bool_u = unit_enc(wk.bool_);
    let eq_u = unit_enc(wk.eq);
    let str_max_u = wk_str_lit_names(&wk)
        .into_iter()
        .map(unit_enc)
        .max()
        .unwrap_or(0);
    let bytes_max_u = wk_bytes_lit_names(&wk)
        .into_iter()
        .map(unit_enc)
        .max()
        .unwrap_or(0);

    // Tier 1: O(E) bottom-up `max_unit[i]` pass verifies whether the arena is already
    // topologically sorted (and computes the exact already-sorted prefix `0..first_bad`
    // for Tier 2 pruning when any unit is out of order).
    let n_exprs = arena.expr_packed.len();
    let mut max_unit: Vec<u32> = vec![0u32; n_exprs];
    let mut is_bottom_up = true;
    for (i, &raw) in arena.expr_packed.iter().enumerate() {
        let i_u32 = i as u32;
        let p = crate::types::PackedExpr::from_raw(raw);
        let m = match p.tag() {
            crate::types::packed_tag::CONST => {
                let mut u = unit_of_name.get(p.a() as usize).copied().unwrap_or(0);
                if Some(NameId(p.a())) == wk.nat_beq || Some(NameId(p.a())) == wk.nat_ble {
                    u = u.max(bool_u);
                }
                u
            }
            crate::types::packed_tag::PROJ => {
                let obj = p.b();
                if obj >= i_u32 {
                    is_bottom_up = false;
                    break;
                }
                let su = arena
                    .expr_wide
                    .projs
                    .get(p.a() as usize)
                    .and_then(|&(sname, _)| unit_of_name.get(sname as usize).copied())
                    .unwrap_or(0);
                su.max(max_unit[obj as usize])
            }
            crate::types::packed_tag::MDATA => {
                let inner = p.b();
                if inner >= i_u32 {
                    is_bottom_up = false;
                    break;
                }
                max_unit[inner as usize]
            }
            crate::types::packed_tag::APP
            | crate::types::packed_tag::LAM
            | crate::types::packed_tag::PI => {
                let a = p.a();
                let b = p.b();
                if a >= i_u32 || b >= i_u32 {
                    is_bottom_up = false;
                    break;
                }
                max_unit[a as usize].max(max_unit[b as usize])
            }
            crate::types::packed_tag::LET => {
                let Some(&(ty, val)) = arena.expr_wide.lets.get(p.a() as usize) else {
                    is_bottom_up = false;
                    break;
                };
                let body = p.b();
                if ty >= i_u32 || val >= i_u32 || body >= i_u32 {
                    is_bottom_up = false;
                    break;
                }
                max_unit[ty as usize]
                    .max(max_unit[val as usize])
                    .max(max_unit[body as usize])
            }
            crate::types::packed_tag::NAT => nat_u,
            crate::types::packed_tag::STR => str_max_u,
            crate::types::packed_tag::BYTES => bytes_max_u,
            crate::types::packed_tag::SORT
            | crate::types::packed_tag::BVAR
            | crate::types::packed_tag::FVAR => 0,
            crate::types::packed_tag::WIDE => {
                let Some(&e) = arena.expr_wide.overflow.get(p.b() as usize) else {
                    is_bottom_up = false;
                    break;
                };
                match e.tag {
                    ExprTag::Const => {
                        let mut u = unit_of_name.get(e.a as usize).copied().unwrap_or(0);
                        if Some(NameId(e.a)) == wk.nat_beq || Some(NameId(e.a)) == wk.nat_ble {
                            u = u.max(bool_u);
                        }
                        u
                    }
                    ExprTag::Proj => {
                        if e.c >= i_u32 {
                            is_bottom_up = false;
                            break;
                        }
                        let su = unit_of_name.get(e.a as usize).copied().unwrap_or(0);
                        su.max(max_unit[e.c as usize])
                    }
                    ExprTag::MData => {
                        if e.a >= i_u32 {
                            is_bottom_up = false;
                            break;
                        }
                        max_unit[e.a as usize]
                    }
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        if e.a >= i_u32 || e.b >= i_u32 {
                            is_bottom_up = false;
                            break;
                        }
                        max_unit[e.a as usize].max(max_unit[e.b as usize])
                    }
                    ExprTag::LetE => {
                        if e.a >= i_u32 || e.b >= i_u32 || e.c >= i_u32 {
                            is_bottom_up = false;
                            break;
                        }
                        max_unit[e.a as usize]
                            .max(max_unit[e.b as usize])
                            .max(max_unit[e.c as usize])
                    }
                    ExprTag::LitNat => nat_u,
                    ExprTag::LitStr => str_max_u,
                    ExprTag::LitBytes => bytes_max_u,
                    ExprTag::Sort | ExprTag::BVar | ExprTag::FVar => 0,
                }
            }
            _ => {
                is_bottom_up = false;
                break;
            }
        };
        max_unit[i] = m;
    }

    let first_bad = if is_bottom_up {
        let mut bad = num_units;
        for (u_idx, unit) in units.iter().enumerate() {
            let limit_enc = (u_idx as u32) + 1;
            let root_ok = |eid: ExprId| -> bool {
                max_unit
                    .get(eid.0 as usize)
                    .copied()
                    .is_none_or(|m| m <= limit_enc)
            };
            let ok = match *unit {
                UnitSpan::Single(d_idx) => match &arena.decls[d_idx as usize] {
                    Decl::Axiom { ty, is_unsafe, .. } => *is_unsafe || root_ok(*ty),
                    decl @ Decl::Definition {
                        ty, val, safety, ..
                    } => match safety {
                        DefinitionSafety::Safe => root_ok(*ty) && root_ok(*val),
                        DefinitionSafety::Partial if !is_compiler_partial(arena, decl) => {
                            root_ok(*ty) && root_ok(*val)
                        }
                        DefinitionSafety::Partial | DefinitionSafety::Unsafe => true,
                    },
                    Decl::Opaque {
                        ty, val, is_unsafe, ..
                    } => *is_unsafe || (root_ok(*ty) && root_ok(*val)),
                    Decl::Theorem { ty, val, .. } => root_ok(*ty) && root_ok(*val),
                    Decl::Quot { ty, kind, .. } => {
                        let rank = quot_kind_rank(*kind);
                        root_ok(*ty)
                            && eq_u <= limit_enc
                            && quot_units[..rank]
                                .iter()
                                .flatten()
                                .all(|&prev| (prev as usize) <= u_idx)
                    }
                    Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => true,
                },
                UnitSpan::Block(span) => {
                    let u_start = span.types_start as usize;
                    let u_end = span.recs_end as usize;
                    if unit_is_unsafe_block(arena, u_start, u_end, true) {
                        true
                    } else {
                        let mut all_ok = true;
                        for decl in &arena.decls[u_start..u_end] {
                            match decl {
                                Decl::Inductive(i) => all_ok &= root_ok(i.ty),
                                Decl::Constructor(c) => all_ok &= root_ok(c.ty),
                                Decl::Recursor(r) => {
                                    all_ok &= root_ok(r.ty)
                                        && r.rules.iter().all(|rule| root_ok(rule.rhs));
                                }
                                Decl::Axiom { .. }
                                | Decl::Definition { .. }
                                | Decl::Theorem { .. }
                                | Decl::Opaque { .. }
                                | Decl::Quot { .. } => {}
                            }
                            if !all_ok {
                                break;
                            }
                        }
                        all_ok
                    }
                }
            };
            if !ok {
                bad = u_idx;
                break;
            }
        }
        bad
    } else {
        0
    };

    // Fast-path: every active dependency satisfies `dep < u_idx` -> already sorted!
    if first_bad == num_units {
        return Ok(());
    }

    // Tier 2: Prefix-pruned, parallel edge extraction over `first_bad..num_units` into a
    // flat CSR graph, followed by deterministic `BinaryHeap<Reverse<u32>>` Kahn.
    // Every unit `< first_bad` is guaranteed to emit first in exact order `0..first_bad`,
    // so only edges `(dep -> u)` with `dep >= first_bad` and `u >= first_bad` affect order.
    let active_len = num_units - first_bad;
    let first_bad_u32 = first_bad as u32;
    let prune_max_unit: &[u32] = if is_bottom_up { &max_unit } else { &[] };

    let extract_chunk = |range: std::ops::Range<usize>| -> Vec<(u32, u32)> {
        let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(range.len() * 4);
        let mut stack: Vec<ExprId> = Vec::with_capacity(64);
        let mut seen: FxHashSet<u32> = FxHashSet::default();
        let mut deps: Vec<u32> = Vec::with_capacity(32);

        for u_idx in range {
            let u_u32 = u_idx as u32;
            stack.clear();
            if seen.capacity() > 4_096 {
                seen = FxHashSet::default();
            } else {
                seen.clear();
            }
            deps.clear();

            let unit = units[u_idx];
            push_unit_dep_roots(arena, unit, &mut stack);
            let mut quot_eq: Option<NameId> = None;
            if let UnitSpan::Single(d_idx) = unit {
                if let Decl::Quot { kind, .. } = &arena.decls[d_idx as usize] {
                    quot_eq = wk.eq;
                    for &prev in quot_units[..quot_kind_rank(*kind)].iter().flatten() {
                        if prev >= first_bad_u32 && prev != u_u32 {
                            deps.push(prev);
                        }
                    }
                }
            }

            let mut add_name = |n: NameId| {
                let enc = unit_of_name.get(n.0 as usize).copied().unwrap_or(0);
                if enc != 0 {
                    let dep = enc - 1;
                    if dep >= first_bad_u32 && dep != u_u32 {
                        deps.push(dep);
                    }
                }
            };
            if let Some(eq_name) = quot_eq {
                add_name(eq_name);
            }

            let lit_flags = visit_expr_dep_names(
                arena,
                &wk,
                &mut stack,
                |idx| {
                    (prune_max_unit.is_empty() || prune_max_unit[idx] > first_bad_u32)
                        && seen.insert(idx as u32)
                },
                &mut add_name,
            );
            emit_implicit_wk_deps(&wk, lit_flags, &mut add_name);

            if !deps.is_empty() {
                deps.sort_unstable();
                deps.dedup();
                for &dep in &deps {
                    pairs.push((dep - first_bad_u32, u_u32 - first_bad_u32));
                }
            }
        }
        pairs
    };

    #[cfg(feature = "native-io")]
    let edge_chunks: Vec<Vec<(u32, u32)>> = {
        let hw = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16);
        if hw > 1 && active_len >= 2048 {
            let chunk_size = active_len.div_ceil(hw);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(hw);
                let mut lo = first_bad;
                while lo < num_units {
                    let hi = (lo + chunk_size).min(num_units);
                    let f = &extract_chunk;
                    handles.push(scope.spawn(move || f(lo..hi)));
                    lo = hi;
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("topo_sort edge worker panicked"))
                    .collect()
            })
        } else {
            vec![extract_chunk(first_bad..num_units)]
        }
    };
    #[cfg(not(feature = "native-io"))]
    let edge_chunks: Vec<Vec<(u32, u32)>> = vec![extract_chunk(first_bad..num_units)];

    // Build flat CSR adjacency (`offsets` + `edges`) + `in_deg` over `0..active_len`.
    let mut out_deg: Vec<u32> = vec![0u32; active_len];
    let mut in_deg: Vec<u32> = vec![0u32; active_len];
    let mut total_edges = 0usize;
    for chunk in &edge_chunks {
        total_edges += chunk.len();
        for &(dep_rel, u_rel) in chunk {
            out_deg[dep_rel as usize] += 1;
            in_deg[u_rel as usize] += 1;
        }
    }
    let mut offsets: Vec<u32> = Vec::with_capacity(active_len + 1);
    let mut acc = 0u32;
    for &d in &out_deg {
        offsets.push(acc);
        acc += d;
    }
    offsets.push(acc);
    let mut cursor = offsets[..active_len].to_vec();
    let mut edges: Vec<u32> = vec![0u32; total_edges];
    for chunk in edge_chunks {
        for (dep_rel, u_rel) in chunk {
            let pos = cursor[dep_rel as usize] as usize;
            edges[pos] = u_rel;
            cursor[dep_rel as usize] += 1;
        }
    }
    drop(out_deg);
    drop(cursor);
    drop(max_unit);
    drop(unit_of_name);

    let mut ready: BinaryHeap<Reverse<u32>> = BinaryHeap::new();
    for (rel, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(rel as u32));
        }
    }

    let mut emit_order: Vec<usize> = Vec::with_capacity(num_units);
    for u_idx in 0..first_bad {
        emit_order.push(u_idx);
    }
    let mut emitted = vec![false; active_len];
    while let Some(Reverse(rel)) = ready.pop() {
        let r = rel as usize;
        emitted[r] = true;
        emit_order.push(first_bad + r);
        let lo = offsets[r] as usize;
        let hi = offsets[r + 1] as usize;
        for &v_rel in &edges[lo..hi] {
            let vi = v_rel as usize;
            in_deg[vi] -= 1;
            if in_deg[vi] == 0 {
                ready.push(Reverse(v_rel));
            }
        }
    }
    for (rel, &was_emitted) in emitted.iter().enumerate() {
        if !was_emitted {
            emit_order.push(first_bad + rel);
        }
    }

    // Fast-path: already in topological order.
    if emit_order.iter().enumerate().all(|(i, &u)| i == u) {
        return Ok(());
    }

    emit_reordered_units(arena, 0, 0, &units, &emit_order);
    Ok(())
}

/// Topologically reorder ONLY delta declarations in `base_decl_len..arena.decls.len()`,
/// leaving `0..base_decl_len` completely untouched in O(delta) time.
pub fn topo_sort_arena_range(
    arena: &mut GlobalArena,
    base_decl_len: usize,
) -> Result<(), KernelError> {
    topo_sort_arena_range_with_upgrades(arena, base_decl_len, &[])
}

/// Topologically reorder delta declarations in `base_decl_len..arena.decls.len()`,
/// additionally respecting transitive delta dependencies flowing through temporarily
/// upgraded base axioms in `upgraded_base_indices` (and any base declarations referencing them).
pub fn topo_sort_arena_range_with_upgrades(
    arena: &mut GlobalArena,
    base_decl_len: usize,
    upgraded_base_indices: &[usize],
) -> Result<(), KernelError> {
    if base_decl_len == 0 {
        return topo_sort_olean_arena(arena);
    }
    if base_decl_len > arena.decls.len() {
        return Err(KernelError::new(
            "INVALID_BASE_DECL",
            format!(
                "base_decl_len {base_decl_len} exceeds arena declaration count {}",
                arena.decls.len()
            ),
        ));
    }
    validate_inductive_block_spans_range(arena, base_decl_len)?;
    let delta_len = arena.decls.len() - base_decl_len;
    if delta_len <= 1 {
        return Ok(());
    }

    let first_block = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) < base_decl_len);

    let mut units: Vec<UnitSpan> = Vec::with_capacity(delta_len);
    let mut unit_of_name: FxHashMap<NameId, usize> =
        FxHashMap::with_capacity_and_hasher(delta_len, Default::default());
    let mut quot_units: [Option<usize>; 4] = [None; 4];

    let mut block_idx = first_block;
    let mut decl_idx = base_decl_len;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                let u_idx = units.len();
                for d in span.types_start..span.recs_end {
                    let name = arena.decls[d as usize].name();
                    unit_of_name.entry(name).or_insert(u_idx);
                }
                units.push(UnitSpan::Block(span));
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            }
        }
        let u_idx = units.len();
        let decl = &arena.decls[decl_idx];
        unit_of_name.entry(decl.name()).or_insert(u_idx);
        if let Decl::Quot { kind, .. } = decl {
            quot_units[quot_kind_rank(*kind)] = Some(u_idx);
        }
        units.push(UnitSpan::Single(decl_idx as u32));
        decl_idx += 1;
    }

    let num_units = units.len();
    if num_units <= 1 {
        return Ok(());
    }
    let min_upgraded_unit = upgraded_base_indices
        .iter()
        .copied()
        .filter(|&idx| idx < base_decl_len)
        .map(|idx| decl_unit_span(arena, idx).0)
        .min()
        .unwrap_or(usize::MAX);
    let mut base_to_delta_memo: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    let mut base_visiting: FxHashSet<usize> = FxHashSet::default();
    let wk = WellKnownNames::from_arena(arena);

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); num_units];
    let mut in_deg: Vec<usize> = vec![0; num_units];
    let mut stack: Vec<ExprId> = Vec::with_capacity(256);
    let mut seen_expr = DirtyBitset::new(arena.num_exprs(), 256);
    let mut seen_dep = DirtyBitset::new(num_units, 64);
    let mut unit_deps: Vec<usize> = Vec::with_capacity(32);

    for (u_idx, &unit) in units.iter().enumerate() {
        stack.clear();
        seen_expr.clear();
        seen_dep.clear();
        unit_deps.clear();

        let mut add_dep = |dep: usize| {
            if dep != u_idx && seen_dep.insert(dep) {
                unit_deps.push(dep);
            }
        };

        push_unit_dep_roots(arena, unit, &mut stack);
        if let UnitSpan::Single(d_idx) = unit {
            if let Decl::Quot { kind, .. } = &arena.decls[d_idx as usize] {
                if let Some(n) = wk.eq {
                    if let Some(&dep) = unit_of_name.get(&n) {
                        add_dep(dep);
                    }
                }
                for &prev in quot_units[..quot_kind_rank(*kind)].iter().flatten() {
                    add_dep(prev);
                }
            }
        }

        let mut add_name_ref = |cname: NameId, resolve_base: bool| {
            if let Some(&dep) = unit_of_name.get(&cname) {
                add_dep(dep);
            } else if resolve_base && min_upgraded_unit < base_decl_len {
                if let Some(did) = arena.get_decl_id(cname) {
                    if (did.0 as usize) < base_decl_len {
                        let (b_unit, _, _) = decl_unit_span(arena, did.0 as usize);
                        if b_unit >= min_upgraded_unit {
                            for req_d in collect_delta_deps_through_base(
                                arena,
                                base_decl_len,
                                min_upgraded_unit,
                                &unit_of_name,
                                b_unit,
                                &mut base_to_delta_memo,
                                &mut base_visiting,
                            ) {
                                add_dep(req_d);
                            }
                        }
                    }
                }
            }
        };

        let lit_flags = visit_expr_dep_names(
            arena,
            &wk,
            &mut stack,
            |idx| seen_expr.insert(idx),
            |cname| add_name_ref(cname, true),
        );
        emit_implicit_wk_deps(&wk, lit_flags, |n| add_name_ref(n, false));

        in_deg[u_idx] = unit_deps.len();
        for &dep in &unit_deps {
            succs[dep].push(u_idx);
        }
    }

    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (u_idx, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(u_idx));
        }
    }

    let mut emit_order: Vec<usize> = Vec::with_capacity(num_units);
    let mut emitted = vec![false; num_units];
    while let Some(Reverse(u_idx)) = ready.pop() {
        emitted[u_idx] = true;
        emit_order.push(u_idx);
        for &v in &succs[u_idx] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(Reverse(v));
            }
        }
    }
    for (u_idx, &was_emitted) in emitted.iter().enumerate() {
        if !was_emitted {
            emit_order.push(u_idx);
        }
    }

    if emit_order.iter().enumerate().all(|(i, &u)| i == u) {
        return Ok(());
    }

    emit_reordered_units(arena, base_decl_len, first_block, &units, &emit_order);
    Ok(())
}

fn validate_inductive_block_spans_range(
    arena: &GlobalArena,
    base_decl_len: usize,
) -> Result<(), KernelError> {
    let first_block = if base_decl_len == 0 {
        0
    } else {
        let fb = arena
            .inductive_blocks
            .partition_point(|s| (s.types_start as usize) < base_decl_len);
        if let Some(prev) = arena.inductive_blocks[..fb]
            .iter()
            .rev()
            .find(|s| s.recs_end > s.types_start)
        {
            if (prev.recs_end as usize) > base_decl_len {
                return Err(KernelError::new(
                    "INVALID_BASE_DECL",
                    format!(
                        "base_decl_len {base_decl_len} splits inductive block {}..{}",
                        prev.types_start, prev.recs_end
                    ),
                ));
            }
        }
        fb
    };
    let mut block_idx = first_block;
    let mut decl_idx = base_decl_len;
    while decl_idx < arena.decls.len() {
        if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
            if span.types_start as usize == decl_idx {
                if !(span.types_start <= span.types_end
                    && span.types_end == span.ctors_start
                    && span.ctors_start <= span.ctors_end
                    && span.ctors_end == span.recs_start
                    && span.recs_start <= span.recs_end
                    && (span.recs_end as usize) <= arena.decls.len())
                {
                    return Err(KernelError::new(
                        "INVALID_IND_BLOCK_SPAN",
                        "malformed inductive block slice bounds",
                    ));
                }
                if span.types_start == span.types_end {
                    return Err(KernelError::new(
                        "IND_EMPTY_BLOCK",
                        "inductive block must contain at least one inductive type",
                    ));
                }
                for idx in span.types_start..span.types_end {
                    if !matches!(arena.decls[idx as usize], Decl::Inductive(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Inductive decl in types slice",
                        ));
                    }
                }
                for idx in span.ctors_start..span.ctors_end {
                    if !matches!(arena.decls[idx as usize], Decl::Constructor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Constructor decl in ctors slice",
                        ));
                    }
                }
                for idx in span.recs_start..span.recs_end {
                    if !matches!(arena.decls[idx as usize], Decl::Recursor(_)) {
                        return Err(KernelError::new(
                            "INVALID_IND_BLOCK_SPAN",
                            "expected Recursor decl in recs slice",
                        ));
                    }
                }
                decl_idx = span.recs_end as usize;
                block_idx += 1;
                continue;
            } else if (span.types_start as usize) < decl_idx {
                return Err(KernelError::new(
                    "INVALID_IND_BLOCK_SPAN",
                    "inductive block span out of order",
                ));
            }
        }
        if matches!(
            arena.decls[decl_idx],
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "ORPHAN_IND_DECL",
                "inductive/constructor/recursor declaration outside inductive block",
            ));
        }
        decl_idx += 1;
    }
    if block_idx != arena.inductive_blocks.len() {
        return Err(KernelError::new(
            "INVALID_IND_BLOCK_SPAN",
            "unconsumed inductive block spans",
        ));
    }
    Ok(())
}

pub fn validate_inductive_block_spans(arena: &GlobalArena) -> Result<(), KernelError> {
    validate_inductive_block_spans_range(arena, 0)
}

#[derive(Clone, Copy, Debug)]
struct ElidedDepChunk {
    slot: u32,
    start: u32,
    len: u32,
    next: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ElidedDepsCheckpoint {
    heads_len: usize,
    chunks_len: usize,
    pool_len: usize,
    upward_edges_len: usize,
}

/// Precomputed direct unit dependencies of one lazy wave's theorem proofs.
pub(crate) struct WaveTheoremDeps {
    pub(crate) entries: Vec<(usize, Vec<u32>)>,
    pub(crate) upward_edges: Vec<(u32, u32)>,
    /// Optional exact declaration-index dependencies per theorem slot (matching `LazyAxiomTracker`)
    /// collected in the same pass when requested by the caller.
    pub(crate) exact_decl_deps: Vec<(usize, Vec<usize>)>,
}

/// Collect direct unit dependencies of every materialized theorem slot and extra theorem
/// in one pass (parallelized across `workers` when `native-io` is enabled), accepting optional
/// dense `arena_decl_by_name` (`NameId -> decl_idx | u32::MAX`) and `decl_unit_start`
/// (`decl_idx -> unit_start`) tables, and optionally capturing exact declaration-index
/// dependencies (`exact_decl_deps`) in the same parallel pass for `LazyAxiomTracker`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_wave_theorem_deps_indexed(
    arena: &GlobalArena,
    slots: &[usize],
    extra_theorems: &[Decl],
    workers: usize,
    arena_decl_by_name: Option<&[u32]>,
    decl_unit_start: Option<&[u32]>,
    collect_exact_decl_deps: bool,
) -> WaveTheoremDeps {
    let mut tasks: Vec<(usize, ExprId)> = Vec::with_capacity(slots.len() + extra_theorems.len());
    for &slot in slots {
        if let Some(Decl::Theorem { val, .. }) = arena.decls.get(slot) {
            tasks.push((slot, *val));
        }
    }
    for extra in extra_theorems {
        if let Decl::Theorem { name, val, .. } = extra {
            if let Some(did) = arena.get_decl_id(*name) {
                tasks.push((did.0 as usize, *val));
            }
        }
    }
    if tasks.is_empty() {
        return WaveTheoremDeps {
            entries: Vec::new(),
            upward_edges: Vec::new(),
            exact_decl_deps: Vec::new(),
        };
    }
    let wk = WellKnownNames::from_arena(arena);
    let num_decls = arena.decls.len();
    let num_exprs = arena.num_exprs();
    type DepScanChunk = (
        Vec<(usize, Vec<u32>)>,
        Vec<(u32, u32)>,
        Vec<(usize, Vec<usize>)>,
    );
    let scan_slice = |slice: &[(usize, ExprId)]| -> DepScanChunk {
        let mut expr_stack: Vec<ExprId> = Vec::with_capacity(256);
        let mut seen_expr = DirtyBitset::new(num_exprs, 256);
        let mut seen_unit = DirtyBitset::new(num_decls, 64);
        let mut seen_decl = if collect_exact_decl_deps {
            DirtyBitset::new(num_decls, 64)
        } else {
            DirtyBitset::new(0, 0)
        };
        let mut out: Vec<(usize, Vec<u32>)> = Vec::with_capacity(slice.len());
        let mut upward_edges: Vec<(u32, u32)> = Vec::new();
        let mut exact_out: Vec<(usize, Vec<usize>)> = if collect_exact_decl_deps {
            Vec::with_capacity(slice.len())
        } else {
            Vec::new()
        };

        for &(slot, val) in slice {
            expr_stack.clear();
            seen_expr.clear();
            seen_unit.clear();
            if collect_exact_decl_deps {
                seen_decl.clear();
            }
            let mut deps: Vec<u32> = Vec::new();
            let mut exact_deps: Vec<usize> = Vec::new();
            expr_stack.push(val);
            let slot_u32 = slot as u32;

            let mut add_name_dep = |cname: NameId, exact_only: bool| {
                if let Some(did) = lookup_decl_id_indexed(arena, arena_decl_by_name, cname) {
                    if !exact_only {
                        let dep_u32 = lookup_unit_start_indexed(arena, decl_unit_start, did) as u32;
                        if seen_unit.insert(dep_u32 as usize) {
                            if dep_u32 >= slot_u32 {
                                upward_edges.push((slot_u32, dep_u32));
                            }
                            deps.push(dep_u32);
                        }
                    }
                    if collect_exact_decl_deps && seen_decl.insert(did) {
                        exact_deps.push(did);
                    }
                }
            };

            let (saw_lit_nat, saw_lit_str, saw_lit_bytes, saw_nat_cmp) = visit_expr_dep_names(
                arena,
                &wk,
                &mut expr_stack,
                |idx| seen_expr.insert(idx),
                |cname| add_name_dep(cname, false),
            );
            emit_implicit_wk_deps(
                &wk,
                (saw_lit_nat, saw_lit_str, saw_lit_bytes, saw_nat_cmp),
                |n| add_name_dep(n, false),
            );
            if collect_exact_decl_deps {
                if saw_lit_nat {
                    for n in [wk.nat_zero, wk.nat_succ].into_iter().flatten() {
                        add_name_dep(n, true);
                    }
                }
                if saw_lit_str || saw_lit_bytes {
                    for n in [wk.list_nil, wk.list_cons, wk.nat_zero, wk.nat_succ]
                        .into_iter()
                        .flatten()
                    {
                        add_name_dep(n, true);
                    }
                }
                if saw_nat_cmp {
                    for n in [wk.bool_true, wk.bool_false].into_iter().flatten() {
                        add_name_dep(n, true);
                    }
                }
            }
            if !deps.is_empty() {
                out.push((slot, deps));
            }
            if collect_exact_decl_deps && !exact_deps.is_empty() {
                exact_out.push((slot, exact_deps));
            }
        }
        (out, upward_edges, exact_out)
    };

    #[cfg(feature = "native-io")]
    {
        let eff = workers.min(tasks.len() / 64).clamp(1, 32);
        if eff > 1 {
            let chunk_len = tasks.len().div_ceil(eff);
            let parts: Vec<DepScanChunk> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(eff);
                for chunk in tasks.chunks(chunk_len) {
                    handles.push(scope.spawn(move || scan_slice(chunk)));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("wave dep scan worker panicked"))
                    .collect()
            });
            let total_entries: usize = parts.iter().map(|(v, _, _)| v.len()).sum();
            let total_exact: usize = parts.iter().map(|(_, _, e)| e.len()).sum();
            let mut entries = Vec::with_capacity(total_entries);
            let mut upward_edges = Vec::new();
            let mut exact_decl_deps = Vec::with_capacity(total_exact);
            for (part, part_upward, part_exact) in parts {
                upward_edges.extend(part_upward);
                entries.extend(part);
                exact_decl_deps.extend(part_exact);
            }
            return WaveTheoremDeps {
                entries,
                upward_edges,
                exact_decl_deps,
            };
        }
    }
    #[cfg(not(feature = "native-io"))]
    let _ = workers;

    let (entries, upward_edges, exact_decl_deps) = scan_slice(&tasks);
    WaveTheoremDeps {
        entries,
        upward_edges,
        exact_decl_deps,
    }
}

/// Compact flat-pool dependency graph retaining direct unit dependencies of verified theorem
/// proof bodies (`val`) after Phase-D demotion & rollback strips them from `GlobalArena`.
///
/// This guarantees cross-wave cycle detection remains 100% sound even if a later wave upgrades
/// an earlier `Decl::Axiom` to a `Decl::Theorem` (or adds a re-exported `extra_theorem` proof
/// body) that transitively references an already-stripped earlier theorem (`A -> ... -> T -> A`).
#[derive(Default)]
pub(crate) struct ElidedProofDepGraph {
    heads: Vec<u32>,
    chunks: Vec<ElidedDepChunk>,
    pool: Vec<u32>,
    upward_edges: Vec<(u32, u32)>,
    /// Incrementally merged disjoint upward intervals from `upward_edges[..merged_upward_len]`,
    /// avoiding O(waves²) re-sorting of all prior waves' upward edges on every wave.
    merged_upward: Vec<(u32, u32)>,
    merged_upward_len: usize,
}

fn merge_sorted_intervals(raw: &mut [(u32, u32)]) -> Vec<(u32, u32)> {
    raw.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(raw.len().min(64));
    for &(l, r) in raw.iter() {
        if let Some(last) = merged.last_mut() {
            if l <= last.1 {
                if r > last.1 {
                    last.1 = r;
                }
                continue;
            }
        }
        merged.push((l, r));
    }
    merged
}

impl ElidedProofDepGraph {
    fn push_chunk(&mut self, slot: usize, deps: &[u32]) {
        if deps.is_empty() {
            return;
        }
        if slot >= self.heads.len() {
            self.heads.resize(slot + 1, u32::MAX);
        }
        let start = self.pool.len() as u32;
        let len = deps.len() as u32;
        self.pool.extend_from_slice(deps);
        let chunk_idx = self.chunks.len() as u32;
        let prev = self.heads[slot];
        self.chunks.push(ElidedDepChunk {
            slot: slot as u32,
            start,
            len,
            next: prev,
        });
        self.heads[slot] = chunk_idx;
    }

    /// Record precomputed theorem proof dependencies from `collect_wave_theorem_deps`
    /// without re-traversing expression ASTs.
    pub(crate) fn record_precomputed(&mut self, wave: &WaveTheoremDeps) {
        if !wave.upward_edges.is_empty() {
            let prev_len = self.upward_edges.len();
            self.upward_edges.extend_from_slice(&wave.upward_edges);
            if self.merged_upward_len == prev_len {
                let mut combined =
                    Vec::with_capacity(self.merged_upward.len() + wave.upward_edges.len());
                combined.extend_from_slice(&self.merged_upward);
                combined.extend_from_slice(&wave.upward_edges);
                self.merged_upward = merge_sorted_intervals(&mut combined);
            } else {
                let mut all = self.upward_edges.clone();
                self.merged_upward = merge_sorted_intervals(&mut all);
            }
            self.merged_upward_len = self.upward_edges.len();
        }
        for (slot, deps) in &wave.entries {
            self.push_chunk(*slot, deps);
        }
    }

    pub(crate) fn record_theorem_vals(
        &mut self,
        arena: &GlobalArena,
        slots: &[usize],
        extra_theorems: &[Decl],
    ) {
        if slots.is_empty() && extra_theorems.is_empty() {
            return;
        }
        let wk = WellKnownNames::from_arena(arena);
        let mut expr_stack: Vec<ExprId> = Vec::new();
        let mut seen_exprs: FxHashSet<usize> = FxHashSet::default();
        let mut seen_units: FxHashSet<u32> = FxHashSet::default();
        let mut deps: Vec<u32> = Vec::new();

        let mut record_one = |slot: usize, val: ExprId| {
            expr_stack.clear();
            seen_exprs.clear();
            seen_units.clear();
            deps.clear();
            expr_stack.push(val);

            let mut add_name_dep = |cname: NameId| {
                if let Some(did) = arena.get_decl_id(cname) {
                    let dep_u32 = decl_unit_span(arena, did.0 as usize).0 as u32;
                    if seen_units.insert(dep_u32) {
                        deps.push(dep_u32);
                    }
                }
            };

            let lit_flags = visit_expr_dep_names(
                arena,
                &wk,
                &mut expr_stack,
                |idx| seen_exprs.insert(idx),
                &mut add_name_dep,
            );
            emit_implicit_wk_deps(&wk, lit_flags, &mut add_name_dep);

            if deps.is_empty() {
                return;
            }
            let slot_u32 = slot as u32;
            for &dep in &deps {
                if dep >= slot_u32 {
                    self.upward_edges.push((slot_u32, dep));
                }
            }
            self.push_chunk(slot, &deps);
        };

        for &slot in slots {
            if let Some(Decl::Theorem { val, .. }) = arena.decls.get(slot) {
                record_one(slot, *val);
            }
        }
        for extra in extra_theorems {
            if let Decl::Theorem { name, val, .. } = extra {
                if let Some(did) = arena.get_decl_id(*name) {
                    record_one(did.0 as usize, *val);
                }
            }
        }
    }

    pub(crate) fn export_entries(&self) -> Vec<(u32, Vec<u32>)> {
        let mut out = Vec::new();
        for (slot, &head) in self.heads.iter().enumerate() {
            if head == u32::MAX {
                continue;
            }
            let mut deps = Vec::new();
            let mut cur = head;
            while cur != u32::MAX {
                let chunk = self.chunks[cur as usize];
                let start = chunk.start as usize;
                let end = start + chunk.len as usize;
                deps.extend_from_slice(&self.pool[start..end]);
                cur = chunk.next;
            }
            deps.sort_unstable();
            deps.dedup();
            if !deps.is_empty() {
                out.push((slot as u32, deps));
            }
        }
        out
    }

    pub(crate) fn from_entries(
        arena: &GlobalArena,
        entries: &[(u32, Vec<u32>)],
    ) -> Result<Self, KernelError> {
        let decl_count = arena.decls.len();
        let mut graph = Self::default();
        let mut max_slot = 0usize;
        let mut total_deps = 0usize;
        let mut upward_count = 0usize;
        for (slot, deps) in entries {
            let slot_u32 = *slot;
            let slot_usize = slot_u32 as usize;
            if slot_usize >= decl_count {
                return Err(KernelError::new(
                    "SNAPSHOT_CORRUPT",
                    "elided proof dependency slot out of bounds",
                ));
            }
            if decl_unit_span(arena, slot_usize).2 {
                return Err(KernelError::new(
                    "SNAPSHOT_CORRUPT",
                    format!(
                        "elided proof dependency slot {slot_u32} lies inside an inductive block"
                    ),
                ));
            }
            for &dep in deps {
                let dep_usize = dep as usize;
                if dep_usize >= decl_count {
                    return Err(KernelError::new(
                        "SNAPSHOT_CORRUPT",
                        "elided proof dependency target out of bounds",
                    ));
                }
                if dep == slot_u32 {
                    return Err(KernelError::new(
                        "SNAPSHOT_CORRUPT",
                        format!("elided proof dependency self-loop at slot {slot_u32}"),
                    ));
                }
                if decl_unit_span(arena, dep_usize).0 != dep_usize {
                    return Err(KernelError::new(
                        "SNAPSHOT_CORRUPT",
                        format!(
                            "elided proof dependency target {dep} is not a canonical declaration unit start"
                        ),
                    ));
                }
                if dep > slot_u32 {
                    upward_count = upward_count.checked_add(1).ok_or_else(|| {
                        KernelError::new(
                            "SNAPSHOT_CORRUPT",
                            "elided proof upward edge count overflow",
                        )
                    })?;
                }
            }
            if !deps.is_empty() {
                max_slot = max_slot.max(slot_usize + 1);
                total_deps = total_deps.checked_add(deps.len()).ok_or_else(|| {
                    KernelError::new("SNAPSHOT_CORRUPT", "elided proof dependency count overflow")
                })?;
            }
        }
        if max_slot == 0 {
            return Ok(graph);
        }
        graph.heads.try_reserve_exact(max_slot).map_err(|_| {
            KernelError::new("SNAPSHOT_CORRUPT", "elided proof heads allocation failed")
        })?;
        graph.heads.resize(max_slot, u32::MAX);
        graph.chunks.try_reserve_exact(entries.len()).map_err(|_| {
            KernelError::new("SNAPSHOT_CORRUPT", "elided proof chunks allocation failed")
        })?;
        graph.pool.try_reserve_exact(total_deps).map_err(|_| {
            KernelError::new("SNAPSHOT_CORRUPT", "elided proof pool allocation failed")
        })?;
        graph
            .upward_edges
            .try_reserve_exact(upward_count)
            .map_err(|_| {
                KernelError::new(
                    "SNAPSHOT_CORRUPT",
                    "elided proof upward edges allocation failed",
                )
            })?;
        for (slot, deps) in entries {
            if deps.is_empty() {
                continue;
            }
            let slot_u32 = *slot;
            let start = u32::try_from(graph.pool.len()).map_err(|_| {
                KernelError::new("SNAPSHOT_CORRUPT", "elided proof dependency pool overflow")
            })?;
            let len = u32::try_from(deps.len()).map_err(|_| {
                KernelError::new("SNAPSHOT_CORRUPT", "elided proof dependency count overflow")
            })?;
            let _end = start.checked_add(len).ok_or_else(|| {
                KernelError::new("SNAPSHOT_CORRUPT", "elided proof dependency span overflow")
            })?;
            for &dep in deps {
                if dep > slot_u32 {
                    graph.upward_edges.push((slot_u32, dep));
                }
            }
            graph.pool.extend_from_slice(deps);
            let chunk_idx = u32::try_from(graph.chunks.len()).map_err(|_| {
                KernelError::new("SNAPSHOT_CORRUPT", "elided proof chunk index overflow")
            })?;
            let prev = graph.heads[slot_u32 as usize];
            graph.chunks.push(ElidedDepChunk {
                slot: slot_u32,
                start,
                len,
                next: prev,
            });
            graph.heads[slot_u32 as usize] = chunk_idx;
        }
        Ok(graph)
    }

    pub(crate) fn checkpoint(&self) -> ElidedDepsCheckpoint {
        ElidedDepsCheckpoint {
            heads_len: self.heads.len(),
            chunks_len: self.chunks.len(),
            pool_len: self.pool.len(),
            upward_edges_len: self.upward_edges.len(),
        }
    }

    pub(crate) fn rollback(&mut self, ckpt: ElidedDepsCheckpoint) {
        if self.chunks.len() > ckpt.chunks_len {
            for idx in (ckpt.chunks_len..self.chunks.len()).rev() {
                let chunk = self.chunks[idx];
                let slot = chunk.slot as usize;
                if slot < self.heads.len() {
                    self.heads[slot] = chunk.next;
                }
            }
            self.chunks.truncate(ckpt.chunks_len);
        }
        self.heads.truncate(ckpt.heads_len);
        self.pool.truncate(ckpt.pool_len);
        self.upward_edges.truncate(ckpt.upward_edges_len);
        if self.merged_upward_len != self.upward_edges.len() {
            let mut raw = self.upward_edges.clone();
            self.merged_upward = merge_sorted_intervals(&mut raw);
            self.merged_upward_len = self.upward_edges.len();
        }
    }

    fn extend_deps_for_decl_with(
        &self,
        decl_idx: usize,
        min_unit_start: usize,
        mut on_dep: impl FnMut(usize),
    ) {
        let mut cur = self.heads.get(decl_idx).copied().unwrap_or(u32::MAX);
        while cur != u32::MAX {
            let chunk = self.chunks[cur as usize];
            let start = chunk.start as usize;
            let end = start + chunk.len as usize;
            for &dep_u32 in &self.pool[start..end] {
                let dep = dep_u32 as usize;
                if dep >= min_unit_start {
                    on_dep(dep);
                }
            }
            cur = chunk.next;
        }
    }
}

/// Sound, exact cycle detection for a streaming lazy wave using the upward-closure interval
/// bound theorem:
/// - All durable declarations (already verified by `verify_wave_durable`) satisfy `dep < unit`,
///   so the ONLY edges `(x -> y)` with `y >= x` in the entire arena come from
///   `elided_proof_deps.upward_edges ∪ wave_deps.upward_edges`.
/// - Merging all upward edges `[x, y]` into disjoint sorted intervals `[L_i, R_i]` gives for
///   every vertex `u` its exact backward-climbing lower bound `lo(u)` (`L_i` if `u ∈ [L_i, R_i]`,
///   else `u`). No vertex `< lo(u)` can ever reach `u`.
/// - Therefore, a wave theorem at `u` can only close a cycle if it has a new edge `(u -> v)`
///   with `v >= lo(u)`, and any cycle through `u` must remain strictly within `[lo(u), N)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_wave_theorem_cycles_with_deps(
    arena: &GlobalArena,
    materialized_theorem_slots: &[usize],
    extra_theorems: &[Decl],
    wave_deps: &WaveTheoremDeps,
    elided_proof_deps: &ElidedProofDepGraph,
    arena_decl_by_name: Option<&[u32]>,
    decl_unit_start: Option<&[u32]>,
) -> Result<(), KernelOutcome> {
    let base_intervals =
        if elided_proof_deps.merged_upward_len == elided_proof_deps.upward_edges.len() {
            &elided_proof_deps.merged_upward
        } else {
            &elided_proof_deps.upward_edges
        };
    let total_upward = base_intervals.len() + wave_deps.upward_edges.len();
    if total_upward == 0 || wave_deps.entries.is_empty() {
        return Ok(());
    }

    let mut raw_intervals: Vec<(u32, u32)> = Vec::with_capacity(total_upward);
    raw_intervals.extend_from_slice(base_intervals);
    raw_intervals.extend_from_slice(&wave_deps.upward_edges);
    let merged = merge_sorted_intervals(&mut raw_intervals);

    let lo_of = |u: u32| -> u32 {
        let pos = merged.partition_point(|&(l, _)| l <= u);
        if pos > 0 && u <= merged[pos - 1].1 {
            merged[pos - 1].0
        } else {
            u
        }
    };

    // Group suspect units by their exact `lo(u)` bound so an unrelated early-wave local upward
    // cluster never drags a later wave's DFS down to slot 0.
    let mut suspects_by_lo: FxHashMap<u32, Vec<usize>> = FxHashMap::default();
    let mut seen_suspect: FxHashSet<usize> = FxHashSet::default();
    for (slot, deps) in &wave_deps.entries {
        let slot_u32 = *slot as u32;
        let lo = lo_of(slot_u32);
        if deps.iter().any(|&dep| dep >= lo) && seen_suspect.insert(*slot) {
            suspects_by_lo.entry(lo).or_default().push(*slot);
        }
    }
    if suspects_by_lo.is_empty() {
        return Ok(());
    }

    let num_decls = arena.decls.len();
    let num_exprs = arena.num_exprs();
    let wk = WellKnownNames::from_arena(arena);

    // Index all already-scanned theorem `val` deps from `wave_deps.entries` so the cycle DFS
    // NEVER re-traverses any wave theorem proof body (`val`) single-threaded!
    let mut val_precomputed_bits: Vec<u64> = vec![0u64; num_decls.div_ceil(64)];
    for &slot in materialized_theorem_slots {
        if slot < num_decls {
            val_precomputed_bits[slot >> 6] |= 1u64 << (slot & 63);
        }
    }
    let mut wave_entry_head: Vec<u32> = vec![u32::MAX; num_decls];
    let mut wave_entry_next: Vec<u32> = Vec::with_capacity(wave_deps.entries.len());
    for (eidx, &(slot, _)) in wave_deps.entries.iter().enumerate() {
        let prev = wave_entry_head[slot];
        wave_entry_next.push(prev);
        wave_entry_head[slot] = eidx as u32;
    }

    let mut extra_by_idx: FxHashMap<usize, Vec<&Decl>> = FxHashMap::default();
    for extra in extra_theorems {
        if let Some(did) = arena.get_decl_id(extra.name()) {
            extra_by_idx.entry(did.0 as usize).or_default().push(extra);
        }
    }

    let mut groups: Vec<(u32, Vec<usize>)> = suspects_by_lo.into_iter().collect();
    groups.sort_unstable_by_key(|&(lo, _)| lo);

    // Reusable DFS scratch shared across ascending `lo` groups: any vertex proven acyclic (`color == 2`)
    // under a smaller `lo_1` has no cycle in `[lo_1, N) ⊇ [lo_2, N)`, so `color == 2` stays valid!
    let mut color: Vec<u8> = vec![0u8; num_decls];
    let mut dfs_stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    let mut expr_stack: Vec<ExprId> = Vec::with_capacity(128);
    let mut seen_expr = DirtyBitset::new(num_exprs, 128);
    let mut seen_unit = DirtyBitset::new(num_decls, 64);

    for (lo, units) in groups {
        let min_unit_start = lo as usize;
        let mut collect_merged_unit_deps = |unit_start: usize| -> Vec<usize> {
            let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
            let skip_main_unit = unit_is_unsafe_block(arena, u_start, u_end, is_ind_block);
            seen_unit.clear();
            let mut deps = Vec::new();
            for idx in u_start..u_end {
                if !skip_main_unit {
                    let decl = &arena.decls[idx];
                    let val_precomputed =
                        (val_precomputed_bits[idx >> 6] & (1u64 << (idx & 63))) != 0;
                    collect_decl_unit_deps_fast(
                        arena,
                        &wk,
                        decl,
                        val_precomputed,
                        u_start,
                        is_ind_block,
                        min_unit_start,
                        arena_decl_by_name,
                        decl_unit_start,
                        &mut expr_stack,
                        &mut seen_expr,
                        &mut seen_unit,
                        &mut deps,
                    );
                }
                // Merge precomputed wave theorem `val` deps (both primary and extra_theorems) in O(deg).
                let mut cur = wave_entry_head[idx];
                while cur != u32::MAX {
                    for &dep_u32 in &wave_deps.entries[cur as usize].1 {
                        let dep = dep_u32 as usize;
                        if dep >= min_unit_start
                            && !(is_ind_block && dep == u_start)
                            && seen_unit.insert(dep)
                        {
                            deps.push(dep);
                        }
                    }
                    cur = wave_entry_next[cur as usize];
                }
                elided_proof_deps.extend_deps_for_decl_with(idx, min_unit_start, |dep| {
                    if seen_unit.insert(dep) {
                        deps.push(dep);
                    }
                });
                if let Some(extras) = extra_by_idx.get(&idx) {
                    for extra in extras {
                        // `extra`'s `val` deps are already precomputed in `wave_deps.entries`;
                        // scan only its type signature (`skip_theorem_val = true`).
                        collect_decl_unit_deps_fast(
                            arena,
                            &wk,
                            extra,
                            true,
                            u_start,
                            false,
                            min_unit_start,
                            arena_decl_by_name,
                            decl_unit_start,
                            &mut expr_stack,
                            &mut seen_expr,
                            &mut seen_unit,
                            &mut deps,
                        );
                    }
                }
            }
            deps
        };

        for &start_unit in &units {
            if color[start_unit] == 2 {
                continue;
            }
            color[start_unit] = 1;
            dfs_stack.push((start_unit, collect_merged_unit_deps(start_unit), 0));
            while let Some((node, deps, next_pos)) = dfs_stack.last_mut() {
                if *next_pos < deps.len() {
                    let dep = deps[*next_pos];
                    *next_pos += 1;
                    match color[dep] {
                        1 => {
                            let name = format_name(arena, arena.decls[start_unit].name());
                            let mut err = KernelError::new(
                                "CYCLIC_DECL",
                                format!("cyclic dependency involving {name}"),
                            );
                            prefix_decl_name(&mut err, &name);
                            return Err(KernelOutcome::Rejected(err));
                        }
                        2 => continue,
                        _ => {
                            color[dep] = 1;
                            dfs_stack.push((dep, collect_merged_unit_deps(dep), 0));
                        }
                    }
                } else {
                    let finished = *node;
                    color[finished] = 2;
                    dfs_stack.pop();
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_decl_unit_deps_fast(
    arena: &GlobalArena,
    wk: &WellKnownNames,
    decl: &Decl,
    skip_theorem_val: bool,
    unit_start: usize,
    is_inductive_block: bool,
    min_unit_start: usize,
    arena_decl_by_name: Option<&[u32]>,
    decl_unit_start: Option<&[u32]>,
    stack: &mut Vec<ExprId>,
    seen_expr: &mut DirtyBitset,
    seen_unit: &mut DirtyBitset,
    out: &mut Vec<usize>,
) {
    stack.clear();
    seen_expr.clear();
    push_decl_dep_roots(arena, decl, skip_theorem_val, stack);

    let mut add_name_dep = |cname: NameId| {
        if let Some(did) = lookup_decl_id_indexed(arena, arena_decl_by_name, cname) {
            let dep_unit = lookup_unit_start_indexed(arena, decl_unit_start, did);
            if dep_unit >= min_unit_start
                && !(is_inductive_block && dep_unit == unit_start)
                && seen_unit.insert(dep_unit)
            {
                out.push(dep_unit);
            }
        }
    };

    if matches!(decl, Decl::Quot { .. }) {
        if let Some(eq_name) = wk.eq {
            add_name_dep(eq_name);
        }
    }

    let lit_flags = visit_expr_dep_names(
        arena,
        wk,
        stack,
        |idx| seen_expr.insert(idx),
        &mut add_name_dep,
    );
    emit_implicit_wk_deps(wk, lit_flags, &mut add_name_dep);
}

pub(crate) fn check_wave_theorem_cycles(
    arena: &GlobalArena,
    wave_decl_start: usize,
    materialized_theorem_slots: &[usize],
    extra_theorems: &[Decl],
    elided_proof_deps: &ElidedProofDepGraph,
) -> Result<(), KernelOutcome> {
    if materialized_theorem_slots.is_empty() && extra_theorems.is_empty() {
        return Ok(());
    }
    let mut extra_by_idx: FxHashMap<usize, Vec<&Decl>> = FxHashMap::default();
    let mut wave_start_units: Vec<usize> = Vec::new();
    let mut cross_wave_start_units: Vec<usize> = Vec::new();
    let mut start_seen: FxHashSet<usize> = FxHashSet::default();
    for &idx in materialized_theorem_slots {
        let (unit_start, _, _) = decl_unit_span(arena, idx);
        if start_seen.insert(unit_start) {
            if unit_start >= wave_decl_start {
                wave_start_units.push(unit_start);
            } else {
                cross_wave_start_units.push(unit_start);
            }
        }
    }
    for extra in extra_theorems {
        if let Some(did) = arena.get_decl_id(extra.name()) {
            let idx = did.0 as usize;
            let (unit_start, _, _) = decl_unit_span(arena, idx);
            extra_by_idx.entry(idx).or_default().push(extra);
            if start_seen.insert(unit_start) {
                if unit_start >= wave_decl_start {
                    wave_start_units.push(unit_start);
                } else {
                    cross_wave_start_units.push(unit_start);
                }
            }
        }
    }

    if !wave_start_units.is_empty() {
        run_wave_cycle_dfs(
            arena,
            &wave_start_units,
            wave_decl_start,
            &extra_by_idx,
            elided_proof_deps,
        )?;
    }
    if !cross_wave_start_units.is_empty() {
        // Cross-wave axiom upgrades or re-exported extra theorems (`unit_start < wave_decl_start`)
        // can close cycles dipping below `unit_start` (through forward intra-wave proof edges or
        // earlier-wave stripped theorems retained in `elided_proof_deps`), so traverse all units
        // (`min_unit_start = 0`) starting strictly from the cross-wave units.
        run_wave_cycle_dfs(
            arena,
            &cross_wave_start_units,
            0,
            &extra_by_idx,
            elided_proof_deps,
        )?;
    }
    Ok(())
}

fn run_wave_cycle_dfs(
    arena: &GlobalArena,
    start_units: &[usize],
    min_unit_start: usize,
    extra_by_idx: &FxHashMap<usize, Vec<&Decl>>,
    elided_proof_deps: &ElidedProofDepGraph,
) -> Result<(), KernelOutcome> {
    let collect_merged_unit_deps = |unit_start: usize| -> Vec<usize> {
        let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
        let skip_main_unit = unit_is_unsafe_block(arena, u_start, u_end, is_ind_block);
        let mut seen_units = FxHashSet::default();
        let mut deps = Vec::new();
        for idx in u_start..u_end {
            if !skip_main_unit {
                collect_decl_unit_deps(
                    arena,
                    &arena.decls[idx],
                    u_start,
                    is_ind_block,
                    min_unit_start,
                    &mut seen_units,
                    &mut deps,
                );
            }
            elided_proof_deps.extend_deps_for_decl_with(idx, min_unit_start, |dep| {
                if seen_units.insert(dep) {
                    deps.push(dep);
                }
            });
            if let Some(extras) = extra_by_idx.get(&idx) {
                for extra in extras {
                    collect_decl_unit_deps(
                        arena,
                        extra,
                        u_start,
                        false,
                        min_unit_start,
                        &mut seen_units,
                        &mut deps,
                    );
                }
            }
        }
        deps
    };

    // Explicit iterative 3-color DFS over all unit dependencies (materialized theorems +
    // duplicate/re-exported extra theorem bodies + retained elided proof edges from prior waves)
    // with `unit_start >= min_unit_start` (1 = Gray active path, 2 = Black proven acyclic).
    let mut color: FxHashMap<usize, u8> = FxHashMap::default();
    let mut dfs_stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &start_unit in start_units {
        if color.get(&start_unit).copied().unwrap_or(0) == 2 {
            continue;
        }
        color.insert(start_unit, 1);
        dfs_stack.push((start_unit, collect_merged_unit_deps(start_unit), 0));
        while let Some((node, deps, next_pos)) = dfs_stack.last_mut() {
            if *next_pos < deps.len() {
                let dep = deps[*next_pos];
                *next_pos += 1;
                match color.get(&dep).copied().unwrap_or(0) {
                    1 => {
                        let name = format_name(arena, arena.decls[start_unit].name());
                        let mut err = KernelError::new(
                            "CYCLIC_DECL",
                            format!("cyclic dependency involving {name}"),
                        );
                        prefix_decl_name(&mut err, &name);
                        return Err(KernelOutcome::Rejected(err));
                    }
                    2 => continue,
                    _ => {
                        color.insert(dep, 1);
                        dfs_stack.push((dep, collect_merged_unit_deps(dep), 0));
                    }
                }
            } else {
                let finished = *node;
                color.insert(finished, 2);
                dfs_stack.pop();
            }
        }
    }
    Ok(())
}

/// Map a declaration index to its atomic unit `(unit_start, unit_end, is_inductive_block)`.
/// Matches `DeclDag` and `topo_sort_olean_arena`, which treat each `InductiveBlockSpan`
/// as one indivisible node whose internal references (e.g. `Nat.rec` referencing `Nat.rec`
/// or `Nat.succ` referencing `Nat`) are legal intra-block recursion, not theorem cycles.
pub(crate) fn decl_unit_span(arena: &GlobalArena, decl_idx: usize) -> (usize, usize, bool) {
    let n_decls = arena.decls.len();
    let pos = arena
        .inductive_blocks
        .partition_point(|s| (s.types_start as usize) <= decl_idx);
    if pos > 0 {
        let span = arena.inductive_blocks[pos - 1];
        let u_start = span.types_start as usize;
        let u_end = (span.recs_end as usize).min(n_decls);
        if u_start <= decl_idx && decl_idx < u_end {
            return (u_start, u_end, true);
        }
    }
    let clamped = decl_idx.min(n_decls);
    (clamped, clamped.saturating_add(1).min(n_decls), false)
}

fn collect_decl_unit_deps(
    arena: &GlobalArena,
    decl: &Decl,
    unit_start: usize,
    is_inductive_block: bool,
    min_unit_start: usize,
    seen_units: &mut FxHashSet<usize>,
    out: &mut Vec<usize>,
) {
    let mut stack: Vec<ExprId> = Vec::new();
    push_decl_dep_roots(arena, decl, false, &mut stack);

    let mut add_name_dep = |cname: NameId| {
        if let Some(did) = arena.get_decl_id(cname) {
            let d_idx = did.0 as usize;
            if d_idx >= arena.decls.len() {
                return;
            }
            let (dep_unit, _, _) = decl_unit_span(arena, d_idx);
            if dep_unit >= min_unit_start
                && !(is_inductive_block && dep_unit == unit_start)
                && seen_units.insert(dep_unit)
            {
                out.push(dep_unit);
            }
        }
    };

    let wk = WellKnownNames::from_arena(arena);
    if matches!(decl, Decl::Quot { .. }) {
        if let Some(eq_name) = wk.eq {
            add_name_dep(eq_name);
        }
    }

    let mut seen_exprs: FxHashSet<usize> = FxHashSet::default();
    let lit_flags = visit_expr_dep_names(
        arena,
        &wk,
        &mut stack,
        |idx| seen_exprs.insert(idx),
        &mut add_name_dep,
    );
    emit_implicit_wk_deps(&wk, lit_flags, &mut add_name_dep);
}

fn unit_is_unsafe_block(
    arena: &GlobalArena,
    u_start: usize,
    u_end: usize,
    is_ind_block: bool,
) -> bool {
    if !is_ind_block {
        return false;
    }
    (u_start..u_end).any(|d| match &arena.decls[d] {
        Decl::Inductive(i) => i.is_unsafe,
        Decl::Constructor(c) => c.is_unsafe,
        Decl::Recursor(r) => r.is_unsafe,
        Decl::Axiom { .. }
        | Decl::Definition { .. }
        | Decl::Theorem { .. }
        | Decl::Opaque { .. }
        | Decl::Quot { .. } => false,
    })
}

pub(crate) fn collect_unit_direct_deps(
    arena: &GlobalArena,
    unit_start: usize,
    min_unit_start: usize,
) -> Vec<usize> {
    let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
    if unit_is_unsafe_block(arena, u_start, u_end, is_ind_block) {
        return Vec::new();
    }
    let mut seen_units = FxHashSet::default();
    let mut deps = Vec::new();
    for idx in u_start..u_end {
        collect_decl_unit_deps(
            arena,
            &arena.decls[idx],
            u_start,
            is_ind_block,
            min_unit_start,
            &mut seen_units,
            &mut deps,
        );
    }
    deps
}

fn collect_delta_deps_through_base(
    arena: &GlobalArena,
    base_decl_len: usize,
    min_upgraded_unit: usize,
    unit_of_name: &FxHashMap<NameId, usize>,
    root_base_unit: usize,
    memo: &mut FxHashMap<usize, Vec<usize>>,
    visiting: &mut FxHashSet<usize>,
) -> Vec<usize> {
    if let Some(cached) = memo.get(&root_base_unit) {
        return cached.clone();
    }
    if root_base_unit < min_upgraded_unit || !visiting.insert(root_base_unit) {
        return Vec::new();
    }

    struct Frame {
        unit: usize,
        deps: Vec<usize>,
        next_idx: usize,
        acc: FxHashSet<usize>,
    }

    let mut stack: Vec<Frame> = vec![Frame {
        unit: root_base_unit,
        deps: collect_unit_direct_deps(arena, root_base_unit, min_upgraded_unit),
        next_idx: 0,
        acc: FxHashSet::default(),
    }];

    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_unit = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if dep_unit >= base_decl_len {
                let name = arena.decls[dep_unit].name();
                if let Some(&delta_u) = unit_of_name.get(&name) {
                    frame.acc.insert(delta_u);
                }
            } else if dep_unit >= min_upgraded_unit {
                if let Some(cached) = memo.get(&dep_unit) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_unit) {
                    let child_deps = collect_unit_direct_deps(arena, dep_unit, min_upgraded_unit);
                    stack.push(Frame {
                        unit: dep_unit,
                        deps: child_deps,
                        next_idx: 0,
                        acc: FxHashSet::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            memo.insert(finished.unit, out.clone());
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }

    Vec::new()
}

pub(crate) fn check_reexport_and_upgrade_cycles(
    arena: &GlobalArena,
    upgraded_base_indices: &[usize],
    extra_theorems: &[Decl],
) -> Result<(), KernelOutcome> {
    let mut extra_by_idx: FxHashMap<usize, Vec<&Decl>> = FxHashMap::default();
    let mut start_units: Vec<usize> =
        Vec::with_capacity(upgraded_base_indices.len() + extra_theorems.len());
    let mut start_seen: FxHashSet<usize> = FxHashSet::default();
    let mut min_unit_start = usize::MAX;

    for &idx in upgraded_base_indices {
        if idx >= arena.decls.len() {
            continue;
        }
        let (unit_start, _, _) = decl_unit_span(arena, idx);
        min_unit_start = min_unit_start.min(unit_start);
        if start_seen.insert(unit_start) {
            start_units.push(unit_start);
        }
    }
    for extra in extra_theorems {
        if let Some(did) = arena.get_decl_id(extra.name()) {
            let idx = did.0 as usize;
            if idx >= arena.decls.len() {
                continue;
            }
            let (unit_start, _, _) = decl_unit_span(arena, idx);
            min_unit_start = min_unit_start.min(unit_start);
            extra_by_idx.entry(idx).or_default().push(extra);
            if start_seen.insert(unit_start) {
                start_units.push(unit_start);
            }
        }
    }
    if start_units.is_empty() {
        return Ok(());
    }

    let collect_merged_unit_deps = |unit_start: usize| -> Vec<usize> {
        let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
        let skip_main_unit = unit_is_unsafe_block(arena, u_start, u_end, is_ind_block);
        let mut seen_units = FxHashSet::default();
        let mut deps = Vec::new();
        for idx in u_start..u_end {
            if !skip_main_unit {
                collect_decl_unit_deps(
                    arena,
                    &arena.decls[idx],
                    u_start,
                    is_ind_block,
                    min_unit_start,
                    &mut seen_units,
                    &mut deps,
                );
            }
            if let Some(extras) = extra_by_idx.get(&idx) {
                for extra in extras {
                    collect_decl_unit_deps(
                        arena,
                        extra,
                        u_start,
                        false,
                        min_unit_start,
                        &mut seen_units,
                        &mut deps,
                    );
                }
            }
        }
        deps
    };

    // Unified 3-color DFS over the merged unit dependency graph (base/upgraded decls + all
    // extra re-exported proof bodies + delta units with `unit_start >= min_unit_start`).
    // 1 = Gray (active DFS path), 2 = Black (proven acyclic).
    let mut color: FxHashMap<usize, u8> = FxHashMap::default();
    let mut dfs_stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &start_unit in &start_units {
        if color.get(&start_unit).copied().unwrap_or(0) == 2 {
            continue;
        }
        color.insert(start_unit, 1);
        dfs_stack.push((start_unit, collect_merged_unit_deps(start_unit), 0));
        while let Some((node, deps, next_pos)) = dfs_stack.last_mut() {
            if *next_pos < deps.len() {
                let dep = deps[*next_pos];
                *next_pos += 1;
                match color.get(&dep).copied().unwrap_or(0) {
                    1 => {
                        let name = format_name(arena, arena.decls[start_unit].name());
                        let mut err = KernelError::new(
                            "CYCLIC_DECL",
                            format!("cyclic dependency involving {name}"),
                        );
                        prefix_decl_name(&mut err, &name);
                        return Err(KernelOutcome::Rejected(err));
                    }
                    2 => continue,
                    _ => {
                        color.insert(dep, 1);
                        dfs_stack.push((dep, collect_merged_unit_deps(dep), 0));
                    }
                }
            } else {
                let finished = *node;
                color.insert(finished, 2);
                dfs_stack.pop();
            }
        }
    }
    Ok(())
}

pub(crate) fn check_reexport_cycles_on_src(
    arena: &GlobalArena,
    exprs: &[u64],
    lets: &[(u32, u32)],
    projs: &[(u32, u32)],
    extra_theorems: &[Decl],
) -> Result<(), KernelOutcome> {
    use crate::source::{
        SrcExpr, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT,
        TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
    };
    let mut extra_by_idx: FxHashMap<usize, Vec<&Decl>> = FxHashMap::default();
    let mut start_units: Vec<usize> = Vec::with_capacity(extra_theorems.len());
    let mut start_seen: FxHashSet<usize> = FxHashSet::default();
    let mut min_unit_start = usize::MAX;

    for extra in extra_theorems {
        if let Some(did) = arena.get_decl_id(extra.name()) {
            let idx = did.0 as usize;
            if idx >= arena.decls.len() {
                continue;
            }
            let (unit_start, _, _) = decl_unit_span(arena, idx);
            min_unit_start = min_unit_start.min(unit_start);
            extra_by_idx.entry(idx).or_default().push(extra);
            if start_seen.insert(unit_start) {
                start_units.push(unit_start);
            }
        }
    }
    if start_units.is_empty() {
        return Ok(());
    }

    let wk = WellKnownNames::from_arena(arena);
    let collect_decl_deps_src = |decl: &Decl,
                                 unit_start: usize,
                                 is_inductive_block: bool,
                                 seen_units: &mut FxHashSet<usize>,
                                 out: &mut Vec<usize>| {
        let mut stack: Vec<ExprId> = Vec::new();
        push_decl_dep_roots(arena, decl, false, &mut stack);

        let mut add_name_dep = |cname: NameId| {
            if let Some(did) = arena.get_decl_id(cname) {
                let d_idx = did.0 as usize;
                if d_idx >= arena.decls.len() {
                    return;
                }
                let (dep_unit, _, _) = decl_unit_span(arena, d_idx);
                if dep_unit >= min_unit_start
                    && !(is_inductive_block && dep_unit == unit_start)
                    && seen_units.insert(dep_unit)
                {
                    out.push(dep_unit);
                }
            }
        };

        if matches!(decl, Decl::Quot { .. }) {
            if let Some(eq_name) = wk.eq {
                add_name_dep(eq_name);
            }
        }

        let mut seen_exprs: FxHashSet<usize> = FxHashSet::default();
        let mut saw_lit_nat = false;
        let mut saw_lit_str = false;
        let mut saw_lit_bytes = false;
        let mut saw_nat_cmp = false;
        while let Some(eid) = stack.pop() {
            let idx = eid.0 as usize;
            let Some(&raw) = exprs.get(idx) else {
                continue;
            };
            let node = SrcExpr::from_raw(raw);
            match node.tag() {
                TAG_BVAR | TAG_SORT | TAG_FVAR => {}
                TAG_NAT => saw_lit_nat = true,
                TAG_STR => saw_lit_str = true,
                TAG_BYTES => saw_lit_bytes = true,
                TAG_CONST => {
                    let cname = NameId(node.a());
                    add_name_dep(cname);
                    if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                        saw_nat_cmp = true;
                    }
                }
                TAG_PROJ => {
                    if seen_exprs.insert(idx) {
                        if let Some(&(sname, _)) = projs.get(node.a() as usize) {
                            add_name_dep(NameId(sname));
                        }
                        stack.push(ExprId(node.b()));
                    }
                }
                TAG_APP | TAG_LAM | TAG_PI => {
                    if seen_exprs.insert(idx) {
                        stack.push(ExprId(node.a()));
                        stack.push(ExprId(node.b()));
                    }
                }
                TAG_LET if seen_exprs.insert(idx) => {
                    if let Some(&(ty, val)) = lets.get(node.a() as usize) {
                        stack.push(ExprId(ty));
                        stack.push(ExprId(val));
                    }
                    stack.push(ExprId(node.b()));
                }
                _ => {}
            }
        }
        emit_implicit_wk_deps(
            &wk,
            (saw_lit_nat, saw_lit_str, saw_lit_bytes, saw_nat_cmp),
            &mut add_name_dep,
        );
    };

    let collect_merged_unit_deps = |unit_start: usize| -> Vec<usize> {
        let (u_start, u_end, is_ind_block) = decl_unit_span(arena, unit_start);
        let skip_main_unit = unit_is_unsafe_block(arena, u_start, u_end, is_ind_block);
        let mut seen_units = FxHashSet::default();
        let mut deps = Vec::new();
        for (off, decl) in arena.decls[u_start..u_end].iter().enumerate() {
            let idx = u_start + off;
            if !skip_main_unit {
                collect_decl_deps_src(decl, u_start, is_ind_block, &mut seen_units, &mut deps);
            }
            if let Some(extras) = extra_by_idx.get(&idx) {
                for extra in extras {
                    collect_decl_deps_src(extra, u_start, false, &mut seen_units, &mut deps);
                }
            }
        }
        deps
    };

    let mut color: FxHashMap<usize, u8> = FxHashMap::default();
    let mut dfs_stack: Vec<(usize, Vec<usize>, usize)> = Vec::new();
    for &start_unit in &start_units {
        if color.get(&start_unit).copied().unwrap_or(0) == 2 {
            continue;
        }
        color.insert(start_unit, 1);
        dfs_stack.push((start_unit, collect_merged_unit_deps(start_unit), 0));
        while let Some((node, deps, next_pos)) = dfs_stack.last_mut() {
            if *next_pos < deps.len() {
                let dep = deps[*next_pos];
                *next_pos += 1;
                match color.get(&dep).copied().unwrap_or(0) {
                    1 => {
                        let name = format_name(arena, arena.decls[start_unit].name());
                        let mut err = KernelError::new(
                            "CYCLIC_DECL",
                            format!("cyclic dependency involving {name}"),
                        );
                        prefix_decl_name(&mut err, &name);
                        return Err(KernelOutcome::Rejected(err));
                    }
                    2 => continue,
                    _ => {
                        color.insert(dep, 1);
                        dfs_stack.push((dep, collect_merged_unit_deps(dep), 0));
                    }
                }
            } else {
                let finished = *node;
                color.insert(finished, 2);
                dfs_stack.pop();
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_extra_theorems_against_arena(
    arena: &GlobalArena,
    extra_theorems: &[Decl],
    max_slot: usize,
) -> Result<(), KernelOutcome> {
    let slot_bound = max_slot.min(arena.decls.len());
    for extra in extra_theorems {
        let Decl::Theorem {
            name,
            level_params,
            ty,
            val,
            ..
        } = extra
        else {
            let nm = format_name(arena, extra.name());
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported declaration {nm} must be a Theorem"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        };
        let Some(did) = arena.get_decl_id(*name) else {
            let nm = format_name(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported theorem {nm} has no verified declaration slot"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        };
        let idx = did.0 as usize;
        if idx >= slot_bound {
            let nm = format_name(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!(
                    "re-exported theorem {nm} slot {idx} is outside verified range (< {slot_bound})"
                ),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        }
        if decl_unit_span(arena, idx).2 {
            let nm = format_name(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported theorem {nm} target slot {idx} cannot be inside an inductive block"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        }
        let (main_name, main_lps, main_ty) = match &arena.decls[idx] {
            Decl::Theorem {
                name: main_name,
                level_params: main_lps,
                ty: main_ty,
                ..
            } => (*main_name, main_lps.as_ref(), *main_ty),
            Decl::Axiom {
                name: main_name,
                level_params: main_lps,
                ty: main_ty,
                is_unsafe: false,
            } => (*main_name, main_lps.as_ref(), *main_ty),
            Decl::Axiom { .. }
            | Decl::Definition { .. }
            | Decl::Opaque { .. }
            | Decl::Quot { .. }
            | Decl::Inductive(_)
            | Decl::Constructor(_)
            | Decl::Recursor(_) => {
                let nm = format_name(arena, *name);
                let mut err = KernelError::new(
                    "INVALID_EXTRA_THEOREM",
                    format!(
                        "re-exported theorem {nm} target slot {idx} must be a Theorem or safe Axiom"
                    ),
                );
                prefix_decl_name(&mut err, &nm);
                return Err(KernelOutcome::Rejected(err));
            }
        };
        if main_name != *name
            || level_params.as_ref() != main_lps
            || !arena.expr_alpha_equiv_same_arena(*ty, main_ty)
        {
            let nm = format_name(arena, *name);
            let mut err = KernelError::new(
                "INVALID_EXTRA_THEOREM",
                format!("re-exported theorem {nm} signature does not match target slot {idx}"),
            );
            prefix_decl_name(&mut err, &nm);
            return Err(KernelOutcome::Rejected(err));
        }
        map_kernel_outcome(
            arena,
            *name,
            check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
        )?;
    }
    Ok(())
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

/// Exact iterative closedness check over lowered `OwnedProgram` `SrcExpr` tables (used when
/// `from_arena_consuming` has already moved `GlobalArena::expr_packed` into `OwnedProgram`).
#[cold]
pub(crate) fn expr_has_loose_bvar_exact_src(
    exprs: &[u64],
    lets: &[(u32, u32)],
    uses: &[u16],
    wide: &crate::types::WideStore,
    root: ExprId,
) -> bool {
    use crate::arena::intern::expr_uses;
    use crate::source::{SrcExpr, TAG_APP, TAG_BVAR, TAG_LAM, TAG_LET, TAG_PI, TAG_PROJ};

    let mut stack: Vec<(ExprId, u32)> = vec![(root, 0)];
    let mut min_closed_depth: FxHashMap<ExprId, u32> = FxHashMap::default();
    while let Some((e, depth)) = stack.pop() {
        let Some(&raw) = exprs.get(e.0 as usize) else {
            continue;
        };
        let u = uses
            .get(e.0 as usize)
            .copied()
            .unwrap_or(expr_uses::UNKNOWN);
        let loose = if (u & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(u)
        } else {
            wide.find_high_loose(e.0).unwrap_or(u16::MAX)
        };
        if loose == 0 {
            continue;
        }
        if loose != u16::MAX && u32::from(loose) <= depth {
            continue;
        }
        if let Some(&d_prev) = min_closed_depth.get(&e) {
            if d_prev <= depth {
                continue;
            }
        }
        min_closed_depth.insert(e, depth);
        let node = SrcExpr::from_raw(raw);
        match node.tag() {
            TAG_BVAR => {
                if node.b() >= depth {
                    return true;
                }
            }
            TAG_APP => {
                stack.push((ExprId(node.a()), depth));
                stack.push((ExprId(node.b()), depth));
            }
            TAG_LAM | TAG_PI => {
                stack.push((ExprId(node.a()), depth));
                stack.push((ExprId(node.b()), depth.saturating_add(1)));
            }
            TAG_LET => {
                if let Some(&(ty, val)) = lets.get(node.a() as usize) {
                    stack.push((ExprId(ty), depth));
                    stack.push((ExprId(val), depth));
                }
                stack.push((ExprId(node.b()), depth.saturating_add(1)));
            }
            TAG_PROJ => {
                stack.push((ExprId(node.b()), depth));
            }
            _ => {}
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
        if (e.0 as usize) >= arena.expr_packed.len() {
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
