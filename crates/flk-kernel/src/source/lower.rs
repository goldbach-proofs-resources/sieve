//! Arena-to-`SrcExpr` lowering, `MData` stripping, declaration validation, and `uses` sync.

use super::expr::{
    uses_bvar, uses_under_binder, List, Lists, Name, PagedHighUses, SrcExpr, SrcNode, E, HIGH_USE,
    NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64, OPEN_LEVELS, SINGLETON_BIT, TAG_APP, TAG_BVAR,
    TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::arena::intern::GlobalArena;
use crate::readback::format_name;
use crate::types::{
    packed_tag, Decl, DefinitionSafety, ExprHot, ExprId, ExprTag, LevelId, LevelNode, NameId,
    PackedExpr,
};
use crate::{V2Error, R};
use rustc_hash::FxHashSet;

#[inline]
pub(super) fn strip_mdata_slices(exprs: &[u64], overflow: &[ExprHot], mut id: u32) -> R<u32> {
    let mut hops = 0usize;
    loop {
        let Some(&raw) = exprs.get(id as usize) else {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("ExprId({id}) out of bounds"),
            ));
        };
        let p = PackedExpr::from_raw(raw);
        if p.tag() == packed_tag::MDATA {
            id = p.b();
        } else if p.tag() == packed_tag::WIDE {
            let Some(&hot) = overflow.get(p.b() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Wide overflow index {} out of bounds", p.b()),
                ));
            };
            if hot.tag != ExprTag::MData {
                return Ok(id);
            }
            id = hot.a;
        } else {
            return Ok(id);
        }
        hops += 1;
        if hops > exprs.len() {
            return Err(V2Error::invalid("INVALID_EXPR", "cyclic MData chain"));
        }
    }
}

#[inline]
pub(super) fn strip_mdata(arena: &GlobalArena, id: u32) -> R<u32> {
    strip_mdata_slices(&arena.expr_packed, &arena.expr_wide.overflow, id)
}

/// Lightweight name-table interface shared by `GlobalArena` (`source.rs`) and
/// `CompactNames` (`direct.rs`) so declaration registration, header validation,
/// and inductive/recursor lowering live in a single canonical implementation.
pub(crate) trait NameAccess {
    fn name_count(&self) -> usize;
    fn format_name_str(&self, name: NameId) -> String;
    fn is_reserved_quot(&self, name: NameId) -> bool;
}

impl NameAccess for GlobalArena {
    #[inline]
    fn name_count(&self) -> usize {
        self.names.len()
    }

    #[inline]
    fn format_name_str(&self, name: NameId) -> String {
        format_name(self, name)
    }

    #[inline]
    fn is_reserved_quot(&self, name: NameId) -> bool {
        self.names.is_reserved_quot_name(name)
    }
}

pub(crate) fn check_dup_level_params(
    names: &impl NameAccess,
    decl_name: NameId,
    params: &[NameId],
) -> R<()> {
    for &lp in params {
        if (lp.0 as usize) >= names.name_count() {
            return Err(V2Error::invalid(
                "INVALID_NAME",
                format!(
                    "level parameter NameId({}) out of bounds in {}",
                    lp.0,
                    names.format_name_str(decl_name)
                ),
            ));
        }
    }
    if params.len() <= 1 {
        return Ok(());
    }
    if params.len() <= 16 {
        for (i, &lp) in params.iter().enumerate() {
            if params[..i].contains(&lp) {
                return Err(V2Error::invalid(
                    "DUP_LEVEL_PARAM",
                    format!(
                        "duplicate level parameter {} in {}",
                        names.format_name_str(lp),
                        names.format_name_str(decl_name)
                    ),
                ));
            }
        }
    } else {
        let mut seen = FxHashSet::with_capacity_and_hasher(params.len(), Default::default());
        for &lp in params {
            if !seen.insert(lp) {
                return Err(V2Error::invalid(
                    "DUP_LEVEL_PARAM",
                    format!(
                        "duplicate level parameter {} in {}",
                        names.format_name_str(lp),
                        names.format_name_str(decl_name)
                    ),
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn is_decl_unsafe(decl: &Decl) -> bool {
    match decl {
        Decl::Axiom { is_unsafe, .. } | Decl::Opaque { is_unsafe, .. } => *is_unsafe,
        Decl::Definition { safety, .. } => *safety == DefinitionSafety::Unsafe,
        Decl::Theorem { .. } | Decl::Quot { .. } => false,
        Decl::Inductive(i) => i.is_unsafe,
        Decl::Constructor(c) => c.is_unsafe,
        Decl::Recursor(r) => r.is_unsafe,
    }
}

pub(super) fn expr_mentions_const(arena: &GlobalArena, root: ExprId, target: NameId) -> bool {
    let mut stack = vec![root];
    let mut seen = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&raw) = arena.expr_packed.get(id.0 as usize) else {
            continue;
        };
        let p = PackedExpr::from_raw(raw);
        match p.tag() {
            packed_tag::CONST => {
                if NameId(p.a()) == target {
                    return true;
                }
            }
            packed_tag::PROJ | packed_tag::MDATA => stack.push(ExprId(p.b())),
            packed_tag::APP | packed_tag::LAM | packed_tag::PI => {
                stack.push(ExprId(p.a()));
                stack.push(ExprId(p.b()));
            }
            packed_tag::LET => {
                if let Some(&(ty, val)) = arena.expr_wide.lets.get(p.a() as usize) {
                    stack.push(ExprId(ty));
                    stack.push(ExprId(val));
                }
                stack.push(ExprId(p.b()));
            }
            packed_tag::WIDE => {
                let Some(&e) = arena.expr_wide.overflow.get(p.b() as usize) else {
                    continue;
                };
                match e.tag {
                    ExprTag::Const => {
                        if NameId(e.a) == target {
                            return true;
                        }
                    }
                    ExprTag::Proj => stack.push(ExprId(e.c)),
                    ExprTag::MData => stack.push(ExprId(e.a)),
                    ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                        stack.push(ExprId(e.a));
                        stack.push(ExprId(e.b));
                    }
                    ExprTag::LetE => {
                        stack.push(ExprId(e.a));
                        stack.push(ExprId(e.b));
                        stack.push(ExprId(e.c));
                    }
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::LitBytes
                    | ExprTag::FVar => {}
                }
            }
            _ => {}
        }
    }
    false
}

pub(super) fn expr_mentions_const_src(
    nodes: &[SrcNode],
    lets: &[(E, E)],
    root: ExprId,
    target: NameId,
) -> bool {
    let mut stack = vec![root.0];
    let mut seen = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&node) = nodes.get(id as usize) else {
            continue;
        };
        match node.tag() {
            TAG_CONST => {
                if node.a() == target.0 {
                    return true;
                }
            }
            TAG_PROJ => stack.push(node.b()),
            TAG_APP | TAG_LAM | TAG_PI => {
                stack.push(node.a());
                stack.push(node.b());
            }
            TAG_LET => {
                if let Some(&(ty, val)) = lets.get(node.a() as usize) {
                    stack.push(ty);
                    stack.push(val);
                }
                stack.push(node.b());
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn is_compiler_partial(arena: &GlobalArena, decl: &Decl) -> bool {
    matches!(
        decl,
        Decl::Definition {
            name,
            val,
            safety: DefinitionSafety::Partial,
            ..
        } if arena.names.is_last_seg_str(*name, "_unsafe_rec")
            || expr_mentions_const(arena, *val, *name)
    )
}

pub(super) fn compute_level_open(levels: &[LevelNode]) -> Vec<bool> {
    let mut level_open = vec![false; levels.len()];
    for (i, &ln) in levels.iter().enumerate() {
        level_open[i] = match ln {
            LevelNode::Zero => false,
            LevelNode::Param(_) => true,
            LevelNode::Succ(x) => level_open.get(x.0 as usize).copied().unwrap_or(false),
            LevelNode::Max(x, y) | LevelNode::IMax(x, y) => {
                level_open.get(x.0 as usize).copied().unwrap_or(false)
                    || level_open.get(y.0 as usize).copied().unwrap_or(false)
            }
        };
    }
    level_open
}

#[inline(always)]
pub(super) fn compute_node_uses(
    node: SrcExpr,
    lets: &[(E, E)],
    lists: &Lists,
    level_open: &[bool],
    nodes: &[SrcNode],
    uses_hi: &PagedHighUses,
) -> (u32, u32) {
    match node.tag() {
        TAG_BVAR => uses_bvar(node.b()),
        TAG_SORT => {
            if level_open.get(node.b() as usize).copied().unwrap_or(false) {
                (OPEN_LEVELS, 0)
            } else {
                (0, 0)
            }
        }
        TAG_CONST => {
            let open = lists
                .get(node.b())
                .iter()
                .any(|&u| level_open.get(u as usize).copied().unwrap_or(false));
            if open {
                (OPEN_LEVELS, 0)
            } else {
                (0, 0)
            }
        }
        TAG_APP => {
            let a = node.a();
            let b = node.b();
            let ua = nodes.get(a as usize).map_or(0, |n| n.uses);
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let lo = ua | ub;
            let hi = if (lo & HIGH_USE) != 0 {
                let ha = if (ua & HIGH_USE) != 0 {
                    uses_hi.get(a)
                } else {
                    0
                };
                let hb = if (ub & HIGH_USE) != 0 {
                    uses_hi.get(b)
                } else {
                    0
                };
                ha | hb
            } else {
                0
            };
            (lo, hi)
        }
        TAG_LAM | TAG_PI => {
            let a = node.a();
            let b = node.b();
            let ua = nodes.get(a as usize).map_or(0, |n| n.uses);
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let hb = if (ub & HIGH_USE) != 0 {
                uses_hi.get(b)
            } else {
                0
            };
            let (blo, bhi) = uses_under_binder(ub, hb);
            let lo = ua | blo;
            let hi = if (lo & HIGH_USE) != 0 {
                let ha = if (ua & HIGH_USE) != 0 {
                    uses_hi.get(a)
                } else {
                    0
                };
                ha | bhi
            } else {
                0
            };
            (lo, hi)
        }
        TAG_LET => {
            let (ty, val) = lets[node.a() as usize];
            let b = node.b();
            let ut = nodes.get(ty as usize).map_or(0, |n| n.uses);
            let uv = nodes.get(val as usize).map_or(0, |n| n.uses);
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let hb = if (ub & HIGH_USE) != 0 {
                uses_hi.get(b)
            } else {
                0
            };
            let (blo, bhi) = uses_under_binder(ub, hb);
            let lo = ut | uv | blo;
            let hi = if (lo & HIGH_USE) != 0 {
                let ht = if (ut & HIGH_USE) != 0 {
                    uses_hi.get(ty)
                } else {
                    0
                };
                let hv = if (uv & HIGH_USE) != 0 {
                    uses_hi.get(val)
                } else {
                    0
                };
                ht | hv | bhi
            } else {
                0
            };
            (lo, hi)
        }
        TAG_PROJ => {
            let b = node.b();
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let hb = if (ub & HIGH_USE) != 0 {
                uses_hi.get(b)
            } else {
                0
            };
            (ub, hb)
        }
        _ => (0, 0),
    }
}

/// Populate exact 61-bit `(nodes[start..n].uses, uses_hi)` in place.
/// Fast-paths strictly topological arenas (`child < i`) in a single linear pass with zero
/// auxiliary stack/visited allocations, seamlessly falling back to iterative post-order DFS
/// if any node in `start..n` references a forward `ExprId >= i`.
pub(super) fn sync_uses_range(
    nodes: &mut [SrcNode],
    lets: &[(E, E)],
    levels: &[LevelNode],
    lists: &Lists,
    start: usize,
    uses_hi: &mut PagedHighUses,
) {
    let n = nodes.len();
    if start >= n {
        return;
    }
    let level_open = compute_level_open(levels);

    let mut non_topo = false;
    for i in start..n {
        let node = nodes[i].expr();
        let has_fwd = match node.tag() {
            TAG_APP | TAG_LAM | TAG_PI => (node.a() as usize) >= i || (node.b() as usize) >= i,
            TAG_LET => {
                let (ty, val) = lets[node.a() as usize];
                (ty as usize) >= i || (val as usize) >= i || (node.b() as usize) >= i
            }
            TAG_PROJ => (node.b() as usize) >= i,
            _ => false,
        };
        if has_fwd {
            non_topo = true;
            break;
        }
        let (lo, hi) = compute_node_uses(node, lets, lists, &level_open, nodes, uses_hi);
        nodes[i].uses = lo;
        if hi != 0 {
            uses_hi.set(i as E, hi);
        }
    }
    if !non_topo {
        return;
    }

    // Fallback for crafted non-topological DAGs (`child >= i`).
    let mut visited = vec![0u8; n];
    visited[..start].fill(2);
    let mut stack: Vec<(usize, bool)> = Vec::new();
    for root in start..n {
        if visited[root] == 2 {
            continue;
        }
        stack.push((root, false));
        while let Some((i, post)) = stack.pop() {
            if !post {
                if visited[i] == 2 {
                    continue;
                }
                visited[i] = 1;
                stack.push((i, true));
                let node = nodes[i].expr();
                match node.tag() {
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let a = node.a() as usize;
                        let b = node.b() as usize;
                        if a < n && visited[a] == 0 {
                            stack.push((a, false));
                        }
                        if b < n && visited[b] == 0 {
                            stack.push((b, false));
                        }
                    }
                    TAG_LET => {
                        let (ty, val) = lets[node.a() as usize];
                        for c in [ty as usize, val as usize, node.b() as usize] {
                            if c < n && visited[c] == 0 {
                                stack.push((c, false));
                            }
                        }
                    }
                    TAG_PROJ => {
                        let b = node.b() as usize;
                        if b < n && visited[b] == 0 {
                            stack.push((b, false));
                        }
                    }
                    _ => {}
                }
            } else {
                let node = nodes[i].expr();
                let (lo, hi) = compute_node_uses(node, lets, lists, &level_open, nodes, uses_hi);
                nodes[i].uses = lo;
                if hi != 0 {
                    uses_hi.set(i as E, hi);
                }
                visited[i] = 2;
            }
        }
    }
}

#[inline]
pub(crate) fn intern_name_list(lists: &mut Lists, lvl_buf: &mut Vec<u32>, ns: &[NameId]) -> List {
    if ns.is_empty() {
        return 0;
    }
    if ns.len() == 1 {
        return lists.intern(&[ns[0].0]);
    }
    lvl_buf.clear();
    for &n in ns {
        lvl_buf.push(n.0);
    }
    lists.intern(lvl_buf)
}

pub(crate) fn check_decl_all(names: &impl NameAccess, decl_name: NameId, all: &[NameId]) -> R<()> {
    // Lean 4's kernel does not require `def`/`thm`/`opaque` `.all` metadata to be
    // non-empty, duplicate-free, or contain `decl_name` itself (for example, Lean 4.38
    // `Mathlib.Util.CompileInductive` renames auxiliary definitions without rewriting
    // `.all`, leaving `all = [Option.recOn]` on `Option.recOn._@.Mathlib.Util.CompileInductive...`).
    // Validate only that every referenced `NameId` is interned and in bounds.
    let name_len = names.name_count();
    for &member in all {
        if (member.0 as usize) >= name_len {
            return Err(V2Error::invalid(
                "INVALID_NAME",
                format!(
                    "group member NameId({}) out of bounds in {}",
                    member.0,
                    names.format_name_str(decl_name)
                ),
            ));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn is_reserved_quot_name(names: &impl NameAccess, name: NameId) -> bool {
    names.is_reserved_quot(name)
}

#[inline]
pub(crate) fn register_name(
    names: &impl NameAccess,
    by_name: &mut Vec<u32>,
    name: NameId,
    encoded_id: u32,
    is_quot: bool,
    undo: &mut Option<&mut Vec<(u32, u32)>>,
) -> R<()> {
    let ni = name.0 as usize;
    if ni >= names.name_count() {
        return Err(V2Error::invalid(
            "INVALID_NAME",
            format!("NameId({}) out of bounds in declaration", name.0),
        ));
    }
    if !is_quot && is_reserved_quot_name(names, name) {
        return Err(V2Error::invalid(
            "RESERVED_QUOT_NAME",
            format!(
                "quotient name {} is reserved for Decl::Quot",
                names.format_name_str(name)
            ),
        ));
    }
    if ni >= by_name.len() {
        let target = names.name_count().max(ni + 1);
        by_name.resize(target, u32::MAX);
    }
    let prev = by_name[ni];
    if prev != u32::MAX {
        return Err(V2Error::invalid(
            "DUP_DECL",
            format!("duplicate declaration: {}", names.format_name_str(name)),
        ));
    }
    if let Some(log) = undo.as_deref_mut() {
        log.push((name.0, prev));
    }
    by_name[ni] = encoded_id;
    Ok(())
}

/// Sink trait parameterizing the unified `ExprHot -> SrcExpr` lowering across
/// parallel chunked translation, sequential incremental sync, and subset extraction.
pub(super) trait ExprLowerSink {
    fn intern_single_level(&mut self, lid: u32) -> R<List>;
    fn intern_const_levels(
        &mut self,
        cold_levels: &[LevelId],
        num_levels: usize,
        start: usize,
        count: usize,
        idx: usize,
    ) -> R<List>;
    fn map_child(&self, child: u32, idx: usize, kind: &'static str) -> R<E>;
    fn push_let(&mut self, ty: E, val: E, idx: usize) -> R<u32>;
    fn push_proj(&mut self, sname: u32, fidx: u32, idx: usize) -> R<u32>;
    fn push_nat64(&mut self, v: u64, idx: usize) -> R<u32>;
    fn push_mdata(&mut self, idx: usize) -> R<SrcExpr>;
}

/// Validate a non-empty `Const` universe level slice from `cold_levels` into `lvl_buf`.
#[inline]
pub(super) fn validate_const_level_slice(
    cold_levels: &[LevelId],
    num_levels: usize,
    start: usize,
    count: usize,
    idx: usize,
    lvl_buf: &mut Vec<u32>,
) -> R<()> {
    let end = start.saturating_add(count);
    let Some(slice) = cold_levels.get(start..end) else {
        return Err(V2Error::invalid(
            "INVALID_LEVEL_SLICE",
            format!("Const level slice out of bounds in expr {idx}"),
        ));
    };
    lvl_buf.clear();
    for &lid in slice {
        if (lid.0 as usize) >= num_levels {
            return Err(V2Error::invalid(
                "INVALID_LEVEL",
                format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
            ));
        }
        lvl_buf.push(lid.0);
    }
    Ok(())
}

/// Single canonical `ExprHot -> SrcExpr` lowering shared by `translate_exprs_range_parallel_inner`,
/// `sync_exprs_up_to_inner`, and `from_arena_subset`.
#[inline(always)]
pub(super) fn lower_expr_hot<S: ExprLowerSink>(
    arena: &GlobalArena,
    hot: ExprHot,
    idx: usize,
    sink: &mut S,
) -> R<SrcExpr> {
    let num_names = arena.names.len();
    let num_levels = arena.levels.len();
    Ok(match hot.tag {
        ExprTag::BVar => SrcExpr::new(TAG_BVAR, 0, hot.a),
        ExprTag::Sort => {
            if (hot.a as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", hot.a),
                ));
            }
            SrcExpr::new(TAG_SORT, 0, hot.a)
        }
        ExprTag::Const => {
            if (hot.a as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", hot.a),
                ));
            }
            let list_id = if hot.c == 0 {
                0
            } else {
                sink.intern_const_levels(
                    &arena.cold_levels,
                    num_levels,
                    hot.b as usize,
                    hot.c as usize,
                    idx,
                )?
            };
            SrcExpr::new(TAG_CONST, hot.a, list_id)
        }
        ExprTag::App => {
            let a = sink.map_child(hot.a, idx, "App")?;
            let b = sink.map_child(hot.b, idx, "App")?;
            SrcExpr::new(TAG_APP, a, b)
        }
        ExprTag::Lam => {
            let a = sink.map_child(hot.a, idx, "Lam")?;
            let b = sink.map_child(hot.b, idx, "Lam")?;
            SrcExpr::new(TAG_LAM, a, b)
        }
        ExprTag::ForallE => {
            let a = sink.map_child(hot.a, idx, "ForallE")?;
            let b = sink.map_child(hot.b, idx, "ForallE")?;
            SrcExpr::new(TAG_PI, a, b)
        }
        ExprTag::LetE => {
            let ty = sink.map_child(hot.a, idx, "LetE")?;
            let val = sink.map_child(hot.b, idx, "LetE")?;
            let body = sink.map_child(hot.c, idx, "LetE")?;
            let let_idx = sink.push_let(ty, val, idx)?;
            SrcExpr::new(TAG_LET, let_idx, body)
        }
        ExprTag::LitNat => {
            if hot.c == 0 {
                if hot.b == 0 {
                    SrcExpr::new(TAG_NAT, NAT_INLINE_U32, hot.a)
                } else {
                    let v = u64::from(hot.a) | (u64::from(hot.b) << 32);
                    let idx64 = sink.push_nat64(v, idx)?;
                    SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64)
                }
            } else {
                let big_idx = hot.c - 1;
                if (big_idx as usize) >= arena.cold_bignats.len() {
                    return Err(V2Error::invalid(
                        "INVALID_BIGNAT",
                        format!("cold_bignats index {big_idx} out of bounds"),
                    ));
                }
                SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx)
            }
        }
        ExprTag::LitStr => {
            if (hot.a as usize) >= arena.cold_strings.len() {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", hot.a),
                ));
            }
            SrcExpr::new(TAG_STR, 0, hot.a)
        }
        ExprTag::LitBytes => {
            if (hot.a as usize) >= arena.cold_bytes.len() {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", hot.a),
                ));
            }
            SrcExpr::new(TAG_BYTES, 0, hot.a)
        }
        ExprTag::Proj => {
            let obj = sink.map_child(hot.c, idx, "Proj")?;
            let proj_idx = sink.push_proj(hot.a, hot.b, idx)?;
            SrcExpr::new(TAG_PROJ, proj_idx, obj)
        }
        ExprTag::MData => sink.push_mdata(idx)?,
        ExprTag::FVar => SrcExpr::new(TAG_FVAR, 0, hot.a),
    })
}

/// Canonical `PackedExpr -> SrcExpr` lowering shared by `translate_exprs_range_parallel_inner`,
/// `sync_exprs_up_to_inner`, and `from_arena_subset`.
#[inline(always)]
pub(super) fn lower_packed_expr<S: ExprLowerSink>(
    arena: &GlobalArena,
    p: PackedExpr,
    idx: usize,
    sink: &mut S,
) -> R<SrcExpr> {
    let num_names = arena.names.len();
    let num_levels = arena.levels.len();
    Ok(match p.tag() {
        packed_tag::BVAR => SrcExpr::new(TAG_BVAR, 0, p.b()),
        packed_tag::SORT => {
            if (p.b() as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", p.b()),
                ));
            }
            SrcExpr::new(TAG_SORT, 0, p.b())
        }
        packed_tag::CONST => {
            if (p.a() as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", p.a()),
                ));
            }
            let b = p.b();
            let list_id = if b == 0 {
                0
            } else if (b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                let lid = b & !packed_tag::CONST_SINGLETON_BIT;
                if (lid as usize) >= num_levels {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL",
                        format!("LevelId({lid}) out of bounds in Const expr {idx}"),
                    ));
                }
                sink.intern_single_level(lid)?
            } else {
                let span_idx = (b - 1) as usize;
                let Some(&(start, count)) = arena.expr_wide.const_spans.get(span_idx) else {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL_SLICE",
                        format!("Const level span {span_idx} out of bounds in expr {idx}"),
                    ));
                };
                sink.intern_const_levels(
                    &arena.cold_levels,
                    num_levels,
                    start as usize,
                    count as usize,
                    idx,
                )?
            };
            SrcExpr::new(TAG_CONST, p.a(), list_id)
        }
        packed_tag::APP => {
            let a = sink.map_child(p.a(), idx, "App")?;
            let b = sink.map_child(p.b(), idx, "App")?;
            SrcExpr::new(TAG_APP, a, b)
        }
        packed_tag::LAM => {
            let a = sink.map_child(p.a(), idx, "Lam")?;
            let b = sink.map_child(p.b(), idx, "Lam")?;
            SrcExpr::new(TAG_LAM, a, b)
        }
        packed_tag::PI => {
            let a = sink.map_child(p.a(), idx, "ForallE")?;
            let b = sink.map_child(p.b(), idx, "ForallE")?;
            SrcExpr::new(TAG_PI, a, b)
        }
        packed_tag::LET => {
            let Some(&(raw_ty, raw_val)) = arena.expr_wide.lets.get(p.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE wide index {} out of bounds in expr {idx}", p.a()),
                ));
            };
            let ty = sink.map_child(raw_ty, idx, "LetE")?;
            let val = sink.map_child(raw_val, idx, "LetE")?;
            let body = sink.map_child(p.b(), idx, "LetE")?;
            let let_idx = sink.push_let(ty, val, idx)?;
            SrcExpr::new(TAG_LET, let_idx, body)
        }
        packed_tag::NAT => match p.a() {
            packed_tag::NAT_INLINE_U32 => SrcExpr::new(TAG_NAT, NAT_INLINE_U32, p.b()),
            packed_tag::NAT_TABLE_U64 => {
                let Some(&v) = arena.expr_wide.nat64s.get(p.b() as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("LitNat u64 index {} out of bounds in expr {idx}", p.b()),
                    ));
                };
                let idx64 = sink.push_nat64(v, idx)?;
                SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64)
            }
            packed_tag::NAT_COLD_BIG => {
                let big_idx = p.b();
                if (big_idx as usize) >= arena.cold_bignats.len() {
                    return Err(V2Error::invalid(
                        "INVALID_BIGNAT",
                        format!("cold_bignats index {big_idx} out of bounds"),
                    ));
                }
                SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx)
            }
            _ => {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("invalid LitNat sub-kind {} in expr {idx}", p.a()),
                ));
            }
        },
        packed_tag::STR => {
            if (p.b() as usize) >= arena.cold_strings.len() {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", p.b()),
                ));
            }
            SrcExpr::new(TAG_STR, 0, p.b())
        }
        packed_tag::BYTES => {
            if (p.b() as usize) >= arena.cold_bytes.len() {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", p.b()),
                ));
            }
            SrcExpr::new(TAG_BYTES, 0, p.b())
        }
        packed_tag::PROJ => {
            let Some(&(sname, fidx)) = arena.expr_wide.projs.get(p.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj wide index {} out of bounds in expr {idx}", p.a()),
                ));
            };
            let obj = sink.map_child(p.b(), idx, "Proj")?;
            let proj_idx = sink.push_proj(sname, fidx, idx)?;
            SrcExpr::new(TAG_PROJ, proj_idx, obj)
        }
        packed_tag::MDATA => sink.push_mdata(idx)?,
        packed_tag::FVAR => SrcExpr::new(TAG_FVAR, 0, p.b()),
        packed_tag::WIDE => {
            let Some(&hot) = arena.expr_wide.overflow.get(p.b() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Wide overflow index {} out of bounds in expr {idx}", p.b()),
                ));
            };
            return lower_expr_hot(arena, hot, idx, sink);
        }
        _ => {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("invalid packed expr tag {} in expr {idx}", p.tag()),
            ));
        }
    })
}

/// Zero-copy in-place validation for `OwnedProgram::from_arena_consuming`.
/// Verifies every field against bounds while leaving already-canonical `SrcExpr` slots untouched.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn validate_packed_expr_in_place(
    p: PackedExpr,
    idx: usize,
    n_u32: u32,
    num_names: usize,
    num_levels: usize,
    reserved_singletons: usize,
    lets: &[(E, E)],
    projs: &[(Name, u32)],
    nat64s_len: usize,
    const_spans: &[(u32, u32)],
    cold_levels: &[LevelId],
    cold_bignats_len: usize,
    cold_strings_len: usize,
    cold_bytes_len: usize,
    lvl_buf: &mut Vec<u32>,
    lists: &mut Lists,
    mut on_const_rewrite: impl FnMut(List),
    mut on_mdata: impl FnMut(u32),
) -> R<()> {
    match p.tag() {
        packed_tag::BVAR | packed_tag::FVAR => Ok(()),
        packed_tag::SORT => {
            if (p.b() as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", p.b()),
                ));
            }
            Ok(())
        }
        packed_tag::CONST => {
            if (p.a() as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", p.a()),
                ));
            }
            let b = p.b();
            if b == 0 {
                return Ok(());
            }
            if (b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                let lid = b & !packed_tag::CONST_SINGLETON_BIT;
                if (lid as usize) >= num_levels {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL",
                        format!("LevelId({lid}) out of bounds in Const expr {idx}"),
                    ));
                }
                if (lid as usize) >= reserved_singletons {
                    let list_id = lists.intern(&[lid]);
                    on_const_rewrite(list_id);
                }
                return Ok(());
            }
            let span_idx = (b - 1) as usize;
            let Some(&(start, count)) = const_spans.get(span_idx) else {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL_SLICE",
                    format!("Const level span {span_idx} out of bounds in expr {idx}"),
                ));
            };
            if count == 0 {
                on_const_rewrite(0);
                return Ok(());
            }
            if count == 1 {
                let Some(&lid) = cold_levels.get(start as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL_SLICE",
                        format!("Const level slice out of bounds in expr {idx}"),
                    ));
                };
                if (lid.0 as usize) >= num_levels {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL",
                        format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
                    ));
                }
                if (lid.0 as usize) < reserved_singletons {
                    on_const_rewrite(SINGLETON_BIT | lid.0);
                } else {
                    let list_id = lists.intern(&[lid.0]);
                    on_const_rewrite(list_id);
                }
                return Ok(());
            }
            validate_const_level_slice(
                cold_levels,
                num_levels,
                start as usize,
                count as usize,
                idx,
                lvl_buf,
            )?;
            let list_id = lists.intern(lvl_buf);
            on_const_rewrite(list_id);
            Ok(())
        }
        packed_tag::APP => {
            if p.a() >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("App child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::LAM => {
            if p.a() >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Lam child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::PI => {
            if p.a() >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("ForallE child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::LET => {
            let Some(&(ty, val)) = lets.get(p.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE wide index {} out of bounds in expr {idx}", p.a()),
                ));
            };
            if ty >= n_u32 || val >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::NAT => match p.a() {
            packed_tag::NAT_INLINE_U32 => Ok(()),
            packed_tag::NAT_TABLE_U64 => {
                if (p.b() as usize) >= nat64s_len {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("LitNat u64 index {} out of bounds in expr {idx}", p.b()),
                    ));
                }
                Ok(())
            }
            packed_tag::NAT_COLD_BIG => {
                if (p.b() as usize) >= cold_bignats_len {
                    return Err(V2Error::invalid(
                        "INVALID_BIGNAT",
                        format!("cold_bignats index {} out of bounds", p.b()),
                    ));
                }
                Ok(())
            }
            _ => Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("invalid LitNat sub-kind {} in expr {idx}", p.a()),
            )),
        },
        packed_tag::STR => {
            if (p.b() as usize) >= cold_strings_len {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", p.b()),
                ));
            }
            Ok(())
        }
        packed_tag::BYTES => {
            if (p.b() as usize) >= cold_bytes_len {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", p.b()),
                ));
            }
            Ok(())
        }
        packed_tag::PROJ => {
            if (p.a() as usize) >= projs.len() || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::MDATA => {
            on_mdata(idx as u32);
            Ok(())
        }
        _ => Err(V2Error::invalid(
            "INVALID_EXPR",
            format!("invalid packed expr tag {} in expr {idx}", p.tag()),
        )),
    }
}
