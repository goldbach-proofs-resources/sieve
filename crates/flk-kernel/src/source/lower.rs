//! Zero-copy `GlobalArena::exprs` validation and shared declaration header validation helpers.

use super::expr::{
    List, Lists, SrcNode, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64, TAG_APP, TAG_BVAR,
    TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::arena::intern::GlobalArena;
use crate::readback::format_name;
use crate::types::{Decl, DefinitionSafety, ExprHot, ExprId, ExprTag, NameId};
use crate::{V2Error, R};
use rustc_hash::FxHashSet;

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
    let mut stack = vec![arena.expr_wide.resolve_mdata(root.0)];
    let mut seen = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&node) = arena.exprs.nodes.get(id as usize) else {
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
                if let Some(&(ty, val)) = arena.exprs.lets.get(node.a() as usize) {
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
pub(crate) fn check_name_available(
    names: &impl NameAccess,
    by_name: &mut Vec<u32>,
    name: NameId,
    is_quot: bool,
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
    Ok(())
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
    check_name_available(names, by_name, name, is_quot)?;
    let ni = name.0 as usize;
    let prev = by_name[ni];
    if let Some(log) = undo.as_deref_mut() {
        log.push((name.0, prev));
    }
    by_name[ni] = encoded_id;
    Ok(())
}

/// Validate a test-forged `ExprHot` entry in `arena.expr_wide.tampered` (always empty in production).
#[cold]
pub(super) fn validate_tampered_expr_hot(
    arena: &GlobalArena,
    hot: ExprHot,
    idx: usize,
    limit_u32: u32,
) -> R<()> {
    let num_names = arena.names.len();
    let num_levels = arena.levels.len();
    match hot.tag {
        ExprTag::BVar | ExprTag::FVar => Ok(()),
        ExprTag::Sort => {
            if (hot.a as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", hot.a),
                ));
            }
            Ok(())
        }
        ExprTag::Const => {
            if (hot.a as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", hot.a),
                ));
            }
            if hot.c > 0 {
                let Some(lvls) = arena.exprs.lists.try_get(hot.b) else {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL_SLICE",
                        format!("Const level list {} out of bounds in expr {idx}", hot.b),
                    ));
                };
                for &lid in lvls {
                    if (lid as usize) >= num_levels {
                        return Err(V2Error::invalid(
                            "INVALID_LEVEL",
                            format!("LevelId({lid}) out of bounds in Const expr {idx}"),
                        ));
                    }
                }
            }
            Ok(())
        }
        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
            if hot.a >= limit_u32 || hot.b >= limit_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("binary expr child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        ExprTag::LetE => {
            if hot.a >= limit_u32 || hot.b >= limit_u32 || hot.c >= limit_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        ExprTag::LitNat => {
            if hot.c > 0 && ((hot.c - 1) as usize) >= arena.cold_bignats.len() {
                return Err(V2Error::invalid(
                    "INVALID_BIGNAT",
                    format!("cold_bignats index {} out of bounds", hot.c - 1),
                ));
            }
            Ok(())
        }
        ExprTag::LitStr => {
            if (hot.a as usize) >= arena.cold_strings.len() {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", hot.a),
                ));
            }
            Ok(())
        }
        ExprTag::LitBytes => {
            if (hot.a as usize) >= arena.cold_bytes.len() {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", hot.a),
                ));
            }
            Ok(())
        }
        ExprTag::Proj => {
            if (hot.a as usize) >= num_names || hot.c >= limit_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        ExprTag::MData => {
            let mut cur = hot.a;
            let mut hops = 0usize;
            while hops < (limit_u32 as usize).max(1) {
                if cur >= limit_u32 {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("MData target ExprId({cur}) exceeds synced prefix {limit_u32}"),
                    ));
                }
                if let Some(&h) = arena.expr_wide.tampered.get(&cur) {
                    if h.tag == ExprTag::MData {
                        cur = h.a;
                        hops += 1;
                        continue;
                    }
                    return Ok(());
                }
                if let Some(&(_, canon)) = arena.expr_wide.mdata_aliases.get(&cur) {
                    if canon >= limit_u32 {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!(
                                "MData target ExprId({canon}) exceeds synced prefix {limit_u32}"
                            ),
                        ));
                    }
                    return Ok(());
                }
                return Ok(());
            }
            Err(V2Error::invalid("INVALID_EXPR", "cyclic MData chain"))
        }
    }
}

/// Zero-copy bounds and tag validation of a single `SrcNode` inside `GlobalArena::exprs`.
#[inline(always)]
pub(super) fn validate_arena_expr_node(
    arena: &GlobalArena,
    node: SrcNode,
    idx: usize,
    limit_u32: u32,
) -> R<()> {
    let num_names = arena.names.len();
    let num_levels = arena.levels.len();
    match node.tag() {
        TAG_BVAR | TAG_FVAR => Ok(()),
        TAG_SORT => {
            if (node.b() as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", node.b()),
                ));
            }
            Ok(())
        }
        TAG_CONST => {
            if (node.a() as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", node.a()),
                ));
            }
            let b = node.b();
            if b != 0 {
                let Some(lvls) = arena.exprs.lists.try_get(b) else {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL_SLICE",
                        format!("Const level list {b} out of bounds in expr {idx}"),
                    ));
                };
                for &lid in lvls {
                    if (lid as usize) >= num_levels {
                        return Err(V2Error::invalid(
                            "INVALID_LEVEL",
                            format!("LevelId({lid}) out of bounds in Const expr {idx}"),
                        ));
                    }
                }
            }
            Ok(())
        }
        TAG_APP | TAG_LAM | TAG_PI => {
            if node.a() >= limit_u32 || node.b() >= limit_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("binary expr child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        TAG_LET => {
            let Some(&(ty, val)) = arena.exprs.lets.get(node.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE wide index {} out of bounds in expr {idx}", node.a()),
                ));
            };
            if ty >= limit_u32 || val >= limit_u32 || node.b() >= limit_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        TAG_NAT => match node.a() {
            NAT_INLINE_U32 => Ok(()),
            NAT_TABLE_U64 => {
                if (node.b() as usize) >= arena.exprs.nat64s.len() {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("LitNat u64 index {} out of bounds in expr {idx}", node.b()),
                    ));
                }
                Ok(())
            }
            NAT_COLD_BIG => {
                if (node.b() as usize) >= arena.cold_bignats.len() {
                    return Err(V2Error::invalid(
                        "INVALID_BIGNAT",
                        format!("cold_bignats index {} out of bounds", node.b()),
                    ));
                }
                Ok(())
            }
            _ => Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("invalid LitNat sub-kind {} in expr {idx}", node.a()),
            )),
        },
        TAG_STR => {
            if (node.b() as usize) >= arena.cold_strings.len() {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", node.b()),
                ));
            }
            Ok(())
        }
        TAG_BYTES => {
            if (node.b() as usize) >= arena.cold_bytes.len() {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", node.b()),
                ));
            }
            Ok(())
        }
        TAG_PROJ => {
            let Some(&(sname, _)) = arena.exprs.projs.get(node.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj wide index {} out of bounds in expr {idx}", node.a()),
                ));
            };
            if (sname as usize) >= num_names || node.b() >= limit_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        _ => Err(V2Error::invalid(
            "INVALID_EXPR",
            format!("invalid SrcNode tag {} in expr {idx}", node.tag()),
        )),
    }
}
