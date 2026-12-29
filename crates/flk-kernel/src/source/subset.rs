//! Minimal self-contained subset extraction (`OwnedProgram::from_arena_subset`) for non-TCB audit.

use super::classify::{DeclEntry, DeclKind};
use super::expr::{
    Lists, SrcNode, E, HIGH_USE, MAX_28BIT, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64,
    SKIPPED_PARTIAL, SKIPPED_UNSAFE, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM,
    TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use super::lower::{intern_name_list, validate_tampered_expr_hot};
use super::OwnedProgram;
use crate::arena::intern::GlobalArena;
use crate::types::{Decl, DeclId, DefinitionSafety, ExprId, ExprTag};
use crate::{V2Error, R};
use rustc_hash::{FxHashMap, FxHashSet};

impl OwnedProgram {
    /// Extract only the declaration subset `ordered_decls` and their reachable expression
    /// sub-DAG into a compact self-contained `OwnedProgram` (used by non-TCB `flk-builtins-audit`).
    pub(crate) fn from_arena_subset(arena: &GlobalArena, ordered_decls: &[DeclId]) -> R<Self> {
        let num_names = arena.names.len();
        let num_levels = arena.levels.len();
        let total_exprs = arena.exprs.nodes.len();
        if num_names >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {num_names} exceeds 28-bit index limit"
            )));
        }
        let mut owned = Self::new_owned();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.owned_exprs_mut().lists = Lists::with_singletons(num_levels);
        owned.by_name.resize(num_names.max(1), u32::MAX);
        let mut expr_map: FxHashMap<u32, E> = FxHashMap::default();
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        let limit_u32 = total_exprs as u32;

        let translate_expr = |root: ExprId,
                              owned: &mut OwnedProgram,
                              expr_map: &mut FxHashMap<u32, E>,
                              _lvl_buf: &mut Vec<u32>|
         -> R<E> {
            let root = ExprId(arena.expr_wide.resolve_mdata(root.0));
            if let Some(&e) = expr_map.get(&root.0) {
                return Ok(e);
            }
            let mut work: Vec<(ExprId, bool)> = vec![(root, false)];
            let mut visiting: FxHashSet<u32> = FxHashSet::default();
            while let Some((raw, done)) = work.pop() {
                let id = ExprId(arena.expr_wide.resolve_mdata(raw.0));
                if expr_map.contains_key(&id.0) {
                    continue;
                }
                if !arena.expr_wide.tampered.is_empty() {
                    if let Some(&hot) = arena.expr_wide.tampered.get(&id.0) {
                        validate_tampered_expr_hot(arena, hot, id.0 as usize, limit_u32)?;
                        if hot.tag == ExprTag::MData {
                            work.push((ExprId(hot.a), false));
                            continue;
                        }
                    }
                }
                let Some(&node) = arena.exprs.nodes.get(id.0 as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("expression id {} out of bounds", id.0),
                    ));
                };
                if !done {
                    match node.tag() {
                        TAG_APP | TAG_LAM | TAG_PI => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(node.b()), false));
                            work.push((ExprId(node.a()), false));
                            continue;
                        }
                        TAG_LET => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            let Some(&(ty, val)) = arena.exprs.lets.get(node.a() as usize) else {
                                return Err(V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("LetE wide index {} out of bounds", node.a()),
                                ));
                            };
                            work.push((id, true));
                            work.push((ExprId(node.b()), false));
                            work.push((ExprId(val), false));
                            work.push((ExprId(ty), false));
                            continue;
                        }
                        TAG_PROJ => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(node.b()), false));
                            continue;
                        }
                        _ => {}
                    }
                } else {
                    visiting.remove(&id.0);
                }

                let map_child = |c: u32| -> E {
                    let canon = arena.expr_wide.resolve_mdata(c);
                    expr_map[&canon]
                };
                let store = owned.owned_exprs_mut();
                let new_node = match node.tag() {
                    TAG_BVAR | TAG_FVAR => node,
                    TAG_SORT => {
                        if (node.b() as usize) >= num_levels {
                            return Err(V2Error::invalid(
                                "INVALID_LEVEL",
                                format!("LevelId({}) out of bounds in expr {}", node.b(), id.0),
                            ));
                        }
                        node
                    }
                    TAG_CONST => {
                        if (node.a() as usize) >= num_names {
                            return Err(V2Error::invalid(
                                "INVALID_NAME",
                                format!(
                                    "NameId({}) out of bounds in Const expr {}",
                                    node.a(),
                                    id.0
                                ),
                            ));
                        }
                        let new_list = if node.b() == 0 {
                            0
                        } else {
                            let Some(lvls) = arena.exprs.lists.try_get(node.b()) else {
                                return Err(V2Error::invalid(
                                    "INVALID_LEVEL_SLICE",
                                    format!("Const level list {} out of bounds", node.b()),
                                ));
                            };
                            for &lid in lvls {
                                if (lid as usize) >= num_levels {
                                    return Err(V2Error::invalid(
                                        "INVALID_LEVEL",
                                        format!("LevelId({lid}) out of bounds in Const expr"),
                                    ));
                                }
                            }
                            store.lists.intern(lvls)
                        };
                        SrcNode::new(TAG_CONST, node.a(), new_list, node.uses)
                    }
                    TAG_APP | TAG_LAM | TAG_PI => SrcNode::new(
                        node.tag(),
                        map_child(node.a()),
                        map_child(node.b()),
                        node.uses,
                    ),
                    TAG_LET => {
                        let &(raw_ty, raw_val) =
                            arena.exprs.lets.get(node.a() as usize).ok_or_else(|| {
                                V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("LetE wide index {} out of bounds", node.a()),
                                )
                            })?;
                        let let_idx = store.lets.len();
                        if let_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                        }
                        store.lets.push((map_child(raw_ty), map_child(raw_val)));
                        SrcNode::new(TAG_LET, let_idx as u32, map_child(node.b()), node.uses)
                    }
                    TAG_NAT => match node.a() {
                        NAT_INLINE_U32 => node,
                        NAT_TABLE_U64 => {
                            let &v =
                                arena.exprs.nat64s.get(node.b() as usize).ok_or_else(|| {
                                    V2Error::invalid(
                                        "INVALID_EXPR",
                                        format!("LitNat u64 index {} out of bounds", node.b()),
                                    )
                                })?;
                            let idx64 = u32::try_from(store.nat64s.len())
                                .map_err(|_| V2Error::declined("nat64 literal table overflow"))?;
                            store.nat64s.push(v);
                            SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx64, 0)
                        }
                        NAT_COLD_BIG => {
                            if (node.b() as usize) >= arena.cold_bignats.len() {
                                return Err(V2Error::invalid(
                                    "INVALID_BIGNAT",
                                    format!("cold_bignats index {} out of bounds", node.b()),
                                ));
                            }
                            node
                        }
                        _ => {
                            return Err(V2Error::invalid(
                                "INVALID_EXPR",
                                format!("invalid LitNat sub-kind {}", node.a()),
                            ));
                        }
                    },
                    TAG_STR => {
                        if (node.b() as usize) >= arena.cold_strings.len() {
                            return Err(V2Error::invalid(
                                "INVALID_STRING",
                                format!("cold_strings index {} out of bounds", node.b()),
                            ));
                        }
                        node
                    }
                    TAG_BYTES => {
                        if (node.b() as usize) >= arena.cold_bytes.len() {
                            return Err(V2Error::invalid(
                                "INVALID_BYTES",
                                format!("cold_bytes index {} out of bounds", node.b()),
                            ));
                        }
                        node
                    }
                    TAG_PROJ => {
                        let &(sname, fidx) =
                            arena.exprs.projs.get(node.a() as usize).ok_or_else(|| {
                                V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("Proj wide index {} out of bounds", node.a()),
                                )
                            })?;
                        if (sname as usize) >= num_names {
                            return Err(V2Error::invalid(
                                "INVALID_NAME",
                                format!("Proj struct NameId({sname}) out of bounds"),
                            ));
                        }
                        let proj_idx = store.projs.len();
                        if proj_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                        }
                        store.projs.push((sname, fidx));
                        SrcNode::new(TAG_PROJ, proj_idx as u32, map_child(node.b()), node.uses)
                    }
                    _ => {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("invalid SrcNode tag {}", node.tag()),
                        ));
                    }
                };
                if store.nodes.len() >= MAX_28BIT {
                    return Err(V2Error::declined("subset expr count exceeds 28-bit limit"));
                }
                let e = store.nodes.len() as E;
                store.nodes.push(new_node);
                if (new_node.uses & HIGH_USE) != 0 {
                    let hi = arena.exprs.uses_hi.get(id.0);
                    if hi != 0 {
                        store.uses_hi.set(e, hi);
                    }
                }
                expr_map.insert(id.0, e);
            }
            Ok(expr_map[&root.0])
        };

        for &did in ordered_decls {
            let Some(decl) = arena.decls.get(did.0 as usize) else {
                continue;
            };
            let name = decl.name();
            let ni = name.0 as usize;
            if ni >= owned.by_name.len() || owned.by_name[ni] != u32::MAX {
                continue;
            }
            let new_id = owned.decls.len() as u32;
            let entry = match decl {
                Decl::Axiom {
                    level_params,
                    ty,
                    is_unsafe,
                    ..
                } => {
                    if *is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Axiom,
                        group: new_id,
                    }
                }
                Decl::Definition {
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    ..
                } => {
                    if *safety == DefinitionSafety::Unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    if *safety == DefinitionSafety::Partial {
                        owned.by_name[ni] = SKIPPED_PARTIAL;
                        continue;
                    }
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let val_e = translate_expr(*val, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, level_params);
                    let kind =
                        Self::build_def_kind(&owned.owned_exprs().nodes, val_e, *hints, *safety);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind,
                        group: new_id,
                    }
                }
                Decl::Theorem {
                    level_params,
                    ty,
                    val,
                    ..
                } => {
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let val_e = translate_expr(*val, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Thm(val_e),
                        group: new_id,
                    }
                }
                Decl::Opaque {
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    ..
                } => {
                    if *is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let val_e = translate_expr(*val, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Opaque(val_e),
                        group: new_id,
                    }
                }
                Decl::Quot {
                    level_params,
                    ty,
                    kind,
                    ..
                } => {
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Quot(*kind),
                        group: new_id,
                    }
                }
                Decl::Inductive(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, &info.level_params);
                    let ind_id = owned.inds.len() as u32;
                    let (returns_prop, returns_type) = info
                        .num_params
                        .checked_add(info.num_indices)
                        .map_or((false, false), |n| {
                            super::classify::classify_ind_sort(
                                &owned.owned_exprs().nodes,
                                &arena.levels,
                                ty_e,
                                n,
                            )
                        });
                    owned.inds.push(super::classify::IndEntry {
                        params: info.num_params,
                        indices: info.num_indices,
                        nested: info.num_nested,
                        rec: info.is_rec,
                        reflexive: info.is_reflexive,
                        v320_flags: arena.ind_v320_flags(info.name),
                        returns_prop,
                        returns_type,
                        not_proof_fields: 0,
                        ctors: info.ctors.iter().map(|c| c.0).collect(),
                        all: info.all.iter().map(|a| a.0).collect(),
                    });
                    DeclEntry {
                        name: info.name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Ind(ind_id),
                        group: new_id,
                    }
                }
                Decl::Constructor(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, &info.level_params);
                    owned.build_ctor_entry(info, ty_e, params, new_id)
                }
                Decl::Recursor(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(owned.decl_lists_mut(), &mut lvl_buf, &info.level_params);
                    let mut rule_rhss = Vec::with_capacity(info.rules.len());
                    for r in &info.rules {
                        rule_rhss.push(translate_expr(
                            r.rhs,
                            &mut owned,
                            &mut expr_map,
                            &mut lvl_buf,
                        )?);
                    }
                    let n_prefix = info
                        .num_params
                        .saturating_add(info.num_motives)
                        .saturating_add(info.num_minors);
                    let mut rules = Vec::with_capacity(info.rules.len());
                    {
                        let store = owned.owned_exprs();
                        for (rule, &rhs) in info.rules.iter().zip(rule_rhss.iter()) {
                            let (simple_minor, rec_field) = super::classify::detect_rec_rule_shape(
                                &store.nodes,
                                &store.lists,
                                &arena.levels,
                                info.name.0,
                                &info.level_params,
                                info.num_indices,
                                rhs,
                                n_prefix,
                                rule.nfields,
                            );
                            rules.push(super::classify::RecRuleEntry {
                                ctor: rule.ctor.0,
                                fields: rule.nfields,
                                rhs,
                                simple_minor,
                                rec_field,
                            });
                        }
                    }
                    let rec_id = owned.recs.len() as u32;
                    let major = u64::from(info.num_params)
                        + u64::from(info.num_motives)
                        + u64::from(info.num_minors)
                        + u64::from(info.num_indices);
                    owned.recs.push(super::classify::RecEntry {
                        name: info.name.0,
                        params: info.num_params,
                        indices: info.num_indices,
                        motives: info.num_motives,
                        minors: info.num_minors,
                        major,
                        k: info.k,
                        rules: rules.into_boxed_slice(),
                        all: info.all.iter().map(|a| a.0).collect(),
                    });
                    DeclEntry {
                        name: info.name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Rec(rec_id),
                        group: new_id,
                    }
                }
            };
            owned.by_name[ni] = new_id;
            owned.decls.push(entry);
        }

        owned.synced_exprs = owned.owned_exprs().nodes.len();
        owned.rebuild_name_flags(&arena.levels);
        Ok(owned)
    }
}
