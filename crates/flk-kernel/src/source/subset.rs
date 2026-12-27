//! Minimal self-contained subset lowering (`OwnedProgram::from_arena_subset`) for non-TCB audit.

use super::classify::{DeclEntry, DeclKind};
use super::expr::{List, Lists, SrcExpr, SrcNode, E, MAX_28BIT, SKIPPED_PARTIAL, SKIPPED_UNSAFE};
use super::lower::{
    compute_level_open, compute_node_uses, intern_name_list, lower_packed_expr,
    validate_const_level_slice, ExprLowerSink,
};
use super::OwnedProgram;
use crate::arena::intern::GlobalArena;
use crate::types::{
    packed_tag, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, LevelId, PackedExpr,
};
use crate::{V2Error, R};
use rustc_hash::{FxHashMap, FxHashSet};

impl OwnedProgram {
    /// Translate only the declaration subset `ordered_decls` and their reachable expression
    /// sub-DAG into a compact self-contained `OwnedProgram` (used by non-TCB `flk-builtins-audit`).
    pub(crate) fn from_arena_subset(arena: &GlobalArena, ordered_decls: &[DeclId]) -> R<Self> {
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.lists = Lists::with_singletons(arena.levels.len());
        owned.by_name.resize(arena.names.len().max(1), u32::MAX);
        let level_open = compute_level_open(&arena.levels);
        let mut expr_map: FxHashMap<u32, E> = FxHashMap::default();
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);

        let strip_mdata_local = |mut cur: ExprId| -> ExprId {
            let mut hops = 0usize;
            while hops < 1024 {
                let Some(&raw) = arena.expr_packed.get(cur.0 as usize) else {
                    break;
                };
                let p = PackedExpr::from_raw(raw);
                if p.tag() == packed_tag::MDATA {
                    cur = ExprId(p.b());
                    hops += 1;
                } else if p.tag() == packed_tag::WIDE {
                    if let Some(hot) = arena.expr_wide.overflow.get(p.b() as usize) {
                        if hot.tag == ExprTag::MData {
                            cur = ExprId(hot.a);
                            hops += 1;
                            continue;
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            cur
        };

        let translate_expr = |root: ExprId,
                              owned: &mut OwnedProgram,
                              expr_map: &mut FxHashMap<u32, E>,
                              lvl_buf: &mut Vec<u32>|
         -> R<E> {
            let root = strip_mdata_local(root);
            if let Some(&e) = expr_map.get(&root.0) {
                return Ok(e);
            }
            let mut work: Vec<(ExprId, bool)> = vec![(root, false)];
            let mut visiting: FxHashSet<u32> = FxHashSet::default();
            while let Some((raw, done)) = work.pop() {
                let id = strip_mdata_local(raw);
                if expr_map.contains_key(&id.0) {
                    continue;
                }
                let Some(&packed_raw) = arena.expr_packed.get(id.0 as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("expression id {} out of bounds", id.0),
                    ));
                };
                let p = PackedExpr::from_raw(packed_raw);
                if !done {
                    match p.tag() {
                        packed_tag::APP | packed_tag::LAM | packed_tag::PI => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(p.b()), false));
                            work.push((ExprId(p.a()), false));
                            continue;
                        }
                        packed_tag::LET => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            let Some(&(ty, val)) = arena.expr_wide.lets.get(p.a() as usize) else {
                                return Err(V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("LetE wide index {} out of bounds", p.a()),
                                ));
                            };
                            work.push((id, true));
                            work.push((ExprId(p.b()), false));
                            work.push((ExprId(val), false));
                            work.push((ExprId(ty), false));
                            continue;
                        }
                        packed_tag::PROJ => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(p.b()), false));
                            continue;
                        }
                        packed_tag::MDATA => {
                            return Err(V2Error::invalid(
                                "INVALID_MDATA",
                                "cyclic or over-deep MData wrapper",
                            ));
                        }
                        packed_tag::WIDE => {
                            let Some(&hot) = arena.expr_wide.overflow.get(p.b() as usize) else {
                                return Err(V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("Wide overflow index {} out of bounds", p.b()),
                                ));
                            };
                            match hot.tag {
                                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                                    if !visiting.insert(id.0) {
                                        return Err(V2Error::invalid(
                                            "CYCLIC_EXPR",
                                            format!("cyclic expression graph at ExprId({})", id.0),
                                        ));
                                    }
                                    work.push((id, true));
                                    work.push((ExprId(hot.b), false));
                                    work.push((ExprId(hot.a), false));
                                    continue;
                                }
                                ExprTag::LetE => {
                                    if !visiting.insert(id.0) {
                                        return Err(V2Error::invalid(
                                            "CYCLIC_EXPR",
                                            format!("cyclic expression graph at ExprId({})", id.0),
                                        ));
                                    }
                                    work.push((id, true));
                                    work.push((ExprId(hot.c), false));
                                    work.push((ExprId(hot.b), false));
                                    work.push((ExprId(hot.a), false));
                                    continue;
                                }
                                ExprTag::Proj => {
                                    if !visiting.insert(id.0) {
                                        return Err(V2Error::invalid(
                                            "CYCLIC_EXPR",
                                            format!("cyclic expression graph at ExprId({})", id.0),
                                        ));
                                    }
                                    work.push((id, true));
                                    work.push((ExprId(hot.c), false));
                                    continue;
                                }
                                ExprTag::MData => {
                                    return Err(V2Error::invalid(
                                        "INVALID_MDATA",
                                        "cyclic or over-deep MData wrapper",
                                    ));
                                }
                                ExprTag::BVar
                                | ExprTag::Sort
                                | ExprTag::Const
                                | ExprTag::FVar
                                | ExprTag::LitNat
                                | ExprTag::LitStr
                                | ExprTag::LitBytes => {}
                            }
                        }
                        _ => {}
                    }
                } else {
                    visiting.remove(&id.0);
                }
                struct SubsetSink<'a> {
                    arena: &'a GlobalArena,
                    owned: &'a mut OwnedProgram,
                    expr_map: &'a FxHashMap<u32, E>,
                    lvl_buf: &'a mut Vec<u32>,
                }

                impl ExprLowerSink for SubsetSink<'_> {
                    #[inline]
                    fn intern_single_level(&mut self, lid: u32) -> R<List> {
                        Ok(self.owned.lists.intern(&[lid]))
                    }

                    #[inline]
                    fn intern_const_levels(
                        &mut self,
                        cold_levels: &[LevelId],
                        num_levels: usize,
                        start: usize,
                        count: usize,
                        idx: usize,
                    ) -> R<List> {
                        validate_const_level_slice(
                            cold_levels,
                            num_levels,
                            start,
                            count,
                            idx,
                            self.lvl_buf,
                        )?;
                        Ok(self.owned.lists.intern(self.lvl_buf))
                    }

                    #[inline]
                    fn map_child(&self, child: u32, _idx: usize, _kind: &'static str) -> R<E> {
                        let mut cur = ExprId(child);
                        let mut hops = 0usize;
                        while hops < 1024 {
                            let Some(&r) = self.arena.expr_packed.get(cur.0 as usize) else {
                                break;
                            };
                            let cp = PackedExpr::from_raw(r);
                            if cp.tag() == packed_tag::MDATA {
                                cur = ExprId(cp.b());
                                hops += 1;
                            } else if cp.tag() == packed_tag::WIDE {
                                if let Some(h) = self.arena.expr_wide.overflow.get(cp.b() as usize)
                                {
                                    if h.tag == ExprTag::MData {
                                        cur = ExprId(h.a);
                                        hops += 1;
                                        continue;
                                    }
                                }
                                break;
                            } else {
                                break;
                            }
                        }
                        Ok(self.expr_map[&cur.0])
                    }

                    #[inline]
                    fn push_let(&mut self, ty: E, val: E, _idx: usize) -> R<u32> {
                        let let_idx = self.owned.lets.len();
                        if let_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                        }
                        self.owned.lets.push((ty, val));
                        Ok(let_idx as u32)
                    }

                    #[inline]
                    fn push_proj(&mut self, sname: u32, fidx: u32, _idx: usize) -> R<u32> {
                        let proj_idx = self.owned.projs.len();
                        if proj_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                        }
                        self.owned.projs.push((sname, fidx));
                        Ok(proj_idx as u32)
                    }

                    #[inline]
                    fn push_nat64(&mut self, v: u64, _idx: usize) -> R<u32> {
                        let idx64 = u32::try_from(self.owned.nat64s.len())
                            .map_err(|_| V2Error::declined("nat64 literal table overflow"))?;
                        self.owned.nat64s.push(v);
                        Ok(idx64)
                    }

                    #[inline]
                    fn push_mdata(&mut self, _idx: usize) -> R<SrcExpr> {
                        unreachable!()
                    }
                }

                let mut sink = SubsetSink {
                    arena,
                    owned,
                    expr_map,
                    lvl_buf,
                };
                let src = lower_packed_expr(arena, p, id.0 as usize, &mut sink)?;
                if owned.nodes.len() >= MAX_28BIT {
                    return Err(V2Error::declined("subset expr count exceeds 28-bit limit"));
                }
                let e = owned.nodes.len() as E;
                let (lo, hi) = compute_node_uses(
                    src,
                    &owned.lets,
                    &owned.lists,
                    &level_open,
                    &owned.nodes,
                    &owned.uses_hi,
                );
                owned.nodes.push(SrcNode::from_expr(src, lo));
                if hi != 0 {
                    owned.uses_hi.set(e, hi);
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
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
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
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    let kind = owned.build_def_kind(val_e, *hints, *safety);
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
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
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
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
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
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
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
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    owned.build_ind_entry(
                        &arena.levels,
                        info,
                        ty_e,
                        params,
                        new_id,
                        arena.ind_v320_flags(info.name),
                    )
                }
                Decl::Constructor(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    owned.build_ctor_entry(info, ty_e, params, new_id)
                }
                Decl::Recursor(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    let mut rule_rhss = Vec::with_capacity(info.rules.len());
                    for r in &info.rules {
                        rule_rhss.push(translate_expr(
                            r.rhs,
                            &mut owned,
                            &mut expr_map,
                            &mut lvl_buf,
                        )?);
                    }
                    owned.build_rec_entry(&arena.levels, info, ty_e, params, &rule_rhss, new_id)
                }
            };
            owned.by_name[ni] = new_id;
            owned.decls.push(entry);
        }

        owned.rebuild_name_flags(&arena.levels);
        Ok(owned)
    }
}
