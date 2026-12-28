//! Arena ingestion, parallel/sequential expression translation, and declaration synchronization.

use super::classify::{
    classify_def_fast, classify_ind_sort, detect_rec_rule_shape, CtorEntry, DeclEntry, DeclKind,
    IndEntry, RecEntry, RecRuleEntry,
};
#[cfg(feature = "native-io")]
use super::expr::SINGLETON_BIT;
use super::expr::{
    List, Lists, Name, SrcExpr, SrcNode, E, MAX_28BIT, NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64,
    PARTIAL_BIT, SKIPPED_PARTIAL, SKIPPED_UNSAFE, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST,
    TAG_FVAR, TAG_INVALID, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use super::lower::{
    check_decl_all, check_dup_level_params, expr_mentions_const_src, intern_name_list,
    is_decl_unsafe, lower_packed_expr, register_name, strip_mdata, strip_mdata_slices,
    sync_uses_range, validate_const_level_slice, validate_packed_expr_in_place, ExprLowerSink,
};
use super::{Group, OwnedProgram, SyncWaveDelta};
use crate::arena::intern::{expr_uses, GlobalArena};
use crate::decl::{
    check_reexport_and_upgrade_cycles, check_reexport_cycles_on_src, decl_unit_span,
    expr_has_loose_bvar_exact, expr_has_loose_bvar_exact_src,
    validate_extra_theorems_against_arena,
};
use crate::readback::format_name;
use crate::types::{
    ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId, LevelNode, NameId,
    PackedExpr, RecursorInfo, ReducibilityHints,
};
use crate::{CheckPolicy, V2Error, R};
use rustc_hash::FxHashSet;

impl OwnedProgram {
    pub(crate) fn from_arena(arena: &GlobalArena, policy: CheckPolicy, workers: usize) -> R<Self> {
        Self::from_arena_with_freeze(arena, policy, workers, true)
    }

    pub(crate) fn from_arena_unfrozen(
        arena: &GlobalArena,
        policy: CheckPolicy,
        workers: usize,
    ) -> R<Self> {
        Self::from_arena_with_freeze(arena, policy, workers, false)
    }

    /// True zero-copy consuming lowering: moves `GlobalArena::expr_packed`, `lets`, `projs`,
    /// and `nat64s` directly into `OwnedProgram`, validates and selectively rewrites multi-level
    /// `Const`s and `MData` in place, and releases dead arena tables before checking.
    pub(crate) fn from_arena_consuming(
        arena: &mut GlobalArena,
        policy: CheckPolicy,
        workers: usize,
    ) -> R<Self> {
        if !arena.expr_wide.overflow.is_empty() {
            let owned = Self::from_arena(arena, policy, workers)?;
            if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
                validate_extra_theorems_against_arena(
                    arena,
                    &arena.extra_theorems,
                    arena.decls.len(),
                )
                .map_err(V2Error::from_outcome)?;
                check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
                    .map_err(V2Error::from_outcome)?;
            }
            arena.release_expr_hot_and_tables();
            return Ok(owned);
        }

        let n = arena.expr_packed.len();
        if arena.expr_uses.len() != n {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "expr_uses length {} does not match expr_packed length {n}",
                    arena.expr_uses.len()
                ),
            ));
        }
        if n >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "expression count {n} exceeds 28-bit index limit"
            )));
        }
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        if arena.expr_wide.lets.len() >= MAX_28BIT {
            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
        }
        if arena.expr_wide.projs.len() >= MAX_28BIT {
            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
        }
        if arena.expr_wide.nat64s.len() > u32::MAX as usize {
            return Err(V2Error::declined("nat64 literal table overflow"));
        }

        // Drop non-checking arena tables upfront to minimize peak RSS during lowering.
        // Keep `let_non_dep_bits` until after `extra_theorems` alpha-equiv validation if needed.
        arena.drop_expr_intern_tables();
        arena.cold_binders = Vec::new();
        arena.expr_wide.binder_entries = Vec::new();
        if arena.extra_theorems.is_empty() {
            arena.expr_wide.let_non_dep_bits = Vec::new();
        }

        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.lists = Lists::with_singletons(arena.levels.len());
        let reserved_singletons = owned.lists.singletons.len();
        let mut raw_exprs = std::mem::take(&mut arena.expr_packed);
        owned.lets = std::mem::take(&mut arena.expr_wide.lets);
        owned.projs = std::mem::take(&mut arena.expr_wide.projs);
        owned.nat64s = std::mem::take(&mut arena.expr_wide.nat64s);
        owned.decls.reserve(arena.decls.len());
        owned.groups.reserve(arena.decls.len());
        owned.inds.reserve(arena.inductive_blocks.len());
        owned.recs.reserve(arena.inductive_blocks.len());
        owned.ctors.reserve(arena.inductive_blocks.len() * 2);

        let n_u32 = n as u32;
        let num_names = arena.names.len();
        let num_levels = arena.levels.len();
        let nat64s_len = owned.nat64s.len();
        let cold_bignats_len = arena.cold_bignats.len();
        let cold_strings_len = arena.cold_strings.len();
        let cold_bytes_len = arena.cold_bytes.len();

        #[cfg(feature = "native-io")]
        let use_parallel = workers > 1 && n >= 65_536;
        #[cfg(not(feature = "native-io"))]
        let use_parallel = {
            let _ = workers;
            false
        };

        if use_parallel {
            #[cfg(feature = "native-io")]
            {
                let eff = workers.min(16).min(n / 16_384).max(1);
                let chunk_len = n.div_ceil(eff);
                struct ConsumeChunk {
                    lists: Lists,
                    const2_pos: Vec<(u32, List)>,
                    mdata_pos: Vec<u32>,
                }
                let const_spans_ref = &arena.expr_wide.const_spans;
                let cold_levels_ref = &arena.cold_levels;
                let lets_ref = &owned.lets;
                let projs_ref = &owned.projs;

                let chunks: Vec<ConsumeChunk> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(eff);
                    for (chunk_i, slice) in raw_exprs.chunks(chunk_len).enumerate() {
                        let base_idx = chunk_i * chunk_len;
                        handles.push(scope.spawn(move || -> R<ConsumeChunk> {
                            let mut chunk = ConsumeChunk {
                                lists: Lists::new(),
                                const2_pos: Vec::new(),
                                mdata_pos: Vec::new(),
                            };
                            let mut lvl_buf = Vec::with_capacity(8);
                            for (off, &raw) in slice.iter().enumerate() {
                                let p = PackedExpr::from_raw(raw);
                                validate_packed_expr_in_place(
                                    p,
                                    base_idx + off,
                                    n_u32,
                                    num_names,
                                    num_levels,
                                    reserved_singletons,
                                    lets_ref,
                                    projs_ref,
                                    nat64s_len,
                                    const_spans_ref,
                                    cold_levels_ref,
                                    cold_bignats_len,
                                    cold_strings_len,
                                    cold_bytes_len,
                                    &mut lvl_buf,
                                    &mut chunk.lists,
                                    |local_id| chunk.const2_pos.push((off as u32, local_id)),
                                    |m_idx| chunk.mdata_pos.push(m_idx),
                                )?;
                            }
                            Ok(chunk)
                        }));
                    }
                    let mut results = Vec::with_capacity(handles.len());
                    for h in handles {
                        results.push(h.join().unwrap_or_else(|_| {
                            Err(V2Error::declined("ProgramView worker panicked"))
                        })?);
                    }
                    Ok(results)
                })?;

                let mut list_remaps: Vec<Vec<List>> = Vec::with_capacity(chunks.len());
                let mut all_mdata: Vec<u32> = Vec::new();
                for chunk in &chunks {
                    let mut remap = Vec::with_capacity(chunk.lists.spans.len());
                    remap.push(0);
                    for lid in 1..chunk.lists.spans.len() {
                        remap.push(owned.lists.intern(chunk.lists.get(lid as List)));
                    }
                    list_remaps.push(remap);
                    all_mdata.extend_from_slice(&chunk.mdata_pos);
                }

                if !all_mdata.is_empty() {
                    owned.has_any_mdata = true;
                    owned.mdata_bits.resize(n.div_ceil(64), 0);
                    owned.mdata_target.reserve(all_mdata.len());
                    for &idx in &all_mdata {
                        let inner = strip_mdata_slices(&raw_exprs, &[], idx)?;
                        if (inner as usize) >= n {
                            return Err(V2Error::invalid(
                                "INVALID_EXPR",
                                format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                            ));
                        }
                        owned.mdata_bits[(idx as usize) >> 6] |= 1u64 << (idx & 63);
                        owned.mdata_target.insert(idx, inner);
                    }
                }
                let has_mdata = owned.has_any_mdata;
                let is_mdata_ref = &owned.mdata_bits;
                let mdata_target_ref = &owned.mdata_target;

                std::thread::scope(|scope| {
                    for ((out_slice, chunk), remap) in raw_exprs
                        .chunks_mut(chunk_len)
                        .zip(chunks.iter())
                        .zip(list_remaps.iter())
                    {
                        if !has_mdata && chunk.const2_pos.is_empty() {
                            continue;
                        }
                        scope.spawn(move || {
                            for &(off, local_id) in &chunk.const2_pos {
                                let cur = SrcExpr::from_raw(out_slice[off as usize]);
                                let gid = if (local_id & SINGLETON_BIT) != 0 {
                                    local_id
                                } else {
                                    remap[local_id as usize]
                                };
                                out_slice[off as usize] =
                                    SrcExpr::new(TAG_CONST, cur.a(), gid).raw();
                            }
                            if has_mdata {
                                let resolve = |id: u32| -> u32 {
                                    if (is_mdata_ref[(id as usize) >> 6] & (1u64 << (id & 63))) != 0
                                    {
                                        mdata_target_ref[&id]
                                    } else {
                                        id
                                    }
                                };
                                for slot in out_slice.iter_mut() {
                                    let cur = SrcExpr::from_raw(*slot);
                                    match cur.tag() {
                                        TAG_APP | TAG_LAM | TAG_PI => {
                                            let a = resolve(cur.a());
                                            let b = resolve(cur.b());
                                            if a != cur.a() || b != cur.b() {
                                                *slot = SrcExpr::new(cur.tag(), a, b).raw();
                                            }
                                        }
                                        TAG_LET | TAG_PROJ => {
                                            let b = resolve(cur.b());
                                            if b != cur.b() {
                                                *slot = SrcExpr::new(cur.tag(), cur.a(), b).raw();
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        });
                    }
                });

                if has_mdata {
                    for (ty, val) in &mut owned.lets {
                        if (*ty as usize) < n
                            && (owned.mdata_bits[(*ty as usize) >> 6] & (1u64 << (*ty & 63))) != 0
                        {
                            *ty = owned.mdata_target[ty];
                        }
                        if (*val as usize) < n
                            && (owned.mdata_bits[(*val as usize) >> 6] & (1u64 << (*val & 63))) != 0
                        {
                            *val = owned.mdata_target[val];
                        }
                    }
                    for idx in all_mdata {
                        let inner = owned.mdata_target[&idx];
                        raw_exprs[idx as usize] = raw_exprs[inner as usize];
                    }
                }
            }
        } else {
            let mut lvl_buf = Vec::with_capacity(8);
            let mut all_mdata: Vec<u32> = Vec::new();
            let lets_ref = &owned.lets;
            let projs_ref = &owned.projs;
            let const_spans_ref = &arena.expr_wide.const_spans;
            let cold_levels_ref = &arena.cold_levels;
            for (idx, slot) in raw_exprs.iter_mut().enumerate() {
                let p = PackedExpr::from_raw(*slot);
                let mut rewrite_list: Option<List> = None;
                validate_packed_expr_in_place(
                    p,
                    idx,
                    n_u32,
                    num_names,
                    num_levels,
                    reserved_singletons,
                    lets_ref,
                    projs_ref,
                    nat64s_len,
                    const_spans_ref,
                    cold_levels_ref,
                    cold_bignats_len,
                    cold_strings_len,
                    cold_bytes_len,
                    &mut lvl_buf,
                    &mut owned.lists,
                    |gid| rewrite_list = Some(gid),
                    |m_idx| all_mdata.push(m_idx),
                )?;
                if let Some(gid) = rewrite_list {
                    *slot = SrcExpr::new(TAG_CONST, p.a(), gid).raw();
                }
            }
            if !all_mdata.is_empty() {
                owned.has_any_mdata = true;
                owned.mdata_bits.resize(n.div_ceil(64), 0);
                owned.mdata_target.reserve(all_mdata.len());
                for &idx in &all_mdata {
                    let inner = strip_mdata_slices(&raw_exprs, &[], idx)?;
                    if (inner as usize) >= n {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                        ));
                    }
                    owned.mdata_bits[(idx as usize) >> 6] |= 1u64 << (idx & 63);
                    owned.mdata_target.insert(idx, inner);
                }
                let bits = &owned.mdata_bits;
                let targets = &owned.mdata_target;
                let resolve = |id: u32| -> u32 {
                    if (bits[(id as usize) >> 6] & (1u64 << (id & 63))) != 0 {
                        targets[&id]
                    } else {
                        id
                    }
                };
                for slot in &mut raw_exprs {
                    let cur = SrcExpr::from_raw(*slot);
                    match cur.tag() {
                        TAG_APP | TAG_LAM | TAG_PI => {
                            let a = resolve(cur.a());
                            let b = resolve(cur.b());
                            if a != cur.a() || b != cur.b() {
                                *slot = SrcExpr::new(cur.tag(), a, b).raw();
                            }
                        }
                        TAG_LET | TAG_PROJ => {
                            let b = resolve(cur.b());
                            if b != cur.b() {
                                *slot = SrcExpr::new(cur.tag(), cur.a(), b).raw();
                            }
                        }
                        _ => {}
                    }
                }
                for (ty, val) in &mut owned.lets {
                    if (*ty as usize) < n {
                        *ty = resolve(*ty);
                    }
                    if (*val as usize) < n {
                        *val = resolve(*val);
                    }
                }
                for idx in all_mdata {
                    let inner = owned.mdata_target[&idx];
                    raw_exprs[idx as usize] = raw_exprs[inner as usize];
                }
            }
        }

        owned.nodes = raw_exprs
            .into_iter()
            .map(|r| SrcNode::from_expr(SrcExpr::from_raw(r), 0))
            .collect();
        owned.synced_exprs = n;
        owned.sync_uses_from(0, &arena.levels);
        // Drop level-span tables immediately before syncing declarations.
        arena.expr_wide.const_spans = Vec::new();
        arena.cold_levels = Vec::new();

        let _ = owned.sync_decls(arena, 0, policy)?;
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
            owned.validate_extra_theorems_on_owned(arena)?;
            owned.extra_theorems.reserve(arena.extra_theorems.len());
            for td in &arena.extra_theorems {
                let entry = owned.translate_theorem_decl(arena, td)?;
                owned.extra_theorems.push(entry);
            }
            check_reexport_cycles_on_src(
                arena,
                &owned.nodes,
                &owned.lets,
                &owned.projs,
                &arena.extra_theorems,
            )
            .map_err(V2Error::from_outcome)?;
        }
        owned.freeze();
        arena.release_expr_hot_and_tables();
        Ok(owned)
    }

    pub(super) fn expr_alpha_equiv_src(
        &self,
        arena: &GlobalArena,
        lhs: ExprId,
        rhs: ExprId,
    ) -> bool {
        let n = self.nodes.len();
        if (lhs.0 as usize) >= n || (rhs.0 as usize) >= n {
            return false;
        }
        if lhs == rhs {
            return true;
        }
        let mut stack: Vec<(u32, u32)> = vec![(lhs.0, rhs.0)];
        let mut seen: FxHashSet<(u32, u32)> = FxHashSet::default();
        while let Some((a, b)) = stack.pop() {
            if a == b || !seen.insert((a, b)) {
                continue;
            }
            let (Some(&ea), Some(&eb)) = (self.nodes.get(a as usize), self.nodes.get(b as usize))
            else {
                return false;
            };
            if ea.tag() != eb.tag() {
                return false;
            }
            match ea.tag() {
                TAG_BVAR | TAG_SORT | TAG_FVAR => {
                    if ea.b() != eb.b() {
                        return false;
                    }
                }
                TAG_CONST => {
                    if ea.a() != eb.a() || self.lists.get(ea.b()) != self.lists.get(eb.b()) {
                        return false;
                    }
                }
                TAG_APP | TAG_LAM | TAG_PI => {
                    stack.push((ea.b(), eb.b()));
                    stack.push((ea.a(), eb.a()));
                }
                TAG_LET => {
                    if arena.expr_wide.let_is_non_dep(ea.a())
                        != arena.expr_wide.let_is_non_dep(eb.a())
                    {
                        return false;
                    }
                    let (Some(&(ta, va)), Some(&(tb, vb))) = (
                        self.lets.get(ea.a() as usize),
                        self.lets.get(eb.a() as usize),
                    ) else {
                        return false;
                    };
                    stack.push((ea.b(), eb.b()));
                    stack.push((va, vb));
                    stack.push((ta, tb));
                }
                TAG_NAT => match (ea.a(), eb.a()) {
                    (NAT_INLINE_U32, NAT_INLINE_U32) => {
                        if ea.b() != eb.b() {
                            return false;
                        }
                    }
                    (NAT_TABLE_U64, NAT_TABLE_U64) => {
                        let (Some(&va), Some(&vb)) = (
                            self.nat64s.get(ea.b() as usize),
                            self.nat64s.get(eb.b() as usize),
                        ) else {
                            return false;
                        };
                        if va != vb {
                            return false;
                        }
                    }
                    (NAT_INLINE_U32, NAT_TABLE_U64) => {
                        if self.nat64s.get(eb.b() as usize).copied() != Some(u64::from(ea.b())) {
                            return false;
                        }
                    }
                    (NAT_TABLE_U64, NAT_INLINE_U32) => {
                        if self.nat64s.get(ea.b() as usize).copied() != Some(u64::from(eb.b())) {
                            return false;
                        }
                    }
                    (NAT_COLD_BIG, NAT_COLD_BIG) => {
                        let (Some(la), Some(lb)) = (
                            arena.cold_bignats.get(ea.b() as usize),
                            arena.cold_bignats.get(eb.b() as usize),
                        ) else {
                            return false;
                        };
                        if la != lb {
                            return false;
                        }
                    }
                    _ => return false,
                },
                TAG_STR => {
                    let (Some(sa), Some(sb)) = (
                        arena.cold_strings.get(ea.b() as usize),
                        arena.cold_strings.get(eb.b() as usize),
                    ) else {
                        return false;
                    };
                    if sa != sb {
                        return false;
                    }
                }
                TAG_BYTES => {
                    let (Some(ba), Some(bb)) = (
                        arena.cold_bytes.get(ea.b() as usize),
                        arena.cold_bytes.get(eb.b() as usize),
                    ) else {
                        return false;
                    };
                    if ba != bb {
                        return false;
                    }
                }
                TAG_PROJ => {
                    let (Some(&pa), Some(&pb)) = (
                        self.projs.get(ea.a() as usize),
                        self.projs.get(eb.a() as usize),
                    ) else {
                        return false;
                    };
                    if pa != pb {
                        return false;
                    }
                    stack.push((ea.b(), eb.b()));
                }
                _ => return false,
            }
        }
        true
    }

    pub(super) fn validate_extra_theorems_on_owned(&self, arena: &GlobalArena) -> R<()> {
        let slot_bound = arena.decls.len();
        for extra in &arena.extra_theorems {
            let Decl::Theorem {
                name,
                level_params,
                ty,
                ..
            } = extra
            else {
                let nm = format_name(arena, extra.name());
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!("re-exported declaration {nm} must be a Theorem"),
                )
                .at(&nm));
            };
            let Some(did) = arena.get_decl_id(*name) else {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!("re-exported theorem {nm} has no verified declaration slot"),
                )
                .at(&nm));
            };
            let idx = did.0 as usize;
            if idx >= slot_bound {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!(
                        "re-exported theorem {nm} slot {idx} is outside verified range (< {slot_bound})"
                    ),
                )
                .at(&nm));
            }
            if decl_unit_span(arena, idx).2 {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!(
                        "re-exported theorem {nm} target slot {idx} cannot be inside an inductive block"
                    ),
                )
                .at(&nm));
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
                    return Err(V2Error::invalid(
                        "INVALID_EXTRA_THEOREM",
                        format!(
                            "re-exported theorem {nm} target slot {idx} must be a Theorem or safe Axiom"
                        ),
                    )
                    .at(&nm));
                }
            };
            if main_name != *name
                || level_params.as_ref() != main_lps
                || !self.expr_alpha_equiv_src(arena, *ty, main_ty)
            {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!("re-exported theorem {nm} signature does not match target slot {idx}"),
                )
                .at(&nm));
            }
        }
        Ok(())
    }

    pub(super) fn check_decl_root_expr(
        &self,
        arena: &GlobalArena,
        decl_name: NameId,
        level_params: &[NameId],
        expr: ExprId,
    ) -> R<E> {
        let idx = expr.0 as usize;
        if idx >= self.nodes.len() {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    expr.0,
                    format_name(arena, decl_name)
                ),
            ));
        }
        let (loose, has_fvar, has_lp) = if !arena.expr_wide.overflow.is_empty() {
            (
                arena.loose_bvar_range(expr),
                arena.expr_has_fvar(expr),
                arena.expr_has_level_param(expr),
            )
        } else {
            let u = arena
                .expr_uses
                .get(idx)
                .copied()
                .unwrap_or(expr_uses::UNKNOWN);
            let loose = if (u & expr_uses::HIGH) == 0 {
                expr_uses::exact_loose_range(u)
            } else {
                arena.expr_wide.find_high_loose(expr.0).unwrap_or(u16::MAX)
            };
            (
                loose,
                arena.expr_wide.has_fvar(expr.0),
                (u & expr_uses::OPEN_LEVELS) != 0,
            )
        };
        if loose != 0
            && (loose != u16::MAX
                || if !arena.expr_packed.is_empty() {
                    expr_has_loose_bvar_exact(arena, expr)
                } else {
                    expr_has_loose_bvar_exact_src(
                        &self.nodes,
                        &self.lets,
                        &arena.expr_uses,
                        &arena.expr_wide,
                        expr,
                    )
                })
        {
            return Err(V2Error::invalid(
                "LOOSE_BVAR",
                format!(
                    "expression in {} contains loose BVar (range={})",
                    format_name(arena, decl_name),
                    loose
                ),
            ));
        }
        if has_fvar {
            return Err(V2Error::invalid(
                "LOOSE_FVAR",
                format!(
                    "expression in {} contains free variable (FVar)",
                    format_name(arena, decl_name)
                ),
            ));
        }
        if level_params.is_empty() && has_lp {
            return Err(V2Error::invalid(
                "UNDECLARED_LEVEL_PARAM",
                format!(
                    "expression in {} references undeclared universe parameter",
                    format_name(arena, decl_name)
                ),
            ));
        }
        if self.has_any_mdata
            && (self.mdata_bits.get(idx >> 6).copied().unwrap_or(0) & (1u64 << (idx & 63))) != 0
        {
            return Ok(self.mdata_target[&expr.0]);
        }
        Ok(expr.0)
    }

    pub(super) fn is_compiler_partial_src(&self, arena: &GlobalArena, decl: &Decl) -> bool {
        matches!(
            decl,
            Decl::Definition {
                name,
                val,
                safety: DefinitionSafety::Partial,
                ..
            } if arena.names.is_last_seg_str(*name, "_unsafe_rec")
                || expr_mentions_const_src(&self.nodes, &self.lets, *val, *name)
        )
    }

    pub(super) fn from_arena_with_freeze(
        arena: &GlobalArena,
        policy: CheckPolicy,
        workers: usize,
        freeze: bool,
    ) -> R<Self> {
        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.lists = Lists::with_singletons(arena.levels.len());
        owned.decls.reserve(arena.decls.len());
        owned.groups.reserve(arena.decls.len());
        owned.inds.reserve(arena.inductive_blocks.len());
        owned.recs.reserve(arena.inductive_blocks.len());
        owned.ctors.reserve(arena.inductive_blocks.len() * 2);

        #[cfg(feature = "native-io")]
        {
            if workers > 1 && arena.expr_packed.len() >= 65_536 {
                owned.sync_exprs_up_to_parallel(arena, arena.expr_packed.len(), workers)?;
            } else {
                owned.nodes.reserve(arena.expr_packed.len());
                owned.sync_exprs(arena)?;
            }
        }
        #[cfg(not(feature = "native-io"))]
        {
            let _ = workers;
            owned.nodes.reserve(arena.expr_packed.len());
            owned.sync_exprs(arena)?;
        }

        let _ = owned.sync_decls(arena, 0, policy)?;
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
            owned.extra_theorems.reserve(arena.extra_theorems.len());
            for td in &arena.extra_theorems {
                if matches!(td, Decl::Theorem { .. }) {
                    let entry = owned.translate_theorem_decl(arena, td)?;
                    owned.extra_theorems.push(entry);
                }
            }
        }
        if freeze {
            owned.freeze();
        }
        Ok(owned)
    }

    pub(crate) fn sync_exprs_ephemeral_parallel(
        &mut self,
        arena: &GlobalArena,
        workers: usize,
    ) -> R<()> {
        let n = arena.expr_packed.len();
        if n > self.nodes.capacity() {
            self.nodes
                .reserve_exact((n - self.nodes.len()).saturating_add(262_144));
        }
        self.sync_exprs_up_to_parallel(arena, n, workers)
    }

    pub(crate) fn sync_exprs_parallel(&mut self, arena: &GlobalArena, workers: usize) -> R<()> {
        self.sync_exprs_up_to_parallel(arena, arena.expr_packed.len(), workers)
    }

    #[cfg(all(test, feature = "native-io"))]
    pub(super) fn translate_exprs_parallel(
        &mut self,
        arena: &GlobalArena,
        workers: usize,
    ) -> R<()> {
        self.translate_exprs_range_parallel(arena, arena.expr_packed.len(), workers)
    }

    pub(crate) fn sync_exprs_up_to_parallel(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        #[cfg(feature = "native-io")]
        {
            let start = self.synced_exprs;
            if workers > 1 && limit > start && (limit - start) >= 32_768 {
                return self.translate_exprs_range_parallel(arena, limit, workers);
            }
        }
        #[cfg(not(feature = "native-io"))]
        let _ = workers;
        self.sync_exprs_up_to(arena, limit)
    }

    #[cfg(feature = "native-io")]
    pub(super) fn translate_exprs_range_parallel(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        let ckpt = self.checkpoint();
        let res = self.translate_exprs_range_parallel_inner(arena, limit, workers);
        if res.is_err() {
            self.rollback_ephemeral(ckpt);
        }
        res
    }

    #[cfg(feature = "native-io")]
    pub(super) fn translate_exprs_range_parallel_inner(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        let total = arena.expr_packed.len();
        if limit > total {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("sync limit {limit} exceeds arena expr count {total}"),
            ));
        }
        let n = limit;
        if n >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "expression count {n} exceeds 28-bit index limit"
            )));
        }
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let start = self.synced_exprs;
        if start > n {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("synced_exprs {start} exceeds arena expr count {n}"),
            ));
        }
        if start == n {
            return Ok(());
        }
        let new_len = n - start;
        let n_u32 = n as u32;
        self.lists.ensure_singletons(arena.levels.len());
        let reserved_singletons = self.lists.singletons.len();

        // When starting from empty (`start == 0`), allocate via OS demand-zero CoW
        // (`vec![SrcNode::default(); n]`) so page faults happen in parallel across workers instead
        // of single-core memset.
        if start == 0 && self.nodes.is_empty() {
            self.nodes = vec![SrcNode::default(); n];
        } else {
            self.nodes.resize(n, SrcNode::default());
        }
        let eff = workers.min(16).min(new_len / 16_384).max(1);
        let chunk_len = new_len.div_ceil(eff);

        struct ChunkOut {
            lets: Vec<(E, E)>,
            let_pos: Vec<u32>,
            projs: Vec<(Name, u32)>,
            proj_pos: Vec<u32>,
            nat64s: Vec<u64>,
            nat64_pos: Vec<u32>,
            lists: Lists,
            const2_pos: Vec<(u32, List)>,
            mdata_pos: Vec<u32>,
        }

        struct ParChunkSink {
            out: ChunkOut,
            lvl_buf: Vec<u32>,
            n_u32: u32,
            reserved_singletons: usize,
            off: u32,
        }

        impl ExprLowerSink for ParChunkSink {
            #[inline]
            fn intern_single_level(&mut self, lid: u32) -> R<List> {
                if (lid as usize) < self.reserved_singletons {
                    return Ok(SINGLETON_BIT | lid);
                }
                let local_id = self.out.lists.intern(&[lid]);
                self.out.const2_pos.push((self.off, local_id));
                Ok(0)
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
                if count == 1 {
                    let Some(&lid) = cold_levels.get(start) else {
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
                    if (lid.0 as usize) < self.reserved_singletons {
                        return Ok(SINGLETON_BIT | lid.0);
                    }
                    let local_id = self.out.lists.intern(&[lid.0]);
                    self.out.const2_pos.push((self.off, local_id));
                    return Ok(0);
                }
                validate_const_level_slice(
                    cold_levels,
                    num_levels,
                    start,
                    count,
                    idx,
                    &mut self.lvl_buf,
                )?;
                let local_id = self.out.lists.intern(&self.lvl_buf);
                self.out.const2_pos.push((self.off, local_id));
                Ok(0)
            }

            #[inline(always)]
            fn map_child(&self, child: u32, idx: usize, kind: &'static str) -> R<E> {
                if child >= self.n_u32 {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("{kind} child out of bounds in expr {idx}"),
                    ));
                }
                Ok(child)
            }

            #[inline]
            fn push_let(&mut self, ty: E, val: E, _idx: usize) -> R<u32> {
                let local_idx = self.out.lets.len() as u32;
                self.out.lets.push((ty, val));
                self.out.let_pos.push(self.off);
                Ok(local_idx)
            }

            #[inline]
            fn push_proj(&mut self, sname: u32, fidx: u32, _idx: usize) -> R<u32> {
                let local_idx = self.out.projs.len() as u32;
                self.out.projs.push((sname, fidx));
                self.out.proj_pos.push(self.off);
                Ok(local_idx)
            }

            #[inline]
            fn push_nat64(&mut self, v: u64, _idx: usize) -> R<u32> {
                let local_idx = self.out.nat64s.len() as u32;
                self.out.nat64s.push(v);
                self.out.nat64_pos.push(self.off);
                Ok(local_idx)
            }

            #[inline]
            fn push_mdata(&mut self, idx: usize) -> R<SrcExpr> {
                self.out.mdata_pos.push(idx as u32);
                Ok(SrcExpr::new(TAG_INVALID, 0, 0))
            }
        }

        let chunks_res: R<Vec<ChunkOut>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(eff);
                for (chunk_i, (packed_slice, out_slice)) in arena.expr_packed[start..n]
                    .chunks(chunk_len)
                    .zip(self.nodes[start..n].chunks_mut(chunk_len))
                    .enumerate()
                {
                    let base_idx = start + chunk_i * chunk_len;
                    handles.push(scope.spawn(move || -> R<ChunkOut> {
                        let mut sink = ParChunkSink {
                            out: ChunkOut {
                                lets: Vec::new(),
                                let_pos: Vec::new(),
                                projs: Vec::new(),
                                proj_pos: Vec::new(),
                                nat64s: Vec::new(),
                                nat64_pos: Vec::new(),
                                lists: Lists::new(),
                                const2_pos: Vec::new(),
                                mdata_pos: Vec::new(),
                            },
                            lvl_buf: Vec::with_capacity(8),
                            n_u32,
                            reserved_singletons,
                            off: 0,
                        };
                        for (off, (&raw, dst)) in
                            packed_slice.iter().zip(out_slice.iter_mut()).enumerate()
                        {
                            sink.off = off as u32;
                            *dst = SrcNode::from_expr(
                                lower_packed_expr(
                                    arena,
                                    PackedExpr::from_raw(raw),
                                    base_idx + off,
                                    &mut sink,
                                )?,
                                0,
                            );
                        }
                        Ok(sink.out)
                    }));
                }
                let mut results = Vec::with_capacity(handles.len());
                for h in handles {
                    results.push(h.join().unwrap_or_else(|_| {
                        Err(V2Error::declined("ProgramView worker panicked"))
                    })?);
                }
                Ok(results)
            });
        let chunks = match chunks_res {
            Ok(c) => c,
            Err(e) => {
                self.nodes.truncate(start);
                return Err(e);
            }
        };

        // Merge tiny per-chunk auxiliary tables and compute prefix offsets + list remaps.
        let let_start = self.lets.len();
        let total_lets: usize = chunks.iter().map(|c| c.lets.len()).sum();
        let total_projs: usize = chunks.iter().map(|c| c.projs.len()).sum();
        let total_nat64s: usize = chunks.iter().map(|c| c.nat64s.len()).sum();
        if let_start.saturating_add(total_lets) >= MAX_28BIT {
            self.nodes.truncate(start);
            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
        }
        if self.projs.len().saturating_add(total_projs) >= MAX_28BIT {
            self.nodes.truncate(start);
            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
        }
        if self.nat64s.len().saturating_add(total_nat64s) > u32::MAX as usize {
            self.nodes.truncate(start);
            return Err(V2Error::declined("nat64 literal table overflow"));
        }

        self.lets.reserve(total_lets);
        self.projs.reserve(total_projs);
        self.nat64s.reserve(total_nat64s);

        struct PatchInfo {
            let_base: u32,
            proj_base: u32,
            nat64_base: u32,
            list_remap: Vec<List>,
        }
        let mut patches = Vec::with_capacity(chunks.len());
        let mut all_mdata: Vec<u32> = Vec::new();

        for chunk in &chunks {
            let let_base = self.lets.len() as u32;
            let proj_base = self.projs.len() as u32;
            let nat64_base = self.nat64s.len() as u32;
            self.lets.extend_from_slice(&chunk.lets);
            self.projs.extend_from_slice(&chunk.projs);
            self.nat64s.extend_from_slice(&chunk.nat64s);

            let mut list_remap = Vec::with_capacity(chunk.lists.spans.len());
            list_remap.push(0);
            for lid in 1..chunk.lists.spans.len() {
                let global_id = self.lists.intern(chunk.lists.get(lid as List));
                list_remap.push(global_id);
            }
            patches.push(PatchInfo {
                let_base,
                proj_base,
                nat64_base,
                list_remap,
            });
            all_mdata.extend_from_slice(&chunk.mdata_pos);
        }

        // Resolve new `MData` nodes into persistent `self.mdata_bits` + `self.mdata_target` so
        // parents pointing at any `MData` (in `0..n`) rewrite in parallel with L2-cached bit checks.
        if !all_mdata.is_empty() {
            self.has_any_mdata = true;
            self.mdata_target.reserve(all_mdata.len());
        }
        let has_mdata = self.has_any_mdata;
        if has_mdata {
            let words = n.div_ceil(64);
            if self.mdata_bits.len() < words {
                self.mdata_bits.resize(words, 0);
            }
            for &idx in &all_mdata {
                let inner = match strip_mdata(arena, idx) {
                    Ok(inner) => inner,
                    Err(e) => {
                        self.nodes.truncate(start);
                        return Err(e);
                    }
                };
                if (inner as usize) >= n {
                    self.nodes.truncate(start);
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                    ));
                }
                self.mdata_bits[(idx as usize) >> 6] |= 1u64 << (idx & 63);
                self.mdata_target.insert(idx, inner);
            }
        }
        let is_mdata_ref = &self.mdata_bits;
        let mdata_target_ref = &self.mdata_target;

        // Parallel sparse patch of relocated auxiliary indices + canonical MData child rewrite.
        std::thread::scope(|scope| {
            for ((out_slice, chunk), patch) in self.nodes[start..n]
                .chunks_mut(chunk_len)
                .zip(chunks.iter())
                .zip(patches.iter())
            {
                let need_let = patch.let_base != 0 && !chunk.let_pos.is_empty();
                let need_proj = patch.proj_base != 0 && !chunk.proj_pos.is_empty();
                let need_nat64 = patch.nat64_base != 0 && !chunk.nat64_pos.is_empty();
                if !has_mdata
                    && !need_let
                    && !need_proj
                    && !need_nat64
                    && chunk.const2_pos.is_empty()
                {
                    continue;
                }
                scope.spawn(move || {
                    if need_let {
                        for &off in &chunk.let_pos {
                            let cur = out_slice[off as usize];
                            out_slice[off as usize] =
                                SrcNode::new(TAG_LET, cur.a() + patch.let_base, cur.b(), 0);
                        }
                    }
                    if need_proj {
                        for &off in &chunk.proj_pos {
                            let cur = out_slice[off as usize];
                            out_slice[off as usize] =
                                SrcNode::new(TAG_PROJ, cur.a() + patch.proj_base, cur.b(), 0);
                        }
                    }
                    if need_nat64 {
                        for &off in &chunk.nat64_pos {
                            let cur = out_slice[off as usize];
                            out_slice[off as usize] =
                                SrcNode::new(TAG_NAT, NAT_TABLE_U64, cur.b() + patch.nat64_base, 0);
                        }
                    }
                    for &(off, local_id) in &chunk.const2_pos {
                        let cur = out_slice[off as usize];
                        let gid = patch.list_remap[local_id as usize];
                        out_slice[off as usize] = SrcNode::new(TAG_CONST, cur.a(), gid, 0);
                    }
                    if has_mdata {
                        let resolve = |id: u32| -> u32 {
                            if (is_mdata_ref[(id as usize) >> 6] & (1u64 << (id & 63))) != 0 {
                                mdata_target_ref[&id]
                            } else {
                                id
                            }
                        };
                        for slot in out_slice.iter_mut() {
                            let cur = *slot;
                            match cur.tag() {
                                TAG_APP | TAG_LAM | TAG_PI => {
                                    let a = resolve(cur.a());
                                    let b = resolve(cur.b());
                                    if a != cur.a() || b != cur.b() {
                                        *slot = SrcNode::new(cur.tag(), a, b, 0);
                                    }
                                }
                                TAG_LET | TAG_PROJ => {
                                    let b = resolve(cur.b());
                                    if b != cur.b() {
                                        *slot = SrcNode::new(cur.tag(), cur.a(), b, 0);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                });
            }
        });

        if has_mdata {
            for (ty, val) in &mut self.lets[let_start..] {
                if (self.mdata_bits[(*ty as usize) >> 6] & (1u64 << (*ty & 63))) != 0 {
                    *ty = self.mdata_target[ty];
                }
                if (self.mdata_bits[(*val as usize) >> 6] & (1u64 << (*val & 63))) != 0 {
                    *val = self.mdata_target[val];
                }
            }
            for idx in all_mdata {
                let inner = self.mdata_target[&idx];
                self.nodes[idx as usize] = self.nodes[inner as usize];
            }
        }

        self.synced_exprs = n;
        self.sync_uses_from(start, &arena.levels);
        Ok(())
    }

    pub(crate) fn sync_uses_from(&mut self, start: usize, levels: &[LevelNode]) {
        sync_uses_range(
            &mut self.nodes,
            &self.lets,
            levels,
            &self.lists,
            start,
            &mut self.uses_hi,
        );
    }

    pub(crate) fn sync_exprs(&mut self, arena: &GlobalArena) -> R<()> {
        self.sync_exprs_up_to(arena, arena.expr_packed.len())
    }

    pub(crate) fn sync_exprs_up_to(&mut self, arena: &GlobalArena, limit: usize) -> R<()> {
        let ckpt = self.checkpoint();
        let res = self.sync_exprs_up_to_inner(arena, limit);
        if res.is_err() {
            self.rollback_ephemeral(ckpt);
        }
        res
    }

    pub(super) fn sync_exprs_up_to_inner(&mut self, arena: &GlobalArena, limit: usize) -> R<()> {
        let total = arena.expr_packed.len();
        if limit > total {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("sync limit {limit} exceeds arena expr count {total}"),
            ));
        }
        let n = limit;
        if n >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "expression count {n} exceeds 28-bit index limit"
            )));
        }
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let start = self.synced_exprs;
        if start > n {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("synced_exprs {start} exceeds arena expr count {n}"),
            ));
        }
        if start == n {
            return Ok(());
        }

        let n_u32 = n as u32;
        let new_len = n - start;
        let let_start = self.lets.len();
        self.nodes.reserve(new_len);

        struct SeqSyncSink<'a> {
            lists: &'a mut Lists,
            lets: &'a mut Vec<(E, E)>,
            projs: &'a mut Vec<(Name, u32)>,
            nat64s: &'a mut Vec<u64>,
            lvl_buf: Vec<u32>,
            mdata_indices: Vec<usize>,
            n_u32: u32,
        }

        impl ExprLowerSink for SeqSyncSink<'_> {
            #[inline]
            fn intern_single_level(&mut self, lid: u32) -> R<List> {
                Ok(self.lists.intern(&[lid]))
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
                    &mut self.lvl_buf,
                )?;
                Ok(self.lists.intern(&self.lvl_buf))
            }

            #[inline(always)]
            fn map_child(&self, child: u32, idx: usize, kind: &'static str) -> R<E> {
                if child >= self.n_u32 {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("{kind} child out of bounds in expr {idx}"),
                    ));
                }
                Ok(child)
            }

            #[inline]
            fn push_let(&mut self, ty: E, val: E, _idx: usize) -> R<u32> {
                let let_idx = self.lets.len();
                if let_idx >= MAX_28BIT {
                    return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                }
                self.lets.push((ty, val));
                Ok(let_idx as u32)
            }

            #[inline]
            fn push_proj(&mut self, sname: u32, fidx: u32, _idx: usize) -> R<u32> {
                let proj_idx = self.projs.len();
                if proj_idx >= MAX_28BIT {
                    return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                }
                self.projs.push((sname, fidx));
                Ok(proj_idx as u32)
            }

            #[inline]
            fn push_nat64(&mut self, v: u64, _idx: usize) -> R<u32> {
                let idx64 = u32::try_from(self.nat64s.len())
                    .map_err(|_| V2Error::declined("nat64 literal table overflow"))?;
                self.nat64s.push(v);
                Ok(idx64)
            }

            #[inline]
            fn push_mdata(&mut self, idx: usize) -> R<SrcExpr> {
                self.mdata_indices.push(idx);
                Ok(SrcExpr::new(TAG_INVALID, 0, 0))
            }
        }

        let mdata_indices = {
            let mut sink = SeqSyncSink {
                lists: &mut self.lists,
                lets: &mut self.lets,
                projs: &mut self.projs,
                nat64s: &mut self.nat64s,
                lvl_buf: Vec::with_capacity(8),
                mdata_indices: Vec::new(),
                n_u32,
            };
            for (offset, &raw) in arena.expr_packed[start..n].iter().enumerate() {
                let src =
                    lower_packed_expr(arena, PackedExpr::from_raw(raw), start + offset, &mut sink)?;
                self.nodes.push(SrcNode::from_expr(src, 0));
            }
            sink.mdata_indices
        };

        // Canonically rewrite children pointing to `MData` so `ExprId` pointer equality
        // and `ValueCache` keys never fragment across `MData` wrappers.
        if !mdata_indices.is_empty() {
            self.has_any_mdata = true;
            self.mdata_target.reserve(mdata_indices.len());
        }
        if self.has_any_mdata {
            let words = n.div_ceil(64);
            if self.mdata_bits.len() < words {
                self.mdata_bits.resize(words, 0);
            }
            for &idx in &mdata_indices {
                let inner = strip_mdata(arena, idx as u32)?;
                if (inner as usize) >= n {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                    ));
                }
                self.mdata_bits[idx >> 6] |= 1u64 << (idx & 63);
                self.mdata_target.insert(idx as u32, inner);
            }
            let bits = &self.mdata_bits;
            let targets = &self.mdata_target;
            let resolve = |id: u32| -> u32 {
                if (bits[(id as usize) >> 6] & (1u64 << (id & 63))) != 0 {
                    targets[&id]
                } else {
                    id
                }
            };
            for slot in &mut self.nodes[start..n] {
                let cur = *slot;
                match cur.tag() {
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let a = resolve(cur.a());
                        let b = resolve(cur.b());
                        if a != cur.a() || b != cur.b() {
                            *slot = SrcNode::new(cur.tag(), a, b, 0);
                        }
                    }
                    TAG_LET | TAG_PROJ => {
                        let b = resolve(cur.b());
                        if b != cur.b() {
                            *slot = SrcNode::new(cur.tag(), cur.a(), b, 0);
                        }
                    }
                    _ => {}
                }
            }
            for (ty, val) in &mut self.lets[let_start..] {
                *ty = resolve(*ty);
                *val = resolve(*val);
            }
            for idx in mdata_indices {
                let inner = self.mdata_target[&(idx as u32)];
                self.nodes[idx] = self.nodes[inner as usize];
            }
        }

        self.synced_exprs = n;
        self.sync_uses_from(start, &arena.levels);
        Ok(())
    }

    #[inline]
    pub(crate) fn push_single_decl(&mut self, name: NameId, params: List, ty: E, kind: DeclKind) {
        let new_id = self.decls.len() as u32;
        let group_id = self.groups.len() as u32;
        self.decls.push(DeclEntry {
            name: name.0,
            params,
            ty,
            kind,
            group: group_id,
        });
        self.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    #[inline]
    pub(crate) fn build_def_kind(
        &self,
        val: E,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
    ) -> DeclKind {
        if safety == DefinitionSafety::Partial {
            DeclKind::Opaque(val)
        } else {
            let height = match hints {
                ReducibilityHints::Opaque => 0,
                ReducibilityHints::Abbrev => u32::MAX,
                ReducibilityHints::Regular(h) => h,
            };
            let fast = classify_def_fast(&self.nodes, val);
            DeclKind::Def {
                rhs: val,
                height,
                fast,
            }
        }
    }

    pub(crate) fn build_ind_entry(
        &mut self,
        levels: &[LevelNode],
        info: &InductiveInfo,
        ty: E,
        params: List,
        group: u32,
        v320_flags: u8,
    ) -> DeclEntry {
        let ind_id = self.inds.len() as u32;
        let (returns_prop, returns_type) = info
            .num_params
            .checked_add(info.num_indices)
            .map_or((false, false), |n| {
                classify_ind_sort(&self.nodes, levels, ty, n)
            });
        self.inds.push(IndEntry {
            params: info.num_params,
            indices: info.num_indices,
            nested: info.num_nested,
            rec: info.is_rec,
            reflexive: info.is_reflexive,
            v320_flags,
            returns_prop,
            returns_type,
            not_proof_fields: 0,
            ctors: info.ctors.iter().map(|c| c.0).collect(),
            all: info.all.iter().map(|a| a.0).collect(),
        });
        DeclEntry {
            name: info.name.0,
            params,
            ty,
            kind: DeclKind::Ind(ind_id),
            group,
        }
    }

    pub(crate) fn build_ctor_entry(
        &mut self,
        info: &ConstructorInfo,
        ty: E,
        params: List,
        group: u32,
    ) -> DeclEntry {
        let ctor_id = self.ctors.len() as u32;
        self.ctors.push(CtorEntry {
            induct: info.indep_ind.0,
            idx: info.cidx,
            params: info.num_params,
            fields: info.num_fields,
        });
        DeclEntry {
            name: info.name.0,
            params,
            ty,
            kind: DeclKind::Ctor(ctor_id),
            group,
        }
    }

    pub(crate) fn build_rec_entry(
        &mut self,
        levels: &[LevelNode],
        info: &RecursorInfo,
        ty: E,
        params: List,
        rule_rhss: &[E],
        group: u32,
    ) -> DeclEntry {
        let n_prefix = info
            .num_params
            .saturating_add(info.num_motives)
            .saturating_add(info.num_minors);
        let mut rules = Vec::with_capacity(info.rules.len());
        for (rule, &rhs) in info.rules.iter().zip(rule_rhss.iter()) {
            let (simple_minor, rec_field) = detect_rec_rule_shape(
                &self.nodes,
                &self.lists,
                levels,
                info.name.0,
                &info.level_params,
                info.num_indices,
                rhs,
                n_prefix,
                rule.nfields,
            );
            rules.push(RecRuleEntry {
                ctor: rule.ctor.0,
                fields: rule.nfields,
                rhs,
                simple_minor,
                rec_field,
            });
        }
        let rec_id = self.recs.len() as u32;
        let major = u64::from(info.num_params)
            + u64::from(info.num_motives)
            + u64::from(info.num_minors)
            + u64::from(info.num_indices);
        self.recs.push(RecEntry {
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
            ty,
            kind: DeclKind::Rec(rec_id),
            group,
        }
    }

    pub(crate) fn sync_decls(
        &mut self,
        arena: &GlobalArena,
        decl_start: usize,
        policy: CheckPolicy,
    ) -> R<SyncWaveDelta> {
        self.sync_decls_tracked(arena, decl_start, policy, None, None)
    }

    pub(crate) fn sync_decls_tracked(
        &mut self,
        arena: &GlobalArena,
        decl_start: usize,
        policy: CheckPolicy,
        mut by_name_undo: Option<&mut Vec<(u32, u32)>>,
        ephemeral_theorem_slots: Option<&FxHashSet<usize>>,
    ) -> R<SyncWaveDelta> {
        if arena.decls.len() >= PARTIAL_BIT as usize {
            return Err(V2Error::invalid(
                "TOO_MANY_DECLS",
                format!(
                    "declaration count {} exceeds 31-bit capacity",
                    arena.decls.len()
                ),
            ));
        }
        if decl_start != self.synced_decls || decl_start > arena.decls.len() {
            return Err(V2Error::invalid(
                "INVALID_WAVE_RANGE",
                format!(
                    "decl_start {decl_start} does not match synced_decls {} (arena has {} decls)",
                    self.synced_decls,
                    arena.decls.len()
                ),
            ));
        }

        let target_names = arena.names.len().max(1);
        if self.by_name.len() < target_names {
            self.by_name.resize(target_names, u32::MAX);
        }
        if arena.format_version.as_deref() == Some("3.2.0") {
            self.v320 = true;
        }

        self.refresh_well_known(arena);
        let well_known = self.cached_well_known;
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        let decls_start = self.decls.len();
        let groups_start = self.groups.len();
        let partials_start = self.compiler_partials.len();
        let mut wave_unsafe_skipped = 0usize;
        let mut wave_trust_axioms = 0usize;
        let mut wave_inductive_blocks = 0usize;

        let mut prev_block_end = decl_start;
        for &span in &arena.inductive_blocks[self.synced_blocks..] {
            if (span.types_start as usize) < prev_block_end
                || span.types_start >= span.types_end
                || span.types_end != span.ctors_start
                || span.ctors_start > span.ctors_end
                || span.ctors_end != span.recs_start
                || span.recs_start > span.recs_end
                || (span.recs_end as usize) > arena.decls.len()
            {
                return Err(V2Error::invalid(
                    "INVALID_IND_BLOCK_SPAN",
                    "malformed, overlapping, or unsorted inductive block span",
                ));
            }
            prev_block_end = span.recs_end as usize;
        }

        let mut block_idx = self.synced_blocks;
        let mut decl_idx = decl_start;
        while decl_idx < arena.decls.len() {
            if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
                if (span.types_start as usize) < decl_start {
                    return Err(V2Error::invalid(
                        "INVALID_IND_BLOCK_SPAN",
                        "inductive block span starts before current wave",
                    ));
                }
                if span.types_start as usize == decl_idx {
                    if span.types_start >= span.types_end
                        || span.types_end != span.ctors_start
                        || span.ctors_start > span.ctors_end
                        || span.ctors_end != span.recs_start
                        || span.recs_start > span.recs_end
                        || (span.recs_end as usize) > arena.decls.len()
                    {
                        return Err(V2Error::invalid(
                            "INVALID_IND_BLOCK_SPAN",
                            "malformed inductive block span",
                        ));
                    }
                    let block_slice =
                        &arena.decls[span.types_start as usize..span.recs_end as usize];
                    let any_unsafe = block_slice.iter().any(is_decl_unsafe);
                    if any_unsafe {
                        match policy {
                            CheckPolicy::StrictArena => {
                                let uname = block_slice
                                    .iter()
                                    .find(|d| is_decl_unsafe(d))
                                    .map(|d| format_name(arena, d.name()))
                                    .unwrap_or_default();
                                return Err(V2Error::invalid(
                                    "UNSAFE_IND",
                                    format!("unsafe inductive declaration: {uname}"),
                                ));
                            }
                            CheckPolicy::OleanLibrary => {
                                for bd in block_slice {
                                    register_name(
                                        arena,
                                        &mut self.by_name,
                                        bd.name(),
                                        SKIPPED_UNSAFE,
                                        false,
                                        &mut by_name_undo,
                                    )?;
                                }
                                wave_unsafe_skipped += block_slice.len();
                                decl_idx = span.recs_end as usize;
                                block_idx += 1;
                                continue;
                            }
                        }
                    }

                    let group_id = self.groups.len() as u32;
                    let group_first = self.decls.len() as u32;
                    for raw_idx in span.types_start..span.recs_end {
                        let d = &arena.decls[raw_idx as usize];
                        let name = d.name();
                        let new_id = self.decls.len() as u32;
                        register_name(
                            arena,
                            &mut self.by_name,
                            name,
                            new_id,
                            false,
                            &mut by_name_undo,
                        )?;
                        let entry = match d {
                            Decl::Inductive(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = self.check_decl_root_expr(
                                    arena,
                                    info.name,
                                    &info.level_params,
                                    info.ty,
                                )?;
                                let params = intern_name_list(
                                    &mut self.lists,
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                self.build_ind_entry(
                                    &arena.levels,
                                    info,
                                    ty,
                                    params,
                                    group_id,
                                    arena.ind_v320_flags(info.name),
                                )
                            }
                            Decl::Constructor(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = self.check_decl_root_expr(
                                    arena,
                                    info.name,
                                    &info.level_params,
                                    info.ty,
                                )?;
                                let params = intern_name_list(
                                    &mut self.lists,
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                self.build_ctor_entry(info, ty, params, group_id)
                            }
                            Decl::Recursor(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = self.check_decl_root_expr(
                                    arena,
                                    info.name,
                                    &info.level_params,
                                    info.ty,
                                )?;
                                let params = intern_name_list(
                                    &mut self.lists,
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                let mut rule_rhss = Vec::with_capacity(info.rules.len());
                                for rule in info.rules.iter() {
                                    rule_rhss.push(self.check_decl_root_expr(
                                        arena,
                                        info.name,
                                        &info.level_params,
                                        rule.rhs,
                                    )?);
                                }
                                self.build_rec_entry(
                                    &arena.levels,
                                    info,
                                    ty,
                                    params,
                                    &rule_rhss,
                                    group_id,
                                )
                            }
                            Decl::Axiom { .. }
                            | Decl::Definition { .. }
                            | Decl::Theorem { .. }
                            | Decl::Opaque { .. }
                            | Decl::Quot { .. } => {
                                return Err(V2Error::invalid(
                                    "INVALID_IND_BLOCK_SPAN",
                                    "non-inductive declaration inside inductive block",
                                ));
                            }
                        };
                        self.decls.push(entry);
                    }
                    let group_end = self.decls.len() as u32;
                    self.groups.push(Group {
                        first: group_first,
                        end: group_end,
                    });
                    wave_inductive_blocks += 1;
                    decl_idx = span.recs_end as usize;
                    block_idx += 1;
                    continue;
                }
            }

            let d = &arena.decls[decl_idx];
            match d {
                Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    is_unsafe,
                } => {
                    if well_known.is_decline_axiom(*name) {
                        match policy {
                            CheckPolicy::StrictArena => {
                                self.first_decline = Some(*name);
                                break;
                            }
                            CheckPolicy::OleanLibrary => {
                                wave_trust_axioms += 1;
                            }
                        }
                    }
                    if *is_unsafe {
                        match policy {
                            CheckPolicy::StrictArena => {
                                return Err(V2Error::invalid(
                                    "UNSAFE_AXIOM",
                                    format!("unsafe axiom: {}", format_name(arena, *name)),
                                ));
                            }
                            CheckPolicy::OleanLibrary => {
                                register_name(
                                    arena,
                                    &mut self.by_name,
                                    *name,
                                    SKIPPED_UNSAFE,
                                    false,
                                    &mut by_name_undo,
                                )?;
                                wave_unsafe_skipped += 1;
                                decl_idx += 1;
                                continue;
                            }
                        }
                    }
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, DeclKind::Axiom);
                }
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all,
                } => {
                    match (policy, *safety) {
                        (CheckPolicy::StrictArena, DefinitionSafety::Safe) => {}
                        (
                            CheckPolicy::StrictArena,
                            DefinitionSafety::Unsafe | DefinitionSafety::Partial,
                        ) => {
                            return Err(V2Error::invalid(
                                "UNSAFE_DEF",
                                format!(
                                    "non-safe definition {} ({safety:?})",
                                    format_name(arena, *name)
                                ),
                            ));
                        }
                        (CheckPolicy::OleanLibrary, DefinitionSafety::Unsafe) => {
                            register_name(
                                arena,
                                &mut self.by_name,
                                *name,
                                SKIPPED_UNSAFE,
                                false,
                                &mut by_name_undo,
                            )?;
                            wave_unsafe_skipped += 1;
                            decl_idx += 1;
                            continue;
                        }
                        (CheckPolicy::OleanLibrary, DefinitionSafety::Partial) => {
                            if self.is_compiler_partial_src(arena, d) {
                                let pidx = self.compiler_partials.len() as u32;
                                if pidx >= (SKIPPED_PARTIAL & !PARTIAL_BIT) {
                                    return Err(V2Error::invalid(
                                        "TOO_MANY_DECLS",
                                        "compiler partial count exceeds 31-bit capacity",
                                    ));
                                }
                                register_name(
                                    arena,
                                    &mut self.by_name,
                                    *name,
                                    PARTIAL_BIT | pidx,
                                    false,
                                    &mut by_name_undo,
                                )?;
                                check_dup_level_params(arena, *name, level_params)?;
                                let ty_src =
                                    self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                                let val_src =
                                    self.check_decl_root_expr(arena, *name, level_params, *val)?;
                                let params =
                                    intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                                self.compiler_partials.push(DeclEntry {
                                    name: name.0,
                                    params,
                                    ty: ty_src,
                                    kind: DeclKind::Opaque(val_src),
                                    group: u32::MAX,
                                });
                                decl_idx += 1;
                                continue;
                            }
                        }
                        (CheckPolicy::OleanLibrary, DefinitionSafety::Safe) => {}
                    }
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    check_decl_all(arena, *name, all)?;
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let val_src = self.check_decl_root_expr(arena, *name, level_params, *val)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let kind = self.build_def_kind(val_src, *hints, *safety);
                    self.push_single_decl(*name, params, ty_src, kind);
                }
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                } => {
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    check_decl_all(arena, *name, all)?;
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let kind = if ephemeral_theorem_slots.is_some_and(|set| set.contains(&decl_idx))
                    {
                        DeclKind::Axiom
                    } else {
                        let val_src =
                            self.check_decl_root_expr(arena, *name, level_params, *val)?;
                        DeclKind::Thm(val_src)
                    };
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, kind);
                }
                Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all,
                } => {
                    if *is_unsafe {
                        match policy {
                            CheckPolicy::StrictArena => {
                                return Err(V2Error::invalid(
                                    "UNSAFE_OPAQUE",
                                    format!("unsafe opaque: {}", format_name(arena, *name)),
                                ));
                            }
                            CheckPolicy::OleanLibrary => {
                                register_name(
                                    arena,
                                    &mut self.by_name,
                                    *name,
                                    SKIPPED_UNSAFE,
                                    false,
                                    &mut by_name_undo,
                                )?;
                                wave_unsafe_skipped += 1;
                                decl_idx += 1;
                                continue;
                            }
                        }
                    }
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    check_decl_all(arena, *name, all)?;
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let val_src = self.check_decl_root_expr(arena, *name, level_params, *val)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, DeclKind::Opaque(val_src));
                }
                Decl::Quot {
                    name,
                    level_params,
                    ty,
                    kind,
                } => {
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        true,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, DeclKind::Quot(*kind));
                }
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {
                    return Err(V2Error::invalid(
                        "ORPHAN_IND_DECL",
                        "inductive/constructor/recursor declaration outside inductive block",
                    ));
                }
            }
            decl_idx += 1;
        }

        if self.first_decline.is_none() && block_idx != arena.inductive_blocks.len() {
            return Err(V2Error::invalid(
                "INVALID_IND_BLOCK_SPAN",
                "inductive block span did not align with declaration stream",
            ));
        }

        self.sync_name_flags_delta(decls_start, partials_start, &arena.levels);
        self.unsafe_skipped += wave_unsafe_skipped;
        self.trust_axioms += wave_trust_axioms;
        self.inductive_block_count += wave_inductive_blocks;
        self.synced_decls = arena.decls.len();
        self.synced_blocks = block_idx;

        Ok(SyncWaveDelta {
            groups_start,
            partials_start,
            unsafe_skipped: wave_unsafe_skipped,
            trust_axioms: wave_trust_axioms,
            inductive_blocks: wave_inductive_blocks,
        })
    }

    pub(crate) fn translate_theorem_decl(
        &mut self,
        arena: &GlobalArena,
        td: &Decl,
    ) -> R<DeclEntry> {
        let Decl::Theorem {
            name,
            level_params,
            ty,
            val,
            all: _,
        } = td
        else {
            return Err(V2Error::invalid(
                "INVALID_EXTRA_THEOREM",
                format!(
                    "expected Theorem declaration, got {}",
                    format_name(arena, td.name())
                ),
            ));
        };
        check_dup_level_params(arena, *name, level_params)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let ty_src = self
            .check_decl_root_expr(arena, *name, level_params, *ty)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let val_src = self
            .check_decl_root_expr(arena, *name, level_params, *val)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(level_params.len());
        let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
        Ok(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Thm(val_src),
            group: self.groups.len() as u32,
        })
    }
}
