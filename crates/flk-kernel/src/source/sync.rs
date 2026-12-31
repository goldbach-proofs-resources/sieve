//! Zero-copy arena validation and declaration synchronization (`OwnedProgram`).

use super::classify::{
    classify_def_fast, classify_ind_sort, detect_rec_rule_shape, CtorEntry, DeclEntry, DeclKind,
    IndEntry, RecEntry, RecRuleEntry,
};
use super::expr::{
    List, Lists, SrcNode, E, MAX_28BIT, PARTIAL_BIT, SKIPPED_PARTIAL, SKIPPED_UNSAFE,
};
use super::lower::{
    check_decl_all, check_dup_level_params, intern_name_list, is_compiler_partial, is_decl_unsafe,
    register_name, validate_arena_expr_node, validate_tampered_expr_hot,
};
use super::{Group, OwnedProgram, SyncWaveDelta};
use crate::arena::intern::GlobalArena;
use crate::decl::{
    check_reexport_and_upgrade_cycles, expr_has_loose_bvar_exact,
    validate_extra_theorems_against_arena,
};
use crate::readback::format_name;
use crate::types::{
    ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelNode, NameId,
    RecursorInfo, ReducibilityHints,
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

    /// Consuming arena preparation: drops parse-only intern tables & cold binders upfront,
    /// validates expressions zero-copy in place, syncs declarations & `extra_theorems`,
    /// and leaves `arena.exprs` alive strictly for the duration of zero-copy `ProgramView`
    /// checking (caller releases `arena` via `arena.release_expr_hot_and_tables()` afterwards).
    pub(crate) fn from_arena_consuming(
        arena: &mut GlobalArena,
        policy: CheckPolicy,
        workers: usize,
    ) -> R<Self> {
        arena.release_non_checking_tables();
        if arena.extra_theorems.is_empty() {
            arena.expr_wide.let_non_dep_bits = Vec::new();
        }
        let owned = Self::from_arena(arena, policy, workers)?;
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
                .map_err(V2Error::from_outcome)?;
            check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
                .map_err(V2Error::from_outcome)?;
        }
        Ok(owned)
    }

    pub(super) fn check_decl_root_expr(
        &self,
        arena: &GlobalArena,
        decl_name: NameId,
        level_params: &[NameId],
        expr: ExprId,
    ) -> R<E> {
        let idx = expr.0 as usize;
        if idx >= self.synced_exprs {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    expr.0,
                    format_name(arena, decl_name)
                ),
            ));
        }
        let loose = arena.loose_bvar_range(expr);
        if loose != 0
            && (loose != u16::MAX
                || if arena.expr_wide.tampered.is_empty() {
                    arena.exprs.has_loose_bvar_exact(expr.0)
                } else {
                    expr_has_loose_bvar_exact(arena, expr)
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
        if arena.expr_has_fvar(expr) {
            return Err(V2Error::invalid(
                "LOOSE_FVAR",
                format!(
                    "expression in {} contains free variable (FVar)",
                    format_name(arena, decl_name)
                ),
            ));
        }
        if level_params.is_empty() && arena.expr_has_level_param(expr) {
            return Err(V2Error::invalid(
                "UNDECLARED_LEVEL_PARAM",
                format!(
                    "expression in {} references undeclared universe parameter",
                    format_name(arena, decl_name)
                ),
            ));
        }
        Ok(arena.expr_wide.resolve_mdata(expr.0))
    }

    pub(super) fn from_arena_with_freeze(
        arena: &GlobalArena,
        policy: CheckPolicy,
        workers: usize,
        freeze: bool,
    ) -> R<Self> {
        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.decl_lists = Lists::with_singletons(arena.names.len().min(65_536));
        owned.decls.reserve(arena.decls.len());
        owned.groups.reserve(arena.decls.len());
        owned.inds.reserve(arena.inductive_blocks.len());
        owned.recs.reserve(arena.inductive_blocks.len());
        owned.ctors.reserve(arena.inductive_blocks.len() * 2);

        owned.sync_exprs_up_to_parallel(arena, arena.exprs.nodes.len(), workers)?;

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
        self.sync_exprs_up_to_parallel(arena, arena.exprs.nodes.len(), workers)
    }

    pub(crate) fn sync_exprs_parallel(&mut self, arena: &GlobalArena, workers: usize) -> R<()> {
        self.sync_exprs_up_to_parallel(arena, arena.exprs.nodes.len(), workers)
    }

    pub(crate) fn sync_exprs(&mut self, arena: &GlobalArena) -> R<()> {
        self.sync_exprs_up_to(arena, arena.exprs.nodes.len())
    }

    pub(crate) fn sync_exprs_up_to(&mut self, arena: &GlobalArena, limit: usize) -> R<()> {
        self.sync_exprs_up_to_parallel(arena, limit, 1)
    }

    /// Zero-copy read-only bounds & integrity validation of `arena.exprs.nodes[synced_exprs..limit]`.
    /// Never copies expression nodes or allocates per-expression tables; advances `self.synced_exprs`
    /// atomically only on success.
    pub(crate) fn sync_exprs_up_to_parallel(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        let total = arena.exprs.nodes.len();
        if limit > total {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("sync limit {limit} exceeds arena expr count {total}"),
            ));
        }
        if limit >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "expression count {limit} exceeds 28-bit index limit"
            )));
        }
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        if arena.exprs.lets.len() >= MAX_28BIT {
            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
        }
        if arena.exprs.projs.len() >= MAX_28BIT {
            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
        }
        let start = self.synced_exprs;
        if start > limit {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("synced_exprs {start} exceeds arena expr count {limit}"),
            ));
        }
        if start == limit {
            return Ok(());
        }

        let limit_u32 = limit as u32;
        if !arena.expr_wide.tampered.is_empty() {
            for (&id, &hot) in &arena.expr_wide.tampered {
                let i = id as usize;
                if i >= start && i < limit {
                    validate_tampered_expr_hot(arena, hot, i, limit_u32)?;
                }
            }
        }
        if !arena.expr_wide.mdata_aliases.is_empty() {
            for (&id, &(_, canon)) in &arena.expr_wide.mdata_aliases {
                let i = id as usize;
                if i >= start && i < limit && canon >= limit_u32 {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("MData target ExprId({canon}) exceeds synced prefix {limit}"),
                    ));
                }
            }
        }

        let new_len = limit - start;
        let has_tampered = !arena.expr_wide.tampered.is_empty();

        #[cfg(feature = "native-io")]
        let use_parallel = workers > 1 && new_len >= 65_536;
        #[cfg(not(feature = "native-io"))]
        let use_parallel = {
            let _ = (workers, new_len);
            false
        };

        if use_parallel {
            #[cfg(feature = "native-io")]
            {
                let eff = workers.min(16).min(new_len / 16_384).max(1);
                let chunk_len = new_len.div_ceil(eff);
                std::thread::scope(|scope| -> R<()> {
                    let mut handles = Vec::with_capacity(eff);
                    for (ci, slice) in arena.exprs.nodes[start..limit]
                        .chunks(chunk_len)
                        .enumerate()
                    {
                        let base = start + ci * chunk_len;
                        handles.push(scope.spawn(move || -> R<()> {
                            for (off, &node) in slice.iter().enumerate() {
                                let idx = base + off;
                                if has_tampered
                                    && arena.expr_wide.tampered.contains_key(&(idx as u32))
                                {
                                    continue;
                                }
                                validate_arena_expr_node(arena, node, idx, limit_u32)?;
                            }
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().unwrap_or_else(|_| {
                            Err(V2Error::declined("ProgramView validation worker panicked"))
                        })?;
                    }
                    Ok(())
                })?;
            }
        } else {
            for (off, &node) in arena.exprs.nodes[start..limit].iter().enumerate() {
                let idx = start + off;
                if has_tampered && arena.expr_wide.tampered.contains_key(&(idx as u32)) {
                    continue;
                }
                validate_arena_expr_node(arena, node, idx, limit_u32)?;
            }
        }

        self.synced_exprs = limit;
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
        nodes: &[SrcNode],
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
            let fast = classify_def_fast(nodes, val);
            DeclKind::Def {
                rhs: val,
                height,
                fast,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_ind_entry(
        &mut self,
        nodes: &[SrcNode],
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
            .map_or((false, false), |n| classify_ind_sort(nodes, levels, ty, n));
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_rec_entry(
        &mut self,
        nodes: &[SrcNode],
        lists: &Lists,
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
                nodes,
                lists,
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
        let arena_v320 = arena.format_version.as_deref() == Some("3.2.0");
        if self.synced_decls > 0 && self.v320 != arena_v320 {
            return Err(V2Error::invalid(
                "FORMAT_VERSION_MISMATCH",
                "cannot change arena format_version (v3.2.0 mode) mid-session after declarations were synced",
            ));
        }
        self.v320 = arena_v320;

        self.refresh_well_known(arena);
        let well_known = self.cached_well_known;
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        let decls_start = self.decls.len();
        let groups_start = self.groups.len();
        let partials_start = self.compiler_partials.len();
        let mut wave_unsafe_skipped = 0usize;
        let mut wave_trust_axioms = 0usize;
        let mut wave_inductive_blocks = 0usize;
        let arena_nodes = &arena.exprs.nodes[..self.synced_exprs.min(arena.exprs.nodes.len())];
        let arena_lists = &arena.exprs.lists;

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
                                    self.decl_lists_mut(),
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                self.build_ind_entry(
                                    arena_nodes,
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
                                    self.decl_lists_mut(),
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
                                    self.decl_lists_mut(),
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
                                    arena_nodes,
                                    arena_lists,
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
                    let params =
                        intern_name_list(self.decl_lists_mut(), &mut lvl_buf, level_params);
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
                            if is_compiler_partial(arena, d) {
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
                                let params = intern_name_list(
                                    self.decl_lists_mut(),
                                    &mut lvl_buf,
                                    level_params,
                                );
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
                    let params =
                        intern_name_list(self.decl_lists_mut(), &mut lvl_buf, level_params);
                    let kind = Self::build_def_kind(arena_nodes, val_src, *hints, *safety);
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
                    let params =
                        intern_name_list(self.decl_lists_mut(), &mut lvl_buf, level_params);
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
                    let params =
                        intern_name_list(self.decl_lists_mut(), &mut lvl_buf, level_params);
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
                    let params =
                        intern_name_list(self.decl_lists_mut(), &mut lvl_buf, level_params);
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

        self.sync_name_flags_delta(
            arena_nodes,
            arena_lists,
            decls_start,
            partials_start,
            &arena.levels,
        );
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
        let params = intern_name_list(self.decl_lists_mut(), &mut lvl_buf, level_params);
        Ok(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Thm(val_src),
            group: self.groups.len() as u32,
        })
    }
}
