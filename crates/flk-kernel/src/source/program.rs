//! `OwnedProgram` lifecycle (checkpoints, rollbacks, name-flag sync, view creation) and `ProgramView` queries.

use super::classify::{
    classify_decl_sort_arity, compute_decl_prop_dom, compute_ind_not_proof_fields, decl_kind_flag,
    level_syntactically_nonzero, CtorEntry, DeclEntry, DeclKind, IndEntry, NAME_FLAG_HAS_PROP_DOM,
    NAME_FLAG_TYPE_IND, SORT_ARITY_NONE, SORT_ARITY_TYPE_BIT,
};
use super::expr::{
    Lists, Name, PagedHighUses, SrcExpr, SrcNode, E, PARTIAL_BIT, SKIPPED_PARTIAL, SKIPPED_UNSAFE,
    TAG_PI, TAG_SORT,
};
use super::{ColdNames, OwnedCheckpoint, OwnedFullCheckpoint, OwnedProgram, ProgramView};
use crate::arena::intern::{GlobalArena, WellKnownNames};
use crate::readback::{cold_binder_prefix, format_name};
use crate::types::{BinderInfo, ExprId, LevelNode, NameId};
use rustc_hash::FxHashMap;

impl OwnedProgram {
    pub(crate) fn new() -> Self {
        Self {
            nodes: Vec::new(),
            uses_hi: PagedHighUses::default(),
            lets: Vec::new(),
            projs: Vec::new(),
            nat64s: Vec::new(),
            lists: Lists::new(),
            decls: Vec::new(),
            compiler_partials: Vec::new(),
            inds: Vec::new(),
            ctors: Vec::new(),
            recs: Vec::new(),
            groups: Vec::new(),
            by_name: vec![u32::MAX],
            name_flags: vec![0],
            decl_sort_arity: Vec::new(),
            decl_prop_dom: Vec::new(),
            extra_theorems: Vec::new(),
            first_decline: None,
            unsafe_skipped: 0,
            trust_axioms: 0,
            inductive_block_count: 0,
            synced_exprs: 0,
            synced_decls: 0,
            synced_blocks: 0,
            has_any_mdata: false,
            mdata_bits: Vec::new(),
            mdata_target: FxHashMap::default(),
            cached_well_known: WellKnownNames::default(),
            cached_type_anns: [None; 4],
            cached_wk_names_len: 0,
            v320: false,
            no_forward_refs: None,
        }
    }

    pub(crate) fn refresh_well_known(&mut self, arena: &GlobalArena) {
        let n = arena.names.len();
        if n == self.cached_wk_names_len {
            return;
        }
        if n < self.cached_wk_names_len {
            self.cached_well_known = WellKnownNames::from_arena(arena);
            self.cached_type_anns = [
                arena.lookup_name_path(&["outParam"]).map(|id| id.0),
                arena.lookup_name_path(&["semiOutParam"]).map(|id| id.0),
                arena.lookup_name_path(&["optParam"]).map(|id| id.0),
                arena.lookup_name_path(&["autoParam"]).map(|id| id.0),
            ];
            self.cached_wk_names_len = n;
            return;
        }
        self.cached_well_known.refresh_from_arena(arena);
        if self.cached_type_anns[0].is_none() {
            self.cached_type_anns[0] = arena.lookup_name_path(&["outParam"]).map(|id| id.0);
        }
        if self.cached_type_anns[1].is_none() {
            self.cached_type_anns[1] = arena.lookup_name_path(&["semiOutParam"]).map(|id| id.0);
        }
        if self.cached_type_anns[2].is_none() {
            self.cached_type_anns[2] = arena.lookup_name_path(&["optParam"]).map(|id| id.0);
        }
        if self.cached_type_anns[3].is_none() {
            self.cached_type_anns[3] = arena.lookup_name_path(&["autoParam"]).map(|id| id.0);
        }
        self.cached_wk_names_len = n;
    }

    pub(crate) fn checkpoint(&self) -> OwnedCheckpoint {
        OwnedCheckpoint {
            exprs_len: self.nodes.len(),
            lets_len: self.lets.len(),
            projs_len: self.projs.len(),
            nat64s_len: self.nat64s.len(),
            lists: self.lists.checkpoint(),
            cached_well_known: self.cached_well_known,
            cached_type_anns: self.cached_type_anns,
            cached_wk_names_len: self.cached_wk_names_len,
        }
    }

    pub(crate) fn rollback_ephemeral(&mut self, ckpt: OwnedCheckpoint) {
        #[inline]
        fn shrink_tail<T>(v: &mut Vec<T>, max_slack: usize, target_slack: usize) {
            let len = v.len();
            if v.capacity() > len.saturating_add(len / 2).saturating_add(max_slack) {
                v.shrink_to(len.saturating_add(len / 4).saturating_add(target_slack));
            }
        }

        self.nodes.truncate(ckpt.exprs_len);
        shrink_tail(&mut self.nodes, 262_144, 65_536);
        self.uses_hi.truncate(ckpt.exprs_len);
        self.lets.truncate(ckpt.lets_len);
        shrink_tail(&mut self.lets, 16_384, 4_096);
        self.projs.truncate(ckpt.projs_len);
        shrink_tail(&mut self.projs, 16_384, 4_096);
        self.nat64s.truncate(ckpt.nat64s_len);
        shrink_tail(&mut self.nat64s, 4_096, 1_024);
        if !self.mdata_bits.is_empty() {
            let words = ckpt.exprs_len.div_ceil(64);
            self.mdata_bits.truncate(words);
            let rem = ckpt.exprs_len & 63;
            if rem != 0 {
                if let Some(last) = self.mdata_bits.last_mut() {
                    *last &= (1u64 << rem) - 1;
                }
            }
            shrink_tail(&mut self.mdata_bits, 8_192, 4_096);
        }
        if !self.mdata_target.is_empty() {
            self.mdata_target
                .retain(|&k, _| (k as usize) < ckpt.exprs_len);
            let len = self.mdata_target.len();
            if len == 0 {
                if self.mdata_target.capacity() > 4_096 {
                    self.mdata_target = FxHashMap::default();
                }
            } else if self.mdata_target.capacity()
                > len.saturating_add(len / 2).saturating_add(4_096)
            {
                self.mdata_target
                    .shrink_to(len.saturating_add(len / 4).saturating_add(1_024));
            }
        }
        self.has_any_mdata = !self.mdata_target.is_empty();
        self.lists.rollback(ckpt.lists);
        self.synced_exprs = ckpt.exprs_len;
        self.cached_well_known = ckpt.cached_well_known;
        self.cached_type_anns = ckpt.cached_type_anns;
        self.cached_wk_names_len = ckpt.cached_wk_names_len;
    }

    pub(crate) fn full_checkpoint(&self) -> OwnedFullCheckpoint {
        OwnedFullCheckpoint {
            expr: self.checkpoint(),
            decls_len: self.decls.len(),
            partials_len: self.compiler_partials.len(),
            inds_len: self.inds.len(),
            ctors_len: self.ctors.len(),
            recs_len: self.recs.len(),
            groups_len: self.groups.len(),
            by_name_len: self.by_name.len(),
            extra_theorems_len: self.extra_theorems.len(),
            first_decline: self.first_decline,
            unsafe_skipped: self.unsafe_skipped,
            trust_axioms: self.trust_axioms,
            inductive_block_count: self.inductive_block_count,
            synced_decls: self.synced_decls,
            synced_blocks: self.synced_blocks,
        }
    }

    pub(crate) fn rollback_full(
        &mut self,
        ckpt: OwnedFullCheckpoint,
        by_name_undo: &mut Vec<(u32, u32)>,
        decl_upgrade_undo: &mut Vec<(usize, DeclEntry)>,
    ) {
        for (v2_idx, old_entry) in decl_upgrade_undo.drain(..).rev() {
            if v2_idx < self.decls.len() {
                self.decls[v2_idx] = old_entry;
                let ni = old_entry.name as usize;
                if ni < self.name_flags.len() {
                    self.name_flags[ni] = self.flag_for_encoded(v2_idx as u32);
                }
            }
        }
        for (name_idx, prev) in by_name_undo.drain(..).rev() {
            let ni = name_idx as usize;
            if ni < self.by_name.len() {
                self.by_name[ni] = prev;
                if ni < self.name_flags.len() {
                    self.name_flags[ni] = self.flag_for_encoded(prev);
                }
            }
        }
        self.by_name.truncate(ckpt.by_name_len);
        self.name_flags.truncate(ckpt.by_name_len);
        if self.name_flags.capacity()
            > self
                .name_flags
                .len()
                .saturating_mul(2)
                .saturating_add(16_384)
        {
            self.name_flags.shrink_to(self.name_flags.len() + 4_096);
        }
        if self.by_name.capacity() > self.by_name.len().saturating_mul(2).saturating_add(16_384) {
            self.by_name.shrink_to(self.by_name.len() + 4_096);
        }
        self.decls.truncate(ckpt.decls_len);
        if self.decls.capacity() > self.decls.len().saturating_mul(2).saturating_add(16_384) {
            self.decls.shrink_to(self.decls.len() + 4_096);
        }
        self.decl_sort_arity.truncate(ckpt.decls_len);
        if self.decl_sort_arity.capacity()
            > self
                .decl_sort_arity
                .len()
                .saturating_mul(2)
                .saturating_add(16_384)
        {
            self.decl_sort_arity
                .shrink_to(self.decl_sort_arity.len() + 4_096);
        }
        self.decl_prop_dom.truncate(ckpt.decls_len);
        if self.decl_prop_dom.capacity()
            > self
                .decl_prop_dom
                .len()
                .saturating_mul(2)
                .saturating_add(16_384)
        {
            self.decl_prop_dom
                .shrink_to(self.decl_prop_dom.len() + 4_096);
        }
        self.compiler_partials.truncate(ckpt.partials_len);
        self.inds.truncate(ckpt.inds_len);
        self.ctors.truncate(ckpt.ctors_len);
        self.recs.truncate(ckpt.recs_len);
        self.groups.truncate(ckpt.groups_len);
        if self.groups.capacity() > self.groups.len().saturating_mul(2).saturating_add(16_384) {
            self.groups.shrink_to(self.groups.len() + 4_096);
        }
        self.extra_theorems.truncate(ckpt.extra_theorems_len);
        self.first_decline = ckpt.first_decline;
        self.unsafe_skipped = ckpt.unsafe_skipped;
        self.trust_axioms = ckpt.trust_axioms;
        self.inductive_block_count = ckpt.inductive_block_count;
        self.synced_decls = ckpt.synced_decls;
        self.synced_blocks = ckpt.synced_blocks;
        self.rollback_ephemeral(ckpt.expr);
    }

    #[inline]
    pub(super) fn flag_for_encoded(&self, encoded: u32) -> u16 {
        if encoded == u32::MAX || encoded == SKIPPED_UNSAFE || encoded == SKIPPED_PARTIAL {
            return 0;
        }
        if (encoded & PARTIAL_BIT) != 0 {
            let d = self.compiler_partials[(encoded & !PARTIAL_BIT) as usize];
            decl_kind_flag(
                d.kind,
                d.ty,
                &self.nodes,
                &self.decls,
                &self.by_name,
                &self.inds,
                &self.ctors,
                &self.recs,
                self.v320,
            )
        } else {
            let idx = encoded as usize;
            let d = self.decls[idx];
            let prop_bit = if self.decl_prop_dom.get(idx).copied().unwrap_or(0) != 0 {
                NAME_FLAG_HAS_PROP_DOM
            } else {
                0
            };
            let sa = self
                .decl_sort_arity
                .get(idx)
                .copied()
                .unwrap_or(SORT_ARITY_NONE);
            let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
                NAME_FLAG_TYPE_IND
            } else {
                0
            };
            decl_kind_flag(
                d.kind,
                d.ty,
                &self.nodes,
                &self.decls,
                &self.by_name,
                &self.inds,
                &self.ctors,
                &self.recs,
                self.v320,
            ) | prop_bit
                | type_bit
        }
    }

    pub(crate) fn sync_name_flags_delta(
        &mut self,
        decls_start: usize,
        partials_start: usize,
        levels: &[LevelNode],
    ) {
        if self.name_flags.len() < self.by_name.len() {
            self.name_flags.resize(self.by_name.len(), 0);
        }
        if self.decl_sort_arity.len() < self.decls.len() {
            self.decl_sort_arity
                .resize(self.decls.len(), SORT_ARITY_NONE);
        }
        if self.decl_prop_dom.len() < self.decls.len() {
            self.decl_prop_dom.resize(self.decls.len(), 0);
        }
        for (offset, &d) in self.decls[decls_start..].iter().enumerate() {
            let idx = decls_start + offset;
            self.decl_sort_arity[idx] = classify_decl_sort_arity(&self.nodes, levels, d.ty, d.kind);
            if let DeclKind::Ind(ii) = d.kind {
                let mask = compute_ind_not_proof_fields(
                    &self.inds[ii as usize],
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                );
                self.inds[ii as usize].not_proof_fields = mask;
            }
        }
        for (offset, &d) in self.decls[decls_start..].iter().enumerate() {
            let idx = decls_start + offset;
            let mask = if matches!(d.kind, DeclKind::Thm(_)) {
                0
            } else {
                compute_decl_prop_dom(
                    &self.nodes,
                    levels,
                    &self.lists,
                    &self.decls,
                    &self.by_name,
                    &self.decl_sort_arity,
                    idx,
                    d.ty,
                )
            };
            self.decl_prop_dom[idx] = mask;
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                let prop_bit = if mask != 0 { NAME_FLAG_HAS_PROP_DOM } else { 0 };
                let sa = self.decl_sort_arity[idx];
                let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
                    NAME_FLAG_TYPE_IND
                } else {
                    0
                };
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                ) | prop_bit
                    | type_bit;
            }
        }
        for &d in &self.compiler_partials[partials_start..] {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                );
            }
        }
    }

    #[inline]
    pub(crate) fn set_decl_kind(&mut self, v2_idx: usize, kind: DeclKind) {
        self.decls[v2_idx].kind = kind;
        let ty = self.decls[v2_idx].ty;
        let ni = self.decls[v2_idx].name as usize;
        if ni >= self.name_flags.len() {
            self.name_flags.resize(ni + 1, 0);
        }
        if matches!(kind, DeclKind::Thm(_)) {
            if let Some(slot) = self.decl_sort_arity.get_mut(v2_idx) {
                *slot = SORT_ARITY_NONE;
            }
        }
        let prop_bit = if self.decl_prop_dom.get(v2_idx).copied().unwrap_or(0) != 0 {
            NAME_FLAG_HAS_PROP_DOM
        } else {
            0
        };
        let sa = self
            .decl_sort_arity
            .get(v2_idx)
            .copied()
            .unwrap_or(SORT_ARITY_NONE);
        let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
            NAME_FLAG_TYPE_IND
        } else {
            0
        };
        self.name_flags[ni] = decl_kind_flag(
            kind,
            ty,
            &self.nodes,
            &self.decls,
            &self.by_name,
            &self.inds,
            &self.ctors,
            &self.recs,
            self.v320,
        ) | prop_bit
            | type_bit;
    }

    pub(crate) fn rebuild_name_flags(&mut self, levels: &[LevelNode]) {
        self.name_flags.clear();
        self.name_flags.resize(self.by_name.len(), 0);
        self.decl_sort_arity.clear();
        self.decl_sort_arity
            .resize(self.decls.len(), SORT_ARITY_NONE);
        self.decl_prop_dom.clear();
        self.decl_prop_dom.resize(self.decls.len(), 0);
        for (idx, &d) in self.decls.iter().enumerate() {
            self.decl_sort_arity[idx] = classify_decl_sort_arity(&self.nodes, levels, d.ty, d.kind);
            if let DeclKind::Ind(ii) = d.kind {
                let mask = compute_ind_not_proof_fields(
                    &self.inds[ii as usize],
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                );
                self.inds[ii as usize].not_proof_fields = mask;
            }
        }
        for (idx, &d) in self.decls.iter().enumerate() {
            let mask = if matches!(d.kind, DeclKind::Thm(_)) {
                0
            } else {
                compute_decl_prop_dom(
                    &self.nodes,
                    levels,
                    &self.lists,
                    &self.decls,
                    &self.by_name,
                    &self.decl_sort_arity,
                    idx,
                    d.ty,
                )
            };
            self.decl_prop_dom[idx] = mask;
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                let prop_bit = if mask != 0 { NAME_FLAG_HAS_PROP_DOM } else { 0 };
                let sa = self.decl_sort_arity[idx];
                let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
                    NAME_FLAG_TYPE_IND
                } else {
                    0
                };
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                ) | prop_bit
                    | type_bit;
            }
        }
        for &d in &self.compiler_partials {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                );
            }
        }
    }

    pub(crate) fn freeze(&mut self) {
        self.lists.freeze();
        self.uses_hi.shrink_to_fit();
        self.lets.shrink_to_fit();
        self.projs.shrink_to_fit();
        self.nat64s.shrink_to_fit();
        self.groups.shrink_to_fit();
        self.mdata_bits = Vec::new();
        self.mdata_target = FxHashMap::default();
    }

    pub(crate) fn view<'a>(&'a self, arena: &'a GlobalArena) -> ProgramView<'a> {
        let (well_known, type_anns) = if arena.names.len() == self.cached_wk_names_len {
            (self.cached_well_known, self.cached_type_anns)
        } else {
            let mut wk = if arena.names.len() > self.cached_wk_names_len {
                let mut copy = self.cached_well_known;
                copy.refresh_from_arena(arena);
                copy
            } else {
                WellKnownNames::from_arena(arena)
            };
            if self.cached_wk_names_len == 0 {
                wk = WellKnownNames::from_arena(arena);
            }
            let ta = [
                self.cached_type_anns[0]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["outParam"]).map(|n| n.0)),
                self.cached_type_anns[1]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["semiOutParam"]).map(|n| n.0)),
                self.cached_type_anns[2]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["optParam"]).map(|n| n.0)),
                self.cached_type_anns[3]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["autoParam"]).map(|n| n.0)),
            ];
            (wk, ta)
        };
        ProgramView {
            owned: self,
            cold: ColdNames::Arena(arena),
            nodes: &self.nodes,
            decls: &self.decls,
            by_name: &self.by_name,
            name_flags: &self.name_flags,
            decl_sort_arity: &self.decl_sort_arity,
            decl_prop_dom: &self.decl_prop_dom,
            uses_hi: &self.uses_hi,
            big: &arena.cold_bignats,
            strings: &arena.cold_strings,
            byte_arrays: &arena.cold_bytes,
            levels: &arena.levels,
            well_known,
            type_anns,
        }
    }
}

impl<'a> ProgramView<'a> {
    #[inline(always)]
    pub(crate) fn node(&self, e: E) -> &SrcNode {
        &self.nodes[e as usize]
    }

    #[inline(always)]
    pub(crate) fn expr(&self, e: E) -> SrcExpr {
        self.nodes[e as usize].expr()
    }

    #[inline(always)]
    pub(crate) fn uses(&self, e: E) -> u32 {
        self.nodes[e as usize].uses
    }

    #[inline(always)]
    pub(crate) fn exact_mask61(&self, e: E) -> Option<u64> {
        crate::copies::exact_mask61(self.nodes, self.uses_hi, e)
    }

    #[inline(always)]
    pub(crate) fn name_flag(&self, n: Name) -> u16 {
        self.name_flags.get(n as usize).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub(crate) fn prop_dom(&self, n: Name) -> u64 {
        let Some(&idx) = self.by_name.get(n as usize) else {
            return 0;
        };
        if idx >= PARTIAL_BIT {
            0
        } else {
            self.decl_prop_dom.get(idx as usize).copied().unwrap_or(0)
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, n: Name) -> Option<DeclEntry> {
        let idx = *self.by_name.get(n as usize)?;
        if idx >= PARTIAL_BIT {
            None
        } else {
            Some(self.decls[idx as usize])
        }
    }

    #[inline(always)]
    pub(crate) fn ind(&self, n: Name) -> Option<&IndEntry> {
        match self.get(n)?.kind {
            DeclKind::Ind(i) => Some(&self.inds[i as usize]),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => None,
        }
    }

    #[inline(always)]
    pub(crate) fn ctor(&self, n: Name) -> Option<CtorEntry> {
        match self.get(n)?.kind {
            DeclKind::Ctor(i) => Some(self.ctors[i as usize]),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Rec(_) => None,
        }
    }

    /// Syntactic check: does a type expression visibly end in `Sort(l)` where `l`
    /// is syntactically guaranteed non-zero (`Succ`, or `Max` with a non-zero branch)?
    /// Used strictly as an optimization shortcut (conservative: false falls back to `prop()`).
    pub(crate) fn returns_type(&self, mut e: E) -> bool {
        let mut hops = 0usize;
        while hops < 1024 {
            let node = self.expr(e);
            if node.tag() == TAG_PI {
                e = node.b();
                hops += 1;
            } else {
                break;
            }
        }
        let node = self.expr(e);
        if node.tag() != TAG_SORT {
            return false;
        }
        level_syntactically_nonzero(self.levels, node.b(), 0)
    }

    #[inline]
    pub(crate) fn arena_ref(&self) -> Option<&'a GlobalArena> {
        match self.cold {
            ColdNames::Arena(a) => Some(a),
            ColdNames::Direct(_) => None,
        }
    }

    #[inline]
    pub(crate) fn lookup_child_str(&self, parent: Name, s: &str) -> Option<Name> {
        match self.cold {
            ColdNames::Arena(arena) => arena.lookup_name_str(NameId(parent), s).map(|id| id.0),
            ColdNames::Direct(direct) => direct.lookup_child_str(parent, s),
        }
    }

    #[inline]
    pub(crate) fn lookup_path(&self, path: &[&str]) -> Option<Name> {
        match self.cold {
            ColdNames::Arena(arena) => arena.lookup_name_path(path).map(|id| id.0),
            ColdNames::Direct(direct) => direct.lookup_path(path),
        }
    }

    #[inline]
    pub(crate) fn display_name(&self, n: Name) -> String {
        match self.cold {
            ColdNames::Arena(arena) => format_name(arena, NameId(n)),
            ColdNames::Direct(direct) => direct.format_name(n),
        }
    }

    #[inline(always)]
    pub(crate) fn has_cold_binders(&self) -> bool {
        matches!(self.cold, ColdNames::Arena(_))
    }

    #[cold]
    pub(crate) fn cold_binder_prefix(
        &self,
        src_expr_id: u32,
    ) -> Option<(String, &'static str, &'static str)> {
        match self.cold {
            ColdNames::Arena(arena) => cold_binder_prefix(arena, src_expr_id),
            ColdNames::Direct(_) => None,
        }
    }

    #[cold]
    pub(crate) fn cold_binder_meta(&self, src_expr_id: u32) -> (NameId, BinderInfo) {
        match self.cold {
            ColdNames::Arena(arena) => arena
                .get_expr_binder(ExprId(src_expr_id))
                .map_or((NameId::ANONYMOUS, BinderInfo::Default), |b| {
                    (b.name, b.info)
                }),
            ColdNames::Direct(_) => (NameId::ANONYMOUS, BinderInfo::Default),
        }
    }
}
