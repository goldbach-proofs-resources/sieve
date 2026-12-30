//! Bulk uninterned expression ingestion, ephemeral tail reservation, and snapshot reconstruction
//! directly on unified [`ExprStore`].

use super::hash::{dec_loose, hash_level_node};
use super::table::InternTable;
use super::{
    alloc_arena_id, expr_uses, GlobalArena, SnapshotArenaParts, MAX_GLOBAL_EXPR_ID, PROP_FLAGS,
};
use crate::arena::names::NameRef;
use crate::src_ir::{
    uses_bvar, uses_under_binder, ExprStore, SrcNode, HIGH_USE, MAX_28BIT, NAT_COLD_BIG,
    NAT_INLINE_U32, NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR,
    TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::{FxHashMap, FxHashSet};

/// Validated pre-expression snapshot tables (`SEC_NAMES`, `SEC_LEVELS`, `SEC_COLD`) ready to
/// stream `SEC_EXPRS_V2` directly into canonical 12-byte [`ExprStore`] with zero temporary
/// `Vec<ExprHot>` allocation.
pub struct SnapshotStreamedPrefix {
    names: crate::arena::names::CompactNames,
    levels: Vec<LevelNode>,
    level_table: InternTable,
    level_has_param: Vec<bool>,
    src_cold_binders: Vec<ColdBinder>,
    cold_levels: Vec<LevelId>,
    cold_bignats: Vec<BigUint>,
    cold_strings: Vec<Box<str>>,
}

impl SnapshotStreamedPrefix {
    pub fn new(
        mut names: crate::arena::names::CompactNames,
        levels: Vec<LevelNode>,
        cold_binders: Vec<ColdBinder>,
        cold_levels: Vec<LevelId>,
        cold_bignats: Vec<BigUint>,
        cold_strings: Vec<Box<str>>,
    ) -> Result<Self, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        if names.is_empty() || !matches!(names.get(NameId::ANONYMOUS), Some(NameRef::Anonymous)) {
            return Err(bad("snapshot names table missing root Anonymous entry"));
        }
        if levels.is_empty() || levels[0] != LevelNode::Zero {
            return Err(bad("snapshot levels table missing root Zero entry"));
        }
        if names.len() >= MAX_28BIT
            || levels.len() > u32::MAX as usize
            || cold_binders.len() > u32::MAX as usize
            || cold_levels.len() > u32::MAX as usize
            || cold_bignats.len() >= u32::MAX as usize
            || cold_strings.len() > u32::MAX as usize
        {
            return Err(bad("snapshot table exceeds index capacity"));
        }
        names.ensure_fully_indexed();

        let mut level_table = InternTable::with_capacity(levels.len());
        let mut level_has_param = Vec::with_capacity(levels.len());
        for (i, &lv) in levels.iter().enumerate() {
            let has_param = match lv {
                LevelNode::Zero => {
                    if i != 0 {
                        return Err(bad("duplicate Zero level in snapshot"));
                    }
                    false
                }
                LevelNode::Succ(u) => {
                    if (u.0 as usize) >= i {
                        return Err(bad("invalid Succ level index in snapshot"));
                    }
                    level_has_param[u.0 as usize]
                }
                LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                    if (u.0 as usize) >= i || (v.0 as usize) >= i {
                        return Err(bad("invalid Max/IMax level index in snapshot"));
                    }
                    level_has_param[u.0 as usize] || level_has_param[v.0 as usize]
                }
                LevelNode::Param(n) => {
                    if (n.0 as usize) >= names.len() {
                        return Err(bad("invalid level param name index in snapshot"));
                    }
                    true
                }
            };
            level_has_param.push(has_param);
            if i > 0 {
                let h = hash_level_node(lv);
                let empty_idx =
                    match level_table.find_or_slot(h, |slot| levels[slot as usize] == lv) {
                        Ok(_) => return Err(bad("duplicate level entry in snapshot")),
                        Err(idx) => idx,
                    };
                level_table.insert_at_or_grow(empty_idx, h, i as u32, |slot| {
                    hash_level_node(levels[slot as usize])
                });
            }
        }
        for b in &cold_binders {
            if (b.name.0 as usize) >= names.len() {
                return Err(bad("invalid cold_binder name index in snapshot"));
            }
        }
        for &lv in &cold_levels {
            if (lv.0 as usize) >= levels.len() {
                return Err(bad("invalid cold_levels entry in snapshot"));
            }
        }
        Ok(Self {
            names,
            levels,
            level_table,
            level_has_param,
            src_cold_binders: cold_binders,
            cold_levels,
            cold_bignats,
            cold_strings,
        })
    }

    pub fn begin_exprs(
        self,
        expected_exprs: usize,
    ) -> Result<SnapshotExprStoreBuilder, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        if expected_exprs >= MAX_GLOBAL_EXPR_ID {
            return Err(bad("snapshot table exceeds index capacity"));
        }
        let mut exprs = ExprStore::new();
        exprs
            .nodes
            .try_reserve_exact(expected_exprs)
            .map_err(|_| bad("snapshot exprs.nodes allocation failed"))?;
        exprs.lists.ensure_singletons(self.levels.len());
        let max_list_items = self
            .cold_levels
            .len()
            .saturating_mul(8)
            .max(1_048_576)
            .min(u32::MAX as usize);
        Ok(SnapshotExprStoreBuilder {
            prefix: self,
            exprs,
            expr_wide: WideStore::new(),
            new_cold_binders: Vec::new(),
            lvl_buf: Vec::with_capacity(8),
            max_list_items,
            fvar_set: FxHashSet::default(),
            overflow_loose: FxHashMap::default(),
        })
    }
}

/// Single-pass streaming builder that decodes `FLKSNAP v2` `SEC_EXPRS_V2` records directly into
/// canonical 12-byte [`ExprStore`] + [`WideStore`] with zero temporary `Vec<ExprHot>` allocation.
pub struct SnapshotExprStoreBuilder {
    prefix: SnapshotStreamedPrefix,
    exprs: ExprStore,
    expr_wide: WideStore,
    new_cold_binders: Vec<ColdBinder>,
    lvl_buf: Vec<u32>,
    max_list_items: usize,
    fvar_set: FxHashSet<u32>,
    overflow_loose: FxHashMap<u32, u16>,
}

impl SnapshotExprStoreBuilder {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.exprs.nodes.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.exprs.nodes.is_empty()
    }

    #[inline(always)]
    fn loose_of(&self, raw_id: u32) -> u16 {
        let canon = self.expr_wide.resolve_mdata(raw_id);
        let u = self.exprs.nodes[canon as usize].uses;
        if (u & HIGH_USE) != 0 {
            let hi = self.exprs.uses_hi.get(canon);
            if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                return self.overflow_loose.get(&canon).copied().unwrap_or(u16::MAX);
            }
            return ((32 - hi.leading_zeros()) + 30).min(u16::MAX as u32) as u16;
        }
        let low = u & crate::src_ir::LOW_USE_MASK;
        if low == 0 {
            0
        } else {
            (32 - low.leading_zeros()) as u16
        }
    }

    #[inline(always)]
    pub fn push_expr(&mut self, e: ExprHot) -> Result<(), KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        let i = self.exprs.nodes.len();
        let id = i as u32;
        let n_names = self.prefix.names.len();
        let n_levels = self.prefix.levels.len();
        let has_any_fvar = !self.fvar_set.is_empty();

        let (node, hi, has_fvar, loose_ovf) = match e.tag {
            ExprTag::BVar => {
                let (lo, hi) = uses_bvar(e.a);
                let ovf = if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    Some(e.a.saturating_add(1).min(u16::MAX as u32) as u16)
                } else {
                    None
                };
                (SrcNode::new(TAG_BVAR, 0, e.a, lo), hi, false, ovf)
            }
            ExprTag::FVar => (SrcNode::new(TAG_FVAR, 0, e.a, 0), 0, true, None),
            ExprTag::Sort => {
                if (e.a as usize) >= n_levels {
                    return Err(bad("invalid Sort level index in snapshot"));
                }
                let lo = if self.prefix.level_has_param[e.a as usize] {
                    OPEN_LEVELS
                } else {
                    0
                };
                (SrcNode::new(TAG_SORT, 0, e.a, lo), 0, false, None)
            }
            ExprTag::Const => {
                if (e.a as usize) >= n_names {
                    return Err(bad("invalid Const name index in snapshot"));
                }
                let start = e.b as usize;
                let end = start
                    .checked_add(e.c as usize)
                    .ok_or_else(|| bad("Const cold_levels span overflow in snapshot"))?;
                if end > self.prefix.cold_levels.len() {
                    return Err(bad("invalid Const cold_levels span in snapshot"));
                }
                let lvls = &self.prefix.cold_levels[start..end];
                let mut has_param = false;
                for &lv in lvls {
                    has_param |= self.prefix.level_has_param[lv.0 as usize];
                }
                let list_id = match lvls {
                    [] => 0,
                    [l0] => self
                        .exprs
                        .lists
                        .try_intern_singleton_bounded(l0.0, self.max_list_items)
                        .map_err(|_| {
                            bad("snapshot Const level list amplification exceeded limit")
                        })?,
                    [l0, l1] => self
                        .exprs
                        .lists
                        .try_intern_pair_bounded(l0.0, l1.0, self.max_list_items)
                        .map_err(|_| {
                            bad("snapshot Const level list amplification exceeded limit")
                        })?,
                    _ => {
                        self.lvl_buf.clear();
                        self.lvl_buf.extend(lvls.iter().map(|l| l.0));
                        self.exprs
                            .lists
                            .try_intern_bounded(&self.lvl_buf, self.max_list_items)
                            .map_err(|_| {
                                bad("snapshot Const level list amplification exceeded limit")
                            })?
                    }
                };
                let lo = if has_param { OPEN_LEVELS } else { 0 };
                (SrcNode::new(TAG_CONST, e.a, list_id, lo), 0, false, None)
            }
            ExprTag::App => {
                if (e.a as usize) >= i || (e.b as usize) >= i {
                    return Err(bad("invalid App child index in snapshot"));
                }
                let a = self.expr_wide.resolve_mdata(e.a);
                let b = self.expr_wide.resolve_mdata(e.b);
                let ua = self.exprs.nodes[a as usize].uses;
                let ub = self.exprs.nodes[b as usize].uses;
                let ha = if (ua & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(a)
                } else {
                    0
                };
                let hb = if (ub & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(b)
                } else {
                    0
                };
                let hi = ha | hb;
                let fv =
                    has_any_fvar && (self.fvar_set.contains(&e.a) || self.fvar_set.contains(&e.b));
                let ovf = if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    Some(self.loose_of(e.a).max(self.loose_of(e.b)))
                } else {
                    None
                };
                (SrcNode::new(TAG_APP, a, b, ua | ub), hi, fv, ovf)
            }
            ExprTag::Lam | ExprTag::ForallE => {
                if (e.a as usize) >= i
                    || (e.b as usize) >= i
                    || (e.c as usize) >= self.prefix.src_cold_binders.len()
                {
                    return Err(bad("invalid Lam/ForallE index in snapshot"));
                }
                let b_meta = self.prefix.src_cold_binders[e.c as usize];
                self.expr_wide
                    .push_binder(id, b_meta, &mut self.new_cold_binders);
                let a = self.expr_wide.resolve_mdata(e.a);
                let b = self.expr_wide.resolve_mdata(e.b);
                let ua = self.exprs.nodes[a as usize].uses;
                let ub = self.exprs.nodes[b as usize].uses;
                let ha = if (ua & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(a)
                } else {
                    0
                };
                let hb = if (ub & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(b)
                } else {
                    0
                };
                let (blo, bhi) = uses_under_binder(ub, hb);
                let hi = ha | bhi;
                let fv =
                    has_any_fvar && (self.fvar_set.contains(&e.a) || self.fvar_set.contains(&e.b));
                let ovf = if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    Some(self.loose_of(e.a).max(dec_loose(self.loose_of(e.b))))
                } else {
                    None
                };
                let stag = if e.tag == ExprTag::Lam {
                    TAG_LAM
                } else {
                    TAG_PI
                };
                (SrcNode::new(stag, a, b, ua | blo), hi, fv, ovf)
            }
            ExprTag::LetE => {
                if (e.a as usize) >= i || (e.b as usize) >= i || (e.c as usize) >= i {
                    return Err(bad("invalid LetE child index in snapshot"));
                }
                let ty = self.expr_wide.resolve_mdata(e.a);
                let val = self.expr_wide.resolve_mdata(e.b);
                let body = self.expr_wide.resolve_mdata(e.c);
                let ut = self.exprs.nodes[ty as usize].uses;
                let uv = self.exprs.nodes[val as usize].uses;
                let ub = self.exprs.nodes[body as usize].uses;
                let ht = if (ut & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(ty)
                } else {
                    0
                };
                let hv = if (uv & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(val)
                } else {
                    0
                };
                let hb = if (ub & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(body)
                } else {
                    0
                };
                let (blo, bhi) = uses_under_binder(ub, hb);
                let hi = ht | hv | bhi;
                let let_idx = u32::try_from(self.exprs.lets.len())
                    .map_err(|_| bad("snapshot LetE table overflow"))?;
                if (let_idx as usize) >= MAX_28BIT {
                    return Err(bad("snapshot LetE table exceeds 28-bit limit"));
                }
                self.exprs.lets.push((ty, val));
                self.expr_wide
                    .mark_let_non_dep(let_idx, (e.flags & expr_flags::NON_DEP_LET) != 0);
                let fv = has_any_fvar
                    && (self.fvar_set.contains(&e.a)
                        || self.fvar_set.contains(&e.b)
                        || self.fvar_set.contains(&e.c));
                let ovf = if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    Some(
                        self.loose_of(e.a)
                            .max(self.loose_of(e.b))
                            .max(dec_loose(self.loose_of(e.c))),
                    )
                } else {
                    None
                };
                (
                    SrcNode::new(TAG_LET, let_idx, body, ut | uv | blo),
                    hi,
                    fv,
                    ovf,
                )
            }
            ExprTag::LitNat => {
                if e.c > 0 && ((e.c - 1) as usize) >= self.prefix.cold_bignats.len() {
                    return Err(bad("invalid LitNat bignat index in snapshot"));
                }
                let node = if e.c == 0 {
                    if e.b == 0 {
                        SrcNode::new(TAG_NAT, NAT_INLINE_U32, e.a, 0)
                    } else {
                        let idx64 = self.exprs.nat64s.len() as u32;
                        self.exprs.nat64s.push(((e.b as u64) << 32) | (e.a as u64));
                        SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx64, 0)
                    }
                } else {
                    SrcNode::new(TAG_NAT, NAT_COLD_BIG, e.c - 1, 0)
                };
                (node, 0, false, None)
            }
            ExprTag::LitStr => {
                if (e.a as usize) >= self.prefix.cold_strings.len() {
                    return Err(bad("invalid LitStr string index in snapshot"));
                }
                (SrcNode::new(TAG_STR, 0, e.a, 0), 0, false, None)
            }
            ExprTag::LitBytes => {
                return Err(bad("LitBytes unsupported in snapshot arena parts"));
            }
            ExprTag::MData => {
                if (e.a as usize) >= i {
                    return Err(bad("invalid MData child index in snapshot"));
                }
                let canon = self.expr_wide.resolve_mdata(e.a);
                let inner_node = self.exprs.nodes[canon as usize];
                let hi = if (inner_node.uses & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(canon)
                } else {
                    0
                };
                self.expr_wide.record_mdata(id);
                self.expr_wide.mdata_aliases.insert(id, (e.a, canon));
                let fv = has_any_fvar && self.fvar_set.contains(&e.a);
                let ovf = if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    Some(self.loose_of(e.a))
                } else {
                    None
                };
                (inner_node, hi, fv, ovf)
            }
            ExprTag::Proj => {
                if (e.a as usize) >= n_names || (e.c as usize) >= i {
                    return Err(bad("invalid Proj index in snapshot"));
                }
                let se = self.expr_wide.resolve_mdata(e.c);
                let u = self.exprs.nodes[se as usize].uses;
                let hi = if (u & HIGH_USE) != 0 {
                    self.exprs.uses_hi.get(se)
                } else {
                    0
                };
                let proj_idx = u32::try_from(self.exprs.projs.len())
                    .map_err(|_| bad("snapshot Proj table overflow"))?;
                if (proj_idx as usize) >= MAX_28BIT {
                    return Err(bad("snapshot Proj table exceeds 28-bit limit"));
                }
                self.exprs.projs.push((e.a, e.b));
                let fv = has_any_fvar && self.fvar_set.contains(&e.c);
                let ovf = if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    Some(self.loose_of(e.c))
                } else {
                    None
                };
                (SrcNode::new(TAG_PROJ, proj_idx, se, u), hi, fv, ovf)
            }
        };

        if has_fvar {
            self.fvar_set.insert(id);
            self.expr_wide.fvar_exprs.push(id);
        }
        self.exprs.nodes.push(node);
        if hi != 0 {
            self.exprs.uses_hi.set(id, hi);
            if let Some(loose) = loose_ovf {
                self.overflow_loose.insert(id, loose);
                self.expr_wide.overflow_loose.push((id, loose));
            }
        }
        Ok(())
    }

    pub fn finish_arena(
        self,
        decls: Vec<Decl>,
        inductive_blocks: Vec<super::InductiveBlockSpan>,
        extra_theorems: Vec<Decl>,
        uninterned_exprs: bool,
    ) -> Result<GlobalArena, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
        if decls.len() > u32::MAX as usize {
            return Err(bad("snapshot table exceeds index capacity"));
        }
        let n_names = self.prefix.names.len();
        let n_exprs = self.exprs.nodes.len();
        let decl_by_name = validate_snapshot_decls_and_blocks(
            n_names,
            n_exprs,
            &decls,
            &inductive_blocks,
            &extra_theorems,
        )?;
        Ok(GlobalArena {
            names: self.prefix.names,
            levels: self.prefix.levels,
            exprs: self.exprs,
            expr_wide: self.expr_wide,
            cold_binders: self.new_cold_binders,
            cold_bignats: self.prefix.cold_bignats,
            cold_strings: self.prefix.cold_strings,
            cold_bytes: Vec::new(),
            decls,
            decl_by_name,
            level_has_param: self.prefix.level_has_param,
            inductive_blocks,
            ind_v320_flags: FxHashMap::default(),
            extra_theorems,
            format_version: None,
            level_table: self.prefix.level_table,
            expr_table: InternTable::default(),
            adjacent_pairs: Vec::new(),
            arena_id: alloc_arena_id(),
            mutation_epoch: 0,
            has_uninterned_exprs: true,
            skip_expr_side_caches: uninterned_exprs,
        })
    }
}

fn validate_snapshot_decls_and_blocks(
    n_names: usize,
    n_exprs: usize,
    decls: &[Decl],
    inductive_blocks: &[super::InductiveBlockSpan],
    extra_theorems: &[Decl],
) -> Result<FxHashMap<NameId, DeclId>, KernelError> {
    let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);
    let validate_decl = |d: &Decl| -> Result<(), KernelError> {
        let check_name = |n: NameId| {
            if (n.0 as usize) >= n_names {
                Err(bad("invalid Decl name index in snapshot"))
            } else {
                Ok(())
            }
        };
        let check_expr = |e: ExprId| {
            if (e.0 as usize) >= n_exprs {
                Err(bad("invalid Decl expr index in snapshot"))
            } else {
                Ok(())
            }
        };
        match d {
            Decl::Axiom {
                name,
                level_params,
                ty,
                ..
            }
            | Decl::Quot {
                name,
                level_params,
                ty,
                ..
            } => {
                check_name(*name)?;
                for &p in level_params.iter() {
                    check_name(p)?;
                }
                check_expr(*ty)?;
            }
            Decl::Definition {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            }
            | Decl::Theorem {
                name,
                level_params,
                ty,
                val,
                all,
            }
            | Decl::Opaque {
                name,
                level_params,
                ty,
                val,
                all,
                ..
            } => {
                check_name(*name)?;
                for &p in level_params.iter() {
                    check_name(p)?;
                }
                check_expr(*ty)?;
                check_expr(*val)?;
                for &a in all.iter() {
                    check_name(a)?;
                }
            }
            Decl::Inductive(info) => {
                check_name(info.name)?;
                for &p in info.level_params.iter() {
                    check_name(p)?;
                }
                check_expr(info.ty)?;
                for &a in info.all.iter() {
                    check_name(a)?;
                }
                for &c in info.ctors.iter() {
                    check_name(c)?;
                }
            }
            Decl::Constructor(info) => {
                check_name(info.name)?;
                for &p in info.level_params.iter() {
                    check_name(p)?;
                }
                check_expr(info.ty)?;
                check_name(info.indep_ind)?;
            }
            Decl::Recursor(info) => {
                check_name(info.name)?;
                for &p in info.level_params.iter() {
                    check_name(p)?;
                }
                check_expr(info.ty)?;
                for &a in info.all.iter() {
                    check_name(a)?;
                }
                for r in info.rules.iter() {
                    check_name(r.ctor)?;
                    check_expr(r.rhs)?;
                }
            }
        }
        Ok(())
    };

    let mut decl_by_name = FxHashMap::with_capacity_and_hasher(decls.len(), Default::default());
    for (i, d) in decls.iter().enumerate() {
        validate_decl(d)?;
        if decl_by_name.insert(d.name(), DeclId(i as u32)).is_some() {
            return Err(bad("duplicate declaration name in snapshot"));
        }
    }
    for d in extra_theorems {
        if !matches!(d, Decl::Theorem { .. }) {
            return Err(bad("non-theorem entry in snapshot extra_theorems"));
        }
        validate_decl(d)?;
    }

    let mut prev_end = 0u32;
    let n_decls_u32 = decls.len() as u32;
    for span in inductive_blocks {
        if span.types_start < prev_end
            || span.types_start >= span.types_end
            || span.types_end != span.ctors_start
            || span.ctors_start > span.ctors_end
            || span.ctors_end != span.recs_start
            || span.recs_start > span.recs_end
            || span.recs_end > n_decls_u32
        {
            return Err(bad(
                "invalid or non-monotonic inductive_blocks span in snapshot",
            ));
        }
        for idx in span.types_start..span.types_end {
            if !matches!(decls[idx as usize], Decl::Inductive(_)) {
                return Err(bad(
                    "non-Inductive decl inside snapshot inductive_blocks types span",
                ));
            }
        }
        for idx in span.ctors_start..span.ctors_end {
            if !matches!(decls[idx as usize], Decl::Constructor(_)) {
                return Err(bad(
                    "non-Constructor decl inside snapshot inductive_blocks ctors span",
                ));
            }
        }
        for idx in span.recs_start..span.recs_end {
            if !matches!(decls[idx as usize], Decl::Recursor(_)) {
                return Err(bad(
                    "non-Recursor decl inside snapshot inductive_blocks recs span",
                ));
            }
        }
        prev_end = span.recs_end;
    }
    Ok(decl_by_name)
}

impl GlobalArena {
    /// Bulk-append all expressions and cold tables from `src` into an uninterned `self` with zero
    /// `BigUint` / `Box<str>` clones. Returns the base `ExprId` offset.
    pub fn append_uninterned_exprs_bulk(
        &mut self,
        src: &mut GlobalArena,
        name_map: &[NameId],
        level_map: &[LevelId],
    ) -> Result<u32, KernelError> {
        self.append_uninterned_exprs_split_bulk(
            &mut src.exprs,
            &mut src.expr_wide,
            &mut src.cold_binders,
            &mut src.cold_bignats,
            &mut src.cold_strings,
            0,
            0,
            name_map,
            level_map,
        )
    }

    /// Bulk-append a pre-split expression chunk (`ExprStore` + cold metadata) into an uninterned
    /// `self` with zero `BigUint` / `Box<str>` clones and atomic rollback on error.
    #[allow(clippy::too_many_arguments)]
    pub fn append_uninterned_exprs_split_bulk(
        &mut self,
        src_exprs: &mut ExprStore,
        src_wide: &mut WideStore,
        src_cold_binders: &mut Vec<ColdBinder>,
        src_cold_bignats: &mut Vec<BigUint>,
        src_cold_strings: &mut Vec<Box<str>>,
        persist_exprs_len: u32,
        persist_base: u32,
        name_map: &[NameId],
        level_map: &[LevelId],
    ) -> Result<u32, KernelError> {
        debug_assert!(self.skip_expr_side_caches);
        let new_expr_len = self
            .exprs
            .nodes
            .len()
            .checked_add(src_exprs.nodes.len())
            .ok_or_else(|| KernelError::new("olean_format", "expression count overflow"))?;
        if new_expr_len >= MAX_GLOBAL_EXPR_ID {
            return Err(KernelError::new(
                "olean_format",
                "GlobalArena ExprId space exhausted (>= 2^28)",
            ));
        }
        let tail_base = self.exprs.nodes.len() as u32;
        if src_exprs.nodes.is_empty() {
            return Ok(tail_base);
        }

        let base_let = u32::try_from(self.exprs.lets.len())
            .map_err(|_| KernelError::new("olean_format", "wide lets overflow"))?;
        let base_proj = u32::try_from(self.exprs.projs.len())
            .map_err(|_| KernelError::new("olean_format", "wide projs overflow"))?;
        let base_nat64 = u32::try_from(self.exprs.nat64s.len())
            .map_err(|_| KernelError::new("olean_format", "wide nat64s overflow"))?;
        let base_bignat = u32::try_from(self.cold_bignats.len())
            .map_err(|_| KernelError::new("olean_format", "cold_bignats overflow"))?;
        let base_str = u32::try_from(self.cold_strings.len())
            .map_err(|_| KernelError::new("olean_format", "cold_strings overflow"))?;

        if self
            .cold_binders
            .len()
            .checked_add(src_cold_binders.len())
            .is_none_or(|n| n > u32::MAX as usize)
            || self
                .cold_bignats
                .len()
                .checked_add(src_cold_bignats.len())
                .is_none_or(|n| n >= u32::MAX as usize)
            || self
                .cold_strings
                .len()
                .checked_add(src_cold_strings.len())
                .is_none_or(|n| n > u32::MAX as usize)
            || self
                .exprs
                .lets
                .len()
                .checked_add(src_exprs.lets.len())
                .is_none_or(|n| n >= MAX_28BIT)
            || self
                .exprs
                .projs
                .len()
                .checked_add(src_exprs.projs.len())
                .is_none_or(|n| n >= MAX_28BIT)
            || self
                .exprs
                .nat64s
                .len()
                .checked_add(src_exprs.nat64s.len())
                .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err(KernelError::new(
                "olean_format",
                "cold/wide table index space exhausted",
            ));
        }

        #[inline(always)]
        fn remap_split_expr(
            id: u32,
            persist_exprs_len: u32,
            persist_base: u32,
            tail_base: u32,
        ) -> u32 {
            if id < persist_exprs_len {
                persist_base + id
            } else {
                tail_base + (id - persist_exprs_len)
            }
        }

        // Snapshot pre-existing watermarks so any error leaves `self` untouched.
        let saved_exprs = self.exprs.checkpoint();
        let saved_wide = self.expr_wide.checkpoint(self.exprs.lets.len());
        let saved_cold_binders = self.cold_binders.len();
        let saved_cold_bignats = self.cold_bignats.len();
        let saved_cold_strings = self.cold_strings.len();
        let saved_first_mdata = self.expr_wide.first_mdata_expr;

        let res: Result<(), KernelError> = (|| {
            for b in src_cold_binders.iter_mut() {
                b.name = name_map[b.name.0 as usize];
            }
            let src_cold_binders_taken = std::mem::take(src_cold_binders);
            self.expr_wide
                .binder_entries
                .reserve(src_wide.binder_entries.len());
            for (eid, packed) in src_wide.binder_entries.drain(..) {
                let mut b = WideStore::decode_binder(packed, &src_cold_binders_taken);
                if (packed & WideStore::BINDER_COLD_BIT) == 0 {
                    b.name = name_map[b.name.0 as usize];
                }
                self.expr_wide
                    .push_binder(eid + tail_base, b, &mut self.cold_binders);
            }

            for (ty, val) in &mut src_exprs.lets {
                *ty = remap_split_expr(*ty, persist_exprs_len, persist_base, tail_base);
                *val = remap_split_expr(*val, persist_exprs_len, persist_base, tail_base);
            }
            self.expr_wide
                .append_let_non_dep_bits(base_let as usize, &src_wide.let_non_dep_bits);
            src_wide.let_non_dep_bits.clear();
            self.exprs.lets.append(&mut src_exprs.lets);

            for (sname, _fidx) in &mut src_exprs.projs {
                *sname = name_map[*sname as usize].0;
            }
            self.exprs.projs.append(&mut src_exprs.projs);
            self.exprs.nat64s.append(&mut src_exprs.nat64s);

            for eid in &mut src_wide.fvar_exprs {
                *eid += tail_base;
            }
            self.expr_wide.fvar_exprs.append(&mut src_wide.fvar_exprs);

            for (eid, _) in &mut src_wide.overflow_loose {
                *eid += tail_base;
            }
            self.expr_wide
                .overflow_loose
                .append(&mut src_wide.overflow_loose);

            if !src_wide.mdata_aliases.is_empty() {
                for (mid, (raw_in, canon)) in src_wide.mdata_aliases.drain() {
                    let new_mid = mid + tail_base;
                    let new_in =
                        remap_split_expr(raw_in, persist_exprs_len, persist_base, tail_base);
                    let new_canon =
                        remap_split_expr(canon, persist_exprs_len, persist_base, tail_base);
                    self.expr_wide.record_mdata(new_mid);
                    self.expr_wide
                        .mdata_aliases
                        .insert(new_mid, (new_in, new_canon));
                }
            }
            if src_wide.first_mdata_expr != u32::MAX {
                self.expr_wide
                    .record_mdata(src_wide.first_mdata_expr + tail_base);
                src_wide.first_mdata_expr = u32::MAX;
            }

            self.cold_bignats.append(src_cold_bignats);
            self.cold_strings.append(src_cold_strings);

            // Remap multi-element Lists spans from `src_exprs.lists` into `self.exprs.lists`.
            let mut list_remap: Vec<u32> = Vec::with_capacity(src_exprs.lists.spans.len());
            list_remap.push(0);
            let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
            for lid in 1..src_exprs.lists.spans.len() {
                lvl_buf.clear();
                for &u in src_exprs.lists.get(lid as u32) {
                    lvl_buf.push(level_map[u as usize].0);
                }
                list_remap.push(self.exprs.lists.intern(&lvl_buf));
            }
            self.exprs.lists.ensure_singletons(self.levels.len());

            for (local_i, slot) in src_exprs.nodes.iter_mut().enumerate() {
                let tag = slot.tag();
                let uses = slot.uses;
                if (uses & HIGH_USE) != 0 {
                    let hi = src_exprs.uses_hi.get(local_i as u32);
                    if hi != 0 {
                        self.exprs.uses_hi.set(tail_base + local_i as u32, hi);
                    }
                }
                match tag {
                    TAG_BVAR | TAG_FVAR => {}
                    TAG_SORT => {
                        *slot = SrcNode::new(TAG_SORT, 0, level_map[slot.b() as usize].0, uses);
                    }
                    TAG_CONST => {
                        let new_name = name_map[slot.a() as usize].0;
                        if (new_name as usize) >= MAX_28BIT {
                            return Err(KernelError::new(
                                "olean_format",
                                "Const NameId exceeds 28-bit limit",
                            ));
                        }
                        let raw_b = slot.b();
                        let new_b = if raw_b == 0 {
                            0
                        } else if (raw_b & crate::src_ir::SINGLETON_BIT) != 0 {
                            let old_u = raw_b & !crate::src_ir::SINGLETON_BIT;
                            let new_u = level_map[old_u as usize].0;
                            self.exprs.lists.intern_singleton(new_u)
                        } else {
                            list_remap[raw_b as usize]
                        };
                        *slot = SrcNode::new(TAG_CONST, new_name, new_b, uses);
                    }
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let na =
                            remap_split_expr(slot.a(), persist_exprs_len, persist_base, tail_base);
                        let nb =
                            remap_split_expr(slot.b(), persist_exprs_len, persist_base, tail_base);
                        if (na as usize) >= MAX_28BIT {
                            return Err(KernelError::new(
                                "olean_format",
                                "binary expr child exceeds 28-bit limit",
                            ));
                        }
                        *slot = SrcNode::new(tag, na, nb, uses);
                    }
                    TAG_LET => {
                        let na = slot.a() + base_let;
                        let nb =
                            remap_split_expr(slot.b(), persist_exprs_len, persist_base, tail_base);
                        *slot = SrcNode::new(TAG_LET, na, nb, uses);
                    }
                    TAG_NAT => match slot.a() {
                        NAT_INLINE_U32 => {}
                        NAT_TABLE_U64 => {
                            *slot = SrcNode::new(TAG_NAT, NAT_TABLE_U64, slot.b() + base_nat64, 0);
                        }
                        NAT_COLD_BIG => {
                            *slot = SrcNode::new(TAG_NAT, NAT_COLD_BIG, slot.b() + base_bignat, 0);
                        }
                        _ => {
                            return Err(KernelError::new(
                                "olean_format",
                                "invalid LitNat subtag in bulk append",
                            ));
                        }
                    },
                    TAG_STR => {
                        *slot = SrcNode::new(TAG_STR, 0, slot.b() + base_str, 0);
                    }
                    TAG_PROJ => {
                        let na = slot.a() + base_proj;
                        let nb =
                            remap_split_expr(slot.b(), persist_exprs_len, persist_base, tail_base);
                        *slot = SrcNode::new(TAG_PROJ, na, nb, uses);
                    }
                    TAG_BYTES => {
                        return Err(KernelError::new(
                            "olean_format",
                            "LitBytes unsupported in split bulk append",
                        ));
                    }
                    _ => {
                        return Err(KernelError::new(
                            "olean_format",
                            "invalid SrcNode tag in bulk append",
                        ));
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = res {
            self.exprs.rollback(saved_exprs);
            self.expr_wide.rollback(saved_wide, saved_exprs.nodes_len);
            self.expr_wide.first_mdata_expr = saved_first_mdata;
            self.cold_binders.truncate(saved_cold_binders);
            self.cold_bignats.truncate(saved_cold_bignats);
            self.cold_strings.truncate(saved_cold_strings);
            return Err(err);
        }

        self.exprs.nodes.append(&mut src_exprs.nodes);
        src_exprs.uses_hi.truncate(0);
        src_exprs.lists.clear();
        self.has_uninterned_exprs = true;
        Ok(tail_base)
    }

    /// Reserve capacity for an ephemeral wave proof tail with bounded headroom.
    pub fn reserve_ephemeral_tail(
        &mut self,
        extra_exprs: usize,
        extra_binders: usize,
        _extra_levels: usize,
    ) {
        let need_e = self.exprs.nodes.len().saturating_add(extra_exprs);
        if self.exprs.nodes.capacity() < need_e {
            self.exprs
                .nodes
                .reserve_exact(extra_exprs.saturating_add(262_144));
        }
        let need_b = self
            .expr_wide
            .binder_entries
            .len()
            .saturating_add(extra_binders);
        if self.expr_wide.binder_entries.capacity() < need_b {
            self.expr_wide
                .binder_entries
                .reserve_exact(extra_binders.saturating_add(65_536));
        }
    }

    pub fn reserve_ephemeral_levels(&mut self, extra_levels: usize) {
        let need = self.levels.len().saturating_add(extra_levels);
        if self.levels.capacity() < need {
            self.levels
                .reserve_exact(extra_levels.saturating_add(4_096));
        }
        let need_hp = self.level_has_param.len().saturating_add(extra_levels);
        if self.level_has_param.capacity() < need_hp {
            self.level_has_param
                .reserve_exact(extra_levels.saturating_add(4_096));
        }
    }

    pub fn reserve_ephemeral_decls(&mut self, extra_decls: usize) {
        let need = self.decls.len().saturating_add(extra_decls);
        if self.decls.capacity() < need {
            self.decls.reserve_exact(extra_decls.saturating_add(4_096));
        }
    }

    pub fn from_snapshot_parts(parts: SnapshotArenaParts) -> Result<Self, KernelError> {
        Self::from_snapshot_parts_inner(parts, true)
    }

    pub fn from_snapshot_parts_recomputed(parts: SnapshotArenaParts) -> Result<Self, KernelError> {
        Self::from_snapshot_parts_inner(parts, false)
    }

    fn from_snapshot_parts_inner(
        mut parts: SnapshotArenaParts,
        verify_cached_bits: bool,
    ) -> Result<Self, KernelError> {
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);

        if parts.names.is_empty()
            || !matches!(parts.names.get(NameId::ANONYMOUS), Some(NameRef::Anonymous))
        {
            return Err(bad("snapshot names table missing root Anonymous entry"));
        }
        if parts.levels.is_empty() || parts.levels[0] != LevelNode::Zero {
            return Err(bad("snapshot levels table missing root Zero entry"));
        }
        if parts.names.len() >= MAX_28BIT
            || parts.levels.len() > u32::MAX as usize
            || parts.expr_hot.len() >= MAX_GLOBAL_EXPR_ID
            || parts.decls.len() > u32::MAX as usize
            || parts.cold_binders.len() > u32::MAX as usize
            || parts.cold_levels.len() > u32::MAX as usize
            || parts.cold_bignats.len() >= u32::MAX as usize
            || parts.cold_strings.len() > u32::MAX as usize
        {
            return Err(bad("snapshot table exceeds index capacity"));
        }
        if verify_cached_bits {
            if parts.expr_hot.len() != parts.expr_uses.len() {
                return Err(bad("snapshot expr_hot/expr_uses length mismatch"));
            }
        } else {
            parts.expr_uses.clear();
            parts
                .expr_uses
                .try_reserve_exact(parts.expr_hot.len())
                .map_err(|_| bad("snapshot expr_uses allocation failed"))?;
        }

        parts.names.ensure_fully_indexed();

        let mut level_table = InternTable::with_capacity(parts.levels.len());
        let mut level_has_param = Vec::with_capacity(parts.levels.len());
        for (i, &lv) in parts.levels.iter().enumerate() {
            let has_param = match lv {
                LevelNode::Zero => {
                    if i != 0 {
                        return Err(bad("duplicate Zero level in snapshot"));
                    }
                    false
                }
                LevelNode::Succ(u) => {
                    if (u.0 as usize) >= i {
                        return Err(bad("invalid Succ level index in snapshot"));
                    }
                    level_has_param[u.0 as usize]
                }
                LevelNode::Max(u, v) | LevelNode::IMax(u, v) => {
                    if (u.0 as usize) >= i || (v.0 as usize) >= i {
                        return Err(bad("invalid Max/IMax level index in snapshot"));
                    }
                    level_has_param[u.0 as usize] || level_has_param[v.0 as usize]
                }
                LevelNode::Param(n) => {
                    if (n.0 as usize) >= parts.names.len() {
                        return Err(bad("invalid level param name index in snapshot"));
                    }
                    true
                }
            };
            level_has_param.push(has_param);
            if i > 0 {
                let h = hash_level_node(lv);
                let levels = &parts.levels;
                let empty_idx =
                    match level_table.find_or_slot(h, |slot| levels[slot as usize] == lv) {
                        Ok(_) => return Err(bad("duplicate level entry in snapshot")),
                        Err(idx) => idx,
                    };
                level_table.insert_at_or_grow(empty_idx, h, i as u32, |slot| {
                    hash_level_node(levels[slot as usize])
                });
            }
        }

        for b in &parts.cold_binders {
            if (b.name.0 as usize) >= parts.names.len() {
                return Err(bad("invalid cold_binder name index in snapshot"));
            }
        }
        for &lv in &parts.cold_levels {
            if (lv.0 as usize) >= parts.levels.len() {
                return Err(bad("invalid cold_levels entry in snapshot"));
            }
        }

        let n_names = parts.names.len();
        let n_levels = parts.levels.len();
        let n_binders = parts.cold_binders.len();
        let n_clevels = parts.cold_levels.len();
        let n_bignats = parts.cold_bignats.len();
        let n_strings = parts.cold_strings.len();

        for i in 0..parts.expr_hot.len() {
            let e = parts.expr_hot[i];
            let (expected_flags, expected_loose, expected_uses) = match e.tag {
                ExprTag::BVar => (
                    0u8,
                    e.a.saturating_add(1).min(u16::MAX as u32) as u16,
                    expr_uses::bvar(e.a),
                ),
                ExprTag::FVar => (expr_flags::HAS_FVAR, 0u16, 0u16),
                ExprTag::Sort => {
                    if (e.a as usize) >= n_levels {
                        return Err(bad("invalid Sort level index in snapshot"));
                    }
                    let has_param = level_has_param[e.a as usize];
                    (
                        if has_param {
                            expr_flags::HAS_LEVEL_PARAM
                        } else {
                            0
                        },
                        0u16,
                        if has_param { expr_uses::OPEN_LEVELS } else { 0 },
                    )
                }
                ExprTag::Const => {
                    if (e.a as usize) >= n_names {
                        return Err(bad("invalid Const name index in snapshot"));
                    }
                    let start = e.b as usize;
                    let end = start
                        .checked_add(e.c as usize)
                        .ok_or_else(|| bad("Const cold_levels span overflow in snapshot"))?;
                    if end > n_clevels {
                        return Err(bad("invalid Const cold_levels span in snapshot"));
                    }
                    let has_param = parts.cold_levels[start..end]
                        .iter()
                        .any(|lv| level_has_param[lv.0 as usize]);
                    (
                        if has_param {
                            expr_flags::HAS_LEVEL_PARAM
                        } else {
                            0
                        },
                        0u16,
                        if has_param { expr_uses::OPEN_LEVELS } else { 0 },
                    )
                }
                ExprTag::App => {
                    if (e.a as usize) >= i || (e.b as usize) >= i {
                        return Err(bad("invalid App child index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    let fb = parts.expr_hot[e.b as usize];
                    (
                        (fa.flags | fb.flags) & PROP_FLAGS,
                        fa.loose_bvar_range.max(fb.loose_bvar_range),
                        parts.expr_uses[e.a as usize] | parts.expr_uses[e.b as usize],
                    )
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    if (e.a as usize) >= i || (e.b as usize) >= i || (e.c as usize) >= n_binders {
                        return Err(bad("invalid Lam/ForallE index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    let fb = parts.expr_hot[e.b as usize];
                    (
                        (fa.flags | fb.flags) & PROP_FLAGS,
                        fa.loose_bvar_range.max(dec_loose(fb.loose_bvar_range)),
                        parts.expr_uses[e.a as usize]
                            | expr_uses::under_binder(parts.expr_uses[e.b as usize]),
                    )
                }
                ExprTag::LetE => {
                    if (e.a as usize) >= i || (e.b as usize) >= i || (e.c as usize) >= i {
                        return Err(bad("invalid LetE child index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    let fb = parts.expr_hot[e.b as usize];
                    let fc = parts.expr_hot[e.c as usize];
                    (
                        ((fa.flags | fb.flags | fc.flags) & PROP_FLAGS)
                            | (e.flags & expr_flags::NON_DEP_LET),
                        fa.loose_bvar_range
                            .max(fb.loose_bvar_range)
                            .max(dec_loose(fc.loose_bvar_range)),
                        parts.expr_uses[e.a as usize]
                            | parts.expr_uses[e.b as usize]
                            | expr_uses::under_binder(parts.expr_uses[e.c as usize]),
                    )
                }
                ExprTag::LitNat => {
                    if e.c > 0 && ((e.c - 1) as usize) >= n_bignats {
                        return Err(bad("invalid LitNat bignat index in snapshot"));
                    }
                    (0u8, 0u16, 0u16)
                }
                ExprTag::LitStr => {
                    if (e.a as usize) >= n_strings {
                        return Err(bad("invalid LitStr string index in snapshot"));
                    }
                    (0u8, 0u16, 0u16)
                }
                ExprTag::LitBytes => {
                    return Err(bad("LitBytes unsupported in snapshot arena parts"));
                }
                ExprTag::MData => {
                    if (e.a as usize) >= i {
                        return Err(bad("invalid MData child index in snapshot"));
                    }
                    let fa = parts.expr_hot[e.a as usize];
                    (
                        fa.flags & PROP_FLAGS,
                        fa.loose_bvar_range,
                        parts.expr_uses[e.a as usize],
                    )
                }
                ExprTag::Proj => {
                    if (e.a as usize) >= n_names || (e.c as usize) >= i {
                        return Err(bad("invalid Proj index in snapshot"));
                    }
                    let fc = parts.expr_hot[e.c as usize];
                    (
                        fc.flags & PROP_FLAGS,
                        fc.loose_bvar_range,
                        parts.expr_uses[e.c as usize],
                    )
                }
            };
            if verify_cached_bits {
                if e.flags != expected_flags {
                    return Err(bad("snapshot expr_hot flags mismatch recomputed value"));
                }
                if e.loose_bvar_range != expected_loose {
                    return Err(bad(
                        "snapshot expr_hot loose_bvar_range mismatch recomputed value",
                    ));
                }
                if parts.expr_uses[i] != expected_uses {
                    return Err(bad("snapshot expr_uses mismatch recomputed value"));
                }
            } else {
                parts.expr_hot[i].flags = expected_flags;
                parts.expr_hot[i].loose_bvar_range = expected_loose;
                parts.expr_uses.push(expected_uses);
            }
        }

        let n_exprs = parts.expr_hot.len();
        let validate_decl = |d: &Decl| -> Result<(), KernelError> {
            let check_name = |n: NameId| {
                if (n.0 as usize) >= n_names {
                    Err(bad("invalid Decl name index in snapshot"))
                } else {
                    Ok(())
                }
            };
            let check_expr = |e: ExprId| {
                if (e.0 as usize) >= n_exprs {
                    Err(bad("invalid Decl expr index in snapshot"))
                } else {
                    Ok(())
                }
            };
            match d {
                Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    ..
                }
                | Decl::Quot {
                    name,
                    level_params,
                    ty,
                    ..
                } => {
                    check_name(*name)?;
                    for &p in level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(*ty)?;
                }
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                    ..
                }
                | Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                }
                | Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                    ..
                } => {
                    check_name(*name)?;
                    for &p in level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(*ty)?;
                    check_expr(*val)?;
                    for &a in all.iter() {
                        check_name(a)?;
                    }
                }
                Decl::Inductive(info) => {
                    check_name(info.name)?;
                    for &p in info.level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(info.ty)?;
                    for &a in info.all.iter() {
                        check_name(a)?;
                    }
                    for &c in info.ctors.iter() {
                        check_name(c)?;
                    }
                }
                Decl::Constructor(info) => {
                    check_name(info.name)?;
                    for &p in info.level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(info.ty)?;
                    check_name(info.indep_ind)?;
                }
                Decl::Recursor(info) => {
                    check_name(info.name)?;
                    for &p in info.level_params.iter() {
                        check_name(p)?;
                    }
                    check_expr(info.ty)?;
                    for &a in info.all.iter() {
                        check_name(a)?;
                    }
                    for r in info.rules.iter() {
                        check_name(r.ctor)?;
                        check_expr(r.rhs)?;
                    }
                }
            }
            Ok(())
        };

        let mut decl_by_name =
            FxHashMap::with_capacity_and_hasher(parts.decls.len(), Default::default());
        for (i, d) in parts.decls.iter().enumerate() {
            validate_decl(d)?;
            if decl_by_name.insert(d.name(), DeclId(i as u32)).is_some() {
                return Err(bad("duplicate declaration name in snapshot"));
            }
        }
        for d in &parts.extra_theorems {
            if !matches!(d, Decl::Theorem { .. }) {
                return Err(bad("non-theorem entry in snapshot extra_theorems"));
            }
            validate_decl(d)?;
        }

        let mut prev_end = 0u32;
        let n_decls_u32 = parts.decls.len() as u32;
        for span in &parts.inductive_blocks {
            if span.types_start < prev_end
                || span.types_start >= span.types_end
                || span.types_end != span.ctors_start
                || span.ctors_start > span.ctors_end
                || span.ctors_end != span.recs_start
                || span.recs_start > span.recs_end
                || span.recs_end > n_decls_u32
            {
                return Err(bad(
                    "invalid or non-monotonic inductive_blocks span in snapshot",
                ));
            }
            for idx in span.types_start..span.types_end {
                if !matches!(parts.decls[idx as usize], Decl::Inductive(_)) {
                    return Err(bad(
                        "non-Inductive decl inside snapshot inductive_blocks types span",
                    ));
                }
            }
            for idx in span.ctors_start..span.ctors_end {
                if !matches!(parts.decls[idx as usize], Decl::Constructor(_)) {
                    return Err(bad(
                        "non-Constructor decl inside snapshot inductive_blocks ctors span",
                    ));
                }
            }
            for idx in span.recs_start..span.recs_end {
                if !matches!(parts.decls[idx as usize], Decl::Recursor(_)) {
                    return Err(bad(
                        "non-Recursor decl inside snapshot inductive_blocks recs span",
                    ));
                }
            }
            prev_end = span.recs_end;
        }

        // Convert validated `ExprHot` directly into canonical `ExprStore` (`SrcNode` + `Lists` +
        // `PagedHighUses`) with zero-amplification `Lists` deduplication and MData canonicalization.
        let mut exprs = ExprStore::new();
        exprs
            .nodes
            .try_reserve_exact(n_exprs)
            .map_err(|_| bad("snapshot exprs.nodes allocation failed"))?;
        exprs.lists.ensure_singletons(n_levels);
        let max_list_items = parts
            .cold_levels
            .len()
            .saturating_mul(8)
            .max(1_048_576)
            .min(u32::MAX as usize);
        let mut expr_wide = WideStore::new();
        let mut new_cold_binders: Vec<ColdBinder> = Vec::new();
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);

        for (i, e) in parts.expr_hot.into_iter().enumerate() {
            let id = i as u32;
            if (e.flags & expr_flags::HAS_FVAR) != 0 {
                expr_wide.fvar_exprs.push(id);
            }
            let (node, hi) = match e.tag {
                ExprTag::BVar => {
                    let (lo, hi) = uses_bvar(e.a);
                    (SrcNode::new(TAG_BVAR, 0, e.a, lo), hi)
                }
                ExprTag::Sort => {
                    let lo = if level_has_param[e.a as usize] {
                        OPEN_LEVELS
                    } else {
                        0
                    };
                    (SrcNode::new(TAG_SORT, 0, e.a, lo), 0)
                }
                ExprTag::Const => {
                    let start = e.b as usize;
                    let end = start + e.c as usize;
                    let lvls = &parts.cold_levels[start..end];
                    let list_id = match lvls {
                        [] => 0,
                        [l0] => exprs
                            .lists
                            .try_intern_singleton_bounded(l0.0, max_list_items)
                            .map_err(|_| {
                                bad("snapshot Const level list amplification exceeded limit")
                            })?,
                        [l0, l1] => exprs
                            .lists
                            .try_intern_pair_bounded(l0.0, l1.0, max_list_items)
                            .map_err(|_| {
                                bad("snapshot Const level list amplification exceeded limit")
                            })?,
                        _ => {
                            lvl_buf.clear();
                            lvl_buf.extend(lvls.iter().map(|l| l.0));
                            exprs
                                .lists
                                .try_intern_bounded(&lvl_buf, max_list_items)
                                .map_err(|_| {
                                    bad("snapshot Const level list amplification exceeded limit")
                                })?
                        }
                    };
                    let lo = if (e.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
                        OPEN_LEVELS
                    } else {
                        0
                    };
                    (SrcNode::new(TAG_CONST, e.a, list_id, lo), 0)
                }
                ExprTag::App => {
                    let a = expr_wide.resolve_mdata(e.a);
                    let b = expr_wide.resolve_mdata(e.b);
                    let ua = exprs.nodes[a as usize].uses;
                    let ub = exprs.nodes[b as usize].uses;
                    let ha = if (ua & HIGH_USE) != 0 {
                        exprs.uses_hi.get(a)
                    } else {
                        0
                    };
                    let hb = if (ub & HIGH_USE) != 0 {
                        exprs.uses_hi.get(b)
                    } else {
                        0
                    };
                    (SrcNode::new(TAG_APP, a, b, ua | ub), ha | hb)
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    let b_meta = parts.cold_binders[e.c as usize];
                    expr_wide.push_binder(id, b_meta, &mut new_cold_binders);
                    let a = expr_wide.resolve_mdata(e.a);
                    let b = expr_wide.resolve_mdata(e.b);
                    let ua = exprs.nodes[a as usize].uses;
                    let ub = exprs.nodes[b as usize].uses;
                    let ha = if (ua & HIGH_USE) != 0 {
                        exprs.uses_hi.get(a)
                    } else {
                        0
                    };
                    let hb = if (ub & HIGH_USE) != 0 {
                        exprs.uses_hi.get(b)
                    } else {
                        0
                    };
                    let (blo, bhi) = uses_under_binder(ub, hb);
                    let stag = if e.tag == ExprTag::Lam {
                        TAG_LAM
                    } else {
                        TAG_PI
                    };
                    (SrcNode::new(stag, a, b, ua | blo), ha | bhi)
                }
                ExprTag::LetE => {
                    let ty = expr_wide.resolve_mdata(e.a);
                    let val = expr_wide.resolve_mdata(e.b);
                    let body = expr_wide.resolve_mdata(e.c);
                    let ut = exprs.nodes[ty as usize].uses;
                    let uv = exprs.nodes[val as usize].uses;
                    let ub = exprs.nodes[body as usize].uses;
                    let ht = if (ut & HIGH_USE) != 0 {
                        exprs.uses_hi.get(ty)
                    } else {
                        0
                    };
                    let hv = if (uv & HIGH_USE) != 0 {
                        exprs.uses_hi.get(val)
                    } else {
                        0
                    };
                    let hb = if (ub & HIGH_USE) != 0 {
                        exprs.uses_hi.get(body)
                    } else {
                        0
                    };
                    let (blo, bhi) = uses_under_binder(ub, hb);
                    let let_idx = u32::try_from(exprs.lets.len())
                        .map_err(|_| bad("snapshot LetE table overflow"))?;
                    if (let_idx as usize) >= MAX_28BIT {
                        return Err(bad("snapshot LetE table exceeds 28-bit limit"));
                    }
                    exprs.lets.push((ty, val));
                    expr_wide.mark_let_non_dep(let_idx, (e.flags & expr_flags::NON_DEP_LET) != 0);
                    (
                        SrcNode::new(TAG_LET, let_idx, body, ut | uv | blo),
                        ht | hv | bhi,
                    )
                }
                ExprTag::LitNat => {
                    let node = if e.c == 0 {
                        if e.b == 0 {
                            SrcNode::new(TAG_NAT, NAT_INLINE_U32, e.a, 0)
                        } else {
                            let idx64 = exprs.nat64s.len() as u32;
                            exprs.nat64s.push(((e.b as u64) << 32) | (e.a as u64));
                            SrcNode::new(TAG_NAT, NAT_TABLE_U64, idx64, 0)
                        }
                    } else {
                        SrcNode::new(TAG_NAT, NAT_COLD_BIG, e.c - 1, 0)
                    };
                    (node, 0)
                }
                ExprTag::LitStr => (SrcNode::new(TAG_STR, 0, e.a, 0), 0),
                ExprTag::LitBytes => (SrcNode::new(TAG_BYTES, 0, e.a, 0), 0),
                ExprTag::MData => {
                    let canon = expr_wide.resolve_mdata(e.a);
                    let inner_node = exprs.nodes[canon as usize];
                    let hi = if (inner_node.uses & HIGH_USE) != 0 {
                        exprs.uses_hi.get(canon)
                    } else {
                        0
                    };
                    expr_wide.record_mdata(id);
                    expr_wide.mdata_aliases.insert(id, (e.a, canon));
                    (inner_node, hi)
                }
                ExprTag::Proj => {
                    let se = expr_wide.resolve_mdata(e.c);
                    let u = exprs.nodes[se as usize].uses;
                    let hi = if (u & HIGH_USE) != 0 {
                        exprs.uses_hi.get(se)
                    } else {
                        0
                    };
                    let proj_idx = u32::try_from(exprs.projs.len())
                        .map_err(|_| bad("snapshot Proj table overflow"))?;
                    if (proj_idx as usize) >= MAX_28BIT {
                        return Err(bad("snapshot Proj table exceeds 28-bit limit"));
                    }
                    exprs.projs.push((e.a, e.b));
                    (SrcNode::new(TAG_PROJ, proj_idx, se, u), hi)
                }
                ExprTag::FVar => (SrcNode::new(TAG_FVAR, 0, e.a, 0), 0),
            };
            exprs.nodes.push(node);
            if hi != 0 {
                exprs.uses_hi.set(id, hi);
                if (hi & crate::src_ir::HIGH_USE_HI_OVERFLOW) != 0 {
                    expr_wide.overflow_loose.push((id, e.loose_bvar_range));
                }
            }
        }

        Ok(Self {
            names: parts.names,
            levels: parts.levels,
            exprs,
            expr_wide,
            cold_binders: new_cold_binders,
            cold_bignats: parts.cold_bignats,
            cold_strings: parts.cold_strings,
            cold_bytes: Vec::new(),
            decls: parts.decls,
            decl_by_name,
            level_has_param,
            inductive_blocks: parts.inductive_blocks,
            ind_v320_flags: FxHashMap::default(),
            extra_theorems: parts.extra_theorems,
            format_version: None,
            level_table,
            expr_table: InternTable::default(),
            adjacent_pairs: Vec::new(),
            arena_id: alloc_arena_id(),
            mutation_epoch: 0,
            has_uninterned_exprs: true,
            skip_expr_side_caches: parts.uninterned_exprs,
        })
    }

    /// Release declaration tables, lookup tables, and cold binder metadata once read-only
    /// checking has consumed the arena (keeps `exprs` intact while `ProgramView` borrows it).
    pub fn release_non_checking_tables(&mut self) {
        self.drop_expr_intern_tables();
        self.cold_binders = Vec::new();
        self.expr_wide.binder_entries = Vec::new();
    }

    /// Release all expression and declaration tables after consuming verification finishes.
    pub fn release_expr_hot_and_tables(&mut self) {
        self.drop_expr_intern_tables();
        self.exprs = ExprStore::new();
        self.expr_wide = WideStore::new();
        self.cold_binders = Vec::new();
        self.decls = Vec::new();
        self.decl_by_name = FxHashMap::default();
        self.inductive_blocks = Vec::new();
        self.ind_v320_flags = FxHashMap::default();
        self.extra_theorems = Vec::new();
    }
}
