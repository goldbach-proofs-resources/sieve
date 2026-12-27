//! Bulk uninterned expression ingestion, ephemeral tail reservation, and snapshot reconstruction.

use super::hash::{dec_loose, hash_level_node};
use super::table::InternTable;
use super::{
    alloc_arena_id, expr_uses, GlobalArena, SnapshotArenaParts, MAX_GLOBAL_EXPR_ID, PROP_FLAGS,
};
use crate::arena::names::NameRef;
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::FxHashMap;

impl GlobalArena {
    /// Bulk-append all expressions and wide/cold expression tables from `src` into an uninterned
    /// `self` with zero `BigUint` / `Box<str>` clones and a single `memcpy` for `expr_uses`.
    /// Returns the base `ExprId` offset so every source `ExprId(i)` maps to `ExprId(base + i)`.
    pub fn append_uninterned_exprs_bulk(
        &mut self,
        src: &mut GlobalArena,
        name_map: &[NameId],
        level_map: &[LevelId],
    ) -> Result<u32, crate::types::KernelError> {
        self.append_uninterned_exprs_split_bulk(
            &mut src.expr_packed,
            &mut src.expr_uses,
            &mut src.expr_wide,
            &mut src.cold_binders,
            &mut src.cold_levels,
            &mut src.cold_bignats,
            &mut src.cold_strings,
            0,
            0,
            name_map,
            level_map,
        )
    }

    /// Bulk-append a pre-split proof-tail expression chunk into an uninterned `self` with zero
    /// `BigUint` / `Box<str>` clones and a single `extend_from_slice` for `expr_uses`.
    ///
    /// Child `ExprId`s strictly below `persist_exprs_len` are remapped to `persist_base + id`
    /// (referencing the module's persistent expression prefix already appended in Phase A), while
    /// child `ExprId`s `>= persist_exprs_len` are remapped to `tail_base + (id - persist_exprs_len)`.
    /// Returns `tail_base` so any root `ExprId(r)` in the split space maps in O(1).
    #[allow(clippy::too_many_arguments)]
    pub fn append_uninterned_exprs_split_bulk(
        &mut self,
        src_expr_packed: &mut Vec<u64>,
        src_expr_uses: &mut Vec<u16>,
        src_wide: &mut WideStore,
        src_cold_binders: &mut Vec<ColdBinder>,
        src_cold_levels: &mut Vec<LevelId>,
        src_cold_bignats: &mut Vec<BigUint>,
        src_cold_strings: &mut Vec<Box<str>>,
        persist_exprs_len: u32,
        persist_base: u32,
        name_map: &[NameId],
        level_map: &[LevelId],
    ) -> Result<u32, crate::types::KernelError> {
        debug_assert!(self.skip_expr_side_caches);
        if src_expr_packed.len() != src_expr_uses.len() {
            return Err(crate::types::KernelError::new(
                "olean_format",
                "split proof tail expr_packed/expr_uses length mismatch",
            ));
        }
        let new_expr_len = self
            .expr_packed
            .len()
            .checked_add(src_expr_packed.len())
            .ok_or_else(|| {
                crate::types::KernelError::new("olean_format", "expression count overflow")
            })?;
        if new_expr_len >= MAX_GLOBAL_EXPR_ID {
            return Err(crate::types::KernelError::new(
                "olean_format",
                "GlobalArena ExprId space exhausted (>= 2^31)",
            ));
        }
        let tail_base = self.expr_packed.len() as u32;
        if src_expr_packed.is_empty() {
            return Ok(tail_base);
        }
        let base_let = u32::try_from(self.expr_wide.lets.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "wide lets overflow"))?;
        let base_proj = u32::try_from(self.expr_wide.projs.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "wide projs overflow"))?;
        let base_nat64 = u32::try_from(self.expr_wide.nat64s.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "wide nat64s overflow"))?;
        let base_const_span = u32::try_from(self.expr_wide.const_spans.len()).map_err(|_| {
            crate::types::KernelError::new("olean_format", "wide const_spans overflow")
        })?;
        let base_binder = u32::try_from(self.cold_binders.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_binders overflow"))?;
        let base_level = u32::try_from(self.cold_levels.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_levels overflow"))?;
        let base_bignat = u32::try_from(self.cold_bignats.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_bignats overflow"))?;
        let base_str = u32::try_from(self.cold_strings.len())
            .map_err(|_| crate::types::KernelError::new("olean_format", "cold_strings overflow"))?;
        if self
            .cold_binders
            .len()
            .checked_add(src_cold_binders.len())
            .is_none_or(|n| n > u32::MAX as usize)
            || self
                .cold_levels
                .len()
                .checked_add(src_cold_levels.len())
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
                .expr_wide
                .lets
                .len()
                .checked_add(src_wide.lets.len())
                .is_none_or(|n| n > u32::MAX as usize)
            || self
                .expr_wide
                .projs
                .len()
                .checked_add(src_wide.projs.len())
                .is_none_or(|n| n > u32::MAX as usize)
            || self
                .expr_wide
                .nat64s
                .len()
                .checked_add(src_wide.nat64s.len())
                .is_none_or(|n| n > u32::MAX as usize)
            || self
                .expr_wide
                .const_spans
                .len()
                .checked_add(src_wide.const_spans.len())
                .is_none_or(|n| n >= packed_tag::CONST_SINGLETON_BIT as usize)
        {
            return Err(crate::types::KernelError::new(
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

        // Snapshot pre-existing lengths so any error during packing/validation leaves `self`
        // completely untouched (atomic error handling).
        let saved_cold_binders = self.cold_binders.len();
        let saved_cold_levels = self.cold_levels.len();
        let saved_cold_bignats = self.cold_bignats.len();
        let saved_cold_strings = self.cold_strings.len();
        let saved_binder_entries = self.expr_wide.binder_entries.len();
        let saved_const_spans = self.expr_wide.const_spans.len();
        let saved_lets = self.expr_wide.lets.len();
        let saved_let_non_dep_len = self.expr_wide.let_non_dep_bits.len();
        let saved_let_non_dep_last = self.expr_wide.let_non_dep_bits.last().copied();
        let saved_projs = self.expr_wide.projs.len();
        let saved_nat64s = self.expr_wide.nat64s.len();
        let saved_high_loose = self.expr_wide.high_loose.len();
        let saved_fvar_exprs = self.expr_wide.fvar_exprs.len();
        let saved_overflow = self.expr_wide.overflow.len();
        let saved_first_mdata = self.expr_wide.first_mdata_expr;

        let res: Result<(), crate::types::KernelError> = (|| {
            // Remap cold_binders first so binder_entries can re-encode inline vs cold cleanly.
            for b in src_cold_binders.iter_mut() {
                b.name = name_map[b.name.0 as usize];
            }
            let src_cold_binders_taken = std::mem::take(src_cold_binders);
            let base_cold_binder_for_wide = self.cold_binders.len() as u32;
            if !src_wide.overflow.is_empty() {
                self.cold_binders.extend_from_slice(&src_cold_binders_taken);
            }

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

            for l in src_cold_levels.iter_mut() {
                *l = level_map[l.0 as usize];
            }
            self.cold_levels.append(src_cold_levels);

            for (start, _len) in &mut src_wide.const_spans {
                *start += base_level;
            }
            self.expr_wide.const_spans.append(&mut src_wide.const_spans);

            for (ty, val) in &mut src_wide.lets {
                *ty = remap_split_expr(*ty, persist_exprs_len, persist_base, tail_base);
                *val = remap_split_expr(*val, persist_exprs_len, persist_base, tail_base);
            }
            self.expr_wide
                .append_let_non_dep_bits(base_let as usize, &src_wide.let_non_dep_bits);
            src_wide.let_non_dep_bits.clear();
            self.expr_wide.lets.append(&mut src_wide.lets);

            for (sname, _fidx) in &mut src_wide.projs {
                *sname = name_map[*sname as usize].0;
            }
            self.expr_wide.projs.append(&mut src_wide.projs);
            self.expr_wide.nat64s.append(&mut src_wide.nat64s);

            for (eid, _lr) in &mut src_wide.high_loose {
                *eid += tail_base;
            }
            self.expr_wide.high_loose.append(&mut src_wide.high_loose);

            for eid in &mut src_wide.fvar_exprs {
                *eid += tail_base;
            }
            self.expr_wide.fvar_exprs.append(&mut src_wide.fvar_exprs);

            if src_wide.first_mdata_expr != u32::MAX {
                self.expr_wide
                    .record_mdata(src_wide.first_mdata_expr + tail_base);
                src_wide.first_mdata_expr = u32::MAX;
            }

            self.cold_bignats.append(src_cold_bignats);
            self.cold_strings.append(src_cold_strings);

            let src_overflow = std::mem::take(&mut src_wide.overflow);
            let promote_wide = |dst_wide: &mut WideStore,
                                hot: ExprHot|
             -> Result<u64, crate::types::KernelError> {
                let ov_idx = u32::try_from(dst_wide.overflow.len()).map_err(|_| {
                    crate::types::KernelError::new("olean_format", "wide overflow table exhausted")
                })?;
                dst_wide.overflow.push(hot);
                Ok(PackedExpr::new(packed_tag::WIDE, 0, ov_idx).raw())
            };

            for (local_i, slot) in src_expr_packed.iter_mut().enumerate() {
                let p = PackedExpr::from_raw(*slot);
                let tag = p.tag();
                match tag {
                    packed_tag::BVAR | packed_tag::FVAR => {}
                    packed_tag::SORT => {
                        *slot =
                            PackedExpr::new(packed_tag::SORT, 0, level_map[p.b() as usize].0).raw();
                    }
                    packed_tag::CONST => {
                        let new_name = name_map[p.a() as usize].0;
                        let raw_b = p.b();
                        let new_b = if raw_b == 0 {
                            0
                        } else if (raw_b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                            let lvl =
                                level_map[(raw_b & !packed_tag::CONST_SINGLETON_BIT) as usize];
                            if (lvl.0 & packed_tag::CONST_SINGLETON_BIT) == 0 {
                                packed_tag::CONST_SINGLETON_BIT | lvl.0
                            } else {
                                let st = u32::try_from(self.cold_levels.len()).map_err(|_| {
                                    crate::types::KernelError::new(
                                        "olean_format",
                                        "cold_levels overflow",
                                    )
                                })?;
                                let sp = u32::try_from(self.expr_wide.const_spans.len()).map_err(
                                    |_| {
                                        crate::types::KernelError::new(
                                            "olean_format",
                                            "const_spans overflow",
                                        )
                                    },
                                )?;
                                if sp + 1 >= packed_tag::CONST_SINGLETON_BIT {
                                    return Err(crate::types::KernelError::new(
                                        "olean_format",
                                        "const_spans capacity exceeded",
                                    ));
                                }
                                self.cold_levels.push(lvl);
                                self.expr_wide.const_spans.push((st, 1));
                                sp + 1
                            }
                        } else {
                            raw_b + base_const_span
                        };
                        if new_name < packed_tag::MAX_28BIT {
                            *slot = PackedExpr::new(packed_tag::CONST, new_name, new_b).raw();
                        } else {
                            let (st, ln) = if new_b == 0 {
                                (0, 0)
                            } else if (new_b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                                let st = u32::try_from(self.cold_levels.len()).map_err(|_| {
                                    crate::types::KernelError::new(
                                        "olean_format",
                                        "cold_levels overflow",
                                    )
                                })?;
                                self.cold_levels
                                    .push(LevelId(new_b & !packed_tag::CONST_SINGLETON_BIT));
                                (st, 1)
                            } else {
                                self.expr_wide.const_spans[(new_b - 1) as usize]
                            };
                            let uses = src_expr_uses[local_i];
                            *slot = promote_wide(
                                &mut self.expr_wide,
                                ExprHot {
                                    tag: ExprTag::Const,
                                    flags: if (uses & expr_uses::OPEN_LEVELS) != 0 {
                                        expr_flags::HAS_LEVEL_PARAM
                                    } else {
                                        0
                                    },
                                    loose_bvar_range: 0,
                                    a: new_name,
                                    b: st,
                                    c: ln,
                                },
                            )?;
                        }
                    }
                    packed_tag::APP | packed_tag::LAM | packed_tag::PI => {
                        let na =
                            remap_split_expr(p.a(), persist_exprs_len, persist_base, tail_base);
                        let nb =
                            remap_split_expr(p.b(), persist_exprs_len, persist_base, tail_base);
                        if na < packed_tag::MAX_28BIT {
                            *slot = PackedExpr::new(tag, na, nb).raw();
                        } else {
                            let uses = src_expr_uses[local_i];
                            let eid = tail_base + (local_i as u32);
                            let loose = if (uses & expr_uses::HIGH) == 0 {
                                expr_uses::exact_loose_range(uses)
                            } else {
                                self.expr_wide.find_high_loose(eid).unwrap_or(u16::MAX)
                            };
                            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                                expr_flags::HAS_LEVEL_PARAM
                            } else {
                                0
                            };
                            if self.expr_wide.has_fvar(eid) {
                                flags |= expr_flags::HAS_FVAR;
                            }
                            let (etag, c) = match tag {
                                packed_tag::APP => (ExprTag::App, 0),
                                packed_tag::LAM | packed_tag::PI => {
                                    let b = self
                                        .expr_wide
                                        .find_binder(eid, &self.cold_binders)
                                        .unwrap_or(ColdBinder {
                                            name: NameId::ANONYMOUS,
                                            info: BinderInfo::Default,
                                        });
                                    let cb =
                                        u32::try_from(self.cold_binders.len()).map_err(|_| {
                                            crate::types::KernelError::new(
                                                "olean_format",
                                                "cold_binders overflow",
                                            )
                                        })?;
                                    self.cold_binders.push(b);
                                    (
                                        if tag == packed_tag::LAM {
                                            ExprTag::Lam
                                        } else {
                                            ExprTag::ForallE
                                        },
                                        cb,
                                    )
                                }
                                _ => unreachable!(),
                            };
                            *slot = promote_wide(
                                &mut self.expr_wide,
                                ExprHot {
                                    tag: etag,
                                    flags,
                                    loose_bvar_range: loose,
                                    a: na,
                                    b: nb,
                                    c,
                                },
                            )?;
                        }
                    }
                    packed_tag::LET => {
                        let na = p.a() + base_let;
                        let nb =
                            remap_split_expr(p.b(), persist_exprs_len, persist_base, tail_base);
                        if na < packed_tag::MAX_28BIT {
                            *slot = PackedExpr::new(packed_tag::LET, na, nb).raw();
                        } else {
                            let (ty, val) = self.expr_wide.lets[na as usize];
                            let uses = src_expr_uses[local_i];
                            let eid = tail_base + (local_i as u32);
                            let loose = if (uses & expr_uses::HIGH) == 0 {
                                expr_uses::exact_loose_range(uses)
                            } else {
                                self.expr_wide.find_high_loose(eid).unwrap_or(u16::MAX)
                            };
                            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                                expr_flags::HAS_LEVEL_PARAM
                            } else {
                                0
                            };
                            if self.expr_wide.has_fvar(eid) {
                                flags |= expr_flags::HAS_FVAR;
                            }
                            if self.expr_wide.let_is_non_dep(na) {
                                flags |= expr_flags::NON_DEP_LET;
                            }
                            *slot = promote_wide(
                                &mut self.expr_wide,
                                ExprHot {
                                    tag: ExprTag::LetE,
                                    flags,
                                    loose_bvar_range: loose,
                                    a: ty,
                                    b: val,
                                    c: nb,
                                },
                            )?;
                        }
                    }
                    packed_tag::NAT => match p.a() {
                        packed_tag::NAT_INLINE_U32 => {}
                        packed_tag::NAT_TABLE_U64 => {
                            *slot = PackedExpr::new(
                                packed_tag::NAT,
                                packed_tag::NAT_TABLE_U64,
                                p.b() + base_nat64,
                            )
                            .raw();
                        }
                        packed_tag::NAT_COLD_BIG => {
                            *slot = PackedExpr::new(
                                packed_tag::NAT,
                                packed_tag::NAT_COLD_BIG,
                                p.b() + base_bignat,
                            )
                            .raw();
                        }
                        _ => {
                            return Err(crate::types::KernelError::new(
                                "olean_format",
                                "invalid packed LitNat subtag in bulk append",
                            ));
                        }
                    },
                    packed_tag::STR => {
                        *slot = PackedExpr::new(packed_tag::STR, 0, p.b() + base_str).raw();
                    }
                    packed_tag::PROJ => {
                        let na = p.a() + base_proj;
                        let nb =
                            remap_split_expr(p.b(), persist_exprs_len, persist_base, tail_base);
                        if na < packed_tag::MAX_28BIT {
                            *slot = PackedExpr::new(packed_tag::PROJ, na, nb).raw();
                        } else {
                            let (sname, fidx) = self.expr_wide.projs[na as usize];
                            let uses = src_expr_uses[local_i];
                            let eid = tail_base + (local_i as u32);
                            let loose = if (uses & expr_uses::HIGH) == 0 {
                                expr_uses::exact_loose_range(uses)
                            } else {
                                self.expr_wide.find_high_loose(eid).unwrap_or(u16::MAX)
                            };
                            let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
                                expr_flags::HAS_LEVEL_PARAM
                            } else {
                                0
                            };
                            if self.expr_wide.has_fvar(eid) {
                                flags |= expr_flags::HAS_FVAR;
                            }
                            *slot = promote_wide(
                                &mut self.expr_wide,
                                ExprHot {
                                    tag: ExprTag::Proj,
                                    flags,
                                    loose_bvar_range: loose,
                                    a: sname,
                                    b: fidx,
                                    c: nb,
                                },
                            )?;
                        }
                    }
                    packed_tag::MDATA => {
                        *slot = PackedExpr::new(
                            packed_tag::MDATA,
                            0,
                            remap_split_expr(p.b(), persist_exprs_len, persist_base, tail_base),
                        )
                        .raw();
                    }
                    packed_tag::BYTES => {
                        return Err(crate::types::KernelError::new(
                            "olean_format",
                            "LitBytes unsupported in split bulk append",
                        ));
                    }
                    packed_tag::WIDE => {
                        let mut e = src_overflow[p.b() as usize];
                        match e.tag {
                            ExprTag::BVar | ExprTag::FVar => {}
                            ExprTag::Sort => {
                                e.a = level_map[e.a as usize].0;
                            }
                            ExprTag::Const => {
                                e.a = name_map[e.a as usize].0;
                                if e.c > 0 {
                                    e.b += base_level;
                                }
                            }
                            ExprTag::App => {
                                e.a = remap_split_expr(
                                    e.a,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                                e.b = remap_split_expr(
                                    e.b,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                            }
                            ExprTag::Lam | ExprTag::ForallE => {
                                e.a = remap_split_expr(
                                    e.a,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                                e.b = remap_split_expr(
                                    e.b,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                                e.c += base_cold_binder_for_wide.max(base_binder);
                            }
                            ExprTag::LetE => {
                                e.a = remap_split_expr(
                                    e.a,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                                e.b = remap_split_expr(
                                    e.b,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                                e.c = remap_split_expr(
                                    e.c,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                            }
                            ExprTag::LitNat => {
                                if e.c > 0 {
                                    e.c += base_bignat;
                                }
                            }
                            ExprTag::LitStr => {
                                e.a += base_str;
                            }
                            ExprTag::LitBytes => {
                                return Err(crate::types::KernelError::new(
                                    "olean_format",
                                    "LitBytes unsupported in split bulk append",
                                ));
                            }
                            ExprTag::MData => {
                                e.a = remap_split_expr(
                                    e.a,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                            }
                            ExprTag::Proj => {
                                e.a = name_map[e.a as usize].0;
                                e.c = remap_split_expr(
                                    e.c,
                                    persist_exprs_len,
                                    persist_base,
                                    tail_base,
                                );
                            }
                        }
                        *slot = promote_wide(&mut self.expr_wide, e)?;
                    }
                    _ => {
                        return Err(crate::types::KernelError::new(
                            "olean_format",
                            "invalid packed expr tag in bulk append",
                        ));
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = res {
            self.cold_binders.truncate(saved_cold_binders);
            self.cold_levels.truncate(saved_cold_levels);
            self.cold_bignats.truncate(saved_cold_bignats);
            self.cold_strings.truncate(saved_cold_strings);
            self.expr_wide.binder_entries.truncate(saved_binder_entries);
            self.expr_wide.const_spans.truncate(saved_const_spans);
            self.expr_wide.lets.truncate(saved_lets);
            self.expr_wide
                .let_non_dep_bits
                .truncate(saved_let_non_dep_len);
            if let Some(last) = saved_let_non_dep_last {
                if let Some(slot) = self.expr_wide.let_non_dep_bits.last_mut() {
                    *slot = last;
                }
            }
            self.expr_wide.projs.truncate(saved_projs);
            self.expr_wide.nat64s.truncate(saved_nat64s);
            self.expr_wide.high_loose.truncate(saved_high_loose);
            self.expr_wide.fvar_exprs.truncate(saved_fvar_exprs);
            self.expr_wide.overflow.truncate(saved_overflow);
            self.expr_wide.first_mdata_expr = saved_first_mdata;
            return Err(err);
        }

        self.expr_packed.append(src_expr_packed);
        self.expr_uses.extend_from_slice(src_expr_uses);
        src_expr_uses.clear();
        self.has_uninterned_exprs = true;
        Ok(tail_base)
    }

    /// Reserve capacity for an ephemeral wave proof tail with bounded headroom (avoiding both
    /// 2x geometric Vec doubling AND wave-by-wave single-element realloc churn).
    pub fn reserve_ephemeral_tail(
        &mut self,
        extra_exprs: usize,
        extra_binders: usize,
        extra_levels: usize,
    ) {
        let need_e = self.expr_packed.len().saturating_add(extra_exprs);
        if self.expr_packed.capacity() < need_e {
            self.expr_packed
                .reserve_exact(extra_exprs.saturating_add(262_144));
        }
        let need_u = self.expr_uses.len().saturating_add(extra_exprs);
        if self.expr_uses.capacity() < need_u {
            self.expr_uses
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
        let need_l = self.cold_levels.len().saturating_add(extra_levels);
        if self.cold_levels.capacity() < need_l {
            self.cold_levels
                .reserve_exact(extra_levels.saturating_add(65_536));
        }
    }

    /// Reserve bounded exact headroom on `levels` and `level_has_param` before appending an
    /// ephemeral overlay tail so exact-capacity snapshot bases avoid 2x geometric Vec doubling.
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

    /// Reserve bounded exact headroom on `decls` before appending an ephemeral overlay tail so
    /// exact-capacity snapshot bases avoid 2x geometric Vec doubling.
    pub fn reserve_ephemeral_decls(&mut self, extra_decls: usize) {
        let need = self.decls.len().saturating_add(extra_decls);
        if self.decls.capacity() < need {
            self.decls.reserve_exact(extra_decls.saturating_add(4_096));
        }
    }

    /// Reconstruct a `GlobalArena` directly from validated binary snapshot sections,
    /// verifying all internal table bounds and cached semantic bits (`flags`,
    /// `loose_bvar_range`, `expr_uses`, `decl_meta`) and rebuilding `name_table`,
    /// `level_table`, `level_has_param`, and `decl_by_name` in linear time.
    pub fn from_snapshot_parts(
        parts: SnapshotArenaParts,
    ) -> Result<Self, crate::types::KernelError> {
        Self::from_snapshot_parts_inner(parts, true)
    }

    /// Reconstruct a `GlobalArena` from compact `FLKSNAP\x02` snapshot sections where
    /// redundant semantic caches (`ExprHot::flags`, `ExprHot::loose_bvar_range`, `expr_uses`,
    /// `decl_meta`) are omitted on disk and recomputed bottom-up while enforcing all table
    /// and DAG bounds identically to [`Self::from_snapshot_parts`].
    pub fn from_snapshot_parts_recomputed(
        parts: SnapshotArenaParts,
    ) -> Result<Self, crate::types::KernelError> {
        Self::from_snapshot_parts_inner(parts, false)
    }

    fn from_snapshot_parts_inner(
        mut parts: SnapshotArenaParts,
        verify_cached_bits: bool,
    ) -> Result<Self, crate::types::KernelError> {
        use crate::types::KernelError;
        let bad = |msg: &str| KernelError::new("SNAPSHOT_CORRUPT", msg);

        if parts.names.is_empty()
            || !matches!(parts.names.get(NameId::ANONYMOUS), Some(NameRef::Anonymous))
        {
            return Err(bad("snapshot names table missing root Anonymous entry"));
        }
        if parts.levels.is_empty() || parts.levels[0] != LevelNode::Zero {
            return Err(bad("snapshot levels table missing root Zero entry"));
        }
        if parts.names.len() > u32::MAX as usize
            || parts.levels.len() > u32::MAX as usize
            || parts.expr_hot.len() >= MAX_GLOBAL_EXPR_ID
            || parts.decls.len() > u32::MAX as usize
            || parts.cold_binders.len() > u32::MAX as usize
            || parts.cold_levels.len() > u32::MAX as usize
            || parts.cold_bignats.len() >= u32::MAX as usize
            || parts.cold_strings.len() > u32::MAX as usize
        {
            return Err(bad("snapshot table exceeds u32 index capacity"));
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

        // `CompactNames` enforces slot-0 Anonymous, parent < i acyclicity, and uniqueness
        // on construction; ensure its full index is active before exposing the arena.
        parts.names.ensure_fully_indexed();

        // Validate & index levels (`child < i` guarantees acyclic levels).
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

        // Validate cold_binders and cold_levels references.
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

        // Validate expr_hot child/table indices AND bottom-up recompute/verify
        // `flags`, `loose_bvar_range`, and `expr_uses` so tampered semantic cache
        // bits can never violate downstream kernel invariants.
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

        // Validate declarations & rebuild `decl_by_name`.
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

        // Validate monotonic inductive blocks and exact declaration variant spans.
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

        // Pack validated `ExprHot` records into compact 8-byte `expr_packed` + `WideStore`
        // (inlining 0/1-level `Const`s and 29-bit binders) before dropping `parts.expr_hot`.
        // Reuse `parts.cold_levels` in place (zero-copy O(1) memory) so aliased multi-level
        // `Const` slices in untrusted snapshots cannot cause quadratic memory amplification.
        let mut expr_packed = Vec::new();
        expr_packed
            .try_reserve_exact(n_exprs)
            .map_err(|_| bad("snapshot expr_packed allocation failed"))?;
        let mut expr_wide = WideStore::new();
        let mut new_cold_binders: Vec<ColdBinder> = Vec::new();
        let mut max_cold_end: usize = 0;
        for (i, e) in parts.expr_hot.into_iter().enumerate() {
            let id = i as u32;
            let uses = parts.expr_uses[i];
            if (uses & expr_uses::HIGH) != 0 {
                expr_wide.high_loose.push((id, e.loose_bvar_range));
            }
            if (e.flags & expr_flags::HAS_FVAR) != 0 {
                expr_wide.fvar_exprs.push(id);
            }
            let raw = match e.tag {
                ExprTag::BVar => PackedExpr::new(packed_tag::BVAR, 0, e.a).raw(),
                ExprTag::Sort => PackedExpr::new(packed_tag::SORT, 0, e.a).raw(),
                ExprTag::Const => {
                    let start = e.b as usize;
                    let end = start + e.c as usize;
                    let lvls = &parts.cold_levels[start..end];
                    if e.a < packed_tag::MAX_28BIT {
                        let b = if lvls.is_empty() {
                            0
                        } else if lvls.len() == 1
                            && (lvls[0].0 & packed_tag::CONST_SINGLETON_BIT) == 0
                        {
                            packed_tag::CONST_SINGLETON_BIT | lvls[0].0
                        } else {
                            let sp = u32::try_from(expr_wide.const_spans.len())
                                .map_err(|_| bad("snapshot const_spans overflow"))?;
                            if sp + 1 >= packed_tag::CONST_SINGLETON_BIT {
                                return Err(bad("snapshot const_spans capacity exceeded"));
                            }
                            expr_wide.const_spans.push((e.b, e.c));
                            max_cold_end = max_cold_end.max(end);
                            sp + 1
                        };
                        PackedExpr::new(packed_tag::CONST, e.a, b).raw()
                    } else {
                        if !lvls.is_empty() {
                            max_cold_end = max_cold_end.max(end);
                        }
                        let ov = expr_wide.overflow.len() as u32;
                        expr_wide.overflow.push(e);
                        PackedExpr::new(packed_tag::WIDE, 0, ov).raw()
                    }
                }
                ExprTag::App => {
                    if e.a < packed_tag::MAX_28BIT {
                        PackedExpr::new(packed_tag::APP, e.a, e.b).raw()
                    } else {
                        let ov = expr_wide.overflow.len() as u32;
                        expr_wide.overflow.push(e);
                        PackedExpr::new(packed_tag::WIDE, 0, ov).raw()
                    }
                }
                ExprTag::Lam | ExprTag::ForallE => {
                    let b = parts.cold_binders[e.c as usize];
                    if e.a < packed_tag::MAX_28BIT {
                        expr_wide.push_binder(id, b, &mut new_cold_binders);
                        let ptag = if e.tag == ExprTag::Lam {
                            packed_tag::LAM
                        } else {
                            packed_tag::PI
                        };
                        PackedExpr::new(ptag, e.a, e.b).raw()
                    } else {
                        let cb = new_cold_binders.len() as u32;
                        new_cold_binders.push(b);
                        let ov = expr_wide.overflow.len() as u32;
                        expr_wide.overflow.push(ExprHot { c: cb, ..e });
                        PackedExpr::new(packed_tag::WIDE, 0, ov).raw()
                    }
                }
                ExprTag::LetE => {
                    let let_idx =
                        expr_wide.push_let(e.a, e.b, (e.flags & expr_flags::NON_DEP_LET) != 0);
                    if let_idx < packed_tag::MAX_28BIT {
                        PackedExpr::new(packed_tag::LET, let_idx, e.c).raw()
                    } else {
                        let ov = expr_wide.overflow.len() as u32;
                        expr_wide.overflow.push(e);
                        PackedExpr::new(packed_tag::WIDE, 0, ov).raw()
                    }
                }
                ExprTag::LitNat => {
                    if e.c == 0 {
                        if e.b == 0 {
                            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_INLINE_U32, e.a).raw()
                        } else {
                            let idx64 = expr_wide.nat64s.len() as u32;
                            expr_wide.nat64s.push(((e.b as u64) << 32) | (e.a as u64));
                            PackedExpr::new(packed_tag::NAT, packed_tag::NAT_TABLE_U64, idx64).raw()
                        }
                    } else {
                        PackedExpr::new(packed_tag::NAT, packed_tag::NAT_COLD_BIG, e.c - 1).raw()
                    }
                }
                ExprTag::LitStr => PackedExpr::new(packed_tag::STR, 0, e.a).raw(),
                ExprTag::LitBytes => PackedExpr::new(packed_tag::BYTES, 0, e.a).raw(),
                ExprTag::MData => {
                    expr_wide.record_mdata(id);
                    PackedExpr::new(packed_tag::MDATA, 0, e.a).raw()
                }
                ExprTag::Proj => {
                    let proj_idx = expr_wide.projs.len() as u32;
                    expr_wide.projs.push((e.a, e.b));
                    if proj_idx < packed_tag::MAX_28BIT {
                        PackedExpr::new(packed_tag::PROJ, proj_idx, e.c).raw()
                    } else {
                        let ov = expr_wide.overflow.len() as u32;
                        expr_wide.overflow.push(e);
                        PackedExpr::new(packed_tag::WIDE, 0, ov).raw()
                    }
                }
                ExprTag::FVar => PackedExpr::new(packed_tag::FVAR, 0, e.a).raw(),
            };
            expr_packed.push(raw);
        }

        // Strip trailing inline-singleton levels appended by `write_sec_cold` without copying.
        if max_cold_end == 0 {
            parts.cold_levels = Vec::new();
        } else {
            parts.cold_levels.truncate(max_cold_end);
            if parts.cold_levels.capacity() > max_cold_end.saturating_mul(2).saturating_add(1024) {
                parts.cold_levels.shrink_to_fit();
            }
        }

        Ok(Self {
            names: parts.names,
            levels: parts.levels,
            expr_packed,
            expr_wide,
            expr_uses: parts.expr_uses,
            cold_binders: new_cold_binders,
            cold_levels: parts.cold_levels,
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

    /// Release `expr_packed`, `expr_wide`, cold binder/level tables, declaration tables, and all
    /// expression lookup tables once expressions and declarations have been lowered into
    /// `OwnedProgram` for one-shot consuming verification.
    pub fn release_expr_hot_and_tables(&mut self) {
        self.drop_expr_intern_tables();
        self.expr_packed = Vec::new();
        self.expr_wide = WideStore::new();
        self.cold_binders = Vec::new();
        self.cold_levels = Vec::new();
        self.decls = Vec::new();
        self.decl_by_name = FxHashMap::default();
        self.inductive_blocks = Vec::new();
        self.ind_v320_flags = FxHashMap::default();
        self.extra_theorems = Vec::new();
    }
}
