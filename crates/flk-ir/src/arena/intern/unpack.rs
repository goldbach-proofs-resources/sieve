//! Unified `ExprStore` decoding, structural equality, rehashing, alpha-equivalence, and accessors.

use super::hash::{
    hash_expr_bytes, hash_expr_const_u32, hash_expr_let, hash_expr_nat_big, hash_expr_nat_u64,
    hash_expr_str, hash_expr_u32_1, hash_expr_u32_2, hash_expr_u32_3,
};
use super::{expr_uses, GlobalArena, MAX_GLOBAL_EXPR_ID};
use crate::src_ir::{
    ExprStore, SrcNode, HIGH_USE, HIGH_USE_HI_OVERFLOW, NAT_COLD_BIG, NAT_INLINE_U32,
    NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_INVALID,
    TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::FxHashSet;

impl GlobalArena {
    /// Fast iterative structural alpha-equivalence within the same `GlobalArena`
    /// (modulo `BinderName`, `BinderInfo`, and `MData`; `NameId` and `LevelId` are already interned).
    pub fn expr_alpha_equiv_same_arena(&self, lhs: ExprId, rhs: ExprId) -> bool {
        let strip = |mut id: ExprId| -> Option<ExprId> {
            let mut hops = 0usize;
            loop {
                if (id.0 as usize) >= self.exprs.nodes.len() {
                    return None;
                }
                if !self.expr_wide.mdata_aliases.is_empty() {
                    if let Some(&(_, canon)) = self.expr_wide.mdata_aliases.get(&id.0) {
                        if (canon as usize) >= self.exprs.nodes.len() {
                            return None;
                        }
                        id = ExprId(canon);
                        hops += 1;
                        if hops > self.exprs.nodes.len() {
                            return None;
                        }
                        continue;
                    }
                }
                return Some(id);
            }
        };
        let (Some(l0), Some(r0)) = (strip(lhs), strip(rhs)) else {
            return false;
        };
        if l0 == r0 {
            return true;
        }
        let mut stack: Vec<(ExprId, ExprId)> = vec![(l0, r0)];
        let mut seen: FxHashSet<(ExprId, ExprId)> = FxHashSet::default();
        while let Some((raw_a, raw_b)) = stack.pop() {
            let (Some(a), Some(b)) = (strip(raw_a), strip(raw_b)) else {
                return false;
            };
            if a == b || !seen.insert((a, b)) {
                continue;
            }
            let (Some(&na), Some(&nb)) = (
                self.exprs.nodes.get(a.0 as usize),
                self.exprs.nodes.get(b.0 as usize),
            ) else {
                return false;
            };
            if na.tag() != nb.tag() {
                return false;
            }
            match na.tag() {
                TAG_BVAR | TAG_SORT | TAG_FVAR => {
                    if na.b() != nb.b() {
                        return false;
                    }
                }
                TAG_CONST => {
                    let (Some(la), Some(lb)) = (
                        self.exprs.lists.try_get(na.b()),
                        self.exprs.lists.try_get(nb.b()),
                    ) else {
                        return false;
                    };
                    if na.a() != nb.a() || la != lb {
                        return false;
                    }
                }
                TAG_APP | TAG_LAM | TAG_PI => {
                    stack.push((ExprId(na.b()), ExprId(nb.b())));
                    stack.push((ExprId(na.a()), ExprId(nb.a())));
                }
                TAG_LET => {
                    if self.expr_wide.let_is_non_dep(na.a())
                        != self.expr_wide.let_is_non_dep(nb.a())
                    {
                        return false;
                    }
                    let (Some(&(ta, va)), Some(&(tb, vb))) = (
                        self.exprs.lets.get(na.a() as usize),
                        self.exprs.lets.get(nb.a() as usize),
                    ) else {
                        return false;
                    };
                    stack.push((ExprId(na.b()), ExprId(nb.b())));
                    stack.push((ExprId(va), ExprId(vb)));
                    stack.push((ExprId(ta), ExprId(tb)));
                }
                TAG_NAT => match (na.a(), nb.a()) {
                    (NAT_INLINE_U32, NAT_INLINE_U32) => {
                        if na.b() != nb.b() {
                            return false;
                        }
                    }
                    (NAT_TABLE_U64, NAT_TABLE_U64) => {
                        if self.exprs.nat64s.get(na.b() as usize)
                            != self.exprs.nat64s.get(nb.b() as usize)
                        {
                            return false;
                        }
                    }
                    (NAT_INLINE_U32, NAT_TABLE_U64) => {
                        if self.exprs.nat64s.get(nb.b() as usize).copied()
                            != Some(u64::from(na.b()))
                        {
                            return false;
                        }
                    }
                    (NAT_TABLE_U64, NAT_INLINE_U32) => {
                        if self.exprs.nat64s.get(na.b() as usize).copied()
                            != Some(u64::from(nb.b()))
                        {
                            return false;
                        }
                    }
                    (NAT_COLD_BIG, NAT_COLD_BIG) => {
                        let (Some(la), Some(lb)) = (
                            self.cold_bignats.get(na.b() as usize),
                            self.cold_bignats.get(nb.b() as usize),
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
                        self.cold_strings.get(na.b() as usize),
                        self.cold_strings.get(nb.b() as usize),
                    ) else {
                        return false;
                    };
                    if sa != sb {
                        return false;
                    }
                }
                TAG_BYTES => {
                    let (Some(ba), Some(bb)) = (
                        self.cold_bytes.get(na.b() as usize),
                        self.cold_bytes.get(nb.b() as usize),
                    ) else {
                        return false;
                    };
                    if ba != bb {
                        return false;
                    }
                }
                TAG_PROJ => {
                    let (Some(&pa), Some(&pb)) = (
                        self.exprs.projs.get(na.a() as usize),
                        self.exprs.projs.get(nb.a() as usize),
                    ) else {
                        return false;
                    };
                    if pa != pb {
                        return false;
                    }
                    stack.push((ExprId(na.b()), ExprId(nb.b())));
                }
                _ => return false,
            }
        }
        true
    }

    #[inline]
    pub(super) fn loose_bvar_range_fast(exprs: &ExprStore, expr_wide: &WideStore, id: u32) -> u16 {
        let Some(&node) = exprs.nodes.get(id as usize) else {
            return 0;
        };
        let u = node.uses;
        if (u & crate::src_ir::BVAR_MASK) == 0 {
            return 0;
        }
        if (u & HIGH_USE) == 0 {
            let low = u & crate::src_ir::LOW_USE_MASK;
            return (u32::BITS - low.leading_zeros()) as u16;
        }
        let hi = exprs.uses_hi.get(id);
        if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
            if hi == 0 {
                let low = u & crate::src_ir::LOW_USE_MASK;
                if low == 0 {
                    0
                } else {
                    (u32::BITS - low.leading_zeros()) as u16
                }
            } else {
                (30 + (u32::BITS - hi.leading_zeros())) as u16
            }
        } else if let Some(cached) = expr_wide.find_overflow_loose(id) {
            cached
        } else {
            exprs.loose_bvar_range(id)
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn record_overflow_loose(exprs: &ExprStore, expr_wide: &mut WideStore, id: u32) {
        #[inline(always)]
        fn dec_u16(r: u16) -> u16 {
            if r == 0 || r == u16::MAX {
                r
            } else {
                r - 1
            }
        }
        let node = exprs.nodes[id as usize];
        let loose = if !expr_wide.mdata_aliases.is_empty() {
            if let Some(&(_, canon)) = expr_wide.mdata_aliases.get(&id) {
                Self::loose_bvar_range_fast(exprs, expr_wide, canon)
            } else {
                match node.tag() {
                    TAG_BVAR => node.b().saturating_add(1).min(u16::MAX as u32) as u16,
                    TAG_APP => Self::loose_bvar_range_fast(exprs, expr_wide, node.a())
                        .max(Self::loose_bvar_range_fast(exprs, expr_wide, node.b())),
                    TAG_LAM | TAG_PI => {
                        Self::loose_bvar_range_fast(exprs, expr_wide, node.a()).max(dec_u16(
                            Self::loose_bvar_range_fast(exprs, expr_wide, node.b()),
                        ))
                    }
                    TAG_LET => {
                        let (ty, val) = exprs.lets[node.a() as usize];
                        Self::loose_bvar_range_fast(exprs, expr_wide, ty)
                            .max(Self::loose_bvar_range_fast(exprs, expr_wide, val))
                            .max(dec_u16(Self::loose_bvar_range_fast(
                                exprs,
                                expr_wide,
                                node.b(),
                            )))
                    }
                    TAG_PROJ => Self::loose_bvar_range_fast(exprs, expr_wide, node.b()),
                    _ => 0,
                }
            }
        } else {
            match node.tag() {
                TAG_BVAR => node.b().saturating_add(1).min(u16::MAX as u32) as u16,
                TAG_APP => Self::loose_bvar_range_fast(exprs, expr_wide, node.a())
                    .max(Self::loose_bvar_range_fast(exprs, expr_wide, node.b())),
                TAG_LAM | TAG_PI => Self::loose_bvar_range_fast(exprs, expr_wide, node.a()).max(
                    dec_u16(Self::loose_bvar_range_fast(exprs, expr_wide, node.b())),
                ),
                TAG_LET => {
                    let (ty, val) = exprs.lets[node.a() as usize];
                    Self::loose_bvar_range_fast(exprs, expr_wide, ty)
                        .max(Self::loose_bvar_range_fast(exprs, expr_wide, val))
                        .max(dec_u16(Self::loose_bvar_range_fast(
                            exprs,
                            expr_wide,
                            node.b(),
                        )))
                }
                TAG_PROJ => Self::loose_bvar_range_fast(exprs, expr_wide, node.b()),
                _ => 0,
            }
        };
        expr_wide.overflow_loose.push((id, loose));
    }

    #[inline]
    fn unpack_node_at(exprs: &ExprStore, expr_wide: &WideStore, idx: usize) -> Option<ExprHot> {
        let id = idx as u32;
        if !expr_wide.tampered.is_empty() {
            if let Some(&hot) = expr_wide.tampered.get(&id) {
                return Some(hot);
            }
        }
        let &node = exprs.nodes.get(idx)?;
        let mut flags = if (node.uses & OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        if expr_wide.has_fvar(id) {
            flags |= expr_flags::HAS_FVAR;
        }
        let loose_bvar_range = Self::loose_bvar_range_fast(exprs, expr_wide, id);
        if !expr_wide.mdata_aliases.is_empty() {
            if let Some(&(raw_inner, _)) = expr_wide.mdata_aliases.get(&id) {
                return Some(ExprHot {
                    tag: ExprTag::MData,
                    flags,
                    loose_bvar_range,
                    a: raw_inner,
                    b: 0,
                    c: 0,
                });
            }
        }
        let hot = match node.tag() {
            TAG_BVAR => ExprHot {
                tag: ExprTag::BVar,
                flags,
                loose_bvar_range,
                a: node.b(),
                b: 0,
                c: 0,
            },
            TAG_SORT => ExprHot {
                tag: ExprTag::Sort,
                flags,
                loose_bvar_range,
                a: node.b(),
                b: 0,
                c: 0,
            },
            TAG_CONST => {
                let lvls = exprs.lists.try_get(node.b())?;
                ExprHot {
                    tag: ExprTag::Const,
                    flags,
                    loose_bvar_range,
                    a: node.a(),
                    b: node.b(),
                    c: lvls.len() as u32,
                }
            }
            TAG_APP => ExprHot {
                tag: ExprTag::App,
                flags,
                loose_bvar_range,
                a: node.a(),
                b: node.b(),
                c: 0,
            },
            TAG_LAM => ExprHot {
                tag: ExprTag::Lam,
                flags,
                loose_bvar_range,
                a: node.a(),
                b: node.b(),
                c: expr_wide.find_binder_index(id).unwrap_or(0),
            },
            TAG_PI => ExprHot {
                tag: ExprTag::ForallE,
                flags,
                loose_bvar_range,
                a: node.a(),
                b: node.b(),
                c: expr_wide.find_binder_index(id).unwrap_or(0),
            },
            TAG_LET => {
                let let_idx = node.a();
                let &(ty, val) = exprs.lets.get(let_idx as usize)?;
                if expr_wide.let_is_non_dep(let_idx) {
                    flags |= expr_flags::NON_DEP_LET;
                }
                ExprHot {
                    tag: ExprTag::LetE,
                    flags,
                    loose_bvar_range,
                    a: ty,
                    b: val,
                    c: node.b(),
                }
            }
            TAG_NAT => match node.a() {
                NAT_INLINE_U32 => ExprHot {
                    tag: ExprTag::LitNat,
                    flags,
                    loose_bvar_range,
                    a: node.b(),
                    b: 0,
                    c: 0,
                },
                NAT_TABLE_U64 => {
                    let v = *exprs.nat64s.get(node.b() as usize)?;
                    ExprHot {
                        tag: ExprTag::LitNat,
                        flags,
                        loose_bvar_range,
                        a: v as u32,
                        b: (v >> 32) as u32,
                        c: 0,
                    }
                }
                NAT_COLD_BIG => ExprHot {
                    tag: ExprTag::LitNat,
                    flags,
                    loose_bvar_range,
                    a: 0,
                    b: 0,
                    c: node.b().checked_add(1)?,
                },
                _ => return None,
            },
            TAG_STR => ExprHot {
                tag: ExprTag::LitStr,
                flags,
                loose_bvar_range,
                a: node.b(),
                b: 0,
                c: 0,
            },
            TAG_BYTES => ExprHot {
                tag: ExprTag::LitBytes,
                flags,
                loose_bvar_range,
                a: node.b(),
                b: 0,
                c: 0,
            },
            TAG_PROJ => {
                let &(sname, fidx) = exprs.projs.get(node.a() as usize)?;
                ExprHot {
                    tag: ExprTag::Proj,
                    flags,
                    loose_bvar_range,
                    a: sname,
                    b: fidx,
                    c: node.b(),
                }
            }
            TAG_FVAR => ExprHot {
                tag: ExprTag::FVar,
                flags: flags | expr_flags::HAS_FVAR,
                loose_bvar_range,
                a: node.b(),
                b: 0,
                c: 0,
            },
            _ => return None,
        };
        Some(hot)
    }

    #[inline]
    pub(super) fn rehash_expr_slot(
        exprs: &ExprStore,
        expr_wide: &WideStore,
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        cold_bytes: &[Box<[u8]>],
        slot: u32,
    ) -> u64 {
        if !expr_wide.mdata_aliases.is_empty() {
            if let Some(&(raw_inner, _)) = expr_wide.mdata_aliases.get(&slot) {
                return hash_expr_u32_1(ExprTag::MData, raw_inner);
            }
        }
        let n = exprs.nodes[slot as usize];
        match n.tag() {
            TAG_BVAR => hash_expr_u32_1(ExprTag::BVar, n.b()),
            TAG_SORT => hash_expr_u32_1(ExprTag::Sort, n.b()),
            TAG_CONST => hash_expr_const_u32(NameId(n.a()), exprs.lists.get(n.b())),
            TAG_APP => hash_expr_u32_2(ExprTag::App, n.a(), n.b()),
            TAG_LAM => hash_expr_u32_2(ExprTag::Lam, n.a(), n.b()),
            TAG_PI => hash_expr_u32_2(ExprTag::ForallE, n.a(), n.b()),
            TAG_LET => {
                let (ty, val) = exprs.lets[n.a() as usize];
                hash_expr_let(
                    ExprId(ty),
                    ExprId(val),
                    ExprId(n.b()),
                    expr_wide.let_is_non_dep(n.a()),
                )
            }
            TAG_NAT => match n.a() {
                NAT_INLINE_U32 => hash_expr_nat_u64(u64::from(n.b())),
                NAT_TABLE_U64 => hash_expr_nat_u64(exprs.nat64s[n.b() as usize]),
                NAT_COLD_BIG => hash_expr_nat_big(&cold_bignats[n.b() as usize]),
                _ => 0,
            },
            TAG_STR => hash_expr_str(&cold_strings[n.b() as usize]),
            TAG_BYTES => hash_expr_bytes(&cold_bytes[n.b() as usize]),
            TAG_PROJ => {
                let (sname, fidx) = exprs.projs[n.a() as usize];
                hash_expr_u32_3(ExprTag::Proj, sname, fidx, n.b())
            }
            TAG_FVAR => hash_expr_u32_1(ExprTag::FVar, n.b()),
            _ => 0,
        }
    }

    #[inline]
    pub(super) fn push_new_node_at(
        &mut self,
        empty_idx: usize,
        hash: u64,
        node: SrcNode,
        hi: u32,
        has_fvar: bool,
    ) -> ExprId {
        assert!(
            self.exprs.nodes.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^28)"
        );
        let id = self.exprs.nodes.len() as u32;
        self.exprs.nodes.push(node);
        if hi != 0 {
            self.exprs.uses_hi.set(id, hi);
            if (hi & HIGH_USE_HI_OVERFLOW) != 0 {
                Self::record_overflow_loose(&self.exprs, &mut self.expr_wide, id);
            }
        }
        if has_fvar {
            self.expr_wide.fvar_exprs.push(id);
        }
        let exprs = &self.exprs;
        let expr_wide = &self.expr_wide;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        let cold_bytes = &self.cold_bytes;
        self.expr_table
            .insert_at_or_grow(empty_idx, hash, id, |slot| {
                Self::rehash_expr_slot(
                    exprs,
                    expr_wide,
                    cold_bignats,
                    cold_strings,
                    cold_bytes,
                    slot,
                )
            });
        ExprId(id)
    }

    #[inline]
    fn expr_slots_struct_eq(
        exprs: &ExprStore,
        expr_wide: &WideStore,
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        cold_bytes: &[Box<[u8]>],
        s1: u32,
        s2: u32,
    ) -> bool {
        if !expr_wide.mdata_aliases.is_empty() {
            match (
                expr_wide.mdata_aliases.get(&s1),
                expr_wide.mdata_aliases.get(&s2),
            ) {
                (Some(&(i1, _)), Some(&(i2, _))) => return i1 == i2,
                (Some(_), None) | (None, Some(_)) => return false,
                (None, None) => {}
            }
        }
        let n1 = exprs.nodes[s1 as usize];
        let n2 = exprs.nodes[s2 as usize];
        if n1.tag() != n2.tag() {
            return false;
        }
        match n1.tag() {
            TAG_BVAR | TAG_SORT | TAG_FVAR => n1.b() == n2.b(),
            TAG_APP | TAG_LAM | TAG_PI => n1.a_tag == n2.a_tag && n1.b == n2.b,
            TAG_CONST => n1.a() == n2.a() && exprs.lists.get(n1.b()) == exprs.lists.get(n2.b()),
            TAG_LET => {
                n1.b() == n2.b()
                    && exprs.lets[n1.a() as usize] == exprs.lets[n2.a() as usize]
                    && expr_wide.let_is_non_dep(n1.a()) == expr_wide.let_is_non_dep(n2.a())
            }
            TAG_NAT => {
                if n1.a() != n2.a() {
                    return false;
                }
                match n1.a() {
                    NAT_INLINE_U32 => n1.b() == n2.b(),
                    NAT_TABLE_U64 => exprs.nat64s[n1.b() as usize] == exprs.nat64s[n2.b() as usize],
                    NAT_COLD_BIG => cold_bignats[n1.b() as usize] == cold_bignats[n2.b() as usize],
                    _ => false,
                }
            }
            TAG_STR => cold_strings[n1.b() as usize] == cold_strings[n2.b() as usize],
            TAG_BYTES => cold_bytes[n1.b() as usize] == cold_bytes[n2.b() as usize],
            TAG_PROJ => {
                n1.b() == n2.b() && exprs.projs[n1.a() as usize] == exprs.projs[n2.a() as usize]
            }
            _ => false,
        }
    }

    #[cold]
    pub(super) fn ensure_expr_table_indexed(&mut self) {
        if !self.has_uninterned_exprs {
            return;
        }
        let exprs = &self.exprs;
        let expr_wide = &self.expr_wide;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        let cold_bytes = &self.cold_bytes;
        for id in 0..exprs.nodes.len() {
            if self
                .adjacent_pairs
                .get(id / 64)
                .is_some_and(|w| w & (1 << (id % 64)) != 0)
            {
                continue;
            }
            let slot_id = id as u32;
            let h = Self::rehash_expr_slot(
                exprs,
                expr_wide,
                cold_bignats,
                cold_strings,
                cold_bytes,
                slot_id,
            );
            if let Err(empty_idx) = self.expr_table.find_or_slot(h, |existing| {
                Self::expr_slots_struct_eq(
                    exprs,
                    expr_wide,
                    cold_bignats,
                    cold_strings,
                    cold_bytes,
                    existing,
                    slot_id,
                )
            }) {
                self.expr_table
                    .insert_at_or_grow(empty_idx, h, slot_id, |slot| {
                        Self::rehash_expr_slot(
                            exprs,
                            expr_wide,
                            cold_bignats,
                            cold_strings,
                            cold_bytes,
                            slot,
                        )
                    });
            }
        }
        self.has_uninterned_exprs = false;
    }

    #[inline]
    pub(super) fn mark_adjacent_if_next(&mut self, left: ExprId, right: ExprId, id: ExprId) {
        let next = left.0.max(right.0) as usize + 1;
        let idx = id.0 as usize;
        if next == idx {
            let word = idx / 64;
            if word >= self.adjacent_pairs.len() {
                self.adjacent_pairs.resize(word + 1, 0);
            }
            self.adjacent_pairs[word] |= 1u64 << (idx % 64);
        }
    }

    /// Push a forged 16-byte `ExprHot` slot for soundness/tamper unit tests without normalizing.
    #[doc(hidden)]
    pub fn push_forged_expr_hot(&mut self, hot: ExprHot, uses: u16) -> ExprId {
        assert!(
            self.exprs.nodes.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^28)"
        );
        let id = self.exprs.nodes.len() as u32;
        if hot.tag == ExprTag::MData {
            self.expr_wide.record_mdata(id);
            self.expr_wide.mdata_aliases.insert(id, (hot.a, u32::MAX));
        }
        if (hot.flags & expr_flags::HAS_FVAR) != 0 {
            self.expr_wide.fvar_exprs.push(id);
        }
        let open_bit = if (uses & expr_uses::OPEN_LEVELS) != 0
            || (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0
        {
            OPEN_LEVELS
        } else {
            0
        };
        let node = match hot.tag {
            ExprTag::App => SrcNode::new(TAG_APP, hot.a, hot.b, open_bit),
            ExprTag::Lam => SrcNode::new(TAG_LAM, hot.a, hot.b, open_bit),
            ExprTag::ForallE => SrcNode::new(TAG_PI, hot.a, hot.b, open_bit),
            ExprTag::Sort => SrcNode::new(TAG_SORT, 0, hot.a, open_bit),
            ExprTag::BVar => SrcNode::new(TAG_BVAR, 0, hot.a, open_bit),
            ExprTag::FVar => SrcNode::new(TAG_FVAR, 0, hot.a, open_bit),
            ExprTag::Const
            | ExprTag::LetE
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::Proj
            | ExprTag::MData
            | ExprTag::LitBytes => SrcNode::new(TAG_INVALID, 0, hot.a, open_bit),
        };
        self.exprs.nodes.push(node);
        if (uses & expr_uses::HIGH) != 0 || hot.loose_bvar_range == u16::MAX {
            self.exprs.nodes[id as usize].uses |= HIGH_USE;
            self.exprs.uses_hi.set(id, HIGH_USE_HI_OVERFLOW);
        }
        self.expr_wide.tampered.insert(id, hot);
        self.has_uninterned_exprs = true;
        ExprId(id)
    }

    /// Apply an arbitrary in-place `ExprHot` override for snapshot corruption and redteam tests.
    #[doc(hidden)]
    pub fn tamper_expr_for_test(&mut self, id: ExprId, f: impl FnOnce(&mut ExprHot)) {
        let mut hot = self.get_expr(id);
        if matches!(hot.tag, ExprTag::Lam | ExprTag::ForallE) {
            let b = self.get_expr_binder(id).unwrap_or(ColdBinder {
                name: NameId::ANONYMOUS,
                info: BinderInfo::Default,
            });
            let cb = self.cold_binders.len() as u32;
            self.cold_binders.push(b);
            hot.c = cb;
        }
        f(&mut hot);
        if hot.tag == ExprTag::MData {
            self.expr_wide.record_mdata(id.0);
        }
        if hot.loose_bvar_range == u16::MAX {
            self.exprs.nodes[id.0 as usize].uses |= HIGH_USE;
            self.exprs.uses_hi.set(id.0, HIGH_USE_HI_OVERFLOW);
        }
        self.expr_wide.tampered.insert(id.0, hot);
    }

    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        self.exprs.shrink_excess_capacity();
        self.expr_wide.shrink_excess_capacity();
        shrink_vec(&mut self.cold_binders);
        self.names.shrink_excess_capacity();
        shrink_vec(&mut self.levels);
        shrink_vec(&mut self.level_has_param);
        shrink_vec(&mut self.decls);
        let map_slack = (self.decl_by_name.len() / 8).max(1024);
        if self.decl_by_name.capacity() > self.decl_by_name.len().saturating_add(map_slack) {
            self.decl_by_name.shrink_to_fit();
        }
    }

    pub fn finalize_readonly(&mut self) {
        self.level_table.drop_storage();
        self.exprs.lists.freeze();
    }

    pub fn drop_expr_intern_tables(&mut self) {
        self.expr_table.drop_storage();
        self.adjacent_pairs = Vec::new();
    }

    /// Legacy 16-bit `expr_uses::*` bitmask computed from `SrcNode.uses` (for `FLKSNAP v2` codec).
    #[inline(always)]
    pub fn get_expr_uses(&self, id: ExprId) -> u16 {
        if (id.0 as usize) < self.exprs.nodes.len() {
            self.exprs.legacy_uses_u16(id.0)
        } else {
            expr_uses::UNKNOWN
        }
    }

    // -------------------------------------------------------------------------
    // Fast Hot/Cold Expression Query Methods
    // -------------------------------------------------------------------------

    #[inline]
    pub fn get_expr(&self, id: ExprId) -> ExprHot {
        Self::unpack_node_at(&self.exprs, &self.expr_wide, id.0 as usize)
            .expect("get_expr called on invalid or out-of-bounds ExprId")
    }

    #[inline]
    pub fn try_get_expr(&self, id: ExprId) -> Option<ExprHot> {
        Self::unpack_node_at(&self.exprs, &self.expr_wide, id.0 as usize)
    }

    #[inline]
    pub fn get_const_levels(&self, id: ExprId) -> ConstLevels<'_> {
        let node = self.exprs.nodes[id.0 as usize];
        debug_assert_eq!(node.tag(), TAG_CONST);
        ConstLevels::from_u32_slice(self.exprs.lists.get(node.b()))
    }

    #[inline]
    pub fn get_binder(&self, binder_idx: u32) -> ColdBinder {
        self.expr_wide.binder_at(binder_idx, &self.cold_binders)
    }

    #[inline]
    pub fn num_binders(&self) -> usize {
        self.expr_wide.binder_entries.len()
    }

    #[inline]
    pub fn get_expr_binder(&self, id: ExprId) -> Option<ColdBinder> {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                if matches!(hot.tag, ExprTag::Lam | ExprTag::ForallE) {
                    return self.cold_binders.get(hot.c as usize).copied();
                }
                return None;
            }
        }
        let &node = self.exprs.nodes.get(id.0 as usize)?;
        match node.tag() {
            TAG_LAM | TAG_PI => self.expr_wide.find_binder(id.0, &self.cold_binders),
            _ => None,
        }
    }

    #[inline]
    pub fn get_lit_nat_u64(&self, id: ExprId) -> Option<u64> {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                return (hot.tag == ExprTag::LitNat && hot.c == 0)
                    .then_some(((hot.b as u64) << 32) | (hot.a as u64));
            }
        }
        let n = self.exprs.nodes[id.0 as usize];
        if n.tag() != TAG_NAT {
            return None;
        }
        match n.a() {
            NAT_INLINE_U32 => Some(u64::from(n.b())),
            NAT_TABLE_U64 => Some(self.exprs.nat64s[n.b() as usize]),
            _ => None,
        }
    }

    #[inline]
    pub fn get_lit_bignat(&self, id: ExprId) -> Option<&BigUint> {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                return (hot.tag == ExprTag::LitNat && hot.c != 0)
                    .then(|| &self.cold_bignats[(hot.c - 1) as usize]);
            }
        }
        let n = self.exprs.nodes[id.0 as usize];
        (n.tag() == TAG_NAT && n.a() == NAT_COLD_BIG).then(|| &self.cold_bignats[n.b() as usize])
    }

    #[inline]
    pub fn get_lit_str(&self, id: ExprId) -> &str {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                debug_assert_eq!(hot.tag, ExprTag::LitStr);
                return &self.cold_strings[hot.a as usize];
            }
        }
        let n = self.exprs.nodes[id.0 as usize];
        debug_assert_eq!(n.tag(), TAG_STR);
        &self.cold_strings[n.b() as usize]
    }

    #[inline]
    pub fn get_lit_bytes(&self, id: ExprId) -> &[u8] {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                debug_assert_eq!(hot.tag, ExprTag::LitBytes);
                return &self.cold_bytes[hot.a as usize];
            }
        }
        let n = self.exprs.nodes[id.0 as usize];
        debug_assert_eq!(n.tag(), TAG_BYTES);
        &self.cold_bytes[n.b() as usize]
    }

    #[inline]
    pub fn set_ind_v320_flags(&mut self, name: NameId, flags: u8) {
        if flags != 0 {
            self.ind_v320_flags.insert(name, flags);
        }
    }

    #[inline]
    pub fn ind_v320_flags(&self, name: NameId) -> u8 {
        self.ind_v320_flags.get(&name).copied().unwrap_or(0)
    }

    #[inline]
    pub fn expr_has_fvar(&self, id: ExprId) -> bool {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                return (hot.flags & expr_flags::HAS_FVAR) != 0;
            }
        }
        self.expr_wide.has_fvar(id.0)
    }

    #[inline]
    pub fn expr_has_level_param(&self, id: ExprId) -> bool {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                return (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0;
            }
        }
        (self.exprs.nodes[id.0 as usize].uses & OPEN_LEVELS) != 0
    }

    #[inline]
    pub fn expr_is_closed(&self, id: ExprId) -> bool {
        self.loose_bvar_range(id) == 0
    }

    #[inline]
    pub fn loose_bvar_range(&self, id: ExprId) -> u16 {
        if !self.expr_wide.tampered.is_empty() {
            if let Some(&hot) = self.expr_wide.tampered.get(&id.0) {
                return hot.loose_bvar_range;
            }
        }
        Self::loose_bvar_range_fast(&self.exprs, &self.expr_wide, id.0)
    }
}
