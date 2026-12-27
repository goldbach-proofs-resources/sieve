//! Packed expression decoding, structural equality, rehashing, alpha-equivalence, and accessors.

use super::hash::{
    hash_expr_bytes, hash_expr_const, hash_expr_let, hash_expr_nat_big, hash_expr_nat_u64,
    hash_expr_str, hash_expr_u32_1, hash_expr_u32_2, hash_expr_u32_3,
};
use super::{expr_uses, GlobalArena, MAX_GLOBAL_EXPR_ID};
use crate::types::*;
use num_bigint::BigUint;
use rustc_hash::FxHashSet;

impl GlobalArena {
    /// Fast iterative structural alpha-equivalence within the same `GlobalArena`
    /// (modulo `BinderName`, `BinderInfo`, and `MData`; `NameId` and `LevelId` are already interned).
    /// Bounds-checked against malformed/unvalidated `PackedExpr` and `WideStore` payloads.
    pub fn expr_alpha_equiv_same_arena(&self, lhs: ExprId, rhs: ExprId) -> bool {
        let strip = |mut id: ExprId| -> Option<ExprId> {
            let mut hops = 0usize;
            loop {
                let raw = *self.expr_packed.get(id.0 as usize)?;
                let p = PackedExpr::from_raw(raw);
                if p.tag() == packed_tag::MDATA {
                    id = ExprId(p.b());
                } else if p.tag() == packed_tag::WIDE {
                    let e = *self.expr_wide.overflow.get(p.b() as usize)?;
                    if e.tag != ExprTag::MData {
                        return Some(id);
                    }
                    id = ExprId(e.a);
                } else {
                    return Some(id);
                }
                hops += 1;
                if hops > self.expr_packed.len() {
                    return None;
                }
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
            let (Some(ea), Some(eb)) = (
                Self::try_unpack_expr_at(
                    &self.expr_packed,
                    &self.expr_uses,
                    &self.expr_wide,
                    a.0 as usize,
                ),
                Self::try_unpack_expr_at(
                    &self.expr_packed,
                    &self.expr_uses,
                    &self.expr_wide,
                    b.0 as usize,
                ),
            ) else {
                return false;
            };
            if ea.tag != eb.tag {
                return false;
            }
            match ea.tag {
                ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {
                    if ea.a != eb.a {
                        return false;
                    }
                }
                ExprTag::Const => {
                    let (Some(la), Some(lb)) = (
                        Self::try_const_levels_of_packed(
                            PackedExpr::from_raw(self.expr_packed[a.0 as usize]),
                            &self.expr_wide,
                            &self.cold_levels,
                        ),
                        Self::try_const_levels_of_packed(
                            PackedExpr::from_raw(self.expr_packed[b.0 as usize]),
                            &self.expr_wide,
                            &self.cold_levels,
                        ),
                    ) else {
                        return false;
                    };
                    if ea.a != eb.a || la != lb {
                        return false;
                    }
                }
                ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                    stack.push((ExprId(ea.b), ExprId(eb.b)));
                    stack.push((ExprId(ea.a), ExprId(eb.a)));
                }
                ExprTag::LetE => {
                    if (ea.flags & expr_flags::NON_DEP_LET) != (eb.flags & expr_flags::NON_DEP_LET)
                    {
                        return false;
                    }
                    stack.push((ExprId(ea.c), ExprId(eb.c)));
                    stack.push((ExprId(ea.b), ExprId(eb.b)));
                    stack.push((ExprId(ea.a), ExprId(eb.a)));
                }
                ExprTag::LitNat => {
                    if ea.c == 0 && eb.c == 0 {
                        if ea.a != eb.a || ea.b != eb.b {
                            return false;
                        }
                    } else if ea.c != 0 && eb.c != 0 {
                        let Some(la) = self.cold_bignats.get((ea.c - 1) as usize) else {
                            return false;
                        };
                        let Some(lb) = self.cold_bignats.get((eb.c - 1) as usize) else {
                            return false;
                        };
                        if la != lb {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
                ExprTag::LitStr => {
                    let Some(sa) = self.cold_strings.get(ea.a as usize) else {
                        return false;
                    };
                    let Some(sb) = self.cold_strings.get(eb.a as usize) else {
                        return false;
                    };
                    if sa != sb {
                        return false;
                    }
                }
                ExprTag::LitBytes => {
                    let Some(ba) = self.cold_bytes.get(ea.a as usize) else {
                        return false;
                    };
                    let Some(bb) = self.cold_bytes.get(eb.a as usize) else {
                        return false;
                    };
                    if ba != bb {
                        return false;
                    }
                }
                ExprTag::Proj => {
                    if ea.a != eb.a || ea.b != eb.b {
                        return false;
                    }
                    stack.push((ExprId(ea.c), ExprId(eb.c)));
                }
                ExprTag::MData => return false,
            }
        }
        true
    }

    #[inline]
    pub(super) fn try_const_levels_of_packed<'a>(
        p: PackedExpr,
        wide: &'a WideStore,
        cold_levels: &'a [LevelId],
    ) -> Option<ConstLevels<'a>> {
        match p.tag() {
            packed_tag::CONST => {
                let b = p.b();
                if b == 0 {
                    Some(ConstLevels::Empty)
                } else if (b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                    Some(ConstLevels::Single([LevelId(
                        b & !packed_tag::CONST_SINGLETON_BIT,
                    )]))
                } else {
                    let &(start, len) = wide.const_spans.get((b - 1) as usize)?;
                    let start = start as usize;
                    let end = start.checked_add(len as usize)?;
                    Some(ConstLevels::Slice(cold_levels.get(start..end)?))
                }
            }
            packed_tag::WIDE => {
                let hot = *wide.overflow.get(p.b() as usize)?;
                if hot.tag != ExprTag::Const {
                    return None;
                }
                let start = hot.b as usize;
                let end = start.checked_add(hot.c as usize)?;
                Some(ConstLevels::Slice(cold_levels.get(start..end)?))
            }
            _ => None,
        }
    }

    #[inline]
    fn unpack_expr_with(
        expr_packed: &[u64],
        expr_uses: &[u16],
        expr_wide: &WideStore,
        idx: usize,
        fallback_uses: u16,
        zero_unknown_nat: bool,
    ) -> Option<ExprHot> {
        let p = PackedExpr::from_raw(*expr_packed.get(idx)?);
        if p.tag() == packed_tag::WIDE {
            return expr_wide.overflow.get(p.b() as usize).copied();
        }
        let id = idx as u32;
        let uses = expr_uses.get(idx).copied().unwrap_or(fallback_uses);
        let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        if expr_wide.has_fvar(id) {
            flags |= expr_flags::HAS_FVAR;
        }
        let loose_bvar_range = if (uses & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(uses)
        } else {
            expr_wide.find_high_loose(id).unwrap_or(u16::MAX)
        };
        let hot = match p.tag() {
            packed_tag::BVAR => ExprHot {
                tag: ExprTag::BVar,
                flags,
                loose_bvar_range,
                a: p.b(),
                b: 0,
                c: 0,
            },
            packed_tag::SORT => ExprHot {
                tag: ExprTag::Sort,
                flags,
                loose_bvar_range,
                a: p.b(),
                b: 0,
                c: 0,
            },
            packed_tag::CONST => {
                let raw_b = p.b();
                let (b, c) = if raw_b == 0 {
                    (0, 0)
                } else if (raw_b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                    (raw_b, 1)
                } else {
                    *expr_wide.const_spans.get((raw_b - 1) as usize)?
                };
                ExprHot {
                    tag: ExprTag::Const,
                    flags,
                    loose_bvar_range,
                    a: p.a(),
                    b,
                    c,
                }
            }
            packed_tag::APP => ExprHot {
                tag: ExprTag::App,
                flags,
                loose_bvar_range,
                a: p.a(),
                b: p.b(),
                c: 0,
            },
            packed_tag::LAM => ExprHot {
                tag: ExprTag::Lam,
                flags,
                loose_bvar_range,
                a: p.a(),
                b: p.b(),
                c: expr_wide.find_binder_index(id).unwrap_or(0),
            },
            packed_tag::PI => ExprHot {
                tag: ExprTag::ForallE,
                flags,
                loose_bvar_range,
                a: p.a(),
                b: p.b(),
                c: expr_wide.find_binder_index(id).unwrap_or(0),
            },
            packed_tag::LET => {
                let let_idx = p.a();
                let &(ty, val) = expr_wide.lets.get(let_idx as usize)?;
                if expr_wide.let_is_non_dep(let_idx) {
                    flags |= expr_flags::NON_DEP_LET;
                }
                ExprHot {
                    tag: ExprTag::LetE,
                    flags,
                    loose_bvar_range,
                    a: ty,
                    b: val,
                    c: p.b(),
                }
            }
            packed_tag::NAT => match p.a() {
                packed_tag::NAT_INLINE_U32 => ExprHot {
                    tag: ExprTag::LitNat,
                    flags,
                    loose_bvar_range,
                    a: p.b(),
                    b: 0,
                    c: 0,
                },
                packed_tag::NAT_TABLE_U64 => {
                    let v = *expr_wide.nat64s.get(p.b() as usize)?;
                    ExprHot {
                        tag: ExprTag::LitNat,
                        flags,
                        loose_bvar_range,
                        a: v as u32,
                        b: (v >> 32) as u32,
                        c: 0,
                    }
                }
                packed_tag::NAT_COLD_BIG => ExprHot {
                    tag: ExprTag::LitNat,
                    flags,
                    loose_bvar_range,
                    a: 0,
                    b: 0,
                    c: p.b().checked_add(1)?,
                },
                _ if zero_unknown_nat => ExprHot {
                    tag: ExprTag::LitNat,
                    flags,
                    loose_bvar_range,
                    a: 0,
                    b: 0,
                    c: 0,
                },
                _ => return None,
            },
            packed_tag::STR => ExprHot {
                tag: ExprTag::LitStr,
                flags,
                loose_bvar_range,
                a: p.b(),
                b: 0,
                c: 0,
            },
            packed_tag::PROJ => {
                let &(sname, fidx) = expr_wide.projs.get(p.a() as usize)?;
                ExprHot {
                    tag: ExprTag::Proj,
                    flags,
                    loose_bvar_range,
                    a: sname,
                    b: fidx,
                    c: p.b(),
                }
            }
            packed_tag::FVAR => ExprHot {
                tag: ExprTag::FVar,
                flags: flags | expr_flags::HAS_FVAR,
                loose_bvar_range,
                a: p.b(),
                b: 0,
                c: 0,
            },
            packed_tag::BYTES => ExprHot {
                tag: ExprTag::LitBytes,
                flags,
                loose_bvar_range,
                a: p.b(),
                b: 0,
                c: 0,
            },
            packed_tag::MDATA => ExprHot {
                tag: ExprTag::MData,
                flags,
                loose_bvar_range,
                a: p.b(),
                b: 0,
                c: 0,
            },
            _ => return None,
        };
        Some(hot)
    }

    #[inline]
    pub(super) fn try_unpack_expr_at(
        expr_packed: &[u64],
        expr_uses: &[u16],
        expr_wide: &WideStore,
        idx: usize,
    ) -> Option<ExprHot> {
        Self::unpack_expr_with(
            expr_packed,
            expr_uses,
            expr_wide,
            idx,
            expr_uses::UNKNOWN,
            false,
        )
    }

    #[inline]
    pub(super) fn const_levels_of_packed<'a>(
        p: PackedExpr,
        wide: &'a WideStore,
        cold_levels: &'a [LevelId],
    ) -> ConstLevels<'a> {
        Self::try_const_levels_of_packed(p, wide, cold_levels)
            .expect("const_levels_of_packed called on non-Const or out-of-bounds expr")
    }

    #[inline]
    pub(super) fn unpack_expr_at(
        expr_packed: &[u64],
        expr_uses: &[u16],
        expr_wide: &WideStore,
        idx: usize,
    ) -> ExprHot {
        Self::unpack_expr_with(expr_packed, expr_uses, expr_wide, idx, 0, true)
            .expect("unpack_expr_at called on invalid or out-of-bounds PackedExpr")
    }

    /// Rehash an already-interned packed expression using the exact alpha-equivalence hash key.
    #[inline]
    pub(super) fn rehash_expr_slot(
        expr_packed: &[u64],
        expr_wide: &WideStore,
        cold_levels: &[LevelId],
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        cold_bytes: &[Box<[u8]>],
        slot: u32,
    ) -> u64 {
        let p = PackedExpr::from_raw(expr_packed[slot as usize]);
        match p.tag() {
            packed_tag::BVAR => hash_expr_u32_1(ExprTag::BVar, p.b()),
            packed_tag::SORT => hash_expr_u32_1(ExprTag::Sort, p.b()),
            packed_tag::CONST => {
                let lvls = Self::const_levels_of_packed(p, expr_wide, cold_levels);
                hash_expr_const(NameId(p.a()), lvls.as_slice())
            }
            packed_tag::APP => hash_expr_u32_2(ExprTag::App, p.a(), p.b()),
            // BinderName & BinderInfo are strictly ignored!
            packed_tag::LAM => hash_expr_u32_2(ExprTag::Lam, p.a(), p.b()),
            packed_tag::PI => hash_expr_u32_2(ExprTag::ForallE, p.a(), p.b()),
            packed_tag::LET => {
                let (ty, val) = expr_wide.lets[p.a() as usize];
                hash_expr_let(
                    ExprId(ty),
                    ExprId(val),
                    ExprId(p.b()),
                    expr_wide.let_is_non_dep(p.a()),
                )
            }
            packed_tag::NAT => match p.a() {
                packed_tag::NAT_INLINE_U32 => hash_expr_nat_u64(u64::from(p.b())),
                packed_tag::NAT_TABLE_U64 => hash_expr_nat_u64(expr_wide.nat64s[p.b() as usize]),
                packed_tag::NAT_COLD_BIG => hash_expr_nat_big(&cold_bignats[p.b() as usize]),
                _ => 0,
            },
            packed_tag::STR => hash_expr_str(&cold_strings[p.b() as usize]),
            packed_tag::BYTES => hash_expr_bytes(&cold_bytes[p.b() as usize]),
            packed_tag::PROJ => {
                let (sname, fidx) = expr_wide.projs[p.a() as usize];
                hash_expr_u32_3(ExprTag::Proj, sname, fidx, p.b())
            }
            packed_tag::MDATA => hash_expr_u32_1(ExprTag::MData, p.b()),
            packed_tag::FVAR => hash_expr_u32_1(ExprTag::FVar, p.b()),
            packed_tag::WIDE => {
                let hot = expr_wide.overflow[p.b() as usize];
                match hot.tag {
                    ExprTag::BVar => hash_expr_u32_1(ExprTag::BVar, hot.a),
                    ExprTag::Sort => hash_expr_u32_1(ExprTag::Sort, hot.a),
                    ExprTag::Const => {
                        let start = hot.b as usize;
                        let end = start + (hot.c as usize);
                        hash_expr_const(NameId(hot.a), &cold_levels[start..end])
                    }
                    ExprTag::App => hash_expr_u32_2(ExprTag::App, hot.a, hot.b),
                    ExprTag::Lam => hash_expr_u32_2(ExprTag::Lam, hot.a, hot.b),
                    ExprTag::ForallE => hash_expr_u32_2(ExprTag::ForallE, hot.a, hot.b),
                    ExprTag::LetE => hash_expr_let(
                        ExprId(hot.a),
                        ExprId(hot.b),
                        ExprId(hot.c),
                        (hot.flags & expr_flags::NON_DEP_LET) != 0,
                    ),
                    ExprTag::LitNat => {
                        if hot.c == 0 {
                            hash_expr_nat_u64(((hot.b as u64) << 32) | (hot.a as u64))
                        } else {
                            hash_expr_nat_big(&cold_bignats[(hot.c - 1) as usize])
                        }
                    }
                    ExprTag::LitStr => hash_expr_str(&cold_strings[hot.a as usize]),
                    ExprTag::LitBytes => hash_expr_bytes(&cold_bytes[hot.a as usize]),
                    ExprTag::Proj => hash_expr_u32_3(ExprTag::Proj, hot.a, hot.b, hot.c),
                    ExprTag::MData => hash_expr_u32_1(ExprTag::MData, hot.a),
                    ExprTag::FVar => hash_expr_u32_1(ExprTag::FVar, hot.a),
                }
            }
            _ => 0,
        }
    }

    #[inline]
    pub(super) fn push_new_packed_at(
        &mut self,
        empty_idx: usize,
        hash: u64,
        packed: PackedExpr,
        uses: u16,
        high_loose: Option<u16>,
        has_fvar: bool,
    ) -> ExprId {
        assert!(
            self.expr_packed.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        let id = self.expr_packed.len() as u32;
        self.expr_packed.push(packed.raw());
        self.expr_uses.push(uses);
        if let Some(lr) = high_loose {
            self.expr_wide.high_loose.push((id, lr));
        }
        if has_fvar {
            self.expr_wide.fvar_exprs.push(id);
        }
        let expr_packed = &self.expr_packed;
        let expr_wide = &self.expr_wide;
        let cold_levels = &self.cold_levels;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        let cold_bytes = &self.cold_bytes;
        self.expr_table
            .insert_at_or_grow(empty_idx, hash, id, |slot| {
                Self::rehash_expr_slot(
                    expr_packed,
                    expr_wide,
                    cold_levels,
                    cold_bignats,
                    cold_strings,
                    cold_bytes,
                    slot,
                )
            });
        ExprId(id)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn expr_slots_struct_eq(
        expr_packed: &[u64],
        expr_uses: &[u16],
        expr_wide: &WideStore,
        cold_levels: &[LevelId],
        cold_bignats: &[BigUint],
        cold_strings: &[Box<str>],
        cold_bytes: &[Box<[u8]>],
        s1: u32,
        s2: u32,
    ) -> bool {
        let p1 = PackedExpr::from_raw(expr_packed[s1 as usize]);
        let p2 = PackedExpr::from_raw(expr_packed[s2 as usize]);
        if p1.tag() != packed_tag::WIDE && p2.tag() != packed_tag::WIDE {
            if p1.tag() != p2.tag() {
                return false;
            }
            return match p1.tag() {
                packed_tag::BVAR | packed_tag::SORT | packed_tag::MDATA | packed_tag::FVAR => {
                    p1.b() == p2.b()
                }
                packed_tag::APP | packed_tag::LAM | packed_tag::PI => p1.raw() == p2.raw(),
                packed_tag::CONST => {
                    p1.a() == p2.a()
                        && Self::const_levels_of_packed(p1, expr_wide, cold_levels)
                            == Self::const_levels_of_packed(p2, expr_wide, cold_levels)
                }
                packed_tag::LET => {
                    p1.b() == p2.b()
                        && expr_wide.lets[p1.a() as usize] == expr_wide.lets[p2.a() as usize]
                        && expr_wide.let_is_non_dep(p1.a()) == expr_wide.let_is_non_dep(p2.a())
                }
                packed_tag::NAT => {
                    if p1.a() != p2.a() {
                        return false;
                    }
                    match p1.a() {
                        packed_tag::NAT_INLINE_U32 => p1.b() == p2.b(),
                        packed_tag::NAT_TABLE_U64 => {
                            expr_wide.nat64s[p1.b() as usize] == expr_wide.nat64s[p2.b() as usize]
                        }
                        packed_tag::NAT_COLD_BIG => {
                            cold_bignats[p1.b() as usize] == cold_bignats[p2.b() as usize]
                        }
                        _ => false,
                    }
                }
                packed_tag::STR => cold_strings[p1.b() as usize] == cold_strings[p2.b() as usize],
                packed_tag::BYTES => cold_bytes[p1.b() as usize] == cold_bytes[p2.b() as usize],
                packed_tag::PROJ => {
                    p1.b() == p2.b()
                        && expr_wide.projs[p1.a() as usize] == expr_wide.projs[p2.a() as usize]
                }
                _ => false,
            };
        }
        let e1 = Self::unpack_expr_at(expr_packed, expr_uses, expr_wide, s1 as usize);
        let e2 = Self::unpack_expr_at(expr_packed, expr_uses, expr_wide, s2 as usize);
        if e1.tag != e2.tag {
            return false;
        }
        match e1.tag {
            ExprTag::BVar | ExprTag::Sort | ExprTag::MData | ExprTag::FVar => e1.a == e2.a,
            ExprTag::Const => {
                e1.a == e2.a
                    && Self::const_levels_of_packed(p1, expr_wide, cold_levels)
                        == Self::const_levels_of_packed(p2, expr_wide, cold_levels)
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => e1.a == e2.a && e1.b == e2.b,
            ExprTag::LetE => {
                e1.a == e2.a
                    && e1.b == e2.b
                    && e1.c == e2.c
                    && ((e1.flags & expr_flags::NON_DEP_LET) != 0)
                        == ((e2.flags & expr_flags::NON_DEP_LET) != 0)
            }
            ExprTag::LitNat => {
                if e1.c == 0 && e2.c == 0 {
                    e1.a == e2.a && e1.b == e2.b
                } else if e1.c != 0 && e2.c != 0 {
                    cold_bignats[(e1.c - 1) as usize] == cold_bignats[(e2.c - 1) as usize]
                } else {
                    false
                }
            }
            ExprTag::LitStr => cold_strings[e1.a as usize] == cold_strings[e2.a as usize],
            ExprTag::LitBytes => cold_bytes[e1.a as usize] == cold_bytes[e2.a as usize],
            ExprTag::Proj => e1.a == e2.a && e1.b == e2.b && e1.c == e2.c,
        }
    }

    #[cold]
    pub(super) fn ensure_expr_table_indexed(&mut self) {
        if !self.has_uninterned_exprs {
            return;
        }
        let expr_packed = &self.expr_packed;
        let expr_uses = &self.expr_uses;
        let expr_wide = &self.expr_wide;
        let cold_levels = &self.cold_levels;
        let cold_bignats = &self.cold_bignats;
        let cold_strings = &self.cold_strings;
        let cold_bytes = &self.cold_bytes;
        for id in 0..expr_packed.len() as u32 {
            let idx = id as usize;
            let is_adj = self
                .adjacent_pairs
                .get(idx / 64)
                .is_some_and(|w| (w & (1 << (idx % 64))) != 0);
            if is_adj {
                continue;
            }
            let h = Self::rehash_expr_slot(
                expr_packed,
                expr_wide,
                cold_levels,
                cold_bignats,
                cold_strings,
                cold_bytes,
                id,
            );
            if let Err(empty_idx) = self.expr_table.find_or_slot(h, |slot| {
                Self::expr_slots_struct_eq(
                    expr_packed,
                    expr_uses,
                    expr_wide,
                    cold_levels,
                    cold_bignats,
                    cold_strings,
                    cold_bytes,
                    slot,
                    id,
                )
            }) {
                self.expr_table.insert_at_or_grow(empty_idx, h, id, |slot| {
                    Self::rehash_expr_slot(
                        expr_packed,
                        expr_wide,
                        cold_levels,
                        cold_bignats,
                        cold_strings,
                        cold_bytes,
                        slot,
                    )
                });
            }
        }
        self.has_uninterned_exprs = false;
        self.skip_expr_side_caches = false;
    }

    #[inline(always)]
    pub(super) fn push_raw_packed(
        &mut self,
        packed: PackedExpr,
        uses: u16,
        high_loose: Option<u16>,
        has_fvar: bool,
    ) -> ExprId {
        assert!(
            self.expr_packed.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        let id = self.expr_packed.len() as u32;
        self.expr_packed.push(packed.raw());
        self.expr_uses.push(uses);
        if let Some(lr) = high_loose {
            self.expr_wide.high_loose.push((id, lr));
        }
        if has_fvar {
            self.expr_wide.fvar_exprs.push(id);
        }
        self.has_uninterned_exprs = true;
        ExprId(id)
    }

    /// Push a lossless overflow/forged 16-byte `ExprHot` slot into `WideStore::overflow`
    /// without altering `adjacent_pairs` or normalizing fields (for overflow & tamper tests).
    #[doc(hidden)]
    pub fn push_forged_expr_hot(&mut self, hot: ExprHot, uses: u16) -> ExprId {
        assert!(
            self.expr_packed.len() < MAX_GLOBAL_EXPR_ID,
            "GlobalArena ExprId space exhausted (>= 2^31)"
        );
        let id = self.expr_packed.len() as u32;
        let ov = self.expr_wide.overflow.len() as u32;
        self.expr_wide.overflow.push(hot);
        if hot.tag == ExprTag::MData {
            self.expr_wide.record_mdata(id);
        }
        if (hot.flags & expr_flags::HAS_FVAR) != 0 {
            self.expr_wide.fvar_exprs.push(id);
        }
        if (uses & expr_uses::HIGH) != 0 {
            self.expr_wide.high_loose.push((id, hot.loose_bvar_range));
        }
        self.expr_packed
            .push(PackedExpr::new(packed_tag::WIDE, 0, ov).raw());
        self.expr_uses.push(uses);
        self.has_uninterned_exprs = true;
        ExprId(id)
    }

    /// Promote expression `id` to `TAG_WIDE` and apply an arbitrary in-place `ExprHot` mutation
    /// (for snapshot corruption and redteam security tests).
    #[doc(hidden)]
    pub fn tamper_expr_for_test(&mut self, id: ExprId, f: impl FnOnce(&mut ExprHot)) {
        let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
        let mut hot = self.get_expr(id);
        if p.tag() == packed_tag::CONST && (p.b() & packed_tag::CONST_SINGLETON_BIT) != 0 {
            let st = self.cold_levels.len() as u32;
            self.cold_levels
                .push(LevelId(p.b() & !packed_tag::CONST_SINGLETON_BIT));
            hot.b = st;
            hot.c = 1;
        } else if matches!(p.tag(), packed_tag::LAM | packed_tag::PI) {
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
        let ov = self.expr_wide.overflow.len() as u32;
        self.expr_wide.overflow.push(hot);
        self.expr_packed[id.0 as usize] = PackedExpr::new(packed_tag::WIDE, 0, ov).raw();
    }

    /// Reclaim excessive geometric-growth tail capacity on primary arena vectors without
    /// altering logical contents or interning tables.
    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        shrink_vec(&mut self.expr_packed);
        self.expr_wide.shrink_excess_capacity();
        shrink_vec(&mut self.expr_uses);
        shrink_vec(&mut self.cold_binders);
        shrink_vec(&mut self.cold_levels);
        self.names.shrink_excess_capacity();
        shrink_vec(&mut self.levels);
        shrink_vec(&mut self.level_has_param);
        shrink_vec(&mut self.decls);
        let map_slack = (self.decl_by_name.len() / 8).max(1024);
        if self.decl_by_name.capacity() > self.decl_by_name.len().saturating_add(map_slack) {
            self.decl_by_name.shrink_to_fit();
        }
    }

    /// Finalize a one-shot read-only arena before typechecking: drop `level_table`
    /// (never queried after parsing) without triggering multi-GB serial `realloc`/`memcpy`
    /// shrink stalls on large `.olean` closures.
    pub fn finalize_readonly(&mut self) {
        self.level_table.drop_storage();
    }

    /// Drop expression-level interning lookup tables (`expr_table`, `adjacent_pairs`)
    /// that are never queried by `kernel_v2`, `audit_axioms`, or receipt collection
    /// once parsing is complete.
    pub fn drop_expr_intern_tables(&mut self) {
        self.expr_table.drop_storage();
        self.adjacent_pairs = Vec::new();
    }

    /// Free-bvar & open-level bitmask (`expr_uses::*`) for `id`, with conservative fallback
    /// (`expr_uses::UNKNOWN`) if `id` bypassed `GlobalArena` constructors.
    #[inline(always)]
    pub fn get_expr_uses(&self, id: ExprId) -> u16 {
        self.expr_uses
            .get(id.0 as usize)
            .copied()
            .unwrap_or(expr_uses::UNKNOWN)
    }

    // -------------------------------------------------------------------------
    // Direct Uninterned Expression Append (Zero Global Hash-Consing for NDJSON)
    // -------------------------------------------------------------------------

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

    #[inline]
    pub(super) fn encode_const_packed(
        &mut self,
        name: NameId,
        levels: &[LevelId],
        has_param: bool,
    ) -> PackedExpr {
        if name.0 < packed_tag::MAX_28BIT {
            if levels.is_empty() {
                return PackedExpr::new(packed_tag::CONST, name.0, 0);
            }
            if levels.len() == 1 && (levels[0].0 & packed_tag::CONST_SINGLETON_BIT) == 0 {
                return PackedExpr::new(
                    packed_tag::CONST,
                    name.0,
                    packed_tag::CONST_SINGLETON_BIT | levels[0].0,
                );
            }
            let end = self
                .cold_levels
                .len()
                .checked_add(levels.len())
                .expect("GlobalArena cold_levels length overflow");
            assert!(
                end <= u32::MAX as usize,
                "GlobalArena cold_levels exceeds u32::MAX ({end})"
            );
            let start = self.cold_levels.len() as u32;
            let len = levels.len() as u32;
            self.cold_levels.extend_from_slice(levels);
            if self.expr_wide.const_spans.len() + 1 < packed_tag::CONST_SINGLETON_BIT as usize {
                let sp = self.expr_wide.const_spans.len() as u32;
                self.expr_wide.const_spans.push((start, len));
                return PackedExpr::new(packed_tag::CONST, name.0, sp + 1);
            }
            let ov = self.expr_wide.overflow.len() as u32;
            self.expr_wide.overflow.push(ExprHot {
                tag: ExprTag::Const,
                flags: if has_param {
                    expr_flags::HAS_LEVEL_PARAM
                } else {
                    0
                },
                loose_bvar_range: 0,
                a: name.0,
                b: start,
                c: len,
            });
            return PackedExpr::new(packed_tag::WIDE, 0, ov);
        }
        let end = self
            .cold_levels
            .len()
            .checked_add(levels.len())
            .expect("GlobalArena cold_levels length overflow");
        assert!(
            end <= u32::MAX as usize,
            "GlobalArena cold_levels exceeds u32::MAX ({end})"
        );
        let start = self.cold_levels.len() as u32;
        let len = levels.len() as u32;
        self.cold_levels.extend_from_slice(levels);
        let ov = self.expr_wide.overflow.len() as u32;
        self.expr_wide.overflow.push(ExprHot {
            tag: ExprTag::Const,
            flags: if has_param {
                expr_flags::HAS_LEVEL_PARAM
            } else {
                0
            },
            loose_bvar_range: 0,
            a: name.0,
            b: start,
            c: len,
        });
        PackedExpr::new(packed_tag::WIDE, 0, ov)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn encode_binary_packed(
        &mut self,
        next_id: u32,
        ptag: u32,
        binder: Option<ColdBinder>,
        a: ExprId,
        b: ExprId,
        uses: u16,
        high_loose: Option<u16>,
        has_fvar: bool,
    ) -> PackedExpr {
        if a.0 < packed_tag::MAX_28BIT {
            if let Some(cb) = binder {
                self.expr_wide
                    .push_binder(next_id, cb, &mut self.cold_binders);
            }
            return PackedExpr::new(ptag, a.0, b.0);
        }
        let c = if let Some(cb) = binder {
            let idx = self.cold_binders.len() as u32;
            self.cold_binders.push(cb);
            idx
        } else {
            0
        };
        let mut flags = if (uses & expr_uses::OPEN_LEVELS) != 0 {
            expr_flags::HAS_LEVEL_PARAM
        } else {
            0
        };
        if has_fvar {
            flags |= expr_flags::HAS_FVAR;
        }
        let loose = high_loose.unwrap_or_else(|| expr_uses::exact_loose_range(uses));
        let tag = match ptag {
            packed_tag::APP => ExprTag::App,
            packed_tag::LAM => ExprTag::Lam,
            _ => ExprTag::ForallE,
        };
        let ov = self.expr_wide.overflow.len() as u32;
        self.expr_wide.overflow.push(ExprHot {
            tag,
            flags,
            loose_bvar_range: loose,
            a: a.0,
            b: b.0,
            c,
        });
        PackedExpr::new(packed_tag::WIDE, 0, ov)
    }

    // -------------------------------------------------------------------------
    // Fast Hot/Cold Expression Query Methods
    // -------------------------------------------------------------------------

    #[inline(always)]
    pub fn get_packed(&self, id: ExprId) -> PackedExpr {
        PackedExpr::from_raw(self.expr_packed[id.0 as usize])
    }

    #[inline]
    pub fn get_expr(&self, id: ExprId) -> ExprHot {
        Self::unpack_expr_at(
            &self.expr_packed,
            &self.expr_uses,
            &self.expr_wide,
            id.0 as usize,
        )
    }

    #[inline]
    pub fn try_get_expr(&self, id: ExprId) -> Option<ExprHot> {
        let idx = id.0 as usize;
        if idx < self.expr_packed.len() {
            Some(Self::unpack_expr_at(
                &self.expr_packed,
                &self.expr_uses,
                &self.expr_wide,
                idx,
            ))
        } else {
            None
        }
    }

    #[inline]
    pub fn get_const_levels(&self, id: ExprId) -> ConstLevels<'_> {
        let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
        Self::const_levels_of_packed(p, &self.expr_wide, &self.cold_levels)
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
        let raw = *self.expr_packed.get(id.0 as usize)?;
        let p = PackedExpr::from_raw(raw);
        match p.tag() {
            packed_tag::LAM | packed_tag::PI => {
                self.expr_wide.find_binder(id.0, &self.cold_binders)
            }
            packed_tag::WIDE => {
                let hot = self.expr_wide.overflow.get(p.b() as usize).copied()?;
                match hot.tag {
                    ExprTag::Lam | ExprTag::ForallE => {
                        self.cold_binders.get(hot.c as usize).copied()
                    }
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::Const
                    | ExprTag::App
                    | ExprTag::LetE
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::Proj
                    | ExprTag::MData
                    | ExprTag::FVar
                    | ExprTag::LitBytes => None,
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn get_lit_nat_u64(&self, id: ExprId) -> Option<u64> {
        let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
        match p.tag() {
            packed_tag::NAT => match p.a() {
                packed_tag::NAT_INLINE_U32 => Some(u64::from(p.b())),
                packed_tag::NAT_TABLE_U64 => Some(self.expr_wide.nat64s[p.b() as usize]),
                _ => None,
            },
            packed_tag::WIDE => {
                let hot = self.expr_wide.overflow[p.b() as usize];
                if hot.tag == ExprTag::LitNat && hot.c == 0 {
                    Some(((hot.b as u64) << 32) | (hot.a as u64))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn get_lit_bignat(&self, id: ExprId) -> Option<&BigUint> {
        let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
        match p.tag() {
            packed_tag::NAT if p.a() == packed_tag::NAT_COLD_BIG => {
                Some(&self.cold_bignats[p.b() as usize])
            }
            packed_tag::WIDE => {
                let hot = self.expr_wide.overflow[p.b() as usize];
                if hot.tag == ExprTag::LitNat && hot.c != 0 {
                    Some(&self.cold_bignats[(hot.c - 1) as usize])
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    #[inline]
    pub fn get_lit_str(&self, id: ExprId) -> &str {
        let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
        let idx = if p.tag() == packed_tag::WIDE {
            let hot = self.expr_wide.overflow[p.b() as usize];
            debug_assert_eq!(hot.tag, ExprTag::LitStr);
            hot.a
        } else {
            debug_assert_eq!(p.tag(), packed_tag::STR);
            p.b()
        };
        &self.cold_strings[idx as usize]
    }

    #[inline]
    pub fn get_lit_bytes(&self, id: ExprId) -> &[u8] {
        let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
        let idx = if p.tag() == packed_tag::WIDE {
            let hot = self.expr_wide.overflow[p.b() as usize];
            debug_assert_eq!(hot.tag, ExprTag::LitBytes);
            hot.a
        } else {
            debug_assert_eq!(p.tag(), packed_tag::BYTES);
            p.b()
        };
        &self.cold_bytes[idx as usize]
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
        if !self.expr_wide.overflow.is_empty() {
            let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
            if p.tag() == packed_tag::WIDE {
                return (self.expr_wide.overflow[p.b() as usize].flags & expr_flags::HAS_FVAR) != 0;
            }
        }
        self.expr_wide.has_fvar(id.0)
    }

    #[inline]
    pub fn expr_has_level_param(&self, id: ExprId) -> bool {
        if !self.expr_wide.overflow.is_empty() {
            let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
            if p.tag() == packed_tag::WIDE {
                return (self.expr_wide.overflow[p.b() as usize].flags
                    & expr_flags::HAS_LEVEL_PARAM)
                    != 0;
            }
        }
        (self.expr_uses[id.0 as usize] & expr_uses::OPEN_LEVELS) != 0
    }

    #[inline]
    pub fn expr_is_closed(&self, id: ExprId) -> bool {
        self.loose_bvar_range(id) == 0
    }

    #[inline]
    pub fn loose_bvar_range(&self, id: ExprId) -> u16 {
        if !self.expr_wide.overflow.is_empty() {
            let p = PackedExpr::from_raw(self.expr_packed[id.0 as usize]);
            if p.tag() == packed_tag::WIDE {
                return self.expr_wide.overflow[p.b() as usize].loose_bvar_range;
            }
        }
        let u = self.expr_uses[id.0 as usize];
        if (u & expr_uses::HIGH) == 0 {
            expr_uses::exact_loose_range(u)
        } else {
            self.expr_wide.find_high_loose(id.0).unwrap_or(u16::MAX)
        }
    }
}
