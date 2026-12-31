//! Alpha-equivalence structural hashing helpers for levels and expressions.

use super::table::mix64;
use crate::types::{ExprId, ExprTag, LevelId, LevelNode, NameId};
use num_bigint::BigUint;
use rustc_hash::FxHasher;
use std::hash::{Hash, Hasher};

#[inline]
pub(super) fn dec_loose(r: u16) -> u16 {
    if r == u16::MAX {
        u16::MAX
    } else {
        r.saturating_sub(1)
    }
}

#[inline]
pub(super) fn hash_level_node(node: LevelNode) -> u64 {
    let mut h = FxHasher::default();
    node.hash(&mut h);
    mix64(h.finish())
}

#[inline]
pub(super) fn hash_expr_u32_1(tag: ExprTag, a: u32) -> u64 {
    mix64(((tag as u64) << 32) | (a as u64))
}

#[inline]
pub(super) fn hash_expr_u32_2(tag: ExprTag, a: u32, b: u32) -> u64 {
    let lo = ((a as u64) << 32) | (b as u64);
    mix64(lo ^ (tag as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
pub(super) fn hash_expr_u32_3(tag: ExprTag, a: u32, b: u32, c: u32) -> u64 {
    let ab = ((a as u64) << 32) | (b as u64);
    let tc = ((tag as u64) << 32) | (c as u64);
    mix64(ab ^ mix64(tc))
}

#[inline]
pub(super) fn hash_expr_const_u32(name: NameId, levels: &[u32]) -> u64 {
    match levels {
        [] => hash_expr_u32_1(ExprTag::Const, name.0),
        &[l0] => hash_expr_u32_2(ExprTag::Const, name.0, l0),
        &[l0, l1] => hash_expr_u32_3(ExprTag::Const, name.0, l0, l1),
        _ => {
            let mut h = FxHasher::default();
            (ExprTag::Const as u8).hash(&mut h);
            name.0.hash(&mut h);
            levels.len().hash(&mut h);
            for &l in levels {
                l.hash(&mut h);
            }
            mix64(h.finish())
        }
    }
}

#[inline]
pub(super) fn hash_expr_const(name: NameId, levels: &[LevelId]) -> u64 {
    match levels {
        [] => hash_expr_u32_1(ExprTag::Const, name.0),
        [l0] => hash_expr_u32_2(ExprTag::Const, name.0, l0.0),
        [l0, l1] => hash_expr_u32_3(ExprTag::Const, name.0, l0.0, l1.0),
        _ => {
            let mut h = FxHasher::default();
            (ExprTag::Const as u8).hash(&mut h);
            name.0.hash(&mut h);
            levels.len().hash(&mut h);
            for &l in levels {
                l.0.hash(&mut h);
            }
            mix64(h.finish())
        }
    }
}

#[inline]
pub(super) fn hash_expr_let(ty: ExprId, value: ExprId, body: ExprId, non_dep: bool) -> u64 {
    let ab = ((ty.0 as u64) << 32) | (value.0 as u64);
    let tc = (((ExprTag::LetE as u64) << 33) | ((non_dep as u64) << 32)) | (body.0 as u64);
    mix64(ab ^ mix64(tc))
}

#[inline]
pub(super) fn hash_expr_nat_u64(v: u64) -> u64 {
    mix64(v ^ (ExprTag::LitNat as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
pub(super) fn hash_expr_nat_big(v: &BigUint) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitNat as u8).hash(&mut h);
    1u8.hash(&mut h);
    v.hash(&mut h);
    mix64(h.finish())
}

#[inline]
pub(super) fn hash_expr_str(s: &str) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitStr as u8).hash(&mut h);
    s.as_bytes().hash(&mut h);
    mix64(h.finish())
}

#[inline]
pub(super) fn hash_expr_bytes(b: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    (ExprTag::LitBytes as u8).hash(&mut h);
    b.hash(&mut h);
    mix64(h.finish())
}
