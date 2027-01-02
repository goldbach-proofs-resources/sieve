//! Zero-I/O re-export reconciliation and transitive axiom audit helpers over `GlobalArena`.

use crate::arena::intern::GlobalArena;
#[cfg(feature = "native-io")]
use crate::types::QuotKind;
use crate::types::{Decl, DeclId, ExprId, ExprTag, KernelError, LevelId, NameId};
use rustc_hash::{FxHashMap, FxHashSet};

type Result<T> = std::result::Result<T, KernelError>;

fn format_error(reason: &str) -> KernelError {
    KernelError::new("olean_format", reason)
}

pub(crate) fn decl_type(d: &Decl) -> ExprId {
    match d {
        Decl::Axiom { ty, .. }
        | Decl::Definition { ty, .. }
        | Decl::Theorem { ty, .. }
        | Decl::Opaque { ty, .. }
        | Decl::Quot { ty, .. } => *ty,
        Decl::Inductive(v) => v.ty,
        Decl::Constructor(v) => v.ty,
        Decl::Recursor(v) => v.ty,
    }
}

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub(super) enum PropCheck {
    IsProp,
    NotProp,
    UnknownHead,
}

#[derive(Copy, Clone, Debug)]
#[cfg(feature = "native-io")]
pub(super) struct DeferredPropCheck {
    pub(super) name: NameId,
    pub(super) ty: ExprId,
    pub(super) module: usize,
}

/// Originating module attribution for an `extra_theorem` created during cross-module merge.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[cfg(feature = "native-io")]
pub struct ExtraTheoremOrigin {
    pub read_mod: usize,
    pub first_mod: usize,
    pub is_ancestor: bool,
}

/// Compact flat bitset of transitive module import ancestors in topological postorder,
/// optionally paired with a `cached_desc_bits` witness table recording which verified cached
/// modules transitively import each module.
#[cfg(feature = "native-io")]
#[derive(Clone, Debug)]
pub(crate) struct ModuleAncestors {
    words: usize,
    bits: Vec<u64>,
    cached_desc_bits: Vec<u64>,
}

#[cfg(feature = "native-io")]
impl ModuleAncestors {
    /// Build transitive ancestor bitsets over `load_order` (topological postorder).
    pub(crate) fn build<'a>(
        load_order: &[String],
        imports_of: impl Fn(usize) -> &'a [String],
    ) -> Self {
        let n = load_order.len();
        let words = n.div_ceil(64);
        let mut idx_by_name: FxHashMap<&str, usize> =
            FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (i, name) in load_order.iter().enumerate() {
            idx_by_name.insert(name.as_str(), i);
        }
        let mut bits = vec![0u64; n.checked_mul(words).unwrap_or(0)];
        for i in 0..n {
            let Some(row_i) = i.checked_mul(words) else {
                break;
            };
            if let Some(slot) = row_i.checked_add(i >> 6).and_then(|idx| bits.get_mut(idx)) {
                *slot |= 1u64 << (i & 63);
            }
            for imp in imports_of(i) {
                let Some(&j) = idx_by_name.get(imp.as_str()) else {
                    continue;
                };
                debug_assert!(j < i, "load_order must be topological postorder");
                if j >= i {
                    continue;
                }
                let Some(row_j) = j.checked_mul(words) else {
                    continue;
                };
                for w in 0..words {
                    if let (Some(src_idx), Some(dst_idx)) =
                        (row_j.checked_add(w), row_i.checked_add(w))
                    {
                        if let Some(&v) = bits.get(src_idx) {
                            if let Some(dst) = bits.get_mut(dst_idx) {
                                *dst |= v;
                            }
                        }
                    }
                }
            }
        }
        Self {
            words,
            bits,
            cached_desc_bits: Vec::new(),
        }
    }

    /// Build transitive ancestor bitsets plus a `cached_desc_bits` witness table for every
    /// genuinely cached module (`is_cached[c] == true`).
    pub(crate) fn build_with_cached<'a>(
        load_order: &[String],
        imports_of: impl Fn(usize) -> &'a [String],
        is_cached: &[bool],
    ) -> Self {
        let mut me = Self::build(load_order, imports_of);
        let n = load_order.len();
        let words = me.words;
        let mut desc_bits = vec![0u64; n.checked_mul(words).unwrap_or(0)];
        for (c, &cached) in is_cached.iter().enumerate().take(n) {
            if !cached {
                continue;
            }
            let c_word = c >> 6;
            let c_mask = 1u64 << (c & 63);
            let Some(row_c) = c.checked_mul(words) else {
                continue;
            };
            for w in 0..words {
                let Some(mut m_bits) = row_c
                    .checked_add(w)
                    .and_then(|idx| me.bits.get(idx).copied())
                else {
                    continue;
                };
                while m_bits != 0 {
                    let tz = m_bits.trailing_zeros() as usize;
                    let m = (w << 6) + tz;
                    if m < n {
                        if let Some(dst) = m
                            .checked_mul(words)
                            .and_then(|row_m| row_m.checked_add(c_word))
                            .and_then(|idx| desc_bits.get_mut(idx))
                        {
                            *dst |= c_mask;
                        }
                    }
                    m_bits &= m_bits - 1;
                }
            }
        }
        me.cached_desc_bits = desc_bits;
        me
    }

    /// Returns `true` iff `ancestor` is in the transitive import closure of `module`
    /// (including `ancestor == module`).
    #[inline]
    pub(crate) fn is_ancestor(&self, ancestor: usize, module: usize) -> bool {
        let word_idx = ancestor >> 6;
        if word_idx >= self.words {
            return false;
        }
        let Some(idx) = module
            .checked_mul(self.words)
            .and_then(|row| row.checked_add(word_idx))
        else {
            return false;
        };
        self.bits
            .get(idx)
            .is_some_and(|&w| ((w >> (ancestor & 63)) & 1) != 0)
    }

    #[inline]
    fn cached_desc_row(&self, module: usize) -> Option<&[u64]> {
        if self.cached_desc_bits.is_empty() || self.words == 0 {
            return None;
        }
        let start = module.checked_mul(self.words)?;
        let end = start.checked_add(self.words)?;
        self.cached_desc_bits.get(start..end)
    }

    /// Intersect the running global `witness` bitset with the set of genuinely cached modules
    /// (`is_cached[c]`) that transitively import BOTH `a` and `b`.
    ///
    /// Returns `true` iff at least one single cached module `c` simultaneously witnesses EVERY
    /// cached-cached theorem collision intersected into `witness` so far (guaranteeing global
    /// cycle-freedom and `Theorem.all` parity across arbitrarily many pairwise collisions).
    #[inline]
    pub(crate) fn intersect_cached_witness(
        &self,
        a: usize,
        b: usize,
        witness: &mut Option<Vec<u64>>,
    ) -> bool {
        let (Some(slice_a), Some(slice_b)) = (self.cached_desc_row(a), self.cached_desc_row(b))
        else {
            *witness = Some(Vec::new());
            return false;
        };
        match witness {
            None => {
                let mut acc = Vec::with_capacity(self.words);
                let mut any = false;
                for (&x, &y) in slice_a.iter().zip(slice_b.iter()) {
                    let v = x & y;
                    acc.push(v);
                    any |= v != 0;
                }
                *witness = Some(acc);
                any
            }
            Some(buf) => {
                if buf.len() != self.words {
                    buf.clear();
                    return false;
                }
                let mut any = false;
                for ((dst, &x), &y) in buf.iter_mut().zip(slice_a.iter()).zip(slice_b.iter()) {
                    *dst &= x & y;
                    any |= *dst != 0;
                }
                any
            }
        }
    }

    /// Raw bitset row for module `module`.
    #[inline]
    pub(crate) fn row(&self, module: usize) -> &[u64] {
        let Some(start) = module.checked_mul(self.words) else {
            return &[];
        };
        let Some(end) = start.checked_add(self.words) else {
            return &[];
        };
        self.bits.get(start..end).unwrap_or(&[])
    }
}

/// Reusable sparse-reset bitset over `ExprId`s (`O(touched_words)` reset between owners,
/// 1 bit per `ExprId` in memory, exact even across shared interned expressions).
#[cfg(feature = "native-io")]
#[derive(Default)]
pub(crate) struct SparseExprVisited {
    bits: Vec<u64>,
    touched: Vec<usize>,
    stack: Vec<ExprId>,
}

#[cfg(feature = "native-io")]
impl SparseExprVisited {
    pub(crate) fn ensure_expr_len(&mut self, expr_len: usize) {
        let needed = expr_len.div_ceil(64);
        if self.bits.len() < needed {
            self.bits.resize(needed, 0);
        }
    }

    #[inline]
    pub(crate) fn mark(&mut self, eid: ExprId) -> bool {
        let idx = eid.0 as usize;
        let w = idx >> 6;
        if w >= self.bits.len() {
            return false;
        }
        let mask = 1u64 << (idx & 63);
        let prev = self.bits[w];
        if prev == 0 {
            self.touched.push(w);
        }
        self.bits[w] = prev | mask;
        (prev & mask) == 0
    }

    pub(crate) fn clear(&mut self) {
        for w in self.touched.drain(..) {
            self.bits[w] = 0;
        }
        self.stack.clear();
    }
}

#[cfg(feature = "native-io")]
#[inline]
fn name_owned_within_ancestors(
    cname: NameId,
    decl_origin_by_name: &FxHashMap<NameId, usize>,
    decl_extra_owners: &FxHashMap<NameId, Vec<usize>>,
    ancestors: &ModuleAncestors,
    owner_mod: usize,
) -> bool {
    if decl_origin_by_name
        .get(&cname)
        .is_some_and(|&owner| ancestors.is_ancestor(owner, owner_mod))
    {
        return true;
    }
    decl_extra_owners
        .get(&cname)
        .is_some_and(|owners| owners.iter().any(|&m| ancestors.is_ancestor(m, owner_mod)))
}

/// Pre-resolved table of every implicit kernel primitive looked up by `flk-kernel`'s
/// `tcb_core/` (`quot.rs`, `nat.rs`, `infer.rs`, `reduce.rs`, `equality.rs`) without an
/// explicit `ExprTag::Const` syntax occurrence in the checked declaration.
#[cfg(feature = "native-io")]
#[derive(Copy, Clone, Debug)]
pub(crate) struct ImplicitPrimNames {
    pub(crate) is_v320: bool,
    pub(crate) wk: crate::arena::intern::WellKnownNames,
    pub(crate) quot: Option<NameId>,
    pub(crate) quot_mk: Option<NameId>,
    pub(crate) eq_ctor: Option<NameId>,
    pub(crate) nat_pred: Option<NameId>,
    pub(crate) string_ctor: Option<NameId>,
    pub(crate) string_of_byte_array: Option<NameId>,
    pub(crate) byte_array_ctor: Option<NameId>,
    pub(crate) is_valid_utf8: Option<NameId>,
    pub(crate) is_valid_utf8_ctor: Option<NameId>,
    pub(crate) is_valid_utf8_two_fields: bool,
    pub(crate) array: Option<NameId>,
    pub(crate) array_ctor: Option<NameId>,
    pub(crate) uint8_ctor: Option<NameId>,
    pub(crate) char_ctor: Option<NameId>,
    pub(crate) list_utf8_encode: Option<NameId>,
}

#[cfg(feature = "native-io")]
impl ImplicitPrimNames {
    pub(crate) fn from_arena(arena: &GlobalArena) -> Self {
        let wk = crate::arena::intern::WellKnownNames::from_arena(arena);
        let first_ctor = |opt: Option<NameId>| -> Option<NameId> {
            let did = arena.get_decl_id(opt?)?;
            match arena.get_decl(did) {
                Decl::Inductive(info) => info.ctors.first().copied(),
                Decl::Axiom { .. }
                | Decl::Definition { .. }
                | Decl::Theorem { .. }
                | Decl::Opaque { .. }
                | Decl::Quot { .. }
                | Decl::Constructor(_)
                | Decl::Recursor(_) => None,
            }
        };
        let is_valid_utf8 = arena.lookup_name_path(&["ByteArray", "IsValidUTF8"]);
        let is_valid_utf8_ctor = first_ctor(is_valid_utf8);
        let is_valid_utf8_two_fields = is_valid_utf8_ctor
            .and_then(|n| arena.get_decl_id(n))
            .is_some_and(
                |did| matches!(arena.get_decl(did), Decl::Constructor(c) if c.num_fields == 2),
            );
        let array = arena.lookup_name_path(&["Array"]);
        Self {
            is_v320: arena.format_version.as_deref() == Some("3.2.0"),
            wk,
            quot: arena.lookup_name_path(&["Quot"]),
            quot_mk: arena.lookup_name_path(&["Quot", "mk"]),
            eq_ctor: first_ctor(wk.eq),
            nat_pred: arena.lookup_name_path(&["Nat", "pred"]),
            string_ctor: first_ctor(wk.string),
            string_of_byte_array: arena.lookup_name_path(&["String", "ofByteArray"]),
            byte_array_ctor: first_ctor(wk.byte_array),
            is_valid_utf8,
            is_valid_utf8_ctor,
            is_valid_utf8_two_fields,
            array,
            array_ctor: first_ctor(array),
            uint8_ctor: first_ctor(wk.uint8),
            char_ctor: first_ctor(wk.char_),
            list_utf8_encode: arena.lookup_name_path(&["List", "utf8Encode"]),
        }
    }

    #[inline]
    fn is_nat_arith_op(&self, cname: NameId) -> bool {
        let s = Some(cname);
        let wk = &self.wk;
        s == wk.nat_add
            || s == wk.nat_sub
            || s == wk.nat_mul
            || s == wk.nat_pow
            || s == wk.nat_div
            || s == wk.nat_mod
            || s == wk.nat_gcd
            || s == wk.nat_land
            || s == wk.nat_lor
            || s == wk.nat_xor
            || s == wk.nat_shift_left
            || s == wk.nat_shift_right
            || s == wk.nat_succ
            || s == self.nat_pred
    }
}

/// Returns `true` iff every constant referenced in `decl` — both explicit (across ALL `Decl`
/// variants: `ty`, `val`, `Inductive.{all,ctors}`, `Constructor.indep_ind`, `Recursor.{all,rules}`,
/// `ExprTag::Const`, `ExprTag::Proj`) AND implicit kernel primitives (`Decl::Quot` -> `Eq`/`Quot`,
/// `LitNat`, `LitStr`, `LitBytes`, `Proj` on `String`/`ByteArray`, `Nat.beq`/`Nat.ble` -> `Bool`,
/// native `Nat` ops, and v320 `ByteArray.size`/`ByteArray.getAsNat!`) — is owned by a module in
/// `ancestors[owner_mod]` (including `owner_mod` itself).
///
/// Uses caller-supplied `visited` (caller owns resetting between distinct `owner_mod`s so
/// shared subexpressions within one owner are traversed at most once while distinct owners
/// never alias visited bits).
#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decl_refs_within_ancestors_with_visited(
    arena: &GlobalArena,
    prims: &ImplicitPrimNames,
    decl: &Decl,
    decl_origin_by_name: &FxHashMap<NameId, usize>,
    decl_extra_owners: &FxHashMap<NameId, Vec<usize>>,
    ancestors: &ModuleAncestors,
    owner_mod: usize,
    visited: &mut SparseExprVisited,
) -> bool {
    let wk = &prims.wk;
    let expr_len = arena.num_exprs();
    visited.ensure_expr_len(expr_len);
    visited.stack.clear();

    let push_expr = |eid: ExprId, v: &mut SparseExprVisited| {
        if (eid.0 as usize) < expr_len && v.mark(eid) {
            v.stack.push(eid);
        }
    };

    let check_nm = |cname: NameId| {
        name_owned_within_ancestors(
            cname,
            decl_origin_by_name,
            decl_extra_owners,
            ancestors,
            owner_mod,
        )
    };
    let check_required = |opt: Option<NameId>| opt.is_some_and(check_nm);
    let check_if_declared = |opt: Option<NameId>| match opt {
        Some(n) if decl_origin_by_name.contains_key(&n) => check_nm(n),
        _ => true,
    };
    let check_byte_array_prims = || -> bool {
        if !check_required(wk.byte_array) {
            return false;
        }
        if let Some(ba_ctor) = prims.byte_array_ctor {
            if !check_nm(ba_ctor)
                || !check_required(prims.array)
                || !check_if_declared(prims.array_ctor)
                || !check_if_declared(wk.array_mk)
                || !check_if_declared(wk.list)
                || !check_if_declared(wk.list_nil)
                || !check_if_declared(wk.list_cons)
                || !check_required(wk.uint8)
                || !check_if_declared(prims.uint8_ctor)
                || !check_if_declared(wk.uint8_of_nat)
                || !check_if_declared(wk.nat)
                || !check_if_declared(wk.nat_zero)
                || !check_if_declared(wk.nat_succ)
            {
                return false;
            }
        }
        true
    };
    let check_string_prims = || -> bool {
        if !check_required(wk.string) || !check_required(prims.string_ctor) {
            return false;
        }
        if prims.string_ctor == prims.string_of_byte_array {
            if !check_byte_array_prims()
                || !check_required(prims.is_valid_utf8)
                || !check_if_declared(prims.is_valid_utf8_ctor)
            {
                return false;
            }
            if prims.is_valid_utf8_two_fields
                && (!check_required(wk.eq)
                    || !check_if_declared(prims.eq_ctor)
                    || !check_if_declared(wk.eq_refl)
                    || !check_required(wk.list)
                    || !check_if_declared(wk.list_nil)
                    || !check_if_declared(wk.list_cons)
                    || !check_required(wk.char_)
                    || !check_if_declared(prims.char_ctor)
                    || !check_if_declared(wk.char_of_nat)
                    || !check_required(prims.list_utf8_encode))
            {
                return false;
            }
            if !prims.is_v320
                && (!check_if_declared(wk.string_of_list)
                    || !check_if_declared(wk.char_)
                    || !check_if_declared(wk.char_of_nat)
                    || !check_if_declared(wk.list)
                    || !check_if_declared(wk.list_nil)
                    || !check_if_declared(wk.list_cons)
                    || !check_if_declared(wk.nat)
                    || !check_if_declared(wk.nat_zero)
                    || !check_if_declared(wk.nat_succ))
            {
                return false;
            }
            true
        } else if !prims.is_v320
            && (prims.string_ctor == wk.string_mk || prims.string_ctor == wk.string_of_list)
        {
            check_required(wk.list)
                && check_if_declared(wk.list_nil)
                && check_if_declared(wk.list_cons)
                && check_required(wk.char_)
                && check_if_declared(prims.char_ctor)
                && check_if_declared(wk.char_of_nat)
                && check_if_declared(wk.string_of_list)
                && check_if_declared(wk.nat)
                && check_if_declared(wk.nat_zero)
                && check_if_declared(wk.nat_succ)
        } else {
            false
        }
    };

    // Check direct `NameId` references and implicit header primitives, then seed root `ExprId`s.
    match decl {
        Decl::Axiom { ty, .. } => {
            push_expr(*ty, visited);
        }
        Decl::Quot { kind, ty, .. } => {
            // `tcb_core/quot.rs`: `Quot` validates `Eq` & `Eq.refl` implicitly; `Quot.mk`
            // validates `Quot`; `Quot.lift` validates `Quot` + `Eq`; `Quot.ind` validates
            // `Quot` + `Quot.mk`.
            let eq_ok = check_required(wk.eq)
                && check_required(prims.eq_ctor)
                && check_if_declared(wk.eq_refl);
            let quot_ok = match kind {
                QuotKind::Type => eq_ok,
                QuotKind::Ctor => eq_ok && check_required(prims.quot),
                QuotKind::Lift => eq_ok && check_required(prims.quot),
                QuotKind::Ind => {
                    eq_ok && check_required(prims.quot) && check_required(prims.quot_mk)
                }
            };
            if !quot_ok {
                return false;
            }
            push_expr(*ty, visited);
        }
        Decl::Definition { ty, val, all, .. }
        | Decl::Theorem { ty, val, all, .. }
        | Decl::Opaque { ty, val, all, .. } => {
            for &n in all.iter() {
                if !check_nm(n) {
                    return false;
                }
            }
            push_expr(*ty, visited);
            push_expr(*val, visited);
        }
        Decl::Inductive(info) => {
            for &n in info.all.iter().chain(info.ctors.iter()) {
                if !check_nm(n) {
                    return false;
                }
            }
            push_expr(info.ty, visited);
        }
        Decl::Constructor(info) => {
            if !check_nm(info.indep_ind) {
                return false;
            }
            push_expr(info.ty, visited);
        }
        Decl::Recursor(info) => {
            for &n in info.all.iter() {
                if !check_nm(n) {
                    return false;
                }
            }
            push_expr(info.ty, visited);
            for rule in info.rules.iter() {
                if !check_nm(rule.ctor) {
                    return false;
                }
                push_expr(rule.rhs, visited);
            }
        }
    }

    let mut checked_lit_nat = false;
    let mut checked_lit_str = false;
    let mut checked_lit_bytes = false;
    let mut checked_nat_cmp = false;
    let mut checked_nat_arith = false;
    let mut checked_ba_ops = false;

    while let Some(eid) = visited.stack.pop() {
        if (eid.0 as usize) >= expr_len {
            continue;
        }
        let hot = arena.get_expr(eid);
        match hot.tag {
            ExprTag::Const => {
                let cname = NameId(hot.a);
                if !check_nm(cname) {
                    return false;
                }
                if Some(cname) == wk.nat_beq || Some(cname) == wk.nat_ble {
                    if !checked_nat_cmp {
                        checked_nat_cmp = true;
                        for opt in [
                            wk.nat,
                            wk.nat_zero,
                            wk.nat_succ,
                            wk.bool_,
                            wk.bool_true,
                            wk.bool_false,
                        ] {
                            if !check_if_declared(opt) {
                                return false;
                            }
                        }
                    }
                } else if prims.is_nat_arith_op(cname) {
                    if !checked_nat_arith {
                        checked_nat_arith = true;
                        for opt in [wk.nat, wk.nat_zero, wk.nat_succ] {
                            if !check_if_declared(opt) {
                                return false;
                            }
                        }
                    }
                    if Some(cname) == wk.nat_sub && !check_if_declared(prims.nat_pred) {
                        return false;
                    }
                } else if prims.is_v320
                    && (Some(cname) == wk.byte_array_size
                        || Some(cname) == wk.byte_array_get_as_nat)
                    && !checked_ba_ops
                {
                    checked_ba_ops = true;
                    for opt in [wk.byte_array, wk.nat, wk.nat_zero, wk.nat_succ] {
                        if !check_if_declared(opt) {
                            return false;
                        }
                    }
                }
            }
            ExprTag::Proj => {
                let sname = NameId(hot.a);
                if !check_nm(sname) {
                    return false;
                }
                if Some(sname) == wk.string && !checked_lit_str {
                    checked_lit_str = true;
                    if !check_string_prims() {
                        return false;
                    }
                } else if Some(sname) == wk.byte_array && !checked_lit_bytes {
                    checked_lit_bytes = true;
                    if !check_byte_array_prims() {
                        return false;
                    }
                }
                push_expr(ExprId(hot.c), visited);
            }
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                push_expr(ExprId(hot.a), visited);
                push_expr(ExprId(hot.b), visited);
            }
            ExprTag::LetE => {
                push_expr(ExprId(hot.a), visited);
                push_expr(ExprId(hot.b), visited);
                push_expr(ExprId(hot.c), visited);
            }
            ExprTag::MData => {
                push_expr(ExprId(hot.a), visited);
            }
            ExprTag::LitNat => {
                if !checked_lit_nat {
                    checked_lit_nat = true;
                    for opt in [wk.nat, wk.nat_zero, wk.nat_succ] {
                        if !check_required(opt) {
                            return false;
                        }
                    }
                }
            }
            ExprTag::LitStr => {
                if !checked_lit_str {
                    checked_lit_str = true;
                    if !check_string_prims() {
                        return false;
                    }
                }
            }
            ExprTag::LitBytes => {
                if !checked_lit_bytes {
                    checked_lit_bytes = true;
                    if !check_byte_array_prims() {
                        return false;
                    }
                }
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::FVar => {}
        }
    }
    true
}

/// Convenience wrapper for checking a single declaration with a fresh visited buffer.
#[cfg(feature = "native-io")]
pub(crate) fn decl_refs_within_ancestors(
    arena: &GlobalArena,
    prims: &ImplicitPrimNames,
    decl: &Decl,
    decl_origin_by_name: &FxHashMap<NameId, usize>,
    decl_extra_owners: &FxHashMap<NameId, Vec<usize>>,
    ancestors: &ModuleAncestors,
    read_mod: usize,
) -> bool {
    let mut visited = SparseExprVisited::default();
    decl_refs_within_ancestors_with_visited(
        arena,
        prims,
        decl,
        decl_origin_by_name,
        decl_extra_owners,
        ancestors,
        read_mod,
        &mut visited,
    )
}

// Lean.Environment.subsumesInfo checks axioms with isPropCheap. A repeated
// safe header for a hidden definition is not by itself evidence of proof irrelevance.
pub(super) fn check_prop_cheap(a: &GlobalArena, ty: ExprId, before: usize) -> PropCheck {
    let mut head = a.get_expr(ty);
    while head.tag == ExprTag::ForallE {
        head = a.get_expr(ExprId(head.b));
    }
    let mut argc = 0;
    while head.tag == ExprTag::App {
        argc += 1;
        head = a.get_expr(ExprId(head.a));
    }
    if head.tag != ExprTag::Const {
        return PropCheck::NotProp;
    }
    let Some(id) = a.get_decl_id(NameId(head.a)) else {
        return PropCheck::UnknownHead;
    };
    if id.0 as usize >= before {
        return PropCheck::UnknownHead;
    }
    let mut pred = a.get_expr(decl_type(a.get_decl(id)));
    for _ in 0..argc {
        if pred.tag != ExprTag::ForallE {
            return PropCheck::NotProp;
        }
        pred = a.get_expr(ExprId(pred.b));
    }
    if pred.tag == ExprTag::Sort && LevelId(pred.a) == LevelId::ZERO {
        PropCheck::IsProp
    } else {
        PropCheck::NotProp
    }
}

fn is_prop_cheap(a: &GlobalArena, ty: ExprId, before: usize) -> bool {
    check_prop_cheap(a, ty, before) == PropCheck::IsProp
}

#[cfg(feature = "native-io")]
fn origin_of(origins: &[(u32, usize)], idx: usize) -> usize {
    let pos = origins.partition_point(|&(start, _)| (start as usize) <= idx);
    debug_assert!(pos > 0);
    origins[pos - 1].1
}

#[inline]
fn expr_eq(a: &GlobalArena, x: ExprId, y: ExprId) -> bool {
    x == y || super::equiv::expr_alpha_equiv(a, x, a, y)
}

fn same_theorem_signature(a: &GlobalArena, first: &Decl, second: &Decl) -> bool {
    if !expr_eq(a, decl_type(first), decl_type(second)) {
        return false;
    }
    matches!(
        (first, second),
        (
            Decl::Theorem {
                level_params: p,
                all,
                ..
            },
            Decl::Theorem {
                level_params: q,
                all: others,
                ..
            },
        ) if p == q && all == others
    )
}

fn push_extra_theorem_dedup_pos(
    a: &GlobalArena,
    extras: &mut Vec<Decl>,
    decl: &Decl,
) -> Option<usize> {
    let Decl::Theorem {
        name,
        level_params,
        ty,
        val,
        all,
    } = decl
    else {
        return None;
    };
    if let Some(pos) = extras.iter().position(|ex| {
        matches!(
            ex,
            Decl::Theorem {
                name: en,
                level_params: elp,
                ty: ety,
                val: eval,
                all: eall,
            } if en == name
                && elp == level_params
                && expr_eq(a, *ety, *ty)
                && expr_eq(a, *eval, *val)
                && eall == all
        )
    }) {
        return Some(pos);
    }
    extras.push(decl.clone());
    None
}

fn push_extra_theorem_dedup(a: &GlobalArena, extras: &mut Vec<Decl>, decl: &Decl) {
    let _ = push_extra_theorem_dedup_pos(a, extras, decl);
}

fn subsumes(a: &GlobalArena, first: &Decl, second: &Decl, before: usize) -> bool {
    if !expr_eq(a, decl_type(first), decl_type(second)) {
        return false;
    }
    match (first, second) {
        (
            Decl::Theorem {
                level_params: p,
                val: v1,
                all,
                ..
            },
            Decl::Theorem {
                level_params: q,
                val: v2,
                all: others,
                ..
            },
        ) => p == q && all == others && expr_eq(a, *v1, *v2),
        (
            Decl::Theorem {
                level_params: p,
                all,
                ..
            },
            Decl::Axiom {
                name,
                level_params: q,
                is_unsafe: false,
                ..
            },
        ) => p == q && all.as_ref() == [*name],
        (
            Decl::Axiom {
                level_params: p,
                is_unsafe: x,
                ty,
                ..
            },
            Decl::Axiom {
                level_params: q,
                is_unsafe: y,
                ..
            },
        ) => p == q && x == y && is_prop_cheap(a, *ty, before),
        _ => false,
    }
}

/// Rollback-safe metadata produced when merging a `.kproof` overlay onto a pre-verified base.
#[derive(Clone, Debug, Default)]
pub struct ReexportMergeDelta {
    /// Re-exported theorems matching a verified base theorem's signature but carrying a distinct
    /// proof body (`val`) that must still be type-checked and axiom-audited without mutating base.
    pub extra_theorems: Vec<Decl>,
    /// Base `Axiom` slots temporarily upgraded to `Theorem` by the overlay, stored as
    /// `(base_decl_idx, original_decl)` for exact restoration on rollback.
    pub upgraded_base_undo: Vec<(usize, Decl)>,
}

impl ReexportMergeDelta {
    /// Restore any temporarily upgraded base declarations back to their pre-overlay state.
    pub fn restore_base(&mut self, a: &mut GlobalArena) {
        for (idx, decl) in self.upgraded_base_undo.drain(..).rev() {
            if idx < a.decls.len() {
                a.decls[idx] = decl;
            }
        }
    }

    /// Smallest upgraded base `DeclId` (if any), used to tighten session cache invalidation.
    pub fn min_upgraded_decl_id(&self) -> Option<u32> {
        self.upgraded_base_undo
            .iter()
            .map(|(idx, _)| *idx as u32)
            .min()
    }
}

/// Like `merge_reexports`, but preserves `a.decls[..start]` for daemon rollback safety:
/// - Validates all suffix decisions in a pure read-only pass before mutating `a` (100% atomic on Err).
/// - Identical base theorems/axioms are dropped without mutating `a.decls[..start]`.
/// - Re-exported theorems with a different proof term are collected in `extra_theorems`.
/// - Base `Axiom` -> `Theorem` upgrades are recorded in `upgraded_base_undo`.
#[cfg(test)]
pub(crate) fn merge_reexports_daemon(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
) -> Result<ReexportMergeDelta> {
    merge_reexports_daemon_with_demoted(a, start, first_block, None)
}

/// Like `merge_reexports`, preserving `a.decls[..start]` for daemon rollback safety, and
/// additionally accepting `demoted_theorem_slots` (base slots whose original `Decl::Theorem`
/// proof bodies were verified and demoted to `Decl::Axiom` stubs by `--lazy-proofs`) so `.kproof`
/// re-exports preserve exact parity with non-lazy mode.
pub(crate) fn merge_reexports_daemon_with_demoted(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
    demoted_theorem_slots: Option<&FxHashSet<usize>>,
) -> Result<ReexportMergeDelta> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        return Ok(ReexportMergeDelta::default());
    }
    enum Step {
        Keep,
        Upgrade { orig_first: usize },
        ExtraThm,
        Drop,
    }
    // Phase 1: Pure read-only validation so any conflict leaves `a` completely untouched.
    let mut winner: FxHashMap<usize, usize> = FxHashMap::default();
    let mut steps = Vec::with_capacity(end - start);
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let Some(first_id) = a.get_decl_id(name) else {
            return Err(format_error("missing declaration index"));
        };
        let first = first_id.0 as usize;
        if first == read {
            steps.push(Step::Keep);
            write += 1;
        } else {
            let cur = winner.get(&first).copied().unwrap_or(first);
            if first >= start {
                if subsumes(a, &a.decls[read], &a.decls[cur], read) {
                    winner.insert(first, read);
                    steps.push(Step::Upgrade { orig_first: first });
                } else if subsumes(a, &a.decls[cur], &a.decls[read], read) {
                    steps.push(Step::Drop);
                } else {
                    return Err(KernelError::new(
                        "olean_duplicate_constant",
                        a.format_name(name),
                    ));
                }
            } else if demoted_theorem_slots.is_some_and(|s| s.contains(&first)) {
                match (&a.decls[cur], &a.decls[read]) {
                    (
                        Decl::Axiom {
                            level_params: p,
                            ty: base_ty,
                            is_unsafe: false,
                            ..
                        },
                        Decl::Theorem {
                            level_params: q,
                            ty: overlay_ty,
                            ..
                        },
                    ) if p == q && expr_eq(a, *base_ty, *overlay_ty) => {
                        steps.push(Step::ExtraThm);
                    }
                    (
                        Decl::Axiom {
                            level_params: p,
                            ty: base_ty,
                            is_unsafe: false,
                            ..
                        },
                        Decl::Axiom {
                            level_params: q,
                            ty: overlay_ty,
                            is_unsafe: false,
                            ..
                        },
                    ) if p == q && expr_eq(a, *base_ty, *overlay_ty) => {
                        steps.push(Step::Drop);
                    }
                    _ => {
                        return Err(KernelError::new(
                            "olean_duplicate_constant",
                            a.format_name(name),
                        ));
                    }
                }
            } else if subsumes(a, &a.decls[cur], &a.decls[read], read) {
                steps.push(Step::Drop);
            } else if same_theorem_signature(a, &a.decls[cur], &a.decls[read]) {
                steps.push(Step::ExtraThm);
            } else if subsumes(a, &a.decls[read], &a.decls[cur], read) {
                winner.insert(first, read);
                steps.push(Step::Upgrade { orig_first: first });
            } else {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    a.format_name(name),
                ));
            }
        }
    }
    boundaries.push(write as u32);

    // Phase 2: Infallible in-place commit.
    let mut delta = ReexportMergeDelta::default();
    let mut upgraded_seen = FxHashSet::default();
    let mut commit_write = start;
    for (offset, step) in steps.into_iter().enumerate() {
        let read = start + offset;
        match step {
            Step::Keep => {
                let name = a.decls[read].name();
                a.decls.swap(read, commit_write);
                a.decl_by_name.insert(name, DeclId(commit_write as u32));
                commit_write += 1;
            }
            Step::Upgrade { orig_first } => {
                let slot = if orig_first < start {
                    if upgraded_seen.insert(orig_first) {
                        delta
                            .upgraded_base_undo
                            .push((orig_first, a.decls[orig_first].clone()));
                    }
                    orig_first
                } else {
                    boundaries[orig_first - start] as usize
                };
                a.decls.swap(slot, read);
            }
            Step::ExtraThm => {
                delta.extra_theorems.push(a.decls[read].clone());
            }
            Step::Drop => {}
        }
    }
    debug_assert_eq!(commit_write, write);
    a.decls.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    Ok(delta)
}

// Compact only the newly appended suffix. Moving a canonical theorem into the
// previous slot preserves DeclIds already referenced by earlier modules.
// Uses a two-phase validate-then-commit pass so any error leaves `a` untouched.
pub(crate) fn merge_reexports(a: &mut GlobalArena, start: usize, first_block: usize) -> Result<()> {
    let end = a.num_decls();
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        return Ok(());
    }
    enum Step {
        Keep,
        Upgrade { orig_first: usize },
        ExtraThm,
        Drop,
    }
    // Phase 1: Pure read-only validation so any conflict leaves `a` completely untouched.
    let mut winner: FxHashMap<usize, usize> = FxHashMap::default();
    let mut steps = Vec::with_capacity(end - start);
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let first = a
            .get_decl_id(name)
            .ok_or_else(|| format_error("missing declaration index"))?
            .0 as usize;
        if first == read {
            steps.push(Step::Keep);
            write += 1;
        } else {
            let cur = winner.get(&first).copied().unwrap_or(first);
            if subsumes(a, &a.decls[read], &a.decls[cur], read) {
                winner.insert(first, read);
                steps.push(Step::Upgrade { orig_first: first });
            } else if subsumes(a, &a.decls[cur], &a.decls[read], read) {
                steps.push(Step::Drop);
            } else if same_theorem_signature(a, &a.decls[cur], &a.decls[read]) {
                steps.push(Step::ExtraThm);
            } else {
                return Err(KernelError::new(
                    "olean_duplicate_constant",
                    a.format_name(name),
                ));
            }
        }
    }
    boundaries.push(write as u32);

    // Phase 2: Infallible in-place commit.
    let mut commit_write = start;
    for (offset, step) in steps.into_iter().enumerate() {
        let read = start + offset;
        match step {
            Step::Keep => {
                let name = a.decls[read].name();
                a.decls.swap(read, commit_write);
                a.decl_by_name.insert(name, DeclId(commit_write as u32));
                commit_write += 1;
            }
            Step::Upgrade { orig_first } => {
                let slot = if orig_first < start {
                    orig_first
                } else {
                    boundaries[orig_first - start] as usize
                };
                a.decls.swap(slot, read);
            }
            Step::ExtraThm => {
                let extra = a.decls[read].clone();
                let mut extras = std::mem::take(&mut a.extra_theorems);
                push_extra_theorem_dedup(a, &mut extras, &extra);
                a.extra_theorems = extras;
            }
            Step::Drop => {}
        }
    }
    debug_assert_eq!(commit_write, write);
    a.decls.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    Ok(())
}

/// Associative re-export reconciliation for contiguous sub-range merges.
///
/// Matches `merge_reexports` identically while preserving exact originating module
/// indices and deferring `isPropCheap` checks whose head predicate has not yet appeared
/// in a non-prefix sub-range `[l..r)` with `l > 0`.
#[cfg(feature = "native-io")]
#[allow(clippy::too_many_arguments)]
pub(super) fn merge_reexports_range(
    a: &mut GlobalArena,
    start: usize,
    first_block: usize,
    dst_is_global_prefix: bool,
    dst_origins: &mut Vec<(u32, usize)>,
    src_origins: &[(u32, usize)],
    deferred: &mut Vec<DeferredPropCheck>,
    upgraded_from_axiom: &mut Vec<DeferredPropCheck>,
    decl_is_demoted: &mut Vec<bool>,
    extra_theorem_origins: &mut Vec<ExtraTheoremOrigin>,
    decl_extra_owners: &mut FxHashMap<NameId, Vec<usize>>,
    is_dirty_module: Option<&[bool]>,
    module_ancestors: Option<&ModuleAncestors>,
    common_cached_witness: &mut Option<Vec<u64>>,
    needs_full_cached_theorems: &mut bool,
    has_cross_module_axiom_collision: &mut bool,
    has_non_ancestor_extra_theorems: &mut bool,
) -> std::result::Result<usize, (usize, KernelError)> {
    let end = a.num_decls();
    debug_assert_eq!(decl_is_demoted.len(), end);
    if (start..end).all(|i| a.get_decl_id(a.decls[i].name()) == Some(DeclId(i as u32))) {
        dst_origins.reserve(src_origins.len());
        for &(off, module) in src_origins {
            dst_origins.push((off + start as u32, module));
        }
        return Ok(0);
    }
    let has_any_demoted = decl_is_demoted.iter().any(|&d| d);
    let mut cross_module_upgrades = 0usize;
    let mut boundaries = Vec::with_capacity(end - start + 1);
    let mut write = start;
    for read in start..end {
        boundaries.push(write as u32);
        let name = a.decls[read].name();
        let read_mod = origin_of(src_origins, read - start);
        let first = a
            .get_decl_id(name)
            .ok_or_else(|| (read_mod, format_error("missing declaration index")))?
            .0 as usize;
        if first == read {
            a.decls.swap(read, write);
            decl_is_demoted.swap(read, write);
            a.decl_by_name.insert(name, DeclId(write as u32));
            write += 1;
            continue;
        }
        let first_mod = if first < start {
            origin_of(dst_origins, first)
        } else {
            origin_of(src_origins, first - start)
        };
        let first_demoted = decl_is_demoted[first];
        let read_demoted = decl_is_demoted[read];
        let first_is_cached =
            is_dirty_module.is_some_and(|d| !d.get(first_mod).copied().unwrap_or(true));
        let read_is_cached =
            is_dirty_module.is_some_and(|d| !d.get(read_mod).copied().unwrap_or(true));
        let is_ancestor = module_ancestors.is_some_and(|anc| anc.is_ancestor(first_mod, read_mod));

        if first_demoted || read_demoted {
            let sig_ok = match (&a.decls[first], &a.decls[read]) {
                (
                    Decl::Axiom {
                        level_params: p,
                        ty: first_ty,
                        is_unsafe: false,
                        ..
                    },
                    Decl::Theorem {
                        level_params: q,
                        ty: read_ty,
                        ..
                    },
                )
                | (
                    Decl::Axiom {
                        level_params: p,
                        ty: first_ty,
                        is_unsafe: false,
                        ..
                    },
                    Decl::Axiom {
                        level_params: q,
                        ty: read_ty,
                        is_unsafe: false,
                        ..
                    },
                )
                | (
                    Decl::Theorem {
                        level_params: p,
                        ty: first_ty,
                        ..
                    },
                    Decl::Axiom {
                        level_params: q,
                        ty: read_ty,
                        is_unsafe: false,
                        ..
                    },
                ) => p == q && expr_eq(a, *first_ty, *read_ty),
                _ => false,
            };
            if !sig_ok {
                return Err((
                    read_mod,
                    KernelError::new("olean_duplicate_constant", a.format_name(name)),
                ));
            }
            let first_is_cached_thm = first_demoted
                || (first_is_cached && matches!(a.decls[first], Decl::Theorem { .. }));
            let read_is_cached_thm =
                read_demoted || (read_is_cached && matches!(a.decls[read], Decl::Theorem { .. }));
            // Exact per-slot demotion + GLOBAL running cached-witness intersection:
            // ONLY when BOTH sides are verified cached `Decl::Theorem`s (NEVER a real `Decl::Axiom`),
            // BOTH modules are cached with valid Merkle certs, signatures match identically
            // (`sig_ok`), AND there exists at least one SINGLE genuinely cached module `c` whose
            // prior verified closure simultaneously contains BOTH endpoints of EVERY cached-cached
            // theorem collision in the entire closure (defeating multi-collision cycles like
            // `Base(T1, T2) -> Mid1(T2 := T1), Mid2(T1 := T2) -> dirty Top` where pairwise
            // witnesses exist but no single cached module witnessed both collisions together),
            // treat the collision as benign.
            // Every other collision touching a demoted slot fails closed via
            // `needs_full_cached_theorems = true` (full re-decode + full check).
            let still_witnessed =
                if first_is_cached && read_is_cached && first_is_cached_thm && read_is_cached_thm {
                    if first_mod == read_mod {
                        true
                    } else {
                        module_ancestors.is_some_and(|anc| {
                            anc.intersect_cached_witness(first_mod, read_mod, common_cached_witness)
                        })
                    }
                } else {
                    false
                };
            let benign_both_cached_theorems = first_is_cached
                && read_is_cached
                && first_is_cached_thm
                && read_is_cached_thm
                && still_witnessed;
            if !benign_both_cached_theorems {
                *needs_full_cached_theorems = true;
                if matches!(a.decls[read], Decl::Theorem { .. }) {
                    let extra = a.decls[read].clone();
                    let mut extras = std::mem::take(&mut a.extra_theorems);
                    let existing = push_extra_theorem_dedup_pos(a, &mut extras, &extra);
                    a.extra_theorems = extras;
                    if existing.is_none() {
                        extra_theorem_origins.push(ExtraTheoremOrigin {
                            read_mod,
                            first_mod,
                            is_ancestor,
                        });
                    }
                    if !is_ancestor {
                        *has_non_ancestor_extra_theorems = true;
                    }
                }
            }
        } else if subsumes(a, &a.decls[read], &a.decls[first], read) {
            let is_axiom_upgrade = matches!(a.decls[first], Decl::Axiom { .. })
                && matches!(a.decls[read], Decl::Theorem { .. });
            if is_axiom_upgrade {
                cross_module_upgrades += 1;
                *needs_full_cached_theorems = true;
                *has_cross_module_axiom_collision = true;
                if !dst_is_global_prefix {
                    upgraded_from_axiom.push(DeferredPropCheck {
                        name,
                        ty: decl_type(&a.decls[first]),
                        module: first_mod,
                    });
                }
            } else if matches!(a.decls[first], Decl::Theorem { .. })
                && matches!(a.decls[read], Decl::Theorem { .. })
                && read_mod != first_mod
            {
                let owners = decl_extra_owners.entry(name).or_default();
                if !owners.contains(&read_mod) {
                    owners.push(read_mod);
                }
            }
            a.decls.swap(first, read);
            decl_is_demoted.swap(first, read);
        } else if subsumes(a, &a.decls[first], &a.decls[read], read) {
            // Subsumed (identical proof body, theorem subsuming axiom, or matching Prop axiom).
            match (&a.decls[first], &a.decls[read]) {
                (Decl::Theorem { .. }, Decl::Axiom { .. }) => {
                    *has_cross_module_axiom_collision = true;
                    if has_any_demoted {
                        *needs_full_cached_theorems = true;
                    }
                }
                (Decl::Axiom { .. }, Decl::Axiom { .. }) => {
                    *has_cross_module_axiom_collision = true;
                }
                (Decl::Theorem { .. }, Decl::Theorem { .. }) if read_mod != first_mod => {
                    let owners = decl_extra_owners.entry(name).or_default();
                    if !owners.contains(&read_mod) {
                        owners.push(read_mod);
                    }
                }
                _ => {}
            }
        } else if same_theorem_signature(a, &a.decls[first], &a.decls[read]) {
            if read_mod != first_mod {
                let owners = decl_extra_owners.entry(name).or_default();
                if !owners.contains(&read_mod) {
                    owners.push(read_mod);
                }
            }
            let extra = a.decls[read].clone();
            let mut extras = std::mem::take(&mut a.extra_theorems);
            let existing = push_extra_theorem_dedup_pos(a, &mut extras, &extra);
            a.extra_theorems = extras;
            match existing {
                None => {
                    extra_theorem_origins.push(ExtraTheoremOrigin {
                        read_mod,
                        first_mod,
                        is_ancestor,
                    });
                }
                Some(pos) => {
                    if let Some(prev) = extra_theorem_origins.get(pos) {
                        if !module_ancestors
                            .is_some_and(|anc| anc.is_ancestor(prev.read_mod, read_mod))
                        {
                            *has_non_ancestor_extra_theorems = true;
                        }
                    } else {
                        *has_non_ancestor_extra_theorems = true;
                    }
                }
            }
        } else {
            let defer_axiom = !dst_is_global_prefix
                && expr_eq(a, decl_type(&a.decls[first]), decl_type(&a.decls[read]))
                && matches!(
                    (&a.decls[first], &a.decls[read]),
                    (
                        Decl::Axiom {
                            level_params: p,
                            is_unsafe: x,
                            ty,
                            ..
                        },
                        Decl::Axiom {
                            level_params: q,
                            is_unsafe: y,
                            ..
                        },
                    ) if p == q
                        && x == y
                        && check_prop_cheap(a, *ty, read) == PropCheck::UnknownHead
                );
            if defer_axiom {
                *has_cross_module_axiom_collision = true;
                deferred.push(DeferredPropCheck {
                    name,
                    ty: decl_type(&a.decls[read]),
                    module: read_mod,
                });
            } else {
                return Err((
                    read_mod,
                    KernelError::new("olean_duplicate_constant", a.format_name(name)),
                ));
            }
        }
    }
    boundaries.push(write as u32);
    a.decls.truncate(write);
    decl_is_demoted.truncate(write);
    for span in &mut a.inductive_blocks[first_block..] {
        for edge in [
            &mut span.types_start,
            &mut span.types_end,
            &mut span.ctors_start,
            &mut span.ctors_end,
            &mut span.recs_start,
            &mut span.recs_end,
        ] {
            *edge = boundaries[*edge as usize - start];
        }
    }
    let src_len = (end - start) as u32;
    for (idx, &(off, module)) in src_origins.iter().enumerate() {
        let next_off = src_origins.get(idx + 1).map_or(src_len, |&(next, _)| next);
        let new_start = boundaries[off as usize];
        let new_end = boundaries[next_off as usize];
        if new_start < new_end {
            dst_origins.push((new_start, module));
        }
    }
    Ok(cross_module_upgrades)
}

pub use crate::axiom_audit::{
    collect_all_axioms as collect_arena_axioms, collect_transitive_axioms_for_roots,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BinderInfo, LevelId};

    #[test]
    fn issue391_p1_transitive_axioms_cover_lit_nat_lit_str_nat_beq_and_base_extra_theorems() {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let n_sorry = a.intern_name_str(NameId::ANONYMOUS, "sorryAx");
        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_bool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_str = a.intern_name_str(NameId::ANONYMOUS, "String");
        let n_beq = a.intern_name_str(n_nat, "beq");
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let n_lit_nat_thm = a.intern_name_str(NameId::ANONYMOUS, "LitNatThm");
        let n_lit_str_thm = a.intern_name_str(NameId::ANONYMOUS, "LitStrThm");
        let n_beq_thm = a.intern_name_str(NameId::ANONYMOUS, "BeqThm");
        let n_reexp_thm = a.intern_name_str(NameId::ANONYMOUS, "ReexpThm");
        let n_user = a.intern_name_str(NameId::ANONYMOUS, "UserThm");

        let e_sorry = a.intern_const(n_sorry, &[]);
        let e_p = a.intern_const(n_p, &[]);
        let e_beq = a.intern_const(n_beq, &[]);
        let e_lit_nat = a.intern_nat_u64(42);
        let e_lit_str = a.intern_str("hi");

        a.push_decl(Decl::Axiom {
            name: n_sorry,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        // Forged/axiom-tainted `Nat`, `String`, and `Bool` types to verify implicit reachability.
        a.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_str,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_bool,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Theorem {
            name: n_beq,
            level_params: Box::default(),
            ty: e_p,
            val: e_p,
            all: Box::new([n_beq]),
        });
        a.push_decl(Decl::Theorem {
            name: n_lit_nat_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_lit_nat,
            all: Box::new([n_lit_nat_thm]),
        });
        a.push_decl(Decl::Theorem {
            name: n_lit_str_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_lit_str,
            all: Box::new([n_lit_str_thm]),
        });
        a.push_decl(Decl::Theorem {
            name: n_beq_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_beq,
            all: Box::new([n_beq_thm]),
        });
        // Base `ReexpThm` has clean primary proof `P`, but an alternate proof in
        // `arena.extra_theorems` referencing `sorryAx`!
        let b0 = a.intern_bvar(0);
        let lam_p = a.intern_lam(NameId::ANONYMOUS, prop, b0, BinderInfo::Default);
        a.push_decl(Decl::Theorem {
            name: n_reexp_thm,
            level_params: Box::default(),
            ty: e_p,
            val: lam_p,
            all: Box::new([n_reexp_thm]),
        });
        a.extra_theorems.push(Decl::Theorem {
            name: n_reexp_thm,
            level_params: Box::default(),
            ty: e_p,
            val: e_sorry,
            all: Box::new([n_reexp_thm]),
        });
        let e_reexp = a.intern_const(n_reexp_thm, &[]);
        a.push_decl(Decl::Theorem {
            name: n_user,
            level_params: Box::default(),
            ty: e_p,
            val: e_reexp,
            all: Box::new([n_user]),
        });

        let ax_nat = collect_transitive_axioms_for_roots(&a, &[n_lit_nat_thm], &[]);
        assert!(
            ax_nat.iter().any(|x| x == "Nat"),
            "LitNat must reach Nat: {ax_nat:?}"
        );

        let ax_str = collect_transitive_axioms_for_roots(&a, &[n_lit_str_thm], &[]);
        assert!(
            ax_str.iter().any(|x| x == "String"),
            "LitStr must reach String: {ax_str:?}"
        );
        assert!(
            ax_str.iter().any(|x| x == "Nat"),
            "LitStr must reach Nat: {ax_str:?}"
        );

        let ax_beq = collect_transitive_axioms_for_roots(&a, &[n_beq_thm], &[]);
        assert!(
            ax_beq.iter().any(|x| x == "Bool"),
            "Nat.beq must reach Bool: {ax_beq:?}"
        );

        let ax_reexp = collect_transitive_axioms_for_roots(&a, &[n_user], &[]);
        assert!(
            ax_reexp.iter().any(|x| x == "sorryAx"),
            "arena.extra_theorems must be traversed for reachable roots: {ax_reexp:?}"
        );
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn round4_global_cached_witness_intersection_collapses_disjoint_pairwise_witnesses() {
        // DAG: Base(0, cached) -> Mid1(1, cached), Mid2(2, cached) -> Top(3, dirty).
        let order = vec![
            "Base".to_string(),
            "Mid1".to_string(),
            "Mid2".to_string(),
            "Top".to_string(),
        ];
        let imports: [&[String]; 4] = [
            &[],
            &["Base".to_string()],
            &["Base".to_string()],
            &["Mid1".to_string(), "Mid2".to_string()],
        ];
        let is_cached = [true, true, true, false];
        let anc = ModuleAncestors::build_with_cached(&order, |i| imports[i], &is_cached);

        let mut witness = None;
        // First collision (Base, Mid1) is witnessed by {Mid1}.
        assert!(anc.intersect_cached_witness(0, 1, &mut witness));
        // Second collision (Base, Mid2) has witness {Mid2}; {Mid1} ∩ {Mid2} == ∅ -> false!
        assert!(!anc.intersect_cached_witness(0, 2, &mut witness));

        // When Top itself is cached (e.g. dirty UserLeaf(4) importing cached Top(3)),
        // {Top} witnesses BOTH collisions simultaneously!
        let order2 = vec![
            "Base".to_string(),
            "Mid1".to_string(),
            "Mid2".to_string(),
            "Top".to_string(),
            "UserLeaf".to_string(),
        ];
        let imports2: [&[String]; 5] = [
            &[],
            &["Base".to_string()],
            &["Base".to_string()],
            &["Mid1".to_string(), "Mid2".to_string()],
            &["Top".to_string()],
        ];
        let is_cached2 = [true, true, true, true, false];
        let anc2 = ModuleAncestors::build_with_cached(&order2, |i| imports2[i], &is_cached2);
        let mut witness2 = None;
        assert!(anc2.intersect_cached_witness(0, 1, &mut witness2));
        assert!(anc2.intersect_cached_witness(0, 2, &mut witness2));
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn round4_implicit_nat_beq_bool_and_quot_eq_checked_without_explicit_syntax_ref() {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = a.intern_name_str(n_nat, "zero");
        let n_succ = a.intern_name_str(n_nat, "succ");
        let n_beq = a.intern_name_str(n_nat, "beq");
        let n_bool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let n_true = a.intern_name_str(n_bool, "true");
        let n_false = a.intern_name_str(n_bool, "false");
        let n_eq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_eq_refl = a.intern_name_str(n_eq, "refl");
        let n_quot = a.intern_name_str(NameId::ANONYMOUS, "Quot");
        let n_thm = a.intern_name_str(NameId::ANONYMOUS, "uses_beq");

        let e_beq = a.intern_const(n_beq, &[]);
        for (nm, ty) in [
            (n_nat, prop),
            (n_zero, prop),
            (n_succ, prop),
            (n_beq, prop),
            (n_bool, prop),
            (n_true, prop),
            (n_false, prop),
        ] {
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty,
                is_unsafe: false,
            });
        }
        a.push_decl(Decl::Inductive(crate::types::InductiveInfo {
            name: n_eq,
            level_params: Box::default(),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_eq]),
            ctors: Box::new([n_eq_refl]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }));
        a.push_decl(Decl::Axiom {
            name: n_eq_refl,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let thm_decl = Decl::Theorem {
            name: n_thm,
            level_params: Box::default(),
            ty: prop,
            val: e_beq,
            all: Box::new([n_thm]),
        };
        let quot_decl = Decl::Quot {
            name: n_quot,
            level_params: Box::default(),
            ty: prop,
            kind: QuotKind::Type,
        };
        a.push_decl(thm_decl.clone());
        a.push_decl(quot_decl.clone());

        // Base(0): Nat, Nat.zero, Nat.succ, Nat.beq
        // SibA(1, imports Base): Bool, Bool.true, Bool.false, Eq, Eq.refl
        // SibB(2, imports Base ONLY): uses_beq (mentions ONLY Nat.beq!), Quot (mentions ZERO Eq!)
        let order = vec!["Base".to_string(), "SibA".to_string(), "SibB".to_string()];
        let imports: [&[String]; 3] = [&[], &["Base".to_string()], &["Base".to_string()]];
        let anc = ModuleAncestors::build(&order, |i| imports[i]);
        let mut origins: FxHashMap<NameId, usize> = FxHashMap::default();
        for n in [n_nat, n_zero, n_succ, n_beq] {
            origins.insert(n, 0);
        }
        for n in [n_bool, n_true, n_false, n_eq, n_eq_refl] {
            origins.insert(n, 1);
        }
        origins.insert(n_thm, 2);
        origins.insert(n_quot, 2);

        let prims = ImplicitPrimNames::from_arena(&a);
        let empty_extra = FxHashMap::default();
        assert!(
            !decl_refs_within_ancestors(&a, &prims, &thm_decl, &origins, &empty_extra, &anc, 2),
            "Nat.beq in SibB MUST fail ancestor check when Bool lives in unimported SibA"
        );
        assert!(
            !decl_refs_within_ancestors(&a, &prims, &quot_decl, &origins, &empty_extra, &anc, 2),
            "Decl::Quot(Type) in SibB MUST fail ancestor check when Eq lives in unimported SibA"
        );
    }
}
