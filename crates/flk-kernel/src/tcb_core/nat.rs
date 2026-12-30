//! Native `Nat` arithmetic & `Nat`/`String` literal expansion for `kernel_v2`.
//!
//! Strictly implements Lean 4's exact 14 native binary `Nat` operations plus
//! `Nat.succ` (never accelerating `Nat.log2` or `Nat.pred` on the regular
//! conversion path). Delegates heavy big-integer arithmetic directly to
//! `crate::nat_fast` (64-bit Karatsuba/NTT/GCD/div/rem, zero extra crates).

use num_bigint::BigUint;
use num_traits::ToPrimitive;

use crate::nat_fast::{self, NatVal};
use crate::source::{
    DeclKind, List, Name, ProgramView, SrcExpr, E, TAG_APP, TAG_BVAR, TAG_CONST, TAG_PI, TAG_SORT,
};
use crate::{Check, V2Error, Val, ABS, MAX_NATIVE_OS_DEPTH, NATIVE_DEPTH_LIMIT, R, V};

/// Unified native `Nat` bit-width cap shared with `crate::nat_fast::MAX_NAT_RESULT_BITS`
/// (`16,777,216` bits = `2 MiB`), preventing OOM-abort DoS on adversarial huge shifts/powers/products.
pub(crate) const MAX_BITS: u64 = nat_fast::MAX_NAT_RESULT_BITS;

#[inline]
pub(crate) fn shift_count(bits: u64, count: u64) -> Option<u32> {
    if bits == 0 {
        return Some(0);
    }
    let k = u32::try_from(count).ok()?;
    bits.checked_add(count)
        .is_some_and(|total| total <= MAX_BITS)
        .then_some(k)
}

#[inline]
pub(crate) fn power_count(bits: u64, count: u32) -> Option<u32> {
    if bits <= 1 || count == 0 {
        return Some(count);
    }
    // Lower bound: a >= 2^(bits - 1) => bits(a^count) >= (bits - 1) * count + 1.
    // Exact bit cap is enforced by `nat_fast::checked_pow` / `pow_big_u32_ref`.
    (bits - 1)
        .checked_mul(u64::from(count))
        .is_some_and(|lb| lb < MAX_BITS)
        .then_some(count)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NatStep {
    /// Natively reduced to a concrete `Nat` or `Bool` value.
    Reduced(V),
    /// Oversized stuck `Nat.sub <stuck> <huge>`: keep the application un-unfolded for
    /// congruence instead of unrolling thousands of `Nat.pred` / `Nat.brecOn` frames.
    DeferDelta,
    /// Not natively reducible: fall through to normal `delta` unfolding.
    Fallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NatOp {
    Add,
    Sub,
    Mul,
    Pow,
    Div,
    Mod,
    Gcd,
    Beq,
    Ble,
    And,
    Or,
    Xor,
    Shl,
    Shr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StdlibCandidate {
    Ite,
    Dite,
    ListLength,
    ListGet,
    ListGetBang,
    ListGetOpt,
    ListGetLast,
    NatLog2,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Primitives {
    pub(crate) nat: Name,
    pub(crate) zero: Name,
    pub(crate) succ: Name,
    pub(crate) nat_rec: Name,
    pub(crate) nat_pred: Name,
    pub(crate) string: Name,
    pub(crate) char_ty: Name,
    pub(crate) char_of_nat: Name,
    pub(crate) list: Name,
    pub(crate) list_nil: Name,
    pub(crate) list_cons: Name,
    pub(crate) list_rec: Name,
    pub(crate) list_brec_on: Name,
    pub(crate) decidable: Name,
    pub(crate) decidable_intro: Name,
    pub(crate) decidable_is_false: Name,
    pub(crate) decidable_is_true: Name,
    pub(crate) decidable_rec: Name,
    pub(crate) option: Name,
    pub(crate) option_none: Name,
    pub(crate) option_some: Name,
    pub(crate) fin: Name,
    pub(crate) fin_mk: Name,
    pub(crate) pprod: Name,
    pub(crate) pprod_mk: Name,
    pub(crate) punit_unit: Name,
    pub(crate) string_mk: Name,
    pub(crate) string_of_list: Name,
    pub(crate) string_of_byte_array: Name,
    pub(crate) byte_array: Name,
    pub(crate) byte_array_size: Name,
    pub(crate) byte_array_get_as_nat: Name,
    pub(crate) array: Name,
    pub(crate) array_mk: Name,
    pub(crate) uint8: Name,
    pub(crate) uint8_of_nat: Name,
    pub(crate) is_valid_utf8: Name,
    pub(crate) bool_ty: Name,
    pub(crate) yes: Name,
    pub(crate) no: Name,
    pub(crate) eq_refl: Name,
    pub(crate) nat_canonical: bool,
    pub(crate) bool_canonical: bool,
    pub(crate) fin_canonical: bool,
    pub(crate) min_op: Name,
    pub(crate) max_op: Name,
    pub(crate) ops_slot: [u8; 64],
    pub(crate) ops_len: u8,
    pub(crate) ops_names: [Name; 16],
    pub(crate) ops_vals: [NatOp; 16],
    pub(crate) ops_overflow: Vec<(Name, NatOp)>,
    pub(crate) stdlib_bloom: u64,
    pub(crate) stdlib_len: u8,
    pub(crate) stdlib_names: [Name; 12],
    pub(crate) stdlib_kinds: [StdlibCandidate; 12],
    pub(crate) verify_cache_rate: u32,
}

impl Primitives {
    const OPS_SLOT_EMPTY: u8 = 0xFE;
    const OPS_SLOT_COLLISION: u8 = 0xFF;

    #[inline(always)]
    fn op_slot_bucket(n: Name) -> usize {
        (n.wrapping_mul(0x9e37_79b1) >> 26) as usize
    }

    #[inline(always)]
    fn record_op_slot(ops_slot: &mut [u8; 64], n: Name, slot_val: u8) {
        let b = Self::op_slot_bucket(n);
        let cur = ops_slot[b];
        if cur == Self::OPS_SLOT_EMPTY || cur == slot_val {
            ops_slot[b] = slot_val;
        } else {
            ops_slot[b] = Self::OPS_SLOT_COLLISION;
        }
    }

    #[inline(always)]
    fn op_bloom_mask(n: Name) -> u64 {
        let h = n.wrapping_mul(0x9e37_79b1);
        (1u64 << (h >> 26)) | (1u64 << ((h >> 20) & 63))
    }

    /// True if `n` matches any canonical Lean 4 built-in, literal companion, or native `Nat`
    /// primitive tracked by `Primitives` (used by `V2Transaction` to invalidate memoized
    /// literal/primitive validations whenever a built-in name is declared in a delta).
    #[inline]
    pub(crate) fn tracks_name(&self, n: Name) -> bool {
        if n == 0 {
            return false;
        }
        n == self.nat
            || n == self.zero
            || n == self.succ
            || n == self.nat_rec
            || n == self.nat_pred
            || n == self.string
            || n == self.char_ty
            || n == self.char_of_nat
            || n == self.list
            || n == self.list_nil
            || n == self.list_cons
            || n == self.list_rec
            || n == self.list_brec_on
            || n == self.decidable
            || n == self.decidable_intro
            || n == self.decidable_is_false
            || n == self.decidable_is_true
            || n == self.decidable_rec
            || n == self.option
            || n == self.option_none
            || n == self.option_some
            || n == self.fin
            || n == self.fin_mk
            || n == self.pprod
            || n == self.pprod_mk
            || n == self.punit_unit
            || n == self.string_mk
            || n == self.string_of_list
            || n == self.string_of_byte_array
            || n == self.byte_array
            || n == self.byte_array_size
            || n == self.byte_array_get_as_nat
            || n == self.array
            || n == self.array_mk
            || n == self.uint8
            || n == self.uint8_of_nat
            || n == self.is_valid_utf8
            || n == self.bool_ty
            || n == self.yes
            || n == self.no
            || n == self.eq_refl
            || self.nat_op(n).is_some()
            || self.stdlib_candidate(n).is_some()
    }

    /// True iff `n` is a kernel-synthesized literal/equality/boolean builtin whose visibility
    /// can affect expressions that do not syntactically mention `n` (used by
    /// `scheduler::compute_pin_end` to establish the `AnyPlace` prefix boundary).
    ///
    /// Non-synthesized stdlib/arithmetic operations (`ByteArray.getAsNat!`, `ByteArray.size`,
    /// `List.getLast`, `Nat.xor`, `Nat.div`, etc.) are intentionally excluded: under
    /// `verify_no_forward_refs`, no earlier group can ever reference them directly or
    /// transitively, and all `ComputeScratch` / `nat_sub_pred_cache` / `validate_*` caches
    /// are strictly guarded by `min_limit` / `*_valid_after`.
    #[inline]
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) fn tracks_synthesized_pin_name(&self, n: Name, is_ctor: bool) -> bool {
        if n == 0 {
            return false;
        }
        n == self.nat
            || n == self.zero
            || n == self.succ
            || n == self.nat_rec
            || n == self.nat_pred
            || n == self.string
            || n == self.char_ty
            || n == self.char_of_nat
            || n == self.list
            || n == self.list_nil
            || n == self.list_cons
            // `String.mk` is only a kernel string-literal constructor in pre-4.28 Lean
            // (`DeclKind::Ctor`); in Lean >= 4.28 (`String.ofByteArray`), `String.mk` is an
            // ordinary deprecated `Def` in `Init.Data.String.Legacy`.
            || (n == self.string_mk && is_ctor)
            || n == self.string_of_list
            || n == self.string_of_byte_array
            || n == self.byte_array
            || n == self.array
            || n == self.array_mk
            || n == self.uint8
            || n == self.uint8_of_nat
            || n == self.is_valid_utf8
            || n == self.fin
            || n == self.fin_mk
            || n == self.bool_ty
            || n == self.yes
            || n == self.no
            || n == self.eq_refl
    }

    #[inline(always)]
    pub(crate) fn stdlib_candidate(&self, n: Name) -> Option<StdlibCandidate> {
        if self.stdlib_len == 0 || n == 0 {
            return None;
        }
        let m = Self::op_bloom_mask(n);
        if (self.stdlib_bloom & m) != m {
            return None;
        }
        for i in 0..self.stdlib_len as usize {
            if self.stdlib_names[i] == n {
                return Some(self.stdlib_kinds[i]);
            }
        }
        None
    }

    #[inline(always)]
    pub(crate) fn nat_op(&self, n: Name) -> Option<NatOp> {
        if n < self.min_op || n > self.max_op {
            return None;
        }
        let slot = self.ops_slot[Self::op_slot_bucket(n)];
        if slot == Self::OPS_SLOT_EMPTY {
            return None;
        }
        if slot < 16 {
            let idx = slot as usize;
            return (self.ops_names[idx] == n).then_some(self.ops_vals[idx]);
        }
        self.nat_op_lookup(n)
    }

    #[inline]
    fn nat_op_lookup(&self, n: Name) -> Option<NatOp> {
        let len = self.ops_len as usize;
        for i in 0..len {
            if self.ops_names[i] == n {
                return Some(self.ops_vals[i]);
            }
        }
        if !self.ops_overflow.is_empty() {
            for &(k, v) in &self.ops_overflow {
                if k == n {
                    return Some(v);
                }
            }
        }
        None
    }

    #[inline]
    #[cfg_attr(not(feature = "compute-accel"), allow(dead_code))]
    pub(crate) fn name_for_nat_op(&self, op: NatOp) -> Option<Name> {
        let len = self.ops_len as usize;
        for i in 0..len {
            if self.ops_vals[i] == op {
                return Some(self.ops_names[i]);
            }
        }
        if !self.ops_overflow.is_empty() {
            for &(k, v) in &self.ops_overflow {
                if v == op {
                    return Some(k);
                }
            }
        }
        None
    }

    pub(crate) fn clear_ops(&mut self) {
        self.min_op = u32::MAX;
        self.max_op = 0;
        self.ops_slot = [Self::OPS_SLOT_EMPTY; 64];
        self.ops_len = 0;
        self.ops_overflow.clear();
        self.byte_array_size = 0;
        self.byte_array_get_as_nat = 0;
    }

    pub(crate) fn insert_op(&mut self, n: Name, op: NatOp) {
        self.min_op = self.min_op.min(n);
        self.max_op = self.max_op.max(n);
        let len = self.ops_len as usize;
        for i in 0..len {
            if self.ops_names[i] == n {
                self.ops_vals[i] = op;
                Self::record_op_slot(&mut self.ops_slot, n, i as u8);
                return;
            }
        }
        if len < self.ops_names.len() {
            self.ops_names[len] = n;
            self.ops_vals[len] = op;
            self.ops_len = (len + 1) as u8;
            Self::record_op_slot(&mut self.ops_slot, n, len as u8);
            return;
        }
        Self::record_op_slot(&mut self.ops_slot, n, Self::OPS_SLOT_COLLISION);
        for (k, v) in &mut self.ops_overflow {
            if *k == n {
                *v = op;
                return;
            }
        }
        self.ops_overflow.push((n, op));
    }

    pub(crate) fn new(p: &ProgramView<'_>) -> Self {
        let mut prim = Self::new_uncertified(p);
        #[cfg(feature = "prim-cert")]
        crate::prim_cert::certify_primitives(
            p,
            &mut prim,
            crate::prim_cert::DEFAULT_CERT_STEP_BUDGET,
            crate::prim_cert::DEFAULT_CERT_HEAP_CAP,
        );
        #[cfg(not(feature = "prim-cert"))]
        prim.clear_ops();
        prim
    }

    pub(crate) fn new_with_verify_rate(p: &ProgramView<'_>, verify_cache_rate: u32) -> Self {
        let mut prim = Self::new(p);
        prim.verify_cache_rate = verify_cache_rate;
        prim
    }

    pub(crate) fn new_uncertified(p: &ProgramView<'_>) -> Self {
        let wk = &p.well_known;
        let id = |opt: Option<crate::types::NameId>| opt.map_or(0, |n| n.0);

        let mut min_op = u32::MAX;
        let mut max_op = 0u32;
        let mut ops_slot = [Self::OPS_SLOT_EMPTY; 64];
        let mut ops_len = 0u8;
        let mut ops_names = [0u32; 16];
        let mut ops_vals = [NatOp::Add; 16];
        let pairs = [
            (wk.nat_add, NatOp::Add),
            (wk.nat_sub, NatOp::Sub),
            (wk.nat_mul, NatOp::Mul),
            (wk.nat_pow, NatOp::Pow),
            (wk.nat_div, NatOp::Div),
            (wk.nat_mod, NatOp::Mod),
            (wk.nat_gcd, NatOp::Gcd),
            (wk.nat_beq, NatOp::Beq),
            (wk.nat_ble, NatOp::Ble),
            (wk.nat_land, NatOp::And),
            (wk.nat_lor, NatOp::Or),
            (wk.nat_xor, NatOp::Xor),
            (wk.nat_shift_left, NatOp::Shl),
            (wk.nat_shift_right, NatOp::Shr),
        ];
        for (opt, op) in pairs {
            if let Some(n) = opt {
                let id = n.0;
                min_op = min_op.min(id);
                max_op = max_op.max(id);
                let mut found = false;
                for i in 0..ops_len as usize {
                    if ops_names[i] == id {
                        ops_vals[i] = op;
                        Self::record_op_slot(&mut ops_slot, id, i as u8);
                        found = true;
                        break;
                    }
                }
                if !found {
                    ops_names[ops_len as usize] = id;
                    ops_vals[ops_len as usize] = op;
                    Self::record_op_slot(&mut ops_slot, id, ops_len);
                    ops_len += 1;
                }
            }
        }

        // Verify `Eq.refl` syntactic shape before allowing shortcut recognition.
        let eq = id(wk.eq);
        let refl_cand = id(wk.eq_refl);
        let eq_refl = (|| -> Option<Name> {
            if eq == 0 || refl_cand == 0 {
                return None;
            }
            let ctor = p.ctor(refl_cand)?;
            if ctor.induct != eq || ctor.params != 2 || ctor.fields != 0 {
                return None;
            }
            let mut t = p.get(refl_cand)?.ty;
            for _ in 0..2 {
                let pi = p.expr(t);
                if pi.tag() != TAG_PI {
                    return None;
                }
                t = pi.b();
            }
            for var in [0u32, 0, 1] {
                let node = p.expr(t);
                if node.tag() != TAG_APP || p.expr(node.b()) != SrcExpr::new(TAG_BVAR, 0, var) {
                    return None;
                }
                t = node.a();
            }
            let head = p.expr(t);
            (head.tag() == TAG_CONST && head.a() == eq).then_some(refl_cand)
        })()
        .unwrap_or(0);

        // Verify canonical `Nat : Type 0` inductive shape (`Nat.zero : Nat`, `Nat.succ : Nat -> Nat`)
        // before enabling `compute.rs` Nat-wrapper / `Nat -> Sort _` K-reduction shortcuts.
        let nat = id(wk.nat);
        let zero = id(wk.nat_zero);
        let succ = id(wk.nat_succ);
        let is_const_no_levels = |e: E, target: Name| {
            let node = p.expr(e);
            node.tag() == TAG_CONST && node.a() == target && node.b() == 0
        };
        let is_type0_sort = |e: E| {
            let node = p.expr(e);
            if node.tag() != TAG_SORT {
                return false;
            }
            matches!(
                p.levels.get(node.b() as usize),
                Some(crate::types::LevelNode::Succ(inner)) if inner.0 == 0
            )
        };
        let nat_canonical = (|| -> Option<()> {
            if nat == 0 || zero == 0 || succ == 0 {
                return None;
            }
            let d = p.get(nat)?;
            let info = p.ind(nat)?;
            if d.params != 0
                || info.params != 0
                || info.indices != 0
                || info.nested != 0
                || info.all.as_ref() != [nat]
                || info.ctors.as_ref() != [zero, succ]
                || !is_type0_sort(d.ty)
            {
                return None;
            }
            let d_zero = p.get(zero)?;
            let c_zero = p.ctor(zero)?;
            if d_zero.params != 0
                || c_zero.induct != nat
                || c_zero.params != 0
                || c_zero.fields != 0
                || c_zero.idx != 0
                || !is_const_no_levels(d_zero.ty, nat)
            {
                return None;
            }
            let d_succ = p.get(succ)?;
            let c_succ = p.ctor(succ)?;
            let succ_ty = p.expr(d_succ.ty);
            if d_succ.params != 0
                || c_succ.induct != nat
                || c_succ.params != 0
                || c_succ.fields != 1
                || c_succ.idx != 1
                || succ_ty.tag() != TAG_PI
                || !is_const_no_levels(succ_ty.a(), nat)
                || !is_const_no_levels(succ_ty.b(), nat)
            {
                return None;
            }
            Some(())
        })()
        .is_some();

        let bool_ty = id(wk.bool_);
        let yes = id(wk.bool_true);
        let no = id(wk.bool_false);
        let bool_canonical = (|| -> Option<()> {
            if bool_ty == 0 || yes == 0 || no == 0 || yes == no {
                return None;
            }
            let d = p.get(bool_ty)?;
            let info = p.ind(bool_ty)?;
            if d.params != 0
                || info.params != 0
                || info.indices != 0
                || info.nested != 0
                || info.all.as_ref() != [bool_ty]
                || info.ctors.as_ref() != [no, yes]
                || !is_type0_sort(d.ty)
            {
                return None;
            }
            for (ctor_n, exp_idx) in [(no, 0u32), (yes, 1u32)] {
                let dc = p.get(ctor_n)?;
                let c = p.ctor(ctor_n)?;
                if dc.params != 0
                    || c.induct != bool_ty
                    || c.params != 0
                    || c.fields != 0
                    || c.idx != exp_idx
                    || !is_const_no_levels(dc.ty, bool_ty)
                {
                    return None;
                }
            }
            Some(())
        })()
        .is_some();

        let mut stdlib_bloom = 0u64;
        let mut stdlib_len = 0u8;
        let mut stdlib_names = [0u32; 12];
        let mut stdlib_kinds = [StdlibCandidate::Ite; 12];
        let stdlib_specs: &[(&[&str], StdlibCandidate)] = &[
            (&["ite"], StdlibCandidate::Ite),
            (&["dite"], StdlibCandidate::Dite),
            (&["List", "length"], StdlibCandidate::ListLength),
            (&["List", "get"], StdlibCandidate::ListGet),
            (&["List", "get!"], StdlibCandidate::ListGetBang),
            (&["List", "get!Internal"], StdlibCandidate::ListGetBang),
            (&["List", "get?"], StdlibCandidate::ListGetOpt),
            (&["List", "get?Internal"], StdlibCandidate::ListGetOpt),
            (&["List", "getLast"], StdlibCandidate::ListGetLast),
            (&["Nat", "log2"], StdlibCandidate::NatLog2),
        ];
        for &(path, kind) in stdlib_specs {
            if let Some(id_n) = p.lookup_path(path) {
                if id_n != 0 && (stdlib_len as usize) < stdlib_names.len() {
                    stdlib_bloom |= Self::op_bloom_mask(id_n);
                    stdlib_names[stdlib_len as usize] = id_n;
                    stdlib_kinds[stdlib_len as usize] = kind;
                    stdlib_len += 1;
                }
            }
        }

        let fin = p.lookup_path(&["Fin"]).unwrap_or(0);
        let fin_mk = p.lookup_path(&["Fin", "mk"]).unwrap_or(0);
        let fin_canonical = (|| -> Option<()> {
            if !nat_canonical || fin == 0 || fin_mk == 0 {
                return None;
            }
            let info = p.ind(fin)?;
            if info.params != 1
                || info.indices != 0
                || info.nested != 0
                || info.all.as_ref() != [fin]
                || info.ctors.as_ref() != [fin_mk]
            {
                return None;
            }
            let ctor = p.ctor(fin_mk)?;
            if ctor.induct != fin || ctor.params != 1 || ctor.fields != 2 {
                return None;
            }
            let mk_decl = p.get(fin_mk)?;
            let p0 = p.expr(mk_decl.ty);
            if p0.tag() != TAG_PI {
                return None;
            }
            let f0 = p.expr(p0.b());
            if f0.tag() != TAG_PI || !is_const_no_levels(f0.a(), nat) {
                return None;
            }
            let f1 = p.expr(f0.b());
            if f1.tag() != TAG_PI {
                return None;
            }
            // Syntactic Prop check for field 1 (`val < n : Prop`).
            let mut ty = f1.a();
            let mut args = 0usize;
            loop {
                let h = p.expr(ty);
                if h.tag() == TAG_APP {
                    ty = h.a();
                    args += 1;
                    if args > 1024 {
                        return None;
                    }
                } else {
                    break;
                }
            }
            let head = p.expr(ty);
            if head.tag() != TAG_CONST {
                return None;
            }
            let mut cur = p.get(head.a())?.ty;
            for _ in 0..args {
                let h = p.expr(cur);
                if h.tag() != TAG_PI {
                    return None;
                }
                cur = h.b();
            }
            let end = p.expr(cur);
            (end.tag() == TAG_SORT && end.b() == 0).then_some(())
        })()
        .is_some();

        let byte_array = p.lookup_path(&["ByteArray"]).unwrap_or(0);
        let byte_array_size = p
            .lookup_path(&["ByteArray", "size"])
            .filter(|&n| {
                nat_canonical
                    && byte_array != 0
                    && p.get(n).is_some_and(|d| {
                        let ty = p.expr(d.ty);
                        d.params == 0
                            && ty.tag() == TAG_PI
                            && is_const_no_levels(ty.a(), byte_array)
                            && is_const_no_levels(ty.b(), nat)
                    })
            })
            .unwrap_or(0);
        let byte_array_get_as_nat = p
            .lookup_path(&["ByteArray", "getAsNat!"])
            .filter(|&n| {
                nat_canonical
                    && byte_array != 0
                    && p.get(n).is_some_and(|d| {
                        let ty = p.expr(d.ty);
                        d.params == 0
                            && ty.tag() == TAG_PI
                            && is_const_no_levels(ty.a(), byte_array)
                            && {
                                let ty2 = p.expr(ty.b());
                                ty2.tag() == TAG_PI
                                    && is_const_no_levels(ty2.a(), nat)
                                    && is_const_no_levels(ty2.b(), nat)
                            }
                    })
            })
            .unwrap_or(0);

        Self {
            nat,
            zero,
            succ,
            nat_rec: p.lookup_path(&["Nat", "rec"]).unwrap_or(0),
            nat_pred: p.lookup_path(&["Nat", "pred"]).unwrap_or(0),
            string: id(wk.string),
            char_ty: id(wk.char_),
            char_of_nat: id(wk.char_of_nat),
            list: id(wk.list),
            list_nil: id(wk.list_nil),
            list_cons: id(wk.list_cons),
            list_rec: p.lookup_path(&["List", "rec"]).unwrap_or(0),
            list_brec_on: p.lookup_path(&["List", "brecOn"]).unwrap_or(0),
            decidable: p.lookup_path(&["Decidable"]).unwrap_or(0),
            decidable_intro: p.lookup_path(&["Decidable", "intro"]).unwrap_or(0),
            decidable_is_false: p.lookup_path(&["Decidable", "isFalse"]).unwrap_or(0),
            decidable_is_true: p.lookup_path(&["Decidable", "isTrue"]).unwrap_or(0),
            decidable_rec: p.lookup_path(&["Decidable", "rec"]).unwrap_or(0),
            option: p.lookup_path(&["Option"]).unwrap_or(0),
            option_none: p.lookup_path(&["Option", "none"]).unwrap_or(0),
            option_some: p.lookup_path(&["Option", "some"]).unwrap_or(0),
            fin,
            fin_mk,
            pprod: p.lookup_path(&["PProd"]).unwrap_or(0),
            pprod_mk: p.lookup_path(&["PProd", "mk"]).unwrap_or(0),
            punit_unit: p.lookup_path(&["PUnit", "unit"]).unwrap_or(0),
            string_mk: id(wk.string_mk),
            string_of_list: id(wk.string_of_list),
            string_of_byte_array: p.lookup_path(&["String", "ofByteArray"]).unwrap_or(0),
            byte_array,
            byte_array_size,
            byte_array_get_as_nat,
            array: p.lookup_path(&["Array"]).unwrap_or(0),
            array_mk: p.lookup_path(&["Array", "mk"]).unwrap_or(0),
            uint8: p.lookup_path(&["UInt8"]).unwrap_or(0),
            uint8_of_nat: p.lookup_path(&["UInt8", "ofNat"]).unwrap_or(0),
            is_valid_utf8: p.lookup_path(&["ByteArray", "IsValidUTF8"]).unwrap_or(0),
            bool_ty,
            yes,
            no,
            eq_refl,
            nat_canonical,
            bool_canonical,
            fin_canonical,
            min_op,
            max_op,
            ops_slot,
            ops_len,
            ops_names,
            ops_vals,
            ops_overflow: Vec::new(),
            stdlib_bloom,
            stdlib_len,
            stdlib_names,
            stdlib_kinds,
            verify_cache_rate: crate::verify_cache::current_scoped_verify_rate(),
        }
    }
}

impl Check<'_> {
    #[inline]
    fn src_is_const_no_levels(&self, e: E, target: Name) -> bool {
        let node = self.p.expr(e);
        node.tag() == TAG_CONST && node.a() == target && node.b() == 0
    }

    #[inline]
    fn src_is_sort_level(&mut self, e: E, expected: u32) -> bool {
        let node = self.p.expr(e);
        if node.tag() != TAG_SORT {
            return false;
        }
        let Ok(lv) = self.h.levels.instantiate(self.p, node.b(), 0) else {
            return false;
        };
        self.h.levels.eq(lv, expected).unwrap_or(false)
    }

    /// True iff source level `lv_id` equals `Param(params[0]) + offset` without mutating
    /// `self.h.levels` (whose `subs` indices must stay in lockstep with `self.h.roots`).
    fn src_level_is_param_plus(&self, lv_id: u32, params: List, offset: u32) -> bool {
        let ps = self.p.decl_lists.get(params);
        if ps.len() != 1 {
            return false;
        }
        let param_name = ps[0];
        match (offset, self.p.levels.get(lv_id as usize).copied()) {
            (0, Some(crate::types::LevelNode::Param(p))) if p.0 == param_name => return true,
            (1, Some(crate::types::LevelNode::Succ(inner)))
                if matches!(
                    self.p.levels.get(inner.0 as usize),
                    Some(crate::types::LevelNode::Param(p)) if p.0 == param_name
                ) =>
            {
                return true;
            }
            _ => {}
        }
        let mut scratch = crate::level::Levels::new();
        let us = scratch.fresh(self.p, params);
        let u = scratch.lists.get(us)[0];
        let sub = scratch.bind(params, us);
        let Ok(lv) = scratch.instantiate(self.p, lv_id, sub) else {
            return false;
        };
        let mut expected = u;
        for _ in 0..offset {
            expected = scratch.succ(expected);
        }
        scratch.eq(lv, expected).unwrap_or(false)
    }

    /// True iff `e` is `Sort (u + 1)` where `u == params[0]`.
    fn src_is_type_param(&self, e: E, params: List) -> bool {
        let node = self.p.expr(e);
        node.tag() == TAG_SORT && self.src_level_is_param_plus(node.b(), params, 1)
    }

    /// True iff `e` is `Const(list_n, [u]) (BVar bvar_idx)` where `u == params[0]`.
    fn src_is_list_app_bvar(&self, e: E, list_n: Name, params: List, bvar_idx: u32) -> bool {
        let app = self.p.expr(e);
        if app.tag() != TAG_APP || self.p.expr(app.b()) != SrcExpr::new(TAG_BVAR, 0, bvar_idx) {
            return false;
        }
        let head = self.p.expr(app.a());
        if head.tag() != TAG_CONST || head.a() != list_n {
            return false;
        }
        let ls = self.p.lists.get(head.b());
        ls.len() == 1 && self.src_level_is_param_plus(ls[0], params, 0)
    }

    /// True iff `list_d` has canonical signature `List.{u} : Type u -> Type u`.
    fn src_is_canonical_list_ty(&self, list_d: &crate::source::DeclEntry) -> bool {
        let ty = self.p.expr(list_d.ty);
        ty.tag() == TAG_PI
            && self.src_is_type_param(ty.a(), list_d.params)
            && self.src_is_type_param(ty.b(), list_d.params)
    }

    /// True iff `nil_d` has canonical signature `List.nil.{u} : (α : Type u) -> List.{u} α`.
    fn src_is_canonical_list_nil_ty(&self, list_n: Name, nil_d: &crate::source::DeclEntry) -> bool {
        let ty = self.p.expr(nil_d.ty);
        ty.tag() == TAG_PI
            && self.src_is_type_param(ty.a(), nil_d.params)
            && self.src_is_list_app_bvar(ty.b(), list_n, nil_d.params, 0)
    }

    /// True iff `cons_d` has canonical signature
    /// `List.cons.{u} : (α : Type u) -> α -> List.{u} α -> List.{u} α`.
    fn src_is_canonical_list_cons_ty(
        &self,
        list_n: Name,
        cons_d: &crate::source::DeclEntry,
    ) -> bool {
        let ty = self.p.expr(cons_d.ty);
        if ty.tag() != TAG_PI || !self.src_is_type_param(ty.a(), cons_d.params) {
            return false;
        }
        let p1 = self.p.expr(ty.b());
        if p1.tag() != TAG_PI || self.p.expr(p1.a()) != SrcExpr::new(TAG_BVAR, 0, 0) {
            return false;
        }
        let p2 = self.p.expr(p1.b());
        p2.tag() == TAG_PI
            && self.src_is_list_app_bvar(p2.a(), list_n, cons_d.params, 1)
            && self.src_is_list_app_bvar(p2.b(), list_n, cons_d.params, 2)
    }

    /// True iff `array_d` has canonical signature `Array.{u} : Type u -> Type u`.
    fn src_is_canonical_array_ty(&self, array_d: &crate::source::DeclEntry) -> bool {
        let ty = self.p.expr(array_d.ty);
        ty.tag() == TAG_PI
            && self.src_is_type_param(ty.a(), array_d.params)
            && self.src_is_type_param(ty.b(), array_d.params)
    }

    /// True iff `mk_d` has canonical signature
    /// `Array.mk.{u} : (α : Type u) -> List.{u} α -> Array.{u} α`.
    fn src_is_canonical_array_mk_ty(
        &self,
        array_n: Name,
        list_n: Name,
        mk_d: &crate::source::DeclEntry,
    ) -> bool {
        let ty = self.p.expr(mk_d.ty);
        if ty.tag() != TAG_PI || !self.src_is_type_param(ty.a(), mk_d.params) {
            return false;
        }
        let p1 = self.p.expr(ty.b());
        p1.tag() == TAG_PI
            && self.src_is_list_app_bvar(p1.a(), list_n, mk_d.params, 0)
            && self.src_is_list_app_bvar(p1.b(), array_n, mk_d.params, 1)
    }

    pub(crate) fn validate_nat(&mut self) -> R<()> {
        if self.limit > self.nat_valid_after {
            return Ok(());
        }
        if self.prim.nat == 0 {
            return Err(V2Error::invalid(
                "MISSING_NAT",
                "literal requires Nat declaration",
            ));
        }
        let d = self.decl(self.prim.nat)?;
        let Some(info) = self.p.ind(d.name) else {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat must be an inductive type",
            ));
        };
        if info.ctors.as_ref() != [self.prim.zero, self.prim.succ]
            || info.params != 0
            || info.indices != 0
            || info.nested != 0
            || info.all.as_ref() != [d.name]
            || d.params != 0
            || !self.src_is_sort_level(d.ty, 1)
        {
            return Err(V2Error::invalid("INVALID_NAT", "invalid Nat shape"));
        }
        let d_zero = self.decl(self.prim.zero)?;
        let Some(c_zero) = self.p.ctor(d_zero.name) else {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat.zero must be a constructor",
            ));
        };
        if c_zero.induct != d.name
            || d_zero.params != 0
            || c_zero.params != 0
            || c_zero.fields != 0
            || c_zero.idx != 0
            || !self.src_is_const_no_levels(d_zero.ty, d.name)
        {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat.zero must have signature `Nat.zero : Nat`",
            ));
        }
        let d_succ = self.decl(self.prim.succ)?;
        let Some(c_succ) = self.p.ctor(d_succ.name) else {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat.succ must be a constructor",
            ));
        };
        let succ_ty = self.p.expr(d_succ.ty);
        if c_succ.induct != d.name
            || d_succ.params != 0
            || c_succ.params != 0
            || c_succ.fields != 1
            || c_succ.idx != 1
            || succ_ty.tag() != TAG_PI
            || !self.src_is_const_no_levels(succ_ty.a(), d.name)
            || !self.src_is_const_no_levels(succ_ty.b(), d.name)
        {
            return Err(V2Error::invalid(
                "INVALID_NAT",
                "Nat.succ must have signature `Nat.succ : Nat -> Nat`",
            ));
        }
        let max_ix = self.p.by_name[self.prim.nat as usize]
            .max(self.p.by_name[self.prim.zero as usize])
            .max(self.p.by_name[self.prim.succ as usize]);
        self.nat_valid_after = max_ix;
        Ok(())
    }

    pub(crate) fn validate_string(&mut self) -> R<()> {
        if self.limit > self.string_valid_after {
            return Ok(());
        }
        if self.prim.string == 0 {
            return Err(V2Error::invalid("MISSING_STRING", "missing String type"));
        }
        let d = self.decl(self.prim.string)?;
        let Some(info) = self.p.ind(d.name) else {
            return Err(V2Error::invalid("INVALID_STRING", "bad String type"));
        };
        if info.nested != 0
            || d.params != 0
            || info.params != 0
            || info.indices != 0
            || info.all.as_ref() != [d.name]
            || info.ctors.len() != 1
            || !self.src_is_sort_level(d.ty, 1)
        {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String literal requires `inductive String : Type 0` with 1 constructor",
            ));
        }
        let ctor_name = info.ctors[0];
        let d_ctor = self.decl(ctor_name)?;
        let Some(ctor) = self.p.ctor(ctor_name) else {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String constructor must be registered",
            ));
        };
        if ctor.induct != d.name || d_ctor.params != 0 || ctor.params != 0 || ctor.idx != 0 {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String constructor has invalid metadata",
            ));
        }

        // Canonical Lean >= 4.28 shape: `String.ofByteArray : (b : ByteArray) -> ByteArray.IsValidUTF8 b -> String`
        if ctor_name == self.prim.string_of_byte_array && ctor.fields == 2 {
            let ba_n = self.prim.byte_array;
            let utf8_n = self.prim.is_valid_utf8;
            let n1 = self.p.expr(d_ctor.ty);
            if ba_n != 0
                && utf8_n != 0
                && n1.tag() == TAG_PI
                && self.src_is_const_no_levels(n1.a(), ba_n)
            {
                let n2 = self.p.expr(n1.b());
                if n2.tag() == TAG_PI && self.src_is_const_no_levels(n2.b(), d.name) {
                    let dom1 = self.p.expr(n2.a());
                    let arg_ok = dom1.tag() == TAG_APP
                        && self.src_is_const_no_levels(dom1.a(), utf8_n)
                        && self.p.expr(dom1.b()) == SrcExpr::new(TAG_BVAR, 0, 0);
                    if arg_ok {
                        let ba_ok = if self.p.v320 {
                            self.validate_byte_array().is_ok()
                        } else {
                            self.decl(ba_n).ok().is_some_and(|bd| match bd.kind {
                                DeclKind::Ind(idx) => {
                                    let bi = &self.p.inds[idx as usize];
                                    bd.params == 0
                                        && bi.params == 0
                                        && bi.indices == 0
                                        && bi.nested == 0
                                        && bi.all.as_ref() == [ba_n]
                                        && bi.ctors.len() == 1
                                        && self.src_is_sort_level(bd.ty, 1)
                                }
                                DeclKind::Axiom => {
                                    bd.params == 0 && self.src_is_sort_level(bd.ty, 1)
                                }
                                DeclKind::Def { .. }
                                | DeclKind::Thm(_)
                                | DeclKind::Opaque(_)
                                | DeclKind::Quot(_)
                                | DeclKind::Ctor(_)
                                | DeclKind::Rec(_) => false,
                            })
                        };
                        let utf8_ok = self.decl(utf8_n).ok().is_some_and(|ud| {
                            let uty = self.p.expr(ud.ty);
                            let ty_ok = uty.tag() == TAG_PI
                                && self.src_is_const_no_levels(uty.a(), ba_n)
                                && self.src_is_sort_level(uty.b(), 0);
                            match ud.kind {
                                DeclKind::Ind(idx) => {
                                    let ui = &self.p.inds[idx as usize];
                                    ud.params == 0
                                        && ui.params == 1
                                        && ui.indices == 0
                                        && ui.nested == 0
                                        && ui.all.as_ref() == [utf8_n]
                                        && ui.ctors.len() == 1
                                        && ty_ok
                                }
                                DeclKind::Axiom => ud.params == 0 && ty_ok,
                                DeclKind::Def { .. }
                                | DeclKind::Thm(_)
                                | DeclKind::Opaque(_)
                                | DeclKind::Quot(_)
                                | DeclKind::Ctor(_)
                                | DeclKind::Rec(_) => false,
                            }
                        });
                        if ba_ok && utf8_ok {
                            let mut max_ix = self.p.by_name[self.prim.string as usize]
                                .max(self.p.by_name[ctor_name as usize])
                                .max(self.p.by_name[ba_n as usize])
                                .max(self.p.by_name[utf8_n as usize]);
                            if self.p.v320 && self.byte_array_valid_after < self.limit {
                                max_ix = max_ix.max(self.byte_array_valid_after);
                            }
                            self.string_valid_after = max_ix;
                            return Ok(());
                        }
                    }
                }
            }
        } else if !self.p.v320
            && (ctor_name == self.prim.string_mk || ctor_name == self.prim.string_of_list)
            && ctor.fields == 1
        {
            // Canonical pre-4.28 shape: `String.mk : List.{0} Char -> String`
            let list_n = self.prim.list;
            let char_n = self.prim.char_ty;
            let n1 = self.p.expr(d_ctor.ty);
            if list_n != 0
                && char_n != 0
                && n1.tag() == TAG_PI
                && self.src_is_const_no_levels(n1.b(), d.name)
            {
                let dom0 = self.p.expr(n1.a());
                if dom0.tag() == TAG_APP && self.src_is_const_no_levels(dom0.b(), char_n) {
                    let lh = self.p.expr(dom0.a());
                    let list_head_ok = lh.tag() == TAG_CONST
                        && lh.a() == list_n
                        && self.p.lists.get(lh.b()).len() == 1
                        && self
                            .h
                            .levels
                            .instantiate(self.p, self.p.lists.get(lh.b())[0], 0)
                            .ok()
                            .is_some_and(|lv| self.h.levels.eq(lv, 0).unwrap_or(false));
                    let list_decl_ok = self.decl(list_n).ok().is_some_and(|ld| match ld.kind {
                        DeclKind::Ind(idx) => {
                            let li = &self.p.inds[idx as usize];
                            let nil_n = self.prim.list_nil;
                            let cons_n = self.prim.list_cons;
                            let shape_ok = self.p.decl_lists.get(ld.params).len() == 1
                                && li.params == 1
                                && li.indices == 0
                                && li.nested == 0
                                && li.all.as_ref() == [list_n]
                                && li.ctors.len() == 2
                                && li.ctors.contains(&nil_n)
                                && li.ctors.contains(&cons_n);
                            if !shape_ok || !self.src_is_canonical_list_ty(ld) {
                                false
                            } else {
                                let nil_ok = nil_n != 0
                                    && self.decl(nil_n).ok().is_some_and(|nd| {
                                        self.p.ctor(nil_n).is_some_and(|c| {
                                            c.induct == list_n && c.params == 1 && c.fields == 0
                                        }) && self.src_is_canonical_list_nil_ty(list_n, nd)
                                    });
                                let cons_ok = cons_n != 0
                                    && self.decl(cons_n).ok().is_some_and(|cd| {
                                        self.p.ctor(cons_n).is_some_and(|c| {
                                            c.induct == list_n && c.params == 1 && c.fields == 2
                                        }) && self.src_is_canonical_list_cons_ty(list_n, cd)
                                    });
                                nil_ok && cons_ok
                            }
                        }
                        DeclKind::Axiom => self.src_is_canonical_list_ty(ld),
                        DeclKind::Def { .. }
                        | DeclKind::Thm(_)
                        | DeclKind::Opaque(_)
                        | DeclKind::Quot(_)
                        | DeclKind::Ctor(_)
                        | DeclKind::Rec(_) => false,
                    });
                    let char_decl_ok = self.decl(char_n).ok().is_some_and(|cd| match cd.kind {
                        DeclKind::Ind(idx) => {
                            let ci = &self.p.inds[idx as usize];
                            cd.params == 0
                                && ci.params == 0
                                && ci.indices == 0
                                && ci.nested == 0
                                && ci.all.as_ref() == [char_n]
                                && ci.ctors.len() == 1
                                && self.src_is_sort_level(cd.ty, 1)
                        }
                        DeclKind::Axiom => cd.params == 0 && self.src_is_sort_level(cd.ty, 1),
                        DeclKind::Def { .. }
                        | DeclKind::Thm(_)
                        | DeclKind::Opaque(_)
                        | DeclKind::Quot(_)
                        | DeclKind::Ctor(_)
                        | DeclKind::Rec(_) => false,
                    });
                    let mut char_of_nat_in_scope = false;
                    let char_of_nat_ok = if self.prim.char_of_nat != 0 {
                        match self.decl(self.prim.char_of_nat) {
                            Ok(con_d) => {
                                char_of_nat_in_scope = true;
                                if self.prim.nat == 0 || con_d.params != 0 {
                                    false
                                } else {
                                    let ct = self.p.expr(con_d.ty);
                                    ct.tag() == TAG_PI
                                        && self.src_is_const_no_levels(ct.a(), self.prim.nat)
                                        && self.src_is_const_no_levels(ct.b(), char_n)
                                }
                            }
                            Err(_) => true,
                        }
                    } else {
                        true
                    };
                    if list_head_ok && list_decl_ok && char_decl_ok && char_of_nat_ok {
                        // Do not cache `string_valid_after` before `Char.ofNat` is in scope,
                        // otherwise a later ill-typed `Char.ofNat` bypasses `validate_string`.
                        if self.prim.char_of_nat == 0 || char_of_nat_in_scope {
                            let mut max_ix = self.p.by_name[self.prim.string as usize]
                                .max(self.p.by_name[ctor_name as usize])
                                .max(self.p.by_name[list_n as usize])
                                .max(self.p.by_name[char_n as usize]);
                            if matches!(self.p.get(list_n).map(|d| d.kind), Some(DeclKind::Ind(_)))
                            {
                                max_ix = max_ix
                                    .max(self.p.by_name[self.prim.list_nil as usize])
                                    .max(self.p.by_name[self.prim.list_cons as usize]);
                            }
                            if char_of_nat_in_scope {
                                max_ix = max_ix.max(self.p.by_name[self.prim.char_of_nat as usize]);
                            }
                            self.string_valid_after = max_ix;
                        }
                        return Ok(());
                    }
                }
            }
        }

        Err(V2Error::invalid(
            "INVALID_STRING",
            "String constructor does not match canonical Lean 4 String.ofByteArray or String.mk signature",
        ))
    }

    /// Verify that `ByteArray : Type 0` is declared in scope with canonical Lean 4 shape
    /// before assigning type `ByteArray` to a `Val::Bytes` literal (`lean4export 3.2.0`).
    ///
    /// When `ByteArray` is an inductive, verifies its single constructor has canonical
    /// signature `Array.{0} UInt8 -> ByteArray` so `proj% ByteArray 0` preserves subject reduction.
    pub(crate) fn validate_byte_array(&mut self) -> R<()> {
        if self.limit > self.byte_array_valid_after {
            return Ok(());
        }
        let ba_n = self.prim.byte_array;
        if ba_n == 0 {
            return Err(V2Error::invalid(
                "MISSING_BYTE_ARRAY",
                "ByteArray is not declared in scope",
            ));
        }
        let bd = self.decl(ba_n)?;
        let mut max_ix = self.p.by_name[ba_n as usize];
        let ba_ok = match bd.kind {
            DeclKind::Ind(idx) => {
                let bi = &self.p.inds[idx as usize];
                let head_ok = bd.params == 0
                    && bi.params == 0
                    && bi.indices == 0
                    && bi.nested == 0
                    && bi.all.as_ref() == [ba_n]
                    && bi.ctors.len() == 1
                    && self.src_is_sort_level(bd.ty, 1);
                if !head_ok {
                    false
                } else {
                    let ctor_n = bi.ctors[0];
                    let arr_n = self.prim.array;
                    let u8_n = self.prim.uint8;
                    let ctor_ok = arr_n != 0
                        && u8_n != 0
                        && self.decl(ctor_n).ok().is_some_and(|cd| {
                            let meta_ok = cd.params == 0
                                && self.p.ctor(ctor_n).is_some_and(|c| {
                                    c.induct == ba_n && c.params == 0 && c.fields == 1 && c.idx == 0
                                });
                            if !meta_ok {
                                return false;
                            }
                            let cty = self.p.expr(cd.ty);
                            if cty.tag() != TAG_PI || !self.src_is_const_no_levels(cty.b(), ba_n) {
                                return false;
                            }
                            let dom = self.p.expr(cty.a());
                            if dom.tag() != TAG_APP || !self.src_is_const_no_levels(dom.b(), u8_n) {
                                return false;
                            }
                            let arr_h = self.p.expr(dom.a());
                            arr_h.tag() == TAG_CONST
                                && arr_h.a() == arr_n
                                && self.p.lists.get(arr_h.b()).len() == 1
                                && self
                                    .h
                                    .levels
                                    .instantiate(self.p, self.p.lists.get(arr_h.b())[0], 0)
                                    .ok()
                                    .is_some_and(|lv| self.h.levels.eq(lv, 0).unwrap_or(false))
                        });
                    let arr_ok = arr_n != 0
                        && self.decl(arr_n).ok().is_some_and(|ad| match ad.kind {
                            DeclKind::Ind(aidx) => {
                                let ai = &self.p.inds[aidx as usize];
                                self.p.decl_lists.get(ad.params).len() == 1
                                    && ai.params == 1
                                    && ai.indices == 0
                                    && ai.nested == 0
                                    && ai.all.as_ref() == [arr_n]
                                    && ai.ctors.len() == 1
                                    && self.src_is_canonical_array_ty(ad)
                            }
                            DeclKind::Axiom => self.src_is_canonical_array_ty(ad),
                            DeclKind::Def { .. }
                            | DeclKind::Thm(_)
                            | DeclKind::Opaque(_)
                            | DeclKind::Quot(_)
                            | DeclKind::Ctor(_)
                            | DeclKind::Rec(_) => false,
                        });
                    let u8_ok = u8_n != 0
                        && self.decl(u8_n).ok().is_some_and(|ud| match ud.kind {
                            DeclKind::Ind(uidx) => {
                                let ui = &self.p.inds[uidx as usize];
                                ud.params == 0
                                    && ui.params == 0
                                    && ui.indices == 0
                                    && ui.nested == 0
                                    && ui.all.as_ref() == [u8_n]
                                    && ui.ctors.len() == 1
                                    && self.src_is_sort_level(ud.ty, 1)
                            }
                            DeclKind::Axiom => ud.params == 0 && self.src_is_sort_level(ud.ty, 1),
                            DeclKind::Def { .. }
                            | DeclKind::Thm(_)
                            | DeclKind::Opaque(_)
                            | DeclKind::Quot(_)
                            | DeclKind::Ctor(_)
                            | DeclKind::Rec(_) => false,
                        });
                    if ctor_ok && arr_ok && u8_ok {
                        max_ix = max_ix
                            .max(self.p.by_name[ctor_n as usize])
                            .max(self.p.by_name[arr_n as usize])
                            .max(self.p.by_name[u8_n as usize]);
                        true
                    } else {
                        false
                    }
                }
            }
            DeclKind::Axiom => bd.params == 0 && self.src_is_sort_level(bd.ty, 1),
            DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => false,
        };
        if !ba_ok {
            return Err(V2Error::invalid(
                "INVALID_BYTE_ARRAY",
                "ByteArray must be a canonical Type 0 single-constructor inductive (`Array.{0} UInt8 -> ByteArray`)",
            ));
        }
        if max_ix < self.limit {
            self.byte_array_valid_after = max_ix;
        }
        Ok(())
    }

    /// Verify that all primitives spliced when lowering `proj% ByteArray 0 (Val::Bytes(bi))`
    /// to `Array.mk.{0} UInt8 [UInt8.ofNat b_0, ...]` are in scope and have canonical Lean 4
    /// type signatures (cached via `self.byte_array_expand_valid_after`).
    pub(crate) fn validate_byte_array_expansion(&mut self) -> R<()> {
        if self.limit > self.byte_array_expand_valid_after {
            return Ok(());
        }
        self.validate_byte_array()?;
        self.validate_nat()?;
        let ba_n = self.prim.byte_array;
        let ba_d = self.decl(ba_n)?;
        if !matches!(ba_d.kind, DeclKind::Ind(_)) {
            return Err(V2Error::invalid(
                "INVALID_BYTE_ARRAY",
                "ByteArray literal projection requires inductive ByteArray",
            ));
        }
        let uint8_n = self.prim.uint8;
        let uint8_of_nat_n = self.prim.uint8_of_nat;
        let array_n = self.prim.array;
        let array_mk_n = self.prim.array_mk;
        let list_n = self.prim.list;
        let nil_n = self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        if uint8_n == 0
            || uint8_of_nat_n == 0
            || array_n == 0
            || array_mk_n == 0
            || list_n == 0
            || nil_n == 0
            || cons_n == 0
        {
            return Err(V2Error::invalid(
                "MISSING_PRIMITIVE",
                "ByteArray literal projection requires UInt8, UInt8.ofNat, Array, Array.mk, and List",
            ));
        }
        let u8_d = self.decl(uint8_n)?;
        let u8_ok = match u8_d.kind {
            DeclKind::Ind(idx) => {
                let ui = &self.p.inds[idx as usize];
                u8_d.params == 0
                    && ui.params == 0
                    && ui.indices == 0
                    && ui.nested == 0
                    && ui.all.as_ref() == [uint8_n]
                    && ui.ctors.len() == 1
                    && self.src_is_sort_level(u8_d.ty, 1)
            }
            DeclKind::Axiom => u8_d.params == 0 && self.src_is_sort_level(u8_d.ty, 1),
            DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => false,
        };
        let u8_on_d = self.decl(uint8_of_nat_n)?;
        let u8_on_ty = self.p.expr(u8_on_d.ty);
        let u8_on_ok = u8_on_d.params == 0
            && u8_on_ty.tag() == TAG_PI
            && self.src_is_const_no_levels(u8_on_ty.a(), self.prim.nat)
            && self.src_is_const_no_levels(u8_on_ty.b(), uint8_n);
        let list_d = self.decl(list_n)?;
        let nil_d = self.decl(nil_n)?;
        let cons_d = self.decl(cons_n)?;
        let ba_list_sigs_ok = self.src_is_canonical_list_ty(list_d)
            && self.src_is_canonical_list_nil_ty(list_n, nil_d)
            && self.src_is_canonical_list_cons_ty(list_n, cons_d);
        let list_ok = ba_list_sigs_ok
            && match list_d.kind {
                DeclKind::Ind(idx) => {
                    let li = &self.p.inds[idx as usize];
                    let nil_ok = self
                        .p
                        .ctor(nil_n)
                        .is_some_and(|c| c.induct == list_n && c.params == 1 && c.fields == 0);
                    let cons_ok = self
                        .p
                        .ctor(cons_n)
                        .is_some_and(|c| c.induct == list_n && c.params == 1 && c.fields == 2);
                    li.params == 1
                        && li.indices == 0
                        && li.nested == 0
                        && li.all.as_ref() == [list_n]
                        && li.ctors.len() == 2
                        && li.ctors.contains(&nil_n)
                        && li.ctors.contains(&cons_n)
                        && nil_ok
                        && cons_ok
                }
                DeclKind::Axiom => {
                    matches!(nil_d.kind, DeclKind::Axiom) && matches!(cons_d.kind, DeclKind::Axiom)
                }
                DeclKind::Def { .. }
                | DeclKind::Thm(_)
                | DeclKind::Opaque(_)
                | DeclKind::Quot(_)
                | DeclKind::Ctor(_)
                | DeclKind::Rec(_) => false,
            };
        let arr_d = self.decl(array_n)?;
        let amk_d = self.decl(array_mk_n)?;
        let arr_ok = self.src_is_canonical_array_ty(arr_d)
            && self.src_is_canonical_array_mk_ty(array_n, list_n, amk_d)
            && match arr_d.kind {
                DeclKind::Ind(idx) => {
                    let ai = &self.p.inds[idx as usize];
                    let mk_ctor_ok = self.p.ctor(array_mk_n).is_some_and(|c| {
                        c.induct == array_n && c.params == 1 && c.fields == 1 && c.idx == 0
                    });
                    ai.params == 1
                        && ai.indices == 0
                        && ai.nested == 0
                        && ai.all.as_ref() == [array_n]
                        && ai.ctors.as_ref() == [array_mk_n]
                        && mk_ctor_ok
                }
                DeclKind::Axiom => matches!(amk_d.kind, DeclKind::Axiom),
                DeclKind::Def { .. }
                | DeclKind::Thm(_)
                | DeclKind::Opaque(_)
                | DeclKind::Quot(_)
                | DeclKind::Ctor(_)
                | DeclKind::Rec(_) => false,
            };
        if !u8_ok || !u8_on_ok || !list_ok || !arr_ok {
            return Err(V2Error::invalid(
                "INVALID_BYTE_ARRAY",
                "ByteArray literal projection requires canonical UInt8, UInt8.ofNat, Array, Array.mk, and List",
            ));
        }
        if self.byte_array_valid_after < self.limit && self.nat_valid_after < self.limit {
            let max_ix = self.p.by_name[ba_n as usize]
                .max(self.p.by_name[uint8_n as usize])
                .max(self.p.by_name[uint8_of_nat_n as usize])
                .max(self.p.by_name[array_n as usize])
                .max(self.p.by_name[array_mk_n as usize])
                .max(self.p.by_name[list_n as usize])
                .max(self.p.by_name[nil_n as usize])
                .max(self.p.by_name[cons_n as usize])
                .max(self.byte_array_valid_after)
                .max(self.nat_valid_after);
            self.byte_array_expand_valid_after = max_ix;
        }
        Ok(())
    }

    /// Lower `proj% ByteArray 0 (Val::Bytes(bi))` to `Array.mk.{0} UInt8 [UInt8.ofNat b_0, ...]`
    /// per Lean `v4.38` (`pr_16917`).
    pub(crate) fn byte_array_lit_data(&mut self, bi: u32) -> R<V> {
        self.validate_byte_array_expansion()?;
        let uint8_n = self.prim.uint8;
        let uint8_of_nat_n = self.prim.uint8_of_nat;
        let array_mk_n = self.prim.array_mk;
        let nil_n = self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let uint8 = self.require_builtin(uint8_n, "UInt8", 0)?;
        let uint8_of_nat = self.require_builtin(uint8_of_nat_n, "UInt8.ofNat", 0)?;
        let level = self.h.levels.lists.intern(&[0]);
        let array_mk = self.require_builtin(array_mk_n, "Array.mk", level)?;
        let list_nil = self.require_builtin(nil_n, "List.nil", level)?;
        let list_cons = self.require_builtin(cons_n, "List.cons", level)?;
        let mut tail = self.app(list_nil, uint8);
        let bytes = self.p_bytes(bi);
        for &b in bytes.iter().rev() {
            let n = self.v(Val::Small(u64::from(b)));
            let val = self.app(uint8_of_nat, n);
            tail = self.apps(list_cons, &[uint8, val, tail]);
        }
        Ok(self.apps(array_mk, &[uint8, tail]))
    }

    /// Verify that all primitives spliced when lowering `Val::Str` to
    /// `String.ofList (List.cons Char (Char.ofNat c) ... (List.nil Char))` are in scope
    /// and have canonical Lean 4 type signatures.
    pub(crate) fn validate_string_expansion(&mut self) -> R<()> {
        if self.limit > self.string_expand_valid_after {
            return Ok(());
        }
        self.validate_string()?;
        self.validate_nat()?;

        let str_n = self.prim.string;
        let list_n = self.prim.list;
        let nil_n = self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        let char_n = self.prim.char_ty;
        let char_of_nat_n = self.prim.char_of_nat;
        let of_list_n = self.prim.string_of_list;
        if list_n == 0
            || nil_n == 0
            || cons_n == 0
            || char_n == 0
            || char_of_nat_n == 0
            || of_list_n == 0
        {
            return Err(V2Error::invalid(
                "MISSING_PRIMITIVE",
                "string literal expansion requires List, Char, Char.ofNat, and String.ofList",
            ));
        }

        let list_d = self.decl(list_n)?;
        let nil_d = self.decl(nil_n)?;
        let cons_d = self.decl(cons_n)?;
        let list_sigs_ok = self.src_is_canonical_list_ty(list_d)
            && self.src_is_canonical_list_nil_ty(list_n, nil_d)
            && self.src_is_canonical_list_cons_ty(list_n, cons_d);
        let list_ok = list_sigs_ok
            && match list_d.kind {
                DeclKind::Ind(idx) => {
                    let li = &self.p.inds[idx as usize];
                    let nil_ok = self
                        .p
                        .ctor(nil_n)
                        .is_some_and(|c| c.induct == list_n && c.params == 1 && c.fields == 0);
                    let cons_ok = self
                        .p
                        .ctor(cons_n)
                        .is_some_and(|c| c.induct == list_n && c.params == 1 && c.fields == 2);
                    li.params == 1
                        && li.indices == 0
                        && li.nested == 0
                        && li.all.as_ref() == [list_n]
                        && li.ctors.len() == 2
                        && li.ctors.contains(&nil_n)
                        && li.ctors.contains(&cons_n)
                        && nil_ok
                        && cons_ok
                }
                DeclKind::Axiom => {
                    matches!(nil_d.kind, DeclKind::Axiom) && matches!(cons_d.kind, DeclKind::Axiom)
                }
                DeclKind::Def { .. }
                | DeclKind::Thm(_)
                | DeclKind::Opaque(_)
                | DeclKind::Quot(_)
                | DeclKind::Ctor(_)
                | DeclKind::Rec(_) => false,
            };
        if !list_ok {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "string literal expansion requires canonical List inductive",
            ));
        }

        let char_d = self.decl(char_n)?;
        let char_ok = match char_d.kind {
            DeclKind::Ind(idx) => {
                let ci = &self.p.inds[idx as usize];
                char_d.params == 0
                    && ci.params == 0
                    && ci.indices == 0
                    && ci.nested == 0
                    && ci.all.as_ref() == [char_n]
                    && ci.ctors.len() == 1
                    && self.src_is_sort_level(char_d.ty, 1)
            }
            DeclKind::Axiom => char_d.params == 0 && self.src_is_sort_level(char_d.ty, 1),
            DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => false,
        };
        if !char_ok {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "string literal expansion requires canonical Char : Type 0",
            ));
        }

        let con_d = self.decl(char_of_nat_n)?;
        let con_ty = self.p.expr(con_d.ty);
        let char_of_nat_ok = con_d.params == 0
            && con_ty.tag() == TAG_PI
            && self.src_is_const_no_levels(con_ty.a(), self.prim.nat)
            && self.src_is_const_no_levels(con_ty.b(), char_n);
        if !char_of_nat_ok {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "Char.ofNat must have signature `Nat -> Char`",
            ));
        }

        let of_list_d = self.decl(of_list_n)?;
        let of_list_ty = self.p.expr(of_list_d.ty);
        let of_list_ok = of_list_d.params == 0
            && of_list_ty.tag() == TAG_PI
            && self.src_is_const_no_levels(of_list_ty.b(), str_n)
            && {
                let of_list_dom = self.p.expr(of_list_ty.a());
                of_list_dom.tag() == TAG_APP
                    && self.src_is_const_no_levels(of_list_dom.b(), char_n)
                    && {
                        let of_list_list = self.p.expr(of_list_dom.a());
                        of_list_list.tag() == TAG_CONST
                            && of_list_list.a() == list_n
                            && self.p.lists.get(of_list_list.b()).len() == 1
                            && self
                                .h
                                .levels
                                .instantiate(self.p, self.p.lists.get(of_list_list.b())[0], 0)
                                .ok()
                                .is_some_and(|lv| self.h.levels.eq(lv, 0).unwrap_or(false))
                    }
            };
        if !of_list_ok {
            return Err(V2Error::invalid(
                "INVALID_STRING",
                "String.ofList must have signature `List.{0} Char -> String`",
            ));
        }

        if self.string_valid_after < self.limit && self.nat_valid_after < self.limit {
            let max_ix = self.p.by_name[str_n as usize]
                .max(self.p.by_name[self.prim.nat as usize])
                .max(self.p.by_name[list_n as usize])
                .max(self.p.by_name[nil_n as usize])
                .max(self.p.by_name[cons_n as usize])
                .max(self.p.by_name[char_n as usize])
                .max(self.p.by_name[char_of_nat_n as usize])
                .max(self.p.by_name[of_list_n as usize])
                .max(self.string_valid_after)
                .max(self.nat_valid_after);
            self.string_expand_valid_after = max_ix;
        }
        Ok(())
    }

    /// Map native `Nat` bit-width resource caps to `BudgetExhausted` under speculative
    /// equality trials or `Declined` (exit 2) at top level so mathematically valid
    /// over-cap terms never trigger false `Rejected` (exit 1) outcomes.
    #[cold]
    fn nat_limit_error(&self, msg: &'static str) -> V2Error {
        if self.in_speculate {
            V2Error::BudgetExhausted
        } else {
            V2Error::declined(msg)
        }
    }

    pub(crate) fn intern_big(&mut self, n: BigUint) -> R<V> {
        if n.bits() > MAX_BITS {
            return Err(self.nat_limit_error("NAT_OVERFLOW: numeral size limit"));
        }
        if let Some(k) = n.to_u64() {
            return Ok(self.v(Val::Small(k)));
        }
        let idx = u32::try_from(self.h.big.len())
            .ok()
            .filter(|&i| i < ABS)
            .ok_or_else(|| V2Error::declined("worker big-int table overflow"))?;
        self.h.big_bytes += (n.bits() as usize).div_ceil(8);
        self.h.big.push(n);
        Ok(self.v(Val::Big(idx)))
    }

    fn intern_nat_val(&mut self, nv: NatVal) -> R<V> {
        match nv {
            NatVal::Small(k) => Ok(self.v(Val::Small(k))),
            NatVal::Big(b) => self.intern_big(b),
        }
    }

    #[inline]
    pub(crate) fn boolean(&mut self, b: bool) -> R<V> {
        let n = if b { self.prim.yes } else { self.prim.no };
        if n == 0 {
            return Err(V2Error::invalid("MISSING_BOOL", "missing Bool constructor"));
        }
        let d = self.decl(n)?;
        if !matches!(d.kind, DeclKind::Ctor(_)) {
            return Err(V2Error::invalid(
                "INVALID_BOOL",
                "expected Bool constructor",
            ));
        }
        Ok(self.v(Val::Const(n, 0)))
    }

    fn number(&mut self, x: V) -> R<Option<V>> {
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        let try_compute = self.h.slots[x as usize].memo.wh_raw() == 0
            && !self.in_speculate
            && self.has_compute_budget()
            && self.top(x) == 0
            && matches!(
                self.node(x),
                Val::Const(k, _)
                    if matches!(self.p.get(k).map(|d| d.kind), Some(DeclKind::Def { .. }))
            );
        let n = if try_compute {
            if let Some(t) = self.compute(x)? {
                t
            } else {
                self.whnf(x)?
            }
        } else {
            self.whnf(x)?
        };
        Ok(match self.node(n) {
            Val::Small(_) | Val::Big(_) => Some(n),
            Val::Const(k, 0) if self.prim.nat_canonical && k == self.prim.zero && k != 0 => {
                Some(self.v(Val::Small(0)))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => None,
        })
    }

    fn as_nat_val(&self, n: V) -> NatVal {
        match self.node(n) {
            Val::Small(x) => NatVal::Small(x),
            Val::Big(i) => NatVal::Big(self.big(i).clone()),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => unreachable!("as_nat_val requires Small or Big"),
        }
    }

    fn big_op(&mut self, op: NatOp, a: V, b: V) -> R<V> {
        let x = self.as_nat_val(a);
        let y = self.as_nat_val(b);
        match op {
            NatOp::Beq => self.boolean(x.beq(&y)),
            NatOp::Ble => self.boolean(x.ble(&y)),
            NatOp::Add => self.intern_nat_val(x.add(&y)),
            NatOp::Sub => self.intern_nat_val(x.sub(&y)),
            NatOp::Mul => {
                let xb = x.bit_len();
                let yb = y.bit_len();
                if xb > 0 && yb > 0 && xb.saturating_add(yb).saturating_sub(1) > MAX_BITS {
                    return Err(self.nat_limit_error("NAT_OVERFLOW: numeral size limit"));
                }
                self.intern_nat_val(x.mul(&y))
            }
            NatOp::Div => self.intern_nat_val(x.div(&y)),
            NatOp::Mod => self.intern_nat_val(x.mod_(&y)),
            NatOp::Gcd => self.intern_nat_val(x.gcd(&y)),
            NatOp::And => self.intern_nat_val(x.land(&y)),
            NatOp::Or => self.intern_nat_val(x.lor(&y)),
            NatOp::Xor => self.intern_nat_val(x.xor(&y)),
            NatOp::Shr => self.intern_nat_val(x.shift_right(&y)),
            NatOp::Shl => {
                let xb = x.bit_len();
                if xb == 0 {
                    return Ok(self.v(Val::Small(0)));
                }
                let count = match &y {
                    NatVal::Small(k) => *k,
                    NatVal::Big(_) => {
                        return Err(self.nat_limit_error("NAT_SHIFT_LIMIT: Nat.shiftLeft limit"));
                    }
                };
                let Some(bits) = shift_count(xb, count) else {
                    return Err(self.nat_limit_error("NAT_SHIFT_LIMIT: Nat.shiftLeft limit"));
                };
                let shifted = match x {
                    NatVal::Small(k) => {
                        if bits < 64 && u64::from(bits) <= k.leading_zeros() as u64 {
                            NatVal::Small(k << bits)
                        } else {
                            let big = BigUint::from(k) << (bits as usize);
                            NatVal::from_biguint(big)
                        }
                    }
                    NatVal::Big(big) => {
                        let Some(res) = nat_fast::shift_left_big_u32_checked(&big, bits) else {
                            return Err(
                                self.nat_limit_error("NAT_SHIFT_LIMIT: Nat.shiftLeft limit")
                            );
                        };
                        NatVal::from_biguint(res)
                    }
                };
                self.intern_nat_val(shifted)
            }
            NatOp::Pow => {
                let xb = x.bit_len();
                if xb == 0 {
                    return Ok(self.v(Val::Small(u64::from(y.bit_len() == 0))));
                }
                if xb == 1 {
                    return Ok(self.v(Val::Small(1)));
                }
                let exp = match &y {
                    NatVal::Small(k) => u32::try_from(*k).ok().and_then(|e| power_count(xb, e)),
                    NatVal::Big(_) => None,
                }
                .ok_or_else(|| self.nat_limit_error("NAT_POW_LIMIT: Nat.pow limit"))?;
                let res = x
                    .checked_pow(&NatVal::Small(u64::from(exp)))
                    .ok_or_else(|| self.nat_limit_error("NAT_POW_LIMIT: Nat.pow limit"))?;
                self.intern_nat_val(res)
            }
        }
    }

    pub(crate) fn binary_nat(&mut self, op: NatOp, a: V, b: V) -> R<V> {
        let (Val::Small(x), Val::Small(y)) = (self.node(a), self.node(b)) else {
            return self.big_op(op, a, b);
        };
        let r = match op {
            NatOp::Add => x.checked_add(y),
            NatOp::Sub => Some(x.saturating_sub(y)),
            NatOp::Mul => x.checked_mul(y),
            NatOp::Div => Some(x.checked_div(y).unwrap_or(0)),
            NatOp::Mod => Some(x.checked_rem(y).unwrap_or(x)),
            NatOp::Pow if y <= u64::from(u32::MAX) => x.checked_pow(y as u32),
            NatOp::Pow => None,
            NatOp::Gcd => Some(nat_fast::gcd_u64(x, y)),
            NatOp::And => Some(x & y),
            NatOp::Or => Some(x | y),
            NatOp::Xor => Some(x ^ y),
            NatOp::Shl => {
                if y < 64 && y <= u64::from(x.leading_zeros()) {
                    Some(x << y)
                } else {
                    None
                }
            }
            NatOp::Shr => Some(if y >= 64 { 0 } else { x >> y }),
            NatOp::Beq => return self.boolean(x == y),
            NatOp::Ble => return self.boolean(x <= y),
        };
        if let Some(z) = r {
            Ok(self.v(Val::Small(z)))
        } else {
            self.big_op(op, a, b)
        }
    }

    #[inline(always)]
    pub(crate) fn is_nat_pow_app(&self, v: V) -> bool {
        if !self.prim.nat_canonical {
            return false;
        }
        let Val::App(f, _, 2) = self.node(v) else {
            return false;
        };
        matches!(self.node(f), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Pow))
    }

    #[inline]
    fn nat_lit_bits(&self, v: V) -> Option<u64> {
        match self.node(v) {
            Val::Small(k) => Some(u64::from(u64::BITS - k.leading_zeros())),
            Val::Big(i) => Some(self.big(i).bits()),
            Val::Const(k, 0) if self.prim.nat_canonical && k == self.prim.zero && k != 0 => Some(0),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => None,
        }
    }

    /// Sound O(1) monotone lower-bound disproof for `Nat.pow base exp =?= rhs_lit`:
    /// when `base >= 2` (`base_bits >= 2`) and `exp >= 1`, `base^exp >= 2^((base_bits - 1) * exp)`.
    /// Since `rhs < 2^rhs_bits`, if `(base_bits - 1) * exp >= rhs_bits` (or `exp > u64::MAX`),
    /// `Nat.pow base exp != rhs_lit` is mathematically certain without materializing `base^exp`.
    #[cold]
    #[inline(never)]
    pub(crate) fn disprove_nat_pow_eq(&mut self, pow_term: V, other: V) -> R<bool> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(false);
        }
        let Val::App(f, _, 2) = self.node(pow_term) else {
            return Ok(false);
        };
        let Val::Const(pow_n, 0) = self.node(f) else {
            return Ok(false);
        };
        if self.prim.nat_op(pow_n) != Some(NatOp::Pow) {
            return Ok(false);
        }
        if !self
            .p
            .by_name
            .get(pow_n as usize)
            .is_some_and(|&ix| ix < self.limit)
        {
            return Ok(false);
        }
        let Some(rhs_bits) = self.nat_lit_bits(other) else {
            return Ok(false);
        };
        let base_e = self.slice(pow_term)[0];
        let exp_e = self.slice(pow_term)[1];
        if matches!(self.node(self.head(exp_e)), Val::Local(..))
            || matches!(self.node(self.head(base_e)), Val::Local(..))
        {
            return Ok(false);
        }
        // Respect Lean 4's recursion order on the 2nd argument (`exp` first) so
        // `Nat.pow <heavy> 0` never forces evaluating `<heavy>`.
        let Some(exp_v) = self.number(exp_e)? else {
            return Ok(false);
        };
        let exp_u64 = match self.node(exp_v) {
            Val::Small(0) => return Ok(false),
            Val::Small(e) => Some(e),
            Val::Big(i) => {
                let b = self.big(i);
                if b.bits() == 0 {
                    return Ok(false);
                }
                b.to_u64()
            }
            Val::Const(k, 0) if k == self.prim.zero && k != 0 => return Ok(false),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => return Ok(false),
        };
        let Some(base_v) = self.number(base_e)? else {
            return Ok(false);
        };
        let Some(base_bits) = self.nat_lit_bits(base_v) else {
            return Ok(false);
        };
        if base_bits < 2 {
            return Ok(false);
        }
        let strictly_greater = match exp_u64 {
            None => true,
            Some(e) => (base_bits - 1)
                .checked_mul(e)
                .is_none_or(|lb| lb >= rhs_bits),
        };
        Ok(strictly_greater)
    }

    /// Lazily verify and cache that `sub_n va (Nat.succ vb) ≡ pred_n (sub_n va vb)` holds
    /// definitionally under the current environment (`Nat.sub` recurses via `Nat.pred`, rather
    /// than double recursion on both arguments).
    fn nat_sub_uses_pred(&mut self, sub_n: Name, pred_n: Name) -> R<bool> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(false);
        }
        let Some(&sub_ix) = self.p.by_name.get(sub_n as usize) else {
            return Ok(false);
        };
        let Some(&pred_ix) = self.p.by_name.get(pred_n as usize) else {
            return Ok(false);
        };
        let min_limit = sub_ix.max(pred_ix).saturating_add(1);
        if self.limit < min_limit {
            return Ok(false);
        }
        if let Some((cs, cp, cl, ok)) = self.nat_sub_pred_cache {
            if cs == sub_n && cp == pred_n && cl == min_limit {
                return Ok(ok);
            }
        }
        if self.depth >= MAX_NATIVE_OS_DEPTH.saturating_sub(32) {
            return Ok(false);
        }
        // Guard against re-entering `step_nat_sub_against_pred` during the probe itself.
        self.nat_sub_pred_cache = Some((sub_n, pred_n, min_limit, false));

        let saved_steps = self.steps;
        let saved_budget = self.budget;
        let saved_in_spec = self.in_speculate;
        let saved_spec_depth = self.spec_depth;
        let saved_eq_impure = self.eq_impure;
        let saved_whnf_used_k = self.whnf_used_k;
        let saved_verify_active = self.set_verify_active(false);

        self.steps = 0;
        self.budget = 4096;
        self.in_speculate = false;
        self.spec_depth = 0;
        self.eq_impure = false;
        self.whnf_used_k = false;

        let nat_ty = self.v(Val::Const(self.prim.nat, 0));
        let va = self.local(nat_ty);
        let vb = self.local(nat_ty);
        let sub_fn = self.v(Val::Const(sub_n, 0));
        let pred_fn = self.v(Val::Const(pred_n, 0));
        let succ_fn = self.v(Val::Const(self.prim.succ, 0));
        let succ_vb = self.app(succ_fn, vb);
        let lhs = self.app2(sub_fn, va, succ_vb);
        let sub_ab = self.app2(sub_fn, va, vb);
        let rhs = self.app(pred_fn, sub_ab);
        let ok = self.eq(lhs, rhs).unwrap_or(false);

        self.steps = saved_steps;
        self.budget = saved_budget;
        self.in_speculate = saved_in_spec;
        self.spec_depth = saved_spec_depth;
        self.eq_impure = saved_eq_impure;
        self.whnf_used_k = saved_whnf_used_k;
        self.set_verify_active(saved_verify_active);

        self.nat_sub_pred_cache = Some((sub_n, pred_n, min_limit, ok));
        Ok(ok)
    }

    /// When comparing certified `Nat.sub x k` (`k >= 1`, including `Big` or large `Small`)
    /// against `Nat.pred _`, step `Nat.sub x k` once to `Nat.pred (Nat.sub x (k - 1))`
    /// provided `Nat.sub` is verified to satisfy `Nat.sub a (succ b) ≡ Nat.pred (Nat.sub a b)`.
    /// Preserves `DeferDelta` whenever `Nat.sub` is not aligned with `Nat.pred`.
    #[cold]
    #[inline(never)]
    pub(crate) fn step_nat_sub_against_pred(&mut self, sub_term: V, other: V) -> R<Option<V>> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(None);
        }
        let pred_n = self.prim.nat_pred;
        if pred_n == 0 {
            return Ok(None);
        }
        let Val::App(g, _, 1) = self.node(other) else {
            return Ok(None);
        };
        if !matches!(self.node(g), Val::Const(k, 0) if k == pred_n) {
            return Ok(None);
        }
        let Val::App(f, _, 2) = self.node(sub_term) else {
            return Ok(None);
        };
        let Val::Const(sub_n, 0) = self.node(f) else {
            return Ok(None);
        };
        if self.prim.nat_op(sub_n) != Some(NatOp::Sub) {
            return Ok(None);
        }
        if !self
            .p
            .by_name
            .get(sub_n as usize)
            .is_some_and(|&ix| ix < self.limit)
            || !self
                .p
                .by_name
                .get(pred_n as usize)
                .is_some_and(|&ix| ix < self.limit)
        {
            return Ok(None);
        }
        let a = self.slice(sub_term)[0];
        let b = self.slice(sub_term)[1];
        if matches!(self.node(self.head(b)), Val::Local(..)) {
            return Ok(None);
        }
        let Some(y) = self.number(b)? else {
            return Ok(None);
        };
        let y_minus_1 = match self.node(y) {
            Val::Small(0) => return Ok(None),
            Val::Small(k) => self.v(Val::Small(k - 1)),
            Val::Big(i) => {
                if self.big(i).bits() == 0 {
                    return Ok(None);
                }
                let dec = nat_fast::sub_big_small_ref(self.big(i), 1);
                self.intern_nat_val(dec)?
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => return Ok(None),
        };
        if !self.nat_sub_uses_pred(sub_n, pred_n)? {
            return Ok(None);
        }
        let pred_fn = self.v(Val::Const(pred_n, 0));
        let sub_fn = self.v(Val::Const(sub_n, 0));
        let inner = self.app2(sub_fn, a, y_minus_1);
        Ok(Some(self.app(pred_fn, inner)))
    }

    #[inline(always)]
    pub(crate) fn numeric(&self, v: V) -> bool {
        if !self.prim.nat_canonical {
            return false;
        }
        let Val::App(f, _, n) = self.node(v) else {
            return false;
        };
        matches!(
            self.node(f),
            Val::Const(k, 0)
                if (n == 1
                    && ((k == self.prim.succ && k != 0)
                        || (self.p.v320 && k == self.prim.byte_array_size && k != 0)))
                    || (n == 2
                        && ((self.p.v320 && k == self.prim.byte_array_get_as_nat && k != 0)
                            || self.prim.nat_op(k).is_some_and(|op| {
                                self.prim.bool_canonical
                                    || !matches!(op, NatOp::Beq | NatOp::Ble)
                            })))
        )
    }

    #[inline]
    pub(crate) fn is_scalar(&self, v: V) -> bool {
        match self.node(v) {
            Val::Small(_) | Val::Big(_) => true,
            Val::Const(k, 0)
                if k != 0
                    && ((self.prim.nat_canonical && k == self.prim.zero)
                        || (self.prim.bool_canonical
                            && (k == self.prim.yes || k == self.prim.no))) =>
            {
                true
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => false,
        }
    }

    /// Fused `(x >> s) & mask` without materializing a huge shifted intermediate copy.
    fn masked_shift(&mut self, a: V, b: V) -> R<Option<V>> {
        let Val::App(f, _, 2) = self.node(a) else {
            return Ok(None);
        };
        let Val::Const(k, 0) = self.node(f) else {
            return Ok(None);
        };
        if !matches!(self.prim.nat_op(k), Some(NatOp::Shr)) {
            return Ok(None);
        }
        let Some(x) = self.number(self.slice(a)[0])? else {
            return Ok(None);
        };
        let Val::Big(i) = self.node(x) else {
            return Ok(None);
        };
        let Some(shift) = self.number(self.slice(a)[1])? else {
            return Ok(None);
        };
        let Val::Small(s) = self.node(shift) else {
            return Ok(None);
        };
        let Ok(s_u32) = u32::try_from(s) else {
            return Ok(None);
        };
        let Some(mask) = self.number(b)? else {
            return Ok(None);
        };
        let Val::Big(j) = self.node(mask) else {
            return Ok(None);
        };
        let x_digits = self.big(i).to_u32_digits();
        let m_digits = self.big(j).to_u32_digits();
        let word_shift = (s_u32 / 32) as usize;
        let bit_shift = s_u32 % 32;
        if word_shift >= x_digits.len() {
            return Ok(Some(self.v(Val::Small(0))));
        }
        let out_len = m_digits.len().min(x_digits.len() - word_shift);
        let mut out = Vec::with_capacity(out_len);
        for idx in 0..out_len {
            let lo = x_digits[idx + word_shift] >> bit_shift;
            let hi = if bit_shift != 0 && idx + word_shift + 1 < x_digits.len() {
                x_digits[idx + word_shift + 1] << (32 - bit_shift)
            } else {
                0
            };
            out.push((lo | hi) & m_digits[idx]);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        if out.is_empty() {
            return Ok(Some(self.v(Val::Small(0))));
        }
        self.intern_big(BigUint::new(out)).map(Some)
    }

    pub(crate) fn reduce_nat(&mut self, v: V) -> R<NatStep> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(NatStep::Fallback);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.reduce_nat_iter(v);
        }
        let Val::App(f, _, len) = self.node(v) else {
            return Ok(NatStep::Fallback);
        };
        match (self.node(f), len) {
            (Val::Const(n, 0), 1)
                if self.p.v320
                    && n == self.prim.byte_array_size
                    && n != 0
                    && self
                        .p
                        .by_name
                        .get(n as usize)
                        .is_some_and(|&ix| ix < self.limit) =>
            {
                let arg = self.whnf(self.slice(v)[0])?;
                if let Val::Bytes(bi) = self.node(arg) {
                    let sz = self.p_bytes(bi).len() as u64;
                    return Ok(NatStep::Reduced(self.v(Val::Small(sz))));
                }
                Ok(NatStep::Fallback)
            }
            (Val::Const(n, 0), 1) if n == self.prim.succ && n != 0 => {
                // Iteratively peel consecutive `Nat.succ` chains so arbitrarily deep
                // Peano numerals reduce in O(1) OS stack frames.
                let mut count = 1u64;
                let mut cur = self.slice(v)[0];
                while self.h.slots[cur as usize].memo.wh_raw() == 0 {
                    let Val::App(sf, _, 1) = self.node(cur) else {
                        break;
                    };
                    if matches!(self.node(sf), Val::Const(sn, 0) if sn == self.prim.succ) {
                        count = count.saturating_add(1);
                        cur = self.slice(cur)[0];
                    } else {
                        break;
                    }
                }
                let Some(y) = self.number(cur)? else {
                    return Ok(NatStep::Fallback);
                };
                if let Val::Small(k) = self.node(y) {
                    if let Some(sum) = k.checked_add(count) {
                        return Ok(NatStep::Reduced(self.v(Val::Small(sum))));
                    }
                }
                let big = match self.node(y) {
                    Val::Small(k) => BigUint::from(k) + count,
                    Val::Big(i) => nat_fast::add_big_small_ref(self.big(i), count),
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::App(..)
                    | Val::Pi(..)
                    | Val::Lam(..)
                    | Val::Let(..)
                    | Val::Proj(..)
                    | Val::Str(_)
                    | Val::Bytes(_) => unreachable!(),
                };
                Ok(NatStep::Reduced(self.intern_big(big)?))
            }
            (Val::Const(n, 0), 2)
                if self.p.v320
                    && n == self.prim.byte_array_get_as_nat
                    && n != 0
                    && self
                        .p
                        .by_name
                        .get(n as usize)
                        .is_some_and(|&ix| ix < self.limit) =>
            {
                let a = self.slice(v)[0];
                let b = self.slice(v)[1];
                let arg1 = self.whnf(a)?;
                let Val::Bytes(bi) = self.node(arg1) else {
                    return Ok(NatStep::Fallback);
                };
                let Some(arg2) = self.number(b)? else {
                    return Ok(NatStep::Fallback);
                };
                let bytes = self.p_bytes(bi);
                let out = if let Val::Small(k) = self.node(arg2) {
                    if k < bytes.len() as u64 {
                        u64::from(bytes[k as usize])
                    } else {
                        0
                    }
                } else {
                    0
                };
                Ok(NatStep::Reduced(self.v(Val::Small(out))))
            }
            (Val::Const(n, 0), 2) => {
                let a = self.slice(v)[0];
                let b = self.slice(v)[1];
                let Some(op) = self.prim.nat_op(n) else {
                    return Ok(NatStep::Fallback);
                };
                if !self
                    .p
                    .by_name
                    .get(n as usize)
                    .is_some_and(|&ix| ix < self.limit)
                {
                    return Ok(NatStep::Fallback);
                }
                if matches!(op, NatOp::Beq | NatOp::Ble) && !self.prim.bool_canonical {
                    return Ok(NatStep::Fallback);
                }
                if matches!(op, NatOp::Add | NatOp::Sub | NatOp::Mul | NatOp::Pow)
                    && matches!(self.node(self.head(b)), Val::Local(..))
                {
                    return Ok(NatStep::Fallback);
                }
                if matches!(self.node(self.head(a)), Val::Local(..)) && op != NatOp::Sub {
                    return Ok(NatStep::Fallback);
                }
                if op == NatOp::And {
                    if let Some(res) = self.masked_shift(a, b)? {
                        return Ok(NatStep::Reduced(res));
                    }
                }
                // `Nat.add`, `Nat.sub`, `Nat.mul`, and `Nat.pow` are structurally recursive
                // on their second argument `b`: evaluate `b` first whenever `a` is not already
                // a concrete literal (matching Lean 4's recursion order so open/stuck `b` never
                // forces a potentially recursive/non-terminating symbolic `a`, e.g. in `eq_def`).
                // For closed `Nat.add`, if `b` reduces to a small literal (`<= 8`) and `a` is not
                // a pure arithmetic term, defer to lazy delta unfolding.
                // For `Nat.sub` with a stuck minuend `a` and a huge concrete subtrahend `b`
                // (`>= 4096` or `BigUint`), defer delta unfolding instead of unrolling thousands
                // of `Nat.pred` / `Nat.brecOn` frames (sound: keeps `v` intact for congruence).
                if matches!(op, NatOp::Add | NatOp::Sub | NatOp::Mul | NatOp::Pow)
                    && !self.is_nat_lit(a)
                {
                    let Some(y) = self.number(b)? else {
                        return Ok(NatStep::Fallback);
                    };
                    if op == NatOp::Pow && matches!(self.node(y), Val::Small(0)) {
                        return Ok(NatStep::Reduced(self.v(Val::Small(1))));
                    }
                    if op == NatOp::Add
                        && self.top(a) == 0
                        && self.top(b) == 0
                        && matches!(self.node(y), Val::Small(k) if k <= 8)
                        && !self.is_pure_nat_val(a)
                    {
                        return Ok(NatStep::Fallback);
                    }
                    let Some(x) = self.number(a)? else {
                        if op == NatOp::Sub
                            && matches!(self.node(y), Val::Big(_) | Val::Small(4096..))
                        {
                            return Ok(NatStep::DeferDelta);
                        }
                        return Ok(NatStep::Fallback);
                    };
                    return Ok(NatStep::Reduced(self.binary_nat(op, x, y)?));
                }
                let Some(x) = self.number(a)? else {
                    return Ok(NatStep::Fallback);
                };
                let Some(y) = self.number(b)? else {
                    return Ok(NatStep::Fallback);
                };
                Ok(NatStep::Reduced(self.binary_nat(op, x, y)?))
            }
            (
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::App(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_),
                _,
            ) => Ok(NatStep::Fallback),
        }
    }

    #[inline]
    fn as_nat_from_whnf(&mut self, n: V) -> Option<V> {
        match self.node(n) {
            Val::Small(_) | Val::Big(_) => Some(n),
            Val::Const(k, 0) if self.prim.nat_canonical && k == self.prim.zero && k != 0 => {
                Some(self.v(Val::Small(0)))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => None,
        }
    }

    /// Drive `orig` through `core` + `delta` (matching `whnf`) without recursing into
    /// `reduce_nat`: returns `Ok(Ok(whnf_v))` when a non-numeric WHNF is reached, or
    /// `Ok(Err(nat_app))` when a `numeric` application is exposed and must be reduced
    /// iteratively by `reduce_nat_iter`.
    fn whnf_for_nat_iter(&mut self, orig: V, start: V, after_failed_nat: bool) -> R<Result<V, V>> {
        if !after_failed_nat {
            let cached = self.h.slots[orig as usize].memo.wh_raw();
            if cached != 0 {
                return Ok(Ok(self.unpack_whnf_hit(orig, cached)));
            }
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }
            let try_compute = !self.in_speculate
                && self.has_compute_budget()
                && self.top(orig) == 0
                && matches!(
                    self.node(orig),
                    Val::Const(k, _)
                        if matches!(self.p.get(k).map(|d| d.kind), Some(DeclKind::Def { .. }))
                );
            if try_compute {
                if let Some(t) = self.compute(orig)? {
                    return Ok(Ok(t));
                }
            }
        }
        let mut v = if after_failed_nat {
            let next = self.delta(start)?;
            if next == start {
                self.h.slots[orig as usize]
                    .memo
                    .set_wh_maybe_impure(orig, start);
                return Ok(Ok(start));
            }
            self.core(next)?
        } else {
            self.core(start)?
        };
        let mut anchor = v;
        let mut steps = 0u64;
        loop {
            let prev = self.h.slots[v as usize].memo.wh_raw();
            if prev != 0 {
                let pv = self.unpack_whnf_hit(v, prev);
                self.h.slots[orig as usize]
                    .memo
                    .set_wh_maybe_impure(orig, pv);
                return Ok(Ok(pv));
            }
            if self.numeric(v) {
                return Ok(Err(v));
            }
            let next = self.delta(v)?;
            if next == v {
                self.h.slots[orig as usize]
                    .memo
                    .set_wh_maybe_impure(orig, v);
                return Ok(Ok(v));
            }
            self.tick_step()?;
            v = self.core(next)?;
            if v == anchor {
                self.h.slots[orig as usize]
                    .memo
                    .set_wh_maybe_impure(orig, v);
                return Ok(Ok(v));
            }
            steps += 1;
            if steps.is_power_of_two() {
                anchor = v;
            }
        }
    }

    /// Heap-backed iterative `reduce_nat` fallback triggered when `self.depth >= NATIVE_DEPTH_LIMIT`,
    /// guaranteeing O(1) OS stack even on 50,000-deep nested `Nat` arithmetic trees (e.g. `conleche`).
    #[cold]
    fn reduce_nat_iter(&mut self, root: V) -> R<NatStep> {
        enum NatFrame {
            Succ {
                orig: V,
                nat_v: V,
                count: u64,
            },
            RhsFirst {
                orig: V,
                nat_v: V,
                op: NatOp,
                lhs: V,
                rhs_orig: V,
            },
            LhsAfterRhs {
                orig: V,
                nat_v: V,
                op: NatOp,
                rhs_val: V,
            },
            BinLhs {
                orig: V,
                nat_v: V,
                op: NatOp,
                rhs: V,
            },
            BinRhs {
                orig: V,
                nat_v: V,
                op: NatOp,
                lhs_val: V,
            },
            ByteArrayGetIdx {
                orig: V,
                nat_v: V,
                bi: u32,
            },
        }

        enum Work {
            /// Dispatch a `numeric` application `nat_v` (whose enclosing pre-delta node is `orig`;
            /// `orig == 0` for the root call).
            ReduceNat { orig: V, nat_v: V },
            /// Reduce arbitrary term `orig` (starting from `start`) to a `Nat` literal for the top frame.
            EvalArg {
                orig: V,
                start: V,
                after_failed_nat: bool,
            },
            /// Deliver `Option<V>` (`Some(nat_val)` or `None` if non-Nat/stuck) to the top frame.
            Deliver(Option<V>),
        }

        let mut frames: Vec<NatFrame> = Vec::with_capacity(128);
        let mut work = Work::ReduceNat {
            orig: 0,
            nat_v: root,
        };

        loop {
            if frames.len() >= 1_048_576 {
                return Err(V2Error::declined("nat reduction depth limit"));
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }

            match work {
                Work::ReduceNat { orig, nat_v } => {
                    let cached = self.h.slots[nat_v as usize].memo.wh_raw();
                    if cached != 0 {
                        let cv = self.unpack_whnf_hit(nat_v, cached);
                        if orig != 0 {
                            self.h.slots[orig as usize]
                                .memo
                                .set_wh_maybe_impure(orig, cv);
                            work = Work::Deliver(self.as_nat_from_whnf(cv));
                            continue;
                        }
                        return Ok(if cv == nat_v {
                            NatStep::DeferDelta
                        } else {
                            NatStep::Reduced(cv)
                        });
                    }
                    let Val::App(f, _, len) = self.node(nat_v) else {
                        if orig == 0 {
                            return Ok(NatStep::Fallback);
                        }
                        work = Work::EvalArg {
                            orig,
                            start: nat_v,
                            after_failed_nat: true,
                        };
                        continue;
                    };
                    match (self.node(f), len) {
                        (Val::Const(n, 0), 1)
                            if self.p.v320
                                && n == self.prim.byte_array_size
                                && n != 0
                                && self
                                    .p
                                    .by_name
                                    .get(n as usize)
                                    .is_some_and(|&ix| ix < self.limit) =>
                        {
                            let arg = self.whnf(self.slice(nat_v)[0])?;
                            if let Val::Bytes(bi) = self.node(arg) {
                                let res = self.v(Val::Small(self.p_bytes(bi).len() as u64));
                                self.h.slots[nat_v as usize]
                                    .memo
                                    .set_wh_maybe_impure(nat_v, res);
                                if orig == 0 {
                                    return Ok(NatStep::Reduced(res));
                                }
                                self.h.slots[orig as usize]
                                    .memo
                                    .set_wh_maybe_impure(orig, res);
                                work = Work::Deliver(Some(res));
                            } else if orig == 0 {
                                return Ok(NatStep::Fallback);
                            } else {
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                            }
                        }
                        (Val::Const(n, 0), 1) if n == self.prim.succ && n != 0 => {
                            let mut count = 1u64;
                            let mut cur = self.slice(nat_v)[0];
                            while self.h.slots[cur as usize].memo.wh_raw() == 0 {
                                let Val::App(sf, _, 1) = self.node(cur) else {
                                    break;
                                };
                                if matches!(self.node(sf), Val::Const(sn, 0) if sn == self.prim.succ)
                                {
                                    count = count.saturating_add(1);
                                    cur = self.slice(cur)[0];
                                } else {
                                    break;
                                }
                            }
                            frames.push(NatFrame::Succ { orig, nat_v, count });
                            work = Work::EvalArg {
                                orig: cur,
                                start: cur,
                                after_failed_nat: false,
                            };
                        }
                        (Val::Const(n, 0), 2)
                            if self.p.v320
                                && n == self.prim.byte_array_get_as_nat
                                && n != 0
                                && self
                                    .p
                                    .by_name
                                    .get(n as usize)
                                    .is_some_and(|&ix| ix < self.limit) =>
                        {
                            let a = self.slice(nat_v)[0];
                            let b = self.slice(nat_v)[1];
                            let arg1 = self.whnf(a)?;
                            if let Val::Bytes(bi) = self.node(arg1) {
                                frames.push(NatFrame::ByteArrayGetIdx { orig, nat_v, bi });
                                work = Work::EvalArg {
                                    orig: b,
                                    start: b,
                                    after_failed_nat: false,
                                };
                            } else if orig == 0 {
                                return Ok(NatStep::Fallback);
                            } else {
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                            }
                        }
                        (Val::Const(n, 0), 2) => {
                            let a = self.slice(nat_v)[0];
                            let b = self.slice(nat_v)[1];
                            let Some(op) = self.prim.nat_op(n).filter(|op| {
                                (self.prim.bool_canonical || !matches!(op, NatOp::Beq | NatOp::Ble))
                                    && self
                                        .p
                                        .by_name
                                        .get(n as usize)
                                        .is_some_and(|&ix| ix < self.limit)
                            }) else {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            if (matches!(op, NatOp::Add | NatOp::Sub | NatOp::Mul | NatOp::Pow)
                                && matches!(self.node(self.head(b)), Val::Local(..)))
                                || (matches!(self.node(self.head(a)), Val::Local(..))
                                    && op != NatOp::Sub)
                            {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            }
                            if matches!(op, NatOp::Add | NatOp::Sub | NatOp::Mul | NatOp::Pow)
                                && !self.is_nat_lit(a)
                            {
                                frames.push(NatFrame::RhsFirst {
                                    orig,
                                    nat_v,
                                    op,
                                    lhs: a,
                                    rhs_orig: b,
                                });
                                work = Work::EvalArg {
                                    orig: b,
                                    start: b,
                                    after_failed_nat: false,
                                };
                            } else {
                                frames.push(NatFrame::BinLhs {
                                    orig,
                                    nat_v,
                                    op,
                                    rhs: b,
                                });
                                work = Work::EvalArg {
                                    orig: a,
                                    start: a,
                                    after_failed_nat: false,
                                };
                            }
                        }
                        _ => {
                            if orig == 0 {
                                return Ok(NatStep::Fallback);
                            }
                            work = Work::EvalArg {
                                orig,
                                start: nat_v,
                                after_failed_nat: true,
                            };
                        }
                    }
                }

                Work::EvalArg {
                    orig,
                    start,
                    after_failed_nat,
                } => match self.whnf_for_nat_iter(orig, start, after_failed_nat)? {
                    Ok(whnf_v) => {
                        work = Work::Deliver(self.as_nat_from_whnf(whnf_v));
                    }
                    Err(nat_v) => {
                        work = Work::ReduceNat { orig, nat_v };
                    }
                },

                Work::Deliver(val_opt) => {
                    let Some(frame) = frames.pop() else {
                        return Ok(match val_opt {
                            Some(v) => NatStep::Reduced(v),
                            None => NatStep::Fallback,
                        });
                    };
                    match frame {
                        NatFrame::Succ { orig, nat_v, count } => {
                            let Some(y) = val_opt else {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            let res = if let Val::Small(k) = self.node(y) {
                                if let Some(sum) = k.checked_add(count) {
                                    self.v(Val::Small(sum))
                                } else {
                                    self.intern_big(BigUint::from(k) + count)?
                                }
                            } else {
                                let big = match self.node(y) {
                                    Val::Small(k) => BigUint::from(k) + count,
                                    Val::Big(i) => nat_fast::add_big_small_ref(self.big(i), count),
                                    Val::Sort(_)
                                    | Val::Local(..)
                                    | Val::Const(..)
                                    | Val::App(..)
                                    | Val::Pi(..)
                                    | Val::Lam(..)
                                    | Val::Let(..)
                                    | Val::Proj(..)
                                    | Val::Str(_)
                                    | Val::Bytes(_) => unreachable!(),
                                };
                                self.intern_big(big)?
                            };
                            self.h.slots[nat_v as usize]
                                .memo
                                .set_wh_maybe_impure(nat_v, res);
                            if orig == 0 {
                                return Ok(NatStep::Reduced(res));
                            }
                            self.h.slots[orig as usize]
                                .memo
                                .set_wh_maybe_impure(orig, res);
                            work = Work::Deliver(Some(res));
                        }
                        NatFrame::RhsFirst {
                            orig,
                            nat_v,
                            op,
                            lhs,
                            rhs_orig,
                        } => {
                            let Some(y) = val_opt else {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            if op == NatOp::Pow && matches!(self.node(y), Val::Small(0)) {
                                let res = self.v(Val::Small(1));
                                self.h.slots[nat_v as usize]
                                    .memo
                                    .set_wh_maybe_impure(nat_v, res);
                                if orig == 0 {
                                    return Ok(NatStep::Reduced(res));
                                }
                                self.h.slots[orig as usize]
                                    .memo
                                    .set_wh_maybe_impure(orig, res);
                                work = Work::Deliver(Some(res));
                                continue;
                            }
                            if op == NatOp::Add
                                && self.top(lhs) == 0
                                && self.top(rhs_orig) == 0
                                && matches!(self.node(y), Val::Small(k) if k <= 8)
                                && !self.is_pure_nat_val(lhs)
                            {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            }
                            frames.push(NatFrame::LhsAfterRhs {
                                orig,
                                nat_v,
                                op,
                                rhs_val: y,
                            });
                            work = Work::EvalArg {
                                orig: lhs,
                                start: lhs,
                                after_failed_nat: false,
                            };
                        }
                        NatFrame::LhsAfterRhs {
                            orig,
                            nat_v,
                            op,
                            rhs_val,
                        } => {
                            let Some(x) = val_opt else {
                                if op == NatOp::Sub
                                    && matches!(
                                        self.node(rhs_val),
                                        Val::Big(_) | Val::Small(4096..)
                                    )
                                {
                                    self.h.slots[nat_v as usize].memo.set_wh_pure(nat_v);
                                    if orig == 0 {
                                        return Ok(NatStep::DeferDelta);
                                    }
                                    self.h.slots[orig as usize]
                                        .memo
                                        .set_wh_maybe_impure(orig, nat_v);
                                    work = Work::Deliver(None);
                                    continue;
                                }
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            let res = self.binary_nat(op, x, rhs_val)?;
                            self.h.slots[nat_v as usize]
                                .memo
                                .set_wh_maybe_impure(nat_v, res);
                            if orig == 0 {
                                return Ok(NatStep::Reduced(res));
                            }
                            self.h.slots[orig as usize]
                                .memo
                                .set_wh_maybe_impure(orig, res);
                            work = Work::Deliver(self.as_nat_from_whnf(res));
                        }
                        NatFrame::BinLhs {
                            orig,
                            nat_v,
                            op,
                            rhs,
                        } => {
                            let Some(x) = val_opt else {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            frames.push(NatFrame::BinRhs {
                                orig,
                                nat_v,
                                op,
                                lhs_val: x,
                            });
                            work = Work::EvalArg {
                                orig: rhs,
                                start: rhs,
                                after_failed_nat: false,
                            };
                        }
                        NatFrame::BinRhs {
                            orig,
                            nat_v,
                            op,
                            lhs_val,
                        } => {
                            let Some(y) = val_opt else {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            let res = self.binary_nat(op, lhs_val, y)?;
                            self.h.slots[nat_v as usize]
                                .memo
                                .set_wh_maybe_impure(nat_v, res);
                            if orig == 0 {
                                return Ok(NatStep::Reduced(res));
                            }
                            self.h.slots[orig as usize]
                                .memo
                                .set_wh_maybe_impure(orig, res);
                            work = Work::Deliver(self.as_nat_from_whnf(res));
                        }
                        NatFrame::ByteArrayGetIdx { orig, nat_v, bi } => {
                            let Some(y) = val_opt else {
                                if orig == 0 {
                                    return Ok(NatStep::Fallback);
                                }
                                work = Work::EvalArg {
                                    orig,
                                    start: nat_v,
                                    after_failed_nat: true,
                                };
                                continue;
                            };
                            let bytes = self.p_bytes(bi);
                            let out = if let Val::Small(k) = self.node(y) {
                                if k < bytes.len() as u64 {
                                    u64::from(bytes[k as usize])
                                } else {
                                    0
                                }
                            } else {
                                0
                            };
                            let res = self.v(Val::Small(out));
                            self.h.slots[nat_v as usize]
                                .memo
                                .set_wh_maybe_impure(nat_v, res);
                            if orig == 0 {
                                return Ok(NatStep::Reduced(res));
                            }
                            self.h.slots[orig as usize]
                                .memo
                                .set_wh_maybe_impure(orig, res);
                            work = Work::Deliver(Some(res));
                        }
                    }
                }
            }
        }
    }

    fn require_builtin(&mut self, name: Name, label: &str, us: List) -> R<V> {
        if name == 0 {
            return Err(V2Error::invalid(
                "MISSING_PRIMITIVE",
                format!("missing primitive {label}"),
            ));
        }
        self.decl(name)?;
        Ok(self.v(Val::Const(name, us)))
    }

    /// O(1) check whether `v` is already a concrete `Nat` literal (`Small`, `Big`, or `Nat.zero`).
    #[inline]
    pub(crate) fn is_nat_lit(&self, mut v: V) -> bool {
        while let Val::Let(_, _, b) = self.node(v) {
            v = b;
        }
        match self.node(v) {
            Val::Small(_) | Val::Big(_) => true,
            Val::Const(n, 0) => self.prim.nat_canonical && n == self.prim.zero && n != 0,
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => false,
        }
    }

    /// True iff `reduce_nat(term)` is safe to run before delta unfolding when comparing
    /// `term` against `other`:
    /// - If `other` is already a `Nat` literal, always allow `reduce_nat`.
    /// - For `Nat.succ x`, avoid forcing an unreduced non-literal `x` prematurely when
    ///   `other` is not a literal (structural `Nat.succ` peeling or delta on `other` is cheaper).
    /// - All binary `NatOp`s (`Nat.add`/`mul`/`pow`/`div`/`beq`/...) run `reduce_nat`
    ///   directly (with `reduce_nat` itself deferring small-RHS `Nat.add` on non-pure LHS).
    #[inline]
    pub(crate) fn allow_reduce_nat(&self, term: V, other: V) -> bool {
        if self.is_nat_lit(other) {
            return true;
        }
        let Val::App(f, _, len) = self.node(term) else {
            return true;
        };
        if len == 1 && matches!(self.node(f), Val::Const(n, 0) if n == self.prim.succ && n != 0) {
            return self.is_nat_lit(self.slice(term)[0]);
        }
        true
    }

    /// Returns `true` if `v` is a closed numeric/struct literal or non-recursive arithmetic
    /// expression containing no `DeclKind::Rec` (or free locals/lambdas). Used in `equality.rs`
    /// to avoid eagerly forcing expensive recursive operands into `Nat` literals before
    /// trying cheap delta unfolding (e.g., `Nat.add (slow + 1) (1 + 0)`).
    pub(crate) fn is_pure_nat_val(&self, root: V) -> bool {
        enum Work {
            Val(V),
            Src(crate::source::E),
        }

        let mut cur = root;
        while let Val::Let(_, _, b) = self.node(cur) {
            cur = b;
        }
        match self.node(cur) {
            Val::Small(_) | Val::Big(_) | Val::Sort(_) => return true,
            Val::Local(..) | Val::Lam(..) | Val::Pi(..) | Val::Str(_) | Val::Bytes(_) => {
                return false
            }
            Val::Const(n, _) => {
                if n == self.prim.zero && n != 0 {
                    return true;
                }
            }
            Val::App(..) | Val::Proj(..) => {}
            Val::Let(..) => unreachable!(),
        }

        let mut stack: [Work; 64] = [const { Work::Val(0) }; 64];
        let mut sp = 1usize;
        stack[0] = Work::Val(cur);
        let mut visited_vals: [V; 32] = [0; 32];
        let mut visited_vals_len = 0usize;
        let mut visited_defs: [Name; 24] = [0; 24];
        let mut visited_defs_len = 0usize;
        let mut budget = 256usize;
        let mut def_hops = 0usize;

        while sp > 0 {
            sp -= 1;
            if budget == 0 {
                return false;
            }
            budget -= 1;

            match stack[sp] {
                Work::Val(mut v) => {
                    while let Val::Let(_, _, b) = self.node(v) {
                        v = b;
                    }
                    if visited_vals[..visited_vals_len].contains(&v) {
                        continue;
                    }
                    if visited_vals_len < visited_vals.len() {
                        visited_vals[visited_vals_len] = v;
                        visited_vals_len += 1;
                    }
                    match self.node(v) {
                        Val::Small(_) | Val::Big(_) | Val::Sort(_) => {}
                        Val::Local(..)
                        | Val::Lam(..)
                        | Val::Pi(..)
                        | Val::Str(_)
                        | Val::Bytes(_) => return false,
                        Val::Proj(_, _, x) => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Val(x);
                            sp += 1;
                        }
                        Val::Const(n, _) => {
                            if n == self.prim.zero
                                || n == self.prim.succ
                                || self.prim.nat_op(n).is_some()
                            {
                                continue;
                            }
                            let Some(d) = self.p.get(n) else {
                                return false;
                            };
                            match d.kind {
                                crate::source::DeclKind::Rec(_) => return false,
                                crate::source::DeclKind::Thm(_)
                                | crate::source::DeclKind::Ctor(_)
                                | crate::source::DeclKind::Ind(_)
                                | crate::source::DeclKind::Axiom
                                | crate::source::DeclKind::Opaque(_)
                                | crate::source::DeclKind::Quot(_) => {}
                                crate::source::DeclKind::Def { rhs, .. } => {
                                    if visited_defs[..visited_defs_len].contains(&n) {
                                        continue;
                                    }
                                    if def_hops >= 24 || sp >= stack.len() {
                                        return false;
                                    }
                                    def_hops += 1;
                                    if visited_defs_len < visited_defs.len() {
                                        visited_defs[visited_defs_len] = n;
                                        visited_defs_len += 1;
                                    }
                                    stack[sp] = Work::Src(rhs);
                                    sp += 1;
                                }
                            }
                        }
                        Val::App(f, _, _) => {
                            // Theorem applications are proof fields; skip their arguments.
                            if let Val::Const(n, _) = self.node(f) {
                                if matches!(
                                    self.p.get(n).map(|d| d.kind),
                                    Some(crate::source::DeclKind::Thm(_))
                                ) {
                                    continue;
                                }
                            }
                            let args = self.slice(v);
                            if sp + 1 + args.len() > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Val(f);
                            sp += 1;
                            for &a in args {
                                stack[sp] = Work::Val(a);
                                sp += 1;
                            }
                        }
                        Val::Let(..) => unreachable!(),
                    }
                }
                Work::Src(e) => {
                    let node = self.p.expr(e);
                    match node.tag() {
                        crate::source::TAG_BVAR
                        | crate::source::TAG_SORT
                        | crate::source::TAG_NAT => {}
                        crate::source::TAG_STR
                        | crate::source::TAG_BYTES
                        | crate::source::TAG_FVAR => return false,
                        crate::source::TAG_PI => {}
                        crate::source::TAG_LAM => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.b());
                            sp += 1;
                        }
                        crate::source::TAG_PROJ => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.b());
                            sp += 1;
                        }
                        crate::source::TAG_APP => {
                            if sp + 2 > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.a());
                            stack[sp + 1] = Work::Src(node.b());
                            sp += 2;
                        }
                        crate::source::TAG_LET => {
                            let (_, val_e) = self.p.lets[node.a() as usize];
                            if sp + 2 > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(val_e);
                            stack[sp + 1] = Work::Src(node.b());
                            sp += 2;
                        }
                        crate::source::TAG_CONST => {
                            let n = node.a();
                            if n == self.prim.zero
                                || n == self.prim.succ
                                || self.prim.nat_op(n).is_some()
                            {
                                continue;
                            }
                            let Some(d) = self.p.get(n) else {
                                return false;
                            };
                            match d.kind {
                                crate::source::DeclKind::Rec(_) => return false,
                                crate::source::DeclKind::Thm(_)
                                | crate::source::DeclKind::Ctor(_)
                                | crate::source::DeclKind::Ind(_)
                                | crate::source::DeclKind::Axiom
                                | crate::source::DeclKind::Opaque(_)
                                | crate::source::DeclKind::Quot(_) => {}
                                crate::source::DeclKind::Def { rhs, .. } => {
                                    if visited_defs[..visited_defs_len].contains(&n) {
                                        continue;
                                    }
                                    if def_hops >= 24 || sp >= stack.len() {
                                        return false;
                                    }
                                    def_hops += 1;
                                    if visited_defs_len < visited_defs.len() {
                                        visited_defs[visited_defs_len] = n;
                                        visited_defs_len += 1;
                                    }
                                    stack[sp] = Work::Src(rhs);
                                    sp += 1;
                                }
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        true
    }

    pub(crate) fn expand_literal(&mut self, v: V) -> R<V> {
        let pred = match self.node(v) {
            Val::Small(0) => {
                if self.prim.zero == 0 {
                    return Err(V2Error::invalid("MISSING_NAT_ZERO", "missing Nat.zero"));
                }
                self.decl(self.prim.zero)?;
                return Ok(self.v(Val::Const(self.prim.zero, 0)));
            }
            Val::Small(k) => self.v(Val::Small(k - 1)),
            Val::Big(i) => {
                let sub = nat_fast::sub_big_small_ref(self.big(i), 1);
                self.intern_nat_val(sub)?
            }
            Val::Str(i) if !self.p.v320 => {
                self.validate_string_expansion()?;
                let ch = self.require_builtin(self.prim.char_ty, "Char", 0)?;
                let of_nat = self.require_builtin(self.prim.char_of_nat, "Char.ofNat", 0)?;
                let level = self.h.levels.lists.intern(&[0]);
                let nil = self.require_builtin(self.prim.list_nil, "List.nil", level)?;
                let cons = self.require_builtin(self.prim.list_cons, "List.cons", level)?;
                let mk = self.require_builtin(self.prim.string_of_list, "String.ofList", 0)?;
                let mut tail = self.app(nil, ch);
                let text = self.p.strings[i as usize].as_ref();
                for c in text.chars().rev() {
                    let n = self.v(Val::Small(u64::from(c as u32)));
                    let value = self.app(of_nat, n);
                    tail = self.apps(cons, &[ch, value, tail]);
                }
                let s = self.app(mk, tail);
                return self.whnf(s);
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => return Ok(v),
        };
        if self.prim.succ == 0 {
            return Err(V2Error::invalid("MISSING_NAT_SUCC", "missing Nat.succ"));
        }
        self.decl(self.prim.succ)?;
        let succ = self.v(Val::Const(self.prim.succ, 0));
        Ok(self.app(succ, pred))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo,
        RecursorRule,
    };
    use crate::CheckPolicy;

    fn build_eq_arena(forged_fields: u32) -> (GlobalArena, NameId) {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nu1 = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lu1 = a.intern_level(LevelNode::Param(nu1));
        let su = a.intern_sort(lu);
        let su1 = a.intern_sort(lu1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let neq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let nrefl = a.intern_name_str(neq, "refl");
        let nrec = a.intern_name_str(neq, "rec");
        let equ = a.intern_const(neq, &[lu]);
        let reflu = a.intern_const(nrefl, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let refl_ret = {
            let t = a.intern_app(equ, b1);
            let t = a.intern_app(t, b0);
            a.intern_app(t, b0)
        };
        let refl_ty = {
            let t = a.intern_forall(nx, b0, refl_ret, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let mot_eq = {
            let t = a.intern_app(equ, b2);
            let t = a.intern_app(t, b1);
            a.intern_app(t, b0)
        };
        let mot_ty = {
            let t = a.intern_forall(nx, mot_eq, su1, BinderInfo::Default);
            a.intern_forall(nx, b1, t, BinderInfo::Default)
        };
        let min_refl = {
            let t = a.intern_app(reflu, b2);
            a.intern_app(t, b1)
        };
        let min_ty = {
            let t = a.intern_app(b0, b1);
            a.intern_app(t, min_refl)
        };
        let maj = {
            let t = a.intern_app(equ, b4);
            let t = a.intern_app(t, b3);
            a.intern_app(t, b0)
        };
        let ret = {
            let t = a.intern_app(b3, b1);
            a.intern_app(t, b0)
        };
        let rec_ty = {
            let t = a.intern_forall(nx, maj, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, mot_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let rhs = {
            let t = a.intern_lam(nx, min_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(nx, mot_ty, t, BinderInfo::Default);
            let t = a.intern_lam(nx, b0, t, BinderInfo::Default);
            a.intern_lam(nx, su, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: neq,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([neq]),
                ctors: Box::new([nrefl]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nrefl,
                level_params: Box::new([nu]),
                ty: refl_ty,
                indep_ind: neq,
                cidx: 0,
                num_params: 2,
                num_fields: forged_fields,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nrec,
                level_params: Box::new([nu1, nu]),
                ty: rec_ty,
                all: Box::new([neq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nrefl,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();
        (a, nrefl)
    }

    #[test]
    fn eq_refl_accepts_canonical_shape() {
        let (a, nrefl) = build_eq_arena(0);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        assert_eq!(prim.eq_refl, nrefl.0);
    }

    #[test]
    fn eq_refl_rejects_forged_shape() {
        let (a, _nrefl) = build_eq_arena(1);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        assert_eq!(
            prim.eq_refl, 0,
            "forged Eq.refl with fields != 0 must not register shortcut"
        );
    }

    #[test]
    fn oversized_stuck_nat_sub_defers_delta_and_deep_nat_iter_works() {
        use crate::compute::SharedNaturals;
        use crate::types::{Decl, DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let nnat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let nzero = a.intern_name_str(nnat, "zero");
        let nsucc = a.intern_name_str(nnat, "succ");
        let nrec = a.intern_name_str(nnat, "rec");
        let nadd = a.intern_name_str(nnat, "add");
        let nsub = a.intern_name_str(nnat, "sub");
        let nat_c = a.intern_const(nnat, &[]);
        let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let bin_ty = a.intern_forall(nx, nat_c, succ_ty, BinderInfo::Default);

        a.push_inductive_block(
            vec![InductiveInfo {
                name: nnat,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nnat]),
                ctors: Box::new([nzero, nsucc]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nzero,
                    level_params: Box::new([]),
                    ty: nat_c,
                    indep_ind: nnat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: nsucc,
                    level_params: Box::new([]),
                    ty: succ_ty,
                    indep_ind: nnat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nrec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([nnat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: nzero,
                        nfields: 0,
                        rhs: nat_c,
                    },
                    RecursorRule {
                        ctor: nsucc,
                        nfields: 1,
                        rhs: nat_c,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        let b1 = a.intern_bvar(1);
        let lam1 = a.intern_lam(nx, nat_c, b1, BinderInfo::Default);
        let op_val = a.intern_lam(nx, nat_c, lam1, BinderInfo::Default);
        for op_name in [nadd, nsub] {
            a.push_decl(Decl::Definition {
                name: op_name,
                level_params: Box::new([]),
                ty: bin_ty,
                val: op_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([op_name]),
            });
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        // Synthetic stub `Nat.add`/`Nat.sub` bodies test `reduce_nat` mechanics directly.
        let prim = Primitives::new_uncertified(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let nat_v = c.v(Val::Const(nnat.0, 0));
        let stuck_x = c.local(nat_v);
        let sub_c = c.v(Val::Const(nsub.0, 0));
        let add_c = c.v(Val::Const(nadd.0, 0));
        let huge = c.v(Val::Small(65_536));
        let stuck_sub = c.apps(sub_c, &[stuck_x, huge]);

        // Both native and iterative paths must return DeferDelta on `Nat.sub <stuck> 65536`.
        assert_eq!(c.reduce_nat(stuck_sub).unwrap(), NatStep::DeferDelta);
        c.depth = NATIVE_DEPTH_LIMIT;
        assert_eq!(c.reduce_nat(stuck_sub).unwrap(), NatStep::DeferDelta);

        // Concrete `Nat.sub 65536 65536` must still reduce natively to 0.
        let conc_sub = c.apps(sub_c, &[huge, huge]);
        assert_eq!(
            c.reduce_nat(conc_sub).unwrap(),
            NatStep::Reduced(c.v(Val::Small(0)))
        );

        // Deep nested `Nat.add` chain (2,000 deep, RHS >= 10) at `depth = NATIVE_DEPTH_LIMIT` must reduce cleanly.
        let ten = c.v(Val::Small(10));
        let mut acc = c.v(Val::Small(0));
        for _ in 0..2_000 {
            acc = c.apps(add_c, &[acc, ten]);
        }
        assert_eq!(
            c.reduce_nat(acc).unwrap(),
            NatStep::Reduced(c.v(Val::Small(20_000)))
        );
    }

    #[test]
    fn ind205_unified_max_bits_and_declined_overflow() {
        use crate::arena::intern::GlobalArena;
        use crate::compute::SharedNaturals;
        use crate::source::OwnedProgram;
        use crate::types::KernelOutcome;
        use crate::CheckPolicy;

        assert_eq!(MAX_BITS, nat_fast::MAX_NAT_RESULT_BITS);

        // Exact boundary parity with `nat_fast::MAX_NAT_RESULT_BITS` (`1 << 24`).
        assert_eq!(shift_count(0, u64::MAX), Some(0));
        assert_eq!(shift_count(1, MAX_BITS - 1), Some((MAX_BITS - 1) as u32));
        assert_eq!(shift_count(1, MAX_BITS), None);
        assert_eq!(shift_count(65, MAX_BITS - 65), Some((MAX_BITS - 65) as u32));
        assert_eq!(shift_count(65, MAX_BITS - 64), None);

        assert_eq!(
            power_count(2, (MAX_BITS - 1) as u32),
            Some((MAX_BITS - 1) as u32)
        );
        assert_eq!(power_count(2, MAX_BITS as u32), None);

        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);

        // Over-cap BigUint returns `Declined` (exit 2), never `Rejected` (exit 1).
        let over = BigUint::from(1u64) << (MAX_BITS as usize);
        let err = c.intern_big(over.clone()).unwrap_err();
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("NAT_OVERFLOW")),
            "intern_big overflow must return Declined"
        );

        // Under speculative equality trial, over-cap aborts speculation via BudgetExhausted.
        c.in_speculate = true;
        assert!(matches!(c.intern_big(over), Err(V2Error::BudgetExhausted)));
        c.in_speculate = false;

        // Small and Big bases enforce the exact same `MAX_BITS` cap on `Nat.shiftLeft` and `Nat.pow`.
        let v1 = c.v(Val::Small(1));
        let v2 = c.v(Val::Small(2));
        let cap_v = c.v(Val::Small(MAX_BITS));
        let big_base = c.intern_big(BigUint::from(1u64) << 64).unwrap();
        let big_over_shift = c.v(Val::Small(MAX_BITS - 64));

        for (op, lhs, rhs, tag) in [
            (NatOp::Shl, v1, cap_v, "NAT_SHIFT_LIMIT"),
            (NatOp::Shl, big_base, big_over_shift, "NAT_SHIFT_LIMIT"),
            (NatOp::Pow, v2, cap_v, "NAT_POW_LIMIT"),
        ] {
            let err = c.binary_nat(op, lhs, rhs).unwrap_err();
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains(tag)),
                "{op:?} overflow must return Declined({tag})"
            );
        }

        // Exact in-cap shift succeeds for Small base too.
        let ok_shift = c.v(Val::Small(MAX_BITS - 1));
        let ok_val = c.binary_nat(NatOp::Shl, v1, ok_shift).unwrap();
        assert!(matches!(c.node(ok_val), Val::Big(_)));
    }

    #[test]
    fn v12_issue519_nat_succ_incremental_whnf_linear_time() {
        use crate::arena::intern::GlobalArena;
        use crate::compute::SharedNaturals;
        use crate::source::OwnedProgram;
        use crate::types::{
            BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo,
            RecursorRule,
        };
        use crate::CheckPolicy;

        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero_n = a.intern_name_str(nat_n, "zero");
        let succ_n = a.intern_name_str(nat_n, "succ");
        let rec_n = a.intern_name_str(nat_n, "rec");
        let nat_c = a.intern_const(nat_n, &[]);
        let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat_n]),
                ctors: Box::new([zero_n, succ_n]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: zero_n,
                    level_params: Box::new([]),
                    ty: nat_c,
                    indep_ind: nat_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ_n,
                    level_params: Box::new([]),
                    ty: succ_ty,
                    indep_ind: nat_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: zero_n,
                        nfields: 0,
                        rhs: nat_c,
                    },
                    RecursorRule {
                        ctor: succ_n,
                        nfields: 1,
                        rhs: nat_c,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new_uncertified(&view);
        assert!(prim.nat_canonical);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let succ_v = c.v_const(succ_n.0, 0);
        let nat_v = c.v_const(nat_n.0, 0);

        // 1. Concrete Peano chain: incremental whnf of `Nat.succ^k 0` for k = 1..=2000
        // stops at the cached `wh_raw` of `k - 1` in O(1) per prefix.
        let mut cur = c.v(Val::Small(0));
        let mut chain = Vec::with_capacity(2_000);
        for _ in 0..2_000 {
            cur = c.app(succ_v, cur);
            chain.push(cur);
        }
        let steps_before = c.steps;
        for (idx, &v) in chain.iter().enumerate() {
            let w = c.whnf(v).unwrap();
            assert_eq!(c.node(w), Val::Small((idx + 1) as u64));
        }
        let steps_concrete = c.steps - steps_before;
        assert!(
            steps_concrete < 20_000,
            "incremental concrete Nat.succ whnf should be linear, took {steps_concrete} steps"
        );

        // 2. Stuck Peano chain: `Nat.succ^k x` over a local `x : Nat` also stops at cached
        // `wh_raw` of `k - 1` and returns itself cleanly.
        let x = c.local(nat_v);
        let mut stuck = x;
        let mut stuck_chain = Vec::with_capacity(2_000);
        for _ in 0..2_000 {
            stuck = c.app(succ_v, stuck);
            stuck_chain.push(stuck);
        }
        let steps_before_stuck = c.steps;
        for &v in &stuck_chain {
            assert_eq!(c.whnf(v).unwrap(), v);
        }
        let steps_stuck = c.steps - steps_before_stuck;
        assert!(
            steps_stuck < 20_000,
            "incremental stuck Nat.succ whnf should be linear, took {steps_stuck} steps"
        );
    }
}
