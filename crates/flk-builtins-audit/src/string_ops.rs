//! Strict constructor and symbolic body pinning for `UInt32`, `Char`, `Char.ofNat`,
//! `UInt8`, `Array`, `ByteArray`, `ByteArray.IsValidUTF8`, `List.utf8Encode`, and `String`.

use flk_ir::types::{KernelError, NameId};
use flk_kernel::audit_support::{AuditDeclKind, AuditProgramView, AuditVal as V};

use crate::families::{
    check_bitvec_canonical, check_fin_canonical, check_nat_le_canonical, check_or_and_canonical,
    BoolFamily, ListFamily, NatFamily,
};
use crate::nat_ops::VerifiedNatOps;
use crate::spec::{
    check_ctor_spec, check_ind_spec, match_ty_pat, pat_app, pat_bv, pat_c0, pat_cp, pat_cz, pat_pi,
    pat_pis, pat_prop, pat_type0, pat_type_p, CtorSpec, IndSpec,
};
use crate::subset::{AuditDeclIndex, LevelPool};
use crate::{pin_err, PinTc};

#[derive(Copy, Clone)]
pub(crate) enum UInt32Repr {
    BitVec {
        u32_n: NameId,
        bitvec_n: NameId,
        fin_n: NameId,
    },
    Fin {
        u32_n: NameId,
        fin_n: NameId,
    },
}

impl UInt32Repr {
    pub(crate) fn u32_name(self) -> NameId {
        match self {
            Self::BitVec { u32_n, .. } | Self::Fin { u32_n, .. } => u32_n,
        }
    }

    pub(crate) fn project_to_nat(self, tc: &mut PinTc<'_>, u32_expr: V) -> V {
        match self {
            Self::BitVec {
                u32_n,
                bitvec_n,
                fin_n,
            } => {
                let bv = tc.mk_proj(u32_n, 0, u32_expr);
                let fin = tc.mk_proj(bitvec_n, 0, bv);
                tc.mk_proj(fin_n, 0, fin)
            }
            Self::Fin { u32_n, fin_n } => {
                let fin = tc.mk_proj(u32_n, 0, u32_expr);
                tc.mk_proj(fin_n, 0, fin)
            }
        }
    }
}

#[derive(Copy, Clone)]
pub(crate) struct ByteArrayFamily {
    pub(crate) ba_n: NameId,
    pub(crate) u8_n: NameId,
    pub(crate) bitvec_n: NameId,
    pub(crate) fin_n: NameId,
    pub(crate) utf8_n: Option<NameId>,
}

#[derive(Copy, Clone)]
enum StringCtorKind {
    OfByteArray {
        ctor_n: NameId,
        ba_n: NameId,
        u8_n: NameId,
        bitvec_n: NameId,
        fin_n: NameId,
    },
    OfListCtor {
        ctor_n: NameId,
    },
}

pub(crate) fn check_uint32_strict(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat_family: Option<NatFamily>,
    verified_nat: &VerifiedNatOps,
) -> Result<Option<UInt32Repr>, KernelError> {
    let Some((u32_n, decl)) = idx.get_path(view, &["UInt32"]) else {
        return Ok(None);
    };
    let nat = nat_family.ok_or_else(|| pin_err("`UInt32` requires pinned built-in `Nat`"))?;
    let AuditDeclKind::Ind(ind) = decl.kind else {
        return Err(pin_err(
            "`UInt32` must be an inductive structure (`UInt32 : Type 0`)",
        ));
    };
    let ctor_n = NameId(
        *ind.ctors
            .first()
            .ok_or_else(|| pin_err("`UInt32` missing constructor"))?,
    );
    check_ind_spec(
        view,
        pool,
        decl,
        &IndSpec::struct0(u32_n, "UInt32", &[ctor_n]),
    )?;

    let is_of_bitvec = view.name_matches_str_path(ctor_n, &["UInt32", "ofBitVec"]);
    let is_mk = view.name_matches_str_path(ctor_n, &["UInt32", "mk"]);
    if !is_of_bitvec && !is_mk {
        return Err(pin_err(format!(
            "`UInt32` constructor must be `UInt32.ofBitVec` or `UInt32.mk`, got `{}`",
            view.format_name(ctor_n)
        )));
    }
    let Some(ctor_decl) = idx.get_unique_decl(view, ctor_n)? else {
        return Err(pin_err("`UInt32` constructor declaration missing"));
    };
    let (c, _) = check_ctor_spec(
        view,
        pool,
        ctor_decl,
        &CtorSpec::new(ctor_n, u32_n, "UInt32 ctor", 0, 0, 1, 0, None),
    )?;
    let c_ty_v = tc.eval_expr(c.ty)?;
    let Some((d_field, _, ret_v)) = tc.peel_pi_any(c_ty_v)? else {
        return Err(pin_err("`UInt32` constructor type must be a function"));
    };
    let u32_c = tc.mk_const(u32_n, &[]);
    if !tc.eq_ok(ret_v, u32_c) {
        return Err(pin_err("`UInt32` constructor must return `UInt32`"));
    }

    let nat_le_n = check_nat_le_canonical(view, idx, pool, nat.nat, nat.succ)?;
    let fin_n = check_fin_canonical(view, idx, pool, tc, nat, nat_le_n)?;
    if is_of_bitvec {
        let pow_n = verified_nat.pow.ok_or_else(|| {
            pin_err("`UInt32.ofBitVec` requires verified `Nat.pow` for `BitVec 32`")
        })?;
        let bitvec_n = check_bitvec_canonical(view, idx, pool, tc, nat, pow_n, fin_n)?;
        let n32 = tc.mk_nat_u64(32);
        let expected_field = tc.call(bitvec_n, &[n32]);
        if !tc.eq_ok(d_field, expected_field) {
            return Err(pin_err("`UInt32.ofBitVec` field type must be `BitVec 32`"));
        }
        Ok(Some(UInt32Repr::BitVec {
            u32_n,
            bitvec_n,
            fin_n,
        }))
    } else {
        let n_2p32 = tc.mk_nat_u64(1u64 << 32);
        let expected_field = tc.call(fin_n, &[n_2p32]);
        if !tc.eq_ok(d_field, expected_field) {
            return Err(pin_err(
                "`UInt32.mk` field type must be `Fin 4294967296` (unbounded `Nat` rejected)",
            ));
        }
        Ok(Some(UInt32Repr::Fin { u32_n, fin_n }))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_char_family_strict(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
    verified_nat: &VerifiedNatOps,
    u32_repr: Option<UInt32Repr>,
) -> Result<Option<(NameId, NameId)>, KernelError> {
    let of_nat_decl = idx.get_path(view, &["Char", "ofNat"]);
    if idx.get_path(view, &["Char"]).is_none() && of_nat_decl.is_none() {
        return Ok(None);
    }

    let (char_n, char_d) = idx.require_path(view, &["Char"], "Char family")?;
    let nat = nat_family.ok_or_else(|| pin_err("`Char` requires pinned built-in `Nat`"))?;
    let u32_r = u32_repr.ok_or_else(|| pin_err("`Char` requires pinned built-in `UInt32`"))?;
    let AuditDeclKind::Ind(ind) = char_d.kind else {
        return Err(pin_err("`Char` must be an inductive structure"));
    };
    let ctor_n = NameId(
        *ind.ctors
            .first()
            .ok_or_else(|| pin_err("`Char` missing constructor"))?,
    );
    check_ind_spec(
        view,
        pool,
        char_d,
        &IndSpec::struct0(char_n, "Char", &[ctor_n]),
    )?;
    if !view.name_matches_str_path(ctor_n, &["Char", "mk"]) {
        return Err(pin_err(format!(
            "`Char` constructor must be `Char.mk`, got `{}`",
            view.format_name(ctor_n)
        )));
    }
    let Some(ctor_decl) = idx.get_unique_decl(view, ctor_n)? else {
        return Err(pin_err("`Char.mk` declaration missing"));
    };
    let (c, _) = check_ctor_spec(
        view,
        pool,
        ctor_decl,
        &CtorSpec::new(ctor_n, char_n, "Char.mk", 0, 0, 2, 0, None),
    )?;

    let nat_le_n = check_nat_le_canonical(view, idx, pool, nat.nat, nat.succ)?;
    let (or_n, and_n) = check_or_and_canonical(view, idx, pool)?;
    let u32_c = tc.mk_const(u32_r.u32_name(), &[]);
    let char_c = tc.mk_const(char_n, &[]);
    let c_d800 = tc.mk_nat_u64(0xd800);
    let c_e000 = {
        let dfff = tc.mk_nat_u64(0xdfff);
        tc.call(nat.succ, &[dfff])
    };
    let c_110000 = tc.mk_nat_u64(0x110000);

    let c_ty_v = tc.eval_expr(c.ty)?;
    let ctor_ok = (|| -> Result<bool, KernelError> {
        let Some((vv, r1)) = tc.peel_pi_eq(c_ty_v, u32_c)? else {
            return Ok(false);
        };
        let Some((d1, _, ret_v)) = tc.peel_pi_any(r1)? else {
            return Ok(false);
        };
        if !tc.eq_ok(ret_v, char_c) || !tc.is_prop_type(d1) {
            return Ok(false);
        }
        let vn = u32_r.project_to_nat(tc, vv);
        let succ_vn = tc.call(nat.succ, &[vn]);
        let lt_d800 = tc.call(nat_le_n, &[succ_vn, c_d800]);
        let gt_dfff = tc.call(nat_le_n, &[c_e000, vn]);
        let lt_110000 = tc.call(nat_le_n, &[succ_vn, c_110000]);
        let hi_range = tc.call(and_n, &[gt_dfff, lt_110000]);
        let expected_valid = tc.call(or_n, &[lt_d800, hi_range]);
        Ok(tc.eq_ok(d1, expected_valid))
    })()?;
    if !ctor_ok {
        return Err(pin_err(
            "`Char.mk` must have canonical signature `(val : UInt32) -> (valid : val.isValidChar) -> Char`",
        ));
    }

    if let Some((of_nat_n, of_nat_d)) = of_nat_decl {
        if !matches!(of_nat_d.kind, AuditDeclKind::Def { .. }) {
            return Err(pin_err(
                "`Char.ofNat` must be a safe definition `Nat -> Char`",
            ));
        }
        if !of_nat_d.level_params.is_empty()
            || !match_ty_pat(
                view,
                pool,
                &[],
                of_nat_d.ty,
                &pat_pi(pat_c0(nat.nat), pat_c0(char_n)),
            )
        {
            return Err(pin_err(
                "`Char.ofNat` must be a safe definition with signature `Nat -> Char` and no level params",
            ));
        }
        let bf = bool_family
            .ok_or_else(|| pin_err("`Char.ofNat` body verification requires canonical `Bool`"))?;
        let bool_rec_n = bf.rec.ok_or_else(|| {
            pin_err("`Char.ofNat` body verification requires canonical `Bool.rec`")
        })?;
        let ble_n = verified_nat
            .ble
            .ok_or_else(|| pin_err("`Char.ofNat` body verification requires verified `Nat.ble`"))?;
        let (or_b_n, _) = idx.require_path(view, &["Bool", "or"], "Char.ofNat")?;
        let (and_b_n, _) = idx.require_path(view, &["Bool", "and"], "Char.ofNat")?;
        let or_b_c = tc.mk_const(or_b_n, &[]);
        let and_b_c = tc.mk_const(and_b_n, &[]);
        tc.check_bool_bin_truth_table(
            or_b_c,
            bf.false_n,
            bf.true_n,
            [
                (false, false, false),
                (false, true, true),
                (true, false, true),
                (true, true, true),
            ],
            "Bool.or",
        )?;
        tc.check_bool_bin_truth_table(
            and_b_c,
            bf.false_n,
            bf.true_n,
            [
                (false, false, false),
                (false, true, false),
                (true, false, false),
                (true, true, true),
            ],
            "Bool.and",
        )?;

        let nat_c = tc.mk_const(nat.nat, &[]);
        let zero_c = tc.mk_const(nat.zero, &[]);
        let vn = tc.push_local(nat_c);
        let succ_vn = tc.call(nat.succ, &[vn]);
        let call = tc.call(of_nat_n, &[vn]);
        let Some(br) = tc.extract_bool_branch(call, bool_rec_n)? else {
            return Err(pin_err(
                "`Char.ofNat` body does not branch on canonical `Nat.isValidChar` predicate",
            ));
        };
        let cond_lo = tc.call(ble_n, &[succ_vn, c_d800]);
        let cond_hi1 = tc.call(ble_n, &[c_e000, vn]);
        let cond_hi2 = tc.call(ble_n, &[succ_vn, c_110000]);
        let cond_hi = tc.call(and_b_n, &[cond_hi1, cond_hi2]);
        let expected_cond = tc.call(or_b_n, &[cond_lo, cond_hi]);
        let check_cp =
            |tc: &mut PinTc<'_>, char_expr: V, expected_cp: V| -> Result<bool, KernelError> {
                let w = tc.whnf(char_expr)?;
                let mut sp = Vec::new();
                let h = tc.unwrap_spine(w, &mut sp);
                if tc.head_const_name(h) != Some(ctor_n) || sp.len() != 2 {
                    return Ok(false);
                }
                let cp = u32_r.project_to_nat(tc, sp[0]);
                Ok(tc.eq_ok(cp, expected_cp))
            };
        if !(tc.eq_ok(br.major, expected_cond)
            && check_cp(tc, br.true_branch, vn)?
            && check_cp(tc, br.false_branch, zero_c)?)
        {
            return Err(pin_err(
                "`Char.ofNat` body violates canonical Unicode scalar value conversion",
            ));
        }
    }
    Ok(Some((char_n, ctor_n)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_uint8_array_bytearray_strict(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    list: ListFamily,
    verified_nat: &VerifiedNatOps,
    char_n: Option<NameId>,
    eq_n: Option<NameId>,
) -> Result<Option<ByteArrayFamily>, KernelError> {
    let utf8_decl = idx.get_path(view, &["ByteArray", "IsValidUTF8"]);
    let ba_size_decl = idx.get_path(view, &["ByteArray", "size"]);
    let ba_get_decl = idx.get_path(view, &["ByteArray", "getAsNat!"]);
    if idx.get_path(view, &["ByteArray"]).is_none()
        && utf8_decl.is_none()
        && ba_size_decl.is_none()
        && ba_get_decl.is_none()
    {
        return Ok(None);
    }

    let (ba_n, ba_d) = idx.require_path(view, &["ByteArray"], "ByteArray family")?;
    let (ba_mk_n, ba_mk_d) = idx.require_path(view, &["ByteArray", "mk"], "ByteArray")?;
    check_ind_spec(
        view,
        pool,
        ba_d,
        &IndSpec::struct0(ba_n, "ByteArray", &[ba_mk_n]),
    )?;

    let pow_n = verified_nat
        .pow
        .ok_or_else(|| pin_err("`ByteArray` pinning requires verified `Nat.pow`"))?;
    let nat_le_n = check_nat_le_canonical(view, idx, pool, nat.nat, nat.succ)?;
    let fin_n = check_fin_canonical(view, idx, pool, tc, nat, nat_le_n)?;
    let bitvec_n = check_bitvec_canonical(view, idx, pool, tc, nat, pow_n, fin_n)?;

    // `UInt8` + `UInt8.ofBitVec : BitVec 8 -> UInt8`
    let (u8_n, u8_d) = idx.require_path(view, &["UInt8"], "ByteArray")?;
    let (u8_ctor_n, u8_ctor_d) = idx.require_path(view, &["UInt8", "ofBitVec"], "UInt8")?;
    check_ind_spec(
        view,
        pool,
        u8_d,
        &IndSpec::new(u8_n, "UInt8", 0, 0, 0, &[u8_ctor_n], Some(pat_type0())).rec(false),
    )?;
    let (u8_c, _) = check_ctor_spec(
        view,
        pool,
        u8_ctor_d,
        &CtorSpec::new(u8_ctor_n, u8_n, "UInt8.ofBitVec", 0, 0, 1, 0, None),
    )?;
    let u8_ty_v = tc.eval_expr(u8_c.ty)?;
    let n8 = tc.mk_nat_u64(8);
    let bv8 = tc.call(bitvec_n, &[n8]);
    let u8_ty = tc.mk_const(u8_n, &[]);
    if !tc
        .peel_pi_eq(u8_ty_v, bv8)?
        .is_some_and(|(_, r)| tc.eq_ok(r, u8_ty))
    {
        return Err(pin_err(
            "`UInt8.ofBitVec` must have signature `BitVec 8 -> UInt8`",
        ));
    }

    // `Array` + `Array.mk : {α : Type u} -> List α -> Array α`
    let (arr_n, arr_d) = idx.require_path(view, &["Array"], "ByteArray")?;
    let (arr_mk_n, arr_mk_d) = idx.require_path(view, &["Array", "mk"], "Array")?;
    check_ind_spec(
        view,
        pool,
        arr_d,
        &IndSpec::new(
            arr_n,
            "Array",
            1,
            1,
            0,
            &[arr_mk_n],
            Some(pat_pi(pat_type_p(0), pat_type_p(0))),
        )
        .rec(false),
    )?;
    check_ctor_spec(
        view,
        pool,
        arr_mk_d,
        &CtorSpec::new(
            arr_mk_n,
            arr_n,
            "Array.mk",
            1,
            1,
            1,
            0,
            Some(pat_pis(
                vec![pat_type_p(0), pat_app(pat_cp(list.list, 0), pat_bv(0))],
                pat_app(pat_cp(arr_n, 0), pat_bv(1)),
            )),
        ),
    )?;

    // `ByteArray.mk : Array.{0} UInt8 -> ByteArray`
    check_ctor_spec(
        view,
        pool,
        ba_mk_d,
        &CtorSpec::new(
            ba_mk_n,
            ba_n,
            "ByteArray.mk",
            0,
            0,
            1,
            0,
            Some(pat_pi(pat_app(pat_cz(arr_n), pat_c0(u8_n)), pat_c0(ba_n))),
        ),
    )?;

    // `ByteArray.IsValidUTF8` + `ByteArray.IsValidUTF8.intro`
    let utf8_n = if let Some((un, ud)) = utf8_decl {
        let (intro_n, intro_d) = idx.require_path(
            view,
            &["ByteArray", "IsValidUTF8", "intro"],
            "ByteArray.IsValidUTF8",
        )?;
        check_ind_spec(
            view,
            pool,
            ud,
            &IndSpec::new(
                un,
                "ByteArray.IsValidUTF8",
                0,
                1,
                0,
                &[intro_n],
                Some(pat_pi(pat_c0(ba_n), pat_prop())),
            ),
        )?;
        let (ic, _) = check_ctor_spec(
            view,
            pool,
            intro_d,
            &CtorSpec::new(intro_n, un, "ByteArray.IsValidUTF8.intro", 0, 1, 2, 0, None),
        )?;
        let (Some(char_id), Some(eq_id)) = (char_n, eq_n) else {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8.intro` requires pinned `Char` and `Eq`",
            ));
        };
        let (utf8_enc_n, _) =
            idx.require_path(view, &["List", "utf8Encode"], "ByteArray.IsValidUTF8.intro")?;
        let l1 = tc.level_one();
        let ba_c = tc.mk_const(ba_n, &[]);
        let char_c = tc.mk_const(char_id, &[]);
        let list_char = tc.call_lvls(list.list, &[0], &[char_c]);
        let ic_ty_v = tc.eval_expr(ic.ty)?;
        let intro_ok = (|| -> Result<bool, KernelError> {
            let Some((vb, r1)) = tc.peel_pi_eq(ic_ty_v, ba_c)? else {
                return Ok(false);
            };
            let Some((vm, r2)) = tc.peel_pi_eq(r1, list_char)? else {
                return Ok(false);
            };
            let Some((dhm, _, ret_v)) = tc.peel_pi_any(r2)? else {
                return Ok(false);
            };
            let enc_m = tc.call(utf8_enc_n, &[vm]);
            let expected_hm = tc.call_lvls(eq_id, &[l1], &[ba_c, vb, enc_m]);
            let expected_ret = tc.call(un, &[vb]);
            Ok(tc.eq_ok(dhm, expected_hm) && tc.eq_ok(ret_v, expected_ret))
        })()?;
        if !intro_ok {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8.intro` must have canonical signature `(b : ByteArray) (m : List Char) (hm : Eq b (List.utf8Encode m)) -> ByteArray.IsValidUTF8 b`",
            ));
        }
        Some(un)
    } else {
        None
    };

    // `ByteArray.size : ByteArray -> Nat` symbolic pinning (pure non-native reduction)
    if let Some((size_n, size_d)) = ba_size_decl {
        if !matches!(size_d.kind, AuditDeclKind::Def { .. })
            || !size_d.level_params.is_empty()
            || !match_ty_pat(
                view,
                pool,
                &[],
                size_d.ty,
                &pat_pi(pat_c0(ba_n), pat_c0(nat.nat)),
            )
        {
            return Err(pin_err(
                "`ByteArray.size` must be a safe definition with signature `ByteArray -> Nat` and no level params",
            ));
        }
        let u8_c = tc.mk_const(u8_n, &[]);
        let list_u8 = tc.call_lvls(list.list, &[0], &[u8_c]);
        let nil_u8 = tc.call_lvls(list.nil, &[0], &[u8_c]);
        let zero_c = tc.mk_const(nat.zero, &[]);
        let arr_nil = tc.call_lvls(arr_mk_n, &[0], &[u8_c, nil_u8]);
        let ba_nil = tc.call(ba_mk_n, &[arr_nil]);
        let size_nil = tc.call(size_n, &[ba_nil]);
        if !tc.eq_ok(size_nil, zero_c) {
            return Err(pin_err(
                "`ByteArray.size` violates base equation `size (ByteArray.mk (Array.mk [])) = 0`",
            ));
        }
        let vb = tc.push_local(u8_c);
        let vbs = tc.push_local(list_u8);
        let cons_b_bs = tc.call_lvls(list.cons, &[0], &[u8_c, vb, vbs]);
        let arr_bs = tc.call_lvls(arr_mk_n, &[0], &[u8_c, vbs]);
        let ba_bs = tc.call(ba_mk_n, &[arr_bs]);
        let arr_cons = tc.call_lvls(arr_mk_n, &[0], &[u8_c, cons_b_bs]);
        let ba_cons = tc.call(ba_mk_n, &[arr_cons]);
        let size_cons = tc.call(size_n, &[ba_cons]);
        let size_bs = tc.call(size_n, &[ba_bs]);
        let succ_size_bs = tc.call(nat.succ, &[size_bs]);
        let step_ok = tc.eq_ok(size_cons, succ_size_bs)
            || verified_nat.add.is_some_and(|add_n| {
                let one = tc.call(nat.succ, &[zero_c]);
                let rhs_add = tc.call(add_n, &[size_bs, one]);
                tc.eq_ok(size_cons, rhs_add)
            });
        if !step_ok {
            return Err(pin_err(
                "`ByteArray.size` violates step equation `size (ByteArray.mk (Array.mk (b :: bs))) = Nat.succ (size (ByteArray.mk (Array.mk bs)))`",
            ));
        }
    }

    // `ByteArray.getAsNat! : ByteArray -> Nat -> Nat` symbolic pinning (pure non-native reduction)
    if let Some((get_n, get_d)) = ba_get_decl {
        if !matches!(get_d.kind, AuditDeclKind::Def { .. })
            || !get_d.level_params.is_empty()
            || !match_ty_pat(
                view,
                pool,
                &[],
                get_d.ty,
                &pat_pis(vec![pat_c0(ba_n), pat_c0(nat.nat)], pat_c0(nat.nat)),
            )
        {
            return Err(pin_err(
                "`ByteArray.getAsNat!` must be a safe definition with signature `ByteArray -> Nat -> Nat` and no level params",
            ));
        }
        let nat_c = tc.mk_const(nat.nat, &[]);
        let u8_c = tc.mk_const(u8_n, &[]);
        let list_u8 = tc.call_lvls(list.list, &[0], &[u8_c]);
        let nil_u8 = tc.call_lvls(list.nil, &[0], &[u8_c]);
        let zero_c = tc.mk_const(nat.zero, &[]);
        let vi = tc.push_local(nat_c);
        let arr_nil = tc.call_lvls(arr_mk_n, &[0], &[u8_c, nil_u8]);
        let ba_nil = tc.call(ba_mk_n, &[arr_nil]);
        let get_nil = tc.call(get_n, &[ba_nil, vi]);
        if !tc.eq_ok(get_nil, zero_c) {
            return Err(pin_err(
                "`ByteArray.getAsNat!` violates nil equation `getAsNat! (ByteArray.mk (Array.mk [])) i = 0`",
            ));
        }
        let vb = tc.push_local(u8_c);
        let vbs = tc.push_local(list_u8);
        let cons_b_bs = tc.call_lvls(list.cons, &[0], &[u8_c, vb, vbs]);
        let arr_bs = tc.call_lvls(arr_mk_n, &[0], &[u8_c, vbs]);
        let ba_bs = tc.call(ba_mk_n, &[arr_bs]);
        let arr_cons = tc.call_lvls(arr_mk_n, &[0], &[u8_c, cons_b_bs]);
        let ba_cons = tc.call(ba_mk_n, &[arr_cons]);
        let get_cons_0 = tc.call(get_n, &[ba_cons, zero_c]);
        let b_bv = tc.mk_proj(u8_n, 0, vb);
        let b_fin = tc.mk_proj(bitvec_n, 0, b_bv);
        let b_nat = tc.mk_proj(fin_n, 0, b_fin);
        if !tc.eq_ok(get_cons_0, b_nat) {
            return Err(pin_err(
                "`ByteArray.getAsNat!` violates head equation `getAsNat! (ByteArray.mk (Array.mk (b :: bs))) 0 = b.toBitVec.toNat`",
            ));
        }
        let succ_vi = tc.call(nat.succ, &[vi]);
        let get_cons_succ = tc.call(get_n, &[ba_cons, succ_vi]);
        let get_bs_i = tc.call(get_n, &[ba_bs, vi]);
        if !tc.eq_ok(get_cons_succ, get_bs_i) {
            return Err(pin_err(
                "`ByteArray.getAsNat!` violates step equation `getAsNat! (ByteArray.mk (Array.mk (b :: bs))) (Nat.succ i) = getAsNat! (ByteArray.mk (Array.mk bs)) i`",
            ));
        }
    }

    Ok(Some(ByteArrayFamily {
        ba_n,
        u8_n,
        bitvec_n,
        fin_n,
        utf8_n,
    }))
}

#[allow(clippy::too_many_arguments)]
fn verify_utf8_encode_chain(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bf: BoolFamily,
    list: ListFamily,
    verified_nat: &VerifiedNatOps,
    u32_r: UInt32Repr,
    char_n: NameId,
    ba_n: NameId,
    u8_n: NameId,
    bitvec_n: NameId,
    fin_n: NameId,
) -> Result<NameId, KernelError> {
    let bool_rec_n = bf
        .rec
        .ok_or_else(|| pin_err("`List.utf8Encode` verification requires canonical `Bool.rec`"))?;
    let (Some(add_n), Some(pow_n), Some(div_n), Some(mod_n), Some(ble_n)) = (
        verified_nat.add,
        verified_nat.pow,
        verified_nat.div,
        verified_nat.mod_n,
        verified_nat.ble,
    ) else {
        return Err(pin_err(
            "`List.utf8Encode` verification requires verified `Nat.add`, `Nat.pow`, `Nat.div`, `Nat.mod`, and `Nat.ble`",
        ));
    };

    let (u8_of_nat_n, _) = idx.require_path(view, &["UInt8", "ofNat"], "List.utf8Encode")?;
    let (enc_char_n, _) =
        idx.require_path(view, &["String", "utf8EncodeChar"], "List.utf8Encode")?;
    let (append_n, _) = idx.require_path(view, &["List", "append"], "List.utf8Encode")?;
    let (concat_n, _) = idx.require_path(view, &["List", "concat"], "List.utf8Encode")?;
    let (flat_map_n, _) = idx.require_path(view, &["List", "flatMap"], "List.utf8Encode")?;
    let (to_ba_n, _) = idx.require_path(view, &["List", "toByteArray"], "List.utf8Encode")?;
    let (to_ba_loop_n, _) =
        idx.require_path(view, &["List", "toByteArray", "loop"], "List.utf8Encode")?;
    let (utf8_enc_n, _) = idx.require_path(view, &["List", "utf8Encode"], "String.ofList")?;
    let (arr_mk_n, _) = idx.require_path(view, &["Array", "mk"], "List.utf8Encode")?;
    let (ba_mk_n, _) = idx.require_path(view, &["ByteArray", "mk"], "List.utf8Encode")?;

    let nat_c = tc.mk_const(nat.nat, &[]);
    let u8_c = tc.mk_const(u8_n, &[]);
    let char_c = tc.mk_const(char_n, &[]);
    let ba_c = tc.mk_const(ba_n, &[]);
    let type0 = {
        let l1 = tc.level_one();
        tc.mk_sort(l1)
    };

    // 1. `UInt8.ofNat n` projects to `n % 2^8` (or `n % 256`).
    {
        let vn = tc.push_local(nat_c);
        let u8_v = tc.call(u8_of_nat_n, &[vn]);
        let bv = tc.mk_proj(u8_n, 0, u8_v);
        let fin = tc.mk_proj(bitvec_n, 0, bv);
        let proj_nat = tc.mk_proj(fin_n, 0, fin);
        let two = tc.mk_nat_u64(2);
        let eight = tc.mk_nat_u64(8);
        let pow2_8 = tc.call(pow_n, &[two, eight]);
        let c256 = tc.mk_nat_u64(256);
        let exp1 = tc.call(mod_n, &[vn, pow2_8]);
        let exp2 = tc.call(mod_n, &[vn, c256]);
        if !(tc.eq_ok(proj_nat, exp1) || tc.eq_ok(proj_nat, exp2)) {
            return Err(pin_err("`UInt8.ofNat` body violates `n % 256` semantics"));
        }
    }

    // 2. `String.utf8EncodeChar c`: table-driven 4-range RFC 3629 UTF-8 branch check.
    {
        let vc = tc.push_local(char_c);
        let c_val = tc.mk_proj(char_n, 0, vc);
        let v = u32_r.project_to_nat(tc, c_val);
        let nil_u8 = tc.call_lvls(list.nil, &[0], &[u8_c]);
        let cons_u8 = tc.call_lvls(list.cons, &[0], &[u8_c]);

        type Utf8ByteStep = (Option<u64>, Option<u64>, Option<u64>);
        type Utf8RangeSpec = (Option<u64>, &'static [Utf8ByteStep]);
        const UTF8_RANGES: &[Utf8RangeSpec] = &[
            (Some(0x7f), &[(None, None, None)]),
            (
                Some(0x7ff),
                &[
                    (Some(64), Some(0x20), Some(0xc0)),
                    (None, Some(0x40), Some(0x80)),
                ],
            ),
            (
                Some(0xffff),
                &[
                    (Some(4096), Some(0x10), Some(0xe0)),
                    (Some(64), Some(0x40), Some(0x80)),
                    (None, Some(0x40), Some(0x80)),
                ],
            ),
            (
                None,
                &[
                    (Some(262_144), Some(0x08), Some(0xf0)),
                    (Some(4096), Some(0x40), Some(0x80)),
                    (Some(64), Some(0x40), Some(0x80)),
                    (None, Some(0x40), Some(0x80)),
                ],
            ),
        ];

        let build_bytes = |tc: &mut PinTc<'_>, specs: &[Utf8ByteStep]| {
            let mut cur = nil_u8;
            for &(div_opt, mask_opt, tag_opt) in specs.iter().rev() {
                let mut x = v;
                if let Some(d) = div_opt {
                    let dc = tc.mk_nat_u64(d);
                    x = tc.call(div_n, &[x, dc]);
                }
                if let Some(m) = mask_opt {
                    let mc = tc.mk_nat_u64(m);
                    x = tc.call(mod_n, &[x, mc]);
                }
                if let Some(t) = tag_opt {
                    let tc_v = tc.mk_nat_u64(t);
                    x = tc.call(add_n, &[x, tc_v]);
                }
                let byte = tc.call(u8_of_nat_n, &[x]);
                cur = tc.apps(cons_u8, &[byte, cur]);
            }
            cur
        };

        let mut cur_expr = tc.call(enc_char_n, &[vc]);
        for &(bound_opt, byte_specs) in UTF8_RANGES {
            let expected_list = build_bytes(tc, byte_specs);
            if let Some(bound) = bound_opt {
                let Some(br) = tc.extract_bool_branch(cur_expr, bool_rec_n)? else {
                    return Err(pin_err(
                        "`String.utf8EncodeChar` missing UTF-8 range branch",
                    ));
                };
                let b_c = tc.mk_nat_u64(bound);
                let expected_cond = tc.call(ble_n, &[v, b_c]);
                if !tc.eq_ok(br.major, expected_cond) || !tc.eq_ok(br.true_branch, expected_list) {
                    return Err(pin_err("`String.utf8EncodeChar` UTF-8 branch mismatch"));
                }
                cur_expr = br.false_branch;
            } else if !tc.eq_ok(cur_expr, expected_list) {
                return Err(pin_err(
                    "`String.utf8EncodeChar` 4-byte UTF-8 branch mismatch",
                ));
            }
        }
    }

    // 3. `List.append` & `List.concat` at abstract `α : Type 0`.
    {
        let va = tc.push_local(type0);
        let list_a = tc.call_lvls(list.list, &[0], &[va]);
        let nil_a = tc.call_lvls(list.nil, &[0], &[va]);
        let cons_a = tc.call_lvls(list.cons, &[0], &[va]);
        let vx = tc.push_local(va);
        let vy = tc.push_local(va);
        let vxs = tc.push_local(list_a);
        let vys = tc.push_local(list_a);
        let cons_x_xs = tc.apps(cons_a, &[vx, vxs]);

        let app_c = tc.call_lvls(append_n, &[0], &[va]);
        let app_nil = tc.apps(app_c, &[nil_a, vys]);
        let app_cons = tc.apps(app_c, &[cons_x_xs, vys]);
        let app_xs_ys = tc.apps(app_c, &[vxs, vys]);
        let cons_x_app = tc.apps(cons_a, &[vx, app_xs_ys]);
        if !tc.eq_ok(app_nil, vys) || !tc.eq_ok(app_cons, cons_x_app) {
            return Err(pin_err(
                "`List.append` violates canonical list concatenation equations",
            ));
        }

        let cat_c = tc.call_lvls(concat_n, &[0], &[va]);
        let cat_nil = tc.apps(cat_c, &[nil_a, vx]);
        let singleton_x = tc.apps(cons_a, &[vx, nil_a]);
        let cat_cons = tc.apps(cat_c, &[cons_x_xs, vy]);
        let cat_xs_y = tc.apps(cat_c, &[vxs, vy]);
        let cons_x_cat = tc.apps(cons_a, &[vx, cat_xs_y]);
        if !tc.eq_ok(cat_nil, singleton_x) || !tc.eq_ok(cat_cons, cons_x_cat) {
            return Err(pin_err("`List.concat` violates canonical snoc equations"));
        }
    }

    // 4. `List.flatMap` at `(Char, UInt8)`.
    let list_char = tc.call_lvls(list.list, &[0], &[char_c]);
    let list_u8 = tc.call_lvls(list.list, &[0], &[u8_c]);
    let nil_u8 = tc.call_lvls(list.nil, &[0], &[u8_c]);
    let cons_u8 = tc.call_lvls(list.cons, &[0], &[u8_c]);
    {
        let nil_char = tc.call_lvls(list.nil, &[0], &[char_c]);
        let cons_char = tc.call_lvls(list.cons, &[0], &[char_c]);
        let f_ty = tc.mk_arrow(char_c, list_u8);
        let vf = tc.push_local(f_ty);
        let vc = tc.push_local(char_c);
        let vcs = tc.push_local(list_char);
        let cons_c_cs = tc.apps(cons_char, &[vc, vcs]);

        let fm_f = tc.call_lvls(flat_map_n, &[0, 0], &[char_c, u8_c, vf]);
        let fm_nil = tc.mk_app(fm_f, nil_char);
        let fm_cons = tc.mk_app(fm_f, cons_c_cs);
        let fc = tc.mk_app(vf, vc);
        let fm_cs = tc.mk_app(fm_f, vcs);
        let expected_cons = tc.call_lvls(append_n, &[0], &[u8_c, fc, fm_cs]);
        if !tc.eq_ok(fm_nil, nil_u8) || !tc.eq_ok(fm_cons, expected_cons) {
            return Err(pin_err(
                "`List.flatMap` violates canonical flatMap equations",
            ));
        }
    }

    // 5. `List.toByteArray` & `List.toByteArray.loop`.
    {
        let arr_mk_u8 = tc.call_lvls(arr_mk_n, &[0], &[u8_c]);
        let cat_u8 = tc.call_lvls(concat_n, &[0], &[u8_c]);
        let vb = tc.push_local(u8_c);
        let vbs = tc.push_local(list_u8);
        let vxs = tc.push_local(list_u8);
        let vr = tc.push_local(ba_c);

        let mk_ba = |tc: &mut PinTc<'_>, xs: V| {
            let arr = tc.mk_app(arr_mk_u8, xs);
            tc.call(ba_mk_n, &[arr])
        };
        let ba_empty = mk_ba(tc, nil_u8);
        let ba_xs = mk_ba(tc, vxs);
        let xs_cat_b = tc.apps(cat_u8, &[vxs, vb]);
        let ba_xs_b = mk_ba(tc, xs_cat_b);
        let cons_b_bs = tc.apps(cons_u8, &[vb, vbs]);

        let loop_nil = tc.call(to_ba_loop_n, &[nil_u8, vr]);
        let loop_cons = tc.call(to_ba_loop_n, &[cons_b_bs, ba_xs]);
        let loop_step = tc.call(to_ba_loop_n, &[vbs, ba_xs_b]);
        let to_ba_bs = tc.call(to_ba_n, &[vbs]);
        let loop_init = tc.call(to_ba_loop_n, &[vbs, ba_empty]);
        if !tc.eq_ok(loop_nil, vr)
            || !tc.eq_ok(loop_cons, loop_step)
            || !tc.eq_ok(to_ba_bs, loop_init)
        {
            return Err(pin_err(
                "`List.toByteArray` violates canonical ByteArray accumulation equations",
            ));
        }
    }

    // 6. `List.utf8Encode l ≡ List.toByteArray (List.flatMap String.utf8EncodeChar l)`.
    {
        let vl = tc.push_local(list_char);
        let lhs = tc.call(utf8_enc_n, &[vl]);
        let enc_fn = tc.mk_const(enc_char_n, &[]);
        let bytes = tc.call_lvls(flat_map_n, &[0, 0], &[char_c, u8_c, enc_fn, vl]);
        let rhs = tc.call(to_ba_n, &[bytes]);
        if !tc.eq_ok(lhs, rhs) {
            return Err(pin_err(
                "`List.utf8Encode` body does not match `List.toByteArray (List.flatMap String.utf8EncodeChar l)`",
            ));
        }
    }

    Ok(utf8_enc_n)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_string_family_strict(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
    list_family: Option<ListFamily>,
    verified_nat: &VerifiedNatOps,
    u32_repr: Option<UInt32Repr>,
    char_info: Option<(NameId, NameId)>,
    ba_info: Option<ByteArrayFamily>,
) -> Result<(), KernelError> {
    let oba_decl = idx.get_path(view, &["String", "ofByteArray"]);
    let of_list_decl = idx.get_path(view, &["String", "ofList"]);
    let mk_decl = idx.get_path(view, &["String", "mk"]);
    if idx.get_path(view, &["String"]).is_none()
        && oba_decl.is_none()
        && of_list_decl.is_none()
        && mk_decl.is_none()
    {
        return Ok(());
    }

    let (str_n, str_d) = idx.require_path(view, &["String"], "String family")?;
    let AuditDeclKind::Ind(ind) = str_d.kind else {
        return Err(pin_err(
            "`String` must be an inductive type (`String : Type 0`)",
        ));
    };
    let ctor_n = NameId(
        *ind.ctors
            .first()
            .ok_or_else(|| pin_err("`String` missing constructor"))?,
    );
    check_ind_spec(
        view,
        pool,
        str_d,
        &IndSpec::struct0(str_n, "String", &[ctor_n]),
    )?;

    let Some(ctor_decl) = idx.get_unique_decl(view, ctor_n)? else {
        return Err(pin_err("`String` constructor declaration missing"));
    };
    let AuditDeclKind::Ctor(ctor) = ctor_decl.kind else {
        return Err(pin_err("`String` constructor is not a `Decl::Constructor`"));
    };
    let ctor_kind = if view.name_matches_str_path(ctor_n, &["String", "ofByteArray"])
        && ctor.num_fields == 2
    {
        let Some(ByteArrayFamily {
            ba_n,
            u8_n,
            bitvec_n,
            fin_n,
            utf8_n: Some(utf8_n),
            ..
        }) = ba_info
        else {
            return Err(pin_err(
                "`String.ofByteArray` requires pinned built-ins `ByteArray` and `ByteArray.IsValidUTF8`",
            ));
        };
        check_ctor_spec(
            view,
            pool,
            ctor_decl,
            &CtorSpec::new(
                ctor_n,
                str_n,
                "String.ofByteArray",
                0,
                0,
                2,
                0,
                Some(pat_pis(
                    vec![pat_c0(ba_n), pat_app(pat_c0(utf8_n), pat_bv(0))],
                    pat_c0(str_n),
                )),
            ),
        )?;
        StringCtorKind::OfByteArray {
            ctor_n,
            ba_n,
            u8_n,
            bitvec_n,
            fin_n,
        }
    } else if (view.name_matches_str_path(ctor_n, &["String", "mk"])
        || view.name_matches_str_path(ctor_n, &["String", "ofList"]))
        && ctor.num_fields == 1
    {
        let (Some(lf), Some((char_n, _))) = (list_family, char_info) else {
            return Err(pin_err(
                "`String.mk`/`String.ofList` constructor requires pinned built-ins `List` and `Char`",
            ));
        };
        check_ctor_spec(
            view,
            pool,
            ctor_decl,
            &CtorSpec::new(
                ctor_n,
                str_n,
                "String ctor",
                0,
                0,
                1,
                0,
                Some(pat_pi(
                    pat_app(pat_cz(lf.list), pat_c0(char_n)),
                    pat_c0(str_n),
                )),
            ),
        )?;
        StringCtorKind::OfListCtor { ctor_n }
    } else {
        return Err(pin_err(
            "`String` constructor does not match canonical `String.ofByteArray` or `String.mk : List Char -> String`",
        ));
    };

    if let Some((oba_n, _)) = oba_decl {
        if oba_n != ctor_n {
            return Err(pin_err(
                "`String.ofByteArray` must be the constructor of `String`",
            ));
        }
    }

    let verified_utf8_enc_n = if let StringCtorKind::OfByteArray {
        ba_n,
        u8_n,
        bitvec_n,
        fin_n,
        ..
    } = ctor_kind
    {
        let (Some(nat), Some(bf), Some(lf), Some(u32_r), Some((char_n, _))) =
            (nat_family, bool_family, list_family, u32_repr, char_info)
        else {
            return Err(pin_err(
                "`String.ofByteArray` requires pinned `Nat`, `Bool`, `List`, `UInt32`, and `Char`",
            ));
        };
        Some(verify_utf8_encode_chain(
            view,
            idx,
            tc,
            nat,
            bf,
            lf,
            verified_nat,
            u32_r,
            char_n,
            ba_n,
            u8_n,
            bitvec_n,
            fin_n,
        )?)
    } else {
        None
    };

    for (label, maybe_decl) in [("String.ofList", of_list_decl), ("String.mk", mk_decl)] {
        let Some((dn, decl)) = maybe_decl else {
            continue;
        };
        if dn == ctor_n {
            continue;
        }
        let (Some(lf), Some((char_n, _))) = (list_family, char_info) else {
            return Err(pin_err(format!(
                "`{label}` requires pinned built-ins `List` and `Char`"
            )));
        };
        if !matches!(decl.kind, AuditDeclKind::Def { .. }) {
            return Err(pin_err(format!(
                "`{label}` must be a safe definition or constructor of `String`"
            )));
        }
        let sig_pat = pat_pi(pat_app(pat_cz(lf.list), pat_c0(char_n)), pat_c0(str_n));
        if !decl.level_params.is_empty() || !match_ty_pat(view, pool, &[], decl.ty, &sig_pat) {
            return Err(pin_err(format!(
                "`{label}` must have canonical signature `List.{{0}} Char -> String` with no level params"
            )));
        }

        let char_c = tc.mk_const(char_n, &[]);
        let list_char = tc.call_lvls(lf.list, &[0], &[char_c]);
        let vl = tc.push_local(list_char);
        let call = tc.call(dn, &[vl]);
        let body_ok = match ctor_kind {
            StringCtorKind::OfListCtor { ctor_n: c_n } => {
                let expected = tc.call(c_n, &[vl]);
                tc.eq_ok(call, expected)
            }
            StringCtorKind::OfByteArray { ctor_n: oba_n, .. } => {
                let utf8_enc_n = verified_utf8_enc_n.expect("verified above");
                let w = tc.whnf(call)?;
                let mut sp = Vec::new();
                let h = tc.unwrap_spine(w, &mut sp);
                let expected_ba = tc.call(utf8_enc_n, &[vl]);
                tc.head_const_name(h) == Some(oba_n)
                    && sp.len() == 2
                    && tc.eq_ok(sp[0], expected_ba)
            }
        };
        if !body_ok {
            return Err(pin_err(format!(
                "`{label}` body violates canonical string construction on abstract `List Char`"
            )));
        }
    }

    Ok(())
}
