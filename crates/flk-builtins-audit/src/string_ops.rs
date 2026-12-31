//! Strict constructor and symbolic body pinning for `UInt32`, `Char`, `Char.ofNat`,
//! `UInt8`, `Array`, `ByteArray`, `ByteArray.{size,getAsNat!,IsValidUTF8}`, `List.utf8Encode`,
//! and `String`.

use flk_ir::types::{KernelError, NameId};
use flk_kernel::audit_support::{AuditDecl, AuditDeclKind, AuditProgramView, AuditVal as V};

use crate::families::{
    check_bitvec_canonical, check_fin_canonical, check_nat_le_canonical, check_or_and_canonical,
    BoolFamily, ListFamily, NatFamily,
};
use crate::nat_ops::VerifiedNatOps;
use crate::spec::{
    check_ctor_spec, check_family, check_ind_spec, match_ty_pat, CtorSpec, IndSpec, TyPat as P,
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
            } => proj_u_to_nat(tc, u32_n, bitvec_n, fin_n, u32_expr),
            Self::Fin { u32_n, fin_n } => {
                let fin = tc.mk_proj(u32_n, 0, u32_expr);
                tc.mk_proj(fin_n, 0, fin)
            }
        }
    }
}

#[inline]
fn proj_u_to_nat(tc: &mut PinTc<'_>, ty_n: NameId, bitvec_n: NameId, fin_n: NameId, x: V) -> V {
    let bv = tc.mk_proj(ty_n, 0, x);
    let fin = tc.mk_proj(bitvec_n, 0, bv);
    tc.mk_proj(fin_n, 0, fin)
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

fn check_struct0_single_ctor<'a>(
    view: &'a AuditProgramView<'a>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    ind_n: NameId,
    ind_d: AuditDecl<'a>,
    label: &str,
) -> Result<(NameId, AuditDecl<'a>), KernelError> {
    let AuditDeclKind::Ind(ind) = ind_d.kind else {
        return Err(pin_err(format!("`{label}` must be an inductive structure")));
    };
    let ctor_n = NameId(
        *ind.ctors
            .first()
            .ok_or_else(|| pin_err(format!("`{label}` missing constructor")))?,
    );
    check_ind_spec(
        view,
        pool,
        ind_d,
        &IndSpec::struct0(ind_n, label, &[ctor_n]),
    )?;
    let ctor_d = idx
        .get_unique_decl(view, ctor_n)?
        .ok_or_else(|| pin_err(format!("`{label}` constructor declaration missing")))?;
    Ok((ctor_n, ctor_d))
}

fn check_def0_sig(
    view: &AuditProgramView<'_>,
    pool: &mut LevelPool<'_>,
    decl: AuditDecl<'_>,
    label: &str,
    sig: &P,
) -> Result<(), KernelError> {
    if !matches!(decl.kind, AuditDeclKind::Def { .. })
        || !decl.level_params.is_empty()
        || !match_ty_pat(view, pool, &[], decl.ty, sig)
    {
        return Err(pin_err(format!(
            "`{label}` must be a safe definition with canonical signature and no level params"
        )));
    }
    Ok(())
}

fn check_def_lparams(
    decl: AuditDecl<'_>,
    label: &str,
    expected_lparams: usize,
) -> Result<(), KernelError> {
    if !matches!(decl.kind, AuditDeclKind::Def { .. })
        || decl.level_params.len() != expected_lparams
    {
        return Err(pin_err(format!(
            "`{label}` must be a safe definition with {expected_lparams} level param(s)"
        )));
    }
    Ok(())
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
    let (ctor_n, ctor_decl) = check_struct0_single_ctor(view, idx, pool, u32_n, decl, "UInt32")?;
    let is_of_bitvec = view.name_matches_str_path(ctor_n, &["UInt32", "ofBitVec"]);
    if !is_of_bitvec && !view.name_matches_str_path(ctor_n, &["UInt32", "mk"]) {
        return Err(pin_err(format!(
            "`UInt32` constructor must be `UInt32.ofBitVec` or `UInt32.mk`, got `{}`",
            view.format_name(ctor_n)
        )));
    }
    let (c, _) = check_ctor_spec(
        view,
        pool,
        ctor_decl,
        &CtorSpec::of(ctor_n, u32_n, "UInt32 ctor", (0, 0, 1, 0), None),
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
    let (ctor_n, ctor_decl) = check_struct0_single_ctor(view, idx, pool, char_n, char_d, "Char")?;
    if !view.name_matches_str_path(ctor_n, &["Char", "mk"]) {
        return Err(pin_err(format!(
            "`Char` constructor must be `Char.mk`, got `{}`",
            view.format_name(ctor_n)
        )));
    }
    let (c, _) = check_ctor_spec(
        view,
        pool,
        ctor_decl,
        &CtorSpec::of(ctor_n, char_n, "Char.mk", (0, 0, 2, 0), None),
    )?;

    let nat_le_n = check_nat_le_canonical(view, idx, pool, nat.nat, nat.succ)?;
    let (or_n, and_n) = check_or_and_canonical(view, idx, pool)?;
    let (u32_c, char_c) = (tc.mk_const(u32_r.u32_name(), &[]), tc.mk_const(char_n, &[]));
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
        let (lt_d800, gt_dfff, lt_110000) = (
            tc.call(nat_le_n, &[succ_vn, c_d800]),
            tc.call(nat_le_n, &[c_e000, vn]),
            tc.call(nat_le_n, &[succ_vn, c_110000]),
        );
        let hi_range = tc.call(and_n, &[gt_dfff, lt_110000]);
        let exp = tc.call(or_n, &[lt_d800, hi_range]);
        Ok(tc.eq_ok(d1, exp))
    })()?;
    if !ctor_ok {
        return Err(pin_err("`Char.mk` must have canonical signature `(val : UInt32) -> (valid : val.isValidChar) -> Char`"));
    }

    if let Some((of_nat_n, of_nat_d)) = of_nat_decl {
        check_def0_sig(
            view,
            pool,
            of_nat_d,
            "Char.ofNat",
            &P::pi(P::c0(nat.nat), P::c0(char_n)),
        )?;
        let bf = bool_family
            .ok_or_else(|| pin_err("`Char.ofNat` body verification requires canonical `Bool`"))?;
        let bool_rec_n = bf.rec.ok_or_else(|| {
            pin_err("`Char.ofNat` body verification requires canonical `Bool.rec`")
        })?;
        let ble_n = verified_nat
            .ble
            .ok_or_else(|| pin_err("`Char.ofNat` body verification requires verified `Nat.ble`"))?;

        let (nat_c, zero_c) = (tc.mk_const(nat.nat, &[]), tc.mk_const(nat.zero, &[]));
        let vn = tc.push_local(nat_c);
        let succ_vn = tc.call(nat.succ, &[vn]);
        let call = tc.call(of_nat_n, &[vn]);
        let Some(br0) = tc.extract_bool_branch(call, bool_rec_n)? else {
            return Err(pin_err(
                "`Char.ofNat` body does not branch on canonical `Nat.isValidChar` predicate",
            ));
        };
        let (cond_lo, cond_hi1, cond_hi2) = (
            tc.call(ble_n, &[succ_vn, c_d800]),
            tc.call(ble_n, &[c_e000, vn]),
            tc.call(ble_n, &[succ_vn, c_110000]),
        );
        let check_cp = |tc: &mut PinTc<'_>, char_expr: V, exp_cp: V| -> Result<bool, KernelError> {
            let w = tc.whnf(char_expr)?;
            let mut sp = Vec::new();
            let h = tc.unwrap_spine(w, &mut sp);
            if tc.head_const_name(h) != Some(ctor_n) || sp.len() != 2 {
                return Ok(false);
            }
            let cp = u32_r.project_to_nat(tc, sp[0]);
            Ok(tc.eq_ok(cp, exp_cp))
        };
        let char_of_nat_ok = if tc.eq_ok(br0.major, cond_lo) {
            // Lean 4.38 `dite` + `instDecidableOr` + `instDecidableAnd` nested decision tree:
            // `if n < 0xd800 then n else if 0xe000 <= n then (if n < 0x110000 then n else 0) else 0`
            if !check_cp(tc, br0.true_branch, vn)? {
                false
            } else if let Some(br1) = tc.extract_bool_branch(br0.false_branch, bool_rec_n)? {
                if !(tc.eq_ok(br1.major, cond_hi1) && check_cp(tc, br1.false_branch, zero_c)?) {
                    false
                } else if let Some(br2) = tc.extract_bool_branch(br1.true_branch, bool_rec_n)? {
                    tc.eq_ok(br2.major, cond_hi2)
                        && check_cp(tc, br2.true_branch, vn)?
                        && check_cp(tc, br2.false_branch, zero_c)?
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            // Lean 4.36/4.37 combined `Bool.or` / `Bool.and` branch:
            let (or_b_n, or_b_d) = idx.require_path(view, &["Bool", "or"], "Char.ofNat")?;
            let (and_b_n, and_b_d) = idx.require_path(view, &["Bool", "and"], "Char.ofNat")?;
            check_def_lparams(or_b_d, "Bool.or", 0)?;
            check_def_lparams(and_b_d, "Bool.and", 0)?;
            let or_tbl = [
                (false, false, false),
                (false, true, true),
                (true, false, true),
                (true, true, true),
            ];
            let and_tbl = [
                (false, false, false),
                (false, true, false),
                (true, false, false),
                (true, true, true),
            ];
            for (op_n, tbl, lbl) in [(or_b_n, or_tbl, "Bool.or"), (and_b_n, and_tbl, "Bool.and")] {
                let op_c = tc.mk_const(op_n, &[]);
                tc.check_bool_bin_truth_table(op_c, bf.false_n, bf.true_n, tbl, lbl)?;
            }
            let cond_hi = tc.call(and_b_n, &[cond_hi1, cond_hi2]);
            let exp_cond = tc.call(or_b_n, &[cond_lo, cond_hi]);
            tc.eq_ok(br0.major, exp_cond)
                && check_cp(tc, br0.true_branch, vn)?
                && check_cp(tc, br0.false_branch, zero_c)?
        };
        if !char_of_nat_ok {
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

    let (u8_n, u8_d) = idx.require_path(view, &["UInt8"], "ByteArray")?;
    let (u8_ctor_n, u8_ctor_d) = idx.require_path(view, &["UInt8", "ofBitVec"], "UInt8")?;
    check_family(
        view,
        pool,
        (
            u8_d,
            IndSpec::of(u8_n, "UInt8", (0, 0, 0), &[u8_ctor_n], Some(P::type0())).rec(false),
        ),
        &[(
            u8_ctor_d,
            CtorSpec::of(u8_ctor_n, u8_n, "UInt8.ofBitVec", (0, 0, 1, 0), None),
        )],
        None,
    )?;
    let u8_ty_v = tc.eval_expr(u8_ctor_d.ty)?;
    let (n8, u8_ty) = (tc.mk_nat_u64(8), tc.mk_const(u8_n, &[]));
    let bv8 = tc.call(bitvec_n, &[n8]);
    if !tc
        .peel_pi_eq(u8_ty_v, bv8)?
        .is_some_and(|(_, r)| tc.eq_ok(r, u8_ty))
    {
        return Err(pin_err(
            "`UInt8.ofBitVec` must have signature `BitVec 8 -> UInt8`",
        ));
    }

    let (arr_n, arr_d) = idx.require_path(view, &["Array"], "ByteArray")?;
    let (arr_mk_n, arr_mk_d) = idx.require_path(view, &["Array", "mk"], "Array")?;
    let arr_mk_pat = P::pis(
        [P::type_p(0), P::cp(list.list, 0).app(P::bv(0))],
        P::cp(arr_n, 0).app(P::bv(1)),
    );
    check_family(
        view,
        pool,
        (
            arr_d,
            IndSpec::of(
                arr_n,
                "Array",
                (1, 1, 0),
                &[arr_mk_n],
                Some(P::pi(P::type_p(0), P::type_p(0))),
            )
            .rec(false),
        ),
        &[(
            arr_mk_d,
            CtorSpec::of(arr_mk_n, arr_n, "Array.mk", (1, 1, 1, 0), Some(arr_mk_pat)),
        )],
        None,
    )?;
    check_ctor_spec(
        view,
        pool,
        ba_mk_d,
        &CtorSpec::of(
            ba_mk_n,
            ba_n,
            "ByteArray.mk",
            (0, 0, 1, 0),
            Some(P::pi(P::cz(arr_n).app(P::c0(u8_n)), P::c0(ba_n))),
        ),
    )?;

    let utf8_n = if let Some((un, ud)) = utf8_decl {
        let (intro_n, intro_d) = idx.require_path(
            view,
            &["ByteArray", "IsValidUTF8", "intro"],
            "ByteArray.IsValidUTF8",
        )?;
        check_family(
            view,
            pool,
            (
                ud,
                IndSpec::of(
                    un,
                    "ByteArray.IsValidUTF8",
                    (0, 1, 0),
                    &[intro_n],
                    Some(P::pi(P::c0(ba_n), P::prop())),
                ),
            ),
            &[(
                intro_d,
                CtorSpec::of(
                    intro_n,
                    un,
                    "ByteArray.IsValidUTF8.intro",
                    (0, 1, 2, 0),
                    None,
                ),
            )],
            None,
        )?;
        let (Some(char_id), Some(eq_id)) = (char_n, eq_n) else {
            return Err(pin_err(
                "`ByteArray.IsValidUTF8.intro` requires pinned `Char` and `Eq`",
            ));
        };
        let (utf8_enc_n, utf8_enc_d) =
            idx.require_path(view, &["List", "utf8Encode"], "ByteArray.IsValidUTF8.intro")?;
        if !utf8_enc_d.level_params.is_empty() {
            return Err(pin_err("`List.utf8Encode` must have 0 level params"));
        }
        let l1 = tc.level_one();
        let (ba_c, char_c) = (tc.mk_const(ba_n, &[]), tc.mk_const(char_id, &[]));
        let list_char = tc.call_lvls(list.list, &[0], &[char_c]);
        let ic_ty_v = tc.eval_expr(intro_d.ty)?;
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
            let exp_hm = tc.call_lvls(eq_id, &[l1], &[ba_c, vb, enc_m]);
            let exp_ret = tc.call(un, &[vb]);
            Ok(tc.eq_ok(dhm, exp_hm) && tc.eq_ok(ret_v, exp_ret))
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

    if ba_size_decl.is_some() || ba_get_decl.is_some() {
        let u8_c = tc.mk_const(u8_n, &[]);
        let list_u8 = tc.call_lvls(list.list, &[0], &[u8_c]);
        let nil_u8 = tc.call_lvls(list.nil, &[0], &[u8_c]);
        let zero_c = tc.mk_const(nat.zero, &[]);
        let (vb, vbs) = (tc.push_local(u8_c), tc.push_local(list_u8));
        let cons_b_bs = tc.call_lvls(list.cons, &[0], &[u8_c, vb, vbs]);
        let mk_ba = |tc: &mut PinTc<'_>, xs: V| {
            let arr = tc.call_lvls(arr_mk_n, &[0], &[u8_c, xs]);
            tc.call(ba_mk_n, &[arr])
        };
        let (ba_nil, ba_bs, ba_cons) = (mk_ba(tc, nil_u8), mk_ba(tc, vbs), mk_ba(tc, cons_b_bs));

        if let Some((size_n, size_d)) = ba_size_decl {
            check_def0_sig(
                view,
                pool,
                size_d,
                "ByteArray.size",
                &P::pi(P::c0(ba_n), P::c0(nat.nat)),
            )?;
            let size_nil = tc.call(size_n, &[ba_nil]);
            if !tc.eq_ok(size_nil, zero_c) {
                return Err(pin_err("`ByteArray.size` violates base equation `size (ByteArray.mk (Array.mk [])) = 0`"));
            }
            let (size_cons, size_bs) = (tc.call(size_n, &[ba_cons]), tc.call(size_n, &[ba_bs]));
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

        if let Some((get_n, get_d)) = ba_get_decl {
            check_def0_sig(
                view,
                pool,
                get_d,
                "ByteArray.getAsNat!",
                &P::pis([P::c0(ba_n), P::c0(nat.nat)], P::c0(nat.nat)),
            )?;
            let nat_c = tc.mk_const(nat.nat, &[]);
            let vi = tc.push_local(nat_c);
            let get_nil = tc.call(get_n, &[ba_nil, vi]);
            if !tc.eq_ok(get_nil, zero_c) {
                return Err(pin_err("`ByteArray.getAsNat!` violates nil equation `getAsNat! (ByteArray.mk (Array.mk [])) i = 0`"));
            }
            let get_cons_0 = tc.call(get_n, &[ba_cons, zero_c]);
            let b_nat = proj_u_to_nat(tc, u8_n, bitvec_n, fin_n, vb);
            if !tc.eq_ok(get_cons_0, b_nat) {
                return Err(pin_err(
                    "`ByteArray.getAsNat!` violates head equation `getAsNat! (ByteArray.mk (Array.mk (b :: bs))) 0 = b.toBitVec.toNat`",
                ));
            }
            let succ_vi = tc.call(nat.succ, &[vi]);
            let (get_cons_succ, get_bs_i) = (
                tc.call(get_n, &[ba_cons, succ_vi]),
                tc.call(get_n, &[ba_bs, vi]),
            );
            if !tc.eq_ok(get_cons_succ, get_bs_i) {
                return Err(pin_err(
                    "`ByteArray.getAsNat!` violates step equation `getAsNat! (ByteArray.mk (Array.mk (b :: bs))) (Nat.succ i) = getAsNat! (ByteArray.mk (Array.mk bs)) i`",
                ));
            }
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
pub(crate) fn verify_utf8_encode_chain(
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

    let (u8_of_nat_n, u8_of_nat_d) =
        idx.require_path(view, &["UInt8", "ofNat"], "List.utf8Encode")?;
    let (enc_char_n, enc_char_d) =
        idx.require_path(view, &["String", "utf8EncodeChar"], "List.utf8Encode")?;
    let (append_n, append_d) = idx.require_path(view, &["List", "append"], "List.utf8Encode")?;
    let (flat_map_n, flat_map_d) =
        idx.require_path(view, &["List", "flatMap"], "List.utf8Encode")?;
    let (utf8_enc_n, utf8_enc_d) =
        idx.require_path(view, &["List", "utf8Encode"], "String.ofList")?;
    let (arr_mk_n, arr_mk_d) = idx.require_path(view, &["Array", "mk"], "List.utf8Encode")?;
    let (ba_mk_n, ba_mk_d) = idx.require_path(view, &["ByteArray", "mk"], "List.utf8Encode")?;
    check_def_lparams(u8_of_nat_d, "UInt8.ofNat", 0)?;
    check_def_lparams(enc_char_d, "String.utf8EncodeChar", 0)?;
    check_def_lparams(append_d, "List.append", 1)?;
    check_def_lparams(flat_map_d, "List.flatMap", 2)?;
    check_def_lparams(utf8_enc_d, "List.utf8Encode", 0)?;
    if arr_mk_d.level_params.len() != 1 || !ba_mk_d.level_params.is_empty() {
        return Err(pin_err(
            "`Array.mk` (1 level param) and `ByteArray.mk` (0 level params) have invalid universe arity",
        ));
    }

    let (nat_c, u8_c, char_c, ba_c) = (
        tc.mk_const(nat.nat, &[]),
        tc.mk_const(u8_n, &[]),
        tc.mk_const(char_n, &[]),
        tc.mk_const(ba_n, &[]),
    );
    let type0 = {
        let l1 = tc.level_one();
        tc.mk_sort(l1)
    };

    // 1. `UInt8.ofNat n` projects to `n % 2^8` (or `n % 256`).
    {
        let vn = tc.push_local(nat_c);
        let u8_v = tc.call(u8_of_nat_n, &[vn]);
        let proj_nat = proj_u_to_nat(tc, u8_n, bitvec_n, fin_n, u8_v);
        let (two, eight, c256) = (tc.mk_nat_u64(2), tc.mk_nat_u64(8), tc.mk_nat_u64(256));
        let pow2_8 = tc.call(pow_n, &[two, eight]);
        let (exp1, exp2) = (tc.call(mod_n, &[vn, pow2_8]), tc.call(mod_n, &[vn, c256]));
        if !(tc.eq_ok(proj_nat, exp1) || tc.eq_ok(proj_nat, exp2)) {
            return Err(pin_err("`UInt8.ofNat` body violates `n % 256` semantics"));
        }
    }

    // 2. `String.utf8EncodeChar c`: 4-range RFC 3629 UTF-8 branch check.
    {
        let vc = tc.push_local(char_c);
        let c_val = tc.mk_proj(char_n, 0, vc);
        let v = u32_r.project_to_nat(tc, c_val);
        let (nil_u8, cons_u8) = (
            tc.call_lvls(list.nil, &[0], &[u8_c]),
            tc.call_lvls(list.cons, &[0], &[u8_c]),
        );
        // `(upper_bound_or_0, &[(div_or_0, mod_or_0, add_or_0)])`
        type Utf8RangeSpec = (u64, &'static [(u64, u64, u64)]);
        const RANGES: &[Utf8RangeSpec] = &[
            (0x7f, &[(0, 0, 0)]),
            (0x7ff, &[(64, 0x20, 0xc0), (0, 0x40, 0x80)]),
            (
                0xffff,
                &[(4096, 0x10, 0xe0), (64, 0x40, 0x80), (0, 0x40, 0x80)],
            ),
            (
                0,
                &[
                    (262_144, 0x08, 0xf0),
                    (4096, 0x40, 0x80),
                    (64, 0x40, 0x80),
                    (0, 0x40, 0x80),
                ],
            ),
        ];
        let mut cur_expr = tc.call(enc_char_n, &[vc]);
        for &(bound, specs) in RANGES {
            let mut exp_list = nil_u8;
            for &(d, m, t) in specs.iter().rev() {
                let mut x = v;
                for (k, op) in [(d, div_n), (m, mod_n), (t, add_n)] {
                    if k != 0 {
                        let kc = tc.mk_nat_u64(k);
                        x = tc.call(op, &[x, kc]);
                    }
                }
                let byte = tc.call(u8_of_nat_n, &[x]);
                exp_list = tc.apps(cons_u8, &[byte, exp_list]);
            }
            if bound != 0 {
                let Some(br) = tc.extract_bool_branch(cur_expr, bool_rec_n)? else {
                    return Err(pin_err(
                        "`String.utf8EncodeChar` missing UTF-8 range branch",
                    ));
                };
                let b_c = tc.mk_nat_u64(bound);
                let exp_cond = tc.call(ble_n, &[v, b_c]);
                if !tc.eq_ok(br.major, exp_cond) || !tc.eq_ok(br.true_branch, exp_list) {
                    return Err(pin_err("`String.utf8EncodeChar` UTF-8 branch mismatch"));
                }
                cur_expr = br.false_branch;
            } else if !tc.eq_ok(cur_expr, exp_list) {
                return Err(pin_err(
                    "`String.utf8EncodeChar` 4-byte UTF-8 branch mismatch",
                ));
            }
        }
    }

    // 3. `List.append` at abstract `α : Type 0`.
    {
        let va = tc.push_local(type0);
        let (list_a, nil_a, cons_a) = (
            tc.call_lvls(list.list, &[0], &[va]),
            tc.call_lvls(list.nil, &[0], &[va]),
            tc.call_lvls(list.cons, &[0], &[va]),
        );
        let (vx, vxs, vys) = (
            tc.push_local(va),
            tc.push_local(list_a),
            tc.push_local(list_a),
        );
        let cons_x_xs = tc.apps(cons_a, &[vx, vxs]);
        let app_c = tc.call_lvls(append_n, &[0], &[va]);
        let (app_nil, app_cons, app_xs_ys) = (
            tc.apps(app_c, &[nil_a, vys]),
            tc.apps(app_c, &[cons_x_xs, vys]),
            tc.apps(app_c, &[vxs, vys]),
        );
        let cons_x_app = tc.apps(cons_a, &[vx, app_xs_ys]);
        if !tc.eq_ok(app_nil, vys) || !tc.eq_ok(app_cons, cons_x_app) {
            return Err(pin_err(
                "`List.append` violates canonical list concatenation equations",
            ));
        }
    }

    // 4. `List.flatMap` and `List.utf8Encode` (supports both Lean >= 4.38 direct
    //    `ByteArray.mk (Array.mk UInt8 (List.flatMap ...))` and Lean 4.36/4.37 `List.toByteArray`).
    let (list_char, list_u8, nil_u8, cons_u8) = (
        tc.call_lvls(list.list, &[0], &[char_c]),
        tc.call_lvls(list.list, &[0], &[u8_c]),
        tc.call_lvls(list.nil, &[0], &[u8_c]),
        tc.call_lvls(list.cons, &[0], &[u8_c]),
    );
    {
        let (nil_char, cons_char) = (
            tc.call_lvls(list.nil, &[0], &[char_c]),
            tc.call_lvls(list.cons, &[0], &[char_c]),
        );
        let f_ty = tc.mk_arrow(char_c, list_u8);
        let (vf, vc, vcs) = (
            tc.push_local(f_ty),
            tc.push_local(char_c),
            tc.push_local(list_char),
        );
        let cons_c_cs = tc.apps(cons_char, &[vc, vcs]);
        let fm_f = tc.call_lvls(flat_map_n, &[0, 0], &[char_c, u8_c, vf]);
        let (fm_nil, fm_cons, fc, fm_cs) = (
            tc.mk_app(fm_f, nil_char),
            tc.mk_app(fm_f, cons_c_cs),
            tc.mk_app(vf, vc),
            tc.mk_app(fm_f, vcs),
        );
        let exp_cons = tc.call_lvls(append_n, &[0], &[u8_c, fc, fm_cs]);
        if !tc.eq_ok(fm_nil, nil_u8) || !tc.eq_ok(fm_cons, exp_cons) {
            return Err(pin_err(
                "`List.flatMap` violates canonical flatMap equations",
            ));
        }
    }
    let vl = tc.push_local(list_char);
    let lhs = tc.call(utf8_enc_n, &[vl]);
    let enc_fn = tc.mk_const(enc_char_n, &[]);
    let bytes = tc.call_lvls(flat_map_n, &[0, 0], &[char_c, u8_c, enc_fn, vl]);
    let arr_bytes = tc.call_lvls(arr_mk_n, &[0], &[u8_c, bytes]);
    let direct_rhs = tc.call(ba_mk_n, &[arr_bytes]);
    if tc.eq_ok(lhs, direct_rhs) {
        return Ok(utf8_enc_n);
    }

    let (concat_n, concat_d) = idx.require_path(view, &["List", "concat"], "List.utf8Encode")?;
    let (to_ba_n, to_ba_d) = idx.require_path(view, &["List", "toByteArray"], "List.utf8Encode")?;
    let (to_ba_loop_n, to_ba_loop_d) =
        idx.require_path(view, &["List", "toByteArray", "loop"], "List.utf8Encode")?;
    check_def_lparams(concat_d, "List.concat", 1)?;
    check_def_lparams(to_ba_d, "List.toByteArray", 0)?;
    check_def_lparams(to_ba_loop_d, "List.toByteArray.loop", 0)?;
    {
        let va = tc.push_local(type0);
        let (list_a, nil_a, cons_a) = (
            tc.call_lvls(list.list, &[0], &[va]),
            tc.call_lvls(list.nil, &[0], &[va]),
            tc.call_lvls(list.cons, &[0], &[va]),
        );
        let (vx, vy, vxs) = (tc.push_local(va), tc.push_local(va), tc.push_local(list_a));
        let cons_x_xs = tc.apps(cons_a, &[vx, vxs]);
        let cat_c = tc.call_lvls(concat_n, &[0], &[va]);
        let (cat_nil, singleton_x, cat_cons, cat_xs_y) = (
            tc.apps(cat_c, &[nil_a, vx]),
            tc.apps(cons_a, &[vx, nil_a]),
            tc.apps(cat_c, &[cons_x_xs, vy]),
            tc.apps(cat_c, &[vxs, vy]),
        );
        let cons_x_cat = tc.apps(cons_a, &[vx, cat_xs_y]);
        if !tc.eq_ok(cat_nil, singleton_x) || !tc.eq_ok(cat_cons, cons_x_cat) {
            return Err(pin_err("`List.concat` violates canonical snoc equations"));
        }
    }
    {
        let (arr_mk_u8, cat_u8) = (
            tc.call_lvls(arr_mk_n, &[0], &[u8_c]),
            tc.call_lvls(concat_n, &[0], &[u8_c]),
        );
        let (vb, vbs, vxs, vr) = (
            tc.push_local(u8_c),
            tc.push_local(list_u8),
            tc.push_local(list_u8),
            tc.push_local(ba_c),
        );
        let mk_ba = |tc: &mut PinTc<'_>, xs: V| {
            let arr = tc.mk_app(arr_mk_u8, xs);
            tc.call(ba_mk_n, &[arr])
        };
        let (ba_empty, ba_xs) = (mk_ba(tc, nil_u8), mk_ba(tc, vxs));
        let xs_cat_b = tc.apps(cat_u8, &[vxs, vb]);
        let (ba_xs_b, cons_b_bs) = (mk_ba(tc, xs_cat_b), tc.apps(cons_u8, &[vb, vbs]));
        let (l_nil, l_cons, l_step, to_ba_bs, l_init) = (
            tc.call(to_ba_loop_n, &[nil_u8, vr]),
            tc.call(to_ba_loop_n, &[cons_b_bs, ba_xs]),
            tc.call(to_ba_loop_n, &[vbs, ba_xs_b]),
            tc.call(to_ba_n, &[vbs]),
            tc.call(to_ba_loop_n, &[vbs, ba_empty]),
        );
        if !tc.eq_ok(l_nil, vr) || !tc.eq_ok(l_cons, l_step) || !tc.eq_ok(to_ba_bs, l_init) {
            return Err(pin_err(
                "`List.toByteArray` violates canonical ByteArray accumulation equations",
            ));
        }
    }
    let rhs = tc.call(to_ba_n, &[bytes]);
    if !tc.eq_ok(lhs, rhs) {
        return Err(pin_err(
            "`List.utf8Encode` body does not match `List.toByteArray (List.flatMap String.utf8EncodeChar l)`",
        ));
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
    let (ctor_n, ctor_decl) = check_struct0_single_ctor(view, idx, pool, str_n, str_d, "String")?;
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
        }) = ba_info
        else {
            return Err(pin_err("`String.ofByteArray` requires pinned built-ins `ByteArray` and `ByteArray.IsValidUTF8`"));
        };
        let ty = P::pis([P::c0(ba_n), P::c0(utf8_n).app(P::bv(0))], P::c0(str_n));
        check_ctor_spec(
            view,
            pool,
            ctor_decl,
            &CtorSpec::of(ctor_n, str_n, "String.ofByteArray", (0, 0, 2, 0), Some(ty)),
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
            return Err(pin_err("`String.mk`/`String.ofList` constructor requires pinned built-ins `List` and `Char`"));
        };
        let ty = P::pi(P::cz(lf.list).app(P::c0(char_n)), P::c0(str_n));
        check_ctor_spec(
            view,
            pool,
            ctor_decl,
            &CtorSpec::of(ctor_n, str_n, "String ctor", (0, 0, 1, 0), Some(ty)),
        )?;
        StringCtorKind::OfListCtor { ctor_n }
    } else {
        return Err(pin_err("`String` constructor does not match canonical `String.ofByteArray` or `String.mk : List Char -> String`"));
    };

    if oba_decl.is_some_and(|(oba_n, _)| oba_n != ctor_n) {
        return Err(pin_err(
            "`String.ofByteArray` must be the constructor of `String`",
        ));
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
        check_def0_sig(
            view,
            pool,
            decl,
            label,
            &P::pi(P::cz(lf.list).app(P::c0(char_n)), P::c0(str_n)),
        )?;

        let char_c = tc.mk_const(char_n, &[]);
        let list_char = tc.call_lvls(lf.list, &[0], &[char_c]);
        let vl = tc.push_local(list_char);
        let call = tc.call(dn, &[vl]);
        let body_ok = match ctor_kind {
            StringCtorKind::OfListCtor { ctor_n: c_n } => {
                let exp = tc.call(c_n, &[vl]);
                tc.eq_ok(call, exp)
            }
            StringCtorKind::OfByteArray { ctor_n: oba_n, .. } => {
                let utf8_enc_n = verified_utf8_enc_n.expect("verified above");
                let w = tc.whnf(call)?;
                let mut sp = Vec::new();
                let h = tc.unwrap_spine(w, &mut sp);
                let exp_ba = tc.call(utf8_enc_n, &[vl]);
                tc.head_const_name(h) == Some(oba_n) && sp.len() == 2 && tc.eq_ok(sp[0], exp_ba)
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
