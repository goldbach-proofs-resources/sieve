//! Symbolic verification of all 14 kernel-accelerated `Nat.*` binary operators
//! (`add`, `sub`, `mul`, `pow`, `beq`, `ble`, `shiftLeft`, `div`, `mod`, `shiftRight`,
//! `gcd`, `land`, `lor`, `xor`) via Peano equations, unified `DivMod` step checks,
//! and a single `PairRecHarness` covering both `Nat.rec` fuel and `Acc.rec`.

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{Decl, DefinitionSafety, KernelError, NameId};
use flk_kernel::audit_support::AuditVal as V;

use crate::families::{check_acc_canonical, check_psigma_canonical, BoolFamily, NatFamily};
use crate::spec::{
    expect_app, expect_lam, is_const_no_levels, match_ty_pat, pat_c0, pat_pis, strip_mdata,
};
use crate::subset::{name_matches_str_path, DeclIndex, LevelPool};
use crate::{pin_err, PinTc};

/// Verified `Nat.*` operator names available to downstream checks (`Char.ofNat`, `String.utf8EncodeChar`).
#[derive(Default)]
pub(crate) struct VerifiedNatOps {
    pub(crate) add: Option<NameId>,
    pub(crate) sub: Option<NameId>,
    pub(crate) mul: Option<NameId>,
    pub(crate) pow: Option<NameId>,
    pub(crate) div: Option<NameId>,
    pub(crate) mod_n: Option<NameId>,
    pub(crate) beq: Option<NameId>,
    pub(crate) ble: Option<NameId>,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum DivModKind {
    Div,
    Mod,
}

/// Shared body check for all three `Nat.div` / `Nat.modCore` recursion encodings (`fuel go`,
/// direct `Nat.rec`, and `Acc.rec`):
/// `lhs ≡ Bool.rec (cond = Nat.ble vy vx) (false = 0 | vx) (true = succ rec | rec + 1 | 1 + rec | rec)`.
#[allow(clippy::too_many_arguments)]
fn verify_div_mod_step_body(
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    ble_n: NameId,
    lhs: V,
    rec_call: V,
    vx: V,
    vy: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let Some(br) = tc.extract_bool_branch(lhs, bool_rec_n)? else {
        return Ok(false);
    };
    let expected_cond = tc.call(ble_n, &[vy, vx]);
    if !tc.eq_ok(br.major, expected_cond) {
        return Ok(false);
    }
    let expected_false = match kind {
        DivModKind::Div => tc.mk_const(nat.zero, &[]),
        DivModKind::Mod => vx,
    };
    if !tc.eq_ok(br.false_branch, expected_false) {
        return Ok(false);
    }
    Ok(match kind {
        DivModKind::Mod => tc.eq_ok(br.true_branch, rec_call),
        DivModKind::Div => {
            let rhs_succ = tc.call(nat.succ, &[rec_call]);
            let rhs_add1 = add_n.map(|an| tc.call(an, &[rec_call, one_c]));
            let rhs_1add = add_n.map(|an| tc.call(an, &[one_c, rec_call]));
            tc.eq_ok(br.true_branch, rhs_succ)
                || rhs_add1.is_some_and(|r| tc.eq_ok(br.true_branch, r))
                || rhs_1add.is_some_and(|r| tc.eq_ok(br.true_branch, r))
        }
    })
}

/// Symbolically verify a fuel-recursive or well-founded `Nat.div` / `Nat.modCore` function `op_n`.
#[allow(clippy::too_many_arguments)]
fn verify_div_or_mod_core(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    op_n: NameId,
    kind: DivModKind,
    label: &str,
) -> Result<(), KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let one_c = tc.mk_app(succ_c, zero_c);

    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);
    let succ_b = tc.mk_app(succ_c, var_b);

    // 1. Zero-divisor base case: `div a 0 ≡ 0`, `modCore a 0 ≡ a`.
    let expected_zero = match kind {
        DivModKind::Div => zero_c,
        DivModKind::Mod => var_a,
    };
    let lhs_zero = tc.call(op_n, &[var_a, zero_c]);
    if !tc.eq_ok(lhs_zero, expected_zero) {
        return Err(pin_err(format!(
            "`{label}` violates symbolic zero-divisor equation"
        )));
    }

    // 2. Path A (Lean 4.36+): canonical 5-arg fuel helper (`Nat.div.go` / `Nat.modCore.go`).
    let go_path: &[&str] = match kind {
        DivModKind::Div => &["Nat", "div", "go"],
        DivModKind::Mod => &["Nat", "modCore", "go"],
    };
    if let Some((
        go_n,
        _,
        Decl::Definition {
            level_params,
            ty: go_ty,
            safety: DefinitionSafety::Safe,
            ..
        },
    )) = idx.get_path(arena, go_path)
    {
        if level_params.is_empty() {
            let go_ty_v = tc.eval_arena_expr(arena, *go_ty)?;
            if verify_div_mod_fuel_go(
                tc, nat, bool_rec_n, add_n, sub_n, ble_n, go_n, go_ty_v, one_c, kind,
            )? && verify_div_mod_calls_fuel_go(tc, op_n, go_n, go_ty_v, var_a, succ_a, succ_b)?
            {
                return Ok(());
            }
        }
    }

    // 3. Inspect WHNF of `op_n a (succ b)` for direct `Nat.rec` or canonical `Acc.rec`.
    let call_pos = tc.call(op_n, &[var_a, succ_b]);
    let w_pos = tc.whnf(call_pos)?;
    let mut spine = Vec::new();
    let head = tc.unwrap_spine(w_pos, &mut spine);
    let Some(head_n) = tc.head_const_name(head) else {
        return Err(pin_err(format!(
            "`{label}` positive-divisor body does not reduce to a canonical recursive call"
        )));
    };

    // Path B: direct canonical `Nat.rec` fuel recurrence on `fuel ≡ succ a`.
    if nat.rec == Some(head_n)
        && spine.len() >= 5
        && tc.expr_always_eq(spine[3], succ_a, Some(bool_rec_n))
        && tc.eq_ok(spine[4], var_a)
        && verify_div_mod_nat_rec_step(
            tc, nat, bool_rec_n, add_n, sub_n, ble_n, spine[2], succ_b, one_c, kind,
        )?
    {
        return Ok(());
    }

    // Path C: canonical `Acc.rec` (strictly pinning `Acc`/`Acc.intro`/`Acc.rec` first).
    if name_matches_str_path(arena, head_n, &["Acc", "rec"]) && spine.len() == 6 {
        let (_, _, acc_rec_n) = check_acc_canonical(arena, idx, pool, tc)?;
        if head_n == acc_rec_n
            && tc.eq_ok(spine[4], var_a)
            && verify_div_mod_acc_step(
                tc, nat, bool_rec_n, add_n, sub_n, ble_n, spine[3], succ_b, one_c, kind,
            )?
        {
            return Ok(());
        }
    }
    Err(pin_err(format!(
        "`{label}` does not satisfy a symbolically verifiable fuel-recursive or canonical well-founded equation"
    )))
}

fn verify_div_mod_calls_fuel_go(
    tc: &mut PinTc<'_>,
    op_n: NameId,
    go_n: NameId,
    go_ty: V,
    var_a: V,
    succ_a: V,
    succ_b: V,
) -> Result<bool, KernelError> {
    let Some((_, ty1)) = tc.peel_pi_with_arg(go_ty, succ_b)? else {
        return Ok(false);
    };
    let Some((vhy, ty2)) = tc.peel_pi_prop(ty1)? else {
        return Ok(false);
    };
    let Some((_, ty3)) = tc.peel_pi_with_arg(ty2, succ_a)? else {
        return Ok(false);
    };
    let Some((_, ty4)) = tc.peel_pi_with_arg(ty3, var_a)? else {
        return Ok(false);
    };
    let Some((vhfuel, _)) = tc.peel_pi_prop(ty4)? else {
        return Ok(false);
    };
    let lhs = tc.call(op_n, &[var_a, succ_b]);
    let rhs = tc.call(go_n, &[succ_b, vhy, succ_a, var_a, vhfuel]);
    Ok(tc.eq_ok(lhs, rhs))
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_fuel_go(
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    go_n: NameId,
    go_ty: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let Some((vy, ty1)) = tc.peel_pi_eq(go_ty, nat_c)? else {
        return Ok(false);
    };
    let Some((vhy, ty2)) = tc.peel_pi_prop(ty1)? else {
        return Ok(false);
    };
    let ty2_w = tc.whnf(ty2)?;
    let Some((d_fuel, r3)) = tc.expect_forall(ty2_w) else {
        return Ok(false);
    };
    if !tc.eq_ok(d_fuel, nat_c) {
        return Ok(false);
    }
    let vf = tc.push_local(nat_c);
    let succ_vf = tc.call(nat.succ, &[vf]);

    let ty3_s = tc.inst(r3, succ_vf)?;
    let Some((vx, ty4_s)) = tc.peel_pi_eq(ty3_s, nat_c)? else {
        return Ok(false);
    };
    let Some((vhfuel, ret_ty)) = tc.peel_pi_prop(ty4_s)? else {
        return Ok(false);
    };
    if !tc.eq_ok(ret_ty, nat_c) {
        return Ok(false);
    }

    let x_sub_y = tc.call(sub_n, &[vx, vy]);
    let ty3_p = tc.inst(r3, vf)?;
    let Some((_, ty4_p)) = tc.peel_pi_with_arg(ty3_p, x_sub_y)? else {
        return Ok(false);
    };
    let Some((vhnext, _)) = tc.peel_pi_prop(ty4_p)? else {
        return Ok(false);
    };

    let lhs = tc.call(go_n, &[vy, vhy, succ_vf, vx, vhfuel]);
    let rec_call = tc.call(go_n, &[vy, vhy, vf, x_sub_y, vhnext]);
    verify_div_mod_step_body(
        tc, nat, bool_rec_n, add_n, ble_n, lhs, rec_call, vx, vy, one_c, kind,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_nat_rec_step(
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    minor_succ: V,
    vy: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let mty0 = tc.infer_type(minor_succ)?;
    let Some((vf, mty1)) = tc.peel_pi_eq(mty0, nat_c)? else {
        return Ok(false);
    };
    let Some((d_ih, vih, mty2)) = tc.peel_pi_any(mty1)? else {
        return Ok(false);
    };
    let Some((vx, mty3)) = tc.peel_pi_eq(mty2, nat_c)? else {
        return Ok(false);
    };
    let mut lhs = tc.apps(minor_succ, &[vf, vih, vx]);
    let mty3_w = tc.whnf(mty3)?;
    if let Some((d_hq, _)) = tc.expect_forall(mty3_w) {
        if !tc.is_prop_type(d_hq) {
            return Ok(false);
        }
        let vhq = tc.push_local(d_hq);
        lhs = tc.mk_app(lhs, vhq);
    }

    let x_sub_y = tc.call(sub_n, &[vx, vy]);
    let Some((ih_dx, ih_ty1)) = tc.peel_pi_with_arg(d_ih, x_sub_y)? else {
        return Ok(false);
    };
    if !tc.eq_ok(ih_dx, nat_c) {
        return Ok(false);
    }
    let mut rec_call = tc.mk_app(vih, x_sub_y);
    let ih_ty1_w = tc.whnf(ih_ty1)?;
    if let Some((d_hp, _)) = tc.expect_forall(ih_ty1_w) {
        if !tc.is_prop_type(d_hp) {
            return Ok(false);
        }
        let vhp = tc.push_local(d_hp);
        rec_call = tc.mk_app(rec_call, vhp);
    }

    verify_div_mod_step_body(
        tc, nat, bool_rec_n, add_n, ble_n, lhs, rec_call, vx, vy, one_c, kind,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_div_mod_acc_step(
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: NameId,
    add_n: Option<NameId>,
    sub_n: NameId,
    ble_n: NameId,
    minor: V,
    vy: V,
    one_c: V,
    kind: DivModKind,
) -> Result<bool, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let ty0 = tc.infer_type(minor)?;
    let Some((vx, ty1)) = tc.peel_pi_eq(ty0, nat_c)? else {
        return Ok(false);
    };
    let Some((vhacc, ty2)) = tc.peel_pi_prop(ty1)? else {
        return Ok(false);
    };
    let Some((d_ih, vih, _)) = tc.peel_pi_any(ty2)? else {
        return Ok(false);
    };
    let lhs = tc.apps(minor, &[vx, vhacc, vih]);

    let x_sub_y = tc.call(sub_n, &[vx, vy]);
    let Some((ih_dx, ih_ty1)) = tc.peel_pi_with_arg(d_ih, x_sub_y)? else {
        return Ok(false);
    };
    if !tc.eq_ok(ih_dx, nat_c) {
        return Ok(false);
    }
    let Some((vhr, _)) = tc.peel_pi_prop(ih_ty1)? else {
        return Ok(false);
    };
    let rec_call = tc.apps(vih, &[x_sub_y, vhr]);

    verify_div_mod_step_body(
        tc, nat, bool_rec_n, add_n, ble_n, lhs, rec_call, vx, vy, one_c, kind,
    )
}

/// Argument packing for binary `Nat` recursion (`PSigma Nat (fun _ => Nat)` vs curried `(a, b)`).
#[derive(Copy, Clone)]
enum PairPack {
    PSigma(V), // `PSigma.mk.{1, 1} Nat (fun _ => Nat)`
    Curried,
}

#[derive(Copy, Clone)]
enum PairRecKind {
    Fuel {
        step_prefix: V,
        ih_fvar: V,
        ih_ty: V,
        needs_hq_prop: bool,
    },
    Acc {
        minor: V,
    },
}

/// Unified binary-recursion harness supporting BOTH Lean 4.36+ `WellFounded.Nat.fix` (`Nat.rec`)
/// AND pre-4.20 `Acc.rec`, in BOTH `PSigma` and curried forms, behind a single `eval_at` API.
struct PairRecHarness {
    pack: PairPack,
    kind: PairRecKind,
}

struct IhHandle {
    pack: PairPack,
    ih_fvar: V,
    ih_ty: V,
}

impl IhHandle {
    fn call(&self, tc: &mut PinTc<'_>, m_next: V, n_next: V) -> Result<Option<V>, KernelError> {
        let first_arg = match self.pack {
            PairPack::PSigma(mk) => tc.apps(mk, &[m_next, n_next]),
            PairPack::Curried => m_next,
        };
        let Some((_, ty1)) = tc.peel_pi_with_arg(self.ih_ty, first_arg)? else {
            return Ok(None);
        };
        let Some((vhp, _)) = tc.peel_pi_prop(ty1)? else {
            return Ok(None);
        };
        let call = tc.apps(self.ih_fvar, &[first_arg, vhp]);
        Ok(Some(match self.pack {
            PairPack::PSigma(_) => call,
            PairPack::Curried => tc.mk_app(call, n_next),
        }))
    }
}

impl PairRecHarness {
    /// Evaluate the step body at symbolic pair `(m, n)`, returning `(step_result, ih_handle)`.
    fn eval_at(
        &self,
        tc: &mut PinTc<'_>,
        m: V,
        n: V,
    ) -> Result<Option<(V, IhHandle)>, KernelError> {
        let (first_arg, extra_b) = match self.pack {
            PairPack::PSigma(mk) => (tc.apps(mk, &[m, n]), None),
            PairPack::Curried => (m, Some(n)),
        };
        match self.kind {
            PairRecKind::Fuel {
                step_prefix,
                ih_fvar,
                ih_ty,
                needs_hq_prop,
            } => {
                let mut cur = tc.mk_app(step_prefix, first_arg);
                if needs_hq_prop {
                    let ty1 = tc.infer_type(cur)?;
                    let Some((vhq, _)) = tc.peel_pi_prop(ty1)? else {
                        return Ok(None);
                    };
                    cur = tc.mk_app(cur, vhq);
                }
                if let Some(b) = extra_b {
                    cur = tc.mk_app(cur, b);
                }
                Ok(Some((
                    cur,
                    IhHandle {
                        pack: self.pack,
                        ih_fvar,
                        ih_ty,
                    },
                )))
            }
            PairRecKind::Acc { minor } => {
                let s1 = tc.mk_app(minor, first_arg);
                let ty1 = tc.infer_type(s1)?;
                let Some((vhacc, ty2)) = tc.peel_pi_prop(ty1)? else {
                    return Ok(None);
                };
                let Some((ih_ty, ih_fvar, _)) = tc.peel_pi_any(ty2)? else {
                    return Ok(None);
                };
                let mut res = tc.apps(s1, &[vhacc, ih_fvar]);
                if let Some(b) = extra_b {
                    res = tc.mk_app(res, b);
                }
                Ok(Some((
                    res,
                    IhHandle {
                        pack: self.pack,
                        ih_fvar,
                        ih_ty,
                    },
                )))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_pair_rec_harness(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: Option<NameId>,
    expr: V,
    var_a: V,
    var_b: V,
) -> Result<Option<PairRecHarness>, KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let succ_a = tc.call(nat.succ, &[var_a]);

    let reduced = tc.whnf(expr)?;
    let mut spine = Vec::new();
    let head = tc.unwrap_spine(reduced, &mut spine);
    let Some(head_n) = tc.head_const_name(head) else {
        return Ok(None);
    };

    let check_psigma = |pool: &mut LevelPool<'_>, tc: &mut PinTc<'_>, arg: V| -> Option<V> {
        let (_, ps_mk_n) = check_psigma_canonical(arena, idx, pool).ok()?;
        let l1 = tc.level_one();
        let const_nat = tc.mk_const_lam(nat_c, nat_c);
        let psigma_mk = tc.call_lvls(ps_mk_n, &[l1, l1], &[nat_c, const_nat]);
        let expected = tc.apps(psigma_mk, &[var_a, var_b]);
        tc.eq_ok(arg, expected).then_some(psigma_mk)
    };

    // Case 1: `Nat.rec` fuel recursion (`WellFounded.Nat.fix` style).
    if nat.rec == Some(head_n) && spine.len() >= 5 {
        if !tc.expr_always_eq(spine[3], succ_a, bool_rec_n) {
            return Ok(None);
        }
        let mty0 = tc.infer_type(spine[2])?;
        let Some((vf, mty1)) = tc.peel_pi_eq(mty0, nat_c)? else {
            return Ok(None);
        };
        let Some((ih_ty, ih_fvar, _)) = tc.peel_pi_any(mty1)? else {
            return Ok(None);
        };
        let step_prefix = tc.apps(spine[2], &[vf, ih_fvar]);

        if let Some(psigma_mk) = check_psigma(pool, tc, spine[4]) {
            let needs_hq_prop = match spine.len() {
                5 => false,
                6 => {
                    let h_ty = tc.infer_type(spine[5])?;
                    if !tc.is_prop_type(h_ty) {
                        return Ok(None);
                    }
                    true
                }
                _ => return Ok(None),
            };
            return Ok(Some(PairRecHarness {
                pack: PairPack::PSigma(psigma_mk),
                kind: PairRecKind::Fuel {
                    step_prefix,
                    ih_fvar,
                    ih_ty,
                    needs_hq_prop,
                },
            }));
        }

        if tc.eq_ok(spine[4], var_a) {
            let needs_hq_prop = if spine.len() == 7 && tc.eq_ok(spine[6], var_b) {
                let h_ty = tc.infer_type(spine[5])?;
                if !tc.is_prop_type(h_ty) {
                    return Ok(None);
                }
                true
            } else if spine.len() == 6 && tc.eq_ok(spine[5], var_b) {
                false
            } else {
                return Ok(None);
            };
            return Ok(Some(PairRecHarness {
                pack: PairPack::Curried,
                kind: PairRecKind::Fuel {
                    step_prefix,
                    ih_fvar,
                    ih_ty,
                    needs_hq_prop,
                },
            }));
        }
    }

    // Case 2: Canonical `Acc.rec`.
    if name_matches_str_path(arena, head_n, &["Acc", "rec"]) && spine.len() >= 6 {
        let (_, _, acc_rec_n) = check_acc_canonical(arena, idx, pool, tc)?;
        if head_n != acc_rec_n {
            return Ok(None);
        }
        let minor = spine[3];
        let index = spine[4];
        // Validate `minor : ∀ q (h_acc : Prop) (ih : ...), ...`
        let mty0 = tc.infer_type(minor)?;
        let Some((_, _, mty1)) = tc.peel_pi_any(mty0)? else {
            return Ok(None);
        };
        let Some((_, mty2)) = tc.peel_pi_prop(mty1)? else {
            return Ok(None);
        };
        if tc.peel_pi_any(mty2)?.is_none() {
            return Ok(None);
        }
        if spine.len() == 6 {
            if let Some(psigma_mk) = check_psigma(pool, tc, index) {
                return Ok(Some(PairRecHarness {
                    pack: PairPack::PSigma(psigma_mk),
                    kind: PairRecKind::Acc { minor },
                }));
            }
        } else if spine.len() == 7 && tc.eq_ok(index, var_a) && tc.eq_ok(spine[6], var_b) {
            return Ok(Some(PairRecHarness {
                pack: PairPack::Curried,
                kind: PairRecKind::Acc { minor },
            }));
        }
    }

    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn verify_gcd_symbolic(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bool_rec_n: Option<NameId>,
    mod_n: NameId,
    gcd_n: NameId,
) -> Result<(), KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.call(nat.succ, &[var_a]);

    let call = tc.call(gcd_n, &[var_a, var_b]);
    let Some(harness) =
        extract_pair_rec_harness(arena, idx, pool, tc, nat, bool_rec_n, call, var_a, var_b)?
    else {
        return Err(pin_err(
            "`Nat.gcd` does not match a symbolically verifiable fuel-recursive or canonical `Acc.rec` Euclidean recursion",
        ));
    };

    let b_mod_sa = tc.call(mod_n, &[var_b, succ_a]);
    let base_ok = harness
        .eval_at(tc, zero_c, var_b)?
        .is_some_and(|(res, _)| tc.eq_ok(res, var_b));
    let step_ok = match harness.eval_at(tc, succ_a, var_b)? {
        Some((res, ih)) => ih
            .call(tc, b_mod_sa, succ_a)?
            .is_some_and(|exp| tc.eq_ok(res, exp)),
        None => false,
    };
    if !(base_ok && step_ok) {
        return Err(pin_err(
            "`Nat.gcd` step functional violates canonical Euclidean equations (`gcd 0 b = b`, `gcd (succ a) b = gcd (b % succ a) (succ a)`)",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_bitwise_symbolic(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat: NatFamily,
    bf: BoolFamily,
    bool_rec_n: NameId,
    add_n: NameId,
    div_n: NameId,
    mod_n: NameId,
    beq_n: NameId,
    bw_n: NameId,
) -> Result<(), KernelError> {
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let one_c = tc.mk_app(succ_c, zero_c);
    let two_c = tc.mk_app(succ_c, one_c);
    let bool_c = tc.mk_const(bf.bool_n, &[]);
    let false_c = tc.mk_const(bf.false_n, &[]);
    let true_c = tc.mk_const(bf.true_n, &[]);

    let b2b = tc.mk_arrow(bool_c, bool_c);
    let f_ty = tc.mk_arrow(bool_c, b2b);
    let vf = tc.push_local(f_ty);
    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);
    let succ_b = tc.mk_app(succ_c, var_b);

    let call = tc.call(bw_n, &[vf, var_a, var_b]);
    let Some(harness) = extract_pair_rec_harness(
        arena,
        idx,
        pool,
        tc,
        nat,
        Some(bool_rec_n),
        call,
        var_a,
        var_b,
    )?
    else {
        return Err(pin_err(
            "`Nat.bitwise` does not match a symbolically verifiable fuel-recursive or canonical `Acc.rec` binary recursion",
        ));
    };

    let f_ft = tc.apps(vf, &[false_c, true_c]);
    let f_tf = tc.apps(vf, &[true_c, false_c]);
    let sa_div_2 = tc.call(div_n, &[succ_a, two_c]);
    let sb_div_2 = tc.call(div_n, &[succ_b, two_c]);
    let sa_mod_2 = tc.call(mod_n, &[succ_a, two_c]);
    let sb_mod_2 = tc.call(mod_n, &[succ_b, two_c]);
    let cond_aa = {
        let b1 = tc.call(beq_n, &[sa_mod_2, one_c]);
        let b2 = tc.call(beq_n, &[sb_mod_2, one_c]);
        tc.apps(vf, &[b1, b2])
    };
    let cond_bb = {
        let b1 = tc.call(beq_n, &[one_c, sa_mod_2]);
        let b2 = tc.call(beq_n, &[one_c, sb_mod_2]);
        tc.apps(vf, &[b1, b2])
    };

    let ok1 = match harness.eval_at(tc, zero_c, var_b)? {
        Some((res, _)) => tc.extract_bool_branch(res, bool_rec_n)?.is_some_and(|br| {
            tc.eq_ok(br.major, f_ft)
                && tc.eq_ok(br.false_branch, zero_c)
                && tc.eq_ok(br.true_branch, var_b)
        }),
        None => false,
    };
    let ok2 = match harness.eval_at(tc, succ_a, zero_c)? {
        Some((res, _)) => tc.extract_bool_branch(res, bool_rec_n)?.is_some_and(|br| {
            tc.eq_ok(br.major, f_tf)
                && tc.eq_ok(br.false_branch, zero_c)
                && tc.eq_ok(br.true_branch, succ_a)
        }),
        None => false,
    };
    let ok3 = match harness.eval_at(tc, succ_a, succ_b)? {
        Some((res, ih)) => match (
            tc.extract_bool_branch(res, bool_rec_n)?,
            ih.call(tc, sa_div_2, sb_div_2)?,
        ) {
            (Some(br), Some(r_rec)) => {
                let cond_ok = tc.eq_ok(br.major, cond_aa) || tc.eq_ok(br.major, cond_bb);
                let r_plus_r = tc.call(add_n, &[r_rec, r_rec]);
                let r_plus_r_plus_1 = tc.call(add_n, &[r_plus_r, one_c]);
                let succ_2r = tc.mk_app(succ_c, r_plus_r);
                cond_ok
                    && tc.eq_ok(br.false_branch, r_plus_r)
                    && (tc.eq_ok(br.true_branch, r_plus_r_plus_1)
                        || tc.eq_ok(br.true_branch, succ_2r))
            }
            _ => false,
        },
        None => false,
    };

    if !(ok1 && ok2 && ok3) {
        return Err(pin_err(
            "`Nat.bitwise` step functional violates canonical binary bitwise recurrence equations",
        ));
    }
    Ok(())
}

pub(crate) fn check_nat_ops(
    arena: &GlobalArena,
    idx: &DeclIndex,
    pool: &mut LevelPool<'_>,
    tc: &mut PinTc<'_>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
) -> Result<VerifiedNatOps, KernelError> {
    // Topological dependency order:
    // Tier 1: add, sub, mul, pow, beq, ble, shiftLeft
    // Tier 2: div, mod
    // Tier 3: shiftRight, gcd, land, lor, xor
    const OPS: &[(&str, bool)] = &[
        ("add", false),
        ("sub", false),
        ("mul", false),
        ("pow", false),
        ("beq", true),
        ("ble", true),
        ("shiftLeft", false),
        ("div", false),
        ("mod", false),
        ("shiftRight", false),
        ("gcd", false),
        ("land", false),
        ("lor", false),
        ("xor", false),
    ];

    let mut present: Vec<(&'static str, NameId)> = Vec::new();
    for &(seg, returns_bool) in OPS {
        let Some((nid, _, decl)) = idx.get_path(arena, &["Nat", seg]) else {
            continue;
        };
        let Decl::Definition {
            level_params,
            ty,
            safety,
            ..
        } = decl
        else {
            return Err(pin_err(format!("`Nat.{seg}` must be a safe definition")));
        };
        if *safety != DefinitionSafety::Safe || !level_params.is_empty() {
            return Err(pin_err(format!(
                "`Nat.{seg}` must be a safe definition with 0 universe parameters"
            )));
        }
        let Some(nat) = nat_family else {
            return Err(pin_err(format!(
                "`Nat.{seg}` requires pinned built-in `Nat` inductive family"
            )));
        };
        let ret_ty = if returns_bool {
            bool_family
                .ok_or_else(|| {
                    pin_err(format!(
                        "`Nat.{seg}` requires pinned built-in `Bool` inductive family"
                    ))
                })?
                .bool_n
        } else {
            nat.nat
        };
        let sig_pat = pat_pis(vec![pat_c0(nat.nat), pat_c0(nat.nat)], pat_c0(ret_ty));
        if !match_ty_pat(arena, pool, &[], *ty, &sig_pat) {
            return Err(pin_err(format!(
                "`Nat.{seg}` must have canonical binary signature"
            )));
        }
        present.push((seg, nid));
    }

    let mut verified = VerifiedNatOps::default();
    if present.is_empty() {
        return Ok(verified);
    }

    let nat = nat_family.expect("checked above");
    let nat_c = tc.mk_const(nat.nat, &[]);
    let zero_c = tc.mk_const(nat.zero, &[]);
    let succ_c = tc.mk_const(nat.succ, &[]);
    let one_c = tc.mk_app(succ_c, zero_c);
    let two_c = tc.mk_app(succ_c, one_c);
    let var_a = tc.push_local(nat_c);
    let var_b = tc.push_local(nat_c);
    let succ_a = tc.mk_app(succ_c, var_a);
    let succ_b = tc.mk_app(succ_c, var_b);
    let mut bitwise_verified = false;

    for (seg, op_n) in present {
        match seg {
            "add" => {
                let inner = tc.call(op_n, &[var_a, var_b]);
                let succ_inner = tc.mk_app(succ_c, inner);
                let r_ok = {
                    let b_lhs = tc.call(op_n, &[var_a, zero_c]);
                    let s_lhs = tc.call(op_n, &[var_a, succ_b]);
                    tc.eq_ok(b_lhs, var_a) && tc.eq_ok(s_lhs, succ_inner)
                };
                let l_ok = !r_ok && {
                    let b_lhs = tc.call(op_n, &[zero_c, var_b]);
                    let s_lhs = tc.call(op_n, &[succ_a, var_b]);
                    tc.eq_ok(b_lhs, var_b) && tc.eq_ok(s_lhs, succ_inner)
                };
                if !(r_ok || l_ok) {
                    return Err(pin_err(
                        "`Nat.add` body violates canonical Peano addition equations",
                    ));
                }
                verified.add = Some(op_n);
            }
            "sub" => {
                let br = tc.call(op_n, &[var_a, zero_c]);
                let base_r = tc.eq_ok(br, var_a);
                let direct = {
                    let b0 = tc.call(op_n, &[zero_c, succ_b]);
                    let ss = tc.call(op_n, &[succ_a, succ_b]);
                    let ab = tc.call(op_n, &[var_a, var_b]);
                    tc.eq_ok(b0, zero_c) && tc.eq_ok(ss, ab)
                };
                let via_pred = !direct
                    && idx
                        .get_path(arena, &["Nat", "pred"])
                        .is_some_and(|(pred_n, _, _)| {
                            let p0 = tc.call(pred_n, &[zero_c]);
                            let ps = tc.call(pred_n, &[succ_a]);
                            let lhs = tc.call(op_n, &[var_a, succ_b]);
                            let inner = tc.call(op_n, &[var_a, var_b]);
                            let rhs = tc.call(pred_n, &[inner]);
                            tc.eq_ok(p0, zero_c) && tc.eq_ok(ps, var_a) && tc.eq_ok(lhs, rhs)
                        });
                if !(base_r && (direct || via_pred)) {
                    return Err(pin_err(
                        "`Nat.sub` body violates canonical Peano truncated-subtraction equations",
                    ));
                }
                verified.sub = Some(op_n);
            }
            "mul" => {
                let add_n = verified
                    .add
                    .ok_or_else(|| pin_err("`Nat.mul` verification requires verified `Nat.add`"))?;
                let inner = tc.call(op_n, &[var_a, var_b]);
                let r_ok = {
                    let b = tc.call(op_n, &[var_a, zero_c]);
                    let s = tc.call(op_n, &[var_a, succ_b]);
                    let r1 = tc.call(add_n, &[inner, var_a]);
                    let r2 = tc.call(add_n, &[var_a, inner]);
                    tc.eq_ok(b, zero_c) && (tc.eq_ok(s, r1) || tc.eq_ok(s, r2))
                };
                let l_ok = !r_ok && {
                    let b = tc.call(op_n, &[zero_c, var_b]);
                    let s = tc.call(op_n, &[succ_a, var_b]);
                    let r1 = tc.call(add_n, &[inner, var_b]);
                    let r2 = tc.call(add_n, &[var_b, inner]);
                    tc.eq_ok(b, zero_c) && (tc.eq_ok(s, r1) || tc.eq_ok(s, r2))
                };
                if !(r_ok || l_ok) {
                    return Err(pin_err(
                        "`Nat.mul` body violates canonical Peano multiplication equations",
                    ));
                }
                verified.mul = Some(op_n);
            }
            "pow" => {
                let mul_n = verified
                    .mul
                    .ok_or_else(|| pin_err("`Nat.pow` verification requires verified `Nat.mul`"))?;
                let b = tc.call(op_n, &[var_a, zero_c]);
                let s = tc.call(op_n, &[var_a, succ_b]);
                let inner = tc.call(op_n, &[var_a, var_b]);
                let r1 = tc.call(mul_n, &[inner, var_a]);
                let r2 = tc.call(mul_n, &[var_a, inner]);
                if !(tc.eq_ok(b, one_c) && (tc.eq_ok(s, r1) || tc.eq_ok(s, r2))) {
                    return Err(pin_err(
                        "`Nat.pow` body violates canonical Peano exponentiation equations",
                    ));
                }
                verified.pow = Some(op_n);
            }
            "beq" => {
                let bf = bool_family.expect("checked above");
                let fc = tc.mk_const(bf.false_n, &[]);
                let tc_v = tc.mk_const(bf.true_n, &[]);
                let ok = {
                    let l00 = tc.call(op_n, &[zero_c, zero_c]);
                    let l0s = tc.call(op_n, &[zero_c, succ_b]);
                    let ls0 = tc.call(op_n, &[succ_a, zero_c]);
                    let lss = tc.call(op_n, &[succ_a, succ_b]);
                    let rss = tc.call(op_n, &[var_a, var_b]);
                    tc.eq_ok(l00, tc_v)
                        && tc.eq_ok(l0s, fc)
                        && tc.eq_ok(ls0, fc)
                        && tc.eq_ok(lss, rss)
                };
                if !ok {
                    return Err(pin_err(
                        "`Nat.beq` body violates canonical Peano equality equations",
                    ));
                }
                verified.beq = Some(op_n);
            }
            "ble" => {
                let bf = bool_family.expect("checked above");
                let fc = tc.mk_const(bf.false_n, &[]);
                let tc_v = tc.mk_const(bf.true_n, &[]);
                let ok = {
                    let l0b = tc.call(op_n, &[zero_c, var_b]);
                    let ls0 = tc.call(op_n, &[succ_a, zero_c]);
                    let lss = tc.call(op_n, &[succ_a, succ_b]);
                    let rss = tc.call(op_n, &[var_a, var_b]);
                    tc.eq_ok(l0b, tc_v) && tc.eq_ok(ls0, fc) && tc.eq_ok(lss, rss)
                };
                if !ok {
                    return Err(pin_err(
                        "`Nat.ble` body violates canonical Peano `<=` equations",
                    ));
                }
                verified.ble = Some(op_n);
            }
            "shiftLeft" => {
                let b = tc.call(op_n, &[var_a, zero_c]);
                let lhs = tc.call(op_n, &[var_a, succ_b]);
                let inner = tc.call(op_n, &[var_a, var_b]);
                let mut step = false;
                if let Some(mul_n) = verified.mul {
                    let two_a = tc.call(mul_n, &[two_c, var_a]);
                    let a_two = tc.call(mul_n, &[var_a, two_c]);
                    let cands = [
                        tc.call(op_n, &[two_a, var_b]),
                        tc.call(op_n, &[a_two, var_b]),
                        tc.call(mul_n, &[two_c, inner]),
                        tc.call(mul_n, &[inner, two_c]),
                    ];
                    step = cands.into_iter().any(|r| tc.eq_ok(lhs, r));
                }
                if !step {
                    if let Some(add_n) = verified.add {
                        let aa = tc.call(add_n, &[var_a, var_a]);
                        let r1 = tc.call(op_n, &[aa, var_b]);
                        let r2 = tc.call(add_n, &[inner, inner]);
                        step = tc.eq_ok(lhs, r1) || tc.eq_ok(lhs, r2);
                    }
                }
                if !(tc.eq_ok(b, var_a) && step) {
                    return Err(pin_err(
                        "`Nat.shiftLeft` body violates canonical shift-left equations",
                    ));
                }
            }
            "div" => {
                let sub_n = verified
                    .sub
                    .ok_or_else(|| pin_err("`Nat.div` verification requires verified `Nat.sub`"))?;
                let ble_n = verified
                    .ble
                    .ok_or_else(|| pin_err("`Nat.div` verification requires verified `Nat.ble`"))?;
                let bool_rec_n = bool_family.and_then(|bf| bf.rec).ok_or_else(|| {
                    pin_err("`Nat.div` verification requires canonical `Bool.rec`")
                })?;
                verify_div_or_mod_core(
                    arena,
                    idx,
                    pool,
                    tc,
                    nat,
                    bool_rec_n,
                    verified.add,
                    sub_n,
                    ble_n,
                    op_n,
                    DivModKind::Div,
                    "Nat.div",
                )?;
                verified.div = Some(op_n);
            }
            "mod" => {
                let sub_n = verified
                    .sub
                    .ok_or_else(|| pin_err("`Nat.mod` verification requires verified `Nat.sub`"))?;
                let ble_n = verified
                    .ble
                    .ok_or_else(|| pin_err("`Nat.mod` verification requires verified `Nat.ble`"))?;
                let bool_rec_n = bool_family.and_then(|bf| bf.rec).ok_or_else(|| {
                    pin_err("`Nat.mod` verification requires canonical `Bool.rec`")
                })?;

                // Case 1 (Lean 4.36+ wrapper): `mod 0 b ≡ 0`, `mod (succ a) b ≡ if b <= succ a then modCore (succ a) b else succ a`.
                let mut mod_ok = false;
                let mod_0_b = tc.call(op_n, &[zero_c, var_b]);
                if tc.eq_ok(mod_0_b, zero_c) {
                    let mod_sa_b = tc.call(op_n, &[succ_a, var_b]);
                    if let Some(br) = tc.extract_bool_branch(mod_sa_b, bool_rec_n)? {
                        let expected_cond = tc.call(ble_n, &[var_b, succ_a]);
                        if tc.eq_ok(br.major, expected_cond) && tc.eq_ok(br.false_branch, succ_a) {
                            if let Some((
                                mod_core_n,
                                _,
                                Decl::Definition {
                                    level_params,
                                    ty,
                                    safety: DefinitionSafety::Safe,
                                    ..
                                },
                            )) = idx.get_path(arena, &["Nat", "modCore"])
                            {
                                let sig = pat_pis(
                                    vec![pat_c0(nat.nat), pat_c0(nat.nat)],
                                    pat_c0(nat.nat),
                                );
                                let expected_core = tc.call(mod_core_n, &[succ_a, var_b]);
                                if level_params.is_empty()
                                    && match_ty_pat(arena, pool, &[], *ty, &sig)
                                    && tc.eq_ok(br.true_branch, expected_core)
                                {
                                    verify_div_or_mod_core(
                                        arena,
                                        idx,
                                        pool,
                                        tc,
                                        nat,
                                        bool_rec_n,
                                        None,
                                        sub_n,
                                        ble_n,
                                        mod_core_n,
                                        DivModKind::Mod,
                                        "Nat.modCore",
                                    )?;
                                    mod_ok = true;
                                }
                            }
                        }
                    }
                }
                if !mod_ok {
                    verify_div_or_mod_core(
                        arena,
                        idx,
                        pool,
                        tc,
                        nat,
                        bool_rec_n,
                        None,
                        sub_n,
                        ble_n,
                        op_n,
                        DivModKind::Mod,
                        "Nat.mod",
                    )?;
                }
                verified.mod_n = Some(op_n);
            }
            "shiftRight" => {
                let div_n = verified.div.ok_or_else(|| {
                    pin_err("`Nat.shiftRight` verification requires verified `Nat.div`")
                })?;
                let b = tc.call(op_n, &[var_a, zero_c]);
                let lhs = tc.call(op_n, &[var_a, succ_b]);
                let inner = tc.call(op_n, &[var_a, var_b]);
                let r1 = tc.call(div_n, &[inner, two_c]);
                let a_div_2 = tc.call(div_n, &[var_a, two_c]);
                let r2 = tc.call(op_n, &[a_div_2, var_b]);
                if !(tc.eq_ok(b, var_a) && (tc.eq_ok(lhs, r1) || tc.eq_ok(lhs, r2))) {
                    return Err(pin_err(
                        "`Nat.shiftRight` body violates canonical shift-right equations",
                    ));
                }
            }
            "gcd" => {
                let mod_n = verified
                    .mod_n
                    .ok_or_else(|| pin_err("`Nat.gcd` verification requires verified `Nat.mod`"))?;
                verify_gcd_symbolic(
                    arena,
                    idx,
                    pool,
                    tc,
                    nat,
                    bool_family.and_then(|bf| bf.rec),
                    mod_n,
                    op_n,
                )?;
            }
            "land" | "lor" | "xor" => {
                let bf = bool_family
                    .ok_or_else(|| pin_err(format!("`Nat.{seg}` requires canonical `Bool`")))?;
                let bool_rec_n = bf
                    .rec
                    .ok_or_else(|| pin_err(format!("`Nat.{seg}` requires canonical `Bool.rec`")))?;
                let (Some(add_n), Some(div_n), Some(mod_n), Some(beq_n)) =
                    (verified.add, verified.div, verified.mod_n, verified.beq)
                else {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` verification requires verified `Nat.add`, `Nat.div`, `Nat.mod`, and `Nat.beq`"
                    )));
                };
                let truth_table = match seg {
                    "land" => [
                        (false, false, false),
                        (false, true, false),
                        (true, false, false),
                        (true, true, true),
                    ],
                    "lor" => [
                        (false, false, false),
                        (false, true, true),
                        (true, false, true),
                        (true, true, true),
                    ],
                    _ => [
                        (false, false, false),
                        (false, true, true),
                        (true, false, true),
                        (true, true, false),
                    ],
                };
                let (bw_n, _, bw_d) = idx.require_path(arena, &["Nat", "bitwise"], seg)?;
                let Decl::Definition {
                    level_params: bw_lp,
                    safety: DefinitionSafety::Safe,
                    ..
                } = bw_d
                else {
                    return Err(pin_err("`Nat.bitwise` must be a safe definition"));
                };
                if !bw_lp.is_empty() {
                    return Err(pin_err("`Nat.bitwise` must have 0 universe parameters"));
                }
                if !bitwise_verified {
                    verify_bitwise_symbolic(
                        arena, idx, pool, tc, nat, bf, bool_rec_n, add_n, div_n, mod_n, beq_n, bw_n,
                    )?;
                    bitwise_verified = true;
                }
                let Some((_, _, Decl::Definition { val: op_val, .. })) =
                    idx.get_path(arena, &["Nat", seg])
                else {
                    return Err(pin_err(format!("`Nat.{seg}` declaration missing")));
                };
                let mut body = *op_val;
                for _ in 0..2 {
                    if let Some((_, inner)) = expect_lam(arena, body) {
                        body = inner;
                    }
                }
                let mut sp = Vec::new();
                let mut cur = strip_mdata(arena, body);
                while let Some((f, a)) = expect_app(arena, cur) {
                    sp.push(a);
                    cur = strip_mdata(arena, f);
                }
                sp.reverse();
                let f_arena = if is_const_no_levels(arena, cur, bw_n)
                    && !sp.is_empty()
                    && arena
                        .expr_hot
                        .get(strip_mdata(arena, sp[0]).0 as usize)
                        .is_some_and(|fh| fh.loose_bvar_range == 0)
                {
                    sp[0]
                } else {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` body does not apply `Nat.bitwise` to a closed `Bool -> Bool -> Bool` function"
                    )));
                };
                let f_expr = tc.eval_arena_expr(arena, f_arena)?;
                tc.check_bool_bin_truth_table(
                    f_expr,
                    bf.false_n,
                    bf.true_n,
                    truth_table,
                    &format!("Nat.{seg} bool op"),
                )?;
                let expected = tc.call(bw_n, &[f_expr, var_a, var_b]);
                let actual = tc.call(op_n, &[var_a, var_b]);
                if !tc.eq_ok(actual, expected) {
                    return Err(pin_err(format!(
                        "`Nat.{seg}` body does not match `Nat.bitwise <op>`"
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(verified)
}
