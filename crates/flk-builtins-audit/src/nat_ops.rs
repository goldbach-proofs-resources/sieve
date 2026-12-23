//! Strict compliance audit of all 14 kernel-accelerated `Nat.*` binary operators,
//! backed directly by `flk-kernel`'s pure non-native symbolic certifier (`certify_nat_ops`)
//! so default mode and `--verify-builtins` share one single source of truth with zero drift.

use flk_ir::types::{KernelError, NameId};
use flk_kernel::audit_support::{AuditDeclKind, AuditProgramView};

use crate::families::{BoolFamily, NatFamily};
use crate::pin_err;
use crate::spec::{match_ty_pat, TyPat as P};
use crate::subset::{AuditDeclIndex, LevelPool};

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

const NAT_OPS: &[(&str, bool)] = &[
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

pub(crate) fn check_nat_ops(
    view: &AuditProgramView<'_>,
    idx: &AuditDeclIndex,
    pool: &mut LevelPool<'_>,
    nat_family: Option<NatFamily>,
    bool_family: Option<BoolFamily>,
) -> Result<VerifiedNatOps, KernelError> {
    let mut present: Vec<(&'static str, NameId)> = Vec::new();
    for &(seg, returns_bool) in NAT_OPS {
        let Some((nid, decl)) = idx.get_path(view, &["Nat", seg]) else {
            continue;
        };
        if !matches!(decl.kind, AuditDeclKind::Def { .. }) || !decl.level_params.is_empty() {
            return Err(pin_err(format!(
                "`Nat.{seg}` must be a safe definition with 0 universe parameters"
            )));
        }
        let nat = nat_family.ok_or_else(|| {
            pin_err(format!(
                "`Nat.{seg}` requires pinned built-in `Nat` inductive family"
            ))
        })?;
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
        let sig_pat = P::pis([P::c0(nat.nat), P::c0(nat.nat)], P::c0(ret_ty));
        if !match_ty_pat(view, pool, &[], decl.ty, &sig_pat) {
            return Err(pin_err(format!(
                "`Nat.{seg}` must have canonical binary signature"
            )));
        }
        present.push((seg, nid));
    }

    if present.is_empty() {
        return Ok(VerifiedNatOps::default());
    }

    let cert = view.certify_nat_ops();
    for &(seg, nid) in &present {
        if cert.get_by_seg(seg) != Some(nid) {
            return Err(pin_err(format!(
                "`Nat.{seg}` body violates canonical symbolic equations"
            )));
        }
    }

    Ok(VerifiedNatOps {
        add: cert.add,
        sub: cert.sub,
        mul: cert.mul,
        pow: cert.pow,
        div: cert.div,
        mod_n: cert.mod_n,
        beq: cert.beq,
        ble: cert.ble,
    })
}
