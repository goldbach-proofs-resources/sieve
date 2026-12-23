//! Canonical Lean 4 built-in primitive verification (`--verify-builtins`, Issues #249 & #423).
//!
//! Validates every canonical built-in primitive present in a `ProgramView` (`DirectProgram` or
//! `GlobalArena`) using:
//! 1. Declarative `FamilySpec` (`spec.rs`, `families.rs`) for inductive, constructor, and
//!    recursor metadata and types.
//! 2. Shared pure non-native symbolic certification (`nat_ops.rs` via `flk-kernel::prim_cert`)
//!    for all 14 `Nat.*` operators, plus `PinTc` symbolic reduction (`string_ops.rs`) for
//!    `UInt32`, `Char`, `Char.ofNat`, `ByteArray`, `ByteArray.{size,getAsNat!,IsValidUTF8}`,
//!    `String`, `String.ofByteArray`, `String.ofList`, and `String.mk`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

mod families;
mod nat_ops;
mod spec;
mod string_ops;
mod subset;
#[cfg(test)]
mod tests;

use std::ops::{Deref, DerefMut};

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{KernelError, NameId};
use flk_kernel::audit_support::{
    AuditEval, AuditExpr, AuditProgram, AuditProgramView, AuditScope as Scope, AuditVal as V,
    NatOp, U,
};
use flk_kernel::DirectProgram;

pub use crate::subset::{is_pinned_or_companion_name, BuiltinsPinWatchlist};

use crate::families::{
    check_bool_family, check_eq_and_quot_family, check_list_family, check_nat_family,
    check_type_annotations,
};
use crate::nat_ops::{check_nat_ops, VerifiedNatOps};
use crate::string_ops::{
    check_char_family_strict, check_string_family_strict, check_uint32_strict,
    check_uint8_array_bytearray_strict,
};
use crate::subset::{collect_checked_arena_subset, AuditDeclIndex, LevelPool};

/// Canonical list of all Lean 4 built-in primitive names audited under `--verify-builtins`.
pub const CANONICAL_BUILTIN_NAMES: &[&str] = &[
    "Nat",
    "Nat.zero",
    "Nat.succ",
    "Nat.rec",
    "Nat.add",
    "Nat.sub",
    "Nat.mul",
    "Nat.pow",
    "Nat.gcd",
    "Nat.mod",
    "Nat.div",
    "Nat.beq",
    "Nat.ble",
    "Nat.land",
    "Nat.lor",
    "Nat.xor",
    "Nat.shiftLeft",
    "Nat.shiftRight",
    "Bool",
    "Bool.false",
    "Bool.true",
    "Bool.rec",
    "String",
    "String.ofByteArray",
    "String.ofList",
    "String.mk",
    "ByteArray",
    "ByteArray.size",
    "ByteArray.getAsNat!",
    "ByteArray.IsValidUTF8",
    "List",
    "List.nil",
    "List.cons",
    "Char",
    "Char.ofNat",
    "UInt32",
    "Eq",
    "Eq.refl",
    "Eq.rec",
    "Quot",
    "Quot.mk",
    "Quot.lift",
    "Quot.ind",
    "outParam",
    "semiOutParam",
    "optParam",
    "autoParam",
];

/// Summary report returned by `verify_builtins`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BuiltinsPinReport {
    /// Number of canonical built-in primitives present and verified in the arena.
    pub verified_count: usize,
    /// Dotted names of all verified primitives in canonical order.
    pub verified_names: Vec<&'static str>,
}

pub(crate) const ERR_CODE: &str = "BUILTIN_PIN_VIOLATION";

pub(crate) fn pin_err(msg: impl Into<String>) -> KernelError {
    KernelError::new(ERR_CODE, msg)
}

/// Pure non-native `kernel_v2` symbolic evaluation harness for `--verify-builtins`.
pub(crate) struct PinTc<'a> {
    ev: AuditEval<'a>,
}

impl<'a> Deref for PinTc<'a> {
    type Target = AuditEval<'a>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.ev
    }
}

impl DerefMut for PinTc<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.ev
    }
}

pub(crate) struct BoolBranch {
    pub(crate) major: V,
    pub(crate) false_branch: V,
    pub(crate) true_branch: V,
}

impl<'a> PinTc<'a> {
    pub(crate) fn new(ev: AuditEval<'a>) -> Self {
        Self { ev }
    }

    pub(crate) fn enable_verified_nat_ops(&mut self, verified: &VerifiedNatOps) {
        for (opt, op) in [
            (verified.add, NatOp::Add),
            (verified.sub, NatOp::Sub),
            (verified.mul, NatOp::Mul),
            (verified.pow, NatOp::Pow),
            (verified.div, NatOp::Div),
            (verified.mod_n, NatOp::Mod),
            (verified.beq, NatOp::Beq),
            (verified.ble, NatOp::Ble),
        ] {
            if let Some(n) = opt {
                self.ev.enable_nat_op(n, op);
            }
        }
        self.ev.clear_heap();
    }

    #[inline]
    pub(crate) fn apps(&mut self, mut head: V, args: &[V]) -> V {
        for &a in args {
            head = self.ev.mk_app(head, a);
        }
        head
    }

    #[inline]
    pub(crate) fn call(&mut self, f_n: NameId, args: &[V]) -> V {
        let f = self.ev.mk_const(f_n, &[]);
        self.apps(f, args)
    }

    #[inline]
    pub(crate) fn call_lvls(&mut self, f_n: NameId, lvls: &[U], args: &[V]) -> V {
        let f = self.ev.mk_const(f_n, lvls);
        self.apps(f, args)
    }

    #[inline]
    pub(crate) fn mk_arrow(&mut self, dom: V, body: V) -> V {
        let x = self.ev.push_local(dom);
        self.ev.mk_pi(x, body)
    }

    #[inline]
    pub(crate) fn inst(&mut self, scope: Scope, arg: V) -> Result<V, KernelError> {
        self.ev.inst(scope, arg).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    pub(crate) fn eval_expr(&mut self, e: AuditExpr) -> Result<V, KernelError> {
        self.ev.eval_expr(e).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    pub(crate) fn whnf(&mut self, v: V) -> Result<V, KernelError> {
        self.ev.whnf(v).map_err(|e| pin_err(e.detail))
    }

    #[inline]
    pub(crate) fn infer_whnf(&mut self, v: V) -> Result<V, KernelError> {
        let ty = self.ev.infer_type(v).map_err(|e| pin_err(e.detail))?;
        self.whnf(ty)
    }

    #[inline]
    pub(crate) fn eq_ok(&mut self, lhs: V, rhs: V) -> bool {
        self.def_eq_ok(lhs, rhs)
    }

    #[inline]
    fn def_eq_ok(&mut self, lhs: V, rhs: V) -> bool {
        self.ev.def_eq_ok(lhs, rhs)
    }

    /// WHNF `ty`, peel one Pi binder, create a fresh local of its domain, and instantiate body.
    pub(crate) fn peel_pi_any(&mut self, ty: V) -> Result<Option<(V, V, V)>, KernelError> {
        let w = self.whnf(ty)?;
        let Some((dom, body)) = self.ev.expect_forall(w) else {
            return Ok(None);
        };
        let v = self.ev.push_local(dom);
        let next = self.inst(body, v)?;
        Ok(Some((dom, v, next)))
    }

    /// WHNF `ty`, peel one Pi binder whose domain is defeq to `expected_dom`, returning `(local, next_ty)`.
    pub(crate) fn peel_pi_eq(
        &mut self,
        ty: V,
        expected_dom: V,
    ) -> Result<Option<(V, V)>, KernelError> {
        let w = self.whnf(ty)?;
        let Some((dom, body)) = self.ev.expect_forall(w) else {
            return Ok(None);
        };
        if !self.def_eq_ok(dom, expected_dom) {
            return Ok(None);
        }
        let v = self.ev.push_local(expected_dom);
        let next = self.inst(body, v)?;
        Ok(Some((v, next)))
    }

    pub(crate) fn extract_bool_branch(
        &mut self,
        expr: V,
        bool_rec_n: NameId,
    ) -> Result<Option<BoolBranch>, KernelError> {
        let reduced = self.whnf(expr)?;
        let mut spine = Vec::new();
        let head = self.ev.unwrap_spine(reduced, &mut spine);
        if self.ev.head_const_name(head) != Some(bool_rec_n) || spine.len() < 4 {
            return Ok(None);
        }
        let (mut false_branch, mut true_branch, major) = (spine[1], spine[2], spine[3]);
        for _ in 4..spine.len() {
            for br in [&mut false_branch, &mut true_branch] {
                let b_ty = self.infer_whnf(*br)?;
                let Some((dom, _)) = self.ev.expect_forall(b_ty) else {
                    return Ok(None);
                };
                if !self.ev.is_prop_type(dom) {
                    return Ok(None);
                }
                let e = self.ev.push_local(dom);
                *br = self.ev.mk_app(*br, e);
            }
        }
        Ok(Some(BoolBranch {
            major,
            false_branch,
            true_branch,
        }))
    }

    pub(crate) fn check_bool_bin_truth_table(
        &mut self,
        op_expr: V,
        false_n: NameId,
        true_n: NameId,
        expected: [(bool, bool, bool); 4],
        label: &str,
    ) -> Result<(), KernelError> {
        let false_c = self.ev.mk_const(false_n, &[]);
        let true_c = self.ev.mk_const(true_n, &[]);
        for (a, b, exp) in expected {
            let app = self.apps(
                op_expr,
                &[
                    if a { true_c } else { false_c },
                    if b { true_c } else { false_c },
                ],
            );
            let reduced = self.whnf(app)?;
            let got = self.ev.head_const_no_levels(reduced).and_then(|c| {
                if c == false_n {
                    Some(false)
                } else if c == true_n {
                    Some(true)
                } else {
                    None
                }
            });
            if got != Some(exp) {
                return Err(pin_err(format!(
                    "`{label}` truth table mismatch on ({a}, {b}): expected {exp}, got {got:?}"
                )));
            }
        }
        Ok(())
    }
}

/// Verify canonical Lean 4 built-in primitives directly over a read-only [`AuditProgramView`]
/// with zero intermediate `GlobalArena` copying.
pub fn verify_builtins_view(view: &AuditProgramView<'_>) -> Result<BuiltinsPinReport, KernelError> {
    let idx = AuditDeclIndex::build(view)?;
    if idx.is_empty() {
        return Ok(BuiltinsPinReport::default());
    }

    let mut pool = LevelPool::new(view.levels());
    let nat_family = check_nat_family(view, &idx, &mut pool)?;
    let bool_family = check_bool_family(view, &idx, &mut pool)?;
    let list_family = check_list_family(view, &idx, &mut pool)?;
    let eq_n = check_eq_and_quot_family(view, &idx, &mut pool)?;
    check_type_annotations(view, &idx, &mut pool)?;

    let verified_nat = check_nat_ops(view, &idx, &mut pool, nat_family, bool_family)?;

    const STRING_TRIGGERS: &[&[&str]] = &[
        &["UInt32"],
        &["Char"],
        &["Char", "ofNat"],
        &["ByteArray"],
        &["ByteArray", "size"],
        &["ByteArray", "getAsNat!"],
        &["ByteArray", "IsValidUTF8"],
        &["String"],
        &["String", "ofByteArray"],
        &["String", "ofList"],
        &["String", "mk"],
    ];

    if STRING_TRIGGERS
        .iter()
        .any(|p| idx.get_path(view, p).is_some())
    {
        view.with_eval(|ev| -> Result<(), KernelError> {
            let mut tc = PinTc::new(ev);
            tc.enable_verified_nat_ops(&verified_nat);

            let u32_repr =
                check_uint32_strict(view, &idx, &mut pool, &mut tc, nat_family, &verified_nat)?;
            let char_info = check_char_family_strict(
                view,
                &idx,
                &mut pool,
                &mut tc,
                nat_family,
                bool_family,
                &verified_nat,
                u32_repr,
            )?;
            let ba_info = if let (Some(nat), Some(lf)) = (nat_family, list_family) {
                check_uint8_array_bytearray_strict(
                    view,
                    &idx,
                    &mut pool,
                    &mut tc,
                    nat,
                    lf,
                    &verified_nat,
                    char_info.map(|c| c.0),
                    eq_n,
                )?
            } else if [
                &["ByteArray"][..],
                &["ByteArray", "size"],
                &["ByteArray", "getAsNat!"],
                &["ByteArray", "IsValidUTF8"],
            ]
            .iter()
            .any(|p| idx.get_path(view, p).is_some())
            {
                return Err(pin_err(
                    "`ByteArray` requires pinned built-ins `Nat` and `List`",
                ));
            } else {
                None
            };
            check_string_family_strict(
                view,
                &idx,
                &mut pool,
                &mut tc,
                nat_family,
                bool_family,
                list_family,
                &verified_nat,
                u32_repr,
                char_info,
                ba_info,
            )
        })?;
    }

    let mut verified_names = Vec::new();
    for &dotted in CANONICAL_BUILTIN_NAMES {
        let segs: Vec<&str> = dotted.split('.').collect();
        if idx.get_path(view, &segs).is_some() {
            verified_names.push(dotted);
        }
    }

    Ok(BuiltinsPinReport {
        verified_count: verified_names.len(),
        verified_names,
    })
}

/// Verify canonical Lean 4 built-in primitives directly from a [`DirectProgram`] with zero
/// intermediate `GlobalArena` copying.
pub fn verify_builtins_direct(program: &DirectProgram) -> Result<BuiltinsPinReport, KernelError> {
    program.with_audit_view(verify_builtins_view)
}

/// Verify every canonical Lean 4 built-in primitive present in `arena` against its expected
/// structural signature, inductive/constructor/recursor layout, and pure non-native symbolic
/// definitional semantics.
pub fn verify_builtins(arena: &GlobalArena) -> Result<BuiltinsPinReport, KernelError> {
    let Some(ordered_decls) = collect_checked_arena_subset(arena)? else {
        return Ok(BuiltinsPinReport::default());
    };
    let audit_prog = AuditProgram::from_arena_subset(arena, &ordered_decls).map_err(|e| {
        pin_err(format!(
            "failed to build builtins audit subset: {}",
            e.detail
        ))
    })?;
    audit_prog.with_view(arena, verify_builtins_view)
}
