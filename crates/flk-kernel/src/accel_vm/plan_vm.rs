//! Unified Register-Machine Bytecode Compiler & Executor (`PlanVm v3`) over Two-Tier
//! `WorkerAccelCache` (L1) + `SharedCodeStore` (L2).
//!
//! - **`DEF_PLAN`**: Hot definition unfoldings (`delta_miss_resolved_v`), compiled once globally
//!   in L2 `SharedCodeStore` and mirrored into L1 `WorkerAccelCache` for zero-atomic, zero-copy
//!   `exec_plan_args` directly over `&self.h.args`.
//! - **`RET_PLAN`**: Compound (`op_count >= 2`) telescope return-type synthesis (`eval_tele_return`
//!   over `&self.h.args` directly over `&self.h.args`).

use super::code_store::{SharedPlan, SharedTeleData};
use crate::copies::{CopyCache, DEFAULT_COPY_BUDGET};
use crate::source::{
    DeclKind, List, ProgramView, SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, LOW_USE_MASK,
    NAT_INLINE_U32, OPEN_LEVELS, PARTIAL_BIT, TAG_APP, TAG_BVAR, TAG_CONST, TAG_FVAR, TAG_INVALID,
    TAG_LAM, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT,
};
use crate::telescope::{
    classify_level_list, classify_level_node, level_list_declared_in, level_node_declared_in,
    relocate_imported_tele, relocate_imported_tele_promo, unbase_tele_for_share,
    unbase_tele_promo_for_share, TeleHeader, LVL_GENERAL, LVL_MONO, LVL_ONE1, LVL_PARAM1,
    LVL_PARAM2, LVL_SUCC_PARAM1, LVL_ZERO1, TELE_NOT_PI,
};
use crate::{Check, Env, Scope, Val, NATIVE_DEPTH_LIMIT, V};

pub(crate) const MAX_PLAN_ARITY: usize = 32;
pub(crate) const MAX_PLAN_OPS: usize = 48;
pub(crate) const MAX_PLAN_OPERANDS: usize = 256;
pub(crate) const PLAN_CANNOT: u16 = u16::MAX;

pub(crate) const HOT_DEF_UNFOLDS: u8 = 8;
pub(crate) const HOT_BF_DEF_UNFOLDS: u8 = 4;
pub(crate) const HOT_RET_CALLS: u8 = 16;

const SLOT_ARG_BIT: u8 = 0x80;

// `PlanOp::kind` opcodes:
const PLAN_MONO_CONST: u8 = 0;
const PLAN_POLY_CONST: u8 = 1;
const PLAN_SORT: u8 = 2;
const PLAN_SMALL_NAT: u8 = 3;
const PLAN_CLOSED: u8 = 4;
const PLAN_PROJ: u8 = 5;
const PLAN_APP_CONST1: u8 = 6;
const PLAN_APP_CONST2: u8 = 7;
const PLAN_APP_CONST3: u8 = 8;
const PLAN_APP_CONST4: u8 = 9;
const PLAN_APP_CONSTN: u8 = 10;
const PLAN_APP_VAL1: u8 = 11;
const PLAN_APP_VAL2: u8 = 12;
const PLAN_APP_VALN: u8 = 13;
const PLAN_PI_CLOSED_BODY: u8 = 14;
const PLAN_LAM_CLOSED_BODY: u8 = 15;
const PLAN_PI_OPEN_BODY: u8 = 16;
const PLAN_LAM_OPEN_BODY: u8 = 17;

/// 8-byte compiled plan header (8 headers per 64B cache line in L1 `WorkerAccelCache`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PlanHeader {
    pub(crate) op_start: u32,
    pub(crate) arity: u16,
    pub(crate) op_count: u8,
    pub(crate) res_slot: u8,
}

const _: () = assert!(std::mem::size_of::<PlanHeader>() == 8);

/// 16-byte flat register-machine instruction (4 ops per 64B cache line).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PlanOp {
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) c: u32,
    pub(crate) p0: u16,
    pub(crate) kind: u8,
    pub(crate) aux: u8,
}

const _: () = assert!(std::mem::size_of::<PlanOp>() == 16);

impl PlanOp {
    #[inline(always)]
    pub(crate) fn uses_operand_offset(self) -> bool {
        self.kind == PLAN_APP_CONSTN || self.kind == PLAN_APP_VALN
    }
}

#[inline]
pub(crate) fn def_plan_enabled() -> bool {
    #[cfg(feature = "native-io")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLK_NO_DEF_PLAN").is_none())
    }
    #[cfg(not(feature = "native-io"))]
    {
        true
    }
}

#[inline]
pub(crate) fn ret_plan_enabled() -> bool {
    #[cfg(feature = "native-io")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLK_NO_RET_PLAN").is_none())
    }
    #[cfg(not(feature = "native-io"))]
    {
        true
    }
}

#[inline]
pub(crate) fn shared_tele_enabled() -> bool {
    #[cfg(feature = "native-io")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLK_NO_SHARED_TELE").is_none())
    }
    #[cfg(not(feature = "native-io"))]
    {
        true
    }
}

struct LocalPlanBuilder<'a> {
    copies: &'a mut CopyCache,
    p: &'a ProgramView<'a>,
    bound_limit: usize,
    params: &'a [u32],
    arity: usize,
    ops: [PlanOp; MAX_PLAN_OPS],
    ops_len: usize,
    operands: [u8; MAX_PLAN_OPERANDS],
    operands_len: usize,
    cse: [(E, u8); MAX_PLAN_OPS],
    cse_len: usize,
    fuel: u8,
}

impl<'a> LocalPlanBuilder<'a> {
    #[inline]
    fn check_const(&self, name: u32, src_lvl_list: List) -> bool {
        let Some(&target_ix) = self.p.by_name.get(name as usize) else {
            return false;
        };
        if target_ix >= PARTIAL_BIT
            || (target_ix as usize) >= self.bound_limit
            || (target_ix as usize) >= self.p.decls.len()
        {
            return false;
        }
        let expected_arity = self
            .p
            .decl_lists
            .get(self.p.decls[target_ix as usize].params)
            .len();
        let actual_arity = self.p.lists.get(src_lvl_list).len();
        expected_arity == actual_arity
    }

    #[inline]
    fn push_operands(&mut self, slice: &[u8]) -> Option<u32> {
        let start = self.operands_len;
        if start + slice.len() > MAX_PLAN_OPERANDS {
            return None;
        }
        self.operands[start..start + slice.len()].copy_from_slice(slice);
        self.operands_len = start + slice.len();
        Some(start as u32)
    }

    #[inline]
    fn emit(&mut self, expr_e: E, op: PlanOp) -> Option<u8> {
        if self.ops_len >= MAX_PLAN_OPS {
            return None;
        }
        let slot = self.ops_len as u8;
        self.ops[self.ops_len] = op;
        self.ops_len += 1;
        if self.cse_len < MAX_PLAN_OPS {
            self.cse[self.cse_len] = (expr_e, slot);
            self.cse_len += 1;
        }
        Some(slot)
    }

    fn compile_node(&mut self, expr_e: E) -> Option<u8> {
        if self.fuel == 0 {
            return None;
        }
        self.fuel -= 1;

        let slot_node = self.p.node(expr_e);
        let expr = slot_node.expr();
        let uses = slot_node.uses;

        if expr.tag() == TAG_BVAR {
            let bv = expr.b() as usize;
            if bv >= self.arity {
                return None;
            }
            return Some(SLOT_ARG_BIT | (bv as u8));
        }

        for &(ce, cslot) in &self.cse[..self.cse_len] {
            if ce == expr_e {
                return Some(cslot);
            }
        }

        match expr.tag() {
            TAG_FVAR => None,
            TAG_SORT => {
                let lvl = expr.b();
                let (k, pidx) = classify_level_node(self.p.levels, lvl, self.params);
                if k == LVL_GENERAL
                    && !level_node_declared_in(self.p.levels, lvl, self.params, &mut 32u8)
                {
                    return None;
                }
                self.emit(
                    expr_e,
                    PlanOp {
                        a: lvl,
                        p0: pidx,
                        kind: PLAN_SORT,
                        aux: k,
                        ..Default::default()
                    },
                )
            }
            TAG_CONST => {
                let name = expr.a();
                let lvls = expr.b();
                if !self.check_const(name, lvls)
                    || !level_list_declared_in(self.p, lvls, self.params)
                {
                    return None;
                }
                if lvls == 0 {
                    return self.emit(
                        expr_e,
                        PlanOp {
                            a: name,
                            kind: PLAN_MONO_CONST,
                            ..Default::default()
                        },
                    );
                }
                let (lk, lp0, lp1) = classify_level_list(self.p, lvls, self.params);
                let (lk_eff, packed_p) = if lk == LVL_PARAM2 {
                    if lp0 < 256 && lp1 < 256 {
                        (lk, lp0 | (lp1 << 8))
                    } else {
                        (LVL_GENERAL, 0)
                    }
                } else {
                    (lk, lp0)
                };
                self.emit(
                    expr_e,
                    PlanOp {
                        a: name,
                        b: lvls,
                        p0: packed_p,
                        kind: PLAN_POLY_CONST,
                        aux: lk_eff,
                        ..Default::default()
                    },
                )
            }
            TAG_NAT if expr.a() == NAT_INLINE_U32 => self.emit(
                expr_e,
                PlanOp {
                    a: expr.b(),
                    kind: PLAN_SMALL_NAT,
                    ..Default::default()
                },
            ),
            _ if (uses & BVAR_MASK) == 0 => {
                if expr.tag() >= TAG_INVALID {
                    return None;
                }
                self.emit(
                    expr_e,
                    PlanOp {
                        a: expr_e,
                        b: uses,
                        kind: PLAN_CLOSED,
                        ..Default::default()
                    },
                )
            }
            TAG_PROJ => {
                let &(sname, fidx) = self.p.projs.get(expr.a() as usize)?;
                let inner_slot = self.compile_node(expr.b())?;
                self.emit(
                    expr_e,
                    PlanOp {
                        a: sname,
                        b: fidx,
                        kind: PLAN_PROJ,
                        aux: inner_slot,
                        ..Default::default()
                    },
                )
            }
            TAG_PI | TAG_LAM => {
                let is_pi = expr.tag() == TAG_PI;
                let dom_e = expr.a();
                let body_e = expr.b();
                let bu = self.p.uses(body_e);
                if (bu & HIGH_USE) != 0 {
                    return None;
                }
                let outer_mask = (bu & LOW_USE_MASK) >> 1;
                if outer_mask != 0
                    && (u32::BITS - 1 - outer_mask.leading_zeros()) >= self.arity as u32
                {
                    return None;
                }
                let dom_slot = self.compile_node(dom_e)?;
                let open_lvls = u8::from((bu & OPEN_LEVELS) != 0);
                if outer_mask == 0 {
                    let mut canonical_body = body_e;
                    if (uses & HIGH_USE) == 0 && (uses & LOW_USE_MASK).count_ones() <= 4 {
                        if let Some(fc) = self.copies.resolve(self.p, expr_e, DEFAULT_COPY_BUDGET) {
                            let fc_expr = self.p.node(fc).expr();
                            if fc_expr.tag() == expr.tag() {
                                let fc_bu = self.p.uses(fc_expr.b());
                                if (fc_bu & HIGH_USE) == 0
                                    && (fc_bu & BVAR_MASK) == (bu & BVAR_MASK)
                                    && (fc_bu & OPEN_LEVELS) == (bu & OPEN_LEVELS)
                                {
                                    canonical_body = fc_expr.b();
                                }
                            }
                        }
                    }
                    if (self.p.uses(canonical_body) & BVAR_MASK) == 1
                        && matches!(self.p.node(canonical_body).tag(), TAG_LAM | TAG_PI)
                    {
                        if let Some(fc_b) =
                            self.copies
                                .resolve(self.p, canonical_body, DEFAULT_COPY_BUDGET)
                        {
                            if (self.p.uses(fc_b) & BVAR_MASK) == 1 {
                                canonical_body = fc_b;
                            }
                        }
                    }
                    self.emit(
                        expr_e,
                        PlanOp {
                            a: canonical_body,
                            b: expr_e,
                            p0: u16::from(open_lvls),
                            kind: if is_pi {
                                PLAN_PI_CLOSED_BODY
                            } else {
                                PLAN_LAM_CLOSED_BODY
                            },
                            aux: dom_slot,
                            ..Default::default()
                        },
                    )
                } else {
                    self.emit(
                        expr_e,
                        PlanOp {
                            a: body_e,
                            b: outer_mask,
                            c: expr_e,
                            p0: u16::from(open_lvls),
                            kind: if is_pi {
                                PLAN_PI_OPEN_BODY
                            } else {
                                PLAN_LAM_OPEN_BODY
                            },
                            aux: dom_slot,
                        },
                    )
                }
            }
            TAG_APP => {
                let mut rev_args = [0u32; 16];
                let mut argc = 0usize;
                let mut cur = expr_e;
                loop {
                    let cn = self.p.node(cur);
                    let ce = cn.expr();
                    if ce.tag() != TAG_APP || (argc > 0 && (cn.uses & BVAR_MASK) == 0) {
                        if argc == 0 {
                            return None;
                        }
                        let mut arg_slots = [0u8; 16];
                        for j in 0..argc {
                            arg_slots[j] = self.compile_node(rev_args[argc - 1 - j])?;
                        }
                        if ce.tag() == TAG_CONST {
                            let name = ce.a();
                            let lvls = ce.b();
                            if !self.check_const(name, lvls)
                                || !level_list_declared_in(self.p, lvls, self.params)
                            {
                                return None;
                            }
                            let (lk, lp0, lp1) = classify_level_list(self.p, lvls, self.params);
                            let (lk_eff, packed_p) = if lk == LVL_PARAM2 {
                                if lp0 < 256 && lp1 < 256 {
                                    (lk, lp0 | (lp1 << 8))
                                } else {
                                    (LVL_GENERAL, 0)
                                }
                            } else {
                                (lk, lp0)
                            };
                            return match argc {
                                1 => self.emit(
                                    expr_e,
                                    PlanOp {
                                        a: name,
                                        b: lvls,
                                        c: u32::from(arg_slots[0]),
                                        p0: packed_p,
                                        kind: PLAN_APP_CONST1,
                                        aux: lk_eff,
                                    },
                                ),
                                2 => self.emit(
                                    expr_e,
                                    PlanOp {
                                        a: name,
                                        b: lvls,
                                        c: u32::from(arg_slots[0]) | (u32::from(arg_slots[1]) << 8),
                                        p0: packed_p,
                                        kind: PLAN_APP_CONST2,
                                        aux: lk_eff,
                                    },
                                ),
                                3 => self.emit(
                                    expr_e,
                                    PlanOp {
                                        a: name,
                                        b: lvls,
                                        c: u32::from(arg_slots[0])
                                            | (u32::from(arg_slots[1]) << 8)
                                            | (u32::from(arg_slots[2]) << 16),
                                        p0: packed_p,
                                        kind: PLAN_APP_CONST3,
                                        aux: lk_eff,
                                    },
                                ),
                                4 => self.emit(
                                    expr_e,
                                    PlanOp {
                                        a: name,
                                        b: lvls,
                                        c: u32::from(arg_slots[0])
                                            | (u32::from(arg_slots[1]) << 8)
                                            | (u32::from(arg_slots[2]) << 16)
                                            | (u32::from(arg_slots[3]) << 24),
                                        p0: packed_p,
                                        kind: PLAN_APP_CONST4,
                                        aux: lk_eff,
                                    },
                                ),
                                _ => {
                                    let op_off = self.push_operands(&arg_slots[..argc])?;
                                    self.emit(
                                        expr_e,
                                        PlanOp {
                                            a: name,
                                            b: lvls,
                                            c: op_off,
                                            p0: packed_p,
                                            kind: PLAN_APP_CONSTN,
                                            aux: ((argc as u8) << 3) | lk_eff,
                                        },
                                    )
                                }
                            };
                        }

                        let head_slot = self.compile_node(cur)?;
                        return match argc {
                            1 => self.emit(
                                expr_e,
                                PlanOp {
                                    a: u32::from(head_slot),
                                    b: u32::from(arg_slots[0]),
                                    kind: PLAN_APP_VAL1,
                                    ..Default::default()
                                },
                            ),
                            2 => self.emit(
                                expr_e,
                                PlanOp {
                                    a: u32::from(head_slot),
                                    b: u32::from(arg_slots[0]),
                                    c: u32::from(arg_slots[1]),
                                    kind: PLAN_APP_VAL2,
                                    ..Default::default()
                                },
                            ),
                            _ => {
                                let op_off = self.push_operands(&arg_slots[..argc])?;
                                self.emit(
                                    expr_e,
                                    PlanOp {
                                        a: u32::from(head_slot),
                                        c: op_off,
                                        kind: PLAN_APP_VALN,
                                        aux: argc as u8,
                                        ..Default::default()
                                    },
                                )
                            }
                        };
                    }
                    if argc >= 16 {
                        return None;
                    }
                    rev_args[argc] = ce.b();
                    argc += 1;
                    cur = ce.a();
                }
            }
            _ => None,
        }
    }
}

fn build_shared_plan(
    copies: &mut CopyCache,
    p: &ProgramView<'_>,
    bound_limit: usize,
    root_e: E,
    params: &[u32],
    arity: usize,
    min_ops: usize,
) -> Option<SharedPlan> {
    if arity == 0 || arity > MAX_PLAN_ARITY {
        return None;
    }
    let mut builder = LocalPlanBuilder {
        copies,
        p,
        bound_limit,
        params,
        arity,
        ops: [PlanOp::default(); MAX_PLAN_OPS],
        ops_len: 0,
        operands: [0u8; MAX_PLAN_OPERANDS],
        operands_len: 0,
        cse: [(0, 0); MAX_PLAN_OPS],
        cse_len: 0,
        fuel: 64,
    };
    let res_slot = builder.compile_node(root_e)?;
    if builder.ops_len < min_ops || builder.ops_len > MAX_PLAN_OPS {
        return None;
    }
    Some(SharedPlan {
        hdr: PlanHeader {
            op_start: 0,
            arity: arity as u16,
            op_count: builder.ops_len as u8,
            res_slot,
        },
        ops: builder.ops[..builder.ops_len].into(),
        operands: builder.operands[..builder.operands_len].into(),
    })
}

impl Check<'_> {
    #[inline(always)]
    fn eval_plan_levels(
        &mut self,
        lvl_kind: u8,
        packed_p: u16,
        src_lvl_list: List,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> Option<List> {
        match lvl_kind {
            LVL_MONO => Some(0),
            LVL_ZERO1 => Some(self.h.levels.intern_singleton(0)),
            LVL_ONE1 => Some(self.h.levels.intern_singleton(1)),
            LVL_PARAM1 => {
                let u0 = self.h.levels.lists.get(us)[packed_p as usize];
                Some(self.h.levels.intern_singleton(u0))
            }
            LVL_SUCC_PARAM1 => {
                let u0 = self.h.levels.lists.get(us)[packed_p as usize];
                let su0 = self.h.levels.succ(u0);
                Some(self.h.levels.intern_singleton(su0))
            }
            LVL_PARAM2 => {
                let us_slice = self.h.levels.lists.get(us);
                let u0 = us_slice[(packed_p & 0xFF) as usize];
                let u1 = us_slice[(packed_p >> 8) as usize];
                Some(self.h.levels.intern_pair(u0, u1))
            }
            _ => {
                if *sub == u32::MAX {
                    *sub = self.h.levels.bind(params, us);
                }
                match self.h.levels.apply(self.p, src_lvl_list, *sub) {
                    Ok(l) => Some(l),
                    Err(err) => {
                        self.fail_v(err);
                        None
                    }
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn eval_plan_const_head(
        &mut self,
        name: u32,
        lvl_kind: u8,
        packed_p: u16,
        src_lvl_list: List,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> V {
        if lvl_kind == LVL_MONO {
            self.v_const(name, 0)
        } else {
            let Some(exp_us) =
                self.eval_plan_levels(lvl_kind, packed_p, src_lvl_list, params, us, sub)
            else {
                return 0;
            };
            self.v_const(name, exp_us)
        }
    }

    #[inline(always)]
    fn read_plan_slot_args(
        &self,
        code: u8,
        temps: &[V; MAX_PLAN_OPS],
        args_start: usize,
        arity: usize,
    ) -> V {
        if (code & SLOT_ARG_BIT) != 0 {
            self.h.args[args_start + arity - 1 - (code & 0x7F) as usize]
        } else {
            temps[code as usize]
        }
    }

    #[inline]
    fn build_open_binder_env_args(
        &mut self,
        outer_mask: u32,
        open_lvls: bool,
        args_start: usize,
        arity: usize,
        params: List,
        us: List,
    ) -> Env {
        let mut env = if open_lvls { self.root(params, us) } else { 0 };
        let max_bv = (u32::BITS - 1 - outer_mask.leading_zeros()) as usize;
        let reg_top = args_start + arity - 1;
        for bv in (0..=max_bv).rev() {
            if (outer_mask & (1u32 << bv)) != 0 {
                let x = self.h.args[reg_top - bv];
                env = self.push(env, x);
            } else {
                let p = self.h.env[env as usize].pad;
                env = if p != 0 { p } else { self.push_pad_miss(env) };
            }
        }
        env
    }

    /// Zero-copy L1 bytecode executor directly over `self.h.args[args_start..args_start + hdr.arity]`.
    #[inline(never)]
    pub(crate) fn exec_plan_args(
        &mut self,
        hdr: PlanHeader,
        args_start: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> V {
        let arity = hdr.arity as usize;
        let mut temps = [0u32; MAX_PLAN_OPS];
        let op_base = hdr.op_start as usize;
        let op_end = op_base + hdr.op_count as usize;
        for (dst, idx) in (op_base..op_end).enumerate() {
            let op = self.h.accel_l1.plan_ops[idx];
            let v: V = match op.kind {
                PLAN_MONO_CONST => self.v_const(op.a, 0),
                PLAN_POLY_CONST => {
                    self.eval_plan_const_head(op.a, op.aux, op.p0, op.b, params, us, sub)
                }
                PLAN_SORT => match op.aux {
                    LVL_ZERO1 => 1,
                    LVL_ONE1 => self.v(Val::Sort(1)),
                    LVL_PARAM1 => {
                        let u0 = self.h.levels.lists.get(us)[op.p0 as usize];
                        self.v(Val::Sort(u0))
                    }
                    LVL_SUCC_PARAM1 => {
                        let u0 = self.h.levels.lists.get(us)[op.p0 as usize];
                        let su0 = self.h.levels.succ(u0);
                        self.v(Val::Sort(su0))
                    }
                    _ => {
                        if *sub == u32::MAX {
                            *sub = self.h.levels.bind(params, us);
                        }
                        match self.h.levels.instantiate(self.p, op.a, *sub) {
                            Ok(u) => self.v(Val::Sort(u)),
                            Err(err) => self.fail_v(err),
                        }
                    }
                },
                PLAN_SMALL_NAT => self.v(Val::Small(u64::from(op.a))),
                PLAN_CLOSED => {
                    let env0 = if (op.b & OPEN_LEVELS) != 0 {
                        self.root(params, us)
                    } else {
                        0
                    };
                    let expr = self.p.node(op.a).expr();
                    self.eval_loaded_non_bvar_v(op.a, expr, op.b, env0)
                }
                PLAN_PROJ => {
                    let inner = self.read_plan_slot_args(op.aux, &temps, args_start, arity);
                    self.v_proj(op.a, op.b, inner)
                }
                PLAN_APP_CONST1 => {
                    let head =
                        self.eval_plan_const_head(op.a, op.aux, op.p0, op.b, params, us, sub);
                    if head == 0 {
                        0
                    } else {
                        let a0 = self.read_plan_slot_args(op.c as u8, &temps, args_start, arity);
                        self.reg1(head, a0)
                    }
                }
                PLAN_APP_CONST2 => {
                    let head =
                        self.eval_plan_const_head(op.a, op.aux, op.p0, op.b, params, us, sub);
                    if head == 0 {
                        0
                    } else {
                        let a0 = self.read_plan_slot_args(op.c as u8, &temps, args_start, arity);
                        let a1 =
                            self.read_plan_slot_args((op.c >> 8) as u8, &temps, args_start, arity);
                        self.reg2(head, a0, a1)
                    }
                }
                PLAN_APP_CONST3 => {
                    let head =
                        self.eval_plan_const_head(op.a, op.aux, op.p0, op.b, params, us, sub);
                    if head == 0 {
                        0
                    } else {
                        let xs = [
                            self.read_plan_slot_args(op.c as u8, &temps, args_start, arity),
                            self.read_plan_slot_args((op.c >> 8) as u8, &temps, args_start, arity),
                            self.read_plan_slot_args((op.c >> 16) as u8, &temps, args_start, arity),
                        ];
                        self.reg_fixed(head, &xs)
                    }
                }
                PLAN_APP_CONST4 => {
                    let head =
                        self.eval_plan_const_head(op.a, op.aux, op.p0, op.b, params, us, sub);
                    if head == 0 {
                        0
                    } else {
                        let xs = [
                            self.read_plan_slot_args(op.c as u8, &temps, args_start, arity),
                            self.read_plan_slot_args((op.c >> 8) as u8, &temps, args_start, arity),
                            self.read_plan_slot_args((op.c >> 16) as u8, &temps, args_start, arity),
                            self.read_plan_slot_args((op.c >> 24) as u8, &temps, args_start, arity),
                        ];
                        self.reg_fixed(head, &xs)
                    }
                }
                PLAN_APP_CONSTN => {
                    let argc = (op.aux >> 3) as usize;
                    let lk = op.aux & 0x7;
                    let mut op_slots = [0u8; 16];
                    let off = op.c as usize;
                    op_slots[..argc]
                        .copy_from_slice(&self.h.accel_l1.plan_operands[off..off + argc]);
                    let head = self.eval_plan_const_head(op.a, lk, op.p0, op.b, params, us, sub);
                    if head == 0 {
                        0
                    } else {
                        let mut xs = [0u32; 16];
                        for j in 0..argc {
                            xs[j] =
                                self.read_plan_slot_args(op_slots[j], &temps, args_start, arity);
                        }
                        self.apps_non_app_5plus(head, &xs[..argc])
                    }
                }
                PLAN_APP_VAL1 => {
                    let h = self.read_plan_slot_args(op.a as u8, &temps, args_start, arity);
                    let a0 = self.read_plan_slot_args(op.b as u8, &temps, args_start, arity);
                    self.app(h, a0)
                }
                PLAN_APP_VAL2 => {
                    let h = self.read_plan_slot_args(op.a as u8, &temps, args_start, arity);
                    let a0 = self.read_plan_slot_args(op.b as u8, &temps, args_start, arity);
                    let a1 = self.read_plan_slot_args(op.c as u8, &temps, args_start, arity);
                    self.app2(h, a0, a1)
                }
                PLAN_APP_VALN => {
                    let argc = op.aux as usize;
                    let mut op_slots = [0u8; 16];
                    let off = op.c as usize;
                    op_slots[..argc]
                        .copy_from_slice(&self.h.accel_l1.plan_operands[off..off + argc]);
                    let h = self.read_plan_slot_args(op.a as u8, &temps, args_start, arity);
                    let mut xs = [0u32; 16];
                    for j in 0..argc {
                        xs[j] = self.read_plan_slot_args(op_slots[j], &temps, args_start, arity);
                    }
                    self.apps(h, &xs[..argc])
                }
                PLAN_PI_CLOSED_BODY | PLAN_LAM_CLOSED_BODY => {
                    let dom = self.read_plan_slot_args(op.aux, &temps, args_start, arity);
                    let root_env = if op.p0 != 0 { self.root(params, us) } else { 0 };
                    let scope = Scope(op.a, root_env);
                    let bv = if op.kind == PLAN_PI_CLOSED_BODY {
                        self.v_pi(dom, scope)
                    } else {
                        self.v_lam(dom, scope)
                    };
                    self.record_memo_src(bv, op.b);
                    bv
                }
                PLAN_PI_OPEN_BODY | PLAN_LAM_OPEN_BODY => {
                    let dom = self.read_plan_slot_args(op.aux, &temps, args_start, arity);
                    let cap_env = self.build_open_binder_env_args(
                        op.b,
                        op.p0 != 0,
                        args_start,
                        arity,
                        params,
                        us,
                    );
                    let scope = Scope(op.a, cap_env);
                    let bv = if op.kind == PLAN_PI_OPEN_BODY {
                        self.v_pi(dom, scope)
                    } else {
                        self.v_lam(dom, scope)
                    };
                    self.record_memo_src(bv, op.c);
                    bv
                }
                _ => 0,
            };
            if v == 0 {
                return 0;
            }
            temps[dst] = v;
        }
        self.read_plan_slot_args(hdr.res_slot, &temps, args_start, arity)
    }

    #[cold]
    #[inline(never)]
    fn resolve_def_plan_l1_miss(
        &mut self,
        decl_ix: usize,
        rhs: E,
        params: List,
        is_bf_fast: bool,
    ) -> u16 {
        if decl_ix >= self.h.accel_l1.by_def.len() {
            let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
            self.h.accel_l1.by_def.resize(need, 0);
        }
        let thresh = if is_bf_fast {
            HOT_BF_DEF_UNFOLDS
        } else {
            HOT_DEF_UNFOLDS
        };
        let sharing = self.p.code_store.is_sharing_enabled();
        if sharing {
            if let Some(shared_opt) = self.p.code_store.get_def_plan(decl_ix) {
                let local_id = match shared_opt {
                    Some(sp) => self.h.accel_l1.import_shared_plan(sp),
                    None => PLAN_CANNOT,
                };
                self.h.accel_l1.by_def[decl_ix] = local_id;
                return local_id;
            }
            if !self.p.code_store.bump_or_claim_def(decl_ix, thresh) {
                return 0;
            }
        } else {
            if decl_ix >= self.h.accel_l1.def_hits_local.len() {
                let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
                self.h.accel_l1.def_hits_local.resize(need, 0);
            }
            let next = self.h.accel_l1.def_hits_local[decl_ix].saturating_add(1);
            self.h.accel_l1.def_hits_local[decl_ix] = next;
            if next < thresh {
                return 0;
            }
        }
        let built = if matches!(self.p.decls[decl_ix].kind, DeclKind::Def { .. }) {
            let mut body_e = rhs;
            let mut arity = 0usize;
            while arity < MAX_PLAN_ARITY {
                let node = self.p.node(body_e).expr();
                if node.tag() != TAG_LAM {
                    break;
                }
                body_e = node.b();
                arity += 1;
            }
            if arity == 0 {
                None
            } else {
                build_shared_plan(
                    &mut self.h.copies,
                    self.p,
                    decl_ix,
                    body_e,
                    self.p.decl_lists.get(params),
                    arity,
                    1,
                )
            }
        } else {
            None
        };
        let local_id = if sharing {
            let published = self.p.code_store.publish_def_plan(decl_ix, built);
            match published.and_then(Option::as_deref) {
                Some(sp) => self.h.accel_l1.import_shared_plan(sp),
                None => PLAN_CANNOT,
            }
        } else {
            match built.as_ref() {
                Some(sp) => self.h.accel_l1.import_shared_plan(sp),
                None => PLAN_CANNOT,
            }
        };
        self.h.accel_l1.by_def[decl_ix] = local_id;
        local_id
    }

    /// Channel 1 (`DEF_PLAN`): L1 fast slice lookup backed by L2 `SharedCodeStore`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_delta_def_plan_v(
        &mut self,
        decl_ix: usize,
        rhs: E,
        params: List,
        us: List,
        args_start: usize,
        args_len: usize,
        is_bf_fast: bool,
    ) -> Option<V> {
        if self.allow_partials
            || args_len == 0
            || self.depth >= NATIVE_DEPTH_LIMIT
            || self.verify_bypass_v9_caches()
            || !def_plan_enabled()
        {
            return None;
        }
        let mut plan_id = self.h.accel_l1.lookup_def(decl_ix);
        if plan_id == PLAN_CANNOT {
            return None;
        }
        if plan_id == 0 {
            plan_id = self.resolve_def_plan_l1_miss(decl_ix, rhs, params, is_bf_fast);
            if plan_id == 0 || plan_id == PLAN_CANNOT {
                return None;
            }
        }
        let phdr = self.h.accel_l1.plan_hdrs[plan_id as usize];
        let parity = phdr.arity as usize;
        if args_len < parity {
            return None;
        }
        if !self.tick_step_ok() {
            return Some(0);
        }
        let mut sub = u32::MAX;
        let base_v = self.exec_plan_args(phdr, args_start, params, us, &mut sub);
        if base_v == 0 {
            return Some(0);
        }
        let r = if args_len > parity {
            self.apps_from_span(base_v, args_start + parity, args_len - parity)
        } else {
            base_v
        };
        if r != 0 && self.verify_active() {
            if let Err(err) = self.verify_def_plan_hit(rhs, params, us, args_start, args_len, r) {
                return Some(self.fail_v(err));
            }
        }
        Some(r)
    }

    #[cold]
    #[inline(never)]
    fn resolve_ret_plan_l1_miss(
        &mut self,
        decl_ix: usize,
        ret_e: E,
        arity: usize,
        params: List,
    ) -> u16 {
        if decl_ix >= self.p.decls.len() {
            return PLAN_CANNOT;
        }
        if decl_ix >= self.h.accel_l1.by_ret.len() {
            let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
            self.h.accel_l1.by_ret.resize(need, 0);
        }
        let sharing = self.p.code_store.is_sharing_enabled();
        if sharing {
            if let Some(shared_opt) = self.p.code_store.get_ret_plan(decl_ix) {
                let local_id = match shared_opt {
                    Some(sp) => self.h.accel_l1.import_shared_plan(sp),
                    None => PLAN_CANNOT,
                };
                self.h.accel_l1.by_ret[decl_ix] = local_id;
                return local_id;
            }
            if !self.p.code_store.bump_or_claim_ret(decl_ix, HOT_RET_CALLS) {
                return 0;
            }
        } else {
            if decl_ix >= self.h.accel_l1.ret_hits_local.len() {
                let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
                self.h.accel_l1.ret_hits_local.resize(need, 0);
            }
            let next = self.h.accel_l1.ret_hits_local[decl_ix].saturating_add(1);
            self.h.accel_l1.ret_hits_local[decl_ix] = next;
            if next < HOT_RET_CALLS {
                return 0;
            }
        }
        let built = build_shared_plan(
            &mut self.h.copies,
            self.p,
            decl_ix,
            ret_e,
            self.p.decl_lists.get(params),
            arity,
            2,
        );
        let local_id = if sharing {
            let published = self.p.code_store.publish_ret_plan(decl_ix, built);
            match published.and_then(Option::as_deref) {
                Some(sp) => self.h.accel_l1.import_shared_plan(sp),
                None => PLAN_CANNOT,
            }
        } else {
            match built.as_ref() {
                Some(sp) => self.h.accel_l1.import_shared_plan(sp),
                None => PLAN_CANNOT,
            }
        };
        self.h.accel_l1.by_ret[decl_ix] = local_id;
        local_id
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_eval_ret_plan_args_v(
        &mut self,
        decl_ix: usize,
        ret_e: E,
        arity: usize,
        args_start: usize,
        params: List,
        us: List,
        sub: &mut u32,
    ) -> Option<V> {
        if self.allow_partials
            || arity == 0
            || arity > MAX_PLAN_ARITY
            || self.depth >= NATIVE_DEPTH_LIMIT
            || self.verify_bypass_v9_caches()
            || !ret_plan_enabled()
        {
            return None;
        }
        let mut plan_id = self.h.accel_l1.lookup_ret(decl_ix);
        if plan_id == PLAN_CANNOT {
            return None;
        }
        if plan_id == 0 {
            plan_id = self.resolve_ret_plan_l1_miss(decl_ix, ret_e, arity, params);
            if plan_id == 0 || plan_id == PLAN_CANNOT {
                return None;
            }
        }
        let phdr = self.h.accel_l1.plan_hdrs[plan_id as usize];
        if phdr.arity as usize != arity {
            return None;
        }
        let r = self.exec_plan_args(phdr, args_start, params, us, sub);
        if r != 0 && self.verify_active() {
            if let Err(err) = self.verify_ret_plan_hit(ret_e, arity, args_start, params, us, r) {
                return Some(self.fail_v(err));
            }
        }
        Some(r)
    }

    /// Try to import an already-compiled constant telescope (plus any promoted `TelePatNode` fast
    /// extension!) from L2 `SharedCodeStore` into L1 `self.h.telescopes`.
    #[cold]
    #[inline(never)]
    pub(crate) fn try_import_shared_telescope(&mut self, decl_ix: usize) -> Option<u32> {
        if !self.p.code_store.is_sharing_enabled() || !shared_tele_enabled() {
            return None;
        }
        let shared = self.p.code_store.get_tele(decl_ix)?;
        if decl_ix >= self.h.telescopes.by_decl.len() {
            let need = (decl_ix + 1).max(self.p.decls.len().min(decl_ix + 4096));
            self.h.telescopes.by_decl.resize(need, 0);
        }
        match shared {
            None => {
                self.h.telescopes.by_decl[decl_ix] = TELE_NOT_PI;
                Some(0)
            }
            Some(data) => {
                let promo = self
                    .p
                    .code_store
                    .get_tele_promo(decl_ix)
                    .and_then(Option::as_deref);
                let id = relocate_imported_tele(
                    &mut self.h.telescopes,
                    decl_ix,
                    data.hdr,
                    data.used_mask,
                    &data.binders,
                    &data.apps,
                    promo,
                );
                Some(id)
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn publish_shared_telescope_not_pi(&self, decl_ix: usize) {
        if self.p.code_store.is_sharing_enabled() && shared_tele_enabled() {
            self.p.code_store.publish_tele(decl_ix, None);
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn publish_shared_telescope(
        &self,
        decl_ix: usize,
        hdr: TeleHeader,
        used_mask: u32,
        binder_start: usize,
        apps_start: usize,
    ) {
        if !self.p.code_store.is_sharing_enabled() || !shared_tele_enabled() {
            return;
        }
        let (rel_hdr, binders, apps) =
            unbase_tele_for_share(&self.h.telescopes, hdr, binder_start, apps_start);
        self.p.code_store.publish_tele(
            decl_ix,
            Some(SharedTeleData {
                hdr: rel_hdr,
                used_mask,
                binders,
                apps,
            }),
        );
    }

    /// Check L2 `SharedCodeStore` for an already-promoted `TelePatNode` extension, or bump L2
    /// global `tele_promo_hits[decl_ix]`:
    /// - `Ok(Some(new_hdr))`: imported or permanently marked unpromotable (`slow_hits = u8::MAX`).
    /// - `Ok(None)`: not yet hot globally (`< thresh`); keep running without promoting yet.
    /// - `Err(())`: this worker claimed global promotion and should compile + call `publish_shared_tele_promo`.
    #[cold]
    #[inline(never)]
    pub(crate) fn try_import_or_bump_shared_tele_promo(
        &mut self,
        tele_id: u32,
        decl_ix: usize,
        hdr: TeleHeader,
        thresh: u8,
    ) -> Result<Option<TeleHeader>, ()> {
        if !self.p.code_store.is_sharing_enabled() || !shared_tele_enabled() {
            return Err(());
        }
        if let Some(promo_opt) = self.p.code_store.get_tele_promo(decl_ix) {
            self.h.telescopes.slow_hits[tele_id as usize] = u8::MAX;
            return match promo_opt.as_deref() {
                Some(promo) => Ok(Some(relocate_imported_tele_promo(
                    &mut self.h.telescopes,
                    tele_id,
                    hdr,
                    promo,
                ))),
                None => Ok(Some(hdr)),
            };
        }
        if self.p.code_store.bump_or_claim_tele_promo(decl_ix, thresh) {
            Err(())
        } else {
            Ok(None)
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn publish_shared_tele_promo(
        &self,
        decl_ix: usize,
        promoted: Option<(TeleHeader, usize, usize, usize)>,
    ) {
        if !self.p.code_store.is_sharing_enabled() || !shared_tele_enabled() {
            return;
        }
        let shared = promoted.map(|(new_hdr, b_start, a_start, p_start)| {
            unbase_tele_promo_for_share(&self.h.telescopes, new_hdr, b_start, a_start, p_start)
        });
        self.p.code_store.publish_tele_promo(decl_ix, shared);
    }
}
