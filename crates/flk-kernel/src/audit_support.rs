//! Thin internal adapter allowing the non-TCB `flk-builtins-audit` crate to run pure non-native
//! symbolic reduction and `Eq`/quotient verification without exposing kernel internals.

use crate::arena::intern::GlobalArena;
use crate::compute::SharedNaturals;
use crate::nat::Primitives;
use crate::source::{OwnedProgram, E};
use crate::types::{DeclId, ExprId, KernelError, NameId};
use crate::{Check, Scope, Val, ABS, V};

pub use crate::level::{Levels, U};
pub use crate::nat::NatOp;

pub fn format_name(arena: &GlobalArena, name: NameId) -> String {
    crate::readback::format_name(arena, name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AuditVal(V);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditScope(Scope);

pub struct AuditProgram {
    owned: OwnedProgram,
    uses: Vec<u16>,
    expr_map: rustc_hash::FxHashMap<u32, E>,
}

impl AuditProgram {
    pub fn from_arena_subset(
        arena: &GlobalArena,
        ordered_decls: &[DeclId],
    ) -> Result<Self, KernelError> {
        let (owned, uses, expr_map) = OwnedProgram::from_arena_subset(arena, ordered_decls)
            .map_err(super::V2Error::into_kernel_error)?;
        Ok(Self {
            owned,
            uses,
            expr_map,
        })
    }

    pub fn with_eval<R>(&self, arena: &GlobalArena, f: impl FnOnce(AuditEval<'_>) -> R) -> R {
        let view = self.owned.view_with_uses(arena, &self.uses);
        let mut prim = Primitives::new(&view);
        prim.clear_ops();
        let naturals = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &naturals);
        c.limit = u32::MAX;
        c.allow_partials = false;
        let eval = AuditEval {
            c,
            expr_map: &self.expr_map,
            next_token: 1,
        };
        f(eval)
    }
}

pub struct AuditEval<'a> {
    c: Check<'a>,
    expr_map: &'a rustc_hash::FxHashMap<u32, E>,
    next_token: u32,
}

impl AuditEval<'_> {
    pub fn check_quotient_eq(&mut self) -> Result<(), KernelError> {
        self.c
            .quotient_eq()
            .map(|_| ())
            .map_err(|e| KernelError::new("BUILTINS_PIN_ERROR", format!("{:?}", e.into_outcome())))
    }

    pub fn check_quot_decl(
        &mut self,
        name: NameId,
        kind: crate::types::QuotKind,
        label: &str,
    ) -> Result<(), KernelError> {
        let d_entry = self.c.p.get(name.0).ok_or_else(|| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("`{label}` missing from scoped program"),
            )
        })?;
        let (_, env) = self.c.fresh(d_entry);
        let ty_v = self.c.eval(d_entry.ty, env).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("`{label}` type eval failed: {:?}", e.into_outcome()),
            )
        })?;
        self.c.quotient(d_entry, kind, ty_v).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("`{label}` failed pin check: {:?}", e.into_outcome()),
            )
        })
    }

    pub fn enable_nat_op(&mut self, name: NameId, op: NatOp) {
        self.c.prim.insert_op(name.0, op);
    }

    pub fn clear_heap(&mut self) {
        self.c.h.clear();
    }

    #[inline]
    pub fn level_one(&mut self) -> U {
        self.c.h.levels.succ(0)
    }

    #[inline]
    pub fn mk_sort(&mut self, u: U) -> AuditVal {
        AuditVal(self.c.v(Val::Sort(u)))
    }

    #[inline]
    pub fn mk_const(&mut self, name: NameId, levels: &[U]) -> AuditVal {
        let us = if levels.is_empty() {
            0
        } else {
            self.c.h.levels.lists.intern(levels)
        };
        AuditVal(self.c.v(Val::Const(name.0, us)))
    }

    #[inline]
    pub fn mk_app(&mut self, f: AuditVal, a: AuditVal) -> AuditVal {
        AuditVal(self.c.app(f.0, a.0))
    }

    #[inline]
    pub fn mk_proj(&mut self, struct_n: NameId, idx: u32, obj: AuditVal) -> AuditVal {
        AuditVal(self.c.v(Val::Proj(struct_n.0, idx, obj.0)))
    }

    #[inline]
    pub fn mk_nat_u64(&mut self, k: u64) -> AuditVal {
        AuditVal(self.c.v(Val::Small(k)))
    }

    #[inline]
    pub fn push_local(&mut self, ty: AuditVal) -> AuditVal {
        let tok = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        AuditVal(self.c.v(Val::Local(ABS | tok, ty.0)))
    }

    #[inline]
    pub fn mk_pi(&mut self, local_v: AuditVal, body: AuditVal) -> AuditVal {
        AuditVal(self.c.abstract_pi(local_v.0, body.0))
    }

    #[inline]
    pub fn mk_lam(&mut self, local_v: AuditVal, body: AuditVal) -> AuditVal {
        AuditVal(self.c.abstract_lam(local_v.0, body.0))
    }

    #[inline]
    pub fn expect_forall(&self, ty: AuditVal) -> Option<(AuditVal, AuditScope)> {
        if let Val::Pi(d, s) = self.c.node(ty.0) {
            Some((AuditVal(d), AuditScope(s)))
        } else {
            None
        }
    }

    #[inline]
    pub fn inst(&mut self, scope: AuditScope, arg: AuditVal) -> Result<AuditVal, KernelError> {
        self.c.inst(scope.0, arg.0).map(AuditVal).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("instantiation failed: {:?}", e.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn eval_expr(&mut self, clean_expr: ExprId) -> Result<AuditVal, KernelError> {
        let &src_e = self.expr_map.get(&clean_expr.0).ok_or_else(|| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                "built-in expression missing from scoped program",
            )
        })?;
        self.c.eval(src_e, 0).map(AuditVal).map_err(|err| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("expr eval failed: {:?}", err.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn whnf(&mut self, v: AuditVal) -> Result<AuditVal, KernelError> {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.whnf(v.0).map(AuditVal).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("whnf failed: {:?}", e.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn infer_type(&mut self, v: AuditVal) -> Result<AuditVal, KernelError> {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.known_type(v.0).map(AuditVal).map_err(|e| {
            KernelError::new(
                "BUILTINS_PIN_ERROR",
                format!("infer_type failed: {:?}", e.into_outcome()),
            )
        })
    }

    #[inline]
    pub fn is_prop_type(&mut self, ty: AuditVal) -> bool {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.prop(ty.0).unwrap_or(false)
    }

    #[inline]
    pub fn def_eq_ok(&mut self, lhs: AuditVal, rhs: AuditVal) -> bool {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = u64::MAX;
        self.c.in_speculate = false;
        self.c.eq(lhs.0, rhs.0).unwrap_or(false)
    }

    #[inline]
    pub fn unwrap_spine(&self, v: AuditVal, out: &mut Vec<AuditVal>) -> AuditVal {
        out.clear();
        if let Val::App(f, ..) = self.c.node(v.0) {
            out.extend(self.c.slice(v.0).iter().copied().map(AuditVal));
            AuditVal(f)
        } else {
            v
        }
    }

    #[inline]
    pub fn head_const_name(&self, v: AuditVal) -> Option<NameId> {
        if let Val::Const(n, _) = self.c.node(v.0) {
            Some(NameId(n))
        } else {
            None
        }
    }

    #[inline]
    pub fn head_const_no_levels(&self, v: AuditVal) -> Option<NameId> {
        if let Val::Const(n, 0) = self.c.node(v.0) {
            Some(NameId(n))
        } else {
            None
        }
    }
}
