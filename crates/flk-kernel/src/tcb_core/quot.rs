//! Quotient primitive validation (`Quot`, `Quot.mk`, `Quot.lift`, `Quot.ind`)
//! directly in the unified `Val` domain.

use crate::source::{DeclEntry, DeclKind, Name};
use crate::types::QuotKind;
use crate::{Check, V2Error, Val, R, V};

impl Check<'_> {
    fn quotient_name(&self, path: &[&str], label: &str, expected_kind: QuotKind) -> R<Name> {
        let Some(n) = self.p.lookup_path(path) else {
            return Err(V2Error::invalid("MISSING_QUOT", format!("missing {label}")));
        };
        let d = self.decl(n)?;
        if !matches!(d.kind, DeclKind::Quot(k) if k == expected_kind) {
            return Err(V2Error::invalid(
                "BAD_QUOT_DECL",
                format!("wrong {label} declaration"),
            ));
        }
        Ok(n)
    }

    pub(crate) fn quotient_eq(&mut self) -> R<Name> {
        let Some(eq) = self.p.lookup_path(&["Eq"]) else {
            return Err(V2Error::invalid("QUOT_MISSING_EQ", "quotients require Eq"));
        };
        let d = self
            .decl(eq)
            .map_err(|_| V2Error::invalid("QUOT_MISSING_EQ", "quotients require Eq"))?;
        let Some(ind) = self.p.ind(eq) else {
            return Err(V2Error::invalid("BAD_EQ", "Eq is not inductive"));
        };
        if self.p.decl_lists.get(d.params).len() != 1 || ind.ctors.len() != 1 {
            return Err(V2Error::invalid("BAD_EQ", "wrong Eq shape"));
        }
        let (us, env) = self.fresh(*d);
        let alpha = self.v(Val::Sort(self.h.levels.lists.get(us)[0]));
        let a = self.try_local(alpha)?;
        let x = self.try_local(a)?;
        let y = self.try_local(a)?;
        let prop = self.v(Val::Sort(0));
        let expected = self.pis(&[a, x, y], prop);
        let ty = self.eval(d.ty, env)?;
        if !self.same_syntax(expected, ty)? {
            return Err(V2Error::invalid("BAD_EQ", "wrong Eq type"));
        }
        let refl = self.const_type(ind.ctors[0], us)?;
        let c = self.v(Val::Const(eq, us));
        let r = self.apps(c, &[a, x, x]);
        let expected_refl = self.pis(&[a, x], r);
        if !self.same_syntax(expected_refl, refl)? {
            return Err(V2Error::invalid("BAD_EQ", "wrong Eq constructor"));
        }
        Ok(eq)
    }

    pub(crate) fn quotient(&mut self, d: DeclEntry, kind: QuotKind, ty: V) -> R<()> {
        let (path, label): (&[&str], &str) = match kind {
            QuotKind::Type => (&["Quot"], "Quot"),
            QuotKind::Ctor => (&["Quot", "mk"], "Quot.mk"),
            QuotKind::Lift => (&["Quot", "lift"], "Quot.lift"),
            QuotKind::Ind => (&["Quot", "ind"], "Quot.ind"),
        };
        if self.p.lookup_path(path) != Some(d.name) {
            return Err(V2Error::invalid(
                "BAD_QUOT_NAME",
                format!("unexpected quotient primitive for {label}"),
            ));
        }
        let ps = self.p.decl_lists.get(d.params);
        let expected_params = if kind == QuotKind::Lift { 2 } else { 1 };
        if ps.len() != expected_params {
            return Err(V2Error::invalid(
                "BAD_QUOT_PARAMS",
                format!("wrong number of universe parameters for {label}"),
            ));
        }
        let u = self.h.levels.param(ps[0]);
        let su = self.v(Val::Sort(u));
        let a = self.try_local(su)?;
        let x = self.try_local(a)?;
        let y = self.try_local(a)?;
        let prop = self.v(Val::Sort(0));
        let rel = self.pis(&[x, y], prop);
        let r = self.try_local(rel)?;

        let expected = match kind {
            QuotKind::Type => {
                self.quotient_eq()?;
                let ret_sort = if self.p.v320 {
                    let one = self.h.levels.succ(0);
                    let m = self.h.levels.max(one, u);
                    self.v(Val::Sort(m))
                } else {
                    su
                };
                self.pis(&[a, r], ret_sort)
            }
            QuotKind::Ctor => {
                let q = self.quotient_name(&["Quot"], "Quot", QuotKind::Type)?;
                let us = self.h.levels.lists.intern(&[u]);
                let c = self.v(Val::Const(q, us));
                let cls = self.apps(c, &[a, r]);
                self.pis(&[a, r, x], cls)
            }
            QuotKind::Lift => {
                let q = self.quotient_name(&["Quot"], "Quot", QuotKind::Type)?;
                let us = self.h.levels.lists.intern(&[u]);
                let c = self.v(Val::Const(q, us));
                let cls = self.apps(c, &[a, r]);
                let obj = self.try_local(cls)?;
                let eq = self.quotient_eq()?;
                let v = self.h.levels.param(ps[1]);
                let vs = self.h.levels.lists.intern(&[v]);
                let sv = self.v(Val::Sort(v));
                let b = self.try_local(sv)?;
                let arr = self.abstract_pi(x, b);
                let f = self.try_local(arr)?;
                let fx = self.app(f, x);
                let fy = self.app(f, y);
                let e = self.v(Val::Const(eq, vs));
                let same = self.apps(e, &[b, fx, fy]);
                let related = self.apps(r, &[x, y]);
                let proof = self.try_local(related)?;
                let respects = self.pis(&[x, y, proof], same);
                let h = self.try_local(respects)?;
                self.pis(&[a, r, b, f, h, obj], b)
            }
            QuotKind::Ind => {
                let q = self.quotient_name(&["Quot"], "Quot", QuotKind::Type)?;
                let mk = self.quotient_name(&["Quot", "mk"], "Quot.mk", QuotKind::Ctor)?;
                let us = self.h.levels.lists.intern(&[u]);
                let c = self.v(Val::Const(q, us));
                let cls = self.apps(c, &[a, r]);
                let obj = self.try_local(cls)?;
                let ctor = self.v(Val::Const(mk, us));
                let image = self.apps(ctor, &[a, r, x]);
                let pred = self.abstract_pi(obj, prop);
                let b = self.try_local(pred)?;
                let holds = self.app(b, image);
                let all = self.abstract_pi(x, holds);
                let h = self.try_local(all)?;
                let result = self.app(b, obj);
                self.pis(&[a, r, b, h, obj], result)
            }
        };

        if !self.same_syntax(expected, ty)? {
            return Err(V2Error::invalid(
                "BAD_QUOT_TYPE",
                format!("wrong type of {label}"),
            ));
        }
        Ok(())
    }
}
