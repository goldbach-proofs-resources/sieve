//! Issue #422: Comprehensive end-to-end verification suite for Lean `v4.38.0-rc1`
//! (`lean4export 3.2.0` + `lean4#14977` kernel logic renovation: `#16595`, `#16917`,
//! `#15023`, `#15198`, `#15103`, `#15371`–`#15374`, `#16896`).
//!
//! Every case is cross-checked across BOTH `DirectProgram` and `GlobalArena`
//! pipelines and across `-j 1` and `-j 4` (and also runs under `--features force-iter`).

use sieve::builtins_pin::{verify_builtins, verify_builtins_direct};
use sieve::kernel::decl::CheckConfig;
use sieve::kernel::{check_arena_v2, check_direct_program, CheckPolicy};
use sieve::parse::ndjson::{parse_ndjson, parse_ndjson_direct};
use sieve::snapshot::{save_snapshot_file, SnapshotSaveOptions};
use sieve::types::{KernelError, KernelOutcome};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;

struct ExportState {
    v320: bool,
    out: String,
    next_in: u32,
    next_il: u32,
    next_ie: u32,
    names: HashMap<(u32, String), u32>,
}

/// Minimal deterministic `lean4export` NDJSON builder supporting both `3.1.0` and `3.2.0`.
struct ExportBuilder(RefCell<ExportState>);

#[derive(Clone, Copy, Default)]
struct IndFlags {
    is_rec: bool,
    is_unsafe: bool,
    is_reflexive: bool,
    is_impredicative: bool,
    is_k: bool,
    has_projections: bool,
    has_eta: bool,
    has_large_elim: bool,
}

struct IndTypeSpec {
    name: u32,
    lparams: Vec<u32>,
    ty: u32,
    num_params: u32,
    num_indices: u32,
    all: Vec<u32>,
    ctors: Vec<u32>,
    num_nested: u32,
    flags: IndFlags,
}

struct CtorSpec {
    name: u32,
    lparams: Vec<u32>,
    ty: u32,
    induct: u32,
    cidx: u32,
    num_params: u32,
    num_fields: u32,
}

struct RecRuleSpec {
    ctor: u32,
    nfields: u32,
    rhs: u32,
}

struct RecSpec {
    name: u32,
    lparams: Vec<u32>,
    ty: u32,
    all: Vec<u32>,
    num_params: u32,
    num_indices: u32,
    num_motives: u32,
    num_minors: u32,
    rules: Vec<RecRuleSpec>,
    k: bool,
}

impl ExportBuilder {
    fn new(v320: bool) -> Self {
        let ver = if v320 { "3.2.0" } else { "3.1.0" };
        let out = format!(
            "{{\"meta\":{{\"exporter\":{{\"name\":\"lean4export\",\"version\":\"{ver}\"}},\"format\":{{\"version\":\"{ver}\"}}}}}}\n"
        );
        Self(RefCell::new(ExportState {
            v320,
            out,
            next_in: 1,
            next_il: 1,
            next_ie: 0,
            names: HashMap::new(),
        }))
    }

    fn finish(self) -> String {
        self.0.into_inner().out
    }

    fn v320(&self) -> bool {
        self.0.borrow().v320
    }

    fn raw_line(&self, line: &str) {
        let mut st = self.0.borrow_mut();
        st.out.push_str(line);
        st.out.push('\n');
    }

    fn name_part(&self, pre: u32, s: &str) -> u32 {
        let mut st = self.0.borrow_mut();
        let key = (pre, s.to_string());
        if let Some(&id) = st.names.get(&key) {
            return id;
        }
        let id = st.next_in;
        st.next_in += 1;
        let _ = writeln!(
            st.out,
            "{{\"in\":{id},\"str\":{{\"pre\":{pre},\"str\":\"{s}\"}}}}"
        );
        st.names.insert(key, id);
        id
    }

    fn name(&self, path: &[&str]) -> u32 {
        let mut pre = 0u32;
        for &part in path {
            pre = self.name_part(pre, part);
        }
        pre
    }

    fn l_succ(&self, inner: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"succ\":{inner}}}");
        id
    }

    fn l_max(&self, a: u32, b: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"max\":[{a},{b}]}}");
        id
    }

    fn l_imax(&self, a: u32, b: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"imax\":[{a},{b}]}}");
        id
    }

    fn l_param(&self, name_id: u32) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_il;
        st.next_il += 1;
        let _ = writeln!(st.out, "{{\"il\":{id},\"param\":{name_id}}}");
        id
    }

    fn alloc_e(&self) -> u32 {
        let mut st = self.0.borrow_mut();
        let id = st.next_ie;
        st.next_ie += 1;
        id
    }

    fn bvar(&self, idx: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(self.0.borrow_mut().out, "{{\"ie\":{id},\"bvar\":{idx}}}");
        id
    }

    fn sort(&self, l: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(self.0.borrow_mut().out, "{{\"ie\":{id},\"sort\":{l}}}");
        id
    }

    fn cnst(&self, name_id: u32, us: &[u32]) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"const\":{{\"name\":{name_id},\"us\":{}}}}}",
            fmt_u32_list(us)
        );
        id
    }

    fn app(&self, f: u32, a: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"app\":{{\"fn\":{f},\"arg\":{a}}}}}"
        );
        id
    }

    fn apps(&self, mut f: u32, args: &[u32]) -> u32 {
        for &a in args {
            f = self.app(f, a);
        }
        f
    }

    fn forall(&self, dom: u32, body: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"forallE\":{{\"name\":0,\"type\":{dom},\"body\":{body},\"binderInfo\":\"default\"}}}}"
        );
        id
    }

    fn pis(&self, doms: &[u32], mut body: u32) -> u32 {
        for &d in doms.iter().rev() {
            body = self.forall(d, body);
        }
        body
    }

    fn lam(&self, dom: u32, body: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"lam\":{{\"name\":0,\"type\":{dom},\"body\":{body},\"binderInfo\":\"default\"}}}}"
        );
        id
    }

    fn lams(&self, doms: &[u32], mut body: u32) -> u32 {
        for &d in doms.iter().rev() {
            body = self.lam(d, body);
        }
        body
    }

    fn proj(&self, ty_name: u32, idx: u32, struct_e: u32) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"proj\":{{\"typeName\":{ty_name},\"idx\":{idx},\"struct\":{struct_e}}}}}"
        );
        id
    }

    fn nat_val(&self, dec: &str) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"natVal\":\"{dec}\"}}"
        );
        id
    }

    fn str_val(&self, raw_json_str: &str) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"strVal\":\"{raw_json_str}\"}}"
        );
        id
    }

    fn byte_array_val_raw(&self, raw_json_token: &str) -> u32 {
        let id = self.alloc_e();
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"ie\":{id},\"byteArrayVal\":{raw_json_token}}}"
        );
        id
    }

    fn byte_array_val(&self, bytes: &[u8]) -> u32 {
        let mut hex = String::with_capacity(bytes.len() * 2 + 2);
        hex.push('"');
        for &b in bytes {
            let _ = write!(hex, "{b:02x}");
        }
        hex.push('"');
        self.byte_array_val_raw(&hex)
    }

    fn add_axiom(&self, name: u32, lparams: &[u32], ty: u32) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"axiom\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"isUnsafe\":false}}}}",
            fmt_u32_list(lparams)
        );
    }

    fn add_def(&self, name: u32, lparams: &[u32], ty: u32, value: u32, hint: &str) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"def\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"value\":{value},\"hints\":{hint},\"safety\":\"safe\",\"all\":[{name}]}}}}",
            fmt_u32_list(lparams)
        );
    }

    fn add_thm(&self, name: u32, lparams: &[u32], ty: u32, value: u32) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"thm\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"value\":{value},\"all\":[{name}]}}}}",
            fmt_u32_list(lparams)
        );
    }

    fn add_quot(&self, name: u32, lparams: &[u32], ty: u32, kind: &str) {
        let _ = writeln!(
            self.0.borrow_mut().out,
            "{{\"quot\":{{\"name\":{name},\"levelParams\":{},\"type\":{ty},\"kind\":\"{kind}\"}}}}",
            fmt_u32_list(lparams)
        );
    }

    fn add_inductive(&self, types: &[IndTypeSpec], ctors: &[CtorSpec], recs: &[RecSpec]) {
        let v320 = self.v320();
        let mut s = String::from("{\"inductive\":{\"types\":[");
        for (i, t) in types.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            if v320 {
                let _ = write!(
                    s,
                    "{{\"name\":{},\"levelParams\":{},\"type\":{},\"numParams\":{},\"numIndices\":{},\"all\":{},\"ctors\":{},\"numNested\":{},\"isRec\":{},\"isUnsafe\":{},\"isImpredicative\":{},\"isK\":{},\"hasProjections\":{},\"hasEta\":{},\"hasLargeElim\":{}}}",
                    t.name,
                    fmt_u32_list(&t.lparams),
                    t.ty,
                    t.num_params,
                    t.num_indices,
                    fmt_u32_list(&t.all),
                    fmt_u32_list(&t.ctors),
                    t.num_nested,
                    t.flags.is_rec,
                    t.flags.is_unsafe,
                    t.flags.is_impredicative,
                    t.flags.is_k,
                    t.flags.has_projections,
                    t.flags.has_eta,
                    t.flags.has_large_elim
                );
            } else {
                let _ = write!(
                    s,
                    "{{\"name\":{},\"levelParams\":{},\"type\":{},\"numParams\":{},\"numIndices\":{},\"all\":{},\"ctors\":{},\"numNested\":{},\"isRec\":{},\"isUnsafe\":{},\"isReflexive\":{}}}",
                    t.name,
                    fmt_u32_list(&t.lparams),
                    t.ty,
                    t.num_params,
                    t.num_indices,
                    fmt_u32_list(&t.all),
                    fmt_u32_list(&t.ctors),
                    t.num_nested,
                    t.flags.is_rec,
                    t.flags.is_unsafe,
                    t.flags.is_reflexive
                );
            }
        }
        s.push_str("],\"ctors\":[");
        for (i, c) in ctors.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\":{},\"levelParams\":{},\"type\":{},\"induct\":{},\"cidx\":{},\"numParams\":{},\"numFields\":{},\"isUnsafe\":false}}",
                c.name,
                fmt_u32_list(&c.lparams),
                c.ty,
                c.induct,
                c.cidx,
                c.num_params,
                c.num_fields
            );
        }
        s.push_str("],\"recs\":[");
        for (i, r) in recs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"name\":{},\"levelParams\":{},\"type\":{},\"all\":{},\"numParams\":{},\"numIndices\":{},\"numMotives\":{},\"numMinors\":{},\"rules\":[",
                r.name,
                fmt_u32_list(&r.lparams),
                r.ty,
                fmt_u32_list(&r.all),
                r.num_params,
                r.num_indices,
                r.num_motives,
                r.num_minors
            );
            for (j, rule) in r.rules.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                let _ = write!(
                    s,
                    "{{\"ctor\":{},\"nfields\":{},\"rhs\":{}}}",
                    rule.ctor, rule.nfields, rule.rhs
                );
            }
            let _ = write!(s, "],\"k\":{},\"isUnsafe\":false}}", r.k);
        }
        s.push_str("]}}");
        self.raw_line(&s);
    }

    /// Standard `Eq.{u}` with K-like large elimination.
    fn add_eq(&self) -> (u32, u32, u32) {
        let eq = self.name(&["Eq"]);
        let refl = self.name(&["Eq", "refl"]);
        let rec = self.name(&["Eq", "rec"]);
        let u = self.name(&["u"]);
        let v = self.name(&["v"]);
        let lu = self.l_param(u);
        let lv = self.l_param(v);
        let su = self.sort(lu);
        let sv = self.sort(lv);
        let prop = self.sort(0);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);

        // Eq : (α : Sort u) -> (a : α) -> (b : α) -> Prop
        let eq_ty = self.pis(&[su, b0, b1], prop);
        let eq_c = self.cnst(eq, &[lu]);
        // Eq.refl : (α : Sort u) -> (a : α) -> Eq α a a
        let eq_aa = self.apps(eq_c, &[b1, b0, b0]);
        let refl_ty = self.pis(&[su, b0], eq_aa);
        // Eq.rec.{v, u} : (α : Sort u) -> (a : α) -> (motive : (x : α) -> Eq α a x -> Sort v)
        //   -> (m : motive a (Eq.refl α a)) -> (b : α) -> (h : Eq α a b) -> motive b h
        let eq_ax = self.apps(eq_c, &[b2, b1, b0]);
        let motive_ty = self.pis(&[b1, eq_ax], sv);
        let refl_c = self.cnst(refl, &[lu]);
        let refl_aa = self.apps(refl_c, &[b2, b1]);
        let m_ty = self.apps(b0, &[b1, refl_aa]);
        let eq_ab = self.apps(eq_c, &[b4, b3, b0]);
        let ret = self.apps(b3, &[b1, b0]);
        let rec_ty = self.pis(&[su, b0, motive_ty, m_ty, b3, eq_ab], ret);
        let rhs = self.lams(&[su, b0, motive_ty, m_ty], b0);

        self.add_inductive(
            &[IndTypeSpec {
                name: eq,
                lparams: vec![u],
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: vec![eq],
                ctors: vec![refl],
                num_nested: 0,
                flags: IndFlags {
                    is_k: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: refl,
                lparams: vec![u],
                ty: refl_ty,
                induct: eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
            }],
            &[RecSpec {
                name: rec,
                lparams: vec![v, u],
                ty: rec_ty,
                all: vec![eq],
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: refl,
                    nfields: 0,
                    rhs,
                }],
                k: true,
            }],
        );
        (eq, refl, rec)
    }

    /// Standard `True : Prop` (0 fields, `isK`, `hasProjections`, `hasEta`, `hasLargeElim`).
    fn add_true(&self) -> (u32, u32, u32) {
        let t = self.name(&["True"]);
        let intro = self.name(&["True", "intro"]);
        let rec = self.name(&["True", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let prop = self.sort(0);
        let su = self.sort(lu);
        let t_c = self.cnst(t, &[]);
        let intro_c = self.cnst(intro, &[]);
        let b0 = self.bvar(0);
        let b2 = self.bvar(2);
        let motive_ty = self.forall(t_c, su);
        let m_ty = self.app(b0, intro_c);
        let ret = self.app(b2, b0);
        let rec_ty = self.pis(&[motive_ty, m_ty, t_c], ret);
        let rhs = self.lams(&[motive_ty, m_ty], b0);
        self.add_inductive(
            &[IndTypeSpec {
                name: t,
                lparams: vec![],
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: vec![t],
                ctors: vec![intro],
                num_nested: 0,
                flags: IndFlags {
                    is_k: true,
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: intro,
                lparams: vec![],
                ty: t_c,
                induct: t,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            }],
            &[RecSpec {
                name: rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![t],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: intro,
                    nfields: 0,
                    rhs,
                }],
                k: true,
            }],
        );
        (t, intro, rec)
    }

    /// Standard `PUnit.{u} : Sort u` (or `Unit : Type 0` via `add_unit`).
    fn add_punit(&self) -> (u32, u32, u32) {
        let pu = self.name(&["PUnit"]);
        let unit = self.name(&["PUnit", "unit"]);
        let rec = self.name(&["PUnit", "rec"]);
        let u = self.name(&["u"]);
        let v = self.name(&["v"]);
        let lu = self.l_param(u);
        let lv = self.l_param(v);
        let su = self.sort(lu);
        let sv = self.sort(lv);
        let pu_c = self.cnst(pu, &[lu]);
        let unit_c = self.cnst(unit, &[lu]);
        let b0 = self.bvar(0);
        let b2 = self.bvar(2);
        let motive_ty = self.forall(pu_c, sv);
        let m_ty = self.app(b0, unit_c);
        let ret = self.app(b2, b0);
        let rec_ty = self.pis(&[motive_ty, m_ty, pu_c], ret);
        let rhs = self.lams(&[motive_ty, m_ty], b0);
        self.add_inductive(
            &[IndTypeSpec {
                name: pu,
                lparams: vec![u],
                ty: su,
                num_params: 0,
                num_indices: 0,
                all: vec![pu],
                ctors: vec![unit],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: unit,
                lparams: vec![u],
                ty: pu_c,
                induct: pu,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            }],
            &[RecSpec {
                name: rec,
                lparams: vec![v, u],
                ty: rec_ty,
                all: vec![pu],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: unit,
                    nfields: 0,
                    rhs,
                }],
                k: false,
            }],
        );
        (pu, unit, rec)
    }

    fn add_unit_type(&self, name_str: &str, flags: IndFlags) -> (u32, u32, u32) {
        let v320 = self.v320();
        let nm = self.name(&[name_str]);
        let mk = self.name(&[name_str, "mk"]);
        let rec = self.name(&[name_str, "rec"]);
        let l1 = self.l_succ(0);
        let type0 = self.sort(l1);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let su = self.sort(lu);
        let nm_c = self.cnst(nm, &[]);
        let mk_c = self.cnst(mk, &[]);
        let b0 = self.bvar(0);
        let b2 = self.bvar(2);
        let large = !v320 || flags.has_large_elim;
        let elim_sort = if large { su } else { self.sort(0) };
        let motive_ty = self.forall(nm_c, elim_sort);
        let m_ty = self.app(b0, mk_c);
        let ret = self.app(b2, b0);
        let rec_ty = self.pis(&[motive_ty, m_ty, nm_c], ret);
        let rhs = self.lams(&[motive_ty, m_ty], b0);
        let rules = if v320 && !flags.has_large_elim {
            vec![]
        } else {
            vec![RecRuleSpec {
                ctor: mk,
                nfields: 0,
                rhs,
            }]
        };
        let rec_lparams = if large { vec![u] } else { vec![] };
        self.add_inductive(
            &[IndTypeSpec {
                name: nm,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![nm],
                ctors: vec![mk],
                num_nested: 0,
                flags,
            }],
            &[CtorSpec {
                name: mk,
                lparams: vec![],
                ty: nm_c,
                induct: nm,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            }],
            &[RecSpec {
                name: rec,
                lparams: rec_lparams,
                ty: rec_ty,
                all: vec![nm],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules,
                k: flags.is_k,
            }],
        );
        (nm, mk, rec)
    }

    fn add_bool(&self) -> (u32, u32, u32, u32) {
        let bool_n = self.name(&["Bool"]);
        let bfalse = self.name(&["Bool", "false"]);
        let btrue = self.name(&["Bool", "true"]);
        let rec = self.name(&["Bool", "rec"]);
        let l1 = self.l_succ(0);
        let type0 = self.sort(l1);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let su = self.sort(lu);
        let bc = self.cnst(bool_n, &[]);
        let fc = self.cnst(bfalse, &[]);
        let tc = self.cnst(btrue, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b3 = self.bvar(3);
        let motive_ty = self.forall(bc, su);
        let mf_ty = self.app(b0, fc);
        let mt_ty = self.app(b1, tc);
        let ret = self.app(b3, b0);
        let rec_ty = self.pis(&[motive_ty, mf_ty, mt_ty, bc], ret);
        let rhs_f = self.lams(&[motive_ty, mf_ty, mt_ty], b1);
        let rhs_t = self.lams(&[motive_ty, mf_ty, mt_ty], b0);
        self.add_inductive(
            &[IndTypeSpec {
                name: bool_n,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![bool_n],
                ctors: vec![bfalse, btrue],
                num_nested: 0,
                flags: IndFlags {
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: bfalse,
                    lparams: vec![],
                    ty: bc,
                    induct: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                },
                CtorSpec {
                    name: btrue,
                    lparams: vec![],
                    ty: bc,
                    induct: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                },
            ],
            &[RecSpec {
                name: rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![bool_n],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: bfalse,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                    RecRuleSpec {
                        ctor: btrue,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                ],
                k: false,
            }],
        );
        (bool_n, bfalse, btrue, rec)
    }

    fn add_nat(&self) -> (u32, u32, u32, u32) {
        let nat = self.name(&["Nat"]);
        let zero = self.name(&["Nat", "zero"]);
        let succ = self.name(&["Nat", "succ"]);
        let rec = self.name(&["Nat", "rec"]);
        let l1 = self.l_succ(0);
        let type0 = self.sort(l1);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let su = self.sort(lu);
        let nc = self.cnst(nat, &[]);
        let zc = self.cnst(zero, &[]);
        let sc = self.cnst(succ, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let succ_ty = self.forall(nc, nc);
        let motive_ty = self.forall(nc, su);
        let mz_ty = self.app(b0, zc);
        // ms : (n : Nat) -> motive n -> motive (succ n)
        let mn = self.app(b2, b0);
        let sn = self.app(sc, b1);
        let msn = self.app(b3, sn);
        let ms_ty = self.pis(&[nc, mn], msn);
        let ret = self.app(b3, b0);
        let rec_ty = self.pis(&[motive_ty, mz_ty, ms_ty, nc], ret);
        let rhs_z = self.lams(&[motive_ty, mz_ty, ms_ty], b1);
        // rhs_s = fun m mz ms n => ms n (Nat.rec m mz ms n)
        let rec_c = self.cnst(rec, &[lu]);
        let ih = self.apps(rec_c, &[b3, b2, b1, b0]);
        let body_s = self.apps(b1, &[b0, ih]);
        let rhs_s = self.lams(&[motive_ty, mz_ty, ms_ty, nc], body_s);
        self.add_inductive(
            &[IndTypeSpec {
                name: nat,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![nat],
                ctors: vec![zero, succ],
                num_nested: 0,
                flags: IndFlags {
                    is_rec: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: zero,
                    lparams: vec![],
                    ty: nc,
                    induct: nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                },
                CtorSpec {
                    name: succ,
                    lparams: vec![],
                    ty: succ_ty,
                    induct: nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                },
            ],
            &[RecSpec {
                name: rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![nat],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: zero,
                        nfields: 0,
                        rhs: rhs_z,
                    },
                    RecRuleSpec {
                        ctor: succ,
                        nfields: 1,
                        rhs: rhs_s,
                    },
                ],
                k: false,
            }],
        );
        (nat, zero, succ, rec)
    }

    fn add_and(&self, name_str: &str, flags: IndFlags) -> (u32, u32, u32) {
        let v320 = self.v320();
        let nm = self.name(&[name_str]);
        let intro = self.name(&[name_str, "intro"]);
        let rec = self.name(&[name_str, "rec"]);
        let prop = self.sort(0);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let su = self.sort(lu);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);
        let nm_c = self.cnst(nm, &[]);
        let intro_c = self.cnst(intro, &[]);
        let ty = self.pis(&[prop, prop], prop);
        let nm_ab = self.apps(nm_c, &[b3, b2]);
        let intro_ty = self.pis(&[prop, prop, b1, b1], nm_ab);
        let large = !v320 || flags.has_large_elim;
        let elim_sort = if large { su } else { prop };
        let nm_ab_m = self.apps(nm_c, &[b1, b0]);
        let motive_ty = self.forall(nm_ab_m, elim_sort);
        // minor : (left : a) -> (right : b) -> motive (intro a b left right)
        let intro_lr = self.apps(intro_c, &[b4, b3, b1, b0]);
        let minor_ret = self.app(b2, intro_lr);
        let minor_ty = self.pis(&[b2, b2], minor_ret);
        let nm_ab_t = self.apps(nm_c, &[b3, b2]);
        let rec_ret = self.app(b2, b0);
        let rec_ty = self.pis(&[prop, prop, motive_ty, minor_ty, nm_ab_t], rec_ret);
        let rhs_body = self.apps(b2, &[b1, b0]);
        let rhs = self.lams(&[prop, prop, motive_ty, minor_ty, b3, b3], rhs_body);
        let rules = if v320 && !flags.has_large_elim {
            vec![]
        } else {
            vec![RecRuleSpec {
                ctor: intro,
                nfields: 2,
                rhs,
            }]
        };
        let rec_lparams = if large { vec![u] } else { vec![] };
        let _ = b5;
        self.add_inductive(
            &[IndTypeSpec {
                name: nm,
                lparams: vec![],
                ty,
                num_params: 2,
                num_indices: 0,
                all: vec![nm],
                ctors: vec![intro],
                num_nested: 0,
                flags,
            }],
            &[CtorSpec {
                name: intro,
                lparams: vec![],
                ty: intro_ty,
                induct: nm,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
            }],
            &[RecSpec {
                name: rec,
                lparams: rec_lparams,
                ty: rec_ty,
                all: vec![nm],
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules,
                k: flags.is_k,
            }],
        );
        (nm, intro, rec)
    }

    fn add_prod(&self, name_str: &str, flags: IndFlags) -> (u32, u32, u32) {
        let v320 = self.v320();
        let nm = self.name(&[name_str]);
        let mk = self.name(&[name_str, "mk"]);
        let rec = self.name(&[name_str, "rec"]);
        let l1 = self.l_succ(0);
        let type0 = self.sort(l1);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let su = self.sort(lu);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let nm_c = self.cnst(nm, &[]);
        let mk_c = self.cnst(mk, &[]);
        let ty = self.pis(&[type0, type0], type0);
        let nm_ab = self.apps(nm_c, &[b3, b2]);
        let mk_ty = self.pis(&[type0, type0, b1, b1], nm_ab);
        let large = !v320 || flags.has_large_elim;
        let elim_sort = if large { su } else { self.sort(0) };
        let nm_ab_m = self.apps(nm_c, &[b1, b0]);
        let motive_ty = self.forall(nm_ab_m, elim_sort);
        let mk_ab = self.apps(mk_c, &[b4, b3, b1, b0]);
        let minor_ret = self.app(b2, mk_ab);
        let minor_ty = self.pis(&[b2, b2], minor_ret);
        let nm_ab_t = self.apps(nm_c, &[b3, b2]);
        let rec_ret = self.app(b2, b0);
        let rec_ty = self.pis(&[type0, type0, motive_ty, minor_ty, nm_ab_t], rec_ret);
        let rhs_body = self.apps(b2, &[b1, b0]);
        let rhs = self.lams(&[type0, type0, motive_ty, minor_ty, b3, b3], rhs_body);
        let rules = if v320 && !flags.has_large_elim {
            vec![]
        } else {
            vec![RecRuleSpec {
                ctor: mk,
                nfields: 2,
                rhs,
            }]
        };
        let rec_lparams = if large { vec![u] } else { vec![] };
        self.add_inductive(
            &[IndTypeSpec {
                name: nm,
                lparams: vec![],
                ty,
                num_params: 2,
                num_indices: 0,
                all: vec![nm],
                ctors: vec![mk],
                num_nested: 0,
                flags,
            }],
            &[CtorSpec {
                name: mk,
                lparams: vec![],
                ty: mk_ty,
                induct: nm,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
            }],
            &[RecSpec {
                name: rec,
                lparams: rec_lparams,
                ty: rec_ty,
                all: vec![nm],
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules,
                k: flags.is_k,
            }],
        );
        (nm, mk, rec)
    }

    /// Add `List.{u}`, `Array.{u}`, canonical `Fin`/`BitVec`/`UInt8`/`UInt8.ofNat`,
    /// `ByteArray`, `ByteArray.{size,getAsNat!}`, `ByteArray.IsValidUTF8`, `String`.
    fn add_byte_array_and_string_prelude(&self) -> ByteArrayPrelude {
        self.add_byte_array_and_string_prelude_with(false, false, false)
    }

    fn add_byte_array_and_string_prelude_with(
        &self,
        forged_size: bool,
        forged_get: bool,
        forged_u8_of_nat: bool,
    ) -> ByteArrayPrelude {
        self.add_byte_array_and_string_prelude_opts(
            forged_size,
            forged_get,
            forged_u8_of_nat,
            false,
        )
    }

    fn add_byte_array_and_string_prelude_opts(
        &self,
        forged_size: bool,
        forged_get: bool,
        forged_u8_of_nat: bool,
        defer_u8_of_nat_after_get: bool,
    ) -> ByteArrayPrelude {
        let (eq, refl, eq_rec) = self.add_eq();
        let (tr, tr_intro, _) = self.add_true();
        let (bool_n, bf, bt, brec) = self.add_bool();
        let (nat, zero, succ, nat_rec) = self.add_nat();
        let u = self.name(&["u"]);
        let v = self.name(&["v"]);
        let lu = self.l_param(u);
        let lv = self.l_param(v);
        let l1 = self.l_succ(0);
        let su = self.sort(lu);
        let sv = self.sort(lv);
        let type0 = self.sort(l1);
        let prop = self.sort(0);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);
        let nc = self.cnst(nat, &[]);
        let zc = self.cnst(zero, &[]);
        let sc = self.cnst(succ, &[]);
        let nrec1 = self.cnst(nat_rec, &[l1]);
        let bc = self.cnst(bool_n, &[]);
        let bfc = self.cnst(bf, &[]);
        let btc = self.cnst(bt, &[]);
        let brec1 = self.cnst(brec, &[l1]);
        let trc = self.cnst(tr, &[]);
        let tric = self.cnst(tr_intro, &[]);
        let nat_un = self.forall(nc, nc);
        let nat_bin = self.pis(&[nc, nc], nc);
        let nat_mot = self.lam(nc, nc);
        let bool_mot = self.lam(nc, bc);
        let nat_to_bool = self.forall(nc, bc);

        // Canonical `Nat.pred`, `Nat.sub`, `Nat.ble`, `Nat.mod` (needed to certify `UInt8.ofNat` & `ByteArray.getAsNat!`)
        let pred = self.name(&["Nat", "pred"]);
        self.add_def(
            pred,
            &[],
            nat_un,
            self.lam(
                nc,
                self.apps(nrec1, &[nat_mot, zc, self.lams(&[nc, nc], b1), b0]),
            ),
            "\"abbrev\"",
        );
        let pred_c = self.cnst(pred, &[]);

        let sub = self.name(&["Nat", "sub"]);
        self.add_def(
            sub,
            &[],
            nat_bin,
            self.lams(
                &[nc, nc],
                self.apps(
                    nrec1,
                    &[nat_mot, b1, self.lams(&[nc, nc], self.app(pred_c, b0)), b0],
                ),
            ),
            "\"abbrev\"",
        );
        let sub_c = self.cnst(sub, &[]);

        let ble = self.name(&["Nat", "ble"]);
        let ble_step = self.lams(
            &[nc, nat_to_bool, nc],
            self.apps(
                nrec1,
                &[bool_mot, bfc, self.lams(&[nc, bc], self.app(b3, b1)), b0],
            ),
        );
        self.add_def(
            ble,
            &[],
            self.pis(&[nc, nc], bc),
            self.lams(
                &[nc, nc],
                self.apps(
                    nrec1,
                    &[
                        self.lam(nc, nat_to_bool),
                        self.lam(nc, btc),
                        ble_step,
                        b1,
                        b0,
                    ],
                ),
            ),
            "\"abbrev\"",
        );
        let ble_c = self.cnst(ble, &[]);

        let mod_n = self.name(&["Nat", "mod"]);
        let mod_step = self.lams(&[nc, nat_un, nc], {
            let sbp = self.app(sc, b4);
            let cond = self.apps(ble_c, &[sbp, b0]);
            let rc = self.app(b1, self.apps(sub_c, &[b0, sbp]));
            self.apps(brec1, &[self.lam(bc, nc), b0, rc, cond])
        });
        self.add_def(
            mod_n,
            &[],
            nat_bin,
            self.lams(
                &[nc, nc],
                self.apps(
                    nrec1,
                    &[
                        nat_mot,
                        b1,
                        self.lams(
                            &[nc, nc],
                            self.apps(
                                nrec1,
                                &[
                                    self.lam(nc, nat_un),
                                    self.lam(nc, b0),
                                    mod_step,
                                    self.apps(
                                        brec1,
                                        &[
                                            self.lam(bc, nc),
                                            self.app(sc, b3),
                                            self.app(sc, b3),
                                            self.apps(ble_c, &[b3, zc]),
                                        ],
                                    ),
                                    b3,
                                ],
                            ),
                        ),
                        b0,
                    ],
                ),
            ),
            "\"abbrev\"",
        );
        let mod_c = self.cnst(mod_n, &[]);

        // List.{u} (α : Type u) : Type u
        let list = self.name(&["List"]);
        let nil = self.name(&["List", "nil"]);
        let cons = self.name(&["List", "cons"]);
        let list_rec = self.name(&["List", "rec"]);
        let l_u1 = self.l_succ(lu);
        let type_u = self.sort(l_u1);
        let list_c = self.cnst(list, &[lu]);
        let nil_c = self.cnst(nil, &[lu]);
        let cons_c = self.cnst(cons, &[lu]);
        let list_rec_c = self.cnst(list_rec, &[lv, lu]);
        let list_ty = self.forall(type_u, type_u);
        let list_a = self.app(list_c, b0);
        let nil_ty = self.forall(type_u, list_a);
        let list_a1 = self.app(list_c, b1);
        let list_a2 = self.app(list_c, b2);
        let cons_ty = self.pis(&[type_u, b0, list_a1], list_a2);
        let m_ty = self.forall(list_a, sv);
        let nil_a = self.app(nil_c, b1);
        let mn_ty = self.app(b0, nil_a);
        // mc : (head : α) -> (tail : List α) -> motive tail -> motive (cons α head tail)
        let list_a3 = self.app(list_c, b3);
        let mt = self.app(b3, b0);
        let cons_ht = self.apps(cons_c, &[b5, b2, b1]);
        let mcht = self.app(b4, cons_ht);
        let mc_ty = self.pis(&[b2, list_a3, mt], mcht);
        let list_a3_t = self.app(list_c, b3);
        let lrec_ret = self.app(b3, b0);
        let list_rec_ty = self.pis(&[type_u, m_ty, mn_ty, mc_ty, list_a3_t], lrec_ret);
        let rhs_nil = self.lams(&[type_u, m_ty, mn_ty, mc_ty], b1);
        let ih = self.apps(list_rec_c, &[b5, b4, b3, b2, b0]);
        let rhs_cons_body = self.apps(b2, &[b1, b0, ih]);
        let rhs_cons = self.lams(
            &[type_u, m_ty, mn_ty, mc_ty, b3, self.app(list_c, b4)],
            rhs_cons_body,
        );
        self.add_inductive(
            &[IndTypeSpec {
                name: list,
                lparams: vec![u],
                ty: list_ty,
                num_params: 1,
                num_indices: 0,
                all: vec![list],
                ctors: vec![nil, cons],
                num_nested: 0,
                flags: IndFlags {
                    is_rec: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: nil,
                    lparams: vec![u],
                    ty: nil_ty,
                    induct: list,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                },
                CtorSpec {
                    name: cons,
                    lparams: vec![u],
                    ty: cons_ty,
                    induct: list,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                },
            ],
            &[RecSpec {
                name: list_rec,
                lparams: vec![v, u],
                ty: list_rec_ty,
                all: vec![list],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: nil,
                        nfields: 0,
                        rhs: rhs_nil,
                    },
                    RecRuleSpec {
                        ctor: cons,
                        nfields: 2,
                        rhs: rhs_cons,
                    },
                ],
                k: false,
            }],
        );

        // Array.{u} (α : Type u) : Type u | mk (toList : List α)
        let array = self.name(&["Array"]);
        let array_mk = self.name(&["Array", "mk"]);
        let array_rec = self.name(&["Array", "rec"]);
        let array_c = self.cnst(array, &[lu]);
        let array_mk_c = self.cnst(array_mk, &[lu]);
        let array_ty = self.forall(type_u, type_u);
        let array_a1 = self.app(array_c, b1);
        let array_mk_ty = self.pis(&[type_u, list_a], array_a1);
        let array_a = self.app(array_c, b0);
        let am_ty = self.forall(array_a, sv);
        let amk_l = self.apps(array_mk_c, &[b2, b0]);
        let am_mk = self.app(b1, amk_l);
        let aminor_ty = self.forall(list_a1, am_mk);
        let array_a2 = self.app(array_c, b2);
        let arec_ret = self.app(b2, b0);
        let array_rec_ty = self.pis(&[type_u, am_ty, aminor_ty, array_a2], arec_ret);
        let arhs = self.lams(
            &[type_u, am_ty, aminor_ty, self.app(list_c, b2)],
            self.app(b1, b0),
        );
        self.add_inductive(
            &[IndTypeSpec {
                name: array,
                lparams: vec![u],
                ty: array_ty,
                num_params: 1,
                num_indices: 0,
                all: vec![array],
                ctors: vec![array_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: array_mk,
                lparams: vec![u],
                ty: array_mk_ty,
                induct: array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: array_rec,
                lparams: vec![v, u],
                ty: array_rec_ty,
                all: vec![array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: array_mk,
                    nfields: 1,
                    rhs: arhs,
                }],
                k: false,
            }],
        );

        // Canonical `Fin (n : Nat) | mk (val : Nat) (isLt : True) : Fin n`
        let fin = self.name(&["Fin"]);
        let fin_mk = self.name(&["Fin", "mk"]);
        let fin_rec = self.name(&["Fin", "rec"]);
        let fin_c = self.cnst(fin, &[]);
        let fin_mk_c = self.cnst(fin_mk, &[]);
        let fin_mk_ty = self.pis(&[nc, nc, trc], self.app(fin_c, b2));
        let fin_m_ty = self.forall(self.app(fin_c, b0), su);
        let fin_min_ty = self.pis(&[nc, trc], self.app(b2, self.apps(fin_mk_c, &[b3, b1, b0])));
        let fin_rec_ty = self.pis(
            &[nc, fin_m_ty, fin_min_ty, self.app(fin_c, b2)],
            self.app(b2, b0),
        );
        let fin_rhs = self.lams(
            &[nc, fin_m_ty, fin_min_ty, nc, trc],
            self.apps(b2, &[b1, b0]),
        );
        self.add_inductive(
            &[IndTypeSpec {
                name: fin,
                lparams: vec![],
                ty: self.forall(nc, type0),
                num_params: 1,
                num_indices: 0,
                all: vec![fin],
                ctors: vec![fin_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: fin_mk,
                lparams: vec![],
                ty: fin_mk_ty,
                induct: fin,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
            }],
            &[RecSpec {
                name: fin_rec,
                lparams: vec![u],
                ty: fin_rec_ty,
                all: vec![fin],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: fin_mk,
                    nfields: 2,
                    rhs: fin_rhs,
                }],
                k: false,
            }],
        );

        // Canonical `BitVec (w : Nat) | ofFin (toFin : Fin 256) : BitVec w`
        let bv = self.name(&["BitVec"]);
        let bv_of_fin = self.name(&["BitVec", "ofFin"]);
        let bv_rec = self.name(&["BitVec", "rec"]);
        let bv_c = self.cnst(bv, &[]);
        let bv_of_fin_c = self.cnst(bv_of_fin, &[]);
        let n256 = self.nat_val("256");
        let n8 = self.nat_val("8");
        let fin256 = self.app(fin_c, n256);
        let bv_m_ty = self.forall(self.app(bv_c, b0), su);
        let bv_min_ty = self.forall(fin256, self.app(b1, self.apps(bv_of_fin_c, &[b2, b0])));
        let bv_rec_ty = self.pis(
            &[nc, bv_m_ty, bv_min_ty, self.app(bv_c, b2)],
            self.app(b2, b0),
        );
        let bv_rhs = self.lams(&[nc, bv_m_ty, bv_min_ty, fin256], self.app(b1, b0));
        self.add_inductive(
            &[IndTypeSpec {
                name: bv,
                lparams: vec![],
                ty: self.forall(nc, type0),
                num_params: 1,
                num_indices: 0,
                all: vec![bv],
                ctors: vec![bv_of_fin],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: bv_of_fin,
                lparams: vec![],
                ty: self.pis(&[nc, fin256], self.app(bv_c, b1)),
                induct: bv,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: bv_rec,
                lparams: vec![u],
                ty: bv_rec_ty,
                all: vec![bv],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: bv_of_fin,
                    nfields: 1,
                    rhs: bv_rhs,
                }],
                k: false,
            }],
        );

        // Canonical `UInt8 : Type 0 | ofBitVec (toBitVec : BitVec 8) : UInt8` + `UInt8.ofNat`
        let uint8 = self.name(&["UInt8"]);
        let u8_of_bv = self.name(&["UInt8", "ofBitVec"]);
        let u8_rec = self.name(&["UInt8", "rec"]);
        let uint8_of_nat = self.name(&["UInt8", "ofNat"]);
        let u8c = self.cnst(uint8, &[]);
        let u8_of_bv_c = self.cnst(u8_of_bv, &[]);
        let bv8 = self.app(bv_c, n8);
        let u8_m_ty = self.forall(u8c, su);
        let u8_min_ty = self.forall(bv8, self.app(b1, self.app(u8_of_bv_c, b0)));
        let u8_rec_ty = self.pis(&[u8_m_ty, u8_min_ty, u8c], self.app(b2, b0));
        let u8_rhs = self.lams(&[u8_m_ty, u8_min_ty, bv8], self.app(b1, b0));
        self.add_inductive(
            &[IndTypeSpec {
                name: uint8,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![uint8],
                ctors: vec![u8_of_bv],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: u8_of_bv,
                lparams: vec![],
                ty: self.forall(bv8, u8c),
                induct: uint8,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: u8_rec,
                lparams: vec![u],
                ty: u8_rec_ty,
                all: vec![uint8],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: u8_of_bv,
                    nfields: 1,
                    rhs: u8_rhs,
                }],
                k: false,
            }],
        );
        let u8_on_ty = self.forall(nc, u8c);
        let u8_on_nat_arg = if forged_u8_of_nat {
            zc
        } else {
            self.apps(mod_c, &[b0, n256])
        };
        let u8_on_val = self.lam(
            nc,
            self.app(
                u8_of_bv_c,
                self.apps(
                    bv_of_fin_c,
                    &[n8, self.apps(fin_mk_c, &[n256, u8_on_nat_arg, tric])],
                ),
            ),
        );
        if !defer_u8_of_nat_after_get {
            self.add_def(uint8_of_nat, &[], u8_on_ty, u8_on_val, "\"abbrev\"");
        }

        // ByteArray : Type 0 | mk (data : Array.{0} UInt8)
        let ba = self.name(&["ByteArray"]);
        let ba_mk = self.name(&["ByteArray", "mk"]);
        let ba_rec = self.name(&["ByteArray", "rec"]);
        let ba_c = self.cnst(ba, &[]);
        let ba_mk_c = self.cnst(ba_mk, &[]);
        let arr0_u8 = self.app(self.cnst(array, &[0]), u8c);
        let ba_mk_ty = self.forall(arr0_u8, ba_c);
        let ba_m_ty = self.forall(ba_c, su);
        let ba_min_ret = self.app(b1, self.app(ba_mk_c, b0));
        let ba_min_ty = self.forall(arr0_u8, ba_min_ret);
        let ba_rec_ret = self.app(b2, b0);
        let ba_rec_ty = self.pis(&[ba_m_ty, ba_min_ty, ba_c], ba_rec_ret);
        let ba_rhs = self.lams(&[ba_m_ty, ba_min_ty, arr0_u8], self.app(b1, b0));
        self.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: ba_mk_ty,
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: ba_rec_ty,
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs: ba_rhs,
                }],
                k: false,
            }],
        );

        // Canonical (or forged) `ByteArray.size : ByteArray -> Nat` & `ByteArray.getAsNat! : ByteArray -> Nat -> Nat`
        let ba_size = self.name(&["ByteArray", "size"]);
        let ba_get = self.name(&["ByteArray", "getAsNat!"]);
        let ba_size_ty = self.forall(ba_c, nc);
        let ba_get_ty = self.pis(&[ba_c, nc], nc);
        let list0_u8 = self.app(self.cnst(list, &[0]), u8c);
        let list_rec_10 = self.cnst(list_rec, &[l1, 0]);
        let ba_to_list = self.proj(array, 0, self.proj(ba, 0, b0));
        let ba_size_val = if forged_size {
            self.lam(ba_c, zc)
        } else {
            self.lam(
                ba_c,
                self.apps(
                    list_rec_10,
                    &[
                        u8c,
                        self.lam(list0_u8, nc),
                        zc,
                        self.lams(&[u8c, list0_u8, nc], self.app(sc, b0)),
                        ba_to_list,
                    ],
                ),
            )
        };
        self.add_def(ba_size, &[], ba_size_ty, ba_size_val, "\"abbrev\"");

        let ba_get_val = if forged_get {
            self.lams(&[ba_c, nc], zc)
        } else {
            self.lam(
                ba_c,
                self.apps(
                    list_rec_10,
                    &[
                        u8c,
                        self.lam(list0_u8, nat_un),
                        self.lam(nc, zc),
                        self.lams(
                            &[u8c, list0_u8, nat_un],
                            self.lam(
                                nc,
                                self.apps(
                                    nrec1,
                                    &[
                                        nat_mot,
                                        self.proj(
                                            fin,
                                            0,
                                            self.proj(bv, 0, self.proj(uint8, 0, b3)),
                                        ),
                                        self.lams(&[nc, nc], self.app(b3, b1)),
                                        b0,
                                    ],
                                ),
                            ),
                        ),
                        ba_to_list,
                    ],
                ),
            )
        };
        self.add_def(ba_get, &[], ba_get_ty, ba_get_val, "\"abbrev\"");
        if defer_u8_of_nat_after_get {
            // Insert a theorem between `ByteArray.getAsNat!` and `UInt8.ofNat` to ensure native
            // `getAsNat!` is NOT certified when `UInt8.ofNat` is declared later.
            let eq1 = self.cnst(eq, &[l1]);
            let refl1 = self.cnst(refl, &[l1]);
            let b_a = self.byte_array_val(b"a");
            let n0 = self.nat_val("0");
            let n97 = self.nat_val("97");
            let mid_thm = self.name(&["betweenGetAndUInt8OfNat"]);
            self.add_thm(
                mid_thm,
                &[],
                self.apps(
                    eq1,
                    &[nc, self.apps(self.cnst(ba_get, &[]), &[b_a, n0]), n97],
                ),
                self.apps(refl1, &[nc, n97]),
            );
            self.add_def(uint8_of_nat, &[], u8_on_ty, u8_on_val, "\"abbrev\"");
        }

        // ByteArray.IsValidUTF8 : ByteArray -> Prop
        let is_utf8 = self.name(&["ByteArray", "IsValidUTF8"]);
        let is_utf8_ty = self.forall(ba_c, prop);
        self.add_axiom(is_utf8, &[], is_utf8_ty);

        // String : Type 0 | ofByteArray (toByteArray : ByteArray) (isValidUTF8 : ByteArray.IsValidUTF8 toByteArray)
        let string = self.name(&["String"]);
        let str_of_ba = self.name(&["String", "ofByteArray"]);
        let str_rec = self.name(&["String", "rec"]);
        let str_c = self.cnst(string, &[]);
        let str_of_ba_c = self.cnst(str_of_ba, &[]);
        let utf8_b0 = self.app(self.cnst(is_utf8, &[]), b0);
        let str_of_ba_ty = self.pis(&[ba_c, utf8_b0], str_c);
        let str_m_ty = self.forall(str_c, su);
        let str_min_ret = self.app(b2, self.apps(str_of_ba_c, &[b1, b0]));
        let str_min_ty = self.pis(&[ba_c, utf8_b0], str_min_ret);
        let str_rec_ret = self.app(b2, b0);
        let str_rec_ty = self.pis(&[str_m_ty, str_min_ty, str_c], str_rec_ret);
        let str_rhs = self.lams(
            &[str_m_ty, str_min_ty, ba_c, utf8_b0],
            self.apps(b2, &[b1, b0]),
        );
        self.add_inductive(
            &[IndTypeSpec {
                name: string,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![string],
                ctors: vec![str_of_ba],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: str_of_ba,
                lparams: vec![],
                ty: str_of_ba_ty,
                induct: string,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
            }],
            &[RecSpec {
                name: str_rec,
                lparams: vec![u],
                ty: str_rec_ty,
                all: vec![string],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: str_of_ba,
                    nfields: 2,
                    rhs: str_rhs,
                }],
                k: false,
            }],
        );

        let _ = (eq_rec, zero, succ, nat_rec, str_rec);
        ByteArrayPrelude {
            eq,
            refl,
            nat,
            list,
            nil,
            cons,
            array,
            array_mk,
            uint8,
            uint8_of_nat,
            ba,
            ba_mk,
            ba_rec,
            ba_size,
            ba_get,
            is_utf8,
            string,
            str_of_ba,
        }
    }
}

#[allow(dead_code)]
struct ByteArrayPrelude {
    eq: u32,
    refl: u32,
    nat: u32,
    list: u32,
    nil: u32,
    cons: u32,
    array: u32,
    array_mk: u32,
    uint8: u32,
    uint8_of_nat: u32,
    ba: u32,
    ba_mk: u32,
    ba_rec: u32,
    ba_size: u32,
    ba_get: u32,
    is_utf8: u32,
    string: u32,
    str_of_ba: u32,
}

fn fmt_u32_list(xs: &[u32]) -> String {
    let mut s = String::from("[");
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let _ = write!(s, "{x}");
    }
    s.push(']');
    s
}

fn run_arena_path(ndjson: &str, threads: usize) -> KernelOutcome {
    match parse_ndjson(ndjson.as_bytes()) {
        Ok(arena) => {
            check_arena_v2(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            )
            .0
        }
        Err(err) => err_to_outcome(err),
    }
}

fn run_direct_path(ndjson: &str, threads: usize) -> KernelOutcome {
    match parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena) {
        Ok(prog) => {
            check_direct_program(
                &prog,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            )
            .0
        }
        Err(err) => err_to_outcome(err),
    }
}

fn err_to_outcome(err: KernelError) -> KernelOutcome {
    if err.code == "UNSUPPORTED_FORMAT" {
        KernelOutcome::Declined(err.detail)
    } else {
        KernelOutcome::Rejected(err)
    }
}

/// Assert parity across BOTH `DirectProgram` and `GlobalArena`, and `-j 1` and `-j 4`.
fn assert_accepted_all(label: &str, ndjson: &str) {
    for threads in [1usize, 4] {
        let a = run_arena_path(ndjson, threads);
        let d = run_direct_path(ndjson, threads);
        assert!(
            matches!(a, KernelOutcome::Accepted),
            "{label}: arena(-j {threads}) expected Accepted, got {a:?}"
        );
        assert!(
            matches!(d, KernelOutcome::Accepted),
            "{label}: direct(-j {threads}) expected Accepted, got {d:?}"
        );
    }
}

fn assert_rejected_all(label: &str, ndjson: &str, expected_code: Option<&str>) {
    for threads in [1usize, 4] {
        let a = run_arena_path(ndjson, threads);
        let d = run_direct_path(ndjson, threads);
        for (kind, out) in [("arena", a), ("direct", d)] {
            match out {
                KernelOutcome::Rejected(ref e) => {
                    if let Some(code) = expected_code {
                        assert_eq!(
                            e.code, code,
                            "{label}: {kind}(-j {threads}) expected {code}, got {e:?}"
                        );
                    }
                }
                other => panic!(
                    "{label}: {kind}(-j {threads}) expected Rejected({expected_code:?}), got {other:?}"
                ),
            }
        }
    }
}

// ============================================================================
// 1. Inductive 3.2.0 Flags (#16595): Valid + Forged Flag Rejections
// ============================================================================

#[test]
fn v320_inductive_flags_valid_suite() {
    let b = ExportBuilder::new(true);
    let (_eq, _refl, _) = b.add_eq();
    let (_tr, _, _) = b.add_true();
    let (_pu, _, _) = b.add_punit();
    let (nat, _, _, _) = b.add_nat();

    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let prop = b.sort(0);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let su = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // Valid: `And` with projections + eta + large elim
    b.add_and(
        "And",
        IndFlags {
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
            ..Default::default()
        },
    );

    // Valid: `PAndNoEta` with projections only (no eta, no large elim -> rules=[])
    b.add_and(
        "PAndNoEta",
        IndFlags {
            has_projections: true,
            ..Default::default()
        },
    );

    // Valid: `ImpExists.{u}` impredicative Prop with non-Prop witness (hasLargeElim=false, rules=[])
    let ex = b.name(&["ImpExists"]);
    let ex_mk = b.name(&["ImpExists", "intro"]);
    let ex_rec = b.name(&["ImpExists", "rec"]);
    let ex_c = b.cnst(ex, &[lu]);
    let ex_mk_c = b.cnst(ex_mk, &[lu]);
    let p_ty = b.forall(b0, prop);
    let ex_ty = b.pis(&[su, p_ty], prop);
    let p_w = b.app(b1, b0);
    let ex_ap = b.apps(ex_c, &[b3, b2]);
    let ex_mk_ty = b.pis(&[su, p_ty, b1, p_w], ex_ap);
    let ex_ap_m = b.apps(ex_c, &[b1, b0]);
    let ex_m_ty = b.forall(ex_ap_m, prop);
    let p_w2 = b.app(b2, b0);
    let ex_mk_wh = b.apps(ex_mk_c, &[b4, b3, b1, b0]);
    let ex_min_ty = b.pis(&[b2, p_w2], b.app(b2, ex_mk_wh));
    let ex_ap_t = b.apps(ex_c, &[b3, b2]);
    let ex_rec_ty = b.pis(&[su, p_ty, ex_m_ty, ex_min_ty, ex_ap_t], b.app(b2, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: ex,
            lparams: vec![u],
            ty: ex_ty,
            num_params: 2,
            num_indices: 0,
            all: vec![ex],
            ctors: vec![ex_mk],
            num_nested: 0,
            flags: IndFlags {
                is_impredicative: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: ex_mk,
            lparams: vec![u],
            ty: ex_mk_ty,
            induct: ex,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
        }],
        &[RecSpec {
            name: ex_rec,
            lparams: vec![u],
            ty: ex_rec_ty,
            all: vec![ex],
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![],
            k: false,
        }],
    );

    // Valid: `PRec` recursive type with `hasProjections = true, hasEta = false, hasLargeElim = true`
    let prec = b.name(&["PRec"]);
    let prec_mk = b.name(&["PRec", "mk"]);
    let prec_rec = b.name(&["PRec", "rec"]);
    let prec_c = b.cnst(prec, &[]);
    let prec_mk_c = b.cnst(prec_mk, &[]);
    let prec_rec_c = b.cnst(prec_rec, &[lu]);
    let nc = b.cnst(nat, &[]);
    let nat_to_prec = b.forall(nc, prec_c);
    let prec_mk_ty = b.pis(&[nc, nat_to_prec], prec_c);
    let pm_ty = b.forall(prec_c, su);
    // minor : (n : Nat) -> (f : Nat -> PRec) -> ((k : Nat) -> motive (f k)) -> motive (mk n f)
    let ih_ty = b.forall(nc, b.app(b3, b.app(b1, b0)));
    let pmin_ty = b.pis(
        &[nc, nat_to_prec, ih_ty],
        b.app(b3, b.apps(prec_mk_c, &[b2, b1])),
    );
    let prec_rec_ty = b.pis(&[pm_ty, pmin_ty, prec_c], b.app(b2, b0));
    let ih_lam = b.lam(nc, b.apps(prec_rec_c, &[b4, b3, b.app(b1, b0)]));
    let prhs = b.lams(
        &[pm_ty, pmin_ty, nc, nat_to_prec],
        b.apps(b2, &[b1, b0, ih_lam]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: prec,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![prec],
            ctors: vec![prec_mk],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                has_projections: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: prec_mk,
            lparams: vec![],
            ty: prec_mk_ty,
            induct: prec,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: prec_rec,
            lparams: vec![u],
            ty: prec_rec_ty,
            all: vec![prec],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: prec_mk,
                nfields: 2,
                rhs: prhs,
            }],
            k: false,
        }],
    );

    // Projecting out of recursive `PRec` is allowed in 3.2.0!
    let pget = b.name(&["pRecGet"]);
    let pget_ty = b.forall(prec_c, nc);
    let pget_val = b.lam(prec_c, b.proj(prec, 0, b0));
    b.add_def(pget, &[], pget_ty, pget_val, "\"abbrev\"");

    // Projecting out of `PAndNoEta` (`Prop`, `hasProjections=true`, `hasEta=false`) is allowed!
    let pand_c = b.cnst(b.name(&["PAndNoEta"]), &[]);
    let pand_right = b.name(&["pAndNoEtaRight"]);
    let pand_ab = b.apps(pand_c, &[b1, b0]);
    let pand_r_ty = b.pis(&[prop, prop, pand_ab], b1);
    let pand_r_val = b.lams(
        &[prop, prop, pand_ab],
        b.proj(b.name(&["PAndNoEta"]), 1, b0),
    );
    b.add_def(pand_right, &[], pand_r_ty, pand_r_val, "\"abbrev\"");

    // Valid: `False : Prop` with 0 constructors and `hasLargeElim = true`
    let false_n = b.name(&["False"]);
    let false_rec = b.name(&["False", "rec"]);
    let false_c = b.cnst(false_n, &[]);
    let fm_ty = b.forall(false_c, su);
    let frec_ty = b.pis(&[fm_ty, false_c], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: false_n,
            lparams: vec![],
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: vec![false_n],
            ctors: vec![],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[],
        &[RecSpec {
            name: false_rec,
            lparams: vec![u],
            ty: frec_ty,
            all: vec![false_n],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 0,
            rules: vec![],
            k: false,
        }],
    );

    assert_accepted_all("v320_inductive_flags_valid_suite", &b.finish());
}

#[test]
fn v320_inductive_forged_flags_rejected() {
    // Case A: isImpredicative = true on Type 0
    {
        let b = ExportBuilder::new(true);
        b.add_unit_type(
            "BadImpType",
            IndFlags {
                is_impredicative: true,
                ..Default::default()
            },
        );
        assert_rejected_all("impred_in_type", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case B: isImpredicative = true with hasProjections = true
    {
        let b = ExportBuilder::new(true);
        b.add_and(
            "BadImpProj",
            IndFlags {
                is_impredicative: true,
                has_projections: true,
                ..Default::default()
            },
        );
        assert_rejected_all("impred_with_proj", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case C: isImpredicative = true with hasLargeElim = true (even on 0-ctor Prop where large elim would otherwise pass)
    {
        let b = ExportBuilder::new(true);
        let prop = b.sort(0);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let su = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let nm = b.name(&["BadImpFalse"]);
        let rec = b.name(&["BadImpFalse", "rec"]);
        let nm_c = b.cnst(nm, &[]);
        let fm_ty = b.forall(nm_c, su);
        let rec_ty = b.pis(&[fm_ty, nm_c], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: nm,
                lparams: vec![],
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: vec![nm],
                ctors: vec![],
                num_nested: 0,
                flags: IndFlags {
                    is_impredicative: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[],
            &[RecSpec {
                name: rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![nm],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: vec![],
                k: false,
            }],
        );
        assert_rejected_all("impred_with_large_elim", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case D: hasEta = true without hasProjections
    {
        let b = ExportBuilder::new(true);
        b.add_unit_type(
            "BadEtaNoProj",
            IndFlags {
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        );
        assert_rejected_all("eta_without_proj", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case E: isK = true in Type 0
    {
        let b = ExportBuilder::new(true);
        b.add_unit_type(
            "BadKType",
            IndFlags {
                is_k: true,
                has_large_elim: true,
                ..Default::default()
            },
        );
        assert_rejected_all("k_in_type", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case F: isK = true on Prop with fields (`And`)
    {
        let b = ExportBuilder::new(true);
        b.add_and(
            "BadKWithFields",
            IndFlags {
                is_k: true,
                has_large_elim: true,
                ..Default::default()
            },
        );
        assert_rejected_all("k_with_fields", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case G: hasLargeElim = true on Prop single-ctor with fields and hasEta = false
    {
        let b = ExportBuilder::new(true);
        b.add_and(
            "BadLargeNoEta",
            IndFlags {
                has_projections: true,
                has_eta: false,
                has_large_elim: true,
                ..Default::default()
            },
        );
        assert_rejected_all("large_elim_prop_no_eta", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case H: hasEta = true on recursive type
    {
        let b = ExportBuilder::new(true);
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let su = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let er = b.name(&["ERec"]);
        let mk = b.name(&["ERec", "mk"]);
        let rec = b.name(&["ERec", "rec"]);
        let erc = b.cnst(er, &[]);
        let mkc = b.cnst(mk, &[]);
        let recc = b.cnst(rec, &[lu]);
        let mk_ty = b.forall(erc, erc);
        let m_ty = b.forall(erc, su);
        let min_ty = b.pis(&[erc, b.app(b1, b0)], b.app(b2, b.app(mkc, b1)));
        let rec_ty = b.pis(&[m_ty, min_ty, erc], b.app(b2, b0));
        let rhs = b.lams(
            &[m_ty, min_ty, erc],
            b.apps(b1, &[b0, b.apps(recc, &[b2, b1, b0])]),
        );
        let _ = b3;
        b.add_inductive(
            &[IndTypeSpec {
                name: er,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![er],
                ctors: vec![mk],
                num_nested: 0,
                flags: IndFlags {
                    is_rec: true,
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: mk,
                lparams: vec![],
                ty: mk_ty,
                induct: er,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![er],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: mk,
                    nfields: 1,
                    rhs,
                }],
                k: false,
            }],
        );
        assert_rejected_all("has_eta_on_rec", &b.finish(), Some("BAD_IND_FLAGS"));
    }

    // Case I: non-empty recursor rules when hasLargeElim = false
    {
        let b = ExportBuilder::new(true);
        let nm = b.name(&["SmallWithRules"]);
        let mk = b.name(&["SmallWithRules", "mk"]);
        let rec = b.name(&["SmallWithRules", "rec"]);
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let prop = b.sort(0);
        let nm_c = b.cnst(nm, &[]);
        let mk_c = b.cnst(mk, &[]);
        let b0 = b.bvar(0);
        let b2 = b.bvar(2);
        let m_ty = b.forall(nm_c, prop);
        let min_ty = b.app(b0, mk_c);
        let rec_ty = b.pis(&[m_ty, min_ty, nm_c], b.app(b2, b0));
        let rhs = b.lams(&[m_ty, min_ty], b0);
        b.add_inductive(
            &[IndTypeSpec {
                name: nm,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![nm],
                ctors: vec![mk],
                num_nested: 0,
                flags: IndFlags::default(),
            }],
            &[CtorSpec {
                name: mk,
                lparams: vec![],
                ty: nm_c,
                induct: nm,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            }],
            &[RecSpec {
                name: rec,
                lparams: vec![],
                ty: rec_ty,
                all: vec![nm],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: mk,
                    nfields: 0,
                    rhs,
                }],
                k: false,
            }],
        );
        assert_rejected_all(
            "small_elim_nonempty_rules",
            &b.finish(),
            Some("BAD_REC_META"),
        );
    }

    // Case J: isReflexive present in format 3.2.0 must be rejected
    {
        let raw = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"inductive\":{\"types\":[{\"name\":1,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[1],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[],\"recs\":[]}}\n"
        );
        assert_rejected_all("is_reflexive_in_320", raw, Some("PARSE_ERROR"));
    }

    // Case K: Small-eliminating recursor (`rules = []`) must NOT reduce on constructor
    {
        let b = ExportBuilder::new(true);
        let (eq, refl, _) = b.add_eq();
        let (tr, intro, _) = b.add_true();
        let (su, smk, srec) = b.add_unit_type("SmallUnit", IndFlags::default());
        let prop = b.sort(0);
        let tr_c = b.cnst(tr, &[]);
        let intro_c = b.cnst(intro, &[]);
        let su_c = b.cnst(su, &[]);
        let smk_c = b.cnst(smk, &[]);
        let srec_c = b.cnst(srec, &[]);
        let eq_c = b.cnst(eq, &[0]);
        let refl_c = b.cnst(refl, &[0]);
        let lhs = b.apps(srec_c, &[b.lam(su_c, tr_c), intro_c, smk_c]);
        // Even though `lhs : True` and `intro : True`, try projecting `srec` with `motive := fun _ => SmallUnit -> Prop`?
        // Actually `True` is Prop so proof irrelevance makes `lhs = intro` true!
        // Instead use `motive := fun _ => Prop` -> `srec (fun _ => Prop) True smk` is NOT in Prop (`Type 0` -> can't eliminate to Type!).
        // Check `SmallUnit` without large elim cannot eliminate into `Type 0`:
        let _ = (eq_c, refl_c, lhs, prop);
        let bad_proj = b.name(&["badProj"]);
        let bad_ty = b.forall(su_c, su_c);
        let bad_val = b.lam(su_c, b.proj(su, 0, b.bvar(0)));
        b.add_def(bad_proj, &[], bad_ty, bad_val, "\"abbrev\"");
        assert_rejected_all(
            "proj_without_has_projections",
            &b.finish(),
            Some("PROJ_NOT_ALLOWED"),
        );
    }
}

// ============================================================================
// 2. Quotients in `Sort (max 1 u)` (#15023)
// ============================================================================

fn build_quot_test(v320: bool, quot_ret_max_1: bool, add_no_proof_irrel_thm: bool) -> String {
    let b = ExportBuilder::new(v320);
    let (eq, refl, _) = b.add_eq();
    let (tr, _, _) = b.add_true();
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l1 = b.l_succ(0);
    let lmax1u = b.l_max(l1, lu);
    let su = b.sort(lu);
    let sv = b.sort(lv);
    let prop = b.sort(0);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);

    let quot = b.name(&["Quot"]);
    let qmk = b.name(&["Quot", "mk"]);
    let qlift = b.name(&["Quot", "lift"]);
    let qind = b.name(&["Quot", "ind"]);
    let rel_ty = b.pis(&[b0, b1], prop);
    let ret_sort = if quot_ret_max_1 { b.sort(lmax1u) } else { su };
    let quot_ty = b.pis(&[su, rel_ty], ret_sort);
    b.add_quot(quot, &[u], quot_ty, "type");

    let qc = b.cnst(quot, &[lu]);
    let q_ar = b.apps(qc, &[b2, b1]);
    let qmk_ty = b.pis(&[su, rel_ty, b1], q_ar);
    b.add_quot(qmk, &[u], qmk_ty, "ctor");

    let eq_v = b.cnst(eq, &[lv]);
    let f_ty = b.forall(b2, b1);
    let r_xy = b.apps(b4, &[b1, b0]);
    let fx = b.app(b3, b2);
    let fy = b.app(b3, b1);
    let eq_fx_fy = b.apps(eq_v, &[b4, fx, fy]);
    let h_ty = b.pis(&[b3, b4, r_xy], eq_fx_fy);
    let q_ar5 = b.apps(qc, &[b4, b3]);
    let qlift_ty = b.pis(&[su, rel_ty, sv, f_ty, h_ty, q_ar5], b3);
    b.add_quot(qlift, &[u, v], qlift_ty, "lift");

    let q_ar_i = b.apps(qc, &[b1, b0]);
    let beta_ty = b.forall(q_ar_i, prop);
    let qmk_c = b.cnst(qmk, &[lu]);
    let qmk_a = b.apps(qmk_c, &[b3, b2, b0]);
    let h_ind_ty = b.forall(b2, b.app(b1, qmk_a));
    let q_ar_i4 = b.apps(qc, &[b3, b2]);
    let qind_ty = b.pis(&[su, rel_ty, beta_ty, h_ind_ty, q_ar_i4], b.app(b2, b0));
    b.add_quot(qind, &[u], qind_ty, "ind");

    // quotOfPropIsType : Type 0 := Quot.{0} True (fun _ _ => True)
    let tr_c = b.cnst(tr, &[]);
    let rel_true = b.lams(&[tr_c, tr_c], tr_c);
    let quot_true = b.apps(b.cnst(quot, &[0]), &[tr_c, rel_true]);
    if quot_ret_max_1 {
        let qtype_n = b.name(&["quotOfPropIsType"]);
        let type0 = b.sort(l1);
        b.add_def(qtype_n, &[], type0, quot_true, "\"abbrev\"");
    }

    if add_no_proof_irrel_thm {
        // ∀ (x y : Quot True rel_true), Eq.{1} (Quot True rel_true) x y := fun x y => Eq.refl x
        let eq1 = b.cnst(eq, &[l1]);
        let refl1 = b.cnst(refl, &[l1]);
        let thm_n = b.name(&["quotOfPropNoProofIrrel"]);
        let thm_ty = b.pis(&[quot_true, quot_true], b.apps(eq1, &[quot_true, b1, b0]));
        let thm_val = b.lams(&[quot_true, quot_true], b.apps(refl1, &[quot_true, b1]));
        b.add_thm(thm_n, &[], thm_ty, thm_val);
    }

    let _ = b5;
    b.finish()
}

#[test]
fn v320_quot_max_1_u_and_no_prop_irrel() {
    assert_accepted_all("v320_quot_max_1_u", &build_quot_test(true, true, false));
    assert_rejected_all(
        "v320_quot_old_sort_u_rejected",
        &build_quot_test(true, false, false),
        Some("BAD_QUOT_TYPE"),
    );
    assert_accepted_all("v310_quot_sort_u", &build_quot_test(false, false, false));
    assert_rejected_all(
        "v310_quot_max_1_u_rejected",
        &build_quot_test(false, true, false),
        Some("BAD_QUOT_TYPE"),
    );
    assert_rejected_all(
        "v320_quot_of_prop_no_proof_irrel",
        &build_quot_test(true, true, true),
        Some("TYPE_MISMATCH"),
    );
}

// ============================================================================
// 3. MaybeProp.{u} Projections (#15198 / #16595)
// ============================================================================

#[test]
fn v320_maybe_prop_projection() {
    let b = ExportBuilder::new(true);
    let (eq, _, _) = b.add_eq();
    let (tr, _, _) = b.add_true();
    let (pu, _, _) = b.add_punit();
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let su = b.sort(lu);
    let sv = b.sort(lv);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    let mp = b.name(&["MaybeProp"]);
    let mk = b.name(&["MaybeProp", "mk"]);
    let rec = b.name(&["MaybeProp", "rec"]);
    let mp_c = b.cnst(mp, &[lu]);
    let mk_c = b.cnst(mk, &[lu]);
    let pu_c = b.cnst(pu, &[lu]);
    let eq_c = b.cnst(eq, &[lu]);
    let tr_c = b.cnst(tr, &[]);
    let eq_ff = b.apps(eq_c, &[pu_c, b0, b0]);
    let mk_ty = b.pis(&[pu_c, eq_ff, tr_c], mp_c);
    let m_ty = b.forall(mp_c, sv);
    let min_ret = b.app(b3, b.apps(mk_c, &[b2, b1, b0]));
    let min_ty = b.pis(&[pu_c, eq_ff, tr_c], min_ret);
    let rec_ty = b.pis(&[m_ty, min_ty, mp_c], b.app(b2, b0));
    let rhs = b.lams(
        &[m_ty, min_ty, pu_c, eq_ff, tr_c],
        b.apps(b3, &[b2, b1, b0]),
    );
    let _ = b4;
    b.add_inductive(
        &[IndTypeSpec {
            name: mp,
            lparams: vec![u],
            ty: su,
            num_params: 0,
            num_indices: 0,
            all: vec![mp],
            ctors: vec![mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: mk,
            lparams: vec![u],
            ty: mk_ty,
            induct: mp,
            cidx: 0,
            num_params: 0,
            num_fields: 3,
        }],
        &[RecSpec {
            name: rec,
            lparams: vec![v, u],
            ty: rec_ty,
            all: vec![mp],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: mk,
                nfields: 3,
                rhs,
            }],
            k: false,
        }],
    );

    // Project field 0 (`PUnit.{u}`) and field 2 (`True`, past dependent field 1)
    let p0 = b.name(&["projMaybeProp0"]);
    b.add_def(
        p0,
        &[u],
        b.forall(mp_c, pu_c),
        b.lam(mp_c, b.proj(mp, 0, b0)),
        "\"abbrev\"",
    );
    let p2 = b.name(&["projMaybeProp2"]);
    b.add_def(
        p2,
        &[u],
        b.forall(mp_c, tr_c),
        b.lam(mp_c, b.proj(mp, 2, b0)),
        "\"abbrev\"",
    );

    assert_accepted_all("v320_maybe_prop_projection", &b.finish());
}

// ============================================================================
// 4. Complete Level Comparison (Bas pair & imax/max identities)
// ============================================================================

#[test]
fn v320_complete_level_comparison() {
    let b = ExportBuilder::new(true);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l1 = b.l_succ(0);
    let lu1 = b.l_succ(lu);
    // basU = max (imax (u + 1) u) 1, basV = max basU (u + 1)
    let imax_u1_u = b.l_imax(lu1, lu);
    let bas_u = b.l_max(imax_u1_u, l1);
    let bas_v = b.l_max(bas_u, lu1);
    let bas_u_s = b.l_succ(bas_u);
    let d1 = b.name(&["levelBasPair"]);
    b.add_def(d1, &[u], b.sort(bas_u_s), b.sort(bas_v), "\"abbrev\"");
    let d2 = b.name(&["levelBasEqSucc"]);
    b.add_def(d2, &[u], b.sort(bas_u_s), b.sort(lu1), "\"abbrev\"");
    let imax_uv = b.l_imax(lu, lv);
    let imax_absorb = b.l_imax(imax_uv, lv);
    let imax_uv_s = b.l_succ(imax_uv);
    let d3 = b.name(&["levelImaxAbsorbRight"]);
    b.add_def(
        d3,
        &[u, v],
        b.sort(imax_uv_s),
        b.sort(imax_absorb),
        "\"abbrev\"",
    );
    assert_accepted_all("v320_levels_good", &b.finish());

    // Negative: `imax (u + 1) u = u + 1` is FALSE at u = 0
    let bad = ExportBuilder::new(true);
    let u = bad.name(&["u"]);
    let lu = bad.l_param(u);
    let lu1 = bad.l_succ(lu);
    let imax_u1_u = bad.l_imax(lu1, lu);
    let imax_s = bad.l_succ(imax_u1_u);
    let dn = bad.name(&["levelImaxSuccSelfNot"]);
    bad.add_def(dn, &[u], bad.sort(imax_s), bad.sort(lu1), "\"abbrev\"");
    assert_rejected_all("v320_levels_bad", &bad.finish(), Some("TYPE_MISMATCH"));
}

// ============================================================================
// 5. Extended Unit-Like Eta (#16896) + Deep Depth-22 Memoized Binary DAG
// ============================================================================

fn build_unit_like_case(v320: bool, variant: &str) -> String {
    let b = ExportBuilder::new(v320);
    let (eq, refl, _) = b.add_eq();
    let (tr, _, _) = b.add_true();
    let (unit, _, _) = b.add_unit_type(
        "Unit",
        IndFlags {
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
            ..Default::default()
        },
    );
    let (bool_n, _, _, _) = b.add_bool();
    let (upair, _, _) = b.add_prod(
        "UPair",
        IndFlags {
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
            ..Default::default()
        },
    );

    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let unit_c = b.cnst(unit, &[]);
    let tr_c = b.cnst(tr, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let upair_c = b.cnst(upair, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);

    // ProofField : Type 0 | mk (p : True)
    let pf = b.name(&["ProofField"]);
    let pf_mk = b.name(&["ProofField", "mk"]);
    let pf_rec = b.name(&["ProofField", "rec"]);
    let pf_c = b.cnst(pf, &[]);
    let pf_mk_c = b.cnst(pf_mk, &[]);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let su = b.sort(lu);
    let pm_ty = b.forall(pf_c, su);
    let pmin_ty = b.forall(tr_c, b.app(b1, b.app(pf_mk_c, b0)));
    let prec_ty = b.pis(&[pm_ty, pmin_ty, pf_c], b.app(b.bvar(2), b0));
    let prhs = b.lams(&[pm_ty, pmin_ty, tr_c], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: pf,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![pf],
            ctors: vec![pf_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: pf_mk,
            lparams: vec![],
            ty: b.forall(tr_c, pf_c),
            induct: pf,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
        }],
        &[RecSpec {
            name: pf_rec,
            lparams: vec![u],
            ty: prec_ty,
            all: vec![pf],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: pf_mk,
                nfields: 1,
                rhs: prhs,
            }],
            k: false,
        }],
    );

    // NEUnit : Type 0 without hasEta
    let (ne_unit, _, _) = b.add_unit_type(
        "NEUnit",
        IndFlags {
            has_projections: true,
            has_eta: false,
            has_large_elim: true,
            ..Default::default()
        },
    );
    let ne_unit_c = b.cnst(ne_unit, &[]);

    let target_ty = match variant {
        "pi_unit" => b.forall(bool_c, unit_c),
        "proof_field" => pf_c,
        "nested_mixed" => {
            let fn_pf = b.forall(bool_c, pf_c);
            b.apps(upair_c, &[fn_pf, unit_c])
        }
        "deep_dag_22" => {
            // D_0 := Unit; D_{k+1} := UPair D_k D_k (2^22 leaf paths, O(22) with memoization!)
            let mut prev = unit_c;
            for k in 1..=22u32 {
                let dk = b.name(&[&format!("D{k}")]);
                let pair_ty = b.apps(upair_c, &[prev, prev]);
                b.add_def(dk, &[], type0, pair_ty, "\"abbrev\"");
                prev = b.cnst(dk, &[]);
            }
            prev
        }
        "bad_bool_pair" => b.apps(upair_c, &[unit_c, bool_c]),
        "bad_pi_bool" => b.forall(bool_c, bool_c),
        "bad_no_eta" => ne_unit_c,
        other => panic!("unknown variant {other}"),
    };

    let thm_n = b.name(&["testUnitLike"]);
    let thm_ty = b.pis(&[target_ty, target_ty], b.apps(eq1, &[target_ty, b1, b0]));
    let thm_val = b.lams(&[target_ty, target_ty], b.apps(refl1, &[target_ty, b0]));
    b.add_thm(thm_n, &[], thm_ty, thm_val);
    b.finish()
}

#[test]
fn v320_extended_unit_like_eta() {
    assert_accepted_all("pi_unit_320", &build_unit_like_case(true, "pi_unit"));
    assert_rejected_all(
        "pi_unit_310_rejected",
        &build_unit_like_case(false, "pi_unit"),
        Some("TYPE_MISMATCH"),
    );
    assert_accepted_all(
        "proof_field_320",
        &build_unit_like_case(true, "proof_field"),
    );
    assert_rejected_all(
        "proof_field_310_rejected",
        &build_unit_like_case(false, "proof_field"),
        Some("TYPE_MISMATCH"),
    );
    assert_accepted_all(
        "nested_mixed_320",
        &build_unit_like_case(true, "nested_mixed"),
    );
    assert_accepted_all(
        "deep_dag_22_memoized_320",
        &build_unit_like_case(true, "deep_dag_22"),
    );
    assert_rejected_all(
        "bad_bool_pair_320",
        &build_unit_like_case(true, "bad_bool_pair"),
        Some("TYPE_MISMATCH"),
    );
    assert_rejected_all(
        "bad_pi_bool_320",
        &build_unit_like_case(true, "bad_pi_bool"),
        Some("TYPE_MISMATCH"),
    );
    assert_rejected_all(
        "bad_no_eta_320",
        &build_unit_like_case(true, "bad_no_eta"),
        Some("TYPE_MISMATCH"),
    );
}

// ============================================================================
// 6. Partial Ctor Eta (#15373), Partial Rec Eta (#15374), Prop Major No-WHNF (#15371)
// ============================================================================

fn build_partial_ctor_eta(v320: bool, has_eta: bool) -> String {
    let b = ExportBuilder::new(v320);
    let (eq, refl, _) = b.add_eq();
    let (tr, intro, _) = b.add_true();
    let (bool_n, _, _, _) = b.add_bool();
    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let su = b.sort(lu);
    let bc = b.cnst(bool_n, &[]);
    let tc = b.cnst(tr, &[]);
    let intro_c = b.cnst(intro, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    // structure CtorEtaT where val : Bool; proof : True
    let ct = b.name(&["CtorEtaT"]);
    let mk = b.name(&["CtorEtaT", "mk"]);
    let rec = b.name(&["CtorEtaT", "rec"]);
    let ct_c = b.cnst(ct, &[]);
    let mk_c = b.cnst(mk, &[]);
    let mk_ty = b.pis(&[bc, tc], ct_c);
    let m_ty = b.forall(ct_c, su);
    let min_ty = b.pis(&[bc, tc], b.app(b2, b.apps(mk_c, &[b1, b0])));
    let rec_ty = b.pis(&[m_ty, min_ty, ct_c], b.app(b2, b0));
    let rhs = b.lams(&[m_ty, min_ty, bc, tc], b.apps(b2, &[b1, b0]));
    b.add_inductive(
        &[IndTypeSpec {
            name: ct,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![ct],
            ctors: vec![mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: mk,
            lparams: vec![],
            ty: mk_ty,
            induct: ct,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: rec,
            lparams: vec![u],
            ty: rec_ty,
            all: vec![ct],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: mk,
                nfields: 2,
                rhs,
            }],
            k: false,
        }],
    );

    // ∀ (x : True -> CtorEtaT), Eq.{1} (True -> CtorEtaT) (CtorEtaT.mk (proj% CtorEtaT 0 (x True.intro))) x
    let fn_ty = b.forall(tc, ct_c);
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let x_intro = b.app(b0, intro_c);
    let lhs = b.app(mk_c, b.proj(ct, 0, x_intro));
    let thm_ty = b.forall(fn_ty, b.apps(eq1, &[fn_ty, lhs, b0]));
    let thm_val = b.lam(fn_ty, b.apps(refl1, &[fn_ty, b0]));
    let thm_n = b.name(&["etaCtor"]);
    b.add_thm(thm_n, &[], thm_ty, thm_val);
    b.finish()
}

fn build_partial_rec_eta_struct(v320: bool, has_eta: bool) -> String {
    let b = ExportBuilder::new(v320);
    let (eq, refl, _) = b.add_eq();
    let (bool_n, _, _, _) = b.add_bool();
    let (prod, prod_mk, prod_rec) = b.add_prod(
        "Prod",
        IndFlags {
            has_projections: true,
            has_eta,
            has_large_elim: true,
            ..Default::default()
        },
    );
    let l1 = b.l_succ(0);
    let bc = b.cnst(bool_n, &[]);
    let prod_bb = b.apps(b.cnst(prod, &[]), &[bc, bc]);
    let fn_ty = b.forall(prod_bb, bc);
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    // Prod.rec.{1} Bool Bool (fun _ => Bool) (fun x y => a (Prod.mk Bool Bool x y)) = a
    let motive = b.lam(prod_bb, bc);
    let pair_xy = b.apps(b.cnst(prod_mk, &[]), &[bc, bc, b1, b0]);
    let minor = b.lams(&[bc, bc], b.app(b2, pair_xy));
    let lhs = b.apps(b.cnst(prod_rec, &[l1]), &[bc, bc, motive, minor]);
    let thm_ty = b.forall(fn_ty, b.apps(eq1, &[fn_ty, lhs, b0]));
    let thm_val = b.lam(fn_ty, b.apps(refl1, &[fn_ty, b0]));
    let thm_n = b.name(&["etaRecStruct"]);
    b.add_thm(thm_n, &[], thm_ty, thm_val);
    b.finish()
}

fn build_partial_rec_eta_k(v320: bool) -> String {
    let b = ExportBuilder::new(v320);
    let (eq, refl, eq_rec) = b.add_eq();
    let (bool_n, _, btrue, _) = b.add_bool();
    let l1 = b.l_succ(0);
    let bc = b.cnst(bool_n, &[]);
    let tc = b.cnst(btrue, &[]);
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let eq_tt = b.apps(eq1, &[bc, tc, tc]);
    let fn_ty = b.forall(eq_tt, bc);
    let b0 = b.bvar(0);
    // @Eq.rec.{1, 1} Bool true (fun x _ => Bool) (a (Eq.refl Bool true)) true = a
    let eq_tx = b.apps(eq1, &[bc, tc, b0]);
    let motive = b.lams(&[bc, eq_tx], bc);
    let minor = b.app(b0, b.apps(refl1, &[bc, tc]));
    let lhs = b.apps(b.cnst(eq_rec, &[l1, l1]), &[bc, tc, motive, minor, tc]);
    let thm_ty = b.forall(fn_ty, b.apps(eq1, &[fn_ty, lhs, b0]));
    let thm_val = b.lam(fn_ty, b.apps(refl1, &[fn_ty, b0]));
    let thm_n = b.name(&["etaRuleK"]);
    b.add_thm(thm_n, &[], thm_ty, thm_val);
    b.finish()
}

fn build_and_major_no_whnf() -> String {
    let b = ExportBuilder::new(true);
    let (eq, refl, eq_rec) = b.add_eq();
    let (tr, tr_intro, _) = b.add_true();
    let (and, and_intro, and_rec) = b.add_and(
        "And",
        IndFlags {
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
            ..Default::default()
        },
    );
    let (nat, zero, succ, _) = b.add_nat();

    let prop = b.sort(0);
    let l1 = b.l_succ(0);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let eq0 = b.cnst(eq, &[0]);
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let eq_rec_10 = b.cnst(eq_rec, &[l1, 0]);
    let tr_c = b.cnst(tr, &[]);
    let intro_c = b.cnst(tr_intro, &[]);
    let and_c = b.cnst(and, &[]);
    let and_intro_c = b.cnst(and_intro, &[]);
    let and_rec_c = b.cnst(and_rec, &[l1]);
    let nc = b.cnst(nat, &[]);
    let one = b.app(b.cnst(succ, &[]), b.cnst(zero, &[]));

    // Coquand's non-normalizing proof term `Omega : ∀ A : Prop, A -> A` via `axiom tautext`
    // axiom tautext : ∀ (A B : Prop), A -> B -> Eq.{1} Prop A B
    let tautext = b.name(&["tautext"]);
    let tautext_ty = b.pis(&[prop, prop, b1, b1], b.apps(eq1, &[prop, b.bvar(3), b2]));
    b.add_axiom(tautext, &[], tautext_ty);
    let tautext_c = b.cnst(tautext, &[]);

    // def True' : Prop := ∀ (A : Prop), A -> A
    let tp = b.name(&["TrueP"]);
    let tp_body = b.pis(&[prop, b0], b1);
    b.add_def(tp, &[], prop, tp_body, "\"abbrev\"");
    let tp_c = b.cnst(tp, &[]);

    // def delta : True' -> True' := fun z => z (True' -> True') (fun x : True' => x) z
    let delta = b.name(&["delta"]);
    let tp_arr = b.forall(tp_c, tp_c);
    let id_tp = b.lam(tp_c, b0);
    let delta_val = b.lam(tp_c, b.apps(b0, &[tp_arr, id_tp, b0]));
    b.add_def(delta, &[], tp_arr, delta_val, "\"abbrev\"");
    let delta_c = b.cnst(delta, &[]);

    // def omega : True' := fun A a => Eq.rec.{0, 1} Prop (True' -> True') (fun X _ => X) delta A (tautext (True' -> True') A (fun x => x) a)
    let omega = b.name(&["omega"]);
    let eq_rec_01 = b.cnst(eq_rec, &[0, l1]);
    let cast_motive = b.lams(&[prop, b.apps(eq1, &[prop, tp_arr, b0])], b1);
    let taut_app = b.apps(tautext_c, &[tp_arr, b1, id_tp, b0]);
    let omega_val = b.lams(
        &[prop, b0],
        b.apps(
            eq_rec_01,
            &[prop, tp_arr, cast_motive, delta_c, b1, taut_app],
        ),
    );
    b.add_def(omega, &[], tp_c, omega_val, "\"abbrev\"");
    let omega_c = b.cnst(omega, &[]);

    // def Omega : True' := delta omega  (has NO WHNF!)
    let big_omega = b.name(&["Omega"]);
    b.add_def(big_omega, &[], tp_c, b.app(delta_c, omega_c), "\"abbrev\"");
    let big_omega_c = b.cnst(big_omega, &[]);

    // Theorem 1 (`#15371` And.rec): And.rec True True (fun _ => Nat) (fun _ _ => 1) (Omega (And True True) (And.intro True True True.intro True.intro)) = 1
    let and_tt = b.apps(and_c, &[tr_c, tr_c]);
    let tt_val = b.apps(and_intro_c, &[tr_c, tr_c, intro_c, intro_c]);
    let div_and = b.apps(big_omega_c, &[and_tt, tt_val]);
    let lhs1 = b.apps(
        and_rec_c,
        &[
            tr_c,
            tr_c,
            b.lam(and_tt, nc),
            b.lams(&[tr_c, tr_c], one),
            div_and,
        ],
    );
    let thm1 = b.name(&["andMajorNoWhnf"]);
    b.add_thm(
        thm1,
        &[],
        b.apps(eq1, &[nc, lhs1, one]),
        b.apps(refl1, &[nc, one]),
    );

    // Theorem 2 (`#15371` And.rec iota): ∀ (P Q : Prop) (f : P -> Q -> Nat) (x : And P Q), And.rec P Q (fun _ => Nat) f x = f (proj% And 0 x) (proj% And 1 x)
    let and_pq = b.apps(and_c, &[b1, b0]);
    let f_ty = b.pis(&[b1, b1], nc);
    let and_pq2 = b.apps(and_c, &[b2, b1]);
    let lhs2 = b.apps(
        and_rec_c,
        &[
            b.bvar(3),
            b2,
            b.lam(b.apps(and_c, &[b.bvar(3), b2]), nc),
            b1,
            b0,
        ],
    );
    let rhs2 = b.apps(b1, &[b.proj(and, 0, b0), b.proj(and, 1, b0)]);
    let thm2 = b.name(&["andMajorEtaIota"]);
    b.add_thm(
        thm2,
        &[],
        b.pis(&[prop, prop, f_ty, and_pq2], b.apps(eq1, &[nc, lhs2, rhs2])),
        b.lams(&[prop, prop, f_ty, and_pq2], b.apps(refl1, &[nc, rhs2])),
    );

    let _ = (eq0, eq_rec_10, and_pq);
    b.finish()
}

#[test]
fn v320_partial_eta_and_prop_major_no_whnf() {
    assert_accepted_all("eta_ctor_320", &build_partial_ctor_eta(true, true));
    assert_rejected_all(
        "eta_ctor_310_rejected",
        &build_partial_ctor_eta(false, true),
        Some("TYPE_MISMATCH"),
    );
    assert_rejected_all(
        "eta_ctor_no_eta_320_rejected",
        &build_partial_ctor_eta(true, false),
        Some("TYPE_MISMATCH"),
    );

    assert_accepted_all(
        "eta_rec_struct_320",
        &build_partial_rec_eta_struct(true, true),
    );
    assert_rejected_all(
        "eta_rec_struct_310_rejected",
        &build_partial_rec_eta_struct(false, true),
        Some("TYPE_MISMATCH"),
    );
    assert_rejected_all(
        "eta_rec_no_eta_320_rejected",
        &build_partial_rec_eta_struct(true, false),
        Some("TYPE_MISMATCH"),
    );

    assert_accepted_all("eta_rule_k_320", &build_partial_rec_eta_k(true));
    assert_rejected_all(
        "eta_rule_k_310_rejected",
        &build_partial_rec_eta_k(false),
        Some("TYPE_MISMATCH"),
    );

    assert_accepted_all("and_major_no_whnf_and_iota_320", &build_and_major_no_whnf());
}

// ============================================================================
// 7. ByteArray Literals (#16917) & UTF-8 String Projections & Snapshot Fail-Closed
// ============================================================================

#[test]
fn v320_byte_array_literals_and_string_utf8() {
    let b = ExportBuilder::new(true);
    let p = b.add_byte_array_and_string_prelude();
    let l1 = b.l_succ(0);
    let eq1 = b.cnst(p.eq, &[l1]);
    let refl1 = b.cnst(p.refl, &[l1]);
    let nc = b.cnst(p.nat, &[]);
    let bac = b.cnst(p.ba, &[]);
    let u8c = b.cnst(p.uint8, &[]);
    let arr_u8 = b.app(b.cnst(p.array, &[0]), u8c);
    let size_c = b.cnst(p.ba_size, &[]);
    let get_c = b.cnst(p.ba_get, &[]);
    let str_c = b.cnst(p.string, &[]);

    let b_abc = b.byte_array_val(b"abc");
    let b_empty = b.byte_array_val(b"");
    let b_hex = b.byte_array_val(&[0x00, 0x7f, 0x80, 0xff]);
    let b_01ff = b.byte_array_val(&[0x01, 0xff]);
    let b_escaped = b.byte_array_val_raw("\"\\u0061b\""); // 0xab = 171

    // 1. ByteArray.size
    let n0 = b.nat_val("0");
    let n1 = b.nat_val("1");
    let n3 = b.nat_val("3");
    let n98 = b.nat_val("98");
    let n171 = b.nat_val("171");
    let n255 = b.nat_val("255");
    let n_huge = b.nat_val("1267650600228229401496703205376"); // 2^100

    let t1 = b.name(&["baSizeAbc"]);
    b.add_thm(
        t1,
        &[],
        b.apps(eq1, &[nc, b.app(size_c, b_abc), n3]),
        b.apps(refl1, &[nc, n3]),
    );
    let t2 = b.name(&["baSizeEmpty"]);
    b.add_thm(
        t2,
        &[],
        b.apps(eq1, &[nc, b.app(size_c, b_empty), n0]),
        b.apps(refl1, &[nc, n0]),
    );

    // 2. ByteArray.getAsNat! (in-bounds, hex 00/7f/80/ff, oob small, oob BigUint, JSON escape)
    let t3 = b.name(&["baGetAbc1"]);
    b.add_thm(
        t3,
        &[],
        b.apps(eq1, &[nc, b.apps(get_c, &[b_abc, n1]), n98]),
        b.apps(refl1, &[nc, n98]),
    );
    let t4 = b.name(&["baGetHex3"]);
    b.add_thm(
        t4,
        &[],
        b.apps(eq1, &[nc, b.apps(get_c, &[b_hex, n3]), n255]),
        b.apps(refl1, &[nc, n255]),
    );
    let t5 = b.name(&["baGetOobSmall"]);
    b.add_thm(
        t5,
        &[],
        b.apps(eq1, &[nc, b.apps(get_c, &[b_abc, n3]), n0]),
        b.apps(refl1, &[nc, n0]),
    );
    let t6 = b.name(&["baGetOobBig"]);
    b.add_thm(
        t6,
        &[],
        b.apps(eq1, &[nc, b.apps(get_c, &[b_abc, n_huge]), n0]),
        b.apps(refl1, &[nc, n0]),
    );
    let t7 = b.name(&["baHexEscaped"]);
    b.add_thm(
        t7,
        &[],
        b.apps(eq1, &[nc, b.apps(get_c, &[b_escaped, n0]), n171]),
        b.apps(refl1, &[nc, n171]),
    );

    // 3. b"\x01\xff" = ByteArray.mk (Array.mk [UInt8.ofNat 1, UInt8.ofNat 255]) & proj% ByteArray 0
    let nil0 = b.app(b.cnst(p.nil, &[0]), u8c);
    let cons0 = b.cnst(p.cons, &[0]);
    let u8_on = b.cnst(p.uint8_of_nat, &[]);
    let u8_1 = b.app(u8_on, n1);
    let u8_255 = b.app(u8_on, n255);
    let list_1_255 = b.apps(cons0, &[u8c, u8_1, b.apps(cons0, &[u8c, u8_255, nil0])]);
    let arr_1_255 = b.apps(b.cnst(p.array_mk, &[0]), &[u8c, list_1_255]);
    let mk_1_255 = b.app(b.cnst(p.ba_mk, &[]), arr_1_255);

    let t8 = b.name(&["baMkEq"]);
    b.add_thm(
        t8,
        &[],
        b.apps(eq1, &[bac, b_01ff, mk_1_255]),
        b.apps(refl1, &[bac, b_01ff]),
    );
    let t9 = b.name(&["baProjData"]);
    b.add_thm(
        t9,
        &[],
        b.apps(eq1, &[arr_u8, b.proj(p.ba, 0, b_01ff), arr_1_255]),
        b.apps(refl1, &[arr_u8, arr_1_255]),
    );

    // 4. ByteArray.rec on byte array literal eta-expands to `proj% ByteArray 0 b"..."`
    let ba_rec_lhs = b.apps(
        b.cnst(p.ba_rec, &[l1]),
        &[b.lam(bac, arr_u8), b.lam(arr_u8, b.bvar(0)), b_01ff],
    );
    let t10 = b.name(&["baRecEta"]);
    b.add_thm(
        t10,
        &[],
        b.apps(eq1, &[arr_u8, ba_rec_lhs, arr_1_255]),
        b.apps(refl1, &[arr_u8, arr_1_255]),
    );

    // 5. String UTF-8 projection (`"aé".toByteArray = b"a\xc3\xa9"`, size = 3, and `"abc" = String.ofByteArray b"abc" h`)
    let s_ae = b.str_val("a\\u00e9");
    let b_ae_utf8 = b.byte_array_val(b"a\xc3\xa9");
    let t11 = b.name(&["strUtf8Proj"]);
    b.add_thm(
        t11,
        &[],
        b.apps(eq1, &[bac, b.proj(p.string, 0, s_ae), b_ae_utf8]),
        b.apps(refl1, &[bac, b_ae_utf8]),
    );
    let t12 = b.name(&["strUtf8Size"]);
    b.add_thm(
        t12,
        &[],
        b.apps(eq1, &[nc, b.app(size_c, b.proj(p.string, 0, s_ae)), n3]),
        b.apps(refl1, &[nc, n3]),
    );
    let s_abc = b.str_val("abc");
    let h_ty = b.app(b.cnst(p.is_utf8, &[]), b_abc);
    let t13 = b.name(&["strStructEta"]);
    let of_ba_abc = b.apps(b.cnst(p.str_of_ba, &[]), &[b_abc, b.bvar(0)]);
    b.add_thm(
        t13,
        &[],
        b.forall(h_ty, b.apps(eq1, &[str_c, s_abc, of_ba_abc])),
        b.lam(h_ty, b.apps(refl1, &[str_c, s_abc])),
    );

    let good_ndjson = b.finish();
    assert_accepted_all("v320_byte_array_good_suite", &good_ndjson);

    // 6. Snapshot fail-closed check for 3.2.0 arenas
    let arena = parse_ndjson(good_ndjson.as_bytes()).expect("3.2.0 arena parse");
    let tmp_snap = std::env::temp_dir().join(format!(
        "sieve_v320_snap_test_{}.flksnap",
        std::process::id()
    ));
    let snap_err = save_snapshot_file(
        &tmp_snap,
        &arena,
        &SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &[],
            provenance: &[],
            threads: 1,
        },
    )
    .unwrap_err();
    let _ = std::fs::remove_file(&tmp_snap);
    assert_eq!(
        snap_err.code, "UNSUPPORTED_SNAPSHOT",
        "saving 3.2.0 arena to .flksnap must fail closed with UNSUPPORTED_SNAPSHOT, got {snap_err:?}"
    );

    // 7. Negative ByteArray & String cases
    for (label, raw_tok) in [
        ("hex_upper", "\"AB\""),
        ("hex_odd", "\"abc\""),
        ("hex_non_hex", "\"zz\""),
        ("hex_prefix", "\"0xab\""),
        ("hex_array", "[171]"),
    ] {
        let bad = ExportBuilder::new(true);
        let _ = bad.byte_array_val_raw(raw_tok);
        assert_rejected_all(label, &bad.finish(), Some("PARSE_ERROR"));
    }

    // byteArrayVal in format 3.1.0 must fail
    {
        let bad31 = ExportBuilder::new(false);
        let _ = bad31.byte_array_val(b"ab");
        assert_rejected_all("byte_array_in_310", &bad31.finish(), None);
    }

    // Wrong size / wrong get / unequal literals / Latin-1 string bytes must reject with TYPE_MISMATCH
    for variant in ["size_wrong", "get_wrong", "ba_ne", "str_latin1"] {
        let bad = ExportBuilder::new(true);
        let p = bad.add_byte_array_and_string_prelude();
        let l1 = bad.l_succ(0);
        let eq1 = bad.cnst(p.eq, &[l1]);
        let refl1 = bad.cnst(p.refl, &[l1]);
        let nc = bad.cnst(p.nat, &[]);
        let bac = bad.cnst(p.ba, &[]);
        let size_c = bad.cnst(p.ba_size, &[]);
        let get_c = bad.cnst(p.ba_get, &[]);
        let thm = bad.name(&["badBa"]);
        let (ty, lhs, rhs) = match variant {
            "size_wrong" => {
                let b_abc = bad.byte_array_val(b"abc");
                let n4 = bad.nat_val("4");
                (nc, bad.app(size_c, b_abc), n4)
            }
            "get_wrong" => {
                let b_abc = bad.byte_array_val(b"abc");
                let n1 = bad.nat_val("1");
                let n97 = bad.nat_val("97");
                (nc, bad.apps(get_c, &[b_abc, n1]), n97)
            }
            "ba_ne" => {
                let b1 = bad.byte_array_val(b"ab");
                let b2 = bad.byte_array_val(b"ac");
                (bac, b1, b2)
            }
            "str_latin1" => {
                let s_ae = bad.str_val("a\\u00e9");
                let b_latin1 = bad.byte_array_val(&[b'a', 0xe9]);
                (bac, bad.proj(p.string, 0, s_ae), b_latin1)
            }
            _ => unreachable!(),
        };
        bad.add_thm(
            thm,
            &[],
            bad.apps(eq1, &[ty, lhs, rhs]),
            bad.apps(refl1, &[ty, rhs]),
        );
        assert_rejected_all(variant, &bad.finish(), Some("TYPE_MISMATCH"));
    }
}

// ============================================================================
// 8. PR #442 Soundness Hardening Regressions (Items 1, 2, 4)
// ============================================================================

#[test]
fn v320_forged_string_mk_and_byte_array_proj_rejected() {
    // 1. Legacy `String.mk : List.{0} Char -> String` MUST be rejected under format 3.2.0
    //    (prevents `proj% String 0 "a"` reducing to `Val::Bytes` with mismatched type `List Char`).
    {
        let b = ExportBuilder::new(true);
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let l_u1 = b.l_succ(lu);
        let type_u = b.sort(l_u1);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let list = b.name(&["List"]);
        let nil = b.name(&["List", "nil"]);
        let cons = b.name(&["List", "cons"]);
        let char_n = b.name(&["Char"]);
        b.add_axiom(list, &[u], b.forall(type_u, type_u));
        b.add_axiom(nil, &[u], b.forall(type_u, b.app(b.cnst(list, &[lu]), b0)));
        b.add_axiom(
            cons,
            &[u],
            b.pis(
                &[type_u, b0, b.app(b.cnst(list, &[lu]), b1)],
                b.app(b.cnst(list, &[lu]), b2),
            ),
        );
        b.add_axiom(char_n, &[], type0);

        let string = b.name(&["String"]);
        let smk = b.name(&["String", "mk"]);
        let srec = b.name(&["String", "rec"]);
        let str_c = b.cnst(string, &[]);
        let smk_c = b.cnst(smk, &[]);
        let list_char = b.app(b.cnst(list, &[0]), b.cnst(char_n, &[]));
        let sm_ty = b.forall(str_c, b.sort(lu));
        let smin_ty = b.forall(list_char, b.app(b1, b.app(smk_c, b0)));
        let srec_ty = b.pis(&[sm_ty, smin_ty, str_c], b.app(b2, b0));
        let srhs = b.lams(&[sm_ty, smin_ty, list_char], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: string,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![string],
                ctors: vec![smk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: smk,
                lparams: vec![],
                ty: b.forall(list_char, str_c),
                induct: string,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: srec,
                lparams: vec![u],
                ty: srec_ty,
                all: vec![string],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: smk,
                    nfields: 1,
                    rhs: srhs,
                }],
                k: false,
            }],
        );
        let d = b.name(&["badStrProj"]);
        let s_lit = b.str_val("a");
        b.add_def(d, &[], list_char, b.proj(string, 0, s_lit), "\"abbrev\"");
        assert_rejected_all(
            "v320_legacy_string_mk_rejected",
            &b.finish(),
            Some("INVALID_STRING"),
        );
    }

    // 2. Forged `structure ByteArray where mk (x : Nat)` + `axiom Array.mk.{u} : Nat` MUST reject.
    {
        let b = ExportBuilder::new(true);
        let (nat, _, _, _) = b.add_nat();
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let nc = b.cnst(nat, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let arr_mk = b.name(&["Array", "mk"]);
        b.add_axiom(arr_mk, &[u], nc);

        let ba = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let bac = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let m_ty = b.forall(bac, b.sort(lu));
        let min_ty = b.forall(nc, b.app(b1, b.app(ba_mk_c, b0)));
        let rec_ty = b.pis(&[m_ty, min_ty, bac], b.app(b2, b0));
        let rhs = b.lams(&[m_ty, min_ty, nc], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: b.forall(nc, bac),
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs,
                }],
                k: false,
            }],
        );
        let d = b.name(&["badBaProj"]);
        let lit = b.byte_array_val(b"a");
        b.add_def(d, &[], nc, b.proj(ba, 0, lit), "\"abbrev\"");
        assert_rejected_all(
            "v320_forged_byte_array_ctor_nat_rejected",
            &b.finish(),
            Some("INVALID_BYTE_ARRAY"),
        );
    }

    // 3. Canonical `ByteArray.mk : Array.{0} UInt8 -> ByteArray` + forged `axiom Array.mk.{u} : Nat`
    //    MUST reject when projecting `proj% ByteArray 0 b"a"`.
    {
        let b = ExportBuilder::new(true);
        let (eq, refl, _) = b.add_eq();
        let (nat, _, _, _) = b.add_nat();
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let l_u1 = b.l_succ(lu);
        let type_u = b.sort(l_u1);
        let nc = b.cnst(nat, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let list = b.name(&["List"]);
        let nil = b.name(&["List", "nil"]);
        let cons = b.name(&["List", "cons"]);
        b.add_axiom(list, &[u], b.forall(type_u, type_u));
        b.add_axiom(nil, &[u], b.forall(type_u, b.app(b.cnst(list, &[lu]), b0)));
        b.add_axiom(
            cons,
            &[u],
            b.pis(
                &[type_u, b0, b.app(b.cnst(list, &[lu]), b1)],
                b.app(b.cnst(list, &[lu]), b2),
            ),
        );

        let arr = b.name(&["Array"]);
        let arr_mk = b.name(&["Array", "mk"]);
        b.add_axiom(arr, &[u], b.forall(type_u, type_u));
        b.add_axiom(arr_mk, &[u], nc); // FORGED Array.mk : Nat!

        let u8 = b.name(&["UInt8"]);
        let u8_on = b.name(&["UInt8", "ofNat"]);
        let u8c = b.cnst(u8, &[]);
        b.add_axiom(u8, &[], type0);
        b.add_axiom(u8_on, &[], b.forall(nc, u8c));

        let ba = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let bac = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let arr0_u8 = b.app(b.cnst(arr, &[0]), u8c);
        let m_ty = b.forall(bac, b.sort(lu));
        let min_ty = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
        let rec_ty = b.pis(&[m_ty, min_ty, bac], b.app(b2, b0));
        let rhs = b.lams(&[m_ty, min_ty, arr0_u8], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: b.forall(arr0_u8, bac),
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: rec_ty,
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs,
                }],
                k: false,
            }],
        );
        // Trigger `proj% ByteArray 0 b"a"` reduction during equality check.
        let lit = b.byte_array_val(b"a");
        let eq1 = b.cnst(eq, &[l1]);
        let refl1 = b.cnst(refl, &[l1]);
        let dummy = b.name(&["dummyArr"]);
        b.add_axiom(dummy, &[], arr0_u8);
        let dummy_c = b.cnst(dummy, &[]);
        let thm = b.name(&["triggerBadArrayMk"]);
        b.add_thm(
            thm,
            &[],
            b.apps(eq1, &[arr0_u8, b.proj(ba, 0, lit), dummy_c]),
            b.apps(refl1, &[arr0_u8, dummy_c]),
        );
        assert_rejected_all(
            "v320_forged_array_mk_signature_rejected",
            &b.finish(),
            Some("INVALID_BYTE_ARRAY"),
        );
    }
}

fn build_byte_array_audit_fixture(size_mode: &str, get_mode: &str) -> String {
    let b = ExportBuilder::new(true);
    let (nat, zero, succ, nat_rec) = b.add_nat();
    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let prop = b.sort(0);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let l_u1 = b.l_succ(lu);
    let type_u = b.sort(l_u1);
    let sv = b.sort(lv);
    let su = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);

    let nc = b.cnst(nat, &[]);
    let zc = b.cnst(zero, &[]);
    let sc = b.cnst(succ, &[]);
    let nrec1 = b.cnst(nat_rec, &[l1]);

    // Canonical `Nat.add`, `Nat.mul`, `Nat.pow`
    let add = b.name(&["Nat", "add"]);
    let add_ty = b.pis(&[nc, nc], nc);
    let add_val = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[b.lam(nc, nc), b1, b.lams(&[nc, nc], b.app(sc, b0)), b0],
        ),
    );
    b.add_def(add, &[], add_ty, add_val, "\"abbrev\"");
    let add_c = b.cnst(add, &[]);

    let mul = b.name(&["Nat", "mul"]);
    let mul_val = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                b.lam(nc, nc),
                zc,
                b.lams(&[nc, nc], b.apps(add_c, &[b0, b3])),
                b0,
            ],
        ),
    );
    b.add_def(mul, &[], add_ty, mul_val, "\"abbrev\"");
    let mul_c = b.cnst(mul, &[]);

    let one = b.app(sc, zc);
    let pow = b.name(&["Nat", "pow"]);
    let pow_val = b.lams(
        &[nc, nc],
        b.apps(
            nrec1,
            &[
                b.lam(nc, nc),
                one,
                b.lams(&[nc, nc], b.apps(mul_c, &[b0, b3])),
                b0,
            ],
        ),
    );
    b.add_def(pow, &[], add_ty, pow_val, "\"abbrev\"");
    let pow_c = b.cnst(pow, &[]);

    // Canonical `Nat.le`
    let le = b.name(&["Nat", "le"]);
    let le_refl = b.name(&["Nat", "le", "refl"]);
    let le_step = b.name(&["Nat", "le", "step"]);
    let le_rec = b.name(&["Nat", "le", "rec"]);
    let lec = b.cnst(le, &[]);
    let le_ty = b.pis(&[nc, nc], prop);
    let le_refl_ty = b.forall(nc, b.apps(lec, &[b0, b0]));
    let le_step_ty = b.pis(
        &[nc, nc, b.apps(lec, &[b1, b0])],
        b.apps(lec, &[b2, b.app(sc, b1)]),
    );
    let le_m_ty = b.pis(&[nc, b.apps(lec, &[b1, b0])], prop);
    let le_mr_ty = b.apps(b0, &[b1, b.app(b.cnst(le_refl, &[]), b1)]);
    let le_ms_ty = b.pis(
        &[nc, b.apps(lec, &[b3, b0]), b.apps(b3, &[b1, b0])],
        b.apps(
            b4,
            &[b.app(sc, b2), b.apps(b.cnst(le_step, &[]), &[b5, b2, b1])],
        ),
    );
    let le_rec_ty = b.pis(
        &[nc, le_m_ty, le_mr_ty, le_ms_ty, nc, b.apps(lec, &[b4, b0])],
        b.apps(b4, &[b1, b0]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: le,
            lparams: vec![],
            ty: le_ty,
            num_params: 1,
            num_indices: 1,
            all: vec![le],
            ctors: vec![le_refl, le_step],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                is_impredicative: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: le_refl,
                lparams: vec![],
                ty: le_refl_ty,
                induct: le,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
            },
            CtorSpec {
                name: le_step,
                lparams: vec![],
                ty: le_step_ty,
                induct: le,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
            },
        ],
        &[RecSpec {
            name: le_rec,
            lparams: vec![],
            ty: le_rec_ty,
            all: vec![le],
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 2,
            rules: vec![],
            k: false,
        }],
    );

    // Canonical `Fin`
    let fin = b.name(&["Fin"]);
    let fin_mk = b.name(&["Fin", "mk"]);
    let fin_rec = b.name(&["Fin", "rec"]);
    let fin_c = b.cnst(fin, &[]);
    let fin_mk_c = b.cnst(fin_mk, &[]);
    let fin_ty = b.forall(nc, type0);
    let fin_lt = b.apps(lec, &[b.app(sc, b0), b1]);
    let fin_mk_ty = b.pis(&[nc, nc, fin_lt], b.app(fin_c, b2));
    let fin_m_ty = b.forall(b.app(fin_c, b0), su);
    let fin_min_ty = b.pis(
        &[nc, b.apps(lec, &[b.app(sc, b0), b2])],
        b.app(b2, b.apps(fin_mk_c, &[b3, b1, b0])),
    );
    let fin_rec_ty = b.pis(&[nc, fin_m_ty, fin_min_ty, b.app(fin_c, b2)], b.app(b2, b0));
    let fin_rhs = b.lams(
        &[
            nc,
            fin_m_ty,
            fin_min_ty,
            nc,
            b.apps(lec, &[b.app(sc, b0), b3]),
        ],
        b.apps(b2, &[b1, b0]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: fin,
            lparams: vec![],
            ty: fin_ty,
            num_params: 1,
            num_indices: 0,
            all: vec![fin],
            ctors: vec![fin_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: fin_mk,
            lparams: vec![],
            ty: fin_mk_ty,
            induct: fin,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
        }],
        &[RecSpec {
            name: fin_rec,
            lparams: vec![u],
            ty: fin_rec_ty,
            all: vec![fin],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: fin_mk,
                nfields: 2,
                rhs: fin_rhs,
            }],
            k: false,
        }],
    );

    // Canonical `BitVec`
    let bv = b.name(&["BitVec"]);
    let bv_of_fin = b.name(&["BitVec", "ofFin"]);
    let bv_rec = b.name(&["BitVec", "rec"]);
    let bv_c = b.cnst(bv, &[]);
    let bv_of_fin_c = b.cnst(bv_of_fin, &[]);
    let two = b.app(sc, one);
    let fin_2pw = b.app(fin_c, b.apps(pow_c, &[two, b0]));
    let bv_of_fin_ty = b.pis(&[nc, fin_2pw], b.app(bv_c, b1));
    let bv_m_ty = b.forall(b.app(bv_c, b0), su);
    let fin_2pw1 = b.app(fin_c, b.apps(pow_c, &[two, b1]));
    let bv_min_ty = b.forall(fin_2pw1, b.app(b1, b.apps(bv_of_fin_c, &[b2, b0])));
    let bv_rec_ty = b.pis(&[nc, bv_m_ty, bv_min_ty, b.app(bv_c, b2)], b.app(b2, b0));
    let bv_rhs = b.lams(
        &[
            nc,
            bv_m_ty,
            bv_min_ty,
            b.app(fin_c, b.apps(pow_c, &[two, b2])),
        ],
        b.app(b1, b0),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: bv,
            lparams: vec![],
            ty: b.forall(nc, type0),
            num_params: 1,
            num_indices: 0,
            all: vec![bv],
            ctors: vec![bv_of_fin],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: bv_of_fin,
            lparams: vec![],
            ty: bv_of_fin_ty,
            induct: bv,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: bv_rec,
            lparams: vec![u],
            ty: bv_rec_ty,
            all: vec![bv],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: bv_of_fin,
                nfields: 1,
                rhs: bv_rhs,
            }],
            k: false,
        }],
    );

    // Canonical `UInt8`
    let u8 = b.name(&["UInt8"]);
    let u8_of_bv = b.name(&["UInt8", "ofBitVec"]);
    let u8_rec = b.name(&["UInt8", "rec"]);
    let u8_c = b.cnst(u8, &[]);
    let u8_of_bv_c = b.cnst(u8_of_bv, &[]);
    let n8 = b.nat_val("8");
    let bv8 = b.app(bv_c, n8);
    let u8_m_ty = b.forall(u8_c, su);
    let u8_min_ty = b.forall(bv8, b.app(b1, b.app(u8_of_bv_c, b0)));
    let u8_rec_ty = b.pis(&[u8_m_ty, u8_min_ty, u8_c], b.app(b2, b0));
    let u8_rhs = b.lams(&[u8_m_ty, u8_min_ty, bv8], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: u8,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![u8],
            ctors: vec![u8_of_bv],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: u8_of_bv,
            lparams: vec![],
            ty: b.forall(bv8, u8_c),
            induct: u8,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
        }],
        &[RecSpec {
            name: u8_rec,
            lparams: vec![u],
            ty: u8_rec_ty,
            all: vec![u8],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: u8_of_bv,
                nfields: 1,
                rhs: u8_rhs,
            }],
            k: false,
        }],
    );

    // Canonical `List.{u}`, `Array.{u}`, `ByteArray`
    let list = b.name(&["List"]);
    let nil = b.name(&["List", "nil"]);
    let cons = b.name(&["List", "cons"]);
    let list_rec = b.name(&["List", "rec"]);
    let list_c = b.cnst(list, &[lu]);
    let nil_c = b.cnst(nil, &[lu]);
    let cons_c = b.cnst(cons, &[lu]);
    let list_rec_c = b.cnst(list_rec, &[lv, lu]);
    let list_a = b.app(list_c, b0);
    let list_a1 = b.app(list_c, b1);
    let list_a2 = b.app(list_c, b2);
    let list_a3 = b.app(list_c, b3);
    let lm_ty = b.forall(list_a, sv);
    let lmn_ty = b.app(b0, b.app(nil_c, b1));
    let lmc_ty = b.pis(
        &[b2, list_a3, b.app(b3, b0)],
        b.app(b4, b.apps(cons_c, &[b5, b2, b1])),
    );
    let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
    let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
    let lrhs_cons = b.lams(
        &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_c, b4)],
        b.apps(b2, &[b1, b0, b.apps(list_rec_c, &[b5, b4, b3, b2, b0])]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: list,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![list],
            ctors: vec![nil, cons],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: nil,
                lparams: vec![u],
                ty: b.forall(type_u, list_a),
                induct: list,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
            },
            CtorSpec {
                name: cons,
                lparams: vec![u],
                ty: b.pis(&[type_u, b0, list_a1], list_a2),
                induct: list,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
            },
        ],
        &[RecSpec {
            name: list_rec,
            lparams: vec![v, u],
            ty: lrec_ty,
            all: vec![list],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: nil,
                    nfields: 0,
                    rhs: lrhs_nil,
                },
                RecRuleSpec {
                    ctor: cons,
                    nfields: 2,
                    rhs: lrhs_cons,
                },
            ],
            k: false,
        }],
    );

    let array = b.name(&["Array"]);
    let array_mk = b.name(&["Array", "mk"]);
    let array_rec = b.name(&["Array", "rec"]);
    let array_c = b.cnst(array, &[lu]);
    let array_mk_c = b.cnst(array_mk, &[lu]);
    let am_ty = b.forall(b.app(array_c, b0), sv);
    let amin_ty = b.forall(list_a1, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
    let arec_ty = b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0));
    let arhs = b.lams(&[type_u, am_ty, amin_ty, list_a2], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: array,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![array],
            ctors: vec![array_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: array_mk,
            lparams: vec![u],
            ty: b.pis(&[type_u, list_a], b.app(array_c, b1)),
            induct: array,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: array_rec,
            lparams: vec![v, u],
            ty: arec_ty,
            all: vec![array],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: array_mk,
                nfields: 1,
                rhs: arhs,
            }],
            k: false,
        }],
    );

    let ba = b.name(&["ByteArray"]);
    let ba_mk = b.name(&["ByteArray", "mk"]);
    let ba_rec = b.name(&["ByteArray", "rec"]);
    let ba_c = b.cnst(ba, &[]);
    let ba_mk_c = b.cnst(ba_mk, &[]);
    let arr0_u8 = b.app(b.cnst(array, &[0]), u8_c);
    let ba_m_ty = b.forall(ba_c, su);
    let ba_min_ty = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
    let ba_rec_ty = b.pis(&[ba_m_ty, ba_min_ty, ba_c], b.app(b2, b0));
    let ba_rhs = b.lams(&[ba_m_ty, ba_min_ty, arr0_u8], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: ba,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![ba],
            ctors: vec![ba_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: ba_mk,
            lparams: vec![],
            ty: b.forall(arr0_u8, ba_c),
            induct: ba,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
        }],
        &[RecSpec {
            name: ba_rec,
            lparams: vec![u],
            ty: ba_rec_ty,
            all: vec![ba],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: ba_mk,
                nfields: 1,
                rhs: ba_rhs,
            }],
            k: false,
        }],
    );

    let list0_u8 = b.app(b.cnst(list, &[0]), u8_c);
    let list_rec_10 = b.cnst(list_rec, &[l1, 0]);
    let ba_to_list = b.proj(array, 0, b.proj(ba, 0, b0));

    // `ByteArray.size`
    let ba_size = b.name(&["ByteArray", "size"]);
    let ba_size_val = match size_mode {
        "canonical" => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8_c,
                    b.lam(list0_u8, nc),
                    zc,
                    b.lams(&[u8_c, list0_u8, nc], b.app(sc, b0)),
                    ba_to_list,
                ],
            ),
        ),
        "forged_zero" => b.lam(ba_c, zc),
        other => panic!("unknown size_mode {other}"),
    };
    b.add_def(ba_size, &[], b.forall(ba_c, nc), ba_size_val, "\"abbrev\"");

    // `ByteArray.getAsNat!`
    let ba_get = b.name(&["ByteArray", "getAsNat!"]);
    let nat_to_nat = b.forall(nc, nc);
    let b_to_nat = b.proj(fin, 0, b.proj(bv, 0, b.proj(u8, 0, b2)));
    let ba_get_val = match get_mode {
        "canonical" => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8_c,
                    b.lam(list0_u8, nat_to_nat),
                    b.lam(nc, zc),
                    b.lams(
                        &[u8_c, list0_u8, nat_to_nat],
                        b.lam(
                            nc,
                            b.apps(
                                nrec1,
                                &[
                                    b.lam(nc, nc),
                                    b.proj(fin, 0, b.proj(bv, 0, b.proj(u8, 0, b3))),
                                    b.lams(&[nc, nc], b.app(b3, b1)),
                                    b0,
                                ],
                            ),
                        ),
                    ),
                    ba_to_list,
                ],
            ),
        ),
        "forged_zero" => b.lams(&[ba_c, nc], zc),
        "forged_nil_one" => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8_c,
                    b.lam(list0_u8, nat_to_nat),
                    b.lam(nc, one),
                    b.lams(
                        &[u8_c, list0_u8, nat_to_nat],
                        b.lam(
                            nc,
                            b.apps(
                                nrec1,
                                &[
                                    b.lam(nc, nc),
                                    b.proj(fin, 0, b.proj(bv, 0, b.proj(u8, 0, b3))),
                                    b.lams(&[nc, nc], b.app(b3, b1)),
                                    b0,
                                ],
                            ),
                        ),
                    ),
                    ba_to_list,
                ],
            ),
        ),
        "forged_step_zero" => b.lam(
            ba_c,
            b.apps(
                list_rec_10,
                &[
                    u8_c,
                    b.lam(list0_u8, nat_to_nat),
                    b.lam(nc, zc),
                    b.lams(
                        &[u8_c, list0_u8, nat_to_nat],
                        b.lam(
                            nc,
                            b.apps(
                                nrec1,
                                &[
                                    b.lam(nc, nc),
                                    b.proj(fin, 0, b.proj(bv, 0, b.proj(u8, 0, b3))),
                                    b.lams(&[nc, nc], zc),
                                    b0,
                                ],
                            ),
                        ),
                    ),
                    ba_to_list,
                ],
            ),
        ),
        other => panic!("unknown get_mode {other}"),
    };
    let _ = b_to_nat;
    b.add_def(
        ba_get,
        &[],
        b.pis(&[ba_c, nc], nc),
        ba_get_val,
        "\"abbrev\"",
    );
    b.finish()
}

#[test]
fn v320_verify_builtins_pins_byte_array_size_and_get_as_nat() {
    // 1. Canonical definitions pass BOTH kernel checking AND `verify_builtins` / `verify_builtins_direct`.
    let good = build_byte_array_audit_fixture("canonical", "canonical");
    assert_accepted_all("v320_ba_ops_canonical_kernel", &good);
    let arena = parse_ndjson(good.as_bytes()).expect("parse canonical ba ops arena");
    let rep_a = verify_builtins(&arena).expect("verify_builtins accepts canonical ByteArray ops");
    assert!(
        rep_a.verified_names.contains(&"ByteArray.size")
            && rep_a.verified_names.contains(&"ByteArray.getAsNat!"),
        "expected ByteArray.size and ByteArray.getAsNat! in report, got {:?}",
        rep_a.verified_names
    );
    let direct = parse_ndjson_direct(good.as_bytes(), CheckPolicy::StrictArena)
        .expect("parse canonical ba ops direct");
    let rep_d = verify_builtins_direct(&direct)
        .expect("verify_builtins_direct accepts canonical ByteArray ops");
    assert_eq!(rep_a, rep_d);

    // 2. Forged `ByteArray.size` and `ByteArray.getAsNat!` bodies MUST reject with `BUILTIN_PIN_VIOLATION`
    //    across BOTH `verify_builtins` and `verify_builtins_direct`!
    for (label, s_mode, g_mode) in [
        ("forged_size_zero", "forged_zero", "canonical"),
        ("forged_get_zero", "canonical", "forged_zero"),
        ("forged_get_nil_one", "canonical", "forged_nil_one"),
        ("forged_get_step_zero", "canonical", "forged_step_zero"),
    ] {
        let bad = build_byte_array_audit_fixture(s_mode, g_mode);
        assert_accepted_all(&format!("{label}_typechecks"), &bad);
        let a = parse_ndjson(bad.as_bytes()).expect("parse forged arena");
        let err_a = verify_builtins(&a)
            .expect_err(&format!("{label}: verify_builtins must reject forged body"));
        assert_eq!(err_a.code, "BUILTIN_PIN_VIOLATION", "{label}: {err_a:?}");
        let d = parse_ndjson_direct(bad.as_bytes(), CheckPolicy::StrictArena)
            .expect("parse forged direct");
        let err_d = verify_builtins_direct(&d).expect_err(&format!(
            "{label}: verify_builtins_direct must reject forged body"
        ));
        assert_eq!(err_d.code, "BUILTIN_PIN_VIOLATION", "{label}: {err_d:?}");
    }
}

#[test]
fn v320_partial_ctor_eta_through_def_wrapped_pi() {
    let b = ExportBuilder::new(true);
    let (eq, refl, _) = b.add_eq();
    let (tr, intro, _) = b.add_true();
    let (bool_n, _, _, _) = b.add_bool();
    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let su = b.sort(lu);
    let bc = b.cnst(bool_n, &[]);
    let tc = b.cnst(tr, &[]);
    let intro_c = b.cnst(intro, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    let ct = b.name(&["CtorEtaT"]);
    let mk = b.name(&["CtorEtaT", "mk"]);
    let rec = b.name(&["CtorEtaT", "rec"]);
    let ct_c = b.cnst(ct, &[]);
    let mk_c = b.cnst(mk, &[]);
    let m_ty = b.forall(ct_c, su);
    let min_ty = b.pis(&[bc, tc], b.app(b2, b.apps(mk_c, &[b1, b0])));
    let rec_ty = b.pis(&[m_ty, min_ty, ct_c], b.app(b2, b0));
    let rhs = b.lams(&[m_ty, min_ty, bc, tc], b.apps(b2, &[b1, b0]));
    b.add_inductive(
        &[IndTypeSpec {
            name: ct,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![ct],
            ctors: vec![mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: mk,
            lparams: vec![],
            ty: b.pis(&[bc, tc], ct_c),
            induct: ct,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: rec,
            lparams: vec![u],
            ty: rec_ty,
            all: vec![ct],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: mk,
                nfields: 2,
                rhs,
            }],
            k: false,
        }],
    );

    // Definition-wrapped function type `def WrappedFn : Type := True -> CtorEtaT`
    let wrapped = b.name(&["WrappedFn"]);
    b.add_def(wrapped, &[], type0, b.forall(tc, ct_c), "\"abbrev\"");
    let wrapped_c = b.cnst(wrapped, &[]);
    let eq1 = b.cnst(eq, &[l1]);
    let refl1 = b.cnst(refl, &[l1]);
    let x_intro = b.app(b0, intro_c);
    let lhs = b.app(mk_c, b.proj(ct, 0, x_intro));
    let thm = b.name(&["etaCtorWrapped"]);
    b.add_thm(
        thm,
        &[],
        b.forall(wrapped_c, b.apps(eq1, &[wrapped_c, lhs, b0])),
        b.lam(wrapped_c, b.apps(refl1, &[wrapped_c, b0])),
    );
    assert_accepted_all("v320_partial_ctor_eta_wrapped_pi", &b.finish());
}

#[test]
fn v320_issue423_forged_byte_array_and_uint8_of_nat_disabled_in_default_mode() {
    // 1. Forged `def ByteArray.size _ := 0`:
    //    - Trying to use native shortcut (`ByteArray.size b"abc" = 3`) MUST REJECT in default mode.
    //    - Benign theorem following delta unfolding (`ByteArray.size b"abc" = 0`) MUST ACCEPT in default mode!
    {
        let b_evil = ExportBuilder::new(true);
        let p = b_evil.add_byte_array_and_string_prelude_with(true, false, false);
        let l1 = b_evil.l_succ(0);
        let eq1 = b_evil.cnst(p.eq, &[l1]);
        let refl1 = b_evil.cnst(p.refl, &[l1]);
        let nc = b_evil.cnst(p.nat, &[]);
        let b_abc = b_evil.byte_array_val(b"abc");
        let n3 = b_evil.nat_val("3");
        let thm = b_evil.name(&["forgedSizeNativeMustFail"]);
        b_evil.add_thm(
            thm,
            &[],
            b_evil.apps(
                eq1,
                &[nc, b_evil.app(b_evil.cnst(p.ba_size, &[]), b_abc), n3],
            ),
            b_evil.apps(refl1, &[nc, n3]),
        );
        assert_rejected_all(
            "forged_ba_size_native",
            &b_evil.finish(),
            Some("TYPE_MISMATCH"),
        );

        let b_benign = ExportBuilder::new(true);
        let p = b_benign.add_byte_array_and_string_prelude_with(true, false, false);
        let l1 = b_benign.l_succ(0);
        let eq1 = b_benign.cnst(p.eq, &[l1]);
        let refl1 = b_benign.cnst(p.refl, &[l1]);
        let nc = b_benign.cnst(p.nat, &[]);
        let b_abc = b_benign.byte_array_val(b"abc");
        let n0 = b_benign.nat_val("0");
        let thm = b_benign.name(&["forgedSizeDeltaFallbackOk"]);
        b_benign.add_thm(
            thm,
            &[],
            b_benign.apps(
                eq1,
                &[nc, b_benign.app(b_benign.cnst(p.ba_size, &[]), b_abc), n0],
            ),
            b_benign.apps(refl1, &[nc, n0]),
        );
        assert_accepted_all("forged_ba_size_delta_fallback", &b_benign.finish());
    }

    // 2. Forged `def ByteArray.getAsNat! _ _ := 0`: native shortcut (`= 97`) MUST REJECT, delta (`= 0`) ACCEPTS.
    {
        let b_evil = ExportBuilder::new(true);
        let p = b_evil.add_byte_array_and_string_prelude_with(false, true, false);
        let l1 = b_evil.l_succ(0);
        let eq1 = b_evil.cnst(p.eq, &[l1]);
        let refl1 = b_evil.cnst(p.refl, &[l1]);
        let nc = b_evil.cnst(p.nat, &[]);
        let b_a = b_evil.byte_array_val(b"a");
        let n0 = b_evil.nat_val("0");
        let n97 = b_evil.nat_val("97");
        let thm = b_evil.name(&["forgedGetNativeMustFail"]);
        b_evil.add_thm(
            thm,
            &[],
            b_evil.apps(
                eq1,
                &[nc, b_evil.apps(b_evil.cnst(p.ba_get, &[]), &[b_a, n0]), n97],
            ),
            b_evil.apps(refl1, &[nc, n97]),
        );
        assert_rejected_all(
            "forged_ba_get_native",
            &b_evil.finish(),
            Some("TYPE_MISMATCH"),
        );
    }

    // 3. Canonical `ByteArray.getAsNat!` + FORGED `def UInt8.ofNat _ := 0`:
    //    `byteArrayVal "61"` expands via `UInt8.ofNat 97` which unfolds to 0; native `ByteArray.getAsNat!`
    //    MUST be disabled so `97 = 0` CANNOT be proved in default mode (while delta `= 0` accepts)!
    {
        let b_evil = ExportBuilder::new(true);
        let p = b_evil.add_byte_array_and_string_prelude_with(false, false, true);
        let l1 = b_evil.l_succ(0);
        let eq1 = b_evil.cnst(p.eq, &[l1]);
        let refl1 = b_evil.cnst(p.refl, &[l1]);
        let nc = b_evil.cnst(p.nat, &[]);
        let b_a = b_evil.byte_array_val(b"a");
        let n0 = b_evil.nat_val("0");
        let n97 = b_evil.nat_val("97");
        let thm = b_evil.name(&["forgedUInt8OfNatGetMustFail"]);
        b_evil.add_thm(
            thm,
            &[],
            b_evil.apps(
                eq1,
                &[nc, b_evil.apps(b_evil.cnst(p.ba_get, &[]), &[b_a, n0]), n97],
            ),
            b_evil.apps(refl1, &[nc, n97]),
        );
        assert_rejected_all(
            "forged_uint8_of_nat_blocks_ba_get_shortcut",
            &b_evil.finish(),
            Some("TYPE_MISMATCH"),
        );

        let b_delta = ExportBuilder::new(true);
        let p = b_delta.add_byte_array_and_string_prelude_with(false, false, true);
        let l1 = b_delta.l_succ(0);
        let eq1 = b_delta.cnst(p.eq, &[l1]);
        let refl1 = b_delta.cnst(p.refl, &[l1]);
        let nc = b_delta.cnst(p.nat, &[]);
        let b_a = b_delta.byte_array_val(b"a");
        let n0 = b_delta.nat_val("0");
        let thm = b_delta.name(&["forgedUInt8OfNatDeltaOk"]);
        b_delta.add_thm(
            thm,
            &[],
            b_delta.apps(
                eq1,
                &[
                    nc,
                    b_delta.apps(b_delta.cnst(p.ba_get, &[]), &[b_a, n0]),
                    n0,
                ],
            ),
            b_delta.apps(refl1, &[nc, n0]),
        );
        assert_accepted_all("forged_uint8_of_nat_delta_fallback", &b_delta.finish());
    }

    // 4. Canonical `ByteArray.getAsNat!` declared BEFORE `UInt8.ofNat`:
    //    `certify_byte_array_ops` must enforce `u8_of_nat_ix < get_ix` so native `getAsNat!` does
    //    not fire at declarations between `ByteArray.getAsNat!` and `UInt8.ofNat` (where non-native
    //    `byteArrayVal` expansion must fail with `UNKNOWN_CONST UInt8.ofNat`).
    {
        let b_late = ExportBuilder::new(true);
        let _ = b_late.add_byte_array_and_string_prelude_opts(false, false, false, true);
        assert_rejected_all(
            "late_uint8_of_nat_blocks_ba_get_shortcut",
            &b_late.finish(),
            Some("UNKNOWN_CONST"),
        );
    }
}

/// Issue #586: Helper building `False : Prop` (0 constructors, large elimination).
fn add_false_decl(b: &ExportBuilder) -> (u32, u32) {
    let false_n = b.name(&["False"]);
    let false_rec = b.name(&["False", "rec"]);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let su = b.sort(lu);
    let prop = b.sort(0);
    let fc = b.cnst(false_n, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let motive_ty = b.forall(fc, su);
    let rec_ty = b.pis(&[motive_ty, fc], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: false_n,
            lparams: vec![],
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: vec![false_n],
            ctors: vec![],
            num_nested: 0,
            flags: IndFlags {
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[],
        &[RecSpec {
            name: false_rec,
            lparams: vec![u],
            ty: rec_ty,
            all: vec![false_n],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 0,
            rules: vec![],
            k: false,
        }],
    );
    (false_n, false_rec)
}

#[test]
fn issue586_forged_is_valid_utf8_ctor_rejected() {
    // 1. Exact #586 exploit: `inductive ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro (h : False)`
    //    with `String.ofByteArray` must be REJECTED (`INVALID_STRING`), preventing axiom-free `False`.
    let b = ExportBuilder::new(true);
    let (false_n, _) = add_false_decl(&b);
    let fc = b.cnst(false_n, &[]);
    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let prop = b.sort(0);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let su = b.sort(lu);
    let sv = b.sort(lv);
    let type_u = b.sort(b.l_succ(lu));
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);

    // Canonical `List`, `Array`, 0-field inhabited `UInt8`, `ByteArray`.
    let list = b.name(&["List"]);
    let nil = b.name(&["List", "nil"]);
    let cons = b.name(&["List", "cons"]);
    let list_rec = b.name(&["List", "rec"]);
    let list_c = b.cnst(list, &[lu]);
    let nil_c = b.cnst(nil, &[lu]);
    let cons_c = b.cnst(cons, &[lu]);
    let list_rec_c = b.cnst(list_rec, &[lv, lu]);
    let list_a = b.app(list_c, b0);
    let list_a1 = b.app(list_c, b1);
    let list_a2 = b.app(list_c, b2);
    let list_a3 = b.app(list_c, b3);
    let lm_ty = b.forall(list_a, sv);
    let lmn_ty = b.app(b0, b.app(nil_c, b1));
    let lmc_ty = b.pis(
        &[b2, list_a3, b.app(b3, b0)],
        b.app(b4, b.apps(cons_c, &[b5, b2, b1])),
    );
    let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
    let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
    let lrhs_cons = b.lams(
        &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_c, b4)],
        b.apps(b2, &[b1, b0, b.apps(list_rec_c, &[b5, b4, b3, b2, b0])]),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: list,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![list],
            ctors: vec![nil, cons],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: nil,
                lparams: vec![u],
                ty: b.forall(type_u, list_a),
                induct: list,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
            },
            CtorSpec {
                name: cons,
                lparams: vec![u],
                ty: b.pis(&[type_u, b0, list_a1], list_a2),
                induct: list,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
            },
        ],
        &[RecSpec {
            name: list_rec,
            lparams: vec![v, u],
            ty: lrec_ty,
            all: vec![list],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: nil,
                    nfields: 0,
                    rhs: lrhs_nil,
                },
                RecRuleSpec {
                    ctor: cons,
                    nfields: 2,
                    rhs: lrhs_cons,
                },
            ],
            k: false,
        }],
    );

    let array = b.name(&["Array"]);
    let array_mk = b.name(&["Array", "mk"]);
    let array_rec = b.name(&["Array", "rec"]);
    let array_c = b.cnst(array, &[lu]);
    let array_mk_c = b.cnst(array_mk, &[lu]);
    let am_ty = b.forall(b.app(array_c, b0), sv);
    let amin_ty = b.forall(list_a1, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
    let arec_ty = b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0));
    let arhs = b.lams(&[type_u, am_ty, amin_ty, list_a2], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: array,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![array],
            ctors: vec![array_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: array_mk,
            lparams: vec![u],
            ty: b.pis(&[type_u, list_a], b.app(array_c, b1)),
            induct: array,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: array_rec,
            lparams: vec![v, u],
            ty: arec_ty,
            all: vec![array],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: array_mk,
                nfields: 1,
                rhs: arhs,
            }],
            k: false,
        }],
    );

    let (u8_n, _, _) = b.add_unit_type(
        "UInt8",
        IndFlags {
            has_projections: true,
            has_eta: true,
            has_large_elim: true,
            ..Default::default()
        },
    );
    let u8_c = b.cnst(u8_n, &[]);
    let ba = b.name(&["ByteArray"]);
    let ba_mk = b.name(&["ByteArray", "mk"]);
    let ba_rec = b.name(&["ByteArray", "rec"]);
    let ba_c = b.cnst(ba, &[]);
    let ba_mk_c = b.cnst(ba_mk, &[]);
    let arr0_u8 = b.app(b.cnst(array, &[0]), u8_c);
    let ba_m_ty = b.forall(ba_c, su);
    let ba_min_ty = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
    let ba_rec_ty = b.pis(&[ba_m_ty, ba_min_ty, ba_c], b.app(b2, b0));
    let ba_rhs = b.lams(&[ba_m_ty, ba_min_ty, arr0_u8], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: ba,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![ba],
            ctors: vec![ba_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: ba_mk,
            lparams: vec![],
            ty: b.forall(arr0_u8, ba_c),
            induct: ba,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
        }],
        &[RecSpec {
            name: ba_rec,
            lparams: vec![u],
            ty: ba_rec_ty,
            all: vec![ba],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: ba_mk,
                nfields: 1,
                rhs: ba_rhs,
            }],
            k: false,
        }],
    );

    // Forged `ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro (h : False)`
    let utf8 = b.name(&["ByteArray", "IsValidUTF8"]);
    let utf8_intro = b.name(&["ByteArray", "IsValidUTF8", "intro"]);
    let utf8_rec = b.name(&["ByteArray", "IsValidUTF8", "rec"]);
    let utf8_c = b.cnst(utf8, &[]);
    let utf8_intro_c = b.cnst(utf8_intro, &[]);
    let utf8_b0 = b.app(utf8_c, b0);
    let utf8_b1 = b.app(utf8_c, b1);
    let utf8_b2 = b.app(utf8_c, b2);
    let um_ty = b.forall(utf8_b0, prop);
    let umin_ty = b.forall(fc, b.app(b1, b.apps(utf8_intro_c, &[b2, b0])));
    let urec_ty = b.pis(&[ba_c, um_ty, umin_ty, utf8_b2], b.app(b2, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: utf8,
            lparams: vec![],
            ty: b.forall(ba_c, prop),
            num_params: 1,
            num_indices: 0,
            all: vec![utf8],
            ctors: vec![utf8_intro],
            num_nested: 0,
            flags: IndFlags::default(),
        }],
        &[CtorSpec {
            name: utf8_intro,
            lparams: vec![],
            ty: b.pis(&[ba_c, fc], utf8_b1),
            induct: utf8,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: utf8_rec,
            lparams: vec![],
            ty: urec_ty,
            all: vec![utf8],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![],
            k: false,
        }],
    );

    let string = b.name(&["String"]);
    let str_of_ba = b.name(&["String", "ofByteArray"]);
    let str_rec = b.name(&["String", "rec"]);
    let str_c = b.cnst(string, &[]);
    let str_of_ba_c = b.cnst(str_of_ba, &[]);
    let sm_ty = b.forall(str_c, su);
    let smin_ty = b.pis(&[ba_c, utf8_b0], b.app(b2, b.apps(str_of_ba_c, &[b1, b0])));
    let srec_ty = b.pis(&[sm_ty, smin_ty, str_c], b.app(b2, b0));
    let srhs = b.lams(&[sm_ty, smin_ty, ba_c, utf8_b0], b.apps(b2, &[b1, b0]));
    b.add_inductive(
        &[IndTypeSpec {
            name: string,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![string],
            ctors: vec![str_of_ba],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: str_of_ba,
            lparams: vec![],
            ty: b.pis(&[ba_c, utf8_b0], str_c),
            induct: string,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: str_rec,
            lparams: vec![u],
            ty: srec_ty,
            all: vec![string],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: str_of_ba,
                nfields: 2,
                rhs: srhs,
            }],
            k: false,
        }],
    );

    let lit_a = b.str_val("a");
    let ba_proj = b.proj(string, 0, lit_a);
    let utf8_proj = b.proj(string, 1, lit_a);
    let exploit = b.name(&["exploit"]);
    let exploit_val = b.apps(
        b.cnst(utf8_rec, &[]),
        &[
            ba_proj,
            b.lam(b.app(utf8_c, ba_proj), fc),
            b.lam(fc, b0),
            utf8_proj,
        ],
    );
    b.add_thm(exploit, &[], fc, exploit_val);
    assert_rejected_all(
        "issue586_forged_utf8_ctor",
        &b.finish(),
        Some("INVALID_STRING"),
    );

    // 2. Positive case: trivially inhabited 0-field `ByteArray.IsValidUTF8.intro (b : ByteArray)`
    //    remains accepted.
    let b_ok = ExportBuilder::new(true);
    let p = b_ok.add_byte_array_and_string_prelude();
    let _ = p;
    let b_triv = ExportBuilder::new(true);
    let l1 = b_triv.l_succ(0);
    let type0 = b_triv.sort(l1);
    let prop = b_triv.sort(0);
    let u = b_triv.name(&["u"]);
    let lu = b_triv.l_param(u);
    let su = b_triv.sort(lu);
    let b0 = b_triv.bvar(0);
    let b1 = b_triv.bvar(1);
    let b2 = b_triv.bvar(2);
    let ba = b_triv.name(&["ByteArray"]);
    b_triv.add_axiom(ba, &[], type0);
    let ba_c = b_triv.cnst(ba, &[]);
    let utf8 = b_triv.name(&["ByteArray", "IsValidUTF8"]);
    let utf8_intro = b_triv.name(&["ByteArray", "IsValidUTF8", "intro"]);
    let utf8_rec = b_triv.name(&["ByteArray", "IsValidUTF8", "rec"]);
    let utf8_c = b_triv.cnst(utf8, &[]);
    let utf8_intro_c = b_triv.cnst(utf8_intro, &[]);
    let utf8_b0 = b_triv.app(utf8_c, b0);
    let um_ty = b_triv.forall(utf8_b0, su);
    let umin_ty = b_triv.app(b0, b_triv.app(utf8_intro_c, b1));
    let urec_ty = b_triv.pis(
        &[ba_c, um_ty, umin_ty, b_triv.app(utf8_c, b2)],
        b_triv.app(b2, b0),
    );
    let urhs = b_triv.lams(&[ba_c, um_ty, umin_ty], b0);
    b_triv.add_inductive(
        &[IndTypeSpec {
            name: utf8,
            lparams: vec![],
            ty: b_triv.forall(ba_c, prop),
            num_params: 1,
            num_indices: 0,
            all: vec![utf8],
            ctors: vec![utf8_intro],
            num_nested: 0,
            flags: IndFlags {
                is_k: true,
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: utf8_intro,
            lparams: vec![],
            ty: b_triv.forall(ba_c, utf8_b0),
            induct: utf8,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
        }],
        &[RecSpec {
            name: utf8_rec,
            lparams: vec![u],
            ty: urec_ty,
            all: vec![utf8],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: utf8_intro,
                nfields: 0,
                rhs: urhs,
            }],
            k: true,
        }],
    );
    let string = b_triv.name(&["String"]);
    let str_of_ba = b_triv.name(&["String", "ofByteArray"]);
    let str_rec = b_triv.name(&["String", "rec"]);
    let str_c = b_triv.cnst(string, &[]);
    let str_of_ba_c = b_triv.cnst(str_of_ba, &[]);
    let sm_ty = b_triv.forall(str_c, su);
    let smin_ty = b_triv.pis(
        &[ba_c, utf8_b0],
        b_triv.app(b2, b_triv.apps(str_of_ba_c, &[b1, b0])),
    );
    let srec_ty = b_triv.pis(&[sm_ty, smin_ty, str_c], b_triv.app(b2, b0));
    let srhs = b_triv.lams(&[sm_ty, smin_ty, ba_c, utf8_b0], b_triv.apps(b2, &[b1, b0]));
    b_triv.add_inductive(
        &[IndTypeSpec {
            name: string,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![string],
            ctors: vec![str_of_ba],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: str_of_ba,
            lparams: vec![],
            ty: b_triv.pis(&[ba_c, utf8_b0], str_c),
            induct: string,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: str_rec,
            lparams: vec![u],
            ty: srec_ty,
            all: vec![string],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: str_of_ba,
                nfields: 2,
                rhs: srhs,
            }],
            k: false,
        }],
    );
    let ok_def = b_triv.name(&["okStr"]);
    b_triv.add_def(ok_def, &[], str_c, b_triv.str_val("ok"), "\"abbrev\"");
    assert_accepted_all("issue586_trivial_utf8_intro_accepted", &b_triv.finish());
}

#[test]
fn issue586_non_v320_forged_byte_array_rejected() {
    // Format 3.1.0 (`!self.p.v320`, same code path as `KPRF\x01` / `--serve-kproof`):
    // `String.ofByteArray` with trivially inhabited `ByteArray.IsValidUTF8` but FORGED
    // `inductive ByteArray : Type 0 | mk (h : False)` MUST be rejected (`INVALID_STRING`).
    let b = ExportBuilder::new(false);
    let (false_n, _) = add_false_decl(&b);
    let fc = b.cnst(false_n, &[]);
    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let prop = b.sort(0);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let su = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    let ba = b.name(&["ByteArray"]);
    let ba_mk = b.name(&["ByteArray", "mk"]);
    let ba_rec = b.name(&["ByteArray", "rec"]);
    let ba_c = b.cnst(ba, &[]);
    let ba_mk_c = b.cnst(ba_mk, &[]);
    let ba_m_ty = b.forall(ba_c, su);
    let ba_min_ty = b.forall(fc, b.app(b1, b.app(ba_mk_c, b0)));
    let ba_rec_ty = b.pis(&[ba_m_ty, ba_min_ty, ba_c], b.app(b2, b0));
    let ba_rhs = b.lams(&[ba_m_ty, ba_min_ty, fc], b.app(b1, b0));
    b.add_inductive(
        &[IndTypeSpec {
            name: ba,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![ba],
            ctors: vec![ba_mk],
            num_nested: 0,
            flags: IndFlags::default(),
        }],
        &[CtorSpec {
            name: ba_mk,
            lparams: vec![],
            ty: b.forall(fc, ba_c),
            induct: ba,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
        }],
        &[RecSpec {
            name: ba_rec,
            lparams: vec![u],
            ty: ba_rec_ty,
            all: vec![ba],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: ba_mk,
                nfields: 1,
                rhs: ba_rhs,
            }],
            k: false,
        }],
    );

    let utf8 = b.name(&["ByteArray", "IsValidUTF8"]);
    let utf8_intro = b.name(&["ByteArray", "IsValidUTF8", "intro"]);
    let utf8_rec = b.name(&["ByteArray", "IsValidUTF8", "rec"]);
    let utf8_c = b.cnst(utf8, &[]);
    let utf8_intro_c = b.cnst(utf8_intro, &[]);
    let utf8_b0 = b.app(utf8_c, b0);
    let um_ty = b.forall(utf8_b0, su);
    let umin_ty = b.app(b0, b.app(utf8_intro_c, b1));
    let urec_ty = b.pis(&[ba_c, um_ty, umin_ty, b.app(utf8_c, b2)], b.app(b2, b0));
    let urhs = b.lams(&[ba_c, um_ty, umin_ty], b0);
    b.add_inductive(
        &[IndTypeSpec {
            name: utf8,
            lparams: vec![],
            ty: b.forall(ba_c, prop),
            num_params: 1,
            num_indices: 0,
            all: vec![utf8],
            ctors: vec![utf8_intro],
            num_nested: 0,
            flags: IndFlags::default(),
        }],
        &[CtorSpec {
            name: utf8_intro,
            lparams: vec![],
            ty: b.forall(ba_c, utf8_b0),
            induct: utf8,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
        }],
        &[RecSpec {
            name: utf8_rec,
            lparams: vec![u],
            ty: urec_ty,
            all: vec![utf8],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: utf8_intro,
                nfields: 0,
                rhs: urhs,
            }],
            k: true,
        }],
    );

    let string = b.name(&["String"]);
    let str_of_ba = b.name(&["String", "ofByteArray"]);
    let str_rec = b.name(&["String", "rec"]);
    let str_c = b.cnst(string, &[]);
    let str_of_ba_c = b.cnst(str_of_ba, &[]);
    let sm_ty = b.forall(str_c, su);
    let smin_ty = b.pis(&[ba_c, utf8_b0], b.app(b2, b.apps(str_of_ba_c, &[b1, b0])));
    let srec_ty = b.pis(&[sm_ty, smin_ty, str_c], b.app(b2, b0));
    let srhs = b.lams(&[sm_ty, smin_ty, ba_c, utf8_b0], b.apps(b2, &[b1, b0]));
    b.add_inductive(
        &[IndTypeSpec {
            name: string,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![string],
            ctors: vec![str_of_ba],
            num_nested: 0,
            flags: IndFlags::default(),
        }],
        &[CtorSpec {
            name: str_of_ba,
            lparams: vec![],
            ty: b.pis(&[ba_c, utf8_b0], str_c),
            induct: string,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: str_rec,
            lparams: vec![u],
            ty: srec_ty,
            all: vec![string],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: str_of_ba,
                nfields: 2,
                rhs: srhs,
            }],
            k: false,
        }],
    );

    let lit = b.str_val("boom");
    let ba_proj = b.proj(string, 0, lit);
    let exploit = b.name(&["exploitNonV320ByteArray"]);
    b.add_thm(exploit, &[], fc, b.proj(ba, 0, ba_proj));
    assert_rejected_all(
        "issue586_non_v320_forged_byte_array",
        &b.finish(),
        Some("INVALID_STRING"),
    );
}

#[test]
fn issue586_forged_array_and_uninhabited_uint8_rejected() {
    // 1. Forged `inductive Array (α : Type u) | mk (h : False)` under `ByteArray.mk : Array UInt8 -> ByteArray`
    //    must be rejected by `validate_byte_array`.
    {
        let b = ExportBuilder::new(true);
        let (false_n, _) = add_false_decl(&b);
        let fc = b.cnst(false_n, &[]);
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let su = b.sort(lu);
        let sv = b.sort(lv);
        let type_u = b.sort(b.l_succ(lu));
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let array = b.name(&["Array"]);
        let array_mk = b.name(&["Array", "mk"]);
        let array_rec = b.name(&["Array", "rec"]);
        let array_c = b.cnst(array, &[lu]);
        let array_mk_c = b.cnst(array_mk, &[lu]);
        let am_ty = b.forall(b.app(array_c, b0), sv);
        let amin_ty = b.forall(fc, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
        let arec_ty = b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0));
        let arhs = b.lams(&[type_u, am_ty, amin_ty, fc], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: array,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![array],
                ctors: vec![array_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: array_mk,
                lparams: vec![u],
                ty: b.pis(&[type_u, fc], b.app(array_c, b1)),
                induct: array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: array_rec,
                lparams: vec![v, u],
                ty: arec_ty,
                all: vec![array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: array_mk,
                    nfields: 1,
                    rhs: arhs,
                }],
                k: false,
            }],
        );
        let (u8_n, _, _) = b.add_unit_type(
            "UInt8",
            IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        );
        let ba = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let ba_c = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let arr0_u8 = b.app(b.cnst(array, &[0]), b.cnst(u8_n, &[]));
        let ba_m_ty = b.forall(ba_c, su);
        let ba_min_ty = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
        let ba_rec_ty = b.pis(&[ba_m_ty, ba_min_ty, ba_c], b.app(b2, b0));
        let ba_rhs = b.lams(&[ba_m_ty, ba_min_ty, arr0_u8], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: b.forall(arr0_u8, ba_c),
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: ba_rec_ty,
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs: ba_rhs,
                }],
                k: false,
            }],
        );
        let exploit = b.name(&["exploitForgedArray"]);
        b.add_thm(
            exploit,
            &[],
            fc,
            b.proj(array, 0, b.proj(ba, 0, b.byte_array_val(b"a"))),
        );
        assert_rejected_all(
            "issue586_forged_array_ctor",
            &b.finish(),
            Some("INVALID_BYTE_ARRAY"),
        );
    }

    // 2. Canonical `List` & `Array`, but UNINHABITED `inductive UInt8 : Type 0 | mk (h : False)`
    //    must be rejected by `validate_byte_array` (`src_is_inhabited_type0_decl`).
    {
        let b = ExportBuilder::new(true);
        let (false_n, _) = add_false_decl(&b);
        let fc = b.cnst(false_n, &[]);
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let su = b.sort(lu);
        let sv = b.sort(lv);
        let type_u = b.sort(b.l_succ(lu));
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);
        let b5 = b.bvar(5);

        let list = b.name(&["List"]);
        let nil = b.name(&["List", "nil"]);
        let cons = b.name(&["List", "cons"]);
        let list_rec = b.name(&["List", "rec"]);
        let list_c = b.cnst(list, &[lu]);
        let nil_c = b.cnst(nil, &[lu]);
        let cons_c = b.cnst(cons, &[lu]);
        let list_rec_c = b.cnst(list_rec, &[lv, lu]);
        let list_a = b.app(list_c, b0);
        let list_a1 = b.app(list_c, b1);
        let list_a2 = b.app(list_c, b2);
        let list_a3 = b.app(list_c, b3);
        let lm_ty = b.forall(list_a, sv);
        let lmn_ty = b.app(b0, b.app(nil_c, b1));
        let lmc_ty = b.pis(
            &[b2, list_a3, b.app(b3, b0)],
            b.app(b4, b.apps(cons_c, &[b5, b2, b1])),
        );
        let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
        let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
        let lrhs_cons = b.lams(
            &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_c, b4)],
            b.apps(b2, &[b1, b0, b.apps(list_rec_c, &[b5, b4, b3, b2, b0])]),
        );
        b.add_inductive(
            &[IndTypeSpec {
                name: list,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![list],
                ctors: vec![nil, cons],
                num_nested: 0,
                flags: IndFlags {
                    is_rec: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: nil,
                    lparams: vec![u],
                    ty: b.forall(type_u, list_a),
                    induct: list,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                },
                CtorSpec {
                    name: cons,
                    lparams: vec![u],
                    ty: b.pis(&[type_u, b0, list_a1], list_a2),
                    induct: list,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                },
            ],
            &[RecSpec {
                name: list_rec,
                lparams: vec![v, u],
                ty: lrec_ty,
                all: vec![list],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: nil,
                        nfields: 0,
                        rhs: lrhs_nil,
                    },
                    RecRuleSpec {
                        ctor: cons,
                        nfields: 2,
                        rhs: lrhs_cons,
                    },
                ],
                k: false,
            }],
        );

        let array = b.name(&["Array"]);
        let array_mk = b.name(&["Array", "mk"]);
        let array_rec = b.name(&["Array", "rec"]);
        let array_c = b.cnst(array, &[lu]);
        let array_mk_c = b.cnst(array_mk, &[lu]);
        let am_ty = b.forall(b.app(array_c, b0), sv);
        let amin_ty = b.forall(list_a1, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
        let arec_ty = b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0));
        let arhs = b.lams(&[type_u, am_ty, amin_ty, list_a2], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: array,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![array],
                ctors: vec![array_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: array_mk,
                lparams: vec![u],
                ty: b.pis(&[type_u, list_a], b.app(array_c, b1)),
                induct: array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: array_rec,
                lparams: vec![v, u],
                ty: arec_ty,
                all: vec![array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: array_mk,
                    nfields: 1,
                    rhs: arhs,
                }],
                k: false,
            }],
        );

        let u8_n = b.name(&["UInt8"]);
        let u8_mk = b.name(&["UInt8", "mk"]);
        let u8_rec = b.name(&["UInt8", "rec"]);
        let u8_c = b.cnst(u8_n, &[]);
        let u8_mk_c = b.cnst(u8_mk, &[]);
        let u8_m_ty = b.forall(u8_c, su);
        let u8_min_ty = b.forall(fc, b.app(b1, b.app(u8_mk_c, b0)));
        let u8_rec_ty = b.pis(&[u8_m_ty, u8_min_ty, u8_c], b.app(b2, b0));
        let u8_rhs = b.lams(&[u8_m_ty, u8_min_ty, fc], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: u8_n,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![u8_n],
                ctors: vec![u8_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: u8_mk,
                lparams: vec![],
                ty: b.forall(fc, u8_c),
                induct: u8_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: u8_rec,
                lparams: vec![u],
                ty: u8_rec_ty,
                all: vec![u8_n],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: u8_mk,
                    nfields: 1,
                    rhs: u8_rhs,
                }],
                k: false,
            }],
        );

        let ba = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let ba_c = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let arr0_u8 = b.app(b.cnst(array, &[0]), u8_c);
        let ba_m_ty = b.forall(ba_c, su);
        let ba_min_ty = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
        let ba_rec_ty = b.pis(&[ba_m_ty, ba_min_ty, ba_c], b.app(b2, b0));
        let ba_rhs = b.lams(&[ba_m_ty, ba_min_ty, arr0_u8], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: b.forall(arr0_u8, ba_c),
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: ba_rec_ty,
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs: ba_rhs,
                }],
                k: false,
            }],
        );
        let bad_def = b.name(&["usesUninhabitedUInt8"]);
        b.add_def(bad_def, &[], ba_c, b.byte_array_val(b"a"), "\"abbrev\"");
        assert_rejected_all(
            "issue586_uninhabited_uint8",
            &b.finish(),
            Some("INVALID_BYTE_ARRAY"),
        );
    }
}

#[test]
fn issue586_canonical_utf8_intro_tier2_witness_and_forged_encode() {
    // Helper building canonical 2-field `ByteArray.IsValidUTF8.intro` with a custom
    // `List.utf8Encode : List Char -> ByteArray` (no `String.utf8EncodeChar`, so Tier-1
    // `prim_cert` is absent and Ring 0 Tier-2 `verify_string_lit_utf8_witness` runs).
    let build_tier2 = |encode_mode: &str, lit: &str| -> String {
        let b = ExportBuilder::new(true);
        let (eq, _, _) = b.add_eq();
        let (nat, _, _, _) = b.add_nat();
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let prop = b.sort(0);
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let su = b.sort(lu);
        let sv = b.sort(lv);
        let type_u = b.sort(b.l_succ(lu));
        let nc = b.cnst(nat, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);
        let b5 = b.bvar(5);

        // `List.{u}`, `Array.{u}`
        let list = b.name(&["List"]);
        let nil = b.name(&["List", "nil"]);
        let cons = b.name(&["List", "cons"]);
        let list_rec = b.name(&["List", "rec"]);
        let list_c = b.cnst(list, &[lu]);
        let nil_c = b.cnst(nil, &[lu]);
        let cons_c = b.cnst(cons, &[lu]);
        let list_rec_c = b.cnst(list_rec, &[lv, lu]);
        let list_a = b.app(list_c, b0);
        let list_a1 = b.app(list_c, b1);
        let list_a2 = b.app(list_c, b2);
        let list_a3 = b.app(list_c, b3);
        let lm_ty = b.forall(list_a, sv);
        let lmn_ty = b.app(b0, b.app(nil_c, b1));
        let lmc_ty = b.pis(
            &[b2, list_a3, b.app(b3, b0)],
            b.app(b4, b.apps(cons_c, &[b5, b2, b1])),
        );
        let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
        let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
        let lrhs_cons = b.lams(
            &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_c, b4)],
            b.apps(b2, &[b1, b0, b.apps(list_rec_c, &[b5, b4, b3, b2, b0])]),
        );
        b.add_inductive(
            &[IndTypeSpec {
                name: list,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![list],
                ctors: vec![nil, cons],
                num_nested: 0,
                flags: IndFlags {
                    is_rec: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: nil,
                    lparams: vec![u],
                    ty: b.forall(type_u, list_a),
                    induct: list,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                },
                CtorSpec {
                    name: cons,
                    lparams: vec![u],
                    ty: b.pis(&[type_u, b0, list_a1], list_a2),
                    induct: list,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                },
            ],
            &[RecSpec {
                name: list_rec,
                lparams: vec![v, u],
                ty: lrec_ty,
                all: vec![list],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: nil,
                        nfields: 0,
                        rhs: lrhs_nil,
                    },
                    RecRuleSpec {
                        ctor: cons,
                        nfields: 2,
                        rhs: lrhs_cons,
                    },
                ],
                k: false,
            }],
        );

        let array = b.name(&["Array"]);
        let array_mk = b.name(&["Array", "mk"]);
        let array_rec = b.name(&["Array", "rec"]);
        let array_c = b.cnst(array, &[lu]);
        let array_mk_c = b.cnst(array_mk, &[lu]);
        let am_ty = b.forall(b.app(array_c, b0), sv);
        let amin_ty = b.forall(list_a1, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
        let arec_ty = b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0));
        let arhs = b.lams(&[type_u, am_ty, amin_ty, list_a2], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: array,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![array],
                ctors: vec![array_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: array_mk,
                lparams: vec![u],
                ty: b.pis(&[type_u, list_a], b.app(array_c, b1)),
                induct: array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: array_rec,
                lparams: vec![v, u],
                ty: arec_ty,
                all: vec![array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: array_mk,
                    nfields: 1,
                    rhs: arhs,
                }],
                k: false,
            }],
        );

        // Simple `UInt8 | mk (val : Nat)` + `UInt8.ofNat` and `Char | mk (val : Nat)` + `Char.ofNat`
        let make_nat_wrap = |nm_str: &str| -> (u32, u32, u32) {
            let nm = b.name(&[nm_str]);
            let mk = b.name(&[nm_str, "mk"]);
            let rec = b.name(&[nm_str, "rec"]);
            let of_nat = b.name(&[nm_str, "ofNat"]);
            let nm_c = b.cnst(nm, &[]);
            let mk_c = b.cnst(mk, &[]);
            let m_ty = b.forall(nm_c, su);
            let min_ty = b.forall(nc, b.app(b1, b.app(mk_c, b0)));
            let rec_ty = b.pis(&[m_ty, min_ty, nm_c], b.app(b2, b0));
            let rhs = b.lams(&[m_ty, min_ty, nc], b.app(b1, b0));
            b.add_inductive(
                &[IndTypeSpec {
                    name: nm,
                    lparams: vec![],
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: vec![nm],
                    ctors: vec![mk],
                    num_nested: 0,
                    flags: IndFlags {
                        has_projections: true,
                        has_eta: true,
                        has_large_elim: true,
                        ..Default::default()
                    },
                }],
                &[CtorSpec {
                    name: mk,
                    lparams: vec![],
                    ty: b.forall(nc, nm_c),
                    induct: nm,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                }],
                &[RecSpec {
                    name: rec,
                    lparams: vec![u],
                    ty: rec_ty,
                    all: vec![nm],
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: vec![RecRuleSpec {
                        ctor: mk,
                        nfields: 1,
                        rhs,
                    }],
                    k: false,
                }],
            );
            b.add_def(
                of_nat,
                &[],
                b.forall(nc, nm_c),
                b.lam(nc, b.app(mk_c, b0)),
                "\"abbrev\"",
            );
            (nm, mk, of_nat)
        };
        let (u8_n, _, u8_of_nat) = make_nat_wrap("UInt8");
        let (char_n, _, _) = make_nat_wrap("Char");
        let u8_c = b.cnst(u8_n, &[]);
        let char_c = b.cnst(char_n, &[]);
        let u8_of_nat_c = b.cnst(u8_of_nat, &[]);

        let ba = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let ba_c = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let arr0_u8 = b.app(b.cnst(array, &[0]), u8_c);
        let ba_m_ty = b.forall(ba_c, su);
        let ba_min_ty = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
        let ba_rec_ty = b.pis(&[ba_m_ty, ba_min_ty, ba_c], b.app(b2, b0));
        let ba_rhs = b.lams(&[ba_m_ty, ba_min_ty, arr0_u8], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: b.forall(arr0_u8, ba_c),
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: ba_rec_ty,
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs: ba_rhs,
                }],
                k: false,
            }],
        );

        let list0_char = b.app(b.cnst(list, &[0]), char_c);
        let list0_u8 = b.app(b.cnst(list, &[0]), u8_c);
        let nil0_u8 = b.app(b.cnst(nil, &[0]), u8_c);
        let cons0_u8 = b.app(b.cnst(cons, &[0]), u8_c);
        let arr0_mk_u8 = b.app(b.cnst(array_mk, &[0]), u8_c);
        let ba_empty = b.app(ba_mk_c, b.app(arr0_mk_u8, nil0_u8));
        let utf8_enc = b.name(&["List", "utf8Encode"]);
        let utf8_enc_val = match encode_mode {
            "forged_empty" => b.lam(list0_char, ba_empty),
            "ascii_pass_through" => {
                // `List.utf8Encode l := ByteArray.mk (Array.mk (l.map (fun c => UInt8.ofNat c.val)))`
                let lrec10 = b.cnst(list_rec, &[l1, 0]);
                let mapped = b.apps(
                    lrec10,
                    &[
                        char_c,
                        b.lam(list0_char, list0_u8),
                        nil0_u8,
                        b.lams(
                            &[char_c, list0_char, list0_u8],
                            b.apps(cons0_u8, &[b.app(u8_of_nat_c, b.proj(char_n, 0, b2)), b0]),
                        ),
                        b0,
                    ],
                );
                b.lam(list0_char, b.app(ba_mk_c, b.app(arr0_mk_u8, mapped)))
            }
            "only_a" => {
                let n97 = b.nat_val("97");
                let list_a_only = b.apps(cons0_u8, &[b.app(u8_of_nat_c, n97), nil0_u8]);
                b.lam(list0_char, b.app(ba_mk_c, b.app(arr0_mk_u8, list_a_only)))
            }
            other => panic!("unknown encode_mode {other}"),
        };
        b.add_def(
            utf8_enc,
            &[],
            b.forall(list0_char, ba_c),
            utf8_enc_val,
            "\"abbrev\"",
        );

        // Canonical 2-field `ByteArray.IsValidUTF8`:
        // `intro (b : ByteArray) (m : List Char) (hm : Eq.{1} ByteArray b (List.utf8Encode m)) : ByteArray.IsValidUTF8 b`
        let utf8 = b.name(&["ByteArray", "IsValidUTF8"]);
        let utf8_intro = b.name(&["ByteArray", "IsValidUTF8", "intro"]);
        let utf8_rec = b.name(&["ByteArray", "IsValidUTF8", "rec"]);
        let utf8_c = b.cnst(utf8, &[]);
        let utf8_intro_c = b.cnst(utf8_intro, &[]);
        let utf8_enc_c = b.cnst(utf8_enc, &[]);
        let eq1 = b.cnst(eq, &[l1]);
        let eq_b_enc = b.apps(eq1, &[ba_c, b1, b.app(utf8_enc_c, b0)]);
        let utf8_b0 = b.app(utf8_c, b0);
        let utf8_b2 = b.app(utf8_c, b2);
        let um_ty = b.forall(utf8_b0, prop);
        let umin_ty = b.pis(
            &[list0_char, b.apps(eq1, &[ba_c, b2, b.app(utf8_enc_c, b0)])],
            b.app(b2, b.apps(utf8_intro_c, &[b3, b1, b0])),
        );
        let urec_ty = b.pis(&[ba_c, um_ty, umin_ty, utf8_b2], b.app(b2, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: utf8,
                lparams: vec![],
                ty: b.forall(ba_c, prop),
                num_params: 1,
                num_indices: 0,
                all: vec![utf8],
                ctors: vec![utf8_intro],
                num_nested: 0,
                flags: IndFlags {
                    is_impredicative: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: utf8_intro,
                lparams: vec![],
                ty: b.pis(&[ba_c, list0_char, eq_b_enc], utf8_b2),
                induct: utf8,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
            }],
            &[RecSpec {
                name: utf8_rec,
                lparams: vec![],
                ty: urec_ty,
                all: vec![utf8],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![],
                k: false,
            }],
        );

        let string = b.name(&["String"]);
        let str_of_ba = b.name(&["String", "ofByteArray"]);
        let str_rec = b.name(&["String", "rec"]);
        let str_c = b.cnst(string, &[]);
        let str_of_ba_c = b.cnst(str_of_ba, &[]);
        let sm_ty = b.forall(str_c, su);
        let smin_ty = b.pis(&[ba_c, utf8_b0], b.app(b2, b.apps(str_of_ba_c, &[b1, b0])));
        let srec_ty = b.pis(&[sm_ty, smin_ty, str_c], b.app(b2, b0));
        let srhs = b.lams(&[sm_ty, smin_ty, ba_c, utf8_b0], b.apps(b2, &[b1, b0]));
        b.add_inductive(
            &[IndTypeSpec {
                name: string,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![string],
                ctors: vec![str_of_ba],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: str_of_ba,
                lparams: vec![],
                ty: b.pis(&[ba_c, utf8_b0], str_c),
                induct: string,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
            }],
            &[RecSpec {
                name: str_rec,
                lparams: vec![u],
                ty: srec_ty,
                all: vec![string],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: str_of_ba,
                    nfields: 2,
                    rhs: srhs,
                }],
                k: false,
            }],
        );
        let use_s = b.name(&["useStr"]);
        b.add_def(use_s, &[], str_c, b.str_val(lit), "\"abbrev\"");
        b.finish()
    };

    // Forged `List.utf8Encode _ := b""` MUST reject `"a"` while accepting `""` (genuinely witnessed).
    assert_rejected_all(
        "issue586_forged_utf8_encode_nonempty",
        &build_tier2("forged_empty", "a"),
        Some("INVALID_STRING"),
    );
    assert_accepted_all(
        "issue586_forged_utf8_encode_empty_genuinely_valid",
        &build_tier2("forged_empty", ""),
    );
    // Constructive Tier-2 ASCII `List.utf8Encode` accepts `"hello"`!
    assert_accepted_all(
        "issue586_tier2_ascii_utf8_encode_accepted",
        &build_tier2("ascii_pass_through", "hello"),
    );
    // Partial `List.utf8Encode _ := b"a"` accepts `"a"` and rejects `"b"`.
    assert_accepted_all(
        "issue586_tier2_only_a_accepts_a",
        &build_tier2("only_a", "a"),
    );
    assert_rejected_all(
        "issue586_tier2_only_a_rejects_b",
        &build_tier2("only_a", "b"),
        Some("INVALID_STRING"),
    );
}

#[test]
fn issue589_verify_utf8_witness_char_of_nat_arity_and_empty_str() {
    // Regression test for P0-1 Ring 0 `verify_string_lit_utf8_witness`:
    // When `Char` is a 0-field `Ind` (`inductive Char : Type 0 | mk : Char`),
    // `src_is_inhabited_type0_decl` succeeds without touching `Char.ofNat`.
    // 1. A universe-polymorphic `def Char.ofNat.{u} : Nat -> Char` MUST NOT panic at `level.rs:678`
    //    and MUST cleanly reject non-empty string literals (`INVALID_STRING`).
    // 2. An ill-typed `def Char.ofNat : Nat -> Nat` MUST cleanly reject non-empty string literals
    //    even if `List.utf8Encode _ := b"a"` ignores its input list.
    // 3. An empty string literal `""` MUST NOT require `Char.ofNat` at all (passes when absent).
    let build = |char_of_nat_mode: &str, lit: &str| -> String {
        let b = ExportBuilder::new(true);
        let (nat, _zero, _succ, _nrec) = b.add_nat();
        let (eq, _refl, _erec) = b.add_eq();
        let l1 = b.l_succ(0);
        let type0 = b.sort(l1);
        let prop = b.sort(0);
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let su = b.sort(lu);
        let sv = b.sort(lv);
        let type_u = b.sort(b.l_succ(lu));
        let nc = b.cnst(nat, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);
        let b5 = b.bvar(5);

        let list = b.name(&["List"]);
        let nil = b.name(&["List", "nil"]);
        let cons = b.name(&["List", "cons"]);
        let list_rec = b.name(&["List", "rec"]);
        let list_c = b.cnst(list, &[lu]);
        let nil_c = b.cnst(nil, &[lu]);
        let cons_c = b.cnst(cons, &[lu]);
        let list_rec_c = b.cnst(list_rec, &[lv, lu]);
        let list_a = b.app(list_c, b0);
        let list_a1 = b.app(list_c, b1);
        let list_a2 = b.app(list_c, b2);
        let list_a3 = b.app(list_c, b3);
        let lm_ty = b.forall(list_a, sv);
        let lmn_ty = b.app(b0, b.app(nil_c, b1));
        let lmc_ty = b.pis(
            &[b2, list_a3, b.app(b3, b0)],
            b.app(b4, b.apps(cons_c, &[b5, b2, b1])),
        );
        let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
        let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
        let lrhs_cons = b.lams(
            &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_c, b4)],
            b.apps(b2, &[b1, b0, b.apps(list_rec_c, &[b5, b4, b3, b2, b0])]),
        );
        b.add_inductive(
            &[IndTypeSpec {
                name: list,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![list],
                ctors: vec![nil, cons],
                num_nested: 0,
                flags: IndFlags {
                    is_rec: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[
                CtorSpec {
                    name: nil,
                    lparams: vec![u],
                    ty: b.forall(type_u, list_a),
                    induct: list,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                },
                CtorSpec {
                    name: cons,
                    lparams: vec![u],
                    ty: b.pis(&[type_u, b0, list_a1], list_a2),
                    induct: list,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                },
            ],
            &[RecSpec {
                name: list_rec,
                lparams: vec![v, u],
                ty: lrec_ty,
                all: vec![list],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecRuleSpec {
                        ctor: nil,
                        nfields: 0,
                        rhs: lrhs_nil,
                    },
                    RecRuleSpec {
                        ctor: cons,
                        nfields: 2,
                        rhs: lrhs_cons,
                    },
                ],
                k: false,
            }],
        );

        let array = b.name(&["Array"]);
        let array_mk = b.name(&["Array", "mk"]);
        let array_rec = b.name(&["Array", "rec"]);
        let array_c = b.cnst(array, &[lu]);
        let array_mk_c = b.cnst(array_mk, &[lu]);
        let am_ty = b.forall(b.app(array_c, b0), sv);
        let amin_ty = b.forall(list_a1, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
        let arec_ty = b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0));
        let arhs = b.lams(&[type_u, am_ty, amin_ty, list_a2], b.app(b1, b0));
        b.add_inductive(
            &[IndTypeSpec {
                name: array,
                lparams: vec![u],
                ty: b.forall(type_u, type_u),
                num_params: 1,
                num_indices: 0,
                all: vec![array],
                ctors: vec![array_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: array_mk,
                lparams: vec![u],
                ty: b.pis(&[type_u, list_a], b.app(array_c, b1)),
                induct: array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
            }],
            &[RecSpec {
                name: array_rec,
                lparams: vec![v, u],
                ty: arec_ty,
                all: vec![array],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: array_mk,
                    nfields: 1,
                    rhs: arhs,
                }],
                k: false,
            }],
        );

        // `UInt8 | mk (val : Nat)` + `UInt8.ofNat`
        let u8_n = b.name(&["UInt8"]);
        let u8_mk = b.name(&["UInt8", "mk"]);
        let u8_rec = b.name(&["UInt8", "rec"]);
        let u8_of_nat = b.name(&["UInt8", "ofNat"]);
        let u8_c = b.cnst(u8_n, &[]);
        let u8_mk_c = b.cnst(u8_mk, &[]);
        let u8_m = b.forall(u8_c, su);
        let u8_min = b.forall(nc, b.app(b1, b.app(u8_mk_c, b0)));
        b.add_inductive(
            &[IndTypeSpec {
                name: u8_n,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![u8_n],
                ctors: vec![u8_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: u8_mk,
                lparams: vec![],
                ty: b.forall(nc, u8_c),
                induct: u8_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: u8_rec,
                lparams: vec![u],
                ty: b.pis(&[u8_m, u8_min, u8_c], b.app(b2, b0)),
                all: vec![u8_n],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: u8_mk,
                    nfields: 1,
                    rhs: b.lams(&[u8_m, u8_min, nc], b.app(b1, b0)),
                }],
                k: false,
            }],
        );
        b.add_def(
            u8_of_nat,
            &[],
            b.forall(nc, u8_c),
            b.lam(nc, b.app(u8_mk_c, b0)),
            "\"abbrev\"",
        );
        let u8_on_c = b.cnst(u8_of_nat, &[]);

        // 0-field `inductive Char : Type 0 | mk : Char` so `src_is_inhabited_type0_decl`
        // accepts `Char` WITHOUT inspecting `Char.ofNat`.
        let char_n = b.name(&["Char"]);
        let char_mk = b.name(&["Char", "mk"]);
        let char_rec = b.name(&["Char", "rec"]);
        let char_c = b.cnst(char_n, &[]);
        let char_mk_c = b.cnst(char_mk, &[]);
        let ch_m = b.forall(char_c, su);
        let ch_min = b.app(b0, char_mk_c);
        b.add_inductive(
            &[IndTypeSpec {
                name: char_n,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![char_n],
                ctors: vec![char_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: char_mk,
                lparams: vec![],
                ty: char_c,
                induct: char_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
            }],
            &[RecSpec {
                name: char_rec,
                lparams: vec![u],
                ty: b.pis(&[ch_m, ch_min, char_c], b.app(b2, b0)),
                all: vec![char_n],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: char_mk,
                    nfields: 0,
                    rhs: b.lams(&[ch_m, ch_min], b0),
                }],
                k: false,
            }],
        );
        match char_of_nat_mode {
            "absent" => {}
            "poly_u" => {
                let con = b.name(&["Char", "ofNat"]);
                b.add_def(
                    con,
                    &[u],
                    b.forall(nc, char_c),
                    b.lam(nc, char_mk_c),
                    "\"abbrev\"",
                );
            }
            "wrong_ret_nat" => {
                let con = b.name(&["Char", "ofNat"]);
                b.add_def(con, &[], b.forall(nc, nc), b.lam(nc, b0), "\"abbrev\"");
            }
            other => panic!("unknown mode {other}"),
        }

        let ba = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let ba_c = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let arr0_u8 = b.app(b.cnst(array, &[0]), u8_c);
        let ba_m = b.forall(ba_c, su);
        let ba_min = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
        b.add_inductive(
            &[IndTypeSpec {
                name: ba,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![ba],
                ctors: vec![ba_mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: ba_mk,
                lparams: vec![],
                ty: b.forall(arr0_u8, ba_c),
                induct: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: ba_rec,
                lparams: vec![u],
                ty: b.pis(&[ba_m, ba_min, ba_c], b.app(b2, b0)),
                all: vec![ba],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: ba_mk,
                    nfields: 1,
                    rhs: b.lams(&[ba_m, ba_min, arr0_u8], b.app(b1, b0)),
                }],
                k: false,
            }],
        );

        let list0_char = b.app(b.cnst(list, &[0]), char_c);
        let nil0_u8 = b.app(b.cnst(nil, &[0]), u8_c);
        let cons0_u8 = b.app(b.cnst(cons, &[0]), u8_c);
        let arr0_mk_u8 = b.app(b.cnst(array_mk, &[0]), u8_c);
        let utf8_enc = b.name(&["List", "utf8Encode"]);
        let target_list = if lit.is_empty() {
            nil0_u8
        } else {
            let n97 = b.nat_val("97");
            b.apps(cons0_u8, &[b.app(u8_on_c, n97), nil0_u8])
        };
        let utf8_enc_val = b.lam(list0_char, b.app(ba_mk_c, b.app(arr0_mk_u8, target_list)));
        b.add_def(
            utf8_enc,
            &[],
            b.forall(list0_char, ba_c),
            utf8_enc_val,
            "\"abbrev\"",
        );

        let utf8 = b.name(&["ByteArray", "IsValidUTF8"]);
        let utf8_intro = b.name(&["ByteArray", "IsValidUTF8", "intro"]);
        let utf8_rec = b.name(&["ByteArray", "IsValidUTF8", "rec"]);
        let utf8_c = b.cnst(utf8, &[]);
        let utf8_intro_c = b.cnst(utf8_intro, &[]);
        let utf8_enc_c = b.cnst(utf8_enc, &[]);
        let eq1 = b.cnst(eq, &[l1]);
        let eq_b_enc = b.apps(eq1, &[ba_c, b1, b.app(utf8_enc_c, b0)]);
        let utf8_b0 = b.app(utf8_c, b0);
        let utf8_b2 = b.app(utf8_c, b2);
        let um_ty = b.forall(utf8_b0, prop);
        let umin_ty = b.pis(
            &[list0_char, b.apps(eq1, &[ba_c, b2, b.app(utf8_enc_c, b0)])],
            b.app(b2, b.apps(utf8_intro_c, &[b3, b1, b0])),
        );
        b.add_inductive(
            &[IndTypeSpec {
                name: utf8,
                lparams: vec![],
                ty: b.forall(ba_c, prop),
                num_params: 1,
                num_indices: 0,
                all: vec![utf8],
                ctors: vec![utf8_intro],
                num_nested: 0,
                flags: IndFlags {
                    is_impredicative: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: utf8_intro,
                lparams: vec![],
                ty: b.pis(&[ba_c, list0_char, eq_b_enc], utf8_b2),
                induct: utf8,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
            }],
            &[RecSpec {
                name: utf8_rec,
                lparams: vec![],
                ty: b.pis(&[ba_c, um_ty, umin_ty, utf8_b2], b.app(b2, b0)),
                all: vec![utf8],
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![],
                k: false,
            }],
        );

        let string = b.name(&["String"]);
        let str_of_ba = b.name(&["String", "ofByteArray"]);
        let str_rec = b.name(&["String", "rec"]);
        let str_c = b.cnst(string, &[]);
        let str_of_ba_c = b.cnst(str_of_ba, &[]);
        let sm_ty = b.forall(str_c, su);
        let smin_ty = b.pis(&[ba_c, utf8_b0], b.app(b2, b.apps(str_of_ba_c, &[b1, b0])));
        b.add_inductive(
            &[IndTypeSpec {
                name: string,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![string],
                ctors: vec![str_of_ba],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: str_of_ba,
                lparams: vec![],
                ty: b.pis(&[ba_c, utf8_b0], str_c),
                induct: string,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
            }],
            &[RecSpec {
                name: str_rec,
                lparams: vec![u],
                ty: b.pis(&[sm_ty, smin_ty, str_c], b.app(b2, b0)),
                all: vec![string],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: str_of_ba,
                    nfields: 2,
                    rhs: b.lams(&[sm_ty, smin_ty, ba_c, utf8_b0], b.apps(b2, &[b1, b0])),
                }],
                k: false,
            }],
        );
        let use_s = b.name(&["useStr"]);
        b.add_def(use_s, &[], str_c, b.str_val(lit), "\"abbrev\"");
        b.finish()
    };

    assert_rejected_all(
        "issue589_poly_char_of_nat_nonempty_rejected_no_panic",
        &build("poly_u", "a"),
        Some("INVALID_STRING"),
    );
    assert_rejected_all(
        "issue589_wrong_ret_char_of_nat_nonempty_rejected",
        &build("wrong_ret_nat", "a"),
        Some("INVALID_STRING"),
    );
    assert_accepted_all(
        "issue589_absent_char_of_nat_empty_str_accepted",
        &build("absent", ""),
    );
    assert_accepted_all(
        "issue589_poly_char_of_nat_empty_str_skips_char_of_nat",
        &build("poly_u", ""),
    );
}

#[test]
fn issue589_reducible_transparency_string_lit_witness_and_no_cache_pollution() {
    use sieve::arena::intern::ExprInput;
    use sieve::kernel::{LocalCtx, TransparencyMode, V2Session};
    use sieve::types::{LevelId, NameId};

    // Build a canonical 2-field `ByteArray.IsValidUTF8.intro` arena where `List.utf8Encode`
    // is a `Regular(1)` definition (NOT `abbrev`) so under `TransparencyMode::Reducible` it
    // does NOT unfold in user queries, while Ring 0 `verify_string_lit_utf8_witness` MUST
    // still unfold it under isolated `TransparencyMode::All` without polluting the caller's
    // warm `Memo`/`EqCache`.
    let b = ExportBuilder::new(true);
    let (nat, _zero, _succ, _nrec) = b.add_nat();
    let (eq, _refl, _erec) = b.add_eq();
    let l1 = b.l_succ(0);
    let type0 = b.sort(l1);
    let prop = b.sort(0);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let su = b.sort(lu);
    let sv = b.sort(lv);
    let type_u = b.sort(b.l_succ(lu));
    let nc = b.cnst(nat, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);

    let list = b.name(&["List"]);
    let nil = b.name(&["List", "nil"]);
    let cons = b.name(&["List", "cons"]);
    let list_rec = b.name(&["List", "rec"]);
    let list_c = b.cnst(list, &[lu]);
    let nil_c = b.cnst(nil, &[lu]);
    let cons_c = b.cnst(cons, &[lu]);
    let list_rec_c = b.cnst(list_rec, &[lv, lu]);
    let list_a = b.app(list_c, b0);
    let list_a1 = b.app(list_c, b1);
    let list_a2 = b.app(list_c, b2);
    let list_a3 = b.app(list_c, b3);
    let lm_ty = b.forall(list_a, sv);
    let lmn_ty = b.app(b0, b.app(nil_c, b1));
    let lmc_ty = b.pis(
        &[b2, list_a3, b.app(b3, b0)],
        b.app(b4, b.apps(cons_c, &[b5, b2, b1])),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: list,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![list],
            ctors: vec![nil, cons],
            num_nested: 0,
            flags: IndFlags {
                is_rec: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[
            CtorSpec {
                name: nil,
                lparams: vec![u],
                ty: b.forall(type_u, list_a),
                induct: list,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
            },
            CtorSpec {
                name: cons,
                lparams: vec![u],
                ty: b.pis(&[type_u, b0, list_a1], list_a2),
                induct: list,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
            },
        ],
        &[RecSpec {
            name: list_rec,
            lparams: vec![v, u],
            ty: b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0)),
            all: vec![list],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecRuleSpec {
                    ctor: nil,
                    nfields: 0,
                    rhs: b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1),
                },
                RecRuleSpec {
                    ctor: cons,
                    nfields: 2,
                    rhs: b.lams(
                        &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_c, b4)],
                        b.apps(b2, &[b1, b0, b.apps(list_rec_c, &[b5, b4, b3, b2, b0])]),
                    ),
                },
            ],
            k: false,
        }],
    );

    let array = b.name(&["Array"]);
    let array_mk = b.name(&["Array", "mk"]);
    let array_rec = b.name(&["Array", "rec"]);
    let array_c = b.cnst(array, &[lu]);
    let array_mk_c = b.cnst(array_mk, &[lu]);
    let am_ty = b.forall(b.app(array_c, b0), sv);
    let amin_ty = b.forall(list_a1, b.app(b1, b.apps(array_mk_c, &[b2, b0])));
    b.add_inductive(
        &[IndTypeSpec {
            name: array,
            lparams: vec![u],
            ty: b.forall(type_u, type_u),
            num_params: 1,
            num_indices: 0,
            all: vec![array],
            ctors: vec![array_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: array_mk,
            lparams: vec![u],
            ty: b.pis(&[type_u, list_a], b.app(array_c, b1)),
            induct: array,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
        }],
        &[RecSpec {
            name: array_rec,
            lparams: vec![v, u],
            ty: b.pis(&[type_u, am_ty, amin_ty, b.app(array_c, b2)], b.app(b2, b0)),
            all: vec![array],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: array_mk,
                nfields: 1,
                rhs: b.lams(&[type_u, am_ty, amin_ty, list_a2], b.app(b1, b0)),
            }],
            k: false,
        }],
    );

    let make_nat_wrap = |nm_str: &str| -> (u32, u32) {
        let nm = b.name(&[nm_str]);
        let mk = b.name(&[nm_str, "mk"]);
        let rec = b.name(&[nm_str, "rec"]);
        let of_nat = b.name(&[nm_str, "ofNat"]);
        let nm_c = b.cnst(nm, &[]);
        let mk_c = b.cnst(mk, &[]);
        let m_ty = b.forall(nm_c, su);
        let min_ty = b.forall(nc, b.app(b1, b.app(mk_c, b0)));
        b.add_inductive(
            &[IndTypeSpec {
                name: nm,
                lparams: vec![],
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![nm],
                ctors: vec![mk],
                num_nested: 0,
                flags: IndFlags {
                    has_projections: true,
                    has_eta: true,
                    has_large_elim: true,
                    ..Default::default()
                },
            }],
            &[CtorSpec {
                name: mk,
                lparams: vec![],
                ty: b.forall(nc, nm_c),
                induct: nm,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
            }],
            &[RecSpec {
                name: rec,
                lparams: vec![u],
                ty: b.pis(&[m_ty, min_ty, nm_c], b.app(b2, b0)),
                all: vec![nm],
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecRuleSpec {
                    ctor: mk,
                    nfields: 1,
                    rhs: b.lams(&[m_ty, min_ty, nc], b.app(b1, b0)),
                }],
                k: false,
            }],
        );
        b.add_def(
            of_nat,
            &[],
            b.forall(nc, nm_c),
            b.lam(nc, b.app(mk_c, b0)),
            "\"abbrev\"",
        );
        (nm, of_nat)
    };
    let (u8_n, u8_of_nat) = make_nat_wrap("UInt8");
    let (char_n, _char_of_nat) = make_nat_wrap("Char");
    let u8_c = b.cnst(u8_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let u8_on_c = b.cnst(u8_of_nat, &[]);

    let ba = b.name(&["ByteArray"]);
    let ba_mk = b.name(&["ByteArray", "mk"]);
    let ba_rec = b.name(&["ByteArray", "rec"]);
    let ba_c = b.cnst(ba, &[]);
    let ba_mk_c = b.cnst(ba_mk, &[]);
    let arr0_u8 = b.app(b.cnst(array, &[0]), u8_c);
    let ba_m = b.forall(ba_c, su);
    let ba_min = b.forall(arr0_u8, b.app(b1, b.app(ba_mk_c, b0)));
    b.add_inductive(
        &[IndTypeSpec {
            name: ba,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![ba],
            ctors: vec![ba_mk],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: ba_mk,
            lparams: vec![],
            ty: b.forall(arr0_u8, ba_c),
            induct: ba,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
        }],
        &[RecSpec {
            name: ba_rec,
            lparams: vec![u],
            ty: b.pis(&[ba_m, ba_min, ba_c], b.app(b2, b0)),
            all: vec![ba],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: ba_mk,
                nfields: 1,
                rhs: b.lams(&[ba_m, ba_min, arr0_u8], b.app(b1, b0)),
            }],
            k: false,
        }],
    );

    let list0_char = b.app(b.cnst(list, &[0]), char_c);
    let nil0_u8 = b.app(b.cnst(nil, &[0]), u8_c);
    let cons0_u8 = b.app(b.cnst(cons, &[0]), u8_c);
    let arr0_mk_u8 = b.app(b.cnst(array_mk, &[0]), u8_c);
    let n97 = b.nat_val("97");
    let list_a_only = b.apps(cons0_u8, &[b.app(u8_on_c, n97), nil0_u8]);
    let utf8_enc = b.name(&["List", "utf8Encode"]);
    // `Regular(1)` hints: MUST NOT unfold under `TransparencyMode::Reducible`!
    b.add_def(
        utf8_enc,
        &[],
        b.forall(list0_char, ba_c),
        b.lam(list0_char, b.app(ba_mk_c, b.app(arr0_mk_u8, list_a_only))),
        "{\"regular\":1}",
    );

    let utf8 = b.name(&["ByteArray", "IsValidUTF8"]);
    let utf8_intro = b.name(&["ByteArray", "IsValidUTF8", "intro"]);
    let utf8_rec = b.name(&["ByteArray", "IsValidUTF8", "rec"]);
    let utf8_c = b.cnst(utf8, &[]);
    let utf8_intro_c = b.cnst(utf8_intro, &[]);
    let utf8_enc_c = b.cnst(utf8_enc, &[]);
    let eq1 = b.cnst(eq, &[l1]);
    let eq_b_enc = b.apps(eq1, &[ba_c, b1, b.app(utf8_enc_c, b0)]);
    let utf8_b0 = b.app(utf8_c, b0);
    let utf8_b2 = b.app(utf8_c, b2);
    let um_ty = b.forall(utf8_b0, prop);
    let umin_ty = b.pis(
        &[list0_char, b.apps(eq1, &[ba_c, b2, b.app(utf8_enc_c, b0)])],
        b.app(b2, b.apps(utf8_intro_c, &[b3, b1, b0])),
    );
    b.add_inductive(
        &[IndTypeSpec {
            name: utf8,
            lparams: vec![],
            ty: b.forall(ba_c, prop),
            num_params: 1,
            num_indices: 0,
            all: vec![utf8],
            ctors: vec![utf8_intro],
            num_nested: 0,
            flags: IndFlags {
                is_impredicative: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: utf8_intro,
            lparams: vec![],
            ty: b.pis(&[ba_c, list0_char, eq_b_enc], utf8_b2),
            induct: utf8,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
        }],
        &[RecSpec {
            name: utf8_rec,
            lparams: vec![],
            ty: b.pis(&[ba_c, um_ty, umin_ty, utf8_b2], b.app(b2, b0)),
            all: vec![utf8],
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![],
            k: false,
        }],
    );

    let string = b.name(&["String"]);
    let str_of_ba = b.name(&["String", "ofByteArray"]);
    let str_rec = b.name(&["String", "rec"]);
    let str_c = b.cnst(string, &[]);
    let str_of_ba_c = b.cnst(str_of_ba, &[]);
    let sm_ty = b.forall(str_c, su);
    let smin_ty = b.pis(&[ba_c, utf8_b0], b.app(b2, b.apps(str_of_ba_c, &[b1, b0])));
    b.add_inductive(
        &[IndTypeSpec {
            name: string,
            lparams: vec![],
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![string],
            ctors: vec![str_of_ba],
            num_nested: 0,
            flags: IndFlags {
                has_projections: true,
                has_eta: true,
                has_large_elim: true,
                ..Default::default()
            },
        }],
        &[CtorSpec {
            name: str_of_ba,
            lparams: vec![],
            ty: b.pis(&[ba_c, utf8_b0], str_c),
            induct: string,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
        }],
        &[RecSpec {
            name: str_rec,
            lparams: vec![u],
            ty: b.pis(&[sm_ty, smin_ty, str_c], b.app(b2, b0)),
            all: vec![string],
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecRuleSpec {
                ctor: str_of_ba,
                nfields: 2,
                rhs: b.lams(&[sm_ty, smin_ty, ba_c, utf8_b0], b.apps(b2, &[b1, b0])),
            }],
            k: false,
        }],
    );

    let ndjson = b.finish();
    let mut arena = parse_ndjson(ndjson.as_bytes()).expect("parse reducible witness arena");
    let (sess_res, _) = V2Session::from_arena(&arena, CheckConfig::default());
    let mut session = sess_res.expect("base arena must verify");
    let mut tx = session.begin_tx(&mut arena);

    let intern_path = |a: &mut sieve::arena::intern::GlobalArena, segs: &[&str]| -> NameId {
        let mut cur = NameId::ANONYMOUS;
        for &s in segs {
            cur = a.intern_name_str(cur, s);
        }
        cur
    };
    let n_str = intern_path(tx.arena_mut(), &["String"]);
    let n_char = intern_path(tx.arena_mut(), &["Char"]);
    let n_char_on = intern_path(tx.arena_mut(), &["Char", "ofNat"]);
    let n_u8 = intern_path(tx.arena_mut(), &["UInt8"]);
    let n_u8_on = intern_path(tx.arena_mut(), &["UInt8", "ofNat"]);
    let n_nil = intern_path(tx.arena_mut(), &["List", "nil"]);
    let n_cons = intern_path(tx.arena_mut(), &["List", "cons"]);
    let n_arr_mk = intern_path(tx.arena_mut(), &["Array", "mk"]);
    let n_ba_mk = intern_path(tx.arena_mut(), &["ByteArray", "mk"]);
    let n_enc = intern_path(tx.arena_mut(), &["List", "utf8Encode"]);

    let e_str_ty = tx.arena_mut().intern_const(n_str, &[]);
    let e_lit_a = tx.arena_mut().intern_expr(ExprInput::LitStr("a"));
    let e_char = tx.arena_mut().intern_const(n_char, &[]);
    let e_char_on = tx.arena_mut().intern_const(n_char_on, &[]);
    let e_u8 = tx.arena_mut().intern_const(n_u8, &[]);
    let e_u8_on = tx.arena_mut().intern_const(n_u8_on, &[]);
    let e_nil0 = tx.arena_mut().intern_const(n_nil, &[LevelId::ZERO]);
    let e_cons0 = tx.arena_mut().intern_const(n_cons, &[LevelId::ZERO]);
    let e_arr_mk0 = tx.arena_mut().intern_const(n_arr_mk, &[LevelId::ZERO]);
    let e_ba_mk = tx.arena_mut().intern_const(n_ba_mk, &[]);
    let e_enc = tx.arena_mut().intern_const(n_enc, &[]);
    let e_97 = tx.arena_mut().intern_nat_u64(97);

    let e_ch97 = tx.arena_mut().intern_app(e_char_on, e_97);
    let e_nil_ch = tx.arena_mut().intern_app(e_nil0, e_char);
    let e_cons_ch = tx.arena_mut().intern_app(e_cons0, e_char);
    let e_cons_ch_a = tx.arena_mut().intern_app(e_cons_ch, e_ch97);
    let e_chars = tx.arena_mut().intern_app(e_cons_ch_a, e_nil_ch);
    let e_lhs = tx.arena_mut().intern_app(e_enc, e_chars);

    let e_b97 = tx.arena_mut().intern_app(e_u8_on, e_97);
    let e_nil_u8 = tx.arena_mut().intern_app(e_nil0, e_u8);
    let e_cons_u8 = tx.arena_mut().intern_app(e_cons0, e_u8);
    let e_cons_u8_a = tx.arena_mut().intern_app(e_cons_u8, e_b97);
    let e_bytes = tx.arena_mut().intern_app(e_cons_u8_a, e_nil_u8);
    let e_arr_u8 = tx.arena_mut().intern_app(e_arr_mk0, e_u8);
    let e_arr_bytes = tx.arena_mut().intern_app(e_arr_u8, e_bytes);
    let e_rhs = tx.arena_mut().intern_app(e_ba_mk, e_arr_bytes);

    let empty_ctx = LocalCtx::new();
    tx.set_transparency(TransparencyMode::Reducible);

    // 1. Typing `"a"` under `TransparencyMode::Reducible` MUST succeed by running the Ring 0
    //    witness check in isolated `TransparencyMode::All`.
    let got_ty = tx
        .infer_expr(&empty_ctx, e_lit_a, &[])
        .expect("infer_expr on string literal must succeed under TransparencyMode::Reducible");
    assert!(
        tx.is_def_eq(&empty_ctx, got_ty, e_str_ty, &[]).unwrap(),
        "inferred type of \"a\" must be String"
    );

    // 2. Immediately afterwards on the SAME warm `V2Transaction` Heap under `Reducible`,
    //    `List.utf8Encode [Char.ofNat 97]` MUST NOT unfold (zero `Memo`/`EqCache` pollution!).
    assert!(
        !tx.is_def_eq(&empty_ctx, e_lhs, e_rhs, &[]).unwrap(),
        "Regular(1) List.utf8Encode must remain opaque under TransparencyMode::Reducible after string literal check"
    );
    let wh = tx.whnf(&empty_ctx, e_lhs, &[]).unwrap();
    let mut wh_head = wh;
    while tx.arena().get_expr(wh_head).tag == sieve::types::ExprTag::App {
        wh_head = sieve::types::ExprId(tx.arena().get_expr(wh_head).a);
    }
    let head_node = tx.arena().get_expr(wh_head);
    assert!(
        head_node.tag == sieve::types::ExprTag::Const && head_node.a == n_enc.0,
        "whnf under TransparencyMode::Reducible must keep head List.utf8Encode (not polluted All-transparency memo)"
    );

    // 3. Switching to `TransparencyMode::All` unfolds `List.utf8Encode` and proves `e_lhs ≡ e_rhs`.
    tx.set_transparency(TransparencyMode::All);
    assert!(
        tx.is_def_eq(&empty_ctx, e_lhs, e_rhs, &[]).unwrap(),
        "List.utf8Encode must unfold under TransparencyMode::All"
    );
}
