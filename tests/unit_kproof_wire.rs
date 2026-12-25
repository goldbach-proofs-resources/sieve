//! Issue #147 (Role-4 Red Team): Adversarial Malformed Binary & Differential
//! Regression Suite for the `KPRF\x01` (`.kproof`) Streaming Wire Format.
//!
//! Uses only the public crate API (`fast_lean_kernel::*`) and a self-contained,
//! zero-`unsafe`, zero-external-dependency `KProofEncoder` wire builder.

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::decl::{check_arena_with_config, topo_sort_olean_arena, CheckConfig};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::parse::kproof::{
    load_kproof_bytes, load_kproof_file, KPROOF_MAGIC, MAX_CONSTANTS, MAX_EXPRS, MAX_LEVELS,
    MAX_LIST_LEN, MAX_NAMES, MAX_STR_BYTES,
};
use fast_lean_kernel::types::{
    BinderInfo, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, KernelOutcome, LevelId, LevelNode,
    NameId, ReducibilityHints,
};
use std::path::Path;

const MAX_BIGNAT_BYTES: usize = 65_536;

// ============================================================================
// Pure, Zero-Unsafe, Zero-External-Dependency `KProofEncoder`
// ============================================================================

fn put_var_u64(buf: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        buf.push(((n & 0x7f) as u8) | 0x80);
        n >>= 7;
    }
    buf.push(n as u8);
}

fn put_var_u64_limbs(buf: &mut Vec<u8>, limbs: &[u64]) {
    let end = limbs.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1);
    if end == 0 {
        buf.push(0);
        return;
    }
    let active = &limbs[..end];
    let total_bits = (end - 1) * 64 + (64 - active[end - 1].leading_zeros() as usize);
    let mut bit_pos = 0usize;
    while bit_pos < total_bits {
        let word_idx = bit_pos / 64;
        let bit_off = bit_pos % 64;
        let lo = active[word_idx] >> bit_off;
        let hi = if bit_off > 0 && word_idx + 1 < active.len() {
            active[word_idx + 1] << (64 - bit_off)
        } else {
            0
        };
        let mut byte = ((lo | hi) & 0x7f) as u8;
        bit_pos += 7;
        if bit_pos < total_bits {
            byte |= 0x80;
        }
        buf.push(byte);
    }
}

fn put_str_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    put_var_u64(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

fn put_nat_list(buf: &mut Vec<u8>, xs: &[u64]) {
    put_var_u64(buf, xs.len() as u64);
    for &x in xs {
        put_var_u64(buf, x);
    }
}

#[derive(Clone, Default)]
struct KProofEncoder {
    name_buf: Vec<u8>,
    name_count: u64,
    level_buf: Vec<u8>,
    level_count: u64,
    expr_buf: Vec<u8>,
    expr_count: u64,
    const_buf: Vec<u8>,
    const_count: u64,
}

impl KProofEncoder {
    fn new() -> Self {
        Self {
            name_buf: Vec::new(),
            name_count: 1, // index 0 = Name::Anonymous
            level_buf: Vec::new(),
            level_count: 1, // index 0 = Level::Zero
            expr_buf: Vec::new(),
            expr_count: 0,
            const_buf: Vec::new(),
            const_count: 0,
        }
    }

    fn name_str(&mut self, parent: u64, s: &str) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(1);
        put_var_u64(&mut self.name_buf, parent);
        put_str_bytes(&mut self.name_buf, s.as_bytes());
        idx
    }

    fn name_path(&mut self, segs: &[&str]) -> u64 {
        let mut cur = 0u64;
        for &seg in segs {
            cur = self.name_str(cur, seg);
        }
        cur
    }

    fn name_num(&mut self, parent: u64, n: u64) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(2);
        put_var_u64(&mut self.name_buf, parent);
        put_var_u64(&mut self.name_buf, n);
        idx
    }

    fn raw_name_bytes(&mut self, raw: &[u8]) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.extend_from_slice(raw);
        idx
    }

    fn level_succ(&mut self, u: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(1);
        put_var_u64(&mut self.level_buf, u);
        idx
    }

    fn level_max(&mut self, u: u64, v: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(2);
        put_var_u64(&mut self.level_buf, u);
        put_var_u64(&mut self.level_buf, v);
        idx
    }

    fn level_imax(&mut self, u: u64, v: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(3);
        put_var_u64(&mut self.level_buf, u);
        put_var_u64(&mut self.level_buf, v);
        idx
    }

    fn level_param(&mut self, nm: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(4);
        put_var_u64(&mut self.level_buf, nm);
        idx
    }

    fn raw_level_bytes(&mut self, raw: &[u8]) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.extend_from_slice(raw);
        idx
    }

    fn expr_bvar(&mut self, k: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(0);
        put_var_u64(&mut self.expr_buf, k);
        idx
    }

    fn expr_sort(&mut self, u: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(1);
        put_var_u64(&mut self.expr_buf, u);
        idx
    }

    fn expr_const(&mut self, nm: u64, ls: &[u64]) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(2);
        put_var_u64(&mut self.expr_buf, nm);
        put_nat_list(&mut self.expr_buf, ls);
        idx
    }

    fn expr_app(&mut self, f: u64, a: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(3);
        put_var_u64(&mut self.expr_buf, f);
        put_var_u64(&mut self.expr_buf, a);
        idx
    }

    fn expr_app_many(&mut self, f: u64, args: &[u64]) -> u64 {
        let mut cur = f;
        for &a in args {
            cur = self.expr_app(cur, a);
        }
        cur
    }

    fn expr_lam(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(4);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    fn expr_lam_many(&mut self, nm: u64, doms: &[u64], body: u64) -> u64 {
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = self.expr_lam(nm, d, cur, 0);
        }
        cur
    }

    fn expr_forall(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(5);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    fn expr_pi_many(&mut self, nm: u64, doms: &[u64], body: u64) -> u64 {
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = self.expr_forall(nm, d, cur, 0);
        }
        cur
    }

    fn expr_let(&mut self, nm: u64, ty: u64, vl: u64, bd: u64, nd: bool) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(6);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, vl);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(u8::from(nd));
        idx
    }

    fn expr_nat_u64(&mut self, n: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(7);
        put_var_u64(&mut self.expr_buf, n);
        idx
    }

    fn expr_nat_limbs(&mut self, limbs: &[u64]) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(7);
        put_var_u64_limbs(&mut self.expr_buf, limbs);
        idx
    }

    fn expr_str(&mut self, s: &str) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(8);
        put_str_bytes(&mut self.expr_buf, s.as_bytes());
        idx
    }

    fn expr_proj(&mut self, tn: u64, fidx: u64, st: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(9);
        put_var_u64(&mut self.expr_buf, tn);
        put_var_u64(&mut self.expr_buf, fidx);
        put_var_u64(&mut self.expr_buf, st);
        idx
    }

    fn raw_expr_bytes(&mut self, raw: &[u8]) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.extend_from_slice(raw);
        idx
    }

    fn push_const_hdr(&mut self, tag: u8, name: u64, lps: &[u64], ty: u64) {
        self.const_count += 1;
        self.const_buf.push(tag);
        put_var_u64(&mut self.const_buf, name);
        put_nat_list(&mut self.const_buf, lps);
        put_var_u64(&mut self.const_buf, ty);
    }

    fn decl_thm(&mut self, name: u64, lps: &[u64], ty: u64, val: u64, all: &[u64]) {
        self.push_const_hdr(0, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        put_nat_list(&mut self.const_buf, all);
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_defn(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        val: u64,
        htag: u8,
        hval: u64,
        safety: u8,
        all: &[u64],
    ) {
        self.push_const_hdr(1, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(htag);
        put_var_u64(&mut self.const_buf, hval);
        self.const_buf.push(safety);
        put_nat_list(&mut self.const_buf, all);
    }

    fn decl_opaque(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        val: u64,
        is_unsafe: bool,
        all: &[u64],
    ) {
        self.push_const_hdr(2, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(u8::from(is_unsafe));
        put_nat_list(&mut self.const_buf, all);
    }

    fn decl_axiom(&mut self, name: u64, lps: &[u64], ty: u64, is_unsafe: bool) {
        self.push_const_hdr(3, name, lps, ty);
        self.const_buf.push(u8::from(is_unsafe));
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_induct(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        num_params: u64,
        num_indices: u64,
        all: &[u64],
        ctors: &[u64],
        num_nested: u64,
        is_rec: bool,
        is_unsafe: bool,
        is_reflexive: bool,
    ) {
        self.push_const_hdr(4, name, lps, ty);
        put_var_u64(&mut self.const_buf, num_params);
        put_var_u64(&mut self.const_buf, num_indices);
        put_nat_list(&mut self.const_buf, all);
        put_nat_list(&mut self.const_buf, ctors);
        put_var_u64(&mut self.const_buf, num_nested);
        self.const_buf.push(u8::from(is_rec));
        self.const_buf.push(u8::from(is_unsafe));
        self.const_buf.push(u8::from(is_reflexive));
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_ctor(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        induct: u64,
        cidx: u64,
        num_params: u64,
        num_fields: u64,
        is_unsafe: bool,
    ) {
        self.push_const_hdr(5, name, lps, ty);
        put_var_u64(&mut self.const_buf, induct);
        put_var_u64(&mut self.const_buf, cidx);
        put_var_u64(&mut self.const_buf, num_params);
        put_var_u64(&mut self.const_buf, num_fields);
        self.const_buf.push(u8::from(is_unsafe));
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_rec(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        all: &[u64],
        num_params: u64,
        num_indices: u64,
        num_motives: u64,
        num_minors: u64,
        rules: &[(u64, u64, u64)],
        k: bool,
        is_unsafe: bool,
    ) {
        self.push_const_hdr(6, name, lps, ty);
        put_nat_list(&mut self.const_buf, all);
        put_var_u64(&mut self.const_buf, num_params);
        put_var_u64(&mut self.const_buf, num_indices);
        put_var_u64(&mut self.const_buf, num_motives);
        put_var_u64(&mut self.const_buf, num_minors);
        put_var_u64(&mut self.const_buf, rules.len() as u64);
        for &(ctor, nfields, rhs) in rules {
            put_var_u64(&mut self.const_buf, ctor);
            put_var_u64(&mut self.const_buf, nfields);
            put_var_u64(&mut self.const_buf, rhs);
        }
        self.const_buf.push(u8::from(k));
        self.const_buf.push(u8::from(is_unsafe));
    }

    fn raw_const_bytes(&mut self, raw: &[u8]) {
        self.const_count += 1;
        self.const_buf.extend_from_slice(raw);
    }

    fn finish(&self, module: u64, extras: &[u64]) -> Vec<u8> {
        self.finish_custom(
            KPROOF_MAGIC,
            self.name_count,
            self.level_count,
            self.expr_count,
            module,
            extras,
            self.const_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_custom(
        &self,
        magic: &[u8],
        name_count: u64,
        level_count: u64,
        expr_count: u64,
        module: u64,
        extras: &[u64],
        const_count: u64,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(magic);
        put_var_u64(&mut out, name_count);
        out.extend_from_slice(&self.name_buf);
        put_var_u64(&mut out, level_count);
        out.extend_from_slice(&self.level_buf);
        put_var_u64(&mut out, expr_count);
        out.extend_from_slice(&self.expr_buf);
        put_var_u64(&mut out, module);
        put_nat_list(&mut out, extras);
        put_var_u64(&mut out, const_count);
        out.extend_from_slice(&self.const_buf);
        out
    }
}

fn assert_arena_empty(arena: &GlobalArena) {
    assert_eq!(arena.num_names(), 1);
    assert_eq!(arena.num_levels(), 1);
    assert_eq!(arena.num_exprs(), 0);
    assert_eq!(arena.num_decls(), 0);
    assert!(arena.inductive_blocks.is_empty());
}

fn minimal_valid_bytes() -> Vec<u8> {
    let mut b = KProofEncoder::new();
    let n_mod = b.name_str(0, "MinMod");
    let n_ax = b.name_str(n_mod, "P");
    let e_prop = b.expr_sort(0);
    b.decl_axiom(n_ax, &[], e_prop, false);
    b.finish(n_mod, &[n_ax])
}

/// Rich, self-contained, kernel-valid `.kproof` exercising all Name/Level/Expr/Decl kinds,
/// scrambled SMap hash-bucket order, mutual recursion, structures with `.proj`, `LetE` (dep &
/// non-dep), small & BigNat literals, `LitStr`, universe `Max`/`IMax`, `Axiom`, `Definition`,
/// `Opaque`, and `Theorem`.
fn build_rich_valid_kproof_bytes() -> Vec<u8> {
    let mut b = KProofEncoder::new();

    let n_mod = b.name_str(0, "WireSuite");
    let n_u = b.name_str(0, "u");
    let n_x = b.name_str(0, "x");
    let n_y = b.name_str(0, "y");
    let n_num = b.name_num(n_mod, 7);

    let n_nat = b.name_path(&["Nat"]);
    let n_nat_zero = b.name_path(&["Nat", "zero"]);
    let n_nat_succ = b.name_path(&["Nat", "succ"]);
    let n_nat_rec = b.name_path(&["Nat", "rec"]);

    let n_box = b.name_str(n_mod, "BoxNat");
    let n_box_mk = b.name_str(n_box, "mk");
    let n_box_rec = b.name_str(n_box, "rec");

    let n_mut_a = b.name_str(n_mod, "MutA");
    let n_mut_a_mk = b.name_str(n_mut_a, "mk");
    let n_mut_a_rec = b.name_str(n_mut_a, "rec");
    let n_mut_b = b.name_str(n_mod, "MutB");
    let n_mut_b_mk0 = b.name_str(n_mut_b, "mk0");
    let n_mut_b_mk1 = b.name_str(n_mut_b, "mk1");
    let n_mut_b_rec = b.name_str(n_mut_b, "rec");

    let n_byte_array = b.name_path(&["ByteArray"]);
    let n_ba_valid = b.name_path(&["ByteArray", "IsValidUTF8"]);
    let n_string = b.name_path(&["String"]);
    let n_string_ctor = b.name_path(&["String", "ofByteArray"]);
    let n_string_rec = b.name_path(&["String", "rec"]);
    let n_ax_poly = b.name_str(n_mod, "axPoly");
    let n_def_poly = b.name_str(n_mod, "idPoly");
    let n_def_box = b.name_str(n_mod, "wrapNat");
    let n_def_unbox = b.name_str(n_mod, "unwrapNat");
    let n_def_str = b.name_str(n_mod, "banner");
    let n_op_val = b.name_str(n_mod, "opSmall");
    let n_op_big = b.name_str(n_mod, "opBig");
    let n_thm_main = b.name_str(n_mod, "thmMain");
    let n_thm_let = b.name_str(n_mod, "thmLet");

    // Levels: Zero(0), Succ, Param, Max, IMax
    let l1 = b.level_succ(0);
    let lu = b.level_param(n_u);
    let lmax = b.level_max(l1, lu);
    let limax = b.level_imax(l1, lu);

    // Core expressions
    let b0 = b.expr_bvar(0);
    let b1 = b.expr_bvar(1);
    let b2 = b.expr_bvar(2);
    let b3 = b.expr_bvar(3);
    let b4 = b.expr_bvar(4);
    let b5 = b.expr_bvar(5);
    let prop = b.expr_sort(0);
    let type0 = b.expr_sort(l1);
    let sort_u = b.expr_sort(lu);
    let sort_max = b.expr_sort(lmax);
    let sort_imax = b.expr_sort(limax);

    // Nat inductive types & rules
    let nat_c = b.expr_const(n_nat, &[]);
    let zero_c = b.expr_const(n_nat_zero, &[]);
    let succ_c = b.expr_const(n_nat_succ, &[]);
    let nat_rec_c = b.expr_const(n_nat_rec, &[lu]);
    let nat_succ_ty = b.expr_pi_many(n_x, &[nat_c], nat_c);
    let nat_mot = b.expr_pi_many(n_x, &[nat_c], sort_u);
    let nat_m_zero = b.expr_app(b0, zero_c);
    let nat_ih_ty = b.expr_app(b2, b0);
    let nat_succ_b1 = b.expr_app(succ_c, b1);
    let nat_m_succ_ret = b.expr_app(b3, nat_succ_b1);
    let nat_m_succ = b.expr_pi_many(n_x, &[nat_c, nat_ih_ty], nat_m_succ_ret);
    let nat_rec_ret = b.expr_app(b3, b0);
    let nat_rec_ty = b.expr_pi_many(n_x, &[nat_mot, nat_m_zero, nat_m_succ, nat_c], nat_rec_ret);
    let nat_rhs_zero = b.expr_lam_many(n_x, &[nat_mot, nat_m_zero, nat_m_succ], b1);
    let nat_rec_call = b.expr_app_many(nat_rec_c, &[b3, b2, b1, b0]);
    let nat_rhs_succ_body = b.expr_app_many(b1, &[b0, nat_rec_call]);
    let nat_rhs_succ = b.expr_lam_many(
        n_x,
        &[nat_mot, nat_m_zero, nat_m_succ, nat_c],
        nat_rhs_succ_body,
    );

    // BoxNat structure (single-ctor non-Prop, allows Proj)
    let box_c = b.expr_const(n_box, &[]);
    let box_mk_c = b.expr_const(n_box_mk, &[]);
    let box_mk_ty = b.expr_pi_many(n_x, &[nat_c], box_c);
    let box_mot = b.expr_pi_many(n_x, &[box_c], sort_u);
    let box_mk_b0 = b.expr_app(box_mk_c, b0);
    let box_m_mk_ret = b.expr_app(b1, box_mk_b0);
    let box_m_mk = b.expr_pi_many(n_x, &[nat_c], box_m_mk_ret);
    let box_rec_ret = b.expr_app(b2, b0);
    let box_rec_ty = b.expr_pi_many(n_x, &[box_mot, box_m_mk, box_c], box_rec_ret);
    let box_rhs_mk_body = b.expr_app(b1, b0);
    let box_rhs_mk = b.expr_lam_many(n_x, &[box_mot, box_m_mk, nat_c], box_rhs_mk_body);

    // Mutual inductive MutA / MutB in Prop (recursive, 3 constructors total)
    let a_c = b.expr_const(n_mut_a, &[]);
    let b_c = b.expr_const(n_mut_b, &[]);
    let a_mk_c = b.expr_const(n_mut_a_mk, &[]);
    let b_mk0_c = b.expr_const(n_mut_b_mk0, &[]);
    let b_mk1_c = b.expr_const(n_mut_b_mk1, &[]);
    let a_rec_c = b.expr_const(n_mut_a_rec, &[]);
    let b_rec_c = b.expr_const(n_mut_b_rec, &[]);

    let a_mk_ty = b.expr_pi_many(n_y, &[b_c], a_c);
    let b_mk1_ty = b.expr_pi_many(n_x, &[a_c], b_c);

    let mot_a = b.expr_pi_many(n_x, &[a_c], prop);
    let mot_b = b.expr_pi_many(n_y, &[b_c], prop);

    let m_a_ih = b.expr_app(b1, b0);
    let a_mk_b1 = b.expr_app(a_mk_c, b1);
    let m_a_ret = b.expr_app(b3, a_mk_b1);
    let m_a_mk = b.expr_pi_many(n_x, &[b_c, m_a_ih], m_a_ret);

    let m_b_mk0 = b.expr_app(b1, b_mk0_c);

    let m_b_ih = b.expr_app(b4, b0);
    let b_mk1_b1 = b.expr_app(b_mk1_c, b1);
    let m_b_ret = b.expr_app(b4, b_mk1_b1);
    let m_b_mk1 = b.expr_pi_many(n_x, &[a_c, m_b_ih], m_b_ret);

    let mut_doms = [mot_a, mot_b, m_a_mk, m_b_mk0, m_b_mk1];
    let a_rec_ret = b.expr_app(b5, b0);
    let a_rec_ty = b.expr_pi_many(
        n_x,
        &[mot_a, mot_b, m_a_mk, m_b_mk0, m_b_mk1, a_c],
        a_rec_ret,
    );
    let b_rec_ret = b.expr_app(b4, b0);
    let b_rec_ty = b.expr_pi_many(
        n_x,
        &[mot_a, mot_b, m_a_mk, m_b_mk0, m_b_mk1, b_c],
        b_rec_ret,
    );

    let rhs_a_mk_call = b.expr_app_many(b_rec_c, &[b5, b4, b3, b2, b1, b0]);
    let rhs_a_mk_body = b.expr_app_many(b3, &[b0, rhs_a_mk_call]);
    let rhs_a_mk = b.expr_lam_many(
        n_x,
        &[mot_a, mot_b, m_a_mk, m_b_mk0, m_b_mk1, b_c],
        rhs_a_mk_body,
    );

    let rhs_b_mk0 = b.expr_lam_many(n_x, &mut_doms, b1);
    let rhs_b_mk1_call = b.expr_app_many(a_rec_c, &[b5, b4, b3, b2, b1, b0]);
    let rhs_b_mk1_body = b.expr_app_many(b1, &[b0, rhs_b_mk1_call]);
    let rhs_b_mk1 = b.expr_lam_many(
        n_x,
        &[mot_a, mot_b, m_a_mk, m_b_mk0, m_b_mk1, a_c],
        rhs_b_mk1_body,
    );

    // Canonical Lean 4.36 String inductive (`String.ofByteArray`)
    let ba_c = b.expr_const(n_byte_array, &[]);
    let ba_valid_c = b.expr_const(n_ba_valid, &[]);
    let ba_valid_ty = b.expr_pi_many(n_x, &[ba_c], prop);
    let str_c = b.expr_const(n_string, &[]);
    let str_ctor_c = b.expr_const(n_string_ctor, &[]);
    let valid_b0 = b.expr_app(ba_valid_c, b0);
    let str_ctor_ty = b.expr_pi_many(n_x, &[ba_c, valid_b0], str_c);
    let str_mot = b.expr_pi_many(n_x, &[str_c], sort_u);
    let str_ctor_app = b.expr_app_many(str_ctor_c, &[b1, b0]);
    let str_minor_ret = b.expr_app(b2, str_ctor_app);
    let str_minor = b.expr_pi_many(n_x, &[ba_c, valid_b0], str_minor_ret);
    let str_rec_ret = b.expr_app(b2, b0);
    let str_rec_ty = b.expr_pi_many(n_x, &[str_mot, str_minor, str_c], str_rec_ret);
    let str_rhs_body = b.expr_app_many(b2, &[b1, b0]);
    let str_rhs = b.expr_lam_many(n_x, &[str_mot, str_minor, ba_c, valid_b0], str_rhs_body);

    // Definitions, Opaque, Axiom, Literals, Proj, LetE, BinderInfo variants
    let e_str = b.expr_str("kproof-α-🚀");
    let e_nat_small = b.expr_nat_u64(42);
    let e_nat_big = b.expr_nat_limbs(&[1, 1]); // 2^64 + 1

    let id_poly_inner_ty = b.expr_forall(n_y, b0, b1, 1);
    let id_poly_ty = b.expr_forall(n_x, sort_imax, id_poly_inner_ty, 2);
    let id_poly_inner_val = b.expr_lam(n_y, b0, b0, 3);
    let id_poly_val = b.expr_lam(n_x, sort_imax, id_poly_inner_val, 0);

    let wrap_body = b.expr_app(box_mk_c, b0);
    let wrap_val = b.expr_lam(n_x, nat_c, wrap_body, 0);
    let unwrap_ty = b.expr_pi_many(n_x, &[box_c], nat_c);
    let unwrap_body = b.expr_proj(n_box, 0, b0);
    let unwrap_val = b.expr_lam(n_x, box_c, unwrap_body, 0);

    let succ_b0 = b.expr_app(succ_c, b0);
    let op_small_val = b.expr_let(n_x, nat_c, e_nat_small, succ_b0, false);

    // Theorem proofs
    let proof_main = b.expr_app(a_mk_c, b_mk0_c);
    let wrap_const = b.expr_const(n_def_box, &[]);
    let unwrap_const = b.expr_const(n_def_unbox, &[]);
    let wrapped_big = b.expr_app(wrap_const, e_nat_big);
    let unboxed_big = b.expr_app(unwrap_const, wrapped_big);
    let b_mk1_main = b.expr_app(b_mk1_c, proof_main);
    let proof_nested = b.expr_app(a_mk_c, b_mk1_main);
    let thm_let_ty = b.expr_pi_many(n_x, &[nat_c], a_c);
    let thm_let_lam = b.expr_lam(n_x, nat_c, b1, 0);
    let thm_let_body = b.expr_let(n_y, a_c, proof_nested, thm_let_lam, true);
    let thm_let_val = b.expr_let(n_x, nat_c, unboxed_big, thm_let_body, false);

    // Emit declarations deliberately in scrambled order to verify block clustering + sorting + topo_sort!
    b.decl_ctor(n_mut_b_mk1, &[], b_mk1_ty, n_mut_b, 1, 0, 1, false);
    b.decl_thm(n_thm_let, &[], thm_let_ty, thm_let_val, &[n_thm_let]);
    b.decl_rec(
        n_mut_b_rec,
        &[],
        b_rec_ty,
        &[n_mut_a, n_mut_b],
        0,
        0,
        2,
        3,
        &[(n_mut_b_mk0, 0, rhs_b_mk0), (n_mut_b_mk1, 1, rhs_b_mk1)],
        false,
        false,
    );
    b.decl_defn(
        n_def_unbox,
        &[],
        unwrap_ty,
        unwrap_val,
        1,
        0,
        1,
        &[n_def_unbox],
    );
    b.decl_ctor(n_nat_succ, &[], nat_succ_ty, n_nat, 1, 0, 1, false);
    b.decl_induct(
        n_mut_b,
        &[],
        prop,
        0,
        0,
        &[n_mut_a, n_mut_b],
        &[n_mut_b_mk0, n_mut_b_mk1],
        0,
        true,
        false,
        false,
    );
    b.decl_defn(n_def_str, &[], str_c, e_str, 0, 0, 1, &[n_def_str]);
    b.decl_rec(
        n_box_rec,
        &[n_u],
        box_rec_ty,
        &[n_box],
        0,
        0,
        1,
        1,
        &[(n_box_mk, 1, box_rhs_mk)],
        false,
        false,
    );
    b.decl_ctor(n_mut_b_mk0, &[], b_c, n_mut_b, 0, 0, 0, false);
    b.decl_axiom(n_ax_poly, &[n_u], sort_max, false);
    b.decl_rec(
        n_mut_a_rec,
        &[],
        a_rec_ty,
        &[n_mut_a, n_mut_b],
        0,
        0,
        2,
        3,
        &[(n_mut_a_mk, 1, rhs_a_mk)],
        false,
        false,
    );
    b.decl_opaque(n_op_val, &[], nat_c, op_small_val, false, &[n_op_val]);
    b.decl_induct(
        n_nat,
        &[],
        type0,
        0,
        0,
        &[n_nat],
        &[n_nat_zero, n_nat_succ],
        0,
        true,
        false,
        false,
    );
    b.decl_ctor(n_box_mk, &[], box_mk_ty, n_box, 0, 0, 1, false);
    b.decl_induct(
        n_mut_a,
        &[],
        prop,
        0,
        0,
        &[n_mut_a, n_mut_b],
        &[n_mut_a_mk],
        0,
        true,
        false,
        false,
    );
    b.decl_defn(
        n_def_poly,
        &[n_u],
        id_poly_ty,
        id_poly_val,
        2,
        4,
        1,
        &[n_def_poly],
    );
    b.decl_ctor(n_nat_zero, &[], nat_c, n_nat, 0, 0, 0, false);
    b.decl_axiom(n_byte_array, &[], type0, false);
    b.decl_axiom(n_ba_valid, &[], ba_valid_ty, false);
    b.decl_induct(
        n_string,
        &[],
        type0,
        0,
        0,
        &[n_string],
        &[n_string_ctor],
        0,
        false,
        false,
        false,
    );
    b.decl_ctor(n_string_ctor, &[], str_ctor_ty, n_string, 0, 0, 2, false);
    b.decl_rec(
        n_string_rec,
        &[n_u],
        str_rec_ty,
        &[n_string],
        0,
        0,
        1,
        1,
        &[(n_string_ctor, 2, str_rhs)],
        false,
        false,
    );
    b.decl_ctor(n_mut_a_mk, &[], a_mk_ty, n_mut_a, 0, 0, 1, false);
    b.decl_rec(
        n_nat_rec,
        &[n_u],
        nat_rec_ty,
        &[n_nat],
        0,
        0,
        1,
        2,
        &[(n_nat_zero, 0, nat_rhs_zero), (n_nat_succ, 1, nat_rhs_succ)],
        false,
        false,
    );
    b.decl_induct(
        n_box,
        &[],
        type0,
        0,
        0,
        &[n_box],
        &[n_box_mk],
        0,
        false,
        false,
        false,
    );
    b.decl_defn(n_def_box, &[], box_mk_ty, wrap_val, 2, 3, 1, &[n_def_box]);
    b.decl_opaque(n_op_big, &[], nat_c, e_nat_big, false, &[n_op_big]);
    b.decl_defn(n_num, &[], nat_c, zero_c, 0, 0, 1, &[n_num]);
    b.decl_thm(n_thm_main, &[], a_c, proof_main, &[n_thm_main]);

    b.finish(n_mod, &[n_thm_main, n_thm_let, n_num])
}

// ============================================================================
// 1–4. Header, Magic, Version, Empty Tables & Trailing Bytes
// ============================================================================

#[test]
fn rejects_empty_and_short_headers() {
    for raw in [
        b"".as_slice(),
        b"K".as_slice(),
        b"KP".as_slice(),
        b"KPR".as_slice(),
        b"KPRF".as_slice(),
    ] {
        let mut arena = GlobalArena::new();
        let err = load_kproof_bytes(raw, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_magic", "input len={}", raw.len());
        assert_arena_empty(&arena);
    }
}

#[test]
fn rejects_wrong_magic_prefix_and_bad_versions() {
    let valid = minimal_valid_bytes();

    for bad_prefix in [
        b"olean\x01".as_slice(),
        b"kprf\x01".as_slice(),
        b"XPRF\x01".as_slice(),
        b"KXRF\x01".as_slice(),
        b"KPXF\x01".as_slice(),
        b"KPRX\x01".as_slice(),
        b"KPRF\x00".as_slice(),
        b"KPRF\x02".as_slice(),
        b"KPRF\xff".as_slice(),
    ] {
        let mut arena = GlobalArena::new();
        let err = load_kproof_bytes(bad_prefix, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_magic", "prefix={bad_prefix:?}");
        assert_arena_empty(&arena);
    }

    for bad_ver in [0x00u8, 0x02, 0x7f, 0xff] {
        let mut patched = valid.clone();
        patched[4] = bad_ver;
        let mut arena = GlobalArena::new();
        let err = load_kproof_bytes(&patched, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_magic", "version=0x{bad_ver:02x}");
        assert_arena_empty(&arena);
    }
}

#[test]
fn rejects_zero_name_root_and_zero_level_root() {
    let mut arena = GlobalArena::new();

    // n_names == 0
    let zero_names = KProofEncoder::new().finish_custom(KPROOF_MAGIC, 0, 1, 0, 0, &[], 0);
    let err = load_kproof_bytes(&zero_names, &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(err.detail.contains("anonymous root"), "{}", err.detail);
    assert_arena_empty(&arena);

    // n_names == 1, n_levels == 0
    let zero_levels = KProofEncoder::new().finish_custom(KPROOF_MAGIC, 1, 0, 0, 0, &[], 0);
    let err = load_kproof_bytes(&zero_levels, &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(err.detail.contains("zero root"), "{}", err.detail);
    assert_arena_empty(&arena);
}

#[test]
fn rejects_trailing_garbage_bytes() {
    for base in [minimal_valid_bytes(), build_rich_valid_kproof_bytes()] {
        for suffix in [vec![0x00], vec![0xff], b"JUNK".to_vec(), vec![0xaa; 64]] {
            let mut mutated = base.clone();
            mutated.extend_from_slice(&suffix);
            let mut arena = GlobalArena::new();
            let err = load_kproof_bytes(&mutated, &mut arena).unwrap_err();
            assert_eq!(err.code, "kproof_format");
            assert!(
                err.detail.contains("trailing bytes"),
                "expected trailing bytes diagnostic, got: {}",
                err.detail
            );
            assert_arena_empty(&arena);
        }
    }
}

// ============================================================================
// 5–8. LEB128 Varint & BigNat Overflows, Truncation & Boundaries
// ============================================================================

#[test]
fn rejects_leb128_u64_10th_byte_overflow_and_overlong_streams() {
    let mut arena = GlobalArena::new();

    // 10th byte >= 0x02 overflows u64
    for tenth in [0x02u8, 0x03, 0x7f] {
        let mut buf = Vec::from(*KPROOF_MAGIC);
        buf.extend_from_slice(&[0x80; 9]);
        buf.push(tenth);
        let err = load_kproof_bytes(&buf, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_overflow", "tenth=0x{tenth:02x}");
        assert_arena_empty(&arena);
    }

    // More than 10 continuation bytes (> 10 bytes LEB128 for u64)
    for extra_cont in [10usize, 11, 24] {
        let mut buf = Vec::from(*KPROOF_MAGIC);
        buf.resize(buf.len() + extra_cont, 0x80);
        buf.push(0x00);
        let err = load_kproof_bytes(&buf, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_overflow");
        assert_arena_empty(&arena);
    }

    // 10th byte overflow inside Name::Num
    let mut b_num = KProofEncoder::new();
    let mut raw = vec![2u8, 0u8]; // tag=2 (Num), parent=0
    raw.extend_from_slice(&[0xff; 9]);
    raw.push(0x02);
    b_num.raw_name_bytes(&raw);
    let err = load_kproof_bytes(&b_num.finish(0, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_overflow");

    // Exact u64::MAX (9 * 0xff + 0x01) in Name::Num MUST succeed
    let mut b_ok = KProofEncoder::new();
    let id_max = b_ok.name_num(0, u64::MAX);
    let stats = load_kproof_bytes(&b_ok.finish(id_max, &[]), &mut arena).unwrap();
    assert_eq!(stats.header.module_name, u64::MAX.to_string());
    assert!(matches!(
        arena.get_name(stats.header.module),
        fast_lean_kernel::arena::names::NameRef::Num { n, .. } if n == u64::MAX
    ));
}

#[test]
fn rejects_unterminated_leb128_at_eof() {
    let mut arena = GlobalArena::new();

    // Unterminated varint right after magic
    for len in [1usize, 5, 9] {
        let mut buf = Vec::from(*KPROOF_MAGIC);
        buf.resize(buf.len() + len, 0x80);
        let err = load_kproof_bytes(&buf, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_truncated", "len={len}");
    }

    // Unterminated varint in Expr::BVar
    let mut bvar_eof = Vec::from(*KPROOF_MAGIC);
    put_var_u64(&mut bvar_eof, 1); // 1 name
    put_var_u64(&mut bvar_eof, 1); // 1 level
    put_var_u64(&mut bvar_eof, 1); // 1 expr
    bvar_eof.push(0); // Expr::BVar
    bvar_eof.extend_from_slice(&[0x80; 4]);
    assert_eq!(
        load_kproof_bytes(&bvar_eof, &mut arena).unwrap_err().code,
        "kproof_truncated"
    );

    // Unterminated BigNat both before and inside read_big_nat_slow (>= 10 continuation bytes)
    for cont_len in [3usize, 10, 32] {
        let mut bignat_eof = Vec::from(*KPROOF_MAGIC);
        put_var_u64(&mut bignat_eof, 1);
        put_var_u64(&mut bignat_eof, 1);
        put_var_u64(&mut bignat_eof, 1);
        bignat_eof.push(7); // LitNat
        bignat_eof.resize(bignat_eof.len() + cont_len, 0x80);
        let err = load_kproof_bytes(&bignat_eof, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_truncated", "cont_len={cont_len}");
    }
}

#[test]
fn rejects_u32_varint_overflow_in_expr_and_decl_fields() {
    let over_u32 = u64::from(u32::MAX) + 1;
    let mut arena = GlobalArena::new();

    // Expr::BVar
    let mut b = KProofEncoder::new();
    b.expr_bvar(over_u32);
    assert_eq!(
        load_kproof_bytes(&b.finish(0, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_overflow"
    );

    // Expr::Proj field_idx
    let mut b = KProofEncoder::new();
    let e_sort = b.expr_sort(0);
    b.expr_proj(0, over_u32, e_sort);
    assert_eq!(
        load_kproof_bytes(&b.finish(0, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_overflow"
    );

    // Decl::Definition Regular(height > u32::MAX)
    let mut b = KProofEncoder::new();
    let n_d = b.name_str(0, "d");
    let e_sort = b.expr_sort(0);
    b.decl_defn(n_d, &[], e_sort, e_sort, 2, over_u32, 1, &[n_d]);
    assert_eq!(
        load_kproof_bytes(&b.finish(n_d, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_overflow"
    );

    // Decl::Definition Opaque/Abbrev ignores hval (so u64::MAX succeeds here)
    let mut b_ok = KProofEncoder::new();
    let n_d = b_ok.name_str(0, "d_ok");
    let e_sort = b_ok.expr_sort(0);
    b_ok.decl_defn(n_d, &[], e_sort, e_sort, 0, u64::MAX, 1, &[n_d]);
    assert!(load_kproof_bytes(&b_ok.finish(n_d, &[]), &mut arena).is_ok());

    // Decl::Inductive num_params / num_indices / num_nested > u32::MAX
    for (np, ni, nn) in [(over_u32, 0, 0), (0, over_u32, 0), (0, 0, over_u32)] {
        let mut b = KProofEncoder::new();
        let n_i = b.name_str(0, "I");
        let e_sort = b.expr_sort(0);
        b.decl_induct(
            n_i,
            &[],
            e_sort,
            np,
            ni,
            &[n_i],
            &[],
            nn,
            false,
            false,
            false,
        );
        assert_eq!(
            load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_overflow"
        );
    }

    // Decl::Constructor cidx / num_params / num_fields > u32::MAX
    for (cidx, np, nf) in [(over_u32, 0, 0), (0, over_u32, 0), (0, 0, over_u32)] {
        let mut b = KProofEncoder::new();
        let n_i = b.name_str(0, "I");
        let n_c = b.name_str(n_i, "mk");
        let e_sort = b.expr_sort(0);
        b.decl_induct(
            n_i,
            &[],
            e_sort,
            0,
            0,
            &[n_i],
            &[n_c],
            0,
            false,
            false,
            false,
        );
        b.decl_ctor(n_c, &[], e_sort, n_i, cidx, np, nf, false);
        assert_eq!(
            load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_overflow"
        );
    }

    // Decl::Recursor u32 fields & rule.nfields > u32::MAX
    for (np, ni, nm, nmin, nf) in [
        (over_u32, 0, 1, 0, 0),
        (0, over_u32, 1, 0, 0),
        (0, 0, over_u32, 0, 0),
        (0, 0, 1, over_u32, 0),
        (0, 0, 1, 0, over_u32),
    ] {
        let mut b = KProofEncoder::new();
        let n_i = b.name_str(0, "I");
        let n_c = b.name_str(n_i, "mk");
        let n_r = b.name_str(n_i, "rec");
        let e_sort = b.expr_sort(0);
        b.decl_induct(
            n_i,
            &[],
            e_sort,
            0,
            0,
            &[n_i],
            &[n_c],
            0,
            false,
            false,
            false,
        );
        b.decl_ctor(n_c, &[], e_sort, n_i, 0, 0, 0, false);
        b.decl_rec(
            n_r,
            &[],
            e_sort,
            &[n_i],
            np,
            ni,
            nm,
            nmin,
            &[(n_c, nf, e_sort)],
            false,
            false,
        );
        assert_eq!(
            load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_overflow"
        );
    }
}

#[test]
fn bignat_boundary_values_and_65536_byte_limit() {
    // Boundary valid values: 2^63, u64::MAX, 2^64, 2^128 + 7, overlong zero, exact 65536-byte varint.
    let mut b = KProofEncoder::new();
    let e_2_63 = b.expr_nat_u64(1u64 << 63);
    let e_u64_max = b.expr_nat_u64(u64::MAX);
    let e_2_64 = b.expr_nat_limbs(&[0, 1]);
    let e_2_128_7 = b.expr_nat_limbs(&[7, 0, 1]);

    // Overlong zero (11 bytes): [0x80; 10] + [0x00] -> slow path decodes 0 -> canonicalizes inline!
    let mut raw_overlong_zero = vec![7u8];
    raw_overlong_zero.resize(11, 0x80);
    raw_overlong_zero.push(0x00);
    let e_overlong_zero = b.raw_expr_bytes(&raw_overlong_zero);

    // Exact MAX_BIGNAT_BYTES (65,536 bytes): 65,535 * 0x80 + 0x01
    let mut raw_max_ok = vec![7u8];
    raw_max_ok.resize(1 + MAX_BIGNAT_BYTES - 1, 0x80);
    raw_max_ok.push(0x01);
    let e_max_ok = b.raw_expr_bytes(&raw_max_ok);

    let mut arena = GlobalArena::new();
    let stats = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap();
    assert_eq!(stats.exprs, 6);
    assert_eq!(
        arena.get_lit_nat_u64(ExprId(e_2_63 as u32)),
        Some(1u64 << 63)
    );
    assert_eq!(
        arena.get_lit_nat_u64(ExprId(e_u64_max as u32)),
        Some(u64::MAX)
    );
    assert_eq!(
        arena.get_lit_nat_u64(ExprId(e_overlong_zero as u32)),
        Some(0)
    );
    assert_eq!(
        arena
            .get_lit_bignat(ExprId(e_2_64 as u32))
            .unwrap()
            .to_string(),
        "18446744073709551616"
    );
    assert_eq!(
        arena
            .get_lit_bignat(ExprId(e_2_128_7 as u32))
            .unwrap()
            .to_u64_digits(),
        vec![7, 0, 1]
    );
    assert_eq!(
        arena
            .get_lit_bignat(ExprId(e_max_ok as u32))
            .unwrap()
            .bits(),
        (MAX_BIGNAT_BYTES as u64 - 1) * 7 + 1
    );

    // Exceeding MAX_BIGNAT_BYTES: 65,536 bytes of 0x80 + terminator 0x01
    let mut b_over = KProofEncoder::new();
    let mut raw_over = vec![7u8];
    raw_over.resize(1 + MAX_BIGNAT_BYTES, 0x80);
    raw_over.push(0x01);
    b_over.raw_expr_bytes(&raw_over);
    let mut arena2 = GlobalArena::new();
    let err = load_kproof_bytes(&b_over.finish(0, &[]), &mut arena2).unwrap_err();
    assert_eq!(err.code, "kproof_overflow");
    assert_arena_empty(&arena2);

    // 65,536 bytes of 0x80 without terminator hits limit check before EOF
    let mut b_unterm = KProofEncoder::new();
    let mut raw_unterm = vec![7u8];
    raw_unterm.resize(1 + MAX_BIGNAT_BYTES, 0x80);
    b_unterm.raw_expr_bytes(&raw_unterm);
    let err = load_kproof_bytes(&b_unterm.finish(0, &[]), &mut arena2).unwrap_err();
    assert_eq!(err.code, "kproof_overflow");
}

// ============================================================================
// 9–10. Security Limits Rejection (`MAX_*`)
// ============================================================================

#[test]
fn rejects_table_count_limits_names_levels_exprs_consts() {
    let mut arena = GlobalArena::new();

    for (name_n, level_n, expr_n, const_n, label) in [
        ((MAX_NAMES + 1) as u64, 1, 0, 0, "n_names"),
        (u64::MAX, 1, 0, 0, "n_names_max"),
        (1, (MAX_LEVELS + 1) as u64, 0, 0, "n_levels"),
        (1, u64::MAX, 0, 0, "n_levels_max"),
        (1, 1, (MAX_EXPRS + 1) as u64, 0, "n_exprs"),
        (1, 1, u64::MAX, 0, "n_exprs_max"),
        (1, 1, 0, (MAX_CONSTANTS + 1) as u64, "n_constants"),
        (1, 1, 0, u64::MAX, "n_constants_max"),
    ] {
        let bytes = KProofEncoder::new().finish_custom(
            KPROOF_MAGIC,
            name_n,
            level_n,
            expr_n,
            0,
            &[],
            const_n,
        );
        let err = load_kproof_bytes(&bytes, &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_limit", "{label}: {}", err.detail);
        assert_arena_empty(&arena);
    }
}

#[test]
fn rejects_string_and_list_length_limits_across_all_contexts() {
    let mut arena = GlobalArena::new();
    let over_str = (MAX_STR_BYTES + 1) as u64;
    let over_list = (MAX_LIST_LEN + 1) as u64;

    // 1. Name::Str > MAX_STR_BYTES
    let mut b = KProofEncoder::new();
    let mut raw = vec![1u8, 0u8];
    put_var_u64(&mut raw, over_str);
    b.raw_name_bytes(&raw);
    assert_eq!(
        load_kproof_bytes(&b.finish(0, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_limit"
    );

    // 2. Expr::LitStr > MAX_STR_BYTES
    let mut b = KProofEncoder::new();
    let mut raw = vec![8u8];
    put_var_u64(&mut raw, over_str);
    b.raw_expr_bytes(&raw);
    assert_eq!(
        load_kproof_bytes(&b.finish(0, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_limit"
    );

    // 3. Expr::Const level list > MAX_LIST_LEN
    let mut b = KProofEncoder::new();
    let mut raw = vec![2u8, 0u8];
    put_var_u64(&mut raw, over_list);
    b.raw_expr_bytes(&raw);
    assert_eq!(
        load_kproof_bytes(&b.finish(0, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_limit"
    );

    // 4. Module header extras > MAX_LIST_LEN
    let mut over_extras = Vec::from(*KPROOF_MAGIC);
    put_var_u64(&mut over_extras, 1);
    put_var_u64(&mut over_extras, 1);
    put_var_u64(&mut over_extras, 0);
    put_var_u64(&mut over_extras, 0);
    put_var_u64(&mut over_extras, over_list);
    assert_eq!(
        load_kproof_bytes(&over_extras, &mut arena)
            .unwrap_err()
            .code,
        "kproof_limit"
    );

    // 5. Decl level_params > MAX_LIST_LEN
    let mut b = KProofEncoder::new();
    let n_ax = b.name_str(0, "ax");
    let mut raw = vec![3u8]; // Axiom
    put_var_u64(&mut raw, n_ax);
    put_var_u64(&mut raw, over_list);
    b.raw_const_bytes(&raw);
    assert_eq!(
        load_kproof_bytes(&b.finish(n_ax, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_limit"
    );

    // 6. Decl::Theorem `all` list > MAX_LIST_LEN
    let mut b = KProofEncoder::new();
    let n_t = b.name_str(0, "t");
    let e_sort = b.expr_sort(0);
    let mut raw = vec![0u8];
    put_var_u64(&mut raw, n_t);
    put_nat_list(&mut raw, &[]);
    put_var_u64(&mut raw, e_sort);
    put_var_u64(&mut raw, e_sort);
    put_var_u64(&mut raw, over_list);
    b.raw_const_bytes(&raw);
    assert_eq!(
        load_kproof_bytes(&b.finish(n_t, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_limit"
    );

    // 7. Decl::Inductive `all` and `ctors` > MAX_LIST_LEN
    for bad_ctors_instead in [false, true] {
        let mut b = KProofEncoder::new();
        let n_i = b.name_str(0, "I");
        let e_sort = b.expr_sort(0);
        let mut raw = vec![4u8];
        put_var_u64(&mut raw, n_i);
        put_nat_list(&mut raw, &[]);
        put_var_u64(&mut raw, e_sort);
        put_var_u64(&mut raw, 0); // num_params
        put_var_u64(&mut raw, 0); // num_indices
        if bad_ctors_instead {
            put_nat_list(&mut raw, &[n_i]);
            put_var_u64(&mut raw, over_list);
        } else {
            put_var_u64(&mut raw, over_list);
        }
        b.raw_const_bytes(&raw);
        assert_eq!(
            load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_limit"
        );
    }

    // 8. Decl::Recursor `all` and `rules` > MAX_LIST_LEN
    for bad_rules_instead in [false, true] {
        let mut b = KProofEncoder::new();
        let n_r = b.name_str(0, "R");
        let e_sort = b.expr_sort(0);
        let mut raw = vec![6u8];
        put_var_u64(&mut raw, n_r);
        put_nat_list(&mut raw, &[]);
        put_var_u64(&mut raw, e_sort);
        if bad_rules_instead {
            put_nat_list(&mut raw, &[n_r]);
            for _ in 0..4 {
                put_var_u64(&mut raw, 0);
            }
            put_var_u64(&mut raw, over_list);
        } else {
            put_var_u64(&mut raw, over_list);
        }
        b.raw_const_bytes(&raw);
        assert_eq!(
            load_kproof_bytes(&b.finish(n_r, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_limit"
        );
    }
}

// ============================================================================
// 11–13. Invalid UTF-8, Invalid Booleans, and Invalid Tag Bytes
// ============================================================================

#[test]
fn rejects_invalid_utf8_in_name_str_and_expr_lit_str() {
    let bad_utf8_cases: &[&[u8]] = &[
        &[0x80],                   // lone continuation
        &[0xff],                   // invalid start byte
        &[0xc3],                   // truncated 2-byte UTF-8
        &[0xe2, 0x82],             // truncated 3-byte UTF-8
        &[0xf0, 0x9f, 0x98],       // truncated 4-byte UTF-8
        &[0xc0, 0xaf],             // overlong slash
        &[0xed, 0xa0, 0x80],       // UTF-16 high surrogate
        b"valid_prefix_\xfe_tail", // embedded bad byte
    ];

    let mut arena = GlobalArena::new();
    for &bad in bad_utf8_cases {
        // In Name::Str
        let mut b_name = KProofEncoder::new();
        let mut raw_n = vec![1u8, 0u8];
        put_str_bytes(&mut raw_n, bad);
        b_name.raw_name_bytes(&raw_n);
        let err = load_kproof_bytes(&b_name.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format", "name bad={bad:?}");
        assert!(err.detail.contains("UTF-8"), "{}", err.detail);

        // In Expr::LitStr
        let mut b_expr = KProofEncoder::new();
        let mut raw_e = vec![8u8];
        put_str_bytes(&mut raw_e, bad);
        b_expr.raw_expr_bytes(&raw_e);
        let err = load_kproof_bytes(&b_expr.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format", "expr bad={bad:?}");
        assert!(err.detail.contains("UTF-8"), "{}", err.detail);
    }
}

#[test]
fn rejects_invalid_boolean_bytes_across_expr_and_decl_fields() {
    let mut arena = GlobalArena::new();

    for bad_bool in [0x02u8, 0x10, 0x7f, 0xff] {
        // 1. Expr::LetE non_dep
        let mut b = KProofEncoder::new();
        let e_sort = b.expr_sort(0);
        b.raw_expr_bytes(&[6, 0, e_sort as u8, e_sort as u8, e_sort as u8, bad_bool]);
        assert_eq!(
            load_kproof_bytes(&b.finish(0, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_format"
        );

        // 2. Decl::Axiom is_unsafe
        let mut b = KProofEncoder::new();
        let n_ax = b.name_str(0, "ax");
        let e_sort = b.expr_sort(0);
        b.raw_const_bytes(&[3, n_ax as u8, 0, e_sort as u8, bad_bool]);
        assert_eq!(
            load_kproof_bytes(&b.finish(n_ax, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_format"
        );

        // 3. Decl::Opaque is_unsafe
        let mut b = KProofEncoder::new();
        let n_op = b.name_str(0, "op");
        let e_sort = b.expr_sort(0);
        b.raw_const_bytes(&[2, n_op as u8, 0, e_sort as u8, e_sort as u8, bad_bool, 0]);
        assert_eq!(
            load_kproof_bytes(&b.finish(n_op, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_format"
        );

        // 4. Decl::Inductive (is_rec, is_unsafe, is_reflexive)
        for pos in 0..3 {
            let mut b = KProofEncoder::new();
            let n_i = b.name_str(0, "I");
            let e_sort = b.expr_sort(0);
            let mut bools = [0u8, 0u8, 0u8];
            bools[pos] = bad_bool;
            b.raw_const_bytes(&[
                4,
                n_i as u8,
                0,
                e_sort as u8,
                0,
                0,
                1,
                n_i as u8,
                0,
                0,
                bools[0],
                bools[1],
                bools[2],
            ]);
            assert_eq!(
                load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                    .unwrap_err()
                    .code,
                "kproof_format"
            );
        }

        // 5. Decl::Constructor is_unsafe
        let mut b = KProofEncoder::new();
        let n_i = b.name_str(0, "I");
        let n_c = b.name_str(n_i, "mk");
        let e_sort = b.expr_sort(0);
        b.decl_induct(
            n_i,
            &[],
            e_sort,
            0,
            0,
            &[n_i],
            &[n_c],
            0,
            false,
            false,
            false,
        );
        b.raw_const_bytes(&[5, n_c as u8, 0, e_sort as u8, n_i as u8, 0, 0, 0, bad_bool]);
        assert_eq!(
            load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                .unwrap_err()
                .code,
            "kproof_format"
        );

        // 6. Decl::Recursor (k, is_unsafe)
        for pos in 0..2 {
            let mut b = KProofEncoder::new();
            let n_i = b.name_str(0, "I");
            let n_r = b.name_str(n_i, "rec");
            let e_sort = b.expr_sort(0);
            b.decl_induct(n_i, &[], e_sort, 0, 0, &[n_i], &[], 0, false, false, false);
            let mut bools = [0u8, 0u8];
            bools[pos] = bad_bool;
            b.raw_const_bytes(&[
                6,
                n_r as u8,
                0,
                e_sort as u8,
                1,
                n_i as u8,
                0,
                0,
                1,
                0,
                0,
                bools[0],
                bools[1],
            ]);
            assert_eq!(
                load_kproof_bytes(&b.finish(n_i, &[]), &mut arena)
                    .unwrap_err()
                    .code,
                "kproof_format"
            );
        }
    }
}

#[test]
fn rejects_invalid_name_level_binder_const_hint_and_safety_tags() {
    let mut arena = GlobalArena::new();

    // Invalid Name tags
    for bad_tag in [0u8, 3, 9, 255] {
        let mut b = KProofEncoder::new();
        b.raw_name_bytes(&[bad_tag, 0]);
        let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("name tag"), "{}", err.detail);
    }

    // Invalid Level tags
    for bad_tag in [0u8, 5, 10, 255] {
        let mut b = KProofEncoder::new();
        b.raw_level_bytes(&[bad_tag, 0]);
        let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("level tag"), "{}", err.detail);
    }

    // Invalid BinderInfo in Lam (tag 4) and ForallE (tag 5)
    for expr_tag in [4u8, 5u8] {
        for bad_bi in [4u8, 5, 128, 255] {
            let mut b = KProofEncoder::new();
            let e_sort = b.expr_sort(0);
            b.raw_expr_bytes(&[expr_tag, 0, e_sort as u8, e_sort as u8, bad_bi]);
            let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
            assert_eq!(err.code, "kproof_format");
            assert!(err.detail.contains("binder info"), "{}", err.detail);
        }
    }

    // Invalid Constant tags (>= 8)
    for bad_ctag in [8u8, 9, 42, 255] {
        let mut b = KProofEncoder::new();
        let n_d = b.name_str(0, "d");
        let e_sort = b.expr_sort(0);
        b.raw_const_bytes(&[bad_ctag, n_d as u8, 0, e_sort as u8]);
        let err = load_kproof_bytes(&b.finish(n_d, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("constant tag"), "{}", err.detail);
    }

    // Invalid ReducibilityHints tag (>= 3)
    for bad_hint in [3u8, 4, 255] {
        let mut b = KProofEncoder::new();
        let n_d = b.name_str(0, "d");
        let e_sort = b.expr_sort(0);
        b.decl_defn(n_d, &[], e_sort, e_sort, bad_hint, 0, 1, &[n_d]);
        let err = load_kproof_bytes(&b.finish(n_d, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("reducibility hint"), "{}", err.detail);
    }

    // Invalid DefinitionSafety byte (>= 3)
    for bad_safety in [3u8, 4, 255] {
        let mut b = KProofEncoder::new();
        let n_d = b.name_str(0, "d");
        let e_sort = b.expr_sort(0);
        b.decl_defn(n_d, &[], e_sort, e_sort, 0, 0, bad_safety, &[n_d]);
        let err = load_kproof_bytes(&b.finish(n_d, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("definition safety"), "{}", err.detail);
    }
}

// ============================================================================
// 14–16. Forbidden Node Rejection (FVar / MVar / MData / quotInfo / Blocks)
// ============================================================================

#[test]
fn rejects_forbidden_expr_tags_mdata_fvar_and_mvar() {
    let mut arena = GlobalArena::new();

    // `src/parse/kproof.rs:485-490` explicitly rejects any Expr tag >= 10
    // (10 = ExprTag::MData, 11 = ExprTag::FVar, 12 = Lean Expr::mvar, plus 13 / 255).
    for (tag, label) in [
        (ExprTag::MData as u8, "MData(10)"),
        (ExprTag::FVar as u8, "FVar(11)"),
        (12u8, "MVar(12)"),
        (13u8, "Unknown(13)"),
        (255u8, "Unknown(255)"),
    ] {
        let mut b = KProofEncoder::new();
        let n_mod = b.name_str(0, "ForbiddenExpr");
        let e_prop = b.expr_sort(0);
        let e_bad = b.raw_expr_bytes(&[tag, e_prop as u8]);
        b.decl_axiom(n_mod, &[], e_bad, false);
        let err = load_kproof_bytes(&b.finish(n_mod, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format", "{label}");
        assert!(
            err.detail.contains("fvar/mvar/mdata rejected"),
            "{label}: {}",
            err.detail
        );
        assert_arena_empty(&arena);
    }
}

#[test]
fn rejects_forbidden_quot_info_decl_tag_7() {
    let mut arena = GlobalArena::new();

    for quot_kind in [0u8, 1, 2, 3] {
        let mut b = KProofEncoder::new();
        let n_mod = b.name_str(0, "QuotMod");
        let n_q = b.name_str(0, "Quot");
        let e_prop = b.expr_sort(0);
        b.decl_axiom(n_mod, &[], e_prop, false);
        b.push_const_hdr(7, n_q, &[], e_prop);
        b.const_buf.push(quot_kind);
        let err = load_kproof_bytes(&b.finish(n_mod, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format", "quot_kind={quot_kind}");
        assert!(
            err.detail.contains("quotient primitive"),
            "quot_kind={quot_kind}: {}",
            err.detail
        );
        assert_arena_empty(&arena);
    }
}

#[test]
fn rejects_duplicate_module_const_and_broken_inductive_ownership() {
    let mut arena = GlobalArena::new();

    // 1. Duplicate constant name inside the same module
    let mut b_dup = KProofEncoder::new();
    let n_mod = b_dup.name_str(0, "DupMod");
    let n_ax = b_dup.name_str(n_mod, "dup");
    let e_prop = b_dup.expr_sort(0);
    b_dup.decl_axiom(n_ax, &[], e_prop, false);
    b_dup.decl_axiom(n_ax, &[], e_prop, false);
    let err = load_kproof_bytes(&b_dup.finish(n_mod, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(
        err.detail.contains("duplicate module constant"),
        "{}",
        err.detail
    );

    // 2. Inductive with empty `all` list
    let mut b_empty_all = KProofEncoder::new();
    let n_i = b_empty_all.name_str(0, "EmptyAll");
    let e_prop = b_empty_all.expr_sort(0);
    b_empty_all.decl_induct(n_i, &[], e_prop, 0, 0, &[], &[], 0, false, false, false);
    let err = load_kproof_bytes(&b_empty_all.finish(n_i, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(
        err.detail.contains("empty mutual inductive group"),
        "{}",
        err.detail
    );

    // 3. Inductive whose `all` omits itself
    let mut b_omit = KProofEncoder::new();
    let n_i = b_omit.name_str(0, "A");
    let n_other = b_omit.name_str(0, "B");
    let e_prop = b_omit.expr_sort(0);
    b_omit.decl_induct(
        n_i,
        &[],
        e_prop,
        0,
        0,
        &[n_other],
        &[],
        0,
        false,
        false,
        false,
    );
    let err = load_kproof_bytes(&b_omit.finish(n_i, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(
        err.detail.contains("missing mutual inductive member"),
        "{}",
        err.detail
    );

    // 4. Orphan constructor without matching inductive owner
    let mut b_ctor = KProofEncoder::new();
    let n_i = b_ctor.name_str(0, "Ghost");
    let n_c = b_ctor.name_str(n_i, "mk");
    let e_prop = b_ctor.expr_sort(0);
    b_ctor.decl_ctor(n_c, &[], e_prop, n_i, 0, 0, 0, false);
    let err = load_kproof_bytes(&b_ctor.finish(n_i, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(
        err.detail.contains("missing inductive owner"),
        "{}",
        err.detail
    );

    // 5. Recursor with empty `all`
    let mut b_rec_empty = KProofEncoder::new();
    let n_i = b_rec_empty.name_str(0, "I");
    let n_r = b_rec_empty.name_str(n_i, "rec");
    let e_prop = b_rec_empty.expr_sort(0);
    b_rec_empty.decl_induct(n_i, &[], e_prop, 0, 0, &[n_i], &[], 0, false, false, false);
    b_rec_empty.decl_rec(n_r, &[], e_prop, &[], 0, 0, 1, 0, &[], false, false);
    let err = load_kproof_bytes(&b_rec_empty.finish(n_i, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(
        err.detail.contains("empty recursor group"),
        "{}",
        err.detail
    );

    // 6. Recursor pointing to unknown inductive owner
    let mut b_rec_orphan = KProofEncoder::new();
    let n_i = b_rec_orphan.name_str(0, "Ghost");
    let n_r = b_rec_orphan.name_str(n_i, "rec");
    let e_prop = b_rec_orphan.expr_sort(0);
    b_rec_orphan.decl_rec(n_r, &[], e_prop, &[n_i], 0, 0, 1, 0, &[], false, false);
    let err = load_kproof_bytes(&b_rec_orphan.finish(n_i, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(
        err.detail.contains("missing inductive owner"),
        "{}",
        err.detail
    );
}

// ============================================================================
// 17–20. DAG Out-of-Bounds, Self-Loop, and Forward References
// ============================================================================

#[test]
fn rejects_name_dag_self_loop_and_forward_references() {
    let mut arena = GlobalArena::new();

    for (prefix_names, bad_parent) in [
        (0usize, 1u64),     // self-loop at idx 1
        (0usize, 2u64),     // forward ref at idx 1
        (2usize, 3u64),     // self-loop at idx 3
        (2usize, 4u64),     // forward ref at idx 3
        (1usize, u64::MAX), // extreme OOB
    ] {
        let mut b = KProofEncoder::new();
        for i in 0..prefix_names {
            b.name_str(0, &format!("ok_{i}"));
        }
        b.name_str(bad_parent, "bad");
        let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("name parent"), "{}", err.detail);
    }
}

#[test]
fn rejects_level_dag_self_loop_forward_and_oob_name_refs() {
    let mut arena = GlobalArena::new();

    // Succ self-loop (idx 1 -> 1) and forward ref (idx 1 -> 2)
    for target in [1u64, 2, u64::MAX] {
        let mut b = KProofEncoder::new();
        b.level_succ(target);
        let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format");
        assert!(err.detail.contains("level"), "{}", err.detail);
    }

    // Max / IMax self-loop and forward refs on left & right operands
    for use_imax in [false, true] {
        for (u, v) in [(1, 0), (0, 1), (2, 0), (0, 2)] {
            let mut b = KProofEncoder::new();
            if use_imax {
                b.level_imax(u, v);
            } else {
                b.level_max(u, v);
            }
            let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
            assert_eq!(err.code, "kproof_format");
        }
    }

    // Level::Param with OOB name index
    let mut b = KProofEncoder::new();
    b.level_param(1); // only NameId 0 exists
    let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_format");
    assert!(err.detail.contains("level param name"), "{}", err.detail);
}

#[test]
fn rejects_expr_dag_self_loop_forward_and_oob_table_refs() {
    let mut arena = GlobalArena::new();

    let mut run = |build_fn: &dyn Fn(&mut KProofEncoder)| {
        let mut b = KProofEncoder::new();
        b.name_str(0, "n"); // idx 1 (so OOB name = 2)
        b.level_succ(0); // idx 1 (so OOB level = 2)
        b.expr_sort(0); // idx 0 (next idx = 1)
        build_fn(&mut b);
        let err = load_kproof_bytes(&b.finish(0, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format", "{}", err.detail);
    };

    run(&|b| {
        b.expr_sort(2);
    }); // OOB sort level
    run(&|b| {
        b.expr_const(2, &[]);
    }); // OOB const name
    run(&|b| {
        b.expr_const(1, &[2]);
    }); // OOB const level list
    run(&|b| {
        b.expr_app(1, 0);
    }); // App self-loop fn
    run(&|b| {
        b.expr_app(0, 1);
    }); // App self-loop arg
    run(&|b| {
        b.expr_app(2, 0);
    }); // App forward ref
    run(&|b| {
        b.expr_lam(2, 0, 0, 0);
    }); // Lam OOB name
    run(&|b| {
        b.expr_lam(1, 1, 0, 0);
    }); // Lam self-loop ty
    run(&|b| {
        b.expr_lam(1, 0, 1, 0);
    }); // Lam self-loop body
    run(&|b| {
        b.expr_forall(2, 0, 0, 0);
    }); // ForallE OOB name
    run(&|b| {
        b.expr_forall(1, 1, 0, 0);
    }); // ForallE self-loop ty
    run(&|b| {
        b.expr_forall(1, 0, 2, 0);
    }); // ForallE forward body
    run(&|b| {
        b.expr_let(2, 0, 0, 0, false);
    }); // LetE OOB name
    run(&|b| {
        b.expr_let(1, 1, 0, 0, false);
    }); // LetE self-loop ty
    run(&|b| {
        b.expr_let(1, 0, 1, 0, false);
    }); // LetE self-loop val
    run(&|b| {
        b.expr_let(1, 0, 0, 1, true);
    }); // LetE self-loop body
    run(&|b| {
        b.expr_proj(2, 0, 0);
    }); // Proj OOB type name
    run(&|b| {
        b.expr_proj(1, 0, 1);
    }); // Proj self-loop struct
}

#[test]
fn rejects_module_header_and_constant_oob_indices() {
    let mut arena = GlobalArena::new();

    // Module name OOB
    let b = KProofEncoder::new();
    assert_eq!(
        load_kproof_bytes(&b.finish(1, &[]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_format"
    );

    // Module extras OOB
    let b = KProofEncoder::new();
    assert_eq!(
        load_kproof_bytes(&b.finish(0, &[1]), &mut arena)
            .unwrap_err()
            .code,
        "kproof_format"
    );

    // Helper for OOB constant fields
    let mut check_const_oob = |f: &dyn Fn(&mut KProofEncoder, u64, u64, u64, u64)| {
        let mut b = KProofEncoder::new();
        let n_ok = b.name_str(0, "ok"); // idx 1
        let e_ok = b.expr_sort(0); // idx 0
        let n_oob = 2u64;
        let e_oob = 1u64;
        f(&mut b, n_ok, e_ok, n_oob, e_oob);
        let err = load_kproof_bytes(&b.finish(n_ok, &[]), &mut arena).unwrap_err();
        assert_eq!(err.code, "kproof_format", "{}", err.detail);
    };

    check_const_oob(&|b, _, e_ok, n_oob, _| b.decl_axiom(n_oob, &[], e_ok, false));
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| b.decl_axiom(n_ok, &[n_oob], e_ok, false));
    check_const_oob(&|b, n_ok, _, _, e_oob| b.decl_axiom(n_ok, &[], e_oob, false));
    check_const_oob(&|b, n_ok, e_ok, _, e_oob| b.decl_thm(n_ok, &[], e_ok, e_oob, &[n_ok]));
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| b.decl_thm(n_ok, &[], e_ok, e_ok, &[n_oob]));
    check_const_oob(&|b, n_ok, e_ok, _, e_oob| {
        b.decl_defn(n_ok, &[], e_ok, e_oob, 0, 0, 1, &[n_ok])
    });
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| {
        b.decl_defn(n_ok, &[], e_ok, e_ok, 0, 0, 1, &[n_oob])
    });
    check_const_oob(&|b, n_ok, e_ok, _, e_oob| {
        b.decl_opaque(n_ok, &[], e_ok, e_oob, false, &[n_ok])
    });
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| {
        b.decl_opaque(n_ok, &[], e_ok, e_ok, false, &[n_oob])
    });
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| {
        b.decl_induct(n_ok, &[], e_ok, 0, 0, &[n_oob], &[], 0, false, false, false)
    });
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| {
        b.decl_induct(
            n_ok,
            &[],
            e_ok,
            0,
            0,
            &[n_ok],
            &[n_oob],
            0,
            false,
            false,
            false,
        )
    });
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| b.decl_ctor(n_ok, &[], e_ok, n_oob, 0, 0, 0, false));
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| {
        b.decl_rec(n_ok, &[], e_ok, &[n_oob], 0, 0, 1, 0, &[], false, false)
    });
    check_const_oob(&|b, n_ok, e_ok, n_oob, _| {
        b.decl_rec(
            n_ok,
            &[],
            e_ok,
            &[n_ok],
            0,
            0,
            1,
            1,
            &[(n_oob, 0, e_ok)],
            false,
            false,
        )
    });
    check_const_oob(&|b, n_ok, e_ok, _, e_oob| {
        b.decl_rec(
            n_ok,
            &[],
            e_ok,
            &[n_ok],
            0,
            0,
            1,
            1,
            &[(n_ok, 0, e_oob)],
            false,
            false,
        )
    });
}

// ============================================================================
// 21–22. Full Byte-by-Byte Truncation Fuzz & Deterministic PRNG Mutation Fuzz
// ============================================================================

#[test]
fn exhaustive_byte_by_byte_truncation_never_panics_and_is_atomic() {
    let valid = build_rich_valid_kproof_bytes();
    assert!(
        valid.len() > 200,
        "expected rich wire buffer, got {} bytes",
        valid.len()
    );

    for cut in 0..valid.len() {
        let prefix = &valid[..cut];
        let res = std::panic::catch_unwind(|| {
            let mut arena = GlobalArena::new();
            let outcome = load_kproof_bytes(prefix, &mut arena);
            (outcome, arena)
        })
        .unwrap_or_else(|_| panic!("load_kproof_bytes panicked at cut={cut}/{}", valid.len()));

        let (outcome, arena) = res;
        let err = outcome.unwrap_err();
        assert!(
            matches!(
                err.code,
                "kproof_magic"
                    | "kproof_truncated"
                    | "kproof_format"
                    | "kproof_overflow"
                    | "kproof_limit"
            ),
            "unexpected error code at cut={cut}: {}",
            err
        );
        assert_arena_empty(&arena);
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

#[test]
fn deterministic_prng_mutations_never_panic_parser_or_kernel() {
    let base = build_rich_valid_kproof_bytes();
    let mut rng = SplitMix64(0x1470_dead_beef_cafe);
    let mut parsed_ok_count = 0usize;

    for iter in 0..240usize {
        let mut mutated = base.clone();
        match iter % 4 {
            // Single bit flip
            0 => {
                let idx = rng.gen_range(mutated.len());
                let bit = 1u8 << (rng.gen_range(8) as u8);
                mutated[idx] ^= bit;
            }
            // Single byte overwrite
            1 => {
                let idx = rng.gen_range(mutated.len());
                mutated[idx] = rng.next_u64() as u8;
            }
            // Multi-byte burst corruption (2..=6 bytes)
            2 => {
                let span = 2 + rng.gen_range(5);
                for _ in 0..span {
                    let idx = rng.gen_range(mutated.len());
                    mutated[idx] = rng.next_u64() as u8;
                }
            }
            // Insert or delete 1..=3 bytes in payload
            _ => {
                let idx = 5 + rng.gen_range(mutated.len() - 5);
                if rng.next_u64().is_multiple_of(2) {
                    mutated.insert(idx, rng.next_u64() as u8);
                } else {
                    mutated.remove(idx);
                }
            }
        }

        let res = std::panic::catch_unwind(|| {
            let mut arena = GlobalArena::new();
            let load_res = load_kproof_bytes(&mutated, &mut arena);
            if load_res.is_ok() {
                let _ = topo_sort_olean_arena(&mut arena);
                let _ = check_arena_with_config(&arena, CheckConfig::default());
                true
            } else {
                false
            }
        })
        .unwrap_or_else(|_| panic!("mutation iter={iter} triggered panic"));

        if res {
            parsed_ok_count += 1;
        }
    }

    // Sanity: the rich module is tightly structured so almost all mutations are rejected.
    assert!(
        parsed_ok_count < 240,
        "unexpectedly all 240 mutations parsed cleanly"
    );
}

// ============================================================================
// 23–26. End-to-End Kernel Positive, Differential & Negative Verification
// ============================================================================

#[test]
fn e2e_rich_scrambled_kproof_loads_sorts_and_passes_kernel_single_and_parallel() {
    let bytes = build_rich_valid_kproof_bytes();
    let mut arena = GlobalArena::new();
    let stats = load_kproof_bytes(&bytes, &mut arena).expect("rich valid kproof must load");

    assert_eq!(stats.header.version, 1);
    assert_eq!(stats.header.module_name, "WireSuite");
    assert_eq!(stats.header.extras.len(), 3);
    assert_eq!(stats.constants, 29);
    assert_eq!(stats.inductive_blocks, 4);
    assert_eq!(arena.num_decls(), 29);
    assert_eq!(arena.inductive_blocks.len(), 4);

    // Verify mutual inductive block was grouped and ctors sorted by (ind_rank, cidx).
    let mut_block = arena
        .inductive_blocks
        .iter()
        .find(|s| (s.types_end - s.types_start) == 2)
        .expect("expected 2-type mutual inductive block");
    assert_eq!(mut_block.ctors_end - mut_block.ctors_start, 3);
    assert_eq!(mut_block.recs_end - mut_block.recs_start, 2);
    assert_eq!(
        arena.format_name(arena.get_decl(DeclId(mut_block.types_start)).name()),
        "WireSuite.MutA"
    );
    assert_eq!(
        arena.format_name(arena.get_decl(DeclId(mut_block.types_start + 1)).name()),
        "WireSuite.MutB"
    );
    assert_eq!(
        arena.format_name(arena.get_decl(DeclId(mut_block.ctors_start)).name()),
        "WireSuite.MutA.mk"
    );
    assert_eq!(
        arena.format_name(arena.get_decl(DeclId(mut_block.ctors_start + 1)).name()),
        "WireSuite.MutB.mk0"
    );
    assert_eq!(
        arena.format_name(arena.get_decl(DeclId(mut_block.ctors_start + 2)).name()),
        "WireSuite.MutB.mk1"
    );

    topo_sort_olean_arena(&mut arena).expect("topo_sort must succeed on valid scrambled kproof");

    for (threads, policy) in [
        (1, CheckPolicy::StrictArena),
        (4, CheckPolicy::StrictArena),
        (4, CheckPolicy::OleanLibrary),
    ] {
        let (outcome, cstats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "threads={threads} policy={policy:?} failed: {outcome:?}"
        );
        assert_eq!(cstats.total_decls, 29);
        assert_eq!(cstats.safe_checked, 29);
        assert_eq!(cstats.inductive_blocks, 4);
    }
}

#[test]
fn differential_kproof_loader_matches_direct_arena_construction() {
    let mut b = KProofEncoder::new();
    let n_mod = b.name_str(0, "DiffMod");
    let n_u = b.name_str(0, "u");
    let n_x = b.name_str(0, "x");
    let n_p = b.name_str(n_mod, "P");
    let n_id = b.name_str(n_mod, "idP");
    let n_thm = b.name_str(n_mod, "thm");
    let n_num = b.name_num(n_mod, 99);

    let l1 = b.level_succ(0);
    let lu = b.level_param(n_u);
    let lmax = b.level_max(l1, lu);
    let e_b0 = b.expr_bvar(0);
    let e_prop = b.expr_sort(0);
    let e_sort_max = b.expr_sort(lmax);
    let e_p = b.expr_const(n_p, &[]);
    let e_imp = b.expr_forall(n_x, e_p, e_p, 0);
    let e_lam = b.expr_lam(n_x, e_p, e_b0, 0);
    let e_app_bb = b.expr_app(e_b0, e_b0);
    let e_let = b.expr_let(n_x, e_imp, e_lam, e_app_bb, false);
    let _ = e_let; // keep simple closed proof below
    let e_id_c = b.expr_const(n_id, &[]);
    let e_id_app = b.expr_app(e_id_c, e_b0);
    let e_thm_val = b.expr_lam(n_x, e_p, e_id_app, 1);

    b.decl_axiom(n_p, &[], e_prop, false);
    b.decl_defn(n_id, &[], e_imp, e_lam, 2, 5, 1, &[n_id]);
    b.decl_thm(n_thm, &[], e_imp, e_thm_val, &[n_thm]);
    b.decl_axiom(n_num, &[n_u], e_sort_max, false);

    let bytes = b.finish(n_mod, &[n_thm]);
    let mut arena_wire = GlobalArena::new();
    load_kproof_bytes(&bytes, &mut arena_wire).unwrap();

    // Direct Rust GlobalArena construction of the exact same declarations
    let mut arena_direct = GlobalArena::new();
    let d_mod = arena_direct.intern_name_str(NameId::ANONYMOUS, "DiffMod");
    let d_u = arena_direct.intern_name_str(NameId::ANONYMOUS, "u");
    let d_x = arena_direct.intern_name_str(NameId::ANONYMOUS, "x");
    let d_p = arena_direct.intern_name_str(d_mod, "P");
    let d_id = arena_direct.intern_name_str(d_mod, "idP");
    let d_thm = arena_direct.intern_name_str(d_mod, "thm");
    let d_num = arena_direct.intern_name_num(d_mod, 99);

    let dl1 = arena_direct.intern_level(LevelNode::Succ(LevelId::ZERO));
    let dlu = arena_direct.intern_level(LevelNode::Param(d_u));
    let dlmax = arena_direct.intern_level(LevelNode::Max(dl1, dlu));
    let db0 = arena_direct.intern_bvar(0);
    let dprop = arena_direct.intern_sort(LevelId::ZERO);
    let dsort_max = arena_direct.intern_sort(dlmax);
    let dp = arena_direct.intern_const(d_p, &[]);
    let dimp = arena_direct.intern_forall(d_x, dp, dp, BinderInfo::Default);
    let dlam = arena_direct.intern_lam(d_x, dp, db0, BinderInfo::Default);
    let d_app_bb = arena_direct.intern_app(db0, db0);
    let dlet = arena_direct.intern_let(d_x, dimp, dlam, d_app_bb, false);
    let _ = dlet;
    let d_id_c = arena_direct.intern_const(d_id, &[]);
    let d_id_app = arena_direct.intern_app(d_id_c, db0);
    let d_thm_val = arena_direct.intern_lam(d_x, dp, d_id_app, BinderInfo::Implicit);

    arena_direct.push_decl(Decl::Axiom {
        name: d_p,
        level_params: Box::new([]),
        ty: dprop,
        is_unsafe: false,
    });
    arena_direct.push_decl(Decl::Definition {
        name: d_id,
        level_params: Box::new([]),
        ty: dimp,
        val: dlam,
        hints: ReducibilityHints::Regular(5),
        safety: DefinitionSafety::Safe,
        all: Box::new([d_id]),
    });
    arena_direct.push_decl(Decl::Theorem {
        name: d_thm,
        level_params: Box::new([]),
        ty: dimp,
        val: d_thm_val,
        all: Box::new([d_thm]),
    });
    arena_direct.push_decl(Decl::Axiom {
        name: d_num,
        level_params: Box::new([d_u]),
        ty: dsort_max,
        is_unsafe: false,
    });

    assert_eq!(arena_wire.names, arena_direct.names);
    assert_eq!(arena_wire.levels, arena_direct.levels);
    assert_eq!(arena_wire.level_has_param, arena_direct.level_has_param);
    assert_eq!(arena_wire.expr_packed, arena_direct.expr_packed);
    assert_eq!(arena_wire.expr_wide, arena_direct.expr_wide);
    assert_eq!(arena_wire.cold_binders, arena_direct.cold_binders);
    assert_eq!(arena_wire.cold_levels, arena_direct.cold_levels);
    assert_eq!(arena_wire.decls.len(), arena_direct.decls.len());
    for (i, (w, d)) in arena_wire.decls.iter().zip(&arena_direct.decls).enumerate() {
        assert_eq!(format!("{w:?}"), format!("{d:?}"), "decl {i}");
    }

    assert!(matches!(
        check_arena_with_config(&arena_wire, CheckConfig::default()).0,
        KernelOutcome::Accepted
    ));
    assert!(matches!(
        check_arena_with_config(&arena_direct, CheckConfig::default()).0,
        KernelOutcome::Accepted
    ));
}

#[test]
fn e2e_kernel_rejects_unsound_proof_bodies_loaded_from_kproof() {
    let assert_kernel_rejects = |bytes: &[u8], expected_code: Option<&str>, label: &str| {
        let mut arena = GlobalArena::new();
        load_kproof_bytes(bytes, &mut arena)
            .unwrap_or_else(|e| panic!("{label}: wire parse unexpectedly failed: {e}"));
        let _ = topo_sort_olean_arena(&mut arena);
        for threads in [1usize, 4] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            match outcome {
                KernelOutcome::Rejected(err) => {
                    if let Some(code) = expected_code {
                        assert_eq!(err.code, code, "{label} threads={threads}: {}", err.detail);
                    }
                }
                other => panic!("{label} threads={threads}: expected Rejected, got {other:?}"),
            }
        }
    };

    // 1. Type mismatch in theorem proof (`thm : P := Q` where `Q : Prop` is a different axiom)
    {
        let mut b = KProofEncoder::new();
        let n_p = b.name_str(0, "P");
        let n_q = b.name_str(0, "Q");
        let n_q_proof = b.name_str(0, "qProof");
        let n_thm = b.name_str(0, "badThm");
        let e_prop = b.expr_sort(0);
        let e_p = b.expr_const(n_p, &[]);
        let e_q = b.expr_const(n_q, &[]);
        let e_qp = b.expr_const(n_q_proof, &[]);
        b.decl_axiom(n_p, &[], e_prop, false);
        b.decl_axiom(n_q, &[], e_prop, false);
        b.decl_axiom(n_q_proof, &[], e_q, false);
        b.decl_thm(n_thm, &[], e_p, e_qp, &[n_thm]);
        assert_kernel_rejects(
            &b.finish(n_thm, &[]),
            Some("TYPE_MISMATCH"),
            "bad_proof_type",
        );
    }

    // 2. Non-Prop theorem (`thm T : Type 0 := Prop`)
    {
        let mut b = KProofEncoder::new();
        let n_thm = b.name_str(0, "nonProp");
        let l1 = b.level_succ(0);
        let e_prop = b.expr_sort(0);
        let e_type0 = b.expr_sort(l1);
        b.decl_thm(n_thm, &[], e_type0, e_prop, &[n_thm]);
        assert_kernel_rejects(
            &b.finish(n_thm, &[]),
            Some("NON_PROP_THEOREM"),
            "non_prop_thm",
        );
    }

    // 3. Loose BVar in theorem body (`thm L : Prop := #0`)
    {
        let mut b = KProofEncoder::new();
        let n_thm = b.name_str(0, "looseThm");
        let e_prop = b.expr_sort(0);
        let e_b0 = b.expr_bvar(0);
        b.decl_thm(n_thm, &[], e_prop, e_b0, &[n_thm]);
        assert_kernel_rejects(&b.finish(n_thm, &[]), Some("LOOSE_BVAR"), "loose_bvar_thm");
    }

    // 4. Self-referential cycle (`def loop : P := loop`)
    {
        let mut b = KProofEncoder::new();
        let n_p = b.name_str(0, "P");
        let n_loop = b.name_str(0, "loop");
        let e_prop = b.expr_sort(0);
        let e_p = b.expr_const(n_p, &[]);
        let e_loop = b.expr_const(n_loop, &[]);
        b.decl_axiom(n_p, &[], e_prop, false);
        b.decl_defn(n_loop, &[], e_p, e_loop, 0, 0, 1, &[n_loop]);
        assert_kernel_rejects(&b.finish(n_loop, &[]), Some("UNKNOWN_CONST"), "cyclic_def");
    }

    // 5. Unsafe axiom & partial definition in StrictArena
    {
        let mut b = KProofEncoder::new();
        let n_ax = b.name_str(0, "unsafeAx");
        let e_prop = b.expr_sort(0);
        b.decl_axiom(n_ax, &[], e_prop, true);
        assert_kernel_rejects(&b.finish(n_ax, &[]), Some("UNSAFE_AXIOM"), "unsafe_axiom");

        let mut b_p = KProofEncoder::new();
        let n_p = b_p.name_str(0, "partialDef");
        let e_prop = b_p.expr_sort(0);
        let l1 = b_p.level_succ(0);
        let e_type0 = b_p.expr_sort(l1);
        b_p.decl_defn(n_p, &[], e_type0, e_prop, 0, 0, 2, &[n_p]);
        assert_kernel_rejects(&b_p.finish(n_p, &[]), Some("UNSAFE_DEF"), "partial_def");
    }

    // 6. Negative inductive occurrence (`Bad : Prop` with `mk : (Bad -> Bad) -> Bad`)
    {
        let mut b = KProofEncoder::new();
        let n_bad = b.name_str(0, "Bad");
        let n_mk = b.name_str(n_bad, "mk");
        let n_rec = b.name_str(n_bad, "rec");
        let n_x = b.name_str(0, "x");
        let e_prop = b.expr_sort(0);
        let e_bad = b.expr_const(n_bad, &[]);
        let e_neg = b.expr_pi_many(n_x, &[e_bad], e_bad);
        let e_mk_ty = b.expr_pi_many(n_x, &[e_neg], e_bad);
        b.decl_induct(
            n_bad,
            &[],
            e_prop,
            0,
            0,
            &[n_bad],
            &[n_mk],
            0,
            true,
            false,
            false,
        );
        b.decl_ctor(n_mk, &[], e_mk_ty, n_bad, 0, 0, 1, false);
        b.decl_rec(n_rec, &[], e_prop, &[n_bad], 0, 0, 1, 1, &[], false, false);
        assert_kernel_rejects(&b.finish(n_bad, &[]), None, "non_positive_inductive");
    }
}

#[test]
fn e2e_forged_mutual_inductive_all_list_rejected_by_kernel() {
    let mut b = KProofEncoder::new();
    let n_a = b.name_str(0, "IndA");
    let n_b = b.name_str(0, "IndB");
    let n_a_rec = b.name_str(n_a, "rec");
    let n_b_rec = b.name_str(n_b, "rec");
    let e_prop = b.expr_sort(0);

    // IndA claims all=[IndA, IndB], IndB claims forged all=[IndB, IndA]
    b.decl_induct(
        n_a,
        &[],
        e_prop,
        0,
        0,
        &[n_a, n_b],
        &[],
        0,
        false,
        false,
        false,
    );
    b.decl_induct(
        n_b,
        &[],
        e_prop,
        0,
        0,
        &[n_b, n_a],
        &[],
        0,
        false,
        false,
        false,
    );
    b.decl_rec(
        n_a_rec,
        &[],
        e_prop,
        &[n_a, n_b],
        0,
        0,
        2,
        0,
        &[],
        false,
        false,
    );
    b.decl_rec(
        n_b_rec,
        &[],
        e_prop,
        &[n_b, n_a],
        0,
        0,
        2,
        0,
        &[],
        false,
        false,
    );

    let mut arena = GlobalArena::new();
    load_kproof_bytes(&b.finish(n_a, &[]), &mut arena).expect("wire syntax loads");
    let _ = topo_sort_olean_arena(&mut arena);
    let (outcome, _) = check_arena_with_config(&arena, CheckConfig::default());
    assert!(
        matches!(outcome, KernelOutcome::Rejected(_)),
        "forged mutual `all` must be rejected by kernel, got {outcome:?}"
    );
}

// ============================================================================
// 27–30. Multi-Load Sequential Stacking, Failure Isolation, File IO & Smoke Test
// ============================================================================

#[test]
fn multi_load_sequential_stacking_deduplicates_interning_and_accumulates_decls() {
    // Bundle 1: declares `UnitBox` inductive + `P : Prop` + `p0 : P`
    let mut b1 = KProofEncoder::new();
    let n_mod1 = b1.name_str(0, "BaseMod");
    let n_u = b1.name_str(0, "u");
    let n_x = b1.name_str(0, "x");
    let n_ind = b1.name_str(n_mod1, "UnitBox");
    let n_mk = b1.name_str(n_ind, "mk");
    let n_rec = b1.name_str(n_ind, "rec");
    let n_p = b1.name_str(0, "P");
    let n_p0 = b1.name_str(0, "p0");
    let l1 = b1.level_succ(0);
    let lu = b1.level_param(n_u);
    let e_prop = b1.expr_sort(0);
    let e_type0 = b1.expr_sort(l1);
    let e_sort_u = b1.expr_sort(lu);
    let e_ind = b1.expr_const(n_ind, &[]);
    let e_mk = b1.expr_const(n_mk, &[]);
    let e_p = b1.expr_const(n_p, &[]);
    let b0 = b1.expr_bvar(0);
    let b2 = b1.expr_bvar(2);
    let mot = b1.expr_pi_many(n_x, &[e_ind], e_sort_u);
    let minor = b1.expr_app(b0, e_mk);
    let rec_ret = b1.expr_app(b2, b0);
    let rec_ty = b1.expr_pi_many(n_x, &[mot, minor, e_ind], rec_ret);
    let rhs = b1.expr_lam_many(n_x, &[mot, minor], b0);

    b1.decl_induct(
        n_ind,
        &[],
        e_type0,
        0,
        0,
        &[n_ind],
        &[n_mk],
        0,
        false,
        false,
        false,
    );
    b1.decl_ctor(n_mk, &[], e_ind, n_ind, 0, 0, 0, false);
    b1.decl_rec(
        n_rec,
        &[n_u],
        rec_ty,
        &[n_ind],
        0,
        0,
        1,
        1,
        &[(n_mk, 0, rhs)],
        false,
        false,
    );
    b1.decl_axiom(n_p, &[], e_prop, false);
    b1.decl_axiom(n_p0, &[], e_p, false);
    let bytes1 = b1.finish(n_mod1, &[n_p, n_p0]);

    // Bundle 2: re-uses names `"P"`, `"p0"`, `"u"`, level `Succ(0)`/`Param(u)`, expr `Sort 0`, `Const(P)`
    let mut b2 = KProofEncoder::new();
    let n2_mod = b2.name_str(0, "TopMod");
    let n2_u = b2.name_str(0, "u");
    let n2_p = b2.name_str(0, "P");
    let n2_p0 = b2.name_str(0, "p0");
    let n2_thm = b2.name_str(n2_mod, "prove_P");
    let l2_1 = b2.level_succ(0);
    let l2_u = b2.level_param(n2_u);
    let e2_prop = b2.expr_sort(0);
    let e2_sort_u = b2.expr_sort(l2_u);
    let e2_p = b2.expr_const(n2_p, &[]);
    let e2_p0 = b2.expr_const(n2_p0, &[]);
    let e2_b0 = b2.expr_bvar(0);
    let e2_id = b2.expr_lam(n2_u, e2_prop, e2_b0, 0);
    let _ = (l2_1, e2_sort_u, e2_id);
    b2.decl_thm(n2_thm, &[], e2_p, e2_p0, &[n2_thm]);
    let bytes2 = b2.finish(n2_mod, &[n2_thm]);

    let mut arena = GlobalArena::new();
    let s1 = load_kproof_bytes(&bytes1, &mut arena).unwrap();
    assert_eq!(s1.constants, 5);
    assert_eq!(s1.inductive_blocks, 1);
    let names_after_1 = arena.num_names();
    let levels_after_1 = arena.num_levels();
    let exprs_after_1 = arena.num_exprs();

    let s2 = load_kproof_bytes(&bytes2, &mut arena).unwrap();
    assert_eq!(s2.constants, 1);
    assert_eq!(s2.inductive_blocks, 0);
    assert_eq!(s2.exprs, 6);
    assert_eq!(arena.num_decls(), 6);
    assert_eq!(arena.inductive_blocks.len(), 1);

    // Interning deduplication: only `"TopMod"` and `"TopMod.prove_P"` are new names (+2),
    // zero new levels (+0, since Succ(0) and Param(u) already existed), and only 2 new exprs
    // (`Const(p0)` and `Lam(_, Prop, BVar 0)`), while 4/6 expressions deduplicated.
    assert_eq!(arena.num_names(), names_after_1 + 2);
    assert_eq!(arena.num_levels(), levels_after_1);
    assert_eq!(arena.num_exprs(), exprs_after_1 + 2);

    topo_sort_olean_arena(&mut arena).unwrap();
    let (outcome, cstats) = check_arena_with_config(&arena, CheckConfig::default());
    assert!(matches!(outcome, KernelOutcome::Accepted), "{outcome:?}");
    assert_eq!(cstats.safe_checked, 6);

    // Loading a 3rd module that redeclares `P` stacks in arena and is caught by kernel `DUP_DECL`.
    let mut b3 = KProofEncoder::new();
    let n3_p = b3.name_str(0, "P");
    let e3_prop = b3.expr_sort(0);
    b3.decl_axiom(n3_p, &[], e3_prop, false);
    load_kproof_bytes(&b3.finish(n3_p, &[]), &mut arena).unwrap();
    let (dup_outcome, _) = check_arena_with_config(&arena, CheckConfig::default());
    assert!(
        matches!(dup_outcome, KernelOutcome::Rejected(ref e) if e.code == "DUP_DECL"),
        "expected DUP_DECL, got {dup_outcome:?}"
    );
}

#[test]
fn multi_load_failure_on_second_module_does_not_panic_or_corrupt_existing_decls() {
    let valid1 = minimal_valid_bytes();
    let mut arena = GlobalArena::new();
    let s1 = load_kproof_bytes(&valid1, &mut arena).unwrap();
    assert_eq!(s1.constants, 1);
    let decls_before = arena.num_decls();
    let blocks_before = arena.inductive_blocks.len();

    // Prepare diverse broken second modules
    let mut truncated = valid1.clone();
    truncated.pop();

    let mut trailing = valid1.clone();
    trailing.push(0xff);

    let mut bad_mdata = KProofEncoder::new();
    let n_m = bad_mdata.name_str(0, "Bad2");
    bad_mdata.raw_expr_bytes(&[ExprTag::MData as u8, 0]);
    let bad_mdata_bytes = bad_mdata.finish(n_m, &[]);

    let mut orphan_ctor = KProofEncoder::new();
    let n_ghost = orphan_ctor.name_str(0, "GhostInd");
    let n_mk = orphan_ctor.name_str(n_ghost, "mk");
    let e_prop = orphan_ctor.expr_sort(0);
    orphan_ctor.decl_ctor(n_mk, &[], e_prop, n_ghost, 0, 0, 0, false);
    let orphan_bytes = orphan_ctor.finish(n_ghost, &[]);

    for (label, bad_bytes) in [
        ("bad_magic", b"BAD!\x01\x01".as_slice()),
        ("truncated", truncated.as_slice()),
        ("trailing", trailing.as_slice()),
        ("forbidden_mdata", bad_mdata_bytes.as_slice()),
        ("orphan_ctor", orphan_bytes.as_slice()),
    ] {
        let err = load_kproof_bytes(bad_bytes, &mut arena).unwrap_err();
        assert!(!err.code.is_empty(), "{label}");
        assert_eq!(arena.num_decls(), decls_before, "{label}");
        assert_eq!(arena.inductive_blocks.len(), blocks_before, "{label}");
    }

    // Existing arena remains valid and can still load another valid module afterward!
    let mut b3 = KProofEncoder::new();
    let n_mod3 = b3.name_str(0, "Mod3");
    let n_q = b3.name_str(n_mod3, "Q");
    let e_prop = b3.expr_sort(0);
    b3.decl_axiom(n_q, &[], e_prop, false);
    load_kproof_bytes(&b3.finish(n_mod3, &[]), &mut arena).unwrap();
    assert_eq!(arena.num_decls(), 2);
    assert!(matches!(
        check_arena_with_config(&arena, CheckConfig::default()).0,
        KernelOutcome::Accepted
    ));
}

#[test]
fn load_kproof_file_reports_kproof_io_on_missing_or_directory_paths() {
    let mut arena = GlobalArena::new();
    let missing = Path::new("/tmp/flk_nonexistent_issue_147_wire_test.kproof");
    let err = load_kproof_file(missing, &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_io");
    assert_arena_empty(&arena);

    let err_dir = load_kproof_file(&std::env::temp_dir(), &mut arena).unwrap_err();
    assert_eq!(err_dir.code, "kproof_io");
    assert_arena_empty(&arena);
}

#[test]
#[ignore = "requires local Goldbach .kproof fixture"]
fn smoke_loads_real_goldbach_kproof_and_toposorts_if_present() {
    let path = Path::new("/root/AI4S/scratch/agy-psi/blitz/Task8e78ac21647ba04105f97cb2.kproof");
    if !path.exists() {
        return;
    }

    let mut arena = GlobalArena::new();
    let stats = load_kproof_file(path, &mut arena)
        .unwrap_or_else(|e| panic!("failed loading {}: {e}", path.display()));
    assert_eq!(stats.header.version, 1);
    assert!(!stats.header.module_name.is_empty());
    assert!(stats.constants > 0);
    assert_eq!(stats.constants, arena.num_decls());
    assert!(arena.get_decl_id(stats.header.module).is_some());

    topo_sort_olean_arena(&mut arena)
        .unwrap_or_else(|e| panic!("topo_sort failed on {}: {e}", path.display()));
}

#[test]
fn issue241_kproof_truncated_huge_counts_do_not_overallocate_and_non_regular_rejected() {
    // 1. 8-byte truncated kproof declaring n_names=2_000_000 (MAX_NAMES).
    // Without capped_prealloc on GlobalArena::with_capacity(n_names, ...), each call
    // allocates ~64 MiB (including 16 MiB memset in InternTable::with_capacity).
    let mut forged_names = b"KPRF\x01".to_vec();
    put_var_u64(&mut forged_names, MAX_NAMES as u64);
    assert_eq!(forged_names.len(), 8);

    // 2. 11-byte truncated kproof declaring n_names=1, n_levels=1, n_exprs=50_000_000 (MAX_EXPRS).
    let mut forged_exprs = b"KPRF\x01".to_vec();
    forged_exprs.push(1); // n_names = 1
    forged_exprs.push(1); // n_levels = 1
                          // LEB128(50_000_000) = 0x80, 0x90, 0xeb, 0x17
    forged_exprs.extend_from_slice(&[0x80, 0x90, 0xeb, 0x17]);
    assert!(forged_exprs.len() <= 15);

    // 3. 13-byte truncated kproof declaring n_consts=200_000 (MAX_CONSTANTS).
    let mut forged_consts = b"KPRF\x01".to_vec();
    forged_consts.extend_from_slice(&[1, 1, 0, 0, 0]); // n_names=1, n_levels=1, n_exprs=0, mod=0, extras=0
                                                       // LEB128(200_000) = 0xc0, 0x9a, 0x0c
    forged_consts.extend_from_slice(&[0xc0, 0x9a, 0x0c]);
    assert!(forged_consts.len() <= 15);

    for (label, payload) in [
        ("8B_n_names", forged_names.as_slice()),
        ("11B_n_exprs", forged_exprs.as_slice()),
        ("13B_n_consts", forged_consts.as_slice()),
    ] {
        let t0 = std::time::Instant::now();
        for _ in 0..16 {
            let mut arena = GlobalArena::new();
            let err = load_kproof_bytes(payload, &mut arena).unwrap_err();
            assert_eq!(err.code, "kproof_truncated", "{label}");
            assert_arena_empty(&arena);
            assert!(
                arena.names.capacity() <= 64
                    && arena.expr_packed.capacity() == 0
                    && arena.decls.capacity() == 0,
                "{label}: unexpected arena capacity growth: names={}, exprs={}, decls={}",
                arena.names.capacity(),
                arena.expr_packed.capacity(),
                arena.decls.capacity()
            );
        }
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 50,
            "{label}: 16 iterations took {:?} (expected < 50 ms)",
            elapsed
        );
    }

    let mut arena = GlobalArena::new();

    // Non-regular device path (e.g. /dev/null) MUST be rejected as kproof_io before reading!
    #[cfg(unix)]
    {
        let err_dev = load_kproof_file(Path::new("/dev/null"), &mut arena).unwrap_err();
        assert_eq!(
            err_dev.code, "kproof_io",
            "expected kproof_io rejecting non-regular /dev/null, got {err_dev:?}"
        );
    }

    // Oversized regular file exceeding max_bytes MUST be rejected as kproof_limit!
    let tmp = std::env::temp_dir().join(format!(
        "flk_issue241_oversize_{}.kproof",
        std::process::id()
    ));
    std::fs::write(&tmp, vec![0u8; 64]).expect("write temp kproof");
    let err_cap =
        fast_lean_kernel::parse::kproof::load_kproof_file_with_max_bytes(&tmp, 16, &mut arena)
            .unwrap_err();
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(err_cap.code, "kproof_limit");
    assert_arena_empty(&arena);
}

#[cfg(unix)]
#[test]
fn issue269_kproof_unix_fifo_rejected_immediately_without_blocking() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let dir = std::env::temp_dir().join(format!("flk_issue269_fifo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let fifo = dir.join("hang.kproof");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("run mkfifo");
    assert!(status.success(), "mkfifo failed");

    let fifo_bg = fifo.clone();
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let t0 = Instant::now();
        let mut arena = GlobalArena::new();
        let res = load_kproof_file(&fifo_bg, &mut arena);
        let _ = tx.send((res, t0.elapsed(), arena.num_decls()));
    });

    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok((res, elapsed, decls)) => {
            handle.join().expect("worker joined");
            let _ = std::fs::remove_dir_all(&dir);
            let err = res.expect_err("FIFO must be rejected as kproof_io");
            assert_eq!(err.code, "kproof_io", "got {err:?}");
            assert_eq!(decls, 0);
            assert!(
                elapsed < Duration::from_millis(500),
                "FIFO rejection took too long: {elapsed:?}"
            );
        }
        Err(_) => {
            // Unblock the stuck open(2) before cleaning up and failing.
            let _ = std::fs::OpenOptions::new().write(true).open(&fifo);
            let _ = handle.join();
            let _ = std::fs::remove_dir_all(&dir);
            panic!("load_kproof_file blocked on Unix FIFO instead of returning kproof_io");
        }
    }
}

#[test]
fn issue269_kproof_non_empty_arena_and_overlay_rollback_atomically_on_failure() {
    use fast_lean_kernel::parse::kproof::{load_kproof_overlay, load_kproof_overlay_daemon};

    // Base bundle:
    // - `axiom BaseP : Prop`
    // - `axiom BaseH : BaseP`
    // - `axiom SharedAx : BaseP` (will be upgraded by overlay before a later conflict!)
    // - `def ConflictDef : BaseP := BaseH` (will conflict with overlay!)
    let mut base = KProofEncoder::new();
    let n_mod = base.name_str(0, "BaseMod");
    let n_p = base.name_str(0, "BaseP");
    let n_h = base.name_str(0, "BaseH");
    let n_ax = base.name_str(0, "SharedAx");
    let n_def = base.name_str(0, "ConflictDef");
    let e_prop = base.expr_sort(0);
    let e_p = base.expr_const(n_p, &[]);
    let e_h = base.expr_const(n_h, &[]);
    base.decl_axiom(n_p, &[], e_prop, false);
    base.decl_axiom(n_h, &[], e_p, false);
    base.decl_axiom(n_ax, &[], e_p, false);
    base.decl_defn(n_def, &[], e_p, e_h, 0, 0, 1, &[n_def]);
    let base_bytes = base.finish(n_mod, &[]);

    let mut arena = GlobalArena::new();
    load_kproof_bytes(&base_bytes, &mut arena).unwrap();
    let snap_names = arena.names.clone();
    let snap_levels = arena.levels.clone();
    let snap_exprs = arena.expr_packed.clone();
    let snap_decls = format!("{:?}", arena.decls);
    let snap_by_name = arena.decl_by_name.clone();
    let snap_blocks = arena.inductive_blocks.clone();
    let snap_extras = format!("{:?}", arena.extra_theorems);

    let assert_unchanged = |a: &GlobalArena, label: &str| {
        assert_eq!(a.names, snap_names, "{label}: names leaked");
        assert_eq!(a.levels, snap_levels, "{label}: levels leaked");
        assert_eq!(a.expr_packed, snap_exprs, "{label}: expr_packed leaked");
        assert_eq!(
            format!("{:?}", a.decls),
            snap_decls,
            "{label}: decls corrupted"
        );
        assert_eq!(
            a.decl_by_name, snap_by_name,
            "{label}: decl_by_name corrupted"
        );
        assert_eq!(a.inductive_blocks, snap_blocks, "{label}: blocks leaked");
        assert_eq!(
            format!("{:?}", a.extra_theorems),
            snap_extras,
            "{label}: extra_theorems leaked"
        );
    };

    // Part A: `load_kproof_bytes` failing mid-stream on a non-empty arena must roll back
    // newly interned names/levels/exprs atomically.
    let mut partial = KProofEncoder::new();
    let n_leak = partial.name_str(0, "LeakedName");
    let l_u = partial.level_param(n_leak);
    let _e_leak = partial.expr_sort(l_u);
    let mut broken = partial.finish(n_leak, &[]);
    broken.truncate(broken.len() - 1);
    let err = load_kproof_bytes(&broken, &mut arena).unwrap_err();
    assert_eq!(err.code, "kproof_truncated");
    assert_unchanged(&arena, "load_kproof_bytes_non_empty_truncated");

    // Part B & C: Overlay that first upgrades base `SharedAx` (Axiom -> Theorem using fresh
    // exprs) and then triggers `olean_duplicate_constant` on `ConflictDef` inside
    // `merge_reexports` / `merge_reexports_daemon`.
    let mut ov = KProofEncoder::new();
    let n_ov_mod = ov.name_str(0, "OverlayMod");
    let n_ov_fresh = ov.name_str(0, "OverlayFreshOnly");
    let n_ov_p = ov.name_str(0, "BaseP");
    let n_ov_h = ov.name_str(0, "BaseH");
    let n_ov_ax = ov.name_str(0, "SharedAx");
    let n_ov_def = ov.name_str(0, "ConflictDef");
    let e_ov_prop = ov.expr_sort(0);
    let e_ov_p = ov.expr_const(n_ov_p, &[]);
    let e_ov_h = ov.expr_const(n_ov_h, &[]);
    let e_b0 = ov.expr_bvar(0);
    let e_id = ov.expr_lam(n_ov_fresh, e_ov_p, e_b0, 0);
    let e_proof = ov.expr_app(e_id, e_ov_h);
    // 1. Fresh decl
    ov.decl_axiom(n_ov_fresh, &[], e_ov_prop, false);
    // 2. Upgrades base slot 2 (`SharedAx` Axiom -> Theorem referencing fresh `e_proof`)
    ov.decl_thm(n_ov_ax, &[], e_ov_p, e_proof, &[n_ov_ax]);
    // 3. Conflicts with base slot 3 (`ConflictDef`: different type `Prop` vs `BaseP`)
    ov.decl_defn(n_ov_def, &[], e_ov_prop, e_ov_prop, 0, 0, 1, &[n_ov_def]);
    let ov_bytes = ov.finish(n_ov_mod, &[]);

    let tmp_path = std::env::temp_dir().join(format!(
        "flk_issue269_overlay_rollback_{}.kproof",
        std::process::id()
    ));
    std::fs::write(&tmp_path, &ov_bytes).expect("write overlay kproof");

    let initial_roots: Vec<NameId> = arena.decls.iter().map(Decl::name).collect();

    let mut roots1 = initial_roots.clone();
    let err1 = load_kproof_overlay(&tmp_path, &mut arena, &mut roots1).unwrap_err();
    assert_eq!(err1.code, "olean_duplicate_constant", "{err1:?}");
    assert_eq!(
        roots1, initial_roots,
        "load_kproof_overlay leaked root_names"
    );
    assert_unchanged(&arena, "load_kproof_overlay_conflict");

    let mut roots2 = initial_roots.clone();
    let err2 = load_kproof_overlay_daemon(&tmp_path, &mut arena, &mut roots2).unwrap_err();
    assert_eq!(err2.code, "olean_duplicate_constant", "{err2:?}");
    assert_eq!(
        roots2, initial_roots,
        "load_kproof_overlay_daemon leaked root_names"
    );
    assert_unchanged(&arena, "load_kproof_overlay_daemon_conflict");

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn issue322_kproof_preserves_uninterned_arena_across_load_check_and_rollback() {
    // 1. Fresh uninterned arena stays uninterned after loading a `.kproof`.
    let mut b1 = KProofEncoder::new();
    let n_mod1 = b1.name_str(0, "BaseMod");
    let n_p = b1.name_str(0, "BaseP");
    let n_h = b1.name_str(0, "BaseH");
    let n_x = b1.name_str(0, "x");
    let e_prop = b1.expr_sort(0);
    let e_p = b1.expr_const(n_p, &[]);
    let e_h = b1.expr_const(n_h, &[]);
    let e_b0 = b1.expr_bvar(0);
    let e_pi = b1.expr_forall(n_x, e_p, e_p, 0);
    let e_lam = b1.expr_lam(n_x, e_p, e_b0, 0);
    let e_app = b1.expr_app(e_lam, e_h);
    let e_let = b1.expr_let(n_x, e_p, e_h, e_b0, false);
    let _ = (e_pi, e_app, e_let);
    b1.decl_axiom(n_p, &[], e_prop, false);
    b1.decl_axiom(n_h, &[], e_p, false);
    let bytes1 = b1.finish(n_mod1, &[n_p, n_h]);

    let mut arena = GlobalArena::new_uninterned();
    assert!(arena.is_uninterned_exprs());
    load_kproof_bytes(&bytes1, &mut arena).expect("fresh uninterned kproof load");
    assert!(
        arena.is_uninterned_exprs(),
        "loading .kproof into fresh uninterned arena must not trigger ensure_expr_table_indexed"
    );
    let ckpt = arena.checkpoint();
    let base_exprs = arena.num_exprs();
    let base_decls = arena.num_decls();

    // 2. Loading a second `.kproof` overlay onto a non-empty uninterned base must also keep
    // `is_uninterned_exprs() == true` (O(1) rollback, zero full-base rehash).
    let mut b2 = KProofEncoder::new();
    let n_mod2 = b2.name_str(0, "OverlayMod");
    let n_p2 = b2.name_str(0, "BaseP");
    let n_h2 = b2.name_str(0, "BaseH");
    let n_thm = b2.name_str(0, "proveBaseP");
    let n_v = b2.name_str(0, "v");
    let e2_p = b2.expr_const(n_p2, &[]);
    let e2_h = b2.expr_const(n_h2, &[]);
    let e2_b0 = b2.expr_bvar(0);
    let e2_lam = b2.expr_lam(n_v, e2_p, e2_b0, 0);
    let e2_let = b2.expr_let(n_v, e2_p, e2_h, e2_b0, false);
    let e2_app = b2.expr_app(e2_lam, e2_let);
    b2.decl_thm(n_thm, &[], e2_p, e2_app, &[n_thm]);
    let bytes2 = b2.finish(n_mod2, &[n_thm]);

    load_kproof_bytes(&bytes2, &mut arena).expect("overlay uninterned kproof load");
    assert!(
        arena.is_uninterned_exprs(),
        "overlay .kproof on uninterned base must stay uninterned (no ensure_expr_table_indexed)"
    );
    let (outcome, stats) = check_arena_with_config(&arena, CheckConfig::default());
    assert!(matches!(outcome, KernelOutcome::Accepted), "{outcome:?}");
    assert_eq!(stats.safe_checked, 3);

    arena.rollback(ckpt);
    assert!(
        arena.is_uninterned_exprs(),
        "O(1) rollback must preserve uninterned mode"
    );
    assert_eq!(arena.num_exprs(), base_exprs);
    assert_eq!(arena.num_decls(), base_decls);
}
