pub const KPROOF_MAGIC: &[u8; 5] = b"KPRF\x01";

pub fn put_var_u64(buf: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        buf.push(((n & 0x7f) as u8) | 0x80);
        n >>= 7;
    }
    buf.push(n as u8);
}

pub fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_var_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

pub fn put_nat_list(buf: &mut Vec<u8>, xs: &[u64]) {
    put_var_u64(buf, xs.len() as u64);
    for &x in xs {
        put_var_u64(buf, x);
    }
}

pub struct KProofBuilder {
    pub name_buf: Vec<u8>,
    pub name_count: u64,
    pub level_count: u64,
    pub expr_buf: Vec<u8>,
    pub expr_count: u64,
    pub const_buf: Vec<u8>,
    pub const_count: u64,
}

impl KProofBuilder {
    pub fn new() -> Self {
        Self {
            name_buf: Vec::new(),
            name_count: 1,
            level_count: 1,
            expr_buf: Vec::new(),
            expr_count: 0,
            const_buf: Vec::new(),
            const_count: 0,
        }
    }

    pub fn name_str(&mut self, parent: u64, s: &str) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(1);
        put_var_u64(&mut self.name_buf, parent);
        put_str(&mut self.name_buf, s);
        idx
    }

    pub fn name_path(&mut self, segs: &[&str]) -> u64 {
        let mut cur = 0;
        for &seg in segs {
            cur = self.name_str(cur, seg);
        }
        cur
    }

    pub fn expr_bvar(&mut self, k: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(0);
        put_var_u64(&mut self.expr_buf, k);
        idx
    }

    pub fn expr_sort(&mut self, u: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(1);
        put_var_u64(&mut self.expr_buf, u);
        idx
    }

    pub fn expr_const(&mut self, nm: u64, us: &[u64]) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(2);
        put_var_u64(&mut self.expr_buf, nm);
        put_nat_list(&mut self.expr_buf, us);
        idx
    }

    pub fn expr_app(&mut self, f: u64, a: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(3);
        put_var_u64(&mut self.expr_buf, f);
        put_var_u64(&mut self.expr_buf, a);
        idx
    }

    pub fn expr_lam(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(4);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    pub fn expr_forall(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(5);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    pub fn push_const_hdr(&mut self, tag: u8, name: u64, lps: &[u64], ty: u64) {
        self.const_count += 1;
        self.const_buf.push(tag);
        put_var_u64(&mut self.const_buf, name);
        put_nat_list(&mut self.const_buf, lps);
        put_var_u64(&mut self.const_buf, ty);
    }

    pub fn decl_thm(&mut self, name: u64, lps: &[u64], ty: u64, val: u64, all: &[u64]) {
        self.push_const_hdr(0, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        put_nat_list(&mut self.const_buf, all);
    }

    pub fn decl_defn_abbrev(&mut self, name: u64, lps: &[u64], ty: u64, val: u64) {
        self.push_const_hdr(1, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(1); // ReducibilityHints::Abbrev
        put_var_u64(&mut self.const_buf, 0);
        self.const_buf.push(1); // DefinitionSafety::Safe
        put_nat_list(&mut self.const_buf, &[name]);
    }

    pub fn decl_axiom(&mut self, name: u64, lps: &[u64], ty: u64, is_unsafe: bool) {
        self.push_const_hdr(3, name, lps, ty);
        self.const_buf.push(u8::from(is_unsafe));
    }

    pub fn finish(&self, module: u64, extras: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(KPROOF_MAGIC);
        put_var_u64(&mut out, self.name_count);
        out.extend_from_slice(&self.name_buf);
        put_var_u64(&mut out, self.level_count);
        put_var_u64(&mut out, self.expr_count);
        out.extend_from_slice(&self.expr_buf);
        put_var_u64(&mut out, module);
        put_nat_list(&mut out, extras);
        put_var_u64(&mut out, self.const_count);
        out.extend_from_slice(&self.const_buf);
        out
    }
}
