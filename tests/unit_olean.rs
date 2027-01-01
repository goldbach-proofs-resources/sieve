use num_bigint::BigUint;
use sieve::{
    arena::intern::GlobalArena,
    arena::names::NameRef,
    parse::olean::{load_olean_into_arena, parse_olean_bytes},
    types::{Decl, ExprTag},
};
const BASE: u64 = 0x10000;
fn fixture(version: u8) -> (Vec<u8>, usize) {
    let h = if version == 1 { 56 } else { 88 };
    let mut b = vec![0; h + 8];
    b[..5].copy_from_slice(b"olean");
    b[5] = version;
    b[h - 8..h].copy_from_slice(&BASE.to_le_bytes());
    let array = BASE + b.len() as u64;
    b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
    b.extend([0; 16]);
    let root = b.len();
    b[h..h + 8].copy_from_slice(&(BASE + root as u64).to_le_bytes());
    b.extend([0, 0, 0, 0, if version == 1 { 48 } else { 56 }, 0, 5, 0]);
    for _ in 0..5 {
        b.extend(array.to_le_bytes())
    }
    if version == 2 {
        b.extend([0; 8]);
    }
    (b, root)
}
#[test]
fn empty_modules_and_truncation() {
    for v in [1, 2] {
        let (b, _) = fixture(v);
        let m = parse_olean_bytes(&b).unwrap();
        assert_eq!(m.header.format_version, v);
        assert_eq!(
            load_olean_into_arena(&b, &mut GlobalArena::new())
                .unwrap()
                .constants,
            0
        );
        for end in 0..b.len() {
            assert!(
                parse_olean_bytes(&b[..end]).is_err(),
                "accepted prefix {end}"
            )
        }
    }
}
#[test]
fn invalid_addresses_cycles_and_lengths() {
    let (b, root) = fixture(2);
    for p in [
        0,
        BASE - 8,
        BASE + 3_000,
        BASE + 98,
        BASE + 104,
        BASE + root as u64,
    ] {
        let mut bad = b.clone();
        bad[root + 8..root + 16].copy_from_slice(&p.to_le_bytes());
        assert!(parse_olean_bytes(&bad).is_err())
    }
    let mut bad = b.clone();
    bad[104..120].fill(255);
    assert!(parse_olean_bytes(&bad).is_err());
    let mut bad = b;
    bad[6] = 2;
    assert!(parse_olean_bytes(&bad).is_err());
}
#[test]
#[ignore = "requires LEAN_OLEAN_FIXTURE"]
fn installed_prelude() {
    let path = std::env::var_os("LEAN_OLEAN_FIXTURE")
        .expect("LEAN_OLEAN_FIXTURE must be set when running ignored installed_prelude test");
    let bytes = std::fs::read(path).unwrap();
    let mut arena = GlobalArena::new();
    let start = std::time::Instant::now();
    let stats = load_olean_into_arena(&bytes, &mut arena).unwrap();
    eprintln!("Prelude: {stats:?}, {:?}", start.elapsed());
    assert_eq!(stats.constants, arena.num_decls());
    assert!(stats.constants > 1000 && stats.expr_nodes > 1000);
}

fn ctor(b: &mut Vec<u8>, t: u8, f: &[u64], scalar: &[u8]) -> u64 {
    let p = BASE + b.len() as u64;
    let size = (8 + 8 * f.len() + scalar.len()).next_multiple_of(8);
    b.extend([0, 0, 0, 0, size as u8, 0, f.len() as u8, t]);
    for field in f {
        b.extend(field.to_le_bytes())
    }
    b.extend(scalar);
    b.resize(b.len().next_multiple_of(8), 0);
    p
}
fn singleton(b: &mut Vec<u8>, p: u64) -> u64 {
    let at = BASE + b.len() as u64;
    b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
    for field in [1u64, 1, p] {
        b.extend(field.to_le_bytes())
    }
    at
}
#[test]
fn deep_axiom_and_atomic_failure() {
    for version in [1, 2] {
        let (mut b, root) = fixture(version);
        let mut name = 1;
        for _ in 0..10_000 {
            name = ctor(&mut b, 2, &[name, 3], &[0; 8])
        }
        let names = singleton(&mut b, name);
        let ty = ctor(&mut b, 3, &[1], &[0; 8]);
        let common = ctor(&mut b, 0, &[name, 1, ty], &[]);
        let axiom = ctor(&mut b, 0, &[common], &[0]);
        let info = ctor(&mut b, 0, &[axiom], &[]);
        let constants = singleton(&mut b, info);
        b[root + 16..root + 24].copy_from_slice(&names.to_le_bytes());
        b[root + 24..root + 32].copy_from_slice(&constants.to_le_bytes());
        let mut arena = GlobalArena::new();
        load_olean_into_arena(&b, &mut arena).unwrap();
        assert_eq!(
            (arena.num_decls(), arena.num_names(), arena.num_exprs()),
            (1, 10001, 1)
        );
        b[(axiom - BASE) as usize + 16] = 2;
        assert!(load_olean_into_arena(&b, &mut arena).is_err());
        assert_eq!(
            (arena.num_decls(), arena.num_names(), arena.num_exprs()),
            (1, 10001, 1)
        );
    }
}

struct CompactBuilder {
    bytes: Vec<u8>,
    header_len: usize,
    version: u8,
}

impl CompactBuilder {
    fn new(version: u8, flags: u8) -> Self {
        let header_len = if version == 1 { 56 } else { 88 };
        let mut bytes = vec![0u8; header_len + 8];
        bytes[..5].copy_from_slice(b"olean");
        bytes[5] = version;
        if version == 2 {
            bytes[6] = flags;
            bytes[7..13].copy_from_slice(b"4.36.0");
            bytes[40..80].fill(b'a');
        }
        bytes[header_len - 8..header_len].copy_from_slice(&BASE.to_le_bytes());
        Self {
            bytes,
            header_len,
            version,
        }
    }

    fn here(&self) -> u64 {
        BASE + self.bytes.len() as u64
    }

    fn raw_object(&mut self, rc: u32, size: u16, other: u8, tag: u8, body: &[u8]) -> u64 {
        let addr = self.here();
        self.bytes.extend(rc.to_le_bytes());
        self.bytes.extend(size.to_le_bytes());
        self.bytes.extend([other, tag]);
        self.bytes.extend(body);
        self.bytes.resize(self.bytes.len().next_multiple_of(8), 0);
        addr
    }

    fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let sz = (8 + 8 * fields.len() + scalars.len()).next_multiple_of(8) as u16;
        let mut body = Vec::with_capacity(8 * fields.len() + scalars.len());
        for &f in fields {
            body.extend(f.to_le_bytes());
        }
        body.extend(scalars);
        self.raw_object(0, sz, fields.len() as u8, tag, &body)
    }

    fn array(&mut self, elems: &[u64]) -> u64 {
        let n = elems.len() as u64;
        let mut body = Vec::with_capacity(16 + 8 * elems.len());
        body.extend(n.to_le_bytes());
        body.extend(n.to_le_bytes());
        for &e in elems {
            body.extend(e.to_le_bytes());
        }
        self.raw_object(0, 1, 0, 246, &body)
    }

    fn raw_string(&mut self, raw_bytes: &[u8], utf8_len: u64) -> u64 {
        let n = raw_bytes.len() as u64;
        let mut body = Vec::with_capacity(24 + raw_bytes.len());
        body.extend(n.to_le_bytes());
        body.extend(n.to_le_bytes());
        body.extend(utf8_len.to_le_bytes());
        body.extend(raw_bytes);
        self.raw_object(0, 1, 0, 249, &body)
    }

    fn string(&mut self, s: &str) -> u64 {
        let mut raw = s.as_bytes().to_vec();
        raw.push(0);
        self.raw_string(&raw, s.chars().count() as u64)
    }

    fn name_str(&mut self, parent: u64, s: &str) -> u64 {
        let sp = self.string(s);
        self.ctor(1, &[parent, sp], &[0; 8])
    }

    fn cons(&mut self, head: u64, tail: u64) -> u64 {
        self.ctor(1, &[head, tail], &[])
    }

    fn mpz_gmp(
        &mut self,
        alloc: u32,
        size_signed: i32,
        data_ptr: Option<u64>,
        limbs: &[u64],
    ) -> u64 {
        let addr = self.here();
        let sz = (24 + limbs.len() * 8) as u16;
        let mut body = Vec::with_capacity(16 + limbs.len() * 8);
        body.extend(alloc.to_le_bytes());
        body.extend(size_signed.to_le_bytes());
        body.extend(data_ptr.unwrap_or(addr + 24).to_le_bytes());
        for &l in limbs {
            body.extend(l.to_le_bytes());
        }
        self.raw_object(0, sz, 0, 250, &body)
    }

    fn mpz_nongmp(
        &mut self,
        sign: u8,
        limb_count: u32,
        data_ptr: Option<u64>,
        limbs: &[u32],
    ) -> u64 {
        let addr = self.here();
        let sz = (24 + limbs.len() * 4) as u16;
        let mut body = Vec::with_capacity(16 + limbs.len() * 4);
        body.extend([sign, 0, 0, 0]);
        body.extend(limb_count.to_le_bytes());
        body.extend(data_ptr.unwrap_or(addr + 24).to_le_bytes());
        for &l in limbs {
            body.extend(l.to_le_bytes());
        }
        self.raw_object(0, sz, 0, 250, &body)
    }

    fn expr_sort(&mut self, lvl: u64) -> u64 {
        self.ctor(3, &[lvl], &[0; 8])
    }

    fn expr_bvar(&mut self, idx: u64) -> u64 {
        self.ctor(0, &[idx], &[0; 8])
    }

    fn expr_lit_nat(&mut self, nat_obj: u64) -> u64 {
        let lit = self.ctor(0, &[nat_obj], &[]);
        self.ctor(9, &[lit], &[0; 8])
    }

    fn expr_lit_str(&mut self, str_obj: u64) -> u64 {
        let lit = self.ctor(1, &[str_obj], &[]);
        self.ctor(9, &[lit], &[0; 8])
    }

    fn axiom_info(&mut self, name: u64, level_params: u64, ty: u64, is_unsafe: u8) -> u64 {
        let common = self.ctor(0, &[name, level_params, ty], &[]);
        let val = self.ctor(0, &[common], &[is_unsafe]);
        self.ctor(0, &[val], &[])
    }

    fn def_info(&mut self, name: u64, level_params: u64, ty: u64, val_expr: u64) -> u64 {
        let common = self.ctor(0, &[name, level_params, ty], &[]);
        let all = self.cons(name, 1);
        let val = self.ctor(0, &[common, val_expr, 3, all], &[1]);
        self.ctor(1, &[val], &[])
    }

    fn patch_word(&mut self, obj_addr: u64, field_byte_offset: usize, value: u64) {
        let off = (obj_addr - BASE) as usize + field_byte_offset;
        self.bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn finish_with_consts(mut self, entries: &[(u64, u64)]) -> Vec<u8> {
        let empty = self.array(&[]);
        let names: Vec<u64> = entries.iter().map(|&(n, _)| n).collect();
        let infos: Vec<u64> = entries.iter().map(|&(_, c)| c).collect();
        let names_arr = self.array(&names);
        let infos_arr = self.array(&infos);
        let scalars: &[u8] = if self.version == 2 { &[1] } else { &[] };
        let root = self.ctor(0, &[empty, names_arr, infos_arr, empty, empty], scalars);
        let h = self.header_len;
        self.bytes[h..h + 8].copy_from_slice(&root.to_le_bytes());
        self.bytes
    }
}

fn assert_format_err(bytes: &[u8], label: &str) {
    let mut arena = GlobalArena::new();
    let err = load_olean_into_arena(bytes, &mut arena)
        .expect_err(&format!("expected olean_format error for: {label}"));
    assert_eq!(err.code, "olean_format", "case={label}, err={err:?}");
}

#[test]
fn malformed_truncated_header_and_region() {
    // 1. Bad magic, unsupported version, invalid header flags, text, git hash, base_addr.
    assert_format_err(&[], "empty");
    assert_format_err(b"oleaX", "bad magic");

    let (base_v2, _) = fixture(2);
    for ver in [0u8, 3, 255] {
        let mut bad = base_v2.clone();
        bad[5] = ver;
        assert_format_err(&bad, &format!("bad version {ver}"));
    }
    for flag in [2u8, 3, 0x80, 0xff] {
        let mut bad = base_v2.clone();
        bad[6] = flag;
        assert_format_err(&bad, &format!("bad v2 flag {flag}"));
    }
    // Non-ASCII-graphic or trailing non-zero padding in lean_version & git_hash.
    {
        let mut bad = base_v2.clone();
        bad[7] = 0x01; // control char
        assert_format_err(&bad, "control char in lean_version");
    }
    {
        let mut bad = base_v2.clone();
        bad[7] = b'4';
        bad[8] = 0;
        bad[9] = b'x'; // non-zero after NUL
        assert_format_err(&bad, "non-zero after NUL in lean_version");
    }
    {
        let mut bad = base_v2.clone();
        bad[40..79].fill(b'a'); // 39-char git hash (must be 0 or 40)
        assert_format_err(&bad, "39-char git hash");
    }
    {
        let mut bad = base_v2.clone();
        bad[40..80].fill(b'g'); // non-hex git hash
        assert_format_err(&bad, "non-hex git hash");
    }
    for bad_base in [0u64, BASE + 4, u64::MAX - 7] {
        let mut bad = base_v2.clone();
        bad[80..88].copy_from_slice(&bad_base.to_le_bytes());
        assert_format_err(&bad, &format!("invalid base_addr {bad_base:#x}"));
    }

    // 2. Non-zero refcount on object header.
    {
        let mut bad = base_v2.clone();
        bad[96] = 1; // rc != 0
        assert_format_err(&bad, "non-zero refcount");
    }

    // 3. Truncated Array, ScalarArray, String, Mpz payloads & unaligned trailing padding.
    {
        let mut b = CompactBuilder::new(2, 1);
        let arr_body = {
            let mut v = Vec::new();
            v.extend(10u64.to_le_bytes()); // claims 10 elements
            v.extend(10u64.to_le_bytes());
            v.extend(1u64.to_le_bytes()); // only 1 present
            v
        };
        let _ = b.raw_object(0, 1, 0, 246, &arr_body);
        assert_format_err(&b.bytes, "truncated array payload");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let mut body = Vec::new();
        body.extend(16u64.to_le_bytes());
        body.extend(16u64.to_le_bytes());
        body.extend([1u8, 2, 3]); // claims 16 bytes, only 3 present
        b.bytes.extend([0, 0, 0, 0, 1, 0, 1, 248]);
        b.bytes.extend(body);
        assert_format_err(&b.bytes, "truncated scalar array payload");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        b.bytes.extend([0, 0, 0, 0, 1, 0, 0, 249]);
        b.bytes.extend(32u64.to_le_bytes()); // claims 32 bytes
        b.bytes.extend(32u64.to_le_bytes());
        b.bytes.extend(31u64.to_le_bytes());
        b.bytes.extend(b"abc\0"); // truncated
        assert_format_err(&b.bytes, "truncated string payload");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let addr = b.here();
        b.bytes.extend([0, 0, 0, 0, 40, 0, 0, 250]); // sz=40 (2 limbs)
        b.bytes.extend(2u32.to_le_bytes());
        b.bytes.extend(2i32.to_le_bytes());
        b.bytes.extend((addr + 24).to_le_bytes());
        b.bytes.extend(1u64.to_le_bytes()); // only 1 limb present
        assert_format_err(&b.bytes, "truncated mpz payload");
    }
    {
        let mut bad = base_v2.clone();
        bad.push(0); // non-multiple-of-8 trailing byte
        assert_format_err(&bad, "trailing padding mismatch");
    }
}

#[test]
fn malformed_out_of_bounds_and_misaligned_pointers() {
    // Prepare a pre-populated arena to verify atomic rollback + arena_id preservation on every error.
    let mut base_arena = GlobalArena::new();
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "Keep");
        let prop = b.expr_sort(1);
        let ax = b.axiom_info(n, 1, prop, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        load_olean_into_arena(&bytes, &mut base_arena).unwrap();
    }
    let orig_id = base_arena.arena_id();
    let orig_counts = (
        base_arena.num_names(),
        base_arena.num_levels(),
        base_arena.num_exprs(),
        base_arena.num_decls(),
    );

    let mut check_err = |bytes: &[u8], label: &str| {
        let err = load_olean_into_arena(bytes, &mut base_arena)
            .expect_err(&format!("expected error for {label}"));
        assert_eq!(err.code, "olean_format", "case={label}, err={err:?}");
        assert_eq!(base_arena.arena_id(), orig_id);
        assert_eq!(
            (
                base_arena.num_names(),
                base_arena.num_levels(),
                base_arena.num_exprs(),
                base_arena.num_decls(),
            ),
            orig_counts,
            "arena mutated after failed load: {label}"
        );
    };

    // 1. Bad root pointers (OOB, misaligned, header interior, scalar, u64::MAX).
    let (valid, _) = fixture(2);
    let end = BASE + valid.len() as u64;
    for p in [
        0u64,
        1,
        BASE - 8,
        BASE + 8,
        BASE + 2,
        BASE + 4,
        BASE + 96 + 8, // interior of array object
        end,
        end + 64,
        u64::MAX - 1,
    ] {
        let mut bad = valid.clone();
        bad[88..96].copy_from_slice(&p.to_le_bytes());
        check_err(&bad, &format!("bad root ptr {p:#x}"));
    }

    // 2. Bad child pointers inside Expr::App and Name::Str.
    let (template, app_addr, name_addr) = {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadChild");
        let s = b.expr_sort(1);
        let app = b.ctor(5, &[s, s], &[0; 8]);
        let ax = b.axiom_info(n, 1, app, 0);
        (b.finish_with_consts(&[(n, ax)]), app, n)
    };
    let tend = BASE + template.len() as u64;
    for p in [
        0u64,
        BASE - 8,
        BASE + 8,
        app_addr + 2,
        app_addr + 4,
        app_addr + 8, // interior field offset
        tend,
        tend + 4096,
        u64::MAX - 1,
    ] {
        let mut bad_expr = template.clone();
        let off = (app_addr - BASE) as usize + 8;
        bad_expr[off..off + 8].copy_from_slice(&p.to_le_bytes());
        check_err(&bad_expr, &format!("bad expr child ptr {p:#x}"));

        let mut bad_name = template.clone();
        let noff = (name_addr - BASE) as usize + 8;
        bad_name[noff..noff + 8].copy_from_slice(&p.to_le_bytes());
        check_err(&bad_name, &format!("bad name child ptr {p:#x}"));
    }
}

#[test]
fn malformed_cyclic_expr_name_level_graphs() {
    // 1. Self-cycle on Name::Str.
    {
        let mut b = CompactBuilder::new(2, 1);
        let s = b.string("loop");
        let n = b.ctor(1, &[1, s], &[0; 8]);
        b.patch_word(n, 8, n);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(n, 1, ty, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        assert_format_err(&bytes, "self-cyclic Name");
    }

    // 2. Mutual 2-cycle on Name::Str (A -> B -> A).
    {
        let mut b = CompactBuilder::new(2, 1);
        let sa = b.string("A");
        let sb = b.string("B");
        let a = b.ctor(1, &[1, sa], &[0; 8]);
        let nb = b.ctor(1, &[a, sb], &[0; 8]);
        b.patch_word(a, 8, nb);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(nb, 1, ty, 0);
        let bytes = b.finish_with_consts(&[(nb, ax)]);
        assert_format_err(&bytes, "2-cycle Name");
    }

    // 3. Self-cycle and 2-cycle on Level (Succ / Max).
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "CycLvl");
        let u = b.ctor(1, &[1], &[0; 8]);
        b.patch_word(u, 8, u);
        let ty = b.expr_sort(u);
        let ax = b.axiom_info(n, 1, ty, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        assert_format_err(&bytes, "self-cyclic Level::Succ");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "CycLvl2");
        let u = b.ctor(2, &[1, 1], &[0; 8]);
        let v = b.ctor(2, &[u, 1], &[0; 8]);
        b.patch_word(u, 16, v);
        let ty = b.expr_sort(v);
        let ax = b.axiom_info(n, 1, ty, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        assert_format_err(&bytes, "2-cycle Level::Max");
    }

    // 4. Self-cycle and 3-cycle on Expr::App (A -> B -> C -> A).
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "CycExpr");
        let s = b.expr_sort(1);
        let app = b.ctor(5, &[s, s], &[0; 8]);
        b.patch_word(app, 8, app);
        let ax = b.axiom_info(n, 1, app, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        assert_format_err(&bytes, "self-cyclic Expr::App");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "CycExpr3");
        let s = b.expr_sort(1);
        let e1 = b.ctor(5, &[s, s], &[0; 8]);
        let e2 = b.ctor(5, &[e1, s], &[0; 8]);
        let e3 = b.ctor(5, &[e2, s], &[0; 8]);
        b.patch_word(e1, 16, e3);
        let ax = b.axiom_info(n, 1, e3, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        assert_format_err(&bytes, "3-cycle Expr::App");
    }

    // 5. Cyclic List in level_params.
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "CycList");
        let u = b.name_str(1, "u");
        let cell = b.cons(u, 1);
        b.patch_word(cell, 16, cell);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(n, cell, ty, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        assert_format_err(&bytes, "cyclic level_params List");
    }

    // 6. Framing-only `scan_segment` validates every object's framing/tag/size/rc across the
    //    region, while pointer targets and cycles are validated strictly on reachable traversal
    //    from `ModuleData` roots (matching Lean's `EnvExtensionEntry` / framing-only string policy).
    //    An unreachable framing-valid orphan cycle is therefore never dereferenced (0 decls loaded),
    //    whereas any unreachable framing-invalid object is still rejected.
    {
        let mut b = CompactBuilder::new(2, 1);
        let orphan = b.ctor(0, &[1], &[]);
        b.patch_word(orphan, 8, orphan);
        let bytes = b.finish_with_consts(&[]);
        let mut arena = GlobalArena::new();
        let sum = load_olean_into_arena(&bytes, &mut arena).unwrap();
        assert_eq!((sum.constants, sum.expr_nodes, sum.imports), (0, 0, 0));
    }

    // 7. Valid forward-edge diamond DAG (parent emitted BEFORE child) MUST succeed.
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "ForwardDag");
        let parent_app = b.ctor(5, &[1, 1], &[0; 8]);
        let mid_app = b.ctor(5, &[1, 1], &[0; 8]);
        let leaf = b.expr_sort(1);
        b.patch_word(mid_app, 8, leaf);
        b.patch_word(mid_app, 16, leaf);
        b.patch_word(parent_app, 8, mid_app);
        b.patch_word(parent_app, 16, mid_app);
        let ax = b.axiom_info(n, 1, parent_app, 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        let mut arena = GlobalArena::new();
        let sum = load_olean_into_arena(&bytes, &mut arena).unwrap();
        assert_eq!(sum.constants, 1);
        assert_eq!(sum.expr_nodes, 3); // Sort, mid_app, parent_app
    }
}

#[test]
fn reachable_pointer_validation_mid_object_all_cycles_and_rec_iter_handoff() {
    // 1. Mid-object pointers inside reachable Name::Str (string interior), Level::Succ (level interior),
    //    Expr::Const level list (cons interior), and Expr::Lit(Nat) (mpz interior).
    {
        let mut b = CompactBuilder::new(2, 1);
        let s = b.string("hello_world");
        let n = b.ctor(1, &[1, s + 8], &[0; 8]); // points inside String header
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(n, 1, ty, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "mid-String pointer");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "MidLvl");
        let u = b.ctor(1, &[1], &[0; 8]);
        let bad_u = b.ctor(1, &[u + 8], &[0; 8]); // interior of Level::Succ
        let ty = b.expr_sort(bad_u);
        let ax = b.axiom_info(n, 1, ty, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "mid-Level pointer");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "MidConstLvlList");
        let cell = b.cons(1, 1);
        let c = b.ctor(4, &[n, cell + 8], &[0; 8]); // interior of Cons cell
        let ax = b.axiom_info(n, 1, c, 0);
        assert_format_err(
            &b.finish_with_consts(&[(n, ax)]),
            "mid-List pointer in Expr::Const",
        );
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "MidMpz");
        let mpz = b.mpz_gmp(1, 1, None, &[1u64 << 63]);
        let lit = b.expr_lit_nat(mpz + 8); // interior of MPZ
        let ax = b.axiom_info(n, 1, lit, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "mid-MPZ pointer");
    }

    // 2. Cycles through Expr::Lam, Expr::ForallE, Expr::LetE, Expr::MData, Expr::Proj.
    for (label, build_cycle) in [
        (
            "cyclic Expr::Lam",
            (|b: &mut CompactBuilder, s: u64| {
                let e = b.ctor(6, &[1, s, s], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
                b.patch_word(e, 24, e); // body -> self
                e
            }) as fn(&mut CompactBuilder, u64) -> u64,
        ),
        ("cyclic Expr::ForallE", |b, s| {
            let e = b.ctor(7, &[1, s, s], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
            b.patch_word(e, 16, e); // domain -> self
            e
        }),
        ("cyclic Expr::LetE", |b, s| {
            let e = b.ctor(8, &[1, s, s, s], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
            b.patch_word(e, 24, e); // val -> self
            e
        }),
        ("cyclic Expr::MData", |b, s| {
            let e = b.ctor(10, &[1, s], &[0; 8]);
            b.patch_word(e, 16, e); // inner -> self
            e
        }),
        ("cyclic Expr::Proj", |b, s| {
            let sn = b.name_str(1, "S");
            let e = b.ctor(11, &[sn, 1, s], &[0; 8]);
            b.patch_word(e, 24, e); // inner -> self
            e
        }),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "Cyc");
        let s = b.expr_sort(1);
        let cyc = build_cycle(&mut b, s);
        let ax = b.axiom_info(n, 1, cyc, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), label);
    }

    // 3. Cyclic List in Expr::Const levels (1-node self-cycle & 20-node Brent cycle).
    for cycle_len in [1usize, 20] {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "CycConstLvls");
        let mut nodes = Vec::with_capacity(cycle_len);
        for _ in 0..cycle_len {
            nodes.push(b.cons(1, 1));
        }
        for i in 0..cycle_len {
            b.patch_word(nodes[i], 16, nodes[(i + 1) % cycle_len]);
        }
        let c = b.ctor(4, &[n, nodes[0]], &[0; 8]);
        let ax = b.axiom_info(n, 1, c, 0);
        assert_format_err(
            &b.finish_with_consts(&[(n, ax)]),
            &format!("cyclic Expr::Const level list (len={cycle_len})"),
        );
    }

    // 4. Cyclic Recursor.rules list (1-node & 20-node cycle).
    for cycle_len in [1usize, 20] {
        let mut b = CompactBuilder::new(2, 1);
        let ind_n = b.name_str(1, "MyRecInd");
        let rec_n = b.name_str(ind_n, "rec");
        let ty = b.expr_sort(1);
        let common = b.ctor(0, &[rec_n, 1, ty], &[]);
        let all = b.cons(ind_n, 1);
        let rule = b.ctor(0, &[ind_n, 1, ty], &[]);
        let mut cells = Vec::with_capacity(cycle_len);
        for _ in 0..cycle_len {
            cells.push(b.cons(rule, 1));
        }
        for i in 0..cycle_len {
            b.patch_word(cells[i], 16, cells[(i + 1) % cycle_len]);
        }
        // RecursorVal: [common, all, numParams=0, numIndices=0, numMotives=0, numMinors=0, rules]
        let rec_val = b.ctor(0, &[common, all, 1, 1, 1, 1, cells[0]], &[0, 0]);
        let rec_info = b.ctor(7, &[rec_val], &[]);
        assert_format_err(
            &b.finish_with_consts(&[(rec_n, rec_info)]),
            &format!("cyclic Recursor.rules list (len={cycle_len})"),
        );
    }

    // 5. Deep 320-node backward chain (crosses `MAX_LOWER_REC_DEPTH = 256` into iterative handoff)
    //    succeeds when acyclic, AND rejects cleanly when the deepest node loops back to the root!
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "DeepHandoff");
        let leaf = b.expr_sort(1);
        let mut chain = Vec::with_capacity(320);
        let mut cur = leaf;
        for _ in 0..320 {
            cur = b.ctor(5, &[cur, leaf], &[0; 8]);
            chain.push(cur);
        }
        let ax = b.axiom_info(n, 1, cur, 0);
        let ok_bytes = b.finish_with_consts(&[(n, ax)]);
        let mut arena = GlobalArena::new();
        let sum = load_olean_into_arena(&ok_bytes, &mut arena).unwrap();
        assert_eq!(sum.constants, 1);
        assert_eq!(sum.expr_nodes, 321);

        // Close loop from bottom (`chain[0]`, past depth 256) back to top (`chain[319]`).
        let mut cyclic = ok_bytes;
        let off = (chain[0] - BASE) as usize + 8;
        cyclic[off..off + 8].copy_from_slice(&chain[319].to_le_bytes());
        assert_format_err(&cyclic, "320-deep recursive->iterative handoff cycle");
    }

    // 6. Multi-role object (same compact-region ctor referenced as BOTH Level::Succ and Name::Str?
    //    Use tag 1 arity 2: valid as Name::Str(1, str_ptr) and referenced as Level::Succ? No,
    //    Level::Succ has arity 1. Use tag 1 arity 2 for Name::Str AND Expr::App? No, App is tag 5.
    //    Tag 2 arity 2 is valid as BOTH Name::Num(parent, nat) AND Level::Max(u, v)!)
    {
        let mut b = CompactBuilder::new(2, 1);
        // Ctor(tag=2, [1, 1]): valid as Name::Num(Anon, 0) AND as Level::Max(0, 0)!
        let dual = b.ctor(2, &[1, 1], &[0; 8]);
        let ty = b.expr_sort(dual);
        let ax = b.axiom_info(dual, 1, ty, 0);
        let bytes = b.finish_with_consts(&[(dual, ax)]);
        let mut arena = GlobalArena::new();
        let sum = load_olean_into_arena(&bytes, &mut arena).unwrap();
        assert_eq!(sum.constants, 1);
    }
    // Same multi-role object made cyclic in Level (dual -> dual) must be rejected!
    {
        let mut b = CompactBuilder::new(2, 1);
        let dual = b.ctor(2, &[1, 1], &[0; 8]);
        let ty = b.expr_sort(dual);
        let ax = b.axiom_info(dual, 1, ty, 0);
        // Patch field 0 of `dual` to point to `dual` itself -> cyclic in both Name and Level!
        b.patch_word(dual, 8, dual);
        assert_format_err(
            &b.finish_with_consts(&[(dual, ax)]),
            "cyclic multi-role object",
        );
    }
}

#[test]
fn null_pointer_in_const_levels_and_recursor_rules_not_mislabeled_as_cycle() {
    let assert_null_ptr_err = |bytes: &[u8], label: &str| {
        let mut arena = GlobalArena::new();
        let err = load_olean_into_arena(bytes, &mut arena)
            .expect_err(&format!("{label}: expected olean_format error"));
        assert_eq!(err.code, "olean_format", "{label}: {err}");
        assert!(
            !err.detail.contains("cycle"),
            "{label}: null pointer must not be mislabeled as cycle: {err}"
        );
        assert!(
            err.detail.contains("pointer does not address"),
            "{label}: expected invalid pointer diagnostic, got: {err}"
        );
    };

    // 1. Recursive `lower_const_lvls_opt`: `Expr::Const(n, 0)` (null head) & `cons(level0, 0)` (null tail).
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "NullLvlHead");
        let c = b.ctor(4, &[n, 0], &[0; 8]);
        let ax = b.axiom_info(n, 1, c, 0);
        assert_null_ptr_err(
            &b.finish_with_consts(&[(n, ax)]),
            "Expr::Const null level head",
        );
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "NullLvlTail");
        let cell = b.cons(1, 0);
        let c = b.ctor(4, &[n, cell], &[0; 8]);
        let ax = b.axiom_info(n, 1, c, 0);
        assert_null_ptr_err(
            &b.finish_with_consts(&[(n, ax)]),
            "Expr::Const null level tail",
        );
    }

    // 2. Iterative `ensure_uncached_iter`: forward-edge `Expr::App` parent forces iterative
    //    lowering of `Expr::Const(n, 0)`.
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "IterNullLvl");
        let leaf = b.expr_sort(1);
        let app = b.ctor(5, &[leaf, leaf], &[0; 8]);
        let c = b.ctor(4, &[n, 0], &[0; 8]);
        // Forward pointer `app -> c` forces `ensure_uncached_iter` on `c`.
        b.patch_word(app, 8, c);
        let ax = b.axiom_info(n, 1, app, 0);
        assert_null_ptr_err(
            &b.finish_with_consts(&[(n, ax)]),
            "iterative Expr::Const null level head",
        );
    }

    // 3. `Recursor.rules`: null head (`rules = 0`) and null tail (`cons(rule, 0)`).
    for (label, null_head) in [
        ("Recursor.rules null head", true),
        ("Recursor.rules null tail", false),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let ind_n = b.name_str(1, "NullRuleInd");
        let rec_n = b.name_str(ind_n, "rec");
        let ty = b.expr_sort(1);
        let common = b.ctor(0, &[rec_n, 1, ty], &[]);
        let all = b.cons(ind_n, 1);
        let rules = if null_head {
            0
        } else {
            let rule = b.ctor(0, &[ind_n, 1, ty], &[]);
            b.cons(rule, 0)
        };
        let rec_val = b.ctor(0, &[common, all, 1, 1, 1, 1, rules], &[0, 0]);
        let rec_info = b.ctor(7, &[rec_val], &[]);
        assert_null_ptr_err(&b.finish_with_consts(&[(rec_n, rec_info)]), label);
    }
}

#[test]
fn malformed_invalid_ctor_tags_and_layouts() {
    // 1. Unsupported runtime object tags (245, 247, 254, 255).
    for tag in [245u8, 247, 254, 255] {
        let mut b = CompactBuilder::new(2, 1);
        b.raw_object(0, 8, 0, tag, &[]);
        let bytes = b.finish_with_consts(&[]);
        assert_format_err(&bytes, &format!("unsupported runtime tag {tag}"));
    }

    // 2. Invalid Ctor sizes: sz=0, sz=7, sz < 8 + other*8, sz > remaining.
    for (sz, other, label) in [
        (0u16, 0u8, "ctor sz=0"),
        (7, 0, "ctor sz=7"),
        (8, 1, "ctor sz < 8 + 8*other"),
        (4096, 0, "ctor sz > remaining"),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        b.raw_object(0, sz, other, 0, &[0; 8]);
        assert_format_err(&b.bytes, label);
    }

    // 3. Invalid Array (sz != 1, cap != len, overflow len) & ScalarArray (other == 0).
    {
        let mut b = CompactBuilder::new(2, 1);
        b.raw_object(0, 2, 0, 246, &[0; 16]); // sz != 1
        assert_format_err(&b.bytes, "array sz != 1");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let mut body = Vec::new();
        body.extend(0u64.to_le_bytes());
        body.extend(1u64.to_le_bytes()); // cap != len
        b.raw_object(0, 1, 0, 246, &body);
        assert_format_err(&b.bytes, "array cap != len");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let huge = (usize::MAX / 8 + 1) as u64;
        let mut body = Vec::new();
        body.extend(huge.to_le_bytes());
        body.extend(huge.to_le_bytes());
        b.raw_object(0, 1, 0, 246, &body);
        assert_format_err(&b.bytes, "array size multiplication overflow");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        b.raw_object(0, 1, 0, 248, &[0; 16]); // ScalarArray with width == 0
        assert_format_err(&b.bytes, "scalar array zero element width");
    }
    // RuntimeRef/Thunk bad sizes & non-zero reserved slot.
    for (tag, sz, extra_word, label) in [
        (244u8, 24u16, 0u64, "tag 244 wrong sz in v2"),
        (251, 16, 0, "thunk 251 wrong sz"),
        (251, 24, 1, "thunk 251 non-zero word(16)"),
        (252, 24, 1, "task 252 non-zero word(16)"),
        (253, 24, 0, "ref 253 wrong sz"),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let mut body = Vec::new();
        body.extend(1u64.to_le_bytes());
        if sz == 24 {
            body.extend(extra_word.to_le_bytes());
        }
        b.raw_object(0, sz, 0, tag, &body);
        assert_format_err(&b.bytes, label);
    }

    // 4. Invalid Name / Level / Expr / Literal / ConstantInfo tags & arities.
    for (bad_tag, fields, label) in [
        (0u8, vec![], "boxed Name tag 0"),
        (3, vec![1], "unknown Name tag 3"),
        (1, vec![1], "Name::Str wrong arity 1"),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let bad_n = b.ctor(bad_tag, &fields, &[0; 8]);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(bad_n, 1, ty, 0);
        assert_format_err(&b.finish_with_consts(&[(bad_n, ax)]), label);
    }
    for (bad_tag, fields, label) in [
        (5u8, vec![1], "Level::MVar tag 5 rejected"),
        (6, vec![1], "unknown Level tag 6"),
        (1, vec![1, 1], "Level::Succ wrong arity 2"),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadLvl");
        let bad_l = b.ctor(bad_tag, &fields, &[0; 8]);
        let ty = b.expr_sort(bad_l);
        let ax = b.axiom_info(n, 1, ty, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), label);
    }
    for (bad_tag, arity, scalars, label) in [
        (1u8, 1usize, vec![0u8; 8], "Expr::FVar tag 1 rejected"),
        (2, 1, vec![0; 8], "Expr::MVar tag 2 rejected"),
        (12, 1, vec![0; 8], "unknown Expr tag 12"),
        (5, 1, vec![0; 8], "Expr::App wrong arity 1"),
        (
            6,
            3,
            vec![0, 0, 0, 0, 0, 0, 0, 0, 4],
            "Expr::Lam invalid BinderInfo 4",
        ),
        (
            7,
            3,
            vec![0, 0, 0, 0, 0, 0, 0, 0, 99],
            "Expr::ForallE invalid BinderInfo 99",
        ),
        (
            8,
            4,
            vec![0, 0, 0, 0, 0, 0, 0, 0, 2],
            "Expr::LetE invalid non_dep bool 2",
        ),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadExpr");
        let s = b.expr_sort(1);
        let f: Vec<u64> = (0..arity)
            .map(|i| {
                if i == 0 && (6..=8).contains(&bad_tag) {
                    n
                } else {
                    s
                }
            })
            .collect();
        let bad_e = b.ctor(bad_tag, &f, &scalars);
        let ax = b.axiom_info(n, 1, bad_e, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), label);
    }
    // Invalid Literal tag (2) and wrong Literal arity (0).
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadLitTag");
        let lit = b.ctor(2, &[1], &[]);
        let e = b.ctor(9, &[lit], &[0; 8]);
        let ax = b.axiom_info(n, 1, e, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "Literal invalid tag 2");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadLitArity");
        let lit = b.ctor(0, &[], &[]);
        let e = b.ctor(9, &[lit], &[0; 8]);
        let ax = b.axiom_info(n, 1, e, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "Literal wrong arity 0");
    }
    // Invalid ConstantInfo tag (8, 200), invalid DefinitionSafety (3), invalid QuotKind (4).
    for cinfo_tag in [8u8, 200] {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadCInfo");
        let ty = b.expr_sort(1);
        let common = b.ctor(0, &[n, 1, ty], &[]);
        let val = b.ctor(0, &[common], &[0]);
        let info = b.ctor(cinfo_tag, &[val], &[]);
        assert_format_err(
            &b.finish_with_consts(&[(n, info)]),
            &format!("ConstantInfo tag {cinfo_tag}"),
        );
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadSafety");
        let ty = b.expr_sort(1);
        let common = b.ctor(0, &[n, 1, ty], &[]);
        let all = b.cons(n, 1);
        let val = b.ctor(0, &[common, ty, 3, all], &[3]); // safety=3 invalid
        let info = b.ctor(1, &[val], &[]);
        assert_format_err(
            &b.finish_with_consts(&[(n, info)]),
            "invalid DefinitionSafety 3",
        );
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadQuot");
        let ty = b.expr_sort(1);
        let common = b.ctor(0, &[n, 1, ty], &[]);
        let val = b.ctor(0, &[common], &[4]); // QuotKind=4 invalid
        let info = b.ctor(4, &[val], &[]);
        assert_format_err(&b.finish_with_consts(&[(n, info)]), "invalid QuotKind 4");
    }
}

#[test]
fn deeply_nested_objects_no_stack_overflow() {
    const DEPTH: usize = 20_000;

    // 1. Deep Name + Level + Expr (App / Lam / ForallE / LetE) chains — all iterative, 0 stack overflow.
    {
        let mut b = CompactBuilder::new(2, 1);
        let seg = b.string("n");
        let mut deep_name = 1u64;
        for _ in 0..DEPTH {
            deep_name = b.ctor(1, &[deep_name, seg], &[0; 8]);
        }
        let mut deep_lvl = 1u64;
        for _ in 0..DEPTH {
            deep_lvl = b.ctor(1, &[deep_lvl], &[0; 8]);
        }
        let ty = b.expr_sort(deep_lvl);
        let b0 = b.expr_bvar(1);
        let mut deep_expr = b0;
        for i in 0..DEPTH {
            deep_expr = match i % 4 {
                0 => b.ctor(5, &[deep_expr, b0], &[0; 8]), // App
                1 => b.ctor(6, &[1, ty, deep_expr], &[0, 0, 0, 0, 0, 0, 0, 0, 0]), // Lam
                2 => b.ctor(7, &[1, ty, deep_expr], &[0, 0, 0, 0, 0, 0, 0, 0, 1]), // ForallE
                _ => b.ctor(8, &[1, ty, b0, deep_expr], &[0, 0, 0, 0, 0, 0, 0, 0, 0]), // LetE
            };
        }
        let def = b.def_info(deep_name, 1, ty, deep_expr);
        let bytes = b.finish_with_consts(&[(deep_name, def)]);
        let mut arena = GlobalArena::new();
        let summary = load_olean_into_arena(&bytes, &mut arena).unwrap();
        assert_eq!(summary.constants, 1);
        assert_eq!(arena.num_names(), DEPTH + 1);
        assert_eq!(arena.num_levels(), DEPTH + 1);
        assert_eq!(arena.num_exprs(), DEPTH + 2);
    }

    // 2. Deep forward-edge chain (parent BEFORE child) exercising iterative DFS in Regions::push.
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "DeepForward");
        let leaf = b.expr_sort(1);
        let mut nodes = Vec::with_capacity(DEPTH);
        for _ in 0..DEPTH {
            nodes.push(b.ctor(5, &[leaf, leaf], &[0; 8]));
        }
        for i in 0..DEPTH - 1 {
            // Each node points forward to the NEXT node in the file!
            b.patch_word(nodes[i], 8, nodes[i + 1]);
        }
        let ax = b.axiom_info(n, 1, nodes[0], 0);
        let bytes = b.finish_with_consts(&[(n, ax)]);
        let mut arena = GlobalArena::new();
        let summary = load_olean_into_arena(&bytes, &mut arena).unwrap();
        assert_eq!(summary.constants, 1);
        assert_eq!(arena.num_exprs(), DEPTH + 1);

        // Closing the 20,000-deep chain into a cycle must cleanly return Err with 0 stack overflow.
        let mut cyclic = bytes;
        let last_off = (nodes[DEPTH - 1] - BASE) as usize + 8;
        cyclic[last_off..last_off + 8].copy_from_slice(&nodes[0].to_le_bytes());
        assert_format_err(&cyclic, "20,000-deep cycle");
    }

    // 3. Shared-tail list expansion DoS must hit loading budget cleanly with 0 OOM.
    {
        let mut b = CompactBuilder::new(2, 1);
        let u = b.name_str(1, "u");
        let lvl_u = b.ctor(4, &[u], &[0; 8]);
        let mut list = 1u64;
        for _ in 0..1000 {
            list = b.cons(lvl_u, list);
        }
        // Build many distinct Const nodes sharing the exact same 1000-element level list tail.
        let mut expr = b.expr_sort(1);
        for i in 0..600u64 {
            let cname = b.ctor(2, &[1, (i << 1) | 1], &[0; 8]);
            let cexpr = b.ctor(4, &[cname, list], &[0; 8]);
            expr = b.ctor(5, &[expr, cexpr], &[0; 8]);
        }
        let root_name = b.name_str(1, "ListBomb");
        let ax = b.axiom_info(root_name, 1, expr, 0);
        let bytes = b.finish_with_consts(&[(root_name, ax)]);
        assert_format_err(&bytes, "shared-tail list expansion exceeds budget");
    }
}

#[test]
fn malformed_bignat_mpz_and_valid_bignat() {
    // 1. Negative GMP MPZ in Expr::Lit(Nat).
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "NegGmp");
        let mpz = b.mpz_gmp(1, -1, None, &[42]);
        let lit = b.expr_lit_nat(mpz);
        let ax = b.axiom_info(n, 1, lit, 0);
        assert_format_err(
            &b.finish_with_consts(&[(n, ax)]),
            "negative GMP mpz in LitNat",
        );
    }
    // 2. Negative non-GMP MPZ in Expr::Lit(Nat).
    {
        let mut b = CompactBuilder::new(2, 0);
        let n = b.name_str(1, "NegNonGmp");
        let mpz = b.mpz_nongmp(1, 1, None, &[42]);
        let lit = b.expr_lit_nat(mpz);
        let ax = b.axiom_info(n, 1, lit, 0);
        assert_format_err(
            &b.finish_with_consts(&[(n, ax)]),
            "negative non-GMP mpz in LitNat",
        );
    }
    // 3. Negative MPZ in Name::Num and Expr::BVar.
    {
        let mut b = CompactBuilder::new(2, 1);
        let mpz = b.mpz_gmp(1, -1, None, &[7]);
        let n = b.ctor(2, &[1, mpz], &[0; 8]);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(n, 1, ty, 0);
        assert_format_err(
            &b.finish_with_consts(&[(n, ax)]),
            "negative mpz in Name::Num",
        );
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "NegBVar");
        let mpz = b.mpz_gmp(1, -1, None, &[1]);
        let bv = b.expr_bvar(mpz);
        let ax = b.axiom_info(n, 1, bv, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "negative mpz in BVar");
    }
    // 4. GMP alloc != abs(size), bad data_ptr, bad sz, and count == i32::MIN.
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadAlloc");
        let mpz = b.mpz_gmp(2, 1, None, &[1]); // alloc=2 != size=1
        let lit = b.expr_lit_nat(mpz);
        let ax = b.axiom_info(n, 1, lit, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "GMP alloc != abs(size)");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BadDataPtr");
        let mpz = b.mpz_gmp(1, 1, Some(BASE), &[1]); // data_ptr != addr + 24
        let lit = b.expr_lit_nat(mpz);
        let ax = b.axiom_info(n, 1, lit, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "MPZ bad data_ptr");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let addr = b.here();
        let mut body = Vec::new();
        body.extend(1u32.to_le_bytes());
        body.extend(1i32.to_le_bytes());
        body.extend((addr + 24).to_le_bytes());
        body.extend(1u64.to_le_bytes());
        body.extend(0u64.to_le_bytes());
        b.raw_object(0, 40, 0, 250, &body); // sz=40 != 24+8=32
        assert_format_err(&b.bytes, "MPZ mismatched sz");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let addr = b.here();
        let mut body = Vec::new();
        body.extend(i32::MIN.unsigned_abs().to_le_bytes());
        body.extend(i32::MIN.to_le_bytes());
        body.extend((addr + 24).to_le_bytes());
        b.raw_object(0, 24, 0, 250, &body);
        assert_format_err(&b.bytes, "MPZ i32::MIN count");
    }
    // 5. MPZ exceeding u64 in Name::Num, and MPZ exceeding u32 in BVar.
    {
        let mut b = CompactBuilder::new(2, 1);
        let mpz = b.mpz_gmp(2, 2, None, &[0, 1]); // 2^64 > u64::MAX
        let n = b.ctor(2, &[1, mpz], &[0; 8]);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(n, 1, ty, 0);
        assert_format_err(
            &b.finish_with_consts(&[(n, ax)]),
            "MPZ > u64::MAX in Name::Num",
        );
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, "BigBVar");
        let mpz = b.mpz_gmp(1, 1, None, &[1u64 << 32]); // 2^32 > u32::MAX
        let bv = b.expr_bvar(mpz);
        let ax = b.axiom_info(n, 1, bv, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), "MPZ > u32::MAX in BVar");
    }

    // 6. Valid large BigNat (> u64::MAX) in GMP and non-GMP formats + u64-range MPZ (2^63 + 5).
    let expected_big = (BigUint::from(1u64) << 100u32) + 7u64;
    let expected_u64 = (1u64 << 63) + 5;
    // GMP (flags = 1, 64-bit limbs): 2^100 + 7 = limb0: 7, limb1: 1 << 36.
    {
        let mut b = CompactBuilder::new(2, 1);
        let n_big = b.name_str(1, "BigGmp");
        let n_u64 = b.name_str(1, "U64Gmp");
        let mpz_big = b.mpz_gmp(2, 2, None, &[7, 1u64 << 36]);
        let mpz_u64 = b.mpz_gmp(1, 1, None, &[expected_u64]);
        let e_big = b.expr_lit_nat(mpz_big);
        let e_u64 = b.expr_lit_nat(mpz_u64);
        let ax1 = b.axiom_info(n_big, 1, e_big, 0);
        let ax2 = b.axiom_info(n_u64, 1, e_u64, 0);
        let mut arena = GlobalArena::new();
        load_olean_into_arena(
            &b.finish_with_consts(&[(n_big, ax1), (n_u64, ax2)]),
            &mut arena,
        )
        .unwrap();
        let Decl::Axiom { ty: ty1, .. } = arena.get_decl(sieve::types::DeclId(0)) else {
            panic!("expected axiom 0");
        };
        let Decl::Axiom { ty: ty2, .. } = arena.get_decl(sieve::types::DeclId(1)) else {
            panic!("expected axiom 1");
        };
        assert_eq!(arena.get_lit_bignat(*ty1), Some(&expected_big));
        assert_eq!(arena.get_lit_nat_u64(*ty2), Some(expected_u64));
    }
    // Non-GMP (flags = 0, 32-bit limbs): 2^100 + 7 = [7, 0, 0, 1 << 4].
    {
        let mut b = CompactBuilder::new(2, 0);
        let n_big = b.name_str(1, "BigNonGmp");
        let mpz_big = b.mpz_nongmp(0, 4, None, &[7, 0, 0, 1u32 << 4]);
        let e_big = b.expr_lit_nat(mpz_big);
        let ax = b.axiom_info(n_big, 1, e_big, 0);
        let mut arena = GlobalArena::new();
        load_olean_into_arena(&b.finish_with_consts(&[(n_big, ax)]), &mut arena).unwrap();
        let Decl::Axiom { ty, .. } = arena.get_decl(sieve::types::DeclId(0)) else {
            panic!("expected axiom");
        };
        assert_eq!(arena.get_lit_bignat(*ty), Some(&expected_big));
    }
}

#[test]
fn malformed_invalid_utf8_and_string_layouts() {
    // 1. Missing NUL terminator & zero-length string payload.
    for (raw, utf8_len, label) in [
        (&b"ab"[..], 2u64, "missing NUL terminator"),
        (&b""[..], 0, "empty raw string payload (n=0)"),
        (&[0xff, 0][..], 1, "invalid UTF-8 0xff"),
        (&[0x80, 0][..], 1, "stray continuation byte 0x80"),
        (&[0xc3, 0][..], 1, "truncated 2-byte UTF-8"),
        (&[0xc3, 0x28, 0][..], 2, "invalid 2-byte continuation"),
        (&[0xc0, 0xaf, 0][..], 1, "overlong UTF-8 encoding"),
        (&[0xed, 0xa0, 0x80, 0][..], 1, "UTF-16 surrogate in UTF-8"),
        (&[0xf4, 0x90, 0x80, 0x80, 0][..], 1, "codepoint > U+10FFFF"),
        (&b"abc\0"[..], 2, "ASCII utf8_len too small"),
        (&b"abc\0"[..], 4, "ASCII utf8_len too large"),
        (
            &[0xc3, 0xa9, 0][..],
            2,
            "multi-byte utf8_len equals byte len",
        ),
        (&[0xc3, 0xa9, 0][..], 0, "multi-byte utf8_len zero"),
    ] {
        let mut b = CompactBuilder::new(2, 1);
        let s = b.raw_string(raw, utf8_len);
        let n = b.ctor(1, &[1, s], &[0; 8]);
        let ty = b.expr_sort(1);
        let ax = b.axiom_info(n, 1, ty, 0);
        assert_format_err(&b.finish_with_consts(&[(n, ax)]), label);
    }

    // 2. Invalid string container header (sz != 1, cap != size).
    {
        let mut b = CompactBuilder::new(2, 1);
        let mut body = Vec::new();
        body.extend(2u64.to_le_bytes());
        body.extend(2u64.to_le_bytes());
        body.extend(1u64.to_le_bytes());
        body.extend(b"a\0");
        b.raw_object(0, 2, 0, 249, &body); // sz != 1
        assert_format_err(&b.bytes, "string sz != 1");
    }
    {
        let mut b = CompactBuilder::new(2, 1);
        let mut body = Vec::new();
        body.extend(2u64.to_le_bytes());
        body.extend(3u64.to_le_bytes()); // cap != len
        body.extend(1u64.to_le_bytes());
        body.extend(b"a\0");
        b.raw_object(0, 1, 0, 249, &body);
        assert_format_err(&b.bytes, "string cap != len");
    }

    // 3. Valid multi-byte UTF-8 string in both Name::Str and Expr::Lit(Str) succeeds cleanly.
    {
        let sample = "αβγé🦀";
        let mut b = CompactBuilder::new(2, 1);
        let n = b.name_str(1, sample);
        let s = b.string(sample);
        let lit = b.expr_lit_str(s);
        let ax = b.axiom_info(n, 1, lit, 0);
        let mut arena = GlobalArena::new();
        load_olean_into_arena(&b.finish_with_consts(&[(n, ax)]), &mut arena).unwrap();
        let Decl::Axiom { name, ty, .. } = arena.get_decl(sieve::types::DeclId(0)) else {
            panic!("expected axiom");
        };
        assert!(matches!(arena.get_name(*name), NameRef::Str { s, .. } if s == sample));
        assert_eq!(arena.get_expr(*ty).tag, ExprTag::LitStr);
        assert_eq!(arena.get_lit_str(*ty), sample);
    }
}

#[test]
fn issue249_olean_v3_closure_header_explicitly_rejected_in_parser_and_loader() {
    use sieve::parse::olean_loader::{load_module_closure, LoadOptions, OleanSearchPath};

    // Craft a full-sized v2 fixture and flip format_version byte to `3` (`b"olean\x03"`).
    let (mut v3_bytes, _) = fixture(2);
    v3_bytes[5] = 3;

    // 1. Direct compact-region parser (`parse_olean_bytes` / `load_olean_into_arena`) must
    //    explicitly reject `b"olean\x03"` with `olean_format` mentioning v3 / closure relocation.
    let err_parse = parse_olean_bytes(&v3_bytes).expect_err("olean v3 must be rejected");
    assert_eq!(err_parse.code, "olean_format", "err={err_parse:?}");
    assert!(
        err_parse.detail.contains("v3") || err_parse.detail.contains("closure"),
        "expected explicit olean v3 diagnostic, got: {}",
        err_parse.detail
    );

    let mut arena = GlobalArena::new();
    let err_load = load_olean_into_arena(&v3_bytes, &mut arena)
        .expect_err("load_olean_into_arena must reject olean v3");
    assert_eq!(err_load.code, "olean_format", "err={err_load:?}");
    assert!(
        err_load.detail.contains("v3") || err_load.detail.contains("closure"),
        "expected explicit olean v3 diagnostic, got: {}",
        err_load.detail
    );

    // 2. Module discovery loader (`load_module_closure`) must ALSO explicitly reject `b"olean\x03"`
    //    at header discovery time with `olean_format`.
    let tmp = std::env::temp_dir().join(format!("flk_issue249_olean_v3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    std::fs::write(tmp.join("V3Mod.olean"), &v3_bytes).expect("write V3Mod.olean");
    let search = OleanSearchPath::new([&tmp]);
    let err_loader = load_module_closure(&search, &["V3Mod"], LoadOptions::default())
        .expect_err("load_module_closure must reject olean v3");
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(err_loader.code, "olean_format", "err={err_loader:?}");
    assert!(
        err_loader.detail.contains("v3") || err_loader.detail.contains("closure"),
        "expected explicit olean v3 diagnostic from loader, got: {}",
        err_loader.detail
    );
}

#[cfg(unix)]
#[test]
fn issue249_kproof_rejects_leaf_symlink_via_o_nofollow() {
    use sieve::parse::kproof::load_kproof_file;

    let tmp = std::env::temp_dir().join(format!(
        "flk_issue249_kproof_symlink_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let target = tmp.join("real.kproof");
    let link = tmp.join("alias.kproof");
    std::fs::write(&target, b"KPRF\x01").expect("write target");
    std::os::unix::fs::symlink(&target, &link).expect("create symlink");

    let mut arena = GlobalArena::new();
    let err = load_kproof_file(&link, &mut arena)
        .expect_err("load_kproof_file must reject leaf symlinks via O_NOFOLLOW");
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(err.code, "kproof_io", "expected kproof_io, got {err:?}");
}

#[test]
fn issue249_bounded_ndjson_file_reader_enforces_size_limit_and_regular_file() {
    use sieve::parse::ndjson::{parse_ndjson_file_bounded, read_ndjson_file_bounded};
    use sieve::parse::olean_loader::DEFAULT_MAX_NDJSON_FILE_BYTES;

    const {
        assert!(
            DEFAULT_MAX_NDJSON_FILE_BYTES >= 16 * 1024 * 1024 * 1024,
            "DEFAULT_MAX_NDJSON_FILE_BYTES must cover cslib/mathlib corpora"
        );
    }

    let tmp = std::env::temp_dir().join(format!(
        "flk_issue249_ndjson_bounded_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    // 1. Directory must be rejected as NDJSON_IO (not a regular file).
    let err_dir = read_ndjson_file_bounded(&tmp, 1024).expect_err("dir must be rejected");
    assert_eq!(err_dir.code, "NDJSON_IO", "got {err_dir:?}");
    let err_dir_stream =
        parse_ndjson_file_bounded(&tmp, 1024, false).expect_err("dir must be rejected");
    assert_eq!(err_dir_stream.code, "NDJSON_IO", "got {err_dir_stream:?}");

    // 2. Oversized file must be rejected as NDJSON_LIMIT.
    let file = tmp.join("big.ndjson");
    let valid_doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
    );
    std::fs::write(&file, valid_doc).expect("write big.ndjson");
    let err_lim = read_ndjson_file_bounded(&file, 64).expect_err("oversized file must be rejected");
    assert_eq!(err_lim.code, "NDJSON_LIMIT", "got {err_lim:?}");
    let err_lim_stream =
        parse_ndjson_file_bounded(&file, 64, true).expect_err("oversized stream must be rejected");
    assert_eq!(
        err_lim_stream.code, "NDJSON_LIMIT",
        "got {err_lim_stream:?}"
    );

    // 3. Regular file within bound succeeds (both buffered and streaming).
    let len = valid_doc.len() as u64;
    let ok = read_ndjson_file_bounded(&file, len).expect("regular file within limit should read");
    assert_eq!(ok.len() as u64, len);
    let (arena_res, summary) =
        parse_ndjson_file_bounded(&file, len, true).expect("streaming parse within limit");
    assert_eq!(arena_res.expect("valid ndjson").num_decls(), 1);
    assert_eq!(summary.bytes_read, len);
    assert!(summary.has_records);
    assert_eq!(
        summary.sha256.as_deref(),
        Some(sieve::receipt::sha256_hex(valid_doc.as_bytes()).as_str())
    );

    // 4. On Unix (Issue #296): symlinks to regular NDJSON files are accepted (Arena mounts
    //    pre-cached corpora via symlinks), while symlinks to dirs, dangling symlinks, and
    //    FIFOs (direct or via symlink) remain rejected without blocking.
    #[cfg(unix)]
    {
        use sieve::io::check_file;
        use sieve::types::KernelOutcome;

        let link_file = tmp.join("alias.ndjson");
        std::os::unix::fs::symlink(&file, &link_file).expect("create file symlink");
        let ok_sym = read_ndjson_file_bounded(&link_file, 1024)
            .expect("symlink to regular ndjson file must succeed");
        assert_eq!(ok_sym, valid_doc.as_bytes());
        let (sym_arena, sym_summary) = parse_ndjson_file_bounded(&link_file, 1024, false)
            .expect("streaming parse through symlink to regular file must succeed");
        assert_eq!(sym_arena.expect("valid symlinked ndjson").num_decls(), 1);
        assert_eq!(sym_summary.bytes_read, len);
        assert!(matches!(
            check_file(link_file.to_str().expect("utf8 path")),
            KernelOutcome::Accepted
        ));

        let link_dir = tmp.join("dir_alias.ndjson");
        std::os::unix::fs::symlink(&tmp, &link_dir).expect("create dir symlink");
        let err_sym_dir = parse_ndjson_file_bounded(&link_dir, 1024, false)
            .expect_err("symlink to directory must be rejected");
        assert_eq!(err_sym_dir.code, "NDJSON_IO", "got {err_sym_dir:?}");

        let dangling = tmp.join("dangling.ndjson");
        std::os::unix::fs::symlink(tmp.join("does_not_exist.ndjson"), &dangling)
            .expect("create dangling symlink");
        let err_dangling = parse_ndjson_file_bounded(&dangling, 1024, false)
            .expect_err("dangling symlink must be rejected");
        assert_eq!(err_dangling.code, "NDJSON_IO", "got {err_dangling:?}");

        let fifo = tmp.join("pipe.ndjson");
        let mkfifo_ok = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .is_ok_and(|s| s.success());
        if mkfifo_ok {
            let err_fifo = parse_ndjson_file_bounded(&fifo, 1024, false)
                .expect_err("FIFO must be rejected without blocking");
            assert_eq!(err_fifo.code, "NDJSON_IO", "got {err_fifo:?}");

            let link_fifo = tmp.join("pipe_alias.ndjson");
            std::os::unix::fs::symlink(&fifo, &link_fifo).expect("create fifo symlink");
            let err_sym_fifo = parse_ndjson_file_bounded(&link_fifo, 1024, false)
                .expect_err("symlink to FIFO must be rejected without blocking");
            assert_eq!(err_sym_fifo.code, "NDJSON_IO", "got {err_sym_fifo:?}");
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
