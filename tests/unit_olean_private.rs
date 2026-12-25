use fast_lean_kernel::parse::{
    equiv::{compare_common_decls, inspect_common_decls},
    ndjson::parse_ndjson,
    olean_loader::{LoadOptions, OleanSearchPath},
    olean_private::load_module_closure_with_private,
};
use fast_lean_kernel::types::{expr_flags, ExprTag};
use std::{fs, path::PathBuf};
fn search() -> OleanSearchPath {
    OleanSearchPath::new([PathBuf::from(
        std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB"),
    )])
}
#[test]
#[ignore = "requires Lean 4.36.0 and ARENA_ASSETS"]
fn installed_prelude() {
    let (mut a, s) =
        load_module_closure_with_private(&search(), &["Init.Prelude"], LoadOptions::default(), 8)
            .unwrap();
    eprintln!("{s:?}");
    let path = PathBuf::from(std::env::var_os("ARENA_ASSETS").expect("set ARENA_ASSETS"))
        .join("good/init-prelude.ndjson");
    let nd = parse_ndjson(&fs::read(path).unwrap()).unwrap();
    let mut differences = Vec::new();
    let report = inspect_common_decls(&a, &nd, |e| {
        differences.push(e);
        Ok(())
    })
    .unwrap();
    eprintln!("{report:?}; {} raw differences", differences.len());
    assert_eq!(s.private_files_loaded, 1);
    assert!(s.upgraded_stubs >= 246);
    assert_eq!(report.rhs_only, 0);
    assert!(differences
        .iter()
        .all(|e| e.field == "value" && e.detail.contains("let nonDep: lhs true, rhs false")));
    assert_eq!(differences.len(), 21);
    // The default exporter explicitly clears nonDep in every let. Reproduce just
    // that projection in this final read-only comparison, after the strict audit.
    a.expr_wide.let_non_dep_bits.fill(0);
    for e in &mut a.expr_wide.overflow {
        if e.tag == ExprTag::LetE {
            e.flags &= !expr_flags::NON_DEP_LET
        }
    }
    assert_eq!(
        compare_common_decls(&a, &nd).unwrap().matched_decls,
        nd.num_decls()
    );
}
#[test]
#[ignore = "requires Lean 4.36.0"]
fn installed_init() {
    let (a, s) =
        load_module_closure_with_private(&search(), &["Init"], LoadOptions::default(), 8).unwrap();
    eprintln!(
        "modules={} private={} upgraded={} decls={} exprs={} bytes={} elapsed={:?}",
        s.modules,
        s.private_files_loaded,
        s.upgraded_stubs,
        a.num_decls(),
        a.num_exprs(),
        s.total_bytes,
        s.elapsed
    );
    assert_eq!(s.modules, 668);
    assert_eq!(s.private_files_loaded, s.modules);
    assert!(s.upgraded_stubs >= 246);
    for (i, d) in a.decls.iter().enumerate() {
        assert_eq!(a.get_decl_id(d.name()).unwrap().0 as usize, i)
    }
}

/// Generate the input with Lean 4.36.0's official exporter, redirecting stdout:
/// ```text
/// import LeanExport.Basic
/// open Lean LeanExport in
/// def main : IO Unit := do
///   initSearchPath (← findSysroot)
///   let env ← importModules #[{module := `Init.Prelude}] {}
///   dumpEnv env (some (env.constants.toList.map Prod.fst)) ["--export-mdata", "--export-unsafe"]
/// ```
#[test]
#[ignore = "requires LEAN_INIT_LIB and PRELUDE_PRIVATE_NDJSON from the full private environment"]
fn installed_prelude_lossless() {
    let path = std::env::var_os("PRELUDE_PRIVATE_NDJSON").expect("set PRELUDE_PRIVATE_NDJSON");
    let nd = parse_ndjson(&fs::read(path).unwrap()).unwrap();
    let (arena, s) =
        load_module_closure_with_private(&search(), &["Init.Prelude"], LoadOptions::default(), 8)
            .unwrap();
    let report = compare_common_decls(&arena, &nd).unwrap();
    eprintln!("{} upgrades; {report:?}", s.upgraded_stubs);
    assert_eq!(
        (report.matched_decls, report.lhs_only, report.rhs_only),
        (2352, 0, 0)
    );
    assert_eq!(report.matched_inductive_blocks, nd.inductive_blocks.len());
    assert_eq!(
        report.matched_inductive_blocks,
        arena.inductive_blocks.len()
    );
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = std::env::temp_dir().join(format!(
                "flk-private-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => panic!("{e}"),
            }
        }
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn header(version: u8, base: u64) -> Vec<u8> {
    let end = if version == 1 { 56 } else { 88 };
    let mut b = vec![0; end + 8];
    b[..5].copy_from_slice(b"olean");
    b[5] = version;
    b[end - 8..end].copy_from_slice(&base.to_le_bytes());
    b
}
fn empty(version: u8, base: u64) -> (Vec<u8>, u64) {
    let mut bytes = header(version, base);
    let prefix = bytes.len();
    let array = base + prefix as u64;
    bytes.extend([0, 0, 0, 0, 1, 0, 0, 246]);
    bytes.extend([0; 16]);
    let root = base + bytes.len() as u64;
    bytes[prefix - 8..prefix].copy_from_slice(&root.to_le_bytes());
    bytes.extend([0, 0, 0, 0, 48, 0, 5, 0]);
    for _ in 0..5 {
        bytes.extend(array.to_le_bytes())
    }
    (bytes, root)
}
#[test]
fn missing_sidecars_fall_back_for_both_formats() {
    let root = TempDir::new();
    let search = OleanSearchPath::new([&root.0]);
    for version in [1, 2] {
        let (b, _) = empty(version, 0x1000);
        fs::write(root.0.join("Empty.olean"), &b).unwrap();
        let (a, s) =
            load_module_closure_with_private(&search, &["Empty"], LoadOptions::default(), 2)
                .unwrap();
        assert_eq!(
            (s.modules, s.private_files_loaded, s.upgraded_stubs),
            (1, 0, 0)
        );
        assert_eq!(s.total_bytes, b.len() as u64);
        assert_eq!(a.num_decls(), 0);
    }
}
#[test]
fn private_can_reference_server_or_public_objects() {
    let root = TempDir::new();
    let search = OleanSearchPath::new([&root.0]);
    let (public, pub_root) = empty(2, 0x10000);
    fs::write(root.0.join("M.olean"), &public).unwrap();
    let (server, server_root) = empty(2, 0x40000);
    let mut private = header(2, 0x80000);
    let check = || load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1);
    for (root_ptr, with_server) in [(pub_root, false), (server_root, true)] {
        private[88..96].copy_from_slice(&root_ptr.to_le_bytes());
        fs::write(root.0.join("M.olean.private"), &private).unwrap();
        if with_server {
            assert_eq!(check().unwrap_err().code, "olean_format");
            fs::write(root.0.join("M.olean.server"), &server).unwrap();
        }
        assert_eq!(check().unwrap().1.private_files_loaded, 1);
    }
    private[7] = b'X';
    fs::write(root.0.join("M.olean.private"), private).unwrap();
    assert_eq!(check().unwrap_err().code, "olean_toolchain_mismatch");
}
#[cfg(unix)]
#[test]
fn rejects_sidecar_symlink_outside_module_directory() {
    let root = TempDir::new();
    let other = TempDir::new();
    fs::write(root.0.join("M.olean"), empty(2, 0x1000).0).unwrap();
    let target = other.0.join("elsewhere");
    fs::write(&target, []).unwrap();
    std::os::unix::fs::symlink(target, root.0.join("M.olean.private")).unwrap();
    let e = load_module_closure_with_private(
        &OleanSearchPath::new([&root.0]),
        &["M"],
        LoadOptions::default(),
        2,
    )
    .unwrap_err();
    assert_eq!(e.code, "olean_path_escape");
}

#[test]
fn compact_region_boundaries_are_checked_before_lowering() {
    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);
    let (public, root) = empty(2, 0x10000);
    fs::write(dir.0.join("M.olean"), &public).unwrap();
    let load = |private: &[u8]| {
        fs::write(dir.0.join("M.olean.private"), private).unwrap();
        load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 2)
    };
    let base = 0x30000u64;
    let mut private = header(2, base);
    private[88..96].copy_from_slice(&root.to_le_bytes());
    for p in [0x20000u64, root + 2, root + 8, 0x10000] {
        private[88..96].copy_from_slice(&p.to_le_bytes());
        assert_eq!(load(&private).unwrap_err().code, "olean_format");
    }
    private[88..96].copy_from_slice(&root.to_le_bytes());
    private[80..88].copy_from_slice(&0x10058u64.to_le_bytes());
    assert_eq!(load(&private).unwrap_err().code, "olean_format");
    private[80..88].copy_from_slice(&base.to_le_bytes());
    // MPZ payloads belong to their own compact object even when another
    // segment has bytes at the encoded address.
    private.extend([0, 0, 0, 0, 28, 0, 0, 250]);
    private.extend(1i32.to_le_bytes());
    private.extend(1i32.to_le_bytes());
    private.extend((base + 96 + 24).to_le_bytes());
    private.extend([0; 8]);
    assert!(load(&private).is_ok());
    assert_eq!(
        load(&private[..private.len() - 1]).unwrap_err().code,
        "olean_format"
    );
    private[112..120].copy_from_slice(&(root + 8).to_le_bytes());
    assert_eq!(load(&private).unwrap_err().code, "olean_format");
}
#[test]
#[ignore = "requires Lean 4.36.0"]
fn installed_std() {
    let (a, s) =
        load_module_closure_with_private(&search(), &["Std"], LoadOptions::default(), 8).unwrap();
    assert_eq!(
        (
            s.modules,
            s.private_files_loaded,
            s.unique_constants,
            s.upgraded_stubs
        ),
        (994, 994, 111901, 57960)
    );
    assert_eq!(a.num_exprs(), 9795968);
    eprintln!(
        "Std modules={} unique={} upgrades={} exprs={} elapsed={:?}",
        s.modules, s.unique_constants, s.upgraded_stubs, s.expr_nodes, s.elapsed
    );
}
#[test]
fn shared_region_upgrade_checks_the_declaration_signature() {
    fn ctor(bytes: &mut Vec<u8>, base: u64, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let addr = base + bytes.len() as u64;
        let size = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        bytes.extend([0, 0, 0, 0, size as u8, 0, fields.len() as u8, tag]);
        for field in fields {
            bytes.extend(field.to_le_bytes())
        }
        bytes.extend(scalars);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        addr
    }
    fn single(b: &mut Vec<u8>, base: u64, p: u64) -> u64 {
        let addr = base + b.len() as u64;
        b.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        for x in [1, 1, p] {
            b.extend(x.to_le_bytes())
        }
        addr
    }
    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);
    let (pb, fb) = (0x10000u64, 0x40000u64);
    let (mut public, root) = empty(2, pb);
    let n = ctor(&mut public, pb, 2, &[1, 3], &[0; 8]);
    let ty = ctor(&mut public, pb, 3, &[1], &[0; 8]);
    let sig = ctor(&mut public, pb, 0, &[n, 1, ty], &[]);
    let ax = ctor(&mut public, pb, 0, &[sig], &[0]);
    let ax = ctor(&mut public, pb, 0, &[ax], &[]);
    let names = single(&mut public, pb, n);
    let constants = single(&mut public, pb, ax);
    let offset = (root - pb) as usize;
    public[offset + 16..offset + 24].copy_from_slice(&names.to_le_bytes());
    public[offset + 24..offset + 32].copy_from_slice(&constants.to_le_bytes());
    fs::write(dir.0.join("M.olean"), &public).unwrap();
    for field in ["match", "type", "level_params"] {
        let (mut private, root) = empty(2, fb);
        let body = ctor(&mut private, fb, 0, &[1], &[0; 8]);
        let list = ctor(&mut private, fb, 1, &[n, 1], &[]);
        let params = if field == "level_params" { list } else { 1 };
        let sig = ctor(
            &mut private,
            fb,
            0,
            &[n, params, if field == "type" { body } else { ty }],
            &[],
        );
        let th = ctor(&mut private, fb, 0, &[sig, body, list], &[]);
        let th = ctor(&mut private, fb, 2, &[th], &[]);
        let constants = single(&mut private, fb, th);
        let offset = (root - fb) as usize;
        private[offset + 16..offset + 24].copy_from_slice(&names.to_le_bytes());
        private[offset + 24..offset + 32].copy_from_slice(&constants.to_le_bytes());
        fs::write(dir.0.join("M.olean.private"), private).unwrap();
        let result = load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 8);
        if field == "match" {
            assert_eq!(result.unwrap().1.upgraded_stubs, 1)
        } else {
            let err = result.unwrap_err();
            assert_eq!(err.code, "olean_private_conflict");
            assert!(
                err.detail.contains("M:") && err.detail.contains(field),
                "{err}"
            );
        }
    }
}

struct OleanWriter {
    base: u64,
    bytes: Vec<u8>,
}

impl OleanWriter {
    fn new(base: u64) -> Self {
        let mut bytes = vec![0; 96];
        bytes[..6].copy_from_slice(b"olean\x02");
        bytes[7..13].copy_from_slice(b"4.36.0");
        bytes[40..80].fill(b'a');
        bytes[80..88].copy_from_slice(&base.to_le_bytes());
        Self { base, bytes }
    }
    fn at(&self) -> u64 {
        self.base + self.bytes.len() as u64
    }
    fn object(&mut self, tag: u8, other: u8, size: u16, words: &[u64], tail: &[u8]) -> u64 {
        let addr = self.at();
        self.bytes.extend([0; 4]);
        self.bytes.extend(size.to_le_bytes());
        self.bytes.extend([other, tag]);
        for w in words {
            self.bytes.extend(w.to_le_bytes());
        }
        self.bytes.extend(tail);
        self.bytes.resize(self.bytes.len().next_multiple_of(8), 0);
        addr
    }
    fn ctor(&mut self, tag: u8, fields: &[u64], tail: &[u8]) -> u64 {
        self.object(
            tag,
            fields.len() as u8,
            (8 + 8 * fields.len() + tail.len()).next_multiple_of(8) as u16,
            fields,
            tail,
        )
    }
    fn array(&mut self, fields: &[u64]) -> u64 {
        let n = fields.len() as u64;
        let mut words = vec![n, n];
        words.extend(fields);
        self.object(246, 0, 1, &words, &[])
    }
    fn name(&mut self, s: &str) -> u64 {
        let mut p = 1;
        for comp in s.split('.') {
            let mut text = comp.as_bytes().to_vec();
            text.push(0);
            let n = text.len() as u64;
            let string = self.object(249, 0, 1, &[n, n, comp.chars().count() as u64], &text);
            p = self.ctor(1, &[p, string], &[0; 8]);
        }
        p
    }
    fn level_succ(&mut self, u: u64) -> u64 {
        self.ctor(1, &[u], &[0; 8])
    }
    fn expr_sort(&mut self, lvl: u64) -> u64 {
        self.ctor(3, &[lvl], &[0; 8])
    }
    fn expr_const(&mut self, name: u64) -> u64 {
        self.ctor(4, &[name, 1], &[0; 8])
    }
    fn expr_bvar(&mut self, idx: u64) -> u64 {
        self.ctor(0, &[(idx << 1) | 1], &[0; 8])
    }
    fn expr_lam(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(6, &[binder, ty, body], &[0; 9])
    }
    fn axiom_info(&mut self, name: u64, ty: u64) -> u64 {
        let common = self.ctor(0, &[name, 1, ty], &[]);
        let val = self.ctor(0, &[common], &[0]);
        self.ctor(0, &[val], &[])
    }
    fn def_info(&mut self, name: u64, ty: u64, body: u64) -> u64 {
        let common = self.ctor(0, &[name, 1, ty], &[]);
        let all = self.ctor(1, &[name, 1], &[]);
        // hints = 3 (Abbrev), safety = 1 (Safe)
        let val = self.ctor(0, &[common, body, 3, all], &[1]);
        self.ctor(1, &[val], &[])
    }
    fn thm_info(&mut self, name: u64, ty: u64, body: u64) -> u64 {
        let common = self.ctor(0, &[name, 1, ty], &[]);
        let all = self.ctor(1, &[name, 1], &[]);
        let val = self.ctor(0, &[common, body, all], &[]);
        self.ctor(2, &[val], &[])
    }
    fn finish(mut self, imports: &[&str], entries: &[(u64, u64)]) -> Vec<u8> {
        let imp_objs: Vec<_> = imports
            .iter()
            .map(|s| {
                let n = self.name(s);
                self.ctor(0, &[n], &[0, 1, 0])
            })
            .collect();
        let imports = self.array(&imp_objs);
        let names: Vec<_> = entries.iter().map(|&(n, _)| n).collect();
        let infos: Vec<_> = entries.iter().map(|&(_, c)| c).collect();
        let names = self.array(&names);
        let infos = self.array(&infos);
        let empty = self.array(&[]);
        let root = self.ctor(0, &[imports, names, infos, empty, empty], &[1]);
        self.bytes[88..96].copy_from_slice(&root.to_le_bytes());
        self.bytes
    }
}

fn write_module_file(root: &std::path::Path, module: &str, ext: &str, bytes: &[u8]) -> PathBuf {
    let mut path = root.to_owned();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension(ext);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

fn simple_module(imports: &[&str], decl_name: &str) -> Vec<u8> {
    let mut w = OleanWriter::new(0x10000);
    let n = w.name(decl_name);
    let prop = w.expr_sort(1);
    let ax = w.axiom_info(n, prop);
    w.finish(imports, &[(n, ax)])
}

#[cfg(unix)]
#[test]
fn directory_cache_still_blocks_leaf_and_subdir_symlink_escapes() {
    use fast_lean_kernel::parse::{
        olean_fast::load_module_closure_parallel, olean_loader::load_module_closure,
    };

    let root1 = TempDir::new();
    let root2 = TempDir::new();
    let outside = TempDir::new();

    // Multi-root lookup where root1 misses `Sub/` (cached Missing) and root2 serves it.
    write_module_file(&root2.0, "Sub.GoodB", "olean", &simple_module(&[], "gb"));
    write_module_file(
        &root2.0,
        "Sub.GoodC",
        "olean",
        &simple_module(&["Sub.GoodB"], "gc"),
    );
    let multi = OleanSearchPath::new([&root1.0, &root2.0]);
    let (arena, summary) =
        load_module_closure_with_private(&multi, &["Sub.GoodC"], LoadOptions::default(), 4)
            .unwrap();
    assert_eq!(summary.load_order, ["Sub.GoodB", "Sub.GoodC"]);
    assert_eq!(arena.num_decls(), 2);

    // Populate `root2/Sub/` with valid modules plus a leaf symlink escaping outside `root2`.
    let secret = write_module_file(&outside.0, "Secret", "olean", &simple_module(&[], "sec"));
    std::os::unix::fs::symlink(&secret, root2.0.join("Sub").join("EscapeLeaf.olean")).unwrap();
    write_module_file(
        &root2.0,
        "Sub.GoodA",
        "olean",
        &simple_module(&["Sub.GoodB", "Sub.EscapeLeaf"], "ga"),
    );

    let search = OleanSearchPath::new([&root2.0]);
    for err in [
        load_module_closure(&search, &["Sub.GoodA"], LoadOptions::default()).unwrap_err(),
        load_module_closure_parallel(&search, &["Sub.GoodA"], LoadOptions::default(), 4)
            .unwrap_err(),
        load_module_closure_with_private(&search, &["Sub.GoodA"], LoadOptions::default(), 4)
            .unwrap_err(),
    ] {
        assert_eq!(err.code, "olean_path_escape", "{err}");
    }

    // Escaping nested directory symlink inside an already-valid cached parent `Sub/`.
    std::os::unix::fs::symlink(&outside.0, root2.0.join("Sub").join("EscapeDir")).unwrap();
    write_module_file(
        &root2.0,
        "Sub.UseEscapeDir",
        "olean",
        &simple_module(&["Sub.GoodB", "Sub.EscapeDir.Secret"], "ued"),
    );
    for err in [
        load_module_closure(&search, &["Sub.UseEscapeDir"], LoadOptions::default()).unwrap_err(),
        load_module_closure_parallel(&search, &["Sub.UseEscapeDir"], LoadOptions::default(), 4)
            .unwrap_err(),
        load_module_closure_with_private(&search, &["Sub.UseEscapeDir"], LoadOptions::default(), 4)
            .unwrap_err(),
    ] {
        assert_eq!(err.code, "olean_path_escape", "{err}");
    }

    // Escaping `.olean.private` sidecar inside an already-cached valid parent directory.
    let outside_priv = outside.0.join("evil.olean.private");
    fs::write(&outside_priv, empty(2, 0x40000).0).unwrap();
    std::os::unix::fs::symlink(
        &outside_priv,
        root2.0.join("Sub").join("GoodC.olean.private"),
    )
    .unwrap();
    let err = load_module_closure_with_private(&search, &["Sub.GoodC"], LoadOptions::default(), 4)
        .unwrap_err();
    assert_eq!(err.code, "olean_path_escape", "{err}");
}

#[test]
fn parallel_range_merge_is_deterministic_and_preserves_reexport_semantics() {
    use fast_lean_kernel::parse::{
        olean_fast::load_module_closure_parallel, olean_loader::load_module_closure,
    };

    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);

    // M0 defines Prop predicate `P : Prop` and non-Prop type `T : Type` (`Sort 1`).
    {
        let mut w = OleanWriter::new(0x10000);
        let p = w.name("P");
        let t = w.name("T");
        let prop = w.expr_sort(1);
        let l1 = w.level_succ(1);
        let type0 = w.expr_sort(l1);
        let ax_p = w.axiom_info(p, prop);
        let ax_t = w.axiom_info(t, type0);
        let bytes = w.finish(&[], &[(p, ax_p), (t, ax_t)]);
        write_module_file(&dir.0, "Pkg.M0", "olean", &bytes);
    }

    // Build a 24-module chain Pkg.M1 .. Pkg.M23 across multiple chunks/sub-ranges:
    // - M8, M12, M16 re-export identical `Axiom h_prop : P` (deferred isPropCheap check!)
    // - M6 declares `Axiom h_upg : P`, M14 upgrades it to `Theorem h_upg : P`
    // - Even modules include `.olean.private` upgrading a stub definition + adding a private decl
    let n_mods = 24usize;
    for i in 1..n_mods {
        let prev = format!("Pkg.M{}", i - 1);
        let name = format!("Pkg.M{i}");
        let mut w = OleanWriter::new(0x10000);
        let mut entries = Vec::new();
        let own = w.name(&format!("d_{i}"));
        let prop = w.expr_sort(1);
        let own_ax = w.axiom_info(own, prop);
        entries.push((own, own_ax));

        let p_name = w.name("P");
        let p_const = w.expr_const(p_name);
        if matches!(i, 8 | 12 | 16) {
            let h = w.name("h_prop");
            let ax = w.axiom_info(h, p_const);
            entries.push((h, ax));
        }
        if i == 6 {
            let h = w.name("h_upg");
            let ax = w.axiom_info(h, p_const);
            entries.push((h, ax));
        }
        if i == 14 {
            let h = w.name("h_upg");
            let b0 = w.expr_bvar(0);
            let th = w.thm_info(h, p_const, b0);
            entries.push((h, th));
        }
        let pub_bytes = w.finish(&[prev.as_str()], &entries);
        write_module_file(&dir.0, &name, "olean", &pub_bytes);

        if i % 2 == 0 {
            let mut pw = OleanWriter::new(0x40000);
            let own_p = pw.name(&format!("d_{i}"));
            let prop_p = pw.expr_sort(1);
            let b0 = pw.expr_bvar(0);
            let x = pw.name("x");
            let body = pw.expr_lam(x, prop_p, b0);
            let own_def = pw.def_info(own_p, prop_p, body);
            let priv_only = pw.name(&format!("priv_{i}"));
            let priv_def = pw.def_info(priv_only, prop_p, body);
            let mut pentries = vec![(own_p, own_def), (priv_only, priv_def)];
            let p_name_p = pw.name("P");
            let p_const_p = pw.expr_const(p_name_p);
            if matches!(i, 8 | 12 | 16) {
                let h = pw.name("h_prop");
                let ax = pw.axiom_info(h, p_const_p);
                pentries.push((h, ax));
            }
            if i == 6 {
                let h = pw.name("h_upg");
                let ax = pw.axiom_info(h, p_const_p);
                pentries.push((h, ax));
            }
            if i == 14 {
                let h = pw.name("h_upg");
                let b0_p = pw.expr_bvar(0);
                let th = pw.thm_info(h, p_const_p, b0_p);
                pentries.push((h, th));
            }
            let priv_bytes = pw.finish(&[prev.as_str()], &pentries);
            write_module_file(&dir.0, &name, "olean.private", &priv_bytes);
        }
    }

    let entry = format!("Pkg.M{}", n_mods - 1);
    let (base_arena, base_sum) =
        load_module_closure_with_private(&search, &[entry.as_str()], LoadOptions::default(), 1)
            .unwrap();
    assert_eq!(base_sum.modules, n_mods);
    assert_eq!(base_sum.private_files_loaded, 11);
    assert_eq!(base_sum.upgraded_stubs, 11);

    let upg_id = base_arena
        .get_decl_id(base_arena.lookup_name_path(&["h_upg"]).unwrap())
        .unwrap();
    assert!(matches!(
        base_arena.get_decl(upg_id),
        fast_lean_kernel::types::Decl::Theorem { .. }
    ));

    for threads in [2, 4, 8] {
        let (arena, sum) = load_module_closure_with_private(
            &search,
            &[entry.as_str()],
            LoadOptions::default(),
            threads,
        )
        .unwrap();
        assert_eq!(sum.load_order, base_sum.load_order);
        assert_eq!(
            (
                sum.modules,
                sum.constants,
                sum.unique_constants,
                sum.upgraded_stubs,
                sum.private_files_loaded,
                sum.total_bytes
            ),
            (
                base_sum.modules,
                base_sum.constants,
                base_sum.unique_constants,
                base_sum.upgraded_stubs,
                base_sum.private_files_loaded,
                base_sum.total_bytes
            )
        );
        assert_eq!(arena.names, base_arena.names);
        assert_eq!(arena.levels, base_arena.levels);
        assert_eq!(arena.expr_packed, base_arena.expr_packed);
        assert_eq!(arena.expr_wide, base_arena.expr_wide);
        assert_eq!(arena.cold_binders, base_arena.cold_binders);
        assert_eq!(arena.cold_levels, base_arena.cold_levels);
        assert_eq!(arena.decl_by_name, base_arena.decl_by_name);
        assert_eq!(arena.inductive_blocks, base_arena.inductive_blocks);
        let report = compare_common_decls(&base_arena, &arena).unwrap();
        assert_eq!((report.lhs_only, report.rhs_only), (0, 0));
        assert_eq!(report.matched_decls, base_arena.num_decls());
    }

    // Verify public parallel loader also matches serial bit-for-bit on the same 24-module chain.
    let (pub_serial, pub_s_sum) =
        load_module_closure(&search, &[entry.as_str()], LoadOptions::default()).unwrap();
    for threads in [1, 4, 8] {
        let (pub_par, pub_p_sum) = load_module_closure_parallel(
            &search,
            &[entry.as_str()],
            LoadOptions::default(),
            threads,
        )
        .unwrap();
        assert_eq!(pub_p_sum.load_order, pub_s_sum.load_order);
        assert_eq!(pub_par.names, pub_serial.names);
        assert_eq!(pub_par.levels, pub_serial.levels);
        assert_eq!(pub_par.expr_packed, pub_serial.expr_packed);
        assert_eq!(pub_par.expr_wide, pub_serial.expr_wide);
        assert_eq!(pub_par.decl_by_name, pub_serial.decl_by_name);
    }

    // Negative test 1: deferred non-Prop Axiom duplicate in later non-prefix modules must fail
    // with the exact same error code and module attribution across all thread counts.
    {
        let mut w = OleanWriter::new(0x10000);
        let t = w.name("T");
        let t_const = w.expr_const(t);
        let bad = w.name("bad_nonprop");
        let ax = w.axiom_info(bad, t_const);
        let b10 = w.finish(&["Pkg.M9"], &[(bad, ax)]);
        write_module_file(&dir.0, "Pkg.Bad10", "olean", &b10);

        let mut w2 = OleanWriter::new(0x10000);
        let t2 = w2.name("T");
        let t_const2 = w2.expr_const(t2);
        let bad2 = w2.name("bad_nonprop");
        let ax2 = w2.axiom_info(bad2, t_const2);
        let b15 = w2.finish(&["Pkg.Bad10"], &[(bad2, ax2)]);
        write_module_file(&dir.0, "Pkg.Bad15", "olean", &b15);

        let serial_err =
            load_module_closure_with_private(&search, &["Pkg.Bad15"], LoadOptions::default(), 1)
                .unwrap_err();
        assert_eq!(serial_err.code, "olean_duplicate_constant");
        assert!(serial_err.detail.contains("Pkg.Bad15"), "{serial_err}");
        for threads in [2, 4, 8] {
            let par_err = load_module_closure_with_private(
                &search,
                &["Pkg.Bad15"],
                LoadOptions::default(),
                threads,
            )
            .unwrap_err();
            assert_eq!(
                (par_err.code, par_err.detail),
                (serial_err.code, serial_err.detail.clone())
            );
        }
    }

    // Negative test 2: Axiom (early) + Axiom (later) + Theorem (even later) on a non-Prop type `T`
    // must still be rejected at the second Axiom rather than silently upgraded by the later Theorem.
    {
        let mut w1 = OleanWriter::new(0x10000);
        let t1 = w1.name("T");
        let t_const1 = w1.expr_const(t1);
        let trap1 = w1.name("trap_nonprop");
        let ax1 = w1.axiom_info(trap1, t_const1);
        write_module_file(
            &dir.0,
            "Pkg.TrapA",
            "olean",
            &w1.finish(&["Pkg.M0"], &[(trap1, ax1)]),
        );
        let mut prev = "Pkg.TrapA".to_string();
        for k in 0..8 {
            let cur = format!("Pkg.Pad{k}");
            write_module_file(
                &dir.0,
                &cur,
                "olean",
                &simple_module(&[prev.as_str()], &format!("pad_{k}")),
            );
            prev = cur;
        }
        let mut w2 = OleanWriter::new(0x10000);
        let t2 = w2.name("T");
        let t_const2 = w2.expr_const(t2);
        let trap2 = w2.name("trap_nonprop");
        let ax2 = w2.axiom_info(trap2, t_const2);
        write_module_file(
            &dir.0,
            "Pkg.TrapB",
            "olean",
            &w2.finish(&[prev.as_str()], &[(trap2, ax2)]),
        );
        let mut w3 = OleanWriter::new(0x10000);
        let t3 = w3.name("T");
        let t_const3 = w3.expr_const(t3);
        let trap3 = w3.name("trap_nonprop");
        let b0 = w3.expr_bvar(0);
        let th3 = w3.thm_info(trap3, t_const3, b0);
        write_module_file(
            &dir.0,
            "Pkg.TrapC",
            "olean",
            &w3.finish(&["Pkg.TrapB"], &[(trap3, th3)]),
        );

        let serial_err =
            load_module_closure_with_private(&search, &["Pkg.TrapC"], LoadOptions::default(), 1)
                .unwrap_err();
        assert_eq!(serial_err.code, "olean_duplicate_constant");
        assert!(serial_err.detail.contains("Pkg.TrapB"), "{serial_err}");
        for threads in [2, 4, 8] {
            let par_err = load_module_closure_with_private(
                &search,
                &["Pkg.TrapC"],
                LoadOptions::default(),
                threads,
            )
            .unwrap_err();
            assert_eq!(
                (par_err.code, par_err.detail),
                (serial_err.code, serial_err.detail.clone())
            );
        }
    }
}

#[test]
fn issue235_private_import_with_cross_region_pointers_to_public_and_server() {
    use fast_lean_kernel::kernel::decl::{
        check_arena_with_config, CheckConfig, StreamingOleanSession,
    };
    use fast_lean_kernel::kernel::CheckPolicy;
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_two_phase_hooks, LazyLoadOptions, LazyWaveStage,
    };
    use fast_lean_kernel::types::{Decl, KernelOutcome};

    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);

    // PubDep: `axiom PubDep.P : Prop`
    write_module_file(&dir.0, "PubDep", "olean", &simple_module(&[], "PubDep.P"));
    // PrivDep: `axiom PrivDep.Q : Prop` (imported ONLY via `private import`!)
    write_module_file(&dir.0, "PrivDep", "olean", &simple_module(&[], "PrivDep.Q"));

    // Main.olean (public): imports ["PubDep"], declares stub `axiom Main.thm : PubDep.P -> PubDep.P`.
    let (pub_bytes, n_thm_pub, ty_imp_pub, ax_thm_pub, n_pub_p_pub) = {
        let mut w = OleanWriter::new(0x10000);
        let n_p = w.name("PubDep.P");
        let e_p = w.expr_const(n_p);
        let n_x = w.name("x");
        let ty_imp = w.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let n_thm = w.name("Main.thm");
        let ax_thm = w.axiom_info(n_thm, ty_imp);
        let bytes = w.finish(&["PubDep"], &[(n_thm, ax_thm)]);
        (bytes, n_thm, ty_imp, ax_thm, n_p)
    };
    write_module_file(&dir.0, "Main", "olean", &pub_bytes);

    // Main.olean.server (0x20000): shares `Main.thm` stub pointer from public AND hosts
    // the proof term `fun (x : PubDep.P) => x` that `.olean.private` points directly into!
    let (srv_bytes, proof_in_srv) = {
        let mut w = OleanWriter::new(0x20000);
        let e_p = w.expr_const(n_pub_p_pub);
        let n_x = w.name("x");
        let b0 = w.expr_bvar(0);
        let proof = w.expr_lam(n_x, e_p, b0);
        let bytes = w.finish(&["PubDep"], &[(n_thm_pub, ax_thm_pub)]);
        (bytes, proof)
    };
    write_module_file(&dir.0, "Main", "olean.server", &srv_bytes);

    // Main.olean.private (0x40000): imports ["PubDep", "PrivDep"] (DIFFERENT import list!),
    // upgrades `Main.thm` to a Theorem whose name & type pointers point into `Main.olean`
    // (`0x10000`) and whose proof value pointer points into `Main.olean.server` (`0x20000`),
    // plus adds a private axiom referencing `PrivDep.Q`.
    let priv_bytes = {
        let mut w = OleanWriter::new(0x40000);
        let thm = w.thm_info(n_thm_pub, ty_imp_pub, proof_in_srv);
        let n_q = w.name("PrivDep.Q");
        let e_q = w.expr_const(n_q);
        let n_priv = w.name("Main.priv_uses_q");
        let ax_priv = w.axiom_info(n_priv, e_q);
        w.finish(
            &["PubDep", "PrivDep"],
            &[(n_thm_pub, thm), (n_priv, ax_priv)],
        )
    };
    write_module_file(&dir.0, "Main", "olean.private", &priv_bytes);

    // Eager loader (1T and 4T) MUST decode via multi-region fallback and NOT crash on cross-region ptrs!
    for threads in [1usize, 4] {
        let (arena, sum) =
            load_module_closure_with_private(&search, &["Main"], LoadOptions::default(), threads)
                .unwrap_or_else(|e| panic!("eager threads={threads} failed: {e}"));
        assert_eq!(sum.load_order, ["PubDep", "PrivDep", "Main"]);
        assert_eq!(sum.upgraded_stubs, 1);
        let thm_id = arena
            .get_decl_id(arena.lookup_name_path(&["Main", "thm"]).unwrap())
            .unwrap();
        assert!(matches!(arena.get_decl(thm_id), Decl::Theorem { .. }));
        let (out, _) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "threads={threads} out={out:?}"
        );
    }

    // Lazy streaming loader MUST also decode cleanly via multi-region fallback!
    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1,
        include_private: true,
        prefetch_next_wave: false,
    };
    let mut session = StreamingOleanSession::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    let (_, lazy_sum) =
        load_closure_lazy_with_two_phase_hooks(&search, &["Main"], &opts, 2, |a, stage| {
            let out = match stage {
                LazyWaveStage::Durable(d) => session.verify_wave_durable(a, d.wave_decl_start),
                LazyWaveStage::Theorems(t) => session.verify_wave_theorems_with_extras(
                    a,
                    t.wave_decl_start,
                    t.materialized_theorem_slots,
                    t.extra_theorems,
                ),
            };
            assert!(matches!(out, KernelOutcome::Accepted), "lazy out={out:?}");
            Ok(())
        })
        .expect("lazy private-import with cross-region pointers must succeed");
    assert_eq!(lazy_sum.modules, 3);
    assert_eq!(lazy_sum.theorems_verified_and_stripped, 1);
}

#[test]
fn issue235_server_sidecar_cannot_silently_hide_constants_or_imports() {
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_two_phase_hooks, LazyLoadOptions,
    };

    // Case A: `.olean.server` carries an extra constant missing from `.olean.private` -> MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        let (pub_bytes, n_a, ax_a) = {
            let mut w = OleanWriter::new(0x10000);
            let n = w.name("M.pub_ax");
            let prop = w.expr_sort(1);
            let ax = w.axiom_info(n, prop);
            (w.finish(&[], &[(n, ax)]), n, ax)
        };
        let srv_bytes = {
            let mut w = OleanWriter::new(0x20000);
            let n_hidden = w.name("M.server_hidden");
            let prop = w.expr_sort(1);
            let ax_hidden = w.axiom_info(n_hidden, prop);
            w.finish(&[], &[(n_a, ax_a), (n_hidden, ax_hidden)])
        };
        let priv_bytes = {
            let w = OleanWriter::new(0x40000);
            w.finish(&[], &[(n_a, ax_a)])
        };
        write_module_file(&dir.0, "M", "olean", &pub_bytes);
        write_module_file(&dir.0, "M", "olean.server", &srv_bytes);
        write_module_file(&dir.0, "M", "olean.private", &priv_bytes);

        let err = load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1)
            .expect_err("server-only constant omitted from private must be rejected");
        assert!(
            err.code == "olean_server_conflict" || err.code == "olean_format",
            "unexpected err: {err}"
        );
    }

    // Case B: `.olean.server` carries an extra import missing from `.olean.private` -> MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "SrvDep", "olean", &simple_module(&[], "SrvDep.A"));
        let (pub_bytes, n_a, ax_a) = {
            let mut w = OleanWriter::new(0x10000);
            let n = w.name("M.pub_ax");
            let prop = w.expr_sort(1);
            let ax = w.axiom_info(n, prop);
            (w.finish(&[], &[(n, ax)]), n, ax)
        };
        let srv_bytes = {
            let w = OleanWriter::new(0x20000);
            w.finish(&["SrvDep"], &[(n_a, ax_a)])
        };
        let priv_bytes = {
            let w = OleanWriter::new(0x40000);
            w.finish(&[], &[(n_a, ax_a)])
        };
        write_module_file(&dir.0, "M", "olean", &pub_bytes);
        write_module_file(&dir.0, "M", "olean.server", &srv_bytes);
        write_module_file(&dir.0, "M", "olean.private", &priv_bytes);

        let err = load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1)
            .expect_err("server-only import omitted from private must be rejected");
        assert!(
            err.code == "olean_server_conflict" || err.code == "olean_format",
            "unexpected err: {err}"
        );
    }

    // Case C: `.olean.server` present WITHOUT `.olean.private` MUST load server declarations & imports!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "SrvDep", "olean", &simple_module(&[], "SrvDep.A"));
        let (pub_bytes, n_a, ax_a) = {
            let mut w = OleanWriter::new(0x10000);
            let n = w.name("M.pub_ax");
            let prop = w.expr_sort(1);
            let ax = w.axiom_info(n, prop);
            (w.finish(&[], &[(n, ax)]), n, ax)
        };
        let srv_bytes = {
            let mut w = OleanWriter::new(0x20000);
            let n_srv = w.name("M.server_decl");
            let prop = w.expr_sort(1);
            let ax_srv = w.axiom_info(n_srv, prop);
            w.finish(&["SrvDep"], &[(n_a, ax_a), (n_srv, ax_srv)])
        };
        write_module_file(&dir.0, "M", "olean", &pub_bytes);
        write_module_file(&dir.0, "M", "olean.server", &srv_bytes);

        let (arena, sum) =
            load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1)
                .expect("server without private should load cleanly");
        assert_eq!(sum.load_order, ["SrvDep", "M"]);
        assert!(
            arena
                .lookup_name_path(&["M", "server_decl"])
                .and_then(|n| arena.get_decl_id(n))
                .is_some(),
            "M.server_decl from .olean.server must not be silently dropped"
        );

        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1,
            include_private: true,
            prefetch_next_wave: false,
        };
        let (lazy_arena, lazy_sum) =
            load_closure_lazy_with_two_phase_hooks(&search, &["M"], &opts, 1, |_, _| Ok(()))
                .expect("lazy server without private should load cleanly");
        assert_eq!(lazy_sum.modules, 2);
        assert!(
            lazy_arena
                .lookup_name_path(&["M", "server_decl"])
                .and_then(|n| lazy_arena.get_decl_id(n))
                .is_some(),
            "lazy loader must not silently drop M.server_decl"
        );
    }
}

#[test]
fn issue269_lazy_demoted_theorem_all_preserved_and_same_wave_axiom_stubs_order_independent() {
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_hook, load_closure_lazy_with_two_phase_hooks, LazyLoadOptions,
    };

    fn thm_with_all(w: &mut OleanWriter, name_ptr: u64, ty: u64, val: u64, all: &[u64]) -> u64 {
        let mut all_list = 1u64;
        for &n in all.iter().rev() {
            all_list = w.ctor(1, &[n, all_list], &[]);
        }
        let common = w.ctor(0, &[name_ptr, 1, ty], &[]);
        let th = w.ctor(0, &[common, val, all_list], &[]);
        w.ctor(2, &[th], &[])
    }

    // 1. Cross-wave duplicate theorem with mismatched `all` (`[T, Extra]` vs `[T]`) MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "Base", "olean", &simple_module(&[], "Base.P"));

        let mod_a = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("Base.P");
            let e_p = w.expr_const(n_p);
            let n_x = w.name("x");
            let ty = w.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
            let b0 = w.expr_bvar(0);
            let val = w.expr_lam(n_x, e_p, b0);
            let n_t = w.name("DupAll.T");
            let n_extra = w.name("DupAll.Extra");
            let th = thm_with_all(&mut w, n_t, ty, val, &[n_t, n_extra]);
            w.finish(&["Base"], &[(n_t, th)])
        };
        let mod_b = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("Base.P");
            let e_p = w.expr_const(n_p);
            let n_x = w.name("x");
            let ty = w.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
            let b0 = w.expr_bvar(0);
            let val = w.expr_lam(n_x, e_p, b0);
            let n_t = w.name("DupAll.T");
            let th = thm_with_all(&mut w, n_t, ty, val, &[n_t]);
            w.finish(&["ModA"], &[(n_t, th)])
        };
        write_module_file(&dir.0, "ModA", "olean", &mod_a);
        write_module_file(&dir.0, "ModB", "olean", &mod_b);

        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1, // separate waves
            include_private: false,
            prefetch_next_wave: false,
        };
        let err1 = load_closure_lazy_with_hook(&search, &["ModB"], &opts, 1, |_, _| Ok(()))
            .expect_err("cross-wave theorem with mismatched `all` must be rejected");
        assert_eq!(err1.code, "olean_duplicate_constant", "{err1:?}");
        let err2 =
            load_closure_lazy_with_two_phase_hooks(&search, &["ModB"], &opts, 1, |_, _| Ok(()))
                .expect_err("two-phase cross-wave theorem with mismatched `all` must be rejected");
        assert_eq!(err2.code, "olean_duplicate_constant", "{err2:?}");
    }

    // 2. Cross-wave Axiom upgrade by a Theorem whose `all != [name]` MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "Base", "olean", &simple_module(&[], "Base.P"));

        let mod_a = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("Base.P");
            let e_p = w.expr_const(n_p);
            let n_t = w.name("UpgBadAll.T");
            let ax = w.axiom_info(n_t, e_p);
            w.finish(&["Base"], &[(n_t, ax)])
        };
        let mod_b = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("Base.P");
            let e_p = w.expr_const(n_p);
            let b0 = w.expr_bvar(0);
            let n_t = w.name("UpgBadAll.T");
            let n_other = w.name("UpgBadAll.Other");
            let th = thm_with_all(&mut w, n_t, e_p, b0, &[n_t, n_other]);
            w.finish(&["ModA"], &[(n_t, th)])
        };
        write_module_file(&dir.0, "ModA", "olean", &mod_a);
        write_module_file(&dir.0, "ModB", "olean", &mod_b);

        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1,
            include_private: false,
            prefetch_next_wave: false,
        };
        let err1 = load_closure_lazy_with_hook(&search, &["ModB"], &opts, 1, |_, _| Ok(()))
            .expect_err("axiom upgrade with all != [name] must be rejected");
        assert_eq!(err1.code, "olean_duplicate_constant", "{err1:?}");
        let err2 =
            load_closure_lazy_with_two_phase_hooks(&search, &["ModB"], &opts, 1, |_, _| Ok(()))
                .expect_err("two-phase axiom upgrade with all != [name] must be rejected");
        assert_eq!(err2.code, "olean_duplicate_constant", "{err2:?}");
    }

    // 3. Cross-wave demoted Theorem with `all = [T, Extra]` followed by `Axiom T` MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "Base", "olean", &simple_module(&[], "Base.P"));

        let mod_a = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("Base.P");
            let e_p = w.expr_const(n_p);
            let b0 = w.expr_bvar(0);
            let n_t = w.name("DemotedBadAx.T");
            let n_other = w.name("DemotedBadAx.Other");
            let th = thm_with_all(&mut w, n_t, e_p, b0, &[n_t, n_other]);
            w.finish(&["Base"], &[(n_t, th)])
        };
        let mod_b = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("Base.P");
            let e_p = w.expr_const(n_p);
            let n_t = w.name("DemotedBadAx.T");
            let ax = w.axiom_info(n_t, e_p);
            w.finish(&["ModA"], &[(n_t, ax)])
        };
        write_module_file(&dir.0, "ModA", "olean", &mod_a);
        write_module_file(&dir.0, "ModB", "olean", &mod_b);

        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 1,
            include_private: false,
            prefetch_next_wave: false,
        };
        let err1 = load_closure_lazy_with_hook(&search, &["ModB"], &opts, 1, |_, _| Ok(()))
            .expect_err("axiom matching demoted theorem with all != [name] must be rejected");
        assert_eq!(err1.code, "olean_duplicate_constant", "{err1:?}");
        let err2 =
            load_closure_lazy_with_two_phase_hooks(&search, &["ModB"], &opts, 1, |_, _| Ok(()))
                .expect_err(
                    "two-phase axiom matching demoted theorem with all != [name] must reject",
                );
        assert_eq!(err2.code, "olean_duplicate_constant", "{err2:?}");
    }

    // 4. Same-wave [Axiom T, Axiom T, Theorem T (all=[T])] where `T`'s type does NOT satisfy
    //    `is_prop_cheap` (head predicate defined in the same wave) MUST succeed in both orders!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        let mod_stub1 = {
            let mut w = OleanWriter::new(0x10000);
            let prop = w.expr_sort(1);
            let n_p = w.name("SameWave.P");
            let ax_p = w.axiom_info(n_p, prop);
            let e_p = w.expr_const(n_p);
            let n_t = w.name("SameWave.T");
            let ax_t = w.axiom_info(n_t, e_p);
            w.finish(&[], &[(n_p, ax_p), (n_t, ax_t)])
        };
        let mod_stub2 = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("SameWave.P");
            let e_p = w.expr_const(n_p);
            let n_t = w.name("SameWave.T");
            let ax_t = w.axiom_info(n_t, e_p);
            w.finish(&["Stub1"], &[(n_t, ax_t)])
        };
        let mod_thm = {
            let mut w = OleanWriter::new(0x10000);
            let n_p = w.name("SameWave.P");
            let e_p = w.expr_const(n_p);
            let b0 = w.expr_bvar(0);
            let n_t = w.name("SameWave.T");
            let th_t = w.thm_info(n_t, e_p, b0);
            w.finish(&["Stub2"], &[(n_t, th_t)])
        };
        write_module_file(&dir.0, "Stub1", "olean", &mod_stub1);
        write_module_file(&dir.0, "Stub2", "olean", &mod_stub2);
        write_module_file(&dir.0, "ThmMod", "olean", &mod_thm);

        // Large budget forces Stub1 + Stub2 + ThmMod into ONE wave.
        let opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 32 * 1024 * 1024,
            include_private: false,
            prefetch_next_wave: false,
        };
        let (_, sum1) = load_closure_lazy_with_hook(&search, &["ThmMod"], &opts, 1, |_, _| Ok(()))
            .expect("same-wave [Axiom, Axiom, Theorem] must not falsely reject");
        assert_eq!(sum1.waves, 1);
        assert_eq!(sum1.theorems_verified_and_stripped, 1);
        let (_, sum2) =
            load_closure_lazy_with_two_phase_hooks(&search, &["ThmMod"], &opts, 1, |_, _| Ok(()))
                .expect("two-phase same-wave [Axiom, Axiom, Theorem] must not falsely reject");
        assert_eq!(sum2.waves, 1);
        assert_eq!(sum2.theorems_verified_and_stripped, 1);
    }
}

#[cfg(unix)]
#[test]
fn issue269_lazy_public_path_symlink_escape_after_discovery_rejected() {
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_two_phase_hooks, LazyLoadOptions, LazyWaveStage,
    };

    let dir = TempDir::new();
    let outside = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);

    write_module_file(&dir.0, "A", "olean", &simple_module(&[], "A.p"));
    let mod_b = simple_module(&["A"], "B.q");
    write_module_file(&dir.0, "B", "olean", &mod_b);
    let escaped_target = outside.0.join("B_outside.olean");
    fs::write(&escaped_target, &mod_b).unwrap();

    let opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 1, // wave 0 = A, wave 1 = B
        include_private: false,
        prefetch_next_wave: false,
    };
    let err = load_closure_lazy_with_two_phase_hooks(&search, &["B"], &opts, 1, |_, stage| {
        if let LazyWaveStage::Durable(ctx) = stage {
            if ctx.wave_index == 0 {
                let b_path = dir.0.join("B.olean");
                fs::remove_file(&b_path).unwrap();
                std::os::unix::fs::symlink(&escaped_target, &b_path).unwrap();
            }
        }
        Ok(())
    })
    .expect_err("replacing public_path with escaping symlink after discovery must reject");
    assert_eq!(err.code, "olean_path_escape", "{err:?}");
}

#[test]
fn issue269_server_layer_distinct_wire_objects_validated_in_arena() {
    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);

    let (pub_bytes, n_a, ax_a) = {
        let mut w = OleanWriter::new(0x10000);
        let n = w.name("M.pub_ax");
        let prop = w.expr_sort(1);
        let ax = w.axiom_info(n, prop);
        (w.finish(&[], &[(n, ax)]), n, ax)
    };
    // Distinct wire objects for the same constant `M.shared` in server vs private:
    // Case 1: semantically identical definitions -> must succeed.
    let srv_ok = {
        let mut w = OleanWriter::new(0x20000);
        let prop = w.expr_sort(1);
        let b0 = w.expr_bvar(0);
        let x = w.name("x");
        let lam = w.expr_lam(x, prop, b0);
        let n_s = w.name("M.shared");
        let def = w.def_info(n_s, prop, lam);
        w.finish(&[], &[(n_a, ax_a), (n_s, def)])
    };
    let priv_ok = {
        let mut w = OleanWriter::new(0x40000);
        let prop = w.expr_sort(1);
        let b0 = w.expr_bvar(0);
        let y = w.name("y"); // alpha-equivalent binder name!
        let lam = w.expr_lam(y, prop, b0);
        let n_s = w.name("M.shared");
        let def = w.def_info(n_s, prop, lam);
        w.finish(&[], &[(n_a, ax_a), (n_s, def)])
    };
    write_module_file(&dir.0, "M", "olean", &pub_bytes);
    write_module_file(&dir.0, "M", "olean.server", &srv_ok);
    write_module_file(&dir.0, "M", "olean.private", &priv_ok);
    load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1)
        .expect("alpha-equivalent distinct wire objects in server/private must succeed");

    // Case 2: server definition has a different body from private -> must reject!
    let srv_bad = {
        let mut w = OleanWriter::new(0x20000);
        let prop = w.expr_sort(1);
        let b1 = w.expr_bvar(1);
        let x = w.name("x");
        let lam = w.expr_lam(x, prop, b1);
        let n_s = w.name("M.shared");
        let def = w.def_info(n_s, prop, lam);
        w.finish(&[], &[(n_a, ax_a), (n_s, def)])
    };
    write_module_file(&dir.0, "M", "olean.server", &srv_bad);
    let err = load_module_closure_with_private(&search, &["M"], LoadOptions::default(), 1)
        .expect_err("mismatched distinct wire objects in server/private must reject");
    assert_eq!(err.code, "olean_server_conflict", "{err:?}");
}

#[test]
fn issue269_private_sidecar_toctou_rejected_instead_of_silent_downgrade() {
    use fast_lean_kernel::parse::olean_private::load_module_closure_with_private_with_after_discovery_hook;

    let (pub_bytes, n_t, ty_t) = {
        let mut w = OleanWriter::new(0x10000);
        let prop = w.expr_sort(1);
        let n_p = w.name("P");
        let ax_p = w.axiom_info(n_p, prop);
        let e_p = w.expr_const(n_p);
        let n_t = w.name("T");
        let ax_t = w.axiom_info(n_t, e_p);
        (w.finish(&[], &[(n_p, ax_p), (n_t, ax_t)]), n_t, e_p)
    };
    let priv_bytes = {
        let mut w = OleanWriter::new(0x40000);
        let b0 = w.expr_bvar(0);
        let th_t = w.thm_info(n_t, ty_t, b0);
        w.finish(&[], &[(n_t, th_t)])
    };

    // Case 1: `.olean.private` deleted between discovery and load_parts MUST reject with
    // `olean_changed_since_discovery` (never silently downgrade to public `.olean`).
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "M", "olean", &pub_bytes);
        write_module_file(&dir.0, "M", "olean.private", &priv_bytes);
        let priv_path = dir.0.join("M.olean.private");

        for threads in [1usize, 2] {
            write_module_file(&dir.0, "M", "olean.private", &priv_bytes);
            let err = load_module_closure_with_private_with_after_discovery_hook(
                &search,
                &["M"],
                LoadOptions::default(),
                threads,
                || {
                    fs::remove_file(&priv_path).unwrap();
                },
            )
            .expect_err("deleting .olean.private after discovery must not silently downgrade");
            assert_eq!(
                err.code, "olean_changed_since_discovery",
                "t={threads}: {err:?}"
            );
        }
    }

    // Case 2: `.olean.private` newly added between discovery and load_parts MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "M", "olean", &pub_bytes);
        let err = load_module_closure_with_private_with_after_discovery_hook(
            &search,
            &["M"],
            LoadOptions::default(),
            1,
            || {
                write_module_file(&dir.0, "M", "olean.private", &priv_bytes);
            },
        )
        .expect_err("adding .olean.private after discovery must reject");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }

    // Case 3: `.olean.private` replaced with same-size different-imports sidecar MUST reject
    // with `olean_changed_since_discovery` (and same-size toolchain drift also fails closed).
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "DepA", "olean", &simple_module(&[], "DepA.a"));
        write_module_file(&dir.0, "DepZ", "olean", &simple_module(&[], "DepZ.z"));
        write_module_file(&dir.0, "M", "olean", &pub_bytes);

        let priv_before = {
            let mut w = OleanWriter::new(0x40000);
            let b0 = w.expr_bvar(0);
            let th_t = w.thm_info(n_t, ty_t, b0);
            w.finish(&["DepA"], &[(n_t, th_t)])
        };
        let priv_after = {
            let mut w = OleanWriter::new(0x40000);
            let b0 = w.expr_bvar(0);
            let th_t = w.thm_info(n_t, ty_t, b0);
            w.finish(&["DepZ"], &[(n_t, th_t)])
        };
        assert_eq!(priv_before.len(), priv_after.len());
        write_module_file(&dir.0, "M", "olean.private", &priv_before);

        let err = load_module_closure_with_private_with_after_discovery_hook(
            &search,
            &["M"],
            LoadOptions::default(),
            1,
            || {
                write_module_file(&dir.0, "M", "olean.private", &priv_after);
            },
        )
        .expect_err("same-size import rewrite in .olean.private must reject");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");

        let mut bad_tc = priv_before.clone();
        assert_eq!(bad_tc[12], b'0');
        bad_tc[12] = b'1';
        write_module_file(&dir.0, "M", "olean.private", &priv_before);
        let err_tc = load_module_closure_with_private_with_after_discovery_hook(
            &search,
            &["M"],
            LoadOptions {
                strict_toolchain: false,
            },
            1,
            || {
                write_module_file(&dir.0, "M", "olean.private", &bad_tc);
            },
        )
        .expect_err("same-size toolchain rewrite in .olean.private must reject");
        assert!(
            err_tc.code == "olean_changed_since_discovery"
                || err_tc.code == "olean_toolchain_mismatch",
            "{err_tc:?}"
        );
    }

    // Case 4: `.olean.server` deleted between discovery and load_parts MUST reject!
    {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        let srv_bytes = {
            let mut w = OleanWriter::new(0x20000);
            let n_s = w.name("M.srv_only");
            let prop = w.expr_sort(1);
            let ax_s = w.axiom_info(n_s, prop);
            w.finish(&[], &[(n_s, ax_s)])
        };
        write_module_file(&dir.0, "M", "olean", &pub_bytes);
        write_module_file(&dir.0, "M", "olean.server", &srv_bytes);
        let srv_path = dir.0.join("M.olean.server");
        let err = load_module_closure_with_private_with_after_discovery_hook(
            &search,
            &["M"],
            LoadOptions::default(),
            1,
            || {
                fs::remove_file(&srv_path).unwrap();
            },
        )
        .expect_err("deleting .olean.server after discovery must reject");
        assert_eq!(err.code, "olean_changed_since_discovery", "{err:?}");
    }
}

#[test]
fn issue301_oversized_sidecars_rejected_with_olean_format() {
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_two_phase_hooks, LazyLoadOptions,
    };
    use fast_lean_kernel::parse::olean_loader::DEFAULT_MAX_OLEAN_FILE_BYTES;

    let pub_bytes = {
        let mut w = OleanWriter::new(0x10000);
        let n_t = w.name("BigSidecar.t");
        let prop = w.expr_sort(1);
        let ax_t = w.axiom_info(n_t, prop);
        w.finish(&[], &[(n_t, ax_t)])
    };

    for ext in ["olean.private", "olean.server"] {
        let dir = TempDir::new();
        let search = OleanSearchPath::new([&dir.0]);
        write_module_file(&dir.0, "BigSidecar", "olean", &pub_bytes);

        // Sparse file strictly exceeding DEFAULT_MAX_OLEAN_FILE_BYTES (uses ~0 disk blocks).
        let sidecar_path = dir.0.join(format!("BigSidecar.{ext}"));
        let f = fs::File::create(&sidecar_path).unwrap();
        f.set_len(DEFAULT_MAX_OLEAN_FILE_BYTES + 1).unwrap();
        drop(f);

        let eager_err =
            load_module_closure_with_private(&search, &["BigSidecar"], LoadOptions::default(), 1)
                .expect_err("oversized sidecar must be rejected by eager loader");
        assert_eq!(
            eager_err.code, "olean_format",
            "expected olean_format for oversized {ext}, got {eager_err:?}"
        );

        let lazy_opts = LazyLoadOptions {
            base: LoadOptions::default(),
            wave_budget_bytes: 64 * 1024,
            include_private: true,
            prefetch_next_wave: false,
        };
        let lazy_err = load_closure_lazy_with_two_phase_hooks(
            &search,
            &["BigSidecar"],
            &lazy_opts,
            1,
            |_, _| Ok(()),
        )
        .expect_err("oversized sidecar must be rejected by lazy loader");
        assert_eq!(
            lazy_err.code, "olean_format",
            "expected olean_format for oversized {ext} in lazy loader, got {lazy_err:?}"
        );
    }
}

#[test]
fn issue301_zero_toctou_digests_and_extreme_threads_in_olean_loaders() {
    use fast_lean_kernel::parse::olean_fast::load_module_closure_parallel_with_digests;
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_two_phase_hooks_and_digests, plan_lazy_closure, LazyLoadOptions,
    };
    use fast_lean_kernel::parse::olean_private::load_module_closure_with_private_with_digests;
    use fast_lean_kernel::receipt::sha256_hex;

    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);

    let (pub_bytes, n_t, ty_t) = {
        let mut w = OleanWriter::new(0x10000);
        let n_t = w.name("DigestMod.t");
        let prop = w.expr_sort(1);
        let ax_t = w.axiom_info(n_t, prop);
        (w.finish(&[], &[(n_t, ax_t)]), n_t, prop)
    };
    let priv_bytes = {
        let mut w = OleanWriter::new(0x40000);
        let b0 = w.expr_bvar(0);
        let th_t = w.thm_info(n_t, ty_t, b0);
        w.finish(&[], &[(n_t, th_t)])
    };
    write_module_file(&dir.0, "DigestMod", "olean", &pub_bytes);
    write_module_file(&dir.0, "DigestMod", "olean.private", &priv_bytes);

    let pub_sha = sha256_hex(&pub_bytes);
    let priv_sha = sha256_hex(&priv_bytes);

    // 1. Public parallel loader with digests + extreme thread count (no capacity overflow).
    let mut pub_digests = Vec::new();
    let (_, sum) = load_module_closure_parallel_with_digests(
        &search,
        &["DigestMod"],
        LoadOptions::default(),
        1_000_000_000_000,
        Some(&mut pub_digests),
    )
    .expect("extreme threads must clamp cleanly in olean_fast");
    assert_eq!(sum.modules, 1);
    assert_eq!(pub_digests.len(), 1);
    assert_eq!(pub_digests[0].kind, "olean");
    assert_eq!(pub_digests[0].bytes, pub_bytes.len() as u64);
    assert_eq!(pub_digests[0].sha256, pub_sha);

    // 2. Private eager loader with digests + extreme thread count.
    let mut priv_digests = Vec::new();
    let (_, psum) = load_module_closure_with_private_with_digests(
        &search,
        &["DigestMod"],
        LoadOptions::default(),
        1_000_000_000_000,
        Some(&mut priv_digests),
    )
    .expect("extreme threads must clamp cleanly in olean_private");
    assert_eq!(psum.modules, 1);
    assert_eq!(priv_digests.len(), 2);
    assert!(priv_digests
        .iter()
        .any(|d| d.kind == "olean" && d.sha256 == pub_sha && d.bytes == pub_bytes.len() as u64));
    assert!(priv_digests.iter().any(|d| d.kind == "olean_private"
        && d.sha256 == priv_sha
        && d.bytes == priv_bytes.len() as u64));

    // 3. Lazy loader with digests + wrap-around thread count (usize::MAX / 4 + 1).
    let wrap_threads = usize::MAX / 4 + 1;
    let lazy_opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 64 * 1024,
        include_private: true,
        prefetch_next_wave: false,
    };
    let plan = plan_lazy_closure(&search, &["DigestMod"], &lazy_opts, wrap_threads)
        .expect("usize::MAX/4 + 1 must not wrap threads * 4 to 0");
    assert_eq!(plan.load_order.len(), 1);

    let mut lazy_digests = Vec::new();
    let (_, lsum) = load_closure_lazy_with_two_phase_hooks_and_digests(
        &search,
        &["DigestMod"],
        &lazy_opts,
        wrap_threads,
        Some(&mut lazy_digests),
        |_, _| Ok(()),
    )
    .expect("lazy two-phase loader with extreme threads must succeed");
    assert_eq!(lsum.modules, 1);
    assert_eq!(lazy_digests.len(), 2);
    assert!(lazy_digests
        .iter()
        .any(|d| d.kind == "olean" && d.sha256 == pub_sha));
    assert!(lazy_digests
        .iter()
        .any(|d| d.kind == "olean_private" && d.sha256 == priv_sha));
}

#[cfg(unix)]
#[test]
fn dangling_private_and_server_sidecar_symlinks_are_rejected_not_ignored() {
    use fast_lean_kernel::parse::olean_lazy::{
        load_closure_lazy_with_two_phase_hooks_and_digests, LazyLoadOptions,
    };

    let dir = TempDir::new();
    let search = OleanSearchPath::new([&dir.0]);
    write_module_file(&dir.0, "DanglePriv", "olean", &simple_module(&[], "dp"));
    let missing_target = dir.0.join("does_not_exist.olean.private");
    std::os::unix::fs::symlink(&missing_target, dir.0.join("DanglePriv.olean.private")).unwrap();

    // Eager private loader must fail closed on dangling `.olean.private` symlink.
    let err = load_module_closure_with_private(&search, &["DanglePriv"], LoadOptions::default(), 2)
        .unwrap_err();
    assert_eq!(
        err.code, "olean_io",
        "dangling .olean.private symlink must fail closed with olean_io, got: {err}"
    );

    // Lazy loader with `include_private: true` must likewise fail closed.
    let lazy_opts = LazyLoadOptions {
        base: LoadOptions::default(),
        wave_budget_bytes: 64 * 1024,
        include_private: true,
        prefetch_next_wave: false,
    };
    let lazy_err = load_closure_lazy_with_two_phase_hooks_and_digests(
        &search,
        &["DanglePriv"],
        &lazy_opts,
        2,
        None,
        |_, _| Ok(()),
    )
    .unwrap_err();
    assert_eq!(
        lazy_err.code, "olean_io",
        "lazy loader must fail closed on dangling .olean.private symlink, got: {lazy_err}"
    );

    // Dangling `.olean.server` symlink must also fail closed rather than be ignored.
    write_module_file(&dir.0, "DangleSrv", "olean", &simple_module(&[], "ds"));
    std::os::unix::fs::symlink(
        dir.0.join("does_not_exist.olean.server"),
        dir.0.join("DangleSrv.olean.server"),
    )
    .unwrap();
    let srv_err =
        load_module_closure_with_private(&search, &["DangleSrv"], LoadOptions::default(), 2)
            .unwrap_err();
    assert_eq!(
        srv_err.code, "olean_io",
        "dangling .olean.server symlink must fail closed with olean_io, got: {srv_err}"
    );
}
