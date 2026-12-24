use fast_lean_kernel::{
    arena::intern::GlobalArena,
    parse::{
        olean_fast::load_module_closure_parallel,
        olean_loader::{load_module_closure, LoadOptions, ModuleClosureSummary, OleanSearchPath},
    },
};
fn equivalent(
    left: &GlobalArena,
    right: &GlobalArena,
    a: &ModuleClosureSummary,
    b: &ModuleClosureSummary,
) {
    assert_eq!(a.load_order, b.load_order);
    assert_eq!(
        (
            a.modules,
            a.total_bytes,
            a.constants,
            a.unique_constants,
            a.expr_nodes
        ),
        (
            b.modules,
            b.total_bytes,
            b.constants,
            b.unique_constants,
            b.expr_nodes
        )
    );
    assert_eq!(left.decl_by_name, right.decl_by_name);
    assert_eq!(left.names, right.names);
    assert_eq!(left.levels, right.levels);
    assert_eq!(left.expr_packed.len(), right.expr_packed.len());
    for (i, (l, r)) in left.expr_packed.iter().zip(&right.expr_packed).enumerate() {
        assert_eq!(l, r, "expression {i}")
    }
    assert_eq!(left.expr_wide, right.expr_wide);
    assert_eq!(left.level_has_param, right.level_has_param);
    assert_eq!(left.cold_levels, right.cold_levels);
    assert_eq!(left.cold_binders, right.cold_binders);
    assert_eq!(left.cold_bignats, right.cold_bignats);
    assert_eq!(left.cold_strings, right.cold_strings);
    assert_eq!(left.inductive_blocks, right.inductive_blocks);
    assert_eq!(left.decls.len(), right.decls.len());
    for (i, (x, y)) in left.decls.iter().zip(&right.decls).enumerate() {
        assert_eq!(format!("{x:?}"), format!("{y:?}"), "declaration {i}")
    }
}
#[test]
#[ignore = "requires LEAN_INIT_LIB pointing at Lean 4.36.0 lib/lean"]
fn installed_init() {
    let search =
        OleanSearchPath::new([std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB")]);
    let (expected, serial) =
        load_module_closure(&search, &["Init"], LoadOptions::default()).unwrap();
    assert_eq!(serial.modules, 668);
    let mut single = Vec::new();
    let mut multi = Vec::new();
    // Reverse the order on the second pass to reduce filesystem-cache order bias.
    for threads in [1, 8, 8, 1] {
        let (actual, fast) =
            load_module_closure_parallel(&search, &["Init"], LoadOptions::default(), threads)
                .unwrap();
        equivalent(&expected, &actual, &serial, &fast);
        eprintln!(
            "workers={threads} discovery={:?} decode_merge={:?} total={:?}",
            fast.discovery_time, fast.loading_time, fast.elapsed
        );
        if threads == 1 {
            single.push(fast.elapsed.as_secs_f64())
        } else {
            multi.push(fast.elapsed.as_secs_f64())
        }
    }
    let (again, second) = load_module_closure(&search, &["Init"], LoadOptions::default()).unwrap();
    equivalent(&expected, &again, &serial, &second);
    let baseline = (serial.elapsed.as_secs_f64() + second.elapsed.as_secs_f64()) / 2.;
    let one = (single[0] + single[1]) / 2.;
    let eight = (multi[0] + multi[1]) / 2.;
    eprintln!(
        "modules={} constants={} unique={} expr={} blocks={} serial_runs={:?}/{:?}",
        serial.modules,
        serial.constants,
        serial.unique_constants,
        serial.expr_nodes,
        expected.inductive_blocks.len(),
        serial.elapsed,
        second.elapsed
    );
    eprintln!("two-run means: serial={baseline:.3}s one={one:.3}s eight={eight:.3}s vs_serial={:.2}x vs_one={:.2}x",baseline/eight,one/eight);
}

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};
struct TempRoot(PathBuf);
impl TempRoot {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let path = std::env::temp_dir().join(format!(
                "flk-fast-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("{e}"),
            }
        }
    }
}
impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const BASE: u64 = 0x10000;
struct Writer(Vec<u8>);
impl Writer {
    fn object(&mut self, tag: u8, other: u8, size: u16, words: &[u64], tail: &[u8]) -> u64 {
        let addr = BASE + self.0.len() as u64;
        self.0.extend([0; 4]);
        self.0.extend(size.to_le_bytes());
        self.0.extend([other, tag]);
        for w in words {
            self.0.extend(w.to_le_bytes())
        }
        self.0.extend(tail);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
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
        for component in s.split('.') {
            let mut text = component.as_bytes().to_vec();
            text.push(0);
            let n = text.len() as u64;
            let string = self.object(249, 0, 1, &[n, n, component.chars().count() as u64], &text);
            p = self.ctor(1, &[p, string], &[0; 8])
        }
        p
    }
}
fn put(root: &Path, module: &str, imports: &[&str], constant: &str, hash: u8) {
    let mut w = Writer(vec![0; 96]);
    w.0[..6].copy_from_slice(b"olean\x02");
    w.0[7..13].copy_from_slice(b"4.36.0");
    w.0[40..80].fill(hash);
    w.0[80..88].copy_from_slice(&BASE.to_le_bytes());
    let imports: Vec<_> = imports
        .iter()
        .map(|s| {
            let n = w.name(s);
            w.ctor(0, &[n], &[0, 1, 0])
        })
        .collect();
    let imports = w.array(&imports);
    let n = w.name(constant);
    let sort = w.ctor(3, &[1], &[0; 8]);
    let common = w.ctor(0, &[n, 1, sort], &[]);
    let val = w.ctor(0, &[common], &[0]);
    let info = w.ctor(0, &[val], &[]);
    let names = w.array(&[n]);
    let infos = w.array(&[info]);
    let empty = w.array(&[]);
    let ptr = w.ctor(0, &[imports, names, infos, empty, empty], &[1]);
    w.0[88..96].copy_from_slice(&ptr.to_le_bytes());
    let mut path: PathBuf = root.into();
    for comp in module.split('.') {
        path.push(comp)
    }
    path.set_extension("olean");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, w.0).unwrap();
}
fn rejected(search: &OleanSearchPath, entries: &[&str], code: &str) {
    let serial = load_module_closure(search, entries, LoadOptions::default()).unwrap_err();
    let parallel =
        load_module_closure_parallel(search, entries, LoadOptions::default(), 4).unwrap_err();
    assert_eq!(serial.code, code);
    assert_eq!(
        (parallel.code, parallel.detail),
        (serial.code, serial.detail)
    );
}
#[test]
fn diamond_multi_entry_and_errors_match_serial() {
    let d = TempRoot::new();
    let s = OleanSearchPath::new([&d.0]);
    let entries = ["Left", "Root", "Root"];
    put(&d.0, "Root", &["Left", "Right"], "root", b'a');
    put(&d.0, "Left", &["Lib.Base"], "left", b'a');
    put(&d.0, "Right", &["Lib.Base"], "right", b'a');
    put(&d.0, "Lib.Base", &[], "base", b'a');
    let (arena, summary) = load_module_closure(&s, &entries, LoadOptions::default()).unwrap();
    for workers in [0, 1, 4] {
        let (a, b) =
            load_module_closure_parallel(&s, &entries, LoadOptions::default(), workers).unwrap();
        equivalent(&arena, &a, &summary, &b);
    }
    put(&d.0, "Lib.Base", &["Root"], "base", b'a');
    rejected(&s, &entries, "olean_import_cycle");
    put(&d.0, "Lib.Base", &["NotFound"], "base", b'a');
    rejected(&s, &entries, "olean_missing_module");
    put(&d.0, "Lib.Base", &[], "base", b'b');
    rejected(&s, &entries, "olean_toolchain_mismatch");
    assert!(load_module_closure_parallel(
        &s,
        &entries,
        LoadOptions {
            strict_toolchain: false
        },
        4
    )
    .is_ok());
    put(&d.0, "Lib.Base", &[], "root", b'a');
    rejected(&s, &entries, "olean_duplicate_constant");
    rejected(&s, &["../Private"], "olean_module_name");
    put(&d.0, "Root", &["bad/name"], "root", b'a');
    rejected(&s, &["Root"], "olean_module_name");
}
#[cfg(unix)]
#[test]
fn symlink_escape_matches_serial() {
    let d = TempRoot::new();
    let outside = TempRoot::new();
    put(&outside.0, "Hidden", &[], "outside", b'a');
    std::os::unix::fs::symlink(&outside.0, d.0.join("Elsewhere")).unwrap();
    rejected(
        &OleanSearchPath::new([d.0.clone()]),
        &["Elsewhere.Hidden"],
        "olean_path_escape",
    );
}
