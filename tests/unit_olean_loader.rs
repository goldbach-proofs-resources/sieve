use fast_lean_kernel::parse::olean_loader::{load_module_closure, LoadOptions, OleanSearchPath};
#[test]
#[ignore = "requires the Lean 4.36.0 public library; set LEAN_INIT_LIB"]
fn installed_init() {
    let root = std::env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB");
    let (arena, s) = load_module_closure(
        &OleanSearchPath::new([root]),
        &["Init"],
        LoadOptions::default(),
    )
    .unwrap();
    eprintln!("modules={} constants={} expressions={} bytes={} blocks={} discovery={:?} load={:?} elapsed={:?}",s.modules,s.constants,s.expr_nodes,s.total_bytes,arena.inductive_blocks.len(),s.discovery_time,s.loading_time,s.elapsed);
    assert_eq!(s.load_order.last().unwrap(), "Init"); // Counts from an independent traversal with Lean 4.36.0 readModuleData.
    assert_eq!(
        (s.modules, s.constants, s.unique_constants, s.total_bytes),
        (668, 52_191, 52_084, 93_854_384)
    );
    assert_eq!(arena.num_decls(), s.unique_constants);
    assert_eq!(arena.num_exprs(), s.expr_nodes);
    assert!(s.expr_nodes > 48_724);
    for (i, d) in arena.decls.iter().enumerate() {
        assert_eq!(arena.get_decl_id(d.name()).unwrap().0 as usize, i);
    }
    use fast_lean_kernel::types::Decl;
    for b in &arena.inductive_blocks {
        for d in b.types_start..b.types_end {
            assert!(matches!(arena.decls[d as usize], Decl::Inductive(_)))
        }
        for d in b.ctors_start..b.ctors_end {
            assert!(matches!(arena.decls[d as usize], Decl::Constructor(_)))
        }
        for d in b.recs_start..b.recs_end {
            assert!(matches!(arena.decls[d as usize], Decl::Recursor(_)))
        }
    }
}

use fast_lean_kernel::types::KernelError;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = std::env::temp_dir().join(format!(
                "flk-loader-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("{e}"),
            }
        }
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const BASE: u64 = 0x40000;
struct FileBuilder(Vec<u8>);
impl FileBuilder {
    fn new() -> Self {
        let mut b = vec![0; 96];
        b[..6].copy_from_slice(b"olean\x02");
        b[7..13].copy_from_slice(b"4.36.0");
        b[40..80].fill(b'a');
        b[80..88].copy_from_slice(&BASE.to_le_bytes());
        Self(b)
    }
    fn at(&self) -> u64 {
        BASE + self.0.len() as u64
    }
    fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let at = self.at();
        let n = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        self.0
            .extend([0, 0, 0, 0, n as u8, 0, fields.len() as u8, tag]);
        for &p in fields {
            self.0.extend(p.to_le_bytes())
        }
        self.0.extend(scalars);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }
    fn string(&mut self, s: &str) -> u64 {
        let at = self.at();
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 249]);
        let n = s.len() as u64 + 1;
        for k in [n, n, s.chars().count() as u64] {
            self.0.extend(k.to_le_bytes())
        }
        self.0.extend(s.as_bytes());
        self.0.push(0);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }
    fn name(&mut self, segs: impl IntoIterator<Item = impl AsRef<str>>) -> u64 {
        let mut p = 1;
        for seg in segs {
            let s = self.string(seg.as_ref());
            p = self.ctor(1, &[p, s], &[0; 8]);
        }
        p
    }
    fn array(&mut self, fields: &[u64]) -> u64 {
        let p = self.at();
        let n = fields.len() as u64;
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        self.0.extend(n.to_le_bytes());
        self.0.extend(n.to_le_bytes());
        for &v in fields {
            self.0.extend(v.to_le_bytes())
        }
        p
    }
    fn build(imports: &[&str], constant: &str) -> Vec<u8> {
        let mut b = Self::new();
        let mut items = Vec::new();
        for imp in imports {
            let n = b.name(imp.split('.'));
            items.push(b.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports = b.array(&items);
        let name = b.name([constant]);
        let sort = b.ctor(3, &[1], &[0; 8]);
        let common = b.ctor(0, &[name, 1, sort], &[]);
        let val = b.ctor(0, &[common], &[0]);
        let wrapper = b.ctor(0, &[val], &[]);
        let names = b.array(&[name]);
        let constants = b.array(&[wrapper]);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }
}
fn put(root: &Path, name: &str, imports: &[&str], constant: &str) -> PathBuf {
    let mut p = root.to_owned();
    for seg in name.split('.') {
        p.push(seg)
    }
    p.set_extension("olean");
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(&p, FileBuilder::build(imports, constant)).unwrap();
    p
}
fn failure(root: &Path, entry: &str) -> KernelError {
    load_module_closure(
        &OleanSearchPath::new([root]),
        &[entry],
        LoadOptions::default(),
    )
    .unwrap_err()
}
#[test]
fn diamond_and_multiple_entries_load_each_module_once() {
    let dir = Directory::new();
    let other = Directory::new();
    let leaf = put(&other.0, "Lib.Base", &[], "base");
    put(&dir.0, "Root", &["Left", "Right", "Left"], "r");
    put(&dir.0, "Left", &["Lib.Base"], "l");
    put(&dir.0, "Right", &["Lib.Base"], "rr");
    put(&other.0, "Left", &["Missing"], "shadowed");
    let search = OleanSearchPath::new([&dir.0, &other.0]);
    assert_eq!(
        search.resolve("Lib.Base").unwrap(),
        fs::canonicalize(&leaf).unwrap()
    );
    let (a, s) = load_module_closure(
        &search,
        &["Left", "Root", "Root", "Lib.Base"],
        LoadOptions::default(),
    )
    .unwrap();
    assert_eq!(s.load_order, ["Lib.Base", "Left", "Right", "Root"]);
    assert_eq!(s.modules, 4);
    assert_eq!((a.num_decls(), s.constants, s.expr_nodes), (4, 4, 4));
    assert_eq!(
        s.total_bytes,
        s.load_order
            .iter()
            .map(|n| fs::metadata(search.resolve(n).unwrap()).unwrap().len())
            .sum::<u64>()
    );
}
#[test]
fn missing_cycle_and_conflicting_constant() {
    let dir = Directory::new();
    put(&dir.0, "App", &["B"], "app");
    put(&dir.0, "B", &["Lost"], "b");
    let e = failure(&dir.0, "App");
    assert_eq!(e.code, "olean_missing_module");
    assert!(e.detail.contains("B imports Lost"));
    put(&dir.0, "Lost", &["B"], "lost");
    let e = failure(&dir.0, "App");
    assert_eq!(e.code, "olean_import_cycle");
    assert_eq!(e.detail, "B -> Lost -> B");
    put(&dir.0, "Lost", &[], "app");
    let e = failure(&dir.0, "App");
    assert_eq!(e.code, "olean_duplicate_constant");
    assert!(e.detail.contains("App"));
}
#[test]
fn strict_identity_checks_both_version_and_hash() {
    let dir = Directory::new();
    put(&dir.0, "A", &["B"], "a");
    let p = put(&dir.0, "B", &[], "b");
    let original = fs::read(&p).unwrap();
    for (index, value) in [(12, b'1'), (79, b'b')] {
        let mut b = original.clone();
        b[index] = value;
        fs::write(&p, b).unwrap();
        assert_eq!(failure(&dir.0, "A").code, "olean_toolchain_mismatch");
        let (_, s) = load_module_closure(
            &OleanSearchPath::new([&dir.0]),
            &["A"],
            LoadOptions {
                strict_toolchain: false,
            },
        )
        .unwrap();
        assert_eq!(s.modules, 2);
    }
}
#[test]
fn invalid_paths_and_import_components_are_rejected() {
    let d = Directory::new();
    let search = OleanSearchPath::new([&d.0]);
    for name in [
        "",
        "A..B",
        ".Private",
        "A.",
        "../Escape",
        "a/b",
        "a\\b",
        "C:foo",
        "a\0b",
        "A.NUL",
    ] {
        assert_eq!(
            search.resolve(name).unwrap_err().code,
            "olean_module_name",
            "{name:?}"
        );
    }
    put(&d.0, "App", &["A/Outside"], "app");
    assert_eq!(failure(&d.0, "App").code, "olean_module_name");
}
#[cfg(unix)]
#[test]
fn symlink_cannot_resolve_outside_root() {
    let d = Directory::new();
    let outside = Directory::new();
    put(&outside.0, "Secret", &[], "s");
    std::os::unix::fs::symlink(&outside.0, d.0.join("Alias")).unwrap();
    assert_eq!(failure(&d.0, "Alias.Secret").code, "olean_path_escape");
}

#[test]
fn issue235_duplicate_theorem_with_distinct_proof_body_must_be_rejected_in_both_orders() {
    use fast_lean_kernel::kernel::{
        decl::{check_arena_with_config, CheckConfig},
        CheckPolicy,
    };
    use fast_lean_kernel::parse::{
        olean_fast::load_module_closure_parallel, olean_private::load_module_closure_with_private,
    };
    use fast_lean_kernel::types::KernelOutcome;

    fn build_thm_module(imports: &[&str], thm_name: &str, mode: &str) -> Vec<u8> {
        let mut b = FileBuilder::new();
        let mut items = Vec::new();
        for imp in imports {
            let n = b.name(imp.split('.'));
            items.push(b.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports_arr = b.array(&items);
        let n_p = b.name(["BaseP"]);
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]);
        let n_x = b.name(["x"]);
        let e_ty = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let b0 = b.ctor(0, &[1], &[0; 8]);
        let e_id = b.ctor(6, &[n_x, e_p, b0], &[0; 9]);
        let e_val = match mode {
            // Bogus proof body: `Sort 0 : Type 0 != (BaseP -> BaseP)`
            "ill_typed" => b.ctor(3, &[1], &[0; 8]),
            // Valid proof body 1: `fun (x : BaseP) => x`
            "good_1" => e_id,
            // Valid proof body 2 (distinct AST): `(fun (_ : BaseP -> BaseP) => fun (x : BaseP) => x) (fun (x : BaseP) => x)`
            "good_2" => {
                let n_f = b.name(["f"]);
                let wrap = b.ctor(6, &[n_f, e_ty, e_id], &[0; 9]);
                b.ctor(5, &[wrap, e_id], &[0; 8])
            }
            _ => unreachable!(),
        };
        let n_thm = b.name(thm_name.split('.'));
        let common = b.ctor(0, &[n_thm, 1, e_ty], &[]);
        let all = b.ctor(1, &[n_thm, 1], &[]);
        let thm_val = b.ctor(0, &[common, e_val, all], &[]);
        let wrapper = b.ctor(2, &[thm_val], &[]);
        let names = b.array(&[n_thm]);
        let constants = b.array(&[wrapper]);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }

    // Both bad_then_good AND good_then_bad MUST retain both proof bodies and REJECT during kernel checking
    // across serial (`merge_reexports`), parallel (`merge_reexports_range`), and private loaders, in both 1T and 4T!
    for (label, m1, m2) in [
        ("bad_then_good", "ill_typed", "good_1"),
        ("good_then_bad", "good_1", "ill_typed"),
    ] {
        let d = Directory::new();
        put(&d.0, "Base", &[], "BaseP");
        fs::write(
            d.0.join("ModA.olean"),
            build_thm_module(&["Base"], "Dup.thm", m1),
        )
        .unwrap();
        fs::write(
            d.0.join("ModB.olean"),
            build_thm_module(&["ModA"], "Dup.thm", m2),
        )
        .unwrap();

        let search = OleanSearchPath::new([&d.0]);
        let (a_serial, _) =
            load_module_closure(&search, &["ModB"], LoadOptions::default()).unwrap();
        let (a_par, _) =
            load_module_closure_parallel(&search, &["ModB"], LoadOptions::default(), 4).unwrap();
        let (a_priv, _) =
            load_module_closure_with_private(&search, &["ModB"], LoadOptions::default(), 4)
                .unwrap();

        for (loader, arena) in [
            ("serial", &a_serial),
            ("parallel", &a_par),
            ("private", &a_priv),
        ] {
            assert_eq!(
                arena.extra_theorems.len(),
                1,
                "{label}/{loader}: distinct proof body must be preserved in extra_theorems"
            );
            for threads in [1usize, 4] {
                for policy in [CheckPolicy::StrictArena, CheckPolicy::OleanLibrary] {
                    let (out, _) = check_arena_with_config(
                        arena,
                        CheckConfig {
                            num_threads: threads,
                            policy,
                            ..CheckConfig::default()
                        },
                    );
                    assert!(
                        matches!(out, KernelOutcome::Rejected(_)),
                        "{label}/{loader}/t={threads}/{policy:?}: ill-typed duplicate theorem MUST be rejected, got {out:?}"
                    );
                }
            }
        }
    }

    // Positive test: two genuinely distinct VALID proofs of the same Prop theorem (as occurs in
    // real Lean 4.36.0 `Init` for auto-generated `induct_unfolding` lemmas) MUST BOTH be retained,
    // type-checked, and ACCEPTED across serial, parallel, and private loaders!
    {
        let d = Directory::new();
        put(&d.0, "Base", &[], "BaseP");
        fs::write(
            d.0.join("ModA.olean"),
            build_thm_module(&["Base"], "Dup.valid", "good_1"),
        )
        .unwrap();
        fs::write(
            d.0.join("ModB.olean"),
            build_thm_module(&["ModA"], "Dup.valid", "good_2"),
        )
        .unwrap();

        let search = OleanSearchPath::new([&d.0]);
        for arena in [
            load_module_closure(&search, &["ModB"], LoadOptions::default())
                .unwrap()
                .0,
            load_module_closure_parallel(&search, &["ModB"], LoadOptions::default(), 4)
                .unwrap()
                .0,
            load_module_closure_with_private(&search, &["ModB"], LoadOptions::default(), 4)
                .unwrap()
                .0,
        ] {
            assert_eq!(arena.extra_theorems.len(), 1);
            let (out, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: 4,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            assert!(matches!(out, KernelOutcome::Accepted), "got {out:?}");
        }
    }
}

#[test]
fn issue269_load_olean_into_arena_preserves_arena_id_and_rolls_back() {
    use fast_lean_kernel::arena::intern::GlobalArena;
    use fast_lean_kernel::parse::olean::load_olean_into_arena;

    let mod_a = FileBuilder::build(&[], "ModA.c");
    let mut arena = GlobalArena::new();
    let id_before = arena.arena_id();
    load_olean_into_arena(&mod_a, &mut arena).unwrap();
    assert_eq!(
        arena.arena_id(),
        id_before,
        "load_olean_into_arena on empty arena must preserve arena_id"
    );

    // Non-empty arena: a second module whose constant table fails during append_table
    // (e.g., duplicate constant name inside the same module) must roll back atomically.
    let mut dup_mod = FileBuilder::new();
    let n_dup = dup_mod.name(["DupOnlyInFailedMod"]);
    let sort = dup_mod.ctor(3, &[1], &[0; 8]);
    let common = dup_mod.ctor(0, &[n_dup, 1, sort], &[]);
    let val = dup_mod.ctor(0, &[common], &[0]);
    let wrap = dup_mod.ctor(0, &[val], &[]);
    let empty = dup_mod.array(&[]);
    let names = dup_mod.array(&[n_dup, n_dup]);
    let consts = dup_mod.array(&[wrap, wrap]);
    let root = dup_mod.ctor(0, &[empty, names, consts, empty, empty], &[1]);
    dup_mod.0[88..96].copy_from_slice(&root.to_le_bytes());

    let snap_names = arena.names.clone();
    let snap_exprs = arena.expr_packed.clone();
    let snap_decls = format!("{:?}", arena.decls);
    let err = load_olean_into_arena(&dup_mod.0, &mut arena).unwrap_err();
    assert_eq!(err.code, "olean_format", "{err:?}");
    assert_eq!(
        arena.names, snap_names,
        "failed load_olean_into_arena leaked names"
    );
    assert_eq!(
        arena.expr_packed, snap_exprs,
        "failed load_olean_into_arena leaked exprs"
    );
    assert_eq!(
        format!("{:?}", arena.decls),
        snap_decls,
        "failed load_olean_into_arena leaked decls"
    );
}

#[test]
fn issue269_deep_module_component_name_no_stack_overflow() {
    let dir = Directory::new();
    let deep = vec!["A"; 8_000].join(".");
    let root = dir.0.clone();
    // Run on a constrained 512 KiB stack so recursive cached_parent would overflow immediately,
    // while iterative top-down cached_parent returns olean_missing_module cleanly.
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || {
            load_module_closure(
                &OleanSearchPath::new([&root]),
                &[deep.as_str()],
                LoadOptions::default(),
            )
        })
        .expect("spawn thread");
    let err = handle
        .join()
        .expect("thread must not overflow stack")
        .unwrap_err();
    assert_eq!(err.code, "olean_missing_module", "{err:?}");
}

#[cfg(unix)]
#[test]
fn issue269_serial_discover_rejects_fifo_without_blocking() {
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = Directory::new();
    let fifo = dir.0.join("FifoMod.olean");
    let status = std::process::Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .expect("run mkfifo");
    assert!(status.success(), "mkfifo failed");

    let root = dir.0.clone();
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let res = load_module_closure(
            &OleanSearchPath::new([&root]),
            &["FifoMod"],
            LoadOptions::default(),
        );
        let _ = tx.send(res);
    });

    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(res) => {
            handle.join().expect("worker joined");
            let err = res.expect_err("FIFO .olean must be rejected");
            assert_eq!(err.code, "olean_io", "{err:?}");
        }
        Err(_) => {
            let _ = std::fs::OpenOptions::new().write(true).open(&fifo);
            let _ = handle.join();
            panic!("serial discover blocked on FIFO .olean");
        }
    }
}
