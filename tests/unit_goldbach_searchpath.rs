#![forbid(unsafe_code)]
//! Issue #160 (Role-1): Multi-root Lake / Mathlib / Goldbach `.olean` + `.olean.private`
//! search-path integration suite.
//!
//! Zero external test dependencies: uses self-contained synthetic `.olean` / `.olean.private` /
//! `.kproof` builders inside RAII temp directories, plus 1 `#[ignore]` real-workspace smoke test.

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::decl::{check_arena_with_config, topo_sort_olean_arena, CheckConfig};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::parse::kproof::{load_kproof_bytes, KPROOF_MAGIC};
use fast_lean_kernel::parse::olean_fast::load_module_closure_parallel;
use fast_lean_kernel::parse::olean_loader::{load_module_closure, LoadOptions, OleanSearchPath};
use fast_lean_kernel::parse::olean_private::load_module_closure_with_private;
use fast_lean_kernel::types::{Decl, KernelOutcome};
use std::collections::HashSet;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

static LEAN_PATH_LOCK: Mutex<()> = Mutex::new(());

struct LeanPathEnvGuard {
    prev: Option<OsString>,
}

impl LeanPathEnvGuard {
    fn set(val: &std::ffi::OsStr) -> Self {
        let prev = env::var_os("LEAN_PATH");
        env::set_var("LEAN_PATH", val);
        Self { prev }
    }
}

impl Drop for LeanPathEnvGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(v) => env::set_var("LEAN_PATH", v),
            None => env::remove_var("LEAN_PATH"),
        }
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = env::temp_dir().join(format!(
                "flk-goldbach-sp-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create temp dir {}: {e}", p.display()),
            }
        }
    }

    fn subdir(&self, name: &str) -> PathBuf {
        let p = self.0.join(name);
        fs::create_dir_all(&p).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct OleanBuilder {
    format_version: u8,
    base: u64,
    bytes: Vec<u8>,
}

impl OleanBuilder {
    fn new_v2(base: u64, toolchain_ver: &str, git_hash_byte: u8) -> Self {
        let mut bytes = vec![0u8; 96];
        bytes[..6].copy_from_slice(b"olean\x02");
        let ver = toolchain_ver.as_bytes();
        assert!(ver.len() <= 33);
        bytes[7..7 + ver.len()].copy_from_slice(ver);
        bytes[40..80].fill(git_hash_byte);
        bytes[80..88].copy_from_slice(&base.to_le_bytes());
        Self {
            format_version: 2,
            base,
            bytes,
        }
    }

    fn new(base: u64) -> Self {
        Self::new_v2(base, "4.36.0", b'a')
    }

    fn new_v1(base: u64, git_hash_byte: u8) -> Self {
        let mut bytes = vec![0u8; 64];
        bytes[..6].copy_from_slice(b"olean\x01");
        bytes[6..46].fill(git_hash_byte);
        bytes[48..56].copy_from_slice(&base.to_le_bytes());
        Self {
            format_version: 1,
            base,
            bytes,
        }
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
        let mut p = 1u64;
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

    fn expr_bvar(&mut self, idx: u64) -> u64 {
        self.ctor(0, &[(idx << 1) | 1], &[0; 8])
    }

    fn expr_sort(&mut self, lvl: u64) -> u64 {
        self.ctor(3, &[lvl], &[0; 8])
    }

    fn expr_const(&mut self, name: u64) -> u64 {
        self.ctor(4, &[name, 1], &[0; 8])
    }

    fn expr_app(&mut self, f: u64, a: u64) -> u64 {
        self.ctor(5, &[f, a], &[0; 8])
    }

    fn expr_lam(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(6, &[binder, ty, body], &[0; 9])
    }

    fn expr_forall(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(7, &[binder, ty, body], &[0; 9])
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

    fn finish_raw(
        mut self,
        is_module: Option<u8>,
        imports: &[(&str, &[u8])],
        entries: &[(u64, u64)],
    ) -> Vec<u8> {
        let imp_objs: Vec<_> = imports
            .iter()
            .map(|&(s, flags)| {
                let n = self.name(s);
                self.ctor(0, &[n], flags)
            })
            .collect();
        let imports_arr = self.array(&imp_objs);
        let names: Vec<_> = entries.iter().map(|&(n, _)| n).collect();
        let infos: Vec<_> = entries.iter().map(|&(_, c)| c).collect();
        let names_arr = self.array(&names);
        let infos_arr = self.array(&infos);
        let empty = self.array(&[]);
        let root_scalars = match is_module {
            Some(v) => vec![v],
            None => Vec::new(),
        };
        let root = self.ctor(
            0,
            &[imports_arr, names_arr, infos_arr, empty, empty],
            &root_scalars,
        );
        let root_off = if self.format_version == 1 { 56 } else { 88 };
        self.bytes[root_off..root_off + 8].copy_from_slice(&root.to_le_bytes());
        self.bytes
    }

    fn finish_public(self, imports: &[&str], entries: &[(u64, u64)]) -> Vec<u8> {
        let specs: Vec<(&str, &[u8])> = imports
            .iter()
            .map(|&s| (s, [0u8, 1, 0].as_slice()))
            .collect();
        self.finish_raw(Some(1), &specs, entries)
    }

    fn finish_private(self, imports: &[(&str, [u8; 3])], entries: &[(u64, u64)]) -> Vec<u8> {
        let specs: Vec<(&str, &[u8])> = imports.iter().map(|(s, f)| (*s, f.as_slice())).collect();
        self.finish_raw(Some(1), &specs, entries)
    }
}

fn write_mod(root: &Path, module: &str, ext: &str, bytes: &[u8]) -> PathBuf {
    let mut path = root.to_owned();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension(ext);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

fn simple_pub_olean(imports: &[&str], decl_name: &str) -> Vec<u8> {
    let mut w = OleanBuilder::new(0x10000);
    let n = w.name(decl_name);
    let prop = w.expr_sort(1);
    let ax = w.axiom_info(n, prop);
    w.finish_public(imports, &[(n, ax)])
}

fn put_var_u64(buf: &mut Vec<u8>, mut n: u64) {
    while n >= 0x80 {
        buf.push(((n & 0x7f) as u8) | 0x80);
        n >>= 7;
    }
    buf.push(n as u8);
}

fn put_nat_list(buf: &mut Vec<u8>, xs: &[u64]) {
    put_var_u64(buf, xs.len() as u64);
    for &x in xs {
        put_var_u64(buf, x);
    }
}

#[derive(Default)]
struct KProofBuilder {
    name_buf: Vec<u8>,
    name_count: u64,
    level_buf: Vec<u8>,
    level_count: u64,
    expr_buf: Vec<u8>,
    expr_count: u64,
    const_buf: Vec<u8>,
    const_count: u64,
}

impl KProofBuilder {
    fn new() -> Self {
        Self {
            name_count: 1,
            level_count: 1,
            ..Self::default()
        }
    }

    fn name_str(&mut self, parent: u64, s: &str) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(1);
        put_var_u64(&mut self.name_buf, parent);
        put_var_u64(&mut self.name_buf, s.len() as u64);
        self.name_buf.extend_from_slice(s.as_bytes());
        idx
    }

    fn name_path(&mut self, dotted: &str) -> u64 {
        let mut cur = 0u64;
        for seg in dotted.split('.') {
            cur = self.name_str(cur, seg);
        }
        cur
    }

    fn level_succ(&mut self, u: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(1);
        put_var_u64(&mut self.level_buf, u);
        idx
    }

    fn level_param(&mut self, nm: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(4);
        put_var_u64(&mut self.level_buf, nm);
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

    fn expr_lam(&mut self, nm: u64, ty: u64, bd: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(4);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(0);
        idx
    }

    fn expr_forall(&mut self, nm: u64, ty: u64, bd: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(5);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(0);
        idx
    }

    fn push_const_hdr(&mut self, tag: u8, name: u64, lps: &[u64], ty: u64) {
        self.const_count += 1;
        self.const_buf.push(tag);
        put_var_u64(&mut self.const_buf, name);
        put_nat_list(&mut self.const_buf, lps);
        put_var_u64(&mut self.const_buf, ty);
    }

    fn decl_thm(&mut self, name: u64, lps: &[u64], ty: u64, val: u64) {
        self.push_const_hdr(0, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        put_nat_list(&mut self.const_buf, &[name]);
    }

    fn decl_defn_abbrev(&mut self, name: u64, lps: &[u64], ty: u64, val: u64) {
        self.push_const_hdr(1, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(1); // Abbrev
        put_var_u64(&mut self.const_buf, 0);
        self.const_buf.push(1); // Safe
        put_nat_list(&mut self.const_buf, &[name]);
    }

    fn decl_induct(&mut self, name: u64, ty: u64, ctors: &[u64]) {
        self.push_const_hdr(4, name, &[], ty);
        put_var_u64(&mut self.const_buf, 0);
        put_var_u64(&mut self.const_buf, 0);
        put_nat_list(&mut self.const_buf, &[name]);
        put_nat_list(&mut self.const_buf, ctors);
        put_var_u64(&mut self.const_buf, 0);
        self.const_buf.extend_from_slice(&[0, 0, 0]);
    }

    fn decl_ctor(&mut self, name: u64, ty: u64, induct: u64) {
        self.push_const_hdr(5, name, &[], ty);
        put_var_u64(&mut self.const_buf, induct);
        put_var_u64(&mut self.const_buf, 0);
        put_var_u64(&mut self.const_buf, 0);
        put_var_u64(&mut self.const_buf, 0);
        self.const_buf.push(0);
    }

    fn decl_rec(&mut self, name: u64, lps: &[u64], ty: u64, induct: u64, ctor: u64, rhs: u64) {
        self.push_const_hdr(6, name, lps, ty);
        put_nat_list(&mut self.const_buf, &[induct]);
        put_var_u64(&mut self.const_buf, 0);
        put_var_u64(&mut self.const_buf, 0);
        put_var_u64(&mut self.const_buf, 1);
        put_var_u64(&mut self.const_buf, 1);
        put_var_u64(&mut self.const_buf, 1);
        put_var_u64(&mut self.const_buf, ctor);
        put_var_u64(&mut self.const_buf, 0);
        put_var_u64(&mut self.const_buf, rhs);
        self.const_buf.extend_from_slice(&[0, 0]);
    }

    fn finish(&self, module: u64, extras: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(KPROOF_MAGIC);
        put_var_u64(&mut out, self.name_count);
        out.extend_from_slice(&self.name_buf);
        put_var_u64(&mut out, self.level_count);
        out.extend_from_slice(&self.level_buf);
        put_var_u64(&mut out, self.expr_count);
        out.extend_from_slice(&self.expr_buf);
        put_var_u64(&mut out, module);
        put_nat_list(&mut out, extras);
        put_var_u64(&mut out, self.const_count);
        out.extend_from_slice(&self.const_buf);
        out
    }
}

fn has_decl(arena: &GlobalArena, dotted: &str) -> bool {
    let segs: Vec<&str> = dotted.split('.').collect();
    arena
        .lookup_name_path(&segs)
        .and_then(|nid| arena.get_decl_id(nid))
        .is_some()
}

fn decl_index(arena: &GlobalArena, dotted: &str) -> usize {
    let segs: Vec<&str> = dotted.split('.').collect();
    let nid = arena
        .lookup_name_path(&segs)
        .unwrap_or_else(|| panic!("missing name {dotted}"));
    arena
        .get_decl_id(nid)
        .unwrap_or_else(|| panic!("missing decl {dotted}"))
        .0 as usize
}

// ============================================================================
// 1. 6-root Lake overlay search path: transitive import resolution & dedup
// ============================================================================

#[test]
fn six_root_lake_stack_resolves_transitive_imports_and_dedups() {
    let tmp = TempDir::new("six-roots");
    let stdlib = tmp.subdir("stdlib");
    let batteries = tmp.subdir("batteries");
    let qq = tmp.subdir("qq");
    let aesop = tmp.subdir("aesop");
    let mathlib = tmp.subdir("mathlib");
    let goldbach = tmp.subdir("goldbach");

    // stdlib
    write_mod(
        &stdlib,
        "Init.Core",
        "olean",
        &simple_pub_olean(&[], "Init.Core.prop0"),
    );
    write_mod(
        &stdlib,
        "Std.Data.HashMap",
        "olean",
        &simple_pub_olean(&["Init.Core"], "Std.Data.HashMap.tbl"),
    );

    // batteries (with .olean.private upgrading a stub + adding a private decl)
    write_mod(
        &batteries,
        "Batteries.Logic",
        "olean",
        &simple_pub_olean(&["Init.Core"], "Batteries.Logic.thm"),
    );
    {
        let mut pw = OleanBuilder::new(0x40000);
        let pub_n = pw.name("Batteries.Logic.thm");
        let priv_n = pw.name("Batteries.Logic.priv_lemma");
        let prop = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(pub_n, prop, b0);
        let p_ax = pw.axiom_info(priv_n, prop);
        write_mod(
            &batteries,
            "Batteries.Logic",
            "olean.private",
            &pw.finish_private(&[("Init.Core", [0, 1, 0])], &[(pub_n, thm), (priv_n, p_ax)]),
        );
    }
    write_mod(
        &batteries,
        "Batteries.Data.List",
        "olean",
        &simple_pub_olean(&["Batteries.Logic"], "Batteries.Data.List.len"),
    );

    // qq
    write_mod(
        &qq,
        "Qq.Macro",
        "olean",
        &simple_pub_olean(&["Init.Core", "Batteries.Logic"], "Qq.Macro.quote"),
    );

    // aesop
    write_mod(
        &aesop,
        "Aesop.Search",
        "olean",
        &simple_pub_olean(&["Batteries.Data.List", "Qq.Macro"], "Aesop.Search.rule"),
    );

    // mathlib
    write_mod(
        &mathlib,
        "Mathlib.Init",
        "olean",
        &simple_pub_olean(
            &["Batteries.Logic", "Qq.Macro", "Aesop.Search"],
            "Mathlib.Init.ready",
        ),
    );
    write_mod(
        &mathlib,
        "Mathlib.NumberTheory.Primes",
        "olean",
        &simple_pub_olean(
            &["Mathlib.Init", "Std.Data.HashMap"],
            "Mathlib.NumberTheory.Primes.inf",
        ),
    );

    // goldbach (with duplicate import of Mathlib.Init)
    write_mod(
        &goldbach,
        "ResearchSupport.Defs",
        "olean",
        &simple_pub_olean(&["Mathlib.Init"], "ResearchSupport.Defs.evenGt2"),
    );
    write_mod(
        &goldbach,
        "Conjectures.Goldbach.Main",
        "olean",
        &simple_pub_olean(
            &[
                "Mathlib.NumberTheory.Primes",
                "ResearchSupport.Defs",
                "Batteries.Logic",
                "Mathlib.Init",
            ],
            "Conjectures.Goldbach.Main.conj",
        ),
    );

    let mut search = OleanSearchPath::new([&goldbach, &mathlib, &aesop, &qq, &batteries]);
    search.push(&stdlib);

    let entries = [
        "Conjectures.Goldbach.Main",
        "ResearchSupport.Defs",
        "Conjectures.Goldbach.Main",
    ];

    for threads in [1, 2, 4] {
        let (arena, sum) =
            load_module_closure_with_private(&search, &entries, LoadOptions::default(), threads)
                .unwrap();
        assert_eq!(sum.modules, 10);
        assert_eq!(sum.private_files_loaded, 1);
        assert_eq!(sum.upgraded_stubs, 1);
        assert_eq!(arena.num_decls(), 11);

        let unique: HashSet<&str> = sum.load_order.iter().map(String::as_str).collect();
        assert_eq!(unique.len(), 10);
        let pos = |m: &str| sum.load_order.iter().position(|x| x == m).unwrap();
        assert_eq!(pos("Init.Core"), 0);
        assert!(pos("Batteries.Logic") < pos("Batteries.Data.List"));
        assert!(pos("Batteries.Data.List") < pos("Aesop.Search"));
        assert!(pos("Batteries.Logic") < pos("Qq.Macro"));
        assert!(pos("Qq.Macro") < pos("Aesop.Search"));
        assert!(pos("Aesop.Search") < pos("Mathlib.Init"));
        assert!(pos("Std.Data.HashMap") < pos("Mathlib.NumberTheory.Primes"));
        assert!(pos("Mathlib.Init") < pos("ResearchSupport.Defs"));
        assert!(pos("Mathlib.NumberTheory.Primes") < pos("Conjectures.Goldbach.Main"));
        assert!(pos("ResearchSupport.Defs") < pos("Conjectures.Goldbach.Main"));

        assert!(has_decl(&arena, "Batteries.Logic.priv_lemma"));
        assert!(has_decl(&arena, "Conjectures.Goldbach.Main.conj"));
    }

    let (pub_arena, pub_sum) =
        load_module_closure(&search, &entries, LoadOptions::default()).unwrap();
    let (par_arena, par_sum) =
        load_module_closure_parallel(&search, &entries, LoadOptions::default(), 4).unwrap();
    assert_eq!(pub_sum.modules, 10);
    assert_eq!(pub_sum.load_order, par_sum.load_order);
    assert_eq!(pub_arena.num_decls(), 10);
    assert_eq!(par_arena.num_decls(), 10);
}

// ============================================================================
// 2. Shadowing precedence across roots & cross-root sidecar isolation
// ============================================================================

#[test]
fn earlier_root_shadows_same_named_module_and_isolates_private_sidecar() {
    let tmp = TempDir::new("shadowing");
    let override_root = tmp.subdir("override");
    let fallback_root = tmp.subdir("fallback");

    // override_root: Mathlib.Init has public + private (no broken dep).
    let override_pub_path = write_mod(
        &override_root,
        "Mathlib.Init",
        "olean",
        &simple_pub_olean(&[], "Mathlib.override_pub"),
    );
    let override_priv_path = {
        let mut pw = OleanBuilder::new(0x40000);
        let pub_n = pw.name("Mathlib.override_pub");
        let priv_n = pw.name("Mathlib.override_priv");
        let prop = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(pub_n, prop, b0);
        let p_ax = pw.axiom_info(priv_n, prop);
        write_mod(
            &override_root,
            "Mathlib.Init",
            "olean.private",
            &pw.finish_private(&[], &[(pub_n, thm), (priv_n, p_ax)]),
        )
    };

    // fallback_root: Mathlib.Init imports an unresolvable module and defines fallback_pub.
    write_mod(
        &fallback_root,
        "Mathlib.Init",
        "olean",
        &simple_pub_olean(&["ShadowedMissingDep"], "Mathlib.fallback_pub"),
    );

    // Cross-root sidecar isolation: override_root provides Conjectures.Bridge WITHOUT `.olean.private`,
    // while fallback_root provides BOTH `.olean` and `.olean.private` (which must NOT bleed across).
    let bridge_override_path = write_mod(
        &override_root,
        "Conjectures.Bridge",
        "olean",
        &simple_pub_olean(&["Mathlib.Init"], "Bridge.override_ax"),
    );
    write_mod(
        &fallback_root,
        "Conjectures.Bridge",
        "olean",
        &simple_pub_olean(&[], "Bridge.fallback_ax"),
    );
    write_mod(
        &fallback_root,
        "Conjectures.Bridge",
        "olean.private",
        &simple_pub_olean(&[], "Bridge.leaked_fallback_priv"),
    );

    let search = OleanSearchPath::new([&override_root, &fallback_root]);
    assert_eq!(
        search.resolve("Mathlib.Init").unwrap(),
        fs::canonicalize(&override_pub_path).unwrap()
    );
    assert_eq!(
        search.resolve("Conjectures.Bridge").unwrap(),
        fs::canonicalize(&bridge_override_path).unwrap()
    );

    let (arena, sum) = load_module_closure_with_private(
        &search,
        &["Conjectures.Bridge"],
        LoadOptions::default(),
        4,
    )
    .unwrap();
    assert_eq!(sum.load_order, ["Mathlib.Init", "Conjectures.Bridge"]);
    assert_eq!(sum.private_files_loaded, 1);
    assert_eq!(sum.upgraded_stubs, 1);
    assert!(has_decl(&arena, "Mathlib.override_pub"));
    assert!(has_decl(&arena, "Mathlib.override_priv"));
    assert!(has_decl(&arena, "Bridge.override_ax"));
    assert!(!has_decl(&arena, "Mathlib.fallback_pub"));
    assert!(!has_decl(&arena, "Bridge.fallback_ax"));
    assert!(!has_decl(&arena, "Bridge.leaked_fallback_priv"));
    let expected_bytes = fs::metadata(&override_pub_path).unwrap().len()
        + fs::metadata(&override_priv_path).unwrap().len()
        + fs::metadata(&bridge_override_path).unwrap().len();
    assert_eq!(sum.total_bytes, expected_bytes);

    // Reversing root order flips precedence so fallback_root's `ShadowedMissingDep` is seen.
    let reversed = OleanSearchPath::new([&fallback_root, &override_root]);
    let err =
        load_module_closure_with_private(&reversed, &["Mathlib.Init"], LoadOptions::default(), 2)
            .unwrap_err();
    assert_eq!(err.code, "olean_missing_module");
    assert!(err.detail.contains("ShadowedMissingDep"), "{err}");
}

// ============================================================================
// 3. OleanSearchPath splitting (:` / empty segments / dup roots) & fault tolerance
// ============================================================================

#[test]
fn lean_path_splitting_empty_segments_duplicate_roots_and_missing_root_tolerance() {
    let _guard = LEAN_PATH_LOCK.lock().expect("lean path lock");
    let tmp = TempDir::new("lean-path");
    let root_a = tmp.subdir("root_a");
    let root_b = tmp.subdir("root_b");
    let missing1 = tmp.0.join("missing_dir_1");
    let missing2 = tmp.0.join("missing_dir_2");
    let reg_file = tmp.0.join("not_a_dir.txt");
    fs::write(&reg_file, b"not a directory").unwrap();

    #[cfg(unix)]
    let dangling = {
        let d = tmp.0.join("dangling_root");
        std::os::unix::fs::symlink(tmp.0.join("never_existed"), &d).unwrap();
        d
    };
    #[cfg(not(unix))]
    let dangling = tmp.0.join("missing_dir_3");

    write_mod(
        &root_a,
        "Shared.Core",
        "olean",
        &simple_pub_olean(&[], "Shared.from_a"),
    );
    write_mod(
        &root_b,
        "Shared.Core",
        "olean",
        &simple_pub_olean(&["MustNotLoad"], "Shared.from_b"),
    );
    write_mod(
        &root_b,
        "Goldbach.Top",
        "olean",
        &simple_pub_olean(&["Shared.Core"], "Goldbach.top"),
    );

    // Empty segments (`::`, leading/trailing `:`), missing roots, dangling symlink root, and duplicate `root_a`.
    let raw_lean_path = if cfg!(unix) {
        OsString::from(format!(
            ":{}::{}::{}::{}:{}:{}:",
            missing1.display(),
            dangling.display(),
            root_a.display(),
            root_b.display(),
            root_a.display(),
            missing2.display(),
        ))
    } else {
        env::join_paths([&missing1, &dangling, &root_a, &root_b, &root_a, &missing2]).unwrap()
    };

    let search = {
        let _env_guard = LeanPathEnvGuard::set(&raw_lean_path);
        OleanSearchPath::from_lean_path()
    };

    let (arena, sum) = load_module_closure_with_private(
        &search,
        &["Goldbach.Top", "Shared.Core"],
        LoadOptions::default(),
        4,
    )
    .unwrap();
    assert_eq!(sum.load_order, ["Shared.Core", "Goldbach.Top"]);
    assert_eq!(sum.modules, 2);
    assert_eq!(arena.num_decls(), 2);
    assert!(has_decl(&arena, "Shared.from_a"));
    assert!(!has_decl(&arena, "Shared.from_b"));

    // Only empty segments / missing roots -> cleanly yields olean_missing_module without panic.
    let empty_only = {
        let empty_raw = if cfg!(unix) {
            OsString::from(":::")
        } else {
            OsString::from(";;;")
        };
        let _env_guard = LeanPathEnvGuard::set(&empty_raw);
        OleanSearchPath::from_lean_path()
    };
    assert_eq!(
        empty_only.resolve("Goldbach.Top").unwrap_err().code,
        "olean_missing_module"
    );
    assert_eq!(
        OleanSearchPath::new(Vec::<PathBuf>::new())
            .resolve("Goldbach.Top")
            .unwrap_err()
            .code,
        "olean_missing_module"
    );

    // Regular file used as a search root returns a clean olean_io error (no panic).
    let file_root = OleanSearchPath::new([&reg_file, &root_a]);
    let file_err = file_root.resolve("Shared.Core").unwrap_err();
    assert_eq!(file_err.code, "olean_io");
    let load_err =
        load_module_closure_with_private(&file_root, &["Shared.Core"], LoadOptions::default(), 1)
            .expect_err("loader must reject a regular file as a search root");
    assert_eq!(load_err.code, "olean_io");

    // Invalid module components rejected uniformly.
    for bad in [
        "",
        "A..B",
        ".Goldbach",
        "Goldbach.",
        "../Escape",
        "A/B",
        "A\\B",
        "C:Foo",
        "A.NUL",
    ] {
        assert_eq!(
            search.resolve(bad).unwrap_err().code,
            "olean_module_name",
            "{bad}"
        );
    }
}

// ============================================================================
// 4. `.olean.private` discovering & loading cross-root `private import` (isModule = true)
// ============================================================================

#[test]
fn private_import_in_olean_private_discovers_and_loads_module_from_another_root() {
    let tmp = TempDir::new("priv-import-xroot");
    let goldbach = tmp.subdir("goldbach");
    let mathlib = tmp.subdir("mathlib");
    let batteries = tmp.subdir("batteries");
    let aesop = tmp.subdir("aesop");
    let stdlib = tmp.subdir("stdlib");

    // stdlib: Stdlib.DeepSecret (only reachable via Batteries.PrivateOnly's `.olean.private`)
    write_mod(
        &stdlib,
        "Stdlib.DeepSecret",
        "olean",
        &simple_pub_olean(&[], "Stdlib.deep_secret"),
    );

    // aesop: Aesop.MetaPrivateOnly (meta private import from Goldbach.Theorem)
    write_mod(
        &aesop,
        "Aesop.MetaPrivateOnly",
        "olean",
        &simple_pub_olean(&[], "Aesop.meta_priv"),
    );

    // mathlib: Mathlib.Pub (public import of Goldbach.Theorem)
    write_mod(
        &mathlib,
        "Mathlib.Pub",
        "olean",
        &simple_pub_olean(&[], "Mathlib.pub_ok"),
    );

    // batteries: Batteries.PrivateOnly (pub + private importing Stdlib.DeepSecret)
    {
        let mut w = OleanBuilder::new(0x10000);
        let n = w.name("Batteries.priv_only_pub");
        let prop = w.expr_sort(1);
        let ax = w.axiom_info(n, prop);
        write_mod(
            &batteries,
            "Batteries.PrivateOnly",
            "olean",
            &w.finish_public(&[], &[(n, ax)]),
        );

        let mut pw = OleanBuilder::new(0x40000);
        let n_p = pw.name("Batteries.priv_only_pub");
        let n_helper = pw.name("Batteries.deep_helper");
        let prop_p = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(n_p, prop_p, b0);
        let h_ax = pw.axiom_info(n_helper, prop_p);
        write_mod(
            &batteries,
            "Batteries.PrivateOnly",
            "olean.private",
            &pw.finish_private(
                &[("Stdlib.DeepSecret", [0, 0, 0])],
                &[(n_p, thm), (n_helper, h_ax)],
            ),
        );
    }

    // goldbach: Goldbach.Theorem (isModule = true; public imports Mathlib.Pub; private imports Batteries.PrivateOnly & Aesop.MetaPrivateOnly)
    {
        let mut w = OleanBuilder::new(0x10000);
        let n = w.name("Goldbach.main_thm");
        let prop = w.expr_sort(1);
        let ax = w.axiom_info(n, prop);
        write_mod(
            &goldbach,
            "Goldbach.Theorem",
            "olean",
            &w.finish_public(&["Mathlib.Pub"], &[(n, ax)]),
        );

        let mut pw = OleanBuilder::new(0x40000);
        let n_p = pw.name("Goldbach.main_thm");
        let n_priv = pw.name("Goldbach.priv_witness");
        let prop_p = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(n_p, prop_p, b0);
        let p_ax = pw.axiom_info(n_priv, prop_p);
        write_mod(
            &goldbach,
            "Goldbach.Theorem",
            "olean.private",
            &pw.finish_private(
                &[
                    ("Mathlib.Pub", [0, 1, 0]),
                    ("Batteries.PrivateOnly", [0, 0, 0]),
                    ("Aesop.MetaPrivateOnly", [1, 0, 0]),
                ],
                &[(n_p, thm), (n_priv, p_ax)],
            ),
        );
    }

    let search = OleanSearchPath::new([&goldbach, &mathlib, &batteries, &aesop, &stdlib]);

    for threads in [1, 4] {
        let (arena, sum) = load_module_closure_with_private(
            &search,
            &["Goldbach.Theorem"],
            LoadOptions::default(),
            threads,
        )
        .unwrap();
        assert_eq!(sum.modules, 5);
        assert_eq!(sum.private_files_loaded, 2);
        assert_eq!(sum.upgraded_stubs, 2);
        let pos = |m: &str| sum.load_order.iter().position(|x| x == m).unwrap();
        assert!(pos("Stdlib.DeepSecret") < pos("Batteries.PrivateOnly"));
        assert!(pos("Batteries.PrivateOnly") < pos("Goldbach.Theorem"));
        assert!(pos("Aesop.MetaPrivateOnly") < pos("Goldbach.Theorem"));
        assert!(pos("Mathlib.Pub") < pos("Goldbach.Theorem"));

        for d in [
            "Stdlib.deep_secret",
            "Aesop.meta_priv",
            "Mathlib.pub_ok",
            "Batteries.deep_helper",
            "Goldbach.priv_witness",
        ] {
            assert!(has_decl(&arena, d), "missing {d}");
        }
    }

    // public_only path does NOT pull in cross-root `private import` modules.
    let (pub_arena, pub_sum) =
        load_module_closure_parallel(&search, &["Goldbach.Theorem"], LoadOptions::default(), 4)
            .unwrap();
    assert_eq!(pub_sum.load_order, ["Mathlib.Pub", "Goldbach.Theorem"]);
    assert!(!has_decl(&pub_arena, "Batteries.priv_only_pub"));
    assert!(!has_decl(&pub_arena, "Stdlib.deep_secret"));
    assert!(!has_decl(&pub_arena, "Aesop.meta_priv"));
}

// ============================================================================
// 5. Cross-root diamond dependency: single-load dedup & topo_sort_olean_arena
// ============================================================================

#[test]
fn cross_root_diamond_loads_once_and_toposorts_correctly() {
    let tmp = TempDir::new("diamond-topo");
    let stdlib = tmp.subdir("stdlib");
    let mathlib = tmp.subdir("mathlib");
    let batteries = tmp.subdir("batteries");
    let goldbach = tmp.subdir("goldbach");

    // Stdlib.Core: `Core.idProp : ∀ (X : Prop), X → X` and `Core.P : Prop`, emitted in REVERSE order.
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Core.P");
        let n_id = w.name("Core.idProp");
        let n_x = w.name("X");
        let n_h = w.name("h");
        let prop = w.expr_sort(1);
        let b0 = w.expr_bvar(0);
        let b1 = w.expr_bvar(1);
        let ty_inner = w.expr_forall(n_h, b0, b1);
        let ty_id = w.expr_forall(n_x, prop, ty_inner);
        let lam_inner = w.expr_lam(n_h, b0, b0);
        let val_id = w.expr_lam(n_x, prop, lam_inner);
        let def_id = w.def_info(n_id, ty_id, val_id);

        let n_id_use = w.name("Core.useP");
        let p_const = w.expr_const(n_p);
        let id_const = w.expr_const(n_id);
        let ty_use = w.expr_forall(n_h, p_const, p_const);
        let inner_use = w.expr_app(id_const, p_const);
        let app_use = w.expr_app(inner_use, b0);
        let lam_use = w.expr_lam(n_h, p_const, app_use);
        let thm_use = w.thm_info(n_id_use, ty_use, lam_use);

        let ax_p = w.axiom_info(n_p, prop);
        // Deliberately scrambled reverse order: useP -> idProp -> P.
        write_mod(
            &stdlib,
            "Stdlib.Core",
            "olean",
            &w.finish_public(&[], &[(n_id_use, thm_use), (n_id, def_id), (n_p, ax_p)]),
        );
    }

    // Mathlib.A imports Stdlib.Core; declares `Mathlib.a_wrap` BEFORE `Mathlib.a_base`.
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Core.P");
        let n_id = w.name("Core.idProp");
        let n_h = w.name("h");
        let n_ab = w.name("Mathlib.a_base");
        let n_aw = w.name("Mathlib.a_wrap");
        let p_c = w.expr_const(n_p);
        let id_c = w.expr_const(n_id);
        let b0 = w.expr_bvar(0);
        let ty = w.expr_forall(n_h, p_c, p_c);
        let ab_body = w_app(&mut w, id_c, p_c, b0);
        let ab_val = w.expr_lam(n_h, p_c, ab_body);
        let ab_thm = w.thm_info(n_ab, ty, ab_val);
        let ab_c = w.expr_const(n_ab);
        let aw_body = w.expr_app(ab_c, b0);
        let aw_val = w.expr_lam(n_h, p_c, aw_body);
        let aw_thm = w.thm_info(n_aw, ty, aw_val);
        write_mod(
            &mathlib,
            "Mathlib.A",
            "olean",
            &w.finish_public(&["Stdlib.Core"], &[(n_aw, aw_thm), (n_ab, ab_thm)]),
        );
    }

    // Batteries.B imports Stdlib.Core; public stub upgraded in `.olean.private`.
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Core.P");
        let n_h = w.name("h");
        let n_b = w.name("Batteries.b_thm");
        let p_c = w.expr_const(n_p);
        let ty = w.expr_forall(n_h, p_c, p_c);
        let ax = w.axiom_info(n_b, ty);
        write_mod(
            &batteries,
            "Batteries.B",
            "olean",
            &w.finish_public(&["Stdlib.Core"], &[(n_b, ax)]),
        );

        let mut pw = OleanBuilder::new(0x40000);
        let n_p = pw.name("Core.P");
        let n_id = pw.name("Core.idProp");
        let n_h = pw.name("h");
        let n_b = pw.name("Batteries.b_thm");
        let p_c = pw.expr_const(n_p);
        let id_c = pw.expr_const(n_id);
        let b0 = pw.expr_bvar(0);
        let ty = pw.expr_forall(n_h, p_c, p_c);
        let body = w_app(&mut pw, id_c, p_c, b0);
        let val = pw.expr_lam(n_h, p_c, body);
        let thm = pw.thm_info(n_b, ty, val);
        write_mod(
            &batteries,
            "Batteries.B",
            "olean.private",
            &pw.finish_private(&[("Stdlib.Core", [0, 1, 0])], &[(n_b, thm)]),
        );
    }

    // Goldbach imports Mathlib.A & Batteries.B, with scrambled internal order.
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Core.P");
        let n_aw = w.name("Mathlib.a_wrap");
        let n_b = w.name("Batteries.b_thm");
        let n_h = w.name("h");
        let n_g1 = w.name("Goldbach.sub");
        let n_g2 = w.name("Goldbach.top");
        let p_c = w.expr_const(n_p);
        let aw_c = w.expr_const(n_aw);
        let b_c = w.expr_const(n_b);
        let g1_c = w.expr_const(n_g1);
        let b0 = w.expr_bvar(0);
        let ty = w.expr_forall(n_h, p_c, p_c);
        let g1_inner = w.expr_app(aw_c, b0);
        let g1_outer = w.expr_app(b_c, g1_inner);
        let g1_val = w.expr_lam(n_h, p_c, g1_outer);
        let g2_body = w.expr_app(g1_c, b0);
        let g2_val = w.expr_lam(n_h, p_c, g2_body);
        let g1_thm = w.thm_info(n_g1, ty, g1_val);
        let g2_thm = w.thm_info(n_g2, ty, g2_val);
        write_mod(
            &goldbach,
            "Goldbach",
            "olean",
            &w.finish_public(
                &["Mathlib.A", "Batteries.B"],
                &[(n_g2, g2_thm), (n_g1, g1_thm)],
            ),
        );
    }

    let search = OleanSearchPath::new([&goldbach, &mathlib, &batteries, &stdlib]);
    for threads in [1, 2, 4] {
        let (mut arena, sum) = load_module_closure_with_private(
            &search,
            &["Goldbach", "Mathlib.A", "Stdlib.Core"],
            LoadOptions::default(),
            threads,
        )
        .unwrap();
        assert_eq!(sum.modules, 4);
        assert_eq!(sum.load_order[0], "Stdlib.Core");
        assert_eq!(sum.load_order[3], "Goldbach");
        let unique: HashSet<&str> = sum.load_order.iter().map(String::as_str).collect();
        assert_eq!(unique.len(), 4);
        assert_eq!(arena.num_decls(), 8);

        // Per-shard topo-sort in `load_parts` already restores intra-module declaration order,
        // and calling `topo_sort_olean_arena` on the merged closure is idempotent.
        topo_sort_olean_arena(&mut arena).unwrap();
        assert!(decl_index(&arena, "Core.P") < decl_index(&arena, "Core.useP"));
        assert!(decl_index(&arena, "Core.idProp") < decl_index(&arena, "Core.useP"));
        assert!(decl_index(&arena, "Mathlib.a_base") < decl_index(&arena, "Mathlib.a_wrap"));
        assert!(decl_index(&arena, "Mathlib.a_wrap") < decl_index(&arena, "Goldbach.sub"));
        assert!(decl_index(&arena, "Batteries.b_thm") < decl_index(&arena, "Goldbach.sub"));
        assert!(decl_index(&arena, "Goldbach.sub") < decl_index(&arena, "Goldbach.top"));

        let (outcome, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        assert!(matches!(outcome, KernelOutcome::Accepted), "{outcome:?}");
        assert_eq!(stats.safe_checked, 8);
    }
}

fn w_app(w: &mut OleanBuilder, f: u64, a1: u64, a2: u64) -> u64 {
    let t = w.expr_app(f, a1);
    w.expr_app(t, a2)
}

// ============================================================================
// 6. Symlink escape interception in multi-root search paths
// ============================================================================

#[cfg(unix)]
#[test]
fn multi_root_symlink_escapes_are_blocked() {
    let tmp = TempDir::new("symlink-escape");
    let root1 = tmp.subdir("stdlib");
    let root2 = tmp.subdir("mathlib");
    let root3 = tmp.subdir("goldbach");
    let outside = tmp.subdir("outside");

    let valid_r1 = write_mod(
        &root1,
        "Stdlib.Valid",
        "olean",
        &simple_pub_olean(&[], "Std.ok"),
    );
    let real_r2 = write_mod(
        &root2,
        "Mathlib.Real",
        "olean",
        &simple_pub_olean(&[], "Mathlib.real"),
    );
    let evil_out = write_mod(
        &outside,
        "Evil",
        "olean",
        &simple_pub_olean(&[], "Outside.evil"),
    );

    // Intra-root symlink strictly inside `root2` is valid.
    std::os::unix::fs::symlink(&real_r2, root2.join("Mathlib").join("Alias.olean")).unwrap();

    // Escape 1: leaf symlink in root2 -> outside.
    std::os::unix::fs::symlink(&evil_out, root2.join("Mathlib").join("EscOutside.olean")).unwrap();
    // Escape 2: cross-root leaf symlink in root2 -> root1 (still outside root2's canonical root!).
    std::os::unix::fs::symlink(&valid_r1, root2.join("Mathlib").join("EscCrossRoot.olean"))
        .unwrap();
    // Escape 3: directory symlink in root2 -> outside, imported from root3.
    std::os::unix::fs::symlink(&outside, root2.join("Mathlib").join("EscDir")).unwrap();
    write_mod(
        &root3,
        "Goldbach.BadImport",
        "olean",
        &simple_pub_olean(&["Mathlib.EscDir.Evil"], "Goldbach.bad"),
    );

    // Escape 4: `.olean.private` sidecar symlink escaping outside module directory.
    let mut pw = OleanBuilder::new(0x40000);
    let pn = pw.name("Sidecar.evil");
    let prop = pw.expr_sort(1);
    let pax = pw.axiom_info(pn, prop);
    let outside_priv = outside.join("evil.olean.private");
    fs::write(&outside_priv, pw.finish_private(&[], &[(pn, pax)])).unwrap();
    write_mod(
        &root2,
        "Mathlib.Good",
        "olean",
        &simple_pub_olean(&[], "Mathlib.good"),
    );
    std::os::unix::fs::symlink(
        &outside_priv,
        root2.join("Mathlib").join("Good.olean.private"),
    )
    .unwrap();

    let search = OleanSearchPath::new([&root1, &root2, &root3]);

    // Intra-root alias resolves & loads cleanly.
    let (alias_arena, alias_sum) =
        load_module_closure_with_private(&search, &["Mathlib.Alias"], LoadOptions::default(), 2)
            .unwrap();
    assert_eq!(alias_sum.load_order, ["Mathlib.Alias"]);
    assert!(has_decl(&alias_arena, "Mathlib.real"));

    for entry in [
        "Mathlib.EscOutside",
        "Mathlib.EscCrossRoot",
        "Goldbach.BadImport",
    ] {
        for err in [
            load_module_closure(&search, &[entry], LoadOptions::default()).unwrap_err(),
            load_module_closure_parallel(&search, &[entry], LoadOptions::default(), 4).unwrap_err(),
            load_module_closure_with_private(&search, &[entry], LoadOptions::default(), 4)
                .unwrap_err(),
        ] {
            assert_eq!(err.code, "olean_path_escape", "entry={entry}: {err}");
        }
    }

    let priv_err =
        load_module_closure_with_private(&search, &["Mathlib.Good"], LoadOptions::default(), 4)
            .unwrap_err();
    assert_eq!(priv_err.code, "olean_path_escape", "{priv_err}");
}

// ============================================================================
// 7. Missing `.olean.private` fallback compatibility & `public_only` toggle
// ============================================================================

#[test]
fn missing_private_sidecar_fallback_and_public_only_toggle() {
    let tmp = TempDir::new("pub-only-toggle");
    let stdlib = tmp.subdir("stdlib");
    let batteries = tmp.subdir("batteries");
    let goldbach = tmp.subdir("goldbach");

    // stdlib: v2 `.olean` without `.olean.private`, plus a v2 private-only dep,
    // and a v1 `.olean` module pair to verify legacy v1 fallback across roots as well.
    write_mod(
        &stdlib,
        "Std.PubOnly",
        "olean",
        &simple_pub_olean(&[], "Std.pub_only"),
    );
    {
        let mut w = OleanBuilder::new_v1(0x10000, b'a');
        let n = w.name("Std.v1_pub");
        let prop = w.expr_sort(1);
        let ax = w.axiom_info(n, prop);
        write_mod(
            &stdlib,
            "Std.V1Mod",
            "olean",
            &w.finish_raw(None, &[], &[(n, ax)]),
        );

        let mut w2 = OleanBuilder::new_v1(0x10000, b'a');
        let n2 = w2.name("Goldbach.v1_top");
        let prop2 = w2.expr_sort(1);
        let ax2 = w2.axiom_info(n2, prop2);
        write_mod(
            &goldbach,
            "Goldbach.V1Top",
            "olean",
            &w2.finish_raw(None, &[("Std.V1Mod", &[1])], &[(n2, ax2)]),
        );
    }
    write_mod(
        &stdlib,
        "Std.PrivOnlyDep",
        "olean",
        &simple_pub_olean(&[], "Std.priv_only_dep"),
    );

    // batteries: v2 `.olean` + `.olean.private` (adds Std.PrivOnlyDep + upgrades stub).
    {
        let mut w = OleanBuilder::new(0x10000);
        let n = w.name("Bat.upgradable");
        let prop = w.expr_sort(1);
        let ax = w.axiom_info(n, prop);
        write_mod(
            &batteries,
            "Batteries.Mixed",
            "olean",
            &w.finish_public(&[], &[(n, ax)]),
        );

        let mut pw = OleanBuilder::new(0x40000);
        let n_p = pw.name("Bat.upgradable");
        let n_priv = pw.name("Bat.priv_only_decl");
        let prop_p = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(n_p, prop_p, b0);
        let p_ax = pw.axiom_info(n_priv, prop_p);
        write_mod(
            &batteries,
            "Batteries.Mixed",
            "olean.private",
            &pw.finish_private(
                &[("Std.PrivOnlyDep", [0, 0, 0])],
                &[(n_p, thm), (n_priv, p_ax)],
            ),
        );
    }

    // goldbach: v2 `.olean` WITHOUT `.olean.private`.
    write_mod(
        &goldbach,
        "Goldbach.Top",
        "olean",
        &simple_pub_olean(&["Std.PubOnly", "Batteries.Mixed"], "Goldbach.top_pub"),
    );

    let search = OleanSearchPath::new([&goldbach, &batteries, &stdlib]);

    // Legacy v1 multi-root fallback without `.olean.private`.
    let (v1_arena, v1_sum) =
        load_module_closure_with_private(&search, &["Goldbach.V1Top"], LoadOptions::default(), 2)
            .unwrap();
    assert_eq!(v1_sum.load_order, ["Std.V1Mod", "Goldbach.V1Top"]);
    assert_eq!(v1_sum.private_files_loaded, 0);
    assert!(has_decl(&v1_arena, "Std.v1_pub"));
    assert!(has_decl(&v1_arena, "Goldbach.v1_top"));

    // Helper mirroring `src/main.rs`'s `--public-only` branch.
    let load_with_toggle = |public_only: bool| {
        if public_only {
            let (arena, base) =
                load_module_closure_parallel(&search, &["Goldbach.Top"], LoadOptions::default(), 4)
                    .unwrap();
            (arena, base, 0usize, 0usize)
        } else {
            let (arena, priv_sum) = load_module_closure_with_private(
                &search,
                &["Goldbach.Top"],
                LoadOptions::default(),
                4,
            )
            .unwrap();
            (
                arena,
                priv_sum.base,
                priv_sum.private_files_loaded,
                priv_sum.upgraded_stubs,
            )
        }
    };

    // public_only = false: missing sidecars in stdlib/goldbach fall back cleanly; batteries sidecar loads.
    let (full_arena, full_sum, priv_loaded, upgrades) = load_with_toggle(false);
    assert_eq!(full_sum.modules, 4);
    assert_eq!(priv_loaded, 1);
    assert_eq!(upgrades, 1);
    assert!(has_decl(&full_arena, "Std.priv_only_dep"));
    assert!(has_decl(&full_arena, "Bat.priv_only_decl"));
    let upg_id = full_arena
        .get_decl_id(full_arena.lookup_name_path(&["Bat", "upgradable"]).unwrap())
        .unwrap();
    assert!(matches!(full_arena.get_decl(upg_id), Decl::Theorem { .. }));

    // public_only = true: skips `.olean.private`, keeps axiom stub & avoids Std.PrivOnlyDep.
    let (pub_arena, pub_sum, pub_priv, pub_upg) = load_with_toggle(true);
    assert_eq!(pub_sum.modules, 3);
    assert_eq!((pub_priv, pub_upg), (0, 0));
    assert!(!has_decl(&pub_arena, "Std.priv_only_dep"));
    assert!(!has_decl(&pub_arena, "Bat.priv_only_decl"));
    let stub_id = pub_arena
        .get_decl_id(pub_arena.lookup_name_path(&["Bat", "upgradable"]).unwrap())
        .unwrap();
    assert!(matches!(pub_arena.get_decl(stub_id), Decl::Axiom { .. }));
}

// ============================================================================
// 8. Multi-root `.olean` + `.kproof` overlay -> topo_sort -> kernel check
// ============================================================================

#[test]
fn multi_root_olean_plus_kproof_end_to_end_toposort_and_check() {
    let tmp = TempDir::new("olean-kproof-e2e");
    let stdlib = tmp.subdir("stdlib");
    let mathlib = tmp.subdir("mathlib");
    let goldbach = tmp.subdir("goldbach");

    // Root 1 (stdlib): `Std.Logic` with `Std.P : Prop`, `Std.Q : Prop`, `Std.pq : Std.P -> Std.Q`,
    // and `Std.idProp : ∀ (X : Prop), X → X` (stub in `.olean`, upgraded to Definition in `.olean.private`).
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Std.P");
        let n_q = w.name("Std.Q");
        let n_pq = w.name("Std.pq");
        let n_id = w.name("Std.idProp");
        let n_x = w.name("X");
        let n_h = w.name("h");
        let prop = w.expr_sort(1);
        let p_c = w.expr_const(n_p);
        let q_c = w.expr_const(n_q);
        let pq_ty = w.expr_forall(n_h, p_c, q_c);
        let b0 = w.expr_bvar(0);
        let b1 = w.expr_bvar(1);
        let id_inner = w.expr_forall(n_h, b0, b1);
        let id_ty = w.expr_forall(n_x, prop, id_inner);

        let ax_p = w.axiom_info(n_p, prop);
        let ax_q = w.axiom_info(n_q, prop);
        let ax_pq = w.axiom_info(n_pq, pq_ty);
        let ax_id = w.axiom_info(n_id, id_ty);
        write_mod(
            &stdlib,
            "Std.Logic",
            "olean",
            &w.finish_public(
                &[],
                &[(n_p, ax_p), (n_q, ax_q), (n_pq, ax_pq), (n_id, ax_id)],
            ),
        );

        let mut pw = OleanBuilder::new(0x40000);
        let n_p = pw.name("Std.P");
        let n_q = pw.name("Std.Q");
        let n_pq = pw.name("Std.pq");
        let n_id = pw.name("Std.idProp");
        let n_x = pw.name("X");
        let n_h = pw.name("h");
        let prop = pw.expr_sort(1);
        let p_c = pw.expr_const(n_p);
        let q_c = pw.expr_const(n_q);
        let pq_ty = pw.expr_forall(n_h, p_c, q_c);
        let b0 = pw.expr_bvar(0);
        let b1 = pw.expr_bvar(1);
        let id_inner = pw.expr_forall(n_h, b0, b1);
        let id_ty = pw.expr_forall(n_x, prop, id_inner);
        let id_lam_inner = pw.expr_lam(n_h, b0, b0);
        let id_val = pw.expr_lam(n_x, prop, id_lam_inner);

        let ax_p = pw.axiom_info(n_p, prop);
        let ax_q = pw.axiom_info(n_q, prop);
        let ax_pq = pw.axiom_info(n_pq, pq_ty);
        let def_id = pw.def_info(n_id, id_ty, id_val);
        write_mod(
            &stdlib,
            "Std.Logic",
            "olean.private",
            &pw.finish_private(
                &[],
                &[(n_p, ax_p), (n_q, ax_q), (n_pq, ax_pq), (n_id, def_id)],
            ),
        );
    }

    // Root 2 (mathlib): `Mathlib.Bridge` imports `Std.Logic`.
    // Public: `Mathlib.liftP : Std.P -> Std.P` (Axiom stub), Private: upgraded Theorem + `Mathlib.priv_wrap : Std.Q -> Std.Q`.
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Std.P");
        let n_lift = w.name("Mathlib.liftP");
        let n_h = w.name("h");
        let p_c = w.expr_const(n_p);
        let lift_ty = w.expr_forall(n_h, p_c, p_c);
        let ax_lift = w.axiom_info(n_lift, lift_ty);
        write_mod(
            &mathlib,
            "Mathlib.Bridge",
            "olean",
            &w.finish_public(&["Std.Logic"], &[(n_lift, ax_lift)]),
        );

        let mut pw = OleanBuilder::new(0x40000);
        let n_p = pw.name("Std.P");
        let n_q = pw.name("Std.Q");
        let n_id = pw.name("Std.idProp");
        let n_lift = pw.name("Mathlib.liftP");
        let n_pw = pw.name("Mathlib.priv_wrap");
        let n_h = pw.name("h");
        let p_c = pw.expr_const(n_p);
        let q_c = pw.expr_const(n_q);
        let id_c = pw.expr_const(n_id);
        let b0 = pw.expr_bvar(0);
        let lift_ty = pw.expr_forall(n_h, p_c, p_c);
        let lift_body = w_app(&mut pw, id_c, p_c, b0);
        let lift_val = pw.expr_lam(n_h, p_c, lift_body);
        let wrap_ty = pw.expr_forall(n_h, q_c, q_c);
        let wrap_body = w_app(&mut pw, id_c, q_c, b0);
        let wrap_val = pw.expr_lam(n_h, q_c, wrap_body);
        let thm_lift = pw.thm_info(n_lift, lift_ty, lift_val);
        let def_wrap = pw.def_info(n_pw, wrap_ty, wrap_val);
        write_mod(
            &mathlib,
            "Mathlib.Bridge",
            "olean.private",
            &pw.finish_private(
                &[("Std.Logic", [0, 1, 0])],
                &[(n_lift, thm_lift), (n_pw, def_wrap)],
            ),
        );
    }

    // Root 3 (goldbach): `Goldbach.Base` imports `Mathlib.Bridge`, defines `Goldbach.step : Std.P -> Std.Q`.
    {
        let mut w = OleanBuilder::new(0x10000);
        let n_p = w.name("Std.P");
        let n_q = w.name("Std.Q");
        let n_pq = w.name("Std.pq");
        let n_lift = w.name("Mathlib.liftP");
        let n_step = w.name("Goldbach.step");
        let n_h = w.name("h");
        let p_c = w.expr_const(n_p);
        let q_c = w.expr_const(n_q);
        let pq_c = w.expr_const(n_pq);
        let lift_c = w.expr_const(n_lift);
        let b0 = w.expr_bvar(0);
        let step_ty = w.expr_forall(n_h, p_c, q_c);
        let lift_b0 = w.expr_app(lift_c, b0);
        let step_body = w.expr_app(pq_c, lift_b0);
        let step_val = w.expr_lam(n_h, p_c, step_body);
        let thm_step = w.thm_info(n_step, step_ty, step_val);
        write_mod(
            &goldbach,
            "Goldbach.Base",
            "olean",
            &w.finish_public(&["Mathlib.Bridge"], &[(n_step, thm_step)]),
        );
    }

    let search = OleanSearchPath::new([&goldbach, &mathlib, &stdlib]);
    let (mut arena, sum) =
        load_module_closure_with_private(&search, &["Goldbach.Base"], LoadOptions::default(), 4)
            .unwrap();
    assert_eq!(sum.modules, 3);
    assert_eq!(sum.private_files_loaded, 2);
    assert_eq!(sum.upgraded_stubs, 2);

    // Overlay `.kproof` module `Goldbach.KernelTarget` with scrambled order + an inductive block.
    let mut kb = KProofBuilder::new();
    let k_mod = kb.name_path("Goldbach.KernelTarget");
    let k_p = kb.name_path("Std.P");
    let k_q = kb.name_path("Std.Q");
    let k_pw = kb.name_path("Mathlib.priv_wrap");
    let k_step = kb.name_path("Goldbach.step");
    let k_helper = kb.name_path("Goldbach.helper");
    let k_final = kb.name_path("Goldbach.final_thm");
    let k_h = kb.name_str(0, "h");
    let k_u = kb.name_str(0, "u");
    let k_x = kb.name_str(0, "x");
    let k_box = kb.name_path("Goldbach.WitnessBox");
    let k_mk = kb.name_str(k_box, "mk");
    let k_rec = kb.name_str(k_box, "rec");

    let l1 = kb.level_succ(0);
    let lu = kb.level_param(k_u);
    let e_type0 = kb.expr_sort(l1);
    let e_sort_u = kb.expr_sort(lu);
    let e_p = kb.expr_const(k_p, &[]);
    let e_q = kb.expr_const(k_q, &[]);
    let e_pw = kb.expr_const(k_pw, &[]);
    let e_step = kb.expr_const(k_step, &[]);
    let e_helper = kb.expr_const(k_helper, &[]);
    let e_box = kb.expr_const(k_box, &[]);
    let e_mk = kb.expr_const(k_mk, &[]);
    let b0 = kb.expr_bvar(0);
    let b2 = kb.expr_bvar(2);

    // `Goldbach.final_thm : Std.P -> Std.Q` emitted BEFORE `Goldbach.helper`!
    let final_ty = kb.expr_forall(k_h, e_p, e_q);
    let step_h = kb.expr_app(e_step, b0);
    let final_body = kb.expr_app(e_helper, step_h);
    let final_val = kb.expr_lam(k_h, e_p, final_body);
    kb.decl_thm(k_final, &[], final_ty, final_val);

    let helper_ty = kb.expr_forall(k_h, e_q, e_q);
    let helper_body = kb.expr_app(e_pw, b0);
    let helper_val = kb.expr_lam(k_h, e_q, helper_body);
    kb.decl_defn_abbrev(k_helper, &[], helper_ty, helper_val);

    let mot_inner = kb.expr_forall(k_x, e_box, e_sort_u);
    let minor = kb.expr_app(b0, e_mk);
    let rec_ret = kb.expr_app(b2, b0);
    let p2 = kb.expr_forall(k_x, e_box, rec_ret);
    let p1 = kb.expr_forall(k_x, minor, p2);
    let rec_ty = kb.expr_forall(k_x, mot_inner, p1);
    let rhs_inner = kb.expr_lam(k_x, minor, b0);
    let rhs = kb.expr_lam(k_x, mot_inner, rhs_inner);
    kb.decl_induct(k_box, e_type0, &[k_mk]);
    kb.decl_ctor(k_mk, e_box, k_box);
    kb.decl_rec(k_rec, &[k_u], rec_ty, k_box, k_mk, rhs);

    let kproof_bytes = kb.finish(k_mod, &[k_final]);
    let kp_stats = load_kproof_bytes(&kproof_bytes, &mut arena).unwrap();
    assert_eq!(kp_stats.header.module_name, "Goldbach.KernelTarget");
    assert_eq!(kp_stats.constants, 5);
    assert_eq!(kp_stats.inductive_blocks, 1);

    topo_sort_olean_arena(&mut arena).unwrap();
    assert!(decl_index(&arena, "Goldbach.helper") < decl_index(&arena, "Goldbach.final_thm"));

    for policy in [CheckPolicy::StrictArena, CheckPolicy::OleanLibrary] {
        let (outcome, cstats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: 4,
                policy,
                ..CheckConfig::default()
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "{policy:?}: {outcome:?}"
        );
        assert_eq!(cstats.total_decls, arena.num_decls());
        assert_eq!(cstats.safe_checked, arena.num_decls());
        assert_eq!(cstats.inductive_blocks, 1);
    }

    // Negative check: overlaying an ill-typed `.kproof` theorem must be rejected by the kernel.
    let mut bad_kb = KProofBuilder::new();
    let bk_mod = bad_kb.name_path("Goldbach.Bogus");
    let bk_p = bad_kb.name_path("Std.P");
    let bk_q = bad_kb.name_path("Std.Q");
    let bk_bad = bad_kb.name_path("Goldbach.bad_thm");
    let bk_h = bad_kb.name_str(0, "h");
    let be_p = bad_kb.expr_const(bk_p, &[]);
    let be_q = bad_kb.expr_const(bk_q, &[]);
    let bb0 = bad_kb.expr_bvar(0);
    // Claims `Std.P -> Std.Q`, but returns `h : Std.P` instead of `Std.Q`!
    let bad_ty = bad_kb.expr_forall(bk_h, be_p, be_q);
    let bad_val = bad_kb.expr_lam(bk_h, be_p, bb0);
    bad_kb.decl_thm(bk_bad, &[], bad_ty, bad_val);
    load_kproof_bytes(&bad_kb.finish(bk_mod, &[bk_bad]), &mut arena).unwrap();
    topo_sort_olean_arena(&mut arena).unwrap();
    let (bad_outcome, _) = check_arena_with_config(
        &arena,
        CheckConfig {
            num_threads: 4,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    assert!(
        matches!(bad_outcome, KernelOutcome::Rejected(_)),
        "{bad_outcome:?}"
    );
}

// ============================================================================
// 9. Multi-root cyclic import detection without hangs or panics
// ============================================================================

#[test]
fn multi_root_import_cycles_return_explicit_error_without_hang() {
    let tmp = TempDir::new("cycles");
    let root1 = tmp.subdir("batteries");
    let root2 = tmp.subdir("mathlib");
    let root3 = tmp.subdir("goldbach");

    // 3-root public cycle: Goldbach.C -> Mathlib.B -> Batteries.A -> Goldbach.C
    write_mod(
        &root1,
        "Batteries.A",
        "olean",
        &simple_pub_olean(&["Goldbach.C"], "bat_a"),
    );
    write_mod(
        &root2,
        "Mathlib.B",
        "olean",
        &simple_pub_olean(&["Batteries.A"], "math_b"),
    );
    write_mod(
        &root3,
        "Goldbach.C",
        "olean",
        &simple_pub_olean(&["Mathlib.B"], "gold_c"),
    );

    let search = OleanSearchPath::new([&root3, &root2, &root1]);
    for err in [
        load_module_closure(&search, &["Goldbach.C"], LoadOptions::default()).unwrap_err(),
        load_module_closure_parallel(&search, &["Goldbach.C"], LoadOptions::default(), 4)
            .unwrap_err(),
        load_module_closure_with_private(&search, &["Goldbach.C"], LoadOptions::default(), 4)
            .unwrap_err(),
    ] {
        assert_eq!(err.code, "olean_import_cycle", "{err}");
        assert_eq!(
            err.detail,
            "Goldbach.C -> Mathlib.B -> Batteries.A -> Goldbach.C"
        );
    }

    // Cross-root cycle introduced strictly via `.olean.private`:
    // Goldbach.Entry (.olean) -> Mathlib.Mid (.olean: no imports; .olean.private -> Batteries.Back) -> Goldbach.Entry
    write_mod(
        &root3,
        "Goldbach.Entry",
        "olean",
        &simple_pub_olean(&["Mathlib.Mid"], "g_entry"),
    );
    write_mod(
        &root2,
        "Mathlib.Mid",
        "olean",
        &simple_pub_olean(&[], "m_mid"),
    );
    {
        let mut pw = OleanBuilder::new(0x40000);
        let n = pw.name("m_mid");
        let prop = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(n, prop, b0);
        write_mod(
            &root2,
            "Mathlib.Mid",
            "olean.private",
            &pw.finish_private(&[("Batteries.Back", [0, 0, 0])], &[(n, thm)]),
        );
    }
    write_mod(
        &root1,
        "Batteries.Back",
        "olean",
        &simple_pub_olean(&["Goldbach.Entry"], "b_back"),
    );

    // Public-only load ignores the private cycle and succeeds.
    let (_, pub_sum) =
        load_module_closure_parallel(&search, &["Goldbach.Entry"], LoadOptions::default(), 2)
            .unwrap();
    assert_eq!(pub_sum.load_order, ["Mathlib.Mid", "Goldbach.Entry"]);

    // With `.olean.private`, cross-root private cycle is caught cleanly.
    let priv_cycle_err =
        load_module_closure_with_private(&search, &["Goldbach.Entry"], LoadOptions::default(), 4)
            .unwrap_err();
    assert_eq!(
        priv_cycle_err.code, "olean_import_cycle",
        "{priv_cycle_err}"
    );
    assert_eq!(
        priv_cycle_err.detail,
        "Goldbach.Entry -> Mathlib.Mid -> Batteries.Back -> Goldbach.Entry"
    );

    // Direct self-import cycle.
    write_mod(
        &root2,
        "Mathlib.Self",
        "olean",
        &simple_pub_olean(&["Mathlib.Self"], "m_self"),
    );
    let self_err =
        load_module_closure_with_private(&search, &["Mathlib.Self"], LoadOptions::default(), 2)
            .unwrap_err();
    assert_eq!(self_err.code, "olean_import_cycle");
    assert_eq!(self_err.detail, "Mathlib.Self -> Mathlib.Self");
}

// ============================================================================
// 10. Deep nested & mixed-case module names across roots
// ============================================================================

#[test]
fn deep_nested_and_mixed_case_module_paths_across_roots() {
    let tmp = TempDir::new("deep-mixed-case");
    let stdlib = tmp.subdir("stdlib");
    let batteries = tmp.subdir("batteries");
    let mathlib = tmp.subdir("mathlib");
    let goldbach = tmp.subdir("goldbach");

    let p_init = write_mod(
        &stdlib,
        "Init.Data.Nat.Div.Basic",
        "olean",
        &simple_pub_olean(&[], "Init.Data.Nat.Div.Basic.div_le"),
    );
    let p_bat = write_mod(
        &batteries,
        "Batteries.Data.List.Lemmas",
        "olean",
        &simple_pub_olean(
            &["Init.Data.Nat.Div.Basic"],
            "Batteries.Data.List.Lemmas.map_id",
        ),
    );
    let p_math = write_mod(
        &mathlib,
        "Mathlib.Analysis.Analytic.Basic",
        "olean",
        &simple_pub_olean(
            &["Init.Data.Nat.Div.Basic", "Batteries.Data.List.Lemmas"],
            "Mathlib.Analysis.Analytic.Basic.AnalyticAt",
        ),
    );
    let p_rs = write_mod(
        &goldbach,
        "ResearchSupport.Defs",
        "olean",
        &simple_pub_olean(
            &["Mathlib.Analysis.Analytic.Basic"],
            "ResearchSupport.Defs.HardyLittlewood",
        ),
    );
    let p_cuts = write_mod(
        &goldbach,
        "Conjectures.Goldbach.Cuts.CamelCaseProof",
        "olean",
        &simple_pub_olean(
            &["ResearchSupport.Defs", "Mathlib.Analysis.Analytic.Basic"],
            "Conjectures.Goldbach.Cuts.CamelCaseProof.mainThm",
        ),
    );
    {
        let mut pw = OleanBuilder::new(0x40000);
        let n_pub = pw.name("Conjectures.Goldbach.Cuts.CamelCaseProof.mainThm");
        let n_priv = pw.name("Conjectures.Goldbach.Cuts.CamelCaseProof.auxLemma");
        let prop = pw.expr_sort(1);
        let b0 = pw.expr_bvar(0);
        let thm = pw.thm_info(n_pub, prop, b0);
        let ax = pw.axiom_info(n_priv, prop);
        write_mod(
            &goldbach,
            "Conjectures.Goldbach.Cuts.CamelCaseProof",
            "olean.private",
            &pw.finish_private(
                &[
                    ("ResearchSupport.Defs", [0, 1, 0]),
                    ("Mathlib.Analysis.Analytic.Basic", [0, 1, 0]),
                ],
                &[(n_pub, thm), (n_priv, ax)],
            ),
        );
    }

    let search = OleanSearchPath::new([&goldbach, &mathlib, &batteries, &stdlib]);
    for (mod_name, expected_path) in [
        ("Init.Data.Nat.Div.Basic", &p_init),
        ("Batteries.Data.List.Lemmas", &p_bat),
        ("Mathlib.Analysis.Analytic.Basic", &p_math),
        ("ResearchSupport.Defs", &p_rs),
        ("Conjectures.Goldbach.Cuts.CamelCaseProof", &p_cuts),
    ] {
        assert_eq!(
            search.resolve(mod_name).unwrap(),
            fs::canonicalize(expected_path).unwrap(),
            "resolved path mismatch for {mod_name}"
        );
    }

    let (arena, sum) = load_module_closure_with_private(
        &search,
        &["Conjectures.Goldbach.Cuts.CamelCaseProof"],
        LoadOptions::default(),
        4,
    )
    .unwrap();
    assert_eq!(sum.modules, 5);
    assert_eq!(sum.private_files_loaded, 1);
    assert_eq!(sum.upgraded_stubs, 1);
    assert!(has_decl(
        &arena,
        "Mathlib.Analysis.Analytic.Basic.AnalyticAt"
    ));
    assert!(has_decl(&arena, "ResearchSupport.Defs.HardyLittlewood"));
    assert!(has_decl(
        &arena,
        "Conjectures.Goldbach.Cuts.CamelCaseProof.auxLemma"
    ));

    // On case-sensitive filesystems, wrong casing does not alias the mixed-case module.
    let lower_candidate = mathlib.join("mathlib/analysis/analytic/basic.olean");
    if !lower_candidate.exists() {
        let err = search
            .resolve("mathlib.analysis.analytic.basic")
            .unwrap_err();
        assert_eq!(err.code, "olean_missing_module");
    }
}

// ============================================================================
// 11. Multi-root strict toolchain identity & cross-root duplicate constant check
// ============================================================================

#[test]
fn multi_root_strict_toolchain_and_duplicate_constant_attribution() {
    let tmp = TempDir::new("toolchain-dup");
    let stdlib = tmp.subdir("stdlib");
    let mathlib = tmp.subdir("mathlib");
    let goldbach = tmp.subdir("goldbach");

    // stdlib uses Lean 4.36.0 hash 'a'; mathlib uses Lean 4.36.0 hash 'b'.
    {
        let mut w = OleanBuilder::new_v2(0x10000, "4.36.0", b'a');
        let n = w.name("Std.T");
        let l1 = w.level_succ(1);
        let type0 = w.expr_sort(l1);
        let ax = w.axiom_info(n, type0);
        write_mod(
            &stdlib,
            "Std.Types",
            "olean",
            &w.finish_public(&[], &[(n, ax)]),
        );
    }
    {
        let mut w = OleanBuilder::new_v2(0x10000, "4.36.0", b'b');
        let n = w.name("Mathlib.m");
        let prop = w.expr_sort(1);
        let ax = w.axiom_info(n, prop);
        write_mod(
            &mathlib,
            "Mathlib.Mismatch",
            "olean",
            &w.finish_public(&["Std.Types"], &[(n, ax)]),
        );
    }

    let search = OleanSearchPath::new([&goldbach, &mathlib, &stdlib]);
    for err in [
        load_module_closure(&search, &["Mathlib.Mismatch"], LoadOptions::default()).unwrap_err(),
        load_module_closure_parallel(&search, &["Mathlib.Mismatch"], LoadOptions::default(), 4)
            .unwrap_err(),
        load_module_closure_with_private(&search, &["Mathlib.Mismatch"], LoadOptions::default(), 4)
            .unwrap_err(),
    ] {
        assert_eq!(err.code, "olean_toolchain_mismatch", "{err}");
    }

    // Disabling strict_toolchain permits cross-root loading across differing toolchains.
    let (_, relaxed_sum) = load_module_closure_with_private(
        &search,
        &["Mathlib.Mismatch"],
        LoadOptions {
            strict_toolchain: false,
        },
        4,
    )
    .unwrap();
    assert_eq!(relaxed_sum.modules, 2);

    // Cross-root non-Prop duplicate constant attribution: goldbach redeclares `Std.T` (non-Prop).
    {
        let mut w = OleanBuilder::new_v2(0x10000, "4.36.0", b'a');
        let n = w.name("Std.T");
        let l1 = w.level_succ(1);
        let type0 = w.expr_sort(l1);
        let ax = w.axiom_info(n, type0);
        write_mod(
            &goldbach,
            "Goldbach.DupConflict",
            "olean",
            &w.finish_public(&["Std.Types"], &[(n, ax)]),
        );
    }
    for threads in [1, 4] {
        let dup_err = load_module_closure_with_private(
            &search,
            &["Goldbach.DupConflict"],
            LoadOptions::default(),
            threads,
        )
        .unwrap_err();
        assert_eq!(dup_err.code, "olean_duplicate_constant", "{dup_err}");
        assert!(dup_err.detail.contains("Goldbach.DupConflict"), "{dup_err}");
    }
}

// ============================================================================
// 12. Real workspace multi-root smoke test (#[ignore])
// ============================================================================

fn collect_real_mathlib_roots() -> Option<Vec<PathBuf>> {
    if let Some(raw) = env::var_os("FLK_MATHLIB_ROOTS") {
        if !raw.is_empty() {
            let mut roots = Vec::new();
            for p in env::split_paths(&raw) {
                #[cfg(unix)]
                if let Some(s) = p.to_str() {
                    for sub in s.split(';') {
                        if !sub.is_empty() {
                            roots.push(PathBuf::from(sub));
                        }
                    }
                    continue;
                }
                if !p.as_os_str().is_empty() {
                    roots.push(p);
                }
            }
            if !roots.is_empty() {
                return Some(roots);
            }
        }
    }

    let toolchain = PathBuf::from("/root/AI4S/workspace/toolchain/lib/lean");
    let mathlib = PathBuf::from(
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/mathlib/.lake/build/lib/lean",
    );
    if !toolchain.is_dir() || !mathlib.is_dir() {
        return None;
    }

    let candidates = [
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/mathlib/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/batteries/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/Qq/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/aesop/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/importGraph/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/LeanSearchClient/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/plausible/.lake/build/lib/lean",
        "/root/AI4S/workspace/goldbach-proofs/lean/.lake/packages/proofwidgets/.lake/build/lib/lean",
        "/root/AI4S/workspace/toolchain/lib/lean",
    ];
    let roots: Vec<PathBuf> = candidates
        .into_iter()
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
        .collect();
    Some(roots)
}

#[test]
#[ignore = "requires /root/AI4S/workspace/{toolchain,goldbach-proofs} or FLK_MATHLIB_ROOTS; discovery/load/topo_sort only (avoids #158 OOM)"]
fn real_mathlib_and_batteries_multi_root_discovery_and_toposort() {
    let roots = collect_real_mathlib_roots().unwrap_or_else(|| {
        panic!(
            "real_mathlib_and_batteries_multi_root_discovery_and_toposort requires \
             FLK_MATHLIB_ROOTS or /root/AI4S/workspace/{{toolchain,goldbach-proofs}} roots"
        )
    });

    let search = OleanSearchPath::new(&roots);
    let target = if search.resolve("Mathlib.Init").is_ok() {
        "Mathlib.Init"
    } else if search.resolve("Batteries.Logic").is_ok() {
        "Batteries.Logic"
    } else {
        panic!(
            "neither Mathlib.Init nor Batteries.Logic found in {:?}",
            roots
        );
    };

    // NOTE: Only verify discovery + `.olean.private` loading + `topo_sort_olean_arena`.
    // Do NOT run full `check_arena_with_config` here to avoid triggering known #158 (`Init.Data.Char.Basic` OOM).
    let (mut arena, sum) =
        load_module_closure_with_private(&search, &[target], LoadOptions::default(), 0)
            .unwrap_or_else(|e| panic!("failed loading {target}: {e}"));
    topo_sort_olean_arena(&mut arena)
        .unwrap_or_else(|e| panic!("topo_sort_olean_arena failed on {target}: {e}"));

    eprintln!(
        "real smoke target={target} roots={} modules={} private={} upgraded={} decls={} exprs={} bytes={} elapsed={:?}",
        roots.len(),
        sum.modules,
        sum.private_files_loaded,
        sum.upgraded_stubs,
        arena.num_decls(),
        arena.num_exprs(),
        sum.total_bytes,
        sum.elapsed,
    );

    assert!(sum.modules > 1, "expected transitive closure for {target}");
    assert!(
        sum.private_files_loaded > 0,
        "expected `.olean.private` loads"
    );
    assert!(sum.upgraded_stubs > 0, "expected upgraded public stubs");
    for (i, d) in arena.decls.iter().enumerate() {
        assert_eq!(
            arena.get_decl_id(d.name()),
            Some(fast_lean_kernel::types::DeclId(i as u32))
        );
    }
}
