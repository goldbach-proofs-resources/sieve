//! Comprehensive soundness, adversarial tamper, and CLI E2E tests for `--olean-cache <DIR>`.

mod common;

use common::kproof::KProofBuilder;
use common::olean::{OleanBuilder, BASE_ADDR};
use common::temp_dir::TempDir;
use std::fs::{self, FileTimes};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_sieve");

fn run_sieve(args: &[&str]) -> Output {
    Command::new(BIN)
        .args(args)
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn sieve")
}

fn count_certs(cache_dir: &Path) -> usize {
    fn walk(dir: &Path, count: &mut usize) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, count);
            } else if p.extension().is_some_and(|e| e == "cert" || e == "ccert") {
                *count += 1;
            }
        }
    }
    let mut n = 0;
    walk(cache_dir, &mut n);
    n
}

fn find_module_cert(cache_dir: &Path, module_name: &str) -> Option<PathBuf> {
    fn walk(dir: &Path, target: &str) -> Option<PathBuf> {
        let entries = fs::read_dir(dir).ok()?;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(found) = walk(&p, target) {
                    return Some(found);
                }
            } else if p.extension().is_some_and(|e| e == "cert") {
                if let Ok(bytes) = fs::read(&p) {
                    if bytes.len() >= 158 {
                        let slen =
                            u32::from_le_bytes([bytes[154], bytes[155], bytes[156], bytes[157]])
                                as usize;
                        if let Some(name_slice) = bytes.get(158..158 + slen) {
                            if name_slice == target.as_bytes() {
                                return Some(p);
                            }
                        }
                    }
                }
            }
        }
        None
    }
    walk(&cache_dir.join("v2"), module_name)
}

/// Build an `.olean` v2 module with arbitrary safe/unsafe axioms and theorems.
/// - `axioms`: `(name, is_unsafe, ty_const_opt)` (if `None`, type is `Sort 0 = Prop`;
///   if `Some(c)`, type is `Const c []`).
/// - `theorems`: `(name, ty_const, val_const)` where `ty = Const ty_const []`, `val = Const val_const []`.
fn build_rich_olean(
    imports: &[&str],
    axioms: &[(&str, bool, Option<&str>)],
    theorems: &[(&str, &str, &str)],
) -> Vec<u8> {
    let mut b = OleanBuilder::new();
    let mut imp_items = Vec::new();
    for imp in imports {
        let n = b.name(imp.split('.'));
        imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
    }
    let imports_arr = b.array(&imp_items);
    let sort_prop = b.ctor(3, &[1], &[0; 8]); // Expr.sort Level.zero (Prop)

    let mut names_vec = Vec::new();
    let mut consts_vec = Vec::new();

    for &(ax_name, is_unsafe, ty_const) in axioms {
        let name = b.name(ax_name.split('.'));
        let ty = match ty_const {
            Some(c) => {
                let cn = b.name(c.split('.'));
                b.ctor(4, &[cn, 1], &[0; 8])
            }
            None => sort_prop,
        };
        let common = b.ctor(0, &[name, 1, ty], &[]);
        let val = b.ctor(0, &[common], &[u8::from(is_unsafe)]);
        let wrapper = b.ctor(0, &[val], &[]);
        names_vec.push(name);
        consts_vec.push(wrapper);
    }

    for &(thm_name, ty_const, val_const) in theorems {
        let name = b.name(thm_name.split('.'));
        let ty_n = b.name(ty_const.split('.'));
        let ty = b.ctor(4, &[ty_n, 1], &[0; 8]);
        let val_n = b.name(val_const.split('.'));
        let val = b.ctor(4, &[val_n, 1], &[0; 8]);
        let all = b.ctor(1, &[name, 1], &[]); // List.cons name List.nil
        let common = b.ctor(0, &[name, 1, ty], &[]);
        // TheoremVal { toConstantVal, value, all } -> ConstantInfo.thmInfo (tag 2)
        let thm_val = b.ctor(0, &[common, val, all], &[]);
        let wrapper = b.ctor(2, &[thm_val], &[]);
        names_vec.push(name);
        consts_vec.push(wrapper);
    }

    let names = b.array(&names_vec);
    let constants = b.array(&consts_vec);
    let empty = b.array(&[]);
    let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
    b.0[88..96].copy_from_slice(&root.to_le_bytes());
    b.0
}

/// Build a paired `(public.olean, private.olean.private)` using distinct non-overlapping
/// compact regions where `public` holds an `Axiom` stub for `thm_name` and `private` upgrades
/// it to `Theorem` with proof `Const val_const []`.
fn build_public_and_private_olean(
    imports: &[&str],
    public_axioms: &[(&str, bool, Option<&str>)],
    stub_thm_name: &str,
    stub_ty_const: &str,
    priv_val_const: &str,
) -> (Vec<u8>, Vec<u8>) {
    let mut pub_axioms = public_axioms.to_vec();
    pub_axioms.push((stub_thm_name, false, Some(stub_ty_const)));
    let pub_bytes = build_rich_olean(imports, &pub_axioms, &[]);

    // Place private compact region at a non-overlapping base address above `pub_bytes`.
    let priv_base: u64 = BASE_ADDR + 0x10_0000;
    let mut priv_bytes = build_rich_olean(
        imports,
        public_axioms,
        &[(stub_thm_name, stub_ty_const, priv_val_const)],
    );
    // Relocate all internal pointers inside `priv_bytes` from `BASE_ADDR` to `priv_base`.
    let delta = priv_base - BASE_ADDR;
    priv_bytes[80..88].copy_from_slice(&priv_base.to_le_bytes());
    let root_ptr = u64::from_le_bytes(priv_bytes[88..96].try_into().unwrap());
    priv_bytes[88..96].copy_from_slice(&(root_ptr + delta).to_le_bytes());
    let end_addr = BASE_ADDR + priv_bytes.len() as u64;
    let mut off = 96usize;
    while off + 8 <= priv_bytes.len() {
        let w = u64::from_le_bytes(priv_bytes[off..off + 8].try_into().unwrap());
        if w >= BASE_ADDR && w < end_addr && (w - BASE_ADDR).is_multiple_of(8) {
            priv_bytes[off..off + 8].copy_from_slice(&(w + delta).to_le_bytes());
        }
        off += 8;
    }
    (pub_bytes, priv_bytes)
}

fn write_module_bytes(root: &Path, module: &str, ext: &str, bytes: &[u8]) -> PathBuf {
    let mut path = root.to_path_buf();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension(ext);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, bytes).unwrap();
    path
}

fn extract_json_str_array(json: &str, key: &str) -> String {
    let needle = format!("\"{key}\": [");
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("missing {needle} in {json}"))
        + needle.len()
        - 1;
    let end = json[start..].find(']').expect("closing bracket") + start + 1;
    json[start..end].to_string()
}

#[test]
fn olean_cache_diamond_parity_and_sorry_propagation_with_elided_theorems() {
    let tmp = TempDir::new("cache-diamond");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Base: defines `P : Prop`, `pfP : P`, and `sorryAx : P` (minimal Prop-typed sorryAx stub).
    let base_bytes = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pfP", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[],
    );
    // MidA: theorem `MidA.sorryThm : P := sorryAx` (depends on sorryAx!).
    let mida_bytes = build_rich_olean(&["Base"], &[], &[("MidA.sorryThm", "P", "sorryAx")]);
    // MidB: theorem `MidB.cleanThm : P := pfP`.
    let midb_bytes = build_rich_olean(&["Base"], &[], &[("MidB.cleanThm", "P", "pfP")]);
    // Root: imports MidA & MidB (diamond over Base!), defines `Root.usesSorry : P := MidA.sorryThm`.
    let root_bytes = build_rich_olean(
        &["MidA", "MidB"],
        &[],
        &[("Root.usesSorry", "P", "MidA.sorryThm")],
    );

    write_module_bytes(&lib, "Base", "olean", &base_bytes);
    write_module_bytes(&lib, "MidA", "olean", &mida_bytes);
    write_module_bytes(&lib, "MidB", "olean", &midb_bytes);
    write_module_bytes(&lib, "Root", "olean", &root_bytes);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. No-cache baseline.
    let out_base = run_sieve(&["--olean", "Root", "--lean-path", lp, "--json", "--stats"]);
    assert_eq!(out_base.status.code(), Some(0));
    let json_base = String::from_utf8_lossy(&out_base.stdout);
    let base_axioms = extract_json_str_array(&json_base, "axioms");
    let base_sorries = extract_json_str_array(&json_base, "sorry_declarations");
    assert!(base_sorries.contains("MidA.sorryThm"), "got {base_sorries}");
    assert!(
        base_sorries.contains("Root.usesSorry"),
        "got {base_sorries}"
    );

    // 2. Cold cache run.
    let out_cold = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_cold.status.code(), Some(0));
    let stderr_cold = String::from_utf8_lossy(&out_cold.stderr);
    assert!(
        stderr_cold.contains("olean_cache: hits=0 misses=4"),
        "unexpected stderr: {stderr_cold}"
    );
    assert_eq!(count_certs(&cache), 4);
    let json_cold = String::from_utf8_lossy(&out_cold.stdout);
    assert_eq!(extract_json_str_array(&json_cold, "axioms"), base_axioms);
    assert_eq!(
        extract_json_str_array(&json_cold, "sorry_declarations"),
        base_sorries
    );

    // 3. Warm 100% cache hit.
    let out_warm = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_warm.status.code(), Some(0));
    let stderr_warm = String::from_utf8_lossy(&out_warm.stderr);
    assert!(
        stderr_warm.contains("olean_cache: hits=4 misses=0"),
        "unexpected stderr: {stderr_warm}"
    );
    let json_warm = String::from_utf8_lossy(&out_warm.stdout);
    assert_eq!(extract_json_str_array(&json_warm, "axioms"), base_axioms);
    assert_eq!(
        extract_json_str_array(&json_warm, "sorry_declarations"),
        base_sorries
    );

    // 4. 1-Dirty-Leaf incremental (remove Root cert; MidA is cached so MidA.sorryThm proof body
    //    is elided -> cached sorry seeds MUST still flag Root.usesSorry!).
    let root_cert = find_module_cert(&cache, "Root").expect("Root cert");
    fs::remove_file(&root_cert).unwrap();
    let out_leaf = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_leaf.status.code(), Some(0));
    let stderr_leaf = String::from_utf8_lossy(&out_leaf.stderr);
    assert!(
        stderr_leaf.contains("olean_cache: hits=3 misses=1"),
        "unexpected stderr: {stderr_leaf}"
    );
    let json_leaf = String::from_utf8_lossy(&out_leaf.stdout);
    assert_eq!(extract_json_str_array(&json_leaf, "axioms"), base_axioms);
    assert_eq!(
        extract_json_str_array(&json_leaf, "sorry_declarations"),
        base_sorries,
        "Root.usesSorry must stay flagged even when cached MidA.sorryThm body is elided"
    );
}

#[test]
fn olean_cache_tamper_single_byte_same_size_and_mtime_invalidates_leaf_and_upstream() {
    let tmp = TempDir::new("cache-tamper");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    let base_bytes = build_rich_olean(&[], &[("AxA1", false, None)], &[]);
    let mid_bytes = build_rich_olean(&["Base"], &[("AxM1", false, None)], &[]);
    let leaf_bytes = build_rich_olean(&["Mid"], &[("AxL1", false, None)], &[]);

    let base_path = write_module_bytes(&lib, "Base", "olean", &base_bytes);
    write_module_bytes(&lib, "Mid", "olean", &mid_bytes);
    let leaf_path = write_module_bytes(&lib, "Leaf", "olean", &leaf_bytes);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // Populate cache.
    let out1 = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out1.status.code(), Some(0));
    let out2 = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out2.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out2.stderr).contains("olean_cache: hits=3 misses=0"));

    // Attack 1: Flip 1 byte in Leaf.olean while preserving exact file size AND original mtime!
    let leaf_orig = fs::read(&leaf_path).unwrap();
    let leaf_mtime = fs::metadata(&leaf_path).unwrap().modified().unwrap();
    let mut leaf_corrupt = leaf_orig.clone();
    leaf_corrupt[0] ^= 0x01; // corrupt magic header byte
    assert_eq!(leaf_corrupt.len(), leaf_orig.len());
    fs::write(&leaf_path, &leaf_corrupt).unwrap();
    fs::File::options()
        .write(true)
        .open(&leaf_path)
        .unwrap()
        .set_times(FileTimes::new().set_modified(leaf_mtime))
        .unwrap();

    let out_corrupt_leaf = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_corrupt_leaf.status.code(),
        Some(1),
        "1-byte flip in cached Leaf.olean must miss cache and REJECT"
    );

    // Restore Leaf.olean cleanly.
    fs::write(&leaf_path, &leaf_orig).unwrap();

    // Attack 2: Mutate UPSTREAM Base.olean with a same-size valid replacement (`AxA1` -> `AxA2`)
    // while preserving exact file size AND original mtime -> Base, Mid, AND Leaf MUST ALL miss!
    let base_mtime = fs::metadata(&base_path).unwrap().modified().unwrap();
    let base_mut = build_rich_olean(&[], &[("AxA2", false, None)], &[]);
    assert_eq!(base_mut.len(), base_bytes.len());
    fs::write(&base_path, &base_mut).unwrap();
    fs::File::options()
        .write(true)
        .open(&base_path)
        .unwrap()
        .set_times(FileTimes::new().set_modified(base_mtime))
        .unwrap();

    let out_upstream = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_upstream.status.code(), Some(0));
    let stderr_up = String::from_utf8_lossy(&out_upstream.stderr);
    assert!(
        stderr_up.contains("olean_cache: hits=0 misses=3"),
        "upstream 1-byte mutation must invalidate Base, Mid, and Leaf; got: {stderr_up}"
    );
    let json_up = String::from_utf8_lossy(&out_upstream.stdout);
    let up_axioms = extract_json_str_array(&json_up, "axioms");
    assert!(up_axioms.contains("AxA2") && !up_axioms.contains("AxA1"));
}

#[test]
fn olean_cache_private_sidecar_tamper_and_corrupt_cert_fail_closed() {
    let tmp = TempDir::new("cache-priv-corrupt");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    let (pub_b, priv_b) = build_public_and_private_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        "PrivThm",
        "P",
        "pfP",
    );
    write_module_bytes(&lib, "PrivMod", "olean", &pub_b);
    let priv_path = write_module_bytes(&lib, "PrivMod", "olean.private", &priv_b);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // Cold populate + warm hit.
    let out1 = run_sieve(&[
        "--olean",
        "PrivMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out1.status.code(), Some(0));
    let out2 = run_sieve(&[
        "--olean",
        "PrivMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out2.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out2.stderr).contains("olean_cache: hits=1 misses=0"));

    // Corrupt .cert file on disk -> fail-closed miss, clean re-verify, and self-heal.
    let cert_path = find_module_cert(&cache, "PrivMod").expect("PrivMod cert");
    let mut cert_bytes = fs::read(&cert_path).unwrap();
    cert_bytes[40] ^= 0xff;
    fs::write(&cert_path, &cert_bytes).unwrap();

    let out_corrupt_cert = run_sieve(&[
        "--olean",
        "PrivMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_corrupt_cert.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out_corrupt_cert.stderr).contains("olean_cache: hits=0 misses=1"),
        "corrupted cert must be treated as a cache miss"
    );

    // Self-healed cert now hits again.
    let out_healed = run_sieve(&[
        "--olean",
        "PrivMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_healed.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_healed.stderr).contains("olean_cache: hits=1 misses=0"));

    // Flip 1 byte in .olean.private preserving size & mtime -> MUST miss cache and REJECT!
    let priv_mtime = fs::metadata(&priv_path).unwrap().modified().unwrap();
    let mut bad_priv = priv_b.clone();
    bad_priv[0] ^= 0x01;
    fs::write(&priv_path, &bad_priv).unwrap();
    fs::File::options()
        .write(true)
        .open(&priv_path)
        .unwrap()
        .set_times(FileTimes::new().set_modified(priv_mtime))
        .unwrap();

    let out_bad_priv = run_sieve(&[
        "--olean",
        "PrivMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_bad_priv.status.code(),
        Some(1),
        "1-byte flip in .olean.private must invalidate Merkle digest and REJECT"
    );
}

#[test]
fn olean_cache_policy_and_flag_isolation_and_never_caches_failures() {
    let tmp = TempDir::new("cache-policy");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Module with an `unsafe axiom`: accepted under --allow-unsafe, rejected under --strict-arena.
    let unsafe_mod = build_rich_olean(&[], &[("UnsafeAx", true, None)], &[]);
    write_module_bytes(&lib, "UnsafeMod", "olean", &unsafe_mod);

    // Clean safe module with a valid theorem and custom axiom.
    let safe_mod = build_rich_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        &[("SafeThm", "P", "pfP")],
    );
    write_module_bytes(&lib, "SafeMod", "olean", &safe_mod);

    // Ill-typed module: `BadThm : P := P` (P has type Prop, NOT P!).
    let bad_mod = build_rich_olean(&["SafeMod"], &[], &[("BadThm", "P", "P")]);
    write_module_bytes(&lib, "BadMod", "olean", &bad_mod);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Failed/invalid module NEVER writes any cert (fresh cache stays at 0 certs).
    let bad_cache = tmp.path().join("bad_cache");
    let out_bad = run_sieve(&[
        "--olean",
        "BadMod",
        "--lean-path",
        lp,
        "--olean-cache",
        bad_cache.to_str().unwrap(),
    ]);
    assert_eq!(out_bad.status.code(), Some(1));
    assert_eq!(
        count_certs(&bad_cache),
        0,
        "failed verification must write ZERO certs"
    );

    // 2. --allow-unsafe caches UnsafeMod; --strict-arena MUST NOT reuse that cert and MUST REJECT!
    let out_allow = run_sieve(&[
        "--olean",
        "UnsafeMod",
        "--lean-path",
        lp,
        "--allow-unsafe",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_allow.status.code(), Some(0));
    let certs_before = count_certs(&cache);
    assert_eq!(certs_before, 1);

    let out_strict = run_sieve(&[
        "--olean",
        "UnsafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_strict.status.code(),
        Some(1),
        "--strict-arena must never reuse an OleanLibrary cert"
    );
    assert_eq!(
        count_certs(&cache),
        certs_before,
        "rejected --strict-arena run must not write a cert"
    );

    // 3. --verify-builtins & --public-only produce disjoint Merkle keys on SafeMod.
    let out_s1 = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_s1.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_s1.stderr).contains("olean_cache: hits=0 misses=1"));

    let out_vb = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--verify-builtins",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_vb.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out_vb.stderr).contains("olean_cache: hits=0 misses=1"),
        "--verify-builtins must use a distinct cache key"
    );

    let out_vb_warm = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--verify-builtins",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_vb_warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_vb_warm.stderr).contains("olean_cache: hits=1 misses=0"));

    // 4. --allowed-axioms and --check-axioms-of on warm cache.
    let out_disallowed = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--allowed-axioms",
        "P",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_disallowed.status.code(),
        Some(1),
        "disallowed axiom pfP must still reject on warm cache hit"
    );
    assert!(
        String::from_utf8_lossy(&out_disallowed.stderr).contains("olean_cache: hits=1 misses=0")
    );

    let out_check_of = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--check-axioms-of",
        "SafeThm",
        "--allowed-axioms",
        "P,pfP",
        "--olean-cache",
        cd,
        "--json",
    ]);
    assert_eq!(out_check_of.status.code(), Some(0));
    let json_co = String::from_utf8_lossy(&out_check_of.stdout);
    let used = extract_json_str_array(&json_co, "used_axioms");
    assert!(used.contains("P") && used.contains("pfP"), "got {used}");

    let out_check_missing = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--strict-arena",
        "--check-axioms-of",
        "NoSuchDecl",
        "--olean-cache",
        cd,
    ]);
    assert_eq!(out_check_missing.status.code(), Some(1));
}

#[test]
fn olean_cache_multi_root_conflict_and_lake_mode_and_lazy_proofs() {
    let tmp = TempDir::new("cache-multi");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Two individually valid modules with a conflicting constant (`SharedName` is safe in ModX
    // and unsafe in ModY -> cross-root duplicate constant conflict!).
    let mod_x = build_rich_olean(&[], &[("SharedName", false, None)], &[]);
    let mod_y = build_rich_olean(&[], &[("SharedName", true, None)], &[]);
    write_module_bytes(&lib, "ModX", "olean", &mod_x);
    write_module_bytes(&lib, "ModY", "olean", &mod_y);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    assert_eq!(
        run_sieve(&["--olean", "ModX", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_sieve(&["--olean", "ModY", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    // Multi-root check of ModX + ModY MUST NOT blindly accept from individual module certs!
    let out_conflict = run_sieve(&[
        "--olean",
        "ModX",
        "--olean",
        "ModY",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
    ]);
    assert_eq!(
        out_conflict.status.code(),
        Some(1),
        "conflicting unrelated roots must be rejected even when each root is individually cached"
    );

    // Compatible Lake project with 2 roots + --olean-cache:
    let proj = tmp.path().join("lakeproj");
    let own_lib = proj.join(".lake").join("build").join("lib").join("lean");
    let lake_cache = tmp.path().join("lake_cache");
    fs::create_dir_all(&own_lib).unwrap();
    fs::write(proj.join("lakefile.toml"), "name = \"demo\"\n").unwrap();
    let m1 = build_rich_olean(&[], &[("P", false, None), ("pfP", false, Some("P"))], &[]);
    let m2 = build_rich_olean(&["M1"], &[], &[("T2", "P", "pfP")]);
    write_module_bytes(&own_lib, "M1", "olean", &m1);
    write_module_bytes(&own_lib, "M2", "olean", &m2);

    let out_lake_cold = run_sieve(&[
        "lake",
        "--project-dir",
        proj.to_str().unwrap(),
        "--olean-cache",
        lake_cache.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_lake_cold.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_lake_cold.stderr).contains("olean_cache: hits=0 misses=2"));

    let out_lake_warm = run_sieve(&[
        "lake",
        "--project-dir",
        proj.to_str().unwrap(),
        "--olean-cache",
        lake_cache.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_lake_warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_lake_warm.stderr).contains("olean_cache: hits=2 misses=0"));

    // --lazy-proofs + --olean-cache cold -> warm -> 1-dirty-leaf:
    let lazy_cache = tmp.path().join("lazy_cache");
    let out_lazy_cold = run_sieve(&[
        "--olean",
        "M2",
        "--lean-path",
        own_lib.to_str().unwrap(),
        "--lazy-proofs",
        "--olean-cache",
        lazy_cache.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_lazy_cold.status.code(), Some(0));
    assert_eq!(count_certs(&lazy_cache), 2);

    let out_lazy_warm = run_sieve(&[
        "--olean",
        "M2",
        "--lean-path",
        own_lib.to_str().unwrap(),
        "--lazy-proofs",
        "--olean-cache",
        lazy_cache.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_lazy_warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_lazy_warm.stderr).contains("olean_cache: hits=2 misses=0"));
}

#[test]
fn olean_cache_concurrent_invocations_and_help_text() {
    let help = run_sieve(&["--help"]);
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("--olean-cache"));

    let tmp = TempDir::new("cache-concurrent");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");
    let m1 = build_rich_olean(&[], &[("P", false, None), ("pfP", false, Some("P"))], &[]);
    let m2 = build_rich_olean(&["M1"], &[], &[("T2", "P", "pfP")]);
    write_module_bytes(&lib, "M1", "olean", &m1);
    write_module_bytes(&lib, "M2", "olean", &m2);

    let lp = lib.to_str().unwrap().to_string();
    let cd = cache.to_str().unwrap().to_string();
    let mut handles = Vec::new();
    for _ in 0..6 {
        let lp = lp.clone();
        let cd = cd.clone();
        handles.push(std::thread::spawn(move || {
            let out = run_sieve(&[
                "--olean",
                "M2",
                "--lean-path",
                &lp,
                "--olean-cache",
                &cd,
                "-j",
                "2",
                "--stats",
            ]);
            assert_eq!(
                out.status.code(),
                Some(0),
                "concurrent run failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(count_certs(&cache), 2);
}

#[test]
fn olean_cache_ill_typed_private_proof_and_server_sidecar_and_kernel_subset_api() {
    let tmp = TempDir::new("cache-priv-type-err");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Valid (public, private) pair where private proves `PrivThm : P := pfP`.
    let (pub_b, priv_ok) = build_public_and_private_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        "PrivThm",
        "P",
        "pfP",
    );
    // Structurally valid `.olean.private` whose proof body is ill-typed (`P` instead of `pfP`,
    // where `P : Prop` does NOT have type `P`).
    let (_, priv_bad_proof) = build_public_and_private_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        "PrivThm",
        "P",
        "P",
    );
    write_module_bytes(&lib, "PrivTypeMod", "olean", &pub_b);
    let priv_path = write_module_bytes(&lib, "PrivTypeMod", "olean.private", &priv_ok);
    // Also place a valid `.olean.server` sibling (`pub_b` layout relocated above private) or
    // test adding a `.olean.server` sibling changes the Merkle hash.
    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold populate + warm hit.
    assert_eq!(
        run_sieve(&[
            "--olean",
            "PrivTypeMod",
            "--lean-path",
            lp,
            "--olean-cache",
            cd,
            "--stats",
        ])
        .status
        .code(),
        Some(0)
    );
    let warm = run_sieve(&[
        "--olean",
        "PrivTypeMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&warm.stderr).contains("olean_cache: hits=1 misses=0"));

    // 2. Replace `.olean.private` with structurally valid ill-typed proof preserving mtime!
    let priv_mtime = fs::metadata(&priv_path).unwrap().modified().unwrap();
    fs::write(&priv_path, &priv_bad_proof).unwrap();
    fs::File::options()
        .write(true)
        .open(&priv_path)
        .unwrap()
        .set_times(FileTimes::new().set_modified(priv_mtime))
        .unwrap();

    let out_bad_proof = run_sieve(&[
        "--olean",
        "PrivTypeMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_bad_proof.status.code(),
        Some(1),
        "swapping .olean.private with an ill-typed proof must miss cache and fail typechecking"
    );
    let bad_stderr = String::from_utf8_lossy(&out_bad_proof.stderr);
    assert!(
        bad_stderr.contains("olean_cache: hits=0 misses=1"),
        "expected cache miss on tampered private proof, got: {bad_stderr}"
    );
    assert!(
        bad_stderr.contains("REJECTED:"),
        "expected kernel REJECTED error, got: {bad_stderr}"
    );

    // 3. Restore valid `.olean.private`, then introduce a corrupt `.olean.server` sibling:
    //    presence of `.olean.server` MUST change the Merkle key and reject!
    fs::write(&priv_path, &priv_ok).unwrap();
    let srv_path = write_module_bytes(&lib, "PrivTypeMod", "olean.server", b"not-an-olean-server");
    let out_bad_srv = run_sieve(&[
        "--olean",
        "PrivTypeMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_bad_srv.status.code(),
        Some(1),
        "adding a corrupt .olean.server sibling must invalidate cache and reject"
    );
    let _ = fs::remove_file(&srv_path);

    // 4. Direct `flk-kernel` subset API soundness check: cached base decls visible at 0..limit,
    //    dirty ill-typed theorem rejected, dirty valid theorem accepted with post_check invoked.
    use rustc_hash::FxHashSet;
    use sieve::arena::intern::GlobalArena;
    use sieve::kernel::{
        check_arena_v2_subset, check_arena_v2_subset_consuming_with_post_check, decl::CheckConfig,
        CheckPolicy,
    };
    use sieve::types::{Decl, KernelOutcome, LevelId, NameId};

    let build_arena = |bad_dirty: bool| {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let n_pf = a.intern_name_str(NameId::ANONYMOUS, "pfP");
        let n_dirty = a.intern_name_str(NameId::ANONYMOUS, "DirtyThm");
        let e_p = a.intern_const(n_p, &[]);
        let e_pf = a.intern_const(n_pf, &[]);
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_pf,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        a.push_decl(Decl::Theorem {
            name: n_dirty,
            level_params: Box::default(),
            ty: e_p,
            val: if bad_dirty { e_p } else { e_pf },
            all: Box::new([n_dirty]),
        });
        let mut dirty = FxHashSet::default();
        dirty.insert(n_dirty);
        (a, dirty)
    };

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };

    let (mut a_ok, dirty_ok) = build_arena(false);
    let mut post_called = false;
    let (out_ok, st_ok) =
        check_arena_v2_subset_consuming_with_post_check(&mut a_ok, cfg, &dirty_ok, |_| {
            post_called = true;
            Ok(())
        });
    assert!(matches!(out_ok, KernelOutcome::Accepted), "{out_ok:?}");
    assert!(post_called);
    assert_eq!(st_ok.safe_checked, 1);

    let (a_bad, dirty_bad) = build_arena(true);
    let (out_bad, _) = check_arena_v2_subset(&a_bad, cfg, &dirty_bad);
    assert!(
        matches!(out_bad, KernelOutcome::Rejected(_)),
        "expected Rejected for ill-typed dirty theorem, got {out_bad:?}"
    );
}

/// Build an `.olean` v2 module where axioms and theorems have type `MyFalse := ∀ (p : Prop), p`
/// (zero-axiom Church `False : Prop`).
/// - `axioms`: names of `axiom <name> : ∀ (p : Prop), p`.
/// - `theorems`: `(name, val_const)` declaring `theorem <name> : (∀ (p : Prop), p) := <val_const>`.
fn build_church_false_olean(
    imports: &[&str],
    axioms: &[&str],
    theorems: &[(&str, &str)],
) -> Vec<u8> {
    let mut b = OleanBuilder::new();
    let mut imp_items = Vec::new();
    for imp in imports {
        let n = b.name(imp.split('.'));
        imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
    }
    let imports_arr = b.array(&imp_items);
    let sort_prop = b.ctor(3, &[1], &[0; 8]); // Sort 0 (Prop)
    let bvar0 = b.ctor(0, &[1], &[0; 8]); // BVar 0
    let binder_p = b.name(["p"]);
    let church_false = b.ctor(7, &[binder_p, sort_prop, bvar0], &[0; 9]); // ∀ p : Prop, p

    let mut names_vec = Vec::new();
    let mut consts_vec = Vec::new();

    for &ax_name in axioms {
        let name = b.name(ax_name.split('.'));
        let common = b.ctor(0, &[name, 1, church_false], &[]);
        let val = b.ctor(0, &[common], &[0]);
        let wrapper = b.ctor(0, &[val], &[]);
        names_vec.push(name);
        consts_vec.push(wrapper);
    }

    for &(thm_name, val_const) in theorems {
        let name = b.name(thm_name.split('.'));
        let val_n = b.name(val_const.split('.'));
        let val = b.ctor(4, &[val_n, 1], &[0; 8]);
        let all = b.ctor(1, &[name, 1], &[]);
        let common = b.ctor(0, &[name, 1, church_false], &[]);
        let thm_val = b.ctor(0, &[common, val, all], &[]);
        let wrapper = b.ctor(2, &[thm_val], &[]);
        names_vec.push(name);
        consts_vec.push(wrapper);
    }

    let names = b.array(&names_vec);
    let constants = b.array(&consts_vec);
    let empty = b.array(&[]);
    let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
    b.0[88..96].copy_from_slice(&root.to_le_bytes());
    b.0
}

#[test]
fn olean_cache_p0_1_circular_false_via_demoted_theorems_rejected() {
    let tmp = TempDir::new("cache-p0-1");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // ModA: `axiom T : False`, `theorem U : False := T` (valid standalone).
    let mod_a = build_church_false_olean(&[], &["T"], &[("U", "T")]);
    // ModB: `axiom U : False`, `theorem T : False := U` (valid standalone).
    let mod_b = build_church_false_olean(&[], &["U"], &[("T", "U")]);
    // ModC: imports ModA & ModB and claims `theorem boom : False := U` (circular False!).
    let mod_c = build_church_false_olean(&["ModA", "ModB"], &[], &[("boom", "U")]);

    write_module_bytes(&lib, "ModA", "olean", &mod_a);
    write_module_bytes(&lib, "ModB", "olean", &mod_b);
    write_module_bytes(&lib, "ModC", "olean", &mod_c);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Independently verify and cache ModA and ModB under --strict-arena.
    let out_a = run_sieve(&[
        "--olean",
        "ModA",
        "--lean-path",
        lp,
        "--strict-arena",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_a.status.code(),
        Some(0),
        "ModA failed: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    let out_b = run_sieve(&[
        "--olean",
        "ModB",
        "--lean-path",
        lp,
        "--strict-arena",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_b.status.code(),
        Some(0),
        "ModB failed: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert_eq!(count_certs(&cache), 2);

    // 2. Dirty ModC importing BOTH cached ModA and cached ModB MUST REJECT (exit 1) and
    //    write ZERO new certs — never bypass cycle detection or hide real axioms!
    let out_c = run_sieve(&[
        "--olean",
        "ModC",
        "--lean-path",
        lp,
        "--strict-arena",
        "--allowed-axioms",
        "",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_c.status.code(),
        Some(1),
        "circular False proof via cached ModA + cached ModB + dirty ModC MUST be REJECTED; stderr: {}",
        String::from_utf8_lossy(&out_c.stderr)
    );
    assert_eq!(
        count_certs(&cache),
        2,
        "rejected ModC must NOT write any cert"
    );
    assert!(
        find_module_cert(&cache, "ModC").is_none(),
        "ModC cert must not exist"
    );

    // 3. Multi-root `--olean ModA --olean ModB` with both cached MUST also REJECT and write 0 ccerts!
    let out_ab = run_sieve(&[
        "--olean",
        "ModA",
        "--olean",
        "ModB",
        "--lean-path",
        lp,
        "--strict-arena",
        "--allowed-axioms",
        "",
        "--olean-cache",
        cd,
    ]);
    assert_eq!(
        out_ab.status.code(),
        Some(1),
        "multi-root cached ModA + ModB cycle MUST be REJECTED"
    );
    assert_eq!(count_certs(&cache), 2);

    // 4. Cached ModA + dirty ModB + dirty ModC (remove ModB cert) MUST also REJECT!
    fs::remove_file(find_module_cert(&cache, "ModB").expect("ModB cert")).unwrap();
    let out_c_mixed = run_sieve(&[
        "--olean",
        "ModC",
        "--lean-path",
        lp,
        "--strict-arena",
        "--allowed-axioms",
        "",
        "--olean-cache",
        cd,
    ]);
    assert_eq!(
        out_c_mixed.status.code(),
        Some(1),
        "cached ModA + dirty ModB + dirty ModC cycle MUST be REJECTED"
    );
    assert_eq!(count_certs(&cache), 1);
}

#[test]
fn olean_cache_p0_2_multi_root_kproof_circular_extra_theorem_rejected() {
    let tmp = TempDir::new("cache-p0-2");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Base defines `P : Prop` and `pfP : P`.
    let base_b = build_rich_olean(&[], &[("P", false, None), ("pfP", false, Some("P"))], &[]);
    // RootA: `T1 := pfP`, `T2 := T1` (valid acyclic standalone).
    let root_a = build_rich_olean(&["Base"], &[], &[("T1", "P", "pfP"), ("T2", "P", "T1")]);
    // RootB: `T2 := pfP`, `T1 := T2` (valid acyclic standalone; combined with RootA forms a
    // circular extra_theorem cycle `T1 <-> T2`!).
    let root_b = build_rich_olean(&["Base"], &[], &[("T2", "P", "pfP"), ("T1", "P", "T2")]);

    write_module_bytes(&lib, "Base", "olean", &base_b);
    write_module_bytes(&lib, "RootA", "olean", &root_a);
    write_module_bytes(&lib, "RootB", "olean", &root_b);

    // Build a valid `.kproof` overlay declaring `KThm : P := pfP`.
    let mut kb = KProofBuilder::new();
    let nm_mod = kb.name_path(&["KMod"]);
    let nm_p = kb.name_path(&["P"]);
    let nm_pf = kb.name_path(&["pfP"]);
    let nm_kthm = kb.name_path(&["KThm"]);
    let e_p = kb.expr_const(nm_p, &[]);
    let e_pf = kb.expr_const(nm_pf, &[]);
    kb.decl_thm(nm_kthm, &[], e_p, e_pf, &[nm_kthm]);
    let kproof_path = tmp.path().join("overlay.kproof");
    fs::write(&kproof_path, kb.finish(nm_mod, &[])).unwrap();

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();
    let kp = kproof_path.to_str().unwrap();

    // Cache RootA and RootB individually (both valid on their own).
    assert_eq!(
        run_sieve(&["--olean", "RootA", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_sieve(&["--olean", "RootB", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(count_certs(&cache), 3);

    // Multi-root `--olean RootA --olean RootB --kproof overlay.kproof --olean-cache` MUST
    // NOT bypass `validate_extra_theorems_against_arena` & `check_reexport_and_upgrade_cycles`,
    // MUST REJECT (exit 1), and MUST NOT emit `.ccert`!
    let out = run_sieve(&[
        "--olean",
        "RootA",
        "--olean",
        "RootB",
        "--kproof",
        kp,
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out.status.code(),
        Some(1),
        "multi-root circular extra_theorem with --kproof MUST be REJECTED; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        count_certs(&cache),
        3,
        "rejected multi-root base must NOT emit a .ccert"
    );

    // Multi-root `--olean RootA --olean RootB --olean-cache` (even WITHOUT `--kproof`)
    // MUST ALSO decode full bodies and REJECT the circular extra_theorem cycle!
    let out_no_kp = run_sieve(&[
        "--olean",
        "RootA",
        "--olean",
        "RootB",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_no_kp.status.code(),
        Some(1),
        "multi-root circular extra_theorem WITHOUT --kproof MUST also be REJECTED; stderr: {}",
        String::from_utf8_lossy(&out_no_kp.stderr)
    );
    assert_eq!(
        count_certs(&cache),
        3,
        "rejected multi-root without --kproof must NOT emit a .ccert"
    );
}

#[test]
fn olean_cache_p0_3_cold_lazy_proofs_cross_module_upgrade_never_emits_standalone_cert() {
    let tmp = TempDir::new("cache-p0-3");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // ModA declares `axiom X : False`.
    let mod_a = build_church_false_olean(&[], &["X"], &[]);
    // ModB imports ModA, declares `axiom pfB : False`, and upgrades `X` to `theorem X := pfB`.
    let mod_b = build_church_false_olean(&["ModA"], &["pfB"], &[("X", "pfB")]);

    write_module_bytes(&lib, "ModA", "olean", &mod_a);
    write_module_bytes(&lib, "ModB", "olean", &mod_b);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold `--lazy-proofs --olean-cache` on ModB succeeds, but MUST NOT emit standalone ModA.cert!
    let out_lazy = run_sieve(&[
        "--olean",
        "ModB",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_lazy.status.code(),
        Some(0),
        "ModB lazy failed: {}",
        String::from_utf8_lossy(&out_lazy.stderr)
    );
    assert!(
        find_module_cert(&cache, "ModA").is_none(),
        "cold --lazy-proofs with cross-module Axiom->Theorem upgrade must NEVER emit standalone ModA.cert"
    );

    // 2. Subsequent standalone `--olean ModA --allowed-axioms "" --olean-cache` MUST REJECT ModA!
    let out_a = run_sieve(&[
        "--olean",
        "ModA",
        "--lean-path",
        lp,
        "--allowed-axioms",
        "",
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_a.status.code(),
        Some(1),
        "standalone ModA MUST be REJECTED under --allowed-axioms \"\" (uses axiom X); stderr: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );

    // 3. Direct check that `populate_plan_part_hashes` fails closed on load_order,
    //    imports, duplicate module entries, module count, file size, or sidecar mismatch!
    use flk_frontend::blake3::blake3_bytes;
    use sieve::kernel::{CheckPolicy, KERNEL_FEATURE_PROFILE};
    use sieve::parse::olean_cache::{
        plan_cached_closure, populate_plan_part_hashes, ModulePartHashes, OleanCacheKeyConfig,
        OleanCacheStore,
    };
    use sieve::parse::olean_loader::{LoadOptions, OleanSearchPath};

    let fresh_store = OleanCacheStore::new(tmp.path().join("fresh_cache"));
    let search = OleanSearchPath::new(vec![lib.clone()]);
    let key_cfg = OleanCacheKeyConfig {
        policy: CheckPolicy::OleanLibrary,
        public_only: false,
        verify_builtins: false,
        strict_toolchain: true,
        verify_cache_rate: 0,
        kernel_feature_profile: KERNEL_FEATURE_PROFILE,
        builtins_audit_compiled: true,
    };
    let mut plan = plan_cached_closure(
        &search,
        &["ModB"],
        LoadOptions::default(),
        key_cfg,
        &fresh_store,
        1,
    )
    .expect("plan ModB");
    let ph_a = ModulePartHashes {
        pub_bytes: mod_a.len() as u64,
        pub_hash: blake3_bytes(&mod_a),
        ..ModulePartHashes::default()
    };
    let ph_b = ModulePartHashes {
        pub_bytes: mod_b.len() as u64,
        pub_hash: blake3_bytes(&mod_b),
        ..ModulePartHashes::default()
    };
    let parts = vec![("ModA".to_string(), ph_a), ("ModB".to_string(), ph_b)];
    // Wrong load_order -> fails closed (false).
    assert!(!populate_plan_part_hashes(
        &mut plan,
        &parts,
        &["ModB".to_string(), "ModA".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
    // Wrong direct imports -> fails closed (false).
    assert!(!populate_plan_part_hashes(
        &mut plan,
        &parts,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec![]],
    ));
    // Duplicate module entry with matching total length -> fails closed (false).
    let dup_parts = vec![("ModA".to_string(), ph_a), ("ModA".to_string(), ph_a)];
    assert!(!populate_plan_part_hashes(
        &mut plan,
        &dup_parts,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
    // Extra bogus module entry in list -> fails closed (false).
    let mut extra_parts = parts.clone();
    extra_parts.push(("Bogus".to_string(), ModulePartHashes::default()));
    assert!(!populate_plan_part_hashes(
        &mut plan,
        &extra_parts,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
    // Wrong file size -> fails closed (false) and does not partially mutate `plan`.
    let mut bad_size = parts.clone();
    bad_size[1].1.pub_bytes += 1;
    assert!(!populate_plan_part_hashes(
        &mut plan,
        &bad_size,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
    assert!(plan.modules[0].part_hashes.is_none());
    // Exact match -> succeeds (true).
    assert!(populate_plan_part_hashes(
        &mut plan,
        &parts,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
}

#[test]
fn olean_cache_p0_4_verify_caches_declines_on_warm_cache_and_profile_folded() {
    use sieve::kernel::{KERNEL_FEATURE_PROFILE, VERIFY_CACHES_COMPILED};
    use sieve::parse::olean_cache::cache_binary_fingerprint_blake3;

    assert!(KERNEL_FEATURE_PROFILE.contains("minimal-tcb="));
    assert!(KERNEL_FEATURE_PROFILE.contains("accel-vm="));
    assert!(KERNEL_FEATURE_PROFILE.contains("verify-caches="));
    let fp = cache_binary_fingerprint_blake3().expect("binary fingerprint available");
    assert_ne!(fp, [0u8; 32]);

    let tmp = TempDir::new("cache-p0-4");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");
    let m = build_rich_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        &[("SafeThm", "P", "pfP")],
    );
    write_module_bytes(&lib, "SafeMod", "olean", &m);
    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // Warm the cache cleanly.
    assert_eq!(
        run_sieve(&["--olean", "SafeMod", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    let warm = run_sieve(&[
        "--olean",
        "SafeMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&warm.stderr).contains("olean_cache: hits=1 misses=0"));

    // On a non-`verify-caches` build, `--verify-caches` and `--verify-sample` MUST return
    // DECLINED (exit 2) even on a 100% warm cache!
    if !VERIFY_CACHES_COMPILED {
        let out_vc = run_sieve(&[
            "--olean",
            "SafeMod",
            "--lean-path",
            lp,
            "--olean-cache",
            cd,
            "--verify-caches",
        ]);
        assert_eq!(
            out_vc.status.code(),
            Some(2),
            "--verify-caches on warm cache must DECLINE (exit 2) without --features verify-caches"
        );
        let out_vs = run_sieve(&[
            "--olean",
            "SafeMod",
            "--lean-path",
            lp,
            "--olean-cache",
            cd,
            "--verify-sample",
            "10",
        ]);
        assert_eq!(
            out_vs.status.code(),
            Some(2),
            "--verify-sample on warm cache must DECLINE (exit 2) without --features verify-caches"
        );
    }
}

#[test]
fn olean_cache_p1_p2_extra_theorem_sorry_warm_lazy_snapshot_and_safe_checked() {
    let tmp = TempDir::new("cache-p1-p2");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // 1. P1-3: `sorry_declarations` on `extra_theorems` targeting a CLEAN cached module.
    //    Base proves `CleanT : P := pfP` (zero sorry!).
    //    DirtyReexp imports Base and re-exports `CleanT : P := sorryAx` (extra_theorem with sorry!).
    let base_b = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pfP", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[("CleanT", "P", "pfP")],
    );
    let dirty_reexp = build_rich_olean(&["Base"], &[], &[("CleanT", "P", "sorryAx")]);
    write_module_bytes(&lib, "Base", "olean", &base_b);
    write_module_bytes(&lib, "DirtyReexp", "olean", &dirty_reexp);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // Populate clean Base.cert first.
    let out_base = run_sieve(&[
        "--olean",
        "Base",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
    ]);
    assert_eq!(out_base.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_base.stdout),
            "sorry_declarations"
        ),
        "[]"
    );

    // Partial hit on DirtyReexp (Base cached, DirtyReexp dirty) -> MUST report CleanT in sorry_declarations!
    let out_reexp_partial = run_sieve(&[
        "--olean",
        "DirtyReexp",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_reexp_partial.status.code(), Some(0));
    let sorries_partial = extract_json_str_array(
        &String::from_utf8_lossy(&out_reexp_partial.stdout),
        "sorry_declarations",
    );
    assert!(
        sorries_partial.contains("CleanT"),
        "partial hit extra_theorem sorry must be reported, got {sorries_partial}"
    );

    // Warm hit on DirtyReexp -> MUST STILL report CleanT in sorry_declarations (not dropped)!
    let out_reexp_warm = run_sieve(&[
        "--olean",
        "DirtyReexp",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_reexp_warm.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out_reexp_warm.stderr).contains("olean_cache: hits=2 misses=0")
    );
    let sorries_warm = extract_json_str_array(
        &String::from_utf8_lossy(&out_reexp_warm.stdout),
        "sorry_declarations",
    );
    assert!(
        sorries_warm.contains("CleanT"),
        "warm hit extra_theorem sorry must NOT be dropped, got {sorries_warm}"
    );

    // Innocent Base.cert MUST remain clean (`sorry_declarations == []`).
    let out_base_again = run_sieve(&[
        "--olean",
        "Base",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
    ]);
    assert_eq!(out_base_again.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_base_again.stdout),
            "sorry_declarations"
        ),
        "[]"
    );

    // 2. P1-5: Warm `--lazy-proofs --olean-cache --snapshot-out` MUST write a valid full v2
    //    snapshot (NOT a broken legacy v1 lazy snapshot refusing `--allowed-axioms` / `--kproof`)!
    let clean_mod = build_rich_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        &[("RootThm", "P", "pfP")],
    );
    write_module_bytes(&lib, "CleanRoot", "olean", &clean_mod);
    let lazy_cache = tmp.path().join("lazy_snap_cache");
    let lcd = lazy_cache.to_str().unwrap();

    // Cold populate via --lazy-proofs.
    assert_eq!(
        run_sieve(&[
            "--olean",
            "CleanRoot",
            "--lean-path",
            lp,
            "--lazy-proofs",
            "--olean-cache",
            lcd,
        ])
        .status
        .code(),
        Some(0)
    );

    // Warm run with --lazy-proofs --olean-cache --snapshot-out.
    let snap_path = tmp.path().join("warm_lazy.flksnap");
    let out_snap = run_sieve(&[
        "--olean",
        "CleanRoot",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        lcd,
        "--snapshot-out",
        snap_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(
        out_snap.status.code(),
        Some(0),
        "warm lazy snapshot failed: {}",
        String::from_utf8_lossy(&out_snap.stderr)
    );
    // P2-3: safe_checked must be 3 (not 0) even though --snapshot-out disabled Case A!
    let snap_json = String::from_utf8_lossy(&out_snap.stdout);
    assert!(
        snap_json.contains("\"safe_checked\": 3"),
        "expected safe_checked: 3 on warm --snapshot-out, got: {snap_json}"
    );

    // Re-load warm snapshot with `--allowed-axioms` AND `--check-axioms-of` -> MUST succeed (not
    // fail with SNAPSHOT_LAZY_UNSUPPORTED_WITH_AXIOM_AUDIT)!
    let out_snap_audit = run_sieve(&[
        "--snapshot-in",
        snap_path.to_str().unwrap(),
        "--allowed-axioms",
        "P,pfP",
        "--check-axioms-of",
        "RootThm",
    ]);
    assert_eq!(
        out_snap_audit.status.code(),
        Some(0),
        "warm lazy snapshot must support --allowed-axioms / --check-axioms-of; stderr: {}",
        String::from_utf8_lossy(&out_snap_audit.stderr)
    );

    // Re-load warm snapshot with a valid `--kproof` overlay -> MUST succeed (not fail with
    // SNAPSHOT_LAZY_UNSUPPORTED_WITH_KPROOF)!
    let mut kb = KProofBuilder::new();
    let nm_mod = kb.name_path(&["SnapK"]);
    let nm_p = kb.name_path(&["P"]);
    let nm_pf = kb.name_path(&["pfP"]);
    let nm_kt = kb.name_path(&["K2"]);
    let e_p = kb.expr_const(nm_p, &[]);
    let e_pf = kb.expr_const(nm_pf, &[]);
    kb.decl_thm(nm_kt, &[], e_p, e_pf, &[nm_kt]);
    let kp2 = tmp.path().join("snap_overlay.kproof");
    fs::write(&kp2, kb.finish(nm_mod, &[])).unwrap();

    let out_snap_kp = run_sieve(&[
        "--snapshot-in",
        snap_path.to_str().unwrap(),
        "--kproof",
        kp2.to_str().unwrap(),
    ]);
    assert_eq!(
        out_snap_kp.status.code(),
        Some(0),
        "warm lazy snapshot must support --kproof; stderr: {}",
        String::from_utf8_lossy(&out_snap_kp.stderr)
    );

    // 3. P2-3: Accurate `safe_checked` (3, not 0) on warm cache when `--check-axioms-of` or
    //    `--receipt-out` disables Case A!
    let out_check_of = run_sieve(&[
        "--olean",
        "CleanRoot",
        "--lean-path",
        lp,
        "--olean-cache",
        lcd,
        "--check-axioms-of",
        "RootThm",
        "--json",
    ]);
    assert_eq!(out_check_of.status.code(), Some(0));
    let co_json = String::from_utf8_lossy(&out_check_of.stdout);
    assert!(
        co_json.contains("\"safe_checked\": 3"),
        "expected safe_checked: 3 on warm --check-axioms-of, got: {co_json}"
    );

    let receipt_path = tmp.path().join("warm_receipt.json");
    let out_receipt = run_sieve(&[
        "--olean",
        "CleanRoot",
        "--lean-path",
        lp,
        "--olean-cache",
        lcd,
        "--receipt-out",
        receipt_path.to_str().unwrap(),
        "--json",
    ]);
    assert_eq!(out_receipt.status.code(), Some(0));
    let rc_json = String::from_utf8_lossy(&out_receipt.stdout);
    assert!(
        rc_json.contains("\"safe_checked\": 3"),
        "expected safe_checked: 3 on warm --receipt-out, got: {rc_json}"
    );
}

#[test]
fn olean_cache_ancestor_eq_lemma_reexport_all_certs_warm_hit_subset_and_sorry_isolation() {
    // Models real Lean 4 ancestor equation-lemma re-exports (e.g., `List.map.eq_def` in
    // `Init`/`Std`/`Lean`):
    // - `Base`: defines `P`, `pfP`, `pfP2`, `sorryAx`, and `theorem eq_def : P := pfP` (clean!).
    // - `Mid`: imports `Base`, re-declares `theorem eq_def : P := pfP2` (distinct clean proof ->
    //   ancestor `extra_theorem`), plus `theorem mid_thm : P := eq_def`.
    // - `Leaf`: imports `Mid`, declares `theorem leaf_thm : P := mid_thm`.
    let tmp = TempDir::new("cache-ancestor-reexp");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    let base_b = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pfP", false, Some("P")),
            ("pfP2", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[("eq_def", "P", "pfP")],
    );
    let mid_clean = build_rich_olean(
        &["Base"],
        &[],
        &[("eq_def", "P", "pfP2"), ("mid_thm", "P", "eq_def")],
    );
    let leaf_b = build_rich_olean(&["Mid"], &[], &[("leaf_thm", "P", "mid_thm")]);

    write_module_bytes(&lib, "Base", "olean", &base_b);
    write_module_bytes(&lib, "Mid", "olean", &mid_clean);
    write_module_bytes(&lib, "Leaf", "olean", &leaf_b);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold run MUST write ALL 3 certs (Base, Mid, Leaf), NOT just 1 root cert!
    let out_cold = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_cold.status.code(), Some(0));
    assert_eq!(
        count_certs(&cache),
        3,
        "ancestor equation-lemma re-export must emit all 3 certs (Base, Mid, Leaf)"
    );
    assert!(find_module_cert(&cache, "Base").is_some());
    assert!(find_module_cert(&cache, "Mid").is_some());
    assert!(find_module_cert(&cache, "Leaf").is_some());
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_cold.stdout),
            "sorry_declarations"
        ),
        "[]"
    );

    // 2. Warm 100% hit: hits=3 misses=0!
    let out_warm = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_warm.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out_warm.stderr).contains("olean_cache: hits=3 misses=0"),
        "expected 3/3 warm hit, got: {}",
        String::from_utf8_lossy(&out_warm.stderr)
    );

    // 3. 1-DirtyLeaf (delete Leaf.cert): hits=2 misses=1 AND subset checking checks ONLY Leaf's
    //    1 declaration (`safe_checked: 1`, NOT full re-decode of all 8 decls)!
    fs::remove_file(find_module_cert(&cache, "Leaf").expect("Leaf cert")).unwrap();
    let out_1dirty = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_1dirty.status.code(), Some(0));
    let stderr_1dirty = String::from_utf8_lossy(&out_1dirty.stderr);
    assert!(
        stderr_1dirty.contains("olean_cache: hits=2 misses=1"),
        "expected hits=2 misses=1, got: {stderr_1dirty}"
    );
    let json_1dirty = String::from_utf8_lossy(&out_1dirty.stdout);
    assert!(
        json_1dirty.contains("\"safe_checked\": 1"),
        "1-DirtyLeaf must run subset checking on ONLY Leaf (safe_checked=1), got: {json_1dirty}"
    );

    // 4. Cold `--lazy-proofs --olean-cache` MUST ALSO emit all 3 certs and warm-hit 3/3!
    let lazy_cache = tmp.path().join("lazy_cache");
    let lcd = lazy_cache.to_str().unwrap();
    let out_lazy_cold = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        lcd,
        "--stats",
    ]);
    assert_eq!(out_lazy_cold.status.code(), Some(0));
    assert_eq!(
        count_certs(&lazy_cache),
        3,
        "cold --lazy-proofs with ancestor re-export must emit all 3 certs"
    );
    let out_lazy_warm = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        lcd,
        "--stats",
    ]);
    assert_eq!(out_lazy_warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_lazy_warm.stderr).contains("olean_cache: hits=3 misses=0"));

    // 5. Sorry isolation when Mid's re-declared `eq_def` contains `sorryAx`:
    //    `Base`'s cert MUST stay sorry-free (`[]`), while `Mid` & `Leaf` MUST carry `eq_def`!
    let sorry_cache = tmp.path().join("sorry_cache");
    let scd = sorry_cache.to_str().unwrap();
    let mid_sorry = build_rich_olean(
        &["Base"],
        &[],
        &[("eq_def", "P", "sorryAx"), ("mid_thm", "P", "eq_def")],
    );
    write_module_bytes(&lib, "Mid", "olean", &mid_sorry);

    let out_scold = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        scd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_scold.status.code(), Some(0));
    assert_eq!(count_certs(&sorry_cache), 3);
    let scold_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_scold.stdout),
        "sorry_declarations",
    );
    assert!(
        scold_sorries.contains("eq_def")
            && scold_sorries.contains("mid_thm")
            && scold_sorries.contains("leaf_thm"),
        "expected eq_def + mid_thm + leaf_thm in sorry_declarations, got: {scold_sorries}"
    );

    // Standalone `Base` hits Base.cert and MUST be 100% sorry-free!
    let out_base_clean = run_sieve(&[
        "--olean",
        "Base",
        "--lean-path",
        lp,
        "--olean-cache",
        scd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_base_clean.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out_base_clean.stderr).contains("olean_cache: hits=1 misses=0")
    );
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_base_clean.stdout),
            "sorry_declarations"
        ),
        "[]",
        "innocent Base.cert must stay 100% sorry-free!"
    );

    // Standalone `Mid` hits Mid.cert and carries `eq_def` + `mid_thm`!
    let out_mid_sorry = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--olean-cache",
        scd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_mid_sorry.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_mid_sorry.stderr).contains("olean_cache: hits=2 misses=0"));
    let mid_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_mid_sorry.stdout),
        "sorry_declarations",
    );
    assert!(
        mid_sorries.contains("eq_def") && mid_sorries.contains("mid_thm"),
        "Mid.cert must carry eq_def + mid_thm sorries, got: {mid_sorries}"
    );

    // 1-DirtyLeaf on sorry Leaf (delete Leaf.cert): subset check runs ONLY Leaf (`safe_checked=1`)
    // AND cached Mid.cert seeds `eq_def` + `mid_thm` so `leaf_thm` is STILL flagged as sorry!
    fs::remove_file(find_module_cert(&sorry_cache, "Leaf").expect("Leaf cert")).unwrap();
    let out_sleaf = run_sieve(&[
        "--olean",
        "Leaf",
        "--lean-path",
        lp,
        "--olean-cache",
        scd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_sleaf.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_sleaf.stderr).contains("olean_cache: hits=2 misses=1"));
    let sleaf_json = String::from_utf8_lossy(&out_sleaf.stdout);
    assert!(
        sleaf_json.contains("\"safe_checked\": 1"),
        "1-DirtyLeaf on sorry Leaf must still subset-check only Leaf, got: {sleaf_json}"
    );
    let sleaf_sorries = extract_json_str_array(&sleaf_json, "sorry_declarations");
    assert!(
        sleaf_sorries.contains("leaf_thm") && sleaf_sorries.contains("eq_def"),
        "1-DirtyLeaf on sorry Leaf must still propagate eq_def -> leaf_thm sorry, got: {sleaf_sorries}"
    );
}

#[test]
fn olean_cache_sibling_eq_lemma_reexport_certs_subset_and_sorry_fail_closed() {
    let tmp = TempDir::new("cache-sibling-eq");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Mirrors Lean 4.38 `Init`/`Std`/`Lean` sibling equation-lemma synthesis (e.g.,
    // `String.Slice.Pos.skipWhile._unary.induct_unfolding`):
    // - `Base` defines `P : Prop`, `pf1 : P`, `pf2 : P`, `sorryAx : P`.
    // - `SibA` and `SibB` are SIBLINGS (neither imports the other!), BOTH synthesize an
    //   identical helper theorem `shared_congr : P := pf1` AND a distinct-proof `eq_def : P`
    //   referencing their own private helper + `shared_congr`.
    // - `Root` imports both `SibA` and `SibB` and proves `root_thm : P := eq_def`.
    let base = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pf1", false, Some("P")),
            ("pf2", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[],
    );
    let sib_a = build_rich_olean(
        &["Base"],
        &[],
        &[
            ("shared_congr", "P", "pf1"),
            ("priv_a", "P", "shared_congr"),
            ("eq_def", "P", "priv_a"),
        ],
    );
    let sib_b = build_rich_olean(
        &["Base"],
        &[],
        &[
            ("shared_congr", "P", "pf1"),
            ("priv_b", "P", "shared_congr"),
            ("eq_def", "P", "priv_b"),
        ],
    );
    let root = build_rich_olean(&["SibA", "SibB"], &[], &[("root_thm", "P", "eq_def")]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "SibA", "olean", &sib_a);
    write_module_bytes(&lib, "SibB", "olean", &sib_b);
    write_module_bytes(&lib, "Root", "olean", &root);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold run MUST emit ALL 4 certs (Base, SibA, SibB, Root)!
    let out_cold = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_cold.status.code(),
        Some(0),
        "cold Root failed: {}",
        String::from_utf8_lossy(&out_cold.stderr)
    );
    assert_eq!(
        count_certs(&cache),
        4,
        "cold run with self-contained sibling eq_def re-exports must emit all 4 certs"
    );

    // 2. Warm-100% hits 4/4 with check_time=0.000s!
    let out_warm = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_warm.status.code(), Some(0));
    let warm_err = String::from_utf8_lossy(&out_warm.stderr);
    assert!(
        warm_err.contains("olean_cache: hits=4 misses=0") && warm_err.contains("check_time=0.000s"),
        "expected Warm-100% 4/0 hit, got:\n{warm_err}"
    );

    // 3. 1-DirtyLeaf with a verified common cached descendant witness (`UserLeaf` importing
    //    cached `Root`, where `Root.cert` already cryptographically verified `SibA` and `SibB`
    //    together): hits=4 misses=1, subset check runs ONLY `user_thm` (`safe_checked == 1`)!
    let user_leaf = build_rich_olean(&["Root"], &[], &[("user_thm", "P", "root_thm")]);
    write_module_bytes(&lib, "UserLeaf", "olean", &user_leaf);
    let out_dirty = run_sieve(&[
        "--olean",
        "UserLeaf",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_dirty.status.code(), Some(0));
    let dirty_err = String::from_utf8_lossy(&out_dirty.stderr);
    let dirty_json = String::from_utf8_lossy(&out_dirty.stdout);
    assert!(
        dirty_err.contains("olean_cache: hits=4 misses=1"),
        "expected 4/1 hit on dirty UserLeaf over cached Root witness, got:\n{dirty_err}"
    );
    assert!(
        dirty_json.contains("\"safe_checked\": 1"),
        "expected subset check safe_checked==1 (user_thm only), got:\n{dirty_json}"
    );

    // 4. Cold `--lazy-proofs` MUST ALSO emit all 4 certs and warm-hit 4/4!
    let lazy_cache = tmp.path().join("lazy_cache");
    let lcd = lazy_cache.to_str().unwrap();
    let out_lazy = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        lcd,
        "--stats",
    ]);
    assert_eq!(out_lazy.status.code(), Some(0));
    assert_eq!(
        count_certs(&lazy_cache),
        4,
        "cold --lazy-proofs with sibling eq_def must emit all 4 certs"
    );

    // 5. Sorry fail-closed on sibling extra_theorem: if SibB's `eq_def` uses `sorryAx`,
    //    `emit_all_dirty` MUST fail closed (only Root.cert written, innocent SibA.cert NOT
    //    emitted/polluted), AND Root's cert MUST carry `eq_def` + `root_thm` sorries!
    let sorry_cache = tmp.path().join("sorry_cache");
    let scd = sorry_cache.to_str().unwrap();
    let sib_b_sorry = build_rich_olean(
        &["Base"],
        &[],
        &[
            ("shared_congr", "P", "pf1"),
            ("priv_b", "P", "sorryAx"),
            ("eq_def", "P", "priv_b"),
        ],
    );
    write_module_bytes(&lib, "SibB", "olean", &sib_b_sorry);

    let out_scold = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        scd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_scold.status.code(), Some(0));
    assert_eq!(
        count_certs(&sorry_cache),
        1,
        "sorry-tainted sibling extra_theorem must fail closed and emit only Root.cert"
    );
    assert!(
        find_module_cert(&sorry_cache, "SibA").is_none(),
        "SibA.cert must not be emitted when sibling extra_theorem is sorry-tainted"
    );
    let out_swarm = run_sieve(&[
        "--olean",
        "Root",
        "--lean-path",
        lp,
        "--olean-cache",
        scd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_swarm.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out_swarm.stderr).contains("olean_cache: hits=4 misses=0"),
        "Warm-100% single-root Root.cert must still hit 4/0 even when intermediate certs suppressed"
    );
    let swarm_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_swarm.stdout),
        "sorry_declarations",
    );
    assert!(
        swarm_sorries.contains("eq_def") && swarm_sorries.contains("root_thm"),
        "warm Root.cert must preserve eq_def + root_thm sorries, got: {swarm_sorries}"
    );
}

/// Helper to build a small `.olean` v2 module for P1-1 `--verify-builtins` split-module tests:
/// - `include_partial_uint32 = true`: emits canonical `Nat`, `Nat.le`, `Fin`, `myAdd`, `myMul`,
///   `myPow`, `BitVec` (using `myPow`), and `UInt32` (`UInt32.ofBitVec : BitVec 32 -> UInt32`).
///   This passes kernel checking 100% standalone, but FAILS `--verify-builtins` standalone
///   because `Nat.pow` is not yet defined (`UInt32.ofBitVec requires verified Nat.pow`).
/// - `include_nat_pow_aliases = true`: emits `def Nat.add := myAdd`, `def Nat.mul := myMul`,
///   `def Nat.pow := myPow`, completing `--verify-builtins`!
fn build_split_uint32_olean(
    imports: &[&str],
    include_partial_uint32: bool,
    include_nat_pow_aliases: bool,
) -> Vec<u8> {
    let mut b = OleanBuilder::new();
    let small = |k: u64| (k << 1) | 1;
    let list_nil = 1u64;
    let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
    let list_of = |b: &mut OleanBuilder, items: &[u64]| {
        let mut cur = list_nil;
        for &it in items.iter().rev() {
            cur = b.ctor(1, &[it, cur], &[]);
        }
        cur
    };

    let mut imp_items = Vec::new();
    for imp in imports {
        let n = b.name(imp.split('.'));
        imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
    }
    let imports_arr = b.array(&imp_items);

    let lvl0 = 1u64; // Level.zero
    let lvl1 = b.ctor(1, &[lvl0], &[0; 8]); // Level.succ 0
    let prop = b.ctor(3, &[lvl0], &[0; 8]); // Sort 0
    let type0 = b.ctor(3, &[lvl1], &[0; 8]); // Sort 1
    let anon = 1u64; // Name.anonymous

    let e_bvar = |b: &mut OleanBuilder, k: u64| b.ctor(0, &[small(k)], &[0; 8]);
    let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
    let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);
    let e_lam = |b: &mut OleanBuilder, nm: u64, ty: u64, bd: u64, bi: u8| {
        b.ctor(6, &[nm, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, bi])
    };
    let e_pi = |b: &mut OleanBuilder, nm: u64, ty: u64, bd: u64, bi: u8| {
        b.ctor(7, &[nm, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, bi])
    };

    let n_nat = b.name(["Nat"]);
    let n_zero = b.name(["Nat", "zero"]);
    let n_succ = b.name(["Nat", "succ"]);
    let n_nat_rec = b.name(["Nat", "rec"]);
    let n_my_add = b.name(["myAdd"]);
    let n_my_mul = b.name(["myMul"]);
    let n_my_pow = b.name(["myPow"]);

    let c_nat = e_const(&mut b, n_nat, list_nil);
    let c_zero = e_const(&mut b, n_zero, list_nil);
    let c_succ = e_const(&mut b, n_succ, list_nil);
    let c_my_add = e_const(&mut b, n_my_add, list_nil);
    let c_my_mul = e_const(&mut b, n_my_mul, list_nil);
    let c_my_pow = e_const(&mut b, n_my_pow, list_nil);

    let nat_bin_ty = {
        let t1 = e_pi(&mut b, anon, c_nat, c_nat, 0);
        e_pi(&mut b, anon, c_nat, t1, 0)
    };

    let mut names_vec = Vec::new();
    let mut consts_vec = Vec::new();

    if include_partial_uint32 {
        // 1. Canonical `Nat` inductive + `Nat.zero` + `Nat.succ` + `Nat.rec`.
        let succ_ty = e_pi(&mut b, anon, c_nat, c_nat, 0);
        let n_u = b.name(["u"]);
        let lv_u = b.ctor(4, &[n_u], &[0; 8]);
        let sort_u = b.ctor(3, &[lv_u], &[0; 8]);
        let lv_u_list = cons(&mut b, n_u, list_nil);
        let b0 = e_bvar(&mut b, 0);
        let b1 = e_bvar(&mut b, 1);
        let b2 = e_bvar(&mut b, 2);
        let b3 = e_bvar(&mut b, 3);

        let motive_ty = e_pi(&mut b, anon, c_nat, sort_u, 0);
        let zero_minor_ty = e_app(&mut b, b0, c_zero);
        let succ_n = e_app(&mut b, c_succ, b1);
        let motive_succ_n = e_app(&mut b, b3, succ_n);
        let motive_n = e_app(&mut b, b2, b0);
        let succ_minor_inner = e_pi(&mut b, anon, motive_n, motive_succ_n, 0);
        let succ_minor_ty = e_pi(&mut b, anon, c_nat, succ_minor_inner, 0);
        let motive_t = e_app(&mut b, b3, b0);
        let rec_ty_3 = e_pi(&mut b, anon, c_nat, motive_t, 0);
        let rec_ty_2 = e_pi(&mut b, anon, succ_minor_ty, rec_ty_3, 0);
        let rec_ty_1 = e_pi(&mut b, anon, zero_minor_ty, rec_ty_2, 0);
        let rec_ty = e_pi(&mut b, anon, motive_ty, rec_ty_1, 0);

        // Recursor rules for Nat.zero and Nat.succ
        let rule_zero_rhs = {
            let l2 = e_lam(&mut b, anon, succ_minor_ty, b1, 0);
            let l1 = e_lam(&mut b, anon, zero_minor_ty, l2, 0);
            e_lam(&mut b, anon, motive_ty, l1, 0)
        };
        let rule_succ_rhs = {
            let lv_u_expr_list = cons(&mut b, lv_u, list_nil);
            let c_rec_u = e_const(&mut b, n_nat_rec, lv_u_expr_list);
            let r1 = e_app(&mut b, c_rec_u, b3);
            let r2 = e_app(&mut b, r1, b2);
            let r3 = e_app(&mut b, r2, b1);
            let ih = e_app(&mut b, r3, b0);
            let ms_n = e_app(&mut b, b1, b0);
            let body = e_app(&mut b, ms_n, ih);
            let l3 = e_lam(&mut b, anon, c_nat, body, 0);
            let l2 = e_lam(&mut b, anon, succ_minor_ty, l3, 0);
            let l1 = e_lam(&mut b, anon, zero_minor_ty, l2, 0);
            e_lam(&mut b, anon, motive_ty, l1, 0)
        };
        let rule_zero = b.ctor(0, &[n_zero, small(0), rule_zero_rhs], &[]);
        let rule_succ = b.ctor(0, &[n_succ, small(1), rule_succ_rhs], &[]);
        let nat_rules = list_of(&mut b, &[rule_zero, rule_succ]);
        let nat_all = cons(&mut b, n_nat, list_nil);
        let nat_ctors = list_of(&mut b, &[n_zero, n_succ]);

        let c_nat_common = b.ctor(0, &[n_nat, list_nil, type0], &[]);
        let nat_ind_val = b.ctor(
            0,
            &[
                c_nat_common,
                small(0),
                small(0),
                nat_all,
                nat_ctors,
                small(0),
            ],
            &[1, 0, 0],
        );
        names_vec.push(n_nat);
        consts_vec.push(b.ctor(5, &[nat_ind_val], &[]));

        let c_zero_common = b.ctor(0, &[n_zero, list_nil, c_nat], &[]);
        let zero_val = b.ctor(
            0,
            &[c_zero_common, n_nat, small(0), small(0), small(0)],
            &[0],
        );
        names_vec.push(n_zero);
        consts_vec.push(b.ctor(6, &[zero_val], &[]));

        let c_succ_common = b.ctor(0, &[n_succ, list_nil, succ_ty], &[]);
        let succ_val = b.ctor(
            0,
            &[c_succ_common, n_nat, small(1), small(0), small(1)],
            &[0],
        );
        names_vec.push(n_succ);
        consts_vec.push(b.ctor(6, &[succ_val], &[]));

        let c_rec_common = b.ctor(0, &[n_nat_rec, lv_u_list, rec_ty], &[]);
        let rec_val = b.ctor(
            0,
            &[
                c_rec_common,
                nat_all,
                small(0),
                small(0),
                small(1),
                small(2),
                nat_rules,
            ],
            &[0, 0],
        );
        names_vec.push(n_nat_rec);
        consts_vec.push(b.ctor(7, &[rec_val], &[]));

        // 2. Canonical `Nat.le` (num_params=1, num_indices=1, Prop) with `refl`, `step`.
        let n_le = b.name(["Nat", "le"]);
        let n_le_refl = b.name(["Nat", "le", "refl"]);
        let n_le_step = b.name(["Nat", "le", "step"]);
        let c_le = e_const(&mut b, n_le, list_nil);
        let le_ty = {
            let t1 = e_pi(&mut b, anon, c_nat, prop, 0);
            e_pi(&mut b, anon, c_nat, t1, 0)
        };
        let le_refl_ty = {
            let a1 = e_app(&mut b, c_le, b0);
            let a2 = e_app(&mut b, a1, b0);
            e_pi(&mut b, anon, c_nat, a2, 0)
        };
        let le_step_ty = {
            let le_nm = {
                let a1 = e_app(&mut b, c_le, b1);
                e_app(&mut b, a1, b0)
            };
            let succ_m = e_app(&mut b, c_succ, b1);
            let le_n_sm = {
                let a1 = e_app(&mut b, c_le, b2);
                e_app(&mut b, a1, succ_m)
            };
            let p2 = e_pi(&mut b, anon, le_nm, le_n_sm, 0);
            let p1 = e_pi(&mut b, anon, c_nat, p2, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let le_all = cons(&mut b, n_le, list_nil);
        let le_ctors = list_of(&mut b, &[n_le_refl, n_le_step]);
        let le_ind_common = b.ctor(0, &[n_le, list_nil, le_ty], &[]);
        let le_ind_val = b.ctor(
            0,
            &[
                le_ind_common,
                small(1),
                small(1),
                le_all,
                le_ctors,
                small(0),
            ],
            &[1, 0, 0],
        );
        names_vec.push(n_le);
        consts_vec.push(b.ctor(5, &[le_ind_val], &[]));

        let le_refl_common = b.ctor(0, &[n_le_refl, list_nil, le_refl_ty], &[]);
        let le_refl_val = b.ctor(
            0,
            &[le_refl_common, n_le, small(0), small(1), small(0)],
            &[0],
        );
        names_vec.push(n_le_refl);
        consts_vec.push(b.ctor(6, &[le_refl_val], &[]));

        let le_step_common = b.ctor(0, &[n_le_step, list_nil, le_step_ty], &[]);
        let le_step_val = b.ctor(
            0,
            &[le_step_common, n_le, small(1), small(1), small(2)],
            &[0],
        );
        names_vec.push(n_le_step);
        consts_vec.push(b.ctor(6, &[le_step_val], &[]));

        // Canonical `Nat.le.rec` (Prop elimination, 0 level params).
        let n_le_rec = b.name(["Nat", "le", "rec"]);
        let c_le_rec = e_const(&mut b, n_le_rec, list_nil);
        let c_le_refl = e_const(&mut b, n_le_refl, list_nil);
        let c_le_step = e_const(&mut b, n_le_step, list_nil);
        let b4 = e_bvar(&mut b, 4);
        let b5 = e_bvar(&mut b, 5);
        // Under (n=b0): motive : (a : Nat) -> Nat.le n a -> Prop
        let le_motive_ty = {
            let le_n_a = {
                let a1 = e_app(&mut b, c_le, b1);
                e_app(&mut b, a1, b0)
            };
            let p1 = e_pi(&mut b, anon, le_n_a, prop, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        // Under (n=b1, motive=b0): h_refl : motive n (Nat.le.refl n)
        let le_refl_minor_ty = {
            let r_n = e_app(&mut b, c_le_refl, b1);
            let m_n = e_app(&mut b, b0, b1);
            e_app(&mut b, m_n, r_n)
        };
        // Under (n=b2, motive=b1, h_refl=b0):
        // h_step : (m : Nat) -> (h : Nat.le n m) -> motive m h -> motive (succ m) (Nat.le.step n m h)
        let le_step_minor_ty = {
            // (n=b3, motive=b2, h_refl=b1, m=b0): Nat.le b3 b0
            let le_n_m = {
                let a1 = e_app(&mut b, c_le, b3);
                e_app(&mut b, a1, b0)
            };
            // (n=b4, motive=b3, h_refl=b2, m=b1, h=b0): motive b1 b0
            let m_m_h = {
                let a1 = e_app(&mut b, b3, b1);
                e_app(&mut b, a1, b0)
            };
            // (n=b5, motive=b4, h_refl=b3, m=b2, h=b1, ih=b0): motive (succ b2) (Nat.le.step b5 b2 b1)
            let succ_m = e_app(&mut b, c_succ, b2);
            let step_nmh = {
                let a1 = e_app(&mut b, c_le_step, b5);
                let a2 = e_app(&mut b, a1, b2);
                e_app(&mut b, a2, b1)
            };
            let m_sm = {
                let a1 = e_app(&mut b, b4, succ_m);
                e_app(&mut b, a1, step_nmh)
            };
            let p2 = e_pi(&mut b, anon, m_m_h, m_sm, 0);
            let p1 = e_pi(&mut b, anon, le_n_m, p2, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let le_rec_ty = {
            // (n=b4, motive=b3, h_refl=b2, h_step=b1, a=b0): Nat.le b4 b0
            let le_n_a = {
                let a1 = e_app(&mut b, c_le, b4);
                e_app(&mut b, a1, b0)
            };
            // (n=b5, motive=b4, h_refl=b3, h_step=b2, a=b1, t=b0): motive b1 b0
            let m_a_t = {
                let a1 = e_app(&mut b, b4, b1);
                e_app(&mut b, a1, b0)
            };
            let p5 = e_pi(&mut b, anon, le_n_a, m_a_t, 0);
            let p4 = e_pi(&mut b, anon, c_nat, p5, 0);
            let p3 = e_pi(&mut b, anon, le_step_minor_ty, p4, 0);
            let p2 = e_pi(&mut b, anon, le_refl_minor_ty, p3, 0);
            let p1 = e_pi(&mut b, anon, le_motive_ty, p2, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let le_rule_refl_rhs = {
            let l3 = e_lam(&mut b, anon, le_step_minor_ty, b1, 0);
            let l2 = e_lam(&mut b, anon, le_refl_minor_ty, l3, 0);
            let l1 = e_lam(&mut b, anon, le_motive_ty, l2, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let le_rule_step_rhs = {
            // (n=b4, motive=b3, h_refl=b2, h_step=b1, m=b0): Nat.le b4 b0
            let le_n_m_lam = {
                let a1 = e_app(&mut b, c_le, b4);
                e_app(&mut b, a1, b0)
            };
            // (n=b5, motive=b4, h_refl=b3, h_step=b2, m=b1, h=b0):
            // h_step m h (Nat.le.rec n motive h_refl h_step m h)
            let ih = {
                let r1 = e_app(&mut b, c_le_rec, b5);
                let r2 = e_app(&mut b, r1, b4);
                let r3 = e_app(&mut b, r2, b3);
                let r4 = e_app(&mut b, r3, b2);
                let r5 = e_app(&mut b, r4, b1);
                e_app(&mut b, r5, b0)
            };
            let body = {
                let a1 = e_app(&mut b, b2, b1);
                let a2 = e_app(&mut b, a1, b0);
                e_app(&mut b, a2, ih)
            };
            let l5 = e_lam(&mut b, anon, le_n_m_lam, body, 0);
            let l4 = e_lam(&mut b, anon, c_nat, l5, 0);
            let l3 = e_lam(&mut b, anon, le_step_minor_ty, l4, 0);
            let l2 = e_lam(&mut b, anon, le_refl_minor_ty, l3, 0);
            let l1 = e_lam(&mut b, anon, le_motive_ty, l2, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let le_r0 = b.ctor(0, &[n_le_refl, small(0), le_rule_refl_rhs], &[]);
        let le_r1 = b.ctor(0, &[n_le_step, small(2), le_rule_step_rhs], &[]);
        let le_rules = list_of(&mut b, &[le_r0, le_r1]);
        let le_rec_common = b.ctor(0, &[n_le_rec, list_nil, le_rec_ty], &[]);
        let le_rec_val = b.ctor(
            0,
            &[
                le_rec_common,
                le_all,
                small(1),
                small(1),
                small(1),
                small(2),
                le_rules,
            ],
            &[0, 0],
        );
        names_vec.push(n_le_rec);
        consts_vec.push(b.ctor(7, &[le_rec_val], &[]));

        // 3. Canonical `Fin` (num_params=1, num_indices=0, Type) with `Fin.mk`.
        let n_fin = b.name(["Fin"]);
        let n_fin_mk = b.name(["Fin", "mk"]);
        let c_fin = e_const(&mut b, n_fin, list_nil);
        let fin_ty = e_pi(&mut b, anon, c_nat, type0, 0);
        let fin_mk_ty = {
            let succ_v = e_app(&mut b, c_succ, b0);
            let lt_v_n = {
                let a1 = e_app(&mut b, c_le, succ_v);
                e_app(&mut b, a1, b1)
            };
            let fin_n = e_app(&mut b, c_fin, b2);
            let p2 = e_pi(&mut b, anon, lt_v_n, fin_n, 0);
            let p1 = e_pi(&mut b, anon, c_nat, p2, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let fin_all = cons(&mut b, n_fin, list_nil);
        let fin_ctors = cons(&mut b, n_fin_mk, list_nil);
        let fin_ind_common = b.ctor(0, &[n_fin, list_nil, fin_ty], &[]);
        let fin_ind_val = b.ctor(
            0,
            &[
                fin_ind_common,
                small(1),
                small(0),
                fin_all,
                fin_ctors,
                small(0),
            ],
            &[0, 0, 0],
        );
        names_vec.push(n_fin);
        consts_vec.push(b.ctor(5, &[fin_ind_val], &[]));

        let fin_mk_common = b.ctor(0, &[n_fin_mk, list_nil, fin_mk_ty], &[]);
        let fin_mk_val = b.ctor(
            0,
            &[fin_mk_common, n_fin, small(0), small(1), small(2)],
            &[0],
        );
        names_vec.push(n_fin_mk);
        consts_vec.push(b.ctor(6, &[fin_mk_val], &[]));

        // Canonical `Fin.rec.{u}`.
        let n_fin_rec = b.name(["Fin", "rec"]);
        let c_fin_mk = e_const(&mut b, n_fin_mk, list_nil);
        // Under (n=b0): motive : Fin n -> Sort u
        let fin_motive_ty = {
            let fin_n = e_app(&mut b, c_fin, b0);
            e_pi(&mut b, anon, fin_n, sort_u, 0)
        };
        // Under (n=b1, motive=b0): mk : (val : Nat) -> (isLt : Nat.le (succ val) n) -> motive (Fin.mk n val isLt)
        let fin_mk_minor_ty = {
            // (n=b2, motive=b1, val=b0): Nat.le (succ b0) b2
            let succ_v = e_app(&mut b, c_succ, b0);
            let lt_v_n = {
                let a1 = e_app(&mut b, c_le, succ_v);
                e_app(&mut b, a1, b2)
            };
            // (n=b3, motive=b2, val=b1, isLt=b0): motive (Fin.mk b3 b1 b0)
            let mk_app = {
                let a1 = e_app(&mut b, c_fin_mk, b3);
                let a2 = e_app(&mut b, a1, b1);
                e_app(&mut b, a2, b0)
            };
            let m_mk = e_app(&mut b, b2, mk_app);
            let p1 = e_pi(&mut b, anon, lt_v_n, m_mk, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let fin_rec_ty = {
            // (n=b2, motive=b1, h_mk=b0): (t : Fin b2) -> b1 t
            let fin_n = e_app(&mut b, c_fin, b2);
            let m_t = e_app(&mut b, b2, b0);
            let p3 = e_pi(&mut b, anon, fin_n, m_t, 0);
            let p2 = e_pi(&mut b, anon, fin_mk_minor_ty, p3, 0);
            let p1 = e_pi(&mut b, anon, fin_motive_ty, p2, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let fin_rule_rhs = {
            // (n=b3, motive=b2, h_mk=b1, val=b0): Nat.le (succ b0) b3
            let succ_v = e_app(&mut b, c_succ, b0);
            let lt_v_n = {
                let a1 = e_app(&mut b, c_le, succ_v);
                e_app(&mut b, a1, b3)
            };
            // (n=b4, motive=b3, h_mk=b2, val=b1, isLt=b0): h_mk val isLt
            let body = {
                let a1 = e_app(&mut b, b2, b1);
                e_app(&mut b, a1, b0)
            };
            let l4 = e_lam(&mut b, anon, lt_v_n, body, 0);
            let l3 = e_lam(&mut b, anon, c_nat, l4, 0);
            let l2 = e_lam(&mut b, anon, fin_mk_minor_ty, l3, 0);
            let l1 = e_lam(&mut b, anon, fin_motive_ty, l2, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let fin_r0 = b.ctor(0, &[n_fin_mk, small(2), fin_rule_rhs], &[]);
        let fin_rules = cons(&mut b, fin_r0, list_nil);
        let fin_rec_common = b.ctor(0, &[n_fin_rec, lv_u_list, fin_rec_ty], &[]);
        let fin_rec_val = b.ctor(
            0,
            &[
                fin_rec_common,
                fin_all,
                small(1),
                small(0),
                small(1),
                small(1),
                fin_rules,
            ],
            &[0, 0],
        );
        names_vec.push(n_fin_rec);
        consts_vec.push(b.ctor(7, &[fin_rec_val], &[]));

        // 4. Non-builtin helpers `myAdd`, `myMul`, `myPow` via `Nat.rec.{1}`.
        let lv1_list = cons(&mut b, lvl1, list_nil);
        let c_rec1 = e_const(&mut b, n_nat_rec, lv1_list);
        let const_nat_motive = e_lam(&mut b, anon, c_nat, c_nat, 0);
        let one_e = e_app(&mut b, c_succ, c_zero);
        let two_e = e_app(&mut b, c_succ, one_e);

        // myAdd a b := Nat.rec.{1} (fun _ => Nat) a (fun _ ih => Nat.succ ih) b
        let my_add_val = {
            let step_body = e_app(&mut b, c_succ, b0);
            let step_l1 = e_lam(&mut b, anon, c_nat, step_body, 0);
            let step_l = e_lam(&mut b, anon, c_nat, step_l1, 0);
            let r1 = e_app(&mut b, c_rec1, const_nat_motive);
            let r2 = e_app(&mut b, r1, b1);
            let r3 = e_app(&mut b, r2, step_l);
            let r4 = e_app(&mut b, r3, b0);
            let l1 = e_lam(&mut b, anon, c_nat, r4, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let my_add_common = b.ctor(0, &[n_my_add, list_nil, nat_bin_ty], &[]);
        let my_add_all = cons(&mut b, n_my_add, list_nil);
        let my_add_def = b.ctor(0, &[my_add_common, my_add_val, 3, my_add_all], &[1]);
        names_vec.push(n_my_add);
        consts_vec.push(b.ctor(1, &[my_add_def], &[]));

        // myMul a b := Nat.rec.{1} (fun _ => Nat) 0 (fun _ ih => myAdd ih a) b
        let my_mul_val = {
            let add_ih = e_app(&mut b, c_my_add, b0);
            let step_body = e_app(&mut b, add_ih, b3);
            let step_l1 = e_lam(&mut b, anon, c_nat, step_body, 0);
            let step_l = e_lam(&mut b, anon, c_nat, step_l1, 0);
            let r1 = e_app(&mut b, c_rec1, const_nat_motive);
            let r2 = e_app(&mut b, r1, c_zero);
            let r3 = e_app(&mut b, r2, step_l);
            let r4 = e_app(&mut b, r3, b0);
            let l1 = e_lam(&mut b, anon, c_nat, r4, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let my_mul_common = b.ctor(0, &[n_my_mul, list_nil, nat_bin_ty], &[]);
        let my_mul_all = cons(&mut b, n_my_mul, list_nil);
        let my_mul_def = b.ctor(0, &[my_mul_common, my_mul_val, 3, my_mul_all], &[1]);
        names_vec.push(n_my_mul);
        consts_vec.push(b.ctor(1, &[my_mul_def], &[]));

        // myPow a b := Nat.rec.{1} (fun _ => Nat) 1 (fun _ ih => myMul ih a) b
        let my_pow_val = {
            let mul_ih = e_app(&mut b, c_my_mul, b0);
            let step_body = e_app(&mut b, mul_ih, b3);
            let step_l1 = e_lam(&mut b, anon, c_nat, step_body, 0);
            let step_l = e_lam(&mut b, anon, c_nat, step_l1, 0);
            let r1 = e_app(&mut b, c_rec1, const_nat_motive);
            let r2 = e_app(&mut b, r1, one_e);
            let r3 = e_app(&mut b, r2, step_l);
            let r4 = e_app(&mut b, r3, b0);
            let l1 = e_lam(&mut b, anon, c_nat, r4, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let my_pow_common = b.ctor(0, &[n_my_pow, list_nil, nat_bin_ty], &[]);
        let my_pow_all = cons(&mut b, n_my_pow, list_nil);
        let my_pow_def = b.ctor(0, &[my_pow_common, my_pow_val, 3, my_pow_all], &[1]);
        names_vec.push(n_my_pow);
        consts_vec.push(b.ctor(1, &[my_pow_def], &[]));

        // 5. Canonical `BitVec` using `myPow 2 w` (zero reference to `Nat.pow`!).
        let n_bv = b.name(["BitVec"]);
        let n_bv_of_fin = b.name(["BitVec", "ofFin"]);
        let c_bv = e_const(&mut b, n_bv, list_nil);
        let bv_ty = e_pi(&mut b, anon, c_nat, type0, 0);
        let bv_of_fin_ty = {
            let pow2 = e_app(&mut b, c_my_pow, two_e);
            let pow2_w = e_app(&mut b, pow2, b0);
            let fin_pow = e_app(&mut b, c_fin, pow2_w);
            let bv_w = e_app(&mut b, c_bv, b1);
            let p1 = e_pi(&mut b, anon, fin_pow, bv_w, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let bv_all = cons(&mut b, n_bv, list_nil);
        let bv_ctors = cons(&mut b, n_bv_of_fin, list_nil);
        let bv_ind_common = b.ctor(0, &[n_bv, list_nil, bv_ty], &[]);
        let bv_ind_val = b.ctor(
            0,
            &[
                bv_ind_common,
                small(1),
                small(0),
                bv_all,
                bv_ctors,
                small(0),
            ],
            &[0, 0, 0],
        );
        names_vec.push(n_bv);
        consts_vec.push(b.ctor(5, &[bv_ind_val], &[]));

        let bv_ctor_common = b.ctor(0, &[n_bv_of_fin, list_nil, bv_of_fin_ty], &[]);
        let bv_ctor_val = b.ctor(
            0,
            &[bv_ctor_common, n_bv, small(0), small(1), small(1)],
            &[0],
        );
        names_vec.push(n_bv_of_fin);
        consts_vec.push(b.ctor(6, &[bv_ctor_val], &[]));

        // Canonical `BitVec.rec.{u}`.
        let n_bv_rec = b.name(["BitVec", "rec"]);
        let c_bv_of_fin = e_const(&mut b, n_bv_of_fin, list_nil);
        // Under (w=b0): motive : BitVec w -> Sort u
        let bv_motive_ty = {
            let bv_w = e_app(&mut b, c_bv, b0);
            e_pi(&mut b, anon, bv_w, sort_u, 0)
        };
        // Under (w=b1, motive=b0): ofFin : (toFin : Fin (myPow 2 w)) -> motive (BitVec.ofFin w toFin)
        let bv_minor_ty = {
            let pow2 = e_app(&mut b, c_my_pow, two_e);
            let pow2_w = e_app(&mut b, pow2, b1);
            let fin_pow = e_app(&mut b, c_fin, pow2_w);
            // (w=b2, motive=b1, toFin=b0): motive (BitVec.ofFin b2 b0)
            let of_app = {
                let a1 = e_app(&mut b, c_bv_of_fin, b2);
                e_app(&mut b, a1, b0)
            };
            let m_of = e_app(&mut b, b1, of_app);
            e_pi(&mut b, anon, fin_pow, m_of, 0)
        };
        let bv_rec_ty = {
            let bv_w = e_app(&mut b, c_bv, b2);
            let m_t = e_app(&mut b, b2, b0);
            let p3 = e_pi(&mut b, anon, bv_w, m_t, 0);
            let p2 = e_pi(&mut b, anon, bv_minor_ty, p3, 0);
            let p1 = e_pi(&mut b, anon, bv_motive_ty, p2, 0);
            e_pi(&mut b, anon, c_nat, p1, 0)
        };
        let bv_rule_rhs = {
            // (w=b2, motive=b1, h_of=b0): Fin (myPow 2 w)
            let pow2 = e_app(&mut b, c_my_pow, two_e);
            let pow2_w = e_app(&mut b, pow2, b2);
            let fin_pow = e_app(&mut b, c_fin, pow2_w);
            // (w=b3, motive=b2, h_of=b1, toFin=b0): h_of toFin
            let body = e_app(&mut b, b1, b0);
            let l3 = e_lam(&mut b, anon, fin_pow, body, 0);
            let l2 = e_lam(&mut b, anon, bv_minor_ty, l3, 0);
            let l1 = e_lam(&mut b, anon, bv_motive_ty, l2, 0);
            e_lam(&mut b, anon, c_nat, l1, 0)
        };
        let bv_r0 = b.ctor(0, &[n_bv_of_fin, small(1), bv_rule_rhs], &[]);
        let bv_rules = cons(&mut b, bv_r0, list_nil);
        let bv_rec_common = b.ctor(0, &[n_bv_rec, lv_u_list, bv_rec_ty], &[]);
        let bv_rec_val = b.ctor(
            0,
            &[
                bv_rec_common,
                bv_all,
                small(1),
                small(0),
                small(1),
                small(1),
                bv_rules,
            ],
            &[0, 0],
        );
        names_vec.push(n_bv_rec);
        consts_vec.push(b.ctor(7, &[bv_rec_val], &[]));

        // 6. Canonical `UInt32` (`UInt32.ofBitVec : BitVec 32 -> UInt32`).
        let n_u32 = b.name(["UInt32"]);
        let n_u32_ctor = b.name(["UInt32", "ofBitVec"]);
        let c_u32 = e_const(&mut b, n_u32, list_nil);
        let mut n32 = c_zero;
        for _ in 0..32 {
            n32 = e_app(&mut b, c_succ, n32);
        }
        let bv32 = e_app(&mut b, c_bv, n32);
        let u32_ctor_ty = e_pi(&mut b, anon, bv32, c_u32, 0);
        let u32_all = cons(&mut b, n_u32, list_nil);
        let u32_ctors = cons(&mut b, n_u32_ctor, list_nil);
        let u32_ind_common = b.ctor(0, &[n_u32, list_nil, type0], &[]);
        let u32_ind_val = b.ctor(
            0,
            &[
                u32_ind_common,
                small(0),
                small(0),
                u32_all,
                u32_ctors,
                small(0),
            ],
            &[0, 0, 0],
        );
        names_vec.push(n_u32);
        consts_vec.push(b.ctor(5, &[u32_ind_val], &[]));

        let u32_ctor_common = b.ctor(0, &[n_u32_ctor, list_nil, u32_ctor_ty], &[]);
        let u32_ctor_val = b.ctor(
            0,
            &[u32_ctor_common, n_u32, small(0), small(0), small(1)],
            &[0],
        );
        names_vec.push(n_u32_ctor);
        consts_vec.push(b.ctor(6, &[u32_ctor_val], &[]));

        // Canonical `UInt32.rec.{u}`.
        let n_u32_rec = b.name(["UInt32", "rec"]);
        let c_u32_ctor = e_const(&mut b, n_u32_ctor, list_nil);
        let u32_motive_ty = e_pi(&mut b, anon, c_u32, sort_u, 0);
        // Under (motive=b0): ofBitVec : (toBitVec : BitVec 32) -> motive (UInt32.ofBitVec toBitVec)
        let u32_minor_ty = {
            let of_app = e_app(&mut b, c_u32_ctor, b0);
            let m_of = e_app(&mut b, b1, of_app);
            e_pi(&mut b, anon, bv32, m_of, 0)
        };
        let u32_rec_ty = {
            // (motive=b1, h_of=b0): (t : UInt32) -> motive t
            let m_t = e_app(&mut b, b2, b0);
            let p2 = e_pi(&mut b, anon, c_u32, m_t, 0);
            let p1 = e_pi(&mut b, anon, u32_minor_ty, p2, 0);
            e_pi(&mut b, anon, u32_motive_ty, p1, 0)
        };
        let u32_rule_rhs = {
            let body = e_app(&mut b, b1, b0);
            let l2 = e_lam(&mut b, anon, bv32, body, 0);
            let l1 = e_lam(&mut b, anon, u32_minor_ty, l2, 0);
            e_lam(&mut b, anon, u32_motive_ty, l1, 0)
        };
        let u32_r0 = b.ctor(0, &[n_u32_ctor, small(1), u32_rule_rhs], &[]);
        let u32_rules = cons(&mut b, u32_r0, list_nil);
        let u32_rec_common = b.ctor(0, &[n_u32_rec, lv_u_list, u32_rec_ty], &[]);
        let u32_rec_val = b.ctor(
            0,
            &[
                u32_rec_common,
                u32_all,
                small(0),
                small(0),
                small(1),
                small(1),
                u32_rules,
            ],
            &[0, 0],
        );
        names_vec.push(n_u32_rec);
        consts_vec.push(b.ctor(7, &[u32_rec_val], &[]));
    }

    if include_nat_pow_aliases {
        for (seg, target) in [("add", c_my_add), ("mul", c_my_mul), ("pow", c_my_pow)] {
            let nm = b.name(["Nat", seg]);
            let common = b.ctor(0, &[nm, list_nil, nat_bin_ty], &[]);
            let all = cons(&mut b, nm, list_nil);
            let def_val = b.ctor(0, &[common, target, 3, all], &[1]);
            names_vec.push(nm);
            consts_vec.push(b.ctor(1, &[def_val], &[]));
        }
    }

    let names = b.array(&names_vec);
    let constants = b.array(&consts_vec);
    let empty = b.array(&[]);
    let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
    b.0[88..96].copy_from_slice(&root.to_le_bytes());
    b.0
}

#[test]
fn olean_cache_round2_p1_1_verify_builtins_kproof_and_split_module_poisoning_blocked() {
    let tmp = TempDir::new("cache-r2-p1-1");
    let lib = tmp.path().join("lib");
    let cache_a = tmp.path().join("cache_a");
    let cache_b = tmp.path().join("cache_b");

    // PartialUInt32 passes the kernel standalone, but FAILS `--verify-builtins` standalone
    // because `UInt32.ofBitVec` requires verified `Nat.pow` (`BUILTIN_PIN_VIOLATION`).
    let partial_u32 = build_split_uint32_olean(&[], true, false);
    let complete_mod_b = build_split_uint32_olean(&["PartialUInt32"], false, true);
    write_module_bytes(&lib, "PartialUInt32", "olean", &partial_u32);
    write_module_bytes(&lib, "CompleteModB", "olean", &complete_mod_b);

    // Build CompleteNatPow.kproof supplying `Nat.add := myAdd`, `Nat.mul := myMul`, `Nat.pow := myPow`.
    let mut kb = KProofBuilder::new();
    let nm_mod = kb.name_path(&["CompleteNatPow"]);
    let nm_nat = kb.name_path(&["Nat"]);
    let nm_my_add = kb.name_path(&["myAdd"]);
    let nm_my_mul = kb.name_path(&["myMul"]);
    let nm_my_pow = kb.name_path(&["myPow"]);
    let nm_nat_add = kb.name_path(&["Nat", "add"]);
    let nm_nat_mul = kb.name_path(&["Nat", "mul"]);
    let nm_nat_pow = kb.name_path(&["Nat", "pow"]);
    let e_nat = kb.expr_const(nm_nat, &[]);
    let e_bin1 = kb.expr_forall(0, e_nat, e_nat, 0);
    let e_bin = kb.expr_forall(0, e_nat, e_bin1, 0);
    let e_my_add = kb.expr_const(nm_my_add, &[]);
    let e_my_mul = kb.expr_const(nm_my_mul, &[]);
    let e_my_pow = kb.expr_const(nm_my_pow, &[]);
    kb.decl_defn_abbrev(nm_nat_add, &[], e_bin, e_my_add);
    kb.decl_defn_abbrev(nm_nat_mul, &[], e_bin, e_my_mul);
    kb.decl_defn_abbrev(nm_nat_pow, &[], e_bin, e_my_pow);
    let kproof_path = tmp.path().join("CompleteNatPow.kproof");
    fs::write(&kproof_path, kb.finish(nm_mod, &[])).unwrap();

    let lp = lib.to_str().unwrap();
    let kp = kproof_path.to_str().unwrap();
    let cda = cache_a.to_str().unwrap();
    let cdb = cache_b.to_str().unwrap();

    // Baseline sanity: PartialUInt32 passes without `--verify-builtins`, rejects with `--verify-builtins`.
    let base_no_pin = run_sieve(&["--olean", "PartialUInt32", "--lean-path", lp]);
    assert_eq!(
        base_no_pin.status.code(),
        Some(0),
        "PartialUInt32 must pass kernel checking without --verify-builtins; stderr: {}",
        String::from_utf8_lossy(&base_no_pin.stderr)
    );
    let base_pin = run_sieve(&[
        "--olean",
        "PartialUInt32",
        "--lean-path",
        lp,
        "--verify-builtins",
    ]);
    assert_eq!(
        base_pin.status.code(),
        Some(1),
        "PartialUInt32 standalone MUST reject under --verify-builtins; stderr: {}",
        String::from_utf8_lossy(&base_pin.stderr)
    );

    // Exploit A (`OleanAndKProof`): `--olean PartialUInt32 --kproof CompleteNatPow.kproof --verify-builtins --olean-cache`
    // MUST ACCEPT combined run, write 0 certs (base-only failed builtins pin), and NEVER poison standalone PartialUInt32!
    let out_a = run_sieve(&[
        "--olean",
        "PartialUInt32",
        "--kproof",
        kp,
        "--lean-path",
        lp,
        "--verify-builtins",
        "--olean-cache",
        cda,
        "--stats",
    ]);
    assert_eq!(
        out_a.status.code(),
        Some(0),
        "combined PartialUInt32 + CompleteNatPow.kproof --verify-builtins must accept; stderr: {}",
        String::from_utf8_lossy(&out_a.stderr)
    );
    assert_eq!(
        count_certs(&cache_a),
        0,
        "OleanAndKProof with base failing --verify-builtins must write 0 base certs"
    );
    let out_a_standalone = run_sieve(&[
        "--olean",
        "PartialUInt32",
        "--lean-path",
        lp,
        "--verify-builtins",
        "--olean-cache",
        cda,
    ]);
    assert_eq!(
        out_a_standalone.status.code(),
        Some(1),
        "standalone PartialUInt32 --verify-builtins MUST STILL REJECT after OleanAndKProof run"
    );

    // Exploit B (Split-module): `--olean CompleteModB --verify-builtins --olean-cache`
    // MUST ACCEPT, write ONLY CompleteModB.cert (count == 1, NO PartialUInt32.cert), warm-hit
    // CompleteModB 2/0, and STILL REJECT standalone PartialUInt32!
    let out_b = run_sieve(&[
        "--olean",
        "CompleteModB",
        "--lean-path",
        lp,
        "--verify-builtins",
        "--olean-cache",
        cdb,
        "--stats",
    ]);
    assert_eq!(
        out_b.status.code(),
        Some(0),
        "CompleteModB --verify-builtins must accept; stderr: {}",
        String::from_utf8_lossy(&out_b.stderr)
    );
    assert_eq!(
        count_certs(&cache_b),
        1,
        "--verify-builtins must emit ONLY root CompleteModB.cert (never intermediate PartialUInt32.cert)"
    );
    assert!(
        find_module_cert(&cache_b, "PartialUInt32").is_none(),
        "PartialUInt32.cert must NEVER be written under --verify-builtins"
    );

    let out_b_warm = run_sieve(&[
        "--olean",
        "CompleteModB",
        "--lean-path",
        lp,
        "--verify-builtins",
        "--olean-cache",
        cdb,
        "--stats",
    ]);
    assert_eq!(out_b_warm.status.code(), Some(0));
    let b_warm_err = String::from_utf8_lossy(&out_b_warm.stderr);
    assert!(
        b_warm_err.contains("olean_cache: hits=2 misses=0")
            && b_warm_err.contains("check_time=0.000s"),
        "Warm CompleteModB --verify-builtins must still hit root cert 2/0; stderr:\n{b_warm_err}"
    );

    let out_b_standalone = run_sieve(&[
        "--olean",
        "PartialUInt32",
        "--lean-path",
        lp,
        "--verify-builtins",
        "--olean-cache",
        cdb,
    ]);
    assert_eq!(
        out_b_standalone.status.code(),
        Some(1),
        "standalone PartialUInt32 --verify-builtins MUST STILL REJECT after CompleteModB cached"
    );
}

#[test]
fn olean_cache_round2_p1_2_no_phantom_axioms_on_upgrade_or_multi_root_subsumption() {
    let tmp = TempDir::new("cache-r2-p1-2");
    let lib = tmp.path().join("lib");
    let cache1 = tmp.path().join("cache1");
    let cache2 = tmp.path().join("cache2");

    // 1. Single-root cross-module Axiom -> Theorem upgrade:
    //    Base (cached): `axiom P, pfP, Foo`; Mid (dirty): imports Base, upgrades `theorem Foo := pfP`.
    let base = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pfP", false, Some("P")),
            ("Foo", false, Some("P")),
        ],
        &[],
    );
    let mid = build_rich_olean(&["Base"], &[], &[("Foo", "P", "pfP")]);
    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "Mid", "olean", &mid);

    let lp = lib.to_str().unwrap();
    let cd1 = cache1.to_str().unwrap();

    // Cache Base standalone first (so Base.cert holds direct_axioms = ["Foo", "P", "pfP"]).
    assert_eq!(
        run_sieve(&["--olean", "Base", "--lean-path", lp, "--olean-cache", cd1])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(count_certs(&cache1), 1);

    // Cold Mid under `--allowed-axioms P,pfP`: Foo is upgraded to a theorem -> ACCEPTED!
    let out_mid_cold = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--allowed-axioms",
        "P,pfP",
        "--olean-cache",
        cd1,
        "--json",
        "--stats",
    ]);
    assert_eq!(
        out_mid_cold.status.code(),
        Some(0),
        "cold Mid with upgraded Foo must accept under --allowed-axioms P,pfP; stderr: {}",
        String::from_utf8_lossy(&out_mid_cold.stderr)
    );
    let cold_ax = extract_json_str_array(&String::from_utf8_lossy(&out_mid_cold.stdout), "axioms");
    assert!(
        !cold_ax.contains("Foo"),
        "cold Mid must not list upgraded Foo as an axiom, got: {cold_ax}"
    );

    // Warm Case A Mid under `--allowed-axioms P,pfP`: MUST NOT false-reject with phantom "Foo"!
    let out_mid_warm = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--allowed-axioms",
        "P,pfP",
        "--olean-cache",
        cd1,
        "--json",
        "--stats",
    ]);
    assert_eq!(
        out_mid_warm.status.code(),
        Some(0),
        "warm Case A Mid MUST accept (no phantom axiom Foo); stderr: {}",
        String::from_utf8_lossy(&out_mid_warm.stderr)
    );
    let mid_warm_err = String::from_utf8_lossy(&out_mid_warm.stderr);
    assert!(
        mid_warm_err.contains("olean_cache: hits=2 misses=0")
            && mid_warm_err.contains("check_time=0.000s"),
        "expected Warm-100% Case A hit on Mid, got:\n{mid_warm_err}"
    );
    let warm_ax = extract_json_str_array(&String::from_utf8_lossy(&out_mid_warm.stdout), "axioms");
    assert_eq!(warm_ax, cold_ax, "warm Mid axioms must match cold exactly");

    // 2. Multi-root peer subsumption (`.ccert`):
    //    RootA has `theorem Foo := pfP`, RootB has `axiom Foo` (cached standalone first!).
    let base2 = build_rich_olean(&[], &[("P", false, None), ("pfP", false, Some("P"))], &[]);
    let root_a = build_rich_olean(&["Base2"], &[], &[("Foo", "P", "pfP")]);
    let root_b = build_rich_olean(&["Base2"], &[("Foo", false, Some("P"))], &[]);
    write_module_bytes(&lib, "Base2", "olean", &base2);
    write_module_bytes(&lib, "RootA", "olean", &root_a);
    write_module_bytes(&lib, "RootB", "olean", &root_b);
    let cd2 = cache2.to_str().unwrap();

    assert_eq!(
        run_sieve(&["--olean", "RootA", "--lean-path", lp, "--olean-cache", cd2])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_sieve(&["--olean", "RootB", "--lean-path", lp, "--olean-cache", cd2])
            .status
            .code(),
        Some(0)
    );

    let out_mr_cold = run_sieve(&[
        "--olean",
        "RootA",
        "--olean",
        "RootB",
        "--lean-path",
        lp,
        "--allowed-axioms",
        "P,pfP",
        "--olean-cache",
        cd2,
        "--json",
        "--stats",
    ]);
    assert_eq!(
        out_mr_cold.status.code(),
        Some(0),
        "cold multi-root RootA+RootB must accept under --allowed-axioms P,pfP; stderr: {}",
        String::from_utf8_lossy(&out_mr_cold.stderr)
    );
    let mr_cold_ax =
        extract_json_str_array(&String::from_utf8_lossy(&out_mr_cold.stdout), "axioms");
    assert!(
        !mr_cold_ax.contains("Foo"),
        "cold multi-root must not list subsumed Foo as axiom, got: {mr_cold_ax}"
    );

    let out_mr_warm = run_sieve(&[
        "--olean",
        "RootA",
        "--olean",
        "RootB",
        "--lean-path",
        lp,
        "--allowed-axioms",
        "P,pfP",
        "--olean-cache",
        cd2,
        "--json",
        "--stats",
    ]);
    assert_eq!(
        out_mr_warm.status.code(),
        Some(0),
        "warm .ccert multi-root RootA+RootB MUST accept (no phantom axiom Foo); stderr: {}",
        String::from_utf8_lossy(&out_mr_warm.stderr)
    );
    let mr_warm_err = String::from_utf8_lossy(&out_mr_warm.stderr);
    assert!(
        mr_warm_err.contains("olean_cache: hits=3 misses=0")
            && mr_warm_err.contains("check_time=0.000s"),
        "expected Warm-100% .ccert hit on RootA+RootB, got:\n{mr_warm_err}"
    );
    let mr_warm_ax =
        extract_json_str_array(&String::from_utf8_lossy(&out_mr_warm.stdout), "axioms");
    assert_eq!(
        mr_warm_ax, mr_cold_ax,
        "warm .ccert axioms must match cold exactly"
    );
}

#[test]
fn olean_cache_round2_p1_3_three_module_cached_sorry_chain_never_drops_sorry() {
    let tmp = TempDir::new("cache-r2-p1-3");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // M0 defines clean `X : P := pf1`.
    let m0 = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pf1", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[("X", "P", "pf1")],
    );
    // M1 imports M0 and re-declares `X : P := sorryAx` (extra_theorem sorry!).
    let m1 = build_rich_olean(&["M0"], &[], &[("X", "P", "sorryAx")]);
    // M2 imports M1 and declares only a clean theorem `m2_clean : P := pf1` (no direct ref to X).
    let m2 = build_rich_olean(&["M1"], &[], &[("m2_clean", "P", "pf1")]);

    write_module_bytes(&lib, "M0", "olean", &m0);
    write_module_bytes(&lib, "M1", "olean", &m1);
    write_module_bytes(&lib, "M2", "olean", &m2);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold `--lazy-proofs` on M1 puts `X` in `M1.cert`'s `transitive_sorry_decls` via
    //    `closure_extra_sorry_decls` while `M1.cert.direct_sorry_decls` stays `[]` (and withholds
    //    M0.cert).
    let out_m1 = run_sieve(&[
        "--olean",
        "M1",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_m1.status.code(), Some(0));
    assert_eq!(count_certs(&cache), 1);

    // 2. Cache M0 standalone (`M0.cert`: direct_sorry=[], transitive_sorry=[]).
    //    Now BOTH M0 and M1 are cached, with `X` present ONLY in `M1.cert.transitive_sorry_decls`!
    assert_eq!(
        run_sieve(&["--olean", "M0", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(count_certs(&cache), 2);

    // 3. Verify dirty M2 importing cached M1 (`hits=2 misses=1`): MUST NOT drop `X` from M2.cert!
    let out_m2_cold = run_sieve(&[
        "--olean",
        "M2",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(
        out_m2_cold.status.code(),
        Some(0),
        "M2 cold failed: {}",
        String::from_utf8_lossy(&out_m2_cold.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out_m2_cold.stderr).contains("olean_cache: hits=2 misses=1"),
        "expected hits=2 misses=1 for dirty M2 over cached M0+M1; stderr: {}",
        String::from_utf8_lossy(&out_m2_cold.stderr)
    );
    let m2_cold_json = String::from_utf8_lossy(&out_m2_cold.stdout);
    let m2_cold_sorries = extract_json_str_array(&m2_cold_json, "sorry_declarations");
    assert!(
        m2_cold_sorries.contains("X") && m2_cold_json.contains("\"sorry_axioms_present\""),
        "dirty M2 must preserve transitive sorry X, got: {m2_cold_json}"
    );

    // 4. Warm Case A hit on M2 (`hits=3 misses=0`): MUST STILL report `X` and `sorry_axioms_present`!
    let out_m2_warm = run_sieve(&[
        "--olean",
        "M2",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_m2_warm.status.code(), Some(0));
    let m2_warm_err = String::from_utf8_lossy(&out_m2_warm.stderr);
    assert!(
        m2_warm_err.contains("olean_cache: hits=3 misses=0")
            && m2_warm_err.contains("check_time=0.000s"),
        "expected Warm-100% Case A hit on M2, got:\n{m2_warm_err}"
    );
    let m2_warm_json = String::from_utf8_lossy(&out_m2_warm.stdout);
    let m2_warm_sorries = extract_json_str_array(&m2_warm_json, "sorry_declarations");
    assert!(
        m2_warm_sorries.contains("X") && m2_warm_json.contains("\"sorry_axioms_present\""),
        "warm M2.cert MUST NOT silently drop transitive sorry X! got: {m2_warm_json}"
    );
}

/// Build an `.olean` v2 module declaring theorems with explicit custom `all` lists (for testing
/// `Theorem.all` mutual-group mismatch detection across cached siblings).
fn build_theorems_with_all_olean(
    imports: &[&str],
    theorems: &[(&str, &str, &str, &[&str])],
) -> Vec<u8> {
    let mut b = OleanBuilder::new();
    let mut imp_items = Vec::new();
    for imp in imports {
        let n = b.name(imp.split('.'));
        imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
    }
    let imports_arr = b.array(&imp_items);
    let mut names_vec = Vec::new();
    let mut consts_vec = Vec::new();
    for &(thm_name, ty_const, val_const, all_names) in theorems {
        let name = b.name(thm_name.split('.'));
        let ty_n = b.name(ty_const.split('.'));
        let ty = b.ctor(4, &[ty_n, 1], &[0; 8]);
        let val_n = b.name(val_const.split('.'));
        let val = b.ctor(4, &[val_n, 1], &[0; 8]);
        let mut all_list = 1u64;
        for &an in all_names.iter().rev() {
            let an_ptr = b.name(an.split('.'));
            all_list = b.ctor(1, &[an_ptr, all_list], &[]);
        }
        let common = b.ctor(0, &[name, 1, ty], &[]);
        let thm_val = b.ctor(0, &[common, val, all_list], &[]);
        let wrapper = b.ctor(2, &[thm_val], &[]);
        names_vec.push(name);
        consts_vec.push(wrapper);
    }
    let names = b.array(&names_vec);
    let constants = b.array(&consts_vec);
    let empty = b.array(&[]);
    let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
    b.0[88..96].copy_from_slice(&root.to_le_bytes());
    b.0
}

#[test]
fn olean_cache_round3_p0_1_cross_sibling_axiom_laundering_blocked_eager_and_lazy() {
    let tmp = TempDir::new("cache-r3-p0-1");
    let lib = tmp.path().join("lib");

    // Base: empty (0 axioms; Church-encoded False = ∀ p : Prop, p).
    // SibA: imports [Base], declares `axiom secretFalse : ∀ p : Prop, p`.
    // SibB: imports [Base] ONLY (does NOT import SibA!), declares `theorem launderedFalse := secretFalse`.
    // Root: imports [SibA, SibB], declares `theorem root_thm := launderedFalse`.
    // Victim: imports [SibB] ONLY, declares `theorem victim_boom := launderedFalse`.
    let base = build_church_false_olean(&[], &[], &[]);
    let sib_a = build_church_false_olean(&["Base"], &["secretFalse"], &[]);
    let sib_b = build_church_false_olean(&["Base"], &[], &[("launderedFalse", "secretFalse")]);
    let root = build_church_false_olean(&["SibA", "SibB"], &[], &[("root_thm", "launderedFalse")]);
    let victim = build_church_false_olean(&["SibB"], &[], &[("victim_boom", "launderedFalse")]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "SibA", "olean", &sib_a);
    write_module_bytes(&lib, "SibB", "olean", &sib_b);
    write_module_bytes(&lib, "Root", "olean", &root);
    write_module_bytes(&lib, "Victim", "olean", &victim);

    let lp = lib.to_str().unwrap();

    for (mode_label, extra_flags) in [("eager", &[][..]), ("lazy", &["--lazy-proofs"][..])] {
        let cache = tmp.path().join(format!("cache_{mode_label}"));
        let cd = cache.to_str().unwrap();

        let mut args = vec![
            "--olean",
            "Root",
            "--lean-path",
            lp,
            "--olean-cache",
            cd,
            "--json",
            "--stats",
        ];
        args.extend_from_slice(extra_flags);
        let out_root = run_sieve(&args);
        assert_eq!(
            out_root.status.code(),
            Some(0),
            "[{mode_label}] Root cold should accept with secretFalse; stderr: {}",
            String::from_utf8_lossy(&out_root.stderr)
        );
        let root_ax = extract_json_str_array(&String::from_utf8_lossy(&out_root.stdout), "axioms");
        assert!(
            root_ax.contains("secretFalse"),
            "[{mode_label}] Root must record secretFalse axiom, got: {root_ax}"
        );
        assert_eq!(
            count_certs(&cache),
            1,
            "[{mode_label}] cross-sibling reference MUST disable emit_all_dirty (only Root.cert)"
        );
        assert!(
            find_module_cert(&cache, "SibB").is_none(),
            "[{mode_label}] SibB.cert MUST NEVER be emitted (would launder secretFalse!)"
        );

        // Standalone SibB under `--strict-arena --allowed-axioms ""` MUST REJECT!
        let out_sibb = run_sieve(&[
            "--olean",
            "SibB",
            "--lean-path",
            lp,
            "--strict-arena",
            "--allowed-axioms",
            "",
            "--olean-cache",
            cd,
        ]);
        assert_eq!(
            out_sibb.status.code(),
            Some(1),
            "[{mode_label}] standalone SibB MUST be REJECTED (unknown constant secretFalse)"
        );

        // Downstream Victim importing SibB under `--strict-arena --allowed-axioms ""` MUST REJECT!
        let out_victim = run_sieve(&[
            "--olean",
            "Victim",
            "--lean-path",
            lp,
            "--strict-arena",
            "--allowed-axioms",
            "",
            "--olean-cache",
            cd,
        ]);
        assert_eq!(
            out_victim.status.code(),
            Some(1),
            "[{mode_label}] downstream Victim importing SibB MUST be REJECTED"
        );
    }
}

#[test]
fn olean_cache_round3_p0_2a_single_root_dirty_top_circular_cached_siblings_rejected() {
    let tmp = TempDir::new("cache-r3-p0-2a");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    let base_b = build_rich_olean(&[], &[("P", false, None), ("pfP", false, Some("P"))], &[]);
    let root_a = build_rich_olean(&["Base"], &[], &[("T1", "P", "pfP"), ("T2", "P", "T1")]);
    let root_b = build_rich_olean(&["Base"], &[], &[("T2", "P", "pfP"), ("T1", "P", "T2")]);
    let top = build_rich_olean(&["RootA", "RootB"], &[], &[("top_thm", "P", "T1")]);

    write_module_bytes(&lib, "Base", "olean", &base_b);
    write_module_bytes(&lib, "RootA", "olean", &root_a);
    write_module_bytes(&lib, "RootB", "olean", &root_b);
    write_module_bytes(&lib, "Top", "olean", &top);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // Baseline: cold uncached Top MUST reject (`olean_reexport_cycle`).
    assert_eq!(
        run_sieve(&["--olean", "Top", "--lean-path", lp])
            .status
            .code(),
        Some(1),
        "cold uncached Top must reject circular extra_theorems"
    );

    // Pre-cache RootA and RootB individually (both valid standalone).
    assert_eq!(
        run_sieve(&["--olean", "RootA", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_sieve(&["--olean", "RootB", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(count_certs(&cache), 3);

    // Single-root dirty Top importing cached RootA + cached RootB (NO common cached descendant!)
    // MUST fail closed to full re-decode and REJECT (`exit 1`), never caching Top.cert!
    let out_top = run_sieve(&[
        "--olean",
        "Top",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_top.status.code(),
        Some(1),
        "single-root dirty Top over circular cached siblings MUST REJECT; stderr: {}",
        String::from_utf8_lossy(&out_top.stderr)
    );
    assert_eq!(
        count_certs(&cache),
        3,
        "rejected Top must NOT emit Top.cert"
    );
}

#[test]
fn olean_cache_round3_p0_2b_single_root_dirty_top_mismatched_theorem_all_rejected() {
    let tmp = TempDir::new("cache-r3-p0-2b");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    let base_b = build_rich_olean(&[], &[("P", false, None), ("pfP", false, Some("P"))], &[]);
    // RootA declares `Theorem T { all: [T] }` (valid standalone).
    let root_a = build_theorems_with_all_olean(&["Base"], &[("T", "P", "pfP", &["T"])]);
    // RootB declares `Theorem T { all: [T, U] }` and `Theorem U { all: [T, U] }` (valid standalone).
    let root_b = build_theorems_with_all_olean(
        &["Base"],
        &[
            ("T", "P", "pfP", &["T", "U"]),
            ("U", "P", "pfP", &["T", "U"]),
        ],
    );
    let top = build_rich_olean(&["RootA", "RootB"], &[], &[("top_thm", "P", "T")]);

    write_module_bytes(&lib, "Base", "olean", &base_b);
    write_module_bytes(&lib, "RootA", "olean", &root_a);
    write_module_bytes(&lib, "RootB", "olean", &root_b);
    write_module_bytes(&lib, "Top", "olean", &top);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // Baseline: cold uncached Top MUST reject (`olean_duplicate_constant: T` due to `all` mismatch).
    assert_eq!(
        run_sieve(&["--olean", "Top", "--lean-path", lp])
            .status
            .code(),
        Some(1),
        "cold uncached Top must reject mismatched Theorem.all"
    );

    // Pre-cache RootA and RootB individually.
    assert_eq!(
        run_sieve(&["--olean", "RootA", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(
        run_sieve(&["--olean", "RootB", "--lean-path", lp, "--olean-cache", cd])
            .status
            .code(),
        Some(0)
    );
    assert_eq!(count_certs(&cache), 3);

    // Single-root dirty Top over cached RootA + cached RootB (NO common cached descendant!)
    // MUST fail closed to full re-decode and REJECT (`exit 1`), never caching Top.cert!
    let out_top = run_sieve(&[
        "--olean",
        "Top",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(
        out_top.status.code(),
        Some(1),
        "single-root dirty Top with mismatched Theorem.all MUST REJECT; stderr: {}",
        String::from_utf8_lossy(&out_top.stderr)
    );
    assert_eq!(
        count_certs(&cache),
        3,
        "rejected Top with Theorem.all mismatch must NOT emit Top.cert"
    );
}

#[test]
fn olean_cache_round3_p1_1_ancestor_extra_theorem_sorry_does_not_pollute_upstream_caller() {
    let tmp = TempDir::new("cache-r3-p1-1");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // Base has sorry-free `eq_def := pf1` AND sorry-free `base_uses_eq := eq_def`.
    let base = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pf1", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[("eq_def", "P", "pf1"), ("base_uses_eq", "P", "eq_def")],
    );
    // Mid imports Base and overrides `eq_def := sorryAx`.
    let mid = build_rich_olean(&["Base"], &[], &[("eq_def", "P", "sorryAx")]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "Mid", "olean", &mid);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold Mid reports both `eq_def` and `base_uses_eq` in `sorry_declarations`, and MUST NOT
    //    emit a polluted `Base.cert`!
    let out_mid_cold = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_mid_cold.status.code(), Some(0));
    let cold_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_mid_cold.stdout),
        "sorry_declarations",
    );
    assert!(
        cold_sorries.contains("eq_def") && cold_sorries.contains("base_uses_eq"),
        "cold Mid must report eq_def and base_uses_eq, got: {cold_sorries}"
    );
    assert!(
        find_module_cert(&cache, "Base").is_none(),
        "innocent Base.cert MUST NOT be written with polluted base_uses_eq sorry!"
    );

    // 2. Warm Case A Mid hits Mid.cert (2/0, 0.000s) and preserves exact sorry_declarations!
    let out_mid_warm = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_mid_warm.status.code(), Some(0));
    let mid_warm_err = String::from_utf8_lossy(&out_mid_warm.stderr);
    assert!(
        mid_warm_err.contains("olean_cache: hits=2 misses=0")
            && mid_warm_err.contains("check_time=0.000s"),
        "expected Warm-100% hit on Mid, got:\n{mid_warm_err}"
    );
    let warm_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_mid_warm.stdout),
        "sorry_declarations",
    );
    assert_eq!(
        warm_sorries, cold_sorries,
        "warm Mid sorry_declarations must match cold exactly"
    );

    // 3. Standalone Base MUST report `sorry_declarations: []` (100% unpolluted)!
    let out_base = run_sieve(&[
        "--olean",
        "Base",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_base.status.code(), Some(0));
    let base_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_base.stdout),
        "sorry_declarations",
    );
    assert_eq!(
        base_sorries, "[]",
        "standalone Base MUST be 100% sorry-free (unpolluted!), got: {base_sorries}"
    );
}

#[test]
fn olean_cache_round4_p0_1_multi_collision_cycle_global_witness_rejected() {
    let tmp = TempDir::new("cache-r4-p0-1");
    let lib = tmp.path().join("lib");

    // 4-module multi-collision cycle:
    // - Base: `T1 := pfP`, `T2 := pfP` (valid standalone)
    // - Mid1 (imports Base): overrides `T2 := T1` (valid standalone; pairwise witness {Mid1} for (Base, Mid1))
    // - Mid2 (imports Base): overrides `T1 := T2` (valid standalone; pairwise witness {Mid2} for (Base, Mid2))
    // - Top (imports Mid1, Mid2): `top_thm := T1` — combines BOTH overrides into a T1 <-> T2 cycle!
    // Even though each individual collision has a pairwise cached descendant ({Mid1}, {Mid2}),
    // their global intersection {Mid1} ∩ {Mid2} is EMPTY, so `Top` MUST fail closed to full
    // re-decode and REJECT (`exit 1`)!
    let base = build_rich_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        &[("T1", "P", "pfP"), ("T2", "P", "pfP")],
    );
    let mid1 = build_rich_olean(&["Base"], &[], &[("T2", "P", "T1")]);
    let mid2 = build_rich_olean(&["Base"], &[], &[("T1", "P", "T2")]);
    let top = build_rich_olean(&["Mid1", "Mid2"], &[], &[("top_thm", "P", "T1")]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "Mid1", "olean", &mid1);
    write_module_bytes(&lib, "Mid2", "olean", &mid2);
    write_module_bytes(&lib, "Top", "olean", &top);

    let lp = lib.to_str().unwrap();

    // Baseline: cold uncached Top MUST reject (`olean_reexport_cycle`).
    assert_eq!(
        run_sieve(&["--olean", "Top", "--lean-path", lp])
            .status
            .code(),
        Some(1),
        "cold uncached Top must reject multi-collision cycle"
    );

    for jobs in ["1", "4"] {
        let cache = tmp.path().join(format!("cache_j{jobs}"));
        let cd = cache.to_str().unwrap();

        // Pre-cache Mid1 and Mid2 individually (both valid standalone!).
        assert_eq!(
            run_sieve(&[
                "--olean",
                "Mid1",
                "--lean-path",
                lp,
                "--olean-cache",
                cd,
                "-j",
                jobs,
            ])
            .status
            .code(),
            Some(0)
        );
        assert_eq!(
            run_sieve(&[
                "--olean",
                "Mid2",
                "--lean-path",
                lp,
                "--olean-cache",
                cd,
                "-j",
                jobs,
            ])
            .status
            .code(),
            Some(0)
        );
        assert_eq!(count_certs(&cache), 3, "expected Base, Mid1, Mid2 certs");

        // Single-root dirty Top over cached Mid1 + Mid2 MUST REJECT (`exit 1`) and emit 0 Top.cert!
        let out_top = run_sieve(&[
            "--olean",
            "Top",
            "--lean-path",
            lp,
            "--olean-cache",
            cd,
            "-j",
            jobs,
            "--stats",
        ]);
        assert_eq!(
            out_top.status.code(),
            Some(1),
            "[-j {jobs}] Top over Mid1+Mid2 multi-collision cycle MUST REJECT; stderr: {}",
            String::from_utf8_lossy(&out_top.stderr)
        );
        assert_eq!(
            count_certs(&cache),
            3,
            "[-j {jobs}] rejected Top must NOT write Top.cert"
        );
    }
}

/// Emit canonical `Eq`, `Eq.refl`, `Eq.rec` into `b` / `(names_vec, consts_vec)`.
fn push_canonical_eq(b: &mut OleanBuilder, names_vec: &mut Vec<u64>, consts_vec: &mut Vec<u64>) {
    let small = |k: u64| (k << 1) | 1;
    let list_nil = 1u64;
    let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
    let anon = 1u64;
    let lvl0 = 1u64;
    let prop = b.ctor(3, &[lvl0], &[0; 8]);
    let n_u = b.name(["u"]);
    let n_u1 = b.name(["u_1"]);
    let lv_u = b.ctor(4, &[n_u], &[0; 8]);
    let lv_u1 = b.ctor(4, &[n_u1], &[0; 8]);
    let sort_u = b.ctor(3, &[lv_u], &[0; 8]);
    let sort_u1 = b.ctor(3, &[lv_u1], &[0; 8]);
    let lps_u = cons(b, n_u, list_nil);
    let lps_u1_u = {
        let t = cons(b, n_u, list_nil);
        cons(b, n_u1, t)
    };
    let lv_u_list = cons(b, lv_u, list_nil);

    let e_bvar = |b: &mut OleanBuilder, k: u64| b.ctor(0, &[small(k)], &[0; 8]);
    let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
    let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);
    let e_lam = |b: &mut OleanBuilder, nm: u64, ty: u64, bd: u64| {
        b.ctor(6, &[nm, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
    };
    let e_pi = |b: &mut OleanBuilder, nm: u64, ty: u64, bd: u64| {
        b.ctor(7, &[nm, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
    };

    let b0 = e_bvar(b, 0);
    let b1 = e_bvar(b, 1);
    let b2 = e_bvar(b, 2);
    let b3 = e_bvar(b, 3);
    let b4 = e_bvar(b, 4);

    let n_eq = b.name(["Eq"]);
    let n_refl = b.name(["Eq", "refl"]);
    let n_rec = b.name(["Eq", "rec"]);
    let c_eq_u = e_const(b, n_eq, lv_u_list);
    let c_refl_u = e_const(b, n_refl, lv_u_list);

    let eq_ty = {
        let t2 = e_pi(b, anon, b1, prop);
        let t1 = e_pi(b, anon, b0, t2);
        e_pi(b, anon, sort_u, t1)
    };
    let refl_ret = {
        let t1 = e_app(b, c_eq_u, b1);
        let t2 = e_app(b, t1, b0);
        e_app(b, t2, b0)
    };
    let refl_ty = {
        let t1 = e_pi(b, anon, b0, refl_ret);
        e_pi(b, anon, sort_u, t1)
    };
    let mot_eq = {
        let t1 = e_app(b, c_eq_u, b2);
        let t2 = e_app(b, t1, b1);
        e_app(b, t2, b0)
    };
    let mot_ty = {
        let t1 = e_pi(b, anon, mot_eq, sort_u1);
        e_pi(b, anon, b1, t1)
    };
    let min_refl = {
        let t1 = e_app(b, c_refl_u, b2);
        e_app(b, t1, b1)
    };
    let min_ty = {
        let t1 = e_app(b, b0, b1);
        e_app(b, t1, min_refl)
    };
    let maj = {
        let t1 = e_app(b, c_eq_u, b4);
        let t2 = e_app(b, t1, b3);
        e_app(b, t2, b0)
    };
    let ret = {
        let t1 = e_app(b, b3, b1);
        e_app(b, t1, b0)
    };
    let rec_ty = {
        let t5 = e_pi(b, anon, maj, ret);
        let t4 = e_pi(b, anon, b3, t5);
        let t3 = e_pi(b, anon, min_ty, t4);
        let t2 = e_pi(b, anon, mot_ty, t3);
        let t1 = e_pi(b, anon, b0, t2);
        e_pi(b, anon, sort_u, t1)
    };
    let rhs = {
        let l3 = e_lam(b, anon, min_ty, b0);
        let l2 = e_lam(b, anon, mot_ty, l3);
        let l1 = e_lam(b, anon, b0, l2);
        e_lam(b, anon, sort_u, l1)
    };

    let eq_all = cons(b, n_eq, list_nil);
    let eq_ctors = cons(b, n_refl, list_nil);
    let ind_common = b.ctor(0, &[n_eq, lps_u, eq_ty], &[]);
    let ind_val = b.ctor(
        0,
        &[ind_common, small(2), small(1), eq_all, eq_ctors, small(0)],
        &[0, 0, 0],
    );
    names_vec.push(n_eq);
    consts_vec.push(b.ctor(5, &[ind_val], &[]));

    let refl_common = b.ctor(0, &[n_refl, lps_u, refl_ty], &[]);
    let refl_val = b.ctor(0, &[refl_common, n_eq, small(0), small(2), small(0)], &[0]);
    names_vec.push(n_refl);
    consts_vec.push(b.ctor(6, &[refl_val], &[]));

    let rule = b.ctor(0, &[n_refl, small(0), rhs], &[]);
    let rules = cons(b, rule, list_nil);
    let rec_common = b.ctor(0, &[n_rec, lps_u1_u, rec_ty], &[]);
    let rec_val = b.ctor(
        0,
        &[
            rec_common,
            eq_all,
            small(2),
            small(1),
            small(1),
            small(1),
            rules,
        ],
        &[1, 0],
    );
    names_vec.push(n_rec);
    consts_vec.push(b.ctor(7, &[rec_val], &[]));
}

/// Emit canonical `Nat`, `Nat.zero`, `Nat.succ`, `Nat.rec` into `b` / `(names_vec, consts_vec)`.
fn push_canonical_nat(b: &mut OleanBuilder, names_vec: &mut Vec<u64>, consts_vec: &mut Vec<u64>) {
    let small = |k: u64| (k << 1) | 1;
    let list_nil = 1u64;
    let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
    let anon = 1u64;
    let lvl0 = 1u64;
    let lvl1 = b.ctor(1, &[lvl0], &[0; 8]);
    let type0 = b.ctor(3, &[lvl1], &[0; 8]);
    let n_u = b.name(["u"]);
    let lv_u = b.ctor(4, &[n_u], &[0; 8]);
    let sort_u = b.ctor(3, &[lv_u], &[0; 8]);
    let lps_u = cons(b, n_u, list_nil);
    let lv_u_list = cons(b, lv_u, list_nil);

    let e_bvar = |b: &mut OleanBuilder, k: u64| b.ctor(0, &[small(k)], &[0; 8]);
    let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
    let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);
    let e_lam = |b: &mut OleanBuilder, nm: u64, ty: u64, bd: u64| {
        b.ctor(6, &[nm, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
    };
    let e_pi = |b: &mut OleanBuilder, nm: u64, ty: u64, bd: u64| {
        b.ctor(7, &[nm, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
    };

    let b0 = e_bvar(b, 0);
    let b1 = e_bvar(b, 1);
    let b2 = e_bvar(b, 2);
    let b3 = e_bvar(b, 3);

    let n_nat = b.name(["Nat"]);
    let n_zero = b.name(["Nat", "zero"]);
    let n_succ = b.name(["Nat", "succ"]);
    let n_rec = b.name(["Nat", "rec"]);
    let c_nat = e_const(b, n_nat, list_nil);
    let c_zero = e_const(b, n_zero, list_nil);
    let c_succ = e_const(b, n_succ, list_nil);
    let succ_ty = e_pi(b, anon, c_nat, c_nat);

    let motive_ty = e_pi(b, anon, c_nat, sort_u);
    let zero_minor_ty = e_app(b, b0, c_zero);
    let succ_n = e_app(b, c_succ, b1);
    let motive_succ_n = e_app(b, b3, succ_n);
    let motive_n = e_app(b, b2, b0);
    let succ_minor_inner = e_pi(b, anon, motive_n, motive_succ_n);
    let succ_minor_ty = e_pi(b, anon, c_nat, succ_minor_inner);
    let motive_t = e_app(b, b3, b0);
    let rec_ty = {
        let t3 = e_pi(b, anon, c_nat, motive_t);
        let t2 = e_pi(b, anon, succ_minor_ty, t3);
        let t1 = e_pi(b, anon, zero_minor_ty, t2);
        e_pi(b, anon, motive_ty, t1)
    };
    let rule_zero_rhs = {
        let l2 = e_lam(b, anon, succ_minor_ty, b1);
        let l1 = e_lam(b, anon, zero_minor_ty, l2);
        e_lam(b, anon, motive_ty, l1)
    };
    let rule_succ_rhs = {
        let c_rec_u = e_const(b, n_rec, lv_u_list);
        let r1 = e_app(b, c_rec_u, b3);
        let r2 = e_app(b, r1, b2);
        let r3 = e_app(b, r2, b1);
        let ih = e_app(b, r3, b0);
        let ms_n = e_app(b, b1, b0);
        let body = e_app(b, ms_n, ih);
        let l3 = e_lam(b, anon, c_nat, body);
        let l2 = e_lam(b, anon, succ_minor_ty, l3);
        let l1 = e_lam(b, anon, zero_minor_ty, l2);
        e_lam(b, anon, motive_ty, l1)
    };

    let nat_all = cons(b, n_nat, list_nil);
    let nat_ctors = {
        let t = cons(b, n_succ, list_nil);
        cons(b, n_zero, t)
    };
    let ind_common = b.ctor(0, &[n_nat, list_nil, type0], &[]);
    let ind_val = b.ctor(
        0,
        &[ind_common, small(0), small(0), nat_all, nat_ctors, small(0)],
        &[1, 0, 0],
    );
    names_vec.push(n_nat);
    consts_vec.push(b.ctor(5, &[ind_val], &[]));

    let zero_common = b.ctor(0, &[n_zero, list_nil, c_nat], &[]);
    let zero_val = b.ctor(0, &[zero_common, n_nat, small(0), small(0), small(0)], &[0]);
    names_vec.push(n_zero);
    consts_vec.push(b.ctor(6, &[zero_val], &[]));

    let succ_common = b.ctor(0, &[n_succ, list_nil, succ_ty], &[]);
    let succ_val = b.ctor(0, &[succ_common, n_nat, small(1), small(0), small(1)], &[0]);
    names_vec.push(n_succ);
    consts_vec.push(b.ctor(6, &[succ_val], &[]));

    let r0 = b.ctor(0, &[n_zero, small(0), rule_zero_rhs], &[]);
    let r1 = b.ctor(0, &[n_succ, small(1), rule_succ_rhs], &[]);
    let rules = {
        let t = cons(b, r1, list_nil);
        cons(b, r0, t)
    };
    let rec_common = b.ctor(0, &[n_rec, lps_u, rec_ty], &[]);
    let rec_val = b.ctor(
        0,
        &[
            rec_common,
            nat_all,
            small(0),
            small(0),
            small(1),
            small(2),
            rules,
        ],
        &[0, 0],
    );
    names_vec.push(n_rec);
    consts_vec.push(b.ctor(7, &[rec_val], &[]));
}

fn finish_olean(
    mut b: OleanBuilder,
    imports: &[&str],
    names_vec: &[u64],
    consts_vec: &[u64],
) -> Vec<u8> {
    let mut imp_items = Vec::new();
    for imp in imports {
        let n = b.name(imp.split('.'));
        imp_items.push(b.ctor(0, &[n], &[0, 1, 0]));
    }
    let imports_arr = b.array(&imp_items);
    let names = b.array(names_vec);
    let constants = b.array(consts_vec);
    let empty = b.array(&[]);
    let root = b.ctor(0, &[imports_arr, names, constants, empty, empty], &[1]);
    b.0[88..96].copy_from_slice(&root.to_le_bytes());
    b.0
}

#[test]
fn olean_cache_round4_p0_2a_quot_implicit_eq_laundering_blocked_eager_and_lazy() {
    let tmp = TempDir::new("cache-r4-p0-2a");
    let lib = tmp.path().join("lib");

    // Base: empty module.
    let base = finish_olean(OleanBuilder::new(), &[], &[], &[]);

    // SibA (imports Base): declares canonical `Eq`, `Eq.refl`, `Eq.rec`.
    let sib_a = {
        let mut b = OleanBuilder::new();
        let (mut ns, mut cs) = (Vec::new(), Vec::new());
        push_canonical_eq(&mut b, &mut ns, &mut cs);
        finish_olean(b, &["Base"], &ns, &cs)
    };

    // SibB (imports Base ONLY — ZERO import of SibA, ZERO syntactic mention of `Eq`!):
    // declares `Decl::Quot(Type)` (`Quot.{u} : (α : Sort u) -> (α -> α -> Prop) -> Sort u`).
    let sib_b = {
        let mut b = OleanBuilder::new();
        let small = |k: u64| (k << 1) | 1;
        let list_nil = 1u64;
        let anon = 1u64;
        let lvl0 = 1u64;
        let prop = b.ctor(3, &[lvl0], &[0; 8]);
        let n_u = b.name(["u"]);
        let lv_u = b.ctor(4, &[n_u], &[0; 8]);
        let sort_u = b.ctor(3, &[lv_u], &[0; 8]);
        let lps_u = b.ctor(1, &[n_u, list_nil], &[]);
        let b0 = b.ctor(0, &[small(0)], &[0; 8]);
        let b1 = b.ctor(0, &[small(1)], &[0; 8]);
        let e_pi = |b: &mut OleanBuilder, ty: u64, bd: u64| {
            b.ctor(7, &[anon, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
        };
        let rel_ty = {
            let t1 = e_pi(&mut b, b1, prop);
            e_pi(&mut b, b0, t1)
        };
        let quot_ty = {
            let t1 = e_pi(&mut b, rel_ty, sort_u);
            e_pi(&mut b, sort_u, t1)
        };
        let n_quot = b.name(["Quot"]);
        let common = b.ctor(0, &[n_quot, lps_u, quot_ty], &[]);
        let quot_val = b.ctor(0, &[common], &[0]); // QuotKind::Type = 0
        let wrapper = b.ctor(4, &[quot_val], &[]); // ConstantInfo.quotInfo = 4
        finish_olean(b, &["Base"], &[n_quot], &[wrapper])
    };

    // Root (imports SibA, SibB).
    let root = finish_olean(OleanBuilder::new(), &["SibA", "SibB"], &[], &[]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "SibA", "olean", &sib_a);
    write_module_bytes(&lib, "SibB", "olean", &sib_b);
    write_module_bytes(&lib, "Root", "olean", &root);

    let lp = lib.to_str().unwrap();
    for (label, extra) in [("eager", &[][..]), ("lazy", &["--lazy-proofs"][..])] {
        let cache = tmp.path().join(format!("cache_{label}"));
        let cd = cache.to_str().unwrap();

        let mut args = vec!["--olean", "Root", "--lean-path", lp, "--olean-cache", cd];
        args.extend_from_slice(extra);
        let out_root = run_sieve(&args);
        assert_eq!(
            out_root.status.code(),
            Some(0),
            "[{label}] Root should accept Quot with SibA's Eq; stderr: {}",
            String::from_utf8_lossy(&out_root.stderr)
        );
        assert_eq!(
            count_certs(&cache),
            1,
            "[{label}] Decl::Quot(Type) depending on unimported SibA.Eq MUST disable emit_all_dirty"
        );
        assert!(
            find_module_cert(&cache, "SibB").is_none(),
            "[{label}] SibB.cert MUST NEVER be emitted (would launder Eq into standalone Quot!)"
        );

        let out_sibb = run_sieve(&["--olean", "SibB", "--lean-path", lp, "--olean-cache", cd]);
        assert_eq!(
            out_sibb.status.code(),
            Some(1),
            "[{label}] standalone SibB MUST be REJECTED (`QUOT_MISSING_EQ`)"
        );
    }
}

#[test]
fn olean_cache_round4_p0_2b_litstr_implicit_string_of_list_laundering_blocked_eager_and_lazy() {
    let tmp = TempDir::new("cache-r4-p0-2b");
    let lib = tmp.path().join("lib");

    // Base: canonical `Nat`, `Eq`, `List` (Axiom + List.nil + List.cons), `Char` (Axiom),
    // and canonical pre-4.28 `String` (`inductive String | mk : List.{0} Char -> String` + `String.rec`).
    // Notice Base does NOT define `Char.ofNat` or `String.ofList`!
    let base = {
        let mut b = OleanBuilder::new();
        let (mut ns, mut cs) = (Vec::new(), Vec::new());
        push_canonical_nat(&mut b, &mut ns, &mut cs);
        push_canonical_eq(&mut b, &mut ns, &mut cs);

        let small = |k: u64| (k << 1) | 1;
        let list_nil = 1u64;
        let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
        let anon = 1u64;
        let lvl0 = 1u64;
        let lvl1 = b.ctor(1, &[lvl0], &[0; 8]);
        let type0 = b.ctor(3, &[lvl1], &[0; 8]);
        let n_u = b.name(["u"]);
        let lv_u = b.ctor(4, &[n_u], &[0; 8]);
        let lv_u_succ = b.ctor(1, &[lv_u], &[0; 8]);
        let sort_u = b.ctor(3, &[lv_u], &[0; 8]);
        let type_u = b.ctor(3, &[lv_u_succ], &[0; 8]);
        let lps_u = cons(&mut b, n_u, list_nil);
        let lv_u_list = cons(&mut b, lv_u, list_nil);
        let lv_0_list = cons(&mut b, lvl0, list_nil);

        let e_bvar = |b: &mut OleanBuilder, k: u64| b.ctor(0, &[small(k)], &[0; 8]);
        let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
        let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);
        let e_lam = |b: &mut OleanBuilder, ty: u64, bd: u64| {
            b.ctor(6, &[anon, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
        };
        let e_pi = |b: &mut OleanBuilder, ty: u64, bd: u64| {
            b.ctor(7, &[anon, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
        };
        let push_ax = |b: &mut OleanBuilder,
                       ns: &mut Vec<u64>,
                       cs: &mut Vec<u64>,
                       nm: u64,
                       lps: u64,
                       ty: u64| {
            let common = b.ctor(0, &[nm, lps, ty], &[]);
            let val = b.ctor(0, &[common], &[0]);
            ns.push(nm);
            cs.push(b.ctor(0, &[val], &[]));
        };

        let b0 = e_bvar(&mut b, 0);
        let b1 = e_bvar(&mut b, 1);
        let b2 = e_bvar(&mut b, 2);

        let n_list = b.name(["List"]);
        let n_list_nil = b.name(["List", "nil"]);
        let n_list_cons = b.name(["List", "cons"]);
        let c_list_u = e_const(&mut b, n_list, lv_u_list);
        let c_list_0 = e_const(&mut b, n_list, lv_0_list);

        // axiom List.{u} : Type u -> Type u
        let list_ty = e_pi(&mut b, type_u, type_u);
        push_ax(&mut b, &mut ns, &mut cs, n_list, lps_u, list_ty);
        // axiom List.nil.{u} : (α : Type u) -> List.{u} α
        let list_nil_ty = {
            let ret = e_app(&mut b, c_list_u, b0);
            e_pi(&mut b, type_u, ret)
        };
        push_ax(&mut b, &mut ns, &mut cs, n_list_nil, lps_u, list_nil_ty);
        // axiom List.cons.{u} : (α : Type u) -> α -> List.{u} α -> List.{u} α
        let list_cons_ty = {
            let list_a_1 = e_app(&mut b, c_list_u, b1);
            let list_a_2 = e_app(&mut b, c_list_u, b2);
            let p2 = e_pi(&mut b, list_a_1, list_a_2);
            let p1 = e_pi(&mut b, b0, p2);
            e_pi(&mut b, type_u, p1)
        };
        push_ax(&mut b, &mut ns, &mut cs, n_list_cons, lps_u, list_cons_ty);

        // axiom Char : Type 0
        let n_char = b.name(["Char"]);
        push_ax(&mut b, &mut ns, &mut cs, n_char, list_nil, type0);
        let c_char = e_const(&mut b, n_char, list_nil);

        // inductive String : Type 0 | mk : List.{0} Char -> String
        let n_str = b.name(["String"]);
        let n_str_mk = b.name(["String", "mk"]);
        let n_str_rec = b.name(["String", "rec"]);
        let c_str = e_const(&mut b, n_str, list_nil);
        let c_str_mk = e_const(&mut b, n_str_mk, list_nil);
        let list_char = e_app(&mut b, c_list_0, c_char);
        let str_mk_ty = e_pi(&mut b, list_char, c_str);

        let str_all = cons(&mut b, n_str, list_nil);
        let str_ctors = cons(&mut b, n_str_mk, list_nil);
        let ind_common = b.ctor(0, &[n_str, list_nil, type0], &[]);
        let ind_val = b.ctor(
            0,
            &[ind_common, small(0), small(0), str_all, str_ctors, small(0)],
            &[0, 0, 0],
        );
        ns.push(n_str);
        cs.push(b.ctor(5, &[ind_val], &[]));

        let mk_common = b.ctor(0, &[n_str_mk, list_nil, str_mk_ty], &[]);
        let mk_val = b.ctor(0, &[mk_common, n_str, small(0), small(0), small(1)], &[0]);
        ns.push(n_str_mk);
        cs.push(b.ctor(6, &[mk_val], &[]));

        // String.rec.{u} : (motive : String -> Sort u) -> ((cs : List Char) -> motive (String.mk cs)) -> (t : String) -> motive t
        let mot_ty = e_pi(&mut b, c_str, sort_u);
        let mk_minor_ty = {
            let mk_cs = e_app(&mut b, c_str_mk, b0);
            let m_mk = e_app(&mut b, b1, mk_cs);
            e_pi(&mut b, list_char, m_mk)
        };
        let rec_ty = {
            let m_t = e_app(&mut b, b2, b0);
            let p2 = e_pi(&mut b, c_str, m_t);
            let p1 = e_pi(&mut b, mk_minor_ty, p2);
            e_pi(&mut b, mot_ty, p1)
        };
        let rule_rhs = {
            let body = e_app(&mut b, b1, b0);
            let l2 = e_lam(&mut b, list_char, body);
            let l1 = e_lam(&mut b, mk_minor_ty, l2);
            e_lam(&mut b, mot_ty, l1)
        };
        let rule = b.ctor(0, &[n_str_mk, small(1), rule_rhs], &[]);
        let rules = cons(&mut b, rule, list_nil);
        let rec_common = b.ctor(0, &[n_str_rec, lps_u, rec_ty], &[]);
        let rec_val = b.ctor(
            0,
            &[
                rec_common,
                str_all,
                small(0),
                small(0),
                small(1),
                small(1),
                rules,
            ],
            &[0, 0],
        );
        ns.push(n_str_rec);
        cs.push(b.ctor(7, &[rec_val], &[]));

        finish_olean(b, &[], &ns, &cs)
    };

    // SibA (imports Base): defines `axiom Char.ofNat : Nat -> Char` and
    // `def String.ofList : List.{0} Char -> String := String.mk`.
    let sib_a = {
        let mut b = OleanBuilder::new();
        let (mut ns, mut cs) = (Vec::new(), Vec::new());
        let list_nil = 1u64;
        let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
        let anon = 1u64;
        let lvl0 = 1u64;
        let lv_0_list = cons(&mut b, lvl0, list_nil);
        let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
        let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);
        let e_pi = |b: &mut OleanBuilder, ty: u64, bd: u64| {
            b.ctor(7, &[anon, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
        };

        let n_nat = b.name(["Nat"]);
        let n_char = b.name(["Char"]);
        let n_char_of_nat = b.name(["Char", "ofNat"]);
        let n_list = b.name(["List"]);
        let n_str = b.name(["String"]);
        let n_str_mk = b.name(["String", "mk"]);
        let n_str_of_list = b.name(["String", "ofList"]);

        let c_nat = e_const(&mut b, n_nat, list_nil);
        let c_char = e_const(&mut b, n_char, list_nil);
        let c_list_0 = e_const(&mut b, n_list, lv_0_list);
        let c_str = e_const(&mut b, n_str, list_nil);
        let c_str_mk = e_const(&mut b, n_str_mk, list_nil);

        let con_ty = e_pi(&mut b, c_nat, c_char);
        let con_common = b.ctor(0, &[n_char_of_nat, list_nil, con_ty], &[]);
        let con_val = b.ctor(0, &[con_common], &[0]);
        ns.push(n_char_of_nat);
        cs.push(b.ctor(0, &[con_val], &[]));

        let list_char = e_app(&mut b, c_list_0, c_char);
        let of_list_ty = e_pi(&mut b, list_char, c_str);
        let of_list_all = cons(&mut b, n_str_of_list, list_nil);
        let of_list_common = b.ctor(0, &[n_str_of_list, list_nil, of_list_ty], &[]);
        let of_list_def = b.ctor(
            0,
            &[
                of_list_common,
                c_str_mk,
                3u64, /* Abbrev */
                of_list_all,
            ],
            &[1 /* Safe */],
        );
        ns.push(n_str_of_list);
        cs.push(b.ctor(1, &[of_list_def], &[]));

        finish_olean(b, &["Base"], &ns, &cs)
    };

    // SibB (imports Base ONLY — ZERO import of SibA, ZERO mention of `String.ofList`/`Char.ofNat`!):
    // `theorem empty_str_eq : Eq.{1} String "" (String.mk (List.nil.{0} Char)) := Eq.refl.{1} String ""`
    let sib_b = {
        let mut b = OleanBuilder::new();
        let list_nil = 1u64;
        let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
        let lvl0 = 1u64;
        let lvl1 = b.ctor(1, &[lvl0], &[0; 8]);
        let lv_0_list = cons(&mut b, lvl0, list_nil);
        let lv_1_list = cons(&mut b, lvl1, list_nil);
        let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
        let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);

        let n_eq = b.name(["Eq"]);
        let n_eq_refl = b.name(["Eq", "refl"]);
        let n_str = b.name(["String"]);
        let n_str_mk = b.name(["String", "mk"]);
        let n_list_nil = b.name(["List", "nil"]);
        let n_char = b.name(["Char"]);
        let n_thm = b.name(["empty_str_eq"]);

        let c_eq_1 = e_const(&mut b, n_eq, lv_1_list);
        let c_refl_1 = e_const(&mut b, n_eq_refl, lv_1_list);
        let c_str = e_const(&mut b, n_str, list_nil);
        let c_str_mk = e_const(&mut b, n_str_mk, list_nil);
        let c_list_nil_0 = e_const(&mut b, n_list_nil, lv_0_list);
        let c_char = e_const(&mut b, n_char, list_nil);

        let empty_s = b.string("");
        let lit_str_val = b.ctor(1, &[empty_s], &[]); // Literal.strVal
        let e_empty_str = b.ctor(9, &[lit_str_val], &[0; 8]); // Expr.lit
        let nil_char = e_app(&mut b, c_list_nil_0, c_char);
        let mk_nil = e_app(&mut b, c_str_mk, nil_char);

        let thm_ty = {
            let t1 = e_app(&mut b, c_eq_1, c_str);
            let t2 = e_app(&mut b, t1, e_empty_str);
            e_app(&mut b, t2, mk_nil)
        };
        let thm_val = {
            let t1 = e_app(&mut b, c_refl_1, c_str);
            e_app(&mut b, t1, e_empty_str)
        };
        let all = cons(&mut b, n_thm, list_nil);
        let common = b.ctor(0, &[n_thm, list_nil, thm_ty], &[]);
        let tv = b.ctor(0, &[common, thm_val, all], &[]);
        let wrapper = b.ctor(2, &[tv], &[]);
        finish_olean(b, &["Base"], &[n_thm], &[wrapper])
    };

    let root = finish_olean(OleanBuilder::new(), &["SibA", "SibB"], &[], &[]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "SibA", "olean", &sib_a);
    write_module_bytes(&lib, "SibB", "olean", &sib_b);
    write_module_bytes(&lib, "Root", "olean", &root);

    let lp = lib.to_str().unwrap();
    for (label, extra) in [("eager", &[][..]), ("lazy", &["--lazy-proofs"][..])] {
        let cache = tmp.path().join(format!("cache_{label}"));
        let cd = cache.to_str().unwrap();

        let mut args = vec!["--olean", "Root", "--lean-path", lp, "--olean-cache", cd];
        args.extend_from_slice(extra);
        let out_root = run_sieve(&args);
        assert_eq!(
            out_root.status.code(),
            Some(0),
            "[{label}] Root should accept LitStr expansion via SibA.String.ofList; stderr: {}",
            String::from_utf8_lossy(&out_root.stderr)
        );
        assert_eq!(
            count_certs(&cache),
            1,
            "[{label}] LitStr in SibB depending on unimported SibA.String.ofList MUST disable emit_all_dirty"
        );
        assert!(
            find_module_cert(&cache, "SibB").is_none(),
            "[{label}] SibB.cert MUST NEVER be emitted (would launder String.ofList!)"
        );

        let out_sibb = run_sieve(&["--olean", "SibB", "--lean-path", lp, "--olean-cache", cd]);
        assert_eq!(
            out_sibb.status.code(),
            Some(1),
            "[{label}] standalone SibB MUST be REJECTED (missing String.ofList / Char.ofNat)"
        );
    }
}

#[test]
fn olean_cache_round4_p0_2c_nat_beq_unimported_bool_laundering_blocked_eager_and_lazy() {
    let tmp = TempDir::new("cache-r4-p0-2c");
    let lib = tmp.path().join("lib");

    // Base: canonical `Nat` and `Eq`.
    let base = {
        let mut b = OleanBuilder::new();
        let (mut ns, mut cs) = (Vec::new(), Vec::new());
        push_canonical_nat(&mut b, &mut ns, &mut cs);
        push_canonical_eq(&mut b, &mut ns, &mut cs);
        finish_olean(b, &[], &ns, &cs)
    };

    // SibA (imports Base): canonical `Bool` (`false`, `true`, `rec`) + canonical `def Nat.beq`.
    let sib_a = {
        let mut b = OleanBuilder::new();
        let (mut ns, mut cs) = (Vec::new(), Vec::new());
        let small = |k: u64| (k << 1) | 1;
        let list_nil = 1u64;
        let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
        let anon = 1u64;
        let lvl0 = 1u64;
        let lvl1 = b.ctor(1, &[lvl0], &[0; 8]);
        let type0 = b.ctor(3, &[lvl1], &[0; 8]);
        let n_u = b.name(["u"]);
        let lv_u = b.ctor(4, &[n_u], &[0; 8]);
        let sort_u = b.ctor(3, &[lv_u], &[0; 8]);
        let lps_u = cons(&mut b, n_u, list_nil);
        let lv_1_list = cons(&mut b, lvl1, list_nil);

        let e_bvar = |b: &mut OleanBuilder, k: u64| b.ctor(0, &[small(k)], &[0; 8]);
        let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
        let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);
        let e_lam = |b: &mut OleanBuilder, ty: u64, bd: u64| {
            b.ctor(6, &[anon, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
        };
        let e_pi = |b: &mut OleanBuilder, ty: u64, bd: u64| {
            b.ctor(7, &[anon, ty, bd], &[0, 0, 0, 0, 0, 0, 0, 0, 0])
        };

        let b0 = e_bvar(&mut b, 0);
        let b1 = e_bvar(&mut b, 1);
        let b2 = e_bvar(&mut b, 2);
        let b3 = e_bvar(&mut b, 3);

        let n_nat = b.name(["Nat"]);
        let n_nat_rec = b.name(["Nat", "rec"]);
        let n_bool = b.name(["Bool"]);
        let n_false = b.name(["Bool", "false"]);
        let n_true = b.name(["Bool", "true"]);
        let n_bool_rec = b.name(["Bool", "rec"]);
        let n_nat_beq = b.name(["Nat", "beq"]);

        let c_nat = e_const(&mut b, n_nat, list_nil);
        let c_nat_rec_1 = e_const(&mut b, n_nat_rec, lv_1_list);
        let c_bool = e_const(&mut b, n_bool, list_nil);
        let c_false = e_const(&mut b, n_false, list_nil);
        let c_true = e_const(&mut b, n_true, list_nil);

        // inductive Bool : Type 0 | false | true
        let bool_all = cons(&mut b, n_bool, list_nil);
        let bool_ctors = {
            let t = cons(&mut b, n_true, list_nil);
            cons(&mut b, n_false, t)
        };
        let ind_common = b.ctor(0, &[n_bool, list_nil, type0], &[]);
        let ind_val = b.ctor(
            0,
            &[
                ind_common,
                small(0),
                small(0),
                bool_all,
                bool_ctors,
                small(0),
            ],
            &[0, 0, 0],
        );
        ns.push(n_bool);
        cs.push(b.ctor(5, &[ind_val], &[]));

        let f_common = b.ctor(0, &[n_false, list_nil, c_bool], &[]);
        let f_val = b.ctor(0, &[f_common, n_bool, small(0), small(0), small(0)], &[0]);
        ns.push(n_false);
        cs.push(b.ctor(6, &[f_val], &[]));

        let t_common = b.ctor(0, &[n_true, list_nil, c_bool], &[]);
        let t_val = b.ctor(0, &[t_common, n_bool, small(1), small(0), small(0)], &[0]);
        ns.push(n_true);
        cs.push(b.ctor(6, &[t_val], &[]));

        let mot_ty = e_pi(&mut b, c_bool, sort_u);
        let f_min_ty = e_app(&mut b, b0, c_false);
        let t_min_ty = e_app(&mut b, b1, c_true);
        let rec_ty = {
            let m_t = e_app(&mut b, b3, b0);
            let p3 = e_pi(&mut b, c_bool, m_t);
            let p2 = e_pi(&mut b, t_min_ty, p3);
            let p1 = e_pi(&mut b, f_min_ty, p2);
            e_pi(&mut b, mot_ty, p1)
        };
        let rf_rhs = {
            let l2 = e_lam(&mut b, t_min_ty, b1);
            let l1 = e_lam(&mut b, f_min_ty, l2);
            e_lam(&mut b, mot_ty, l1)
        };
        let rt_rhs = {
            let l2 = e_lam(&mut b, t_min_ty, b0);
            let l1 = e_lam(&mut b, f_min_ty, l2);
            e_lam(&mut b, mot_ty, l1)
        };
        let rf = b.ctor(0, &[n_false, small(0), rf_rhs], &[]);
        let rt = b.ctor(0, &[n_true, small(0), rt_rhs], &[]);
        let rules = {
            let t = cons(&mut b, rt, list_nil);
            cons(&mut b, rf, t)
        };
        let rec_common = b.ctor(0, &[n_bool_rec, lps_u, rec_ty], &[]);
        let rec_val = b.ctor(
            0,
            &[
                rec_common,
                bool_all,
                small(0),
                small(0),
                small(1),
                small(2),
                rules,
            ],
            &[0, 0],
        );
        ns.push(n_bool_rec);
        cs.push(b.ctor(7, &[rec_val], &[]));

        // def Nat.beq : Nat -> Nat -> Bool :=
        //   Nat.rec.{1} (fun _ => Nat -> Bool)
        //     (Nat.rec.{1} (fun _ => Bool) Bool.true (fun _ _ => Bool.false))
        //     (fun _ ih => Nat.rec.{1} (fun _ => Bool) Bool.false (fun b' _ => ih b'))
        let nat_to_bool = e_pi(&mut b, c_nat, c_bool);
        let beq_ty = e_pi(&mut b, c_nat, nat_to_bool);
        let mot_outer = e_lam(&mut b, c_nat, nat_to_bool);
        let mot_inner = e_lam(&mut b, c_nat, c_bool);
        let zero_case = {
            let succ_inner = {
                let l1 = e_lam(&mut b, c_bool, c_false);
                e_lam(&mut b, c_nat, l1)
            };
            let r1 = e_app(&mut b, c_nat_rec_1, mot_inner);
            let r2 = e_app(&mut b, r1, c_true);
            e_app(&mut b, r2, succ_inner)
        };
        let succ_case = {
            // Inside (a'=b1, ih=b0):
            // succ_inner = fun b' _ => ih b'  (inside b'=b1, _=b0 -> ih=b2, b'=b1 -> App(b2, b1))
            let succ_inner = {
                let ih_b = e_app(&mut b, b2, b1);
                let l1 = e_lam(&mut b, c_bool, ih_b);
                e_lam(&mut b, c_nat, l1)
            };
            let r1 = e_app(&mut b, c_nat_rec_1, mot_inner);
            let r2 = e_app(&mut b, r1, c_false);
            let body = e_app(&mut b, r2, succ_inner);
            let l1 = e_lam(&mut b, nat_to_bool, body);
            e_lam(&mut b, c_nat, l1)
        };
        let beq_val = {
            let r1 = e_app(&mut b, c_nat_rec_1, mot_outer);
            let r2 = e_app(&mut b, r1, zero_case);
            e_app(&mut b, r2, succ_case)
        };
        let beq_all = cons(&mut b, n_nat_beq, list_nil);
        let beq_common = b.ctor(0, &[n_nat_beq, list_nil, beq_ty], &[]);
        let beq_def = b.ctor(
            0,
            &[beq_common, beq_val, 3u64 /* Abbrev */, beq_all],
            &[1 /* Safe */],
        );
        ns.push(n_nat_beq);
        cs.push(b.ctor(1, &[beq_def], &[]));

        finish_olean(b, &["Base"], &ns, &cs)
    };

    // SibB (imports Base ONLY — does NOT import SibA!):
    // `theorem beq_eq : Eq.{1} Bool (Nat.beq 0 0) (Nat.beq 1 1) := Eq.refl.{1} Bool (Nat.beq 0 0)`
    let sib_b = {
        let mut b = OleanBuilder::new();
        let small = |k: u64| (k << 1) | 1;
        let list_nil = 1u64;
        let cons = |b: &mut OleanBuilder, h: u64, t: u64| b.ctor(1, &[h, t], &[]);
        let lvl0 = 1u64;
        let lvl1 = b.ctor(1, &[lvl0], &[0; 8]);
        let lv_1_list = cons(&mut b, lvl1, list_nil);
        let e_const = |b: &mut OleanBuilder, nm: u64, lvls: u64| b.ctor(4, &[nm, lvls], &[0; 8]);
        let e_app = |b: &mut OleanBuilder, f: u64, a: u64| b.ctor(5, &[f, a], &[0; 8]);

        let n_eq = b.name(["Eq"]);
        let n_eq_refl = b.name(["Eq", "refl"]);
        let n_bool = b.name(["Bool"]);
        let n_nat_beq = b.name(["Nat", "beq"]);
        let n_thm = b.name(["beq_eq"]);

        let c_eq_1 = e_const(&mut b, n_eq, lv_1_list);
        let c_refl_1 = e_const(&mut b, n_eq_refl, lv_1_list);
        let c_bool = e_const(&mut b, n_bool, list_nil);
        let c_beq = e_const(&mut b, n_nat_beq, list_nil);

        let lit0 = {
            let lv = b.ctor(0, &[small(0)], &[]);
            b.ctor(9, &[lv], &[0; 8])
        };
        let lit1 = {
            let lv = b.ctor(0, &[small(1)], &[]);
            b.ctor(9, &[lv], &[0; 8])
        };
        let beq00 = {
            let a1 = e_app(&mut b, c_beq, lit0);
            e_app(&mut b, a1, lit0)
        };
        let beq11 = {
            let a1 = e_app(&mut b, c_beq, lit1);
            e_app(&mut b, a1, lit1)
        };
        let thm_ty = {
            let t1 = e_app(&mut b, c_eq_1, c_bool);
            let t2 = e_app(&mut b, t1, beq00);
            e_app(&mut b, t2, beq11)
        };
        let thm_val = {
            let t1 = e_app(&mut b, c_refl_1, c_bool);
            e_app(&mut b, t1, beq00)
        };
        let all = cons(&mut b, n_thm, list_nil);
        let common = b.ctor(0, &[n_thm, list_nil, thm_ty], &[]);
        let tv = b.ctor(0, &[common, thm_val, all], &[]);
        let wrapper = b.ctor(2, &[tv], &[]);
        finish_olean(b, &["Base"], &[n_thm], &[wrapper])
    };

    let root = finish_olean(OleanBuilder::new(), &["SibA", "SibB"], &[], &[]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "SibA", "olean", &sib_a);
    write_module_bytes(&lib, "SibB", "olean", &sib_b);
    write_module_bytes(&lib, "Root", "olean", &root);

    let lp = lib.to_str().unwrap();
    for (label, extra) in [("eager", &[][..]), ("lazy", &["--lazy-proofs"][..])] {
        let cache = tmp.path().join(format!("cache_{label}"));
        let cd = cache.to_str().unwrap();

        let mut args = vec!["--olean", "Root", "--lean-path", lp, "--olean-cache", cd];
        args.extend_from_slice(extra);
        let out_root = run_sieve(&args);
        assert_eq!(
            out_root.status.code(),
            Some(0),
            "[{label}] Root should accept Nat.beq 0 0 = Nat.beq 1 1; stderr: {}",
            String::from_utf8_lossy(&out_root.stderr)
        );
        assert_eq!(
            count_certs(&cache),
            1,
            "[{label}] Nat.beq depending on unimported SibA.Bool MUST disable emit_all_dirty"
        );
        assert!(
            find_module_cert(&cache, "SibB").is_none(),
            "[{label}] SibB.cert MUST NEVER be emitted"
        );

        let out_sibb = run_sieve(&["--olean", "SibB", "--lean-path", lp, "--olean-cache", cd]);
        assert_eq!(
            out_sibb.status.code(),
            Some(1),
            "[{label}] standalone SibB MUST be REJECTED"
        );
    }
}

#[test]
fn olean_cache_round4_p1_1_upstream_extra_theorem_sorry_no_pollution() {
    let tmp = TempDir::new("cache-r4-p1-1");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");

    // 3-module chain:
    // - Base: `A := pfP`, `B := pfP2` (both sorry-free!)
    // - Mid (imports Base): re-declares `B := A` (distinct proof term -> ancestor `extra_theorem`,
    //   100% sorry-free standalone!)
    // - Top (imports Mid): re-declares `A := sorryAx` (distinct proof term -> ancestor `extra_theorem`
    //   directly introducing sorry, which transitively taints Mid's `B := A`!)
    let base = build_rich_olean(
        &[],
        &[
            ("P", false, None),
            ("pfP", false, Some("P")),
            ("pfP2", false, Some("P")),
            ("sorryAx", false, Some("P")),
        ],
        &[("A", "P", "pfP"), ("B", "P", "pfP2")],
    );
    let mid = build_rich_olean(&["Base"], &[], &[("B", "P", "A")]);
    let top = build_rich_olean(&["Mid"], &[], &[("A", "P", "sorryAx")]);

    write_module_bytes(&lib, "Base", "olean", &base);
    write_module_bytes(&lib, "Mid", "olean", &mid);
    write_module_bytes(&lib, "Top", "olean", &top);

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();

    // 1. Cold Top MUST report ["A", "B"] and MUST NOT emit a polluted Mid.cert or Base.cert!
    let out_top_cold = run_sieve(&[
        "--olean",
        "Top",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_top_cold.status.code(), Some(0));
    let top_cold_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_top_cold.stdout),
        "sorry_declarations",
    );
    assert!(
        top_cold_sorries.contains("\"A\"") && top_cold_sorries.contains("\"B\""),
        "cold Top must report both A and B, got: {top_cold_sorries}"
    );
    assert!(
        find_module_cert(&cache, "Mid").is_none(),
        "Mid.cert MUST NOT be emitted polluted with B!"
    );
    assert!(
        find_module_cert(&cache, "Base").is_none(),
        "Base.cert MUST NOT be emitted when upstream extra_theorem sorry is unattributable!"
    );

    // 2. Warm Case A Top hits 3/0 (0.000s) and preserves exact ["A", "B"]!
    let out_top_warm = run_sieve(&[
        "--olean",
        "Top",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_top_warm.status.code(), Some(0));
    let top_warm_err = String::from_utf8_lossy(&out_top_warm.stderr);
    assert!(
        top_warm_err.contains("olean_cache: hits=3 misses=0")
            && top_warm_err.contains("check_time=0.000s"),
        "expected Warm-100% Case A hit on Top, got:\n{top_warm_err}"
    );
    let top_warm_sorries = extract_json_str_array(
        &String::from_utf8_lossy(&out_top_warm.stdout),
        "sorry_declarations",
    );
    assert_eq!(
        top_warm_sorries, top_cold_sorries,
        "warm Top sorry_declarations must match cold exactly"
    );

    // 3. Standalone Mid MUST report `sorry_declarations: []` (100% unpolluted!) both cold and warm!
    let out_mid_cold = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_mid_cold.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_mid_cold.stdout),
            "sorry_declarations"
        ),
        "[]",
        "standalone Mid MUST be 100% sorry-free (unpolluted!)"
    );
    let out_mid_warm = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--json",
        "--stats",
    ]);
    assert_eq!(out_mid_warm.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_mid_warm.stdout),
            "sorry_declarations"
        ),
        "[]",
        "warm Mid MUST remain 100% sorry-free!"
    );

    // 4. Reverse order (pre-cached clean Mid, then dirty Top over cached Mid):
    //    Top MUST still report ["A", "B"] both cold and warm, while Mid stays []!
    let cache2 = tmp.path().join("cache_precached_mid");
    let cd2 = cache2.to_str().unwrap();
    let out_mid2 = run_sieve(&[
        "--olean",
        "Mid",
        "--lean-path",
        lp,
        "--olean-cache",
        cd2,
        "--json",
    ]);
    assert_eq!(out_mid2.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_mid2.stdout),
            "sorry_declarations"
        ),
        "[]"
    );
    let out_top2_cold = run_sieve(&[
        "--olean",
        "Top",
        "--lean-path",
        lp,
        "--olean-cache",
        cd2,
        "--json",
    ]);
    assert_eq!(out_top2_cold.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_top2_cold.stdout),
            "sorry_declarations"
        ),
        top_cold_sorries
    );
    let out_top2_warm = run_sieve(&[
        "--olean",
        "Top",
        "--lean-path",
        lp,
        "--olean-cache",
        cd2,
        "--json",
    ]);
    assert_eq!(out_top2_warm.status.code(), Some(0));
    assert_eq!(
        extract_json_str_array(
            &String::from_utf8_lossy(&out_top2_warm.stdout),
            "sorry_declarations"
        ),
        top_cold_sorries
    );
}

#[test]
fn olean_cache_v2_ignores_legacy_v1_and_receipt_retains_real_sha256() {
    let tmp = TempDir::new("cache-v2-receipt");
    let lib = tmp.path().join("lib");
    let cache = tmp.path().join("cache");
    let receipt_path = tmp.path().join("receipt.json");

    let mod_bytes = build_rich_olean(
        &[],
        &[("P", false, None), ("pfP", false, Some("P"))],
        &[("Thm", "P", "pfP")],
    );
    write_module_bytes(&lib, "DemoMod", "olean", &mod_bytes);

    // Seed a bogus legacy v1 cert directory to verify v2 completely ignores v1.
    let v1_dir = cache.join("v1").join("00");
    fs::create_dir_all(&v1_dir).unwrap();
    fs::write(v1_dir.join("legacy.cert"), b"SIEVE_OCERT_V1\0\0garbage").unwrap();

    let lp = lib.to_str().unwrap();
    let cd = cache.to_str().unwrap();
    let rp = receipt_path.to_str().unwrap();

    // Run with --olean-cache AND --receipt-out: must miss v1, write v2 cert with SIEVE_OCERT_V2
    // magic, AND record genuine FIPS 180-4 SHA-256 (NOT BLAKE3) in the receipt!
    let out = run_sieve(&[
        "--olean",
        "DemoMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--receipt-out",
        rp,
        "--stats",
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("olean_cache: hits=0 misses=1"),
        "legacy v1 certs must not be trusted under v2"
    );

    let v2_cert = find_module_cert(&cache, "DemoMod").expect("v2 cert written under v2/");
    let cert_bytes = fs::read(&v2_cert).unwrap();
    assert!(
        cert_bytes.starts_with(b"SIEVE_OCERT_V2\0\0"),
        "expected SIEVE_OCERT_V2 magic"
    );

    let expected_sha256 = sieve::receipt::sha256_hex(&mod_bytes);
    let receipt_text = fs::read_to_string(&receipt_path).unwrap();
    assert!(
        receipt_text.contains(&expected_sha256),
        "receipt must contain real SHA-256 {expected_sha256}, got:\n{receipt_text}"
    );

    // Warm hit on v2 cache without --receipt-out:
    let out_warm = run_sieve(&[
        "--olean",
        "DemoMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--stats",
    ]);
    assert_eq!(out_warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_warm.stderr).contains("olean_cache: hits=1 misses=0"));

    // Warm hit on v2 cache WITH --receipt-out must ALSO record genuine SHA-256!
    let warm_receipt = tmp.path().join("warm_v2_receipt.json");
    let out_warm_rc = run_sieve(&[
        "--olean",
        "DemoMod",
        "--lean-path",
        lp,
        "--olean-cache",
        cd,
        "--receipt-out",
        warm_receipt.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_warm_rc.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_warm_rc.stderr).contains("olean_cache: hits=1 misses=0"));
    assert!(fs::read_to_string(&warm_receipt)
        .unwrap()
        .contains(&expected_sha256));

    // Cold --lazy-proofs + --olean-cache + --receipt-out must also record real SHA-256 AND
    // write valid v2 BLAKE3 certs that warm-hit on the subsequent run.
    let lazy_cache = tmp.path().join("lazy_v2_cache");
    let lazy_receipt = tmp.path().join("lazy_receipt.json");
    let out_lazy = run_sieve(&[
        "--olean",
        "DemoMod",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        lazy_cache.to_str().unwrap(),
        "--receipt-out",
        lazy_receipt.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_lazy.status.code(), Some(0));
    assert!(fs::read_to_string(&lazy_receipt)
        .unwrap()
        .contains(&expected_sha256));
    let out_lazy_warm = run_sieve(&[
        "--olean",
        "DemoMod",
        "--lean-path",
        lp,
        "--lazy-proofs",
        "--olean-cache",
        lazy_cache.to_str().unwrap(),
        "--stats",
    ]);
    assert_eq!(out_lazy_warm.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&out_lazy_warm.stderr).contains("olean_cache: hits=1 misses=0"));
}
