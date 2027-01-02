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
    walk(&cache_dir.join("v1"), module_name)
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

    // 3. Direct check that `populate_plan_hashes_from_digests` fails closed on load_order or
    //    imports mismatch!
    use sieve::kernel::{CheckPolicy, KERNEL_FEATURE_PROFILE};
    use sieve::parse::olean_cache::{
        plan_cached_closure, populate_plan_hashes_from_digests, OleanCacheKeyConfig,
        OleanCacheStore,
    };
    use sieve::parse::olean_loader::{LoadOptions, LoadedInputDigest, OleanSearchPath};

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
    let digests = vec![
        LoadedInputDigest {
            module: "ModA".to_string(),
            kind: "olean",
            ext: "olean",
            bytes: mod_a.len() as u64,
            sha256: sieve::receipt::sha256_hex(&mod_a),
        },
        LoadedInputDigest {
            module: "ModB".to_string(),
            kind: "olean",
            ext: "olean",
            bytes: mod_b.len() as u64,
            sha256: sieve::receipt::sha256_hex(&mod_b),
        },
    ];
    // Wrong load_order -> fails closed (false).
    assert!(!populate_plan_hashes_from_digests(
        &mut plan,
        &digests,
        &["ModB".to_string(), "ModA".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
    // Wrong direct imports -> fails closed (false).
    assert!(!populate_plan_hashes_from_digests(
        &mut plan,
        &digests,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec![]],
    ));
    // Exact match -> succeeds (true).
    assert!(populate_plan_hashes_from_digests(
        &mut plan,
        &digests,
        &["ModA".to_string(), "ModB".to_string()],
        &[vec![], vec!["ModA".to_string()]],
    ));
}

#[test]
fn olean_cache_p0_4_verify_caches_declines_on_warm_cache_and_profile_folded() {
    use sieve::kernel::{KERNEL_FEATURE_PROFILE, VERIFY_CACHES_COMPILED};
    use sieve::parse::olean_cache::cache_binary_fingerprint_sha256;

    assert!(KERNEL_FEATURE_PROFILE.contains("minimal-tcb="));
    assert!(KERNEL_FEATURE_PROFILE.contains("accel-vm="));
    assert!(KERNEL_FEATURE_PROFILE.contains("verify-caches="));
    let fp = cache_binary_fingerprint_sha256().expect("binary fingerprint available");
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

    // 3. 1-DirtyLeaf (delete Root.cert): hits=3 misses=1, subset check runs ONLY `root_thm`!
    fs::remove_file(find_module_cert(&cache, "Root").expect("Root cert")).unwrap();
    let out_dirty = run_sieve(&[
        "--olean",
        "Root",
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
        dirty_err.contains("olean_cache: hits=3 misses=1"),
        "expected 3/1 hit on 1-DirtyLeaf, got:\n{dirty_err}"
    );
    assert!(
        dirty_json.contains("\"safe_checked\": 1"),
        "expected subset check safe_checked==1 (root_thm only), got:\n{dirty_json}"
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
