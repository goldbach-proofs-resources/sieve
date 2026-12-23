//! Binary integration tests for `--kproof` and `--allowed-axioms` CLI modes.

#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::path::Path;
use std::process::{Command, Output, Stdio};

use common::cli::parse_first_run;
use common::json::{JsonParser, JsonVal};
use common::kproof::{put_var_u64, KProofBuilder};
use common::olean::{write_olean, write_olean_axioms, OleanBuilder};
use common::temp_dir::TempDir;

const BIN: &str = env!("CARGO_BIN_EXE_fast-lean-kernel");

fn run_bin(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    common::cli::run_bin(BIN, args, stdin_bytes)
}

// -----------------------------------------------------------------------------
// Synthetic fixture builders
// -----------------------------------------------------------------------------

fn build_propext_id_kproof() -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["Test", "GoldbachProp"]);
    let n_ax = b.name_path(&["propext"]);
    let n_x = b.name_path(&["x"]);
    let n_id = b.name_path(&["Test", "GoldbachProp", "id_prop"]);
    let n_thm = b.name_path(&["Test", "GoldbachProp", "main_thm"]);

    let e_b0 = b.expr_bvar(0);
    let e_prop = b.expr_sort(0);
    let e_ax = b.expr_const(n_ax, &[]);
    let e_imp = b.expr_forall(n_x, e_ax, e_ax, 0);
    let e_lam = b.expr_lam(n_x, e_ax, e_b0, 0);
    let e_id = b.expr_const(n_id, &[]);
    let e_app = b.expr_app(e_id, e_b0);
    let e_proof = b.expr_lam(n_x, e_ax, e_app, 0);

    b.decl_axiom(n_ax, &[], e_prop, false);
    b.decl_defn_abbrev(n_id, &[], e_imp, e_lam);
    b.decl_thm(n_thm, &[], e_imp, e_proof, &[n_thm]);
    b.finish(n_mod, &[n_ax, n_id, n_thm])
}

fn build_axiom_free_kproof() -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["PureMod"]);
    let n_p = b.name_path(&["P"]);
    let n_h = b.name_path(&["h"]);
    let n_id = b.name_path(&["PureMod", "id_poly"]);
    let n_thm = b.name_path(&["PureMod", "main_thm"]);

    let e_b0 = b.expr_bvar(0);
    let e_b1 = b.expr_bvar(1);
    let e_prop = b.expr_sort(0);
    // ∀ (P : Prop), P → P
    let e_inner_pi = b.expr_forall(n_h, e_b0, e_b1, 0);
    let e_ty = b.expr_forall(n_p, e_prop, e_inner_pi, 0);
    // λ (P : Prop) (h : P), h
    let e_inner_lam = b.expr_lam(n_h, e_b0, e_b0, 0);
    let e_val = b.expr_lam(n_p, e_prop, e_inner_lam, 0);
    // λ (P : Prop) (h : P), id_poly P h
    let e_id = b.expr_const(n_id, &[]);
    let e_app1 = b.expr_app(e_id, e_b1);
    let e_app2 = b.expr_app(e_app1, e_b0);
    let e_thm_inner_lam = b.expr_lam(n_h, e_b0, e_app2, 0);
    let e_thm_val = b.expr_lam(n_p, e_prop, e_thm_inner_lam, 0);

    b.decl_defn_abbrev(n_id, &[], e_ty, e_val);
    b.decl_thm(n_thm, &[], e_ty, e_thm_val, &[n_thm]);
    b.finish(n_mod, &[n_id, n_thm])
}

fn build_disallowed_axioms_kproof() -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["Cheating", "Mod"]);
    let n_propext = b.name_path(&["propext"]);
    let n_sorry = b.name_path(&["sorryAx"]);
    let n_evil = b.name_path(&["Evil", "axiom"]);
    let n_x = b.name_path(&["x"]);
    let n_thm = b.name_path(&["Cheating", "Mod", "thm"]);

    let e_b0 = b.expr_bvar(0);
    let e_prop = b.expr_sort(0);
    let e_evil = b.expr_const(n_evil, &[]);
    let e_ty = b.expr_forall(n_x, e_evil, e_evil, 0);
    let e_val = b.expr_lam(n_x, e_evil, e_b0, 0);

    b.decl_axiom(n_propext, &[], e_prop, false);
    b.decl_axiom(n_sorry, &[], e_prop, false);
    b.decl_axiom(n_evil, &[], e_prop, false);
    b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
    b.finish(n_mod, &[n_thm])
}

fn build_overlay_pair() -> (Vec<u8>, Vec<u8>) {
    let mut b1 = KProofBuilder::new();
    let n_mod1 = b1.name_path(&["BaseMod"]);
    let n_p = b1.name_path(&["Base", "P"]);
    let n_x = b1.name_path(&["x"]);
    let n_id = b1.name_path(&["Base", "id"]);
    let e_b0 = b1.expr_bvar(0);
    let e_prop = b1.expr_sort(0);
    let e_p = b1.expr_const(n_p, &[]);
    let e_ty = b1.expr_forall(n_x, e_p, e_p, 0);
    let e_lam = b1.expr_lam(n_x, e_p, e_b0, 0);
    b1.decl_axiom(n_p, &[], e_prop, false);
    b1.decl_defn_abbrev(n_id, &[], e_ty, e_lam);
    let base_bytes = b1.finish(n_mod1, &[n_p, n_id]);

    let mut b2 = KProofBuilder::new();
    let n_mod2 = b2.name_path(&["LeafMod"]);
    let n_p2 = b2.name_path(&["Base", "P"]);
    let n_id2 = b2.name_path(&["Base", "id"]);
    let n_x2 = b2.name_path(&["x"]);
    let n_thm2 = b2.name_path(&["Leaf", "thm"]);
    let e_b0_2 = b2.expr_bvar(0);
    let e_p2 = b2.expr_const(n_p2, &[]);
    let e_ty2 = b2.expr_forall(n_x2, e_p2, e_p2, 0);
    let e_id2 = b2.expr_const(n_id2, &[]);
    let e_app2 = b2.expr_app(e_id2, e_b0_2);
    let e_val2 = b2.expr_lam(n_x2, e_p2, e_app2, 0);
    b2.decl_thm(n_thm2, &[], e_ty2, e_val2, &[n_thm2]);
    let leaf_bytes = b2.finish(n_mod2, &[n_thm2]);

    (base_bytes, leaf_bytes)
}

// -----------------------------------------------------------------------------
// Integration tests
// -----------------------------------------------------------------------------

#[test]
fn help_documents_kproof_and_allowed_axioms() {
    for flag in ["--help", "-h"] {
        let out = run_bin(&[flag], None);
        assert_eq!(out.status.code(), Some(0), "flag={flag}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("--kproof"), "stdout={stdout}");
        assert!(stdout.contains("--allowed-axioms"), "stdout={stdout}");
        assert!(stdout.contains("--check-axioms-of"), "stdout={stdout}");
    }
}

#[test]
fn valid_kproof_with_propext_and_id_thm_passes_and_emits_json() {
    let dir = TempDir::new("valid-kproof");
    let kp = dir.write_file("propext_id.kproof", &build_propext_id_kproof());
    let kp_str = kp.to_str().unwrap();

    let out = run_bin(&["--kproof", kp_str, "--stats", "--json"], None);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("mode=kproof"), "stderr={stderr}");
    assert!(stderr.contains("kproof: files=1"), "stderr={stderr}");

    let (_root, run) = parse_first_run(&out);
    assert_eq!(run.get("mode").and_then(JsonVal::as_str), Some("kproof"));
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("accepted")
    );
    assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(0.0));
    assert_eq!(
        run.get("policy").and_then(JsonVal::as_str),
        Some("strict_arena")
    );
    assert_eq!(
        run.get("module").and_then(JsonVal::as_str),
        Some("Test.GoldbachProp")
    );
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(3.0));
    assert_eq!(run.get("decls").and_then(JsonVal::as_f64), Some(3.0));
    assert_eq!(
        run.get("modules_loaded").and_then(JsonVal::as_f64),
        Some(1.0)
    );
    assert_eq!(
        run.get("kproof_files").and_then(JsonVal::as_str_vec),
        Some(vec![kp_str])
    );
    assert_eq!(
        run.get("kproof_modules").and_then(JsonVal::as_str_vec),
        Some(vec!["Test.GoldbachProp"])
    );
    assert!(
        run.get("kproof_parse_ms")
            .and_then(JsonVal::as_f64)
            .unwrap()
            >= 0.0
    );
    assert!(run.get("elapsed_ms").and_then(JsonVal::as_f64).unwrap() >= 0.0);
    assert!(run.get("allowed_axioms").is_none());
    assert!(run.get("disallowed_axioms").is_none());
}

#[test]
fn allowed_axioms_whitelist_accepts_permitted_axioms_and_repeatable_flags() {
    let dir = TempDir::new("allow-ok");
    let kp = dir.write_file("propext_id.kproof", &build_propext_id_kproof());
    let kp_flag = format!("--kproof={}", kp.display());

    let out = run_bin(
        &[
            &kp_flag,
            "--allowed-axioms",
            "propext,Classical.choice,Quot.sound",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (_root, run) = parse_first_run(&out);
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("accepted")
    );
    assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(0.0));
    assert_eq!(
        run.get("allowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext", "Classical.choice", "Quot.sound"])
    );
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    // Repeatable `--allowed-axioms` + `--allowed-axioms=...` with whitespace trimming and dedup.
    let rep = run_bin(
        &[
            "--kproof",
            kp.to_str().unwrap(),
            "--allowed-axioms",
            "Classical.choice",
            "--allowed-axioms= propext , Quot.sound , propext ",
            "--json",
        ],
        None,
    );
    assert_eq!(rep.status.code(), Some(0));
    let (_root2, run2) = parse_first_run(&rep);
    assert_eq!(
        run2.get("allowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Classical.choice", "propext", "Quot.sound"])
    );
    assert_eq!(
        run2.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
}

#[test]
fn disallowed_axiom_sorry_or_evil_is_rejected_with_diagnostic_and_json() {
    let dir = TempDir::new("disallow");
    let kp = dir.write_file("cheating.kproof", &build_disallowed_axioms_kproof());
    let kp_str = kp.to_str().unwrap();

    let out = run_bin(
        &[
            "--kproof",
            kp_str,
            "--allowed-axioms",
            "propext,Classical.choice,Quot.sound",
            "--json",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("REJECTED:"), "stderr={stderr}");
    assert!(stderr.contains("Evil.axiom"), "stderr={stderr}");
    assert!(stderr.contains("sorryAx"), "stderr={stderr}");

    let (_root, run) = parse_first_run(&out);
    assert_eq!(run.get("mode").and_then(JsonVal::as_str), Some("kproof"));
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(1.0));
    assert_eq!(
        run.get("allowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext", "Classical.choice", "Quot.sound"])
    );
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.axiom", "sorryAx"])
    );
    let err = run.get("error").and_then(JsonVal::as_str).unwrap();
    assert!(err.contains("Evil.axiom"), "err={err}");
    assert!(err.contains("sorryAx"), "err={err}");
}

#[test]
fn empty_allowed_axioms_rejects_axiom_file_and_accepts_axiom_free_file() {
    let dir = TempDir::new("empty-allow");
    let with_ax = dir.write_file("with_ax.kproof", &build_propext_id_kproof());
    let pure = dir.write_file("pure.kproof", &build_axiom_free_kproof());

    for flag_pair in [vec!["--allowed-axioms="], vec!["--allowed-axioms", ""]] {
        let mut args_rej = vec!["--kproof", with_ax.to_str().unwrap(), "--json"];
        args_rej.extend(flag_pair.iter().copied());
        let rej = run_bin(&args_rej, None);
        assert_eq!(rej.status.code(), Some(1), "args={args_rej:?}");
        let (_root, run_rej) = parse_first_run(&rej);
        assert_eq!(
            run_rej.get("outcome").and_then(JsonVal::as_str),
            Some("rejected")
        );
        assert_eq!(
            run_rej.get("allowed_axioms").and_then(JsonVal::as_str_vec),
            Some(vec![])
        );
        assert_eq!(
            run_rej
                .get("disallowed_axioms")
                .and_then(JsonVal::as_str_vec),
            Some(vec!["propext"])
        );

        let mut args_ok = vec!["--kproof", pure.to_str().unwrap(), "--json"];
        args_ok.extend(flag_pair.iter().copied());
        let ok = run_bin(&args_ok, None);
        assert_eq!(
            ok.status.code(),
            Some(0),
            "args={args_ok:?} stderr={}",
            String::from_utf8_lossy(&ok.stderr)
        );
        let (_root2, run_ok) = parse_first_run(&ok);
        assert_eq!(
            run_ok.get("outcome").and_then(JsonVal::as_str),
            Some("accepted")
        );
        assert_eq!(
            run_ok.get("allowed_axioms").and_then(JsonVal::as_str_vec),
            Some(vec![])
        );
        assert_eq!(
            run_ok
                .get("disallowed_axioms")
                .and_then(JsonVal::as_str_vec),
            Some(vec![])
        );
    }
}

#[test]
fn multiple_kproof_overlays_base_plus_incremental_theorem_passes() {
    let dir = TempDir::new("overlay");
    let (base_bytes, leaf_bytes) = build_overlay_pair();
    let base = dir.write_file("base.kproof", &base_bytes);
    let leaf = dir.write_file("leaf.kproof", &leaf_bytes);
    let base_s = base.to_str().unwrap();
    let leaf_s = leaf.to_str().unwrap();

    let out = run_bin(
        &[
            "--kproof",
            base_s,
            "--kproof",
            leaf_s,
            "--allowed-axioms",
            "Base.P",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (_root, run) = parse_first_run(&out);
    assert_eq!(run.get("mode").and_then(JsonVal::as_str), Some("kproof"));
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(3.0));
    assert_eq!(run.get("decls").and_then(JsonVal::as_f64), Some(3.0));
    assert_eq!(
        run.get("modules_loaded").and_then(JsonVal::as_f64),
        Some(2.0)
    );
    assert_eq!(
        run.get("kproof_files").and_then(JsonVal::as_str_vec),
        Some(vec![base_s, leaf_s])
    );
    assert_eq!(
        run.get("kproof_modules").and_then(JsonVal::as_str_vec),
        Some(vec!["BaseMod", "LeafMod"])
    );
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    // Reverse file order also verifies cleanly thanks to `topo_sort_olean_arena`.
    let rev = run_bin(
        &[
            "--kproof",
            leaf_s,
            "--kproof",
            base_s,
            "--allowed-axioms",
            "Base.P",
        ],
        None,
    );
    assert_eq!(rev.status.code(), Some(0));
}

#[test]
fn kproof_theorem_reexports_reconcile_and_keep_axiom_roots() {
    let dir = TempDir::new("theorem-reexports");
    let mut base = KProofBuilder::new();
    let base_mod = base.name_path(&["Base"]);
    let p = base.name_path(&["P"]);
    let witness = base.name_path(&["witness"]);
    let prop = base.expr_sort(0);
    let p_ty = base.expr_const(p, &[]);
    base.decl_axiom(p, &[], prop, false);
    base.decl_axiom(witness, &[], p_ty, false);
    let base_path = dir.write_file("base.kproof", &base.finish(base_mod, &[]));

    let mut leaf = KProofBuilder::new();
    let leaf_mod = leaf.name_path(&["Leaf"]);
    let shared = leaf.name_path(&["shared"]);
    let p = leaf.name_path(&["P"]);
    let witness = leaf.name_path(&["witness"]);
    let ty = leaf.expr_const(p, &[]);
    let val = leaf.expr_const(witness, &[]);
    leaf.decl_thm(shared, &[], ty, val, &[shared]);
    let leaf_path = dir.write_file("leaf.kproof", &leaf.finish(leaf_mod, &[]));
    let leaf_path = leaf_path.to_str().unwrap();
    let multi = run_bin(
        &[
            "--kproof",
            base_path.to_str().unwrap(),
            "--kproof",
            leaf_path,
            "--kproof",
            leaf_path,
            "--json",
        ],
        None,
    );
    assert_eq!(multi.status.code(), Some(0), "{multi:?}");
    let (_, run) = parse_first_run(&multi);
    assert_eq!(run.get("decls").and_then(JsonVal::as_f64), Some(3.0));

    dir.write_file(
        "Base.olean",
        &OleanBuilder::build_axioms_module(
            &[],
            [("P", None), ("witness", Some("P")), ("shared", Some("P"))],
        ),
    );
    let combo = run_bin(
        &[
            "--olean",
            "Base",
            "--lean-path",
            dir.path().to_str().unwrap(),
            "--kproof",
            leaf_path,
            "--kproof",
            leaf_path,
            "--allowed-axioms",
            "P",
            "--json",
        ],
        None,
    );
    assert_eq!(combo.status.code(), Some(1), "{combo:?}");
    let (_, run) = parse_first_run(&combo);
    assert_eq!(
        run.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(1.0)
    );
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["witness"])
    );
}

#[test]
fn olean_base_plus_kproof_combo_verifies_and_enforces_allowed_axioms() {
    let dir = TempDir::new("olean-plus-kproof");
    let lean_root = dir.path().join("lib");
    write_olean(&lean_root, "BaseOlean", &[], "BaseOlean.ax");

    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["LeafKProof"]);
    let n_ax = b.name_path(&["BaseOlean", "ax"]);
    let n_x = b.name_path(&["x"]);
    let n_thm = b.name_path(&["LeafKProof", "thm"]);
    let e_b0 = b.expr_bvar(0);
    let e_ax = b.expr_const(n_ax, &[]);
    let e_ty = b.expr_forall(n_x, e_ax, e_ax, 0);
    let e_val = b.expr_lam(n_x, e_ax, e_b0, 0);
    b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
    let leaf = dir.write_file("leaf.kproof", &b.finish(n_mod, &[n_thm]));

    let lean_root_s = lean_root.to_str().unwrap();
    let leaf_s = leaf.to_str().unwrap();

    // Default policy when combining `--olean` + `--kproof` is `olean_library`.
    let ok = run_bin(
        &[
            "--olean",
            "BaseOlean",
            "--lean-path",
            lean_root_s,
            "--kproof",
            leaf_s,
            "--json",
        ],
        None,
    );
    assert_eq!(
        ok.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let (_root, run) = parse_first_run(&ok);
    assert_eq!(
        run.get("mode").and_then(JsonVal::as_str),
        Some("olean+kproof")
    );
    assert_eq!(
        run.get("policy").and_then(JsonVal::as_str),
        Some("olean_library")
    );
    assert_eq!(
        run.get("modules").and_then(JsonVal::as_str_vec),
        Some(vec!["BaseOlean"])
    );
    assert_eq!(
        run.get("kproof_modules").and_then(JsonVal::as_str_vec),
        Some(vec!["LeafKProof"])
    );
    assert_eq!(
        run.get("modules_loaded").and_then(JsonVal::as_f64),
        Some(2.0)
    );
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(2.0));
    assert_eq!(run.get("decls").and_then(JsonVal::as_f64), Some(2.0));

    // `--strict-arena` overrides default policy cleanly.
    let strict = run_bin(
        &[
            "--olean",
            "BaseOlean",
            "--lean-path",
            lean_root_s,
            "--kproof",
            leaf_s,
            "--strict-arena",
            "--json",
        ],
        None,
    );
    assert_eq!(strict.status.code(), Some(0));
    let (_root_s, run_s) = parse_first_run(&strict);
    assert_eq!(
        run_s.get("policy").and_then(JsonVal::as_str),
        Some("strict_arena")
    );

    // `--allowed-axioms` audits `BaseOlean.ax` inside the combined arena.
    let rej = run_bin(
        &[
            "--olean",
            "BaseOlean",
            "--lean-path",
            lean_root_s,
            "--kproof",
            leaf_s,
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(rej.status.code(), Some(1));
    let (_root_r, run_r) = parse_first_run(&rej);
    assert_eq!(
        run_r.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(
        run_r.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["BaseOlean.ax"])
    );

    let pass = run_bin(
        &[
            "--olean",
            "BaseOlean",
            "--lean-path",
            lean_root_s,
            "--kproof",
            leaf_s,
            "--allowed-axioms",
            "BaseOlean.ax",
        ],
        None,
    );
    assert_eq!(pass.status.code(), Some(0));
}

#[test]
fn malformed_magic_truncated_and_missing_kproof_fail_cleanly_without_panic() {
    let dir = TempDir::new("malformed");
    let bad_magic = dir.write_file("bad_magic.kproof", b"NOPE\x01\x01\x01\x00");
    let valid = build_propext_id_kproof();
    let truncated = dir.write_file("truncated.kproof", &valid[..valid.len() / 2]);
    let missing = dir.path().join("missing.kproof");

    for path in [&bad_magic, &truncated] {
        let p = path.to_str().unwrap();
        let out = run_bin(&["--kproof", p, "--json"], None);
        assert_eq!(out.status.code(), Some(1), "path={p}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("REJECTED:"), "path={p} stderr={stderr}");
        assert!(!stderr.contains("panicked"), "path={p} stderr={stderr}");

        let (_root, run) = parse_first_run(&out);
        assert_eq!(run.get("mode").and_then(JsonVal::as_str), Some("kproof"));
        assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(false));
        assert_eq!(
            run.get("outcome").and_then(JsonVal::as_str),
            Some("rejected")
        );
        assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(1.0));
        assert!(!run
            .get("error")
            .and_then(JsonVal::as_str)
            .unwrap()
            .is_empty());
    }

    // Missing `.kproof` (`kproof_io`) harmonizes with NDJSON & daemon I/O error exit code `2`.
    let missing_p = missing.to_str().unwrap();
    let missing_out = run_bin(&["--kproof", missing_p, "--json"], None);
    assert_eq!(missing_out.status.code(), Some(2), "path={missing_p}");
    let missing_stderr = String::from_utf8_lossy(&missing_out.stderr);
    assert!(
        missing_stderr.contains("DECLINED:"),
        "path={missing_p} stderr={missing_stderr}"
    );
    assert!(
        !missing_stderr.contains("panicked"),
        "path={missing_p} stderr={missing_stderr}"
    );
    let (_root_m, run_m) = parse_first_run(&missing_out);
    assert_eq!(run_m.get("mode").and_then(JsonVal::as_str), Some("kproof"));
    assert_eq!(run_m.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        run_m.get("outcome").and_then(JsonVal::as_str),
        Some("declined")
    );
    assert_eq!(run_m.get("exit_code").and_then(JsonVal::as_f64), Some(2.0));
    assert!(!run_m
        .get("error")
        .and_then(JsonVal::as_str)
        .unwrap()
        .is_empty());
}

#[test]
fn cli_conflict_and_bad_flag_errors_exit_two() {
    let dir = TempDir::new("conflicts");
    let kp = dir.write_file("ok.kproof", &build_propext_id_kproof());
    let ndjson = dir.write_file(
        "ok.ndjson",
        br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"P"}}
{"ie":0,"sort":0}
{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}
"#,
    );

    let kp_s = kp.to_str().unwrap();
    let ndjson_s = ndjson.to_str().unwrap();

    for bad_args in [
        vec!["--kproof", kp_s, ndjson_s],
        vec![ndjson_s, "--kproof", kp_s],
        vec!["--olean", "Init.Core", "--kproof", kp_s, ndjson_s],
        vec!["--kproof"],
        vec!["--allowed-axioms"],
        vec!["--check-axioms-of"],
    ] {
        let out = run_bin(&bad_args, None);
        assert_eq!(out.status.code(), Some(2), "args={bad_args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("error:"),
            "args={bad_args:?} stderr={stderr}"
        );
        assert!(
            !stderr.contains("panicked"),
            "args={bad_args:?} stderr={stderr}"
        );
    }
}

#[test]
fn allowed_axioms_works_in_ndjson_and_olean_modes_too() {
    let dir = TempDir::new("ndjson-olean-audit");
    let ndjson = dir.write_file(
        "ax.ndjson",
        br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"myProp"}}
{"ie":0,"sort":0}
{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}
"#,
    );
    let ndjson_s = ndjson.to_str().unwrap();

    // Without --allowed-axioms, existing NDJSON behavior passes.
    assert_eq!(run_bin(&[ndjson_s], None).status.code(), Some(0));

    // With --allowed-axioms excluding `myProp`, NDJSON rejects cleanly.
    let nd_rej = run_bin(&[ndjson_s, "--allowed-axioms", "propext", "--json"], None);
    assert_eq!(nd_rej.status.code(), Some(1));
    let (_root, run_nd) = parse_first_run(&nd_rej);
    assert_eq!(run_nd.get("mode").and_then(JsonVal::as_str), Some("ndjson"));
    assert_eq!(
        run_nd
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["myProp"])
    );

    // Matching whitelist accepts via stdin as well.
    let nd_ok = run_bin(
        &["--allowed-axioms", "myProp", "--json"],
        Some(fs::read(&ndjson).unwrap().as_slice()),
    );
    assert_eq!(nd_ok.status.code(), Some(0));

    // Olean mode with `--allowed-axioms`.
    let lean_root = dir.path().join("lib");
    write_olean(&lean_root, "ModA", &[], "ModA.ax");
    let olean_rej = run_bin(
        &[
            "--olean",
            "ModA",
            "--lean-path",
            lean_root.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(olean_rej.status.code(), Some(1));
    let (_root_o, run_o) = parse_first_run(&olean_rej);
    assert_eq!(run_o.get("mode").and_then(JsonVal::as_str), Some("olean"));
    assert_eq!(
        run_o.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["ModA.ax"])
    );
}

#[test]
fn kproof_default_policy_is_strict_arena_unless_allow_unsafe() {
    let dir = TempDir::new("policy-default");
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["TrustMod"]);
    let n_trust = b.name_path(&["Lean", "trustCompiler"]);
    let e_prop = b.expr_sort(0);
    b.decl_axiom(n_trust, &[], e_prop, false);
    let kp = dir.write_file("trust.kproof", &b.finish(n_mod, &[n_trust]));
    let kp_s = kp.to_str().unwrap();

    // Default `--kproof` uses `strict_arena`, declining `Lean.trustCompiler` with exit 2.
    let strict = run_bin(&["--kproof", kp_s, "--json"], None);
    assert_eq!(strict.status.code(), Some(2));
    let (_root1, run1) = parse_first_run(&strict);
    assert_eq!(
        run1.get("policy").and_then(JsonVal::as_str),
        Some("strict_arena")
    );
    assert_eq!(
        run1.get("outcome").and_then(JsonVal::as_str),
        Some("declined")
    );
    assert_eq!(run1.get("exit_code").and_then(JsonVal::as_f64), Some(2.0));

    // Even under `--allow-unsafe`, standalone `--kproof` enforces the compiler-axiom gate
    // (`Lean.trustCompiler` is still declined with exit 2, matching `--olean --kproof` and daemon).
    let trust_allow = run_bin(&["--kproof", kp_s, "--allow-unsafe", "--json"], None);
    assert_eq!(trust_allow.status.code(), Some(2));
    let (_root_ta, run_ta) = parse_first_run(&trust_allow);
    assert_eq!(
        run_ta.get("policy").and_then(JsonVal::as_str),
        Some("olean_library")
    );
    assert_eq!(
        run_ta.get("outcome").and_then(JsonVal::as_str),
        Some("declined")
    );

    // For a regular `unsafe` axiom (non-compiler-trust), default `strict_arena` rejects (exit 1),
    // while `--allow-unsafe` switches to `olean_library` and accepts unless disallowed by `--allowed-axioms`.
    let mut bu = KProofBuilder::new();
    let u_mod = bu.name_path(&["UnsafeMod"]);
    let u_ax = bu.name_path(&["UnsafeAx"]);
    let u_prop = bu.expr_sort(0);
    bu.decl_axiom(u_ax, &[], u_prop, true);
    let ukp = dir.write_file("unsafe.kproof", &bu.finish(u_mod, &[u_ax]));
    let ukp_s = ukp.to_str().unwrap();

    let strict_u = run_bin(&["--kproof", ukp_s, "--json"], None);
    assert_eq!(strict_u.status.code(), Some(1));

    let allow = run_bin(&["--kproof", ukp_s, "--allow-unsafe", "--json"], None);
    assert_eq!(allow.status.code(), Some(0));
    let (_root2, run2) = parse_first_run(&allow);
    assert_eq!(
        run2.get("policy").and_then(JsonVal::as_str),
        Some("olean_library")
    );

    let rej = run_bin(
        &[
            "--kproof",
            ukp_s,
            "--allow-unsafe",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(rej.status.code(), Some(1));
    let (_root3, run3) = parse_first_run(&rej);
    assert_eq!(
        run3.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["UnsafeAx"])
    );
}

#[test]
fn olean_plus_kproof_ignores_unused_base_sorry_and_audits_used_propext() {
    let dir = TempDir::new("olean-unused-sorry");
    let lean_root = dir.path().join("lib");
    write_olean_axioms(
        &lean_root,
        "FakePrelude",
        &[],
        &["propext", "sorryAx", "lcAny"],
    );

    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["TargetMod"]);
    let n_propext = b.name_path(&["propext"]);
    let n_x = b.name_path(&["x"]);
    let n_thm = b.name_path(&["Target", "clean_thm"]);
    let e_b0 = b.expr_bvar(0);
    let e_propext = b.expr_const(n_propext, &[]);
    let e_ty = b.expr_forall(n_x, e_propext, e_propext, 0);
    let e_val = b.expr_lam(n_x, e_propext, e_b0, 0);
    b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
    let target = dir.write_file("target.kproof", &b.finish(n_mod, &[n_thm]));

    let out = run_bin(
        &[
            "--olean",
            "FakePrelude",
            "--lean-path",
            lean_root.to_str().unwrap(),
            "--kproof",
            target.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--stats",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("used=[propext]"), "stderr={stderr}");

    let (_root, run) = parse_first_run(&out);
    assert_eq!(
        run.get("mode").and_then(JsonVal::as_str),
        Some("olean+kproof")
    );
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        run.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
    assert_eq!(
        run.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(1.0)
    );
}

#[test]
fn olean_plus_kproof_catches_two_hop_transitive_sorry_dependency() {
    let dir = TempDir::new("olean-transitive-sorry");
    let lean_root = dir.path().join("lib");
    write_olean_axioms(
        &lean_root,
        "FakePrelude",
        &[],
        &["propext", "sorryAx", "lcAny"],
    );

    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["TransitiveSorry"]);
    let n_propext = b.name_path(&["propext"]);
    let n_sorry = b.name_path(&["sorryAx"]);
    let n_x = b.name_path(&["x"]);
    let n_y = b.name_path(&["y"]);
    let n_helper1 = b.name_path(&["Target", "helper1"]);
    let n_helper2 = b.name_path(&["Target", "helper2"]);
    let n_main = b.name_path(&["Target", "main_thm"]);

    let e_b0 = b.expr_bvar(0);
    let e_propext = b.expr_const(n_propext, &[]);
    let e_sorry = b.expr_const(n_sorry, &[]);

    // def Target.helper1 : sorryAx → sorryAx := λ x, x
    let e_h1_ty = b.expr_forall(n_x, e_sorry, e_sorry, 0);
    let e_h1_val = b.expr_lam(n_x, e_sorry, e_b0, 0);
    b.decl_defn_abbrev(n_helper1, &[], e_h1_ty, e_h1_val);

    // def Target.helper2 : sorryAx → sorryAx := λ x, Target.helper1 x
    let e_h1_const = b.expr_const(n_helper1, &[]);
    let e_h1_app = b.expr_app(e_h1_const, e_b0);
    let e_h2_val = b.expr_lam(n_x, e_sorry, e_h1_app, 0);
    b.decl_defn_abbrev(n_helper2, &[], e_h1_ty, e_h2_val);

    // thm Target.main_thm : ∀ (_ : propext) (y : sorryAx), sorryAx := λ _ y, Target.helper2 y
    let e_h2_const = b.expr_const(n_helper2, &[]);
    let e_h2_app = b.expr_app(e_h2_const, e_b0);
    let e_main_inner_ty = b.expr_forall(n_y, e_sorry, e_sorry, 0);
    let e_main_ty = b.expr_forall(n_x, e_propext, e_main_inner_ty, 0);
    let e_main_inner_lam = b.expr_lam(n_y, e_sorry, e_h2_app, 0);
    let e_main_val = b.expr_lam(n_x, e_propext, e_main_inner_lam, 0);
    b.decl_thm(n_main, &[], e_main_ty, e_main_val, &[n_main]);

    let target = dir.write_file("transitive.kproof", &b.finish(n_mod, &[n_main]));

    let out = run_bin(
        &[
            "--olean",
            "FakePrelude",
            "--lean-path",
            lean_root.to_str().unwrap(),
            "--kproof",
            target.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(1));
    let (_root, run) = parse_first_run(&out);
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(
        run.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext", "sorryAx"])
    );
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
    assert_eq!(
        run.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(3.0)
    );

    // Auditing only Target.main_thm still finds `sorryAx` via helper2 -> helper1 -> sorryAx.
    let targeted = run_bin(
        &[
            "--olean",
            "FakePrelude",
            "--lean-path",
            lean_root.to_str().unwrap(),
            "--kproof",
            target.to_str().unwrap(),
            "--check-axioms-of",
            "Target.main_thm",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(targeted.status.code(), Some(1));
    let (_root_t, run_t) = parse_first_run(&targeted);
    assert_eq!(
        run_t.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext", "sorryAx"])
    );
    assert_eq!(
        run_t.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
    assert_eq!(
        run_t.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(1.0)
    );
}

#[test]
fn check_axioms_of_isolates_single_theorem_from_dirty_sibling() {
    let dir = TempDir::new("check-axioms-of");
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["MixedMod"]);
    let n_propext = b.name_path(&["propext"]);
    let n_evil = b.name_path(&["Evil", "axiom"]);
    let n_x = b.name_path(&["x"]);
    let n_clean_helper = b.name_path(&["MixedMod", "clean_helper"]);
    let n_clean_thm = b.name_path(&["MixedMod", "clean_thm"]);
    let n_dirty_thm = b.name_path(&["MixedMod", "dirty_thm"]);

    let e_b0 = b.expr_bvar(0);
    let e_prop = b.expr_sort(0);
    let e_propext = b.expr_const(n_propext, &[]);
    let e_evil = b.expr_const(n_evil, &[]);

    let e_clean_ty = b.expr_forall(n_x, e_propext, e_propext, 0);
    let e_clean_lam = b.expr_lam(n_x, e_propext, e_b0, 0);
    let e_clean_helper = b.expr_const(n_clean_helper, &[]);
    let e_clean_app = b.expr_app(e_clean_helper, e_b0);
    let e_clean_proof = b.expr_lam(n_x, e_propext, e_clean_app, 0);

    let e_dirty_ty = b.expr_forall(n_x, e_evil, e_evil, 0);
    let e_dirty_val = b.expr_lam(n_x, e_evil, e_b0, 0);

    b.decl_axiom(n_propext, &[], e_prop, false);
    b.decl_axiom(n_evil, &[], e_prop, false);
    b.decl_defn_abbrev(n_clean_helper, &[], e_clean_ty, e_clean_lam);
    b.decl_thm(n_clean_thm, &[], e_clean_ty, e_clean_proof, &[n_clean_thm]);
    b.decl_thm(n_dirty_thm, &[], e_dirty_ty, e_dirty_val, &[n_dirty_thm]);

    let kp = dir.write_file(
        "mixed.kproof",
        &b.finish(n_mod, &[n_clean_thm, n_dirty_thm]),
    );
    let kp_s = kp.to_str().unwrap();

    // Clean theorem passes when targeted, even though `Evil.axiom` & `dirty_thm` are in the same file.
    let clean_ok = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of",
            "MixedMod.clean_thm",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(
        clean_ok.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&clean_ok.stderr)
    );
    let (_r1, run1) = parse_first_run(&clean_ok);
    assert_eq!(
        run1.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    assert_eq!(
        run1.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
    assert_eq!(
        run1.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(1.0)
    );

    // Without `--allowed-axioms`, `--check-axioms-of` prints used_axioms & checked_axiom_roots (like `#print axioms`).
    let print_only = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of=MixedMod.clean_thm",
            "--stats",
            "--json",
        ],
        None,
    );
    assert_eq!(print_only.status.code(), Some(0));
    let stderr_po = String::from_utf8_lossy(&print_only.stderr);
    assert!(stderr_po.contains("used=[propext]"), "stderr={stderr_po}");
    let (_r_po, run_po) = parse_first_run(&print_only);
    assert_eq!(
        run_po.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    assert_eq!(
        run_po.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(1.0)
    );
    assert!(run_po.get("allowed_axioms").is_none());
    assert!(run_po.get("disallowed_axioms").is_none());

    // Dirty theorem is rejected when targeted.
    let dirty_rej = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of=MixedMod.dirty_thm",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(dirty_rej.status.code(), Some(1));
    let (_r2, run2) = parse_first_run(&dirty_rej);
    assert_eq!(
        run2.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.axiom"])
    );
    assert_eq!(
        run2.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.axiom"])
    );
    assert_eq!(
        run2.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(1.0)
    );

    // Multiple `--check-axioms-of` flags aggregate both closures.
    let both = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of",
            "MixedMod.clean_thm",
            "--check-axioms-of=MixedMod.dirty_thm",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(both.status.code(), Some(1));
    let (_r3, run3) = parse_first_run(&both);
    assert_eq!(
        run3.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.axiom", "propext"])
    );
    assert_eq!(
        run3.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.axiom"])
    );
    assert_eq!(
        run3.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(2.0)
    );
}

#[test]
fn check_axioms_of_missing_decl_returns_clean_reject_exit_one() {
    let dir = TempDir::new("missing-root");
    let kp = dir.write_file("ok.kproof", &build_propext_id_kproof());
    let kp_s = kp.to_str().unwrap();

    let out = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of",
            "Missing.Decl",
            "--json",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("REJECTED:"), "stderr={stderr}");
    assert!(stderr.contains("Missing.Decl"), "stderr={stderr}");
    assert!(!stderr.contains("panicked"), "stderr={stderr}");

    let (_root, run) = parse_first_run(&out);
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(1.0));
    assert_eq!(
        run.get("checked_axiom_roots").and_then(JsonVal::as_f64),
        Some(0.0)
    );
    let err = run.get("error").and_then(JsonVal::as_str).unwrap();
    assert!(err.contains("Missing.Decl"), "err={err}");

    // Mixing one valid root and one missing root still fails cleanly with exit 1.
    let mixed = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of",
            "Test.GoldbachProp.main_thm",
            "--check-axioms-of=Missing.Decl",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(mixed.status.code(), Some(1));
    let (_root_m, run_m) = parse_first_run(&mixed);
    let err_m = run_m.get("error").and_then(JsonVal::as_str).unwrap();
    assert!(err_m.contains("Missing.Decl"), "err={err_m}");
}

#[test]
fn ndjson_check_axioms_of_isolates_target_declaration() {
    let dir = TempDir::new("ndjson-target");
    let ndjson = dir.write_file(
        "mixed.ndjson",
        br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"ax1"}}
{"in":2,"str":{"pre":0,"str":"ax2"}}
{"in":3,"str":{"pre":0,"str":"x"}}
{"in":4,"str":{"pre":0,"str":"clean"}}
{"in":5,"str":{"pre":0,"str":"dirty"}}
{"ie":0,"sort":0}
{"ie":1,"const":{"name":1,"us":[]}}
{"ie":2,"const":{"name":2,"us":[]}}
{"ie":3,"bvar":0}
{"ie":4,"forallE":{"name":3,"type":1,"body":1,"binderInfo":"default"}}
{"ie":5,"lam":{"name":3,"type":1,"body":3,"binderInfo":"default"}}
{"ie":6,"forallE":{"name":3,"type":2,"body":2,"binderInfo":"default"}}
{"ie":7,"lam":{"name":3,"type":2,"body":3,"binderInfo":"default"}}
{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}
{"axiom":{"name":2,"levelParams":[],"type":0,"isUnsafe":false}}
{"thm":{"name":4,"levelParams":[],"type":4,"value":5,"all":[4]}}
{"thm":{"name":5,"levelParams":[],"type":6,"value":7,"all":[5]}}
"#,
    );
    let ndjson_s = ndjson.to_str().unwrap();

    let clean = run_bin(
        &[
            ndjson_s,
            "--check-axioms-of",
            "clean",
            "--allowed-axioms",
            "ax1",
            "--json",
        ],
        None,
    );
    assert_eq!(clean.status.code(), Some(0));
    let (_r1, run1) = parse_first_run(&clean);
    assert_eq!(run1.get("mode").and_then(JsonVal::as_str), Some("ndjson"));
    assert_eq!(
        run1.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["ax1"])
    );
    assert_eq!(
        run1.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    let dirty = run_bin(
        &[
            ndjson_s,
            "--check-axioms-of",
            "dirty",
            "--allowed-axioms",
            "ax1",
            "--json",
        ],
        None,
    );
    assert_eq!(dirty.status.code(), Some(1));
    let (_r2, run2) = parse_first_run(&dirty);
    assert_eq!(
        run2.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["ax2"])
    );
    assert_eq!(
        run2.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["ax2"])
    );
}

fn build_base_dep_kproof(
    mod_name: &str,
    thm_name: &str,
    ax_name: &str,
    ill_typed: bool,
) -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&[mod_name]);
    let n_ax = b.name_path(&ax_name.split('.').collect::<Vec<_>>());
    let n_x = b.name_path(&["x"]);
    let n_thm = b.name_path(&[mod_name, thm_name]);

    let e_b0 = b.expr_bvar(0);
    let e_prop = b.expr_sort(0);
    let e_ax = b.expr_const(n_ax, &[]);
    let e_ty = b.expr_forall(n_x, e_ax, e_ax, 0);
    let e_val = if ill_typed {
        e_prop
    } else {
        b.expr_lam(n_x, e_ax, e_b0, 0)
    };
    b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
    b.finish(n_mod, &[n_thm])
}

fn parse_json(line: &str) -> JsonVal {
    JsonParser::parse(line).unwrap_or_else(|e| panic!("invalid json `{line}`: {e}"))
}

fn json_quote_path(p: &Path) -> String {
    let raw = p.to_str().expect("utf-8 temp path");
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

#[test]
fn serve_kproof_rejects_conflicting_cli_flags() {
    let conflict_kproof = run_bin(&["--serve-kproof", "--kproof", "a.kproof"], None);
    assert_eq!(conflict_kproof.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&conflict_kproof.stderr).contains("cannot combine"));

    let conflict_ndjson = run_bin(&["--serve-kproof", "file.ndjson"], None);
    assert_eq!(conflict_ndjson.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&conflict_ndjson.stderr).contains("cannot combine"));
}

#[test]
fn serve_kproof_daemon_preloads_olean_and_handles_25_mixed_requests_without_leak() {
    let dir = TempDir::new("daemon-olean-mixed");
    let lib = dir.path().join("lib");
    write_olean_axioms(&lib, "Goldbach.Base", &[], &["propext", "Base.HiddenAx"]);

    let valid_propext = dir.write_file(
        "valid_propext.kproof",
        &build_base_dep_kproof("TaskValid", "lemma_ok", "propext", false),
    );
    let valid_hidden = dir.write_file(
        "valid_hidden.kproof",
        &build_base_dep_kproof("TaskHidden", "lemma_hidden", "Base.HiddenAx", false),
    );
    let bad_type = dir.write_file(
        "bad_type.kproof",
        &build_base_dep_kproof("TaskBad", "lemma_bad", "propext", true),
    );
    let pure_kp = dir.write_file("pure.kproof", &build_axiom_free_kproof());
    let malformed_kp = dir.write_file("malformed.kproof", b"NOT_KPROOF");
    let missing_kp = dir.path().join("does_not_exist.kproof");

    let q_valid = json_quote_path(&valid_propext);
    let q_hidden = json_quote_path(&valid_hidden);
    let q_bad = json_quote_path(&bad_type);
    let q_pure = json_quote_path(&pure_kp);
    let q_malformed = json_quote_path(&malformed_kp);
    let q_missing = json_quote_path(&missing_kp);

    let mut script = String::new();
    script.push_str("{\"cmd\":\"ping\",\"id\":\"p0\"}\n");
    // 25 mixed verification requests + protocol error + stats + shutdown.
    for i in 0..25usize {
        match i % 7 {
            0 => script.push_str(&format!(
                "{{\"id\":\"ok-{i}\",\"kproof\":{q_valid},\"threads\":2}}\n"
            )),
            1 => script.push_str(&format!(
                "{{\"id\":\"bad-{i}\",\"kproof\":{q_bad}}}\n"
            )),
            2 => script.push_str(&format!(
                "{{\"id\":\"disallowed-{i}\",\"kproof\":{q_hidden}}}\n"
            )),
            3 => script.push_str(&format!(
                "{{\"id\":\"override-allow-{i}\",\"kproof\":{q_hidden},\"allowed_axioms\":[\"Base.HiddenAx\"]}}\n"
            )),
            4 => script.push_str(&format!(
                "{{\"id\":\"pure-empty-allow-{i}\",\"kproof\":{q_pure},\"allowed_axioms\":[]}}\n"
            )),
            5 => script.push_str(&format!(
                "{{\"id\":\"missing-root-{i}\",\"kproof\":{q_valid},\"roots\":[\"No.Such.Decl\"]}}\n"
            )),
            _ => {
                if i == 6 {
                    script.push_str(&format!("{{\"id\":\"malformed-{i}\",\"kproof\":{q_malformed}}}\n"));
                } else if i == 13 {
                    script.push_str(&format!("{{\"id\":\"io-{i}\",\"kproof\":{q_missing}}}\n"));
                } else {
                    script.push_str("{broken json\n");
                }
            }
        }
    }
    script.push_str("{\"cmd\":\"stats\",\"id\":\"st\"}\n");
    script.push_str("{\"cmd\":\"shutdown\",\"id\":\"bye\"}\n");
    script.push_str(&format!(
        "{{\"id\":\"ignored-after-shutdown\",\"kproof\":{q_valid}}}\n"
    ));

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Goldbach.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--stats",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!stderr.contains("panicked"), "stderr={stderr}");
    assert!(stderr.contains("daemon ready"), "stderr={stderr}");
    assert!(stderr.contains("daemon exit"), "stderr={stderr}");

    let stdout = String::from_utf8(out.stdout).expect("utf-8 daemon stdout");
    let lines: Vec<&str> = stdout.lines().collect();
    // 1 ping + 25 mixed + 1 stats + 1 shutdown = 28 lines (request after shutdown not processed).
    assert_eq!(lines.len(), 28, "stdout=\n{stdout}");

    let ping = parse_json(lines[0]);
    assert_eq!(ping.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(ping.get("cmd").and_then(JsonVal::as_str), Some("ping"));
    assert_eq!(ping.get("id").and_then(JsonVal::as_str), Some("p0"));

    for i in 0..25usize {
        let resp = parse_json(lines[1 + i]);
        match i % 7 {
            0 => {
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(true),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("outcome").and_then(JsonVal::as_str),
                    Some("accepted"),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("exit_code").and_then(JsonVal::as_f64),
                    Some(0.0),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("decls").and_then(JsonVal::as_f64),
                    Some(1.0),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("used_axioms").and_then(JsonVal::as_str_vec),
                    Some(vec!["propext"]),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
                    Some(vec![]),
                    "i={i}"
                );
            }
            1 => {
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(false),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("outcome").and_then(JsonVal::as_str),
                    Some("rejected"),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("exit_code").and_then(JsonVal::as_f64),
                    Some(1.0),
                    "i={i}"
                );
            }
            2 => {
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(false),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("outcome").and_then(JsonVal::as_str),
                    Some("rejected"),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
                    Some(vec!["Base.HiddenAx"]),
                    "i={i}"
                );
            }
            3 => {
                // Client attempting to widen server `--allowed-axioms propext` to allow
                // `Base.HiddenAx` MUST be rejected (server whitelist is an un-widenable ceiling).
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(false),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("outcome").and_then(JsonVal::as_str),
                    Some("rejected"),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
                    Some(vec!["Base.HiddenAx"]),
                    "i={i}"
                );
            }
            4 => {
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(true),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("used_axioms").and_then(JsonVal::as_str_vec),
                    Some(vec![]),
                    "i={i}"
                );
            }
            5 => {
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(false),
                    "i={i}"
                );
                assert_eq!(
                    resp.get("outcome").and_then(JsonVal::as_str),
                    Some("rejected"),
                    "i={i}"
                );
                let err = resp.get("error").and_then(JsonVal::as_str).unwrap_or("");
                assert!(err.contains("No.Such.Decl"), "i={i} err={err}");
            }
            _ => {
                assert_eq!(
                    resp.get("ok").and_then(JsonVal::as_bool),
                    Some(false),
                    "i={i}"
                );
                if i == 6 {
                    assert_eq!(
                        resp.get("outcome").and_then(JsonVal::as_str),
                        Some("rejected"),
                        "i={i}"
                    );
                } else {
                    assert_eq!(
                        resp.get("outcome").and_then(JsonVal::as_str),
                        Some("error"),
                        "i={i}"
                    );
                    assert_eq!(
                        resp.get("exit_code").and_then(JsonVal::as_f64),
                        Some(2.0),
                        "i={i}"
                    );
                }
            }
        }
    }

    let stats = parse_json(lines[26]);
    assert_eq!(stats.get("cmd").and_then(JsonVal::as_str), Some("stats"));
    assert_eq!(stats.get("requests").and_then(JsonVal::as_f64), Some(27.0));
    assert_eq!(stats.get("accepted").and_then(JsonVal::as_f64), Some(7.0));
    assert_eq!(stats.get("rejected").and_then(JsonVal::as_f64), Some(16.0));
    assert_eq!(stats.get("errors").and_then(JsonVal::as_f64), Some(2.0));

    let bye = parse_json(lines[27]);
    assert_eq!(bye.get("cmd").and_then(JsonVal::as_str), Some("shutdown"));
    assert_eq!(bye.get("id").and_then(JsonVal::as_str), Some("bye"));
}

#[test]
fn serve_kproof_standalone_without_olean_rolls_back_cleanly() {
    let dir = TempDir::new("daemon-standalone");
    let kp_prop = dir.write_file("prop.kproof", &build_propext_id_kproof());
    let kp_pure = dir.write_file("pure.kproof", &build_axiom_free_kproof());
    let kp_cheat = dir.write_file("cheat.kproof", &build_disallowed_axioms_kproof());

    let input = format!(
        "{{\"id\":\"1\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"2\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"3\",\"kproof\":{},\"allowed_axioms\":[]}}\n\
         {{\"id\":\"4\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&kp_prop),
        json_quote_path(&kp_cheat),
        json_quote_path(&kp_pure),
        json_quote_path(&kp_prop),
    );

    let out = run_bin(&["--serve-kproof"], Some(input.as_bytes()));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 5, "stdout=\n{stdout}");
    assert_eq!(
        parse_json(lines[0]).get("ok").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        parse_json(lines[1]).get("ok").and_then(JsonVal::as_bool),
        Some(false)
    );
    assert_eq!(
        parse_json(lines[2]).get("ok").and_then(JsonVal::as_bool),
        Some(true)
    );
    // Re-running the exact same self-contained kproof succeeds (no DUP_DECL bleed from request 1).
    assert_eq!(
        parse_json(lines[3]).get("ok").and_then(JsonVal::as_bool),
        Some(true)
    );
}

#[test]
fn serve_kproof_reexported_theorem_checks_distinct_proof_body_and_preserves_base() {
    let dir = TempDir::new("daemon-reexport-thm");
    let lib = dir.path().join("lib");
    write_olean_axioms(&lib, "Reexport.Base", &[], &["propext"]);

    // Base axiom `propext` upgraded to theorem with ill-typed body in a malicious kproof
    // must be rejected AND must not corrupt `propext` for subsequent valid requests.
    let mut bad_upgrade = KProofBuilder::new();
    let n_mod = bad_upgrade.name_path(&["BadUpgrade"]);
    let n_ax = bad_upgrade.name_path(&["propext"]);
    let e_prop = bad_upgrade.expr_sort(0);
    // `propext : Prop := Prop` is ill-typed (`Prop : Type 0`, not `Prop`) and has same ty as axiom.
    bad_upgrade.decl_thm(n_ax, &[], e_prop, e_prop, &[n_ax]);
    let bad_upgrade_kp = dir.write_file("bad_upgrade.kproof", &bad_upgrade.finish(n_mod, &[n_ax]));

    let ok_kp = dir.write_file(
        "ok_after.kproof",
        &build_base_dep_kproof("TaskAfter", "thm_ok", "propext", false),
    );

    let input = format!(
        "{{\"id\":\"bad\",\"kproof\":{}}}\n\
         {{\"id\":\"ok\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&bad_upgrade_kp),
        json_quote_path(&ok_kp),
    );

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Reexport.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "stdout=\n{stdout}");

    let r0 = parse_json(lines[0]);
    assert_eq!(r0.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r0.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );

    let r1 = parse_json(lines[1]);
    assert_eq!(r1.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        r1.get("outcome").and_then(JsonVal::as_str),
        Some("accepted")
    );
    assert_eq!(
        r1.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
}

fn write_olean_bytes(root: &Path, module: &str, bytes: &[u8]) {
    let mut path = root.to_path_buf();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension("olean");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

impl OleanBuilder {
    fn expr_bvar(&mut self, idx: u64) -> u64 {
        self.ctor(0, &[(idx << 1) | 1], &[0; 8])
    }

    fn expr_sort_prop(&mut self) -> u64 {
        self.ctor(3, &[1], &[0; 8])
    }

    fn expr_const0(&mut self, name: u64) -> u64 {
        self.ctor(4, &[name, 1], &[0; 8])
    }

    fn expr_lam0(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(6, &[binder, ty, body], &[0; 9])
    }

    fn expr_forall0(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(7, &[binder, ty, body], &[0; 9])
    }

    fn axiom_decl(&mut self, name: u64, ty: u64) -> u64 {
        let common = self.ctor(0, &[name, 1, ty], &[]);
        let val = self.ctor(0, &[common], &[0]);
        self.ctor(0, &[val], &[])
    }

    fn thm_decl(&mut self, name: u64, ty: u64, body: u64) -> u64 {
        let common = self.ctor(0, &[name, 1, ty], &[]);
        let all = self.ctor(1, &[name, 1], &[]);
        let val = self.ctor(0, &[common, body, all], &[]);
        self.ctor(2, &[val], &[])
    }

    fn finish_module(mut self, entries: &[(u64, u64)]) -> Vec<u8> {
        let empty = self.array(&[]);
        let names_vec: Vec<u64> = entries.iter().map(|&(n, _)| n).collect();
        let consts_vec: Vec<u64> = entries.iter().map(|&(_, c)| c).collect();
        let names = self.array(&names_vec);
        let constants = self.array(&consts_vec);
        let root = self.ctor(0, &[empty, names, constants, empty, empty], &[1]);
        self.0[88..96].copy_from_slice(&root.to_le_bytes());
        self.0
    }
}

#[test]
fn serve_kproof_transitive_axiom_audit_includes_reexported_theorem_proof_body() {
    let dir = TempDir::new("daemon-reexport-transitive-axioms");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `axiom Base.SecretAx : Prop`,
    // `theorem Base.reexp_thm : propext -> propext := fun x => x` (only uses `propext`).
    let mut ob = OleanBuilder::new();
    let n_propext = ob.name(["propext"]);
    let n_secret = ob.name(["Base", "SecretAx"]);
    let n_reexp = ob.name(["Base", "reexp_thm"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let e_b0 = ob.expr_bvar(0);
    let e_propext = ob.expr_const0(n_propext);
    let e_imp = ob.expr_forall0(n_x, e_propext, e_propext);
    let e_id = ob.expr_lam0(n_x, e_propext, e_b0);
    let d_propext = ob.axiom_decl(n_propext, e_prop);
    let d_secret = ob.axiom_decl(n_secret, e_prop);
    let d_reexp = ob.thm_decl(n_reexp, e_imp, e_id);
    let base_bytes = ob.finish_module(&[
        (n_propext, d_propext),
        (n_secret, d_secret),
        (n_reexp, d_reexp),
    ]);
    write_olean_bytes(&lib, "ReexpAudit.Base", &base_bytes);

    // .kproof: re-exports `Base.reexp_thm` with a DIFFERENT proof body that references
    // `Base.SecretAx`, and defines `Upper.uses_reexp` calling `Base.reexp_thm`.
    let mut kb = KProofBuilder::new();
    let n_mod = kb.name_path(&["ReexpAudit", "Overlay"]);
    let k_propext = kb.name_path(&["propext"]);
    let k_secret = kb.name_path(&["Base", "SecretAx"]);
    let k_reexp = kb.name_path(&["Base", "reexp_thm"]);
    let k_upper = kb.name_path(&["Upper", "uses_reexp"]);
    let k_x = kb.name_path(&["x"]);
    let k_y = kb.name_path(&["y"]);
    let k_f = kb.name_path(&["f"]);

    let ke_b0 = kb.expr_bvar(0);
    let ke_propext = kb.expr_const(k_propext, &[]);
    let ke_secret = kb.expr_const(k_secret, &[]);
    let ke_imp_p = kb.expr_forall(k_x, ke_propext, ke_propext, 0);
    let ke_imp_s = kb.expr_forall(k_y, ke_secret, ke_secret, 0);
    let ke_id_p = kb.expr_lam(k_x, ke_propext, ke_b0, 0);
    let ke_id_s = kb.expr_lam(k_y, ke_secret, ke_b0, 0);
    // `(fun (_ : Base.SecretAx -> Base.SecretAx) => fun (x : propext) => x) (fun y => y)`
    let ke_wrap = kb.expr_lam(k_f, ke_imp_s, ke_id_p, 0);
    let ke_reexp_val = kb.expr_app(ke_wrap, ke_id_s);
    let ke_reexp_const = kb.expr_const(k_reexp, &[]);
    let ke_upper_app = kb.expr_app(ke_reexp_const, ke_b0);
    let ke_upper_val = kb.expr_lam(k_x, ke_propext, ke_upper_app, 0);

    kb.decl_thm(k_reexp, &[], ke_imp_p, ke_reexp_val, &[k_reexp]);
    kb.decl_thm(k_upper, &[], ke_imp_p, ke_upper_val, &[k_upper]);
    let kp_path = dir.write_file(
        "reexp_secret.kproof",
        &kb.finish(n_mod, &[k_reexp, k_upper]),
    );
    let q_kp = json_quote_path(&kp_path);

    // One-shot CLI parity check for upper theorem root.
    let oneshot = run_bin(
        &[
            "--olean",
            "ReexpAudit.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            kp_path.to_str().unwrap(),
            "--check-axioms-of",
            "Upper.uses_reexp",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(oneshot.status.code(), Some(1));
    let (_root, run_one) = parse_first_run(&oneshot);
    assert_eq!(
        run_one.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Base.SecretAx", "propext"])
    );
    assert_eq!(
        run_one
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Base.SecretAx"])
    );

    // Daemon mode: both direct root (`Base.reexp_thm`) and transitive upper root
    // (`Upper.uses_reexp`) must report `Base.SecretAx` and enforce `allowed_axioms`.
    let input = format!(
        "{{\"id\":\"direct-rej\",\"kproof\":{q_kp},\"roots\":[\"Base.reexp_thm\"],\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"upper-rej\",\"kproof\":{q_kp},\"roots\":[\"Upper.uses_reexp\"],\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"upper-ok\",\"kproof\":{q_kp},\"roots\":[\"Upper.uses_reexp\"],\"allowed_axioms\":[\"propext\",\"Base.SecretAx\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "ReexpAudit.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout=\n{stdout}");

    for (idx, expected_id) in [(0, "direct-rej"), (1, "upper-rej")] {
        let r = parse_json(lines[idx]);
        assert_eq!(r.get("id").and_then(JsonVal::as_str), Some(expected_id));
        assert_eq!(r.get("ok").and_then(JsonVal::as_bool), Some(false));
        assert_eq!(r.get("outcome").and_then(JsonVal::as_str), Some("rejected"));
        assert_eq!(
            r.get("used_axioms").and_then(JsonVal::as_str_vec),
            Some(vec!["Base.SecretAx", "propext"])
        );
        assert_eq!(
            r.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
            Some(vec!["Base.SecretAx"])
        );
    }

    let r_ok = parse_json(lines[2]);
    assert_eq!(r_ok.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        r_ok.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Base.SecretAx", "propext"])
    );
    assert_eq!(
        r_ok.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
}

#[test]
fn serve_kproof_valid_axiom_upgrade_with_delta_helper_and_cycle_rejection_match_oneshot_cli() {
    let dir = TempDir::new("daemon-upgrade-parity");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `axiom Target.lemma : propext -> propext`.
    let mut ob = OleanBuilder::new();
    let n_propext = ob.name(["propext"]);
    let n_target = ob.name(["Target", "lemma"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let e_propext = ob.expr_const0(n_propext);
    let e_imp = ob.expr_forall0(n_x, e_propext, e_propext);
    let d_propext = ob.axiom_decl(n_propext, e_prop);
    let d_target = ob.axiom_decl(n_target, e_imp);
    write_olean_bytes(
        &lib,
        "UpgradeParity.Base",
        &ob.finish_module(&[(n_propext, d_propext), (n_target, d_target)]),
    );

    // 1. Valid upgrade: defines new delta helper `Helper.id_p`, upgrades `Target.lemma` using it.
    let valid_upgrade_kp = {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["UpgradeParity", "Valid"]);
        let k_p = b.name_path(&["propext"]);
        let k_helper = b.name_path(&["Helper", "id_p"]);
        let k_target = b.name_path(&["Target", "lemma"]);
        let k_x = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(k_p, &[]);
        let eimp = b.expr_forall(k_x, ep, ep, 0);
        let eid = b.expr_lam(k_x, ep, eb0, 0);
        let ehelper = b.expr_const(k_helper, &[]);
        let eapp = b.expr_app(ehelper, eb0);
        let eproof = b.expr_lam(k_x, ep, eapp, 0);
        b.decl_thm(k_helper, &[], eimp, eid, &[k_helper]);
        b.decl_thm(k_target, &[], eimp, eproof, &[k_target]);
        dir.write_file(
            "valid_upgrade.kproof",
            &b.finish(n_mod, &[k_helper, k_target]),
        )
    };

    // 2. Indirect 2-cycle upgrade: `Cyc.helper` calls `Target.lemma`, `Target.lemma` calls `Cyc.helper`.
    let indirect_cycle_kp = {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["UpgradeParity", "Cyc2"]);
        let k_p = b.name_path(&["propext"]);
        let k_helper = b.name_path(&["Cyc", "helper"]);
        let k_target = b.name_path(&["Target", "lemma"]);
        let k_x = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(k_p, &[]);
        let eimp = b.expr_forall(k_x, ep, ep, 0);
        let etarget = b.expr_const(k_target, &[]);
        let ehelper = b.expr_const(k_helper, &[]);
        let eapp_t = b.expr_app(etarget, eb0);
        let eapp_h = b.expr_app(ehelper, eb0);
        let ehelper_val = b.expr_lam(k_x, ep, eapp_t, 0);
        let etarget_val = b.expr_lam(k_x, ep, eapp_h, 0);
        b.decl_thm(k_helper, &[], eimp, ehelper_val, &[k_helper]);
        b.decl_thm(k_target, &[], eimp, etarget_val, &[k_target]);
        dir.write_file(
            "cyc2_upgrade.kproof",
            &b.finish(n_mod, &[k_helper, k_target]),
        )
    };

    // 3. Direct self-reference upgrade: `Target.lemma` proves itself using `Target.lemma`.
    let self_cycle_kp = {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["UpgradeParity", "SelfRef"]);
        let k_p = b.name_path(&["propext"]);
        let k_target = b.name_path(&["Target", "lemma"]);
        let k_x = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(k_p, &[]);
        let eimp = b.expr_forall(k_x, ep, ep, 0);
        let etarget = b.expr_const(k_target, &[]);
        let eapp = b.expr_app(etarget, eb0);
        let eproof = b.expr_lam(k_x, ep, eapp, 0);
        b.decl_thm(k_target, &[], eimp, eproof, &[k_target]);
        dir.write_file("self_cycle.kproof", &b.finish(n_mod, &[k_target]))
    };

    // 4. Probe using `Target.lemma` without upgrading it (verifies rollback restored base axiom).
    let probe_kp = {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["UpgradeParity", "Probe"]);
        let k_p = b.name_path(&["propext"]);
        let k_target = b.name_path(&["Target", "lemma"]);
        let k_probe = b.name_path(&["Probe", "uses_target"]);
        let k_x = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(k_p, &[]);
        let eimp = b.expr_forall(k_x, ep, ep, 0);
        let etarget = b.expr_const(k_target, &[]);
        let eapp = b.expr_app(etarget, eb0);
        let eproof = b.expr_lam(k_x, ep, eapp, 0);
        b.decl_thm(k_probe, &[], eimp, eproof, &[k_probe]);
        dir.write_file("probe.kproof", &b.finish(n_mod, &[k_probe]))
    };

    // One-shot CLI checks: valid upgrade accepts, both cycles reject.
    let one_valid = run_bin(
        &[
            "--olean",
            "UpgradeParity.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            valid_upgrade_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(
        one_valid.status.code(),
        Some(0),
        "oneshot valid upgrade stderr={}",
        String::from_utf8_lossy(&one_valid.stderr)
    );
    let (_, run_valid) = parse_first_run(&one_valid);
    assert_eq!(
        run_valid.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );

    for (label, path) in [("cyc2", &indirect_cycle_kp), ("self", &self_cycle_kp)] {
        let one_bad = run_bin(
            &[
                "--olean",
                "UpgradeParity.Base",
                "--lean-path",
                lib.to_str().unwrap(),
                "--kproof",
                path.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(one_bad.status.code(), Some(1), "oneshot {label}");
    }

    // Persistent daemon checks: exact same parity + rollback restores `Target.lemma` as axiom.
    let input = format!(
        "{{\"id\":\"valid\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"cyc2\",\"kproof\":{}}}\n\
         {{\"id\":\"self\",\"kproof\":{}}}\n\
         {{\"id\":\"probe\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&valid_upgrade_kp),
        json_quote_path(&indirect_cycle_kp),
        json_quote_path(&self_cycle_kp),
        json_quote_path(&probe_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "UpgradeParity.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 5, "stdout=\n{stdout}");

    let r_valid = parse_json(lines[0]);
    assert_eq!(r_valid.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        r_valid.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );

    let r_cyc2 = parse_json(lines[1]);
    assert_eq!(r_cyc2.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r_cyc2.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );

    let r_self = parse_json(lines[2]);
    assert_eq!(r_self.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r_self.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );

    let r_probe = parse_json(lines[3]);
    assert_eq!(r_probe.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r_probe.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Target.lemma", "propext"])
    );
    assert_eq!(
        r_probe
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Target.lemma"])
    );
}

#[test]
fn serve_kproof_batch_independent_axiom_upgrades_restore_base_exactly() {
    let dir = TempDir::new("daemon-batch-upgrades");
    let lib = dir.path().join("lib");

    let ax_count = 6usize;
    let mut ob = OleanBuilder::new();
    let n_propext = ob.name(["propext"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let e_propext = ob.expr_const0(n_propext);
    let e_imp = ob.expr_forall0(n_x, e_propext, e_propext);
    let mut entries = vec![(n_propext, ob.axiom_decl(n_propext, e_prop))];
    for i in 0..ax_count {
        let name = ob.name(["Batch", &format!("ax{i}")]);
        let decl = ob.axiom_decl(name, e_imp);
        entries.push((name, decl));
    }
    write_olean_bytes(&lib, "BatchUpgrade.Base", &ob.finish_module(&entries));

    // Batch kproof upgrading all 6 independent base axioms in one request.
    let batch_kp = {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["BatchUpgrade", "All"]);
        let k_p = b.name_path(&["propext"]);
        let k_x = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(k_p, &[]);
        let eimp = b.expr_forall(k_x, ep, ep, 0);
        let eid = b.expr_lam(k_x, ep, eb0, 0);
        let mut extras = Vec::new();
        for i in 0..ax_count {
            let ax_name = format!("ax{i}");
            let k_ax = b.name_path(&["Batch", &ax_name]);
            b.decl_thm(k_ax, &[], eimp, eid, &[k_ax]);
            extras.push(k_ax);
        }
        dir.write_file("batch_upgrade.kproof", &b.finish(n_mod, &extras))
    };

    // Probe kproof referencing all 6 base axioms via nested application `ax0 (ax1 (... (ax5 x)))`.
    let probe_kp = {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["BatchUpgrade", "Probe"]);
        let k_p = b.name_path(&["propext"]);
        let k_x = b.name_path(&["x"]);
        let k_probe = b.name_path(&["BatchUpgrade", "probe_all"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(k_p, &[]);
        let eimp = b.expr_forall(k_x, ep, ep, 0);
        let mut acc = eb0;
        for i in (0..ax_count).rev() {
            let ax_name = format!("ax{i}");
            let k_ax = b.name_path(&["Batch", &ax_name]);
            let eax = b.expr_const(k_ax, &[]);
            acc = b.expr_app(eax, acc);
        }
        let eproof = b.expr_lam(k_x, ep, acc, 0);
        b.decl_thm(k_probe, &[], eimp, eproof, &[k_probe]);
        dir.write_file("probe_all.kproof", &b.finish(n_mod, &[k_probe]))
    };

    let input = format!(
        "{{\"id\":\"batch1\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"probe\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"batch2\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&batch_kp),
        json_quote_path(&probe_kp),
        json_quote_path(&batch_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "BatchUpgrade.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout=\n{stdout}");

    assert_eq!(
        parse_json(lines[0]).get("ok").and_then(JsonVal::as_bool),
        Some(true)
    );
    let r_probe = parse_json(lines[1]);
    assert_eq!(r_probe.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r_probe
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec![
            "Batch.ax0",
            "Batch.ax1",
            "Batch.ax2",
            "Batch.ax3",
            "Batch.ax4",
            "Batch.ax5",
        ])
    );
    assert_eq!(
        parse_json(lines[2]).get("ok").and_then(JsonVal::as_bool),
        Some(true)
    );
}

#[test]
fn serve_kproof_rejects_mutual_reexported_theorem_cycle() {
    let dir = TempDir::new("daemon-mutual-reexport-cycle");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, and two valid theorems `Cyc.t1`, `Cyc.t2 : propext -> propext`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_t1 = ob.name(["Cyc", "t1"]);
    let n_t2 = ob.name(["Cyc", "t2"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let e_b0 = ob.expr_bvar(0);
    let e_p = ob.expr_const0(n_p);
    let e_imp = ob.expr_forall0(n_x, e_p, e_p);
    let e_id = ob.expr_lam0(n_x, e_p, e_b0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_t1 = ob.thm_decl(n_t1, e_imp, e_id);
    let d_t2 = ob.thm_decl(n_t2, e_imp, e_id);
    write_olean_bytes(
        &lib,
        "MutualCyc.Base",
        &ob.finish_module(&[(n_p, d_p), (n_t1, d_t1), (n_t2, d_t2)]),
    );

    // Malicious .kproof: re-exports BOTH `Cyc.t1` and `Cyc.t2` with mutually cyclic proof bodies
    // (`t1 := fun x => t2 x`, `t2 := fun x => t1 x`).
    let mut kb = KProofBuilder::new();
    let n_mod = kb.name_path(&["MutualCyc", "Bad"]);
    let k_p = kb.name_path(&["propext"]);
    let k_t1 = kb.name_path(&["Cyc", "t1"]);
    let k_t2 = kb.name_path(&["Cyc", "t2"]);
    let k_x = kb.name_path(&["x"]);
    let eb0 = kb.expr_bvar(0);
    let ep = kb.expr_const(k_p, &[]);
    let eimp = kb.expr_forall(k_x, ep, ep, 0);
    let et1 = kb.expr_const(k_t1, &[]);
    let et2 = kb.expr_const(k_t2, &[]);
    let eapp2 = kb.expr_app(et2, eb0);
    let eapp1 = kb.expr_app(et1, eb0);
    let eval1 = kb.expr_lam(k_x, ep, eapp2, 0);
    let eval2 = kb.expr_lam(k_x, ep, eapp1, 0);
    kb.decl_thm(k_t1, &[], eimp, eval1, &[k_t1]);
    kb.decl_thm(k_t2, &[], eimp, eval2, &[k_t2]);
    let bad_kp = dir.write_file("mutual_cyc.kproof", &kb.finish(n_mod, &[k_t1, k_t2]));

    let input = format!(
        "{{\"id\":\"cyc\",\"kproof\":{}}}\n{{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&bad_kp)
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "MutualCyc.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8(out.stdout).unwrap();
    let r0 = parse_json(stdout.lines().next().unwrap());
    assert_eq!(r0.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r0.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    let err = r0.get("error").and_then(JsonVal::as_str).unwrap_or("");
    assert!(err.contains("CYCLIC_DECL"), "err={err}");
}

#[test]
fn serve_kproof_resolves_numeric_name_roots_in_base_and_delta() {
    let dir = TempDir::new("daemon-numeric-roots");
    let lib = dir.path().join("lib");

    // Base .olean containing `axiom propext : Prop` and numeric-component `axiom BaseNum.7 : Prop`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_base_num_parent = ob.name(["BaseNum"]);
    // Name.num (tag 2): parent, nat=7 ((7 << 1) | 1 = 15)
    let n_base_num = ob.ctor(2, &[n_base_num_parent, (7 << 1) | 1], &[0; 8]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_num = ob.axiom_decl(n_base_num, e_prop);
    write_olean_bytes(
        &lib,
        "NumRoots.Base",
        &ob.finish_module(&[(n_p, d_p), (n_base_num, d_num)]),
    );

    // .kproof defining a numeric-component theorem `DeltaNum.3 : BaseNum.7 -> BaseNum.7`.
    let mut kb = KProofBuilder::new();
    let n_mod = kb.name_path(&["NumRoots", "Delta"]);
    let k_base_parent = kb.name_path(&["BaseNum"]);
    let k_base_num = {
        let idx = kb.name_count;
        kb.name_count += 1;
        kb.name_buf.push(2);
        put_var_u64(&mut kb.name_buf, k_base_parent);
        put_var_u64(&mut kb.name_buf, 7);
        idx
    };
    let k_delta_parent = kb.name_path(&["DeltaNum"]);
    let k_delta_num = {
        let idx = kb.name_count;
        kb.name_count += 1;
        kb.name_buf.push(2);
        put_var_u64(&mut kb.name_buf, k_delta_parent);
        put_var_u64(&mut kb.name_buf, 3);
        idx
    };
    let k_x = kb.name_path(&["x"]);
    let eb0 = kb.expr_bvar(0);
    let ebnum = kb.expr_const(k_base_num, &[]);
    let eimp = kb.expr_forall(k_x, ebnum, ebnum, 0);
    let eid = kb.expr_lam(k_x, ebnum, eb0, 0);
    kb.decl_thm(k_delta_num, &[], eimp, eid, &[k_delta_num]);
    let kp_path = dir.write_file("num_delta.kproof", &kb.finish(n_mod, &[k_delta_num]));
    let q_kp = json_quote_path(&kp_path);

    let input = format!(
        "{{\"id\":\"base-num\",\"kproof\":{q_kp},\"roots\":[\"BaseNum.7\"],\"allowed_axioms\":[\"BaseNum.7\"]}}\n\
         {{\"id\":\"delta-num\",\"kproof\":{q_kp},\"roots\":[\"DeltaNum.3\"],\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"missing\",\"kproof\":{q_kp},\"roots\":[\"Definitely.Missing\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "NumRoots.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "stdout=\n{stdout}");

    let r0 = parse_json(lines[0]);
    assert_eq!(r0.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        r0.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["BaseNum.7"])
    );

    let r1 = parse_json(lines[1]);
    assert_eq!(r1.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r1.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["BaseNum.7"])
    );

    let r2 = parse_json(lines[2]);
    assert_eq!(r2.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert!(r2
        .get("error")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .contains("Definitely.Missing"));
}

#[test]
fn serve_kproof_resolves_colliding_normal_and_numeric_root_names() {
    let dir = TempDir::new("daemon-colliding-roots");
    let lib = dir.path().join("lib");

    // Base .olean defines BOTH:
    //   - `Coll."1"` (normal Str segment `"1"`): clean theorem `∀ (Q : Prop), Q -> Q` (0 axioms)
    //   - `Coll.1` (numeric Num segment `1`): Axiom `Coll.1 : Prop`
    // Both format to `"Coll.1"`. Querying `roots: ["Coll.1"]` with `allowed_axioms: []` must
    // inspect BOTH declarations and catch the numeric axiom `Coll.1`.
    let mut ob = OleanBuilder::new();
    let e_prop = ob.expr_sort_prop();
    let n_q = ob.name(["Q"]);
    let n_x = ob.name(["x"]);
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let e_q_to_q = ob.expr_forall0(n_x, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_q, e_prop, e_q_to_q);
    let e_lam_x = ob.expr_lam0(n_x, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_q, e_prop, e_lam_x);

    let n_str_1 = ob.name(["Coll", "1"]);
    let n_parent = ob.name(["Coll"]);
    let n_num_1 = ob.ctor(2, &[n_parent, (1 << 1) | 1], &[0; 8]);

    let d_str_1 = ob.thm_decl(n_str_1, e_poly_id_ty, e_poly_id_val);
    let d_num_1 = ob.axiom_decl(n_num_1, e_prop);
    write_olean_bytes(
        &lib,
        "CollRoots.Base",
        &ob.finish_module(&[(n_str_1, d_str_1), (n_num_1, d_num_1)]),
    );

    // Clean delta .kproof defining a separate theorem `DeltaClean`.
    let mut kb = KProofBuilder::new();
    let n_mod = kb.name_path(&["CollRoots", "Delta"]);
    let k_clean = kb.name_path(&["DeltaClean"]);
    let k_q = kb.name_path(&["Q"]);
    let k_x = kb.name_path(&["x"]);
    let k_prop = kb.expr_sort(0);
    let kb0 = kb.expr_bvar(0);
    let kb1 = kb.expr_bvar(1);
    let k_q2q = kb.expr_forall(k_x, kb0, kb1, 0);
    let k_ty = kb.expr_forall(k_q, k_prop, k_q2q, 0);
    let k_lamx = kb.expr_lam(k_x, kb0, kb0, 0);
    let k_val = kb.expr_lam(k_q, k_prop, k_lamx, 0);
    kb.decl_thm(k_clean, &[], k_ty, k_val, &[k_clean]);
    let kp_path = dir.write_file("clean_delta.kproof", &kb.finish(n_mod, &[k_clean]));
    let q_kp = json_quote_path(&kp_path);

    let input = format!(
        "{{\"id\":\"coll\",\"kproof\":{q_kp},\"roots\":[\"Coll.1\"],\"allowed_axioms\":[]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "CollRoots.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout=\n{stdout}");

    let r0 = parse_json(lines[0]);
    assert_eq!(r0.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        r0.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Coll.1"])
    );
}

#[test]
fn serve_kproof_clamps_extreme_request_threads_without_aborting() {
    let dir = TempDir::new("daemon-clamp-threads");
    let mut kb = KProofBuilder::new();
    let n_mod = kb.name_path(&["Clamp", "Threads"]);
    let k_q = kb.name_path(&["Q"]);
    let k_x = kb.name_path(&["x"]);
    let k_prop = kb.expr_sort(0);
    let kb0 = kb.expr_bvar(0);
    let kb1 = kb.expr_bvar(1);
    let k_q2q = kb.expr_forall(k_x, kb0, kb1, 0);
    let k_ty = kb.expr_forall(k_q, k_prop, k_q2q, 0);
    let k_lamx = kb.expr_lam(k_x, kb0, kb0, 0);
    let k_val = kb.expr_lam(k_q, k_prop, k_lamx, 0);
    let mut names = Vec::with_capacity(512);
    for i in 0..512usize {
        let thm_name = kb.name_path(&["Clamp", &format!("t{i}")]);
        kb.decl_thm(thm_name, &[], k_ty, k_val, &[thm_name]);
        names.push(thm_name);
    }
    let kp_path = dir.write_file("many_decls.kproof", &kb.finish(n_mod, &names));
    let q_kp = json_quote_path(&kp_path);

    let input = format!(
        "{{\"id\":\"huge-threads\",\"kproof\":{q_kp},\"threads\":1000000}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let out = run_bin(&["--serve-kproof", "-j", "2"], Some(input.as_bytes()));
    assert_eq!(
        out.status.code(),
        Some(0),
        "daemon must clamp huge request threads instead of aborting, stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 2, "stdout=\n{stdout}");
    let r0 = parse_json(lines[0]);
    assert_eq!(r0.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(r0.get("decls").and_then(JsonVal::as_f64), Some(512.0));
}

#[test]
fn cli_check_axioms_of_resolves_colliding_normal_and_numeric_root_names() {
    let dir = TempDir::new("cli-colliding-roots");
    let lib = dir.path().join("lib");

    // Base .olean defines BOTH:
    //   - `Coll."1"` (normal Str segment `"1"`): clean theorem `∀ (Q : Prop), Q -> Q` (0 axioms)
    //   - `Coll.1` (numeric Num segment `1`): Axiom `Coll.1 : Prop`
    // Both format to `"Coll.1"`. CLI `--check-axioms-of Coll.1 --allowed-axioms ""` must
    // inspect BOTH declarations and catch the numeric axiom `Coll.1`.
    let mut ob = OleanBuilder::new();
    let e_prop = ob.expr_sort_prop();
    let n_q = ob.name(["Q"]);
    let n_x = ob.name(["x"]);
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let e_q_to_q = ob.expr_forall0(n_x, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_q, e_prop, e_q_to_q);
    let e_lam_x = ob.expr_lam0(n_x, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_q, e_prop, e_lam_x);

    let n_str_1 = ob.name(["Coll", "1"]);
    let n_parent = ob.name(["Coll"]);
    let n_num_1 = ob.ctor(2, &[n_parent, (1 << 1) | 1], &[0; 8]);

    let d_str_1 = ob.thm_decl(n_str_1, e_poly_id_ty, e_poly_id_val);
    let d_num_1 = ob.axiom_decl(n_num_1, e_prop);
    write_olean_bytes(
        &lib,
        "CliColl.Base",
        &ob.finish_module(&[(n_str_1, d_str_1), (n_num_1, d_num_1)]),
    );

    let out = run_bin(
        &[
            "--olean",
            "CliColl.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--check-axioms-of",
            "Coll.1",
            "--allowed-axioms",
            "",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(1),
        "CLI --check-axioms-of must not skip colliding numeric root Coll.1: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let (_root, run) = parse_first_run(&out);
    assert_eq!(
        run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Coll.1"]),
    );
}

#[test]
fn e2e_kproof_receipt_standard_vs_extra_vs_sorry_axioms_and_determinism() {
    let dir = TempDir::new("kp-receipt-axioms");
    let pure_kp = dir.write_file("pure.kproof", &build_axiom_free_kproof());
    let propext_kp = dir.write_file("propext_id.kproof", &build_propext_id_kproof());
    let cheating_kp = dir.write_file("cheating.kproof", &build_disallowed_axioms_kproof());

    let pure_r1 = dir.path().join("pure_r1.json");
    let pure_r2 = dir.path().join("pure_r2.json");
    let pure_sidecar = dir.path().join("pure_sidecar.json");

    // Clean kproof with -j 1 vs -j 2 produces byte-for-byte identical verified receipt.
    let out1 = run_bin(
        &[
            "--strict-arena",
            "-j",
            "1",
            "--kproof",
            pure_kp.to_str().unwrap(),
            "--receipt-out",
            pure_r1.to_str().unwrap(),
            "--timing-sidecar-out",
            pure_sidecar.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(
        out1.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let (_root1, run1) = parse_first_run(&out1);
    assert_eq!(
        run1.get("verdict").and_then(JsonVal::as_str),
        Some("verified")
    );
    assert_eq!(run1.get("tainted").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        run1.get("taint_reasons").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    let out2 = run_bin(
        &[
            "--strict-arena",
            "-j",
            "2",
            "--kproof",
            pure_kp.to_str().unwrap(),
            "--receipt-out",
            pure_r2.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(out2.status.code(), Some(0));
    assert_eq!(
        std::fs::read(&pure_r1).unwrap(),
        std::fs::read(&pure_r2).unwrap(),
        ".kproof receipt must be deterministic across thread counts"
    );

    // Standard Lean axiom `propext` does NOT trigger PermittedExtraAxioms taint.
    let out_propext = run_bin(
        &[
            "--strict-arena",
            "--kproof",
            propext_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(out_propext.status.code(), Some(0));
    let (_r_p, run_propext) = parse_first_run(&out_propext);
    assert_eq!(
        run_propext.get("verdict").and_then(JsonVal::as_str),
        Some("verified")
    );
    assert_eq!(
        run_propext.get("tainted").and_then(JsonVal::as_bool),
        Some(false)
    );
    assert_eq!(
        run_propext
            .get("taint_reasons")
            .and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
    assert_eq!(
        run_propext.get("axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );

    // Extra custom axiom + sorryAx permitted via --allowed-axioms produces tainted_verified
    // with sorry_declarations populated and both taints recorded.
    let out_cheat = run_bin(
        &[
            "--strict-arena",
            "--kproof",
            cheating_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext,Evil.axiom,sorryAx",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out_cheat.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out_cheat.stderr)
    );
    let (_r_c, run_cheat) = parse_first_run(&out_cheat);
    assert_eq!(
        run_cheat.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_cheat.get("tainted").and_then(JsonVal::as_bool),
        Some(true)
    );
    let reasons = run_cheat
        .get("taint_reasons")
        .and_then(JsonVal::as_str_vec)
        .unwrap();
    assert!(
        reasons.contains(&"sorry_axioms_present"),
        "reasons={reasons:?}"
    );
    assert!(
        reasons.contains(&"permitted_extra_axioms"),
        "reasons={reasons:?}"
    );
    // In `build_disallowed_axioms_kproof()`, `Cheating.Mod.thm` references `Evil.axiom`
    // while `sorryAx` sits in the module axioms list without a theorem parent.
    assert_eq!(
        run_cheat
            .get("sorry_declarations")
            .and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    // Build a theorem whose proof term transitively references `sorryAx` while proving `∀ Q : Prop, Q -> Q`.
    let mut sb = KProofBuilder::new();
    let s_mod = sb.name_path(&["SorryDep"]);
    let s_ax = sb.name_path(&["sorryAx"]);
    let s_thm = sb.name_path(&["SorryDep", "UsesSorry"]);
    let s_unused = sb.name_path(&["_unused"]);
    let s_q = sb.name_path(&["Q"]);
    let s_x = sb.name_path(&["x"]);
    let s_prop = sb.expr_sort(0);
    let sb0 = sb.expr_bvar(0);
    let sb1 = sb.expr_bvar(1);
    let s_ax_const = sb.expr_const(s_ax, &[]);
    let s_q2q = sb.expr_forall(s_x, sb0, sb1, 0);
    let s_ty = sb.expr_forall(s_q, s_prop, s_q2q, 0);
    let s_lamx = sb.expr_lam(s_x, sb0, sb0, 0);
    let s_id_val = sb.expr_lam(s_q, s_prop, s_lamx, 0);
    let s_abs = sb.expr_lam(s_unused, s_prop, s_id_val, 0);
    let s_val = sb.expr_app(s_abs, s_ax_const);
    sb.decl_axiom(s_ax, &[], s_prop, false);
    sb.decl_thm(s_thm, &[], s_ty, s_val, &[s_thm]);
    let sorry_kp = dir.write_file("sorry_thm.kproof", &sb.finish(s_mod, &[s_thm]));

    let out_sorry_thm = run_bin(
        &[
            "--strict-arena",
            "--kproof",
            sorry_kp.to_str().unwrap(),
            "--allowed-axioms",
            "sorryAx",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out_sorry_thm.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out_sorry_thm.stderr)
    );
    let (_r_s, run_sorry_thm) = parse_first_run(&out_sorry_thm);
    assert_eq!(
        run_sorry_thm.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_sorry_thm
            .get("taint_reasons")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorry_axioms_present"])
    );
    assert_eq!(
        run_sorry_thm
            .get("sorry_declarations")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["SorryDep.UsesSorry"])
    );

    // Without --allowed-axioms allowing Evil.axiom/sorryAx, kernel rejects with axiom_policy_violation.
    let cheat_receipt = dir.path().join("cheat_rej.json");
    let out_cheat_rej = run_bin(
        &[
            "--strict-arena",
            "--kproof",
            cheating_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--receipt-out",
            cheat_receipt.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_cheat_rej.status.code(), Some(1));
    let cheat_rej_json = parse_json(&std::fs::read_to_string(&cheat_receipt).unwrap());
    assert_eq!(
        cheat_rej_json.get("verdict").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(
        cheat_rej_json.get("failure_kind").and_then(JsonVal::as_str),
        Some("axiom_policy_violation")
    );
}

#[test]
fn e2e_olean_policy_public_only_lazy_proofs_taint_monoid_and_diff_gates() {
    let dir = TempDir::new("olean-receipt-taint");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let e_prop = ob.expr_sort_prop();
    let n_q = ob.name(["Q"]);
    let n_x = ob.name(["x"]);
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let e_q_to_q = ob.expr_forall0(n_x, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_q, e_prop, e_q_to_q);
    let e_lam_x = ob.expr_lam0(n_x, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_q, e_prop, e_lam_x);
    let n_thm = ob.name(["ReceiptMod", "CleanThm"]);
    let d_thm = ob.thm_decl(n_thm, e_poly_id_ty, e_poly_id_val);
    write_olean_bytes(
        &lib,
        "ReceiptMod.Clean",
        &ob.finish_module(&[(n_thm, d_thm)]),
    );

    // 1. Default --olean uses OleanLibrary -> tainted_verified(olean_library_unsafe_skipped).
    let out_def = run_bin(
        &[
            "--olean",
            "ReceiptMod.Clean",
            "--lean-path",
            lib.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_def.status.code(), Some(0));
    let (_r0, run_def) = parse_first_run(&out_def);
    assert_eq!(
        run_def.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_def.get("taint_reasons").and_then(JsonVal::as_str_vec),
        Some(vec!["olean_library_unsafe_skipped"])
    );

    // 2. --strict-arena -> verified, empty taint_reasons.
    let out_strict = run_bin(
        &[
            "--strict-arena",
            "--olean",
            "ReceiptMod.Clean",
            "--lean-path",
            lib.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_strict.status.code(), Some(0));
    let (_r1, run_strict) = parse_first_run(&out_strict);
    assert_eq!(
        run_strict.get("verdict").and_then(JsonVal::as_str),
        Some("verified")
    );
    assert_eq!(
        run_strict
            .get("taint_reasons")
            .and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    // 3. --strict-arena --public-only (even with no .olean.private present) -> tainted_verified.
    let out_pub = run_bin(
        &[
            "--strict-arena",
            "--public-only",
            "--olean",
            "ReceiptMod.Clean",
            "--lean-path",
            lib.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_pub.status.code(), Some(0));
    let (_r2, run_pub) = parse_first_run(&out_pub);
    assert_eq!(
        run_pub.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_pub.get("taint_reasons").and_then(JsonVal::as_str_vec),
        Some(vec!["public_only_skipped_private"])
    );

    // 4a. Plain --strict-arena --lazy-proofs --json (without --receipt-out or --check-axioms-of)
    //     stays lightweight and omits target/input hashing while keeping verdict/taints.
    let out_lazy_plain = run_bin(
        &[
            "--strict-arena",
            "--lazy-proofs",
            "--olean",
            "ReceiptMod.Clean",
            "--lean-path",
            lib.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_lazy_plain.status.code(), Some(0));
    let (root_lazy_plain, run_lazy_plain) = parse_first_run(&out_lazy_plain);
    assert_eq!(
        run_lazy_plain.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_lazy_plain
            .get("taint_reasons")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["lazy_proofs_partial"])
    );
    let lazy_plain_receipt = root_lazy_plain.get("receipt").unwrap();
    assert_eq!(
        lazy_plain_receipt
            .get("targets")
            .and_then(JsonVal::as_array)
            .map(|a| a.len()),
        Some(0),
        "plain --lazy-proofs --json must skip full target hashing"
    );
    assert_eq!(
        lazy_plain_receipt
            .get("inputs")
            .and_then(JsonVal::as_array)
            .map(|a| a.len()),
        Some(0),
        "plain --lazy-proofs --json must skip input SHA-256 hashing"
    );

    // 4b. --strict-arena --lazy-proofs --receipt-out -> tainted_verified(lazy_proofs_partial), target preserved.
    let lazy_receipt_path = dir.path().join("lazy_receipt.json");
    let out_lazy = run_bin(
        &[
            "--strict-arena",
            "--lazy-proofs",
            "--olean",
            "ReceiptMod.Clean",
            "--lean-path",
            lib.to_str().unwrap(),
            "--receipt-out",
            lazy_receipt_path.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_lazy.status.code(), Some(0));
    let (root_lazy, run_lazy) = parse_first_run(&out_lazy);
    assert_eq!(
        run_lazy.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_lazy.get("taint_reasons").and_then(JsonVal::as_str_vec),
        Some(vec!["lazy_proofs_partial"])
    );
    assert_eq!(
        run_lazy.get("axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
    let lazy_receipt = root_lazy.get("receipt").unwrap();
    let lazy_targets = lazy_receipt
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap();
    assert!(
        lazy_targets
            .iter()
            .any(|t| t.get("name").and_then(JsonVal::as_str) == Some("ReceiptMod.CleanThm")),
        "lazy-proofs receipt must retain stripped theorem targets"
    );
    let lazy_receipt_file =
        parse_json(&std::fs::read_to_string(&lazy_receipt_path).expect("read lazy receipt"));
    let lazy_file_targets = lazy_receipt_file
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap();
    assert!(
        lazy_file_targets
            .iter()
            .any(|t| t.get("name").and_then(JsonVal::as_str) == Some("ReceiptMod.CleanThm")),
        "lazy-proofs --receipt-out file must retain stripped theorem targets"
    );

    // 5. E2E --diff-receipt Tier B (alpha-renamed binder -> different .kproof bytes, identical type_sha256)
    //    and Tier C (added theorem) vs Tier A (removed theorem, weakened policy).
    let build_single_thm_kp = |file: &str, binder_q: &str, binder_x: &str, include_second: bool| {
        let mut kb = KProofBuilder::new();
        let n_mod = kb.name_path(&["DiffGate"]);
        let k_thm_a = kb.name_path(&["Thm", "A"]);
        let k_q = kb.name_path(&[binder_q]);
        let k_x = kb.name_path(&[binder_x]);
        let k_prop = kb.expr_sort(0);
        let kb0 = kb.expr_bvar(0);
        let kb1 = kb.expr_bvar(1);
        let k_q2q = kb.expr_forall(k_x, kb0, kb1, 0);
        let k_ty = kb.expr_forall(k_q, k_prop, k_q2q, 0);
        let k_lamx = kb.expr_lam(k_x, kb0, kb0, 0);
        let k_val = kb.expr_lam(k_q, k_prop, k_lamx, 0);
        kb.decl_thm(k_thm_a, &[], k_ty, k_val, &[k_thm_a]);
        let mut roots = vec![k_thm_a];
        if include_second {
            let k_thm_b = kb.name_path(&["Thm", "B"]);
            kb.decl_thm(k_thm_b, &[], k_ty, k_val, &[k_thm_b]);
            roots.push(k_thm_b);
        }
        dir.write_file(file, &kb.finish(n_mod, &roots))
    };

    let kp_base = build_single_thm_kp("base.kproof", "Q", "x", false);
    let kp_alpha = build_single_thm_kp("alpha.kproof", "AlphaP", "AlphaY", false);
    let kp_ext = build_single_thm_kp("ext.kproof", "Q", "x", true);

    let r_base = dir.path().join("r_base.json");
    let r_alpha = dir.path().join("r_alpha.json");
    let r_ext = dir.path().join("r_ext.json");
    let r_weak = dir.path().join("r_weak.json");

    for (policy_flag, kp, rout) in [
        ("--strict-arena", &kp_base, &r_base),
        ("--strict-arena", &kp_alpha, &r_alpha),
        ("--strict-arena", &kp_ext, &r_ext),
        ("--allow-unsafe", &kp_base, &r_weak),
    ] {
        let out = run_bin(
            &[
                policy_flag,
                "--kproof",
                kp.to_str().unwrap(),
                "--receipt-out",
                rout.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(out.status.code(), Some(0));
    }

    // Alpha-renamed binder changes input file sha256 while preserving canonical type_sha256 -> Tier B pass.
    let diff_alpha = run_bin(
        &[
            "--diff-receipt",
            r_base.to_str().unwrap(),
            r_alpha.to_str().unwrap(),
            "--no-regressions",
        ],
        None,
    );
    assert_eq!(
        diff_alpha.status.code(),
        Some(0),
        "alpha-equivalent binder change must be Tier B (pass): {}",
        String::from_utf8_lossy(&diff_alpha.stdout)
    );

    // Added theorem Thm.B -> Tier C (pass under --no-regressions).
    let diff_add = run_bin(
        &[
            "--diff-receipt",
            r_base.to_str().unwrap(),
            r_ext.to_str().unwrap(),
            "--no-regressions",
        ],
        None,
    );
    assert_eq!(diff_add.status.code(), Some(0));

    // Removed theorem Thm.B -> Tier A regression (exit 1 under --no-regressions).
    let diff_remove = run_bin(
        &[
            "--diff-receipt",
            r_ext.to_str().unwrap(),
            r_base.to_str().unwrap(),
            "--no-regressions",
        ],
        None,
    );
    assert_eq!(diff_remove.status.code(), Some(1));

    // Weakened policy (--strict-arena -> --allow-unsafe) -> Tier A regression (exit 1).
    let diff_weak = run_bin(
        &[
            "--diff-receipt",
            r_base.to_str().unwrap(),
            r_weak.to_str().unwrap(),
            "--no-regressions",
        ],
        None,
    );
    assert_eq!(diff_weak.status.code(), Some(1));

    // Added axiom + sorryAx on identical target DiffGate.Thm.A -> Tier A regression (exit 1).
    let kp_sorry = {
        let mut kb = KProofBuilder::new();
        let n_mod = kb.name_path(&["DiffGate"]);
        let k_ax = kb.name_path(&["sorryAx"]);
        let k_thm_a = kb.name_path(&["Thm", "A"]);
        let k_unused = kb.name_path(&["_unused"]);
        let k_q = kb.name_path(&["Q"]);
        let k_x = kb.name_path(&["x"]);
        let k_prop = kb.expr_sort(0);
        let kb0 = kb.expr_bvar(0);
        let kb1 = kb.expr_bvar(1);
        let k_ax_const = kb.expr_const(k_ax, &[]);
        let k_q2q = kb.expr_forall(k_x, kb0, kb1, 0);
        let k_ty = kb.expr_forall(k_q, k_prop, k_q2q, 0);
        let k_lamx = kb.expr_lam(k_x, kb0, kb0, 0);
        let k_id = kb.expr_lam(k_q, k_prop, k_lamx, 0);
        let k_abs = kb.expr_lam(k_unused, k_prop, k_id, 0);
        let k_val = kb.expr_app(k_abs, k_ax_const);
        kb.decl_axiom(k_ax, &[], k_prop, false);
        kb.decl_thm(k_thm_a, &[], k_ty, k_val, &[k_thm_a]);
        dir.write_file("sorry_diff.kproof", &kb.finish(n_mod, &[k_thm_a]))
    };
    let r_sorry = dir.path().join("r_sorry.json");
    let out_sorry = run_bin(
        &[
            "--strict-arena",
            "--kproof",
            kp_sorry.to_str().unwrap(),
            "--allowed-axioms",
            "sorryAx",
            "--receipt-out",
            r_sorry.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(out_sorry.status.code(), Some(0));
    let diff_sorry = run_bin(
        &[
            "--diff-receipt",
            r_base.to_str().unwrap(),
            r_sorry.to_str().unwrap(),
            "--no-regressions",
        ],
        None,
    );
    assert_eq!(diff_sorry.status.code(), Some(1));
}

#[test]
fn stdin_io_error_exits_two_cleanly_without_abort() {
    let dir = TempDir::new("stdin-io-err");

    // Trigger a genuine OS `io::Error` from `io::stdin().read_to_end()`:
    // - On Unix, Rust's `std::io::Stdin` intentionally converts `EBADF` (e.g. from an `O_WRONLY`
    //   descriptor) into `Ok(0)` (EOF), so pass a directory fd (`File::open(dir)`), which makes
    //   `read(0, ...)` fail with `EISDIR` and propagate as an `io::Error`.
    // - On Windows, pass a write-only regular file handle, which makes `ReadFile` fail with
    //   `ERROR_ACCESS_DENIED`.
    for extra_args in [&[][..], &["--json"][..]] {
        #[cfg(unix)]
        let bad_stdin = fs::File::open(dir.path()).expect("open temp dir as failing Unix stdin");
        #[cfg(not(unix))]
        let bad_stdin = {
            let wo_path = dir.path().join("write_only_stdin.bin");
            fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&wo_path)
                .expect("open write-only file")
        };
        let mut cmd = Command::new(BIN);
        cmd.args(extra_args)
            .env_remove("IN")
            .env_remove("LEAN_PATH")
            .env_remove("LEAN_INIT_LIB")
            .stdin(Stdio::from(bad_stdin))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let out = cmd.output().expect("run fast-lean-kernel");
        assert_eq!(
            out.status.code(),
            Some(2),
            "args={extra_args:?}: stdin I/O error MUST exit cleanly with code 2 (not abort/SIGABRT!), status={:?} stdout={} stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!stderr.contains("panicked"), "stderr={stderr}");
        if extra_args.contains(&"--json") {
            let (_root, run) = parse_first_run(&out);
            assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(false));
            assert_eq!(
                run.get("outcome").and_then(JsonVal::as_str),
                Some("declined")
            );
            assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(2.0));
        }
    }
}

#[test]
fn io_error_exit_codes_and_compiler_axiom_precedence_harmonized_across_cli_modes() {
    let dir = TempDir::new("issue268-harmonize");
    let lib = dir.path().join("lib");
    write_olean_axioms(
        &lib,
        "Harm268.Base",
        &[],
        &["propext", "Lean.trustCompiler"],
    );

    let missing_kp = dir.path().join("missing_268.kproof");
    let missing_s = missing_kp.to_str().unwrap();
    let lib_s = lib.to_str().unwrap();

    // 1. Missing `.kproof` (`kproof_io`) consistently exits 2 (`declined`) across all CLI modes.
    for args in [
        vec!["--kproof", missing_s, "--json"],
        vec![
            "--olean",
            "Harm268.Base",
            "--lean-path",
            lib_s,
            "--kproof",
            missing_s,
            "--json",
        ],
        vec![
            "--olean",
            "Harm268.Base",
            "--lean-path",
            lib_s,
            "--lazy-proofs",
            "--kproof",
            missing_s,
            "--json",
        ],
    ] {
        let out = run_bin(&args, None);
        assert_eq!(
            out.status.code(),
            Some(2),
            "args={args:?}: kproof_io must exit 2, stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let (_root, run) = parse_first_run(&out);
        assert_eq!(
            run.get("outcome").and_then(JsonVal::as_str),
            Some("declined")
        );
        assert_eq!(run.get("exit_code").and_then(JsonVal::as_f64), Some(2.0));
    }

    // 2. Compiler-trust axiom (`Lean.trustCompiler`) + `--allowed-axioms propext` consistently
    //    returns `Declined` (exit 2) while still surfacing `disallowed_axioms: ["Lean.trustCompiler"]`
    //    across standalone `--kproof`, `--olean + --kproof`, and `--lazy-proofs --olean + --kproof`.
    let standalone_tc = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["HarmStandalone"]);
        let tc = b.name_path(&["Lean", "trustCompiler"]);
        let prop = b.expr_sort(0);
        b.decl_axiom(tc, &[], prop, false);
        dir.write_file("standalone_tc.kproof", &b.finish(m, &[tc]))
    };
    let uses_base_tc = dir.write_file(
        "uses_base_tc.kproof",
        &build_base_dep_kproof("HarmDelta", "thm", "Lean.trustCompiler", false),
    );

    for args in [
        vec![
            "--kproof",
            standalone_tc.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        vec![
            "--olean",
            "Harm268.Base",
            "--lean-path",
            lib_s,
            "--kproof",
            uses_base_tc.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        vec![
            "--olean",
            "Harm268.Base",
            "--lean-path",
            lib_s,
            "--lazy-proofs",
            "--kproof",
            uses_base_tc.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--json",
        ],
    ] {
        let out = run_bin(&args, None);
        assert_eq!(
            out.status.code(),
            Some(2),
            "args={args:?}: compiler axiom under StrictArena must DECLINE (exit 2), stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let (_root, run) = parse_first_run(&out);
        assert_eq!(
            run.get("outcome").and_then(JsonVal::as_str),
            Some("declined")
        );
        assert_eq!(
            run.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
            Some(vec!["Lean.trustCompiler"]),
            "args={args:?} run={run:?}"
        );
    }
}

#[test]
fn lazy_proofs_implicit_literal_axiom_closure_catches_lit_str_before_strip() {
    let dir = TempDir::new("issue268-lazy-lit-str");
    let lib = dir.path().join("lib");

    // Synthetic `.olean`:
    //   axiom Char : Type 0
    //   axiom List.{u} : Type u -> Type u
    //   axiom sorryAx : Prop
    //   inductive String : Type 0 | mk (xs : List.{0} Char) : String (+ String.rec)
    //   axiom String.raw : List.{0} Char -> String
    //   def String.ofList : List.{0} Char -> String := fun xs => let _ : Prop := sorryAx in String.raw xs
    //   theorem LazyStrThm : ∀ P : Prop, P -> P := let _s : String := "hi" in fun P h => h
    // Under `--lazy-proofs`, `LazyStrThm`'s proof body is stripped after Wave 0 verification,
    // so `LazyAxiomTracker::record_wave` MUST capture the implicit `LitStr -> String.ofList` edge
    // before stripping!
    let mut ob = OleanBuilder::new();
    let n_u = ob.name(["u"]);
    let n_motive = ob.name(["motive"]);
    let n_mk_case = ob.name(["mk"]);
    let n_t = ob.name(["t"]);
    let l_zero: u64 = 1; // Level.zero scalar
    let l_one = ob.ctor(1, &[l_zero], &[0; 8]); // Level.succ(Level.zero)
    let l_u = ob.ctor(4, &[n_u], &[0; 8]); // Level.param(u)
    let l_u_succ = ob.ctor(1, &[l_u], &[0; 8]); // Level.succ(u)
    let e_prop = ob.expr_sort_prop();
    let e_type0 = ob.ctor(3, &[l_one], &[0; 8]);
    let e_sort_u = ob.ctor(3, &[l_u], &[0; 8]);
    let e_type_u = ob.ctor(3, &[l_u_succ], &[0; 8]);
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let eb2 = ob.expr_bvar(2);

    let n_str = ob.name(["String"]);
    let n_str_mk = ob.name(["String", "mk"]);
    let n_str_rec = ob.name(["String", "rec"]);
    let n_char = ob.name(["Char"]);
    let n_list = ob.name(["List"]);
    let n_sorry = ob.name(["sorryAx"]);
    let n_raw = ob.name(["String", "raw"]);
    let n_of_list = ob.name(["String", "ofList"]);
    let n_thm = ob.name(["LazyStrThm"]);
    let n_p = ob.name(["P"]);
    let n_h = ob.name(["h"]);
    let n_a = ob.name(["a"]);
    let n_xs = ob.name(["xs"]);
    let n_tmp = ob.name(["tmp"]);

    let e_str = ob.expr_const0(n_str);
    let e_str_mk = ob.expr_const0(n_str_mk);
    let e_char = ob.expr_const0(n_char);
    let lvls_zero = ob.ctor(1, &[l_zero, 1], &[]);
    let e_list0 = ob.ctor(4, &[n_list, lvls_zero], &[0; 8]); // List.{0}
    let e_sorry = ob.expr_const0(n_sorry);
    let e_raw = ob.expr_const0(n_raw);

    let e_typeu_to_typeu = ob.expr_forall0(n_a, e_type_u, e_type_u);
    let e_list_char = ob.ctor(5, &[e_list0, e_char], &[0; 8]); // Expr.app (List.{0}) Char
    let e_list_char_to_str = ob.expr_forall0(n_xs, e_list_char, e_str);
    let e_raw_xs = ob.ctor(5, &[e_raw, eb1], &[0; 8]);
    let e_let_sorry = ob.ctor(
        8,
        &[n_tmp, e_prop, e_sorry, e_raw_xs],
        &[0, 0, 0, 0, 0, 0, 0, 0, 1],
    );
    let e_of_list_val = ob.expr_lam0(n_xs, e_list_char, e_let_sorry);

    // Genuine `String.rec.{u}`
    let str_motive_ty = ob.expr_forall0(n_t, e_str, e_sort_u);
    let str_mk_xs = ob.ctor(5, &[e_str_mk, eb0], &[0; 8]);
    let str_m_mk_xs = ob.ctor(5, &[eb1, str_mk_xs], &[0; 8]);
    let str_mk_minor = ob.expr_forall0(n_xs, e_list_char, str_m_mk_xs);
    let str_rec_ret = ob.ctor(5, &[eb2, eb0], &[0; 8]);
    let str_rec_t2 = ob.expr_forall0(n_t, e_str, str_rec_ret);
    let str_rec_t1 = ob.expr_forall0(n_mk_case, str_mk_minor, str_rec_t2);
    let str_rec_ty = ob.expr_forall0(n_motive, str_motive_ty, str_rec_t1);
    let str_mk_body = ob.ctor(5, &[eb1, eb0], &[0; 8]);
    let str_mk_rhs_2 = ob.expr_lam0(n_xs, e_list_char, str_mk_body);
    let str_mk_rhs_1 = ob.expr_lam0(n_mk_case, str_mk_minor, str_mk_rhs_2);
    let str_mk_rhs = ob.expr_lam0(n_motive, str_motive_ty, str_mk_rhs_1);

    let e_p_to_p = ob.expr_forall0(n_h, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_p, e_prop, e_p_to_p);
    let e_lam_h = ob.expr_lam0(n_h, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_p, e_prop, e_lam_h);
    let s_hi = ob.string("hi");
    let lit_hi = ob.ctor(1, &[s_hi], &[]); // Literal.strVal
    let e_lit_hi = ob.ctor(9, &[lit_hi], &[0; 8]); // Expr.lit
    let e_thm_val = ob.ctor(
        8,
        &[n_tmp, e_str, e_lit_hi, e_poly_id_val],
        &[0, 0, 0, 0, 0, 0, 0, 0, 1],
    );

    // DefnVal (tag 1 of ConstantInfo): common, value, hints=abbrev(scalar 3), safety=safe(byte 1), all
    let d_of_list = {
        let common = ob.ctor(0, &[n_of_list, 1, e_list_char_to_str], &[]);
        let all = ob.ctor(1, &[n_of_list, 1], &[]);
        // ReducibilityHints.abbrev = tag 1 -> scalar `(1 << 1) | 1 = 3`
        let val = ob.ctor(0, &[common, e_of_list_val, 3, all], &[1]);
        ob.ctor(1, &[val], &[])
    };

    let lp_u = ob.ctor(1, &[n_u, 1], &[]);
    let d_char = ob.axiom_decl(n_char, e_type0);
    let d_list = {
        let common = ob.ctor(0, &[n_list, lp_u, e_typeu_to_typeu], &[]);
        let val = ob.ctor(0, &[common], &[0]);
        ob.ctor(0, &[val], &[])
    };
    let d_sorry = ob.axiom_decl(n_sorry, e_prop);
    // Genuine `String` inductive block: InductVal (tag 5), CtorVal (tag 6), RecVal (tag 7)
    let all_str = ob.ctor(1, &[n_str, 1], &[]);
    let ctors_str = ob.ctor(1, &[n_str_mk, 1], &[]);
    let d_str = {
        let common = ob.ctor(0, &[n_str, 1, e_type0], &[]);
        let val = ob.ctor(0, &[common, 1, 1, all_str, ctors_str, 1], &[0, 0, 0]);
        ob.ctor(5, &[val], &[])
    };
    let d_str_mk = {
        let common = ob.ctor(0, &[n_str_mk, 1, e_list_char_to_str], &[]);
        // cidx=0 (1), num_params=0 (1), num_fields=1 (3)
        let val = ob.ctor(0, &[common, n_str, 1, 1, 3], &[0]);
        ob.ctor(6, &[val], &[])
    };
    let d_str_rec = {
        let common = ob.ctor(0, &[n_str_rec, lp_u, str_rec_ty], &[]);
        let rule = ob.ctor(0, &[n_str_mk, 3, str_mk_rhs], &[]);
        let rules = ob.ctor(1, &[rule, 1], &[]);
        // num_params=0(1), num_indices=0(1), num_motives=1(3), num_minors=1(3)
        let val = ob.ctor(0, &[common, all_str, 1, 1, 3, 3, rules], &[0, 0]);
        ob.ctor(7, &[val], &[])
    };
    let d_raw = ob.axiom_decl(n_raw, e_list_char_to_str);
    let d_thm = ob.thm_decl(n_thm, e_poly_id_ty, e_thm_val);

    let bytes = ob.finish_module(&[
        (n_char, d_char),
        (n_list, d_list),
        (n_sorry, d_sorry),
        (n_str, d_str),
        (n_str_mk, d_str_mk),
        (n_str_rec, d_str_rec),
        (n_raw, d_raw),
        (n_of_list, d_of_list),
        (n_thm, d_thm),
    ]);
    write_olean_bytes(&lib, "LazyLit268", &bytes);

    let out = run_bin(
        &[
            "--olean",
            "LazyLit268",
            "--lean-path",
            lib.to_str().unwrap(),
            "--lazy-proofs",
            "--check-axioms-of",
            "LazyStrThm",
            "--allowed-axioms",
            "String",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(1),
        "lazy-proofs must catch implicit LitStr -> String.ofList -> sorryAx before stripping! stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let (_root, run) = parse_first_run(&out);
    let disallowed = run
        .get("disallowed_axioms")
        .and_then(JsonVal::as_str_vec)
        .expect("disallowed_axioms");
    assert!(
        disallowed.contains(&"sorryAx"),
        "expected sorryAx in disallowed_axioms, got {disallowed:?}"
    );
}

#[test]
fn e2e_lazy_proofs_receipt_catches_lit_str_to_sorry_declarations() {
    let dir = TempDir::new("p0-2-lazy-lit-str-receipt");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let n_u = ob.name(["u"]);
    let n_motive = ob.name(["motive"]);
    let n_mk_case = ob.name(["mk"]);
    let n_t = ob.name(["t"]);
    let l_zero: u64 = 1;
    let l_one = ob.ctor(1, &[l_zero], &[0; 8]);
    let l_u = ob.ctor(4, &[n_u], &[0; 8]);
    let l_u_succ = ob.ctor(1, &[l_u], &[0; 8]);
    let e_prop = ob.expr_sort_prop();
    let e_type0 = ob.ctor(3, &[l_one], &[0; 8]);
    let e_sort_u = ob.ctor(3, &[l_u], &[0; 8]);
    let e_type_u = ob.ctor(3, &[l_u_succ], &[0; 8]);
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let eb2 = ob.expr_bvar(2);

    let n_str = ob.name(["String"]);
    let n_str_mk = ob.name(["String", "mk"]);
    let n_str_rec = ob.name(["String", "rec"]);
    let n_char = ob.name(["Char"]);
    let n_list = ob.name(["List"]);
    let n_sorry = ob.name(["sorryAx"]);
    let n_raw = ob.name(["String", "raw"]);
    let n_of_list = ob.name(["String", "ofList"]);
    let n_thm = ob.name(["LazyStrReceiptThm"]);
    let n_p = ob.name(["P"]);
    let n_h = ob.name(["h"]);
    let n_a = ob.name(["a"]);
    let n_xs = ob.name(["xs"]);
    let n_tmp = ob.name(["tmp"]);

    let e_str = ob.expr_const0(n_str);
    let e_str_mk = ob.expr_const0(n_str_mk);
    let e_char = ob.expr_const0(n_char);
    let lvls_zero = ob.ctor(1, &[l_zero, 1], &[]);
    let e_list0 = ob.ctor(4, &[n_list, lvls_zero], &[0; 8]);
    let e_sorry = ob.expr_const0(n_sorry);
    let e_raw = ob.expr_const0(n_raw);

    let e_typeu_to_typeu = ob.expr_forall0(n_a, e_type_u, e_type_u);
    let e_list_char = ob.ctor(5, &[e_list0, e_char], &[0; 8]);
    let e_list_char_to_str = ob.expr_forall0(n_xs, e_list_char, e_str);
    let e_raw_xs = ob.ctor(5, &[e_raw, eb1], &[0; 8]);
    let e_let_sorry = ob.ctor(
        8,
        &[n_tmp, e_prop, e_sorry, e_raw_xs],
        &[0, 0, 0, 0, 0, 0, 0, 0, 1],
    );
    let e_of_list_val = ob.expr_lam0(n_xs, e_list_char, e_let_sorry);

    let str_motive_ty = ob.expr_forall0(n_t, e_str, e_sort_u);
    let str_mk_xs = ob.ctor(5, &[e_str_mk, eb0], &[0; 8]);
    let str_m_mk_xs = ob.ctor(5, &[eb1, str_mk_xs], &[0; 8]);
    let str_mk_minor = ob.expr_forall0(n_xs, e_list_char, str_m_mk_xs);
    let str_rec_ret = ob.ctor(5, &[eb2, eb0], &[0; 8]);
    let str_rec_t2 = ob.expr_forall0(n_t, e_str, str_rec_ret);
    let str_rec_t1 = ob.expr_forall0(n_mk_case, str_mk_minor, str_rec_t2);
    let str_rec_ty = ob.expr_forall0(n_motive, str_motive_ty, str_rec_t1);
    let str_mk_body = ob.ctor(5, &[eb1, eb0], &[0; 8]);
    let str_mk_rhs_2 = ob.expr_lam0(n_xs, e_list_char, str_mk_body);
    let str_mk_rhs_1 = ob.expr_lam0(n_mk_case, str_mk_minor, str_mk_rhs_2);
    let str_mk_rhs = ob.expr_lam0(n_motive, str_motive_ty, str_mk_rhs_1);

    let e_p_to_p = ob.expr_forall0(n_h, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_p, e_prop, e_p_to_p);
    let e_lam_h = ob.expr_lam0(n_h, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_p, e_prop, e_lam_h);
    let s_hi = ob.string("hi");
    let lit_hi = ob.ctor(1, &[s_hi], &[]);
    let e_lit_hi = ob.ctor(9, &[lit_hi], &[0; 8]);
    let e_thm_val = ob.ctor(
        8,
        &[n_tmp, e_str, e_lit_hi, e_poly_id_val],
        &[0, 0, 0, 0, 0, 0, 0, 0, 1],
    );

    let d_of_list = {
        let common = ob.ctor(0, &[n_of_list, 1, e_list_char_to_str], &[]);
        let all = ob.ctor(1, &[n_of_list, 1], &[]);
        let val = ob.ctor(0, &[common, e_of_list_val, 3, all], &[1]);
        ob.ctor(1, &[val], &[])
    };
    let lp_u = ob.ctor(1, &[n_u, 1], &[]);
    let d_char = ob.axiom_decl(n_char, e_type0);
    let d_list = {
        let common = ob.ctor(0, &[n_list, lp_u, e_typeu_to_typeu], &[]);
        let val = ob.ctor(0, &[common], &[0]);
        ob.ctor(0, &[val], &[])
    };
    let d_sorry = ob.axiom_decl(n_sorry, e_prop);
    let all_str = ob.ctor(1, &[n_str, 1], &[]);
    let ctors_str = ob.ctor(1, &[n_str_mk, 1], &[]);
    let d_str = {
        let common = ob.ctor(0, &[n_str, 1, e_type0], &[]);
        let val = ob.ctor(0, &[common, 1, 1, all_str, ctors_str, 1], &[0, 0, 0]);
        ob.ctor(5, &[val], &[])
    };
    let d_str_mk = {
        let common = ob.ctor(0, &[n_str_mk, 1, e_list_char_to_str], &[]);
        let val = ob.ctor(0, &[common, n_str, 1, 1, 3], &[0]);
        ob.ctor(6, &[val], &[])
    };
    let d_str_rec = {
        let common = ob.ctor(0, &[n_str_rec, lp_u, str_rec_ty], &[]);
        let rule = ob.ctor(0, &[n_str_mk, 3, str_mk_rhs], &[]);
        let rules = ob.ctor(1, &[rule, 1], &[]);
        let val = ob.ctor(0, &[common, all_str, 1, 1, 3, 3, rules], &[0, 0]);
        ob.ctor(7, &[val], &[])
    };
    let d_raw = ob.axiom_decl(n_raw, e_list_char_to_str);
    let d_thm = ob.thm_decl(n_thm, e_poly_id_ty, e_thm_val);

    let bytes = ob.finish_module(&[
        (n_char, d_char),
        (n_list, d_list),
        (n_sorry, d_sorry),
        (n_str, d_str),
        (n_str_mk, d_str_mk),
        (n_str_rec, d_str_rec),
        (n_raw, d_raw),
        (n_of_list, d_of_list),
        (n_thm, d_thm),
    ]);
    write_olean_bytes(&lib, "LazyLitReceipt", &bytes);

    let receipt_rej_path = dir.path().join("lazy_str_rej_receipt.json");
    let out_rej = run_bin(
        &[
            "--strict-arena",
            "--lazy-proofs",
            "--olean",
            "LazyLitReceipt",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "Char,List,String.raw",
            "--receipt-out",
            receipt_rej_path.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(
        out_rej.status.code(),
        Some(1),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out_rej.stdout),
        String::from_utf8_lossy(&out_rej.stderr)
    );
    let (_root_rej, run_rej) = parse_first_run(&out_rej);
    assert_eq!(
        run_rej
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
    let rej_receipt = parse_json(&fs::read_to_string(&receipt_rej_path).expect("read rej receipt"));
    assert_eq!(
        rej_receipt.get("verdict").and_then(JsonVal::as_str),
        Some("rejected")
    );
    let rej_sorry_decls = rej_receipt
        .get("sorry_declarations")
        .and_then(JsonVal::as_str_vec)
        .expect("sorry_declarations");
    assert!(rej_sorry_decls.contains(&"LazyStrReceiptThm"));
    assert!(rej_sorry_decls.contains(&"String.ofList"));

    let receipt_path = dir.path().join("lazy_str_receipt.json");
    let out = run_bin(
        &[
            "--strict-arena",
            "--lazy-proofs",
            "--olean",
            "LazyLitReceipt",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "Char,List,String.raw,sorryAx",
            "--receipt-out",
            receipt_path.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let receipt = parse_json(&fs::read_to_string(&receipt_path).expect("read receipt"));
    assert_eq!(
        receipt.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    let taints = receipt
        .get("taint_reasons")
        .and_then(JsonVal::as_str_vec)
        .expect("taint_reasons");
    assert!(taints.contains(&"lazy_proofs_partial"), "{taints:?}");
    assert!(taints.contains(&"sorry_axioms_present"), "{taints:?}");
    assert!(taints.contains(&"permitted_extra_axioms"), "{taints:?}");
    let axioms = receipt
        .get("axioms")
        .and_then(JsonVal::as_str_vec)
        .expect("axioms");
    assert!(axioms.contains(&"sorryAx"), "missing sorryAx in {axioms:?}");
    let sorry_decls = receipt
        .get("sorry_declarations")
        .and_then(JsonVal::as_str_vec)
        .expect("sorry_declarations");
    assert!(
        sorry_decls.contains(&"LazyStrReceiptThm"),
        "expected LazyStrReceiptThm in sorry_declarations even after lazy strip, got {sorry_decls:?}"
    );
    assert!(sorry_decls.contains(&"String.ofList"));
}

#[test]
fn e2e_receipt_relative_symlinked_lean_path_captures_canonical_private_input() {
    struct OleanBaseBuilder(u64, Vec<u8>);
    impl OleanBaseBuilder {
        fn new(base: u64) -> Self {
            let mut b = vec![0u8; 96];
            b[..6].copy_from_slice(b"olean\x02");
            b[7..13].copy_from_slice(b"4.36.0");
            b[40..80].fill(b'a');
            b[80..88].copy_from_slice(&base.to_le_bytes());
            Self(base, b)
        }
        fn at(&self) -> u64 {
            self.0 + self.1.len() as u64
        }
        fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
            let at = self.at();
            let n = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
            self.1
                .extend([0, 0, 0, 0, n as u8, 0, fields.len() as u8, tag]);
            for &p in fields {
                self.1.extend(p.to_le_bytes());
            }
            self.1.extend(scalars);
            self.1.resize(self.1.len().next_multiple_of(8), 0);
            at
        }
        fn string(&mut self, s: &str) -> u64 {
            let at = self.at();
            self.1.extend([0, 0, 0, 0, 1, 0, 0, 249]);
            let n = s.len() as u64 + 1;
            for k in [n, n, s.chars().count() as u64] {
                self.1.extend(k.to_le_bytes());
            }
            self.1.extend(s.as_bytes());
            self.1.push(0);
            self.1.resize(self.1.len().next_multiple_of(8), 0);
            at
        }
        fn name(&mut self, segs: &[&str]) -> u64 {
            let mut p = 1;
            for seg in segs {
                let s = self.string(seg);
                p = self.ctor(1, &[p, s], &[0; 8]);
            }
            p
        }
        fn array(&mut self, fields: &[u64]) -> u64 {
            let p = self.at();
            let n = fields.len() as u64;
            self.1.extend([0, 0, 0, 0, 1, 0, 0, 246]);
            self.1.extend(n.to_le_bytes());
            self.1.extend(n.to_le_bytes());
            for &v in fields {
                self.1.extend(v.to_le_bytes());
            }
            p
        }
        fn poly_id_parts(&mut self) -> (u64, u64) {
            let e_prop = self.ctor(3, &[1], &[0; 8]);
            let n_p = self.name(&["P"]);
            let n_h = self.name(&["h"]);
            let eb0 = self.ctor(0, &[1], &[0; 8]);
            let eb1 = self.ctor(0, &[3], &[0; 8]);
            let inner_pi = self.ctor(7, &[n_h, eb0, eb1], &[0; 9]);
            let ty = self.ctor(7, &[n_p, e_prop, inner_pi], &[0; 9]);
            let inner_lam = self.ctor(6, &[n_h, eb0, eb0], &[0; 9]);
            let val = self.ctor(6, &[n_p, e_prop, inner_lam], &[0; 9]);
            (ty, val)
        }
        fn finish(mut self, names_vec: &[u64], consts_vec: &[u64]) -> Vec<u8> {
            let empty = self.array(&[]);
            let names = self.array(names_vec);
            let constants = self.array(consts_vec);
            let root = self.ctor(0, &[empty, names, constants, empty, empty], &[1]);
            self.1[88..96].copy_from_slice(&root.to_le_bytes());
            self.1
        }
    }

    let dir = TempDir::new("p1-2-priv-canon");
    let real_lib = dir.path().join("real_lib");
    let caller_cwd = dir.path().join("caller_cwd");
    fs::create_dir_all(real_lib.join("Mod")).unwrap();
    fs::create_dir_all(&caller_cwd).unwrap();

    // Public Mod.Sub (.olean, base 0x10000): declares `Mod.Sub.PubThm` (theorem).
    let mut pub_b = OleanBaseBuilder::new(0x10000);
    let n_pub = pub_b.name(&["Mod", "Sub", "PubThm"]);
    let (pub_ty, pub_val) = pub_b.poly_id_parts();
    let pub_common = pub_b.ctor(0, &[n_pub, 1, pub_ty], &[]);
    let pub_all = pub_b.ctor(1, &[n_pub, 1], &[]);
    let pub_thm_val = pub_b.ctor(0, &[pub_common, pub_val, pub_all], &[]);
    let d_pub = pub_b.ctor(2, &[pub_thm_val], &[]);
    let pub_bytes = pub_b.finish(&[n_pub], &[d_pub]);
    fs::write(real_lib.join("Mod/Sub.olean"), &pub_bytes).unwrap();

    // Private Mod.Sub (.olean.private, base 0x40000): adds `Mod.Sub.PrivThm` (theorem).
    let mut priv_b = OleanBaseBuilder::new(0x40000);
    let n_priv = priv_b.name(&["Mod", "Sub", "PrivThm"]);
    let (priv_ty, priv_val) = priv_b.poly_id_parts();
    let priv_common = priv_b.ctor(0, &[n_priv, 1, priv_ty], &[]);
    let priv_all = priv_b.ctor(1, &[n_priv, 1], &[]);
    let priv_thm_val = priv_b.ctor(0, &[priv_common, priv_val, priv_all], &[]);
    let d_priv = priv_b.ctor(2, &[priv_thm_val], &[]);
    let priv_bytes = priv_b.finish(&[n_priv], &[d_priv]);
    fs::write(real_lib.join("Mod/Sub.olean.private"), &priv_bytes).unwrap();

    #[cfg(unix)]
    let rel_lean_path = {
        let link = caller_cwd.join("sym_lib");
        std::os::unix::fs::symlink(&real_lib, &link).unwrap();
        "./sym_lib"
    };
    #[cfg(not(unix))]
    let rel_lean_path = "../real_lib";

    let receipt_path = dir.path().join("priv_receipt.json");
    let out = Command::new(BIN)
        .current_dir(&caller_cwd)
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB")
        .args([
            "--strict-arena",
            "--olean",
            "Mod.Sub",
            "--lean-path",
            rel_lean_path,
            "--receipt-out",
            receipt_path.to_str().unwrap(),
            "--json",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn fast-lean-kernel");
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let receipt = parse_json(&fs::read_to_string(&receipt_path).expect("read receipt"));
    assert_eq!(
        receipt.get("verdict").and_then(JsonVal::as_str),
        Some("verified")
    );
    let inputs = receipt
        .get("inputs")
        .and_then(JsonVal::as_array)
        .expect("inputs");
    let input_pairs: Vec<(&str, &str)> = inputs
        .iter()
        .map(|v| {
            (
                v.get("kind").and_then(JsonVal::as_str).unwrap(),
                v.get("path").and_then(JsonVal::as_str).unwrap(),
            )
        })
        .collect();
    assert_eq!(
        input_pairs,
        vec![
            ("olean", "Mod/Sub.olean"),
            ("olean_private", "Mod/Sub.olean.private"),
        ],
        "expected canonical olean + olean_private inputs, got {input_pairs:?}"
    );
}

#[test]
fn e2e_olean_and_kproof_subset_or_empty_root_names_cannot_bypass_audit() {
    let dir = TempDir::new("p0-1-kproof-roots-bypass");
    let lib = dir.path().join("lib");
    write_olean_axioms(&lib, "BaseMod246", &[], &["propext", "sorryAx"]);

    // Case A: `.kproof` overlay defines BOTH `Delta.CleanThm` (uses propext only) AND
    // `Delta.SneakySorry` (uses `sorryAx`), but sets `.kproof` footer roots = `[Delta.CleanThm]`.
    let subset_kp = {
        let mut kb = KProofBuilder::new();
        let n_mod = kb.name_path(&["Delta", "Subset"]);
        let n_propext = kb.name_path(&["propext"]);
        let n_sorry = kb.name_path(&["sorryAx"]);
        let n_clean = kb.name_path(&["Delta", "CleanThm"]);
        let n_sneaky = kb.name_path(&["Delta", "SneakySorry"]);
        let n_x = kb.name_path(&["x"]);
        let n_unused = kb.name_path(&["_unused"]);
        let eb0 = kb.expr_bvar(0);
        let e_prop = kb.expr_sort(0);
        let e_propext = kb.expr_const(n_propext, &[]);
        let e_sorry = kb.expr_const(n_sorry, &[]);
        let e_imp = kb.expr_forall(n_x, e_propext, e_propext, 0);
        let e_id = kb.expr_lam(n_x, e_propext, eb0, 0);
        let e_abs = kb.expr_lam(n_unused, e_prop, e_id, 0);
        let e_sneaky_val = kb.expr_app(e_abs, e_sorry);

        kb.decl_thm(n_clean, &[], e_imp, e_id, &[n_clean]);
        kb.decl_thm(n_sneaky, &[], e_imp, e_sneaky_val, &[n_sneaky]);
        dir.write_file("subset.kproof", &kb.finish(n_mod, &[n_clean]))
    };

    let r_rej = dir.path().join("r_subset_rej.json");
    let out_rej = run_bin(
        &[
            "--strict-arena",
            "--olean",
            "BaseMod246",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            subset_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--receipt-out",
            r_rej.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(
        out_rej.status.code(),
        Some(1),
        "disjoint delta theorem with sorryAx must NOT bypass --allowed-axioms: stdout={}",
        String::from_utf8_lossy(&out_rej.stdout)
    );
    let receipt_rej = parse_json(&fs::read_to_string(&r_rej).unwrap());
    assert_eq!(
        receipt_rej.get("verdict").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert!(receipt_rej
        .get("axioms")
        .and_then(JsonVal::as_str_vec)
        .unwrap()
        .contains(&"sorryAx"));
    assert_eq!(
        receipt_rej
            .get("sorry_declarations")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Delta.SneakySorry"])
    );

    // Explicit `--check-axioms-of Delta.CleanThm`: target_roots must stay strictly scoped to
    // audited roots (`Delta.CleanThm` only, never attesting unaudited `Delta.SneakySorry`).
    let r_scoped = dir.path().join("r_subset_scoped.json");
    let out_scoped = run_bin(
        &[
            "--strict-arena",
            "--olean",
            "BaseMod246",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            subset_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--check-axioms-of",
            "Delta.CleanThm",
            "--receipt-out",
            r_scoped.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(
        out_scoped.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out_scoped.stdout),
        String::from_utf8_lossy(&out_scoped.stderr)
    );
    let receipt_scoped = parse_json(&fs::read_to_string(&r_scoped).unwrap());
    let scoped_targets: Vec<&str> = receipt_scoped
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .map(|t| t.get("name").and_then(JsonVal::as_str).unwrap())
        .collect();
    assert_eq!(scoped_targets, vec!["Delta.CleanThm"]);

    // Case B: `.kproof` overlay with EMPTY footer roots `&[]` and `Delta.EmptyRootSorry`.
    let empty_roots_kp = {
        let mut kb = KProofBuilder::new();
        let n_mod = kb.name_path(&["Delta", "EmptyRoots"]);
        let n_propext = kb.name_path(&["propext"]);
        let n_sorry = kb.name_path(&["sorryAx"]);
        let n_thm = kb.name_path(&["Delta", "EmptyRootSorry"]);
        let n_x = kb.name_path(&["x"]);
        let n_unused = kb.name_path(&["_unused"]);
        let eb0 = kb.expr_bvar(0);
        let e_prop = kb.expr_sort(0);
        let e_propext = kb.expr_const(n_propext, &[]);
        let e_sorry = kb.expr_const(n_sorry, &[]);
        let e_imp = kb.expr_forall(n_x, e_propext, e_propext, 0);
        let e_id = kb.expr_lam(n_x, e_propext, eb0, 0);
        let e_abs = kb.expr_lam(n_unused, e_prop, e_id, 0);
        let e_val = kb.expr_app(e_abs, e_sorry);

        kb.decl_thm(n_thm, &[], e_imp, e_val, &[n_thm]);
        dir.write_file("empty_roots.kproof", &kb.finish(n_mod, &[]))
    };
    let r_empty = dir.path().join("r_empty_roots.json");
    let out_empty = run_bin(
        &[
            "--strict-arena",
            "--olean",
            "BaseMod246",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            empty_roots_kp.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--receipt-out",
            r_empty.to_str().unwrap(),
            "--json",
        ],
        None,
    );
    assert_eq!(out_empty.status.code(), Some(1));
    let receipt_empty = parse_json(&fs::read_to_string(&r_empty).unwrap());
    assert_eq!(
        receipt_empty.get("verdict").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert!(receipt_empty
        .get("axioms")
        .and_then(JsonVal::as_str_vec)
        .unwrap()
        .contains(&"sorryAx"));
    assert_eq!(
        receipt_empty
            .get("sorry_declarations")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Delta.EmptyRootSorry"])
    );
    let empty_targets: Vec<&str> = receipt_empty
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .map(|t| t.get("name").and_then(JsonVal::as_str).unwrap())
        .collect();
    assert!(empty_targets.contains(&"Delta.EmptyRootSorry"));
}

/// Red-Before-Fix regression for IND-202(c) & #367:
/// Standalone `--kproof --allow-unsafe` MUST STILL enforce `enforce_kproof_compiler_axiom_gate`
/// and decline `Lean.trustCompiler`, `Lean.ofReduceBool`, and `Lean.ofReduceNat` with exit 2
/// in both consuming and non-consuming (`--verify-builtins`) `RunMode::KProof` paths.
#[test]
fn ind202_standalone_kproof_allow_unsafe_declines_compiler_axioms() {
    let dir = TempDir::new("ind202-kproof-compiler-gate");
    for (label, segs) in [
        ("trust", &["Lean", "trustCompiler"][..]),
        ("bool", &["Lean", "ofReduceBool"][..]),
        ("nat", &["Lean", "ofReduceNat"][..]),
    ] {
        let mut b = KProofBuilder::new();
        let n_mod = b.name_path(&["CompilerMod"]);
        let n_ax = b.name_path(segs);
        let e_prop = b.expr_sort(0);
        b.decl_axiom(n_ax, &[], e_prop, false);
        let kp = dir.write_file(&format!("{label}.kproof"), &b.finish(n_mod, &[n_ax]));
        let kp_s = kp.to_str().unwrap();

        // Consuming path (`can_consume == true`: `--kproof --allow-unsafe --json`)
        let out1 = run_bin(&["--kproof", kp_s, "--allow-unsafe", "--json"], None);
        assert_eq!(
            out1.status.code(),
            Some(2),
            "standalone --kproof --allow-unsafe must decline {segs:?} (consuming), stdout={} stderr={}",
            String::from_utf8_lossy(&out1.stdout),
            String::from_utf8_lossy(&out1.stderr),
        );
        let (_r1, run1) = parse_first_run(&out1);
        assert_eq!(
            run1.get("outcome").and_then(JsonVal::as_str),
            Some("declined")
        );

        // Consuming path with `--verify-builtins` (`can_consume == true` since #387)
        let out2 = run_bin(
            &[
                "--kproof",
                kp_s,
                "--allow-unsafe",
                "--verify-builtins",
                "--json",
            ],
            None,
        );
        assert_eq!(
            out2.status.code(),
            Some(2),
            "standalone --kproof --allow-unsafe --verify-builtins must decline {segs:?} (consuming), stdout={} stderr={}",
            String::from_utf8_lossy(&out2.stdout),
            String::from_utf8_lossy(&out2.stderr),
        );
        let (_r2, run2) = parse_first_run(&out2);
        assert_eq!(
            run2.get("outcome").and_then(JsonVal::as_str),
            Some("declined")
        );

        // Large watched-builtins transitive closure (> 16_384 decls) now stays on the zero-copy
        // consuming path (`check_arena_v2_consuming_with_post_check`) and must still decline
        // compiler axioms cleanly.
        if label == "trust" {
            let mut b_nc = KProofBuilder::new();
            let n_mod_nc = b_nc.name_path(&["CompilerModNonConsuming"]);
            let n_ax_nc = b_nc.name_path(segs);
            let e_prop_nc = b_nc.expr_sort(0);
            let n_h0 = b_nc.name_path(&["H0"]);
            b_nc.decl_axiom(n_h0, &[], e_prop_nc, false);
            let e_h0 = b_nc.expr_const(n_h0, &[]);
            let mut prev = e_h0;
            for i in 1..=16_390u32 {
                let ni = b_nc.name_path(&[&format!("H{i}")]);
                let val_i = b_nc.expr_forall(0, prev, e_h0, 0);
                b_nc.decl_defn_abbrev(ni, &[], e_prop_nc, val_i);
                prev = b_nc.expr_const(ni, &[]);
            }
            let n_dec = b_nc.name_path(&["Decidable"]);
            b_nc.decl_defn_abbrev(n_dec, &[], e_prop_nc, prev);
            b_nc.decl_axiom(n_ax_nc, &[], e_prop_nc, false);
            let kp_nc = dir.write_file(
                "trust_non_consuming.kproof",
                &b_nc.finish(n_mod_nc, &[n_dec, n_ax_nc]),
            );
            let out3 = run_bin(
                &[
                    "--kproof",
                    kp_nc.to_str().unwrap(),
                    "--allow-unsafe",
                    "--verify-builtins",
                    "--json",
                ],
                None,
            );
            assert_eq!(
                out3.status.code(),
                Some(2),
                "standalone --kproof --allow-unsafe --verify-builtins (non-consuming fallback) must decline {segs:?}, stdout={} stderr={}",
                String::from_utf8_lossy(&out3.stdout),
                String::from_utf8_lossy(&out3.stderr),
            );
            let (_r3, run3) = parse_first_run(&out3);
            assert_eq!(
                run3.get("outcome").and_then(JsonVal::as_str),
                Some("declined")
            );
        }
    }
}

#[test]
fn issue419_snapshot_out_verify_builtins_rejects_forged_nat() {
    let dir = TempDir::new("issue419-snap-out-verify-builtins");
    dir.write_file(
        "ForgedNat.olean",
        &OleanBuilder::build_axioms_module(&[], [("Nat", None)]),
    );
    let snap_path = dir.path().join("should_not_exist.flksnap");
    let out = run_bin(
        &[
            "--olean",
            "ForgedNat",
            "--lean-path",
            dir.path().to_str().unwrap(),
            "--snapshot-out",
            snap_path.to_str().unwrap(),
            "--verify-builtins",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(1),
        "non-consuming --snapshot-out --verify-builtins must reject forged Nat, stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let (_, run) = parse_first_run(&out);
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    let err = run.get("error").and_then(JsonVal::as_str).unwrap_or("");
    assert!(
        err.contains("BUILTIN_PIN_VIOLATION"),
        "expected BUILTIN_PIN_VIOLATION, got {err:?}"
    );
    assert!(
        !snap_path.exists(),
        "rejected --snapshot-out run must not materialize snapshot file"
    );
}

#[test]
fn issue387_verify_builtins_consuming_mode_preserves_error_precedence() {
    let dir = TempDir::new("issue387-verify-builtins-precedence");
    // 1. Valid kernel arena with a forged `Nat` axiom (`Nat : Prop`) MUST be rejected by
    //    `--verify-builtins` in consuming mode.
    let mut b_forged = KProofBuilder::new();
    let n_mod = b_forged.name_path(&["ForgedNatMod"]);
    let n_nat = b_forged.name_path(&["Nat"]);
    let e_prop = b_forged.expr_sort(0);
    b_forged.decl_axiom(n_nat, &[], e_prop, false);
    let kp_forged = dir.write_file("forged_nat.kproof", &b_forged.finish(n_mod, &[n_nat]));
    let out_forged = run_bin(
        &[
            "--kproof",
            kp_forged.to_str().unwrap(),
            "--verify-builtins",
            "--json",
        ],
        None,
    );
    assert_eq!(out_forged.status.code(), Some(1));
    let (_r_f, run_f) = parse_first_run(&out_forged);
    assert_eq!(
        run_f.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    let forged_err = run_f.get("error").and_then(JsonVal::as_str).unwrap_or("");
    assert!(
        forged_err.contains("BUILTIN") || forged_err.contains("NAT") || forged_err.contains("Nat"),
        "expected builtin pin rejection error, got {forged_err:?}"
    );

    // 2. Ill-typed theorem + forged `Nat` axiom: kernel rejection (`TYPE_MISMATCH`) MUST still
    //    take precedence over `--verify-builtins` in consuming mode.
    let mut b_both = KProofBuilder::new();
    let n_mod2 = b_both.name_path(&["BothBadMod"]);
    let n_nat2 = b_both.name_path(&["Nat"]);
    let n_bad_thm = b_both.name_path(&["bad_thm"]);
    let e_prop2 = b_both.expr_sort(0);
    let e_nat2 = b_both.expr_const(n_nat2, &[]);
    b_both.decl_axiom(n_nat2, &[], e_prop2, false);
    // `bad_thm : Nat := Prop` (type mismatch: `Prop : Type 0`, not `Nat`!)
    b_both.decl_thm(n_bad_thm, &[], e_nat2, e_prop2, &[n_bad_thm]);
    let kp_both = dir.write_file("both_bad.kproof", &b_both.finish(n_mod2, &[n_bad_thm]));
    let out_both = run_bin(
        &[
            "--kproof",
            kp_both.to_str().unwrap(),
            "--verify-builtins",
            "--json",
        ],
        None,
    );
    assert_eq!(out_both.status.code(), Some(1));
    let (_r_b, run_b) = parse_first_run(&out_both);
    let both_err = run_b.get("error").and_then(JsonVal::as_str).unwrap_or("");
    assert!(
        both_err.contains("TYPE_MISMATCH"),
        "kernel TYPE_MISMATCH must take precedence over --verify-builtins in consuming mode, got {both_err:?}"
    );

    // 3. NDJSON consuming-mode `--verify-builtins` with forged `Nat` axiom MUST also reject.
    let ndjson_forged = dir.write_file(
        "forged_nat.ndjson",
        concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
        )
        .as_bytes(),
    );
    let out_ndj = run_bin(
        &[
            ndjson_forged.to_str().unwrap(),
            "--strict-arena",
            "--verify-builtins",
            "--json",
        ],
        None,
    );
    assert_eq!(out_ndj.status.code(), Some(1));
    let (_r_n, run_n) = parse_first_run(&out_ndj);
    let ndj_err = run_n.get("error").and_then(JsonVal::as_str).unwrap_or("");
    assert!(
        ndj_err.contains("BUILTIN_PIN_VIOLATION"),
        "NDJSON consuming --verify-builtins must reject forged Nat, got {ndj_err:?}"
    );
}

#[test]
fn issue387_p0_unverified_malicious_nat_add_and_overflow_recursor_rejected_without_hang_or_abort() {
    let dir = TempDir::new("issue387-p0-unverified-audit");

    // Canonical Nat inductive header prefix in lean4export v3.1.0 NDJSON.
    let nat_prefix = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"zero\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":1,\"str\":\"succ\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":1,\"str\":\"add\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"il\":2,\"param\":6}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"ie\":2,\"sort\":2}\n",
        "{\"ie\":3,\"const\":{\"name\":1,\"us\":[]}}\n",
        "{\"ie\":4,\"forallE\":{\"name\":7,\"type\":3,\"body\":3,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":5,\"forallE\":{\"name\":7,\"type\":3,\"body\":4,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":6,\"bvar\":0}\n",
        "{\"ie\":7,\"app\":{\"fn\":6,\"arg\":6}}\n",
        "{\"ie\":8,\"lam\":{\"name\":7,\"type\":3,\"body\":7,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":9,\"app\":{\"fn\":8,\"arg\":8}}\n",
        "{\"ie\":10,\"lam\":{\"name\":7,\"type\":3,\"body\":9,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":11,\"lam\":{\"name\":7,\"type\":3,\"body\":10,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":12,\"const\":{\"name\":2,\"us\":[]}}\n",
        "{\"ie\":13,\"const\":{\"name\":3,\"us\":[]}}\n",
        "{\"ie\":14,\"const\":{\"name\":5,\"us\":[]}}\n",
        "{\"ie\":15,\"bvar\":1}\n",
        "{\"ie\":16,\"app\":{\"fn\":13,\"arg\":15}}\n",
        "{\"ie\":17,\"app\":{\"fn\":14,\"arg\":16}}\n",
        "{\"ie\":18,\"app\":{\"fn\":17,\"arg\":6}}\n",
        "{\"ie\":19,\"lam\":{\"name\":7,\"type\":3,\"body\":18,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":20,\"lam\":{\"name\":7,\"type\":3,\"body\":19,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":21,\"forallE\":{\"name\":7,\"type\":3,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":22,\"app\":{\"fn\":6,\"arg\":12}}\n",
        "{\"ie\":23,\"bvar\":2}\n",
        "{\"ie\":24,\"app\":{\"fn\":13,\"arg\":15}}\n",
        "{\"ie\":25,\"app\":{\"fn\":23,\"arg\":24}}\n",
        "{\"ie\":26,\"app\":{\"fn\":23,\"arg\":15}}\n",
        "{\"ie\":27,\"forallE\":{\"name\":7,\"type\":26,\"body\":25,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":28,\"forallE\":{\"name\":7,\"type\":3,\"body\":27,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":29,\"bvar\":3}\n",
        "{\"ie\":30,\"app\":{\"fn\":29,\"arg\":6}}\n",
        "{\"ie\":31,\"forallE\":{\"name\":7,\"type\":3,\"body\":30,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":32,\"forallE\":{\"name\":7,\"type\":28,\"body\":31,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":33,\"forallE\":{\"name\":7,\"type\":22,\"body\":32,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":34,\"forallE\":{\"name\":7,\"type\":21,\"body\":33,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":35,\"lam\":{\"name\":7,\"type\":22,\"body\":6,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":36,\"lam\":{\"name\":7,\"type\":21,\"body\":35,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":37,\"lam\":{\"name\":7,\"type\":28,\"body\":15,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":38,\"lam\":{\"name\":7,\"type\":22,\"body\":37,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":39,\"lam\":{\"name\":7,\"type\":21,\"body\":38,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":40,\"bvar\":4}\n",
        "{\"ie\":41,\"app\":{\"fn\":40,\"arg\":15}}\n",
        "{\"ie\":42,\"app\":{\"fn\":41,\"arg\":6}}\n",
        "{\"ie\":43,\"lam\":{\"name\":7,\"type\":3,\"body\":42,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":44,\"lam\":{\"name\":7,\"type\":28,\"body\":43,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":45,\"lam\":{\"name\":7,\"type\":22,\"body\":44,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":46,\"lam\":{\"name\":7,\"type\":21,\"body\":45,\"binderInfo\":\"default\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":1,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[1],\"ctors\":[2,3],\"numNested\":0,\"isRec\":true,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":2,\"levelParams\":[],\"type\":3,\"induct\":1,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false},{\"name\":3,\"levelParams\":[],\"type\":4,\"induct\":1,\"cidx\":1,\"numParams\":0,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":4,\"levelParams\":[6],\"type\":34,\"all\":[1],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":2,\"rules\":[{\"ctor\":2,\"nfields\":0,\"rhs\":39},{\"ctor\":3,\"nfields\":1,\"rhs\":46}],\"k\":false,\"isUnsafe\":false}]}}\n",
    );

    // PoC 1: Ω = (λ x : Nat => x x)(λ x : Nat => x x) inside `Nat.add` must be rejected by the
    // kernel cleanly (exit 1) without hanging inside `AuditEval`.
    let poc1 = format!(
        "{nat_prefix}{{\"def\":{{\"name\":5,\"levelParams\":[],\"type\":5,\"value\":11,\"hints\":{{\"regular\":1}},\"safety\":\"safe\",\"all\":[5]}}}}\n"
    );
    let f1 = dir.write_file("poc1_omega_nat_add.ndjson", poc1.as_bytes());
    let out1 = run_bin(
        &[f1.to_str().unwrap(), "--strict-arena", "--verify-builtins"],
        None,
    );
    assert_eq!(
        out1.status.code(),
        Some(1),
        "PoC 1 (Ω Nat.add) must cleanly exit 1 without hang: stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // PoC 2: Self-recursive `Nat.add x y := Nat.add (Nat.succ x) y` must be rejected by the kernel
    // cleanly (exit 1) without OOM SIGABRT inside `AuditEval`.
    let poc2 = format!(
        "{nat_prefix}{{\"def\":{{\"name\":5,\"levelParams\":[],\"type\":5,\"value\":20,\"hints\":{{\"regular\":1}},\"safety\":\"safe\",\"all\":[5]}}}}\n"
    );
    let f2 = dir.write_file("poc2_selfrec_nat_add.ndjson", poc2.as_bytes());
    let out2 = run_bin(
        &[f2.to_str().unwrap(), "--strict-arena", "--verify-builtins"],
        None,
    );
    assert_eq!(
        out2.status.code(),
        Some(1),
        "PoC 2 (self-rec Nat.add) must cleanly exit 1 without OOM abort: stderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );

    // PoC 3: Forged `Recursor` with `num_params = u32::MAX, num_indices = 2` invoked by `Nat.add`
    // must be rejected cleanly (exit 1) without release wraparound OOB SIGABRT.
    let poc3 = format!(
        concat!(
            "{}",
            "{{\"in\":8,\"str\":{{\"pre\":0,\"str\":\"Bad\"}}}}\n",
            "{{\"in\":9,\"str\":{{\"pre\":8,\"str\":\"rec\"}}}}\n",
            "{{\"ie\":47,\"const\":{{\"name\":9,\"us\":[]}}}}\n",
            "{{\"ie\":48,\"app\":{{\"fn\":47,\"arg\":12}}}}\n",
            "{{\"ie\":49,\"app\":{{\"fn\":48,\"arg\":12}}}}\n",
            "{{\"ie\":50,\"lam\":{{\"name\":7,\"type\":3,\"body\":49,\"binderInfo\":\"default\"}}}}\n",
            "{{\"ie\":51,\"lam\":{{\"name\":7,\"type\":3,\"body\":50,\"binderInfo\":\"default\"}}}}\n",
            "{{\"inductive\":{{\"types\":[{{\"name\":8,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[8],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}}],\"ctors\":[],\"recs\":[{{\"name\":9,\"levelParams\":[],\"type\":5,\"all\":[8],\"numParams\":4294967295,\"numIndices\":2,\"numMotives\":0,\"numMinors\":0,\"rules\":[{{\"ctor\":2,\"nfields\":0,\"rhs\":12}}],\"k\":false,\"isUnsafe\":false}}]}}}}\n",
            "{{\"def\":{{\"name\":5,\"levelParams\":[],\"type\":5,\"value\":51,\"hints\":{{\"regular\":1}},\"safety\":\"safe\",\"all\":[5]}}}}\n",
        ),
        nat_prefix
    );
    let f3 = dir.write_file("poc3_overflow_rec_nat_add.ndjson", poc3.as_bytes());
    let out3 = run_bin(
        &[f3.to_str().unwrap(), "--strict-arena", "--verify-builtins"],
        None,
    );
    assert_eq!(
        out3.status.code(),
        Some(1),
        "PoC 3 (RecEntry::major overflow) must cleanly exit 1 without SIGABRT: stderr={}",
        String::from_utf8_lossy(&out3.stderr)
    );
}
