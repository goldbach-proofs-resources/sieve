//! Unit tests for `flk-cli` argument parsing, reporting, NDJSON, and daemon helpers.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(feature = "builtins-audit")]
use flk_builtins_audit::verify_builtins;
use flk_frontend::axiom_audit::{
    collect_sorry_declarations_with_lazy, collect_transitive_axioms_with_lazy, LazyAxiomTracker,
};
use flk_frontend::daemon::{CheckOutcome, CheckRequest, CheckResponse, DaemonBackend};
use flk_frontend::receipt::{FailureKind, Verdict, VerificationTaint};
use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{Decl, KernelError, KernelOutcome, NameId};
use flk_kernel::decl::{CheckConfig, CheckStats};
use flk_kernel::{CheckPolicy, V2Session};

use crate::args::*;
use crate::daemon::*;
use crate::ndjson::*;
use crate::report::*;

#[test]
fn push_split_paths_handles_colon_semicolon_and_empty_segments() {
    let mut roots = Vec::new();
    #[cfg(not(windows))]
    push_split_paths(&mut roots, std::ffi::OsStr::new("dir1:dir2::dir3"));
    push_split_paths(&mut roots, std::ffi::OsStr::new("dir4;dir5;"));
    push_split_paths(&mut roots, std::ffi::OsStr::new(""));
    #[cfg(not(windows))]
    assert_eq!(
        roots,
        vec![
            PathBuf::from("dir1"),
            PathBuf::from("dir2"),
            PathBuf::from("dir3"),
            PathBuf::from("dir4"),
            PathBuf::from("dir5"),
        ]
    );
    #[cfg(windows)]
    assert_eq!(roots, vec![PathBuf::from("dir4"), PathBuf::from("dir5")]);
}

#[test]
fn parse_args_supports_kproof_allowed_axioms_and_conflicts() {
    let args = [
        "--olean",
        "Init.Core",
        "--kproof",
        "a.kproof",
        "--kproof=b.kproof",
        "--allowed-axioms",
        "propext, Classical.choice",
        "--allowed-axioms=Quot.sound,propext",
        "--check-axioms-of",
        "Nat.add_comm",
        "--check-axioms-of=Nat.mul_comm",
        "--check-axioms-of",
        "Nat.add_comm",
        "--verify-builtins",
        "--json",
    ]
    .into_iter()
    .map(String::from);
    let parsed = parse_args_from(args).expect("valid args");
    assert!(parsed.verify_builtins);
    assert_eq!(parsed.olean_modules, vec!["Init.Core"]);
    assert_eq!(parsed.kproof_files, vec!["a.kproof", "b.kproof"]);
    assert_eq!(
        parsed.allowed_axioms,
        Some(vec![
            "propext".to_string(),
            "Classical.choice".to_string(),
            "Quot.sound".to_string(),
        ])
    );
    assert_eq!(
        parsed.check_axioms_of,
        vec!["Nat.add_comm".to_string(), "Nat.mul_comm".to_string()]
    );
    assert!(parsed.json);

    let empty_allow = parse_args_from(
        ["--kproof", "a.kproof", "--allowed-axioms="]
            .into_iter()
            .map(String::from),
    )
    .expect("empty allowed axioms");
    assert_eq!(empty_allow.allowed_axioms, Some(Vec::new()));

    for flag in ["-V", "--version"] {
        let ver =
            parse_args_from([flag].into_iter().map(String::from)).expect("valid version flag");
        assert!(ver.version, "flag={flag}");
        assert!(!ver.help, "flag={flag}");
    }
    assert!(
        parse_args_from(["--version=1"].into_iter().map(String::from)).is_err(),
        "--version must not accept an inline value"
    );

    let conflict = parse_args_from(
        ["--kproof", "a.kproof", "file.ndjson"]
            .into_iter()
            .map(String::from),
    );
    assert!(conflict.is_err());

    let missing_check_target = parse_args_from(
        ["--kproof", "a.kproof", "--check-axioms-of"]
            .into_iter()
            .map(String::from),
    );
    assert!(missing_check_target.is_err());

    let daemon = parse_args_from(
        [
            "--serve-kproof",
            "--olean",
            "Init.Core",
            "--allowed-axioms",
            "propext",
            "-j",
            "4",
        ]
        .into_iter()
        .map(String::from),
    )
    .expect("valid daemon args");
    assert!(daemon.serve_kproof);
    assert_eq!(daemon.olean_modules, vec!["Init.Core"]);
    assert_eq!(daemon.threads, Some(4));

    assert!(parse_args_from(
        ["--serve-kproof", "--kproof", "a.kproof"]
            .into_iter()
            .map(String::from),
    )
    .is_err());
    assert!(parse_args_from(
        ["--serve-kproof", "file.ndjson"]
            .into_iter()
            .map(String::from),
    )
    .is_err());

    assert_eq!(clamp_daemon_request_threads(None, 4), 4);
    assert_eq!(clamp_daemon_request_threads(Some(2), 4), 2);
    assert_eq!(clamp_daemon_request_threads(Some(100_000), 4), 4);
    assert_eq!(clamp_daemon_request_threads(Some(0), 4), 1);
    assert_eq!(clamp_daemon_request_threads(Some(100_000), 0), 1);

    let lazy_default = parse_args_from(
        ["--olean", "Init", "--lazy-proofs"]
            .into_iter()
            .map(String::from),
    )
    .expect("valid --lazy-proofs args");
    assert!(lazy_default.lazy_proofs);
    assert_eq!(lazy_default.wave_budget_mib, None);
    assert_eq!(lazy_default.olean_modules, vec!["Init"]);

    let lazy_custom = parse_args_from(
        [
            "--olean",
            "Std",
            "--lazy-proofs",
            "--wave-budget-mib",
            "24",
            "--threads",
            "4",
        ]
        .into_iter()
        .map(String::from),
    )
    .expect("valid --lazy-proofs with --wave-budget-mib");
    assert!(lazy_custom.lazy_proofs);
    assert_eq!(lazy_custom.wave_budget_mib, Some(24));

    let lazy_eq = parse_args_from(
        ["--olean=Init", "--lazy-proofs", "--wave-budget-mib=16"]
            .into_iter()
            .map(String::from),
    )
    .expect("valid --wave-budget-mib=");
    assert_eq!(lazy_eq.wave_budget_mib, Some(16));

    // Incompatible combinations and invalid budgets must be rejected.
    for bad in [
        vec!["--olean", "Init", "--lazy-proofs", "--public-only"],
        vec!["--olean", "Init", "--lazy-proofs", "--serve-kproof"],
        vec!["--lazy-proofs", "file.ndjson"],
        vec!["--lazy-proofs"],
        vec!["--olean", "Init", "--wave-budget-mib", "16"],
        vec!["--olean", "Init", "--lazy-proofs", "--wave-budget-mib", "0"],
        vec![
            "--olean",
            "Init",
            "--lazy-proofs",
            "--wave-budget-mib",
            "abc",
        ],
        vec![
            "--olean",
            "Init",
            "--lazy-proofs",
            "--wave-budget-mib",
            "18446744073709551615",
        ],
    ] {
        assert!(
            parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
            "expected invalid CLI combination to fail: {bad:?}"
        );
    }
}

#[test]
fn format_json_report_includes_policy_modules_and_safe_floats() {
    let mods = vec!["Init.Prelude".to_string(), "Init.Core".to_string()];
    let stats = CheckStats {
        total_decls: 12,
        ideal_weighted_speedup: f64::NAN,
        ..CheckStats::default()
    };
    let outcome = KernelOutcome::Accepted;
    let report = RunReport {
        mode: RunMode::Olean,
        label: "Init.Prelude,Init.Core",
        modules: &mods,
        kproof_files: &[],
        kproof_modules: &[],
        kproof_parse_ms: 0.0,
        threads: 4,
        policy: CheckPolicy::OleanLibrary,
        public_only: false,
        lazy_proofs: false,
        snapshot_loaded: false,
        verifier_flags: &[],
        load_summary: None,
        lazy_stats: None,
        olean_cache_stats: None,
        stats: &stats,
        total_wall: Duration::from_millis(25),
        rss_mib: f64::NEG_INFINITY,
        outcome: &outcome,
        allowed_axioms: None,
        used_axioms: None,
        disallowed_axioms: None,
        checked_axiom_roots: None,
        receipt_inputs: &[],
        receipt_targets: &[],
        receipt_axioms: &[],
        receipt_sorry_declarations: &[],
    };
    let json = format_json_report(&report);
    assert!(json.contains("\"kernel\": \"sieve\""));
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains("\"mode\": \"olean\""));
    assert!(json.contains("\"module\": \"Init.Prelude,Init.Core\""));
    assert!(json.contains("\"policy\": \"olean_library\""));
    assert!(json.contains("\"verdict\": \"tainted_verified\""));
    assert!(json.contains("\"tainted\": true"));
    assert!(json.contains("\"taint_reasons\": [\"olean_library_unsafe_skipped\"]"));
    assert!(json.contains("\"receipt\": {"));
    assert!(json.contains("\"modules\": [\"Init.Prelude\", \"Init.Core\"]"));
    assert!(json.contains("\"decls\": 12"));
    assert!(json.contains("\"exit_code\": 0"));
    assert!(json.contains("\"peak_rss_mib\": 0.000"));
    assert!(json.contains("\"ideal_weighted_speedup\": 0.000"));
    assert!(json.contains("\"ok\": true"));
    assert!(!json.contains("\"used_axioms\""));
    assert!(!json.contains("\"checked_axiom_roots\""));

    let err_outcome = KernelOutcome::Rejected(KernelError::new("TEST", "bad"));
    let kfiles = vec!["a\"b.kproof".to_string()];
    let kmods = vec!["Mod.A".to_string()];
    let allowed = vec!["propext".to_string()];
    let used = vec!["propext".to_string(), "sorryAx".to_string()];
    let disallowed = vec!["sorryAx".to_string()];
    let err_report = RunReport {
        mode: RunMode::OleanAndKProof,
        label: "Missing,Mod.A",
        modules: &["Missing".to_string()],
        kproof_files: &kfiles,
        kproof_modules: &kmods,
        kproof_parse_ms: 1.25,
        threads: 1,
        policy: CheckPolicy::StrictArena,
        public_only: false,
        lazy_proofs: false,
        snapshot_loaded: false,
        verifier_flags: &[],
        load_summary: None,
        lazy_stats: None,
        olean_cache_stats: None,
        stats: &stats,
        total_wall: Duration::ZERO,
        rss_mib: -1.0,
        outcome: &err_outcome,
        allowed_axioms: Some(&allowed),
        used_axioms: Some(&used),
        disallowed_axioms: Some(&disallowed),
        checked_axiom_roots: Some(2),
        receipt_inputs: &[],
        receipt_targets: &[],
        receipt_axioms: &[],
        receipt_sorry_declarations: &[],
    };
    let err_json = format_json_report(&err_report);
    assert!(err_json.contains("\"mode\": \"olean+kproof\""));
    assert!(err_json.contains("\"policy\": \"strict_arena\""));
    assert!(err_json.contains("\"verdict\": \"rejected\""));
    assert!(err_json.contains("\"modules\": [\"Missing\"]"));
    assert!(err_json.contains("\"kproof_files\": [\"a\\\"b.kproof\"]"));
    assert!(err_json.contains("\"kproof_modules\": [\"Mod.A\"]"));
    assert!(err_json.contains("\"kproof_parse_ms\": 1.250"));
    assert!(err_json.contains("\"allowed_axioms\": [\"propext\"]"));
    assert!(err_json.contains("\"used_axioms\": [\"propext\", \"sorryAx\"]"));
    assert!(err_json.contains("\"disallowed_axioms\": [\"sorryAx\"]"));
    assert!(err_json.contains("\"checked_axiom_roots\": 2"));
    assert!(err_json.contains("\"exit_code\": 1"));
    assert!(err_json.contains("\"ok\": false"));
    assert!(err_json.contains("\"peak_rss_mib\": 0.000"));

    let lazy_meta = LazyRunStats {
        modules: 5,
        waves: 3,
        wave_budget_mib: 24,
        total_bytes: 123_456,
        theorems_verified_and_stripped: 42,
        reclaimed_exprs: 9_000,
        retained_exprs: 1_000,
        peak_exprs: 4_500,
        discovery_time: Duration::from_millis(5),
        loading_time: Duration::from_millis(20),
    };
    let lazy_report = RunReport {
        mode: RunMode::Olean,
        label: "Init",
        modules: &["Init".to_string()],
        kproof_files: &[],
        kproof_modules: &[],
        kproof_parse_ms: 0.0,
        threads: 4,
        policy: CheckPolicy::OleanLibrary,
        public_only: false,
        lazy_proofs: true,
        snapshot_loaded: false,
        verifier_flags: &[],
        load_summary: None,
        lazy_stats: Some(&lazy_meta),
        olean_cache_stats: None,
        stats: &stats,
        total_wall: Duration::from_millis(50),
        rss_mib: 128.5,
        outcome: &outcome,
        allowed_axioms: None,
        used_axioms: None,
        disallowed_axioms: None,
        checked_axiom_roots: None,
        receipt_inputs: &[],
        receipt_targets: &[],
        receipt_axioms: &[],
        receipt_sorry_declarations: &[],
    };
    let lazy_json = format_json_report(&lazy_report);
    assert!(lazy_json.contains("\"lazy_proofs\": true"));
    assert!(lazy_json.contains("\"lazy_proofs_partial\""));
    assert!(lazy_json.contains("\"wave_budget_mib\": 24"));
    assert!(lazy_json.contains("\"waves\": 3"));
    assert!(lazy_json.contains("\"theorems_stripped\": 42"));
    assert!(lazy_json.contains("\"peak_exprs\": 4500"));
    assert!(lazy_json.contains("\"retained_exprs\": 1000"));
    assert!(lazy_json.contains("\"reclaimed_exprs\": 9000"));
    assert!(lazy_json.contains("\"peak_rss_mib\": 128.500"));
    assert!(lazy_json.contains("\"modules_loaded\": 5"));
}

#[test]
fn transitive_axiom_closure_handles_cycles_proj_let_mdata_and_recursor_rules() {
    use flk_ir::arena::intern::ExprInput;
    use flk_ir::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, RecursorInfo, RecursorRule,
    };

    let mut arena = GlobalArena::new();
    let n_ax_rec = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Rec");
    let n_ax_proj = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Proj");
    let n_ax_let = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Let");
    let n_ax_unused = arena.intern_name_str(NameId::ANONYMOUS, "Ax.Unused");
    let n_ind = arena.intern_name_str(NameId::ANONYMOUS, "MyInd");
    let n_ctor = arena.intern_name_str(n_ind, "mk");
    let n_rec = arena.intern_name_str(n_ind, "rec");
    let n_cyc_a = arena.intern_name_str(NameId::ANONYMOUS, "CycA");
    let n_cyc_b = arena.intern_name_str(NameId::ANONYMOUS, "CycB");
    let n_root = arena.intern_name_str(NameId::ANONYMOUS, "Root");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");

    let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let e_ax_rec = arena.intern_expr(ExprInput::Const {
        name: n_ax_rec,
        levels: &[],
    });
    let e_ax_proj = arena.intern_expr(ExprInput::Const {
        name: n_ax_proj,
        levels: &[],
    });
    let e_ax_let = arena.intern_expr(ExprInput::Const {
        name: n_ax_let,
        levels: &[],
    });
    let e_cyc_a = arena.intern_expr(ExprInput::Const {
        name: n_cyc_a,
        levels: &[],
    });
    let e_cyc_b = arena.intern_expr(ExprInput::Const {
        name: n_cyc_b,
        levels: &[],
    });
    let e_rec = arena.intern_expr(ExprInput::Const {
        name: n_rec,
        levels: &[],
    });
    let e_b0 = arena.intern_expr(ExprInput::BVar(0));
    let e_proj = arena.intern_expr(ExprInput::Proj {
        struct_name: n_ind,
        field_idx: 0,
        struct_expr: e_b0,
    });
    let e_mdata_proj = arena.intern_expr(ExprInput::MData { inner: e_proj });
    let e_let = arena.intern_expr(ExprInput::LetE {
        binder_name: n_x,
        ty: e_prop,
        value: e_ax_let,
        body: e_mdata_proj,
        non_dep: false,
    });
    let e_lam = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_cyc_a,
        body: e_let,
        binder_info: BinderInfo::Default,
    });
    let e_app = arena.intern_expr(ExprInput::App {
        fn_id: e_lam,
        arg_id: e_rec,
    });

    arena.push_decl(Decl::Axiom {
        name: n_ax_rec,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_ax_proj,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_ax_let,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_ax_unused,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_ind,
            level_params: Box::default(),
            ty: e_prop,
            num_params: 0,
            num_indices: 0,
            all: vec![n_ind].into(),
            ctors: vec![n_ctor].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_ctor,
            level_params: Box::default(),
            ty: e_ax_proj,
            indep_ind: n_ind,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_rec,
            level_params: Box::default(),
            ty: e_prop,
            all: vec![n_ind].into(),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: vec![RecursorRule {
                ctor: n_ctor,
                nfields: 0,
                rhs: e_ax_rec,
            }]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );
    arena.push_decl(Decl::Theorem {
        name: n_cyc_a,
        level_params: Box::default(),
        ty: e_prop,
        val: e_cyc_b,
        all: vec![n_cyc_a].into(),
    });
    arena.push_decl(Decl::Theorem {
        name: n_cyc_b,
        level_params: Box::default(),
        ty: e_prop,
        val: e_cyc_a,
        all: vec![n_cyc_b].into(),
    });
    arena.push_decl(Decl::Theorem {
        name: n_root,
        level_params: Box::default(),
        ty: e_prop,
        val: e_app,
        all: vec![n_root].into(),
    });

    let mut outcome = KernelOutcome::Accepted;
    let targets = vec!["Root".to_string()];
    let allowed = vec!["Ax.Let".to_string()];
    let report = audit_axioms(
        &arena,
        RunMode::KProof,
        &[],
        Some(&allowed),
        &targets,
        &mut outcome,
    )
    .expect("audit report");

    assert_eq!(report.checked_axiom_roots, 1);
    assert_eq!(
        report.used_axioms,
        vec![
            "Ax.Let".to_string(),
            "Ax.Proj".to_string(),
            "Ax.Rec".to_string()
        ]
    );
    assert_eq!(
        report.disallowed_axioms,
        Some(vec!["Ax.Proj".to_string(), "Ax.Rec".to_string()])
    );
    assert!(matches!(outcome, KernelOutcome::Rejected(_)));
}

#[test]
fn parse_args_supports_receipt_timing_sidecar_and_diff_flags() {
    let parsed = parse_args_from(
        [
            "--receipt-out",
            "out/receipt.json",
            "--timing-sidecar-out=out/timing.json",
            "proof.ndjson",
        ]
        .into_iter()
        .map(String::from),
    )
    .expect("valid receipt args");
    assert_eq!(parsed.receipt_out.as_deref(), Some("out/receipt.json"));
    assert_eq!(
        parsed.timing_sidecar_out.as_deref(),
        Some("out/timing.json")
    );
    assert_eq!(parsed.input_file.as_deref(), Some("proof.ndjson"));

    let diff_args = parse_args_from(
        [
            "--diff-receipt",
            "base.json",
            "head.json",
            "--no-regressions",
        ]
        .into_iter()
        .map(String::from),
    )
    .expect("valid diff-receipt args");
    assert_eq!(
        diff_args.diff_receipt,
        Some(("base.json".to_string(), "head.json".to_string()))
    );
    assert!(diff_args.no_regressions);

    for bad in [
        vec!["--no-regressions"],
        vec!["--diff-receipt", "a.json"],
        vec!["--diff-receipt", "", "b.json"],
        vec![
            "--diff-receipt",
            "a.json",
            "b.json",
            "--diff-receipt",
            "c.json",
            "d.json",
        ],
        vec![
            "--diff-receipt",
            "a.json",
            "b.json",
            "--receipt-out",
            "r.json",
        ],
        vec![
            "--diff-receipt",
            "a.json",
            "b.json",
            "--timing-sidecar-out",
            "t.json",
        ],
        vec!["--diff-receipt", "a.json", "b.json", "--olean", "Init"],
        vec![
            "--diff-receipt",
            "a.json",
            "b.json",
            "--kproof-root",
            "/srv",
        ],
        vec!["--diff-receipt", "a.json", "b.json", "file.ndjson"],
        vec!["--serve-kproof", "--receipt-out", "r.json"],
        vec!["--serve-kproof", "--timing-sidecar-out", "t.json"],
        vec!["--receipt-out="],
        vec!["--timing-sidecar-out", ""],
    ] {
        assert!(
            parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
            "expected invalid receipt CLI combination to fail: {bad:?}"
        );
    }
}

#[test]
fn parse_args_validates_kproof_root_options() {
    let ok = parse_args_from(
        [
            "--serve-kproof",
            "--kproof-root",
            "/srv/kproofs",
            "--kproof-root=/srv/more",
        ]
        .into_iter()
        .map(String::from),
    )
    .expect("valid --kproof-root");
    assert_eq!(ok.kproof_roots, vec!["/srv/kproofs", "/srv/more"]);

    let snap_ok = parse_args_from(
        [
            "--snapshot-in",
            "/srv/base.flksnap",
            "--verify-snapshot-inputs",
            "--kproof-root",
            "/srv/kproofs",
        ]
        .into_iter()
        .map(String::from),
    )
    .expect("valid --kproof-root with --verify-snapshot-inputs");
    assert_eq!(snap_ok.kproof_roots, vec!["/srv/kproofs"]);

    let sb_ok = parse_args_from(
        ["--serve-kproof", "--sandbox-dir", "/srv/sandbox"]
            .into_iter()
            .map(String::from),
    )
    .expect("valid --sandbox-dir");
    assert_eq!(sb_ok.sandbox_dir.as_deref(), Some("/srv/sandbox"));
    let sb_eq = parse_args_from(
        ["--serve-kproof", "--sandbox-dir=/srv/sandbox"]
            .into_iter()
            .map(String::from),
    )
    .expect("valid --sandbox-dir=");
    assert_eq!(sb_eq.sandbox_dir.as_deref(), Some("/srv/sandbox"));

    for bad in [
        vec!["--sandbox-dir", "/srv/sandbox"],
        vec!["--serve-kproof", "--sandbox-dir"],
        vec!["--serve-kproof", "--sandbox-dir", ""],
        vec!["--serve-kproof", "--sandbox-dir", "   "],
        vec!["--serve-kproof", "--sandbox-dir", "/srv/bad\0sb"],
        vec!["--serve-kproof", "--sandbox-dir="],
        vec![
            "--serve-kproof",
            "--sandbox-dir",
            "/srv/a",
            "--sandbox-dir",
            "/srv/b",
        ],
        vec![
            "--diff-receipt",
            "a.json",
            "b.json",
            "--sandbox-dir",
            "/srv/a",
        ],
        vec!["--kproof-root", "/srv/kproofs"],
        vec!["--kproof", "a.kproof", "--kproof-root", "/srv/kproofs"],
        vec!["--serve-kproof", "--kproof-root"],
        vec!["--serve-kproof", "--kproof-root", ""],
        vec!["--serve-kproof", "--kproof-root", "   "],
        vec!["--serve-kproof", "--kproof-root", "/srv/bad\0root"],
        vec!["--serve-kproof", "--kproof-root="],
    ] {
        assert!(
            parse_args_from(bad.iter().map(|s| s.to_string())).is_err(),
            "expected invalid --kproof-root args to fail: {bad:?}"
        );
    }
}

#[test]
fn build_receipt_taint_rules_cover_all_sources_and_clean_verified() {
    let accepted = KernelOutcome::Accepted;
    let clean_stats = CheckStats::default();
    let std_axioms = vec![
        "propext".to_string(),
        "Classical.choice".to_string(),
        "Quot.sound".to_string(),
    ];
    let clean_report = RunReport {
        mode: RunMode::Ndjson,
        label: "clean.ndjson",
        modules: &[],
        kproof_files: &[],
        kproof_modules: &[],
        kproof_parse_ms: 0.0,
        threads: 1,
        policy: CheckPolicy::StrictArena,
        public_only: false,
        lazy_proofs: false,
        snapshot_loaded: false,
        verifier_flags: &[],
        load_summary: None,
        lazy_stats: None,
        olean_cache_stats: None,
        stats: &clean_stats,
        total_wall: Duration::from_millis(12),
        rss_mib: 4.0,
        outcome: &accepted,
        allowed_axioms: Some(&std_axioms),
        used_axioms: Some(&std_axioms),
        disallowed_axioms: Some(&[]),
        checked_axiom_roots: Some(1),
        receipt_inputs: &[],
        receipt_targets: &[],
        receipt_axioms: &std_axioms,
        receipt_sorry_declarations: &[],
    };
    let (clean_receipt, sidecar) = build_receipt_and_sidecar(&clean_report);
    assert_eq!(clean_receipt.verdict, Verdict::Verified);
    assert!(!clean_receipt.is_tainted());
    assert!(clean_receipt.taint_reasons.is_empty());
    assert_eq!(
        clean_receipt.axioms,
        vec!["Classical.choice", "Quot.sound", "propext"]
    );
    assert_eq!(sidecar.threads, 1);

    // unsafe_skipped > 0 even under StrictArena must taint as OleanLibraryUnsafeSkipped.
    let unsafe_stats = CheckStats {
        unsafe_skipped: 1,
        trust_axioms: 1,
        ..CheckStats::default()
    };
    let extra_axioms = vec![
        "propext".to_string(),
        "Lean.ofReduceBool".to_string(),
        "sorryAx".to_string(),
        "Custom.ExtraAxiom".to_string(),
    ];
    let sorry_decls = vec!["Mod.stub".to_string()];
    let tainted_report = RunReport {
        policy: CheckPolicy::StrictArena,
        public_only: true,
        lazy_proofs: true,
        snapshot_loaded: true,
        stats: &unsafe_stats,
        receipt_axioms: &extra_axioms,
        receipt_sorry_declarations: &sorry_decls,
        ..clean_report
    };
    let (tainted_receipt, _) = build_receipt_and_sidecar(&tainted_report);
    assert_eq!(tainted_receipt.verdict, Verdict::TaintedVerified);
    assert!(tainted_receipt.is_tainted());
    for expected in [
        VerificationTaint::OleanLibraryUnsafeSkipped,
        VerificationTaint::PublicOnlySkippedPrivate,
        VerificationTaint::TrustCompilerAxiomsPresent,
        VerificationTaint::SorryAxiomsPresent,
        VerificationTaint::PermittedExtraAxioms,
        VerificationTaint::LazyProofsPartial,
        VerificationTaint::SnapshotLoadedBase,
    ] {
        assert!(
            tainted_receipt.taint_reasons.contains(&expected),
            "missing taint reason {expected:?} in {:?}",
            tainted_receipt.taint_reasons
        );
    }

    let io_err = KernelOutcome::Rejected(KernelError::new("olean_io", "missing file"));
    let io_report = RunReport {
        outcome: &io_err,
        ..clean_report
    };
    let (io_receipt, _) = build_receipt_and_sidecar(&io_report);
    assert_eq!(io_receipt.verdict, Verdict::ToolError);
    assert_eq!(io_receipt.failure_kind, Some(FailureKind::IoError));

    for msg in [
        "cannot open proof.ndjson: not found",
        "[kproof_io] missing overlay",
        "[olean_io] failed to open .olean",
    ] {
        let declined = KernelOutcome::Declined(msg.to_string());
        let declined_io_report = RunReport {
            outcome: &declined,
            ..clean_report
        };
        let (declined_io_receipt, _) = build_receipt_and_sidecar(&declined_io_report);
        assert_eq!(
            declined_io_receipt.verdict,
            Verdict::ToolError,
            "expected ToolError for {msg}"
        );
        assert_eq!(
            declined_io_receipt.failure_kind,
            Some(FailureKind::IoError),
            "expected IoError for {msg}"
        );
    }

    let parse_err = KernelOutcome::Rejected(KernelError::new("PARSE_ERROR", "bad json"));
    let parse_report = RunReport {
        outcome: &parse_err,
        ..clean_report
    };
    let (parse_receipt, _) = build_receipt_and_sidecar(&parse_report);
    assert_eq!(parse_receipt.verdict, Verdict::Rejected);
    assert_eq!(parse_receipt.failure_kind, Some(FailureKind::ParseError));
}

#[test]
fn canonicalize_kproof_roots_preserves_leading_space_and_rejects_blank_or_nul() {
    assert!(canonicalize_kproof_roots(&["".to_string()]).is_err());
    assert!(canonicalize_kproof_roots(&["   ".to_string()]).is_err());
    assert!(canonicalize_kproof_roots(&["foo\0bar".to_string()]).is_err());

    let base =
        std::env::temp_dir().join(format!("flk-kproof-root-lead-space-{}", std::process::id()));
    let spaced = base.join(" leading_space_dir");
    std::fs::create_dir_all(&spaced).expect("create spaced dir");
    // Verify verbatim path with a leading space in the final component resolves cleanly
    // (would fail if `canonicalize_kproof_roots` trimmed whitespace).
    let raw_with_leading_space = spaced.to_string_lossy().into_owned();
    let resolved = canonicalize_kproof_roots(&[raw_with_leading_space])
        .expect("leading-space directory path must not be trimmed");
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0], std::fs::canonicalize(&spaced).unwrap());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn canonical_path_within_root_rejects_sibling_prefix_and_root_equality() {
    #[cfg(windows)]
    {
        let root = Path::new(r"\\?\C:\srv\kproofs");
        assert!(canonical_path_within_root(
            Path::new(r"\\?\C:\srv\kproofs\a.kproof"),
            root
        ));
        assert!(canonical_path_within_root(
            Path::new(r"\\?\c:\srv\kproofs\sub\b.kproof"),
            root
        ));
        assert!(canonical_path_within_root(
            Path::new(r"C:\srv\kproofs\a.kproof"),
            root
        ));
        assert!(!canonical_path_within_root(root, root));
        assert!(!canonical_path_within_root(
            Path::new(r"\\?\C:\srv\kproofs_evil\a.kproof"),
            root
        ));
        assert!(!canonical_path_within_root(
            Path::new(r"\\?\D:\srv\kproofs\a.kproof"),
            root
        ));
    }
    #[cfg(not(windows))]
    {
        let root = Path::new("/srv/kproofs");
        assert!(canonical_path_within_root(
            Path::new("/srv/kproofs/a.kproof"),
            root
        ));
        assert!(!canonical_path_within_root(root, root));
        assert!(!canonical_path_within_root(
            Path::new("/srv/kproofs_evil/a.kproof"),
            root
        ));
    }
}

#[test]
fn read_ndjson_from_reader_declines_cleanly_on_io_error() {
    struct FailingReader;
    impl Read for FailingReader {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "simulated stdin failure",
            ))
        }
    }

    let mut reader = FailingReader;
    let (outcome, _stats, audit) = read_ndjson_from_reader(
        &mut reader,
        CheckConfig::default(),
        true,
        false,
        Some(&["propext".to_string()]),
        &[],
    );
    assert_eq!(outcome_exit_code(&outcome), 2);
    assert!(matches!(outcome, KernelOutcome::Declined(ref msg) if msg.contains("stdin")));
    assert!(audit.is_some());

    let mut reader2 = FailingReader;
    let res = read_ndjson_from_reader_for_receipt(
        &mut reader2,
        CheckConfig::default(),
        true,
        false,
        Some(&["propext".to_string()]),
        &[],
        true,
        true,
        ReceiptCollectOpts {
            include_targets: true,
            skip_sorry_scan: false,
        },
        Instant::now(),
    );
    assert_eq!(outcome_exit_code(&res.outcome), 2);
    assert!(matches!(res.outcome, KernelOutcome::Declined(ref msg) if msg.contains("stdin")));
    assert!(res.audit.is_some());
    assert!(res.inputs.is_empty());
}

#[test]
fn daemon_roots_audit_and_compiler_gate_stay_incremental_without_base_scan() {
    use flk_ir::types::{BinderInfo, LevelId};

    let mut arena = GlobalArena::new();
    let e_prop = arena.intern_sort(LevelId::ZERO);
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let eb0 = arena.intern_bvar(0);
    let eb1 = arena.intern_bvar(1);
    let e_p_to_p = arena.intern_forall(n_x, eb0, eb1, BinderInfo::Default);
    let e_poly_id_ty = arena.intern_forall(n_p, e_prop, e_p_to_p, BinderInfo::Default);
    let e_lam_x = arena.intern_lam(n_x, eb0, eb0, BinderInfo::Default);
    let e_poly_id_val = arena.intern_lam(n_p, e_prop, e_lam_x, BinderInfo::Default);

    // Preload 20,000 clean base declarations + `True` + `Lean.trustCompiler`.
    let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
    arena.push_decl(Decl::Theorem {
        name: n_true,
        level_params: Box::default(),
        ty: e_poly_id_ty,
        val: e_poly_id_val,
        all: vec![n_true].into(),
    });
    let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
    let n_tc = arena.intern_name_str(n_lean, "trustCompiler");
    arena.push_decl(Decl::Axiom {
        name: n_tc,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    let n_bulk = arena.intern_name_str(NameId::ANONYMOUS, "BulkBase");
    for i in 0..20_000u64 {
        let nm = arena.intern_name_num(n_bulk, i);
        arena.push_decl(Decl::Axiom {
            name: nm,
            level_params: Box::default(),
            ty: e_prop,
            is_unsafe: false,
        });
    }

    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    let session = session_res.expect("base session");
    let mut backend = KProofDaemonBackend::new(
        arena,
        session,
        1,
        None,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    );

    // Append a 1-decl delta referencing `Lean.trustCompiler`.
    let n_delta = backend
        .arena
        .intern_name_str(NameId::ANONYMOUS, "DeltaGoal");
    let e_tc = backend.arena.intern_const(n_tc, &[]);
    let e_tc_imp = backend
        .arena
        .intern_forall(n_x, e_tc, e_tc, BinderInfo::Default);
    let e_tc_val = backend
        .arena
        .intern_lam(n_x, e_tc, eb0, BinderInfo::Default);
    backend.arena.push_decl(Decl::Theorem {
        name: n_delta,
        level_params: Box::default(),
        ty: e_tc_imp,
        val: e_tc_val,
        all: vec![n_delta].into(),
    });

    // Client requests `roots: ["True"]` trying to dodge the compiler-axiom gate.
    let mut outcome = KernelOutcome::Accepted;
    let roots_req = vec!["True".to_string()];
    let _ = backend.audit_daemon_axioms(&[n_delta], None, Some(&roots_req), &[], &mut outcome);
    assert!(
        matches!(outcome, KernelOutcome::Declined(ref msg) if msg.contains("Lean.trustCompiler")),
        "expected Declined for smuggled Lean.trustCompiler, got {outcome:?}"
    );

    // Mathematical proof of O(delta): out of 20,002 base decls, ONLY the tiny reachable set
    // (`True`, `DeltaGoal`, `Lean.trustCompiler`) was touched in the sparse `PagedBitset`!
    let touched = backend.last_audit_touched_decls;
    assert!(
        touched <= 8,
        "daemon req.roots audit must stay O(delta), not scan base: touched {touched} of {}",
        backend.arena.decls.len()
    );
}

#[cfg(feature = "builtins-audit")]
#[test]
fn daemon_builtins_watchlist_skips_unrelated_delta_and_catches_forged_builtin_or_helper() {
    use flk_ir::types::{BinderInfo, LevelId};

    // Build a valid base arena containing canonical `outParam` referencing a base helper `BaseHelper`.
    let mut arena = GlobalArena::new();
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let l_u = arena.intern_level(flk_ir::types::LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(l_u);
    let eb0 = arena.intern_bvar(0);
    let e_prop = arena.intern_sort(LevelId::ZERO);

    let n_out = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
    let out_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, sort_u, BinderInfo::Default);
    let out_val = arena.intern_lam(NameId::ANONYMOUS, sort_u, eb0, BinderInfo::Default);
    arena.push_decl(Decl::Definition {
        name: n_out,
        level_params: vec![n_u].into(),
        ty: out_ty,
        val: out_val,
        hints: flk_ir::types::ReducibilityHints::Abbrev,
        safety: flk_ir::types::DefinitionSafety::Safe,
        all: vec![n_out].into(),
    });

    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    let session = session_res.expect("base session");
    assert!(verify_builtins(&arena).is_ok());

    let mut backend = KProofDaemonBackend::new(
        arena,
        session,
        1,
        None,
        Vec::new(),
        true,
        Vec::new(),
        Vec::new(),
        None,
    );
    let wl = backend
        .builtins_watchlist
        .as_ref()
        .expect("verify_builtins=true must construct watchlist");

    // 1. Unrelated delta declaration must NOT trigger full `verify_builtins`.
    let n_unrel = backend
        .arena
        .intern_name_str(NameId::ANONYMOUS, "UnrelatedUserThm");
    let n_x = backend.arena.intern_name_str(NameId::ANONYMOUS, "x");
    let id_prop_ty = backend
        .arena
        .intern_forall(n_x, e_prop, e_prop, BinderInfo::Default);
    let id_prop_val = backend
        .arena
        .intern_lam(n_x, e_prop, eb0, BinderInfo::Default);
    backend.arena.push_decl(Decl::Theorem {
        name: n_unrel,
        level_params: Box::default(),
        ty: id_prop_ty,
        val: id_prop_val,
        all: vec![n_unrel].into(),
    });
    assert!(
        !wl.delta_touches_builtins(&backend.arena, backend.base_ckpt.decls_len, &[], &[]),
        "unrelated delta must fast-skip full verify_builtins"
    );

    // 2. Delta introducing a forged pinned built-in (`axiom Nat : Prop`) MUST trigger re-check and reject!
    let n_nat = backend.arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    backend.arena.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    assert!(
        wl.delta_touches_builtins(&backend.arena, backend.base_ckpt.decls_len, &[], &[]),
        "delta introducing pinned built-in `Nat` must trigger verify_builtins"
    );
    let mut outcome = KernelOutcome::Accepted;
    enforce_builtins_pin(&backend.arena, true, &mut outcome);
    assert!(
        matches!(outcome, KernelOutcome::Rejected(ref err) if err.code == "BUILTIN_PIN_VIOLATION"),
        "expected BUILTIN_PIN_VIOLATION, got {outcome:?}"
    );
}

#[test]
fn read_bounded_stdin_rejects_oversized_stream_with_ndjson_limit() {
    let data = vec![b' '; 128];
    let mut cursor = std::io::Cursor::new(&data);
    let ok = read_bounded_stdin(&mut cursor, 128).expect("exact limit should succeed");
    assert_eq!(ok.len(), 128);

    let mut cursor2 = std::io::Cursor::new(&data);
    let err = read_bounded_stdin(&mut cursor2, 64)
        .expect_err("stream exceeding max_bytes must be rejected");
    assert!(
        matches!(err, KernelOutcome::Rejected(ref ke) if ke.code == "NDJSON_LIMIT"),
        "expected NDJSON_LIMIT, got {err:?}"
    );
}

#[test]
fn issue300_lazy_theorem_audit_retains_stripped_val_deps_even_when_slot_is_theorem() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(flk_ir::types::LevelId::ZERO);
    let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
    let n_bad_ax = arena.intern_name_str(NameId::ANONYMOUS, "DisallowedBaseAxiom");
    let n_thm = arena.intern_name_str(NameId::ANONYMOUS, "ReexportedThm");
    let e_clean_ty = arena.intern_forall(
        NameId::ANONYMOUS,
        prop,
        prop,
        flk_ir::types::BinderInfo::Default,
    );
    let b0 = arena.intern_bvar(0);
    let e_clean_val = arena.intern_lam(
        NameId::ANONYMOUS,
        prop,
        b0,
        flk_ir::types::BinderInfo::Default,
    );

    arena.push_decl(Decl::Axiom {
        name: n_sorry,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_bad_ax,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    // Slot 2 is a Decl::Theorem with a clean proof body, while LazyAxiomTracker still records
    // stripped base-proof dependencies on `sorryAx` (0) and `DisallowedBaseAxiom` (1).
    arena.push_decl(Decl::Theorem {
        name: n_thm,
        level_params: Box::default(),
        ty: e_clean_ty,
        val: e_clean_val,
        all: Box::new([n_thm]),
    });

    let mut tracker = LazyAxiomTracker::new(true);
    tracker.demoted_theorem_slots.insert(2);
    tracker.stripped_val_deps.insert(2, vec![0, 1]);

    let name_to_decls = build_name_to_decls(&arena);
    let axioms =
        collect_transitive_axioms_with_lazy(&arena, &name_to_decls, &[2], Some(&tracker), &[]);
    assert!(
        axioms.iter().any(|a| a == "sorryAx"),
        "must retain stripped sorryAx dep, got {axioms:?}"
    );
    assert!(
        axioms.iter().any(|a| a == "DisallowedBaseAxiom"),
        "must retain stripped DisallowedBaseAxiom dep, got {axioms:?}"
    );

    let sorries =
        collect_sorry_declarations_with_lazy(&arena, &name_to_decls, &[2], Some(&tracker), &[]);
    assert!(
        sorries.iter().any(|s| s == "ReexportedThm"),
        "must retain ReexportedThm in sorry_declarations, got {sorries:?}"
    );
}

// Build minimal `"KPRF\x01"` binary payloads cleanly for daemon test cases.
#[derive(Clone)]
enum KExpr {
    BVar(u32),
    Const0(u64),
    Lam(u64, u64, u64),
    Forall(u64, u64, u64),
}

enum KDecl {
    Thm { name: u64, ty: u64, val: u64 },
    Def { name: u64, ty: u64, val: u64 },
}

fn build_kproof(names: &[(u64, &str)], exprs: &[KExpr], decls: &[KDecl]) -> Vec<u8> {
    fn put_var(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(((v & 0x7f) as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn put_str(out: &mut Vec<u8>, s: &str) {
        put_var(out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"KPRF\x01");
    // Name table: idx 0 is Anonymous, followed by `names`.
    put_var(&mut buf, (names.len() + 1) as u64);
    for &(parent, seg) in names {
        buf.push(1); // Name::Str
        put_var(&mut buf, parent);
        put_str(&mut buf, seg);
    }
    // Level table: just Zero.
    put_var(&mut buf, 1);
    // Expr table.
    put_var(&mut buf, exprs.len() as u64);
    for e in exprs {
        match *e {
            KExpr::BVar(i) => {
                buf.push(0);
                put_var(&mut buf, i as u64);
            }
            KExpr::Const0(n) => {
                buf.push(2);
                put_var(&mut buf, n);
                put_var(&mut buf, 0);
            }
            KExpr::Lam(nm, ty, bd) => {
                buf.push(4);
                put_var(&mut buf, nm);
                put_var(&mut buf, ty);
                put_var(&mut buf, bd);
                buf.push(0); // Default
            }
            KExpr::Forall(nm, ty, bd) => {
                buf.push(5);
                put_var(&mut buf, nm);
                put_var(&mut buf, ty);
                put_var(&mut buf, bd);
                buf.push(0); // Default
            }
        }
    }
    // Module metadata: anonymous module, 0 extras.
    put_var(&mut buf, 0);
    put_var(&mut buf, 0);
    // Constant decls.
    put_var(&mut buf, decls.len() as u64);
    for d in decls {
        match *d {
            KDecl::Thm { name, ty, val } => {
                buf.push(0); // Theorem
                put_var(&mut buf, name);
                put_var(&mut buf, 0); // level_params
                put_var(&mut buf, ty);
                put_var(&mut buf, val);
                put_var(&mut buf, 1); // all = [name]
                put_var(&mut buf, name);
            }
            KDecl::Def { name, ty, val } => {
                buf.push(1); // Definition
                put_var(&mut buf, name);
                put_var(&mut buf, 0); // level_params
                put_var(&mut buf, ty);
                put_var(&mut buf, val);
                buf.push(1); // Abbrev
                put_var(&mut buf, 0);
                buf.push(1); // Safe
                put_var(&mut buf, 1); // all = [name]
                put_var(&mut buf, name);
            }
        }
    }
    buf
}

#[test]
fn issue390_daemon_check_batch_concurrent_isolation_and_serial_parity() {
    use flk_ir::types::{BinderInfo, LevelId};

    // Base arena: `P : Prop` (axiom), `True : P -> P` (theorem), `BaseAx : P -> P` (axiom),
    // `sorryAx : Prop`, `Lean.trustCompiler : Prop`.
    let mut arena = GlobalArena::new();
    let e_prop = arena.intern_sort(LevelId::ZERO);
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_true = arena.intern_name_str(NameId::ANONYMOUS, "True");
    let n_base_ax = arena.intern_name_str(NameId::ANONYMOUS, "BaseAx");
    let n_sorry = arena.intern_name_str(NameId::ANONYMOUS, "sorryAx");
    let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
    let n_tc = arena.intern_name_str(n_lean, "trustCompiler");
    let e_b0 = arena.intern_bvar(0);
    let e_p = arena.intern_const(n_p, &[]);
    let e_id_p_ty = arena.intern_forall(n_x, e_p, e_p, BinderInfo::Default);
    let e_id_p_val = arena.intern_lam(n_x, e_p, e_b0, BinderInfo::Default);

    // Define `P : Prop := ∀ (q : Prop), q -> q` so referencing `P` introduces zero axioms.
    let n_q = arena.intern_name_str(NameId::ANONYMOUS, "q");
    let e_b1 = arena.intern_bvar(1);
    let e_q_to_q = arena.intern_forall(n_x, e_b0, e_b1, BinderInfo::Default);
    let e_p_val = arena.intern_forall(n_q, e_prop, e_q_to_q, BinderInfo::Default);
    arena.push_decl(Decl::Definition {
        name: n_p,
        level_params: Box::default(),
        ty: e_prop,
        val: e_p_val,
        hints: flk_ir::types::ReducibilityHints::Regular(1),
        safety: flk_ir::types::DefinitionSafety::Safe,
        all: vec![n_p].into(),
    });
    arena.push_decl(Decl::Theorem {
        name: n_true,
        level_params: Box::default(),
        ty: e_id_p_ty,
        val: e_id_p_val,
        all: vec![n_true].into(),
    });
    arena.push_decl(Decl::Axiom {
        name: n_base_ax,
        level_params: Box::default(),
        ty: e_id_p_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_sorry,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_tc,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });

    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    );
    let session = session_res.expect("base session");
    let mut backend = KProofDaemonBackend::new(
        arena,
        session,
        4,
        None,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    );

    // 1. Valid pure theorem `Goal : P -> P := fun x => x`
    let kp_valid_goal = build_kproof(
        &[(0, "Goal"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(2),       // 0: P
            KExpr::BVar(0),         // 1: b0
            KExpr::Forall(3, 0, 0), // 2: P -> P
            KExpr::Lam(3, 0, 1),    // 3: fun x : P => x
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 2,
            val: 3,
        }],
    );
    // 2. Second valid proof with the EXACT SAME NAME `Goal` (via `True`)
    let kp_valid_goal_alt = build_kproof(
        &[(0, "Goal"), (0, "P"), (0, "True"), (0, "x")],
        &[
            KExpr::Const0(2),       // 0: P
            KExpr::Forall(4, 0, 0), // 1: P -> P
            KExpr::Const0(3),       // 2: True
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 1,
            val: 2,
        }],
    );
    // 3. Ill-typed theorem `Goal : P -> P := P`
    let kp_ill_typed_goal = build_kproof(
        &[(0, "Goal"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(2),       // 0: P
            KExpr::Forall(3, 0, 0), // 1: P -> P
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 1,
            val: 0,
        }],
    );
    // 4 & 5. Valid theorem using `sorryAx` (`SorryGoal : sorryAx -> sorryAx := fun x => x`)
    let kp_sorry = build_kproof(
        &[(0, "SorryGoal"), (0, "sorryAx"), (0, "x")],
        &[
            KExpr::Const0(2),       // 0: sorryAx
            KExpr::BVar(0),         // 1: b0
            KExpr::Forall(3, 0, 0), // 2: sorryAx -> sorryAx
            KExpr::Lam(3, 0, 1),    // 3: fun x => x
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 2,
            val: 3,
        }],
    );
    // 6. Theorem smuggling `Lean.trustCompiler`
    let kp_trust_compiler = build_kproof(
        &[(0, "TcGoal"), (0, "Lean"), (2, "trustCompiler"), (0, "x")],
        &[
            KExpr::Const0(3),       // 0: Lean.trustCompiler
            KExpr::BVar(0),         // 1: b0
            KExpr::Forall(4, 0, 0), // 2: tc -> tc
            KExpr::Lam(4, 0, 1),    // 3: fun x => x
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 2,
            val: 3,
        }],
    );
    // 7. Distinct valid theorem `ThmB`
    let kp_valid_b = build_kproof(
        &[(0, "ThmB"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(2),
            KExpr::BVar(0),
            KExpr::Forall(3, 0, 0),
            KExpr::Lam(3, 0, 1),
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 2,
            val: 3,
        }],
    );
    // 8. Corrupt kproof
    let kp_corrupt = b"KPRF\x01\xff\xff".to_vec();
    // 10. Multi-decl helper Def + Theorem (routes to sequential fallback)
    let kp_multi_def_thm = build_kproof(
        &[(0, "HelperDef"), (0, "HelperThm"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(3),       // 0: P
            KExpr::BVar(0),         // 1: b0
            KExpr::Forall(4, 0, 0), // 2: P -> P
            KExpr::Lam(4, 0, 1),    // 3: fun x => x
            KExpr::Const0(1),       // 4: HelperDef
        ],
        &[
            KDecl::Def {
                name: 1,
                ty: 2,
                val: 3,
            },
            KDecl::Thm {
                name: 2,
                ty: 2,
                val: 4,
            },
        ],
    );
    // 11. Base-axiom upgrade (`BaseAx` upgraded from Axiom to Theorem -> fallback, MUST roll back!)
    let kp_upgrade_base_ax = build_kproof(
        &[(0, "BaseAx"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(2),
            KExpr::BVar(0),
            KExpr::Forall(3, 0, 0),
            KExpr::Lam(3, 0, 1),
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 2,
            val: 3,
        }],
    );
    // 12. Pure theorem referencing `BaseAx` (must still report `used_axioms: ["BaseAx"]`!)
    let kp_uses_base_ax = build_kproof(
        &[(0, "UsesBaseAx"), (0, "BaseAx"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(3),       // 0: P
            KExpr::Forall(4, 0, 0), // 1: P -> P
            KExpr::Const0(2),       // 2: BaseAx
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 1,
            val: 2,
        }],
    );
    // 13. Self-referential theorem (routes to fallback -> Rejected)
    let kp_self_ref = build_kproof(
        &[(0, "SelfRef"), (0, "P"), (0, "x")],
        &[KExpr::Const0(2), KExpr::Forall(3, 0, 0), KExpr::Const0(1)],
        &[KDecl::Thm {
            name: 1,
            ty: 1,
            val: 2,
        }],
    );
    // 16. Two independent theorems `[GoodT1, BadT2]` (parallel path, first-failure parity)
    let kp_two_thms_second_bad = build_kproof(
        &[(0, "GoodT1"), (0, "BadT2"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(3),       // 0: P
            KExpr::BVar(0),         // 1: b0
            KExpr::Forall(4, 0, 0), // 2: P -> P
            KExpr::Lam(4, 0, 1),    // 3: fun x => x
        ],
        &[
            KDecl::Thm {
                name: 1,
                ty: 2,
                val: 3,
            },
            KDecl::Thm {
                name: 2,
                ty: 2,
                val: 0,
            },
        ],
    );

    let mk_inline = |id: &str, bytes: &[u8]| CheckRequest {
        id: Some(id.into()),
        kproof: String::new(),
        kproof_bytes: Some(bytes.to_vec()),
        allowed_axioms: None,
        roots: None,
        threads: None,
    };
    let reqs = vec![
        mk_inline("r01_valid_goal", &kp_valid_goal),
        mk_inline("r02_same_name_goal", &kp_valid_goal_alt),
        mk_inline("r03_ill_typed_goal", &kp_ill_typed_goal),
        CheckRequest {
            allowed_axioms: Some(vec!["propext".into()]),
            ..mk_inline("r04_sorry_disallowed", &kp_sorry)
        },
        mk_inline("r05_sorry_allowed", &kp_sorry),
        CheckRequest {
            roots: Some(vec!["True".into()]),
            ..mk_inline("r06_trust_compiler_dodge", &kp_trust_compiler)
        },
        mk_inline("r07_valid_after_bad", &kp_valid_b),
        mk_inline("r08_corrupt", &kp_corrupt),
        CheckRequest {
            id: Some("r09_missing_file".into()),
            kproof: "/nonexistent/path/definitely_missing_issue390.kproof".into(),
            kproof_bytes: None,
            allowed_axioms: None,
            roots: None,
            threads: None,
        },
        mk_inline("r10_multi_def_thm", &kp_multi_def_thm),
        mk_inline("r11_upgrade_base_ax", &kp_upgrade_base_ax),
        mk_inline("r12_uses_base_ax", &kp_uses_base_ax),
        mk_inline("r13_self_ref", &kp_self_ref),
        CheckRequest {
            roots: Some(vec![]),
            ..mk_inline("r14_empty_roots", &kp_valid_goal)
        },
        CheckRequest {
            roots: Some(vec!["NoSuchDecl".into()]),
            ..mk_inline("r15_missing_root", &kp_valid_goal)
        },
        mk_inline("r16_two_thms_second_bad", &kp_two_thms_second_bad),
    ];

    // Baseline: sequential one-by-one execution.
    let serial: Vec<CheckResponse> = reqs
        .iter()
        .map(|r| {
            let resp = backend.check_kproof(r);
            backend.rollback_after_check();
            resp
        })
        .collect();

    // Sanity-check key expected verdicts in the adversarial mix.
    assert_eq!(serial[0].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[1].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[2].outcome, CheckOutcome::Rejected);
    assert_eq!(serial[3].outcome, CheckOutcome::Rejected);
    assert_eq!(serial[3].disallowed_axioms, vec!["sorryAx".to_string()]);
    assert_eq!(serial[4].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[4].used_axioms, vec!["sorryAx".to_string()]);
    assert_eq!(serial[5].outcome, CheckOutcome::Declined);
    assert_eq!(serial[6].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[7].outcome, CheckOutcome::Rejected);
    assert_eq!(serial[8].outcome, CheckOutcome::Error);
    assert_eq!(serial[9].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[10].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[11].outcome, CheckOutcome::Accepted);
    assert_eq!(serial[11].used_axioms, vec!["BaseAx".to_string()]);
    assert_eq!(serial[12].outcome, CheckOutcome::Rejected);
    assert_eq!(serial[13].outcome, CheckOutcome::Rejected);
    assert_eq!(serial[14].outcome, CheckOutcome::Rejected);
    assert_eq!(serial[15].outcome, CheckOutcome::Rejected);

    // Concurrent 4-thread `check_kproof_batch` run twice to prove zero cross-batch leakage.
    for run_idx in 0..2 {
        let batch = backend.check_kproof_batch(&reqs, Some(4));
        assert_eq!(batch.len(), serial.len());
        for (i, (s, b)) in serial.iter().zip(batch.iter()).enumerate() {
            assert_eq!(
                b.outcome, s.outcome,
                "run={run_idx} req={i} ({:?})",
                reqs[i].id
            );
            assert_eq!(b.decls, s.decls, "run={run_idx} req={i}");
            assert_eq!(b.used_axioms, s.used_axioms, "run={run_idx} req={i}");
            assert_eq!(
                b.disallowed_axioms, s.disallowed_axioms,
                "run={run_idx} req={i}"
            );
            assert_eq!(b.taint_reasons, s.taint_reasons, "run={run_idx} req={i}");
            assert_eq!(b.error, s.error, "run={run_idx} req={i}");
        }
    }
}

#[test]
fn issue446_verify_caches_and_verify_sample_cli_args_and_flags() {
    let cli_default = parse_args_from(["foo.ndjson".to_string()].into_iter()).unwrap();
    assert_eq!(cli_default.verify_cache_rate, 0);
    assert!(!build_verifier_flags(&cli_default, RunMode::Ndjson)
        .iter()
        .any(|f| f.starts_with("--verify-caches") || f.starts_with("--verify-sample")));

    let cli_all =
        parse_args_from(["--verify-caches".to_string(), "foo.ndjson".to_string()].into_iter())
            .unwrap();
    assert_eq!(cli_all.verify_cache_rate, 1);
    assert!(
        build_verifier_flags(&cli_all, RunMode::Ndjson).contains(&"--verify-caches".to_string())
    );

    let cli_sample_space = parse_args_from(
        [
            "--verify-sample".to_string(),
            "100".to_string(),
            "foo.ndjson".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert_eq!(cli_sample_space.verify_cache_rate, 100);
    assert!(build_verifier_flags(&cli_sample_space, RunMode::Ndjson)
        .contains(&"--verify-sample=100".to_string()));

    let cli_sample_eq =
        parse_args_from(["--verify-sample=500".to_string(), "foo.ndjson".to_string()].into_iter())
            .unwrap();
    assert_eq!(cli_sample_eq.verify_cache_rate, 500);
    assert!(build_verifier_flags(&cli_sample_eq, RunMode::Ndjson)
        .contains(&"--verify-sample=500".to_string()));

    assert!(
        parse_args_from(["--verify-sample".to_string(), "0".to_string()].into_iter()).is_err(),
        "--verify-sample 0 must be rejected"
    );
    assert!(
        parse_args_from(["--verify-sample=0".to_string()].into_iter()).is_err(),
        "--verify-sample=0 must be rejected"
    );
    assert!(
        parse_args_from(["--verify-sample".to_string(), "abc".to_string()].into_iter()).is_err(),
        "non-numeric --verify-sample must be rejected"
    );
    assert!(
        parse_args_from(
            [
                "--verify-caches".to_string(),
                "--diff-receipt".to_string(),
                "a.json".to_string(),
                "b.json".to_string(),
            ]
            .into_iter()
        )
        .is_err(),
        "--verify-caches cannot be combined with --diff-receipt"
    );
}

#[test]
fn issue310_peak_rss_mib_cross_platform_units_and_live_query() {
    // Non-positive rusage counts clamp cleanly to 0.0.
    assert_eq!(ru_maxrss_to_mib(0, false), 0.0);
    assert_eq!(ru_maxrss_to_mib(-4096, false), 0.0);
    assert_eq!(ru_maxrss_to_mib(0, true), 0.0);
    assert_eq!(ru_maxrss_to_mib(-1_048_576, true), 0.0);

    // Linux/BSD `ru_maxrss` is in KiB -> MiB (`/ 1024`).
    assert!((ru_maxrss_to_mib(1024, false) - 1.0).abs() < 1e-12);
    assert!((ru_maxrss_to_mib(262_144, false) - 256.0).abs() < 1e-12);

    // Apple/macOS `ru_maxrss` is in bytes -> MiB (`/ 1024^2`).
    assert!((ru_maxrss_to_mib(1_048_576, true) - 1.0).abs() < 1e-12);
    assert!((ru_maxrss_to_mib(268_435_456, true) - 256.0).abs() < 1e-12);

    // Windows `PeakWorkingSetSize` is in bytes -> MiB (`/ 1024^2`).
    assert_eq!(working_set_bytes_to_mib(0), 0.0);
    assert!((working_set_bytes_to_mib(1_048_576) - 1.0).abs() < 1e-12);
    assert!((working_set_bytes_to_mib(128 * 1024 * 1024) - 128.0).abs() < 1e-12);

    // Live OS query must return a positive finite MiB value on supported hosts.
    let rss = peak_rss_mib();
    assert!(rss.is_finite());
    #[cfg(any(
        target_os = "linux",
        target_vendor = "apple",
        windows,
        all(
            target_pointer_width = "64",
            any(
                target_os = "freebsd",
                target_os = "dragonfly",
                target_os = "openbsd",
                target_os = "netbsd"
            )
        )
    ))]
    assert!(
        rss > 0.0 && rss < 1024.0 * 1024.0,
        "expected positive plausible peak RSS in MiB, got {rss}"
    );
}

#[test]
fn issue448_cli_session_budget_parsing_and_validation() {
    let cli_space = parse_args_from(
        [
            "--session-budget".to_string(),
            "6144".to_string(),
            "foo.ndjson".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert_eq!(cli_space.session_budget_mib, Some(6144));

    let cli_eq = parse_args_from(
        [
            "--session-budget=4096".to_string(),
            "foo.ndjson".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert_eq!(cli_eq.session_budget_mib, Some(4096));

    assert!(
        parse_args_from(["--session-budget".to_string(), "0".to_string()].into_iter()).is_err(),
        "--session-budget 0 must be rejected"
    );
    assert!(
        parse_args_from(["--session-budget=0".to_string()].into_iter()).is_err(),
        "--session-budget=0 must be rejected"
    );
    assert!(
        parse_args_from(["--session-budget".to_string(), "abc".to_string()].into_iter()).is_err(),
        "non-numeric --session-budget must be rejected"
    );
    assert!(
        parse_args_from(
            [
                "--session-budget".to_string(),
                "18446744073709551615".to_string()
            ]
            .into_iter()
        )
        .is_err(),
        "overflowing --session-budget must be rejected"
    );
    assert!(
        parse_args_from(["--session-budget".to_string()].into_iter()).is_err(),
        "missing --session-budget value must be rejected"
    );
    assert!(
        parse_args_from(
            [
                "--session-budget".to_string(),
                "4096".to_string(),
                "--diff-receipt".to_string(),
                "a.json".to_string(),
                "b.json".to_string(),
            ]
            .into_iter()
        )
        .is_err(),
        "--session-budget cannot be combined with --diff-receipt"
    );
}

#[test]
fn cli_parse_threads_parsing_validation_and_ndjson_parity() {
    use crate::args::{effective_parse_thread_count, MAX_CLI_THREADS};
    use crate::ndjson::check_ndjson_file_for_audit;
    use crate::report::ReceiptCollectOpts;
    use flk_frontend::io::check_file_v2_oneshot_with_parse_threads;
    use flk_ir::types::KernelOutcome;
    use flk_kernel::decl::CheckConfig;
    use flk_kernel::CheckPolicy;
    use std::time::Instant;

    let cli_default =
        parse_args_from(["-j".to_string(), "8".to_string(), "foo.ndjson".to_string()].into_iter())
            .unwrap();
    assert_eq!(cli_default.threads, Some(8));
    assert_eq!(cli_default.parse_threads, None);
    assert_eq!(
        effective_parse_thread_count(cli_default.parse_threads, 8),
        4
    );
    assert_eq!(effective_parse_thread_count(None, 4), 4);
    assert_eq!(effective_parse_thread_count(None, 2), 2);
    assert_eq!(effective_parse_thread_count(None, 1), 1);

    let cli_zero = parse_args_from(
        [
            "-j".to_string(),
            "8".to_string(),
            "--parse-threads".to_string(),
            "0".to_string(),
            "foo.ndjson".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert_eq!(cli_zero.parse_threads, Some(0));
    assert_eq!(effective_parse_thread_count(cli_zero.parse_threads, 8), 8);

    let cli_one = parse_args_from(
        [
            "-j".to_string(),
            "8".to_string(),
            "--parse-threads".to_string(),
            "1".to_string(),
            "foo.ndjson".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert_eq!(cli_one.threads, Some(8));
    assert_eq!(cli_one.parse_threads, Some(1));
    assert_eq!(effective_parse_thread_count(cli_one.parse_threads, 8), 1);

    let cli_eq =
        parse_args_from(["--parse-threads=4".to_string(), "foo.ndjson".to_string()].into_iter())
            .unwrap();
    assert_eq!(cli_eq.parse_threads, Some(4));
    assert_eq!(effective_parse_thread_count(cli_eq.parse_threads, 8), 4);
    assert_eq!(
        effective_parse_thread_count(Some(MAX_CLI_THREADS + 64), 8),
        MAX_CLI_THREADS
    );

    assert!(
        parse_args_from(["--parse-threads".to_string()].into_iter()).is_err(),
        "missing --parse-threads value must be rejected"
    );
    assert!(
        parse_args_from(["--parse-threads".to_string(), "abc".to_string()].into_iter()).is_err(),
        "non-numeric --parse-threads must be rejected"
    );
    assert!(
        parse_args_from(
            [
                "--parse-threads".to_string(),
                "1".to_string(),
                "--diff-receipt".to_string(),
                "a.json".to_string(),
                "b.json".to_string(),
            ]
            .into_iter()
        )
        .is_err(),
        "--parse-threads cannot be combined with --diff-receipt"
    );

    // End-to-end NDJSON parity: `--parse-threads 1` vs `--parse-threads 4` under `-j 4`
    // produce identical `Accepted` verdicts and `CheckStats` on both plain and audited paths.
    let ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"A\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"idA\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"ie\":2,\"const\":{\"name\":1,\"us\":[]}}\n",
        "{\"ie\":3,\"bvar\":0}\n",
        "{\"ie\":4,\"forallE\":{\"name\":3,\"type\":2,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":5,\"lam\":{\"name\":3,\"type\":2,\"body\":3,\"binderInfo\":\"default\"}}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":1,\"isUnsafe\":false}}\n",
        "{\"def\":{\"name\":2,\"levelParams\":[],\"type\":4,\"value\":5,\"hints\":{\"regular\":1},\"safety\":\"safe\",\"all\":[2]}}\n",
    );
    let tmp_path = std::env::temp_dir().join(format!(
        "flk_cli_parse_threads_parity_{}_{}.ndjson",
        std::process::id(),
        Instant::now().elapsed().as_nanos()
    ));
    std::fs::write(&tmp_path, ndjson).expect("write temp ndjson");
    let path_str = tmp_path.to_string_lossy().into_owned();
    let cfg = CheckConfig {
        num_threads: 4,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };

    let (o1, s1) = check_file_v2_oneshot_with_parse_threads(&path_str, cfg, 1);
    let (o4, s4) = check_file_v2_oneshot_with_parse_threads(&path_str, cfg, 4);
    assert!(matches!(o1, KernelOutcome::Accepted));
    assert!(matches!(o4, KernelOutcome::Accepted));
    assert_eq!(s1.total_decls, 2);
    assert_eq!(s1.total_decls, s4.total_decls);
    assert_eq!(s1.safe_checked, s4.safe_checked);

    let (ao1, as1, _, _, _, _) = check_ndjson_file_for_audit(
        &path_str,
        cfg,
        1,
        false,
        false,
        None,
        &[],
        false,
        false,
        ReceiptCollectOpts::default(),
        Instant::now(),
        false,
    );
    let (ao4, as4, _, _, _, _) = check_ndjson_file_for_audit(
        &path_str,
        cfg,
        4,
        false,
        false,
        None,
        &[],
        false,
        false,
        ReceiptCollectOpts::default(),
        Instant::now(),
        false,
    );
    let _ = std::fs::remove_file(&tmp_path);
    assert!(matches!(ao1, KernelOutcome::Accepted));
    assert!(matches!(ao4, KernelOutcome::Accepted));
    assert_eq!(as1.total_decls, 2);
    assert_eq!(as1.total_decls, as4.total_decls);
    assert_eq!(as1.safe_checked, as4.safe_checked);
}

#[test]
fn issue574_lake_subcommand_cli_args_and_project_auto_discovery() {
    use crate::lake::{
        discover_olean_modules_in_dir, elan_toolchain_dir_name, find_lake_project_root,
        resolve_lake_project_with_env,
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    // 1. CLI argument parsing for `lake`, `--lake`, `--fresh`, `--project-dir`, `--max-request-mib`.
    let cli_lake = parse_args_from(
        [
            "lake".to_string(),
            "--fresh".to_string(),
            "--project-dir".to_string(),
            "/tmp/demo".to_string(),
            "MyPkg.Main".to_string(),
            "MyPkg.Extra".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert!(cli_lake.lake_mode);
    assert!(cli_lake.fresh);
    assert_eq!(cli_lake.project_dir.as_deref(), Some("/tmp/demo"));
    assert_eq!(cli_lake.olean_modules, vec!["MyPkg.Main", "MyPkg.Extra"]);
    assert!(cli_lake.input_file.is_none());

    let cli_daemon_quota = parse_args_from(
        [
            "--serve-kproof".to_string(),
            "--max-request-mib=64".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert!(cli_daemon_quota.serve_kproof);
    assert_eq!(cli_daemon_quota.max_request_mib, Some(64));

    assert!(
        parse_args_from(["--project-dir".to_string(), "/tmp".to_string()].into_iter()).is_err(),
        "--project-dir without lake mode must be rejected"
    );
    assert!(
        parse_args_from(["--fresh".to_string(), "foo.ndjson".to_string()].into_iter()).is_err(),
        "--fresh outside lake mode must be rejected"
    );
    let cli_lake_snap = parse_args_from(
        [
            "lake".to_string(),
            "--snapshot-out".to_string(),
            "out.flksnap".to_string(),
        ]
        .into_iter(),
    )
    .unwrap();
    assert!(cli_lake_snap.lake_mode);
    assert_eq!(cli_lake_snap.snapshot_out.as_deref(), Some("out.flksnap"));
    assert!(
        parse_args_from(["--max-request-mib".to_string(), "16".to_string()].into_iter()).is_err(),
        "--max-request-mib without --serve-kproof must be rejected"
    );
    assert!(
        parse_args_from(
            [
                "--serve-kproof".to_string(),
                "--max-request-mib".to_string(),
                "0".to_string()
            ]
            .into_iter()
        )
        .is_err(),
        "--max-request-mib 0 must be rejected"
    );

    // 2. Elan toolchain name normalization, shorthand support, and traversal rejection.
    assert_eq!(
        elan_toolchain_dir_name("leanprover/lean4:v4.38.0-rc1\n").as_deref(),
        Some("leanprover--lean4---v4.38.0-rc1")
    );
    assert_eq!(
        elan_toolchain_dir_name("v4.38.0-rc1\n").as_deref(),
        Some("leanprover--lean4---v4.38.0-rc1")
    );
    assert!(elan_toolchain_dir_name("").is_none());
    assert!(elan_toolchain_dir_name("..").is_none());
    assert!(elan_toolchain_dir_name("../../attacker").is_none());
    assert!(elan_toolchain_dir_name("..\\..\\attacker").is_none());
    assert!(elan_toolchain_dir_name("lean\0evil").is_none());

    // 3. Synthetic Lake project layout auto-discovery (project root, build lib, dep package, Elan toolchain).
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "sieve_issue574_lake_{}_{}",
        std::process::id(),
        nonce
    ));
    let sub = root.join("src").join("nested");
    let own_lib = root.join(".lake/build/lib/lean");
    let dep_lib = root.join(".lake/packages/batteries/.lake/build/lib/lean");
    let elan_home = root.join("fake_elan");
    let tc_lib = elan_home.join("toolchains/leanprover--lean4---v4.38.0-rc1/lib/lean");

    std::fs::create_dir_all(&sub).unwrap();
    std::fs::create_dir_all(own_lib.join("MyPkg")).unwrap();
    std::fs::create_dir_all(&dep_lib).unwrap();
    std::fs::create_dir_all(&tc_lib).unwrap();
    std::fs::write(root.join("lakefile.toml"), "name = \"MyPkg\"\n").unwrap();
    std::fs::write(
        root.join("lean-toolchain"),
        "leanprover/lean4:v4.38.0-rc1\n",
    )
    .unwrap();
    std::fs::write(own_lib.join("MyPkg.olean"), b"stub").unwrap();
    std::fs::write(own_lib.join("MyPkg.olean.private"), b"stub").unwrap();
    std::fs::write(own_lib.join("MyPkg.olean.server"), b"stub").unwrap();
    std::fs::write(own_lib.join("MyPkg/Main.olean"), b"stub").unwrap();
    std::fs::write(own_lib.join("MyPkg/Main.ilean"), b"stub").unwrap();

    assert_eq!(find_lake_project_root(&sub), root);
    assert_eq!(
        discover_olean_modules_in_dir(&own_lib),
        vec!["MyPkg".to_string(), "MyPkg.Main".to_string()]
    );

    let resolved = resolve_lake_project_with_env(
        Some(sub.to_str().unwrap()),
        &[],
        &[],
        Some(&elan_home),
        None,
    )
    .unwrap();
    let canonical_root = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
    assert_eq!(resolved.project_root, canonical_root);
    assert_eq!(resolved.modules, vec!["MyPkg", "MyPkg.Main"]);
    let canonical_tc_lib = std::fs::canonicalize(&tc_lib).unwrap_or_else(|_| tc_lib.clone());
    let canonical_own_lib = std::fs::canonicalize(&own_lib).unwrap_or_else(|_| own_lib.clone());
    let canonical_dep_lib = std::fs::canonicalize(&dep_lib).unwrap_or_else(|_| dep_lib.clone());
    assert_eq!(
        resolved.toolchain_dir.as_deref(),
        Some(canonical_tc_lib.as_path())
    );
    assert!(
        resolved
            .search_paths
            .iter()
            .any(|p| p == canonical_own_lib.to_str().unwrap()),
        "missing own_lib in {:?}",
        resolved.search_paths
    );
    assert!(
        resolved
            .search_paths
            .iter()
            .any(|p| p == canonical_dep_lib.to_str().unwrap()),
        "missing dep_lib in {:?}",
        resolved.search_paths
    );
    assert!(
        resolved
            .search_paths
            .iter()
            .any(|p| p == canonical_tc_lib.to_str().unwrap()),
        "missing tc_lib in {:?}",
        resolved.search_paths
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn issue574_serve_kproof_per_request_memory_quota_declines_and_rolls_back() {
    use flk_frontend::daemon::{CheckOutcome, CheckRequest, DaemonBackend};
    use flk_ir::arena::intern::GlobalArena;
    use flk_ir::types::{BinderInfo, Decl, DefinitionSafety, LevelId, NameId, ReducibilityHints};
    use flk_kernel::decl::CheckConfig;
    use flk_kernel::{CheckPolicy, V2Session};

    // Build a minimal valid KPRF\x01 proving `thm_ok : P -> P := fun x => x`.
    let kproof_ok = build_kproof(
        &[(0, "thm_ok"), (0, "P"), (0, "x")],
        &[
            KExpr::Const0(2),       // 0: P
            KExpr::BVar(0),         // 1: b0
            KExpr::Forall(3, 0, 0), // 2: P -> P
            KExpr::Lam(3, 0, 1),    // 3: fun x : P => x
        ],
        &[KDecl::Thm {
            name: 1,
            ty: 2,
            val: 3,
        }],
    );

    let make_base = || -> (GlobalArena, V2Session) {
        let mut arena = GlobalArena::new();
        let e_prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_q = arena.intern_name_str(NameId::ANONYMOUS, "q");
        let e_b0 = arena.intern_bvar(0);
        let e_b1 = arena.intern_bvar(1);
        let e_q_to_q = arena.intern_forall(NameId::ANONYMOUS, e_b0, e_b1, BinderInfo::Default);
        let e_p_val = arena.intern_forall(n_q, e_prop, e_q_to_q, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_p,
            level_params: Box::new([]),
            ty: e_prop,
            val: e_p_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_p]),
        });
        let (session_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        (arena, session_res.unwrap())
    };

    // 1. Tight quota (16 bytes) must decline oversized payload cleanly without aborting.
    let (arena1, session1) = make_base();
    let mut strict_backend = KProofDaemonBackend::new(
        arena1,
        session1,
        1,
        None,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    )
    .with_max_request_bytes_for_test(16);
    let req_ok = CheckRequest {
        id: Some("r1".to_string()),
        kproof: String::new(),
        kproof_bytes: Some(kproof_ok.clone()),
        allowed_axioms: None,
        roots: None,
        threads: Some(1),
    };
    let resp_declined = strict_backend.check_kproof(&req_ok);
    strict_backend.rollback_after_check();
    assert_eq!(resp_declined.outcome, CheckOutcome::Declined);
    assert!(
        resp_declined
            .error
            .as_deref()
            .unwrap_or("")
            .contains("kproof_memory_limit"),
        "expected kproof_memory_limit diagnostic, got: {:?}",
        resp_declined.error
    );

    // 2. Quota larger than raw payload bytes (~70B) but smaller than decoded delta (~350B)
    //    must catch post-decode memory amplification and roll back cleanly.
    let (arena2, session2) = make_base();
    let mut amp_backend = KProofDaemonBackend::new(
        arena2,
        session2,
        1,
        None,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    )
    .with_max_request_bytes_for_test((kproof_ok.len() + 16) as u64);
    let base_decls_before = amp_backend.arena.decls.len();
    let resp_amp = amp_backend.check_kproof(&req_ok);
    amp_backend.rollback_after_check();
    assert_eq!(resp_amp.outcome, CheckOutcome::Declined);
    assert!(
        resp_amp
            .error
            .as_deref()
            .unwrap_or("")
            .contains("kproof_memory_limit"),
        "expected post-decode kproof_memory_limit, got: {:?}",
        resp_amp.error
    );
    assert_eq!(amp_backend.arena.decls.len(), base_decls_before);

    // 3. Generous quota (1 MiB) accepts the exact same request cleanly.
    let (arena3, session3) = make_base();
    let mut ok_backend = KProofDaemonBackend::new(
        arena3,
        session3,
        1,
        None,
        Vec::new(),
        false,
        Vec::new(),
        Vec::new(),
        None,
    )
    .with_max_request_mib(Some(1));
    let resp_ok = ok_backend.check_kproof(&req_ok);
    ok_backend.rollback_after_check();
    assert_eq!(resp_ok.outcome, CheckOutcome::Accepted, "{resp_ok:?}");
}

#[test]
fn parse_args_olean_cache_validation_and_conflicts() {
    let ok = parse_args_from(
        ["--olean", "Init.Core", "--olean-cache", "/tmp/cache"]
            .into_iter()
            .map(String::from),
    )
    .expect("valid --olean-cache");
    assert_eq!(ok.olean_cache.as_deref(), Some("/tmp/cache"));

    let ok_inline = parse_args_from(
        ["lake", "--olean-cache=/tmp/lake-cache"]
            .into_iter()
            .map(String::from),
    )
    .expect("valid lake --olean-cache=");
    assert!(ok_inline.lake_mode);
    assert_eq!(ok_inline.olean_cache.as_deref(), Some("/tmp/lake-cache"));

    // Duplicate --olean-cache
    assert!(parse_args_from(
        [
            "--olean",
            "Init",
            "--olean-cache",
            "/tmp/a",
            "--olean-cache",
            "/tmp/b",
        ]
        .into_iter()
        .map(String::from),
    )
    .is_err());

    // Missing --olean / lake
    assert!(parse_args_from(["--olean-cache", "/tmp/c"].into_iter().map(String::from)).is_err());

    // Conflicts with NDJSON, --snapshot-in, --sandbox-strict, --serve-kproof, --diff-receipt
    for bad in [
        vec!["--olean-cache", "/tmp/c", "in.ndjson"],
        vec!["--snapshot-in", "a.flksnap", "--olean-cache", "/tmp/c"],
        vec![
            "--olean",
            "Init",
            "--sandbox-strict",
            "--olean-cache",
            "/tmp/c",
        ],
        vec![
            "--olean",
            "Init",
            "--serve-kproof",
            "--olean-cache",
            "/tmp/c",
        ],
        vec![
            "--diff-receipt",
            "a.json",
            "b.json",
            "--olean-cache",
            "/tmp/c",
        ],
    ] {
        assert!(
            parse_args_from(bad.into_iter().map(String::from)).is_err(),
            "expected parse error"
        );
    }
}
