use super::*;
use crate::arena::intern::{ExprInput, GlobalArena};
use crate::types::{BinderInfo, Decl, LevelId, LevelNode, NameId};

#[test]
fn sha256_matches_nist_vectors_and_streaming() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    let million_a = vec![b'a'; 1_000_000];
    let mut h = Sha256::new();
    for chunk in million_a.chunks(131) {
        h.update(chunk);
    }
    assert_eq!(
        bytes_to_hex(&h.finalize()),
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
    );
}

#[test]
fn taint_monoid_laws_and_verdict_downgrade() {
    let empty = TaintSet::empty();
    assert!(!empty.is_tainted());
    assert_eq!(empty.verdict_for_accepted(), Verdict::Verified);

    let mut a = TaintSet::empty();
    a.insert(VerificationTaint::OleanLibraryUnsafeSkipped);
    let mut b = TaintSet::empty();
    b.insert(VerificationTaint::PublicOnlySkippedPrivate);
    let mut c = TaintSet::empty();
    c.insert(VerificationTaint::PermittedExtraAxioms);

    // Identity & idempotency
    assert_eq!(a.join(&empty), a);
    assert_eq!(empty.join(&a), a);
    assert_eq!(a.join(&a), a);

    // Commutativity & associativity
    assert_eq!(a.join(&b), b.join(&a));
    assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));

    let joined = a.join(&b).join(&c);
    assert_eq!(joined.verdict_for_accepted(), Verdict::TaintedVerified);
}

#[test]
fn canonical_expr_hasher_ignores_mdata_binder_info_and_alpha_renaming() {
    let mut arena = GlobalArena::new();
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_v = arena.intern_name_str(NameId::ANONYMOUS, "v");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_y = arena.intern_name_str(NameId::ANONYMOUS, "y");
    let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "t1");
    let n_t2 = arena.intern_name_str(NameId::ANONYMOUS, "t2");
    let n_t3 = arena.intern_name_str(NameId::ANONYMOUS, "t3");

    let lu = arena.intern_level(LevelNode::Param(n_u));
    let lv = arena.intern_level(LevelNode::Param(n_v));
    let su = arena.intern_sort(lu);
    let sv = arena.intern_sort(lv);
    let b0 = arena.intern_bvar(0);

    let ty1 = arena.intern_forall(n_x, su, b0, BinderInfo::Default);
    let ty2_inner = arena.intern_mdata(b0);
    let ty2_dom = arena.intern_mdata(sv);
    let ty2 = arena.intern_forall(n_y, ty2_dom, ty2_inner, BinderInfo::Implicit);

    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let s1 = arena.intern_sort(l1);
    let ty3 = arena.intern_forall(n_x, s1, b0, BinderInfo::Default);

    let d1 = Decl::Axiom {
        name: n_t1,
        level_params: Box::new([n_u]),
        ty: ty1,
        is_unsafe: false,
    };
    let d2 = Decl::Axiom {
        name: n_t2,
        level_params: Box::new([n_v]),
        ty: ty2,
        is_unsafe: false,
    };
    let d3 = Decl::Axiom {
        name: n_t3,
        level_params: Box::new([]),
        ty: ty3,
        is_unsafe: false,
    };

    let mut hasher = CanonicalExprHasher::new();
    let h1 = hasher.decl_type_sha256(&arena, &d1);
    let h2 = hasher.decl_type_sha256(&arena, &d2);
    let h3 = hasher.decl_type_sha256(&arena, &d3);
    assert_eq!(
        h1, h2,
        "alpha-renamed level param, binder name, BinderInfo, and MData must hash identically"
    );
    assert_ne!(h1, h3, "distinct type must produce distinct hash");
}

#[test]
fn canonical_expr_hasher_handles_deep_nesting_without_stack_overflow() {
    let mut arena = GlobalArena::new();
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_deep = arena.intern_name_str(NameId::ANONYMOUS, "deep");
    let prop = arena.intern_sort(LevelId::ZERO);
    let mut cur = prop;
    for _ in 0..20_000 {
        cur = arena.intern_forall(n_x, prop, cur, BinderInfo::Default);
    }
    let d = Decl::Axiom {
        name: n_deep,
        level_params: Box::new([]),
        ty: cur,
        is_unsafe: false,
    };
    let mut hasher = CanonicalExprHasher::new();
    let digest = hasher.decl_type_sha256(&arena, &d);
    assert!(is_valid_sha256_hex(&digest));
}

fn sample_clean_receipt() -> ReceiptV1 {
    ReceiptV1 {
        schema_version: 1,
        verifier: VerifierInfo {
            git_rev: "abc1234".to_string(),
            version: "0.1.0".to_string(),
            policy: CheckPolicy::StrictArena,
            flags: vec!["--strict-arena".to_string()],
        },
        inputs: vec![ReceiptInput {
            kind: "kproof".to_string(),
            path: "thm.kproof".to_string(),
            bytes: 128,
            sha256: "a".repeat(64),
        }],
        targets: vec![ReceiptTarget {
            name: "Goldbach.Main".to_string(),
            type_sha256: "b".repeat(64),
        }],
        verdict: Verdict::Verified,
        axioms: vec!["propext".to_string()],
        sorry_declarations: Vec::new(),
        unsafe_skipped: 0,
        trust_axioms: 0,
        failure_kind: None,
        failure_reason: None,
        taint_reasons: Vec::new(),
    }
}

#[test]
fn strict_receipt_parser_roundtrips_and_rejects_duplicates_unknown_fields_and_forgeries() {
    let r = sample_clean_receipt();
    let json = r.to_json_pretty();
    let parsed = ReceiptV1::from_json_str(&json).expect("valid receipt roundtrips");
    assert_eq!(parsed, r);

    // Duplicate root key
    let dup_root = json.replace(
        "\"schema_version\": 1,",
        "\"schema_version\": 1, \"schema_version\": 1,",
    );
    assert!(ReceiptV1::from_json_str(&dup_root).is_err());

    // Unknown root key
    let unk_root = json.replace(
        "\"schema_version\": 1,",
        "\"schema_version\": 1, \"extra\": true,",
    );
    assert!(ReceiptV1::from_json_str(&unk_root).is_err());

    // Unknown nested verifier key
    let unk_ver = json.replace("\"git_rev\":", "\"bogus\": 1, \"git_rev\":");
    assert!(ReceiptV1::from_json_str(&unk_ver).is_err());

    // Duplicate nested input key
    let dup_inp = json.replace(
        "\"kind\": \"kproof\"",
        "\"kind\": \"kproof\", \"kind\": \"kproof\"",
    );
    assert!(ReceiptV1::from_json_str(&dup_inp).is_err());

    // Bad schema_version
    let bad_ver = json.replace("\"schema_version\": 1", "\"schema_version\": 2");
    assert!(ReceiptV1::from_json_str(&bad_ver).is_err());

    // Contradictory forgery: verified + non-empty taint_reasons
    let forged = json.replace(
        "\"taint_reasons\": []",
        "\"taint_reasons\": [\"public_only_skipped_private\"]",
    );
    assert!(ReceiptV1::from_json_str(&forged).is_err());

    // Trailing garbage
    let trailing = format!("{json} null");
    assert!(ReceiptV1::from_json_str(&trailing).is_err());
}

#[test]
fn diff_receipts_classifies_tier_a_b_c_correctly() {
    let base = sample_clean_receipt();

    // TierA: new taint + verdict downgrade
    let mut head_taint = base.clone();
    head_taint.verdict = Verdict::TaintedVerified;
    head_taint
        .taint_reasons
        .push(VerificationTaint::PublicOnlySkippedPrivate);
    let d_taint = diff_receipts(&base, &head_taint);
    assert!(d_taint.has_regressions());
    assert!(d_taint
        .tier_a
        .iter()
        .any(|s| s.contains("added_taint_reason: public_only_skipped_private")));

    // TierA: added axiom
    let mut head_ax = base.clone();
    head_ax.axioms.push("Classical.choice".to_string());
    let d_ax = diff_receipts(&base, &head_ax);
    assert!(d_ax.has_regressions());
    assert!(d_ax
        .tier_a
        .iter()
        .any(|s| s.contains("added_axiom: Classical.choice")));

    // TierA: tampered target type hash
    let mut head_type = base.clone();
    head_type.targets[0].type_sha256 = "c".repeat(64);
    let d_type = diff_receipts(&base, &head_type);
    assert!(d_type.has_regressions());
    assert!(d_type
        .tier_a
        .iter()
        .any(|s| s.contains("changed_target_type: Goldbach.Main")));

    // TierA: removed target
    let mut head_rem = base.clone();
    head_rem.targets.clear();
    let d_rem = diff_receipts(&base, &head_rem);
    assert!(d_rem.has_regressions());
    assert!(d_rem
        .tier_a
        .iter()
        .any(|s| s.contains("removed_target: Goldbach.Main")));

    // TierB + TierC only: input sha256 changed, verifier version changed, new target added -> no regression!
    let mut head_ok = base.clone();
    head_ok.verifier.version = "0.2.0".to_string();
    head_ok.inputs[0].sha256 = "d".repeat(64);
    head_ok.targets.push(ReceiptTarget {
        name: "Goldbach.Aux".to_string(),
        type_sha256: "e".repeat(64),
    });
    let d_ok = diff_receipts(&base, &head_ok);
    assert!(!d_ok.has_regressions());
    assert_eq!(d_ok.tier_b.len(), 2);
    assert_eq!(d_ok.tier_c.len(), 1);
}

#[test]
fn canonical_hasher_handles_all_expr_tags() {
    let mut arena = GlobalArena::new();
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_s = arena.intern_name_num(n_x, 42);
    let prop = arena.intern_sort(LevelId::ZERO);
    let nat = arena.intern_nat_u64(123);
    let big = arena.intern_nat_big(&(num_bigint::BigUint::from(1u64) << 80));
    let txt = arena.intern_str("hello");
    let b0 = arena.intern_bvar(0);
    let c = arena.intern_const(n_s, &[LevelId::ZERO]);
    let app = arena.intern_app(c, nat);
    let proj = arena.intern_proj(n_x, 0, b0);
    let let_e = arena.intern_let(n_x, prop, big, proj, true);
    let lam = arena.intern_lam(n_x, prop, app, BinderInfo::Default);
    let all = arena.intern_forall(n_x, prop, let_e, BinderInfo::Default);
    let final_e = arena.intern_expr(ExprInput::App {
        fn_id: lam,
        arg_id: txt,
    });
    let d = Decl::Axiom {
        name: n_s,
        level_params: Box::new([]),
        ty: arena.intern_app(all, final_e),
        is_unsafe: false,
    };
    let mut hasher = CanonicalExprHasher::new();
    let digest = hasher.decl_type_sha256(&arena, &d);
    assert!(is_valid_sha256_hex(&digest));
}

#[test]
fn validate_invariants_rejects_forged_verified_tainted_and_failure_receipts() {
    // 1. Verdict::Verified must reject compiler-trust and non-standard axioms.
    for bad_ax in [
        "Lean.trustCompiler",
        "Lean.ofReduceBool",
        "Custom.Axiom",
        "sorryAx",
    ] {
        let mut r = sample_clean_receipt();
        r.axioms.push(bad_ax.to_string());
        let json = r.to_json_pretty();
        assert!(
            ReceiptV1::from_json_str(&json).is_err(),
            "expected Verified with axiom {bad_ax} to fail invariant validation"
        );
    }

    // 2. Verdict::Verified must reject tainting flags.
    for bad_flag in [
        "--allow-unsafe",
        "--public-only",
        "--lazy-proofs",
        "--snapshot-in",
        "--allowed-axioms=propext,Evil.ax",
    ] {
        let mut r = sample_clean_receipt();
        r.verifier.flags.push(bad_flag.to_string());
        let json = r.to_json_pretty();
        assert!(
            ReceiptV1::from_json_str(&json).is_err(),
            "expected Verified with flag {bad_flag} to fail invariant validation"
        );
    }

    // Non-tainting flags like --allowed-axioms=propext and empty --allowed-axioms= are fine.
    let mut r_ok = sample_clean_receipt();
    r_ok.verifier
        .flags
        .push("--allowed-axioms=propext".to_string());
    assert!(r_ok.validate_invariants().is_ok());

    // 3. Verdict::TaintedVerified must include implied taint reasons.
    let mut r_missing_sorry_taint = sample_clean_receipt();
    r_missing_sorry_taint.verdict = Verdict::TaintedVerified;
    r_missing_sorry_taint
        .taint_reasons
        .push(VerificationTaint::PublicOnlySkippedPrivate);
    r_missing_sorry_taint.axioms.push("sorryAx".to_string());
    assert!(r_missing_sorry_taint.validate_invariants().is_err());

    let mut r_missing_flag_taint = sample_clean_receipt();
    r_missing_flag_taint.verdict = Verdict::TaintedVerified;
    r_missing_flag_taint
        .taint_reasons
        .push(VerificationTaint::PublicOnlySkippedPrivate);
    r_missing_flag_taint
        .verifier
        .flags
        .push("--lazy-proofs".to_string());
    assert!(r_missing_flag_taint.validate_invariants().is_err());

    let mut r_missing_snap_taint = sample_clean_receipt();
    r_missing_snap_taint.verdict = Verdict::TaintedVerified;
    r_missing_snap_taint
        .taint_reasons
        .push(VerificationTaint::PublicOnlySkippedPrivate);
    r_missing_snap_taint
        .verifier
        .flags
        .push("--snapshot-in".to_string());
    assert!(r_missing_snap_taint.validate_invariants().is_err());

    r_missing_snap_taint
        .taint_reasons
        .push(VerificationTaint::SnapshotLoadedBase);
    assert!(r_missing_snap_taint.validate_invariants().is_ok());
    let snap_roundtrip = ReceiptV1::from_json_str(&r_missing_snap_taint.to_json_pretty()).unwrap();
    assert_eq!(snap_roundtrip, r_missing_snap_taint);
    let snap_diff = diff_receipts(&sample_clean_receipt(), &snap_roundtrip);
    assert!(snap_diff.has_regressions());
    assert!(snap_diff
        .tier_a
        .iter()
        .any(|s| s == "added_taint_reason: snapshot_loaded_base"));

    // 4. Failure verdicts must carry non-null failure_kind and non-empty failure_reason.
    for v in [Verdict::Rejected, Verdict::Declined, Verdict::ToolError] {
        let mut r_null_kind = sample_clean_receipt();
        r_null_kind.verdict = v;
        r_null_kind.failure_kind = None;
        r_null_kind.failure_reason = Some("boom".to_string());
        assert!(
            ReceiptV1::from_json_str(&r_null_kind.to_json_pretty()).is_err(),
            "expected {v:?} with failure_kind=null to fail validation"
        );
    }
}

#[test]
fn parser_handles_multimegabyte_strings_in_linear_time_and_from_file_validates() {
    // Construct a >2 MiB receipt with long UTF-8 + escaped strings to guard against O(N^2) regression.
    let mut r = sample_clean_receipt();
    let big_name = format!("{}\\哈基米\"end", "a".repeat(2 * 1024 * 1024));
    r.targets.push(ReceiptTarget {
        name: big_name.clone(),
        type_sha256: "f".repeat(64),
    });
    let json = r.to_json_compact();
    assert!(json.len() > 2 * 1024 * 1024);

    let parsed = ReceiptV1::from_json_str(&json).expect("2+ MiB receipt must parse cleanly");
    assert_eq!(parsed.targets[1].name, big_name);

    let dir = std::env::temp_dir().join(format!("flk-receipt-file-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // Directory path must be rejected by from_file as non-regular file.
    assert!(ReceiptV1::from_file(&dir).is_err());

    let file_path = dir.join("ok.json");
    write_atomic(&file_path, r.to_json_pretty().as_bytes()).unwrap();
    let loaded = ReceiptV1::from_file(&file_path).expect("from_file loads written receipt");
    assert_eq!(loaded, r);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn diff_classifies_removed_verify_builtins_as_tier_a_regression() {
    let mut base = sample_clean_receipt();
    base.verifier.flags.push("--verify-builtins".to_string());
    let head = sample_clean_receipt();

    let diff_removed = diff_receipts(&base, &head);
    assert!(
        diff_removed.has_regressions(),
        "removing --verify-builtins must be a TierA trust regression: {diff_removed:?}"
    );
    assert!(
        diff_removed
            .tier_a
            .iter()
            .any(|s| s == "removed_flag: --verify-builtins"),
        "expected removed_flag: --verify-builtins in TierA, got {:?}",
        diff_removed.tier_a
    );

    let diff_added = diff_receipts(&head, &base);
    assert!(!diff_added.has_regressions());
    assert!(
        diff_added
            .tier_c
            .iter()
            .any(|s| s == "added_flag: --verify-builtins"),
        "expected added_flag: --verify-builtins in TierC, got {:?}",
        diff_added.tier_c
    );
}

#[test]
fn hash_reader_streaming_retries_eintr() {
    struct FlakyReader<'a> {
        chunks: &'a [&'a [u8]],
        idx: usize,
        interrupt_next: bool,
    }
    impl Read for FlakyReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.interrupt_next {
                self.interrupt_next = false;
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "simulated EINTR",
                ));
            }
            if self.idx >= self.chunks.len() {
                return Ok(0);
            }
            let chunk = self.chunks[self.idx];
            self.idx += 1;
            self.interrupt_next = true;
            let n = chunk.len().min(buf.len());
            buf[..n].copy_from_slice(&chunk[..n]);
            Ok(n)
        }
    }
    let reader = FlakyReader {
        chunks: &[b"hello ", b"sieve", b" receipt"],
        idx: 0,
        interrupt_next: true,
    };
    let (len, hex) = hash_reader_streaming(reader).expect("EINTR must be retried");
    assert_eq!(len, 19);
    assert_eq!(hex, sha256_hex(b"hello sieve receipt"));
}

#[cfg(all(feature = "native-io", unix))]
#[test]
fn from_file_rejects_symlink() {
    let dir = std::env::temp_dir().join(format!("flk-receipt-symlink-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let target = dir.join("real.json");
    let link = dir.join("link.json");
    let r = sample_clean_receipt();
    fs::write(&target, r.to_json_compact()).unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let err = ReceiptV1::from_file(&link).expect_err("symlink receipt must be rejected");
    assert!(
        err.contains("cannot open receipt"),
        "unexpected error message: {err}"
    );
    let _ = fs::remove_dir_all(&dir);
}
