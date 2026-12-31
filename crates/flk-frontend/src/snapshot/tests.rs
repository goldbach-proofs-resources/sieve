use super::*;
use crate::kernel::decl::CheckConfig;
use crate::kernel::{check_arena_v2, V2Session};
#[cfg(feature = "native-io")]
use crate::receipt::sha256_hex;
use crate::types::{FVarId, KernelOutcome};

fn sample_rich_arena(uninterned: bool) -> GlobalArena {
    let mut a = if uninterned {
        GlobalArena::new_uninterned()
    } else {
        GlobalArena::new()
    };
    let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
    let n_num = a.intern_name_num(u_name, 7);
    let u_lv = a.intern_level(LevelNode::Param(u_name));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let max_lv = a.intern_level(LevelNode::Max(u_lv, l1));
    let _imax_lv = a.intern_level(LevelNode::IMax(l1, u_lv));

    let prop = a.push_uninterned_sort(LevelId::ZERO);
    let type0 = a.push_uninterned_sort(l1);
    let sort_max = a.push_uninterned_sort(max_lv);
    let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
    let p_const = a.push_uninterned_const(p_name, &[]);
    let b0 = a.push_uninterned_bvar(0);
    let lam_id = a.push_uninterned_lam(u_name, p_const, b0, BinderInfo::Implicit);
    let pi_id = a.push_uninterned_forall(n_num, p_const, p_const, BinderInfo::InstImplicit);
    let _let_e = a.push_uninterned_let(NameId::ANONYMOUS, type0, prop, b0, true);
    let _nat_small = a.push_uninterned_nat_u64(123_456_789);
    let _nat_big = a.push_uninterned_nat_big(&BigUint::from(1u128 << 100));
    let _str_lit = a.push_uninterned_str("hello-flksnap");
    let _mdata = a.push_uninterned_mdata(p_const);
    let _proj = a.push_uninterned_proj(p_name, 0, p_const);
    let _fvar = a.push_uninterned_fvar(FVarId(3));

    a.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let def_name = a.intern_name_str(NameId::ANONYMOUS, "my_id");
    a.push_decl(Decl::Definition {
        name: def_name,
        level_params: Box::new([]),
        ty: pi_id,
        val: lam_id,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([def_name]),
    });
    let thm_name = a.intern_name_str(NameId::ANONYMOUS, "my_thm");
    a.push_decl(Decl::Theorem {
        name: thm_name,
        level_params: Box::new([]),
        ty: pi_id,
        val: lam_id,
        all: Box::new([thm_name]),
    });
    let opq_name = a.intern_name_str(NameId::ANONYMOUS, "my_opq");
    a.push_decl(Decl::Opaque {
        name: opq_name,
        level_params: Box::new([]),
        ty: pi_id,
        val: lam_id,
        is_unsafe: false,
        all: Box::new([opq_name]),
    });
    let poly_name = a.intern_name_str(NameId::ANONYMOUS, "poly_ax");
    a.push_decl(Decl::Axiom {
        name: poly_name,
        level_params: Box::new([u_name]),
        ty: sort_max,
        is_unsafe: false,
    });
    a.extra_theorems.push(Decl::Theorem {
        name: thm_name,
        level_params: Box::new([]),
        ty: pi_id,
        val: lam_id,
        all: Box::new([thm_name]),
    });
    a
}

#[test]
fn snapshot_roundtrip_all_tables_and_v2_session_restore() {
    for uninterned in [false, true] {
        let arena = sample_rich_arena(uninterned);
        let modules = vec!["Test.Base".to_string()];
        let provenance = vec![SnapshotInputProvenance {
            module: "Test.Base".to_string(),
            kind: "olean".to_string(),
            ext: "olean".to_string(),
            bytes: 1234,
            sha256: "a".repeat(64),
        }];
        let opts = SnapshotSaveOptions {
            policy: CheckPolicy::OleanLibrary,
            flags: SNAPSHOT_FLAG_PUBLIC_ONLY,
            modules: &modules,
            provenance: &provenance,
            threads: 2,
        };
        let (bytes, save_meta) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let loaded = decode_snapshot_bytes(&bytes, 2).unwrap();

        assert_eq!(loaded.meta, save_meta);
        assert_eq!(loaded.arena.names, arena.names);
        assert_eq!(loaded.arena.levels, arena.levels);
        assert_eq!(loaded.arena.exprs, arena.exprs);
        assert_eq!(loaded.arena.cold_binders, arena.cold_binders);
        assert_eq!(loaded.arena.cold_bignats, arena.cold_bignats);
        assert_eq!(loaded.arena.cold_strings, arena.cold_strings);
        assert_eq!(loaded.arena.decl_by_name, arena.decl_by_name);
        assert_eq!(loaded.arena.inductive_blocks, arena.inductive_blocks);
        assert_eq!(
            loaded.arena.extra_theorems.len(),
            arena.extra_theorems.len()
        );
        assert_eq!(loaded.arena.is_uninterned_exprs(), uninterned);

        // Re-verifying the restored arena and restoring a V2Session both succeed!
        let (out, _) = check_arena_v2(
            &loaded.arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");

        let (session_res, _) = V2Session::from_verified_snapshot(
            &loaded.arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
        );
        let session = session_res.expect("verified snapshot session restores cleanly");
        assert_eq!(session.verified_decl_len(), loaded.arena.decls.len());
    }
}

#[test]
fn snapshot_rejects_single_bit_tamper_truncation_and_bad_version() {
    let arena = sample_rich_arena(true);
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: 0,
        modules: &[],
        provenance: &[],
        threads: 1,
    };
    let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();

    // 1. Flip 1 bit in magic/header/TOC/stripe table/payload -> EVERY one rejected!
    let probe_positions = [
        0,                                             // magic
        16,                                            // policy in header
        50,                                            // merkle root
        HEADER_LEN + 2,                                // TOC
        HEADER_LEN + NUM_SECTIONS * TOC_ENTRY_LEN + 5, // stripe table
        bytes.len() - 1,                               // last byte of payload
        bytes.len() / 2,                               // middle of payload
    ];
    for pos in probe_positions {
        let mut tampered = bytes.clone();
        tampered[pos] ^= 0x01;
        let err = decode_snapshot_bytes(&tampered, 2).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT", "pos={pos}: {err}");
    }

    // 2. Truncation and trailing bytes rejected.
    let err_trunc = decode_snapshot_bytes(&bytes[..bytes.len() - 1], 1).unwrap_err();
    assert_eq!(err_trunc.code, "SNAPSHOT_CORRUPT");
    let mut extended = bytes.clone();
    extended.push(0);
    let err_ext = decode_snapshot_bytes(&extended, 1).unwrap_err();
    assert_eq!(err_ext.code, "SNAPSHOT_CORRUPT");

    // 3. Version mismatch rejected.
    let mut bad_ver = bytes;
    bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
    let err_ver = decode_snapshot_bytes(&bad_ver, 1).unwrap_err();
    assert_eq!(err_ver.code, "SNAPSHOT_CORRUPT");
}

fn sample_multi_stripe_arena() -> GlobalArena {
    let mut arena = sample_rich_arena(true);
    // Add ~256 KiB of string literals so `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB) spans >= 4 stripes.
    let pad = "a".repeat(4096);
    for i in 0..64 {
        arena.intern_str(&format!("{i:04}-{pad}"));
    }
    arena
}

#[test]
fn snapshot_multi_stripe_parallel_sha256_matches_single_thread() {
    let arena = sample_multi_stripe_arena();
    let opts_1t = SnapshotSaveOptions {
        policy: CheckPolicy::OleanLibrary,
        flags: 0,
        modules: &["Multi.Stripe".to_string()],
        provenance: &[],
        threads: 1,
    };
    let opts_4t = SnapshotSaveOptions {
        threads: 4,
        ..opts_1t.clone()
    };
    // Exercise multiple stripes at `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB).
    let (b1, m1) =
        encode_snapshot_bytes_with_stripe_size(&arena, &opts_1t, MIN_SNAPSHOT_STRIPE_SIZE).unwrap();
    let (b4, m4) =
        encode_snapshot_bytes_with_stripe_size(&arena, &opts_4t, MIN_SNAPSHOT_STRIPE_SIZE).unwrap();
    assert!(
        m1.stripe_count >= 4,
        "expected multiple stripes, got {}",
        m1.stripe_count
    );
    assert_eq!(b1, b4);
    assert_eq!(m1, m4);

    let loaded = decode_snapshot_bytes(&b4, 4).unwrap();
    assert_eq!(loaded.meta.merkle_root_hex, m1.merkle_root_hex);
    assert_eq!(loaded.arena.decls.len(), arena.decls.len());
}

#[cfg(feature = "native-io")]
#[test]
fn snapshot_file_save_load_and_verify_inputs_detects_drift() {
    let tmp = std::env::temp_dir().join(format!(
        "flk_snap_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let olean_path = tmp.join("SnapMod.olean");
    let priv_path = tmp.join("SnapMod.olean.private");
    let snap_path = tmp.join("base.flksnap");

    let pub_bytes = b"dummy-olean-public-content";
    let priv_bytes = b"dummy-olean-private-content";
    std::fs::write(&olean_path, pub_bytes).unwrap();
    std::fs::write(&priv_path, priv_bytes).unwrap();

    let provenance = vec![
        SnapshotInputProvenance {
            module: "SnapMod".to_string(),
            kind: "olean".to_string(),
            ext: "olean".to_string(),
            bytes: pub_bytes.len() as u64,
            sha256: sha256_hex(pub_bytes),
        },
        SnapshotInputProvenance {
            module: "SnapMod".to_string(),
            kind: "olean_private".to_string(),
            ext: "olean.private".to_string(),
            bytes: priv_bytes.len() as u64,
            sha256: sha256_hex(priv_bytes),
        },
    ];
    let arena = sample_rich_arena(true);
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::OleanLibrary,
        flags: 0,
        modules: &["SnapMod".to_string()],
        provenance: &provenance,
        threads: 2,
    };
    let saved = save_snapshot_file(&snap_path, &arena, &opts).unwrap();
    let loaded = load_snapshot_file(&snap_path, 2).unwrap();
    assert_eq!(loaded.meta, saved);

    let search = OleanSearchPath::new([&tmp]);
    assert_eq!(
        verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap(),
        2
    );

    // Mutate 1 byte in `.olean.private` -> MUST reject with SNAPSHOT_INPUT_DRIFT!
    let mut drifted = priv_bytes.to_vec();
    drifted[0] ^= 0xFF;
    std::fs::write(&priv_path, &drifted).unwrap();
    let err_drift = verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap_err();
    assert_eq!(err_drift.code, "SNAPSHOT_INPUT_DRIFT", "{err_drift}");

    // Delete `.olean.private` -> MUST reject with SNAPSHOT_INPUT_MISSING!
    std::fs::remove_file(&priv_path).unwrap();
    let err_missing = verify_snapshot_inputs(&loaded.meta.provenance, &search, 2).unwrap_err();
    assert_eq!(err_missing.code, "SNAPSHOT_INPUT_MISSING", "{err_missing}");

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn issue320_snapshot_rejects_resigned_semantic_cache_forgeries_duplicate_decls_and_bad_ind_blocks()
{
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: 0,
        modules: &["RedTeam.Snap".to_string()],
        provenance: &[],
        threads: 1,
    };

    // 1. Tampered `expr_uses` (clear free-bvar bit on BVar(0)) re-hashed with valid integrity root.
    {
        let mut arena = sample_rich_arena(true);
        let b0_idx = (0..arena.num_exprs())
            .find(|&i| arena.get_expr(ExprId(i as u32)).tag == ExprTag::BVar)
            .unwrap();
        // Freeze valid `ExprHot` fields (`loose_bvar_range = 1`) before tampering `uses` alone.
        arena.tamper_expr_for_test(ExprId(b0_idx as u32), |_| {});
        arena.exprs.nodes[b0_idx].uses = 0;
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("expr_uses"), "{err}");
    }

    // 2. Tampered `loose_bvar_range` (forge open term as closed) re-hashed with valid integrity root.
    {
        let mut arena = sample_rich_arena(true);
        let b0_idx = (0..arena.num_exprs())
            .find(|&i| arena.get_expr(ExprId(i as u32)).tag == ExprTag::BVar)
            .unwrap();
        arena.tamper_expr_for_test(ExprId(b0_idx as u32), |hot| {
            hot.loose_bvar_range = 0;
        });
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("loose_bvar_range"), "{err}");
    }

    // 3. Tampered `ExprHot::flags` (strip HAS_LEVEL_PARAM or HAS_FVAR) re-hashed with valid integrity root.
    {
        let mut arena = sample_rich_arena(true);
        let sort_param_idx = (0..arena.num_exprs())
            .find(|&i| {
                let e = arena.get_expr(ExprId(i as u32));
                e.tag == ExprTag::Sort && e.flags != 0
            })
            .unwrap();
        arena.tamper_expr_for_test(ExprId(sort_param_idx as u32), |hot| {
            hot.flags = 0;
        });
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("flags"), "{err}");
    }

    // 4. Tampered v1 `decl_meta` wire bytes (forge nonzero byte in legacy 14B tail of `SEC_DECLS`),
    //    re-signed with valid stripe digest + integrity root.
    {
        let arena = sample_rich_arena(true);
        let (mut bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let mut hdr_bytes = [0u8; HEADER_LEN];
        hdr_bytes.copy_from_slice(&bytes[..HEADER_LEN]);
        let hdr = parse_snapshot_header(&hdr_bytes, bytes.len() as u64).unwrap();
        let toc_slice = &bytes[hdr.toc_start..hdr.stripes_start];
        let sec_spans = parse_toc_spans(toc_slice, &hdr).unwrap();
        let (sec_off, sec_len) = sec_spans[SEC_DECLS as usize].unwrap();
        // Last 14 bytes of SEC_DECLS are the legacy DeclMeta tail of the last declaration.
        let target_pos = hdr.payload_start + sec_off + sec_len - 12;
        bytes[target_pos] = 1;
        let new_stripes = compute_stripe_digests(
            &bytes[hdr.payload_start..hdr.expected_total as usize],
            hdr.stripe_size,
            1,
        );
        for (i, dig) in new_stripes.iter().enumerate() {
            let off = hdr.stripes_start + i * 32;
            bytes[off..off + 32].copy_from_slice(dig);
        }
        let new_root = compute_integrity_root(
            hdr.version,
            &hdr.header_prefix,
            &bytes[hdr.toc_start..hdr.stripes_start],
            &new_stripes,
        );
        bytes[48..80].copy_from_slice(&new_root);
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("decl_meta"), "{err}");
    }

    // 5. Duplicate declaration name inside `decls`.
    {
        let mut arena = sample_rich_arena(true);
        let dup = arena.decls[0].clone();
        arena.push_decl(dup);
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("duplicate declaration name"), "{err}");
    }

    // 6. Malformed `inductive_blocks` span covering an Axiom instead of Decl::Inductive.
    {
        let mut arena = sample_rich_arena(true);
        arena.inductive_blocks.push(InductiveBlockSpan {
            types_start: 0,
            types_end: 1,
            ctors_start: 1,
            ctors_end: 1,
            recs_start: 1,
            recs_end: 1,
        });
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("non-Inductive"), "{err}");
    }

    // 7. Non-theorem entry smuggled into `extra_theorems`.
    {
        let mut arena = sample_rich_arena(true);
        let ax = arena.decls[0].clone();
        arena.extra_theorems.push(ax);
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let err = decode_snapshot_bytes(&bytes, 1).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("non-theorem"), "{err}");
    }
}

#[cfg(feature = "native-io")]
#[test]
fn streaming_save_load_bit_for_bit_parity_and_tamper_rejection() {
    let arena = sample_multi_stripe_arena();
    let mods = vec!["Streaming.Test".to_string()];
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS,
        modules: &mods,
        provenance: &[],
        threads: 4,
    };
    // Use `MIN_SNAPSHOT_STRIPE_SIZE` (64 KiB) to exercise multi-stripe streaming & verification.
    let (expected_bytes, expected_meta) =
        encode_snapshot_bytes_with_stripe_size(&arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE).unwrap();
    assert!(expected_meta.stripe_count >= 4);

    let dir = std::env::temp_dir().join(format!("flk_snap_stream_test_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let path = dir.join("parity.flksnap");
    let saved_meta =
        save_snapshot_file_with_stripe_size(&path, &arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE)
            .unwrap();
    assert_eq!(saved_meta, expected_meta);

    let disk_bytes = fs::read(&path).unwrap();
    assert_eq!(
        disk_bytes, expected_bytes,
        "streaming save_snapshot_file must match encode_snapshot_bytes bit-for-bit"
    );

    for threads in [1usize, 4] {
        let (loaded, file_bytes, file_sha) =
            load_snapshot_file_with_digest(&path, threads).unwrap();
        assert_eq!(loaded.meta, expected_meta);
        assert_eq!(file_bytes, disk_bytes.len() as u64);
        assert_eq!(file_sha, sha256_hex(&disk_bytes));
        assert_eq!(loaded.arena.decls.len(), arena.decls.len());
        assert_eq!(loaded.arena.exprs, arena.exprs);
    }

    // Flip 1 bit in the payload and ensure single-pass streaming load rejects with SHA-256 error.
    let mut tampered = disk_bytes;
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    let bad_path = dir.join("tampered.flksnap");
    fs::write(&bad_path, &tampered).unwrap();
    for threads in [1usize, 4] {
        let err = load_snapshot_file(&bad_path, threads).unwrap_err();
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
        assert!(err.detail.contains("SHA-256"), "{err}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ind201_tiny_stripe_size_one_rejected_before_stripe_table_allocation() {
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..8].copy_from_slice(SNAPSHOT_MAGIC);
    hdr[8..12].copy_from_slice(&SNAPSHOT_FORMAT_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&0u32.to_le_bytes());
    hdr[16..20].copy_from_slice(&0u32.to_le_bytes());
    // Crafted `stripe_size = 1` over a 100 MiB payload would demand 3.2 GiB stripe table!
    hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
    hdr[24..32].copy_from_slice(&0u64.to_le_bytes());
    let payload_len = 100u64 * 1024 * 1024;
    hdr[32..40].copy_from_slice(&payload_len.to_le_bytes());
    hdr[40..44].copy_from_slice(&(NUM_SECTIONS as u32).to_le_bytes());
    hdr[44..48].copy_from_slice(&(payload_len as u32).to_le_bytes());
    let total = (HEADER_LEN as u64)
        + (NUM_SECTIONS as u64) * (TOC_ENTRY_LEN as u64)
        + payload_len * 32
        + payload_len;
    let err = parse_snapshot_header(&hdr, total)
        .err()
        .expect("stripe_size=1 must fail");
    assert_eq!(err.code, "SNAPSHOT_CORRUPT");
    assert!(err.detail.contains("stripe size"), "{err}");
}

#[cfg(feature = "native-io")]
#[test]
fn ind201_verify_snapshot_inputs_rejects_empty_provenance_and_verifies_kproof() {
    assert_eq!(MAX_SNAPSHOT_STRIPES, 131_072);
    let tmp = std::env::temp_dir().join(format!(
        "flk_ind201_prov_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let trusted_root = tmp.join("trusted_kp");
    let outside_dir = tmp.join("outside_secret");
    fs::create_dir_all(&trusted_root).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();
    let search = OleanSearchPath::new([&tmp]);

    // 1. Empty provenance MUST fail closed instead of returning Ok(0).
    let empty_err = verify_snapshot_inputs(&[], &search, 2).unwrap_err();
    assert_eq!(empty_err.code, "SNAPSHOT_PROVENANCE_EMPTY");

    // 2. `.kproof` provenance fails closed without explicit trusted roots.
    let kp_path = trusted_root.join("delta.kproof");
    let kp_bytes = b"KPRF\x01dummy-kproof-payload";
    fs::write(&kp_path, kp_bytes).unwrap();
    let prov = vec![SnapshotInputProvenance {
        module: kp_path.to_string_lossy().into_owned(),
        kind: "kproof".to_string(),
        ext: "kproof".to_string(),
        bytes: kp_bytes.len() as u64,
        sha256: sha256_hex(kp_bytes),
    }];
    let unconfined_err = verify_snapshot_inputs(&prov, &search, 2).unwrap_err();
    assert_eq!(unconfined_err.code, "SNAPSHOT_INPUT_UNCONFINED");

    // 3. Untrusted / escaping `.kproof` paths & `..` & mismatched `kind` fail closed without oracle leak.
    let secret_path = outside_dir.join("host_secret.txt");
    let secret_bytes = b"top-secret-host-bytes-12345";
    fs::write(&secret_path, secret_bytes).unwrap();
    let secret_sha = sha256_hex(secret_bytes);
    let outside_prov = vec![SnapshotInputProvenance {
        module: secret_path.to_string_lossy().into_owned(),
        kind: "kproof".to_string(),
        ext: "kproof".to_string(),
        bytes: 1,
        sha256: "0".repeat(64),
    }];
    let outside_err = verify_snapshot_inputs_with_roots(
        &outside_prov,
        &search,
        std::slice::from_ref(&trusted_root),
        2,
    )
    .unwrap_err();
    assert_eq!(outside_err.code, "SNAPSHOT_INPUT_UNCONFINED");
    assert!(!outside_err.detail.contains(&secret_sha));
    assert!(!outside_err.detail.contains(&secret_bytes.len().to_string()));

    let dotdot_prov = vec![SnapshotInputProvenance {
        module: "../outside_secret/host_secret.txt".to_string(),
        kind: "kproof".to_string(),
        ext: "kproof".to_string(),
        bytes: secret_bytes.len() as u64,
        sha256: secret_sha.clone(),
    }];
    let dotdot_err = verify_snapshot_inputs_with_roots(
        &dotdot_prov,
        &search,
        std::slice::from_ref(&trusted_root),
        2,
    )
    .unwrap_err();
    assert_eq!(dotdot_err.code, "SNAPSHOT_INPUT_UNCONFINED");

    let bad_kind_prov = vec![SnapshotInputProvenance {
        module: kp_path.to_string_lossy().into_owned(),
        kind: "olean".to_string(),
        ext: "kproof".to_string(),
        bytes: kp_bytes.len() as u64,
        sha256: sha256_hex(kp_bytes),
    }];
    let bad_kind_err = verify_snapshot_inputs_with_roots(
        &bad_kind_prov,
        &search,
        std::slice::from_ref(&trusted_root),
        2,
    )
    .unwrap_err();
    assert_eq!(bad_kind_err.code, "SNAPSHOT_INPUT_DRIFT");

    // 4. Confined `.kproof` provenance verifies cleanly and catches drift without echoing actual SHA-256.
    assert_eq!(
        verify_snapshot_inputs_with_roots(&prov, &search, std::slice::from_ref(&trusted_root), 2)
            .unwrap(),
        1
    );

    let mut drifted = kp_bytes.to_vec();
    drifted[0] ^= 0xFF;
    let drifted_sha = sha256_hex(&drifted);
    fs::write(&kp_path, &drifted).unwrap();
    let drift_err =
        verify_snapshot_inputs_with_roots(&prov, &search, std::slice::from_ref(&trusted_root), 2)
            .unwrap_err();
    assert_eq!(drift_err.code, "SNAPSHOT_INPUT_DRIFT");
    assert!(
        !drift_err.detail.contains(&drifted_sha),
        "drift error must not act as a SHA-256 oracle: {drift_err}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn issue388_flksnap_v2_roundtrip_compact_size_and_lazy_meta_parity() {
    let arena = sample_multi_stripe_arena();
    let mods = vec!["V2.Test".to_string()];
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS,
        modules: &mods,
        provenance: &[],
        threads: 4,
    };

    // 1. Eager v2 bytes roundtrip & verify compact encoding vs v1.
    let (v1_bytes, _) =
        encode_snapshot_bytes_with_stripe_size(&arena, &opts, MIN_SNAPSHOT_STRIPE_SIZE).unwrap();
    let (v2_bytes, v2_meta) =
        encode_snapshot_v2_bytes_with_stripe_size(&arena, &opts, None, MIN_SNAPSHOT_STRIPE_SIZE)
            .unwrap();
    assert_eq!(&v2_bytes[0..8], SNAPSHOT_MAGIC_V2);
    assert!(
        v2_bytes.len() < v1_bytes.len(),
        "v2 ({}) should be smaller than v1 ({})",
        v2_bytes.len(),
        v1_bytes.len()
    );
    let decoded_v2 = decode_snapshot_bytes(&v2_bytes, 4).unwrap();
    assert_eq!(decoded_v2.meta, v2_meta);
    assert!(decoded_v2.lazy_meta.is_none());
    assert_eq!(decoded_v2.arena.names, arena.names);
    assert_eq!(decoded_v2.arena.levels, arena.levels);
    assert_eq!(decoded_v2.arena.exprs, arena.exprs);
    assert_eq!(decoded_v2.arena.cold_binders, arena.cold_binders);
    assert_eq!(decoded_v2.arena.cold_bignats, arena.cold_bignats);
    assert_eq!(decoded_v2.arena.cold_strings, arena.cold_strings);
    assert_eq!(decoded_v2.arena.decl_by_name, arena.decl_by_name);

    // 2. Lazy v2 roundtrip with `SnapshotLazyMeta` (elided_proof_deps + demoted_theorem_slots + stripped_val_deps).
    //    Add a safe `Decl::Axiom` stub representing a demoted theorem plus an `unsafe axiom`
    //    so we can verify both valid roundtrip and strict structural rejection of forged slots.
    let mut lazy_arena = sample_multi_stripe_arena();
    let prop = lazy_arena.intern_sort(LevelId::ZERO);
    let n_demoted = lazy_arena.intern_name_str(NameId::ANONYMOUS, "DemotedThmStub");
    let demoted_slot = lazy_arena.decls.len() as u32;
    lazy_arena.push_decl(Decl::Axiom {
        name: n_demoted,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let n_unsafe_ax = lazy_arena.intern_name_str(NameId::ANONYMOUS, "UnsafeAx");
    let unsafe_slot = lazy_arena.decls.len() as u32;
    lazy_arena.push_decl(Decl::Axiom {
        name: n_unsafe_ax,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: true,
    });
    let lazy_meta = SnapshotLazyMeta {
        demoted_theorem_slots: vec![demoted_slot],
        elided_proof_deps: vec![(demoted_slot, vec![0, 1])],
        stripped_val_deps: vec![(demoted_slot, vec![0, 1])],
    };
    let lazy_opts = SnapshotSaveOptions {
        flags: SNAPSHOT_FLAG_UNINTERNED_EXPRS | SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
        ..opts.clone()
    };
    let (lazy_bytes, lazy_save_meta) = encode_snapshot_v2_bytes_with_stripe_size(
        &lazy_arena,
        &lazy_opts,
        Some(&lazy_meta),
        MIN_SNAPSHOT_STRIPE_SIZE,
    )
    .unwrap();
    assert!(lazy_save_meta.stripe_count >= 4);
    let lazy_decoded = decode_snapshot_bytes(&lazy_bytes, 4).unwrap();
    assert_eq!(lazy_decoded.meta, lazy_save_meta);
    assert_eq!(lazy_decoded.lazy_meta.as_ref(), Some(&lazy_meta));

    // 2b. Forged `SEC_LAZY_META` invariants must fail closed:
    //   - `Decl::Theorem` (slot 2) or `unsafe axiom` (`unsafe_slot`) in `demoted_theorem_slots`
    //   - non-demoted key in `stripped_val_deps`
    //   - self-loop `(demoted_slot, [demoted_slot])` in `elided_proof_deps`
    //   - non-canonical inductive-member dep in `elided_proof_deps`
    let bad_metas = [
        SnapshotLazyMeta {
            demoted_theorem_slots: vec![2], // Decl::Theorem, not safe Axiom stub
            elided_proof_deps: vec![],
            stripped_val_deps: vec![],
        },
        SnapshotLazyMeta {
            demoted_theorem_slots: vec![unsafe_slot], // unsafe axiom forbidden
            elided_proof_deps: vec![],
            stripped_val_deps: vec![],
        },
        SnapshotLazyMeta {
            demoted_theorem_slots: vec![demoted_slot],
            elided_proof_deps: vec![],
            stripped_val_deps: vec![(0, vec![1])], // key 0 not in demoted_theorem_slots
        },
        SnapshotLazyMeta {
            demoted_theorem_slots: vec![demoted_slot],
            elided_proof_deps: vec![(demoted_slot, vec![demoted_slot])], // self-loop
            stripped_val_deps: vec![],
        },
    ];
    for bad in &bad_metas {
        let err = encode_snapshot_v2_bytes_with_stripe_size(
            &lazy_arena,
            &lazy_opts,
            Some(bad),
            MIN_SNAPSHOT_STRIPE_SIZE,
        )
        .expect_err("forged SEC_LAZY_META must be rejected");
        assert_eq!(err.code, "SNAPSHOT_CORRUPT");
    }
    // Also verify direct `V2Session::from_verified_snapshot_with_elided_deps` rejects self-loops
    // and inductive-block slots/non-canonical inductive member deps!
    let (self_loop_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
        &lazy_decoded.arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
        &[(demoted_slot, vec![demoted_slot])],
    );
    assert!(
        matches!(self_loop_res, Err(KernelOutcome::Rejected(ref e)) if e.code == "SNAPSHOT_CORRUPT"),
        "self-loop elided dep must be rejected"
    );
    if let Some(span) = lazy_decoded.arena.inductive_blocks.first() {
        let ind_start = span.types_start;
        let (ind_key_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
            &lazy_decoded.arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::OleanLibrary,
                ..CheckConfig::default()
            },
            &[(ind_start, vec![0])],
        );
        assert!(
            matches!(ind_key_res, Err(KernelOutcome::Rejected(ref e)) if e.code == "SNAPSHOT_CORRUPT"),
            "inductive block slot key must be rejected"
        );
        if span.ctors_start < span.ctors_end {
            let ctor_slot = span.ctors_start;
            let (non_canon_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
                &lazy_decoded.arena,
                CheckConfig {
                    num_threads: 1,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
                &[(demoted_slot, vec![ctor_slot])],
            );
            assert!(
                matches!(non_canon_res, Err(KernelOutcome::Rejected(ref e)) if e.code == "SNAPSHOT_CORRUPT"),
                "non-canonical inductive member dep must be rejected"
            );
        }
    }

    // 3. Restoring a V2Session with persisted elided proof deps succeeds cleanly.
    let (sess_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
        &lazy_decoded.arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
        &lazy_decoded.lazy_meta.as_ref().unwrap().elided_proof_deps,
    );
    let sess = sess_res.expect("v2 lazy session restores cleanly");
    assert_eq!(sess.export_elided_proof_deps(), lazy_meta.elided_proof_deps);

    // 4. Native file bit-for-bit parity + multi-thread parallel stripe load + tamper + trailing byte rejection.
    #[cfg(feature = "native-io")]
    {
        let dir = std::env::temp_dir().join(format!(
            "flk_snap_v2_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lazy_v2.flksnap");
        let file_meta = save_snapshot_file_inner(
            &path,
            &lazy_arena,
            &lazy_opts,
            MIN_SNAPSHOT_STRIPE_SIZE,
            SNAPSHOT_FORMAT_VERSION_V2,
            Some(&lazy_meta),
        )
        .unwrap();
        assert_eq!(file_meta, lazy_save_meta);
        let disk = fs::read(&path).unwrap();
        assert_eq!(
            disk, lazy_bytes,
            "pipelined v2 file save must match encode_snapshot_v2_bytes bit-for-bit"
        );

        for threads in [1usize, 4] {
            let (loaded, fbytes, fsha) = load_snapshot_file_with_digest(&path, threads).unwrap();
            assert_eq!(loaded.meta, lazy_save_meta);
            assert_eq!(loaded.lazy_meta.as_ref(), Some(&lazy_meta));
            assert_eq!(fbytes, disk.len() as u64);
            assert_eq!(fsha, sha256_hex(&disk));
            assert_eq!(loaded.arena.exprs, lazy_arena.exprs);
        }

        // Flip 1 bit in middle stripe & last stripe -> MUST reject with SHA-256 error on both 1t and 4t.
        for flip_pos in [disk.len() / 2, disk.len() - 1] {
            let mut tampered = disk.clone();
            tampered[flip_pos] ^= 0x01;
            let bad_path = dir.join(format!("tampered_{flip_pos}.flksnap"));
            fs::write(&bad_path, &tampered).unwrap();
            for threads in [1usize, 4] {
                let err = load_snapshot_file(&bad_path, threads).unwrap_err();
                assert_eq!(err.code, "SNAPSHOT_CORRUPT");
                assert!(err.detail.contains("SHA-256"), "{err}");
            }
        }

        // Trailing byte rejected.
        let mut extended = disk;
        extended.push(0xAA);
        let ext_path = dir.join("extended.flksnap");
        fs::write(&ext_path, &extended).unwrap();
        for threads in [1usize, 4] {
            let err = load_snapshot_file(&ext_path, threads).unwrap_err();
            assert_eq!(err.code, "SNAPSHOT_CORRUPT", "{err}");
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn issue388_flksnap_v2_rejects_bad_version_missing_lazy_meta_and_oob_lazy_indices() {
    let arena = sample_rich_arena(true);
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: 0,
        modules: &[],
        provenance: &[],
        threads: 1,
    };

    // 1. Lazy flag in v2 without SnapshotLazyMeta rejected at encode time.
    let lazy_opts = SnapshotSaveOptions {
        flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
        ..opts.clone()
    };
    let err_missing = encode_snapshot_v2_bytes(&arena, &lazy_opts, None).unwrap_err();
    assert_eq!(err_missing.code, "SNAPSHOT_CORRUPT");

    // 2. Out-of-bounds & unsorted demoted_theorem_slots / dep tables rejected.
    let oob_lazy = SnapshotLazyMeta {
        demoted_theorem_slots: vec![arena.decls.len() as u32],
        ..SnapshotLazyMeta::default()
    };
    assert_eq!(
        encode_snapshot_v2_bytes(&arena, &lazy_opts, Some(&oob_lazy))
            .unwrap_err()
            .code,
        "SNAPSHOT_CORRUPT"
    );
    let dup_lazy = SnapshotLazyMeta {
        demoted_theorem_slots: vec![1, 1],
        ..SnapshotLazyMeta::default()
    };
    assert_eq!(
        encode_snapshot_v2_bytes(&arena, &lazy_opts, Some(&dup_lazy))
            .unwrap_err()
            .code,
        "SNAPSHOT_CORRUPT"
    );
    let oob_dep = SnapshotLazyMeta {
        demoted_theorem_slots: vec![2],
        elided_proof_deps: vec![(2, vec![9999])],
        stripped_val_deps: vec![],
    };
    assert_eq!(
        encode_snapshot_v2_bytes(&arena, &lazy_opts, Some(&oob_dep))
            .unwrap_err()
            .code,
        "SNAPSHOT_CORRUPT"
    );

    // 3. Version mismatch with FLKSNAP\x02 magic rejected.
    let (mut v2_bytes, _) = encode_snapshot_v2_bytes(&arena, &opts, None).unwrap();
    v2_bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        decode_snapshot_bytes(&v2_bytes, 1).unwrap_err().code,
        "SNAPSHOT_CORRUPT"
    );
    v2_bytes[8..12].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        decode_snapshot_bytes(&v2_bytes, 1).unwrap_err().code,
        "SNAPSHOT_CORRUPT"
    );
}

#[test]
fn flksnap_v1_and_v2_reject_28bit_expr_count_before_allocating() {
    use super::codec::{
        decode_sec_exprs, decode_sec_exprs_v2, decode_sec_exprs_v2_streamed, Reader,
    };
    use flk_ir::arena::intern::SnapshotStreamedPrefix;
    use flk_ir::arena::names::CompactNames;
    use flk_ir::types::LevelNode;

    let n = flk_ir::arena::intern::MAX_GLOBAL_EXPR_ID as u32;
    let payload = n.to_le_bytes();

    let mut r_v1 = Reader::new(&payload);
    let err_v1 = decode_sec_exprs(&mut r_v1)
        .expect_err("v1 decode_sec_exprs must reject n == MAX_GLOBAL_EXPR_ID before alloc_vec");
    assert_eq!(err_v1.code, "SNAPSHOT_CORRUPT");

    let mut r_v2 = Reader::new(&payload);
    let err_v2 = decode_sec_exprs_v2(&mut r_v2)
        .expect_err("v2 decode_sec_exprs_v2 must reject n == MAX_GLOBAL_EXPR_ID before alloc_vec");
    assert_eq!(err_v2.code, "SNAPSHOT_CORRUPT");

    let make_prefix = || {
        SnapshotStreamedPrefix::new(
            CompactNames::new(),
            vec![LevelNode::Zero],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("empty prefix")
    };
    let mut r_stream_max = Reader::new(&payload);
    let err_stream_max = decode_sec_exprs_v2_streamed(&mut r_stream_max, make_prefix())
        .err()
        .expect("v2 streamed must reject n == MAX_GLOBAL_EXPR_ID before allocating");
    assert_eq!(err_stream_max.code, "SNAPSHOT_CORRUPT");

    let trunc_payload = 1000u32.to_le_bytes();
    let mut r_stream_trunc = Reader::new(&trunc_payload);
    let err_stream_trunc = decode_sec_exprs_v2_streamed(&mut r_stream_trunc, make_prefix())
        .err()
        .expect("v2 streamed must reject truncated n * 2 > remaining before allocating");
    assert_eq!(err_stream_trunc.code, "SNAPSHOT_CORRUPT");
}
