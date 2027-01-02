use super::compact::{decode_name_64, AsciiIe, Compact, SwarNameRec};
use super::schema::ExportVersion;
use super::sink::IdMap;
use super::*;
use crate::types::*;
use num_bigint::BigUint;

#[test]
fn parse_full_v310_features_and_arbitrary_key_order() {
    // Deliberately scrambles top-level & nested JSON key order, uses sparse/out-of-order IDs,
    // UTF-8 escapes + surrogate pair, inline u64 & >u64::MAX natVal, mdata, and all decl kinds.
    let ndjson = concat!(
        "{\"meta\":{\"lean\":{\"version\":\"4.35.0\",\"githash\":\"abc\"},\"format\":{\"version\":\"3.1.0\"},\"exporter\":{\"name\":\"lean4export\",\"version\":\"3.1.0\"}}}\n",
        "{\"str\":{\"str\":\"u\",\"pre\":0},\"in\":10}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"My\\u03b1\\n\\uD83D\\uDE00\"}}\n",
        "{\"num\":{\"i\":4283319217,\"pre\":2},\"in\":5}\n",
        "{\"in\":1000000,\"str\":{\"pre\":0,\"str\":\"SparseName\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":2,\"str\":\"mk\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":2,\"str\":\"rec\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Q\"}}\n",
        "{\"il\":2,\"succ\":0}\n",
        "{\"il\":1,\"succ\":2}\n",
        "{\"param\":10,\"il\":3}\n",
        "{\"max\":[1,3],\"il\":4}\n",
        "{\"il\":5,\"imax\":[3,0]}\n",
        "{\"sort\":0,\"ie\":0}\n",
        "{\"ie\":1,\"sort\":4}\n",
        "{\"bvar\":0,\"ie\":2}\n",
        "{\"const\":{\"us\":[3],\"name\":2},\"ie\":3}\n",
        "{\"app\":{\"arg\":0,\"fn\":3},\"ie\":4}\n",
        "{\"lam\":{\"body\":2,\"binderInfo\":\"implicit\",\"type\":0,\"name\":10},\"ie\":5}\n",
        "{\"ie\":6,\"lam\":{\"name\":2,\"type\":0,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"forallE\":{\"type\":0,\"body\":2,\"name\":10,\"binderInfo\":\"strictImplicit\"},\"ie\":7}\n",
        "{\"letE\":{\"nondep\":false,\"body\":2,\"value\":0,\"type\":0,\"name\":10},\"ie\":8}\n",
        "{\"proj\":{\"struct\":4,\"idx\":1,\"typeName\":2},\"ie\":9}\n",
        "{\"natVal\":\"42\",\"ie\":10}\n",
        "{\"ie\":11,\"natVal\":\"18446744073709551616\"}\n",
        "{\"strVal\":\"hello\\t\\\"world\\\"\\u0021\",\"ie\":12}\n",
        "{\"mdata\":{\"data\":{\"nested\":[1,true,null,-3.5e2]},\"expr\":12},\"ie\":13}\n",
        "{\"axiom\":{\"type\":0,\"isUnsafe\":false,\"name\":1000000,\"levelParams\":[10]}}\n",
        "{\"def\":{\"value\":5,\"type\":7,\"safety\":\"safe\",\"name\":5,\"levelParams\":[10],\"hints\":{\"regular\":7},\"all\":[5]}}\n",
        "{\"thm\":{\"all\":[10],\"value\":6,\"type\":7,\"name\":10,\"levelParams\":[]}}\n",
        "{\"opaque\":{\"all\":[3],\"value\":5,\"type\":7,\"name\":3,\"levelParams\":[],\"isUnsafe\":false}}\n",
        "{\"quot\":{\"type\":0,\"name\":6,\"levelParams\":[10],\"kind\":\"type\"}}\n",
        "{\"inductive\":{\"recs\":[{\"type\":7,\"rules\":[{\"rhs\":5,\"nfields\":1,\"ctor\":3}],\"numParams\":0,\"numMotives\":1,\"numMinors\":1,\"numIndices\":0,\"name\":4,\"levelParams\":[10],\"k\":false,\"isUnsafe\":false,\"all\":[2]}],\"types\":[{\"type\":1,\"numParams\":0,\"numNested\":0,\"numIndices\":0,\"name\":2,\"levelParams\":[10],\"isUnsafe\":false,\"isReflexive\":false,\"isRec\":false,\"ctors\":[3],\"all\":[2]}],\"ctors\":[{\"type\":7,\"numParams\":0,\"numFields\":1,\"name\":3,\"levelParams\":[10],\"isUnsafe\":false,\"induct\":2,\"cidx\":0}]}}\n"
    );

    let arena = parse_ndjson(ndjson.as_bytes()).expect("valid v3.1.0 ndjson should parse");
    assert_eq!(arena.format_version.as_deref(), Some("3.1.0"));
    assert_eq!(arena.num_decls(), 8); // axiom + def + thm + opaque + quot + ind + ctor + rec
    assert_eq!(arena.inductive_blocks.len(), 1);

    let block = arena.inductive_blocks[0];
    assert_eq!((block.types_start, block.types_end), (5, 6));
    assert_eq!((block.ctors_start, block.ctors_end), (6, 7));
    assert_eq!((block.recs_start, block.recs_end), (7, 8));

    // Verify both ie:5 (implicit Lam) and ie:6 (default Lam) are parsed and preserved as
    // distinct uninterned Lam nodes sharing the same domain/body structure.
    let def_decl = arena.get_decl(DeclId(1));
    let thm_decl = arena.get_decl(DeclId(2));
    match (def_decl, thm_decl) {
        (
            Decl::Definition {
                val: def_val,
                hints,
                safety,
                ..
            },
            Decl::Theorem { val: thm_val, .. },
        ) => {
            assert_ne!(def_val, thm_val);
            let def_hot = arena.get_expr(*def_val);
            let thm_hot = arena.get_expr(*thm_val);
            assert_eq!(def_hot.tag, ExprTag::Lam);
            assert_eq!(thm_hot.tag, ExprTag::Lam);
            assert_eq!((def_hot.a, def_hot.b), (thm_hot.a, thm_hot.b));
            assert_eq!(*hints, ReducibilityHints::Regular(7));
            assert_eq!(*safety, DefinitionSafety::Safe);
        }
        _ => panic!("unexpected decl kinds"),
    }

    // Verify escaped UTF-8 + surrogate pair name & string literal.
    let mut found_unicode_name = false;
    for n in &arena.names {
        if let crate::arena::names::NameRef::Str { s, .. } = n {
            if s == "My\u{03b1}\n\u{1F600}" {
                found_unicode_name = true;
            }
        }
    }
    assert!(found_unicode_name, "decoded unicode + surrogate name");
    assert!(arena
        .cold_strings
        .iter()
        .any(|s| s.as_ref() == "hello\t\"world\"!"));

    // Verify >u64::MAX BigUint literal was stored in cold_bignats.
    let expected_big = BigUint::parse_bytes(b"18446744073709551616", 10).unwrap();
    assert_eq!(arena.cold_bignats, vec![expected_big]);
}

#[test]
fn rejects_malformed_ndjson_and_duplicate_or_missing_ids() {
    // Undefined expr reference
    let err = parse_ndjson(b"{\"ie\":0,\"app\":{\"fn\":99,\"arg\":0}}\n").unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");

    // Duplicate top-level ID key
    let err = parse_ndjson(b"{\"ie\":0,\"bvar\":0,\"ie\":1}\n").unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");

    // Duplicate top-level payload key
    let err = parse_ndjson(b"{\"ie\":0,\"bvar\":0,\"sort\":0}\n").unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");

    // Trailing comma
    let err = parse_ndjson(b"{\"ie\":0,\"bvar\":0,}\n").unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");

    // Unpaired UTF-16 surrogate
    let err = parse_ndjson(b"{\"ie\":0,\"strVal\":\"\\uD800\"}\n").unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");

    // Mismatched ID tag and payload
    let err = parse_ndjson(b"{\"in\":1,\"bvar\":0}\n").unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");

    // Unsupported NDJSON format version
    let err = parse_ndjson(b"{\"meta\":{\"format\":{\"version\":\"2.0.0\"}}}\n").unwrap_err();
    assert_eq!(err.code, "UNSUPPORTED_FORMAT");
}

#[test]
fn wave0_decl_all_reserved_quot_and_future_format_declined() {
    use crate::types::KernelOutcome;

    let meta = "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n";

    // 1. Export version 3.2.0 is supported (Lean v4.38+); future version 3.3.0 must Decline.
    let v320_out = check_ndjson_bytes(b"{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n");
    assert!(
        matches!(v320_out, KernelOutcome::Accepted),
        "version 3.2.0 should be Accepted, got {v320_out:?}"
    );
    let ver_out = check_ndjson_bytes(b"{\"meta\":{\"format\":{\"version\":\"3.3.0\"}}}\n");
    assert!(
        matches!(ver_out, KernelOutcome::Declined(ref msg) if msg.contains("3.3.0")),
        "version 3.3.0 should Decline, got {ver_out:?}"
    );

    // 2. Future inductive flag `isK` must Decline when bool, Reject when malformed.
    let base_ind = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"inductive\":{\"ctors\":[],\"recs\":[],\"types\":[{\"all\":[1],\"ctors\":[],\"isK\":false,\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n"
    );
    let isk_out = check_ndjson_bytes(base_ind.as_bytes());
    assert!(
        matches!(isk_out, KernelOutcome::Declined(ref msg) if msg.contains("isK")),
        "isK flag should Decline, got {isk_out:?}"
    );
    let isk_bad = base_ind.replace("\"isK\":false", "\"isK\":\"bad\"");
    let isk_bad_out = check_ndjson_bytes(isk_bad.as_bytes());
    assert!(
        matches!(isk_bad_out, KernelOutcome::Rejected(ref e) if e.code == "PARSE_ERROR"),
        "malformed isK value should Reject with PARSE_ERROR, got {isk_bad_out:?}"
    );

    // 3. Declaration group `all` validation across canonical fast-path and fallback paths.
    // Lean v4.38.0-rc1's official kernel (and real Mathlib `Mathlib.Util.CompileInductive`
    // definitions) accept `all` values that are empty, lack `name` itself, or contain duplicates,
    // while rejecting out-of-bounds `NameId` references.
    let hdr = format!(
        "{meta}\
         {{\"in\":1,\"str\":{{\"pre\":0,\"str\":\"D\"}}}}\n\
         {{\"in\":2,\"str\":{{\"pre\":0,\"str\":\"E\"}}}}\n\
         {{\"il\":1,\"succ\":0}}\n\
         {{\"ie\":0,\"sort\":0}}\n\
         {{\"ie\":1,\"sort\":1}}\n\
         {{\"ie\":2,\"bvar\":0}}\n\
         {{\"ie\":3,\"bvar\":1}}\n\
         {{\"ie\":4,\"forallE\":{{\"binderInfo\":\"default\",\"body\":3,\"name\":0,\"type\":2}}}}\n\
         {{\"ie\":5,\"forallE\":{{\"binderInfo\":\"default\",\"body\":4,\"name\":0,\"type\":0}}}}\n\
         {{\"ie\":6,\"lam\":{{\"binderInfo\":\"default\",\"body\":2,\"name\":0,\"type\":2}}}}\n\
         {{\"ie\":7,\"lam\":{{\"binderInfo\":\"default\",\"body\":6,\"name\":0,\"type\":0}}}}\n"
    );
    for ok_all in ["[]", "[2]", "[1,1]", "[1,2]"] {
        // Canonical fast def
        let def_fast = format!(
            "{hdr}{{\"def\":{{\"all\":{ok_all},\"hints\":\"abbrev\",\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"
        );
        let out = check_ndjson_bytes(def_fast.as_bytes());
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "fast def all={ok_all} should accept (matching Lean 4.38 kernel), got {out:?}"
        );
        // General-path def (scrambled keys)
        let def_gen = format!(
            "{hdr}{{\"def\":{{\"name\":1,\"all\":{ok_all},\"hints\":\"abbrev\",\"levelParams\":[],\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"
        );
        let out = check_ndjson_bytes(def_gen.as_bytes());
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "general def all={ok_all} should accept (matching Lean 4.38 kernel), got {out:?}"
        );
        // Canonical fast thm (`∀ (P : Prop), P → P := fun P h => h`)
        let thm_fast = format!(
            "{hdr}{{\"thm\":{{\"all\":{ok_all},\"levelParams\":[],\"name\":1,\"type\":5,\"value\":7}}}}\n"
        );
        let out = check_ndjson_bytes(thm_fast.as_bytes());
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "fast thm all={ok_all} should accept (matching Lean 4.38 kernel), got {out:?}"
        );
        // Opaque
        let opq = format!(
            "{hdr}{{\"opaque\":{{\"all\":{ok_all},\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"type\":1,\"value\":0}}}}\n"
        );
        let out = check_ndjson_bytes(opq.as_bytes());
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "opaque all={ok_all} should accept (matching Lean 4.38 kernel), got {out:?}"
        );
    }
    for oob_all in ["[3]", "[1,3]"] {
        for (label, line) in [
            (
                "fast def",
                format!("{{\"def\":{{\"all\":{oob_all},\"hints\":\"abbrev\",\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"),
            ),
            (
                "general def",
                format!("{{\"def\":{{\"name\":1,\"all\":{oob_all},\"hints\":\"abbrev\",\"levelParams\":[],\"safety\":\"safe\",\"type\":1,\"value\":0}}}}\n"),
            ),
            (
                "fast thm",
                format!("{{\"thm\":{{\"all\":{oob_all},\"levelParams\":[],\"name\":1,\"type\":5,\"value\":7}}}}\n"),
            ),
            (
                "opaque",
                format!("{{\"opaque\":{{\"all\":{oob_all},\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"type\":1,\"value\":0}}}}\n"),
            ),
        ] {
            let src = format!("{hdr}{line}");
            let out = check_ndjson_bytes(src.as_bytes());
            assert!(
                matches!(out, KernelOutcome::Rejected(_)),
                "{label} oob all={oob_all} must reject, got {out:?}"
            );
        }
    }

    // 4. Reserved quotient names rejected as plain axioms in DirectProgram NDJSON path; siblings allowed.
    let qhdr = format!(
        "{meta}\
         {{\"in\":1,\"str\":{{\"pre\":0,\"str\":\"Quot\"}}}}\n\
         {{\"in\":2,\"str\":{{\"pre\":1,\"str\":\"mk\"}}}}\n\
         {{\"in\":3,\"str\":{{\"pre\":1,\"str\":\"lift\"}}}}\n\
         {{\"in\":4,\"str\":{{\"pre\":1,\"str\":\"ind\"}}}}\n\
         {{\"in\":5,\"str\":{{\"pre\":1,\"str\":\"other\"}}}}\n\
         {{\"ie\":0,\"sort\":0}}\n"
    );
    for id in [1u32, 2, 3, 4] {
        let s = format!(
            "{qhdr}{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":{id},\"type\":0}}}}\n"
        );
        let out = check_ndjson_bytes(s.as_bytes());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "RESERVED_QUOT_NAME"),
            "reserved quot name id={id} as axiom should reject with RESERVED_QUOT_NAME, got {out:?}"
        );
    }
    let ok_other = format!(
        "{qhdr}{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"type\":0}}}}\n"
    );
    assert!(
        matches!(
            check_ndjson_bytes(ok_other.as_bytes()),
            KernelOutcome::Accepted
        ),
        "Quot.other as axiom must accept"
    );
}

#[test]
fn rejects_duplicate_ids_across_sparse_dense_boundary() {
    // Minimal repro: ie:32768 starts in sparse (max_dense_idx == 32768),
    // then count becomes 1 so max_dense_idx == 32776 and the second ie:32768
    // takes the dense branch.
    let minimal = concat!(
        "{\"il\":1,\"succ\":0}\n",
        "{\"ie\":32768,\"sort\":0}\n",
        "{\"ie\":32768,\"sort\":1}\n",
    );
    let err = parse_ndjson(minimal.as_bytes()).unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");
    assert!(
        err.detail.contains("duplicate expr id 32768"),
        "unexpected error: {}",
        err.detail
    );

    // Larger repro: ie:50000 goes into sparse, then ie:0..2160 grow count so
    // 50000 falls under max_dense_idx (50056) and within MAX_DENSE_GAP, then
    // ie:50000 is inserted again into dense.
    let mut sparse_to_dense = String::from("{\"ie\":50000,\"bvar\":0}\n");
    for i in 0..2160u64 {
        use std::fmt::Write;
        let _ = writeln!(sparse_to_dense, "{{\"ie\":{i},\"bvar\":0}}");
    }
    sparse_to_dense.push_str("{\"ie\":50000,\"bvar\":1}\n");
    let err = parse_ndjson(sparse_to_dense.as_bytes()).unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");
    assert!(
        err.detail.contains("duplicate expr id 50000"),
        "unexpected error: {}",
        err.detail
    );

    // Also cover the idx == dense.len() and idx < dense.len() (UNSET_ID hole)
    // dense branches colliding with an earlier sparse insert.
    let mut map_eq = IdMap::new("expr", 0, None);
    map_eq.set(32768, 10, 1).unwrap();
    for i in 0..32768u64 {
        map_eq.set(i, i as u32, (i + 2) as usize).unwrap();
    }
    let err = map_eq.set(32768, 11, 32770).unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");
    assert_eq!(map_eq.get(32768, 32771).unwrap(), 10);

    let mut map_hole = IdMap::new("expr", 0, None);
    map_hole.set(32768, 10, 1).unwrap();
    for i in 0..32768u64 {
        map_hole.set(i, i as u32, (i + 2) as usize).unwrap();
    }
    map_hole.set(32769, 99, 32770).unwrap();
    let err = map_hole.set(32768, 11, 32771).unwrap_err();
    assert_eq!(err.code, "PARSE_ERROR");
    assert_eq!(map_hole.get(32768, 32772).unwrap(), 10);
}

#[test]
fn issue491_expr_id_map_frozen_identity_prefix_o1_memory_and_boundary_parity() {
    use super::sink::ExprIdMap;

    // 1. O(1) memory proof: 1,000,000-element contiguous prefix followed by one late jump
    //    must freeze `identity_prefix = 1_000_000` with O(1) suffix allocation (never 4 MiB!).
    let mut big = ExprIdMap::new();
    big.direct_len = Some(1_000_000);
    big.set(1_000_005, 1_000_000, 1_000_001).unwrap();
    assert!(big.direct_len.is_none());
    assert!(
        big.fallback_dense_len() <= 16,
        "late jump must allocate only suffix slots, got dense len {}",
        big.fallback_dense_len()
    );
    assert_eq!(big.get(0, 1).unwrap(), 0);
    assert_eq!(big.get(999_999, 1).unwrap(), 999_999);
    assert_eq!(big.get(1_000_005, 1).unwrap(), 1_000_000);
    // Hole in suffix [1_000_000..1_000_005) must stay undefined until explicitly filled.
    assert_eq!(big.get(1_000_002, 2).unwrap_err().code, "PARSE_ERROR");
    // Prefix tail redefinition must be rejected as duplicate.
    let dup = big.set(999_999, 1_000_001, 3).unwrap_err();
    assert!(dup.detail.contains("duplicate expr id 999999"));
    // Filling a suffix hole works and subsequent duplicate is rejected.
    big.set(1_000_002, 1_000_001, 4).unwrap();
    assert_eq!(big.get(1_000_002, 5).unwrap(), 1_000_001);
    assert!(big
        .set(1_000_002, 1_000_002, 6)
        .unwrap_err()
        .detail
        .contains("duplicate expr id 1000002"));
    // `u64::MAX` sparse ID works and rejects duplicate.
    big.set(u64::MAX, 1_000_002, 7).unwrap();
    assert_eq!(big.get(u64::MAX, 8).unwrap(), 1_000_002);
    assert!(big
        .set(u64::MAX, 1_000_003, 9)
        .unwrap_err()
        .detail
        .contains("duplicate expr id 18446744073709551615"));

    // 2. Sparse-to-dense suffix boundary collision after non-zero frozen prefix:
    //    prefix = 1000, `far_id = 45_000` starts in sparse (`max_dense_idx = 40_768`), then
    //    insert 1000 suffix items (`1000..2000`) so `max_dense_idx = 48_776 > 45_000` and
    //    `45_000 - (1000 + 1000) <= MAX_DENSE_GAP`; duplicating `45_000` enters the dense
    //    suffix branch and MUST still detect the earlier sparse entry without overwriting it!
    let mut map = ExprIdMap::new();
    for i in 0..1_000u64 {
        map.set(i, i as u32, (i + 1) as usize).unwrap();
    }
    let far_id = 45_000u64;
    map.set(far_id, 5_000, 1_001).unwrap();
    assert_eq!(map.fallback_dense_len(), 0);
    for i in 1_000..2_000u64 {
        map.set(i, (6_000 + i) as u32, (i + 2) as usize).unwrap();
    }
    let dup_far = map.set(far_id, 9_999, 2_003).unwrap_err();
    assert!(dup_far.detail.contains("duplicate expr id 45000"));
    assert_eq!(map.get(far_id, 2_004).unwrap(), 5_000);

    // 3. End-to-end sequential, parallel, GlobalArena, and DirectProgram parity on a late-jump
    //    NDJSON stream (contiguous prefix, then high shifted ie + backfilled hole + u64::MAX).
    let mut ndjson = String::from(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n\
         {\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n\
         {\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n\
         {\"ie\":0,\"sort\":0}\n",
    );
    for i in 1..64u64 {
        use std::fmt::Write;
        let _ = writeln!(ndjson, "{{\"ie\":{i},\"bvar\":0}}");
    }
    // Jump from 64 to 120, then fill hole 80, then use 18446744073709551615 (`u64::MAX`), then decl.
    ndjson.push_str(
        "{\"ie\":120,\"const\":{\"name\":1,\"us\":[]}}\n\
         {\"ie\":80,\"app\":{\"fn\":120,\"arg\":0}}\n\
         {\"ie\":18446744073709551615,\"forallE\":{\"name\":2,\"type\":0,\"body\":0,\"binderInfo\":\"default\"}}\n\
         {\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
    );
    let arena_seq = parse_ndjson(ndjson.as_bytes()).unwrap();
    let dp_seq = parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena).unwrap();
    assert_eq!(arena_seq.decls.len(), dp_seq.total_decls());

    // First-error parity across sequential GlobalArena, DirectProgram, and parallel DirectProgram
    // on duplicate prefix tail.
    let mut bad = ndjson.clone();
    bad.push_str("{\"ie\":63,\"sort\":0}\n");
    let e_seq = parse_ndjson(bad.as_bytes()).unwrap_err();
    let e_dp = parse_ndjson_direct(bad.as_bytes(), CheckPolicy::StrictArena).unwrap_err();
    assert_eq!(e_seq.code, "PARSE_ERROR");
    assert_eq!(e_seq.detail, e_dp.detail);
    assert!(e_seq.detail.contains("duplicate expr id 63"));

    #[cfg(feature = "native-io")]
    {
        use super::parallel::parse_ndjson_reader_direct_parallel_with_window;
        let raw = ndjson.as_bytes();
        let mut cursor = std::io::Cursor::new(raw);
        let (res_par, _) = parse_ndjson_reader_direct_parallel_with_window(
            &mut cursor,
            raw.len(),
            raw.len() as u64,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            512,
            "<par>",
            false,
            CheckPolicy::StrictArena,
            4,
        )
        .unwrap();
        let dp_par = res_par.unwrap();
        assert_eq!(dp_par.expr_count(), dp_seq.expr_count());
        assert_eq!(dp_par.total_decls(), dp_seq.total_decls());

        let bad_raw = bad.as_bytes();
        let mut bad_cursor = std::io::Cursor::new(bad_raw);
        let (bad_res_par, _) = parse_ndjson_reader_direct_parallel_with_window(
            &mut bad_cursor,
            bad_raw.len(),
            bad_raw.len() as u64,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            512,
            "<par-bad>",
            false,
            CheckPolicy::StrictArena,
            4,
        )
        .unwrap();
        let e_par = bad_res_par.unwrap_err();
        assert_eq!(e_par.code, "PARSE_ERROR");
        assert_eq!(e_par.detail, e_seq.detail);
    }
}

#[test]
fn parse_all_real_corpus_files_if_present() {
    use std::path::{Path, PathBuf};

    fn collect_ndjson(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_ndjson(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("ndjson") {
                out.push(p);
            }
        }
    }

    let roots = [
        Path::new("/home/ubuntu/arena-assets"),
        Path::new("/root/fast-lean-kernel-assets"),
    ];
    let Some(root) = roots.into_iter().find(|p| p.exists()) else {
        return;
    };

    let mut files = Vec::new();
    collect_ndjson(&root.join("good"), &mut files);
    collect_ndjson(&root.join("bad"), &mut files);
    collect_ndjson(&root.join("lean-kernel-arena"), &mut files);
    files.sort();
    assert!(!files.is_empty(), "expected ndjson assets under {:?}", root);

    // Preload all files into memory so timing reflects pure in-memory parse throughput.
    let blobs: Vec<(PathBuf, Vec<u8>)> = files
        .into_iter()
        .map(|path| {
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("failed reading {}: {e}", path.display()));
            (path, bytes)
        })
        .collect();

    let total_bytes: usize = blobs.iter().map(|(_, b)| b.len()).sum();
    let mut total_decls: usize = 0;
    let t0 = std::time::Instant::now();
    for (path, bytes) in &blobs {
        let arena = parse_ndjson(bytes)
            .unwrap_or_else(|e| panic!("failed parsing {}: {e}", path.display()));
        total_decls += arena.num_decls();
    }
    let elapsed = t0.elapsed();
    let mb_s = (total_bytes as f64 / (1024.0 * 1024.0)) / elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "[ndjson corpus] parsed {} files ({:.2} MiB, {} decls) in {:.3}s ({:.1} MiB/s pure parse)",
        blobs.len(),
        total_bytes as f64 / (1024.0 * 1024.0),
        total_decls,
        elapsed.as_secs_f64(),
        mb_s
    );
}

#[test]
fn issue241_ndjson_natval_cap_leading_zero_meta_dup_and_opaque_is_unsafe() {
    // 1. Leading zeros in natVal must be rejected ("0" stays valid).
    let valid_zero = b"{\"ie\":0,\"natVal\":\"0\"}\n";
    assert!(parse_ndjson(valid_zero).is_ok());

    for bad_nat in [
        b"{\"ie\":0,\"natVal\":\"00\"}\n".as_slice(),
        b"{\"ie\":0,\"natVal\":\"007\"}\n".as_slice(),
    ] {
        let err = parse_ndjson(bad_nat).unwrap_err();
        assert_eq!(
            err.code, "PARSE_ERROR",
            "leading-zero natVal must be rejected"
        );
    }

    // 2. Oversized natVal (> 138_098 digits) must be rejected in O(1) without BigUint parse DoS.
    let mut huge = Vec::with_capacity(150_050);
    huge.extend_from_slice(b"{\"ie\":0,\"natVal\":\"1");
    huge.resize(huge.len() + 149_999, b'0');
    huge.extend_from_slice(b"\"}\n");
    let t0 = std::time::Instant::now();
    let err_huge = parse_ndjson(&huge).unwrap_err();
    assert_eq!(err_huge.code, "PARSE_ERROR");
    assert!(
        t0.elapsed().as_millis() < 200,
        "oversized natVal rejected too slowly"
    );

    // 3. Duplicate keys inside `meta` or `meta.format` must be rejected.
    for dup_meta in [
        b"{\"meta\":{\"format\":{\"version\":\"3.1.0\",\"version\":\"3.1.0\"}}}\n".as_slice(),
        b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"},\"format\":{\"version\":\"3.1.0\"}}}\n"
            .as_slice(),
    ] {
        let err = parse_ndjson(dup_meta).unwrap_err();
        assert_eq!(
            err.code, "PARSE_ERROR",
            "duplicate key in meta must be rejected"
        );
    }

    // 4. Missing `isUnsafe` on `opaque` must be rejected rather than silently defaulting false.
    let opaque_no_unsafe = concat!(
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Op\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"opaque\":{\"name\":1,\"levelParams\":[],\"type\":0,\"value\":0,\"all\":[1]}}\n"
    );
    let err_op = parse_ndjson(opaque_no_unsafe.as_bytes()).unwrap_err();
    assert_eq!(
        err_op.code, "PARSE_ERROR",
        "opaque missing required isUnsafe must be rejected"
    );
}

#[test]
fn issue269_ndjson_20_digit_u64_external_ids_in_compact_lines() {
    // 20-digit u64 IDs (e.g. u64::MAX = 18446744073709551615 and 10^19 + 1) inside
    // compact `const.us`, `thm.levelParams`, and `thm.all` must fall back from
    // Compact::number() to JsonCursor rather than truncating to 19 digits and failing
    // on immediate get_level/get_name lookup.
    let doc = concat!(
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"BigThm\"}}\n",
        "{\"in\":10000000000000000001,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":18446744073709551615,\"str\":{\"pre\":0,\"str\":\"BigAll\"}}\n",
        "{\"il\":18446744073709551615,\"param\":10000000000000000001}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"const\":{\"name\":1,\"us\":[18446744073709551615]},\"ie\":1}\n",
        "{\"thm\":{\"name\":1,\"levelParams\":[10000000000000000001],\"type\":0,\"value\":1,\"all\":[18446744073709551615]}}\n",
    );
    let arena = parse_ndjson(doc.as_bytes())
        .expect("valid 20-digit u64 external IDs must parse via fallback");
    assert_eq!(arena.num_decls(), 1);
    let thm_name = arena.lookup_name_path(&["BigThm"]).expect("BigThm name");
    let did = arena.get_decl_id(thm_name).expect("BigThm decl");
    assert!(matches!(arena.get_decl(did), Decl::Theorem { .. }));
}

#[test]
fn issue249_rejects_duplicate_json_keys_in_skip_value_and_escaped_aliases() {
    // 1. Duplicate keys inside skipped `meta.*` sub-objects (`meta.lean`, `meta.exporter`, `meta.format.extra`).
    for (label, doc) in [
        (
            "meta.lean duplicate version",
            r#"{"meta":{"lean":{"version":"4.35.0","version":"4.36.0"}}}"#,
        ),
        (
            "meta.exporter duplicate key via unicode escape alias",
            r#"{"meta":{"exporter":{"name":"a","\u006eame":"b"}}}"#,
        ),
        (
            "meta.format nested extra object duplicate key",
            r#"{"meta":{"format":{"version":"3.1.0","extra":{"k":1,"k":2}}}}"#,
        ),
        (
            "meta duplicate key via unicode escape alias",
            r#"{"meta":{"format":{"version":"3.1.0"},"for\u006dat":{"version":"3.1.0"}}}"#,
        ),
    ] {
        let mut bytes = doc.as_bytes().to_vec();
        bytes.push(b'\n');
        let err = parse_ndjson(&bytes).unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR", "case={label}: {err:?}");
    }

    // 2. Duplicate keys inside `mdata.data` objects and nested arrays of objects.
    for (label, mdata_line) in [
        (
            "mdata.data top-level duplicate key",
            r#"{"ie":1,"mdata":{"data":{"a":1,"a":2},"expr":0}}"#,
        ),
        (
            "mdata.data nested array object escaped duplicate key",
            r#"{"ie":1,"mdata":{"data":[{"x":1,"\u0078":2}],"expr":0}}"#,
        ),
        (
            "mdata.data deeply nested object duplicate key",
            r#"{"ie":1,"mdata":{"data":{"outer":{"inner":{"dup":true,"dup":false}}},"expr":0}}"#,
        ),
    ] {
        let doc = format!("{{\"ie\":0,\"sort\":0}}\n{mdata_line}\n");
        let err = parse_ndjson(doc.as_bytes()).unwrap_err();
        assert_eq!(err.code, "PARSE_ERROR", "case={label}: {err:?}");
    }
}

#[test]
fn compact_crlf_strings_and_apps_preserve_record_boundaries() {
    let doc = concat!(
        "{\"ie\":0,\"strVal\":\"α 🦀\"}\r\n",
        "{\"ie\":1,\"sort\":0}\r\n",
        "{\"app\":{\"arg\":0,\"fn\":1},\"ie\":2}\r\n",
        "{\"ie\":3,\"strVal\":\"\"}"
    );
    let mut parser = NdjsonParser::with_input_len(doc.len());
    let mut rest = doc.as_bytes();
    for line in 1..=4 {
        rest = parser
            .compact_line(rest, line)
            .expect("compact record")
            .unwrap();
    }
    assert!(rest.is_empty());
    assert_eq!(parser.sink.num_exprs(), 4);
    assert_eq!(parser.sink.get_lit_str(ExprId(0)), "α 🦀");
    assert_eq!(parser.sink.get_lit_str(ExprId(3)), "");

    for invalid in [
        b"{\"ie\":4,\"strVal\":\"bad\nline\"}\r\n".as_slice(),
        b"{\"ie\":4,\"strVal\":\"\xff\"}\r\n",
        b"{\"ie\":4,\"strVal\":\"x\",\"ie\":5}\r\n",
        b"{\"ie\":4,\"strVal\":\"x\"}\rx\n",
        b"{\"ie\":4,\"strVal\":\"\\uD800\"}\r\n",
    ] {
        assert!(parser.compact_line(invalid, 5).is_none());
        assert_eq!(parse_ndjson(invalid).unwrap_err().code, "PARSE_ERROR");
    }
    assert_eq!(parser.sink.num_exprs(), 4);
    let escaped = b"{\"ie\":4,\"strVal\":\"a\\u000ab\"}\r\n";
    assert!(parser.compact_line(escaped, 5).is_none());
    assert_eq!(
        parse_ndjson(escaped).unwrap().get_lit_str(ExprId(0)),
        "a\nb"
    );
}

#[test]
fn streaming_short_reads_preserve_partial_records_and_digest() {
    struct ShortReads<'a>(&'a [u8]);
    impl std::io::Read for ShortReads<'_> {
        fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
            let n = dst.len().min(7).min(self.0.len());
            dst[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }
    let payload = "α".repeat(65_536);
    let doc = format!(
        "{{\"ie\":0,\"sort\":0}}\r\n{{\"ie\":1,\"strVal\":\"{payload}\"}}\r\n{{\"ie\":2,\"sort\":0}}"
    );
    let raw = doc.as_bytes();
    let (result, summary) = parse_ndjson_reader_inner(
        &mut ShortReads(raw),
        0,
        raw.len() as u64,
        "<short>",
        true,
        128,
    )
    .unwrap();
    let arena = result.unwrap();
    // Direct uninterned NDJSON indexing preserves 1:1 `ie` -> `ExprId` mapping without
    // global `expr_table` hash-consing during parse.
    assert_eq!(arena.num_exprs(), 3);
    assert_eq!(arena.get_expr(ExprId(0)), arena.get_expr(ExprId(2)));
    assert_eq!(arena.get_lit_str(ExprId(1)), payload);
    assert_eq!(summary.bytes_read, raw.len() as u64);
    assert_eq!(summary.sha256, Some(crate::receipt::sha256_hex(raw)));
}

#[test]
fn p1_expr_uses_bitmask_and_swar_number_edges() {
    use crate::arena::intern::expr_uses;
    let doc = concat!(
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"il\":1,\"param\":1}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"bvar\":0,\"ie\":2}\n",
        "{\"bvar\":3,\"ie\":3}\n",
        "{\"bvar\":14,\"ie\":4}\n",
        "{\"app\":{\"arg\":3,\"fn\":2},\"ie\":5}\n",
        "{\"ie\":6,\"lam\":{\"binderInfo\":\"default\",\"body\":5,\"name\":2,\"type\":0}}\n",
        "{\"ie\":7,\"lam\":{\"binderInfo\":\"default\",\"body\":4,\"name\":2,\"type\":1}}\n",
    );
    let arena = parse_ndjson(doc.as_bytes()).unwrap();
    assert_eq!(arena.get_expr_uses(ExprId(0)), 0);
    assert_eq!(arena.get_expr_uses(ExprId(1)), expr_uses::OPEN_LEVELS);
    assert_eq!(arena.get_expr_uses(ExprId(2)), 1 << 0);
    assert_eq!(arena.get_expr_uses(ExprId(3)), 1 << 3);
    assert_eq!(arena.get_expr_uses(ExprId(4)), expr_uses::HIGH);
    assert_eq!(arena.get_expr_uses(ExprId(5)), (1 << 0) | (1 << 3));
    // Under one binder: BVar(0) is bound, BVar(3) becomes BVar(2).
    assert_eq!(arena.get_expr_uses(ExprId(6)), 1 << 2);
    // Under one binder: exact 0..=61 uses shift BVar(14) down to BVar(13) without sticky HIGH;
    // domain sets OPEN_LEVELS.
    assert_eq!(
        arena.get_expr_uses(ExprId(7)),
        (1 << 13) | expr_uses::OPEN_LEVELS
    );

    // SWAR number parser boundary cases (0..=19 digits, leading zeros, <8 bytes).
    for (raw, expected) in [
        (b"0,12345678".as_slice(), Some(0u64)),
        (b"7}".as_slice(), Some(7)),
        (b"12345678,".as_slice(), Some(12_345_678)),
        (b"123456789,".as_slice(), Some(123_456_789)),
        (
            b"9999999999999999999,".as_slice(),
            Some(9_999_999_999_999_999_999),
        ),
        (b"01,12345678".as_slice(), None),
        (b"01}".as_slice(), None),
        (b"18446744073709551615,".as_slice(), None),
    ] {
        let mut c = Compact(raw);
        assert_eq!(c.number(), expected, "raw={:?}", std::str::from_utf8(raw));
    }
}

#[test]
fn issue296_streaming_ndjson_matches_in_memory_across_chunk_boundaries() {
    // Mix compact exporter-ordered lines, reordered lines, CRLF, blank lines, and EOF without '\n'.
    let doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\r\n",
        "\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"A\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"bvar\":0,\"ie\":2}\n",
        "{\"app\":{\"arg\":0,\"fn\":0},\"ie\":3}\n",
        "{\"lam\":{\"binderInfo\":\"default\",\"body\":2,\"name\":2,\"type\":0},\"ie\":4}\n",
        "{\"forallE\":{\"binderInfo\":\"implicit\",\"body\":0,\"name\":2,\"type\":0},\"ie\":5}\n",
        "   \t  \r\n",
        "{\"def\":{\"all\":[1],\"hints\":{\"regular\":1},\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":5,\"value\":4}}"
    );
    let raw = doc.as_bytes();
    let expected = parse_ndjson(raw).expect("in-memory parse must succeed");
    let expected_sha = crate::receipt::sha256_hex(raw);

    for chunk_size in [1usize, 2, 7, 13, 31, 64, 256, 4096] {
        let mut cursor = std::io::Cursor::new(raw);
        let (arena_res, summary) = parse_ndjson_reader_inner(
            &mut cursor,
            raw.len(),
            raw.len() as u64,
            "<test>",
            true,
            chunk_size,
        )
        .unwrap_or_else(|e| panic!("chunk_size={chunk_size}: {e:?}"));
        let arena =
            arena_res.unwrap_or_else(|e| panic!("chunk_size={chunk_size} parse error: {e:?}"));
        assert_eq!(
            arena.num_names(),
            expected.num_names(),
            "chunk_size={chunk_size}"
        );
        assert_eq!(
            arena.num_levels(),
            expected.num_levels(),
            "chunk_size={chunk_size}"
        );
        assert_eq!(
            arena.num_exprs(),
            expected.num_exprs(),
            "chunk_size={chunk_size}"
        );
        assert_eq!(
            arena.num_decls(),
            expected.num_decls(),
            "chunk_size={chunk_size}"
        );
        assert_eq!(summary.bytes_read, raw.len() as u64);
        assert!(summary.has_records);
        assert_eq!(summary.sha256.as_deref(), Some(expected_sha.as_str()));
    }
}

#[test]
fn issue296_streaming_ndjson_long_line_empty_limit_and_error_digest() {
    // 1. Single line significantly longer than chunk_size must grow, parse, and shrink cleanly.
    let payload_str = "z".repeat(512);
    let long_doc = format!("{{\"ie\":0,\"strVal\":\"{payload_str}\"}}\n{{\"ie\":1,\"sort\":0}}\n");
    let long_bytes = long_doc.as_bytes();
    let mut cursor = std::io::Cursor::new(long_bytes);
    let (arena_res, summary) =
        parse_ndjson_reader_inner(&mut cursor, 0, long_bytes.len() as u64, "<long>", true, 16)
            .expect("long line within max_bytes should succeed");
    let arena = arena_res.expect("long line must parse");
    assert_eq!(arena.num_exprs(), 2);
    assert_eq!(arena.cold_strings.len(), 1);
    assert_eq!(arena.cold_strings[0].as_ref(), payload_str);
    assert_eq!(summary.bytes_read, long_bytes.len() as u64);
    assert_eq!(
        summary.sha256.as_deref(),
        Some(crate::receipt::sha256_hex(long_bytes).as_str())
    );

    // 2. Empty and whitespace-only streams report has_records = false with exact digest.
    for empty in [b"".as_slice(), b"  \t\r\n \n".as_slice()] {
        let mut cur = std::io::Cursor::new(empty);
        let (res, sum) = parse_ndjson_reader_inner(&mut cur, 0, 1024, "<empty>", true, 4)
            .expect("empty stream should not be transport error");
        assert!(res.is_ok());
        assert!(!sum.has_records);
        assert_eq!(sum.bytes_read, empty.len() as u64);
        assert_eq!(
            sum.sha256.as_deref(),
            Some(crate::receipt::sha256_hex(empty).as_str())
        );
    }

    // 3. Exceeding max_bytes by even 1 byte mid-stream triggers NDJSON_LIMIT.
    let mut over_cur = std::io::Cursor::new(long_bytes);
    let err_lim = parse_ndjson_reader_inner(
        &mut over_cur,
        0,
        (long_bytes.len() - 1) as u64,
        "<limit>",
        true,
        16,
    )
    .expect_err("stream exceeding max_bytes must fail");
    assert_eq!(err_lim.code, "NDJSON_LIMIT", "got {err_lim:?}");

    // 4. Mid-stream parse error with compute_sha256=true drains to compute full-stream digest,
    //    while compute_sha256=false stops early without reading the tail.
    let bad_doc = b"{\"ie\":0,\"bvar\":0,\"ie\":1}\n{\"ie\":2,\"sort\":0}\n{\"ie\":3,\"sort\":0}\n";
    let mut bad_cur_hash = std::io::Cursor::new(bad_doc.as_slice());
    let (bad_res_hash, bad_sum_hash) =
        parse_ndjson_reader_inner(&mut bad_cur_hash, 0, 1024, "<bad>", true, 16)
            .expect("parse error should not be transport error");
    assert_eq!(bad_res_hash.unwrap_err().code, "PARSE_ERROR");
    assert_eq!(bad_sum_hash.bytes_read, bad_doc.len() as u64);
    assert_eq!(
        bad_sum_hash.sha256.as_deref(),
        Some(crate::receipt::sha256_hex(bad_doc).as_str())
    );

    let mut bad_cur_fast = std::io::Cursor::new(bad_doc.as_slice());
    let (bad_res_fast, bad_sum_fast) =
        parse_ndjson_reader_inner(&mut bad_cur_fast, 0, 1024, "<bad>", false, 16)
            .expect("parse error should not be transport error");
    assert_eq!(bad_res_fast.unwrap_err().code, "PARSE_ERROR");
    assert!(bad_sum_fast.sha256.is_none());
    assert!(
        bad_sum_fast.bytes_read < bad_doc.len() as u64,
        "compute_sha256=false should short-circuit on first parse error"
    );

    // 5. Parse error followed by tail exceeding max_bytes still enforces NDJSON_LIMIT when hashing.
    let mut bad_cur_over = std::io::Cursor::new(bad_doc.as_slice());
    let err_bad_over = parse_ndjson_reader_inner(
        &mut bad_cur_over,
        0,
        (bad_doc.len() - 1) as u64,
        "<bad_over>",
        true,
        16,
    )
    .expect_err("draining oversized bad stream must still enforce NDJSON_LIMIT");
    assert_eq!(err_bad_over.code, "NDJSON_LIMIT", "got {err_bad_over:?}");
}

#[test]
fn issue302_compact_line_new_branches_and_seen_keys_overflow_parity() {
    let doc = concat!(
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"D\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"il\":1,\"param\":1}\n",
        "{\"il\":2,\"succ\":1}\n",
        "{\"il\":3,\"max\":[1,2]}\n",
        "{\"il\":4,\"imax\":[2,0]}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":4}\n",
        "{\"bvar\":0,\"ie\":2}\n",
        "{\"ie\":3,\"letE\":{\"body\":2,\"name\":4,\"nondep\":false,\"type\":0,\"value\":0}}\n",
        "{\"ie\":4,\"letE\":{\"body\":2,\"name\":4,\"nondep\":true,\"type\":0,\"value\":0}}\n",
        "{\"ie\":5,\"proj\":{\"idx\":1,\"struct\":2,\"typeName\":2}}\n",
        "{\"ie\":6,\"natVal\":\"0\"}\n",
        "{\"ie\":7,\"natVal\":\"1234567890123456789\"}\n",
        "{\"ie\":8,\"natVal\":\"18446744073709551616\"}\n",
        "{\"ie\":9,\"mdata\":{\"data\":{\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9,\"k10\":10},\"expr\":7}}\n",
        "{\"def\":{\"all\":[2],\"hints\":{\"regular\":5},\"levelParams\":[1],\"name\":2,\"safety\":\"safe\",\"type\":0,\"value\":3}}\n",
        "{\"def\":{\"all\":[4],\"hints\":\"abbrev\",\"levelParams\":[],\"name\":4,\"safety\":\"partial\",\"type\":0,\"value\":4}}\n",
        "{\"thm\":{\"all\":[3],\"levelParams\":[1],\"name\":3,\"type\":0,\"value\":5}}\n",
    );
    let mut arena = parse_ndjson(doc.as_bytes()).expect("all new compact_line branches must parse");
    assert_eq!(arena.num_decls(), 3);
    assert_eq!(arena.cold_bignats.len(), 1);
    arena.finalize_readonly();
    assert_eq!(arena.num_decls(), 3);

    // Verify SeenKeys Small->Large transition still rejects duplicates beyond 8 keys.
    let dup_10 = "{\"ie\":0,\"sort\":0}\n{\"ie\":1,\"mdata\":{\"data\":{\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9,\"k1\":10},\"expr\":0}}\n";
    assert_eq!(
        parse_ndjson(dup_10.as_bytes()).unwrap_err().code,
        "PARSE_ERROR"
    );

    // Leading zero in compact natVal must still fall back and reject.
    assert_eq!(
        parse_ndjson(b"{\"ie\":0,\"natVal\":\"01\"}\n")
            .unwrap_err()
            .code,
        "PARSE_ERROR"
    );
}

#[test]
fn ndjson_fast_const_lam_forall_and_unescaped_str_parity() {
    let long_name = "long_identifier_exceeding_32_bytes_for_simd_tail_check";
    assert!(long_name.len() > 32);
    let doc = format!(
        concat!(
            "{{\"meta\":{{\"format\":{{\"version\":\"3.1.0\"}}}}}}\n",
            "{{\"in\":1,\"str\":{{\"pre\":0,\"str\":\"u\"}}}}\n",
            "{{\"in\":2,\"str\":{{\"pre\":0,\"str\":\"{long}\"}}}}\n",
            "{{\"in\":3,\"str\":{{\"pre\":0,\"str\":\"αβγ\"}}}}\n",
            "{{\"in\":4,\"num\":{{\"i\":42,\"pre\":2}}}}\n",
            "{{\"il\":1,\"param\":1}}\n",
            "{{\"il\":2,\"succ\":0}}\n",
            "{{\"ie\":0,\"sort\":0}}\n",
            "{{\"ie\":1,\"sort\":2}}\n",
            "{{\"const\":{{\"name\":2,\"us\":[]}},\"ie\":2}}\n",
            "{{\"const\":{{\"name\":3,\"us\":[0]}},\"ie\":3}}\n",
            "{{\"bvar\":0,\"ie\":4}}\n",
            "{{\"forallE\":{{\"binderInfo\":\"default\",\"body\":3,\"name\":4,\"type\":3}},\"ie\":5}}\n",
            "{{\"ie\":6,\"lam\":{{\"binderInfo\":\"default\",\"body\":4,\"name\":4,\"type\":3}}}}\n",
            "{{\"app\":{{\"arg\":2,\"fn\":6}},\"ie\":7}}\n",
            "{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"type\":1}}}}\n",
            "{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[1],\"name\":3,\"type\":0}}}}\n",
            "{{\"thm\":{{\"all\":[4],\"levelParams\":[],\"name\":4,\"type\":5,\"value\":6}}}}\n",
        ),
        long = long_name
    );
    let arena = parse_ndjson(doc.as_bytes()).expect("GlobalArena parse must succeed");
    let direct = parse_ndjson_direct(doc.as_bytes(), CheckPolicy::StrictArena)
        .expect("DirectProgram parse must succeed");
    assert_eq!(arena.num_decls(), 3);
    let (o_arena, _) = flk_kernel::check_arena_v2(&arena, flk_kernel::decl::CheckConfig::default());
    let (o_direct, _) =
        flk_kernel::check_direct_program(&direct, flk_kernel::decl::CheckConfig::default());
    assert!(matches!(o_arena, flk_ir::types::KernelOutcome::Accepted));
    assert!(matches!(o_direct, flk_ir::types::KernelOutcome::Accepted));

    // `unescaped_str` edge cases: empty, <=32B ASCII, >32B ASCII, UTF-8, escape, control char.
    for (raw, expected) in [
        (b"\"rest".as_slice(), Some("")),
        (b"abc\"rest".as_slice(), Some("abc")),
        (
            b"0123456789012345678901234567890123456789\"rest".as_slice(),
            Some("0123456789012345678901234567890123456789"),
        ),
        ("αβγ\"rest".as_bytes(), Some("αβγ")),
        (b"ab\\nc\"rest".as_slice(), None),
        (b"ab\x01c\"rest".as_slice(), None),
        (
            b"0123456789012345678901234567890123\x07\"rest".as_slice(),
            None,
        ),
        (b"unterminated".as_slice(), None),
    ] {
        let mut c = Compact(raw);
        assert_eq!(c.unescaped_str(), expected);
    }

    // Unknown name ID inside fast_const / fast_forall / fast_ie_lam must fall back and reject cleanly.
    for bad in [
        "{\"const\":{\"name\":999,\"us\":[]},\"ie\":0}\n",
        "{\"ie\":0,\"sort\":0}\n{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":999,\"type\":0},\"ie\":1}\n",
        "{\"ie\":0,\"sort\":0}\n{\"ie\":1,\"lam\":{\"binderInfo\":\"default\",\"body\":0,\"name\":999,\"type\":0}}\n",
    ] {
        assert_eq!(
            parse_ndjson(bad.as_bytes()).unwrap_err().code,
            "PARSE_ERROR"
        );
    }
}

#[test]
fn swar_number_u32_9digit_and_ascii_ie_boundaries() {
    // 1..=9 digit exactness, leading-zero rejection, and >=10 digit fallback.
    for (raw, exp, rem) in [
        ("0,x", Some(0u32), ",x"),
        ("0}\n", Some(0), "}\n"),
        ("0,xxxxxxxx", Some(0), ",xxxxxxxx"),
        ("00,x", None, ""),
        ("00,xxxxxxx", None, ""),
        ("01234567,x", None, ""),
        ("7,x", Some(7), ",x"),
        ("99999,x", Some(99_999), ",x"),
        ("100000,x", Some(100_000), ",x"),
        ("99999999,x", Some(99_999_999), ",x"),
        ("100000000,x", Some(100_000_000), ",x"),
        ("107037711}\n", Some(107_037_711), "}\n"),
        ("268435455,x", Some(268_435_455), ",x"),
        ("999999999,x", Some(999_999_999), ",x"),
        ("1000000000,x", Some(1_000_000_000), ",x"),
        ("4294967295,x", Some(u32::MAX), ",x"),
        ("4294967296,x", None, ""),
        ("9999999999,x", None, ""),
        ("10000000000,x", None, ""),
        (",xxxxxxxxx", None, ""),
    ] {
        let mut c = Compact(raw.as_bytes());
        assert_eq!(c.number_u32(), exp, "input={raw:?}");
        if exp.is_some() {
            assert_eq!(c.0, rem.as_bytes(), "rem for input={raw:?}");
        }
    }

    // `AsciiIe` carry boundaries across 5->6, 6->7, 7->8, 8->9, 9->10 digits.
    let mut ie = AsciiIe::new();
    for start in [
        0u32,
        8,
        99_998,
        999_998,
        9_999_998,
        99_999_998,
        107_037_705,
        999_999_998,
        u32::MAX - 2,
    ] {
        ie.sync(start);
        for step in 0..=2u32 {
            let v = start + step;
            let with_end = format!("{v}}}\ntail");
            let digits = format!("{v},\"lam\":{{}}}}\n");
            let wrong = format!("{}}}\ntail", v.wrapping_add(1));
            assert_eq!(
                ie.match_with_end(with_end.as_bytes()),
                Some(b"tail".as_slice())
            );
            assert_eq!(ie.match_with_end(wrong.as_bytes()), None);
            assert_eq!(
                ie.match_digits(digits.as_bytes()),
                Some(b",\"lam\":{}}\n".as_slice())
            );
            assert_eq!(ie.match_digits(wrong.as_bytes()), None);
            if let Some(next) = v.checked_add(1) {
                ie.inc(next);
            }
        }
    }

    // `const` with 2 universe args (`const2`) parity between GlobalArena and DirectProgram.
    let doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"v\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
        "{\"il\":1,\"param\":1}\n",
        "{\"il\":2,\"param\":2}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"const\":{\"name\":3,\"us\":[1,2]},\"ie\":1}\n",
        "{\"const\":{\"name\":3,\"us\":[0,0]},\"ie\":2}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[1,2],\"name\":3,\"type\":0}}\n",
    );
    let arena = parse_ndjson(doc.as_bytes()).expect("GlobalArena parse");
    let direct =
        parse_ndjson_direct(doc.as_bytes(), CheckPolicy::StrictArena).expect("DirectProgram parse");
    let (o1, _) = flk_kernel::check_arena_v2(&arena, flk_kernel::decl::CheckConfig::default());
    let (o2, _) =
        flk_kernel::check_direct_program(&direct, flk_kernel::decl::CheckConfig::default());
    assert!(matches!(o1, flk_ir::types::KernelOutcome::Accepted));
    assert!(matches!(o2, flk_ir::types::KernelOutcome::Accepted));
}

#[test]
fn issue422_export_version_and_unified_line_framer_parity() {
    assert_eq!(ExportVersion::parse("3.1.0"), Some(ExportVersion::V3_1_0));
    assert_eq!(ExportVersion::parse("3.2.0"), Some(ExportVersion::V3_2_0));
    assert_eq!(ExportVersion::parse("9.9.9"), None);
    assert_eq!(ExportVersion::V3_1_0.as_str(), "3.1.0");
    assert_eq!(ExportVersion::V3_2_0.as_str(), "3.2.0");

    // Push-based DirectNdjsonStream and Read-based parse_ndjson_reader_direct_with_summary
    // share LineFramer and must agree across arbitrary byte-by-byte chunking.
    let doc = b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n{\"ie\":0,\"sort\":0}\n{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n";
    let mut stream = DirectNdjsonStream::new(CheckPolicy::StrictArena, doc.len() as u64);
    for chunk in doc.chunks(7) {
        stream.push(chunk).unwrap();
    }
    let direct_stream = stream.finish().unwrap();
    let mut cur = std::io::Cursor::new(doc.as_slice());
    let (direct_reader, summary) = parse_ndjson_reader_direct_with_summary(
        &mut cur,
        0,
        doc.len() as u64,
        "<framer>",
        true,
        CheckPolicy::StrictArena,
    )
    .unwrap();
    let direct_reader = direct_reader.unwrap();
    let (o1, s1) =
        check_direct_program(&direct_stream, crate::kernel::decl::CheckConfig::default());
    let (o2, s2) =
        check_direct_program(&direct_reader, crate::kernel::decl::CheckConfig::default());
    assert!(matches!(o1, KernelOutcome::Accepted));
    assert!(matches!(o2, KernelOutcome::Accepted));
    assert_eq!(s1.total_decls, s2.total_decls);
    assert_eq!(summary.bytes_read, doc.len() as u64);
    assert!(summary.has_records);
    assert_eq!(
        summary.sha256.as_deref(),
        Some(crate::receipt::sha256_hex(doc).as_str())
    );
}

#[test]
fn issue424_template_fast_path_vs_strict_parser_parity() {
    // 1. Canonical template lines covering all dominant kinds (`app`, `lam`, `forallE` with all 4
    //    `BinderInfo` variants, `const` with 0/1/2/3/4 universe args, `in+str`, `in+num` including
    //    >u32::MAX hygiene IDs, `bvar`, `sort`) must produce identical verification outcomes to
    //    whitespace-padded / scrambled-key strict JSON lines.
    let canonical = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"v\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"w\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"z\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":7,\"num\":{\"i\":4294967297,\"pre\":6}}\n",
        "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"F\"}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
        "{\"il\":1,\"param\":1}\n",
        "{\"il\":2,\"param\":2}\n",
        "{\"il\":3,\"param\":3}\n",
        "{\"il\":4,\"param\":4}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"bvar\":0,\"ie\":1}\n",
        "{\"const\":{\"name\":5,\"us\":[]},\"ie\":2}\n",
        "{\"const\":{\"name\":5,\"us\":[1]},\"ie\":3}\n",
        "{\"const\":{\"name\":5,\"us\":[1,2]},\"ie\":4}\n",
        "{\"const\":{\"name\":8,\"us\":[1,2,3]},\"ie\":5}\n",
        "{\"const\":{\"name\":8,\"us\":[1,2,3,4]},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":6,\"type\":2},\"ie\":7}\n",
        "{\"forallE\":{\"binderInfo\":\"implicit\",\"body\":7,\"name\":7,\"type\":0},\"ie\":8}\n",
        "{\"forallE\":{\"binderInfo\":\"strictImplicit\",\"body\":8,\"name\":6,\"type\":0},\"ie\":9}\n",
        "{\"forallE\":{\"binderInfo\":\"instImplicit\",\"body\":9,\"name\":7,\"type\":0},\"ie\":10}\n",
        "{\"ie\":11,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":6,\"type\":2}}\n",
        "{\"ie\":12,\"lam\":{\"binderInfo\":\"implicit\",\"body\":11,\"name\":7,\"type\":0}}\n",
        "{\"ie\":13,\"lam\":{\"binderInfo\":\"strictImplicit\",\"body\":12,\"name\":6,\"type\":0}}\n",
        "{\"ie\":14,\"lam\":{\"binderInfo\":\"instImplicit\",\"body\":13,\"name\":7,\"type\":0}}\n",
        "{\"app\":{\"arg\":0,\"fn\":11},\"ie\":15}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"type\":0}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[1,2,3,4],\"name\":8,\"type\":0}}\n",
        "{\"thm\":{\"all\":[9],\"levelParams\":[],\"name\":9,\"type\":7,\"value\":11}}\n",
    );

    let scrambled = concat!(
        "{ \"meta\" : { \"format\" : { \"version\" : \"3.1.0\" } } }\n",
        "{ \"str\" : { \"str\" : \"u\", \"pre\" : 0 }, \"in\" : 1 }\n",
        "{ \"str\" : { \"str\" : \"v\", \"pre\" : 0 }, \"in\" : 2 }\n",
        "{ \"str\" : { \"str\" : \"w\", \"pre\" : 0 }, \"in\" : 3 }\n",
        "{ \"str\" : { \"str\" : \"z\", \"pre\" : 0 }, \"in\" : 4 }\n",
        "{ \"str\" : { \"str\" : \"P\", \"pre\" : 0 }, \"in\" : 5 }\n",
        "{ \"str\" : { \"str\" : \"x\", \"pre\" : 0 }, \"in\" : 6 }\n",
        "{ \"num\" : { \"pre\" : 6, \"i\" : 4294967297 }, \"in\" : 7 }\n",
        "{ \"str\" : { \"str\" : \"F\", \"pre\" : 0 }, \"in\" : 8 }\n",
        "{ \"str\" : { \"str\" : \"T\", \"pre\" : 0 }, \"in\" : 9 }\n",
        "{ \"param\" : 1, \"il\" : 1 }\n",
        "{ \"param\" : 2, \"il\" : 2 }\n",
        "{ \"param\" : 3, \"il\" : 3 }\n",
        "{ \"param\" : 4, \"il\" : 4 }\n",
        "{ \"sort\" : 0, \"ie\" : 0 }\n",
        "{ \"ie\" : 1, \"bvar\" : 0 }\n",
        "{ \"ie\" : 2, \"const\" : { \"us\" : [], \"name\" : 5 } }\n",
        "{ \"ie\" : 3, \"const\" : { \"us\" : [ 1 ], \"name\" : 5 } }\n",
        "{ \"ie\" : 4, \"const\" : { \"us\" : [ 1 , 2 ], \"name\" : 5 } }\n",
        "{ \"ie\" : 5, \"const\" : { \"us\" : [ 1 , 2 , 3 ], \"name\" : 8 } }\n",
        "{ \"ie\" : 6, \"const\" : { \"us\" : [ 1 , 2 , 3 , 4 ], \"name\" : 8 } }\n",
        "{ \"ie\" : 7, \"forallE\" : { \"type\" : 2, \"name\" : 6, \"body\" : 2, \"binderInfo\" : \"default\" } }\n",
        "{ \"ie\" : 8, \"forallE\" : { \"type\" : 0, \"name\" : 7, \"body\" : 7, \"binderInfo\" : \"implicit\" } }\n",
        "{ \"ie\" : 9, \"forallE\" : { \"type\" : 0, \"name\" : 6, \"body\" : 8, \"binderInfo\" : \"strictImplicit\" } }\n",
        "{ \"ie\" : 10, \"forallE\" : { \"type\" : 0, \"name\" : 7, \"body\" : 9, \"binderInfo\" : \"instImplicit\" } }\n",
        "{ \"lam\" : { \"type\" : 2, \"name\" : 6, \"body\" : 1, \"binderInfo\" : \"default\" }, \"ie\" : 11 }\n",
        "{ \"lam\" : { \"type\" : 0, \"name\" : 7, \"body\" : 11, \"binderInfo\" : \"implicit\" }, \"ie\" : 12 }\n",
        "{ \"lam\" : { \"type\" : 0, \"name\" : 6, \"body\" : 12, \"binderInfo\" : \"strictImplicit\" }, \"ie\" : 13 }\n",
        "{ \"lam\" : { \"type\" : 0, \"name\" : 7, \"body\" : 13, \"binderInfo\" : \"instImplicit\" }, \"ie\" : 14 }\n",
        "{ \"ie\" : 15, \"app\" : { \"fn\" : 11, \"arg\" : 0 } }\n",
        "{ \"axiom\" : { \"type\" : 0, \"name\" : 5, \"levelParams\" : [], \"isUnsafe\" : false } }\n",
        "{ \"axiom\" : { \"type\" : 0, \"name\" : 8, \"levelParams\" : [1, 2, 3, 4], \"isUnsafe\" : false } }\n",
        "{ \"thm\" : { \"value\" : 11, \"type\" : 7, \"name\" : 9, \"levelParams\" : [], \"all\" : [9] } }\n",
    );

    let p_fast = parse_ndjson_direct(canonical.as_bytes(), CheckPolicy::StrictArena).unwrap();
    let p_strict = parse_ndjson_direct(scrambled.as_bytes(), CheckPolicy::StrictArena).unwrap();
    assert_eq!(p_fast.expr_count(), p_strict.expr_count());
    assert_eq!(p_fast.name_count(), p_strict.name_count());
    assert_eq!(p_fast.total_decls(), p_strict.total_decls());

    let (o_fast, _) = check_direct_program(&p_fast, crate::kernel::decl::CheckConfig::default());
    let (o_strict, _) =
        check_direct_program(&p_strict, crate::kernel::decl::CheckConfig::default());
    assert!(
        matches!(o_fast, KernelOutcome::Accepted),
        "o_fast={o_fast:?}"
    );
    assert!(
        matches!(o_strict, KernelOutcome::Accepted),
        "o_strict={o_strict:?}"
    );

    // 2. 9-digit and 10-digit IDs (`100_000_000`, `4_294_967_295`, plus >u32::MAX `4_294_967_296`)
    //    and escaped `in+str` names must parse cleanly via fast-path or zero-mutation fallback.
    let big_ids = concat!(
        "{\"in\":100000000,\"str\":{\"pre\":0,\"str\":\"N9\"}}\n",
        "{\"in\":4294967295,\"str\":{\"pre\":100000000,\"str\":\"N10\\u03b1\"}}\n",
        "{\"in\":4294967296,\"num\":{\"i\":1234567890123,\"pre\":4294967295}}\n",
        "{\"ie\":100000000,\"sort\":0}\n",
        "{\"app\":{\"arg\":100000000,\"fn\":100000000},\"ie\":4294967295}\n",
        "{\"app\":{\"arg\":4294967295,\"fn\":100000000},\"ie\":4294967296}\n",
    );
    let arena_big = parse_ndjson(big_ids.as_bytes()).expect("9/10/11-digit sparse IDs must parse");
    assert_eq!(arena_big.num_exprs(), 3);
    assert_eq!(arena_big.num_names(), 4);

    // 3. Strictly reject malformed templates with ZERO relaxation of JSON validation.
    let base_hdr = "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"in\":1,\"str\":{\"pre\":0,\"str\":\"x\"}}\n{\"ie\":0,\"sort\":0}\n";
    for bad_tail in [
        "{\"app\":{\"arg\":0,\"fn\":0},\"ie\":1}garbage\n",
        "{\"app\":{\"arg\":00,\"fn\":0},\"ie\":1}\n",
        "{\"app\":{\"arg\":0,\"fn\":0,\"arg\":0},\"ie\":1}\n",
        "{\"ie\":1,\"lam\":{\"binderInfo\":\"bogus\",\"body\":0,\"name\":1,\"type\":0}}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":1,\"type\":0},\"ie\":1,\"ie\":2}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"bad\x01ctrl\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"ok\",\"str\":\"dup\"}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"dup_id\"}}\n",
        "{\"const\":{\"name\":1,\"us\":[0,]},\"ie\":1}\n",
        "{\"const\":{\"name\":1,\"us\":[999]},\"ie\":1}\n",
    ] {
        let mut raw = base_hdr.as_bytes().to_vec();
        raw.extend_from_slice(bad_tail.as_bytes());
        let err = parse_ndjson_direct(&raw, CheckPolicy::StrictArena)
            .expect_err(&format!("expected PARSE_ERROR for {bad_tail:?}"));
        assert_eq!(err.code, "PARSE_ERROR", "tail={bad_tail:?}: {err:?}");
    }
}

#[cfg(feature = "native-io")]
#[test]
fn issue424_parallel_sliding_window_seams_limits_and_earliest_error_parity() {
    use super::parallel::parse_ndjson_reader_direct_parallel_with_window;

    // 1. Rich mixed NDJSON document: canonical `app`/`lam`/`forallE`/`const` (0/1/2/3 args),
    //    `in+str`/`in+num`, escaped unicode, blank lines, CRLF, scrambled keys, long `strVal`,
    //    and unterminated final line at EOF.
    let long_str = "w".repeat(1_024);
    let mut doc = String::from(concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"v\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"w\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":6,\"num\":{\"i\":1793367704,\"pre\":5}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"Esc\\u03b1\"}}\n",
        "{\"il\":1,\"param\":1}\n",
        "{\"il\":2,\"param\":2}\n",
        "{\"il\":3,\"param\":3}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"bvar\":0,\"ie\":1}\n",
        "{\"const\":{\"name\":4,\"us\":[]},\"ie\":2}\n",
        "{\"const\":{\"name\":4,\"us\":[1]},\"ie\":3}\n",
        "{\"const\":{\"name\":4,\"us\":[1,2]},\"ie\":4}\n",
        "{\"const\":{\"name\":4,\"us\":[1,2,3]},\"ie\":5}\n",
    ));
    let mut next_ie = 6u32;
    for k in 0..80u32 {
        use std::fmt::Write;
        let prev = next_ie - 1;
        let _ = writeln!(
            doc,
            "{{\"app\":{{\"arg\":{},\"fn\":{prev}}},\"ie\":{next_ie}}}",
            k % 4
        );
        next_ie += 1;
        let _ = writeln!(
            doc,
            "{{\"ie\":{next_ie},\"lam\":{{\"binderInfo\":\"instImplicit\",\"body\":1,\"name\":6,\"type\":0}}}}"
        );
        next_ie += 1;
        let _ = writeln!(
            doc,
            "{{\"forallE\":{{\"binderInfo\":\"implicit\",\"body\":0,\"name\":5,\"type\":0}},\"ie\":{next_ie}}}"
        );
        next_ie += 1;
    }
    doc.push_str(&format!(
        "{{\"ie\":{next_ie},\"strVal\":\"{long_str}\"}}\r\n"
    ));
    doc.push_str("   \t  \r\n");
    doc.push_str("{\"axiom\":{\"type\":0,\"name\":4,\"levelParams\":[1,2,3],\"isUnsafe\":false}}");

    let raw = doc.as_bytes();
    let expected_sha = crate::receipt::sha256_hex(raw);
    let mut base_cur = std::io::Cursor::new(raw);
    let (base_res, base_sum) = parse_ndjson_reader_direct_with_summary(
        &mut base_cur,
        raw.len(),
        raw.len() as u64,
        "<base>",
        true,
        CheckPolicy::StrictArena,
    )
    .unwrap();
    let base_prog = base_res.unwrap();
    assert_eq!(base_sum.sha256.as_deref(), Some(expected_sha.as_str()));

    struct ShortReads<'a> {
        data: &'a [u8],
        step: usize,
    }
    impl std::io::Read for ShortReads<'_> {
        fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
            let n = dst.len().min(self.step).min(self.data.len());
            dst[..n].copy_from_slice(&self.data[..n]);
            self.data = &self.data[n..];
            Ok(n)
        }
    }

    for &(win, step) in &[
        (64usize, 7usize),
        (127, 13),
        (256, 64),
        (512, 256),
        (4096, 4096),
    ] {
        for threads in [2usize, 4, 8] {
            let mut reader = ShortReads { data: raw, step };
            let (res, sum) = parse_ndjson_reader_direct_parallel_with_window(
                &mut reader,
                raw.len(),
                raw.len() as u64,
                DEFAULT_MAX_NDJSON_LINE_BYTES,
                win,
                "<par>",
                true,
                CheckPolicy::StrictArena,
                threads,
            )
            .unwrap_or_else(|e| panic!("win={win} step={step} threads={threads}: {e:?}"));
            let prog = res.unwrap_or_else(|e| {
                panic!("win={win} step={step} threads={threads} parse err: {e:?}")
            });
            assert_eq!(prog.expr_count(), base_prog.expr_count());
            assert_eq!(prog.name_count(), base_prog.name_count());
            assert_eq!(prog.total_decls(), base_prog.total_decls());
            assert_eq!(sum.bytes_read, raw.len() as u64);
            assert!(sum.has_records);
            assert_eq!(sum.sha256.as_deref(), Some(expected_sha.as_str()));
            let (out, _) = check_direct_program(&prog, crate::kernel::decl::CheckConfig::default());
            assert!(matches!(out, KernelOutcome::Accepted));
        }
    }

    // 2. Empty and whitespace-only streams across parallel sliding window:
    //    `StrictArena` rejects with `EMPTY_INPUT` (consistent with `parse_ndjson_direct` /
    //    `DirectNdjsonStream::finish`) while still reporting exact `bytes_read` and `sha256`;
    //    non-strict `OleanLibrary` returns `Ok(empty)` with `!has_records`.
    for empty in [b"".as_slice(), b"  \t\r\n\n  \n".as_slice()] {
        let mut cur = std::io::Cursor::new(empty);
        let (res, sum) = parse_ndjson_reader_direct_parallel_with_window(
            &mut cur,
            0,
            1024,
            256,
            64,
            "<empty>",
            true,
            CheckPolicy::StrictArena,
            4,
        )
        .unwrap();
        assert_eq!(res.unwrap_err().code, "EMPTY_INPUT");
        assert!(!sum.has_records);
        assert_eq!(sum.bytes_read, empty.len() as u64);
        assert_eq!(
            sum.sha256.as_deref(),
            Some(crate::receipt::sha256_hex(empty).as_str())
        );

        let mut cur_lib = std::io::Cursor::new(empty);
        let (res_lib, sum_lib) = parse_ndjson_reader_direct_parallel_with_window(
            &mut cur_lib,
            0,
            1024,
            256,
            64,
            "<empty-lib>",
            true,
            CheckPolicy::OleanLibrary,
            4,
        )
        .unwrap();
        assert!(res_lib.is_ok());
        assert!(!sum_lib.has_records);
        assert_eq!(sum_lib.bytes_read, empty.len() as u64);
        assert_eq!(
            sum_lib.sha256.as_deref(),
            Some(crate::receipt::sha256_hex(empty).as_str())
        );
    }

    // 3. Exact `max_bytes` and `max_line_bytes` NDJSON_LIMIT enforcement.
    {
        let mut over = std::io::Cursor::new(raw);
        let err = parse_ndjson_reader_direct_parallel_with_window(
            &mut over,
            0,
            (raw.len() - 1) as u64,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            256,
            "<over_stream>",
            true,
            CheckPolicy::StrictArena,
            4,
        )
        .expect_err("exceeding max_bytes must fail with NDJSON_LIMIT");
        assert_eq!(err.code, "NDJSON_LIMIT");
    }
    {
        let mut over_line = std::io::Cursor::new(raw);
        let err = parse_ndjson_reader_direct_parallel_with_window(
            &mut over_line,
            0,
            raw.len() as u64,
            512, // smaller than 1024-byte strVal line
            256,
            "<over_line>",
            false,
            CheckPolicy::StrictArena,
            4,
        )
        .expect_err("single line exceeding max_line_bytes must fail with NDJSON_LIMIT");
        assert_eq!(err.code, "NDJSON_LIMIT");
    }

    // 4. Earliest error line parity when multiple windows contain parse errors.
    let mut multi_err =
        String::from("{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"ie\":0,\"sort\":0}\n");
    for i in 1..10u32 {
        use std::fmt::Write;
        let _ = writeln!(multi_err, "{{\"app\":{{\"arg\":0,\"fn\":0}},\"ie\":{i}}}");
    }
    // Line 12: undefined expr 999999
    multi_err.push_str("{\"app\":{\"arg\":999999,\"fn\":0},\"ie\":10}\n");
    for i in 11..40u32 {
        use std::fmt::Write;
        let _ = writeln!(multi_err, "{{\"app\":{{\"arg\":0,\"fn\":0}},\"ie\":{i}}}");
    }
    // Line 42: malformed JSON
    multi_err.push_str("{broken json}\n");

    let err_bytes = multi_err.as_bytes();
    let mut c1 = std::io::Cursor::new(err_bytes);
    let (r1, s1) = parse_ndjson_reader_direct_with_summary(
        &mut c1,
        err_bytes.len(),
        err_bytes.len() as u64,
        "<err1>",
        true,
        CheckPolicy::StrictArena,
    )
    .unwrap();
    let e1 = r1.unwrap_err();
    assert!(e1.detail.contains("line 12"), "got {}", e1.detail);

    for threads in [2usize, 4, 8] {
        let mut cp = std::io::Cursor::new(err_bytes);
        let (rp, sp) = parse_ndjson_reader_direct_parallel_with_window(
            &mut cp,
            err_bytes.len(),
            err_bytes.len() as u64,
            DEFAULT_MAX_NDJSON_LINE_BYTES,
            128,
            "<errp>",
            true,
            CheckPolicy::StrictArena,
            threads,
        )
        .unwrap();
        let ep = rp.unwrap_err();
        assert_eq!(ep.code, e1.code);
        assert_eq!(
            ep.detail, e1.detail,
            "threads={threads} earliest error mismatch"
        );
        assert_eq!(sp.bytes_read, s1.bytes_read);
        assert_eq!(sp.sha256, s1.sha256);
    }

    // 5. Real file round-trip above `PARALLEL_MIN_FILE_BYTES` (2 MiB) via
    //    `parse_ndjson_file_direct_bounded_with_threads` at 1, 2, 4 threads.
    let tmp_path = std::env::temp_dir().join(format!(
        "flk_issue424_parallel_test_{}.ndjson",
        std::process::id()
    ));
    let mut big = String::with_capacity(2_400_000);
    big.push_str("{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n");
    big.push_str("{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n");
    big.push_str("{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n");
    big.push_str("{\"ie\":0,\"sort\":0}\n");
    big.push_str("{\"bvar\":0,\"ie\":1}\n");
    big.push_str(
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":2,\"type\":0},\"ie\":2}\n",
    );
    big.push_str(
        "{\"ie\":3,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":0}}\n",
    );
    big.push_str("{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"type\":0}}\n");
    let mut cur_ie = 4u32;
    while big.len() < 2_200_000 {
        use std::fmt::Write;
        let _ = writeln!(big, "{{\"app\":{{\"arg\":0,\"fn\":3}},\"ie\":{cur_ie}}}");
        cur_ie += 1;
    }
    std::fs::write(&tmp_path, big.as_bytes()).expect("write temp ndjson");
    let expected_file_sha = crate::receipt::sha256_hex(big.as_bytes());
    let (r1, s1) = parse_ndjson_file_direct_bounded_with_threads(
        &tmp_path,
        big.len() as u64,
        true,
        CheckPolicy::StrictArena,
        1,
    )
    .unwrap();
    let p1 = r1.unwrap();
    for threads in [2usize, 4] {
        let (rt, st) = parse_ndjson_file_direct_bounded_with_threads(
            &tmp_path,
            big.len() as u64,
            true,
            CheckPolicy::StrictArena,
            threads,
        )
        .unwrap();
        let pt = rt.unwrap();
        assert_eq!(pt.expr_count(), p1.expr_count());
        assert_eq!(pt.name_count(), p1.name_count());
        assert_eq!(pt.total_decls(), p1.total_decls());
        assert_eq!(st.bytes_read, s1.bytes_read);
        assert_eq!(st.sha256.as_deref(), Some(expected_file_sha.as_str()));
        let (out, _) = check_direct_program(&pt, crate::kernel::decl::CheckConfig::default());
        assert!(matches!(out, KernelOutcome::Accepted));
    }
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn v10_swar_exact7_exact8_binder_u32_and_fast_name_run_edge_cases() {
    use super::compact::{load_u64, parse_u32_1to8, parse_u32_exact7, parse_u32_exact8, Compact};
    use crate::types::BinderInfo;

    // 1. `parse_u32_exact8`: valid 8-digit range, leading-zero rejection, non-digit rejection at all 8 lanes.
    for &(s, expected) in &[
        (b"10000000", Some(10_000_000)),
        (b"12345678", Some(12_345_678)),
        (b"99999999", Some(99_999_999)),
        (b"01234567", None),
        (b"00000000", None),
        (b"1234567}", None),
        (b"1234567,", None),
        (b"/2345678", None),
        (b":2345678", None),
        (b"1234a678", None),
    ] {
        let got = parse_u32_exact8(load_u64(s));
        assert_eq!(
            got,
            expected,
            "exact8 mismatch for {:?}",
            std::str::from_utf8(s)
        );
        if let Some(v) = expected {
            assert_eq!(parse_u32_1to8(load_u64(s)), Some((v, 8)));
        }
    }

    // 2. `parse_u32_exact7`: valid 7-digit range, ignores high byte, rejects leading zero & non-digits.
    for &(s, expected) in &[
        (b"1000000,", Some(1_000_000)),
        (b"7654321}", Some(7_654_321)),
        (b"9999999\xff", Some(9_999_999)),
        (b"0123456,", None),
        (b"0000000,", None),
        (b"123456},", None),
        (b"123:567,", None),
        (b"/234567,", None),
    ] {
        let got = parse_u32_exact7(load_u64(s));
        assert_eq!(got, expected, "exact7 mismatch for {s:?}");
        if let Some(v) = expected {
            assert_eq!(parse_u32_1to8(load_u64(s)), Some((v, 7)));
        }
    }

    // 3. `Compact::binder_u32`: 7-digit `ie+lam` (`...1234567}}\n` MUST NOT collide with 8-digit
    //    `w[p+8] == '}'` lookahead), 8-digit `body`/`ty`, 9-digit `body`/`ty`, all 4 `BinderInfo`s,
    //    and leading-zero rejection.
    let pad = "                                                                ";
    let cases: &[(&str, BinderInfo, u32, u32, u32, &str)] = &[
        (
            r#"{"binderInfo":"default","body":1234567,"name":42,"type":7654321}}"#,
            BinderInfo::Default,
            1_234_567,
            42,
            7_654_321,
            "}",
        ),
        (
            r#"{"binderInfo":"implicit","body":12345678,"name":9999,"type":87654321}}"#,
            BinderInfo::Implicit,
            12_345_678,
            9_999,
            87_654_321,
            "}",
        ),
        (
            r#"{"binderInfo":"instImplicit","body":123456789,"name":7,"type":100000001},"ie":100000002}"#,
            BinderInfo::InstImplicit,
            123_456_789,
            7,
            100_000_001,
            r#","ie":100000002}"#,
        ),
        (
            r#"{"binderInfo":"strictImplicit","body":10000000,"name":12345678,"type":0},"ie":10000001}"#,
            BinderInfo::StrictImplicit,
            10_000_000,
            12_345_678,
            0,
            r#","ie":10000001}"#,
        ),
    ];
    for &(line, exp_bi, exp_body, exp_name, exp_ty, exp_tail) in cases {
        let buf = format!("{line}\n{pad}");
        let mut c = Compact(buf.as_bytes());
        let got = c.binder_u32().expect("binder_u32 should succeed");
        assert_eq!(got, (exp_bi, exp_body, exp_name, exp_ty), "line={line}");
        assert!(
            c.0.starts_with(exp_tail.as_bytes()),
            "remaining slice mismatch for {line}: {:?}",
            std::str::from_utf8(&c.0[..exp_tail.len().min(c.0.len())])
        );
    }
    let bad_lz = format!(
        r#"{{"binderInfo":"default","body":01234567,"name":1,"type":1}}}}
{pad}"#
    );
    assert!(Compact(bad_lz.as_bytes()).binder_u32().is_none());

    // 4. `fast_name_run`: mixed contiguous `in+str` and `in+num` runs must parse identically
    //    to `parse_ndjson_direct` and reject forward parent references.
    let mut ndjson = String::from("{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n");
    ndjson.push_str("{\"in\":1,\"str\":{\"pre\":0,\"str\":\"A\"}}\n");
    ndjson.push_str("{\"in\":2,\"num\":{\"i\":7,\"pre\":1}}\n");
    ndjson.push_str("{\"in\":3,\"str\":{\"pre\":2,\"str\":\"B\"}}\n");
    ndjson.push_str("{\"in\":4,\"num\":{\"i\":42,\"pre\":3}}\n");
    ndjson.push_str("{\"ie\":0,\"sort\":0}\n");
    ndjson.push_str("{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":4,\"type\":0}}\n");
    let prog = parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena).unwrap();
    assert_eq!(prog.name_count(), 5);
    let (out, _) = check_direct_program(&prog, crate::kernel::decl::CheckConfig::default());
    assert!(matches!(out, KernelOutcome::Accepted));
}

#[test]
fn issue_563_failed_ctor_validation_rejects_cleanly_without_panic() {
    // Exact 83-line invalid v3.2.0 export reported in issue #563: constructor
    // `PestycydUnboundCtor.mk` references undeclared universe param `u` (`il:1`).
    // Must cleanly return `KernelOutcome::Rejected("UNDECLARED_LEVEL_PARAM")` rather than
    // panicking in `rebuild_name_flags` (`classify.rs`).
    let ndjson = concat!(
        r#"{"meta":{"exporter":{"name":"lean4export","version":"3.1.0"},"format":{"version":"3.2.0"},"lean":{"githash":"5045d0056413266e57c625dcd7c365b10e377c52","version":"4.34.1"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"SwapBox"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":0,"str":"u"}}"#,
        "\n",
        r#"{"in":3,"str":{"pre":0,"str":"v"}}"#,
        "\n",
        r#"{"il":1,"param":2}"#,
        "\n",
        r#"{"il":2,"param":3}"#,
        "\n",
        r#"{"in":4,"str":{"pre":0,"str":"α"}}"#,
        "\n",
        r#"{"il":3,"succ":1}"#,
        "\n",
        r#"{"ie":0,"sort":3}"#,
        "\n",
        r#"{"in":5,"str":{"pre":0,"str":"β"}}"#,
        "\n",
        r#"{"il":4,"succ":2}"#,
        "\n",
        r#"{"ie":1,"sort":4}"#,
        "\n",
        r#"{"il":5,"max":[1,2]}"#,
        "\n",
        r#"{"il":6,"succ":5}"#,
        "\n",
        r#"{"ie":2,"sort":6}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":2,"name":5,"type":1},"ie":3}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":3,"name":4,"type":0},"ie":4}"#,
        "\n",
        r#"{"in":6,"str":{"pre":1,"str":"mk"}}"#,
        "\n",
        r#"{"in":7,"str":{"pre":0,"str":"a"}}"#,
        "\n",
        r#"{"in":8,"str":{"pre":7,"str":"_@"}}"#,
        "\n",
        r#"{"in":9,"str":{"pre":8,"str":"_internal"}}"#,
        "\n",
        r#"{"in":10,"str":{"pre":9,"str":"_hyg"}}"#,
        "\n",
        r#"{"in":11,"num":{"i":0,"pre":10}}"#,
        "\n",
        r#"{"bvar":1,"ie":5}"#,
        "\n",
        r#"{"const":{"name":1,"us":[1,2]},"ie":6}"#,
        "\n",
        r#"{"bvar":2,"ie":7}"#,
        "\n",
        r#"{"app":{"arg":7,"fn":6},"ie":8}"#,
        "\n",
        r#"{"app":{"arg":5,"fn":8},"ie":9}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":9,"name":11,"type":5},"ie":10}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":10,"name":5,"type":1},"ie":11}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":11,"name":4,"type":0},"ie":12}"#,
        "\n",
        r#"{"in":12,"str":{"pre":1,"str":"rec"}}"#,
        "\n",
        r#"{"in":13,"str":{"pre":0,"str":"u_1"}}"#,
        "\n",
        r#"{"il":7,"param":13}"#,
        "\n",
        r#"{"in":14,"str":{"pre":0,"str":"motive"}}"#,
        "\n",
        r#"{"in":15,"str":{"pre":0,"str":"t"}}"#,
        "\n",
        r#"{"app":{"arg":5,"fn":6},"ie":13}"#,
        "\n",
        r#"{"bvar":0,"ie":14}"#,
        "\n",
        r#"{"app":{"arg":14,"fn":13},"ie":15}"#,
        "\n",
        r#"{"ie":16,"sort":7}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":16,"name":15,"type":15},"ie":17}"#,
        "\n",
        r#"{"in":16,"str":{"pre":0,"str":"mk"}}"#,
        "\n",
        r#"{"const":{"name":6,"us":[1,2]},"ie":18}"#,
        "\n",
        r#"{"bvar":3,"ie":19}"#,
        "\n",
        r#"{"app":{"arg":19,"fn":18},"ie":20}"#,
        "\n",
        r#"{"app":{"arg":7,"fn":20},"ie":21}"#,
        "\n",
        r#"{"app":{"arg":14,"fn":21},"ie":22}"#,
        "\n",
        r#"{"app":{"arg":22,"fn":5},"ie":23}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":23,"name":11,"type":7},"ie":24}"#,
        "\n",
        r#"{"app":{"arg":19,"fn":6},"ie":25}"#,
        "\n",
        r#"{"app":{"arg":7,"fn":25},"ie":26}"#,
        "\n",
        r#"{"app":{"arg":14,"fn":7},"ie":27}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":27,"name":15,"type":26},"ie":28}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":28,"name":16,"type":24},"ie":29}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":29,"name":14,"type":17},"ie":30}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":30,"name":5,"type":1},"ie":31}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"implicit","body":31,"name":4,"type":0},"ie":32}"#,
        "\n",
        r#"{"app":{"arg":14,"fn":5},"ie":33}"#,
        "\n",
        r#"{"ie":34,"lam":{"binderInfo":"default","body":33,"name":11,"type":19}}"#,
        "\n",
        r#"{"ie":35,"lam":{"binderInfo":"default","body":34,"name":16,"type":24}}"#,
        "\n",
        r#"{"ie":36,"lam":{"binderInfo":"default","body":35,"name":14,"type":17}}"#,
        "\n",
        r#"{"ie":37,"lam":{"binderInfo":"default","body":36,"name":5,"type":1}}"#,
        "\n",
        r#"{"ie":38,"lam":{"binderInfo":"default","body":37,"name":4,"type":0}}"#,
        "\n",
        r#"{"inductive":{"ctors":[{"cidx":0,"induct":1,"isUnsafe":false,"levelParams":[2,3],"name":6,"numFields":1,"numParams":2,"type":12}],"recs":[{"all":[1],"isUnsafe":false,"k":false,"levelParams":[13,2,3],"name":12,"numIndices":0,"numMinors":1,"numMotives":1,"numParams":2,"rules":[{"ctor":6,"nfields":1,"rhs":38}],"type":32}],"types":[{"all":[1],"ctors":[6],"isRec":false,"isUnsafe":false,"levelParams":[2,3],"name":1,"numIndices":0,"numNested":0,"numParams":2,"type":4,"isImpredicative":false,"isK":false,"hasProjections":true,"hasEta":true,"hasLargeElim":true}]}}"#,
        "\n",
        r#"{"in":17,"str":{"pre":0,"str":"PestycydUnboundCtor"}}"#,
        "\n",
        r#"{"in":18,"str":{"pre":17,"str":"mk"}}"#,
        "\n",
        r#"{"in":19,"str":{"pre":17,"str":"rec"}}"#,
        "\n",
        r#"{"ie":39,"const":{"name":17,"us":[]}}"#,
        "\n",
        r#"{"ie":40,"const":{"name":18,"us":[]}}"#,
        "\n",
        r#"{"ie":41,"sort":1}"#,
        "\n",
        r#"{"ie":42,"sort":0}"#,
        "\n",
        r#"{"ie":43,"forallE":{"binderInfo":"default","name":7,"type":41,"body":39}}"#,
        "\n",
        r#"{"ie":44,"forallE":{"binderInfo":"default","name":15,"type":39,"body":42}}"#,
        "\n",
        r#"{"ie":45,"app":{"fn":40,"arg":14}}"#,
        "\n",
        r#"{"ie":46,"app":{"fn":5,"arg":45}}"#,
        "\n",
        r#"{"ie":47,"forallE":{"binderInfo":"default","name":7,"type":41,"body":46}}"#,
        "\n",
        r#"{"ie":48,"lam":{"binderInfo":"default","name":7,"type":41,"body":33}}"#,
        "\n",
        r#"{"ie":49,"lam":{"binderInfo":"default","name":18,"type":47,"body":48}}"#,
        "\n",
        r#"{"ie":50,"lam":{"binderInfo":"default","name":14,"type":44,"body":49}}"#,
        "\n",
        r#"{"ie":51,"forallE":{"binderInfo":"default","name":15,"type":39,"body":27}}"#,
        "\n",
        r#"{"ie":52,"forallE":{"binderInfo":"default","name":18,"type":47,"body":51}}"#,
        "\n",
        r#"{"ie":53,"forallE":{"binderInfo":"implicit","name":14,"type":44,"body":52}}"#,
        "\n",
        r#"{"inductive":{"types":[{"all":[17],"ctors":[18],"isRec":false,"isUnsafe":false,"isImpredicative":true,"isK":false,"hasProjections":false,"hasEta":false,"hasLargeElim":false,"levelParams":[],"name":17,"numIndices":0,"numNested":0,"numParams":0,"type":42}],"ctors":[{"cidx":0,"induct":17,"isUnsafe":false,"levelParams":[],"name":18,"numFields":1,"numParams":0,"type":43}],"recs":[{"all":[17],"isUnsafe":false,"k":false,"levelParams":[],"name":19,"numIndices":0,"numMinors":1,"numMotives":1,"numParams":0,"rules":[],"type":53}]}}"#,
        "\n",
    );

    let prog_serial = parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena).unwrap();
    let (out_serial, _) =
        check_direct_program(&prog_serial, crate::kernel::decl::CheckConfig::default());
    match out_serial {
        KernelOutcome::Rejected(err) => assert_eq!(err.code, "UNDECLARED_LEVEL_PARAM"),
        other => panic!("serial: expected UNDECLARED_LEVEL_PARAM rejection, got {other:?}"),
    }

    #[cfg(feature = "native-io")]
    {
        let mut cursor = std::io::Cursor::new(ndjson.as_bytes());
        let (prog_par_res, _) = super::parallel::parse_ndjson_reader_direct_parallel(
            &mut cursor,
            ndjson.len(),
            u64::MAX,
            "issue_563",
            false,
            CheckPolicy::StrictArena,
            2,
        )
        .unwrap();
        let prog_par = prog_par_res.unwrap();
        let (out_par, _) =
            check_direct_program(&prog_par, crate::kernel::decl::CheckConfig::default());
        match out_par {
            KernelOutcome::Rejected(err) => assert_eq!(err.code, "UNDECLARED_LEVEL_PARAM"),
            other => panic!("parallel: expected UNDECLARED_LEVEL_PARAM rejection, got {other:?}"),
        }
    }
}

#[test]
fn compact_ascii_ie_24b_swar_name_64_and_const_many_edge_cases() {
    // 1. `AsciiIe` fits in <= 24 bytes and matches across short (< 8) and long (>= 8) encodings,
    //    including carry boundaries (9 -> 10, 99_999 -> 100_000, 999_999 -> 1_000_000).
    assert!(std::mem::size_of::<AsciiIe>() <= 24);
    let mut ie = AsciiIe::new();
    for v in [
        0u32,
        1,
        9,
        10,
        99,
        100,
        99_998,
        99_999,
        100_000,
        999_999,
        1_000_000,
        123_456_789,
    ] {
        ie.sync(v);
        let with_end = format!("{v}}}\nEXTRA");
        assert_eq!(
            ie.match_with_end(with_end.as_bytes()),
            Some(b"EXTRA".as_slice()),
            "match_with_end failed for {v}"
        );
        let digits = format!("{v},\"lam\":");
        assert_eq!(
            ie.match_digits(digits.as_bytes()),
            Some(b",\"lam\":".as_slice()),
            "match_digits failed for {v}"
        );
        let wrong = format!("{}}}\n", v.wrapping_add(1));
        assert!(ie.match_with_end(wrong.as_bytes()).is_none());
        let mut inc_ie = ie;
        inc_ie.inc(v + 1);
        let next_end = format!("{}}}\nOK", v + 1);
        assert_eq!(
            inc_ie.match_with_end(next_end.as_bytes()),
            Some(b"OK".as_slice()),
            "inc failed for {v} -> {}",
            v + 1
        );
    }

    // 2. 8-byte SWAR `decode_name_64`: test every byte `0x00..=0xff` at every 8-byte lane offset
    //    (0..=7) plus boundary lengths crossing `j = 53..61` and `> 64`.
    let pad = " ".repeat(96);
    for lane in 0..8usize {
        for byte in 0u8..=255u8 {
            let mut rec = b"{\"in\":12,\"str\":{\"pre\":1,\"str\":\"".to_vec();
            rec.resize(rec.len() + lane, b'a');
            rec.push(byte);
            rec.extend_from_slice(b"z\"}}\n");
            let expected_len = rec.len();
            rec.extend_from_slice(pad.as_bytes());
            let got = decode_name_64(&rec);
            if byte == b'"' || byte == b'\\' || byte < 0x20 {
                // Control char, raw quote, or backslash must NOT be accepted as plain string.
                assert!(
                    got.is_none(),
                    "byte 0x{byte:02x} at lane {lane} must not decode as plain SwarNameRec"
                );
            } else if byte < 0x80 {
                match got {
                    Some(SwarNameRec::AsciiStr {
                        id, pre, s, adv, ..
                    }) => {
                        assert_eq!((id, pre), (12, 1));
                        assert_eq!(adv, expected_len);
                        assert_eq!(s.as_bytes().len(), lane + 2);
                        assert_eq!(s.as_bytes()[lane], byte);
                    }
                    _ => panic!("unexpected decode for ASCII 0x{byte:02x} lane {lane}"),
                }
            }
        }
    }
    // Boundary lengths right across the `j <= 53` -> scalar tail `j < 61` -> `Compact` fallback.
    for slen in 0..=42usize {
        let name_s: String = (0..slen).map(|i| (b'a' + (i % 26) as u8) as char).collect();
        let line = format!("{{\"in\":7,\"str\":{{\"pre\":0,\"str\":\"{name_s}\"}}}}\n");
        let buf = format!("{line}{pad}");
        match decode_name_64(buf.as_bytes()) {
            Some(SwarNameRec::AsciiStr {
                id, pre, s, adv, ..
            }) => {
                assert_eq!((id, pre, adv), (7, 0, line.len()));
                assert_eq!(s.as_bytes(), name_s.as_bytes());
            }
            Some(SwarNameRec::Str {
                id,
                pre,
                str_off,
                str_len,
                adv,
            }) => {
                assert_eq!((id, pre, adv), (7, 0, line.len()));
                assert_eq!(
                    &buf.as_bytes()[str_off..str_off + str_len],
                    name_s.as_bytes()
                );
            }
            _ => panic!("decode_name_64 failed for slen={slen}"),
        }
    }
    // Valid multi-byte UTF-8 falls back cleanly from SWAR to `Compact::unescaped_str_bytes`.
    let utf8_line = "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"α_β_γ\"}}\n";
    let utf8_buf = format!("{utf8_line}{pad}");
    match decode_name_64(utf8_buf.as_bytes()) {
        Some(SwarNameRec::Str {
            id,
            pre,
            str_off,
            str_len,
            adv,
        }) => {
            assert_eq!((id, pre, adv), (9, 0, utf8_line.len()));
            assert_eq!(
                &utf8_buf.as_bytes()[str_off..str_off + str_len],
                "α_β_γ".as_bytes()
            );
        }
        _ => panic!("UTF-8 decode_name_64 fallback failed"),
    }

    // 3. `fast_const_word` -> `fast_const_many` 3- and 4-universe-arg continuation at `ie >= 100_000`
    //    (where `ie.tot >= 8` enables `fast_const_word`), plus serial/parallel parser parity.
    let mut ndjson = String::from("{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n");
    ndjson.push_str("{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n");
    ndjson.push_str("{\"in\":2,\"str\":{\"pre\":0,\"str\":\"v\"}}\n");
    ndjson.push_str("{\"in\":3,\"str\":{\"pre\":0,\"str\":\"w\"}}\n");
    ndjson.push_str("{\"in\":4,\"str\":{\"pre\":0,\"str\":\"z\"}}\n");
    ndjson.push_str("{\"in\":5,\"str\":{\"pre\":0,\"str\":\"Poly4\"}}\n");
    ndjson.push_str("{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Poly3\"}}\n");
    ndjson.push_str("{\"in\":7,\"str\":{\"pre\":0,\"str\":\"UsePoly4\"}}\n");
    ndjson.push_str("{\"in\":8,\"str\":{\"pre\":0,\"str\":\"UsePoly3\"}}\n");
    ndjson.push_str("{\"il\":1,\"param\":1}\n");
    ndjson.push_str("{\"il\":2,\"param\":2}\n");
    ndjson.push_str("{\"il\":3,\"param\":3}\n");
    ndjson.push_str("{\"il\":4,\"param\":4}\n");
    ndjson.push_str("{\"ie\":0,\"sort\":0}\n");
    // Pad `ie` past 100_000 so `ie.tot >= 8` exercises `fast_const_word` + `fast_const_many`.
    for ie_id in 1..=100_000u32 {
        ndjson.push_str(&format!("{{\"ie\":{ie_id},\"sort\":0}}\n"));
    }
    ndjson.push_str(
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[1,2,3],\"name\":6,\"type\":0}}\n",
    );
    ndjson.push_str(
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[1,2,3,4],\"name\":5,\"type\":0}}\n",
    );
    ndjson.push_str("{\"const\":{\"name\":6,\"us\":[1,2,3]},\"ie\":100001}\n");
    ndjson.push_str("{\"const\":{\"name\":5,\"us\":[1,2,3,4]},\"ie\":100002}\n");
    ndjson.push_str("{\"def\":{\"all\":[8],\"hints\":{\"regular\":1},\"levelParams\":[1,2,3],\"name\":8,\"safety\":\"safe\",\"type\":0,\"value\":100001}}\n");
    ndjson.push_str("{\"def\":{\"all\":[7],\"hints\":{\"regular\":1},\"levelParams\":[1,2,3,4],\"name\":7,\"safety\":\"safe\",\"type\":0,\"value\":100002}}\n");
    let prog_serial = parse_ndjson_direct(ndjson.as_bytes(), CheckPolicy::StrictArena).unwrap();
    assert_eq!(prog_serial.name_count(), 9);
    let (out_s, _) =
        check_direct_program(&prog_serial, crate::kernel::decl::CheckConfig::default());
    assert!(matches!(out_s, KernelOutcome::Accepted));

    #[cfg(feature = "native-io")]
    {
        let mut cursor = std::io::Cursor::new(ndjson.as_bytes());
        let (prog_par_res, _) = super::parallel::parse_ndjson_reader_direct_parallel(
            &mut cursor,
            ndjson.len(),
            u64::MAX,
            "<test>",
            false,
            CheckPolicy::StrictArena,
            2,
        )
        .unwrap();
        let prog_par = prog_par_res.unwrap();
        assert_eq!(prog_par.name_count(), 9);
        let (out_p, _) =
            check_direct_program(&prog_par, crate::kernel::decl::CheckConfig::default());
        assert!(matches!(out_p, KernelOutcome::Accepted));
    }
}

#[test]
fn issue590_strict_arena_requires_leading_meta_header_positive() {
    // Valid line-1 `meta` headers (v3.1.0, v3.2.0, escaped `\u006deta` key, leading/trailing blank
    // lines, header-only file, and followed by level/name/expr records) must all be Accepted under
    // `CheckPolicy::StrictArena` across every serial, streaming, and parallel parser entry point.
    for (label, doc) in [
        (
            "v310_only",
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        ),
        (
            "v310_with_level",
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"il\":1,\"succ\":0}\n",
        ),
        (
            "v320_with_level",
            "{\"meta\":{\"format\":{\"version\":\"3.2.0\"}}}\n{\"il\":1,\"succ\":0}\n",
        ),
        (
            "escaped_meta_key",
            "{\"\\u006deta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"il\":1,\"succ\":0}\n",
        ),
        (
            "leading_blank_lines_before_meta",
            "\n  \t\r\n{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"il\":1,\"succ\":0}\n\n",
        ),
    ] {
        let bytes = doc.as_bytes();
        let prog = parse_ndjson_direct(bytes, CheckPolicy::StrictArena)
            .unwrap_or_else(|e| panic!("{label}: direct parse failed: {e:?}"));
        let (out, _) = check_direct_program(&prog, crate::kernel::decl::CheckConfig::default());
        assert!(matches!(out, KernelOutcome::Accepted), "{label}: {out:?}");

        assert!(
            matches!(check_ndjson_bytes(bytes), KernelOutcome::Accepted),
            "{label}: check_ndjson_bytes must accept"
        );
        parse_ndjson_with_policy(bytes, CheckPolicy::StrictArena)
            .unwrap_or_else(|e| panic!("{label}: GlobalArena StrictArena parse failed: {e:?}"));

        let mut stream = DirectNdjsonStream::new(CheckPolicy::StrictArena, bytes.len() as u64);
        for chunk in bytes.chunks(5) {
            stream
                .push(chunk)
                .unwrap_or_else(|e| panic!("{label}: stream push failed: {e:?}"));
        }
        let s_prog = stream
            .finish()
            .unwrap_or_else(|e| panic!("{label}: stream finish failed: {e:?}"));
        let (s_out, _) = check_direct_program(&s_prog, crate::kernel::decl::CheckConfig::default());
        assert!(
            matches!(s_out, KernelOutcome::Accepted),
            "{label}: {s_out:?}"
        );

        #[cfg(feature = "native-io")]
        {
            let mut cur = std::io::Cursor::new(bytes);
            let (par_res, summary) =
                super::parallel::parse_ndjson_reader_direct_parallel_with_window(
                    &mut cur,
                    bytes.len(),
                    bytes.len() as u64,
                    DEFAULT_MAX_NDJSON_LINE_BYTES,
                    32,
                    "<issue590-pos>",
                    true,
                    CheckPolicy::StrictArena,
                    2,
                )
                .unwrap();
            assert!(summary.has_records, "{label}");
            let par_prog = par_res.unwrap_or_else(|e| panic!("{label}: parallel failed: {e:?}"));
            let (p_out, _) =
                check_direct_program(&par_prog, crate::kernel::decl::CheckConfig::default());
            assert!(
                matches!(p_out, KernelOutcome::Accepted),
                "{label}: {p_out:?}"
            );
        }
    }

    // Non-strict `CheckPolicy::OleanLibrary` continues to accept headerless NDJSON fragments.
    let headerless = b"{\"il\":1,\"succ\":0}\n";
    parse_ndjson_direct(headerless, CheckPolicy::OleanLibrary)
        .expect("OleanLibrary policy permits headerless fragment");
    parse_ndjson(headerless).expect("legacy parse_ndjson permits headerless fragment");
}

#[test]
fn issue590_strict_arena_rejects_missing_late_duplicate_meta_and_empty() {
    // 1. Missing `meta` (including exact Issue #590 reproducer and fast-path first records),
    //    late `meta` on line 2, duplicate `meta` on line 2, and malformed `meta` combinations
    //    MUST all be rejected with `PARSE_ERROR` across serial, streaming, GlobalArena, and
    //    parallel `StrictArena` entry points.
    for (label, doc, expected_substr) in [
        (
            "issue590_repro_il",
            "{\"il\":1,\"succ\":0}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "issue590_repro_no_trailing_nl",
            "{\"il\":1,\"succ\":0}",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "fast_name_str_first_no_meta",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Alpha\"}}\n{\"in\":2,\"str\":{\"pre\":1,\"str\":\"PaddingForSwarWindow64Bytes\"}}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "fast_bvar_first_no_meta",
            "{\"bvar\":0,\"ie\":0}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "fast_sort_first_no_meta",
            "{\"ie\":0,\"sort\":0}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "fast_const_first_no_meta",
            "{\"const\":{\"name\":0,\"us\":[]},\"ie\":0}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "leading_blank_then_non_meta",
            "\n{\"il\":1,\"succ\":0}\n",
            "line 2: the first record must be the 'meta' header",
        ),
        (
            "late_meta_on_line_2",
            "{\"il\":1,\"succ\":0}\n{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "duplicate_meta_on_line_2",
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "unexpected 'meta' header after first record",
        ),
        (
            "meta_with_extra_id_key",
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}},\"il\":1}\n",
            "mismatched or incomplete top-level NDJSON record",
        ),
        (
            "id_key_before_meta_on_line_1",
            "{\"il\":1,\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "line 1: the first record must be the 'meta' header",
        ),
        (
            "meta_empty_object",
            "{\"meta\":{}}\n",
            "missing required field 'meta.format.version'",
        ),
        (
            "meta_empty_format_object",
            "{\"meta\":{\"format\":{}}}\n",
            "missing required field 'meta.format.version'",
        ),
        (
            "meta_format_null",
            "{\"meta\":{\"format\":null}}\n",
            "expected '{'",
        ),
        (
            "meta_format_version_non_string",
            "{\"meta\":{\"format\":{\"version\":310}}}\n",
            "expected '\"'",
        ),
        (
            "meta_legacy_format_version_key",
            "{\"meta\":{\"formatVersion\":\"3.2.0\"}}\n",
            "missing required field 'meta.format.version'",
        ),
    ] {
        let bytes = doc.as_bytes();
        let expected_sha = crate::receipt::sha256_hex(bytes);

        let err = parse_ndjson_direct(bytes, CheckPolicy::StrictArena)
            .expect_err(&format!("{label}: parse_ndjson_direct must reject"));
        assert_eq!(err.code, "PARSE_ERROR", "{label}: {err:?}");
        assert!(
            err.detail.contains(expected_substr),
            "{label}: expected {expected_substr:?} in {:?}",
            err.detail
        );

        let out = check_ndjson_bytes(bytes);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "PARSE_ERROR"),
            "{label}: check_ndjson_bytes got {out:?}"
        );

        let g_err = parse_ndjson_with_policy(bytes, CheckPolicy::StrictArena)
            .expect_err(&format!("{label}: parse_ndjson_with_policy must reject"));
        assert_eq!(g_err.code, "PARSE_ERROR", "{label}: {g_err:?}");
        assert_eq!(g_err.detail, err.detail, "{label}: GlobalArena parity");

        // Push-based `DirectNdjsonStream` (chunked 3 bytes at a time).
        let mut stream = DirectNdjsonStream::new(CheckPolicy::StrictArena, bytes.len() as u64);
        let mut stream_err: Option<KernelError> = None;
        for chunk in bytes.chunks(3) {
            if let Err(e) = stream.push(chunk) {
                stream_err = Some(e);
                break;
            }
        }
        let s_err = match stream_err {
            Some(e) => e,
            None => stream
                .finish()
                .expect_err(&format!("{label}: DirectNdjsonStream must reject")),
        };
        assert_eq!(s_err.code, "PARSE_ERROR", "{label}: {s_err:?}");
        assert_eq!(s_err.detail, err.detail, "{label}: stream parity");

        // Serial reader with `compute_sha256 = true` (verifies full digest drain on error).
        let mut cur = std::io::Cursor::new(bytes);
        let (r_res, r_sum) = parse_ndjson_reader_direct_with_summary(
            &mut cur,
            bytes.len(),
            bytes.len() as u64,
            "<issue590-serial>",
            true,
            CheckPolicy::StrictArena,
        )
        .unwrap();
        let r_err = r_res.expect_err(&format!("{label}: serial reader must reject"));
        assert_eq!(r_err.code, "PARSE_ERROR", "{label}: {r_err:?}");
        assert_eq!(r_err.detail, err.detail, "{label}: serial reader parity");
        assert!(r_sum.has_records, "{label}");
        assert_eq!(r_sum.bytes_read, bytes.len() as u64, "{label}");
        assert_eq!(r_sum.sha256.as_deref(), Some(expected_sha.as_str()), "{label}");

        // Parallel sliding-window reader (`-j 2` and `-j 4`) must report exact same error & digest.
        #[cfg(feature = "native-io")]
        for threads in [2usize, 4] {
            let mut pcur = std::io::Cursor::new(bytes);
            let (p_res, p_sum) = super::parallel::parse_ndjson_reader_direct_parallel_with_window(
                &mut pcur,
                bytes.len(),
                bytes.len() as u64,
                DEFAULT_MAX_NDJSON_LINE_BYTES,
                32,
                "<issue590-par>",
                true,
                CheckPolicy::StrictArena,
                threads,
            )
            .unwrap();
            let p_err = p_res.expect_err(&format!("{label} ({threads}T): parallel must reject"));
            assert_eq!(p_err.code, "PARSE_ERROR", "{label} ({threads}T): {p_err:?}");
            assert_eq!(
                p_err.detail, err.detail,
                "{label} ({threads}T): parallel error parity"
            );
            assert!(p_sum.has_records, "{label} ({threads}T)");
            assert_eq!(p_sum.bytes_read, bytes.len() as u64, "{label} ({threads}T)");
            assert_eq!(
                p_sum.sha256.as_deref(),
                Some(expected_sha.as_str()),
                "{label} ({threads}T)"
            );
        }
    }

    // 1b. Non-strict `OleanLibrary` remains lenient for legacy `meta` objects omitting
    //     `format.version`, while still rejecting malformed types (`"format": null`, non-string version).
    for lenient in [
        b"{\"meta\":{}}\n".as_slice(),
        b"{\"meta\":{\"format\":{}}}\n".as_slice(),
        b"{\"meta\":{\"formatVersion\":\"3.2.0\"}}\n".as_slice(),
    ] {
        parse_ndjson_direct(lenient, CheckPolicy::OleanLibrary)
            .expect("OleanLibrary permits lenient meta without format.version");
        parse_ndjson(lenient).expect("legacy parse_ndjson permits lenient meta");
    }
    for bad_type in [
        b"{\"meta\":{\"format\":null}}\n".as_slice(),
        b"{\"meta\":{\"format\":{\"version\":310}}}\n".as_slice(),
    ] {
        assert_eq!(
            parse_ndjson_direct(bad_type, CheckPolicy::OleanLibrary)
                .unwrap_err()
                .code,
            "PARSE_ERROR"
        );
    }

    // 2. Empty and whitespace-only inputs reject with `EMPTY_INPUT` under `StrictArena`
    //    consistently across slice, push-stream, serial reader, and parallel reader entry points.
    for empty in [b"".as_slice(), b"  \t\r\n\n".as_slice()] {
        let expected_sha = crate::receipt::sha256_hex(empty);
        let e1 = parse_ndjson_direct(empty, CheckPolicy::StrictArena).unwrap_err();
        assert_eq!(e1.code, "EMPTY_INPUT");
        let e2 = parse_ndjson_with_policy(empty, CheckPolicy::StrictArena).unwrap_err();
        assert_eq!(e2.code, "EMPTY_INPUT");
        assert!(matches!(
            check_ndjson_bytes(empty),
            KernelOutcome::Rejected(ref e) if e.code == "EMPTY_INPUT"
        ));
        let mut s = DirectNdjsonStream::new(CheckPolicy::StrictArena, 1024);
        s.push(empty).unwrap();
        assert_eq!(s.finish().unwrap_err().code, "EMPTY_INPUT");

        for compute_sha in [false, true] {
            let mut cur = std::io::Cursor::new(empty);
            let (r_res, r_sum) = parse_ndjson_reader_direct_with_summary(
                &mut cur,
                empty.len(),
                1024,
                "<empty-serial>",
                compute_sha,
                CheckPolicy::StrictArena,
            )
            .unwrap();
            assert_eq!(r_res.unwrap_err().code, "EMPTY_INPUT");
            assert!(!r_sum.has_records);
            assert_eq!(r_sum.bytes_read, empty.len() as u64);
            if compute_sha {
                assert_eq!(r_sum.sha256.as_deref(), Some(expected_sha.as_str()));
            } else {
                assert!(r_sum.sha256.is_none());
            }
        }

        // Non-strict `OleanLibrary` serial reader still returns `Ok(empty)` with `!has_records`.
        let mut cur_lib = std::io::Cursor::new(empty);
        let (lib_res, lib_sum) = parse_ndjson_reader_direct_with_summary(
            &mut cur_lib,
            empty.len(),
            1024,
            "<empty-serial-lib>",
            false,
            CheckPolicy::OleanLibrary,
        )
        .unwrap();
        assert!(lib_res.is_ok());
        assert!(!lib_sum.has_records);

        #[cfg(feature = "native-io")]
        for threads in [2usize, 4] {
            let mut pcur = std::io::Cursor::new(empty);
            let (p_res, p_sum) = super::parallel::parse_ndjson_reader_direct_parallel_with_window(
                &mut pcur,
                empty.len(),
                1024,
                DEFAULT_MAX_NDJSON_LINE_BYTES,
                32,
                "<empty-par>",
                true,
                CheckPolicy::StrictArena,
                threads,
            )
            .unwrap();
            assert_eq!(p_res.unwrap_err().code, "EMPTY_INPUT");
            assert!(!p_sum.has_records);
            assert_eq!(p_sum.bytes_read, empty.len() as u64);
            assert_eq!(p_sum.sha256.as_deref(), Some(expected_sha.as_str()));
        }
    }

    // 3. Unsupported future format version in line-1 `meta` still Declines (`UNSUPPORTED_FORMAT`).
    let future = b"{\"meta\":{\"format\":{\"version\":\"3.3.0\"}}}\n{\"il\":1,\"succ\":0}\n";
    let f_err = parse_ndjson_direct(future, CheckPolicy::StrictArena).unwrap_err();
    assert_eq!(f_err.code, "UNSUPPORTED_FORMAT");
    assert!(matches!(
        check_ndjson_bytes(future),
        KernelOutcome::Declined(_)
    ));

    // 4. Real >2 MiB headerless file via `parse_ndjson_file_direct_bounded_with_threads` exercises
    //    both the serial (`num_threads = 1`) and `PARALLEL_MIN_FILE_BYTES` (`num_threads = 2`) paths.
    #[cfg(feature = "native-io")]
    {
        let tmp_path = std::env::temp_dir().join(format!(
            "flk_issue590_large_no_meta_{}.ndjson",
            std::process::id()
        ));
        let mut big = String::with_capacity(2_200_000);
        big.push_str("{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Alpha\"}}\n");
        big.push_str("{\"ie\":0,\"sort\":0}\n");
        let mut cur_ie = 1u32;
        while big.len() < 2_150_000 {
            use std::fmt::Write;
            let _ = writeln!(big, "{{\"app\":{{\"arg\":0,\"fn\":0}},\"ie\":{cur_ie}}}");
            cur_ie += 1;
        }
        std::fs::write(&tmp_path, big.as_bytes()).expect("write large headerless ndjson");
        for threads in [1usize, 2] {
            let (res, _) = parse_ndjson_file_direct_bounded_with_threads(
                &tmp_path,
                big.len() as u64,
                false,
                CheckPolicy::StrictArena,
                threads,
            )
            .unwrap();
            let err = res.expect_err(&format!("large headerless file ({threads}T) must reject"));
            assert_eq!(err.code, "PARSE_ERROR");
            assert!(
                err.detail
                    .contains("line 1: the first record must be the 'meta' header"),
                "threads={threads}: {err:?}"
            );
        }
        let _ = std::fs::remove_file(&tmp_path);
    }
}
