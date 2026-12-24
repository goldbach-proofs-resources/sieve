//! Issue #12: NDJSON v3.1.0 parser + Arena boundary, public API only, no overlap with in-crate unit
//! tests. Expected values are derived from source comments and `docs/agents/NDJSON_SPEC_NOTES.md`.
use fast_lean_kernel::arena::intern::{GlobalArena, InductiveBlockSpan};
use fast_lean_kernel::parse::ndjson::parse_ndjson;
use fast_lean_kernel::types::*;
use num_bigint::BigUint;

/// (loose_bvar_range, has_level_param) exactly as precomputed in `ExprHot`.
fn probe(a: &GlobalArena, e: ExprId) -> (u16, bool) {
    (a.loose_bvar_range(e), a.expr_has_level_param(e))
}

#[test]
fn line_framing_blank_lines_crlf_and_missing_final_newline_are_tolerated() {
    // Spec (line-separator row): a trailing '\r', no final '\n' and blank lines must be tolerated.
    // The corpus has no BOM, so a BOM is just a stray byte before the top-level '{'.
    let sort = "{\"ie\":0,\"sort\":0}\n";
    for text in [
        String::new(),
        "\n\n \t\r\n\r\n".into(),
        format!("\r\n{sort}"),
        sort.replace('\n', ""),
    ] {
        let arena = parse_ndjson(text.as_bytes()).unwrap_or_else(|e| panic!("{text:?}: {e}"));
        assert_eq!(
            arena.num_exprs(),
            usize::from(text.contains('{')),
            "{text:?}"
        );
        assert_eq!(
            (
                arena.num_names(),
                arena.num_decls(),
                arena.inductive_blocks.len()
            ),
            (1, 0, 0)
        );
    }
    let bom = [b"\xEF\xBB\xBF".as_slice(), sort.as_bytes()].concat();
    assert_eq!(parse_ndjson(&bom).unwrap_err().code, "PARSE_ERROR");
}

#[test]
fn string_decoding_escaped_keys_surrogate_pairs_and_raw_utf8() {
    // Keys are decoded before being matched (`for_each_object_field`); `parse_str_escaped` joins a
    // high surrogate D800..DBFF with the following `\u` low surrogate DC00..DFFF; raw UTF-8 goes
    // through the zero-copy slice validated by `str::from_utf8` (spec, encoding + escapes rows).
    let ndjson = concat!(
        "{\"str\":{\"str\":\"\\u03b1\",\"pre\":0},\"\\u0069n\":7}\n",
        "{\"s\\u0074r\":{\"str\":\"\\uD83D\\uDE00\\u00e9\",\"pre\":7},\"in\":9}\n",
        "{\"in\":3,\"str\":{\"pre\":9,\"str\":\"αβ_é€😀\"}}\n",
        "{\"strVal\":\"\\uD800\\uDC00A\\uDBFF\\uDFFF\\u0000\\\"\\\\\\/\\b\\f\\n\\r\\t\",\"ie\":5}\n",
    );
    let arena = parse_ndjson(ndjson.as_bytes()).expect("escaped keys and pairs are legal");
    let decoded_names: Vec<_> = arena.names.iter().skip(1).map(|n| n.to_node()).collect();
    assert_eq!(
        decoded_names,
        [
            NameNode::Str {
                parent: NameId::ANONYMOUS,
                s: "α".into()
            },
            NameNode::Str {
                parent: NameId(1),
                s: "\u{1F600}é".into()
            },
            NameNode::Str {
                parent: NameId(2),
                s: "αβ_é€😀".into()
            }
        ]
    );
    assert_eq!(
        arena.get_lit_str(ExprId(0)),
        "\u{10000}A\u{10FFFF}\0\"\\/\u{8}\u{C}\n\r\t"
    );
    for text in [
        "\\uDC00",
        "\\uD83D\\u0041",
        "\\uD83D\\uD83D",
        "\\uD83D x",
        "\\uD83D\\u",
        "\\u00ZZ",
        "\\x41",
        "\\",
    ] {
        assert_eq!(
            parse_ndjson(
                format!("{{\"in\":4,\"str\":{{\"pre\":0,\"str\":\"{text}\"}}}}\n{ndjson}")
                    .as_bytes()
            )
            .unwrap_err()
            .code,
            "PARSE_ERROR",
            "{text}"
        );
    }
    let bad = [
        b"{\"in\":4,\"str\":{\"pre\":0,\"str\":\"a\xffb\"}}\n".as_slice(),
        ndjson.as_bytes(),
    ]
    .concat();
    assert_eq!(parse_ndjson(&bad).unwrap_err().code, "PARSE_ERROR");
}

#[test]
fn nat_val_switches_at_19_and_20_digits_and_small_bigints_canonicalise() {
    // Spec 5.3.9 + `parse_expr_nat_val`: <= 19 digits inline, == 20 digits inline iff <= u64::MAX,
    // else BigUint; `intern_nat_big` stores `c = cold_idx + 1` and canonicalises small values inline.
    let ten = BigUint::from(10u8);
    let over = &BigUint::from(u64::MAX) + 1u8;
    let huge = ten.pow(95).to_string();
    let digits = [
        (0, "9999999999999999999"),
        (1, "18446744073709551615"),
        (2, "18446744073709551616"),
        (3, huge.as_str()),
        (4, "42"),
    ];
    let text = digits
        .iter()
        .map(|(id, d)| format!("{{\"natVal\":\"{d}\",\"ie\":{id}}}\n"))
        .collect::<String>();
    let mut arena = parse_ndjson(text.as_bytes()).expect("valid natVal records");
    let id42_from_big = arena.intern_nat_big(&BigUint::from(42u8));
    assert_eq!(arena.get_expr(id42_from_big).c, 0);
    assert_eq!(arena.get_lit_nat_u64(id42_from_big), Some(42));
    let lit = |i: u32| {
        arena
            .get_lit_nat_u64(ExprId(i))
            .map(BigUint::from)
            .or_else(|| arena.get_lit_bignat(ExprId(i)).cloned())
            .expect("LitNat")
    };
    let mut nats: Vec<(u32, BigUint)> = (0..arena.num_exprs() as u32)
        .map(|i| (arena.get_expr(ExprId(i)).c, lit(i)))
        .collect();
    nats.sort_unstable();
    assert_eq!(
        nats,
        [
            (0, 42u8.into()),
            (0, 9_999_999_999_999_999_999u64.into()),
            (0, u64::MAX.into()),
            (1, over.clone()),
            (2, ten.pow(95))
        ]
    );
    assert_eq!(arena.cold_bignats, [over, ten.pow(95)]);
    for bad in [
        "",
        "-1",
        "+1",
        "abc",
        "1.0",
        "1e3",
        " 1",
        "1 ",
        "１",
        "0x10",
        "00",
        "007",
        "00000000000000000000042",
    ] {
        assert_eq!(
            parse_ndjson(format!("{{\"ie\":0,\"natVal\":\"{bad}\"}}\n").as_bytes())
                .unwrap_err()
                .code,
            "PARSE_ERROR",
            "{bad:?}"
        );
    }
    assert_eq!(
        parse_ndjson(b"{\"ie\":0,\"natVal\":42}\n")
            .unwrap_err()
            .code,
        "PARSE_ERROR"
    ); // Spec: decimal *string*, never a JSON number.
}

#[test]
fn malformed_json_shapes_and_depth_limit_are_rejected() {
    // Each tail breaks a distinct strictness rule of `JsonCursor` / `parse_line` / `skip_value`;
    // `in`/`il` id 0 is pre-seeded (Anonymous / Zero), so redefining it is a duplicate id.
    let head = "{\"il\":1,\"succ\":0}\n{\"in\":1,\"str\":{\"pre\":0,\"str\":\"n\"}}\n";
    for tail in [
        "{}",
        "{\"in\":2}",
        "{\"str\":{\"pre\":0,\"str\":\"a\"}}",
        "{\"ie\":0,\"sort\":1} x",
        "{\"ie\":0,\"sort\":1",
        "{\"ie\":00,\"sort\":1}",
        "{\"ie\":18446744073709551616,\"sort\":1}",
        "{\"ie\":-1,\"sort\":1}",
        "{\"ie\":0,\"sort\":null}",
        "{\"ie\":0,\"sort\":1.}",
        "[1,2]",
        "{\"il\":1,\"max\":[0,0,]}",
        "{\"il\":1,\"param\":2}",
        "{\"il\":0,\"succ\":0}",
        "{\"in\":0,\"num\":{\"pre\":0,\"i\":0}}",
        "{\"ie\":0,\"sort\":1}\n{\"ie\":0,\"sort\":1}",
    ] {
        let code = parse_ndjson(format!("{head}{tail}").as_bytes())
            .err()
            .map(|e| e.code);
        assert_eq!(code, Some("PARSE_ERROR"), "{tail}");
    }
    assert_eq!(
        parse_ndjson(
            format!("{head}{{\"in\":3,\"str\":{{\"pre\":0,\"str\":\"a\u{1}b\"}}}}\n").as_bytes()
        )
        .unwrap_err()
        .code,
        "PARSE_ERROR"
    );
    // `skip_value` pushes a frame per non-empty container and refuses once the stack already holds
    // `MAX_SKIP_DEPTH` (1024) frames; the other `data` values are / are not JSON values.
    let mdata = |data: &str| {
        format!("{head}{{\"ie\":9,\"sort\":1}}\n{{\"mdata\":{{\"data\":{data},\"expr\":9}},\"ie\":8}}\n")
    };
    let deep =
        [1024usize, 1025].map(|depth| format!("{}0{}", "[".repeat(depth), "]".repeat(depth)));
    for (data, ok) in [
        ("01", false),
        ("1.", false),
        ("1e", false),
        ("-", false),
        ("1e+", false),
        ("tru", false),
        (".5", false),
        ("1e5", true),
        ("-0.5", true),
        ("{}", true),
        ("[[]]", true),
        (deep[0].as_str(), true),
        (deep[1].as_str(), false),
    ] {
        assert_eq!(
            parse_ndjson(mdata(data).as_bytes()).is_ok(),
            ok,
            "data {data:.40}"
        );
    }
}

#[test]
fn alpha_hash_consing_is_structural_and_keeps_the_first_binder() {
    // `intern_*` key on (tag, children) only, so alpha-equal nodes share an `ExprId`; the cold
    // binder is allocated only after a table miss, hence the first interned (name, info) wins.
    let mut a = GlobalArena::new();
    let (nx, ny) = (
        a.intern_name_str(NameId::ANONYMOUS, "x"),
        a.intern_name_str(NameId::ANONYMOUS, "y"),
    );
    let (prop, id) = (a.intern_sort(LevelId::ZERO), a.intern_str("id"));
    let (lam, pi) = (
        a.intern_lam(ny, prop, id, BinderInfo::InstImplicit),
        a.intern_forall(nx, prop, id, BinderInfo::Default),
    );
    let binders = [
        ColdBinder {
            name: ny,
            info: BinderInfo::InstImplicit,
        },
        ColdBinder {
            name: nx,
            info: BinderInfo::Default,
        },
    ];
    assert_eq!(
        (
            a.intern_lam(nx, prop, id, BinderInfo::Default),
            a.intern_forall(ny, prop, id, BinderInfo::Implicit)
        ),
        (lam, pi)
    );
    assert_eq!(
        (
            a.num_binders(),
            a.get_binder(0),
            a.get_binder(1),
            a.get_expr_binder(lam),
            a.get_expr_binder(pi),
            a.get_expr_binder(prop)
        ),
        (
            2,
            binders[0],
            binders[1],
            Some(binders[0]),
            Some(binders[1]),
            None
        )
    );
    // Children are positional and the tag is part of the key.
    let (lam2, pi2, app, swapped) = (
        a.intern_lam(nx, prop, id, BinderInfo::Default),
        a.intern_forall(ny, prop, id, BinderInfo::Implicit),
        a.intern_app(lam, pi),
        a.intern_app(pi, lam),
    );
    assert_eq!((a.intern_app(lam2, pi2), swapped != app), (app, true));
    let lets = [
        a.intern_let(nx, prop, lam, pi, false),
        a.intern_let(ny, prop, pi, lam, false),
        a.intern_let(nx, lam, prop, pi, false),
        a.intern_let(ny, prop, lam, pi, true),
    ];
    for i in 0..lets.len() {
        for j in 0..i {
            assert_ne!(lets[i], lets[j], "let {i} vs {j}");
        }
    }
    let (lu, n0) = (a.intern_level(LevelNode::Param(nx)), a.intern_nat_u64(0));
    let (c, empty, p0, p1, pn, md, z) = (
        a.intern_const(nx, &[LevelId::ZERO, lu]),
        a.intern_const(nx, &[]),
        a.intern_proj(nx, 0, lam),
        a.intern_proj(nx, 1, lam),
        a.intern_proj(ny, 0, lam),
        a.intern_mdata(lam),
        a.intern_bvar(0),
    );
    assert_eq!(
        (
            c == a.intern_const(nx, &[LevelId::ZERO, lu]),
            c == a.intern_const(nx, &[lu, LevelId::ZERO]),
            empty == a.intern_const(nx, &[LevelId::ZERO])
        ),
        (true, false, false)
    );
    for (l, r) in [
        (p0, p1),
        (p0, pn),
        (md, lam),
        (z, n0),
        (z, prop),
        (n0, prop),
    ] {
        assert_ne!(l, r);
    }
}

#[test]
fn precomputed_loose_range_and_level_flags_follow_node_rules() {
    // intern.rs: BVar = min(idx + 1, 65535); App = max; Lam/ForallE = max(dom, dec(body));
    // LetE = max(ty, value, dec(body)); Proj/MData copy their child. `dec_loose` is sticky at
    // u16::MAX, so a saturated range (idx >= 65534) survives every binder, 65533 still decrements.
    let mut a = GlobalArena::new();
    let (nu, nf) = (
        a.intern_name_str(NameId::ANONYMOUS, "u"),
        a.intern_name_str(NameId::ANONYMOUS, "f"),
    );
    let lu = a.intern_level(LevelNode::Param(nu));
    let (zero, su) = (a.intern_sort(LevelId::ZERO), a.intern_sort(lu));
    let [b0, b1, b2, b3, b4, b5, b6, b7] = [0, 1, 2, 3, 4, 5, 6, 7].map(|i| a.intern_bvar(i));
    let [bx, bs] = [65_533u32, 65_534].map(|i| a.intern_bvar(i));
    let (lvl, pi3) = (
        a.intern_level(LevelNode::Succ(lu)),
        a.intern_forall(NameId::ANONYMOUS, zero, b3, BinderInfo::Default),
    );
    let lam = |a: &mut GlobalArena, d: ExprId, b: ExprId| {
        a.intern_lam(NameId::ANONYMOUS, d, b, BinderInfo::Default)
    };
    let cases = [
        (a.intern_sort(lvl), 0, true),
        (lam(&mut a, zero, bx), 65_533, false),
        (lam(&mut a, zero, bs), 65_535, false), // Succ keeps has_param
        (pi3, 3, false),
        (lam(&mut a, su, pi3), 2, true),
        (a.intern_app(b1, b2), 3, false),
        (a.intern_app(zero, su), 0, true),
        (a.intern_let(NameId::ANONYMOUS, b5, su, b2, true), 6, true),
        (a.intern_let(NameId::ANONYMOUS, b0, b5, b2, false), 6, false),
        (a.intern_let(NameId::ANONYMOUS, b0, b1, b7, false), 7, false),
        (a.intern_proj(nf, 3, b4), 5, false),
        (a.intern_proj(nf, 3, su), 0, true),
        (a.intern_mdata(b6), 7, false),
        (a.intern_mdata(su), 0, true),
        (a.intern_const(nf, &[LevelId::ZERO]), 0, false),
        (a.intern_const(nf, &[LevelId::ZERO, lu]), 0, true),
    ];
    for (expr, range, has_param) in cases {
        assert_eq!(probe(&a, expr), (range, has_param), "expr {}", expr.0);
    }
    // NON_DEP_LET is set on the non-dependent LetE itself and absent on the dependent one.
    assert_eq!(
        (
            a.get_expr(cases[7].0).flags & expr_flags::NON_DEP_LET,
            a.get_expr(cases[8].0).flags & expr_flags::NON_DEP_LET
        ),
        (expr_flags::NON_DEP_LET, 0)
    );
}

#[test]
fn inductive_block_spans_tile_decls_in_types_ctors_recs_order() {
    // `push_inductive_block` appends types, ctors, recs in that order and records half-open
    // ranges; an empty segment (ctor-less type, or a fully empty block) yields start == end.
    let ty = |n: u32, ctors: &str| {
        format!("{{\"type\":0,\"numParams\":0,\"numNested\":0,\"numIndices\":0,\"name\":{n},\"levelParams\":[],\"isUnsafe\":false,\"isReflexive\":false,\"isRec\":false,\"ctors\":{ctors},\"all\":[]}}")
    };
    let ctor = |n: u32, cidx: u32| {
        format!("{{\"type\":0,\"numParams\":0,\"numFields\":0,\"name\":{n},\"levelParams\":[],\"isUnsafe\":false,\"induct\":3,\"cidx\":{cidx}}}")
    };
    let rec = "{\"type\":0,\"rules\":[],\"numParams\":0,\"numMotives\":1,\"numMinors\":0,\"numIndices\":0,\"name\":6,\"levelParams\":[],\"k\":false,\"isUnsafe\":false,\"all\":[]}";
    let mut text = format!(
        "{{\"ie\":0,\"sort\":0}}\n{}",
        (2..=6)
            .map(|n| format!("{{\"in\":{n},\"str\":{{\"pre\":0,\"str\":\"n{n}\"}}}}\n"))
            .collect::<String>()
    );
    text.extend(
        [
            (
                format!("[{}]", ty(2, "[]")),
                "[]".to_string(),
                "[]".to_string(),
            ),
            ("[]".to_string(), "[]".to_string(), "[]".to_string()),
            (
                format!("[{}]", ty(3, "[4,5]")),
                format!("[{},{}]", ctor(4, 0), ctor(5, 1)),
                format!("[{rec}]"),
            ),
        ]
        .into_iter()
        .map(|(types, ctors, recs)| {
            format!("{{\"inductive\":{{\"recs\":{recs},\"ctors\":{ctors},\"types\":{types}}}}}\n")
        }),
    );
    let arena = parse_ndjson(text.as_bytes()).expect("inductive blocks");
    let span = |v: [u32; 6]| InductiveBlockSpan {
        types_start: v[0],
        types_end: v[1],
        ctors_start: v[2],
        ctors_end: v[3],
        recs_start: v[4],
        recs_end: v[5],
    };
    let blocks = [
        span([0, 1, 1, 1, 1, 1]),
        span([1; 6]),
        span([1, 2, 2, 4, 4, 5]),
    ];
    assert_eq!(arena.inductive_blocks, blocks);
    for p in blocks.windows(2) {
        assert_eq!(
            (p[0].recs_end, p[0].ctors_end, p[0].recs_start),
            (p[1].types_start, p[0].types_end, p[0].ctors_end)
        );
    }
    let kind = |i: u32| match arena.get_decl(DeclId(i)) {
        Decl::Inductive(_) => 'I',
        Decl::Constructor(_) => 'C',
        Decl::Recursor(_) => 'R',
        _ => '?',
    };
    assert_eq!(
        (0..arena.num_decls() as u32).map(kind).collect::<String>(),
        "IICCR"
    );
}
