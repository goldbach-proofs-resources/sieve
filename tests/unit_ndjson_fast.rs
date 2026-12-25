//! Run the full old/new comparison with ARENA_ASSETS set and --release -- --ignored --nocapture.
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::parse::ndjson::{
    parse_ndjson, parse_ndjson_reader_direct_with_summary, parse_ndjson_reader_with_summary,
};

struct EndlessSpacesReader {
    remaining: usize,
    bytes_read: usize,
}

impl std::io::Read for EndlessSpacesReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let n = buf.len().min(self.remaining);
        buf[..n].fill(b' ');
        self.remaining -= n;
        self.bytes_read += n;
        Ok(n)
    }
}

/// Red-Before-Fix regression for IND-202(b):
/// A single newline-free line exceeding the per-line cap (64 MiB) MUST fail with `NDJSON_LIMIT`
/// before reading up to `max_bytes` (256 MiB).
#[test]
fn ind202_ndjson_oversized_single_line_rejected_before_max_bytes() {
    let mut reader = EndlessSpacesReader {
        remaining: 128 * 1024 * 1024,
        bytes_read: 0,
    };
    let res = parse_ndjson_reader_with_summary(
        &mut reader,
        0,
        256 * 1024 * 1024,
        "<oversized-line>",
        false,
    );
    let err = res.expect_err("single line > 64 MiB must fail with NDJSON_LIMIT");
    assert_eq!(err.code, "NDJSON_LIMIT", "got {err:?}");
    assert!(
        reader.bytes_read <= 68 * 1024 * 1024,
        "reader must abort near 64 MiB per-line cap, not consume {} bytes",
        reader.bytes_read
    );
}

/// Red-Before-Fix regression for IND-202(b):
/// An inflated `size_hint` on a tiny NDJSON stream MUST NOT panic/abort upfront and MUST
/// shrink excess arena capacity before returning.
#[test]
fn ind202_ndjson_inflated_size_hint_uses_fallible_prealloc_and_shrinks() {
    let tiny = br#"{"in":1,"str":{"pre":0,"str":"A"}}
{"ie":0,"bvar":0}
"#;
    let mut cursor = std::io::Cursor::new(&tiny[..]);
    // 1 GiB inflated hint on a 53-byte stream (safe even on tight RAM with fallible try_reserve).
    let (res, summary) = parse_ndjson_reader_with_summary(
        &mut cursor,
        1024 * 1024 * 1024,
        2 * 1024 * 1024 * 1024,
        "<tiny-hint>",
        false,
    )
    .expect("streaming reader must succeed");
    assert_eq!(summary.bytes_read, tiny.len() as u64);
    let arena = res.expect("tiny NDJSON must parse");
    assert_eq!(arena.num_exprs(), 1);
    assert!(
        arena.expr_packed.capacity() <= 1024,
        "parse_ndjson_reader_with_summary must shrink over-reserved expr_packed capacity (got {})",
        arena.expr_packed.capacity()
    );
    assert!(
        arena.decl_by_name.capacity() <= 1024,
        "parse_ndjson_reader_with_summary must shrink over-reserved decl_by_name capacity (got {})",
        arena.decl_by_name.capacity()
    );
}

struct PaddedSingleLineReader {
    pad_remaining: usize,
    tail: &'static [u8],
    tail_pos: usize,
}

impl std::io::Read for PaddedSingleLineReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pad_remaining > 0 {
            let n = buf.len().min(self.pad_remaining);
            buf[..n].fill(b' ');
            self.pad_remaining -= n;
            return Ok(n);
        }
        if self.tail_pos < self.tail.len() {
            let rem = &self.tail[self.tail_pos..];
            let n = buf.len().min(rem.len());
            buf[..n].copy_from_slice(&rem[..n]);
            self.tail_pos += n;
            return Ok(n);
        }
        Ok(0)
    }
}

/// Regression for #367: exact `64 MiB` (`DEFAULT_MAX_NDJSON_LINE_BYTES`) single NDJSON line
/// (plus trailing `\n`) MUST be accepted cleanly via `try_reserve_exact`, while a
/// `64 MiB + 1` single line MUST be rejected with `NDJSON_LIMIT`.
#[test]
fn issue367_ndjson_exact_64mib_line_accepted_and_64mib_plus_one_rejected() {
    const LINE_CAP: usize = 64 * 1024 * 1024;
    const PAYLOAD: &[u8] = br#"{"in":1,"str":{"pre":0,"str":"A"}}"#;
    const TAIL: &[u8] = br#"{"in":1,"str":{"pre":0,"str":"A"}}
"#;
    assert_eq!(TAIL.len(), PAYLOAD.len() + 1);

    // 1. Exact 64 MiB line content + '\n' -> ACCEPTED
    let mut exact = PaddedSingleLineReader {
        pad_remaining: LINE_CAP - PAYLOAD.len(),
        tail: TAIL,
        tail_pos: 0,
    };
    let (res, summary) = parse_ndjson_reader_with_summary(
        &mut exact,
        0,
        (LINE_CAP as u64) + 1024,
        "<exact-64mib>",
        false,
    )
    .expect("exact 64 MiB line must not hit transport/line limit");
    assert_eq!(summary.bytes_read, (LINE_CAP + 1) as u64);
    let arena = res.expect("exact 64 MiB valid NDJSON line must parse cleanly");
    assert_eq!(arena.num_names(), 2);

    // 2. 64 MiB + 1 line content + '\n' -> REJECTED with NDJSON_LIMIT
    let mut over = PaddedSingleLineReader {
        pad_remaining: (LINE_CAP + 1) - PAYLOAD.len(),
        tail: TAIL,
        tail_pos: 0,
    };
    let err = parse_ndjson_reader_with_summary(
        &mut over,
        0,
        (LINE_CAP as u64) + 1024,
        "<over-64mib>",
        false,
    )
    .expect_err("64 MiB + 1 byte single line must fail with NDJSON_LIMIT");
    assert_eq!(err.code, "NDJSON_LIMIT", "got {err:?}");
}

/// Regression for #367: `size_hint` larger than `max_bytes` (e.g. `usize::MAX`) MUST be
/// clamped to `max_bytes` before heuristic preallocation, preventing wasted allocations.
#[test]
fn issue367_ndjson_size_hint_clamped_to_max_bytes() {
    let tiny = br#"{"in":1,"str":{"pre":0,"str":"A"}}
{"ie":0,"bvar":0}
"#;
    let mut cursor = std::io::Cursor::new(&tiny[..]);
    let (res, summary) =
        parse_ndjson_reader_with_summary(&mut cursor, usize::MAX, 4096, "<clamped-hint>", false)
            .expect("clamped size_hint must succeed");
    assert_eq!(summary.bytes_read, tiny.len() as u64);
    let arena = res.expect("tiny NDJSON must parse");
    assert_eq!(arena.num_exprs(), 1);
    assert!(
        arena.expr_packed.capacity() <= 1024,
        "clamped size_hint must not over-reserve expr_packed (got {})",
        arena.expr_packed.capacity()
    );
    assert!(
        arena.names.capacity() <= 1024,
        "clamped size_hint must not over-reserve names (got {})",
        arena.names.capacity()
    );
    assert!(
        arena.decl_by_name.capacity() <= 1024,
        "clamped size_hint must not over-reserve decl_by_name (got {})",
        arena.decl_by_name.capacity()
    );

    // Direct NDJSON path must identically clamp `size_hint` to `max_bytes`.
    let mut cursor_direct = std::io::Cursor::new(&tiny[..]);
    let (res_d, summary_d) = parse_ndjson_reader_direct_with_summary(
        &mut cursor_direct,
        usize::MAX,
        4096,
        "<clamped-hint-direct>",
        false,
        CheckPolicy::StrictArena,
    )
    .expect("clamped size_hint on direct path must succeed");
    assert_eq!(summary_d.bytes_read, tiny.len() as u64);
    let prog = res_d.expect("tiny direct NDJSON must parse");
    assert_eq!(prog.expr_count(), 1);
    assert_eq!(prog.name_count(), 2);
}

#[test]
fn compact_and_reordered_records_share_id_maps() {
    let input = br#"{"str":{"str":"\uD83D\uDE00","pre":0},"in":18446744073709551615}
{"bvar":0,"ie":11}
{"ie":4,"natVal":"18446744073709551616"}
{"app":{"arg":11,"fn":4},"ie":8}
{"const":{"name":18446744073709551615,"us":[]},"ie":1000001}
{"ie":0,"lam":{"binderInfo":"implicit","body":8,"name":0,"type":11}}"#;
    let a = parse_ndjson(input).unwrap();
    assert_eq!(a.num_exprs(), 5);
    assert_eq!(a.cold_bignats[0].to_string(), "18446744073709551616");
    assert!(
        matches!(a.get_name(fast_lean_kernel::types::NameId(1)), fast_lean_kernel::arena::names::NameRef::Str { s, .. } if s == "\u{1f600}")
    );
    let mut duplicate = input.to_vec();
    duplicate.extend_from_slice(b"\n{\"bvar\":1,\"ie\":1000001}");
    assert!(parse_ndjson(&duplicate)
        .unwrap_err()
        .detail
        .contains("duplicate expr"));
}

#[test]
fn compact_prefix_never_hides_an_invalid_suffix() {
    for row in [
        br#"{"bvar":01,"ie":0}"#.as_slice(),
        br#"{"bvar":4294967296,"ie":0}"#,
        br#"{"bvar":0,"ie":0}x"#,
        br#"{"bvar":0,"ie":0,"ie":1}"#,
        br#"{"bvar":0,"ie":18446744073709551616}"#,
        br#"{"app":{"arg":0,"fn":0},"ie":1}"#,
        br#"{"in":1,"str":{"pre":0,"str":"\uD800"}}"#,
        b"{\"in\":1,\"str\":{\"pre\":0,\"str\":\"\xff\"}}",
        b"{\"in\":1,\"str\":{\"pre\":0,\"str\":\"a\nb\"}}",
        br#"{"const":{"name":0,"us":[0,]},"ie":0}"#,
        br#"{"ie":0,"lam":{"binderInfo":"default","body":0,"type":0}}"#,
    ] {
        assert_eq!(
            parse_ndjson(row).unwrap_err().code,
            "PARSE_ERROR",
            "{row:?}"
        );
    }
    let nested = format!(
        r#"{{"meta":{{"unknown":{}0{}}}}}"#,
        "[".repeat(1025),
        "]".repeat(1025)
    );
    assert!(parse_ndjson(nested.as_bytes())
        .unwrap_err()
        .detail
        .contains("depth"));
}

#[test]
fn numerical_names_use_the_full_u64_range() {
    use fast_lean_kernel::arena::names::NameRef;
    use fast_lean_kernel::types::NameId;
    for n in [0, 9_999_999_999, 9_999_999_999_999_999_999, u64::MAX] {
        let row = format!(r#"{{"in":1,"num":{{"i":{n},"pre":0}}}}"#);
        let a = parse_ndjson(row.as_bytes()).unwrap();
        assert_eq!(
            a.get_name(NameId(1)),
            NameRef::Num {
                parent: NameId::ANONYMOUS,
                n
            }
        );
    }
}

#[test]
fn compact_theorem_matches_general_parser() {
    let prefix = concat!(
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"t\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
    );
    for (params, all) in [("", ""), ("1", "2"), ("1,2", "2,1")] {
        let compact = format!(
            "{prefix}{{\"thm\":{{\"name\":2,\"levelParams\":[{params}],\"type\":0,\"value\":0,\"all\":[{all}]}}}}"
        );
        let reordered = format!(
            "{prefix}{{\"thm\":{{\"all\":[{all}],\"value\":0,\"type\":0,\"levelParams\":[{params}],\"name\":2}}}}"
        );
        let expected = parse_ndjson(reordered.as_bytes()).unwrap();
        for suffix in ["", "\n", "\r\n", " \n"] {
            let bytes = format!("{compact}{suffix}{}", &compact[prefix.len()..]);
            let actual = parse_ndjson(bytes.as_bytes());
            if suffix.is_empty() {
                assert!(actual.is_err());
            } else {
                let actual = actual.unwrap();
                assert_eq!(actual.decls.len(), 2);
                for decl in &actual.decls {
                    assert_eq!(format!("{decl:?}"), format!("{:?}", expected.decls[0]));
                }
            }
        }
        let actual = parse_ndjson(compact.as_bytes()).unwrap();
        assert_eq!(
            format!("{:?}", actual.decls),
            format!("{:?}", expected.decls)
        );
    }
}

#[test]
fn compact_theorem_rejects_malformed_and_undefined_fields() {
    let prefix = b"{\"ie\":0,\"sort\":0}\n";
    let valid = r#"{"thm":{"name":0,"levelParams":[],"type":0,"value":0,"all":[]}}"#;
    let mut invalid = vec![
        valid.replace("\"name\":0", "\"name\":1"),
        valid.replace("\"type\":0", "\"type\":1"),
        valid.replace("\"value\":0", "\"value\":1"),
        valid.replace("\"levelParams\":[]", "\"levelParams\":[1]"),
        valid.replace("\"all\":[]", "\"all\":[1]"),
        valid.replace("\"all\":[]", "\"all\":[0,]"),
        valid.replace("\"levelParams\":[]", "\"levelParams\":[0,]"),
        valid.replace("\"all\":[]", "\"all\":[],\"all\":[]"),
        valid.replace("\"value\":0,", ""),
        format!("{valid}x"),
        valid[..valid.len() - 1].to_owned(),
    ];
    for number in ["00", "-1", "1.0", "1e0", "18446744073709551616"] {
        for field in ["name", "type", "value"] {
            invalid
                .push(valid.replace(&format!("\"{field}\":0"), &format!("\"{field}\":{number}")));
        }
        for field in ["levelParams", "all"] {
            invalid.push(valid.replace(
                &format!("\"{field}\":[]"),
                &format!("\"{field}\":[{number}]"),
            ));
        }
    }
    for row in invalid {
        let bytes = [prefix.as_slice(), row.as_bytes()].concat();
        assert_eq!(
            parse_ndjson(&bytes).unwrap_err().code,
            "PARSE_ERROR",
            "{row}"
        );
    }
}

#[test]
fn sparse_ids_stay_unique_when_dense_maps_grow() {
    for (payload, id_field, kind) in [
        (r#""str":{"pre":0,"str":"x"}"#, "in", "name"),
        (r#""succ":0"#, "il", "level"),
        (r#""bvar":0"#, "ie", "expr"),
    ] {
        let mut input = format!("{{\"{id_field}\":100000,{payload}}}\n");
        for external in 1..13_000 {
            use std::fmt::Write;
            writeln!(input, "{{\"{id_field}\":{external},{payload}}}").unwrap();
        }
        input.push_str(&format!("{{\"{id_field}\":100000,{payload}}}"));
        assert!(parse_ndjson(input.as_bytes())
            .unwrap_err()
            .detail
            .contains(&format!("duplicate {kind}")));
    }
}

// Compile the actual pre-optimization parser against the same arena and types.
// This keeps the oracle independently reproducible without maintaining a second
// parser or shipping old parser code in the library.
#[test]
#[ignore = "requires ARENA_ASSETS, git history and a release build"]
fn arena_differential_and_throughput() {
    use std::{env, fs, path::Path, process::Command};
    let assets = fs::canonicalize(env::var_os("ARENA_ASSETS").expect("set ARENA_ASSETS")).unwrap();
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let rev = "1e00afb7af4f10e7cc753845f98d49f12f28f3da";
    let old = Command::new("git")
        .current_dir(repo)
        .args(["show", &format!("{rev}:src/parse/ndjson.rs")])
        .output()
        .unwrap();
    assert!(
        old.status.success(),
        "fetch baseline {rev}: {}",
        String::from_utf8_lossy(&old.stderr)
    );
    let dir = env::temp_dir().join(format!("ndjson-reference-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("baseline.rs"), old.stdout).unwrap();
    fs::write(
        dir.join("lib.rs"),
        "pub use fast_lean_kernel::{arena, types};\npub mod baseline;\n",
    )
    .unwrap();
    // Reuse the exact dependency constraints, lockfile and release settings.
    let manifest = fs::read_to_string(repo.join("Cargo.toml"))
        .unwrap()
        .replacen(
            "name = \"fast-lean-kernel\"",
            "name = \"ndjson-reference\"",
            1,
        )
        .replace(
            "[dependencies]",
            &format!("[dependencies]\nfast-lean-kernel = {{ path = {repo:?} }}"),
        );
    let suite = repo.join("tests/unit_ndjson_fast.rs");
    fs::write(
        dir.join("Cargo.toml"),
        format!(
            "{manifest}\n[lib]\npath = \"lib.rs\"\n[[bin]]\nname = \"audit\"\npath = {suite:?}\n"
        ),
    )
    .unwrap();
    fs::copy(repo.join("Cargo.lock"), dir.join("Cargo.lock")).unwrap();
    let status = Command::new(env!("CARGO"))
        .current_dir(&dir)
        .args(["run", "--release", "--offline", "--quiet", "--bin", "audit"])
        .env("ARENA_ASSETS", assets)
        .env("CARGO_TARGET_DIR", dir.join("target"))
        .status();
    fs::remove_dir_all(dir).unwrap();
    assert!(status.unwrap().success());
}

#[cfg(not(test))]
fn main() {
    use fast_lean_kernel::arena::intern::GlobalArena;
    use fast_lean_kernel::parse::equiv::compare_common_decls;
    use fast_lean_kernel::types::KernelError;
    use ndjson_reference::baseline;
    use std::{
        fs,
        hint::black_box,
        path::PathBuf,
        time::{Duration, Instant},
    };

    let root = PathBuf::from(std::env::var_os("ARENA_ASSETS").unwrap());
    let mut files = Vec::new();
    let mut rejected = 0;
    for (group, count) in [("good", 140), ("bad", 98)] {
        let mut paths = Vec::new();
        let mut dirs = vec![root.join(group)];
        while let Some(dir) = dirs.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let entry = entry.unwrap();
                let kind = entry.file_type().unwrap();
                let path = entry.path();
                if kind.is_dir() {
                    dirs.push(path);
                } else if kind.is_file() && path.extension().is_some_and(|x| x == "ndjson") {
                    paths.push(path);
                }
            }
        }
        assert_eq!(paths.len(), count, "{group}");
        paths.sort();
        for path in paths {
            let bytes = fs::read(&path).unwrap();
            let new = parse_ndjson(&bytes);
            let old = baseline::parse_ndjson(&bytes);
            assert_eq!(new.is_ok(), old.is_ok(), "{}", path.display());
            if group == "good" {
                let a = old.unwrap();
                let b = new.unwrap();
                let report =
                    compare_common_decls(&a, &b).unwrap_or_else(|e| panic!("{path:?}: {e:?}"));
                assert_eq!(
                    (report.matched_decls, report.lhs_only, report.rhs_only),
                    (a.decls.len(), 0, 0),
                    "{path:?}"
                );
                macro_rules! same {
                    ($($field:ident),*) => { $(assert_eq!(a.$field, b.$field, "{path:?}: {}", stringify!($field));)* };
                }
                same!(
                    names,
                    levels,
                    level_has_param,
                    expr_packed,
                    expr_wide,
                    cold_binders,
                    cold_levels,
                    cold_bignats,
                    cold_strings,
                    inductive_blocks,
                    decl_by_name,
                    format_version
                );
                // Decl has no PartialEq. Check the serialized IDs and every field
                // as well as the structural comparison above, in original order.
                assert_eq!(a.decls.len(), b.decls.len(), "{path:?}");
                for (i, (left, right)) in a.decls.iter().zip(&b.decls).enumerate() {
                    assert_eq!(
                        format!("{left:?}"),
                        format!("{right:?}"),
                        "{path:?} decl {i}"
                    );
                }
            } else if old.is_err() {
                rejected += 1;
            }
            files.push((path, bytes));
        }
    }
    println!("140 good arenas matched; 98 bad outcomes matched ({rejected} parser rejections)");
    type Parse = fn(&[u8]) -> Result<GlobalArena, KernelError>;
    let parsers: [Parse; 2] = [baseline::parse_ndjson, parse_ndjson];
    let mut samples = vec![[Vec::new(), Vec::new()]; files.len() + 1];
    let total = files.len();
    // Preloaded bytes, same file order, alternating old/new order, one warm-up pair.
    // Stop each timer before dropping the arena or the error.
    for round in 0..12 {
        for p in [round % 2, 1 - round % 2] {
            let mut sum = Duration::ZERO;
            for (i, (_, bytes)) in files.iter().enumerate() {
                let t = Instant::now();
                let result = black_box(parsers[p](black_box(bytes)));
                let elapsed = t.elapsed();
                drop(result);
                sum += elapsed;
                if round > 0 {
                    samples[i][p].push(elapsed);
                }
            }
            if round > 0 {
                samples[total][p].push(sum);
            }
        }
    }
    let mut top: Vec<_> = (0..total).collect();
    top.sort_by_key(|&i| std::cmp::Reverse(files[i].1.len()));
    top.truncate(3);
    let prelude = files
        .iter()
        .position(|(p, _)| p.ends_with("good/init-prelude.ndjson"))
        .unwrap();
    if !top.contains(&prelude) {
        top.push(prelude);
    }
    top.push(total);
    for i in top {
        let (name, bytes) = if i == total {
            ("all 238", files.iter().map(|f| f.1.len()).sum())
        } else {
            (
                files[i].0.strip_prefix(&root).unwrap().to_str().unwrap(),
                files[i].1.len(),
            )
        };
        let [before, after] = samples[i].each_mut().map(|v| {
            v.sort();
            v[v.len() / 2].as_secs_f64()
        });
        println!(
            "{name}: {bytes} bytes, {:.3} -> {:.3} ms, {:.1} -> {:.1} MiB/s, {:.2}x",
            before * 1000.0,
            after * 1000.0,
            bytes as f64 / 1048576.0 / before,
            bytes as f64 / 1048576.0 / after,
            before / after
        );
    }
}
