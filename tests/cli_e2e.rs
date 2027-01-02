//! End-to-end CLI integration tests executing the compiled `sieve` binary.

use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_sieve");

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = std::env::temp_dir().join(format!(
                "flk-cli-e2e-{prefix}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match fs::create_dir(&p) {
                Ok(()) => return Self(p),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create temp dir {}: {e}", p.display()),
            }
        }
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write_file(&self, rel: &str, contents: &[u8]) -> PathBuf {
        let path = self.0.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_bin(args: &[&str], envs: &[(&str, Option<&str>)], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB");
    for &(k, v) in envs {
        match v {
            Some(val) => {
                cmd.env(k, val);
            }
            None => {
                cmd.env_remove(k);
            }
        }
    }
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn sieve");
    if let Some(bytes) = stdin_bytes {
        let mut stdin = child.stdin.take().expect("piped stdin");
        stdin.write_all(bytes).expect("write stdin");
    }
    child.wait_with_output().expect("wait sieve")
}

// Valid tiny NDJSON: `axiom myProp : Sort 0` and `def myDef : Sort 1 := Sort 0`.
const VALID_NDJSON: &[u8] = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"myProp"}}
{"in":2,"str":{"pre":0,"str":"myDef"}}
{"il":1,"succ":0}
{"ie":0,"sort":0}
{"ie":1,"sort":1}
{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}
{"def":{"name":2,"levelParams":[],"type":1,"value":0,"hints":"abbrev","safety":"safe","all":[2]}}
"#;

// Unsound NDJSON: `def badDef : Sort 0 := Sort 0` (Sort 0 has type Sort 1, not Sort 0).
const INVALID_TYPE_MISMATCH_NDJSON: &[u8] = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"badDef"}}
{"ie":0,"sort":0}
{"def":{"name":1,"levelParams":[],"type":0,"value":0,"hints":"abbrev","safety":"safe","all":[1]}}
"#;

// Compiler-trust axiom: `axiom Lean.trustCompiler : Sort 0`.
const TRUST_COMPILER_NDJSON: &[u8] = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"Lean"}}
{"in":2,"str":{"pre":1,"str":"trustCompiler"}}
{"ie":0,"sort":0}
{"axiom":{"name":2,"levelParams":[],"type":0,"isUnsafe":false}}
"#;

// Minimal synthetic `.olean` (4.36.0) builder for E2E module closure tests.
const BASE_ADDR: u64 = 0x40000;

struct OleanBuilder(Vec<u8>);

impl OleanBuilder {
    fn new() -> Self {
        let mut b = vec![0; 96];
        b[..6].copy_from_slice(b"olean\x02");
        b[7..13].copy_from_slice(b"4.36.0");
        b[40..80].fill(b'a');
        b[80..88].copy_from_slice(&BASE_ADDR.to_le_bytes());
        Self(b)
    }

    fn at(&self) -> u64 {
        BASE_ADDR + self.0.len() as u64
    }

    fn ctor(&mut self, tag: u8, fields: &[u64], scalars: &[u8]) -> u64 {
        let at = self.at();
        let n = (8 + fields.len() * 8 + scalars.len()).next_multiple_of(8);
        self.0
            .extend([0, 0, 0, 0, n as u8, 0, fields.len() as u8, tag]);
        for &p in fields {
            self.0.extend(p.to_le_bytes());
        }
        self.0.extend(scalars);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    fn string(&mut self, s: &str) -> u64 {
        let at = self.at();
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 249]);
        let n = s.len() as u64 + 1;
        for k in [n, n, s.chars().count() as u64] {
            self.0.extend(k.to_le_bytes());
        }
        self.0.extend(s.as_bytes());
        self.0.push(0);
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        at
    }

    fn name(&mut self, segs: impl IntoIterator<Item = impl AsRef<str>>) -> u64 {
        let mut p = 1;
        for seg in segs {
            let s = self.string(seg.as_ref());
            p = self.ctor(1, &[p, s], &[0; 8]);
        }
        p
    }

    fn array(&mut self, fields: &[u64]) -> u64 {
        let p = self.at();
        let n = fields.len() as u64;
        self.0.extend([0, 0, 0, 0, 1, 0, 0, 246]);
        self.0.extend(n.to_le_bytes());
        self.0.extend(n.to_le_bytes());
        for &v in fields {
            self.0.extend(v.to_le_bytes());
        }
        p
    }

    fn build(imports: &[&str], constant: &str) -> Vec<u8> {
        let mut b = Self::new();
        let mut items = Vec::new();
        for imp in imports {
            let n = b.name(imp.split('.'));
            items.push(b.ctor(0, &[n], &[0, 1, 0]));
        }
        let imports = b.array(&items);
        let name = b.name([constant]);
        let sort = b.ctor(3, &[1], &[0; 8]);
        let common = b.ctor(0, &[name, 1, sort], &[]);
        let val = b.ctor(0, &[common], &[0]);
        let wrapper = b.ctor(0, &[val], &[]);
        let names = b.array(&[name]);
        let constants = b.array(&[wrapper]);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }
}

fn write_olean(root: &Path, module: &str, imports: &[&str], constant: &str) {
    let mut path = root.to_path_buf();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension("olean");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, OleanBuilder::build(imports, constant)).unwrap();
}

// Strict dependency-free RFC 8259 JSON parser for validating `--json` CLI output.
#[derive(Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(xs) => Some(xs),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn parse(input: &'a str) -> Result<JsonVal, String> {
        let mut p = Self {
            src: input.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_val()?;
        p.skip_ws();
        if p.pos != p.src.len() {
            return Err(format!("trailing bytes at offset {}", p.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), String> {
        match self.peek() {
            Some(c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected {:?}, got {other:?} at {}",
                b as char, self.pos
            )),
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                if self.src[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("invalid null".into())
                }
            }
            Some(b't') => {
                if self.src[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err("invalid true".into())
                }
            }
            Some(b'f') => {
                if self.src[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("invalid false".into())
                }
            }
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b'[') => self.parse_arr(),
            Some(b'{') => self.parse_obj(),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .peek()
                        .ok_or_else(|| "unterminated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .src
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| "short unicode escape".to_string())?;
                            self.pos += 4;
                            let code = u32::from_str_radix(
                                std::str::from_utf8(hex).map_err(|e| e.to_string())?,
                                16,
                            )
                            .map_err(|e| e.to_string())?;
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("unsupported \\u escape {code:#x}"))?;
                            out.push(ch);
                        }
                        other => return Err(format!("invalid escape \\{other}")),
                    }
                }
                c if c < 0x20 => return Err("unescaped control char".into()),
                _ => {
                    self.pos -= 1;
                    let rest =
                        std::str::from_utf8(&self.src[self.pos..]).map_err(|e| e.to_string())?;
                    let ch = rest.chars().next().unwrap();
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated string".into())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|e| format!("bad number {s}: {e}"))?;
        if !n.is_finite() {
            return Err("non-finite JSON number".into());
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.expect(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' in array, got {other:?}")),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.expect(b'{')?;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            self.expect(b':')?;
            let val = self.parse_val()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                other => return Err(format!("expected ',' or '}}' in object, got {other:?}")),
            }
        }
    }
}

#[test]
fn cli_help_exits_zero() {
    for flag in ["--help", "-h"] {
        let out = run_bin(&[flag], &[], None);
        assert_eq!(out.status.code(), Some(0), "flag={flag}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("Usage: sieve"));
        assert!(stdout.contains("--olean"));
        assert!(stdout.contains("--lean-path"));
        assert!(stdout.contains("--json"));
        assert!(stdout.contains("--strict-arena"));
        assert!(stdout.contains("--version"));
        assert!(stdout.contains("-V"));
    }
}

#[test]
fn cli_version_exits_zero() {
    let expected = format!("sieve {}", env!("CARGO_PKG_VERSION"));
    for flag in ["--version", "-V"] {
        let out = run_bin(&[flag], &[], None);
        assert_eq!(out.status.code(), Some(0), "flag={flag}");
        assert!(
            out.stderr.is_empty(),
            "flag={flag} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(stdout.trim(), expected, "flag={flag}");
    }
}

#[test]
fn ndjson_valid_via_positional_arg_exits_zero() {
    let dir = TempDir::new("pos");
    let file = dir.write_file("valid.ndjson", VALID_NDJSON);
    let path_str = file.to_str().unwrap();

    let out = run_bin(&[path_str], &[], None);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn ndjson_valid_via_in_env_var_exits_zero() {
    let dir = TempDir::new("env");
    let file = dir.write_file("valid.ndjson", VALID_NDJSON);
    let path_str = file.to_str().unwrap();

    let out = run_bin(&[], &[("IN", Some(path_str))], None);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn ndjson_valid_via_stdin_and_json_exits_zero() {
    let out = run_bin(&["--json"], &[], Some(VALID_NDJSON));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = std::str::from_utf8(&out.stdout).expect("utf8 json");
    let json = JsonParser::parse(stdout).expect("valid json output");
    assert_eq!(json.get("kernel").and_then(JsonVal::as_str), Some("sieve"));
    let run = &json.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(run.get("module").and_then(JsonVal::as_str), Some("<stdin>"));
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("accepted")
    );
    assert_eq!(
        run.get("policy").and_then(JsonVal::as_str),
        Some("strict_arena")
    );
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(2.0));
    assert!(run.get("peak_rss_mib").and_then(JsonVal::as_f64).unwrap() >= 0.0);
}

#[test]
fn ndjson_invalid_type_mismatch_exits_one() {
    let dir = TempDir::new("bad");
    let file = dir.write_file("bad.ndjson", INVALID_TYPE_MISMATCH_NDJSON);
    let path_str = file.to_str().unwrap();

    let out = run_bin(&[path_str], &[], None);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("REJECTED:"), "stderr={stderr}");
}

#[test]
fn ndjson_trust_compiler_strict_arena_exits_two() {
    let dir = TempDir::new("trust");
    let file = dir.write_file("trust.ndjson", TRUST_COMPILER_NDJSON);
    let path_str = file.to_str().unwrap();

    let strict = run_bin(&["--strict-arena", path_str], &[], None);
    assert_eq!(strict.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(stderr.contains("DECLINED:"), "stderr={stderr}");

    let allow = run_bin(&["--allow-unsafe", path_str], &[], None);
    assert_eq!(allow.status.code(), Some(0));
}

#[test]
fn missing_file_and_bad_cli_flags_exit_nonzero_cleanly() {
    let dir = TempDir::new("errors");
    let missing = dir.path().join("does-not-exist.ndjson");
    let missing_out = run_bin(&[missing.to_str().unwrap()], &[], None);
    assert_ne!(missing_out.status.code(), Some(0));
    let missing_err = String::from_utf8_lossy(&missing_out.stderr);
    assert!(!missing_err.contains("panicked"), "stderr={missing_err}");

    let valid = dir.write_file("ok.ndjson", VALID_NDJSON);
    for bad_args in [
        vec!["--no-such-flag"],
        vec!["--threads", "not_a_number"],
        vec!["--lean-path"],
        vec!["--olean"],
        vec!["--olean", "Init.Prelude", valid.to_str().unwrap()],
    ] {
        let out = run_bin(&bad_args, &[], None);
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
fn olean_missing_module_with_json_emits_valid_json_and_exits_one() {
    let dir = TempDir::new("missing-olean");
    let root = dir.path().to_str().unwrap();

    let out = run_bin(
        &["--olean", "Missing.Module", "--lean-path", root, "--json"],
        &[],
        None,
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = std::str::from_utf8(&out.stdout).expect("utf8 json");
    let json = JsonParser::parse(stdout).expect("valid json output");
    assert_eq!(json.get("kernel").and_then(JsonVal::as_str), Some("sieve"));
    let runs = json.get("runs").and_then(JsonVal::as_array).unwrap();
    assert_eq!(runs.len(), 1);
    let run = &runs[0];
    assert_eq!(
        run.get("module").and_then(JsonVal::as_str),
        Some("Missing.Module")
    );
    assert_eq!(
        run.get("modules").and_then(JsonVal::as_array),
        Some(&[JsonVal::Str("Missing.Module".into())][..])
    );
    assert_eq!(
        run.get("policy").and_then(JsonVal::as_str),
        Some("olean_library")
    );
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        run.get("outcome").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(0.0));
    assert!(run.get("wall_s").and_then(JsonVal::as_f64).unwrap() > 0.0);
    assert!(run.get("peak_rss_mib").and_then(JsonVal::as_f64).unwrap() >= 0.0);
    assert!(!run
        .get("error")
        .and_then(JsonVal::as_str)
        .unwrap()
        .is_empty());
}

#[test]
fn lean_path_splits_colon_semicolon_and_repeatable_flags() {
    let dir = TempDir::new("lean-path");
    let root1 = dir.path().join("lib1");
    let root2 = dir.path().join("lib2");
    write_olean(&root1, "ModA", &[], "ModA.ax");
    write_olean(&root2, "ModB", &["ModA"], "ModB.ax");

    // Without root1, resolving ModB's import ModA must fail.
    let fail = run_bin(
        &["--olean", "ModB", "--lean-path", root2.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(fail.status.code(), Some(1));

    // Platform `join_paths` (colon on Unix, semicolon on Windows).
    let joined = std::env::join_paths([&root1, &root2]).unwrap();
    let joined_str = joined.to_str().unwrap();
    let ok_joined = run_bin(
        &["--olean", "ModB", "--lean-path", joined_str, "--json"],
        &[],
        None,
    );
    assert_eq!(
        ok_joined.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&ok_joined.stderr)
    );
    let json = JsonParser::parse(std::str::from_utf8(&ok_joined.stdout).unwrap()).unwrap();
    let run = &json.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        run.get("modules_loaded").and_then(JsonVal::as_f64),
        Some(2.0)
    );
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(2.0));

    // Semicolon-separated list also works on Unix inside a single --lean-path value.
    let semi = format!("{};{}", root1.display(), root2.display());
    let ok_semi = run_bin(&["--olean", "ModB", "--lean-path", &semi], &[], None);
    assert_eq!(ok_semi.status.code(), Some(0));

    // Repeatable --lean-path flags remain supported.
    let ok_rep = run_bin(
        &[
            "--olean",
            "ModB",
            "--lean-path",
            root1.to_str().unwrap(),
            "--lean-path",
            root2.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(ok_rep.status.code(), Some(0));

    // Fallback via LEAN_PATH env var when --lean-path is omitted.
    let mut env_path = OsString::new();
    env_path.push(&joined);
    let ok_env = run_bin(
        &["--olean", "ModB"],
        &[("LEAN_PATH", Some(env_path.to_str().unwrap()))],
        None,
    );
    assert_eq!(ok_env.status.code(), Some(0));
}

#[test]
fn olean_multiple_modules_json_lists_all_modules_and_policy() {
    let dir = TempDir::new("multi-mod");
    let root1 = dir.path().join("r1");
    let root2 = dir.path().join("r2");
    write_olean(&root1, "Shared", &[], "Shared.ax");
    write_olean(&root1, "ModOne", &["Shared"], "ModOne.ax");
    write_olean(&root2, "ModTwo", &["Shared"], "ModTwo.ax");

    let joined = std::env::join_paths([&root1, &root2]).unwrap();
    let joined_str = joined.to_str().unwrap();
    let out_default = run_bin(
        &[
            "--olean",
            "ModOne",
            "--olean",
            "ModTwo",
            "--lean-path",
            joined_str,
            "--json",
        ],
        &[],
        None,
    );
    assert_eq!(
        out_default.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out_default.stderr)
    );
    let json = JsonParser::parse(std::str::from_utf8(&out_default.stdout).unwrap()).unwrap();
    let run = &json.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(
        run.get("module").and_then(JsonVal::as_str),
        Some("ModOne,ModTwo")
    );
    assert_eq!(
        run.get("modules").and_then(JsonVal::as_array),
        Some(&[JsonVal::Str("ModOne".into()), JsonVal::Str("ModTwo".into())][..])
    );
    assert_eq!(
        run.get("policy").and_then(JsonVal::as_str),
        Some("olean_library")
    );
    assert_eq!(
        run.get("modules_loaded").and_then(JsonVal::as_f64),
        Some(3.0)
    );
    assert_eq!(run.get("constants").and_then(JsonVal::as_f64), Some(3.0));
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));

    // With --strict-arena, policy reflects strict_arena cleanly.
    let out_strict = run_bin(
        &[
            "--strict-arena",
            "--olean",
            "ModOne",
            "--olean",
            "ModTwo",
            "--lean-path",
            joined_str,
            "--json",
        ],
        &[],
        None,
    );
    assert_eq!(out_strict.status.code(), Some(0));
    let json_strict = JsonParser::parse(std::str::from_utf8(&out_strict.stdout).unwrap()).unwrap();
    let run_strict = &json_strict.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(
        run_strict.get("policy").and_then(JsonVal::as_str),
        Some("strict_arena")
    );
    assert_eq!(
        run_strict.get("modules").and_then(JsonVal::as_array),
        Some(&[JsonVal::Str("ModOne".into()), JsonVal::Str("ModTwo".into())][..])
    );
}

#[test]
fn e2e_receipt_ndjson_strict_vs_tainted_determinism_sidecar_and_preclean() {
    const AXIOM_FREE_NDJSON: &[u8] = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"myDef"}}
{"il":1,"succ":0}
{"ie":0,"sort":0}
{"ie":1,"sort":1}
{"def":{"name":1,"levelParams":[],"type":1,"value":0,"hints":"abbrev","safety":"safe","all":[1]}}
"#;

    let dir = TempDir::new("e2e-receipt-ndjson");
    let clean_path = dir.path().join("clean.ndjson");
    let valid_path = dir.path().join("valid.ndjson");
    let invalid_path = dir.path().join("invalid.ndjson");
    let trust_path = dir.path().join("trust.ndjson");
    let receipt1_path = dir.path().join("sub").join("receipt1.json");
    let receipt2_path = dir.path().join("receipt2.json");
    let sidecar_path = dir.path().join("sub").join("sidecar.json");
    let unsafe_receipt_path = dir.path().join("unsafe_receipt.json");

    std::fs::create_dir_all(dir.path().join("sub")).unwrap();
    std::fs::write(&clean_path, AXIOM_FREE_NDJSON).unwrap();
    std::fs::write(&valid_path, VALID_NDJSON).unwrap();
    std::fs::write(&invalid_path, INVALID_TYPE_MISMATCH_NDJSON).unwrap();
    std::fs::write(&trust_path, TRUST_COMPILER_NDJSON).unwrap();

    // Missing output parent directory must fail cleanly with exit 2 before verification.
    let no_parent_out = run_bin(
        &[
            "--receipt-out",
            dir.path()
                .join("missing_parent")
                .join("r.json")
                .to_str()
                .unwrap(),
            clean_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(no_parent_out.status.code(), Some(2));

    // 1. Clean axiom-free --strict-arena NDJSON run with -j 1 + --receipt-out + --timing-sidecar-out + --json.
    let out1 = run_bin(
        &[
            "--strict-arena",
            "-j",
            "1",
            "--receipt-out",
            receipt1_path.to_str().unwrap(),
            "--timing-sidecar-out",
            sidecar_path.to_str().unwrap(),
            "--json",
            clean_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        out1.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let json1 = JsonParser::parse(std::str::from_utf8(&out1.stdout).unwrap()).unwrap();
    let run1 = &json1.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(
        json1.get("schema_version").and_then(JsonVal::as_f64),
        Some(1.0)
    );
    assert_eq!(
        run1.get("verdict").and_then(JsonVal::as_str),
        Some("verified")
    );
    assert_eq!(run1.get("tainted").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        run1.get("taint_reasons").and_then(JsonVal::as_array),
        Some(&[][..])
    );
    assert_eq!(
        run1.get("axioms").and_then(JsonVal::as_array),
        Some(&[][..])
    );
    assert_eq!(
        run1.get("sorry_declarations").and_then(JsonVal::as_array),
        Some(&[][..])
    );
    assert!(json1.get("receipt").is_some());

    // Timing sidecar has timing telemetry separated out from the deterministic receipt.
    let sidecar_str = std::fs::read_to_string(&sidecar_path).unwrap();
    let sidecar = JsonParser::parse(&sidecar_str).unwrap();
    assert_eq!(sidecar.get("threads").and_then(JsonVal::as_f64), Some(1.0));
    assert!(sidecar.get("wall_s").and_then(JsonVal::as_f64).unwrap() > 0.0);
    assert!(sidecar.get("elapsed_ms").and_then(JsonVal::as_f64).unwrap() >= 0.0);
    assert!(
        sidecar
            .get("peak_rss_mib")
            .and_then(JsonVal::as_f64)
            .unwrap()
            >= 0.0
    );

    // 2. Determinism: -j 2 produces byte-for-byte identical receipt (zero wall/RSS/thread noise).
    let out2 = run_bin(
        &[
            "--strict-arena",
            "-j",
            "2",
            "--receipt-out",
            receipt2_path.to_str().unwrap(),
            clean_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(out2.status.code(), Some(0));
    let receipt1_bytes = std::fs::read(&receipt1_path).unwrap();
    let receipt2_bytes = std::fs::read(&receipt2_path).unwrap();
    assert_eq!(
        receipt1_bytes, receipt2_bytes,
        "deterministic receipt must be byte-for-byte identical across -j 1 and -j 2"
    );

    let receipt1_json = JsonParser::parse(std::str::from_utf8(&receipt1_bytes).unwrap()).unwrap();
    assert_eq!(
        receipt1_json.get("verdict").and_then(JsonVal::as_str),
        Some("verified")
    );
    let targets = receipt1_json
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap();
    assert!(!targets.is_empty());
    let first_sha = targets[0]
        .get("type_sha256")
        .and_then(JsonVal::as_str)
        .unwrap();
    assert_eq!(first_sha.len(), 64);

    // VALID_NDJSON declares non-standard `axiom myProp`, so even under --strict-arena it is tainted.
    let out_custom_ax = run_bin(
        &["--strict-arena", "--json", valid_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(out_custom_ax.status.code(), Some(0));
    let json_custom_ax =
        JsonParser::parse(std::str::from_utf8(&out_custom_ax.stdout).unwrap()).unwrap();
    let run_custom_ax = &json_custom_ax
        .get("runs")
        .and_then(JsonVal::as_array)
        .unwrap()[0];
    assert_eq!(
        run_custom_ax.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_custom_ax.get("axioms").and_then(JsonVal::as_array),
        Some(&[JsonVal::Str("myProp".into())][..])
    );
    assert_eq!(
        run_custom_ax
            .get("taint_reasons")
            .and_then(JsonVal::as_array),
        Some(&[JsonVal::Str("permitted_extra_axioms".into())][..])
    );

    // 3. --allow-unsafe on zero-unsafe axiom-free NDJSON still taints verdict as tainted_verified.
    let out_unsafe = run_bin(
        &[
            "--allow-unsafe",
            "--receipt-out",
            unsafe_receipt_path.to_str().unwrap(),
            "--json",
            clean_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(out_unsafe.status.code(), Some(0));
    let json_unsafe = JsonParser::parse(std::str::from_utf8(&out_unsafe.stdout).unwrap()).unwrap();
    let run_unsafe = &json_unsafe.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(
        run_unsafe.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    assert_eq!(
        run_unsafe.get("tainted").and_then(JsonVal::as_bool),
        Some(true)
    );
    assert_eq!(
        run_unsafe.get("taint_reasons").and_then(JsonVal::as_array),
        Some(&[JsonVal::Str("olean_library_unsafe_skipped".into())][..])
    );

    // 4. --allow-unsafe + TRUST_COMPILER_NDJSON joins both taints.
    let out_trust = run_bin(
        &["--allow-unsafe", "--json", trust_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(out_trust.status.code(), Some(0));
    let json_trust = JsonParser::parse(std::str::from_utf8(&out_trust.stdout).unwrap()).unwrap();
    let run_trust = &json_trust.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(
        run_trust.get("verdict").and_then(JsonVal::as_str),
        Some("tainted_verified")
    );
    let trust_reasons = run_trust
        .get("taint_reasons")
        .and_then(JsonVal::as_array)
        .unwrap();
    assert!(trust_reasons.contains(&JsonVal::Str("olean_library_unsafe_skipped".into())));
    assert!(trust_reasons.contains(&JsonVal::Str("trust_compiler_axioms_present".into())));

    // 5. Fail-closed pre-clean / overwrite: stale green receipt must NEVER survive rejected run.
    let overwrite_rejected = dir.path().join("overwrite_rejected.json");
    std::fs::write(&overwrite_rejected, &receipt1_bytes).unwrap();
    let out_rej = run_bin(
        &[
            "--receipt-out",
            overwrite_rejected.to_str().unwrap(),
            "--json",
            invalid_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(out_rej.status.code(), Some(1));
    let rej_receipt_str = std::fs::read_to_string(&overwrite_rejected).unwrap();
    let rej_receipt = JsonParser::parse(&rej_receipt_str).unwrap();
    assert_eq!(
        rej_receipt.get("verdict").and_then(JsonVal::as_str),
        Some("rejected")
    );
    assert_eq!(
        rej_receipt.get("failure_kind").and_then(JsonVal::as_str),
        Some("type_error")
    );

    // 6. Missing input file produces tool_error receipt instead of leaving stale green receipt.
    let overwrite_missing = dir.path().join("overwrite_missing.json");
    std::fs::write(&overwrite_missing, &receipt1_bytes).unwrap();
    let missing_in = dir.path().join("does_not_exist.ndjson");
    let out_miss = run_bin(
        &[
            "--receipt-out",
            overwrite_missing.to_str().unwrap(),
            "--json",
            missing_in.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_ne!(out_miss.status.code(), Some(0));
    let miss_receipt_str = std::fs::read_to_string(&overwrite_missing).unwrap();
    let miss_receipt = JsonParser::parse(&miss_receipt_str).unwrap();
    assert_eq!(
        miss_receipt.get("verdict").and_then(JsonVal::as_str),
        Some("tool_error")
    );
    assert_eq!(
        miss_receipt.get("failure_kind").and_then(JsonVal::as_str),
        Some("io_error")
    );
}

#[test]
fn e2e_receipt_diff_gate_and_corruption_handling() {
    let dir = TempDir::new("e2e-receipt-diff");
    let valid_path = dir.path().join("valid.ndjson");
    let ws_valid_path = dir.path().join("ws_valid.ndjson");
    let base_receipt = dir.path().join("base.json");
    let tier_b_receipt = dir.path().join("tier_b.json");
    let tainted_receipt = dir.path().join("tainted.json");

    std::fs::write(&valid_path, VALID_NDJSON).unwrap();
    // Adding trailing blank line changes input bytes SHA-256 (Tier B) with zero target change.
    let mut ws_valid_bytes = VALID_NDJSON.to_vec();
    ws_valid_bytes.extend_from_slice(b"\n\n");
    std::fs::write(&ws_valid_path, &ws_valid_bytes).unwrap();

    assert_eq!(
        run_bin(
            &[
                "--strict-arena",
                "--receipt-out",
                base_receipt.to_str().unwrap(),
                valid_path.to_str().unwrap(),
            ],
            &[],
            None,
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run_bin(
            &[
                "--strict-arena",
                "--receipt-out",
                tier_b_receipt.to_str().unwrap(),
                ws_valid_path.to_str().unwrap(),
            ],
            &[],
            None,
        )
        .status
        .code(),
        Some(0)
    );
    assert_eq!(
        run_bin(
            &[
                "--allow-unsafe",
                "--receipt-out",
                tainted_receipt.to_str().unwrap(),
                valid_path.to_str().unwrap(),
            ],
            &[],
            None,
        )
        .status
        .code(),
        Some(0)
    );

    // Identical and Tier B diffs exit 0 under --no-regressions.
    let diff_same = run_bin(
        &[
            "--diff-receipt",
            base_receipt.to_str().unwrap(),
            base_receipt.to_str().unwrap(),
            "--no-regressions",
        ],
        &[],
        None,
    );
    assert_eq!(diff_same.status.code(), Some(0));

    let diff_b = run_bin(
        &[
            "--diff-receipt",
            base_receipt.to_str().unwrap(),
            tier_b_receipt.to_str().unwrap(),
            "--no-regressions",
        ],
        &[],
        None,
    );
    assert_eq!(
        diff_b.status.code(),
        Some(0),
        "Tier B input-hash change must pass --no-regressions: stdout={} stderr={}",
        String::from_utf8_lossy(&diff_b.stdout),
        String::from_utf8_lossy(&diff_b.stderr)
    );

    // Added taint / weakened policy triggers Tier A regression (exit 1 with --no-regressions).
    let diff_taint_gate = run_bin(
        &[
            "--diff-receipt",
            base_receipt.to_str().unwrap(),
            tainted_receipt.to_str().unwrap(),
            "--no-regressions",
        ],
        &[],
        None,
    );
    assert_eq!(diff_taint_gate.status.code(), Some(1));

    // Without --no-regressions, --diff-receipt reports differences and exits 0.
    let diff_taint_report = run_bin(
        &[
            "--diff-receipt",
            base_receipt.to_str().unwrap(),
            tainted_receipt.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(diff_taint_report.status.code(), Some(0));

    // Tampered target type_sha256 fails --no-regressions with exit 1.
    let base_text = std::fs::read_to_string(&base_receipt).unwrap();
    let parsed_base = JsonParser::parse(&base_text).unwrap();
    let orig_sha = parsed_base
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap()[0]
        .get("type_sha256")
        .and_then(JsonVal::as_str)
        .unwrap();
    let flipped_char = if orig_sha.starts_with('0') { '1' } else { '0' };
    let mut forged_sha = String::with_capacity(64);
    forged_sha.push(flipped_char);
    forged_sha.push_str(&orig_sha[1..]);
    let forged_type_path = dir.path().join("forged_type.json");
    std::fs::write(
        &forged_type_path,
        base_text.replacen(orig_sha, &forged_sha, 1),
    )
    .unwrap();
    let diff_forged_type = run_bin(
        &[
            "--diff-receipt",
            base_receipt.to_str().unwrap(),
            forged_type_path.to_str().unwrap(),
            "--no-regressions",
        ],
        &[],
        None,
    );
    assert_eq!(diff_forged_type.status.code(), Some(1));

    // Malformed / duplicate key / unknown field receipts exit 2.
    let dup_key_path = dir.path().join("dup_key.json");
    std::fs::write(
        &dup_key_path,
        base_text.replacen(
            "\"schema_version\":",
            "\"schema_version\": 1, \"schema_version\":",
            1,
        ),
    )
    .unwrap();
    assert_eq!(
        run_bin(
            &[
                "--diff-receipt",
                base_receipt.to_str().unwrap(),
                dup_key_path.to_str().unwrap(),
                "--no-regressions",
            ],
            &[],
            None,
        )
        .status
        .code(),
        Some(2)
    );

    let unknown_field_path = dir.path().join("unknown_field.json");
    std::fs::write(
        &unknown_field_path,
        base_text.replacen(
            "\"schema_version\":",
            "\"rogue_field\": true, \"schema_version\":",
            1,
        ),
    )
    .unwrap();
    assert_eq!(
        run_bin(
            &[
                "--diff-receipt",
                base_receipt.to_str().unwrap(),
                unknown_field_path.to_str().unwrap(),
                "--no-regressions",
            ],
            &[],
            None,
        )
        .status
        .code(),
        Some(2)
    );
}

#[cfg(unix)]
#[test]
fn issue296_cli_strict_arena_and_receipt_accept_symlinked_ndjson_file() {
    let dir = TempDir::new("issue296_symlink_ndjson");
    let target = dir.path().join("real_corpus.ndjson");
    let doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
    );
    std::fs::write(&target, doc).unwrap();
    let link = dir.path().join("mounted_corpus.ndjson");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    // 1. Exact Arena invocation (`--strict-arena -j 4 <symlink>`) must exit 0.
    let arena_out = run_bin(
        &["--strict-arena", "-j", "4", link.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(
        arena_out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&arena_out.stdout),
        String::from_utf8_lossy(&arena_out.stderr)
    );

    // 2. `--receipt-out` through the symlink must stream-compute exact SHA-256 and byte count.
    let receipt_path = dir.path().join("symlink_receipt.json");
    let receipt_out = run_bin(
        &[
            "--receipt-out",
            receipt_path.to_str().unwrap(),
            link.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        receipt_out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&receipt_out.stdout),
        String::from_utf8_lossy(&receipt_out.stderr)
    );
    let receipt_text = std::fs::read_to_string(&receipt_path).unwrap();
    let expected_sha = sieve::receipt::sha256_hex(doc.as_bytes());
    assert!(
        receipt_text.contains(&expected_sha),
        "expected streaming sha256 {expected_sha} in receipt:\n{receipt_text}"
    );
}

#[cfg(unix)]
#[test]
fn issue301_kproof_receipt_out_rejects_fifo_and_symlink_without_hang_or_leak() {
    let dir = TempDir::new("issue301_kproof_fifo_symlink");

    // 1. FIFO passed to `--kproof ... --receipt-out` must fail fast without hanging.
    let fifo_path = dir.path().join("trap.kproof");
    let mkfifo = Command::new("mkfifo").arg(&fifo_path).status().unwrap();
    assert!(mkfifo.success(), "mkfifo failed");

    let fifo_receipt = dir.path().join("fifo_receipt.json");
    let out = run_bin(
        &[
            "--kproof",
            fifo_path.to_str().unwrap(),
            "--receipt-out",
            fifo_receipt.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(2),
        "FIFO --kproof must decline immediately: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let fifo_rcpt = sieve::receipt::ReceiptV1::from_file(&fifo_receipt)
        .expect("fifo receipt must be valid JSON");
    assert!(
        fifo_rcpt.inputs.is_empty(),
        "rejected FIFO must not be re-opened or recorded in receipt.inputs: {:?}",
        fifo_rcpt.inputs
    );

    // 2. Symlink passed to `--kproof ... --receipt-out` must not leak target file hash/size.
    let secret_target = dir.path().join("secret_outside.bin");
    let secret_bytes = b"TOP-SECRET-CONTENT-NEVER-LEAK-HASH";
    std::fs::write(&secret_target, secret_bytes).unwrap();
    let secret_sha = sieve::receipt::sha256_hex(secret_bytes);
    let sym_kproof = dir.path().join("link.kproof");
    std::os::unix::fs::symlink(&secret_target, &sym_kproof).unwrap();

    let sym_receipt = dir.path().join("sym_receipt.json");
    let sym_out = run_bin(
        &[
            "--kproof",
            sym_kproof.to_str().unwrap(),
            "--receipt-out",
            sym_receipt.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        sym_out.status.code(),
        Some(2),
        "symlink --kproof must decline: stdout={} stderr={}",
        String::from_utf8_lossy(&sym_out.stdout),
        String::from_utf8_lossy(&sym_out.stderr)
    );
    let sym_text = std::fs::read_to_string(&sym_receipt).unwrap();
    assert!(
        !sym_text.contains(&secret_sha),
        "rejected symlink target SHA-256 leaked into receipt:\n{sym_text}"
    );
    let sym_rcpt = sieve::receipt::ReceiptV1::from_file(&sym_receipt).unwrap();
    assert!(sym_rcpt.inputs.is_empty(), "{:?}", sym_rcpt.inputs);
}

#[cfg(unix)]
#[test]
fn issue301_diff_receipt_rejects_fifo_without_hang() {
    let dir = TempDir::new("issue301_diff_receipt_fifo");
    let doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"T\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
    );
    let ndjson = dir.write_file("valid.ndjson", doc.as_bytes());
    let valid_receipt = dir.path().join("valid.receipt.json");
    let gen = run_bin(
        &[
            "--receipt-out",
            valid_receipt.to_str().unwrap(),
            ndjson.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(gen.status.code(), Some(0));

    let fifo_path = dir.path().join("receipt.fifo");
    let mkfifo = Command::new("mkfifo").arg(&fifo_path).status().unwrap();
    assert!(mkfifo.success(), "mkfifo failed");

    let diff_out = run_bin(
        &[
            "--diff-receipt",
            fifo_path.to_str().unwrap(),
            valid_receipt.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        diff_out.status.code(),
        Some(2),
        "--diff-receipt on FIFO must error immediately without hanging: stderr={}",
        String::from_utf8_lossy(&diff_out.stderr)
    );
}

#[test]
fn issue301_empty_name_declaration_receipt_roundtrips_cleanly() {
    let dir = TempDir::new("issue301_empty_name_receipt");
    // Declares a valid definition with Name.str .anonymous "" (empty formatted name).
    let doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"bvar\":0}\n",
        "{\"ie\":2,\"forallE\":{\"name\":2,\"type\":0,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":3,\"lam\":{\"name\":2,\"type\":0,\"body\":1,\"binderInfo\":\"default\"}}\n",
        "{\"def\":{\"name\":1,\"levelParams\":[],\"type\":2,\"value\":3,\"hints\":\"abbrev\",\"safety\":\"safe\",\"all\":[1]}}\n",
    );
    let ndjson = dir.write_file("empty_name.ndjson", doc.as_bytes());
    let receipt_path = dir.path().join("empty_name.receipt.json");
    let out = run_bin(
        &[
            "--receipt-out",
            receipt_path.to_str().unwrap(),
            ndjson.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let receipt = sieve::receipt::ReceiptV1::from_file(&receipt_path)
        .expect("emitted receipt for empty-name decl must validate cleanly");
    assert_eq!(receipt.validate_invariants(), Ok(()));
    assert_eq!(receipt.targets.len(), 1);
    assert_eq!(receipt.targets[0].name, "[empty]");

    let diff = run_bin(
        &[
            "--diff-receipt",
            receipt_path.to_str().unwrap(),
            receipt_path.to_str().unwrap(),
            "--no-regressions",
        ],
        &[],
        None,
    );
    assert_eq!(
        diff.status.code(),
        Some(0),
        "self-diff must pass: stdout={} stderr={}",
        String::from_utf8_lossy(&diff.stdout),
        String::from_utf8_lossy(&diff.stderr)
    );
}

#[test]
fn issue301_extreme_threads_flag_clamped_without_abort() {
    let dir = TempDir::new("issue301_extreme_threads");
    let doc = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"idProp\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"bvar\":0}\n",
        "{\"ie\":2,\"forallE\":{\"name\":1,\"type\":0,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":3,\"lam\":{\"name\":1,\"type\":0,\"body\":1,\"binderInfo\":\"default\"}}\n",
        "{\"def\":{\"name\":2,\"levelParams\":[],\"type\":2,\"value\":3,\"hints\":\"abbrev\",\"safety\":\"safe\",\"all\":[2]}}\n",
    );
    let ndjson = dir.write_file("ok.ndjson", doc.as_bytes());
    for huge_j in ["1000000000000", "4611686018427387904"] {
        let out = run_bin(&["-j", huge_j, ndjson.to_str().unwrap()], &[], None);
        assert_eq!(
            out.status.code(),
            Some(0),
            "extreme -j {huge_j} must clamp instead of aborting: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn e2e_flksnap_save_load_verify_inputs_policy_daemon_and_tamper_rejection() {
    let dir = TempDir::new("flksnap-e2e");
    let root = dir.path().join("lib");
    write_olean(&root, "Shared", &[], "Shared.ax");
    write_olean(&root, "ModOne", &["Shared"], "ModOne.ax");
    let snap_path = dir.path().join("base.flksnap");

    // 1. Save verified .flksnap from --olean closure (default OleanLibrary policy).
    let save_out = run_bin(
        &[
            "--olean",
            "ModOne",
            "--lean-path",
            root.to_str().unwrap(),
            "--snapshot-out",
            snap_path.to_str().unwrap(),
            "-j",
            "2",
        ],
        &[],
        None,
    );
    assert_eq!(
        save_out.status.code(),
        Some(0),
        "save snapshot failed: stderr={}",
        String::from_utf8_lossy(&save_out.stderr)
    );
    assert!(snap_path.exists());

    // 2. Load snapshot + verify recorded .olean input provenance digests + --json.
    let load_out = run_bin(
        &[
            "--snapshot-in",
            snap_path.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
            "--json",
            "-j",
            "2",
        ],
        &[],
        None,
    );
    assert_eq!(
        load_out.status.code(),
        Some(0),
        "load snapshot failed: stderr={}",
        String::from_utf8_lossy(&load_out.stderr)
    );
    let json = JsonParser::parse(std::str::from_utf8(&load_out.stdout).unwrap()).unwrap();
    let run = &json.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    assert_eq!(run.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(run.get("module").and_then(JsonVal::as_str), Some("ModOne"));

    // 3. Loading an OleanLibrary snapshot under --strict-arena must fail closed.
    let policy_mismatch = run_bin(
        &[
            "--snapshot-in",
            snap_path.to_str().unwrap(),
            "--strict-arena",
        ],
        &[],
        None,
    );
    assert_eq!(policy_mismatch.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&policy_mismatch.stderr).contains("SNAPSHOT_POLICY_MISMATCH"),
        "stderr={}",
        String::from_utf8_lossy(&policy_mismatch.stderr)
    );

    // 4. Instant cold-start --serve-kproof from --snapshot-in succeeds cleanly on EOF.
    let daemon_out = run_bin(
        &[
            "--snapshot-in",
            snap_path.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
            "--serve-kproof",
        ],
        &[],
        Some(b""),
    );
    assert_eq!(
        daemon_out.status.code(),
        Some(0),
        "daemon from snapshot failed: stderr={}",
        String::from_utf8_lossy(&daemon_out.stderr)
    );

    // 5. Flip 1 bit in the snapshot file -> rejected with SNAPSHOT_CORRUPT (exit 1).
    let tampered_path = dir.path().join("tampered.flksnap");
    let mut raw = std::fs::read(&snap_path).unwrap();
    let mid = raw.len() - 7;
    raw[mid] ^= 0x01;
    std::fs::write(&tampered_path, &raw).unwrap();
    let tamper_out = run_bin(
        &["--snapshot-in", tampered_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(tamper_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&tamper_out.stderr).contains("SNAPSHOT_CORRUPT"),
        "stderr={}",
        String::from_utf8_lossy(&tamper_out.stderr)
    );

    // 6. Drift 1 byte in Shared.olean -> --verify-snapshot-inputs rejects with SNAPSHOT_INPUT_DRIFT.
    let shared_olean = root.join("Shared.olean");
    let mut shared_bytes = std::fs::read(&shared_olean).unwrap();
    let last = shared_bytes.len() - 1;
    shared_bytes[last] ^= 0x80;
    std::fs::write(&shared_olean, &shared_bytes).unwrap();
    let drift_out = run_bin(
        &[
            "--snapshot-in",
            snap_path.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(drift_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&drift_out.stderr).contains("SNAPSHOT_INPUT_DRIFT"),
        "stderr={}",
        String::from_utf8_lossy(&drift_out.stderr)
    );
}

#[test]
fn e2e_issue320_resigned_forged_flksnap_semantic_caches_duplicates_and_ind_blocks_rejected() {
    use sieve::arena::intern::{GlobalArena, InductiveBlockSpan};
    use sieve::kernel::CheckPolicy;
    use sieve::snapshot::{encode_snapshot_bytes, SnapshotSaveOptions};
    use sieve::types::{
        BinderInfo, Decl, DefinitionSafety, ExprTag, LevelId, NameId, ReducibilityHints,
    };

    let make_valid_arena = || {
        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        let b0 = a.push_uninterned_bvar(0);
        let lam_id = a.push_uninterned_lam(NameId::ANONYMOUS, p_const, b0, BinderInfo::Default);
        let pi_id =
            a.push_uninterned_forall(NameId::ANONYMOUS, p_const, p_const, BinderInfo::Default);
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let def_name = a.intern_name_str(NameId::ANONYMOUS, "idP");
        a.push_decl(Decl::Definition {
            name: def_name,
            level_params: Box::new([]),
            ty: pi_id,
            val: lam_id,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([def_name]),
        });
        a
    };

    let dir = TempDir::new("flksnap-issue320-forged");
    let opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: 0,
        modules: &["Forged".to_string()],
        provenance: &[],
        threads: 1,
    };

    type ArenaMutator = fn(&mut GlobalArena);
    let cases: [(&str, ArenaMutator); 4] = [
        ("bad_expr_uses.flksnap", |a: &mut GlobalArena| {
            let idx = (0..a.num_exprs())
                .find(|&i| a.get_expr(sieve::types::ExprId(i as u32)).tag == ExprTag::BVar)
                .unwrap();
            a.tamper_expr_for_test(sieve::types::ExprId(idx as u32), |_| {});
            a.exprs.nodes[idx].uses = 0;
        }),
        ("bad_loose_bvar.flksnap", |a: &mut GlobalArena| {
            let idx = (0..a.num_exprs())
                .find(|&i| a.get_expr(sieve::types::ExprId(i as u32)).tag == ExprTag::BVar)
                .unwrap();
            a.tamper_expr_for_test(sieve::types::ExprId(idx as u32), |hot| {
                hot.loose_bvar_range = 0;
            });
        }),
        ("dup_decl.flksnap", |a: &mut GlobalArena| {
            let dup = a.decls[0].clone();
            a.push_decl(dup);
        }),
        ("bad_ind_block.flksnap", |a: &mut GlobalArena| {
            a.inductive_blocks.push(InductiveBlockSpan {
                types_start: 0,
                types_end: 1,
                ctors_start: 1,
                ctors_end: 1,
                recs_start: 1,
                recs_end: 1,
            });
        }),
    ];

    for (file_name, mutate) in cases {
        let mut arena = make_valid_arena();
        mutate(&mut arena);
        let (bytes, _) = encode_snapshot_bytes(&arena, &opts).unwrap();
        let snap_path = dir.write_file(file_name, &bytes);
        let out = run_bin(&["--snapshot-in", snap_path.to_str().unwrap()], &[], None);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{file_name} should be rejected: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("SNAPSHOT_CORRUPT"),
            "{file_name} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn e2e_issue320_snapshot_taint_propagation_flag_chaining_and_lazy_daemon_guard() {
    use sieve::kernel::CheckPolicy;
    use sieve::receipt::{ReceiptV1, Verdict, VerificationTaint};
    use sieve::snapshot::{
        load_snapshot_file, save_snapshot_file, SnapshotSaveOptions,
        SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS, SNAPSHOT_FLAG_PUBLIC_ONLY, SNAPSHOT_MAGIC_V2,
    };

    let dir = TempDir::new("flksnap-issue320-taint");
    let root = dir.path().join("lib");
    write_olean(&root, "CleanMod", &[], "propext");

    // A. Clean from-source `--strict-arena` produces clean `Verdict::Verified`,
    //    whereas loading its `.flksnap` via `--snapshot-in` MUST be `TaintedVerified`
    //    with `SnapshotLoadedBase`, and `--diff-receipt` MUST flag Tier-A regression!
    let clean_snap = dir.path().join("clean.flksnap");
    let src_rcpt_path = dir.path().join("src_rcpt.json");
    let snap_rcpt_path = dir.path().join("snap_rcpt.json");
    let save_clean = run_bin(
        &[
            "--olean",
            "CleanMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            src_rcpt_path.to_str().unwrap(),
            "--snapshot-out",
            clean_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(
        save_clean.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&save_clean.stderr)
    );
    let src_rcpt = ReceiptV1::from_file(&src_rcpt_path).unwrap();
    assert_eq!(src_rcpt.verdict, Verdict::Verified);
    assert!(src_rcpt.taint_reasons.is_empty());

    let load_clean = run_bin(
        &[
            "--snapshot-in",
            clean_snap.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            snap_rcpt_path.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(
        load_clean.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&load_clean.stderr)
    );
    let snap_rcpt = ReceiptV1::from_file(&snap_rcpt_path).unwrap();
    assert_eq!(snap_rcpt.verdict, Verdict::TaintedVerified);
    assert_eq!(
        snap_rcpt.taint_reasons,
        vec![VerificationTaint::SnapshotLoadedBase]
    );

    let diff_out = run_bin(
        &[
            "--diff-receipt",
            src_rcpt_path.to_str().unwrap(),
            snap_rcpt_path.to_str().unwrap(),
            "--no-regressions",
        ],
        &[],
        None,
    );
    assert_eq!(
        diff_out.status.code(),
        Some(1),
        "snapshot-loaded receipt must trigger Tier-A trust regression vs clean source receipt"
    );
    assert!(
        String::from_utf8_lossy(&diff_out.stdout)
            .contains("added_taint_reason: snapshot_loaded_base"),
        "stdout={}",
        String::from_utf8_lossy(&diff_out.stdout)
    );

    // B. `--public-only` snapshot preserves `SNAPSHOT_FLAG_PUBLIC_ONLY` across
    //    `--snapshot-in` -> `ReceiptV1` AND chained `--snapshot-out`.
    let pub_snap = dir.path().join("pub.flksnap");
    let pub_chained = dir.path().join("pub_chained.flksnap");
    let pub_rcpt_path = dir.path().join("pub_rcpt.json");
    let pub_chained_rcpt_path = dir.path().join("pub_chained_rcpt.json");
    let save_pub = run_bin(
        &[
            "--olean",
            "CleanMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--public-only",
            "--snapshot-out",
            pub_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(save_pub.status.code(), Some(0));

    let load_pub = run_bin(
        &[
            "--snapshot-in",
            pub_snap.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            pub_rcpt_path.to_str().unwrap(),
            "--snapshot-out",
            pub_chained.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_pub.status.code(), Some(0));
    let pub_rcpt = ReceiptV1::from_file(&pub_rcpt_path).unwrap();
    assert_eq!(pub_rcpt.verdict, Verdict::TaintedVerified);
    assert!(pub_rcpt
        .taint_reasons
        .contains(&VerificationTaint::SnapshotLoadedBase));
    assert!(pub_rcpt
        .taint_reasons
        .contains(&VerificationTaint::PublicOnlySkippedPrivate));

    let chained_loaded = load_snapshot_file(&pub_chained, 1).unwrap();
    assert_ne!(chained_loaded.meta.flags & SNAPSHOT_FLAG_PUBLIC_ONLY, 0);

    let load_pub_chained = run_bin(
        &[
            "--snapshot-in",
            pub_chained.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            pub_chained_rcpt_path.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_pub_chained.status.code(), Some(0));
    let pub_chained_rcpt = ReceiptV1::from_file(&pub_chained_rcpt_path).unwrap();
    assert_eq!(pub_chained_rcpt.verdict, Verdict::TaintedVerified);
    assert!(pub_chained_rcpt
        .taint_reasons
        .contains(&VerificationTaint::PublicOnlySkippedPrivate));

    // C. `--lazy-proofs` snapshot propagates `LazyProofsPartial`, preserves
    //    `SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS` across `--snapshot-out`, AND is rejected
    //    when combined with `--serve-kproof` or `--kproof`.
    let lazy_snap = dir.path().join("lazy.flksnap");
    let lazy_chained = dir.path().join("lazy_chained.flksnap");
    let lazy_rcpt_path = dir.path().join("lazy_rcpt.json");
    let save_lazy = run_bin(
        &[
            "--olean",
            "CleanMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--lazy-proofs",
            "--snapshot-out",
            lazy_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(
        save_lazy.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&save_lazy.stderr)
    );

    let load_lazy = run_bin(
        &[
            "--snapshot-in",
            lazy_snap.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            lazy_rcpt_path.to_str().unwrap(),
            "--snapshot-out",
            lazy_chained.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_lazy.status.code(), Some(0));
    let lazy_rcpt = ReceiptV1::from_file(&lazy_rcpt_path).unwrap();
    assert_eq!(lazy_rcpt.verdict, Verdict::TaintedVerified);
    assert!(lazy_rcpt
        .taint_reasons
        .contains(&VerificationTaint::SnapshotLoadedBase));
    assert!(lazy_rcpt
        .taint_reasons
        .contains(&VerificationTaint::LazyProofsPartial));

    let lazy_chained_loaded = load_snapshot_file(&lazy_chained, 1).unwrap();
    assert_ne!(
        lazy_chained_loaded.meta.flags & SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
        0
    );
    assert!(
        lazy_chained_loaded.lazy_meta.is_some(),
        "FLKSNAP v2 lazy snapshot must preserve lazy_meta across chaining"
    );
    assert_eq!(
        &fs::read(&lazy_snap).unwrap()[0..8],
        SNAPSHOT_MAGIC_V2,
        "CLI --snapshot-out should emit FLKSNAP\\x02"
    );

    // Modern FLKSNAP v2 lazy snapshot unlocks `--serve-kproof` while preserving taint.
    let v2_lazy_daemon = run_bin(
        &[
            "--snapshot-in",
            lazy_snap.to_str().unwrap(),
            "--serve-kproof",
        ],
        &[],
        Some(b"{\"cmd\":\"shutdown\"}\n"),
    );
    assert_eq!(
        v2_lazy_daemon.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&v2_lazy_daemon.stderr)
    );

    // Legacy FLKSNAP v1 lazy snapshot (without `SEC_LAZY_META`) MUST remain rejected in
    // `--serve-kproof` and `--kproof`, even after `--snapshot-in -> --snapshot-out` chaining!
    let legacy_v1_lazy = dir.path().join("legacy_v1_lazy.flksnap");
    let legacy_v1_chained = dir.path().join("legacy_v1_chained.flksnap");
    save_snapshot_file(
        &legacy_v1_lazy,
        &lazy_chained_loaded.arena,
        &SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["CleanMod".to_string()],
            provenance: &[],
            threads: 1,
        },
    )
    .unwrap();
    let chain_legacy = run_bin(
        &[
            "--snapshot-in",
            legacy_v1_lazy.to_str().unwrap(),
            "--strict-arena",
            "--snapshot-out",
            legacy_v1_chained.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(chain_legacy.status.code(), Some(0));

    for snap_path in [&legacy_v1_lazy, &legacy_v1_chained] {
        let lazy_daemon = run_bin(
            &[
                "--snapshot-in",
                snap_path.to_str().unwrap(),
                "--serve-kproof",
            ],
            &[],
            Some(b""),
        );
        assert_eq!(lazy_daemon.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&lazy_daemon.stderr)
                .contains("SNAPSHOT_LAZY_UNSUPPORTED_IN_DAEMON"),
            "stderr={}",
            String::from_utf8_lossy(&lazy_daemon.stderr)
        );

        let dummy_kp = dir.write_file("dummy.kproof", b"");
        let lazy_kproof = run_bin(
            &[
                "--snapshot-in",
                snap_path.to_str().unwrap(),
                "--kproof",
                dummy_kp.to_str().unwrap(),
            ],
            &[],
            None,
        );
        assert_eq!(lazy_kproof.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&lazy_kproof.stderr)
                .contains("SNAPSHOT_LAZY_UNSUPPORTED_WITH_KPROOF"),
            "stderr={}",
            String::from_utf8_lossy(&lazy_kproof.stderr)
        );
    }
}

#[test]
fn e2e_ind104_verify_builtins_rejects_forged_eq_rec_and_accepts_canonical() {
    const FORGED_EQ_REC_NDJSON: &[u8] = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"Eq"}}
{"in":2,"str":{"pre":1,"str":"rec"}}
{"ie":0,"sort":0}
{"axiom":{"name":2,"levelParams":[],"type":0,"isUnsafe":false}}
"#;

    let dir = TempDir::new("e2e-ind104-eq-rec");
    let forged_path = dir.write_file("forged_eq_rec.ndjson", FORGED_EQ_REC_NDJSON);

    // Without --verify-builtins, an arbitrary `axiom Eq.rec : Prop` typechecks.
    let without_pin = run_bin(
        &["--strict-arena", forged_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(
        without_pin.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&without_pin.stderr)
    );

    // With --verify-builtins, forged `Eq.rec` MUST be rejected with BUILTIN_PIN_VIOLATION.
    let with_pin = run_bin(
        &[
            "--strict-arena",
            "--verify-builtins",
            forged_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        with_pin.status.code(),
        Some(1),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&with_pin.stdout),
        String::from_utf8_lossy(&with_pin.stderr)
    );
    assert!(
        String::from_utf8_lossy(&with_pin.stderr).contains("BUILTIN_PIN_VIOLATION"),
        "stderr={}",
        String::from_utf8_lossy(&with_pin.stderr)
    );
}

#[test]
fn e2e_ind201_snapshot_security_and_five_cli_defects() {
    use sieve::arena::intern::GlobalArena;
    use sieve::kernel::CheckPolicy;
    use sieve::receipt::{sha256_hex, ReceiptV1, Verdict, VerificationTaint};
    use sieve::snapshot::{load_snapshot_file, save_snapshot_file, SnapshotSaveOptions};

    fn encode_var_u64(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    // Build an `.olean` containing `theorem <thm_name> : ∀ (p : Prop), p → p := λ p h => h`.
    fn build_theorem_olean(thm_name: &str) -> Vec<u8> {
        let mut b = OleanBuilder::new();
        let imports = b.array(&[]);
        let name = b.name(thm_name.split('.'));
        let n_p = b.name(["p"]);
        let n_h = b.name(["h"]);
        let prop = b.ctor(3, &[1], &[0; 8]); // Sort(Level.zero=1)
        let bvar0 = b.ctor(0, &[1], &[0; 8]); // BVar(0) -> nat 0 = scalar 1
        let bvar1 = b.ctor(0, &[3], &[0; 8]); // BVar(1) -> nat 1 = scalar 3
                                              // Expr.forallE (tag 7): [binderName, binderType, body], scalar binderInfo=0
        let imp = b.ctor(7, &[n_h, bvar0, bvar1], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let ty = b.ctor(7, &[n_p, prop, imp], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
        // Expr.lam (tag 6): [binderName, binderType, body], scalar binderInfo=0
        let lam_inner = b.ctor(6, &[n_h, bvar0, bvar0], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let val_expr = b.ctor(6, &[n_p, prop, lam_inner], &[0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let common = b.ctor(0, &[name, 1, ty], &[]);
        let all_list = b.ctor(1, &[name, 1], &[]);
        let thm_val = b.ctor(0, &[common, val_expr, all_list], &[]);
        let wrapper = b.ctor(2, &[thm_val], &[]);
        let names = b.array(&[name]);
        let constants = b.array(&[wrapper]);
        let empty = b.array(&[]);
        let root = b.ctor(0, &[imports, names, constants, empty, empty], &[1]);
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }

    // Build a KPRF\x01 file containing `theorem <thm_name> : ∀ (p : Prop), p → p` with either
    // direct `λ p h => h` or `λ p h => let x : p := h; x` (different proof body -> extra_theorems).
    fn build_kproof_theorem(mod_name: &str, thm_name: &str, use_let_proof: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KPRF\x01");
        // Names: 0=Anon, 1=mod_name, 2=thm_name, 3="p", 4="h", 5="x"
        encode_var_u64(&mut out, 6);
        for s in [mod_name, thm_name, "p", "h", "x"] {
            out.push(1);
            encode_var_u64(&mut out, 0);
            encode_var_u64(&mut out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        // Levels: 0=Zero
        encode_var_u64(&mut out, 1);
        // Exprs:
        // 0: Sort(0)
        // 1: BVar(0)
        // 2: BVar(1)
        // 3: ForallE("h", #0, #1)
        // 4: ForallE("p", Sort 0, e3)
        // If !use_let_proof:
        //   5: Lam("h", #0, #0)
        //   6: Lam("p", Sort 0, e5)
        // If use_let_proof:
        //   5: LetE("x", #0, #0, #0, non_dep=false)
        //   6: Lam("h", #0, e5)
        //   7: Lam("p", Sort 0, e6)
        encode_var_u64(&mut out, if use_let_proof { 8 } else { 7 });
        out.push(1);
        encode_var_u64(&mut out, 0); // e0: Sort(0)
        out.push(0);
        encode_var_u64(&mut out, 0); // e1: BVar(0)
        out.push(0);
        encode_var_u64(&mut out, 1); // e2: BVar(1)
        out.push(5); // e3: ForallE
        encode_var_u64(&mut out, 4);
        encode_var_u64(&mut out, 1);
        encode_var_u64(&mut out, 2);
        out.push(0);
        out.push(5); // e4: ForallE
        encode_var_u64(&mut out, 3);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, 3);
        out.push(0);
        let val_idx = if use_let_proof {
            out.push(6); // e5: LetE("x", #1 (p), #0 (h), #0 (x), false)
            encode_var_u64(&mut out, 5);
            encode_var_u64(&mut out, 2);
            encode_var_u64(&mut out, 1);
            encode_var_u64(&mut out, 1);
            out.push(0);
            out.push(4); // e6: Lam("h", #0, e5)
            encode_var_u64(&mut out, 4);
            encode_var_u64(&mut out, 1);
            encode_var_u64(&mut out, 5);
            out.push(0);
            out.push(4); // e7: Lam("p", Sort 0, e6)
            encode_var_u64(&mut out, 3);
            encode_var_u64(&mut out, 0);
            encode_var_u64(&mut out, 6);
            out.push(0);
            7u64
        } else {
            out.push(4); // e5: Lam("h", #0, #0)
            encode_var_u64(&mut out, 4);
            encode_var_u64(&mut out, 1);
            encode_var_u64(&mut out, 1);
            out.push(0);
            out.push(4); // e6: Lam("p", Sort 0, e5)
            encode_var_u64(&mut out, 3);
            encode_var_u64(&mut out, 0);
            encode_var_u64(&mut out, 5);
            out.push(0);
            6u64
        };
        // Header: module=1, extras=[]
        encode_var_u64(&mut out, 1);
        encode_var_u64(&mut out, 0);
        // Constants: 1 Theorem
        encode_var_u64(&mut out, 1);
        out.push(0); // Theorem
        encode_var_u64(&mut out, 2); // name = thm_name
        encode_var_u64(&mut out, 0); // level_params = []
        encode_var_u64(&mut out, 4); // ty = e4
        encode_var_u64(&mut out, val_idx); // val
        encode_var_u64(&mut out, 1); // all = [thm_name]
        encode_var_u64(&mut out, 2);
        out
    }

    let dir = TempDir::new("e2e-ind201-cli");
    let root = dir.path().join("lib");
    fs::create_dir_all(&root).unwrap();
    let thm_olean_path = root.join("ThmMod.olean");
    fs::write(&thm_olean_path, build_theorem_olean("BaseThm")).unwrap();

    // --- Defect 1: Legacy v1 `--lazy-proofs` snapshot fails closed on axiom audit & withholds
    //     targets, while modern FLKSNAP v2 lazy snapshots accurately audit without misreporting
    //     demoted theorems as axioms ---
    let lazy_snap = dir.path().join("lazy_thm.flksnap");
    let save_lazy = run_bin(
        &[
            "--olean",
            "ThmMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--lazy-proofs",
            "--snapshot-out",
            lazy_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(
        save_lazy.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&save_lazy.stderr)
    );
    // Modern v2 lazy snapshot accurately audits clean `BaseThm` with `--allowed-axioms ""` (0 axioms!).
    let v2_lazy_audit = run_bin(
        &[
            "--snapshot-in",
            lazy_snap.to_str().unwrap(),
            "--strict-arena",
            "--allowed-axioms",
            "",
        ],
        &[],
        None,
    );
    assert_eq!(
        v2_lazy_audit.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&v2_lazy_audit.stderr)
    );
    let lazy_rcpt_path = dir.path().join("lazy_thm_rcpt.json");
    let load_lazy_rcpt = run_bin(
        &[
            "--snapshot-in",
            lazy_snap.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            lazy_rcpt_path.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_lazy_rcpt.status.code(), Some(0));
    let lazy_rcpt = ReceiptV1::from_file(&lazy_rcpt_path).unwrap();
    assert_eq!(lazy_rcpt.verdict, Verdict::TaintedVerified);
    assert!(
        lazy_rcpt.axioms.is_empty(),
        "demoted clean theorem must NOT be misreported as an axiom: {:?}",
        lazy_rcpt.axioms
    );
    assert!(lazy_rcpt
        .taint_reasons
        .contains(&VerificationTaint::LazyProofsPartial));
    assert!(lazy_rcpt
        .taint_reasons
        .contains(&VerificationTaint::SnapshotLoadedBase));

    // Legacy v1 lazy snapshot (without `SEC_LAZY_META`) MUST STILL reject `--allowed-axioms`
    // and withhold targets in `--receipt-out`.
    let loaded_v2_lazy = load_snapshot_file(&lazy_snap, 1).unwrap();
    let legacy_v1_lazy_thm = dir.path().join("legacy_v1_lazy_thm.flksnap");
    save_snapshot_file(
        &legacy_v1_lazy_thm,
        &loaded_v2_lazy.arena,
        &SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: sieve::snapshot::SNAPSHOT_FLAG_LAZY_ELIDED_PROOFS,
            modules: &["ThmMod".to_string()],
            provenance: &[],
            threads: 1,
        },
    )
    .unwrap();
    let legacy_lazy_audit = run_bin(
        &[
            "--snapshot-in",
            legacy_v1_lazy_thm.to_str().unwrap(),
            "--strict-arena",
            "--allowed-axioms",
            "",
        ],
        &[],
        None,
    );
    assert_eq!(legacy_lazy_audit.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&legacy_lazy_audit.stderr)
            .contains("SNAPSHOT_LAZY_UNSUPPORTED_WITH_AXIOM_AUDIT"),
        "stderr={}",
        String::from_utf8_lossy(&legacy_lazy_audit.stderr)
    );
    let legacy_lazy_rcpt_path = dir.path().join("legacy_lazy_thm_rcpt.json");
    let load_legacy_lazy_rcpt = run_bin(
        &[
            "--snapshot-in",
            legacy_v1_lazy_thm.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            legacy_lazy_rcpt_path.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_legacy_lazy_rcpt.status.code(), Some(0));
    let legacy_lazy_rcpt = ReceiptV1::from_file(&legacy_lazy_rcpt_path).unwrap();
    assert_eq!(legacy_lazy_rcpt.verdict, Verdict::TaintedVerified);
    assert!(
        legacy_lazy_rcpt.targets.is_empty(),
        "legacy v1 lazy snapshot receipt must withhold unaudited targets: {:?}",
        legacy_lazy_rcpt.targets
    );

    // Lazy snapshot with genuine `sorryAx` + custom axiom MUST retain both axioms & taints
    // (never silently dropping real axioms/sorry when reloading a lazy snapshot).
    write_olean(&root, "SorryMod", &[], "sorryAx");
    write_olean(&root, "CustomAxMod", &["SorryMod"], "CustomAx");
    let lazy_sorry_snap = dir.path().join("lazy_sorry.flksnap");
    let save_lazy_sorry = run_bin(
        &[
            "--olean",
            "CustomAxMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--lazy-proofs",
            "--snapshot-out",
            lazy_sorry_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(save_lazy_sorry.status.code(), Some(0));
    let lazy_sorry_rcpt_path = dir.path().join("lazy_sorry_rcpt.json");
    let load_lazy_sorry = run_bin(
        &[
            "--snapshot-in",
            lazy_sorry_snap.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            lazy_sorry_rcpt_path.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_lazy_sorry.status.code(), Some(0));
    let lazy_sorry_rcpt = ReceiptV1::from_file(&lazy_sorry_rcpt_path).unwrap();
    assert_eq!(lazy_sorry_rcpt.verdict, Verdict::TaintedVerified);
    assert!(
        lazy_sorry_rcpt.axioms.contains(&"sorryAx".to_string()),
        "lazy snapshot receipt must retain genuine sorryAx: {:?}",
        lazy_sorry_rcpt.axioms
    );
    assert!(
        lazy_sorry_rcpt.axioms.contains(&"CustomAx".to_string()),
        "lazy snapshot receipt must retain genuine custom axiom: {:?}",
        lazy_sorry_rcpt.axioms
    );
    assert!(lazy_sorry_rcpt
        .taint_reasons
        .contains(&VerificationTaint::SorryAxiomsPresent));
    assert!(lazy_sorry_rcpt
        .taint_reasons
        .contains(&VerificationTaint::PermittedExtraAxioms));

    // --- Defect 2 & Defect 5: `--snapshot-in` populates `receipt.inputs` & `--snapshot-in X --snapshot-out X` preserves X ---
    let base_snap = dir.path().join("base.flksnap");
    let save_base = run_bin(
        &[
            "--olean",
            "ThmMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--snapshot-out",
            base_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(save_base.status.code(), Some(0));
    let base_snap_bytes = fs::read(&base_snap).unwrap();

    let base_rcpt_path = dir.path().join("base_rcpt.json");
    let load_base = run_bin(
        &[
            "--snapshot-in",
            base_snap.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            base_rcpt_path.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(load_base.status.code(), Some(0));
    let base_rcpt = ReceiptV1::from_file(&base_rcpt_path).unwrap();
    assert!(
        base_rcpt.inputs.iter().any(|inp| {
            inp.kind == "flksnap"
                && inp.bytes == base_snap_bytes.len() as u64
                && inp.sha256 == sha256_hex(&base_snap_bytes)
        }),
        "receipt.inputs must record the loaded .flksnap file: {:?}",
        base_rcpt.inputs
    );
    assert!(
        base_rcpt.inputs.iter().any(|inp| inp.kind == "olean"),
        "receipt.inputs must also include snapshot provenance entries: {:?}",
        base_rcpt.inputs
    );

    // Defect 5: `--snapshot-in X --snapshot-out X` must fail with exit 2 WITHOUT deleting X!
    let same_path_out = run_bin(
        &[
            "--snapshot-in",
            base_snap.to_str().unwrap(),
            "--snapshot-out",
            base_snap.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(same_path_out.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&same_path_out.stderr).contains("cannot refer to the same file"),
        "stderr={}",
        String::from_utf8_lossy(&same_path_out.stderr)
    );
    assert_eq!(
        fs::read(&base_snap).expect("input snapshot must NOT be deleted"),
        base_snap_bytes
    );

    // --- Defect 3: `--snapshot-in`/`--lazy-proofs` + `--kproof` + `--snapshot-out` preserves provenance & extra_theorems ---
    let kp_root = dir.path().join("kproofs");
    let other_root = dir.path().join("other_root");
    fs::create_dir_all(&kp_root).unwrap();
    fs::create_dir_all(&other_root).unwrap();
    let delta_kp = kp_root.join("reexport_diff_proof.kproof");
    fs::write(&delta_kp, build_kproof_theorem("DeltaMod", "BaseThm", true)).unwrap();

    // Also verify `--olean --lazy-proofs --kproof --snapshot-out` preserves provenance & extra_theorems.
    let lazy_merged_snap = dir.path().join("lazy_merged.flksnap");
    let lazy_merge_out = run_bin(
        &[
            "--olean",
            "ThmMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--lazy-proofs",
            "--kproof",
            delta_kp.to_str().unwrap(),
            "--strict-arena",
            "--snapshot-out",
            lazy_merged_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(
        lazy_merge_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&lazy_merge_out.stderr)
    );
    let lazy_merged_loaded = load_snapshot_file(&lazy_merged_snap, 1).unwrap();
    assert_eq!(
        lazy_merged_loaded.arena.extra_theorems.len(),
        1,
        "extra_theorems from --lazy-proofs + --kproof must be preserved in --snapshot-out"
    );
    assert!(
        lazy_merged_loaded
            .meta
            .provenance
            .iter()
            .any(|p| p.ext == "olean")
            && lazy_merged_loaded
                .meta
                .provenance
                .iter()
                .any(|p| p.ext == "kproof"),
        "lazy merged snapshot provenance must retain both .olean and .kproof entries: {:?}",
        lazy_merged_loaded.meta.provenance
    );

    let merged_snap = dir.path().join("merged.flksnap");
    let merge_out = run_bin(
        &[
            "--snapshot-in",
            base_snap.to_str().unwrap(),
            "--kproof",
            delta_kp.to_str().unwrap(),
            "--strict-arena",
            "--snapshot-out",
            merged_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(
        merge_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    let merged_loaded = load_snapshot_file(&merged_snap, 1).unwrap();
    assert_eq!(
        merged_loaded.arena.extra_theorems.len(),
        1,
        "extra_theorems from overlaid .kproof must be preserved in --snapshot-out"
    );
    assert!(
        merged_loaded
            .meta
            .provenance
            .iter()
            .any(|p| p.ext == "olean")
            && merged_loaded
                .meta
                .provenance
                .iter()
                .any(|p| p.ext == "kproof"),
        "merged snapshot provenance must retain both .olean and .kproof entries: {:?}",
        merged_loaded.meta.provenance
    );
    // `--verify-snapshot-inputs` MUST fail closed on `.kproof` provenance without `--kproof-root`
    // or when `--kproof-root` does not contain the recorded `.kproof` path.
    let verify_no_root = run_bin(
        &[
            "--snapshot-in",
            merged_snap.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
        ],
        &[],
        None,
    );
    assert_eq!(verify_no_root.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&verify_no_root.stderr).contains("SNAPSHOT_INPUT_UNCONFINED"),
        "stderr={}",
        String::from_utf8_lossy(&verify_no_root.stderr)
    );
    let verify_wrong_root = run_bin(
        &[
            "--snapshot-in",
            merged_snap.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
            "--kproof-root",
            other_root.to_str().unwrap(),
            "--strict-arena",
        ],
        &[],
        None,
    );
    assert_eq!(verify_wrong_root.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&verify_wrong_root.stderr).contains("SNAPSHOT_INPUT_UNCONFINED"),
        "stderr={}",
        String::from_utf8_lossy(&verify_wrong_root.stderr)
    );
    // With confined `--kproof-root`, intact `.olean` + `.kproof` verifies cleanly, then drift is caught without echoing SHA-256!
    let verify_ok = run_bin(
        &[
            "--snapshot-in",
            merged_snap.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
            "--kproof-root",
            kp_root.to_str().unwrap(),
            "--strict-arena",
        ],
        &[],
        None,
    );
    assert_eq!(
        verify_ok.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&verify_ok.stderr)
    );
    let drifted_bytes = b"drifted-kproof";
    fs::write(&delta_kp, drifted_bytes).unwrap();
    let verify_drift = run_bin(
        &[
            "--snapshot-in",
            merged_snap.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--lean-path",
            root.to_str().unwrap(),
            "--kproof-root",
            kp_root.to_str().unwrap(),
            "--strict-arena",
        ],
        &[],
        None,
    );
    assert_eq!(verify_drift.status.code(), Some(1));
    let drift_stderr = String::from_utf8_lossy(&verify_drift.stderr);
    assert!(
        drift_stderr.contains("SNAPSHOT_INPUT_DRIFT"),
        "stderr={drift_stderr}"
    );
    assert!(
        !drift_stderr.contains(&sha256_hex(drifted_bytes)),
        "drift error must not echo actual file SHA-256: {drift_stderr}"
    );

    // --- Defect 4: `--serve-kproof --snapshot-in` honors SNAPSHOT_FLAG_PUBLIC_ONLY & OleanLibrary policy taint ---
    let pub_snap = dir.path().join("pub.flksnap");
    let save_pub = run_bin(
        &[
            "--olean",
            "ThmMod",
            "--lean-path",
            root.to_str().unwrap(),
            "--allow-unsafe",
            "--public-only",
            "--snapshot-out",
            pub_snap.to_str().unwrap(),
            "-j",
            "1",
        ],
        &[],
        None,
    );
    assert_eq!(save_pub.status.code(), Some(0));
    let leaf_kp = dir.write_file(
        "leaf.kproof",
        &build_kproof_theorem("LeafMod", "LeafThm", false),
    );
    let req = format!(
        "{{\"cmd\":\"check\",\"id\":\"t1\",\"kproof\":\"{}\"}}\n{{\"cmd\":\"shutdown\"}}\n",
        leaf_kp.to_str().unwrap().replace('\\', "\\\\")
    );
    let daemon_out = run_bin(
        &[
            "--serve-kproof",
            "--snapshot-in",
            pub_snap.to_str().unwrap(),
            "--allow-unsafe",
            "-j",
            "1",
        ],
        &[],
        Some(req.as_bytes()),
    );
    assert_eq!(
        daemon_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&daemon_out.stderr)
    );
    let first_line = std::str::from_utf8(&daemon_out.stdout)
        .unwrap()
        .lines()
        .next()
        .expect("daemon check response");
    let resp = JsonParser::parse(first_line).unwrap();
    assert_eq!(resp.get("ok").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(resp.get("tainted").and_then(JsonVal::as_bool), Some(true));
    let taints: Vec<&str> = resp
        .get("taint_reasons")
        .and_then(JsonVal::as_array)
        .expect("taint_reasons array")
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(
        taints.contains(&"public_only_skipped_private"),
        "daemon must honor SNAPSHOT_FLAG_PUBLIC_ONLY: {taints:?}"
    );
    assert!(
        taints.contains(&"snapshot_loaded_base"),
        "daemon must surface snapshot_loaded_base taint: {taints:?}"
    );
    assert!(
        taints.contains(&"olean_library_unsafe_skipped"),
        "daemon under OleanLibrary policy must surface olean_library_unsafe_skipped taint even when unsafe_skipped == 0: {taints:?}"
    );

    // --- Empty provenance fail-closed under `--verify-snapshot-inputs` ---
    let empty_prov_snap = dir.path().join("empty_prov.flksnap");
    let empty_arena = GlobalArena::new_uninterned();
    save_snapshot_file(
        &empty_prov_snap,
        &empty_arena,
        &SnapshotSaveOptions {
            policy: CheckPolicy::StrictArena,
            flags: 0,
            modules: &[],
            provenance: &[],
            threads: 1,
        },
    )
    .unwrap();
    let empty_prov_out = run_bin(
        &[
            "--snapshot-in",
            empty_prov_snap.to_str().unwrap(),
            "--verify-snapshot-inputs",
            "--strict-arena",
        ],
        &[],
        None,
    );
    assert_eq!(empty_prov_out.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&empty_prov_out.stderr).contains("SNAPSHOT_PROVENANCE_EMPTY"),
        "stderr={}",
        String::from_utf8_lossy(&empty_prov_out.stderr)
    );
}

#[test]
fn e2e_issue388_flksnap_v2_lazy_to_serve_kproof_and_kproof_soundness() {
    use sieve::kernel::decl::CheckConfig;
    use sieve::kernel::{CheckPolicy, V2Session};
    use sieve::snapshot::{load_snapshot_file, SNAPSHOT_MAGIC_V2};
    use sieve::types::{Decl, ExprId, KernelOutcome, NameId};

    fn encode_var_u64(buf: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            buf.push(b);
            if v == 0 {
                break;
            }
        }
    }

    // Build an `.olean` with:
    //   - `axiom P : Prop`
    //   - `axiom HiddenAx : P`
    //   - `theorem TaintedThm : P := HiddenAx`
    //   - `theorem CleanThm : ∀ (x : P), P := fun h => h`
    fn build_base_olean() -> Vec<u8> {
        let mut b = OleanBuilder::new();
        let imports = b.array(&[]);
        let n_p = b.name(["P"]);
        let n_h = b.name(["HiddenAx"]);
        let n_t = b.name(["TaintedThm"]);
        let n_c = b.name(["CleanThm"]);
        let n_x = b.name(["x"]);

        let e_prop = b.ctor(3, &[1], &[0; 8]); // Sort(Level.zero=1)
        let e_p = b.ctor(4, &[n_p, 1], &[0; 8]); // Const(P, [])
        let e_h = b.ctor(4, &[n_h, 1], &[0; 8]); // Const(HiddenAx, [])
        let e_b0 = b.ctor(0, &[1], &[0; 8]); // BVar(0)
        let e_p_to_p = b.ctor(7, &[n_x, e_p, e_p], &[0; 9]);
        let e_id_p = b.ctor(6, &[n_x, e_p, e_b0], &[0; 9]);

        let cv_p = b.ctor(0, &[n_p, 1, e_prop], &[]);
        let ax_p = b.ctor(0, &[cv_p], &[0u8]);
        let c_p = b.ctor(0, &[ax_p], &[]);

        let cv_h = b.ctor(0, &[n_h, 1, e_p], &[]);
        let ax_h = b.ctor(0, &[cv_h], &[0u8]);
        let c_h = b.ctor(0, &[ax_h], &[]);

        let all_t = b.ctor(1, &[n_t, 1], &[]);
        let cv_t = b.ctor(0, &[n_t, 1, e_p], &[]);
        let tv_t = b.ctor(0, &[cv_t, e_h, all_t], &[]);
        let c_t = b.ctor(2, &[tv_t], &[]);

        let all_c = b.ctor(1, &[n_c, 1], &[]);
        let cv_c = b.ctor(0, &[n_c, 1, e_p_to_p], &[]);
        let tv_c = b.ctor(0, &[cv_c, e_id_p, all_c], &[]);
        let c_c = b.ctor(2, &[tv_c], &[]);

        let names_arr = b.array(&[n_p, n_h, n_t, n_c]);
        let consts_arr = b.array(&[c_p, c_h, c_t, c_c]);
        let empty_arr = b.array(&[]);
        let root = b.ctor(
            0,
            &[imports, names_arr, consts_arr, empty_arr, empty_arr],
            &[1],
        );
        b.0[88..96].copy_from_slice(&root.to_le_bytes());
        b.0
    }

    // Build a KPRF\x01 file containing `theorem <thm_name> : P := <ref_name>`.
    fn build_user_kproof(mod_name: &str, thm_name: &str, ref_name: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KPRF\x01");
        // Names: 0=Anon (implicit), 1=mod_name, 2=thm_name, 3="P", 4=ref_name
        encode_var_u64(&mut out, 5);
        for s in [mod_name, thm_name, "P", ref_name] {
            out.push(1);
            encode_var_u64(&mut out, 0);
            encode_var_u64(&mut out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        // Levels: 0=Zero (implicit)
        encode_var_u64(&mut out, 1);
        // Exprs: 0=Const(P, []), 1=Const(ref_name, [])
        encode_var_u64(&mut out, 2);
        out.push(2);
        encode_var_u64(&mut out, 3);
        encode_var_u64(&mut out, 0);
        out.push(2);
        encode_var_u64(&mut out, 4);
        encode_var_u64(&mut out, 0);
        // Header: module=1, extras=[]
        encode_var_u64(&mut out, 1);
        encode_var_u64(&mut out, 0);
        // Constants: 1 Theorem
        encode_var_u64(&mut out, 1);
        out.push(0); // Theorem
        encode_var_u64(&mut out, 2);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, 0); // ty = P
        encode_var_u64(&mut out, 1); // val = Const(ref_name)
        encode_var_u64(&mut out, 1);
        encode_var_u64(&mut out, 2);
        out
    }

    let dir = TempDir::new("e2e-issue388-v2-lazy-daemon");
    let root = dir.path().join("lib");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("LazyBase.olean"), build_base_olean()).unwrap();

    // 1. Save a `--lazy-proofs` snapshot -> MUST emit FLKSNAP\x02 with populated `lazy_meta`.
    let lazy_v2_snap = dir.path().join("lazy_base_v2.flksnap");
    let save_out = run_bin(
        &[
            "--olean",
            "LazyBase",
            "--lean-path",
            root.to_str().unwrap(),
            "--strict-arena",
            "--lazy-proofs",
            "--snapshot-out",
            lazy_v2_snap.to_str().unwrap(),
            "-j",
            "2",
        ],
        &[],
        None,
    );
    assert_eq!(
        save_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&save_out.stderr)
    );
    assert_eq!(&fs::read(&lazy_v2_snap).unwrap()[0..8], SNAPSHOT_MAGIC_V2);
    let loaded_v2 = load_snapshot_file(&lazy_v2_snap, 2).unwrap();
    let lm = loaded_v2
        .lazy_meta
        .as_ref()
        .expect("v2 lazy snapshot must contain SnapshotLazyMeta");
    assert_eq!(
        lm.demoted_theorem_slots.len(),
        2,
        "both TaintedThm and CleanThm must be recorded as demoted: {:?}",
        lm.demoted_theorem_slots
    );
    assert!(
        !lm.elided_proof_deps.is_empty() && !lm.stripped_val_deps.is_empty(),
        "elided & stripped deps must be persisted: {lm:?}"
    );

    // 2. `--serve-kproof --snapshot-in lazy_base_v2.flksnap`:
    //    - Request 1: `UserThm` referencing `TaintedThm` (whose stripped proof used `HiddenAx`)
    //      MUST succeed AND report `HiddenAx` (NOT `TaintedThm`) in `used_axioms` + lazy/snapshot taints!
    //    - Request 2: Same `.kproof` with `allowed_axioms: []` MUST be rejected (`DISALLOWED_AXIOM`)!
    //    - Request 3: `UserClean` referencing `CleanThm` with `allowed_axioms: ["P"]` MUST pass
    //      (demoted `CleanThm` is NOT misreported as an axiom!).
    let tainted_kp = dir.write_file(
        "user_tainted.kproof",
        &build_user_kproof("UserMod1", "UserTainted", "TaintedThm"),
    );
    // Build a theorem `UserClean : ∀ _ : P, P := CleanThm` to prove demoted `CleanThm` passes
    // under `allowed_axioms: ["P"]` and is NOT misreported as an axiom.
    let build_clean_user_kproof = || -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KPRF\x01");
        // Names: 0=Anon, 1="UserMod2", 2="UserClean", 3="P", 4="CleanThm"
        encode_var_u64(&mut out, 5);
        for s in ["UserMod2", "UserClean", "P", "CleanThm"] {
            out.push(1);
            encode_var_u64(&mut out, 0);
            encode_var_u64(&mut out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        // Levels: 0=Zero (implicit)
        encode_var_u64(&mut out, 1);
        // Exprs: 0=Const(P, []), 1=ForallE(_, P, P, 0), 2=Const(CleanThm, [])
        encode_var_u64(&mut out, 3);
        out.push(2);
        encode_var_u64(&mut out, 3);
        encode_var_u64(&mut out, 0);
        out.push(5);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, 0);
        out.push(0);
        out.push(2);
        encode_var_u64(&mut out, 4);
        encode_var_u64(&mut out, 0);
        // Header: module=1, extras=[]
        encode_var_u64(&mut out, 1);
        encode_var_u64(&mut out, 0);
        // Constants: 1 Theorem UserClean : P -> P := CleanThm
        encode_var_u64(&mut out, 1);
        out.push(0);
        encode_var_u64(&mut out, 2);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, 1); // ty = P -> P
        encode_var_u64(&mut out, 2); // val = Const(CleanThm)
        encode_var_u64(&mut out, 1);
        encode_var_u64(&mut out, 2);
        out
    };
    let clean_kp = dir.write_file("user_clean.kproof", &build_clean_user_kproof());
    let kp_escaped = tainted_kp.to_str().unwrap().replace('\\', "\\\\");
    let clean_escaped = clean_kp.to_str().unwrap().replace('\\', "\\\\");
    let stdin_reqs = format!(
        "{{\"cmd\":\"check\",\"id\":\"r1\",\"kproof\":\"{kp_escaped}\"}}\n\
         {{\"cmd\":\"check\",\"id\":\"r2\",\"kproof\":\"{kp_escaped}\",\"allowed_axioms\":[\"P\"]}}\n\
         {{\"cmd\":\"check\",\"id\":\"r3\",\"kproof\":\"{kp_escaped}\",\"allowed_axioms\":[\"P\",\"HiddenAx\"]}}\n\
         {{\"cmd\":\"check\",\"id\":\"r4\",\"kproof\":\"{clean_escaped}\",\"allowed_axioms\":[\"P\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let daemon_out = run_bin(
        &[
            "--serve-kproof",
            "--snapshot-in",
            lazy_v2_snap.to_str().unwrap(),
            "--strict-arena",
            "-j",
            "2",
        ],
        &[],
        Some(stdin_reqs.as_bytes()),
    );
    assert_eq!(
        daemon_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&daemon_out.stderr)
    );
    let lines: Vec<&str> = std::str::from_utf8(&daemon_out.stdout)
        .unwrap()
        .lines()
        .collect();
    assert!(lines.len() >= 3, "stdout={lines:?}");

    let r1 = JsonParser::parse(lines[0]).unwrap();
    assert_eq!(
        r1.get("ok").and_then(JsonVal::as_bool),
        Some(true),
        "{r1:?}"
    );
    let r1_axioms: Vec<&str> = r1
        .get("used_axioms")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(
        r1_axioms.contains(&"HiddenAx"),
        "daemon must transitively discover HiddenAx through stripped TaintedThm proof: {r1_axioms:?}"
    );
    assert!(
        !r1_axioms.contains(&"TaintedThm"),
        "demoted TaintedThm must NOT be misreported as an axiom: {r1_axioms:?}"
    );
    let r1_taints: Vec<&str> = r1
        .get("taint_reasons")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(r1_taints.contains(&"lazy_proofs_partial"), "{r1_taints:?}");
    assert!(r1_taints.contains(&"snapshot_loaded_base"), "{r1_taints:?}");

    let r2 = JsonParser::parse(lines[1]).unwrap();
    assert_eq!(
        r2.get("ok").and_then(JsonVal::as_bool),
        Some(false),
        "r2 must reject HiddenAx via DISALLOWED_AXIOM: {r2:?}"
    );
    assert!(
        r2.get("error")
            .and_then(JsonVal::as_str)
            .is_some_and(|e| e.contains("DISALLOWED_AXIOM")),
        "{r2:?}"
    );

    let r3 = JsonParser::parse(lines[2]).unwrap();
    assert_eq!(
        r3.get("ok").and_then(JsonVal::as_bool),
        Some(true),
        "r3 must accept when P and HiddenAx are allowed (proving TaintedThm is not an axiom): {r3:?}"
    );

    let r4 = JsonParser::parse(lines[3]).unwrap();
    assert_eq!(
        r4.get("ok").and_then(JsonVal::as_bool),
        Some(true),
        "r4 (UserClean -> CleanThm) must pass under allowed_axioms=[P]: {r4:?}"
    );

    // 3b. Rejection receipt on `--snapshot-in lazy_v2 --kproof <corrupt> --receipt-out`:
    //     `fail_loaded_arena` must thread `loaded_lazy_tracker` so demoted theorems (`TaintedThm`,
    //     `CleanThm`) are NOT misreported as axioms in the rejection receipt!
    let corrupt_kp = dir.write_file("corrupt.kproof", b"NOT_A_VALID_KPROOF");
    let rej_receipt = dir.path().join("lazy_reject_receipt.json");
    let fail_out = run_bin(
        &[
            "--snapshot-in",
            lazy_v2_snap.to_str().unwrap(),
            "--kproof",
            corrupt_kp.to_str().unwrap(),
            "--strict-arena",
            "--receipt-out",
            rej_receipt.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(fail_out.status.code(), Some(1));
    let rej_json = JsonParser::parse(&fs::read_to_string(&rej_receipt).unwrap()).unwrap();
    let rej_axioms: Vec<&str> = rej_json
        .get("axioms")
        .and_then(JsonVal::as_array)
        .map(|arr| arr.iter().filter_map(JsonVal::as_str).collect())
        .unwrap_or_default();
    assert!(
        !rej_axioms.contains(&"TaintedThm") && !rej_axioms.contains(&"CleanThm"),
        "fail_loaded_arena rejection receipt must not misreport demoted theorems as axioms: {rej_axioms:?}"
    );

    // 3. One-shot `--snapshot-in lazy_v2 --kproof ... --allowed-axioms P` MUST also reject HiddenAx!
    let oneshot_reject = run_bin(
        &[
            "--snapshot-in",
            lazy_v2_snap.to_str().unwrap(),
            "--kproof",
            tainted_kp.to_str().unwrap(),
            "--strict-arena",
            "--allowed-axioms",
            "P",
        ],
        &[],
        None,
    );
    assert_eq!(oneshot_reject.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&oneshot_reject.stderr).contains("DISALLOWED_AXIOM"),
        "stderr={}",
        String::from_utf8_lossy(&oneshot_reject.stderr)
    );

    // 4. Cross-wave cycle detection soundness via restored `ElidedProofDepGraph`:
    //    `TaintedThm` (slot 2) has persisted elided edge `2 -> 1 (HiddenAx)`.
    //    Upgrading `HiddenAx` (slot 1) to `Decl::Theorem { val = Const(TaintedThm) }` closes
    //    cycle `1 -> 2 -> 1` and MUST be rejected by `V2Session`!
    let mut cyc_arena = loaded_v2.arena;
    let (sess_res, _) = V2Session::from_verified_snapshot_with_elided_deps(
        &cyc_arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
        &lm.elided_proof_deps,
    );
    let mut sess = sess_res.expect("restore v2 lazy session");
    let hidden_slot = cyc_arena
        .decls
        .iter()
        .position(|d| cyc_arena.format_name(d.name()) == "HiddenAx")
        .unwrap();
    let tainted_name = cyc_arena
        .decls
        .iter()
        .find(|d| cyc_arena.format_name(d.name()) == "TaintedThm")
        .unwrap()
        .name();
    let hidden_name = cyc_arena.decls[hidden_slot].name();
    let hidden_ty: ExprId = match &cyc_arena.decls[hidden_slot] {
        Decl::Axiom { ty, .. } => *ty,
        other => panic!("expected Axiom for HiddenAx, got {other:?}"),
    };
    let ref_tainted = cyc_arena.push_uninterned_const(tainted_name, &[]);
    cyc_arena.decls[hidden_slot] = Decl::Theorem {
        name: hidden_name,
        level_params: Box::new([]),
        ty: hidden_ty,
        val: ref_tainted,
        all: Box::new([hidden_name]),
    };
    let (cyc_out, _) =
        sess.check_delta_with_policy(&cyc_arena, 1, &[], &[hidden_slot], CheckPolicy::StrictArena);
    match cyc_out {
        KernelOutcome::Rejected(err) => {
            assert_eq!(
                err.code, "CYCLIC_DECL",
                "expected CYCLIC_DECL rejection across stripped proof edge, got: {err}"
            );
        }
        other => panic!(
            "upgrading HiddenAx to reference stripped TaintedThm MUST reject cycle, got {other:?}"
        ),
    }
    let _ = NameId::ANONYMOUS;
}

#[test]
fn pr551_ndjson_audit_receipt_parity_unsafe_sorry_and_post_error_decls() {
    let dir = TempDir::new("pr551_ndjson_audit");

    // 1. `--allow-unsafe` NDJSON with `unsafe axiom sorryAx`, `unsafe def MyUnsafeDef := sorryAx`,
    //    and `theorem UsesSorry : Prop := sorryAx`:
    //    - `--json` / `--receipt-out` MUST report `sorryAx` in `axioms` AND `UsesSorry` +
    //      `MyUnsafeDef` in `sorry_declarations`.
    //    - `--check-axioms-of MyUnsafeDef` MUST NOT return UNKNOWN_DECL and MUST report `sorryAx`.
    let unsafe_sorry_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"sorryAx\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"MyUnsafeDef\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"UsesSorry\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"const\":{\"name\":1,\"us\":[]}}\n",
        "{\"ie\":2,\"const\":{\"name\":2,\"us\":[]}}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":true}}\n",
        "{\"def\":{\"name\":2,\"levelParams\":[],\"type\":0,\"value\":1,\"hints\":\"opaque\",\"safety\":\"unsafe\",\"all\":[2]}}\n",
        "{\"thm\":{\"name\":3,\"levelParams\":[],\"type\":0,\"value\":2,\"all\":[3]}}\n",
    );
    let unsafe_path = dir.write_file("unsafe_sorry.ndjson", unsafe_sorry_ndjson.as_bytes());
    let receipt_path = dir.path().join("unsafe_sorry.receipt.json");
    let out1 = run_bin(
        &[
            "--allow-unsafe",
            "--json",
            "--receipt-out",
            receipt_path.to_str().unwrap(),
            unsafe_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        out1.status.code(),
        Some(1),
        "UsesSorry references skipped unsafe def so kernel rejects, stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let j1 = JsonParser::parse(std::str::from_utf8(&out1.stdout).unwrap()).unwrap();
    let r1 = j1.get("receipt").unwrap();
    let axioms1: Vec<&str> = r1
        .get("axioms")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(axioms1.contains(&"sorryAx"), "axioms1={axioms1:?}");
    let sorry1: Vec<&str> = r1
        .get("sorry_declarations")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(
        sorry1.contains(&"MyUnsafeDef") && sorry1.contains(&"UsesSorry"),
        "unsafe axiom sorryAx must taint both MyUnsafeDef and UsesSorry: {sorry1:?}"
    );

    // `--check-axioms-of MyUnsafeDef` under `--allow-unsafe` must find the skipped unsafe def.
    let unsafe_only_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"sorryAx\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"MyUnsafeDef\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"const\":{\"name\":1,\"us\":[]}}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":true}}\n",
        "{\"def\":{\"name\":2,\"levelParams\":[],\"type\":0,\"value\":1,\"hints\":\"opaque\",\"safety\":\"unsafe\",\"all\":[2]}}\n",
    );
    let unsafe_only_path = dir.write_file("unsafe_only.ndjson", unsafe_only_ndjson.as_bytes());
    let out2 = run_bin(
        &[
            "--allow-unsafe",
            "--check-axioms-of",
            "MyUnsafeDef",
            "--json",
            unsafe_only_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        out2.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let j2 = JsonParser::parse(std::str::from_utf8(&out2.stdout).unwrap()).unwrap();
    let run2 = &j2.get("runs").and_then(JsonVal::as_array).unwrap()[0];
    let used2: Vec<&str> = run2
        .get("used_axioms")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert_eq!(used2, vec!["sorryAx"]);

    // 2. Post-decline declarations under `--strict-arena` must remain visible in NDJSON
    //    `--json` / `--receipt-out` (`axioms` and `targets`), matching `GlobalArena`.
    let post_decline_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Lean\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"trustCompiler\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"LaterAx\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"LaterThm\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"const\":{\"name\":3,\"us\":[]}}\n",
        "{\"axiom\":{\"name\":2,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
        "{\"axiom\":{\"name\":3,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
        "{\"thm\":{\"name\":4,\"levelParams\":[],\"type\":0,\"value\":1,\"all\":[4]}}\n",
    );
    let pd_path = dir.write_file("post_decline.ndjson", post_decline_ndjson.as_bytes());
    let pd_receipt = dir.path().join("post_decline.receipt.json");
    let out3 = run_bin(
        &[
            "--strict-arena",
            "--json",
            "--receipt-out",
            pd_receipt.to_str().unwrap(),
            pd_path.to_str().unwrap(),
        ],
        &[],
        None,
    );
    assert_eq!(
        out3.status.code(),
        Some(2),
        "Lean.trustCompiler must decline under --strict-arena, stderr={}",
        String::from_utf8_lossy(&out3.stderr)
    );
    let j3 = JsonParser::parse(std::str::from_utf8(&out3.stdout).unwrap()).unwrap();
    let r3 = j3.get("receipt").unwrap();
    let axioms3: Vec<&str> = r3
        .get("axioms")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(JsonVal::as_str)
        .collect();
    assert!(
        axioms3.contains(&"Lean.trustCompiler") && axioms3.contains(&"LaterAx"),
        "post-decline LaterAx must appear in axioms: {axioms3:?}"
    );
    let targets3: Vec<&str> = r3
        .get("targets")
        .and_then(JsonVal::as_array)
        .unwrap()
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonVal::as_str))
        .collect();
    assert!(
        targets3.contains(&"LaterAx") && targets3.contains(&"LaterThm"),
        "post-decline targets must appear in receipt: {targets3:?}"
    );
}

#[test]
fn e2e_issue586_forged_utf8_rejected_ndjson_kproof_and_daemon() {
    use sieve::arena::intern::GlobalArena;
    use sieve::arena::names::NameRef;
    use sieve::parse::ndjson::parse_ndjson;
    use sieve::types::{BinderInfo, Decl, ExprId, ExprTag, LevelNode};

    fn encode_var_u64(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    // Exact Issue #586 NDJSON PoC: axiom-free `exploit : False` via forged
    // `inductive ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro (h : False)` + `"a"`.
    let poc_ndjson = concat!(
        "{\"meta\":{\"exporter\":{\"name\":\"lean4export\",\"version\":\"3.2.0\"},\"format\":{\"version\":\"3.2.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"u_1\"}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"il\":2,\"param\":1}\n",
        "{\"il\":3,\"param\":2}\n",
        "{\"il\":4,\"succ\":2}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"ie\":2,\"sort\":2}\n",
        "{\"ie\":3,\"sort\":3}\n",
        "{\"ie\":4,\"sort\":4}\n",
        "{\"ie\":5,\"bvar\":0}\n",
        "{\"ie\":6,\"bvar\":1}\n",
        "{\"ie\":7,\"bvar\":2}\n",
        "{\"ie\":8,\"bvar\":3}\n",
        "{\"ie\":9,\"bvar\":4}\n",
        "{\"ie\":10,\"bvar\":5}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"motive\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"t\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"a\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"False\"}}\n",
        "{\"in\":8,\"str\":{\"pre\":7,\"str\":\"rec\"}}\n",
        "{\"ie\":11,\"const\":{\"name\":7,\"us\":[]}}\n",
        "{\"ie\":12,\"forallE\":{\"name\":4,\"type\":11,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":13,\"app\":{\"fn\":6,\"arg\":5}}\n",
        "{\"ie\":14,\"forallE\":{\"name\":4,\"type\":11,\"body\":13,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":15,\"forallE\":{\"name\":3,\"type\":12,\"body\":14,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":7,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[7],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":false,\"hasEta\":false,\"hasLargeElim\":true}],\"ctors\":[],\"recs\":[{\"name\":8,\"levelParams\":[1],\"type\":15,\"all\":[7],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":0,\"rules\":[],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"List\"}}\n",
        "{\"in\":10,\"str\":{\"pre\":9,\"str\":\"nil\"}}\n",
        "{\"in\":11,\"str\":{\"pre\":9,\"str\":\"cons\"}}\n",
        "{\"in\":12,\"str\":{\"pre\":9,\"str\":\"rec\"}}\n",
        "{\"in\":13,\"str\":{\"pre\":0,\"str\":\"head\"}}\n",
        "{\"in\":14,\"str\":{\"pre\":0,\"str\":\"tail\"}}\n",
        "{\"in\":15,\"str\":{\"pre\":0,\"str\":\"tail_ih\"}}\n",
        "{\"ie\":16,\"forallE\":{\"name\":5,\"type\":4,\"body\":4,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":17,\"const\":{\"name\":9,\"us\":[2]}}\n",
        "{\"ie\":18,\"app\":{\"fn\":17,\"arg\":5}}\n",
        "{\"ie\":19,\"app\":{\"fn\":17,\"arg\":6}}\n",
        "{\"ie\":20,\"app\":{\"fn\":17,\"arg\":7}}\n",
        "{\"ie\":21,\"app\":{\"fn\":17,\"arg\":8}}\n",
        "{\"ie\":22,\"app\":{\"fn\":17,\"arg\":9}}\n",
        "{\"ie\":23,\"forallE\":{\"name\":5,\"type\":4,\"body\":18,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":24,\"forallE\":{\"name\":14,\"type\":19,\"body\":20,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":25,\"forallE\":{\"name\":13,\"type\":5,\"body\":24,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":26,\"forallE\":{\"name\":5,\"type\":4,\"body\":25,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":27,\"const\":{\"name\":10,\"us\":[2]}}\n",
        "{\"ie\":28,\"const\":{\"name\":11,\"us\":[2]}}\n",
        "{\"ie\":29,\"forallE\":{\"name\":4,\"type\":18,\"body\":3,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":30,\"app\":{\"fn\":27,\"arg\":6}}\n",
        "{\"ie\":31,\"app\":{\"fn\":5,\"arg\":30}}\n",
        "{\"ie\":32,\"app\":{\"fn\":28,\"arg\":10}}\n",
        "{\"ie\":33,\"app\":{\"fn\":32,\"arg\":7}}\n",
        "{\"ie\":34,\"app\":{\"fn\":33,\"arg\":6}}\n",
        "{\"ie\":35,\"app\":{\"fn\":9,\"arg\":34}}\n",
        "{\"ie\":36,\"app\":{\"fn\":8,\"arg\":5}}\n",
        "{\"ie\":37,\"forallE\":{\"name\":15,\"type\":36,\"body\":35,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":38,\"forallE\":{\"name\":14,\"type\":21,\"body\":37,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":39,\"forallE\":{\"name\":13,\"type\":7,\"body\":38,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":40,\"app\":{\"fn\":8,\"arg\":5}}\n",
        "{\"ie\":41,\"forallE\":{\"name\":4,\"type\":21,\"body\":40,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":42,\"forallE\":{\"name\":11,\"type\":39,\"body\":41,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":43,\"forallE\":{\"name\":10,\"type\":31,\"body\":42,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":44,\"forallE\":{\"name\":3,\"type\":29,\"body\":43,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":45,\"forallE\":{\"name\":5,\"type\":4,\"body\":44,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":46,\"lam\":{\"name\":11,\"type\":39,\"body\":6,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":47,\"lam\":{\"name\":10,\"type\":31,\"body\":46,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":48,\"lam\":{\"name\":3,\"type\":29,\"body\":47,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":49,\"lam\":{\"name\":5,\"type\":4,\"body\":48,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":50,\"const\":{\"name\":12,\"us\":[3,2]}}\n",
        "{\"ie\":51,\"app\":{\"fn\":50,\"arg\":10}}\n",
        "{\"ie\":52,\"app\":{\"fn\":51,\"arg\":9}}\n",
        "{\"ie\":53,\"app\":{\"fn\":52,\"arg\":8}}\n",
        "{\"ie\":54,\"app\":{\"fn\":53,\"arg\":7}}\n",
        "{\"ie\":55,\"app\":{\"fn\":54,\"arg\":5}}\n",
        "{\"ie\":56,\"app\":{\"fn\":7,\"arg\":6}}\n",
        "{\"ie\":57,\"app\":{\"fn\":56,\"arg\":5}}\n",
        "{\"ie\":58,\"app\":{\"fn\":57,\"arg\":55}}\n",
        "{\"ie\":59,\"lam\":{\"name\":14,\"type\":22,\"body\":58,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":60,\"lam\":{\"name\":13,\"type\":8,\"body\":59,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":61,\"lam\":{\"name\":11,\"type\":39,\"body\":60,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":62,\"lam\":{\"name\":10,\"type\":31,\"body\":61,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":63,\"lam\":{\"name\":3,\"type\":29,\"body\":62,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":64,\"lam\":{\"name\":5,\"type\":4,\"body\":63,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":9,\"levelParams\":[1],\"type\":16,\"numParams\":1,\"numIndices\":0,\"all\":[9],\"ctors\":[10,11],\"numNested\":0,\"isRec\":true,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":false,\"hasEta\":false,\"hasLargeElim\":true}],\"ctors\":[{\"name\":10,\"levelParams\":[1],\"type\":23,\"induct\":9,\"cidx\":0,\"numParams\":1,\"numFields\":0,\"isUnsafe\":false},{\"name\":11,\"levelParams\":[1],\"type\":26,\"induct\":9,\"cidx\":1,\"numParams\":1,\"numFields\":2,\"isUnsafe\":false}],\"recs\":[{\"name\":12,\"levelParams\":[2,1],\"type\":45,\"all\":[9],\"numParams\":1,\"numIndices\":0,\"numMotives\":1,\"numMinors\":2,\"rules\":[{\"ctor\":10,\"nfields\":0,\"rhs\":49},{\"ctor\":11,\"nfields\":2,\"rhs\":64}],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":16,\"str\":{\"pre\":0,\"str\":\"Array\"}}\n",
        "{\"in\":17,\"str\":{\"pre\":16,\"str\":\"mk\"}}\n",
        "{\"in\":18,\"str\":{\"pre\":16,\"str\":\"rec\"}}\n",
        "{\"in\":19,\"str\":{\"pre\":0,\"str\":\"toList\"}}\n",
        "{\"ie\":65,\"const\":{\"name\":16,\"us\":[2]}}\n",
        "{\"ie\":66,\"app\":{\"fn\":65,\"arg\":5}}\n",
        "{\"ie\":67,\"app\":{\"fn\":65,\"arg\":6}}\n",
        "{\"ie\":68,\"app\":{\"fn\":65,\"arg\":7}}\n",
        "{\"ie\":69,\"forallE\":{\"name\":19,\"type\":18,\"body\":67,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":70,\"forallE\":{\"name\":5,\"type\":4,\"body\":69,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":71,\"const\":{\"name\":17,\"us\":[2]}}\n",
        "{\"ie\":72,\"forallE\":{\"name\":4,\"type\":66,\"body\":3,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":73,\"app\":{\"fn\":71,\"arg\":7}}\n",
        "{\"ie\":74,\"app\":{\"fn\":73,\"arg\":5}}\n",
        "{\"ie\":75,\"app\":{\"fn\":6,\"arg\":74}}\n",
        "{\"ie\":76,\"forallE\":{\"name\":19,\"type\":19,\"body\":75,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":77,\"app\":{\"fn\":7,\"arg\":5}}\n",
        "{\"ie\":78,\"forallE\":{\"name\":4,\"type\":68,\"body\":77,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":79,\"forallE\":{\"name\":6,\"type\":76,\"body\":78,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":80,\"forallE\":{\"name\":3,\"type\":72,\"body\":79,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":81,\"forallE\":{\"name\":5,\"type\":4,\"body\":80,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":82,\"app\":{\"fn\":6,\"arg\":5}}\n",
        "{\"ie\":83,\"lam\":{\"name\":19,\"type\":20,\"body\":82,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":84,\"lam\":{\"name\":6,\"type\":76,\"body\":83,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":85,\"lam\":{\"name\":3,\"type\":72,\"body\":84,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":86,\"lam\":{\"name\":5,\"type\":4,\"body\":85,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":16,\"levelParams\":[1],\"type\":16,\"numParams\":1,\"numIndices\":0,\"all\":[16],\"ctors\":[17],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":true,\"hasEta\":true,\"hasLargeElim\":true}],\"ctors\":[{\"name\":17,\"levelParams\":[1],\"type\":70,\"induct\":16,\"cidx\":0,\"numParams\":1,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":18,\"levelParams\":[2,1],\"type\":81,\"all\":[16],\"numParams\":1,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":17,\"nfields\":1,\"rhs\":86}],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":20,\"str\":{\"pre\":0,\"str\":\"UInt8\"}}\n",
        "{\"in\":21,\"str\":{\"pre\":20,\"str\":\"mk\"}}\n",
        "{\"in\":22,\"str\":{\"pre\":20,\"str\":\"rec\"}}\n",
        "{\"ie\":87,\"const\":{\"name\":20,\"us\":[]}}\n",
        "{\"ie\":88,\"const\":{\"name\":21,\"us\":[]}}\n",
        "{\"ie\":89,\"forallE\":{\"name\":4,\"type\":87,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":90,\"app\":{\"fn\":5,\"arg\":88}}\n",
        "{\"ie\":91,\"app\":{\"fn\":7,\"arg\":5}}\n",
        "{\"ie\":92,\"forallE\":{\"name\":4,\"type\":87,\"body\":91,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":93,\"forallE\":{\"name\":6,\"type\":90,\"body\":92,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":94,\"forallE\":{\"name\":3,\"type\":89,\"body\":93,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":95,\"lam\":{\"name\":6,\"type\":90,\"body\":5,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":96,\"lam\":{\"name\":3,\"type\":89,\"body\":95,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":20,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[20],\"ctors\":[21],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":true,\"hasEta\":true,\"hasLargeElim\":true}],\"ctors\":[{\"name\":21,\"levelParams\":[],\"type\":87,\"induct\":20,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":22,\"levelParams\":[1],\"type\":94,\"all\":[20],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":21,\"nfields\":0,\"rhs\":96}],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":23,\"str\":{\"pre\":0,\"str\":\"ByteArray\"}}\n",
        "{\"in\":24,\"str\":{\"pre\":23,\"str\":\"mk\"}}\n",
        "{\"in\":25,\"str\":{\"pre\":23,\"str\":\"rec\"}}\n",
        "{\"in\":26,\"str\":{\"pre\":0,\"str\":\"data\"}}\n",
        "{\"ie\":97,\"const\":{\"name\":16,\"us\":[0]}}\n",
        "{\"ie\":98,\"app\":{\"fn\":97,\"arg\":87}}\n",
        "{\"ie\":99,\"const\":{\"name\":23,\"us\":[]}}\n",
        "{\"ie\":100,\"const\":{\"name\":24,\"us\":[]}}\n",
        "{\"ie\":101,\"forallE\":{\"name\":26,\"type\":98,\"body\":99,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":102,\"forallE\":{\"name\":4,\"type\":99,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":103,\"app\":{\"fn\":100,\"arg\":5}}\n",
        "{\"ie\":104,\"app\":{\"fn\":6,\"arg\":103}}\n",
        "{\"ie\":105,\"forallE\":{\"name\":26,\"type\":98,\"body\":104,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":106,\"app\":{\"fn\":7,\"arg\":5}}\n",
        "{\"ie\":107,\"forallE\":{\"name\":4,\"type\":99,\"body\":106,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":108,\"forallE\":{\"name\":6,\"type\":105,\"body\":107,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":109,\"forallE\":{\"name\":3,\"type\":102,\"body\":108,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":110,\"app\":{\"fn\":6,\"arg\":5}}\n",
        "{\"ie\":111,\"lam\":{\"name\":26,\"type\":98,\"body\":110,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":112,\"lam\":{\"name\":6,\"type\":105,\"body\":111,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":113,\"lam\":{\"name\":3,\"type\":102,\"body\":112,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":23,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[23],\"ctors\":[24],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":true,\"hasEta\":true,\"hasLargeElim\":true}],\"ctors\":[{\"name\":24,\"levelParams\":[],\"type\":101,\"induct\":23,\"cidx\":0,\"numParams\":0,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":25,\"levelParams\":[1],\"type\":109,\"all\":[23],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":24,\"nfields\":1,\"rhs\":113}],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":27,\"str\":{\"pre\":23,\"str\":\"IsValidUTF8\"}}\n",
        "{\"in\":28,\"str\":{\"pre\":27,\"str\":\"intro\"}}\n",
        "{\"in\":29,\"str\":{\"pre\":27,\"str\":\"rec\"}}\n",
        "{\"in\":30,\"str\":{\"pre\":0,\"str\":\"b\"}}\n",
        "{\"in\":31,\"str\":{\"pre\":0,\"str\":\"h\"}}\n",
        "{\"ie\":114,\"forallE\":{\"name\":30,\"type\":99,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":115,\"const\":{\"name\":27,\"us\":[]}}\n",
        "{\"ie\":116,\"app\":{\"fn\":115,\"arg\":5}}\n",
        "{\"ie\":117,\"app\":{\"fn\":115,\"arg\":6}}\n",
        "{\"ie\":118,\"forallE\":{\"name\":31,\"type\":11,\"body\":117,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":119,\"forallE\":{\"name\":30,\"type\":99,\"body\":118,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":120,\"const\":{\"name\":28,\"us\":[]}}\n",
        "{\"ie\":121,\"forallE\":{\"name\":4,\"type\":116,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":122,\"app\":{\"fn\":120,\"arg\":7}}\n",
        "{\"ie\":123,\"app\":{\"fn\":122,\"arg\":5}}\n",
        "{\"ie\":124,\"app\":{\"fn\":6,\"arg\":123}}\n",
        "{\"ie\":125,\"forallE\":{\"name\":31,\"type\":11,\"body\":124,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":126,\"app\":{\"fn\":7,\"arg\":5}}\n",
        "{\"ie\":127,\"app\":{\"fn\":115,\"arg\":7}}\n",
        "{\"ie\":128,\"forallE\":{\"name\":4,\"type\":127,\"body\":126,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":129,\"forallE\":{\"name\":28,\"type\":125,\"body\":128,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":130,\"forallE\":{\"name\":3,\"type\":121,\"body\":129,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":131,\"forallE\":{\"name\":30,\"type\":99,\"body\":130,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":27,\"levelParams\":[],\"type\":114,\"numParams\":1,\"numIndices\":0,\"all\":[27],\"ctors\":[28],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":false,\"hasEta\":false,\"hasLargeElim\":false}],\"ctors\":[{\"name\":28,\"levelParams\":[],\"type\":119,\"induct\":27,\"cidx\":0,\"numParams\":1,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":29,\"levelParams\":[],\"type\":131,\"all\":[27],\"numParams\":1,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":32,\"str\":{\"pre\":0,\"str\":\"String\"}}\n",
        "{\"in\":33,\"str\":{\"pre\":32,\"str\":\"ofByteArray\"}}\n",
        "{\"in\":34,\"str\":{\"pre\":32,\"str\":\"rec\"}}\n",
        "{\"in\":35,\"str\":{\"pre\":0,\"str\":\"toByteArray\"}}\n",
        "{\"in\":36,\"str\":{\"pre\":0,\"str\":\"isValidUTF8\"}}\n",
        "{\"ie\":132,\"const\":{\"name\":32,\"us\":[]}}\n",
        "{\"ie\":133,\"const\":{\"name\":33,\"us\":[]}}\n",
        "{\"ie\":134,\"forallE\":{\"name\":36,\"type\":116,\"body\":132,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":135,\"forallE\":{\"name\":35,\"type\":99,\"body\":134,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":136,\"forallE\":{\"name\":4,\"type\":132,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":137,\"app\":{\"fn\":133,\"arg\":6}}\n",
        "{\"ie\":138,\"app\":{\"fn\":137,\"arg\":5}}\n",
        "{\"ie\":139,\"app\":{\"fn\":7,\"arg\":138}}\n",
        "{\"ie\":140,\"forallE\":{\"name\":36,\"type\":116,\"body\":139,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":141,\"forallE\":{\"name\":35,\"type\":99,\"body\":140,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":142,\"app\":{\"fn\":7,\"arg\":5}}\n",
        "{\"ie\":143,\"forallE\":{\"name\":4,\"type\":132,\"body\":142,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":144,\"forallE\":{\"name\":6,\"type\":141,\"body\":143,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":145,\"forallE\":{\"name\":3,\"type\":136,\"body\":144,\"binderInfo\":\"implicit\"}}\n",
        "{\"ie\":146,\"app\":{\"fn\":7,\"arg\":6}}\n",
        "{\"ie\":147,\"app\":{\"fn\":146,\"arg\":5}}\n",
        "{\"ie\":148,\"lam\":{\"name\":36,\"type\":116,\"body\":147,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":149,\"lam\":{\"name\":35,\"type\":99,\"body\":148,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":150,\"lam\":{\"name\":6,\"type\":141,\"body\":149,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":151,\"lam\":{\"name\":3,\"type\":136,\"body\":150,\"binderInfo\":\"implicit\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":32,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[32],\"ctors\":[33],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isImpredicative\":false,\"isK\":false,\"hasProjections\":true,\"hasEta\":true,\"hasLargeElim\":true}],\"ctors\":[{\"name\":33,\"levelParams\":[],\"type\":135,\"induct\":32,\"cidx\":0,\"numParams\":0,\"numFields\":2,\"isUnsafe\":false}],\"recs\":[{\"name\":34,\"levelParams\":[1],\"type\":145,\"all\":[32],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":33,\"nfields\":2,\"rhs\":151}],\"k\":false,\"isUnsafe\":false}]}}\n",
        "{\"in\":37,\"str\":{\"pre\":0,\"str\":\"exploit\"}}\n",
        "{\"ie\":152,\"strVal\":\"a\"}\n",
        "{\"ie\":153,\"proj\":{\"typeName\":32,\"idx\":0,\"struct\":152}}\n",
        "{\"ie\":154,\"proj\":{\"typeName\":32,\"idx\":1,\"struct\":152}}\n",
        "{\"ie\":155,\"app\":{\"fn\":115,\"arg\":153}}\n",
        "{\"ie\":156,\"lam\":{\"name\":4,\"type\":155,\"body\":11,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":157,\"lam\":{\"name\":31,\"type\":11,\"body\":5,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":158,\"const\":{\"name\":29,\"us\":[]}}\n",
        "{\"ie\":159,\"app\":{\"fn\":158,\"arg\":153}}\n",
        "{\"ie\":160,\"app\":{\"fn\":159,\"arg\":156}}\n",
        "{\"ie\":161,\"app\":{\"fn\":160,\"arg\":157}}\n",
        "{\"ie\":162,\"app\":{\"fn\":161,\"arg\":154}}\n",
        "{\"thm\":{\"name\":37,\"levelParams\":[],\"type\":11,\"value\":162,\"all\":[37]}}\n",
    );

    fn encode_bi(bi: BinderInfo) -> u8 {
        match bi {
            BinderInfo::Default => 0,
            BinderInfo::Implicit => 1,
            BinderInfo::StrictImplicit => 2,
            BinderInfo::InstImplicit => 3,
        }
    }

    fn arena_to_kproof(arena: &GlobalArena, mod_name: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"KPRF\x01");
        let n_names = arena.num_names() + 1;
        let mod_idx = arena.num_names() as u64;
        encode_var_u64(&mut out, n_names as u64);
        for i in 1..arena.num_names() {
            match arena.get_name(sieve::types::NameId(i as u32)) {
                NameRef::Str { parent, s } => {
                    out.push(1);
                    encode_var_u64(&mut out, u64::from(parent.0));
                    let bytes = s.as_bytes();
                    encode_var_u64(&mut out, bytes.len() as u64);
                    out.extend_from_slice(bytes);
                }
                NameRef::Num { parent, n } => {
                    out.push(2);
                    encode_var_u64(&mut out, u64::from(parent.0));
                    encode_var_u64(&mut out, n);
                }
                NameRef::Anonymous => unreachable!(),
            }
        }
        out.push(1);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, mod_name.len() as u64);
        out.extend_from_slice(mod_name.as_bytes());

        encode_var_u64(&mut out, arena.num_levels() as u64);
        for i in 1..arena.num_levels() {
            match arena.get_level(sieve::types::LevelId(i as u32)) {
                LevelNode::Succ(l) => {
                    out.push(1);
                    encode_var_u64(&mut out, u64::from(l.0));
                }
                LevelNode::Max(a, b) => {
                    out.push(2);
                    encode_var_u64(&mut out, u64::from(a.0));
                    encode_var_u64(&mut out, u64::from(b.0));
                }
                LevelNode::IMax(a, b) => {
                    out.push(3);
                    encode_var_u64(&mut out, u64::from(a.0));
                    encode_var_u64(&mut out, u64::from(b.0));
                }
                LevelNode::Param(p) => {
                    out.push(4);
                    encode_var_u64(&mut out, u64::from(p.0));
                }
                LevelNode::Zero => unreachable!(),
            }
        }

        encode_var_u64(&mut out, arena.num_exprs() as u64);
        for i in 0..arena.num_exprs() {
            let eid = ExprId(i as u32);
            let e = arena.get_expr(eid);
            match e.tag {
                ExprTag::BVar => {
                    out.push(0);
                    encode_var_u64(&mut out, u64::from(e.a));
                }
                ExprTag::Sort => {
                    out.push(1);
                    encode_var_u64(&mut out, u64::from(e.a));
                }
                ExprTag::Const => {
                    out.push(2);
                    encode_var_u64(&mut out, u64::from(e.a));
                    let lvls = arena.get_const_levels(eid);
                    encode_var_u64(&mut out, lvls.len() as u64);
                    for l in lvls.iter() {
                        encode_var_u64(&mut out, u64::from(l.0));
                    }
                }
                ExprTag::App => {
                    out.push(3);
                    encode_var_u64(&mut out, u64::from(e.a));
                    encode_var_u64(&mut out, u64::from(e.b));
                }
                ExprTag::Lam => {
                    out.push(4);
                    let cold = arena.get_binder(e.c);
                    encode_var_u64(&mut out, u64::from(cold.name.0));
                    encode_var_u64(&mut out, u64::from(e.a));
                    encode_var_u64(&mut out, u64::from(e.b));
                    out.push(encode_bi(cold.info));
                }
                ExprTag::ForallE => {
                    out.push(5);
                    let cold = arena.get_binder(e.c);
                    encode_var_u64(&mut out, u64::from(cold.name.0));
                    encode_var_u64(&mut out, u64::from(e.a));
                    encode_var_u64(&mut out, u64::from(e.b));
                    out.push(encode_bi(cold.info));
                }
                ExprTag::LitStr => {
                    out.push(8);
                    let s = arena.get_lit_str(eid).as_bytes();
                    encode_var_u64(&mut out, s.len() as u64);
                    out.extend_from_slice(s);
                }
                ExprTag::Proj => {
                    out.push(9);
                    encode_var_u64(&mut out, u64::from(e.a));
                    encode_var_u64(&mut out, u64::from(e.b));
                    encode_var_u64(&mut out, u64::from(e.c));
                }
                other => panic!("unexpected expr tag in poc586: {other:?}"),
            }
        }

        encode_var_u64(&mut out, mod_idx);
        encode_var_u64(&mut out, 0);
        encode_var_u64(&mut out, arena.decls.len() as u64);
        let write_names = |buf: &mut Vec<u8>, xs: &[sieve::types::NameId]| {
            encode_var_u64(buf, xs.len() as u64);
            for n in xs {
                encode_var_u64(buf, u64::from(n.0));
            }
        };
        for d in &arena.decls {
            match d {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                } => {
                    out.push(0);
                    encode_var_u64(&mut out, u64::from(name.0));
                    write_names(&mut out, level_params);
                    encode_var_u64(&mut out, u64::from(ty.0));
                    encode_var_u64(&mut out, u64::from(val.0));
                    write_names(&mut out, all);
                }
                Decl::Inductive(ind) => {
                    out.push(4);
                    encode_var_u64(&mut out, u64::from(ind.name.0));
                    write_names(&mut out, &ind.level_params);
                    encode_var_u64(&mut out, u64::from(ind.ty.0));
                    encode_var_u64(&mut out, u64::from(ind.num_params));
                    encode_var_u64(&mut out, u64::from(ind.num_indices));
                    write_names(&mut out, &ind.all);
                    write_names(&mut out, &ind.ctors);
                    encode_var_u64(&mut out, u64::from(ind.num_nested));
                    out.push(u8::from(ind.is_rec));
                    out.push(u8::from(ind.is_unsafe));
                    out.push(u8::from(ind.is_reflexive));
                }
                Decl::Constructor(c) => {
                    out.push(5);
                    encode_var_u64(&mut out, u64::from(c.name.0));
                    write_names(&mut out, &c.level_params);
                    encode_var_u64(&mut out, u64::from(c.ty.0));
                    encode_var_u64(&mut out, u64::from(c.indep_ind.0));
                    encode_var_u64(&mut out, u64::from(c.cidx));
                    encode_var_u64(&mut out, u64::from(c.num_params));
                    encode_var_u64(&mut out, u64::from(c.num_fields));
                    out.push(u8::from(c.is_unsafe));
                }
                Decl::Recursor(r) => {
                    out.push(6);
                    encode_var_u64(&mut out, u64::from(r.name.0));
                    write_names(&mut out, &r.level_params);
                    encode_var_u64(&mut out, u64::from(r.ty.0));
                    write_names(&mut out, &r.all);
                    encode_var_u64(&mut out, u64::from(r.num_params));
                    encode_var_u64(&mut out, u64::from(r.num_indices));
                    encode_var_u64(&mut out, u64::from(r.num_motives));
                    encode_var_u64(&mut out, u64::from(r.num_minors));
                    encode_var_u64(&mut out, r.rules.len() as u64);
                    for rule in &r.rules {
                        encode_var_u64(&mut out, u64::from(rule.ctor.0));
                        encode_var_u64(&mut out, u64::from(rule.nfields));
                        encode_var_u64(&mut out, u64::from(rule.rhs.0));
                    }
                    out.push(u8::from(r.k));
                    out.push(u8::from(r.is_unsafe));
                }
                other => panic!("unexpected decl in poc586: {other:?}"),
            }
        }
        out
    }

    let dir = TempDir::new("issue586_e2e");
    let ndjson_path = dir.write_file("poc586.ndjson", poc_ndjson.as_bytes());
    // Convert the exact #586 PoC to `KPRF\x01` (pre-3.2.0 rules where a 1-ctor `Prop` inductive
    // with 1 `Prop` field `h : False` has large elimination `rec.{u}` with 1 iota rule).
    let mut arena = parse_ndjson(poc_ndjson.as_bytes()).expect("parse poc586 ndjson");
    {
        use sieve::types::{LevelId, NameId, RecursorRule};
        let u_name = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u_name));
        let sort_u = arena.push_uninterned_sort(lu);
        let b0 = arena.push_uninterned_bvar(0);
        let b1 = arena.push_uninterned_bvar(1);
        let (rec_name, rec_ty_old) = arena
            .decls
            .iter()
            .find_map(|d| match d {
                Decl::Recursor(r) if arena.format_name(r.name) == "ByteArray.IsValidUTF8.rec" => {
                    Some((r.name, r.ty))
                }
                _ => None,
            })
            .expect("find ByteArray.IsValidUTF8.rec");
        let intro_name = arena
            .decls
            .iter()
            .find_map(|d| match d {
                Decl::Constructor(c)
                    if arena.format_name(c.name) == "ByteArray.IsValidUTF8.intro" =>
                {
                    Some(c.name)
                }
                _ => None,
            })
            .expect("find ByteArray.IsValidUTF8.intro");
        let (exploit_name, false_c, exploit_val_old) = arena
            .decls
            .iter()
            .find_map(|d| match d {
                Decl::Theorem { name, ty, val, .. } if arena.format_name(*name) == "exploit" => {
                    Some((*name, *ty, *val))
                }
                _ => None,
            })
            .expect("find exploit theorem");
        // Peel `r.ty = ∀ (b : ba_c) (motive : ∀ (t : utf8_b0), Prop) (intro : minor_ty), ret_ty`
        let f0 = arena.get_expr(rec_ty_old);
        let ba_c = ExprId(f0.a);
        let f1 = arena.get_expr(ExprId(f0.b));
        let m_old = arena.get_expr(ExprId(f1.a));
        let utf8_b0 = ExprId(m_old.a);
        let f2 = arena.get_expr(ExprId(f1.b));
        let minor_ty = ExprId(f2.a);
        let ret_ty = ExprId(f2.b);
        let m_ty =
            arena.push_uninterned_forall(NameId::ANONYMOUS, utf8_b0, sort_u, BinderInfo::Default);
        let rec_ty_2 =
            arena.push_uninterned_forall(NameId::ANONYMOUS, minor_ty, ret_ty, BinderInfo::Default);
        let rec_ty_1 =
            arena.push_uninterned_forall(NameId::ANONYMOUS, m_ty, rec_ty_2, BinderInfo::Implicit);
        let rec_ty =
            arena.push_uninterned_forall(NameId::ANONYMOUS, ba_c, rec_ty_1, BinderInfo::Implicit);
        let rhs_body = arena.push_uninterned_app(b1, b0);
        let rhs_3 =
            arena.push_uninterned_lam(NameId::ANONYMOUS, false_c, rhs_body, BinderInfo::Default);
        let rhs_2 =
            arena.push_uninterned_lam(NameId::ANONYMOUS, minor_ty, rhs_3, BinderInfo::Default);
        let rhs_1 = arena.push_uninterned_lam(NameId::ANONYMOUS, m_ty, rhs_2, BinderInfo::Implicit);
        let rhs = arena.push_uninterned_lam(NameId::ANONYMOUS, ba_c, rhs_1, BinderInfo::Implicit);
        // Peel 4 apps of `exploit_val_old = (((rec ba_proj) motive) minor) utf8_proj`
        let e4 = arena.get_expr(exploit_val_old);
        let e3 = arena.get_expr(ExprId(e4.a));
        let e2 = arena.get_expr(ExprId(e3.a));
        let e1 = arena.get_expr(ExprId(e2.a));
        let rec_c_0 = arena.push_uninterned_const(rec_name, &[LevelId::ZERO]);
        let app1 = arena.push_uninterned_app(rec_c_0, ExprId(e1.b));
        let app2 = arena.push_uninterned_app(app1, ExprId(e2.b));
        let app3 = arena.push_uninterned_app(app2, ExprId(e3.b));
        let exploit_val = arena.push_uninterned_app(app3, ExprId(e4.b));
        for d in &mut arena.decls {
            match d {
                Decl::Recursor(r) if r.name == rec_name => {
                    r.level_params = Box::new([u_name]);
                    r.ty = rec_ty;
                    r.rules = Box::new([RecursorRule {
                        ctor: intro_name,
                        nfields: 1,
                        rhs,
                    }]);
                }
                Decl::Theorem { name, val, .. } if *name == exploit_name => {
                    *val = exploit_val;
                }
                _ => {}
            }
        }
    }
    let kproof_bytes = arena_to_kproof(&arena, "Poc586");
    let kproof_path = dir.write_file("poc586.kproof", &kproof_bytes);

    // 1. Direct NDJSON (`--strict-arena`): REJECTED (`exit 1`, `INVALID_STRING`).
    let nd_out = run_bin(
        &["--strict-arena", ndjson_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(
        nd_out.status.code(),
        Some(1),
        "NDJSON PoC must reject: stdout={} stderr={}",
        String::from_utf8_lossy(&nd_out.stdout),
        String::from_utf8_lossy(&nd_out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&nd_out.stderr).contains("INVALID_STRING"),
        "stderr={}",
        String::from_utf8_lossy(&nd_out.stderr)
    );

    // 2. Standalone `--kproof` (`KPRF\x01`, `!v320`): REJECTED (`exit 1`, `INVALID_STRING`).
    let kp_out = run_bin(
        &["--strict-arena", "--kproof", kproof_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(
        kp_out.status.code(),
        Some(1),
        "kproof PoC must reject: stdout={} stderr={}",
        String::from_utf8_lossy(&kp_out.stdout),
        String::from_utf8_lossy(&kp_out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&kp_out.stderr).contains("INVALID_STRING"),
        "stderr={}",
        String::from_utf8_lossy(&kp_out.stderr)
    );

    // 3. `--serve-kproof` daemon (`KPRF\x01` overlay over clean base): REJECTED (`ok: false`, `INVALID_STRING`).
    let base_root = dir.path().join("lib");
    write_olean(&base_root, "BaseMod", &[], "BaseMod.ax");
    let req = format!(
        "{{\"cmd\":\"check\",\"kproof\":\"{}\"}}\n{{\"cmd\":\"shutdown\"}}\n",
        kproof_path.to_str().unwrap().replace('\\', "\\\\")
    );
    let daemon_out = run_bin(
        &[
            "--olean",
            "BaseMod",
            "--lean-path",
            base_root.to_str().unwrap(),
            "--strict-arena",
            "--serve-kproof",
        ],
        &[],
        Some(req.as_bytes()),
    );
    assert_eq!(
        daemon_out.status.code(),
        Some(0),
        "daemon shutdown cleanly: stderr={}",
        String::from_utf8_lossy(&daemon_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&daemon_out.stdout);
    let first_line = stdout.lines().next().expect("daemon response line");
    let resp = JsonParser::parse(first_line).expect("parse daemon json");
    assert_eq!(
        resp.get("ok").and_then(JsonVal::as_bool),
        Some(false),
        "{resp:?}"
    );
    assert!(
        resp.get("error")
            .and_then(JsonVal::as_str)
            .is_some_and(|e| e.contains("INVALID_STRING")),
        "daemon must reject with INVALID_STRING, got {resp:?}"
    );
}

#[test]
fn e2e_issue590_strict_arena_requires_leading_meta_header() {
    let dir = TempDir::new("issue590_strict_arena_meta");

    // 1. Exact Issue #590 reproducer: 1-line NDJSON omitting line-1 `meta` header.
    let no_meta_path = dir.write_file("no_meta.ndjson", b"{\"il\":1,\"succ\":0}\n");
    let no_meta_str = no_meta_path.to_str().unwrap();

    // Must reject with exit code 1 across serial, parallel, parse-threads=1, audited,
    // verify-builtins, JSON, stdin, and `$IN` modes under `--strict-arena`.
    for (label, args) in [
        ("strict_j1", vec!["--strict-arena", "-j", "1", no_meta_str]),
        ("strict_j2", vec!["--strict-arena", "-j", "2", no_meta_str]),
        (
            "strict_parse_threads_1",
            vec!["--strict-arena", "--parse-threads", "1", no_meta_str],
        ),
        (
            "strict_j2_parse_threads_1",
            vec![
                "--strict-arena",
                "-j",
                "2",
                "--parse-threads",
                "1",
                no_meta_str,
            ],
        ),
        (
            "strict_verify_builtins",
            vec!["--strict-arena", "--verify-builtins", no_meta_str],
        ),
        (
            "strict_allowed_axioms",
            vec!["--strict-arena", "--allowed-axioms", "", no_meta_str],
        ),
        (
            "strict_check_axioms_of",
            vec!["--strict-arena", "--check-axioms-of", "Foo", no_meta_str],
        ),
        ("strict_json", vec!["--strict-arena", "--json", no_meta_str]),
        ("default_policy", vec![no_meta_str]),
    ] {
        let out = run_bin(&args, &[], None);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{label}: expected exit 1 (REJECTED), stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        if label != "strict_json" {
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("PARSE_ERROR") && stderr.contains("'meta'"),
                "{label}: expected PARSE_ERROR mentioning 'meta', got {stderr:?}"
            );
        }
    }

    // Stdin & `$IN` env-var paths must identically reject with exit code 1.
    let stdin_out = run_bin(
        &["--strict-arena", "-j", "1"],
        &[],
        Some(b"{\"il\":1,\"succ\":0}\n"),
    );
    assert_eq!(
        stdin_out.status.code(),
        Some(1),
        "stdin missing meta must exit 1, stderr={}",
        String::from_utf8_lossy(&stdin_out.stderr)
    );
    let env_out = run_bin(
        &["--strict-arena", "-j", "2"],
        &[("IN", Some(no_meta_str))],
        None,
    );
    assert_eq!(
        env_out.status.code(),
        Some(1),
        "$IN missing meta must exit 1, stderr={}",
        String::from_utf8_lossy(&env_out.stderr)
    );

    // 2. `meta` appearing on line 2 after another record must reject with exit code 1.
    let late_meta_path = dir.write_file(
        "late_meta.ndjson",
        b"{\"il\":1,\"succ\":0}\n{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
    );
    let late_meta_str = late_meta_path.to_str().unwrap();
    for args in [
        vec!["--strict-arena", "-j", "1", late_meta_str],
        vec!["--strict-arena", "-j", "2", late_meta_str],
        vec!["--strict-arena", "--parse-threads", "1", late_meta_str],
    ] {
        let out = run_bin(&args, &[], None);
        assert_eq!(
            out.status.code(),
            Some(1),
            "late meta args={args:?} must exit 1, stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 3. Duplicate `meta` on line 2 after valid line-1 `meta` must reject with exit code 1.
    let dup_meta_path = dir.write_file(
        "dup_meta.ndjson",
        b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
    );
    let dup_out = run_bin(
        &["--strict-arena", "-j", "1", dup_meta_path.to_str().unwrap()],
        &[],
        None,
    );
    assert_eq!(
        dup_out.status.code(),
        Some(1),
        "duplicate meta must exit 1, stderr={}",
        String::from_utf8_lossy(&dup_out.stderr)
    );

    // 3b. Malformed `meta` headers omitting `format`/`format.version` or using wrong field types
    //     MUST reject with exit code 1 (`PARSE_ERROR`) under `--strict-arena`.
    for (label, payload) in [
        ("meta_empty", "{\"meta\":{}}\n"),
        ("meta_format_empty", "{\"meta\":{\"format\":{}}}\n"),
        ("meta_format_null", "{\"meta\":{\"format\":null}}\n"),
        (
            "meta_version_non_string",
            "{\"meta\":{\"format\":{\"version\":310}}}\n",
        ),
        (
            "meta_format_version_typo",
            "{\"meta\":{\"formatVersion\":\"3.2.0\"}}\n",
        ),
    ] {
        let path = dir.write_file(&format!("{label}.ndjson"), payload.as_bytes());
        let path_str = path.to_str().unwrap();
        for args in [
            vec!["--strict-arena", "-j", "1", path_str],
            vec!["--strict-arena", "-j", "2", path_str],
            vec!["--strict-arena", "--parse-threads", "1", path_str],
        ] {
            let out = run_bin(&args, &[], None);
            assert_eq!(
                out.status.code(),
                Some(1),
                "{label} args={args:?} must exit 1, stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("PARSE_ERROR"),
                "{label} args={args:?} expected PARSE_ERROR, got {stderr:?}"
            );
        }
        let stdin_out = run_bin(
            &["--strict-arena", "-j", "1"],
            &[],
            Some(payload.as_bytes()),
        );
        assert_eq!(
            stdin_out.status.code(),
            Some(1),
            "{label} stdin must exit 1, stderr={}",
            String::from_utf8_lossy(&stdin_out.stderr)
        );
        let stderr = String::from_utf8_lossy(&stdin_out.stderr);
        assert!(
            stderr.contains("PARSE_ERROR"),
            "{label} stdin expected PARSE_ERROR, got {stderr:?}"
        );
    }

    // 4. Empty and whitespace-only files under `--strict-arena` must reject with exit code 1.
    let empty_path = dir.write_file("empty.ndjson", b"");
    let ws_path = dir.write_file("ws.ndjson", b"  \t\r\n\n");
    for path in [empty_path.to_str().unwrap(), ws_path.to_str().unwrap()] {
        for args in [
            vec!["--strict-arena", "-j", "1", path],
            vec!["--strict-arena", "-j", "2", path],
            vec!["--strict-arena", "--parse-threads", "1", path],
        ] {
            let out = run_bin(&args, &[], None);
            assert_eq!(
                out.status.code(),
                Some(1),
                "empty file args={args:?} must exit 1, stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // 5. Valid `meta` on line 1 under `--strict-arena` must accept with exit code 0.
    let valid_meta_path = dir.write_file(
        "valid_meta.ndjson",
        b"{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n{\"il\":1,\"succ\":0}\n",
    );
    let valid_meta_str = valid_meta_path.to_str().unwrap();
    for args in [
        vec!["--strict-arena", "-j", "1", valid_meta_str],
        vec!["--strict-arena", "-j", "2", valid_meta_str],
        vec!["--strict-arena", "--parse-threads", "1", valid_meta_str],
        vec!["--strict-arena", "--verify-builtins", valid_meta_str],
    ] {
        let out = run_bin(&args, &[], None);
        assert_eq!(
            out.status.code(),
            Some(0),
            "valid meta args={args:?} must exit 0, stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 6. >2 MiB headerless file starting with a worker fast-path record (`in+str`) exercises
    //    the parallel sliding-window parser (`-j 2`) and must still exit 1 under `--strict-arena`.
    let mut big = String::with_capacity(2_200_000);
    big.push_str("{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Alpha\"}}\n");
    big.push_str("{\"ie\":0,\"sort\":0}\n");
    let mut cur_ie = 1u32;
    while big.len() < 2_150_000 {
        use std::fmt::Write;
        let _ = writeln!(big, "{{\"app\":{{\"arg\":0,\"fn\":0}},\"ie\":{cur_ie}}}");
        cur_ie += 1;
    }
    let big_no_meta_path = dir.write_file("big_no_meta.ndjson", big.as_bytes());
    let big_str = big_no_meta_path.to_str().unwrap();
    for args in [
        vec!["--strict-arena", "-j", "2", big_str],
        vec!["--strict-arena", "-j", "2", "--parse-threads", "1", big_str],
    ] {
        let out = run_bin(&args, &[], None);
        assert_eq!(
            out.status.code(),
            Some(1),
            "large headerless file args={args:?} must exit 1, stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
