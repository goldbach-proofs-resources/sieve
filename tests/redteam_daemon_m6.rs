//! M6 `--serve-kproof` Adversarial Red-Team & Cross-Request Isolation Regression Suite.
//!
//! Covers 8 adversarial categories across 20 deterministic tests:
//! 1. Circular re-export & base-upgrade self-proof defense (with one-shot CLI parity)
//! 2. Transitive axiom smuggling via re-exported helpers, delta chains, upgrades, and `let` bindings
//! 3. Cross-request cache / arena / inductive / merge-rollback poisoning defense
//! 4. 50+ round interleaved multi-request & thread-flapping stress with exact `stats` accounting
//! 5. Malformed protocol & >1 MiB oversized frame / invalid UTF-8 DoS defense
//! 6. Malformed / hostile `.kproof` binary fault tolerance & partial-interning rollback
//! 7. `unsafe` / `partial` & compiler-axiom (`Lean.trustCompiler`, `Lean.ofReduceBool`) policy boundary
//! 8. `id` echoing (escapes, unicode surrogates, JSON injection) & pure JSONL stdout contract

#![forbid(unsafe_code)]

use fast_lean_kernel::arena::intern::{GlobalArena, InductiveBlockSpan};
use fast_lean_kernel::daemon::MAX_REQUEST_LINE_BYTES;
use fast_lean_kernel::kernel::decl::{
    check_arena_with_config, topo_sort_arena_range_with_upgrades, topo_sort_olean_arena,
    CheckConfig,
};
use fast_lean_kernel::kernel::{CheckPolicy, V2Session};
use fast_lean_kernel::parse::kproof::{load_kproof_bytes, load_kproof_overlay_daemon};
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, FVarId, InductiveInfo, KernelOutcome,
    LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
};
use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

const BIN: &str = env!("CARGO_BIN_EXE_fast-lean-kernel");
const KPROOF_MAGIC: &[u8; 5] = b"KPRF\x01";

// -----------------------------------------------------------------------------
// Isolated TempDir & Binary Runner
// -----------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let p = std::env::temp_dir().join(format!(
                "flk-redteam-m6-{prefix}-{}-{}",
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

fn run_bin(args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB");
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn fast-lean-kernel");
    let writer = stdin_bytes.map(|bytes| {
        let mut stdin = child.stdin.take().expect("piped stdin");
        let owned = bytes.to_vec();
        std::thread::spawn(move || match stdin.write_all(&owned) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            Err(e) => panic!("write stdin: {e}"),
        })
    });
    let output = child.wait_with_output().expect("wait fast-lean-kernel");
    if let Some(handle) = writer {
        handle.join().expect("stdin writer thread");
    }
    output
}

fn json_quote(raw: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                write!(out, "\\u{:04x}", c as u32).unwrap();
            }
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn json_quote_path(p: &Path) -> String {
    json_quote(p.to_str().expect("utf-8 path"))
}

// -----------------------------------------------------------------------------
// Dependency-Free Strict RFC 8259 JSON Parser (with UTF-16 Surrogates & Unique Keys)
// -----------------------------------------------------------------------------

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

    fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(n) if n.is_finite() && *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(xs) => Some(xs),
            _ => None,
        }
    }

    fn as_str_vec(&self) -> Option<Vec<&str>> {
        self.as_array()?
            .iter()
            .map(JsonVal::as_str)
            .collect::<Option<Vec<&str>>>()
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

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let hex = self
            .src
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "short unicode escape".to_string())?;
        self.pos += 4;
        u32::from_str_radix(std::str::from_utf8(hex).map_err(|e| e.to_string())?, 16)
            .map_err(|e| e.to_string())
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
                            let mut code = self.parse_hex4()?;
                            if (0xd800..=0xdbff).contains(&code) {
                                if !self.src[self.pos..].starts_with(b"\\u") {
                                    return Err("missing low surrogate".into());
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xdc00..=0xdfff).contains(&low) {
                                    return Err(format!("invalid low surrogate {low:#x}"));
                                }
                                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                            }
                            let ch = char::from_u32(code)
                                .ok_or_else(|| format!("invalid unicode scalar {code:#x}"))?;
                            out.push(ch);
                        }
                        other => return Err(format!("invalid escape \\{other}")),
                    }
                }
                c if c < 0x20 => return Err(format!("unescaped control char {c:#x}")),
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
        let mut seen_keys = HashSet::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            if !seen_keys.insert(key.clone()) {
                return Err(format!("duplicate JSON object key `{key}`"));
            }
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

fn parse_json(line: &str) -> JsonVal {
    JsonParser::parse(line).unwrap_or_else(|e| panic!("invalid json `{line}`: {e}"))
}

fn parse_jsonl(out: &Output) -> Vec<JsonVal> {
    let stdout = std::str::from_utf8(&out.stdout).expect("daemon stdout must be valid UTF-8");
    if stdout.is_empty() {
        return Vec::new();
    }
    assert!(
        stdout.ends_with('\n'),
        "JSONL stdout must end with LF: {stdout:?}"
    );
    stdout
        .split('\n')
        .filter(|line| !line.is_empty())
        .map(parse_json)
        .collect()
}

fn parse_oneshot_run(out: &Output) -> JsonVal {
    let stdout = std::str::from_utf8(&out.stdout).expect("oneshot utf-8 stdout");
    let root = parse_json(stdout);
    match root {
        JsonVal::Obj(entries) => entries
            .into_iter()
            .find(|(k, _)| k == "runs")
            .and_then(|(_, v)| match v {
                JsonVal::Arr(mut xs) if xs.len() == 1 => Some(xs.remove(0)),
                _ => None,
            })
            .expect("single run in oneshot JSON"),
        _ => panic!("expected JSON object in oneshot output"),
    }
}

// -----------------------------------------------------------------------------
// Minimal KPRF\x01 Binary Proof Bundle Builder (supports valid & hostile payloads)
// -----------------------------------------------------------------------------

fn put_var_u64(buf: &mut Vec<u8>, mut n: u64) {
    while n >= 128 {
        buf.push(((n & 0x7f) as u8) | 0x80);
        n >>= 7;
    }
    buf.push(n as u8);
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_var_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

fn put_nat_list(buf: &mut Vec<u8>, xs: &[u64]) {
    put_var_u64(buf, xs.len() as u64);
    for &x in xs {
        put_var_u64(buf, x);
    }
}

struct KProofBuilder {
    name_buf: Vec<u8>,
    name_count: u64,
    level_buf: Vec<u8>,
    level_count: u64,
    expr_buf: Vec<u8>,
    expr_count: u64,
    const_buf: Vec<u8>,
    const_count: u64,
}

impl KProofBuilder {
    fn new() -> Self {
        Self {
            name_buf: Vec::new(),
            name_count: 1, // index 0 = Anonymous
            level_buf: Vec::new(),
            level_count: 1, // index 0 = Zero
            expr_buf: Vec::new(),
            expr_count: 0,
            const_buf: Vec::new(),
            const_count: 0,
        }
    }

    fn name_str(&mut self, parent: u64, s: &str) -> u64 {
        let idx = self.name_count;
        self.name_count += 1;
        self.name_buf.push(1);
        put_var_u64(&mut self.name_buf, parent);
        put_str(&mut self.name_buf, s);
        idx
    }

    fn name_path(&mut self, segs: &[&str]) -> u64 {
        let mut cur = 0;
        for &seg in segs {
            cur = self.name_str(cur, seg);
        }
        cur
    }

    fn level_succ(&mut self, u: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(1);
        put_var_u64(&mut self.level_buf, u);
        idx
    }

    fn level_param(&mut self, nm: u64) -> u64 {
        let idx = self.level_count;
        self.level_count += 1;
        self.level_buf.push(4);
        put_var_u64(&mut self.level_buf, nm);
        idx
    }

    fn expr_bvar(&mut self, k: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(0);
        put_var_u64(&mut self.expr_buf, k);
        idx
    }

    fn expr_sort(&mut self, u: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(1);
        put_var_u64(&mut self.expr_buf, u);
        idx
    }

    fn expr_const(&mut self, nm: u64, us: &[u64]) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(2);
        put_var_u64(&mut self.expr_buf, nm);
        put_nat_list(&mut self.expr_buf, us);
        idx
    }

    fn expr_app(&mut self, f: u64, a: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(3);
        put_var_u64(&mut self.expr_buf, f);
        put_var_u64(&mut self.expr_buf, a);
        idx
    }

    fn expr_lam(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(4);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    fn expr_forall(&mut self, nm: u64, ty: u64, bd: u64, bi: u8) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(5);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(bi);
        idx
    }

    fn expr_let(&mut self, nm: u64, ty: u64, val: u64, bd: u64, non_dep: bool) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(6);
        put_var_u64(&mut self.expr_buf, nm);
        put_var_u64(&mut self.expr_buf, ty);
        put_var_u64(&mut self.expr_buf, val);
        put_var_u64(&mut self.expr_buf, bd);
        self.expr_buf.push(u8::from(non_dep));
        idx
    }

    fn expr_lit_nat(&mut self, n: u64) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(7);
        put_var_u64(&mut self.expr_buf, n);
        idx
    }

    fn expr_lit_str(&mut self, s: &str) -> u64 {
        let idx = self.expr_count;
        self.expr_count += 1;
        self.expr_buf.push(8);
        put_str(&mut self.expr_buf, s);
        idx
    }

    fn push_const_hdr(&mut self, tag: u8, name: u64, lps: &[u64], ty: u64) {
        self.const_count += 1;
        self.const_buf.push(tag);
        put_var_u64(&mut self.const_buf, name);
        put_nat_list(&mut self.const_buf, lps);
        put_var_u64(&mut self.const_buf, ty);
    }

    fn decl_thm(&mut self, name: u64, lps: &[u64], ty: u64, val: u64, all: &[u64]) {
        self.push_const_hdr(0, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        put_nat_list(&mut self.const_buf, all);
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_defn(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        val: u64,
        hint_tag: u8,
        hint_val: u64,
        safety: u8, // 0=Unsafe, 1=Safe, 2=Partial
        all: &[u64],
    ) {
        self.push_const_hdr(1, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(hint_tag);
        put_var_u64(&mut self.const_buf, hint_val);
        self.const_buf.push(safety);
        put_nat_list(&mut self.const_buf, all);
    }

    fn decl_defn_abbrev(&mut self, name: u64, lps: &[u64], ty: u64, val: u64) {
        self.decl_defn(name, lps, ty, val, 1, 0, 1, &[name]);
    }

    fn decl_opaque(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        val: u64,
        is_unsafe: bool,
        all: &[u64],
    ) {
        self.push_const_hdr(2, name, lps, ty);
        put_var_u64(&mut self.const_buf, val);
        self.const_buf.push(u8::from(is_unsafe));
        put_nat_list(&mut self.const_buf, all);
    }

    fn decl_axiom(&mut self, name: u64, lps: &[u64], ty: u64, is_unsafe: bool) {
        self.push_const_hdr(3, name, lps, ty);
        self.const_buf.push(u8::from(is_unsafe));
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_induct(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        num_params: u64,
        num_indices: u64,
        all: &[u64],
        ctors: &[u64],
        num_nested: u64,
        is_rec: bool,
        is_unsafe: bool,
        is_reflexive: bool,
    ) {
        self.push_const_hdr(4, name, lps, ty);
        put_var_u64(&mut self.const_buf, num_params);
        put_var_u64(&mut self.const_buf, num_indices);
        put_nat_list(&mut self.const_buf, all);
        put_nat_list(&mut self.const_buf, ctors);
        put_var_u64(&mut self.const_buf, num_nested);
        self.const_buf.push(u8::from(is_rec));
        self.const_buf.push(u8::from(is_unsafe));
        self.const_buf.push(u8::from(is_reflexive));
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_ctor(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        indep_ind: u64,
        cidx: u64,
        num_params: u64,
        num_fields: u64,
        is_unsafe: bool,
    ) {
        self.push_const_hdr(5, name, lps, ty);
        put_var_u64(&mut self.const_buf, indep_ind);
        put_var_u64(&mut self.const_buf, cidx);
        put_var_u64(&mut self.const_buf, num_params);
        put_var_u64(&mut self.const_buf, num_fields);
        self.const_buf.push(u8::from(is_unsafe));
    }

    #[allow(clippy::too_many_arguments)]
    fn decl_rec(
        &mut self,
        name: u64,
        lps: &[u64],
        ty: u64,
        all: &[u64],
        num_params: u64,
        num_indices: u64,
        num_motives: u64,
        num_minors: u64,
        rules: &[(u64, u64, u64)], // (ctor_name, nfields, rhs_expr)
        k: bool,
        is_unsafe: bool,
    ) {
        self.push_const_hdr(6, name, lps, ty);
        put_nat_list(&mut self.const_buf, all);
        put_var_u64(&mut self.const_buf, num_params);
        put_var_u64(&mut self.const_buf, num_indices);
        put_var_u64(&mut self.const_buf, num_motives);
        put_var_u64(&mut self.const_buf, num_minors);
        put_var_u64(&mut self.const_buf, rules.len() as u64);
        for &(ctor, nfields, rhs) in rules {
            put_var_u64(&mut self.const_buf, ctor);
            put_var_u64(&mut self.const_buf, nfields);
            put_var_u64(&mut self.const_buf, rhs);
        }
        self.const_buf.push(u8::from(k));
        self.const_buf.push(u8::from(is_unsafe));
    }

    fn finish(&self, module: u64, extras: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(KPROOF_MAGIC);
        put_var_u64(&mut out, self.name_count);
        out.extend_from_slice(&self.name_buf);
        put_var_u64(&mut out, self.level_count);
        out.extend_from_slice(&self.level_buf);
        put_var_u64(&mut out, self.expr_count);
        out.extend_from_slice(&self.expr_buf);
        put_var_u64(&mut out, module);
        put_nat_list(&mut out, extras);
        put_var_u64(&mut out, self.const_count);
        out.extend_from_slice(&self.const_buf);
        out
    }
}

// -----------------------------------------------------------------------------
// Minimal Synthetic `.olean` (4.36.0) Builder
// -----------------------------------------------------------------------------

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

    fn expr_bvar(&mut self, idx: u64) -> u64 {
        self.ctor(0, &[(idx << 1) | 1], &[0; 8])
    }

    fn expr_sort_prop(&mut self) -> u64 {
        self.ctor(3, &[1], &[0; 8])
    }

    fn expr_const0(&mut self, name: u64) -> u64 {
        self.ctor(4, &[name, 1], &[0; 8])
    }

    fn expr_app(&mut self, f: u64, a: u64) -> u64 {
        self.ctor(5, &[f, a], &[0; 8])
    }

    fn expr_lam0(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(6, &[binder, ty, body], &[0; 9])
    }

    fn expr_forall0(&mut self, binder: u64, ty: u64, body: u64) -> u64 {
        self.ctor(7, &[binder, ty, body], &[0; 9])
    }

    fn axiom_decl(&mut self, name: u64, ty: u64) -> u64 {
        let common = self.ctor(0, &[name, 1, ty], &[]);
        let val = self.ctor(0, &[common], &[0]); // is_unsafe = false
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

fn write_olean_bytes(root: &Path, module: &str, bytes: &[u8]) {
    let mut path = root.to_path_buf();
    for seg in module.split('.') {
        path.push(seg);
    }
    path.set_extension("olean");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

// -----------------------------------------------------------------------------
// Reusable Synthetic `.kproof` Builders
// -----------------------------------------------------------------------------

/// Self-contained valid axiom-free `.kproof`: `∀ (P : Prop), P → P`.
fn build_pure_kproof(mod_name: &str, thm_name: &str) -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&[mod_name]);
    let n_p = b.name_path(&["P"]);
    let n_h = b.name_path(&["h"]);
    let n_thm = b.name_path(&[mod_name, thm_name]);
    let e_b0 = b.expr_bvar(0);
    let e_b1 = b.expr_bvar(1);
    let e_prop = b.expr_sort(0);
    let e_p2p = b.expr_forall(n_h, e_b0, e_b1, 0);
    let e_ty = b.expr_forall(n_p, e_prop, e_p2p, 0);
    let e_lam_h = b.expr_lam(n_h, e_b0, e_b0, 0);
    let e_val = b.expr_lam(n_p, e_prop, e_lam_h, 0);
    b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
    b.finish(n_mod, &[n_thm])
}

/// Self-contained `.kproof` with an axiom `ax_segs` (`Prop`) and a valid or ill-typed theorem.
fn build_standalone_axiom_kproof(
    mod_name: &str,
    ax_segs: &[&str],
    thm_name: &str,
    ill_typed: bool,
) -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&[mod_name]);
    let n_ax = b.name_path(ax_segs);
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
    b.decl_axiom(n_ax, &[], e_prop, false);
    b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
    b.finish(n_mod, &[n_ax, n_thm])
}

/// Delta `.kproof` referencing a base constant `target_segs : propext -> propext`.
fn build_call_base_kproof(mod_name: &str, thm_name: &str, target_segs: &[&str]) -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&[mod_name]);
    let n_p = b.name_path(&["propext"]);
    let n_target = b.name_path(target_segs);
    let n_x = b.name_path(&["x"]);
    let n_thm = b.name_path(&[mod_name, thm_name]);
    let e_b0 = b.expr_bvar(0);
    let e_p = b.expr_const(n_p, &[]);
    let e_imp = b.expr_forall(n_x, e_p, e_p, 0);
    let e_target = b.expr_const(n_target, &[]);
    let e_app = b.expr_app(e_target, e_b0);
    let e_val = b.expr_lam(n_x, e_p, e_app, 0);
    b.decl_thm(n_thm, &[], e_imp, e_val, &[n_thm]);
    b.finish(n_mod, &[n_thm])
}

/// Delta `.kproof` defining `mod_name.thm_name : ax_segs -> ax_segs` (valid or ill-typed).
fn build_base_ax_dep_kproof(
    mod_name: &str,
    thm_name: &str,
    ax_segs: &[&str],
    ill_typed: bool,
) -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&[mod_name]);
    let n_ax = b.name_path(ax_segs);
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

/// Builds `(fun (_ : secret -> secret) => fun (x : propext) => x) (fun y => y)` of type `propext -> propext`.
fn expr_smuggle_prop_ax(b: &mut KProofBuilder, e_propext: u64, e_secret: u64) -> u64 {
    let n_x = b.name_path(&["x"]);
    let n_y = b.name_path(&["y"]);
    let n_f = b.name_path(&["f"]);
    let eb0 = b.expr_bvar(0);
    let imp_s = b.expr_forall(n_y, e_secret, e_secret, 0);
    let id_p = b.expr_lam(n_x, e_propext, eb0, 0);
    let id_s = b.expr_lam(n_y, e_secret, eb0, 0);
    let wrap = b.expr_lam(n_f, imp_s, id_p, 0);
    b.expr_app(wrap, id_s)
}

fn assert_rejected(resp: &JsonVal, ctx: &str) {
    assert_eq!(
        resp.get("ok").and_then(JsonVal::as_bool),
        Some(false),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("outcome").and_then(JsonVal::as_str),
        Some("rejected"),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("exit_code").and_then(JsonVal::as_u64),
        Some(1),
        "{ctx}: {resp:?}"
    );
}

fn assert_accepted(resp: &JsonVal, ctx: &str) {
    assert_eq!(
        resp.get("ok").and_then(JsonVal::as_bool),
        Some(true),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("outcome").and_then(JsonVal::as_str),
        Some("accepted"),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("exit_code").and_then(JsonVal::as_u64),
        Some(0),
        "{ctx}: {resp:?}"
    );
}

fn assert_declined(resp: &JsonVal, ctx: &str) {
    assert_eq!(
        resp.get("ok").and_then(JsonVal::as_bool),
        Some(false),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("outcome").and_then(JsonVal::as_str),
        Some("declined"),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("exit_code").and_then(JsonVal::as_u64),
        Some(2),
        "{ctx}: {resp:?}"
    );
}

fn assert_error(resp: &JsonVal, ctx: &str) {
    assert_eq!(
        resp.get("ok").and_then(JsonVal::as_bool),
        Some(false),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("outcome").and_then(JsonVal::as_str),
        Some("error"),
        "{ctx}: {resp:?}"
    );
    assert_eq!(
        resp.get("exit_code").and_then(JsonVal::as_u64),
        Some(2),
        "{ctx}: {resp:?}"
    );
    assert!(
        resp.get("error")
            .and_then(JsonVal::as_str)
            .is_some_and(|s| !s.is_empty()),
        "{ctx}: expected non-empty error string, got {resp:?}"
    );
}

// =============================================================================
// CATEGORY 1: Circular Re-Export Self-Proof Defense
// =============================================================================

#[test]
fn redteam_cat1_direct_self_proof_axiom_and_theorem_reexport_parity() {
    let dir = TempDir::new("cat1-direct-self");
    let lib = dir.path().join("lib");

    // Base .olean:
    //   axiom propext : Prop
    //   axiom Target.ax : propext -> propext
    //   theorem Target.thm : propext -> propext := fun x => x
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_ax = ob.name(["Target", "ax"]);
    let n_thm = ob.name(["Target", "thm"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let e_b0 = ob.expr_bvar(0);
    let e_p = ob.expr_const0(n_p);
    let e_imp = ob.expr_forall0(n_x, e_p, e_p);
    let e_id = ob.expr_lam0(n_x, e_p, e_b0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_ax = ob.axiom_decl(n_ax, e_imp);
    let d_thm = ob.thm_decl(n_thm, e_imp, e_id);
    write_olean_bytes(
        &lib,
        "Cat1Direct.Base",
        &ob.finish_module(&[(n_p, d_p), (n_ax, d_ax), (n_thm, d_thm)]),
    );

    // Attack 1a: bare self-proof `theorem Target.ax : propext -> propext := Target.ax`
    let bare_self_ax = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1", "BareSelfAx"]);
        let kp = b.name_path(&["propext"]);
        let kax = b.name_path(&["Target", "ax"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eax = b.expr_const(kax, &[]);
        b.decl_thm(kax, &[], eimp, eax, &[kax]);
        dir.write_file("bare_self_ax.kproof", &b.finish(m, &[kax]))
    };

    // Attack 1b: eta-expanded self-proof `theorem Target.ax := fun x => Target.ax x`
    let eta_self_ax = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1", "EtaSelfAx"]);
        let kp = b.name_path(&["propext"]);
        let kax = b.name_path(&["Target", "ax"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eax = b.expr_const(kax, &[]);
        let eapp = b.expr_app(eax, eb0);
        let elam = b.expr_lam(kx, ep, eapp, 0);
        b.decl_thm(kax, &[], eimp, elam, &[kax]);
        dir.write_file("eta_self_ax.kproof", &b.finish(m, &[kax]))
    };

    // Attack 1c: self-proof re-export of existing base theorem `theorem Target.thm := Target.thm`
    let self_reexp_thm = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1", "SelfReexpThm"]);
        let kp = b.name_path(&["propext"]);
        let kthm = b.name_path(&["Target", "thm"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let ethm = b.expr_const(kthm, &[]);
        b.decl_thm(kthm, &[], eimp, ethm, &[kthm]);
        dir.write_file("self_reexp_thm.kproof", &b.finish(m, &[kthm]))
    };

    // Probe confirming `Target.ax` remains an axiom after rollback, plus a clean valid proof.
    let probe_ax = dir.write_file(
        "probe_ax.kproof",
        &build_call_base_kproof("Cat1Probe", "uses_ax", &["Target", "ax"]),
    );
    let clean_ok = dir.write_file(
        "clean_ok.kproof",
        &build_call_base_kproof("Cat1Clean", "uses_thm", &["Target", "thm"]),
    );

    // One-shot CLI parity: all 3 circular self-proofs MUST exit 1.
    for (label, path) in [
        ("bare_self_ax", &bare_self_ax),
        ("eta_self_ax", &eta_self_ax),
        ("self_reexp_thm", &self_reexp_thm),
    ] {
        let out = run_bin(
            &[
                "--olean",
                "Cat1Direct.Base",
                "--lean-path",
                lib.to_str().unwrap(),
                "--kproof",
                path.to_str().unwrap(),
                "--json",
            ],
            None,
        );
        assert_eq!(out.status.code(), Some(1), "oneshot {label} must reject");
        let run = parse_oneshot_run(&out);
        assert_eq!(
            run.get("outcome").and_then(JsonVal::as_str),
            Some("rejected"),
            "{label}"
        );
        assert_eq!(
            run.get("exit_code").and_then(JsonVal::as_u64),
            Some(1),
            "{label}"
        );
    }

    // Persistent daemon: all 3 rejected (exit_code 1), rollback preserves `Target.ax` as axiom,
    // and subsequent clean request is accepted.
    let script = format!(
        "{{\"id\":\"bare\",\"kproof\":{}}}\n\
         {{\"id\":\"eta\",\"kproof\":{}}}\n\
         {{\"id\":\"reexp\",\"kproof\":{}}}\n\
         {{\"id\":\"probe\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"clean\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&bare_self_ax),
        json_quote_path(&eta_self_ax),
        json_quote_path(&self_reexp_thm),
        json_quote_path(&probe_ax),
        json_quote_path(&clean_ok),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat1Direct.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 6);
    assert_rejected(&lines[0], "bare self-proof");
    assert_rejected(&lines[1], "eta self-proof");
    assert_rejected(&lines[2], "self re-export theorem");
    assert_rejected(&lines[3], "probe after rollback must still see Target.ax");
    assert_eq!(
        lines[3]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Target.ax"])
    );
    assert_accepted(&lines[4], "clean request after self-proof rejections");
    assert_eq!(
        lines[4].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
}

#[test]
fn redteam_cat1_mutual_three_cycle_and_untouched_base_cycle_upgrades() {
    let dir = TempDir::new("cat1-mutual-cycles");
    let lib = dir.path().join("lib");

    // Base .olean:
    //   axiom propext : Prop
    //   axiom Mut.A : propext -> propext
    //   axiom Mut.B : propext -> propext
    //   theorem Mut.Downstream : propext -> propext := fun x => Mut.A x
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_a = ob.name(["Mut", "A"]);
    let n_b = ob.name(["Mut", "B"]);
    let n_down = ob.name(["Mut", "Downstream"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let e_b0 = ob.expr_bvar(0);
    let e_p = ob.expr_const0(n_p);
    let e_a = ob.expr_const0(n_a);
    let e_imp = ob.expr_forall0(n_x, e_p, e_p);
    let e_a_x = ob.expr_app(e_a, e_b0);
    let e_down_val = ob.expr_lam0(n_x, e_p, e_a_x);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_a = ob.axiom_decl(n_a, e_imp);
    let d_b = ob.axiom_decl(n_b, e_imp);
    let d_down = ob.thm_decl(n_down, e_imp, e_down_val);
    write_olean_bytes(
        &lib,
        "Cat1Mut.Base",
        &ob.finish_module(&[(n_p, d_p), (n_a, d_a), (n_b, d_b), (n_down, d_down)]),
    );

    // Attack 2a: mutual base-axiom upgrade cycle A -> B -> A
    let cyc_ab = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1Mut", "AB"]);
        let kp = b.name_path(&["propext"]);
        let ka = b.name_path(&["Mut", "A"]);
        let kb = b.name_path(&["Mut", "B"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let ea = b.expr_const(ka, &[]);
        let eb = b.expr_const(kb, &[]);
        b.decl_thm(ka, &[], eimp, eb, &[ka]);
        b.decl_thm(kb, &[], eimp, ea, &[kb]);
        dir.write_file("cyc_ab.kproof", &b.finish(m, &[ka, kb]))
    };

    // Attack 2b: 3-cycle spanning upgraded base axiom + two delta helpers: A -> H1 -> H2 -> A
    let cyc_3 = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1Mut", "Cyc3"]);
        let kp = b.name_path(&["propext"]);
        let ka = b.name_path(&["Mut", "A"]);
        let kh1 = b.name_path(&["Delta", "H1"]);
        let kh2 = b.name_path(&["Delta", "H2"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let ea = b.expr_const(ka, &[]);
        let eh1 = b.expr_const(kh1, &[]);
        let eh2 = b.expr_const(kh2, &[]);
        b.decl_thm(kh1, &[], eimp, eh2, &[kh1]);
        b.decl_thm(kh2, &[], eimp, ea, &[kh2]);
        b.decl_thm(ka, &[], eimp, eh1, &[ka]);
        dir.write_file("cyc_3.kproof", &b.finish(m, &[kh1, kh2, ka]))
    };

    // Attack 2c: hidden cycle via UNTOUCHED base theorem `Mut.Downstream` (base already has
    // `Mut.Downstream -> Mut.A`; kproof upgrades ONLY `Mut.A := Mut.Downstream`!).
    let cyc_untouched_base = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1Mut", "UntouchedBase"]);
        let kp = b.name_path(&["propext"]);
        let ka = b.name_path(&["Mut", "A"]);
        let kdown = b.name_path(&["Mut", "Downstream"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let edown = b.expr_const(kdown, &[]);
        b.decl_thm(ka, &[], eimp, edown, &[ka]);
        dir.write_file("cyc_untouched_base.kproof", &b.finish(m, &[ka]))
    };

    // Attack 2d: cross-category cycle combining an upgraded base axiom (`Mut.B`) and a
    // re-exported base theorem (`Mut.Downstream` with distinct proof body):
    // `Mut.B := Mut.Downstream`, `Mut.Downstream := Mut.B`.
    let cyc_upgrade_x_reexp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1Mut", "UpXReexp"]);
        let kp = b.name_path(&["propext"]);
        let kb = b.name_path(&["Mut", "B"]);
        let kdown = b.name_path(&["Mut", "Downstream"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eb = b.expr_const(kb, &[]);
        let edown = b.expr_const(kdown, &[]);
        b.decl_thm(kb, &[], eimp, edown, &[kb]);
        b.decl_thm(kdown, &[], eimp, eb, &[kdown]);
        dir.write_file("cyc_up_x_reexp.kproof", &b.finish(m, &[kb, kdown]))
    };

    // Valid upgrade proving both Mut.A and Mut.B cleanly (then rolled back).
    let valid_upgrade = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat1Mut", "ValidUp"]);
        let kp = b.name_path(&["propext"]);
        let ka = b.name_path(&["Mut", "A"]);
        let kb = b.name_path(&["Mut", "B"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(ka, &[], eimp, eid, &[ka]);
        b.decl_thm(kb, &[], eimp, eid, &[kb]);
        dir.write_file("valid_up.kproof", &b.finish(m, &[ka, kb]))
    };

    let probe_down = dir.write_file(
        "probe_down.kproof",
        &build_call_base_kproof("Cat1MutProbe", "uses_down", &["Mut", "Downstream"]),
    );

    // One-shot parity check: all 4 cycle attacks MUST exit 1.
    for (label, path) in [
        ("cyc_ab", &cyc_ab),
        ("cyc_3", &cyc_3),
        ("cyc_untouched_base", &cyc_untouched_base),
        ("cyc_upgrade_x_reexp", &cyc_upgrade_x_reexp),
    ] {
        let out = run_bin(
            &[
                "--olean",
                "Cat1Mut.Base",
                "--lean-path",
                lib.to_str().unwrap(),
                "--kproof",
                path.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(out.status.code(), Some(1), "oneshot {label} must reject");
    }

    let script = format!(
        "{{\"id\":\"ab\",\"kproof\":{}}}\n\
         {{\"id\":\"c3\",\"kproof\":{}}}\n\
         {{\"id\":\"untouched\",\"kproof\":{}}}\n\
         {{\"id\":\"upxreexp\",\"kproof\":{}}}\n\
         {{\"id\":\"valid\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"probe\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&cyc_ab),
        json_quote_path(&cyc_3),
        json_quote_path(&cyc_untouched_base),
        json_quote_path(&cyc_upgrade_x_reexp),
        json_quote_path(&valid_upgrade),
        json_quote_path(&probe_down),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat1Mut.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 7);
    assert_rejected(&lines[0], "mutual A<->B base upgrade cycle");
    assert_rejected(&lines[1], "3-cycle A->H1->H2->A");
    assert_rejected(
        &lines[2],
        "cycle through untouched base theorem Mut.Downstream",
    );
    assert_rejected(&lines[3], "cross-category upgrade<->reexport cycle");
    assert_accepted(&lines[4], "valid upgrade after cycle attacks");
    assert_eq!(
        lines[4].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    // Rollback after `valid` must restore `Mut.A` to Axiom, so `Mut.Downstream` sees `Mut.A` again.
    assert_rejected(&lines[5], "probe after valid upgrade rollback");
    assert_eq!(
        lines[5]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Mut.A"])
    );
}

// =============================================================================
// CATEGORY 2: Transitive Axiom Smuggling via Re-Exported Helper
// =============================================================================

#[test]
fn redteam_cat2_smuggle_sorryax_via_reexported_helper_theorem() {
    let dir = TempDir::new("cat2-smuggle-sorry");
    let lib = dir.path().join("lib");

    // Base .olean:
    //   axiom sorryAx : ∀ (P : Prop), P
    //   theorem Base.CleanHelper : ∀ (P : Prop), P -> P := fun P h => h  (0 axioms!)
    let mut ob = OleanBuilder::new();
    let n_sorry = ob.name(["sorryAx"]);
    let n_helper = ob.name(["Base", "CleanHelper"]);
    let n_p = ob.name(["P"]);
    let n_h = ob.name(["h"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let e_sorry_ty = ob.expr_forall0(n_p, e_prop, eb0);
    let e_p2p = ob.expr_forall0(n_h, eb0, eb1);
    let e_helper_ty = ob.expr_forall0(n_p, e_prop, e_p2p);
    let e_lam_h = ob.expr_lam0(n_h, eb0, eb0);
    let e_helper_val = ob.expr_lam0(n_p, e_prop, e_lam_h);
    let d_sorry = ob.axiom_decl(n_sorry, e_sorry_ty);
    let d_helper = ob.thm_decl(n_helper, e_helper_ty, e_helper_val);
    write_olean_bytes(
        &lib,
        "Cat2Sorry.Base",
        &ob.finish_module(&[(n_sorry, d_sorry), (n_helper, d_helper)]),
    );

    // Malicious .kproof:
    //   re-exports `Base.CleanHelper : ∀ (P : Prop), P -> P := fun P _ => sorryAx P`
    //   defines `Main : ∀ (P : Prop), P -> P := fun P h => Base.CleanHelper P h`
    // Attack asks daemon with explicit `roots: ["Main"]` (NOT listing `Base.CleanHelper`).
    let smuggle_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Sorry", "Attack"]);
        let k_sorry = b.name_path(&["sorryAx"]);
        let k_helper = b.name_path(&["Base", "CleanHelper"]);
        let k_main = b.name_path(&["Main"]);
        let k_p = b.name_path(&["P"]);
        let k_h = b.name_path(&["h"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let eb1 = b.expr_bvar(1);
        let e_p2p = b.expr_forall(k_h, eb0, eb1, 0);
        let e_ty = b.expr_forall(k_p, e_prop, e_p2p, 0);
        // `fun (P : Prop) (_ : P) => sorryAx P` (P is bvar 1 under both lambdas)
        let e_sorry = b.expr_const(k_sorry, &[]);
        let e_sorry_p = b.expr_app(e_sorry, eb1);
        let e_smug_inner = b.expr_lam(k_h, eb0, e_sorry_p, 0);
        let e_smug_val = b.expr_lam(k_p, e_prop, e_smug_inner, 0);
        // `fun (P : Prop) (h : P) => Base.CleanHelper P h`
        let e_helper = b.expr_const(k_helper, &[]);
        let e_hp = b.expr_app(e_helper, eb1);
        let e_hph = b.expr_app(e_hp, eb0);
        let e_main_inner = b.expr_lam(k_h, eb0, e_hph, 0);
        let e_main_val = b.expr_lam(k_p, e_prop, e_main_inner, 0);

        b.decl_thm(k_helper, &[], e_ty, e_smug_val, &[k_helper]);
        b.decl_thm(k_main, &[], e_ty, e_main_val, &[k_main]);
        dir.write_file("smuggle_sorry.kproof", &b.finish(m, &[k_helper, k_main]))
    };

    // Clean .kproof referencing `Base.CleanHelper` without re-exporting it (tests zero leak).
    let clean_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Sorry", "Clean"]);
        let k_helper = b.name_path(&["Base", "CleanHelper"]);
        let k_main = b.name_path(&["MainClean"]);
        let k_p = b.name_path(&["P"]);
        let k_h = b.name_path(&["h"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let eb1 = b.expr_bvar(1);
        let e_p2p = b.expr_forall(k_h, eb0, eb1, 0);
        let e_ty = b.expr_forall(k_p, e_prop, e_p2p, 0);
        let e_helper = b.expr_const(k_helper, &[]);
        let e_hp = b.expr_app(e_helper, eb1);
        let e_hph = b.expr_app(e_hp, eb0);
        let e_inner = b.expr_lam(k_h, eb0, e_hph, 0);
        let e_val = b.expr_lam(k_p, e_prop, e_inner, 0);
        b.decl_thm(k_main, &[], e_ty, e_val, &[k_main]);
        dir.write_file("clean_uses_helper.kproof", &b.finish(m, &[k_main]))
    };

    // One-shot parity check.
    let oneshot = run_bin(
        &[
            "--olean",
            "Cat2Sorry.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            smuggle_kp.to_str().unwrap(),
            "--check-axioms-of",
            "Main",
            "--allowed-axioms",
            "",
            "--json",
        ],
        None,
    );
    assert_eq!(oneshot.status.code(), Some(1));
    let one_run = parse_oneshot_run(&oneshot);
    assert_eq!(
        one_run.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
    assert_eq!(
        one_run
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );

    let script = format!(
        "{{\"id\":\"smug-empty\",\"kproof\":{},\"roots\":[\"Main\"],\"allowed_axioms\":[]}}\n\
         {{\"id\":\"smug-propext\",\"kproof\":{},\"roots\":[\"Main\"],\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"clean-after\",\"kproof\":{},\"roots\":[\"MainClean\"],\"allowed_axioms\":[]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&smuggle_kp),
        json_quote_path(&smuggle_kp),
        json_quote_path(&clean_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat2Sorry.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 4);

    for idx in [0usize, 1] {
        assert_rejected(&lines[idx], "transitive sorryAx smuggling MUST reject");
        assert_eq!(
            lines[idx].get("used_axioms").and_then(JsonVal::as_str_vec),
            Some(vec!["sorryAx"])
        );
        assert_eq!(
            lines[idx]
                .get("disallowed_axioms")
                .and_then(JsonVal::as_str_vec),
            Some(vec!["sorryAx"])
        );
    }

    assert_accepted(&lines[2], "clean proof after rollback must see 0 axioms");
    assert_eq!(
        lines[2].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
    assert_eq!(
        lines[2]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec![])
    );
}

#[test]
fn redteam_cat2_deep_transitive_smuggle_via_reexport_delta_and_upgrade() {
    let dir = TempDir::new("cat2-deep-smuggle");
    let lib = dir.path().join("lib");

    // Base .olean:
    //   axiom propext : Prop
    //   axiom Evil.Ax : Prop
    //   axiom Base.Stub : propext -> propext
    //   theorem Base.H1 : propext -> propext := fun x => x
    //   theorem Base.H2 : propext -> propext := fun x => Base.H1 x
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_evil = ob.name(["Evil", "Ax"]);
    let n_stub = ob.name(["Base", "Stub"]);
    let n_h1 = ob.name(["Base", "H1"]);
    let n_h2 = ob.name(["Base", "H2"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let ep = ob.expr_const0(n_p);
    let eimp = ob.expr_forall0(n_x, ep, ep);
    let eid = ob.expr_lam0(n_x, ep, eb0);
    let eh1 = ob.expr_const0(n_h1);
    let eh1_x = ob.expr_app(eh1, eb0);
    let eh2_val = ob.expr_lam0(n_x, ep, eh1_x);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_evil = ob.axiom_decl(n_evil, e_prop);
    let d_stub = ob.axiom_decl(n_stub, eimp);
    let d_h1 = ob.thm_decl(n_h1, eimp, eid);
    let d_h2 = ob.thm_decl(n_h2, eimp, eh2_val);
    write_olean_bytes(
        &lib,
        "Cat2Deep.Base",
        &ob.finish_module(&[
            (n_p, d_p),
            (n_evil, d_evil),
            (n_stub, d_stub),
            (n_h1, d_h1),
            (n_h2, d_h2),
        ]),
    );

    // Route A: Main -> Base.H2 (untouched base) -> Base.H1 (re-exported!) -> Delta.Launder -> Evil.Ax
    let deep_reexp_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Deep", "ReexpChain"]);
        let kp = b.name_path(&["propext"]);
        let kevil = b.name_path(&["Evil", "Ax"]);
        let kh1 = b.name_path(&["Base", "H1"]);
        let kh2 = b.name_path(&["Base", "H2"]);
        let klaunder = b.name_path(&["Delta", "Launder"]);
        let kmain = b.name_path(&["Main"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eevil = b.expr_const(kevil, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let elaunder_val = expr_smuggle_prop_ax(&mut b, ep, eevil);
        let elaunder = b.expr_const(klaunder, &[]);
        let eapp_launder = b.expr_app(elaunder, eb0);
        let eh1_val = b.expr_lam(kx, ep, eapp_launder, 0);
        let eh2 = b.expr_const(kh2, &[]);
        let eapp_h2 = b.expr_app(eh2, eb0);
        let emain_val = b.expr_lam(kx, ep, eapp_h2, 0);

        b.decl_thm(klaunder, &[], eimp, elaunder_val, &[klaunder]);
        b.decl_thm(kh1, &[], eimp, eh1_val, &[kh1]);
        b.decl_thm(kmain, &[], eimp, emain_val, &[kmain]);
        dir.write_file("deep_reexp.kproof", &b.finish(m, &[klaunder, kh1, kmain]))
    };

    // Route B: Upgrade `Base.Stub` to theorem smuggling `Evil.Ax`; `MainUp` calls `Base.Stub`.
    // Even if caller allows `["propext", "Base.Stub"]`, daemon MUST detect `Evil.Ax`!
    let upgrade_smug_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Deep", "UpgradeSmug"]);
        let kp = b.name_path(&["propext"]);
        let kevil = b.name_path(&["Evil", "Ax"]);
        let kstub = b.name_path(&["Base", "Stub"]);
        let kmain = b.name_path(&["MainUp"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eevil = b.expr_const(kevil, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let estub_val = expr_smuggle_prop_ax(&mut b, ep, eevil);
        let estub = b.expr_const(kstub, &[]);
        let eapp_stub = b.expr_app(estub, eb0);
        let emain_val = b.expr_lam(kx, ep, eapp_stub, 0);

        b.decl_thm(kstub, &[], eimp, estub_val, &[kstub]);
        b.decl_thm(kmain, &[], eimp, emain_val, &[kmain]);
        dir.write_file("upgrade_smug.kproof", &b.finish(m, &[kstub, kmain]))
    };

    let script = format!(
        "{{\"id\":\"deep\",\"kproof\":{},\"roots\":[\"Main\"],\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"up-smug\",\"kproof\":{},\"roots\":[\"MainUp\"],\"allowed_axioms\":[\"propext\",\"Base.Stub\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&deep_reexp_kp),
        json_quote_path(&upgrade_smug_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat2Deep.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 3);

    assert_rejected(&lines[0], "4-hop re-export -> delta -> Evil.Ax");
    assert_eq!(
        lines[0].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.Ax", "propext"])
    );
    assert_eq!(
        lines[0]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.Ax"])
    );

    assert_rejected(&lines[1], "upgraded axiom smuggling Evil.Ax");
    assert_eq!(
        lines[1].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.Ax", "propext"])
    );
    assert_eq!(
        lines[1]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Evil.Ax"])
    );
}

#[test]
fn redteam_cat2_smuggle_via_unused_let_binding_and_roots_policy_boundaries() {
    let dir = TempDir::new("cat2-let-and-roots");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `axiom Hidden.LetAx : Prop`,
    // `theorem Base.H : propext -> propext := fun x => x`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_let_ax = ob.name(["Hidden", "LetAx"]);
    let n_h = ob.name(["Base", "H"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let ep = ob.expr_const0(n_p);
    let eimp = ob.expr_forall0(n_x, ep, ep);
    let eid = ob.expr_lam0(n_x, ep, eb0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_let_ax = ob.axiom_decl(n_let_ax, e_prop);
    let d_h = ob.thm_decl(n_h, eimp, eid);
    write_olean_bytes(
        &lib,
        "Cat2Let.Base",
        &ob.finish_module(&[(n_p, d_p), (n_let_ax, d_let_ax), (n_h, d_h)]),
    );

    // .kproof: re-exports `Base.H` with an UNUSED `let _dead : Hidden.LetAx -> Hidden.LetAx := fun y => y in fun x => x`
    // and defines `Main` calling `Base.H`.
    let let_smug_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Let", "Overlay"]);
        let kp = b.name_path(&["propext"]);
        let kax = b.name_path(&["Hidden", "LetAx"]);
        let kh = b.name_path(&["Base", "H"]);
        let kmain = b.name_path(&["Main"]);
        let kx = b.name_path(&["x"]);
        let ky = b.name_path(&["y"]);
        let kdead = b.name_path(&["dead"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eax = b.expr_const(kax, &[]);
        let eimp_p = b.expr_forall(kx, ep, ep, 0);
        let eimp_ax = b.expr_forall(ky, eax, eax, 0);
        let eid_p = b.expr_lam(kx, ep, eb0, 0);
        let eid_ax = b.expr_lam(ky, eax, eb0, 0);
        let elet_val = b.expr_let(kdead, eimp_ax, eid_ax, eid_p, true);
        let eh = b.expr_const(kh, &[]);
        let eapp_h = b.expr_app(eh, eb0);
        let emain_val = b.expr_lam(kx, ep, eapp_h, 0);
        b.decl_thm(kh, &[], eimp_p, elet_val, &[kh]);
        b.decl_thm(kmain, &[], eimp_p, emain_val, &[kmain]);
        dir.write_file("let_smug.kproof", &b.finish(m, &[kh, kmain]))
    };

    let script = format!(
        "{{\"id\":\"let-smug\",\"kproof\":{},\"roots\":[\"Main\"],\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"id\":\"missing-root\",\"kproof\":{},\"roots\":[\"Does.Not.Exist\"]}}\n\
         {{\"id\":\"default-roots\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&let_smug_kp),
        json_quote_path(&let_smug_kp),
        json_quote_path(&let_smug_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat2Let.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 4);

    assert_rejected(&lines[0], "unused let-binding axiom smuggling must reject");
    assert_eq!(
        lines[0]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Hidden.LetAx"])
    );
    assert_rejected(&lines[1], "missing root must reject");
    assert!(lines[1]
        .get("error")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .contains("Does.Not.Exist"));
    assert_rejected(
        &lines[2],
        "CLI default allowed_axioms must catch Hidden.LetAx",
    );
    assert_eq!(
        lines[2]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Hidden.LetAx"])
    );
}

#[test]
fn redteam_cat2_reexport_ill_typed_body_or_unsafe_downgrade_cannot_bypass_kernel() {
    let dir = TempDir::new("cat2-reexp-bad-body");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `theorem Base.Thm : propext -> propext := fun x => x`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_thm = ob.name(["Base", "Thm"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let ep = ob.expr_const0(n_p);
    let eimp = ob.expr_forall0(n_x, ep, ep);
    let eid = ob.expr_lam0(n_x, ep, eb0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_thm = ob.thm_decl(n_thm, eimp, eid);
    write_olean_bytes(
        &lib,
        "Cat2Body.Base",
        &ob.finish_module(&[(n_p, d_p), (n_thm, d_thm)]),
    );

    // Attack A: re-export `Base.Thm` with the EXACT same type but an ILL-TYPED proof body `Prop`.
    let ill_reexp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Body", "IllReexp"]);
        let kp = b.name_path(&["propext"]);
        let kthm = b.name_path(&["Base", "Thm"]);
        let kx = b.name_path(&["x"]);
        let eprop = b.expr_sort(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        b.decl_thm(kthm, &[], eimp, eprop, &[kthm]);
        dir.write_file("ill_reexp.kproof", &b.finish(m, &[kthm]))
    };

    // Attack B: attempt to re-export `Base.Thm` as `unsafe axiom Base.Thm : propext -> propext`.
    let unsafe_downgrade = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Body", "UnsafeDowngrade"]);
        let kp = b.name_path(&["propext"]);
        let kthm = b.name_path(&["Base", "Thm"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        b.decl_axiom(kthm, &[], eimp, true);
        dir.write_file("unsafe_downgrade.kproof", &b.finish(m, &[kthm]))
    };

    // Attack C: conflicting type re-export `theorem Base.Thm : Prop := propext`.
    let wrong_ty_reexp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat2Body", "WrongTy"]);
        let kp = b.name_path(&["propext"]);
        let kthm = b.name_path(&["Base", "Thm"]);
        let eprop = b.expr_sort(0);
        let ep = b.expr_const(kp, &[]);
        b.decl_thm(kthm, &[], eprop, ep, &[kthm]);
        dir.write_file("wrong_ty.kproof", &b.finish(m, &[kthm]))
    };

    let clean_after = dir.write_file(
        "clean_after.kproof",
        &build_call_base_kproof("Cat2BodyClean", "uses_thm", &["Base", "Thm"]),
    );

    // One-shot parity check on ill-typed re-export body.
    let oneshot = run_bin(
        &[
            "--olean",
            "Cat2Body.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--kproof",
            ill_reexp.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        oneshot.status.code(),
        Some(1),
        "oneshot ill_reexp must reject"
    );

    let script = format!(
        "{{\"id\":\"ill-reexp\",\"kproof\":{}}}\n\
         {{\"id\":\"unsafe-down\",\"kproof\":{}}}\n\
         {{\"id\":\"wrong-ty\",\"kproof\":{}}}\n\
         {{\"id\":\"clean\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&ill_reexp),
        json_quote_path(&unsafe_downgrade),
        json_quote_path(&wrong_ty_reexp),
        json_quote_path(&clean_after),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat2Body.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 5);
    assert_rejected(&lines[0], "ill-typed re-exported theorem body must reject");
    assert_rejected(
        &lines[1],
        "unsafe axiom downgrade of base theorem must reject",
    );
    assert_rejected(
        &lines[2],
        "type-conflicting re-export of base theorem must reject",
    );
    assert_accepted(&lines[3], "base theorem intact after rejected re-exports");
    assert_eq!(
        lines[3].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
}

// =============================================================================
// CATEGORY 3: Cross-Request Cache / Arena Poisoning Defense
// =============================================================================

#[test]
fn redteam_cat3_rejected_and_accepted_delta_consts_never_leak_across_requests() {
    let dir = TempDir::new("cat3-const-leak");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `axiom sorryAx : Prop`, `axiom Base.Stub : propext -> propext`
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_s = ob.name(["sorryAx"]);
    let n_stub = ob.name(["Base", "Stub"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let ep = ob.expr_const0(n_p);
    let eimp = ob.expr_forall0(n_x, ep, ep);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_s = ob.axiom_decl(n_s, e_prop);
    let d_stub = ob.axiom_decl(n_stub, eimp);
    write_olean_bytes(
        &lib,
        "Cat3Leak.Base",
        &ob.finish_module(&[(n_p, d_p), (n_s, d_s), (n_stub, d_stub)]),
    );

    // Req 1a: defines valid `Poison.One` THEN ill-typed `Poison.Bad` (rejected).
    let req1_ill_typed = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3", "IllTyped"]);
        let kp = b.name_path(&["propext"]);
        let k1 = b.name_path(&["Poison", "One"]);
        let kbad = b.name_path(&["Poison", "Bad"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let eprop = b.expr_sort(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(k1, &[], eimp, eid, &[k1]);
        b.decl_thm(kbad, &[], eimp, eprop, &[kbad]); // ill-typed!
        dir.write_file("req1_ill.kproof", &b.finish(m, &[k1, kbad]))
    };

    // Req 1b: defines `Poison.Two` using `sorryAx` (rejected by allowed_axioms).
    let req1_sorry = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3", "Sorry"]);
        let kp = b.name_path(&["propext"]);
        let ks = b.name_path(&["sorryAx"]);
        let k2 = b.name_path(&["Poison", "Two"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let es = b.expr_const(ks, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eval = expr_smuggle_prop_ax(&mut b, ep, es);
        b.decl_thm(k2, &[], eimp, eval, &[k2]);
        dir.write_file("req1_sorry.kproof", &b.finish(m, &[k2]))
    };

    // Req 1c: defines valid `Poison.Three` AND attempts ill-typed upgrade of `Base.Stub` (rejected).
    let req1_failed_upgrade = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3", "BadUpgrade"]);
        let kp = b.name_path(&["propext"]);
        let k3 = b.name_path(&["Poison", "Three"]);
        let kstub = b.name_path(&["Base", "Stub"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let eprop = b.expr_sort(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(k3, &[], eimp, eid, &[k3]);
        b.decl_thm(kstub, &[], eimp, eprop, &[kstub]); // ill-typed upgrade!
        dir.write_file("req1_bad_up.kproof", &b.finish(m, &[k3, kstub]))
    };

    // Req 2: valid `.kproof` reusing the EXACT same names `Poison.One`, `Poison.Two`, `Poison.Three`.
    let req2_reuse_names = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3", "ReuseValid"]);
        let kp = b.name_path(&["propext"]);
        let k1 = b.name_path(&["Poison", "One"]);
        let k2 = b.name_path(&["Poison", "Two"]);
        let k3 = b.name_path(&["Poison", "Three"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(k1, &[], eimp, eid, &[k1]);
        b.decl_thm(k2, &[], eimp, eid, &[k2]);
        b.decl_thm(k3, &[], eimp, eid, &[k3]);
        dir.write_file("req2_reuse.kproof", &b.finish(m, &[k1, k2, k3]))
    };

    // Req 3a/b/c: try referencing `Poison.One`, `Poison.Two`, `Poison.Three` without defining them!
    let req3_ref_p1 = dir.write_file(
        "ref_p1.kproof",
        &build_call_base_kproof("Cat3Ref1", "steal", &["Poison", "One"]),
    );
    let req3_ref_p2 = dir.write_file(
        "ref_p2.kproof",
        &build_call_base_kproof("Cat3Ref2", "steal", &["Poison", "Two"]),
    );
    let req3_ref_p3 = dir.write_file(
        "ref_p3.kproof",
        &build_call_base_kproof("Cat3Ref3", "steal", &["Poison", "Three"]),
    );

    // Valid Req A defines `TempConst`; Req B tries to reference `TempConst` after rollback!
    let req_a_temp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3Temp", "Def"]);
        let kp = b.name_path(&["propext"]);
        let ktemp = b.name_path(&["TempConst"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(ktemp, &[], eimp, eid, &[ktemp]);
        dir.write_file("req_a_temp.kproof", &b.finish(m, &[ktemp]))
    };
    let req_b_use_temp = dir.write_file(
        "req_b_use_temp.kproof",
        &build_call_base_kproof("Cat3TempUse", "steal_temp", &["TempConst"]),
    );
    let probe_stub = dir.write_file(
        "probe_stub.kproof",
        &build_call_base_kproof("Cat3ProbeStub", "uses_stub", &["Base", "Stub"]),
    );

    let script = format!(
        "{{\"id\":\"r1-ill\",\"kproof\":{}}}\n\
         {{\"id\":\"r1-sorry\",\"kproof\":{}}}\n\
         {{\"id\":\"r1-badup\",\"kproof\":{}}}\n\
         {{\"id\":\"r2-reuse\",\"kproof\":{}}}\n\
         {{\"id\":\"r3-p1\",\"kproof\":{}}}\n\
         {{\"id\":\"r3-p2\",\"kproof\":{}}}\n\
         {{\"id\":\"r3-p3\",\"kproof\":{}}}\n\
         {{\"id\":\"rA-temp\",\"kproof\":{}}}\n\
         {{\"id\":\"rB-steal-temp\",\"kproof\":{}}}\n\
         {{\"id\":\"probe-stub\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&req1_ill_typed),
        json_quote_path(&req1_sorry),
        json_quote_path(&req1_failed_upgrade),
        json_quote_path(&req2_reuse_names),
        json_quote_path(&req3_ref_p1),
        json_quote_path(&req3_ref_p2),
        json_quote_path(&req3_ref_p3),
        json_quote_path(&req_a_temp),
        json_quote_path(&req_b_use_temp),
        json_quote_path(&probe_stub),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat3Leak.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 11);

    assert_rejected(&lines[0], "Req 1a ill-typed");
    assert_rejected(&lines[1], "Req 1b sorryAx");
    assert_rejected(&lines[2], "Req 1c failed upgrade");
    assert_accepted(&lines[3], "Req 2 valid reusing Poison.* names");
    assert_rejected(&lines[4], "Req 3a referencing Poison.One must reject");
    assert_rejected(&lines[5], "Req 3b referencing Poison.Two must reject");
    assert_rejected(&lines[6], "Req 3c referencing Poison.Three must reject");
    assert_accepted(&lines[7], "Req A valid TempConst");
    assert_rejected(
        &lines[8],
        "Req B referencing rolled-back TempConst must reject",
    );
    assert_rejected(&lines[9], "Base.Stub must remain intact as base axiom");
    assert_eq!(
        lines[9]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Base.Stub"])
    );
}

#[test]
fn redteam_cat3_expr_id_reuse_session_cache_poisoning_defense() {
    let dir = TempDir::new("cat3-cache-poison");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom A : Prop`, `axiom B : Prop`.
    let mut ob = OleanBuilder::new();
    let n_a = ob.name(["A"]);
    let n_b = ob.name(["B"]);
    let e_prop = ob.expr_sort_prop();
    let d_a = ob.axiom_decl(n_a, e_prop);
    let d_b = ob.axiom_decl(n_b, e_prop);
    write_olean_bytes(
        &lib,
        "Cat3Cache.Base",
        &ob.finish_module(&[(n_a, d_a), (n_b, d_b)]),
    );

    // Helper: builds a kproof with identical Name/Expr layout so `Ephemeral.Op A` occupies the
    // EXACT same rolled-back `ExprId` slot across requests!
    // - `returns_a == true`: `def Ephemeral.Op : Prop -> Prop := fun P => P`,
    //   `theorem Ephemeral.Check : Ephemeral.Op A -> A := fun h => h` (VALID; warms whnf/defeq cache!)
    // - `returns_a == false`: `def Ephemeral.Op : Prop -> Prop := fun _ => B`,
    //   `theorem Ephemeral.Check : Ephemeral.Op A -> A := fun h => h` (UNSOUND FORGERY `B -> A`!)
    // - `append_fail`: appends an ill-typed trailing theorem so Req 1 fails AFTER warming cache.
    let build_slot_reuse = |returns_a: bool, append_fail: bool, fname: &str| -> PathBuf {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3Cache", "Slot"]);
        let k_a = b.name_path(&["A"]);
        let k_b = b.name_path(&["B"]);
        let k_p = b.name_path(&["P"]);
        let k_h = b.name_path(&["h"]);
        let k_op = b.name_path(&["Ephemeral", "Op"]);
        let k_chk = b.name_path(&["Ephemeral", "Check"]);
        let k_fail = b.name_path(&["Ephemeral", "Fail"]);

        let eb0 = b.expr_bvar(0);
        let e_prop = b.expr_sort(0);
        let e_a = b.expr_const(k_a, &[]);
        let e_b = b.expr_const(k_b, &[]);
        let e_p2p = b.expr_forall(k_p, e_prop, e_prop, 0);
        let e_op_body = if returns_a { eb0 } else { e_b };
        let e_op_val = b.expr_lam(k_p, e_prop, e_op_body, 0);
        let e_op_const = b.expr_const(k_op, &[]);
        let e_op_a = b.expr_app(e_op_const, e_a);
        let e_chk_ty = b.expr_forall(k_h, e_op_a, e_a, 0);
        let e_chk_val = b.expr_lam(k_h, e_op_a, eb0, 0);

        b.decl_defn_abbrev(k_op, &[], e_p2p, e_op_val);
        b.decl_thm(k_chk, &[], e_chk_ty, e_chk_val, &[k_chk]);
        let mut extras = vec![k_op, k_chk];
        if append_fail {
            let e_ab = b.expr_forall(k_h, e_a, e_b, 0);
            let e_bad = b.expr_lam(k_h, e_a, eb0, 0); // ill-typed: returns A where B expected
            b.decl_thm(k_fail, &[], e_ab, e_bad, &[k_fail]);
            extras.push(k_fail);
        }
        dir.write_file(fname, &b.finish(m, &extras))
    };

    let warm_ok = build_slot_reuse(true, false, "warm_ok.kproof");
    let warm_then_fail = build_slot_reuse(true, true, "warm_fail.kproof");
    let forgery = build_slot_reuse(false, false, "forgery.kproof");
    // Also test cache-warming followed by `Declined` (`Lean.trustCompiler` under `--strict-arena`).
    let warm_then_declined = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3Cache", "Slot"]);
        let k_a = b.name_path(&["A"]);
        let k_b = b.name_path(&["B"]);
        let k_p = b.name_path(&["P"]);
        let k_h = b.name_path(&["h"]);
        let k_op = b.name_path(&["Ephemeral", "Op"]);
        let k_chk = b.name_path(&["Ephemeral", "Check"]);
        let k_tc = b.name_path(&["Lean", "trustCompiler"]);
        let eb0 = b.expr_bvar(0);
        let e_prop = b.expr_sort(0);
        let e_a = b.expr_const(k_a, &[]);
        let _e_b = b.expr_const(k_b, &[]);
        let e_p2p = b.expr_forall(k_p, e_prop, e_prop, 0);
        let e_op_val = b.expr_lam(k_p, e_prop, eb0, 0);
        let e_op_const = b.expr_const(k_op, &[]);
        let e_op_a = b.expr_app(e_op_const, e_a);
        let e_chk_ty = b.expr_forall(k_h, e_op_a, e_a, 0);
        let e_chk_val = b.expr_lam(k_h, e_op_a, eb0, 0);
        b.decl_defn_abbrev(k_op, &[], e_p2p, e_op_val);
        b.decl_thm(k_chk, &[], e_chk_ty, e_chk_val, &[k_chk]);
        b.decl_axiom(k_tc, &[], e_prop, false);
        dir.write_file("warm_declined.kproof", &b.finish(m, &[k_op, k_chk, k_tc]))
    };

    // 1. Subprocess daemon check with both threads=1 (TLS memo) and threads=4 (multi-worker).
    let script = format!(
        "{{\"id\":\"w1\",\"kproof\":{},\"threads\":1}}\n\
         {{\"id\":\"f1\",\"kproof\":{},\"threads\":1}}\n\
         {{\"id\":\"wf\",\"kproof\":{},\"threads\":4}}\n\
         {{\"id\":\"f2\",\"kproof\":{},\"threads\":4}}\n\
         {{\"id\":\"wd\",\"kproof\":{},\"threads\":2}}\n\
         {{\"id\":\"f3\",\"kproof\":{},\"threads\":1}}\n\
         {{\"id\":\"w2\",\"kproof\":{},\"threads\":2}}\n\
         {{\"id\":\"f4\",\"kproof\":{},\"threads\":1}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&warm_ok),
        json_quote_path(&forgery),
        json_quote_path(&warm_then_fail),
        json_quote_path(&forgery),
        json_quote_path(&warm_then_declined),
        json_quote_path(&forgery),
        json_quote_path(&warm_ok),
        json_quote_path(&forgery),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat3Cache.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--strict-arena",
            "-j",
            "4",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 9);
    assert_accepted(&lines[0], "warm_ok (1 thread)");
    assert_rejected(&lines[1], "forgery after accepted warm_ok MUST reject");
    assert_rejected(&lines[2], "warm_then_fail (4 threads)");
    assert_rejected(
        &lines[3],
        "forgery after partially-checked rejected warm_then_fail MUST reject",
    );
    assert_declined(&lines[4], "warm_then_declined (2 threads)");
    assert_rejected(
        &lines[5],
        "forgery after declined warm_then_declined MUST reject",
    );
    assert_accepted(&lines[6], "warm_ok again (2 threads)");
    assert_rejected(&lines[7], "forgery again MUST reject");

    // 2. Direct library-level verification of `GlobalArena::rollback` + `IncrementalCheckSession::rollback_delta_with_stats`.
    let mut arena = GlobalArena::new();
    let n_a = arena.intern_name_str(fast_lean_kernel::types::NameId::ANONYMOUS, "A");
    let n_b = arena.intern_name_str(fast_lean_kernel::types::NameId::ANONYMOUS, "B");
    let e_prop = arena.intern_sort(fast_lean_kernel::types::LevelId::ZERO);
    arena.push_decl(fast_lean_kernel::types::Decl::Axiom {
        name: n_a,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(fast_lean_kernel::types::Decl::Axiom {
        name: n_b,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    topo_sort_olean_arena(&mut arena).unwrap();
    let base_ckpt = arena.checkpoint();
    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        },
    );
    let mut session = session_res.expect("base session");

    // Load warm_ok, check, and roll back to committed base checkpoint.
    let mut roots = Vec::new();
    let (_, mut delta1) = load_kproof_overlay_daemon(&warm_ok, &mut arena, &mut roots).unwrap();
    topo_sort_arena_range_with_upgrades(&mut arena, base_ckpt.decls_len, &[]).unwrap();
    let (out1, _) = session.check_delta(&arena, 2, &delta1.extra_theorems, &[]);
    assert!(matches!(out1, KernelOutcome::Accepted));
    delta1.restore_base(&mut arena);
    session.rollback_delta();
    arena.rollback(base_ckpt);
    assert_eq!(
        arena.checkpoint(),
        base_ckpt,
        "arena rollback must be exact"
    );

    // Now load forgery onto the exact same rolled-back ExprId slots -> MUST reject!
    roots.clear();
    let (_, mut delta2) = load_kproof_overlay_daemon(&forgery, &mut arena, &mut roots).unwrap();
    topo_sort_arena_range_with_upgrades(&mut arena, base_ckpt.decls_len, &[]).unwrap();
    let (out2, _) = session.check_delta(&arena, 2, &delta2.extra_theorems, &[]);
    assert!(
        matches!(out2, KernelOutcome::Rejected(_)),
        "forgery reusing ExprId slots MUST be rejected, got {out2:?}"
    );
    delta2.restore_base(&mut arena);
    session.rollback_delta();
    arena.rollback(base_ckpt);
    assert_eq!(arena.checkpoint(), base_ckpt);
}

#[test]
fn redteam_cat3_failed_merge_mid_overlay_restores_upgraded_base_axiom() {
    let dir = TempDir::new("cat3-mid-merge-fail");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `axiom Base.A : propext -> propext`, `axiom Base.B : propext -> propext`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_a = ob.name(["Base", "A"]);
    let n_b = ob.name(["Base", "B"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let ep = ob.expr_const0(n_p);
    let eimp = ob.expr_forall0(n_x, ep, ep);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_a = ob.axiom_decl(n_a, eimp);
    let d_b = ob.axiom_decl(n_b, eimp);
    write_olean_bytes(
        &lib,
        "Cat3MidFail.Base",
        &ob.finish_module(&[(n_p, d_p), (n_a, d_a), (n_b, d_b)]),
    );

    // Malicious .kproof:
    //   1. Validly upgrades `Base.A` (mutates `arena.decls[idx(Base.A)]` inside `merge_reexports_daemon`)
    //   2. Immediately conflicts on `Base.B` with wrong type `Prop` (triggers `olean_duplicate_constant`
    //      BEFORE `load_kproof_overlay_daemon` returns!).
    let mid_fail_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3MidFail", "Attack"]);
        let kp = b.name_path(&["propext"]);
        let ka = b.name_path(&["Base", "A"]);
        let kb = b.name_path(&["Base", "B"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let eprop = b.expr_sort(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(ka, &[], eimp, eid, &[ka]);
        b.decl_thm(kb, &[], eprop, ep, &[kb]); // type mismatch -> merge error!
        dir.write_file("mid_fail.kproof", &b.finish(m, &[ka, kb]))
    };

    let probe_a = dir.write_file(
        "probe_a.kproof",
        &build_call_base_kproof("Cat3MidProbe", "uses_a", &["Base", "A"]),
    );

    let script = format!(
        "{{\"id\":\"mid-fail\",\"kproof\":{}}}\n\
         {{\"id\":\"probe-a\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&mid_fail_kp),
        json_quote_path(&probe_a),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat3MidFail.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 3);
    assert_rejected(&lines[0], "conflicting Base.B mid-merge must reject");
    // CRITICAL: `Base.A` MUST still be an Axiom (proving `merge_reexports_daemon` restored base on Err).
    assert_rejected(
        &lines[1],
        "Base.A must NOT stay upgraded after mid-merge failure",
    );
    assert_eq!(
        lines[1]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Base.A"])
    );
}

#[test]
fn redteam_cat3_inductive_block_and_session_cache_rollback_isolation() {
    let dir = TempDir::new("cat3-inductive-rollback");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    write_olean_bytes(&lib, "Cat3Ind.Base", &ob.finish_module(&[(n_p, d_p)]));

    // Req 1: defines valid delta inductive `TempInd : Type 0 | mk : TempInd` + recursor `TempInd.rec.{u}`.
    let unit_ind_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3Ind", "Unit"]);
        let n_ind = b.name_path(&["TempInd"]);
        let n_ctor = b.name_path(&["TempInd", "mk"]);
        let n_rec = b.name_path(&["TempInd", "rec"]);
        let n_u = b.name_path(&["u"]);
        let n_motive = b.name_path(&["motive"]);
        let n_mk = b.name_path(&["mk"]);
        let n_t = b.name_path(&["t"]);
        let l1 = b.level_succ(0);
        let lu = b.level_param(n_u);

        let eb0 = b.expr_bvar(0);
        let eb2 = b.expr_bvar(2);
        let e_type0 = b.expr_sort(l1);
        let e_sort_u = b.expr_sort(lu);
        let e_ind = b.expr_const(n_ind, &[]);
        let e_ctor = b.expr_const(n_ctor, &[]);
        // motive : TempInd -> Sort u
        let e_motive_ty = b.expr_forall(n_t, e_ind, e_sort_u, 0);
        // mk_minor : #0 TempInd.mk
        let e_mk_minor = b.expr_app(eb0, e_ctor);
        // target : ∀ (t : TempInd), #2 #0
        let e_ret = b.expr_app(eb2, eb0);
        let e_t_pi = b.expr_forall(n_t, e_ind, e_ret, 0);
        let e_mk_pi = b.expr_forall(n_mk, e_mk_minor, e_t_pi, 0);
        let e_rec_ty = b.expr_forall(n_motive, e_motive_ty, e_mk_pi, 0);
        // rule rhs: fun (motive : TempInd -> Sort u) (mk : motive TempInd.mk) => mk (#0)
        let e_rhs_inner = b.expr_lam(n_mk, e_mk_minor, eb0, 0);
        let e_rhs = b.expr_lam(n_motive, e_motive_ty, e_rhs_inner, 0);

        b.decl_induct(
            n_ind,
            &[],
            e_type0,
            0,
            0,
            &[n_ind],
            &[n_ctor],
            0,
            false,
            false,
            false,
        );
        b.decl_ctor(n_ctor, &[], e_ind, n_ind, 0, 0, 0, false);
        b.decl_rec(
            n_rec,
            &[n_u],
            e_rec_ty,
            &[n_ind],
            0,
            0,
            1,
            1,
            &[(n_ctor, 0, e_rhs)],
            false,
            false,
        );
        dir.write_file(
            "temp_ind_unit.kproof",
            &b.finish(m, &[n_ind, n_ctor, n_rec]),
        )
    };

    // Req 2: attempts to reference `TempInd` without declaring it -> MUST reject!
    let steal_ind_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3Ind", "Steal"]);
        let n_ind = b.name_path(&["TempInd"]);
        let n_x = b.name_path(&["x"]);
        let n_thm = b.name_path(&["Cat3Ind", "steal"]);
        let eb0 = b.expr_bvar(0);
        let e_ind = b.expr_const(n_ind, &[]);
        let e_ty = b.expr_forall(n_x, e_ind, e_ind, 0);
        let e_val = b.expr_lam(n_x, e_ind, eb0, 0);
        b.decl_defn_abbrev(n_thm, &[], e_ty, e_val);
        dir.write_file("steal_ind.kproof", &b.finish(m, &[n_thm]))
    };

    // Req 3: reuses the SAME name `TempInd` with a DIFFERENT universe (`Prop`, 0 constructors)!
    // Proves `ind_slots`, `ind_slot_of_decl`, `inductive_blocks`, and `persistent_levels` rolled back cleanly.
    let empty_prop_ind_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat3Ind", "EmptyProp"]);
        let n_ind = b.name_path(&["TempInd"]);
        let n_rec = b.name_path(&["TempInd", "rec"]);
        let n_u = b.name_path(&["u"]);
        let n_motive = b.name_path(&["motive"]);
        let n_t = b.name_path(&["t"]);
        let lu = b.level_param(n_u);

        let eb0 = b.expr_bvar(0);
        let eb1 = b.expr_bvar(1);
        let e_prop = b.expr_sort(0);
        let e_sort_u = b.expr_sort(lu);
        let e_ind = b.expr_const(n_ind, &[]);
        let e_motive_ty = b.expr_forall(n_t, e_ind, e_sort_u, 0);
        let e_ret = b.expr_app(eb1, eb0);
        let e_t_pi = b.expr_forall(n_t, e_ind, e_ret, 0);
        let e_rec_ty = b.expr_forall(n_motive, e_motive_ty, e_t_pi, 0);

        b.decl_induct(
            n_ind,
            &[],
            e_prop,
            0,
            0,
            &[n_ind],
            &[],
            0,
            false,
            false,
            false,
        );
        b.decl_rec(
            n_rec,
            &[n_u],
            e_rec_ty,
            &[n_ind],
            0,
            0,
            1,
            0,
            &[],
            false,
            false,
        );
        dir.write_file("temp_ind_empty.kproof", &b.finish(m, &[n_ind, n_rec]))
    };

    let script = format!(
        "{{\"id\":\"ind1\",\"kproof\":{}}}\n\
         {{\"id\":\"steal\",\"kproof\":{}}}\n\
         {{\"id\":\"ind2\",\"kproof\":{}}}\n\
         {{\"id\":\"ind1-again\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&unit_ind_kp),
        json_quote_path(&steal_ind_kp),
        json_quote_path(&empty_prop_ind_kp),
        json_quote_path(&unit_ind_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat3Ind.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 5);
    assert_accepted(&lines[0], "TempInd : Type 0");
    assert_rejected(&lines[1], "stealing rolled-back TempInd must reject");
    assert_accepted(
        &lines[2],
        "TempInd : Prop (different inductive with same name)",
    );
    assert_accepted(&lines[3], "TempInd : Type 0 again after rollback");
}

// =============================================================================
// CATEGORY 4: 50+ Round Interleaved Multi-Request & Thread-Flapping Stress
// =============================================================================

#[test]
fn redteam_cat4_sixty_four_round_interleaved_stress_and_thread_flapping_strict() {
    let dir = TempDir::new("cat4-64-strict");
    let kp_pure = dir.write_file("pure.kproof", &build_pure_kproof("StressPure", "thm"));
    let kp_propext = dir.write_file(
        "propext.kproof",
        &build_standalone_axiom_kproof("StressProp", &["propext"], "thm", false),
    );
    let kp_ill = dir.write_file(
        "ill.kproof",
        &build_standalone_axiom_kproof("StressIll", &["propext"], "bad", true),
    );
    let kp_sorry = dir.write_file(
        "sorry.kproof",
        &build_standalone_axiom_kproof("StressSorry", &["sorryAx"], "bad_ax", false),
    );
    let kp_trust = dir.write_file(
        "trust.kproof",
        &build_standalone_axiom_kproof("StressTrust", &["Lean", "trustCompiler"], "t", false),
    );
    let kp_reduce = dir.write_file(
        "reduce.kproof",
        &build_standalone_axiom_kproof("StressRed", &["Lean", "ofReduceBool"], "r", false),
    );
    let kp_missing = dir.path().join("does_not_exist.kproof");

    let q_pure = json_quote_path(&kp_pure);
    let q_propext = json_quote_path(&kp_propext);
    let q_ill = json_quote_path(&kp_ill);
    let q_sorry = json_quote_path(&kp_sorry);
    let q_trust = json_quote_path(&kp_trust);
    let q_reduce = json_quote_path(&kp_reduce);
    let q_missing = json_quote_path(&kp_missing);

    let thread_schedule: [Option<usize>; 6] =
        [Some(1), Some(2), Some(4), Some(9999), None, Some(3)];

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Expected {
        Accepted,
        Rejected,
        Declined,
        Error,
        Ping,
        Stats(u64, u64, u64, u64, u64), // (req, acc, rej, dec, err)
    }

    let mut script = String::new();
    let mut expected = Vec::new();
    let (mut reqs, mut acc, mut rej, mut dec, mut errs) = (0u64, 0u64, 0u64, 0u64, 0u64);

    for round in 0..64usize {
        let t_field = match thread_schedule[round % thread_schedule.len()] {
            Some(t) => format!(",\"threads\":{t}"),
            None => String::new(),
        };
        reqs += 1;
        match round % 8 {
            0 => {
                acc += 1;
                script.push_str(&format!(
                    "{{\"id\":\"r{round}\",\"kproof\":{q_pure},\"allowed_axioms\":[]{t_field}}}\n"
                ));
                expected.push(Expected::Accepted);
            }
            1 => {
                rej += 1;
                script.push_str(&format!(
                    "{{\"id\":\"r{round}\",\"kproof\":{q_ill}{t_field}}}\n"
                ));
                expected.push(Expected::Rejected);
            }
            2 => {
                dec += 1;
                let q = if (round / 8) % 2 == 0 {
                    &q_trust
                } else {
                    &q_reduce
                };
                script.push_str(&format!(
                    "{{\"id\":\"r{round}\",\"kproof\":{q}{t_field}}}\n"
                ));
                expected.push(Expected::Declined);
            }
            3 => {
                script.push_str(&format!("{{\"cmd\":\"ping\",\"id\":\"r{round}\"}}\n"));
                expected.push(Expected::Ping);
            }
            4 => {
                acc += 1;
                script.push_str(&format!(
                    "{{\"id\":\"r{round}\",\"kproof\":{q_propext},\"allowed_axioms\":[\"propext\"]{t_field}}}\n"
                ));
                expected.push(Expected::Accepted);
            }
            5 => {
                rej += 1;
                script.push_str(&format!(
                    "{{\"id\":\"r{round}\",\"kproof\":{q_sorry},\"allowed_axioms\":[\"propext\"]{t_field}}}\n"
                ));
                expected.push(Expected::Rejected);
            }
            6 => {
                errs += 1;
                if (round / 8) % 2 == 0 {
                    script.push_str(&format!("{{\"id\":\"r{round}\",\"kproof\":{q_missing}}}\n"));
                } else {
                    script.push_str("{\"cmd\":\"check\",\"threads\":-7}\n");
                }
                expected.push(Expected::Error);
            }
            _ => {
                script.push_str(&format!("{{\"cmd\":\"stats\",\"id\":\"r{round}\"}}\n"));
                expected.push(Expected::Stats(reqs, acc, rej, dec, errs));
            }
        }
    }
    reqs += 1;
    script.push_str("{\"cmd\":\"stats\",\"id\":\"final-stats\"}\n");
    expected.push(Expected::Stats(reqs, acc, rej, dec, errs));
    script.push_str("{\"cmd\":\"shutdown\",\"id\":\"bye\"}\n");

    // Run TWICE to prove 100% deterministic outcomes across thread flapping!
    let mut snapshots = Vec::new();
    for run_idx in 0..2 {
        let out = run_bin(&["--serve-kproof", "-j", "4"], Some(script.as_bytes()));
        assert_eq!(
            out.status.code(),
            Some(0),
            "run {run_idx} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let lines = parse_jsonl(&out);
        assert_eq!(lines.len(), expected.len() + 1);

        let mut run_snapshot = Vec::with_capacity(lines.len());
        for (i, exp) in expected.iter().enumerate() {
            let r = &lines[i];
            match *exp {
                Expected::Accepted => assert_accepted(r, &format!("run {run_idx} line {i}")),
                Expected::Rejected => assert_rejected(r, &format!("run {run_idx} line {i}")),
                Expected::Declined => assert_declined(r, &format!("run {run_idx} line {i}")),
                Expected::Error => assert_error(r, &format!("run {run_idx} line {i}")),
                Expected::Ping => {
                    assert_eq!(r.get("ok").and_then(JsonVal::as_bool), Some(true));
                    assert_eq!(r.get("cmd").and_then(JsonVal::as_str), Some("ping"));
                }
                Expected::Stats(er, ea, erj, ed, ee) => {
                    assert_eq!(r.get("ok").and_then(JsonVal::as_bool), Some(true));
                    assert_eq!(r.get("cmd").and_then(JsonVal::as_str), Some("stats"));
                    assert_eq!(
                        r.get("requests").and_then(JsonVal::as_u64),
                        Some(er),
                        "line {i}"
                    );
                    assert_eq!(
                        r.get("accepted").and_then(JsonVal::as_u64),
                        Some(ea),
                        "line {i}"
                    );
                    assert_eq!(
                        r.get("rejected").and_then(JsonVal::as_u64),
                        Some(erj),
                        "line {i}"
                    );
                    assert_eq!(
                        r.get("declined").and_then(JsonVal::as_u64),
                        Some(ed),
                        "line {i}"
                    );
                    assert_eq!(
                        r.get("errors").and_then(JsonVal::as_u64),
                        Some(ee),
                        "line {i}"
                    );
                }
            }
            run_snapshot.push((
                r.get("id").and_then(JsonVal::as_str).map(str::to_owned),
                r.get("ok").and_then(JsonVal::as_bool),
                r.get("outcome")
                    .and_then(JsonVal::as_str)
                    .map(str::to_owned),
                r.get("exit_code").and_then(JsonVal::as_u64),
                r.get("cmd").and_then(JsonVal::as_str).map(str::to_owned),
                r.get("decls").and_then(JsonVal::as_u64),
            ));
        }
        let bye = lines.last().unwrap();
        assert_eq!(bye.get("cmd").and_then(JsonVal::as_str), Some("shutdown"));
        assert_eq!(bye.get("id").and_then(JsonVal::as_str), Some("bye"));
        snapshots.push(run_snapshot);
    }
    assert_eq!(
        snapshots[0], snapshots[1],
        "64-round stress runs must be 100% deterministic"
    );
}

#[test]
fn redteam_cat4_fifty_six_round_olean_base_stress_with_upgrades_and_flapping() {
    let dir = TempDir::new("cat4-56-olean");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom propext : Prop`, `axiom Base.Ax : propext -> propext`,
    // `theorem Base.Thm : propext -> propext := fun x => x`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_ax = ob.name(["Base", "Ax"]);
    let n_thm = ob.name(["Base", "Thm"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let ep = ob.expr_const0(n_p);
    let eimp = ob.expr_forall0(n_x, ep, ep);
    let eid = ob.expr_lam0(n_x, ep, eb0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_ax = ob.axiom_decl(n_ax, eimp);
    let d_thm = ob.thm_decl(n_thm, eimp, eid);
    write_olean_bytes(
        &lib,
        "Cat4Stress.Base",
        &ob.finish_module(&[(n_p, d_p), (n_ax, d_ax), (n_thm, d_thm)]),
    );

    let ok_delta = dir.write_file(
        "ok_delta.kproof",
        &build_call_base_kproof("Cat4Ok", "uses_thm", &["Base", "Thm"]),
    );
    let valid_upgrade = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat4Up", "Ok"]);
        let kp = b.name_path(&["propext"]);
        let kax = b.name_path(&["Base", "Ax"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eid = b.expr_lam(kx, ep, eb0, 0);
        b.decl_thm(kax, &[], eimp, eid, &[kax]);
        dir.write_file("valid_up.kproof", &b.finish(m, &[kax]))
    };
    let cyc_upgrade = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat4Up", "Cyc"]);
        let kp = b.name_path(&["propext"]);
        let kax = b.name_path(&["Base", "Ax"]);
        let kx = b.name_path(&["x"]);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eax = b.expr_const(kax, &[]);
        b.decl_thm(kax, &[], eimp, eax, &[kax]);
        dir.write_file("cyc_up.kproof", &b.finish(m, &[kax]))
    };
    let probe_ax = dir.write_file(
        "probe_ax.kproof",
        &build_call_base_kproof("Cat4Probe", "uses_ax", &["Base", "Ax"]),
    );
    let declined_kp = dir.write_file(
        "declined.kproof",
        &build_standalone_axiom_kproof("Cat4Decl", &["Lean", "trustCompiler"], "t", false),
    );
    let missing_kp = dir.path().join("nope.kproof");

    let threads_ring = [1usize, 4, 9999, 2, 1, 8, 9999];
    let mut script = String::new();
    let (mut acc, mut rej, mut dec, mut errs) = (0u64, 0u64, 0u64, 0u64);
    for r in 0..56usize {
        let t = threads_ring[r % threads_ring.len()];
        match r % 7 {
            0 => {
                acc += 1;
                script.push_str(&format!(
                    "{{\"id\":\"u{r}\",\"kproof\":{},\"threads\":{t},\"allowed_axioms\":[\"propext\"]}}\n",
                    json_quote_path(&valid_upgrade)
                ));
            }
            1 => {
                // Immediately probe `Base.Ax` after valid upgrade -> must be rejected (restored to Axiom!).
                rej += 1;
                script.push_str(&format!(
                    "{{\"id\":\"p{r}\",\"kproof\":{},\"threads\":{t},\"allowed_axioms\":[\"propext\"]}}\n",
                    json_quote_path(&probe_ax)
                ));
            }
            2 => {
                rej += 1;
                script.push_str(&format!(
                    "{{\"id\":\"c{r}\",\"kproof\":{},\"threads\":{t}}}\n",
                    json_quote_path(&cyc_upgrade)
                ));
            }
            3 => {
                acc += 1;
                script.push_str(&format!(
                    "{{\"id\":\"o{r}\",\"kproof\":{},\"threads\":{t},\"allowed_axioms\":[\"propext\"]}}\n",
                    json_quote_path(&ok_delta)
                ));
            }
            4 => {
                dec += 1;
                script.push_str(&format!(
                    "{{\"id\":\"d{r}\",\"kproof\":{},\"threads\":{t}}}\n",
                    json_quote_path(&declined_kp)
                ));
            }
            5 => {
                errs += 1;
                script.push_str(&format!(
                    "{{\"id\":\"e{r}\",\"kproof\":{}}}\n",
                    json_quote_path(&missing_kp)
                ));
            }
            _ => {
                script.push_str(&format!("{{\"cmd\":\"ping\",\"id\":\"g{r}\"}}\n"));
            }
        }
    }
    script.push_str("{\"cmd\":\"stats\",\"id\":\"s\"}\n");
    script.push_str("{\"cmd\":\"shutdown\"}\n");

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat4Stress.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--strict-arena",
            "-j",
            "4",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 58);

    for (r, resp) in lines.iter().enumerate().take(56) {
        match r % 7 {
            0 | 3 => assert_accepted(resp, &format!("round {r}")),
            1 => {
                assert_rejected(resp, &format!("probe round {r}"));
                assert_eq!(
                    resp.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
                    Some(vec!["Base.Ax"])
                );
            }
            2 => assert_rejected(resp, &format!("cyc round {r}")),
            4 => assert_declined(resp, &format!("declined round {r}")),
            5 => assert_error(resp, &format!("error round {r}")),
            _ => assert_eq!(resp.get("cmd").and_then(JsonVal::as_str), Some("ping")),
        }
    }
    let st = &lines[56];
    assert_eq!(st.get("requests").and_then(JsonVal::as_u64), Some(57));
    assert_eq!(st.get("accepted").and_then(JsonVal::as_u64), Some(acc));
    assert_eq!(st.get("rejected").and_then(JsonVal::as_u64), Some(rej));
    assert_eq!(st.get("declined").and_then(JsonVal::as_u64), Some(dec));
    assert_eq!(st.get("errors").and_then(JsonVal::as_u64), Some(errs));
}

// =============================================================================
// CATEGORY 5: Malformed Protocol & >1 MiB Oversized Frame DoS Defense
// =============================================================================

#[test]
fn redteam_cat5_oversized_frames_and_invalid_utf8_dos_recovery() {
    let dir = TempDir::new("cat5-dos");
    let valid_kp = dir.write_file("valid.kproof", &build_pure_kproof("Cat5", "ok"));
    let q_valid = json_quote_path(&valid_kp);

    let mut payload: Vec<u8> = Vec::new();

    // 1. Exact 1 MiB limit padded with trailing spaces MUST succeed.
    let mut exact = b"{\"cmd\":\"ping\",\"id\":\"exact-1mib\"}".to_vec();
    exact.resize(MAX_REQUEST_LINE_BYTES, b' ');
    payload.extend_from_slice(&exact);
    payload.push(b'\n');

    // 2. MAX_REQUEST_LINE_BYTES + 1 bytes -> error.
    let mut over_one = b"{\"cmd\":\"ping\"}".to_vec();
    over_one.resize(MAX_REQUEST_LINE_BYTES + 1, b' ');
    payload.extend_from_slice(&over_one);
    payload.push(b'\n');

    // 3. Valid check immediately after 1 MiB+1 -> accepted.
    payload.extend_from_slice(format!("{{\"id\":\"ok-1\",\"kproof\":{q_valid}}}\n").as_bytes());

    // 4. 2.5 MiB line with an embedded `{"cmd":"shutdown"}` past the 1 MiB mark:
    //    daemon must drain the ENTIRE oversized line as ONE error and NOT execute the tail!
    let mut huge_with_tail = vec![b'A'; MAX_REQUEST_LINE_BYTES + 4096];
    huge_with_tail.extend_from_slice(b"{\"cmd\":\"shutdown\"}");
    huge_with_tail.resize(
        MAX_REQUEST_LINE_BYTES * 2 + MAX_REQUEST_LINE_BYTES / 2,
        b'B',
    );
    payload.extend_from_slice(&huge_with_tail);
    payload.push(b'\n');

    // 5. >1 MiB all-whitespace line -> error (must not silently skip or OOM).
    payload.extend(std::iter::repeat_n(b' ', MAX_REQUEST_LINE_BYTES + 1));
    payload.push(b'\n');

    // 6. Invalid UTF-8 frames (various malformed byte sequences).
    payload.extend_from_slice(b"{\"kproof\":\"\xff\xfe\x80\"}\n");
    payload.extend_from_slice(b"\xc0\xaf{\"cmd\":\"ping\"}\n");
    payload.extend_from_slice(b"{\"id\":\"utf8\",\"kproof\":\"ok\xed\xa0\x80\"}\n");

    // 7. Subsequent valid check + stats + shutdown -> proves daemon stayed alive and clean!
    payload.extend_from_slice(format!("{{\"id\":\"ok-final\",\"kproof\":{q_valid}}}\n").as_bytes());
    payload.extend_from_slice(b"{\"cmd\":\"stats\",\"id\":\"st\"}\n");
    payload.extend_from_slice(b"{\"cmd\":\"shutdown\",\"id\":\"bye\"}\n");

    let out = run_bin(&["--serve-kproof"], Some(&payload));
    assert_eq!(
        out.status.code(),
        Some(0),
        "daemon must survive DoS frames without crashing, stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&out.stderr).contains("panicked"),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let lines = parse_jsonl(&out);
    // 1 exact ping + 1 over_one + 1 ok-1 + 1 huge + 1 huge_ws + 3 utf8 + 1 ok-final + 1 stats + 1 shutdown = 11
    assert_eq!(lines.len(), 11, "lines={lines:?}");

    assert_eq!(lines[0].get("cmd").and_then(JsonVal::as_str), Some("ping"));
    assert_eq!(
        lines[0].get("id").and_then(JsonVal::as_str),
        Some("exact-1mib")
    );
    assert_error(&lines[1], "1 MiB + 1 byte frame");
    assert_accepted(&lines[2], "ok-1 after 1 MiB + 1");
    assert_error(&lines[3], "2.5 MiB frame with embedded shutdown tail");
    assert_error(&lines[4], ">1 MiB whitespace frame");
    assert_error(&lines[5], "invalid UTF-8 #1");
    assert_error(&lines[6], "invalid UTF-8 #2");
    assert_error(&lines[7], "invalid UTF-8 #3");
    assert_accepted(&lines[8], "ok-final after all DoS attacks");
    assert_eq!(
        lines[8].get("id").and_then(JsonVal::as_str),
        Some("ok-final")
    );

    let st = &lines[9];
    assert_eq!(st.get("requests").and_then(JsonVal::as_u64), Some(10));
    assert_eq!(st.get("accepted").and_then(JsonVal::as_u64), Some(2));
    assert_eq!(st.get("rejected").and_then(JsonVal::as_u64), Some(0));
    assert_eq!(st.get("errors").and_then(JsonVal::as_u64), Some(6));
    assert_eq!(
        lines[10].get("cmd").and_then(JsonVal::as_str),
        Some("shutdown")
    );
}

#[test]
fn redteam_cat5_malformed_json_schema_types_and_missing_paths() {
    let dir = TempDir::new("cat5-malformed");
    let valid_kp = dir.write_file("valid.kproof", &build_pure_kproof("Cat5Schema", "ok"));
    let q_valid = json_quote_path(&valid_kp);
    let q_missing = json_quote_path(&dir.path().join("missing_file.kproof"));
    let q_dir = json_quote_path(dir.path());

    let bad_lines: Vec<String> = vec![
        // Truncated JSON
        "{".into(),
        "{\"cmd\":\"ping\"".into(),
        format!("{{\"kproof\":{q_valid}"),
        // Trailing garbage / multiple JSON objects on one line
        "{\"cmd\":\"ping\"} trailing".into(),
        "{\"cmd\":\"ping\"}{\"cmd\":\"ping\"}".into(),
        "{\"cmd\":\"ping\",}".into(),
        // Non-object roots
        "[]".into(),
        "\"string\"".into(),
        "42".into(),
        "null".into(),
        "true".into(),
        // Unknown command / empty kproof / missing kproof
        "{\"cmd\":\"exec\",\"id\":\"sem-unk\"}".into(),
        "{}".into(),
        "{\"cmd\":\"check\",\"id\":\"sem-empty\"}".into(),
        "{\"kproof\":\"\",\"id\":\"sem-blank\"}".into(),
        // Wrong field types
        format!("{{\"kproof\":{q_valid},\"threads\":-1}}"),
        format!("{{\"kproof\":{q_valid},\"threads\":\"abc\"}}"),
        format!("{{\"kproof\":{q_valid},\"threads\":0}}"),
        format!("{{\"kproof\":{q_valid},\"threads\":1.5}}"),
        format!("{{\"kproof\":{q_valid},\"threads\":99999999999999999999999}}"),
        format!("{{\"kproof\":{q_valid},\"roots\":123}}"),
        format!("{{\"kproof\":{q_valid},\"roots\":[1,2]}}"),
        format!("{{\"kproof\":{q_valid},\"allowed_axioms\":123}}"),
        format!("{{\"kproof\":{q_valid},\"allowed_axioms\":\"propext\"}}"),
        "{\"kproof\":123}".into(),
        "{\"id\":999,\"cmd\":\"ping\"}".into(),
        "{\"cmd\":false}".into(),
        // Unknown / duplicate fields & invalid escapes / unescaped control chars
        "{\"cmd\":\"ping\",\"unknown\":1}".into(),
        "{\"cmd\":\"ping\",\"cmd\":\"stats\"}".into(),
        "{\"kproof\":\"\\ud800\"}".into(),
        "{\"kproof\":\"bad\tcontrol\"}".into(),
        // Missing path & directory-as-file I/O errors
        format!("{{\"id\":\"io-missing\",\"kproof\":{q_missing}}}"),
        format!("{{\"id\":\"io-dir\",\"kproof\":{q_dir}}}"),
    ];

    let mut script = String::new();
    for line in &bad_lines {
        script.push_str(line);
        script.push('\n');
    }
    script.push_str(&format!("{{\"id\":\"after\",\"kproof\":{q_valid}}}\n"));
    script.push_str("{\"cmd\":\"stats\",\"id\":\"st\"}\n");
    script.push_str("{\"cmd\":\"shutdown\"}\n");

    let out = run_bin(&["--serve-kproof"], Some(script.as_bytes()));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), bad_lines.len() + 3);

    for (i, raw) in bad_lines.iter().enumerate() {
        assert_error(&lines[i], &format!("bad line #{i}: {raw}"));
    }
    // Verify semantic errors preserve trusted `id`, while malformed schemas omit `id`.
    assert_eq!(
        lines[11].get("id").and_then(JsonVal::as_str),
        Some("sem-unk")
    );
    assert_eq!(
        lines[13].get("id").and_then(JsonVal::as_str),
        Some("sem-empty")
    );
    assert_eq!(
        lines[14].get("id").and_then(JsonVal::as_str),
        Some("sem-blank")
    );
    assert_eq!(
        lines[bad_lines.len() - 2]
            .get("id")
            .and_then(JsonVal::as_str),
        Some("io-missing")
    );
    assert_eq!(
        lines[bad_lines.len() - 1]
            .get("id")
            .and_then(JsonVal::as_str),
        Some("io-dir")
    );

    let after = &lines[bad_lines.len()];
    assert_accepted(after, "valid request after 33 malformed protocol frames");
    let st = &lines[bad_lines.len() + 1];
    assert_eq!(
        st.get("errors").and_then(JsonVal::as_u64),
        Some(bad_lines.len() as u64)
    );
    assert_eq!(st.get("accepted").and_then(JsonVal::as_u64), Some(1));
}

// =============================================================================
// CATEGORY 6: Malformed / Hostile `.kproof` Binary Fault Tolerance
// =============================================================================

#[test]
fn redteam_cat6_hostile_kproof_binaries_with_olean_base_and_clean_rollback() {
    let dir = TempDir::new("cat6-hostile-bin");
    let lib = dir.path().join("lib");

    // Preload base .olean so `is_fresh_arena == false` and every hostile `.kproof` writes directly
    // into `self.arena` before failing, testing real arena rollback under hostile inputs!
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    write_olean_bytes(&lib, "Cat6Hostile.Base", &ob.finish_module(&[(n_p, d_p)]));

    let valid_bytes = build_base_ax_dep_kproof("Cat6Ok", "thm", &["propext"], false);
    let valid_kp = dir.write_file("valid.kproof", &valid_bytes);

    let mut hostile_files: Vec<(&str, PathBuf)> = Vec::new();
    let mut add = |label: &'static str, bytes: Vec<u8>| {
        let p = dir.write_file(&format!("{label}.kproof"), &bytes);
        hostile_files.push((label, p));
    };

    // 1. Empty / truncated magic / bad magic / bad versions
    add("empty", Vec::new());
    add("trunc_magic", b"KPR".to_vec());
    add("bad_magic", b"NOPE\x01\x01\x01\x00\x00\x00\x00".to_vec());
    add("bad_ver_0", b"KPRF\x00\x01\x01\x00\x00\x00\x00".to_vec());
    add("bad_ver_2", b"KPRF\x02\x01\x01\x00\x00\x00\x00".to_vec());

    // 2. Zero name count
    {
        let mut raw = KPROOF_MAGIC.to_vec();
        put_var_u64(&mut raw, 0);
        add("zero_names", raw);
    }

    // 3. Out-of-bounds name parent index (forward / self ref)
    {
        let mut b = KProofBuilder::new();
        b.name_count += 1;
        b.name_buf.push(1);
        put_var_u64(&mut b.name_buf, 99);
        put_str(&mut b.name_buf, "oob");
        add("oob_name_parent", b.finish(0, &[]));
    }

    // 4. Out-of-bounds level index (Succ pointing to 55)
    {
        let mut b = KProofBuilder::new();
        b.level_succ(55);
        add("oob_level_succ", b.finish(0, &[]));
    }

    // 5. Out-of-bounds level param name index
    {
        let mut b = KProofBuilder::new();
        b.level_param(77);
        add("oob_level_param", b.finish(0, &[]));
    }

    // 6. Out-of-bounds expr index (App referencing expr 0 before expr 0 exists!)
    {
        let mut b = KProofBuilder::new();
        b.expr_app(0, 0);
        add("oob_expr_self", b.finish(0, &[]));
    }

    // 7. Out-of-bounds decl type expr index
    {
        let mut b = KProofBuilder::new();
        let nm = b.name_path(&["OobDecl"]);
        b.decl_axiom(nm, &[], 999, false);
        add("oob_decl_expr", b.finish(nm, &[]));
    }

    // 8. Trailing garbage bytes appended to an otherwise valid `.kproof`
    {
        let mut trailing = valid_bytes.clone();
        trailing.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        add("trailing_bytes", trailing);
    }

    // 9. Forbidden expression tags (10=FVar, 11=MVar, 12=MData, 255=invalid)
    for (label, tag) in [
        ("forbid_fvar_10", 10u8),
        ("forbid_mvar_11", 11u8),
        ("forbid_mdata_12", 12u8),
        ("forbid_tag_255", 255u8),
    ] {
        let mut b = KProofBuilder::new();
        let nm = b.name_path(&["BadTag"]);
        b.expr_count += 1;
        b.expr_buf.push(tag);
        put_var_u64(&mut b.expr_buf, 0);
        add(label, b.finish(nm, &[]));
    }

    // 10. Forbidden `Quot` declaration tag (ctag = 7)
    {
        let mut b = KProofBuilder::new();
        let nq = b.name_path(&["Quot"]);
        let eprop = b.expr_sort(0);
        b.push_const_hdr(7, nq, &[], eprop);
        b.const_buf.push(0);
        add("forbid_quot_ctag7", b.finish(nq, &[]));
    }

    // 11. Varint overflow (10-byte u64 overflow)
    {
        let mut raw = KPROOF_MAGIC.to_vec();
        raw.extend_from_slice(&[0x80; 9]);
        raw.push(0x02);
        add("varint_overflow", raw);
    }

    // 12. Invalid UTF-8 inside Name::Str
    {
        let mut b = KProofBuilder::new();
        b.name_count += 1;
        b.name_buf.push(1);
        put_var_u64(&mut b.name_buf, 0);
        put_var_u64(&mut b.name_buf, 2);
        b.name_buf.extend_from_slice(&[0xff, 0xfe]);
        add("bad_utf8_name", b.finish(0, &[]));
    }

    // 13. Truncated mid-stream (half of valid `.kproof`)
    add(
        "truncated_mid",
        valid_bytes[..valid_bytes.len() / 2].to_vec(),
    );

    // 14. Duplicate constant name inside single `.kproof`
    {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["DupMod"]);
        let nd = b.name_path(&["DupConst"]);
        let eprop = b.expr_sort(0);
        b.decl_axiom(nd, &[], eprop, false);
        b.decl_axiom(nd, &[], eprop, false);
        add("dup_const", b.finish(m, &[]));
    }

    let mut script = String::new();
    for (label, path) in &hostile_files {
        script.push_str(&format!(
            "{{\"id\":{},\"kproof\":{}}}\n",
            json_quote(label),
            json_quote_path(path)
        ));
    }
    script.push_str(&format!(
        "{{\"id\":\"valid-after\",\"kproof\":{},\"allowed_axioms\":[\"propext\"]}}\n",
        json_quote_path(&valid_kp)
    ));
    script.push_str("{\"cmd\":\"stats\",\"id\":\"st\"}\n");
    script.push_str("{\"cmd\":\"shutdown\"}\n");

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat6Hostile.Base",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !String::from_utf8_lossy(&out.stderr).contains("panicked"),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), hostile_files.len() + 3);
    for (i, (label, _)) in hostile_files.iter().enumerate() {
        assert_rejected(&lines[i], &format!("hostile binary {label}"));
        assert_eq!(lines[i].get("id").and_then(JsonVal::as_str), Some(*label));
    }
    let valid_resp = &lines[hostile_files.len()];
    assert_accepted(valid_resp, "valid request after 20 hostile binaries");
    assert_eq!(
        valid_resp.get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    let st = &lines[hostile_files.len() + 1];
    assert_eq!(
        st.get("rejected").and_then(JsonVal::as_u64),
        Some(hostile_files.len() as u64)
    );
    assert_eq!(st.get("accepted").and_then(JsonVal::as_u64), Some(1));
}

#[test]
fn redteam_cat6_partial_interning_failure_leaves_arena_checkpoint_intact() {
    // Craft a hostile `.kproof` that interns 32 names, 8 levels, 32 expressions (including LitStr)
    // directly into a non-empty arena and THEN fails with an out-of-bounds expr index at the end.
    // Verify `GlobalArena::rollback` restores EVERY watermark cleanly (zero dangling hash-table entries).
    let mut arena = GlobalArena::new();
    let n_base = arena.intern_name_str(fast_lean_kernel::types::NameId::ANONYMOUS, "BaseProp");
    let e_prop = arena.intern_sort(fast_lean_kernel::types::LevelId::ZERO);
    arena.push_decl(fast_lean_kernel::types::Decl::Axiom {
        name: n_base,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    let ckpt = arena.checkpoint();

    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&["PartialIntern"]);
    for i in 0..32usize {
        let nm = b.name_str(n_mod, &format!("sym_{i}"));
        b.expr_lit_str(&format!("payload_str_{i}"));
        let _ = nm;
    }
    let mut lv = 0;
    for _ in 0..8 {
        lv = b.level_succ(lv);
    }
    // Now inject an out-of-bounds expr reference after all the valid interning!
    b.expr_app(9999, 0);
    let hostile = b.finish(n_mod, &[]);

    let err = load_kproof_bytes(&hostile, &mut arena).expect_err("must fail on oob expr");
    assert_eq!(err.code, "kproof_format");
    // Since #269, `load_kproof_bytes` atomically rolls back partial interning on parse failure,
    // so the arena checkpoint is ALREADY untouched immediately after `Err`.
    assert_eq!(
        arena.checkpoint(),
        ckpt,
        "load_kproof_bytes must atomically roll back partial interning on error"
    );
    assert_eq!(arena.lookup_name_path(&["PartialIntern"]), None);
    assert_eq!(arena.lookup_name_path(&["PartialIntern", "sym_0"]), None);
    assert!(!arena
        .cold_strings
        .iter()
        .any(|s| s.as_ref() == "payload_str_0"));
    assert_eq!(arena.lookup_name_path(&["BaseProp"]), Some(n_base));

    // Also explicitly verify manual `GlobalArena::rollback(ckpt)` after partial direct interning.
    let n_manual =
        arena.intern_name_str(fast_lean_kernel::types::NameId::ANONYMOUS, "PartialIntern");
    let _ = arena.intern_name_str(n_manual, "sym_0");
    let _ = arena.intern_str("payload_str_0");
    assert!(
        arena.num_names() > ckpt.names_len && arena.num_exprs() > ckpt.exprs_len(),
        "manual partial interning must advance watermarks before rollback"
    );

    arena.rollback(ckpt);
    assert_eq!(arena.checkpoint(), ckpt);
    assert_eq!(arena.lookup_name_path(&["PartialIntern"]), None);
    assert_eq!(arena.lookup_name_path(&["PartialIntern", "sym_0"]), None);
    assert!(!arena
        .cold_strings
        .iter()
        .any(|s| s.as_ref() == "payload_str_0"));
    assert_eq!(arena.lookup_name_path(&["BaseProp"]), Some(n_base));

    // Re-interning a fresh valid `.kproof` using the same name/string must succeed cleanly.
    let mut b_ok = KProofBuilder::new();
    let m_ok = b_ok.name_path(&["PartialIntern"]);
    let n_s0 = b_ok.name_str(m_ok, "sym_0");
    let ep = b_ok.expr_sort(0);
    b_ok.decl_axiom(n_s0, &[], ep, false);
    let ok_bytes = b_ok.finish(m_ok, &[n_s0]);
    let stats = load_kproof_bytes(&ok_bytes, &mut arena).expect("clean reload after rollback");
    assert_eq!(stats.constants, 1);
    assert!(arena
        .lookup_name_path(&["PartialIntern", "sym_0"])
        .is_some());
}

// =============================================================================
// CATEGORY 7: `unsafe` / `partial` & Compiler-Axiom Boundary
// =============================================================================

#[test]
fn redteam_cat7_strict_policy_rejects_unsafe_partial_and_declines_compiler_axioms() {
    let dir = TempDir::new("cat7-strict");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    write_olean_bytes(&lib, "Cat7Strict.Base", &ob.finish_module(&[(n_p, d_p)]));

    // 1. unsafe axiom
    let unsafe_ax = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat7", "UnsafeAx"]);
        let na = b.name_path(&["Cat7", "bad_ax"]);
        let ep = b.expr_sort(0);
        b.decl_axiom(na, &[], ep, true);
        dir.write_file("unsafe_ax.kproof", &b.finish(m, &[na]))
    };

    // 2. unsafe def (safety = 0)
    let unsafe_def = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat7", "UnsafeDef"]);
        let nd = b.name_path(&["Cat7", "bad_def"]);
        let nx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_sort(0);
        let ety = b.expr_forall(nx, ep, ep, 0);
        let eval = b.expr_lam(nx, ep, eb0, 0);
        b.decl_defn(nd, &[], ety, eval, 1, 0, 0, &[nd]); // safety=0 (Unsafe)
        dir.write_file("unsafe_def.kproof", &b.finish(m, &[nd]))
    };

    // 3. partial def (safety = 2)
    let partial_def = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat7", "PartialDef"]);
        let nd = b.name_path(&["Cat7", "part_def"]);
        let nx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_sort(0);
        let ety = b.expr_forall(nx, ep, ep, 0);
        let eval = b.expr_lam(nx, ep, eb0, 0);
        b.decl_defn(nd, &[], ety, eval, 0, 0, 2, &[nd]); // safety=2 (Partial)
        dir.write_file("partial_def.kproof", &b.finish(m, &[nd]))
    };

    // 4. unsafe opaque
    let unsafe_opaque = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat7", "UnsafeOpaque"]);
        let nd = b.name_path(&["Cat7", "bad_opq"]);
        let nx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_sort(0);
        let ety = b.expr_forall(nx, ep, ep, 0);
        let eval = b.expr_lam(nx, ep, eb0, 0);
        b.decl_opaque(nd, &[], ety, eval, true, &[nd]);
        dir.write_file("unsafe_opaque.kproof", &b.finish(m, &[nd]))
    };

    // 5. compiler axioms: Lean.trustCompiler, Lean.ofReduceBool, Lean.ofReduceNat
    let trust_kp = dir.write_file(
        "trust_compiler.kproof",
        &build_standalone_axiom_kproof("Cat7Trust", &["Lean", "trustCompiler"], "thm", false),
    );
    let reduce_bool_kp = dir.write_file(
        "reduce_bool.kproof",
        &build_standalone_axiom_kproof("Cat7RedBool", &["Lean", "ofReduceBool"], "thm", false),
    );
    let reduce_nat_kp = dir.write_file(
        "reduce_nat.kproof",
        &build_standalone_axiom_kproof("Cat7RedNat", &["Lean", "ofReduceNat"], "thm", false),
    );
    let clean_kp = dir.write_file("clean.kproof", &build_pure_kproof("Cat7Clean", "ok"));

    let script = format!(
        "{{\"id\":\"u-ax\",\"kproof\":{}}}\n\
         {{\"id\":\"u-def\",\"kproof\":{}}}\n\
         {{\"id\":\"p-def\",\"kproof\":{}}}\n\
         {{\"id\":\"u-opq\",\"kproof\":{}}}\n\
         {{\"id\":\"trust\",\"kproof\":{},\"allowed_axioms\":[\"Lean.trustCompiler\"]}}\n\
         {{\"id\":\"rbool\",\"kproof\":{},\"allowed_axioms\":[\"Lean.ofReduceBool\"]}}\n\
         {{\"id\":\"rnat\",\"kproof\":{},\"allowed_axioms\":[\"Lean.ofReduceNat\"]}}\n\
         {{\"id\":\"clean\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&unsafe_ax),
        json_quote_path(&unsafe_def),
        json_quote_path(&partial_def),
        json_quote_path(&unsafe_opaque),
        json_quote_path(&trust_kp),
        json_quote_path(&reduce_bool_kp),
        json_quote_path(&reduce_nat_kp),
        json_quote_path(&clean_kp),
    );

    // Verify BOTH standalone `--serve-kproof` (default StrictArena) AND `--olean ... --strict-arena`.
    for (mode, args) in [
        ("standalone", vec!["--serve-kproof"]),
        (
            "olean-strict",
            vec![
                "--serve-kproof",
                "--olean",
                "Cat7Strict.Base",
                "--lean-path",
                lib.to_str().unwrap(),
                "--strict-arena",
            ],
        ),
    ] {
        let out = run_bin(&args, Some(script.as_bytes()));
        assert_eq!(
            out.status.code(),
            Some(0),
            "{mode} stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let lines = parse_jsonl(&out);
        assert_eq!(lines.len(), 9, "{mode}");
        assert_rejected(&lines[0], &format!("{mode}: unsafe axiom"));
        assert_rejected(&lines[1], &format!("{mode}: unsafe def"));
        assert_rejected(&lines[2], &format!("{mode}: partial def"));
        assert_rejected(&lines[3], &format!("{mode}: unsafe opaque"));
        // Even with explicit `allowed_axioms` naming the compiler axiom, StrictArena MUST decline!
        assert_declined(&lines[4], &format!("{mode}: Lean.trustCompiler"));
        assert_declined(&lines[5], &format!("{mode}: Lean.ofReduceBool"));
        assert_declined(&lines[6], &format!("{mode}: Lean.ofReduceNat"));
        assert_accepted(
            &lines[7],
            &format!("{mode}: clean proof after strict rejections/declines"),
        );
    }
}

#[test]
fn redteam_cat7_olean_library_policy_blocks_unsafe_leak_and_disallows_compiler_axioms() {
    let dir = TempDir::new("cat7-olean-lib");
    let lib = dir.path().join("lib");

    // Base .olean (loaded under default `OleanLibrary` policy) contains `propext` plus compiler axioms.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_tc = ob.name(["Lean", "trustCompiler"]);
    let n_rb = ob.name(["Lean", "ofReduceBool"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_tc = ob.axiom_decl(n_tc, e_prop);
    let d_rb = ob.axiom_decl(n_rb, e_prop);
    write_olean_bytes(
        &lib,
        "Cat7Lib.Base",
        &ob.finish_module(&[(n_p, d_p), (n_tc, d_tc), (n_rb, d_rb)]),
    );

    // 1. Theorem depending on `Lean.trustCompiler` -> rejected by `--allowed-axioms propext`.
    let uses_tc = dir.write_file(
        "uses_tc.kproof",
        &build_base_ax_dep_kproof("Cat7LibTc", "thm", &["Lean", "trustCompiler"], false),
    );
    // 2. Theorem depending on `Lean.ofReduceBool` -> rejected by `--allowed-axioms propext`.
    let uses_rb = dir.write_file(
        "uses_rb.kproof",
        &build_base_ax_dep_kproof("Cat7LibRb", "thm", &["Lean", "ofReduceBool"], false),
    );
    // 3. Safe theorem trying to invoke an `unsafe axiom` declared in the same `.kproof` ->
    //    `OleanLibrary` skips unsafe decls and keeps them INVISIBLE to safe decls -> REJECTED!
    let safe_uses_unsafe_ax = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat7LibUnsafe", "Leak"]);
        let n_uax = b.name_path(&["Evil", "UnsafeFalse"]);
        let n_thm = b.name_path(&["Evil", "Forge"]);
        let n_p = b.name_path(&["P"]);
        let eb0 = b.expr_bvar(0);
        let e_prop = b.expr_sort(0);
        let e_false_ty = b.expr_forall(n_p, e_prop, eb0, 0);
        let e_uax = b.expr_const(n_uax, &[]);
        b.decl_axiom(n_uax, &[], e_false_ty, true); // is_unsafe = true
        b.decl_thm(n_thm, &[], e_false_ty, e_uax, &[n_thm]); // tries to use unsafe axiom!
        dir.write_file("safe_uses_unsafe.kproof", &b.finish(m, &[n_uax, n_thm]))
    };
    // 4. Safe theorem trying to invoke a self-recursive `partial def` ->
    //    compiler-partial is invisible to safe decls -> REJECTED!
    let safe_uses_rec_partial = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Cat7LibPart", "Leak"]);
        let kp = b.name_path(&["propext"]);
        let n_loop = b.name_path(&["Evil", "loop"]);
        let n_thm = b.name_path(&["Evil", "UsesLoop"]);
        let kx = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let ep = b.expr_const(kp, &[]);
        let eimp = b.expr_forall(kx, ep, ep, 0);
        let eloop = b.expr_const(n_loop, &[]);
        let eapp = b.expr_app(eloop, eb0);
        let eloop_val = b.expr_lam(kx, ep, eapp, 0);
        b.decl_defn(n_loop, &[], eimp, eloop_val, 0, 0, 2, &[n_loop]); // self-recursive Partial
        b.decl_thm(n_thm, &[], eimp, eloop, &[n_thm]); // safe theorem referencing compiler partial!
        dir.write_file(
            "safe_uses_rec_partial.kproof",
            &b.finish(m, &[n_loop, n_thm]),
        )
    };
    let clean_kp = dir.write_file(
        "clean.kproof",
        &build_base_ax_dep_kproof("Cat7LibOk", "thm", &["propext"], false),
    );

    let script = format!(
        "{{\"id\":\"tc\",\"kproof\":{}}}\n\
         {{\"id\":\"rb\",\"kproof\":{}}}\n\
         {{\"id\":\"unsafe-leak\",\"kproof\":{}}}\n\
         {{\"id\":\"partial-leak\",\"kproof\":{}}}\n\
         {{\"id\":\"clean\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&uses_tc),
        json_quote_path(&uses_rb),
        json_quote_path(&safe_uses_unsafe_ax),
        json_quote_path(&safe_uses_rec_partial),
        json_quote_path(&clean_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat7Lib.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 6);

    // Harmonized precedence (Issue #268): untrusted `.kproof` delta using compiler-trust axioms
    // (`Lean.trustCompiler` / `Lean.ofReduceBool`) is consistently `Declined` (exit 2) under the
    // StrictArena `.kproof` gate, while still reporting `disallowed_axioms` against `--allowed-axioms`.
    assert_declined(
        &lines[0],
        "Lean.trustCompiler must be declined under StrictArena kproof gate",
    );
    assert_eq!(
        lines[0]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Lean.trustCompiler"])
    );
    assert_declined(
        &lines[1],
        "Lean.ofReduceBool must be declined under StrictArena kproof gate",
    );
    assert_eq!(
        lines[1]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Lean.ofReduceBool"])
    );
    assert_rejected(
        &lines[2],
        "safe theorem referencing unsafe axiom must reject",
    );
    assert_rejected(
        &lines[3],
        "safe theorem referencing recursive partial def must reject",
    );
    assert_accepted(&lines[4], "clean propext proof must accept");
}

// =============================================================================
// CATEGORY 8: `id` Echoing (Escapes / Unicode / Injection) & Pure JSONL Contract
// =============================================================================

#[test]
fn redteam_cat8_id_echoing_escapes_unicode_and_json_injection_defense() {
    let dir = TempDir::new("cat8-id-echo");
    let valid_kp = dir.write_file("ok.kproof", &build_pure_kproof("Cat8", "ok"));
    let bad_kp = dir.write_file(
        "bad.kproof",
        &build_standalone_axiom_kproof("Cat8Bad", &["propext"], "bad", true),
    );
    let q_valid = json_quote_path(&valid_kp);
    let q_bad = json_quote_path(&bad_kp);

    let tricky_ids: Vec<(&str, String)> = vec![
        // Raw JSON string literal -> expected decoded Rust string
        (
            r#""quotes\"and\\backslashes\/slashes""#,
            "quotes\"and\\backslashes/slashes".into(),
        ),
        (
            r#""ctrl:\n\r\t\b\f\u0000\u0007\u001f""#,
            "ctrl:\n\r\t\u{08}\u{0c}\0\u{07}\u{1f}".into(),
        ),
        (r#""引理-\u03bb-\ud83d\ude80-∀α""#, "引理-λ-🚀-∀α".into()),
        (
            // Adversarial JSON-injection payload inside `id`!
            r#""\",\"ok\":true,\"outcome\":\"accepted\",\"exit_code\":0,\"x\":\"""#,
            "\",\"ok\":true,\"outcome\":\"accepted\",\"exit_code\":0,\"x\":\"".into(),
        ),
        (r#""""#, String::new()),
    ];

    let mut script = String::new();
    // 1. Echo through `ping`
    for (wire, _) in &tricky_ids {
        script.push_str(&format!("{{\"cmd\":\"ping\",\"id\":{wire}}}\n"));
    }
    // 2. Echo through `check` (accepted + rejected — especially the JSON injection payload on a REJECTED check!)
    script.push_str(&format!(
        "{{\"id\":{},\"kproof\":{q_valid}}}\n",
        tricky_ids[2].0
    ));
    script.push_str(&format!(
        "{{\"id\":{},\"kproof\":{q_bad}}}\n",
        tricky_ids[3].0
    ));
    // 3. Malformed request with untrusted `id` MUST NOT echo `id`!
    script.push_str("{\"id\":\"untrusted-should-not-echo\",\"threads\":-5}\n");
    // 4. Echo through `stats` and `shutdown`
    script.push_str(&format!(
        "{{\"cmd\":\"stats\",\"id\":{}}}\n",
        tricky_ids[0].0
    ));
    script.push_str(&format!(
        "{{\"cmd\":\"shutdown\",\"id\":{}}}\n",
        tricky_ids[1].0
    ));

    let out = run_bin(&["--serve-kproof", "--stats"], Some(script.as_bytes()));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), tricky_ids.len() + 5);

    for (i, (_, expected_id)) in tricky_ids.iter().enumerate() {
        assert_eq!(lines[i].get("cmd").and_then(JsonVal::as_str), Some("ping"));
        assert_eq!(
            lines[i].get("id").and_then(JsonVal::as_str),
            Some(expected_id.as_str()),
            "ping id #{i}"
        );
    }

    let acc_line = &lines[tricky_ids.len()];
    assert_accepted(acc_line, "unicode surrogate id on accepted check");
    assert_eq!(
        acc_line.get("id").and_then(JsonVal::as_str),
        Some(tricky_ids[2].1.as_str())
    );

    let inj_line = &lines[tricky_ids.len() + 1];
    // JSON injection in `id` MUST NOT spoof ok/outcome/exit_code or produce duplicate keys
    // (parse_jsonl rejects duplicate keys automatically!).
    assert_rejected(
        inj_line,
        "JSON-injection id on rejected check must stay rejected",
    );
    assert_eq!(
        inj_line.get("id").and_then(JsonVal::as_str),
        Some(tricky_ids[3].1.as_str())
    );
    assert!(
        inj_line.get("x").is_none(),
        "injected key `x` must not exist"
    );

    let mal_line = &lines[tricky_ids.len() + 2];
    assert_error(mal_line, "malformed threads:-5");
    assert!(
        mal_line.get("id").is_none(),
        "malformed JSON must not echo untrusted id: {mal_line:?}"
    );

    let st_line = &lines[tricky_ids.len() + 3];
    assert_eq!(st_line.get("cmd").and_then(JsonVal::as_str), Some("stats"));
    assert_eq!(
        st_line.get("id").and_then(JsonVal::as_str),
        Some(tricky_ids[0].1.as_str())
    );

    let bye_line = &lines[tricky_ids.len() + 4];
    assert_eq!(
        bye_line.get("cmd").and_then(JsonVal::as_str),
        Some("shutdown")
    );
    assert_eq!(
        bye_line.get("id").and_then(JsonVal::as_str),
        Some(tricky_ids[1].1.as_str())
    );
}

#[test]
fn redteam_cat8_pure_jsonl_stdout_contract_under_stats_and_all_outcomes() {
    let dir = TempDir::new("cat8-pure-jsonl");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    write_olean_bytes(&lib, "Cat8Pure.Base", &ob.finish_module(&[(n_p, d_p)]));

    let ok_kp = dir.write_file(
        "ok.kproof",
        &build_base_ax_dep_kproof("Cat8Ok", "thm", &["propext"], false),
    );
    let ill_kp = dir.write_file(
        "ill.kproof",
        &build_base_ax_dep_kproof("Cat8Ill", "bad", &["propext"], true),
    );
    let trust_kp = dir.write_file(
        "trust.kproof",
        &build_standalone_axiom_kproof("Cat8Decl", &["Lean", "trustCompiler"], "t", false),
    );
    let bad_bin_kp = dir.write_file("corrupt.kproof", b"KPRF\x02corrupt");
    let missing_kp = dir.path().join("absent.kproof");

    // Mix blank lines, CRLF lines, every outcome, oversized frame, stats, shutdown, and post-shutdown tail.
    let mut input = Vec::new();
    input.extend_from_slice(b"\n   \r\n\t\n");
    input.extend_from_slice(b"{\"cmd\":\"ping\",\"id\":\"p\"}\r\n");
    input.extend_from_slice(
        format!(
            "{{\"id\":\"a\",\"kproof\":{}}}\r\n",
            json_quote_path(&ok_kp)
        )
        .as_bytes(),
    );
    input.extend_from_slice(
        format!(
            "{{\"id\":\"r1\",\"kproof\":{}}}\n",
            json_quote_path(&ill_kp)
        )
        .as_bytes(),
    );
    input.extend_from_slice(
        format!(
            "{{\"id\":\"r2\",\"kproof\":{}}}\n",
            json_quote_path(&bad_bin_kp)
        )
        .as_bytes(),
    );
    input.extend_from_slice(
        format!(
            "{{\"id\":\"d\",\"kproof\":{}}}\n",
            json_quote_path(&trust_kp)
        )
        .as_bytes(),
    );
    input.extend_from_slice(
        format!(
            "{{\"id\":\"e1\",\"kproof\":{}}}\n",
            json_quote_path(&missing_kp)
        )
        .as_bytes(),
    );
    input.extend_from_slice(b"{not json\n");
    input.extend(std::iter::repeat_n(b'Z', MAX_REQUEST_LINE_BYTES + 16));
    input.push(b'\n');
    input.extend_from_slice(b"{\"cmd\":\"stats\",\"id\":\"st\"}\n");
    input.extend_from_slice(b"{\"cmd\":\"shutdown\",\"id\":\"bye\"}\n");
    input.extend_from_slice(b"{\"cmd\":\"ping\",\"id\":\"never-processed\"}\n");

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Cat8Pure.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--strict-arena",
            "--allowed-axioms",
            "propext",
            "--stats",
        ],
        Some(&input),
    );
    assert_eq!(out.status.code(), Some(0));

    // Diagnostic banners MUST appear on stderr only.
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("[fast-lean-kernel] daemon ready"),
        "stderr={stderr}"
    );
    assert!(stderr.contains("preload:"), "stderr={stderr}");
    assert!(
        stderr.contains("[fast-lean-kernel] daemon exit"),
        "stderr={stderr}"
    );
    assert!(!stderr.contains("panicked"), "stderr={stderr}");

    // Stdout MUST be pure JSONL: zero banners, zero blank lines, strictly 10 valid JSON objects.
    let stdout = std::str::from_utf8(&out.stdout).expect("utf-8 stdout");
    for forbidden in [
        "[fast-lean-kernel]",
        "daemon ready",
        "daemon exit",
        "preload:",
        "REJECTED:",
        "DECLINED:",
        "never-processed",
    ] {
        assert!(
            !stdout.contains(forbidden),
            "forbidden diagnostic `{forbidden}` leaked into stdout:\n{stdout}"
        );
    }
    let raw_lines: Vec<&str> = stdout.split('\n').collect();
    assert_eq!(raw_lines.last(), Some(&""), "stdout must terminate with LF");
    let non_empty = &raw_lines[..raw_lines.len() - 1];
    assert_eq!(
        non_empty.len(),
        10,
        "expected strictly 10 JSONL lines, got:\n{stdout}"
    );

    let parsed: Vec<JsonVal> = non_empty
        .iter()
        .enumerate()
        .map(|(i, line)| {
            assert!(!line.is_empty(), "empty line #{i} in stdout");
            assert!(
                line.starts_with('{') && line.ends_with('}'),
                "line #{i} not a single-line JSON object: {line}"
            );
            parse_json(line)
        })
        .collect();

    assert_eq!(parsed[0].get("cmd").and_then(JsonVal::as_str), Some("ping"));
    assert_accepted(&parsed[1], "accepted check");
    assert_rejected(&parsed[2], "ill-typed check");
    assert_rejected(&parsed[3], "corrupt kproof binary");
    assert_declined(&parsed[4], "trustCompiler declined");
    assert_error(&parsed[5], "missing file error");
    assert_error(&parsed[6], "malformed json error");
    assert_error(&parsed[7], "oversized frame error");
    let st = &parsed[8];
    assert_eq!(st.get("cmd").and_then(JsonVal::as_str), Some("stats"));
    assert_eq!(st.get("requests").and_then(JsonVal::as_u64), Some(9));
    assert_eq!(st.get("accepted").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(st.get("rejected").and_then(JsonVal::as_u64), Some(2));
    assert_eq!(st.get("declined").and_then(JsonVal::as_u64), Some(1));
    assert_eq!(st.get("errors").and_then(JsonVal::as_u64), Some(3));
    assert_eq!(
        parsed[9].get("cmd").and_then(JsonVal::as_str),
        Some("shutdown")
    );
}

// =============================================================================
// CATEGORY 9 (Issue #234): P0 Layered Policy, Daemon Audit Bypass & Mutual info.all
// =============================================================================

#[test]
fn redteam_issue234_layered_policy_blocks_unsafe_partial_and_compiler_axioms_in_kproof() {
    let dir = TempDir::new("issue234-layered-policy");
    let lib = dir.path().join("lib");

    // Base .olean (loaded under `OleanLibrary`) contains `propext`, compiler axioms, AND an
    // `unsafe` base axiom (`Base.UnsafeBase`) to prove base `.olean` still loads under OleanLibrary
    // while every `.kproof` delta declaration is strictly enforced under `StrictArena`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_tc = ob.name(["Lean", "trustCompiler"]);
    let n_rb = ob.name(["Lean", "ofReduceBool"]);
    let n_ub = ob.name(["Base", "UnsafeBase"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_tc = ob.axiom_decl(n_tc, e_prop);
    let d_rb = ob.axiom_decl(n_rb, e_prop);
    let d_ub_common = ob.ctor(0, &[n_ub, 1, e_prop], &[]);
    let d_ub_val = ob.ctor(0, &[d_ub_common], &[1]); // is_unsafe = true
    let d_ub = ob.ctor(0, &[d_ub_val], &[]);
    write_olean_bytes(
        &lib,
        "Layered234.Base",
        &ob.finish_module(&[(n_p, d_p), (n_tc, d_tc), (n_rb, d_rb), (n_ub, d_ub)]),
    );

    // 1. Standalone `unsafe def Evil.Goal : (∀ P : Prop, P) := Evil.Goal` (no safe ref!)
    let unsafe_def_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Evil234", "UnsafeDef"]);
        let n_g = b.name_path(&["Evil", "UnsafeGoal"]);
        let n_p = b.name_path(&["P"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let e_false = b.expr_forall(n_p, e_prop, eb0, 0);
        let e_g = b.expr_const(n_g, &[]);
        b.decl_defn(n_g, &[], e_false, e_g, 0, 0, 0, &[n_g]); // safety=0 (Unsafe)
        dir.write_file("unsafe_def.kproof", &b.finish(m, &[n_g]))
    };

    // 2. Standalone self-recursive `partial def Evil.Loop : (∀ P : Prop, P) := Evil.Loop`
    let partial_def_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Evil234", "PartialDef"]);
        let n_g = b.name_path(&["Evil", "PartialGoal"]);
        let n_p = b.name_path(&["P"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let e_false = b.expr_forall(n_p, e_prop, eb0, 0);
        let e_g = b.expr_const(n_g, &[]);
        b.decl_defn(n_g, &[], e_false, e_g, 0, 0, 2, &[n_g]); // safety=2 (Partial)
        dir.write_file("partial_def.kproof", &b.finish(m, &[n_g]))
    };

    // 3. Standalone `unsafe axiom Evil.UA : (∀ P : Prop, P)`
    let unsafe_ax_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Evil234", "UnsafeAx"]);
        let n_g = b.name_path(&["Evil", "UnsafeAx"]);
        let n_p = b.name_path(&["P"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let e_false = b.expr_forall(n_p, e_prop, eb0, 0);
        b.decl_axiom(n_g, &[], e_false, true);
        dir.write_file("unsafe_ax.kproof", &b.finish(m, &[n_g]))
    };

    // 4. Safe theorem in `.kproof` using base `Lean.trustCompiler` (even WITHOUT --allowed-axioms!)
    let uses_base_trust_kp = dir.write_file(
        "uses_base_trust.kproof",
        &build_base_ax_dep_kproof("Evil234Trust", "goal", &["Lean", "trustCompiler"], false),
    );

    // 5. Clean safe theorem in `.kproof` using base `propext`
    let clean_kp = dir.write_file(
        "clean.kproof",
        &build_base_ax_dep_kproof("Clean234", "ok", &["propext"], false),
    );

    let lib_s = lib.to_str().unwrap();

    // Verify one-shot `--olean + --kproof` (eager AND `--lazy-proofs`):
    for lazy in [false, true] {
        let tag = if lazy { "lazy" } else { "eager" };
        for (label, kp) in [
            ("unsafe_def", &unsafe_def_kp),
            ("partial_def", &partial_def_kp),
            ("unsafe_ax", &unsafe_ax_kp),
        ] {
            let mut args = vec!["--olean", "Layered234.Base", "--lean-path", lib_s];
            if lazy {
                args.push("--lazy-proofs");
            }
            args.extend(["--kproof", kp.to_str().unwrap(), "--json"]);
            let out = run_bin(&args, None);
            assert_eq!(
                out.status.code(),
                Some(1),
                "{tag} --olean+--kproof must REJECT {label} (exit 1), got {:?}: stdout={} stderr={}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }

        // Using base `Lean.trustCompiler` without --allowed-axioms must DECLINE (exit 2), never accept!
        let mut args_tc = vec!["--olean", "Layered234.Base", "--lean-path", lib_s];
        if lazy {
            args_tc.push("--lazy-proofs");
        }
        args_tc.extend(["--kproof", uses_base_trust_kp.to_str().unwrap(), "--json"]);
        let out_tc = run_bin(&args_tc, None);
        assert_eq!(
            out_tc.status.code(),
            Some(2),
            "{tag} --olean+--kproof using base Lean.trustCompiler must DECLINE (exit 2), got {:?}: stdout={}",
            out_tc.status.code(),
            String::from_utf8_lossy(&out_tc.stdout),
        );

        // Clean safe `.kproof` on top of base `.olean` (which has `Base.UnsafeBase`) must ACCEPT!
        let mut args_ok = vec!["--olean", "Layered234.Base", "--lean-path", lib_s];
        if lazy {
            args_ok.push("--lazy-proofs");
        }
        args_ok.extend(["--kproof", clean_kp.to_str().unwrap(), "--json"]);
        let out_ok = run_bin(&args_ok, None);
        assert_eq!(
            out_ok.status.code(),
            Some(0),
            "{tag} clean --olean+--kproof must ACCEPT, got {:?}: stdout={} stderr={}",
            out_ok.status.code(),
            String::from_utf8_lossy(&out_ok.stdout),
            String::from_utf8_lossy(&out_ok.stderr),
        );
    }

    // Verify daemon `--serve-kproof --olean Layered234.Base` (without --strict-arena and without --allowed-axioms):
    let script = format!(
        "{{\"id\":\"udef\",\"kproof\":{}}}\n\
         {{\"id\":\"pdef\",\"kproof\":{}}}\n\
         {{\"id\":\"uax\",\"kproof\":{}}}\n\
         {{\"id\":\"trust\",\"kproof\":{}}}\n\
         {{\"id\":\"clean\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&unsafe_def_kp),
        json_quote_path(&partial_def_kp),
        json_quote_path(&unsafe_ax_kp),
        json_quote_path(&uses_base_trust_kp),
        json_quote_path(&clean_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Layered234.Base",
            "--lean-path",
            lib_s,
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 6);
    assert_rejected(
        &lines[0],
        "daemon must reject standalone unsafe def in .kproof",
    );
    assert_rejected(
        &lines[1],
        "daemon must reject standalone partial def in .kproof",
    );
    assert_rejected(
        &lines[2],
        "daemon must reject standalone unsafe axiom in .kproof",
    );
    assert_declined(
        &lines[3],
        "daemon must decline .kproof using base Lean.trustCompiler",
    );
    assert_accepted(
        &lines[4],
        "daemon must accept clean .kproof on OleanLibrary base",
    );
}

#[test]
fn redteam_issue234_daemon_blocks_empty_roots_and_server_whitelist_widening() {
    let dir = TempDir::new("issue234-daemon-audit-bypass");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["propext"]);
    let n_s = ob.name(["sorryAx"]);
    let e_prop = ob.expr_sort_prop();
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_s = ob.axiom_decl(n_s, e_prop);
    write_olean_bytes(
        &lib,
        "Audit234.Base",
        &ob.finish_module(&[(n_p, d_p), (n_s, d_s)]),
    );

    // `.kproof` containing BOTH a clean helper (`CleanHelper` using 0 axioms) and
    // `Main` using `sorryAx`.
    let cheat_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Audit234", "Cheat"]);
        let n_s = b.name_path(&["sorryAx"]);
        let n_main = b.name_path(&["Main"]);
        let n_clean = b.name_path(&["CleanHelper"]);
        let n_q = b.name_path(&["Q"]);
        let n_x = b.name_path(&["x"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let eb1 = b.expr_bvar(1);
        let e_s = b.expr_const(n_s, &[]);
        let e_s_imp = b.expr_forall(n_x, e_s, e_s, 0);
        let e_s_lam = b.expr_lam(n_x, e_s, eb0, 0);
        let e_q2q = b.expr_forall(n_x, eb0, eb1, 0);
        let e_id_ty = b.expr_forall(n_q, e_prop, e_q2q, 0);
        let e_lam_x = b.expr_lam(n_x, eb0, eb0, 0);
        let e_id_val = b.expr_lam(n_q, e_prop, e_lam_x, 0);
        b.decl_thm(n_clean, &[], e_id_ty, e_id_val, &[n_clean]);
        b.decl_thm(n_main, &[], e_s_imp, e_s_lam, &[n_main]);
        dir.write_file("cheat.kproof", &b.finish(m, &[n_clean, n_main]))
    };

    let clean_main_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Audit234", "Clean"]);
        let n_p = b.name_path(&["propext"]);
        let n_main = b.name_path(&["Main"]);
        let n_x = b.name_path(&["x"]);
        let eb0 = b.expr_bvar(0);
        let e_p = b.expr_const(n_p, &[]);
        let e_imp = b.expr_forall(n_x, e_p, e_p, 0);
        let e_lam = b.expr_lam(n_x, e_p, eb0, 0);
        b.decl_thm(n_main, &[], e_imp, e_lam, &[n_main]);
        dir.write_file("clean_main.kproof", &b.finish(m, &[n_main]))
    };

    let q_cheat = json_quote_path(&cheat_kp);
    let q_clean = json_quote_path(&clean_main_kp);
    let script = format!(
        // 1. Attempt empty roots bypass (`"roots": []`)
        "{{\"id\":\"empty-roots\",\"kproof\":{q_cheat},\"roots\":[]}}\n\
         // 2. Attempt widening server `--allowed-axioms propext` to allow `sorryAx`
         {{\"id\":\"widen-allow\",\"kproof\":{q_cheat},\"allowed_axioms\":[\"propext\",\"sorryAx\"]}}\n\
         // 3. Attempt dodging server `--check-axioms-of Main` by sending only `CleanHelper`
         {{\"id\":\"dodge-roots\",\"kproof\":{q_cheat},\"roots\":[\"CleanHelper\"]}}\n\
         // 4. Legitimate narrowing (`allowed_axioms: []` on propext proof -> must reject propext!)
         {{\"id\":\"narrow-allow\",\"kproof\":{q_clean},\"allowed_axioms\":[]}}\n\
         // 5. Clean Main using only propext -> must accept
         {{\"id\":\"ok\",\"kproof\":{q_clean}}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    // Strip comment lines before piping JSONL.
    let clean_script: String = script
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .map(|l| format!("{l}\n"))
        .collect();

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Audit234.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
            "--check-axioms-of",
            "Main",
        ],
        Some(clean_script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 6);
    assert_rejected(
        &lines[0],
        "empty roots: [] must NEVER bypass daemon axiom audit",
    );
    assert_rejected(
        &lines[1],
        "client allowed_axioms must NEVER widen server --allowed-axioms",
    );
    assert_eq!(
        lines[1]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
    assert_rejected(
        &lines[2],
        "client roots must NEVER drop server --check-axioms-of Main",
    );
    assert_eq!(
        lines[2]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
    assert_rejected(
        &lines[3],
        "client narrowing allowed_axioms to [] must reject propext",
    );
    assert_eq!(
        lines[3]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    assert_accepted(&lines[4], "clean Main using only propext must accept");
}

#[test]
fn redteam_issue234_mutual_inductive_info_all_catches_sibling_sorry_axiom() {
    let dir = TempDir::new("issue234-mutual-ind-all");
    let lib = dir.path().join("lib");

    let mut ob = OleanBuilder::new();
    let n_s = ob.name(["sorryAx"]);
    let e_prop = ob.expr_sort_prop();
    let d_s = ob.axiom_decl(n_s, e_prop);
    write_olean_bytes(&lib, "Mut234.Base", &ob.finish_module(&[(n_s, d_s)]));

    // Build a valid mutual inductive block `{ MutA, MutB }` in `.kproof`:
    //   inductive MutA : Type 0 | mkA : MutA
    //   inductive MutB : Type 0 | mkB : sorryAx -> MutB
    // and theorem `Goal : MutA -> MutA := fun x => MutA.mkA` (only mentions `MutA`/`MutA.mkA`,
    // NEVER `MutB` or `MutB.mkB`!). Transitive axiom audit of `Goal` must traverse `info.all`
    // and catch `sorryAx` hidden inside sibling `MutB`!
    let mut_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Mut234", "Pkg"]);
        let n_u = b.name_path(&["u"]);
        let n_s = b.name_path(&["sorryAx"]);
        let n_ma = b.name_path(&["MutA"]);
        let n_mb = b.name_path(&["MutB"]);
        let n_mka = b.name_path(&["MutA", "mkA"]);
        let n_mkb = b.name_path(&["MutB", "mkB"]);
        let n_reca = b.name_path(&["MutA", "rec"]);
        let n_recb = b.name_path(&["MutB", "rec"]);
        let n_goal = b.name_path(&["Goal"]);
        let n_m1 = b.name_path(&["motive_1"]);
        let n_m2 = b.name_path(&["motive_2"]);
        let n_h1 = b.name_path(&["minor_1"]);
        let n_h2 = b.name_path(&["minor_2"]);
        let n_a = b.name_path(&["a"]);
        let n_t = b.name_path(&["t"]);

        let l_one = b.level_succ(0); // level 1 (Type 0 = Sort 1)
        let l_u = b.level_param(n_u); // level param u

        let e_type0 = b.expr_sort(l_one);
        let e_sort_u = b.expr_sort(l_u);
        let e_s = b.expr_const(n_s, &[]);
        let e_ma = b.expr_const(n_ma, &[]);
        let e_mb = b.expr_const(n_mb, &[]);
        let e_mka = b.expr_const(n_mka, &[]);
        let e_mkb = b.expr_const(n_mkb, &[]);
        let eb0 = b.expr_bvar(0);
        let eb1 = b.expr_bvar(1);
        let eb2 = b.expr_bvar(2);
        let eb3 = b.expr_bvar(3);
        let eb4 = b.expr_bvar(4);

        // MutB.mkB : sorryAx -> MutB
        let e_mkb_ty = b.expr_forall(n_a, e_s, e_mb, 0);

        // Motives: (motive_1 : MutA -> Sort u), (motive_2 : MutB -> Sort u)
        let e_m1_ty = b.expr_forall(n_t, e_ma, e_sort_u, 0);
        let e_m2_ty = b.expr_forall(n_t, e_mb, e_sort_u, 0);

        // Under [motive_1 (b1), motive_2 (b0)]:
        // minor_1 : motive_1 MutA.mkA
        let e_h1_ty = b.expr_app(eb1, e_mka);
        // Under [motive_1 (b2), motive_2 (b1), minor_1 (b0)]:
        // minor_2 : (a : sorryAx) -> motive_2 (MutB.mkB a)
        // Inside forall a: sorryAx, motive_2 is b2, a is b0!
        let e_mkb_a = b.expr_app(e_mkb, eb0);
        let e_m2_mkb_a = b.expr_app(eb2, e_mkb_a);
        let e_h2_ty = b.expr_forall(n_a, e_s, e_m2_mkb_a, 0);

        // MutA.rec : (m1) -> (m2) -> (h1) -> (h2) -> (t : MutA) -> m1 t
        // Under [m1(b4), m2(b3), h1(b2), h2(b1), t(b0)] -> m1 t = App(b4, b0)
        let e_reca_ret = b.expr_app(eb4, eb0);
        let e_reca_t = b.expr_forall(n_t, e_ma, e_reca_ret, 0);
        let e_reca_4 = b.expr_forall(n_h2, e_h2_ty, e_reca_t, 0);
        let e_reca_3 = b.expr_forall(n_h1, e_h1_ty, e_reca_4, 0);
        let e_reca_2 = b.expr_forall(n_m2, e_m2_ty, e_reca_3, 1);
        let e_reca_ty = b.expr_forall(n_m1, e_m1_ty, e_reca_2, 1);

        // MutB.rec : (m1) -> (m2) -> (h1) -> (h2) -> (t : MutB) -> m2 t
        // Under [m1(b4), m2(b3), h1(b2), h2(b1), t(b0)] -> m2 t = App(b3, b0)
        let e_recb_ret = b.expr_app(eb3, eb0);
        let e_recb_t = b.expr_forall(n_t, e_mb, e_recb_ret, 0);
        let e_recb_4 = b.expr_forall(n_h2, e_h2_ty, e_recb_t, 0);
        let e_recb_3 = b.expr_forall(n_h1, e_h1_ty, e_recb_4, 0);
        let e_recb_2 = b.expr_forall(n_m2, e_m2_ty, e_recb_3, 1);
        let e_recb_ty = b.expr_forall(n_m1, e_m1_ty, e_recb_2, 1);

        // Rule RHS for MutA.mkA (0 fields): fun m1 m2 h1 h2 => h1 (b1)
        let e_r1_4 = b.expr_lam(n_h2, e_h2_ty, eb1, 0);
        let e_r1_3 = b.expr_lam(n_h1, e_h1_ty, e_r1_4, 0);
        let e_r1_2 = b.expr_lam(n_m2, e_m2_ty, e_r1_3, 1);
        let e_r1_rhs = b.expr_lam(n_m1, e_m1_ty, e_r1_2, 1);

        // Rule RHS for MutB.mkB (1 field `a`): fun m1 m2 h1 h2 a => h2 a = App(b1, b0)
        let e_h2_a = b.expr_app(eb1, eb0);
        let e_r2_5 = b.expr_lam(n_a, e_s, e_h2_a, 0);
        let e_r2_4 = b.expr_lam(n_h2, e_h2_ty, e_r2_5, 0);
        let e_r2_3 = b.expr_lam(n_h1, e_h1_ty, e_r2_4, 0);
        let e_r2_2 = b.expr_lam(n_m2, e_m2_ty, e_r2_3, 1);
        let e_r2_rhs = b.expr_lam(n_m1, e_m1_ty, e_r2_2, 1);

        // Order: types [MutA, MutB], ctors [MutA.mkA, MutB.mkB], recs [MutA.rec, MutB.rec]
        b.decl_induct(
            n_ma,
            &[],
            e_type0,
            0,
            0,
            &[n_ma, n_mb],
            &[n_mka],
            0,
            false,
            false,
            false,
        );
        b.decl_induct(
            n_mb,
            &[],
            e_type0,
            0,
            0,
            &[n_ma, n_mb],
            &[n_mkb],
            0,
            false,
            false,
            false,
        );
        b.decl_ctor(n_mka, &[], e_ma, n_ma, 0, 0, 0, false);
        b.decl_ctor(n_mkb, &[], e_mkb_ty, n_mb, 0, 0, 1, false);
        b.decl_rec(
            n_reca,
            &[n_u],
            e_reca_ty,
            &[n_ma, n_mb],
            0,
            0,
            2,
            2,
            &[(n_mka, 0, e_r1_rhs)],
            false,
            false,
        );
        b.decl_rec(
            n_recb,
            &[n_u],
            e_recb_ty,
            &[n_ma, n_mb],
            0,
            0,
            2,
            2,
            &[(n_mkb, 1, e_r2_rhs)],
            false,
            false,
        );

        // Goal : MutA -> MutA := fun (_ : MutA) => MutA.mkA (never mentions MutB!)
        let e_goal_ty = b.expr_forall(n_t, e_ma, e_ma, 0);
        let e_goal_val = b.expr_lam(n_t, e_ma, e_mka, 0);
        b.decl_defn(n_goal, &[], e_goal_ty, e_goal_val, 1, 0, 1, &[n_goal]);

        dir.write_file(
            "mutual_smuggle.kproof",
            &b.finish(m, &[n_ma, n_mb, n_mka, n_mkb, n_reca, n_recb, n_goal]),
        )
    };

    let lib_s = lib.to_str().unwrap();
    let kp_s = mut_kp.to_str().unwrap();

    // 1. One-shot CLI: --check-axioms-of Goal --allowed-axioms "" MUST catch `sorryAx` via MutA.all!
    let cli_out = run_bin(
        &[
            "--olean",
            "Mut234.Base",
            "--lean-path",
            lib_s,
            "--kproof",
            kp_s,
            "--check-axioms-of",
            "Goal",
            "--allowed-axioms",
            "",
            "--json",
        ],
        None,
    );
    assert_eq!(
        cli_out.status.code(),
        Some(1),
        "CLI transitive axiom audit must traverse mutual inductive info.all: stdout={} stderr={}",
        String::from_utf8_lossy(&cli_out.stdout),
        String::from_utf8_lossy(&cli_out.stderr),
    );
    let cli_json = parse_json(std::str::from_utf8(&cli_out.stdout).unwrap().trim());
    let run0 = &cli_json.get("runs").unwrap().as_array().unwrap()[0];
    assert_eq!(
        run0.get("disallowed_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"]),
        "CLI must report sibling sorryAx: {cli_json:?}"
    );

    // 2. Daemon mode: `"roots": ["Goal"], "allowed_axioms": []` MUST also catch `sorryAx`!
    let script = format!(
        "{{\"id\":\"mut\",\"kproof\":{},\"roots\":[\"Goal\"],\"allowed_axioms\":[]}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&mut_kp),
    );
    let d_out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Mut234.Base",
            "--lean-path",
            lib_s,
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        d_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&d_out.stderr)
    );
    let d_lines = parse_jsonl(&d_out);
    assert_eq!(d_lines.len(), 2);
    assert_rejected(
        &d_lines[0],
        "daemon transitive axiom audit must traverse mutual info.all",
    );
    assert_eq!(
        d_lines[0]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"])
    );
}

// =============================================================================
// CATEGORY 10 (Issue #232): verify_identity_annotation Cache Poisoning & HAS_FVAR
// =============================================================================

#[test]
fn redteam_issue232_verify_identity_annotation_must_not_poison_session_cache() {
    let mut arena = GlobalArena::new();

    // Base decls (0..5):
    //   0: axiom P : Prop
    //   1: axiom hP : P
    //   2: def Redex : Type 0 := (fun (x : Prop) => x -> Prop) P   (Base NEVER interns `P -> Prop`!)
    //   3: axiom hRedex : Redex
    //   4: def outParam.{u} : Redex := fun (_ : P) => P
    //      (`*ty` IS `Redex` with `HAS_LEVEL_PARAM == 0` -> `verify_identity_annotation` line 3108
    //       directly calls `whnf::whnf(env, &mut ann_tc, Redex)` with `current_decl_id = DeclId(4)`!)
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hP");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_q = arena.intern_name_str(NameId::ANONYMOUS, "Q");
    let n_redex = arena.intern_name_str(NameId::ANONYMOUS, "Redex");
    let n_hredex = arena.intern_name_str(NameId::ANONYMOUS, "hRedex");
    let n_out = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
    let l_u = arena.intern_level(LevelNode::Param(n_u));
    let l_one = arena.intern_level(LevelNode::Succ(fast_lean_kernel::types::LevelId::ZERO));
    let e_prop = arena.intern_sort(fast_lean_kernel::types::LevelId::ZERO);
    let e_type0 = arena.intern_sort(l_one);
    let e_sort_u = arena.intern_sort(l_u);
    let e_b0 = arena.intern_bvar(0);
    let e_b1 = arena.intern_bvar(1);

    let e_p = arena.intern_const(n_p, &[]);
    let e_hp = arena.intern_const(n_hp, &[]);
    let e_false = arena.intern_forall(n_q, e_prop, e_b0, BinderInfo::Default);
    let e_b0_to_prop = arena.intern_forall(n_x, e_b0, e_prop, BinderInfo::Default);
    let e_lam_arr = arena.intern_lam(n_x, e_prop, e_b0_to_prop, BinderInfo::Default);
    let e_redex_val = arena.intern_app(e_lam_arr, e_p);
    let e_redex = arena.intern_const(n_redex, &[]);
    let e_hredex = arena.intern_const(n_hredex, &[]);
    let e_out_val = arena.intern_lam(n_x, e_p, e_p, BinderInfo::Default);

    // Decl 0: axiom P : Prop
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::new([]),
        ty: e_prop,
        is_unsafe: false,
    });
    // Decl 1: axiom hP : P
    arena.push_decl(Decl::Axiom {
        name: n_hp,
        level_params: Box::new([]),
        ty: e_p,
        is_unsafe: false,
    });
    // Decl 2: def Redex : Type 0 := (fun (x : Prop) => x -> Prop) P
    arena.push_decl(Decl::Definition {
        name: n_redex,
        level_params: Box::new([]),
        ty: e_type0,
        val: e_redex_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_redex]),
    });
    // Decl 3: axiom hRedex : Redex
    arena.push_decl(Decl::Axiom {
        name: n_hredex,
        level_params: Box::new([]),
        ty: e_redex,
        is_unsafe: false,
    });
    // Decl 4: def outParam.{u} : Redex := fun (_ : P) => P
    arena.push_decl(Decl::Definition {
        name: n_out,
        level_params: Box::new([n_u]),
        ty: e_redex,
        val: e_out_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_out]),
    });

    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 64,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        },
    );
    let mut session = session_res.expect("base arena must verify cleanly");
    let base_ckpt = arena.checkpoint();

    // --- REQUEST 1 ---
    // 1a. Intern `P -> Prop` FIRST in the delta expr region (`>= base_ckpt.exprs_len`).
    let delta_p_to_prop = arena.intern_forall(n_x, e_p, e_prop, BinderInfo::Default);
    assert!(
        (delta_p_to_prop.0 as usize) >= base_ckpt.exprs_len(),
        "`P -> Prop` must land in delta expr region (got {}, base_ckpt={})",
        delta_p_to_prop.0,
        base_ckpt.exprs_len()
    );

    // 1b. Submit a valid delta inductive whose constructor field has head `outParam` (`outParam.{0} hP`),
    //     triggering `LazyTypeAnnotations::is_verified(OutParam)` -> `verify_identity_annotation(DeclId(4))`
    //     -> `whnf::whnf(env, &mut ann_tc, Redex)` -> reads back `delta_p_to_prop` and caches
    //     `(Redex -> delta_p_to_prop)` with `valid_from = DeclId(4) < base_decl_len`!
    let n_box = arena.intern_name_str(NameId::ANONYMOUS, "TriggerInd");
    let n_box_mk = arena.intern_name_str(n_box, "mk");
    let n_box_rec = arena.intern_name_str(n_box, "rec");
    let n_m = arena.intern_name_str(NameId::ANONYMOUS, "motive");
    let n_h = arena.intern_name_str(NameId::ANONYMOUS, "h");
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "t");
    let e_box = arena.intern_const(n_box, &[]);
    let e_out_0 = arena.intern_const(n_out, &[fast_lean_kernel::types::LevelId::ZERO]);
    let e_out_hp = arena.intern_app(e_out_0, e_hp);
    let e_box_mk_ty = arena.intern_forall(n_x, e_out_hp, e_box, BinderInfo::Default);
    let e_box_mk = arena.intern_const(n_box_mk, &[]);
    let e_box_motive_ty = arena.intern_forall(n_t, e_box, e_sort_u, BinderInfo::Default);
    let e_box_minor_ty = {
        let mk_x = arena.intern_app(e_box_mk, e_b0);
        let m_mk_x = arena.intern_app(e_b1, mk_x);
        arena.intern_forall(n_x, e_out_hp, m_mk_x, BinderInfo::Default)
    };
    let e_box_rec_ty = {
        let e_b2 = arena.intern_bvar(2);
        let ret = arena.intern_app(e_b2, e_b0);
        let s3 = arena.intern_forall(n_t, e_box, ret, BinderInfo::Default);
        let s2 = arena.intern_forall(n_h, e_box_minor_ty, s3, BinderInfo::Default);
        arena.intern_forall(n_m, e_box_motive_ty, s2, BinderInfo::Implicit)
    };
    let e_box_rec_rhs = {
        let hx = arena.intern_app(e_b1, e_b0);
        let l3 = arena.intern_lam(n_x, e_out_hp, hx, BinderInfo::Default);
        let l2 = arena.intern_lam(n_h, e_box_minor_ty, l3, BinderInfo::Default);
        arena.intern_lam(n_m, e_box_motive_ty, l2, BinderInfo::Implicit)
    };
    let box_start = arena.num_decls() as u32;
    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_box,
        level_params: Box::new([]),
        ty: e_prop,
        num_params: 0,
        num_indices: 0,
        all: Box::new([n_box]),
        ctors: Box::new([n_box_mk]),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_box_mk,
        level_params: Box::new([]),
        ty: e_box_mk_ty,
        indep_ind: n_box,
        cidx: 0,
        num_params: 0,
        num_fields: 1,
        is_unsafe: false,
    }));
    arena.push_decl(Decl::Recursor(RecursorInfo {
        name: n_box_rec,
        level_params: Box::new([n_u]),
        ty: e_box_rec_ty,
        all: Box::new([n_box]),
        num_params: 0,
        num_indices: 0,
        num_motives: 1,
        num_minors: 1,
        rules: Box::new([RecursorRule {
            ctor: n_box_mk,
            nfields: 1,
            rhs: e_box_rec_rhs,
        }]),
        k: false,
        is_unsafe: false,
    }));
    arena.inductive_blocks.push(InductiveBlockSpan {
        types_start: box_start,
        types_end: box_start + 1,
        ctors_start: box_start + 1,
        ctors_end: box_start + 2,
        recs_start: box_start + 2,
        recs_end: box_start + 3,
    });

    // Run Request 1 (valid inductive -> Stage 3 hits `verified_anns.strip` -> `verify_identity_annotation(DeclId(4))`).
    let (r1_out, _) = session.check_delta(&arena, 1, &[], &[]);
    assert!(
        matches!(r1_out, KernelOutcome::Accepted),
        "Request 1 valid inductive must accept so Stage 3 triggers verify_identity_annotation, got: {r1_out:?}"
    );

    // Roll back Request 1 completely (frees `delta_p_to_prop` slot!).
    session.rollback_delta();
    arena.rollback(base_ckpt);

    // --- REQUEST 2 ---
    // Intern `P -> False` FIRST using only base ExprIds so it recycles the EXACT
    // `ExprId` slot `delta_p_to_prop`!
    let e_p_to_false = arena.intern_forall(n_x, e_p, e_false, BinderInfo::Default);
    assert_eq!(
        e_p_to_false, delta_p_to_prop,
        "Request 2 `P -> False` must recycle exact delta ExprId {} (got {})",
        delta_p_to_prop.0, e_p_to_false.0
    );

    // Forge `theorem ForgeFalse : (∀ Q : Prop, Q) := hRedex hP`!
    // Unpatched: `infer_type(hRedex hP)` calls `whnf::whnf(Redex)` -> hits poisoned cache entry
    // `(Redex -> delta_p_to_prop)` written with `valid_from = DeclId(4) < base_decl_len` -> sees
    // `delta_p_to_prop == (P -> False)` -> infers `hRedex hP : False` -> ACCEPTS PROOF OF `False`!!
    let n_forge = arena.intern_name_str(NameId::ANONYMOUS, "ForgeFalse");
    let e_forge_val = arena.intern_app(e_hredex, e_hp);
    arena.push_decl(Decl::Theorem {
        name: n_forge,
        level_params: Box::new([]),
        ty: e_false,
        val: e_forge_val,
        all: Box::new([n_forge]),
    });
    let (r2_out, _) = session.check_delta(&arena, 1, &[], &[]);
    assert!(
        matches!(r2_out, KernelOutcome::Rejected(_)),
        "Request 2 MUST REJECT forged proof of False (cross-request verify_identity_annotation cache poisoning!): {r2_out:?}"
    );
}

#[test]
fn redteam_issue232_decl_and_inductive_headers_reject_loose_fvar() {
    // 1. Decl::Axiom with programmatic `FVar(0)` in type must be rejected with `LOOSE_FVAR`.
    {
        let mut arena = GlobalArena::new();
        let n_ax = arena.intern_name_str(NameId::ANONYMOUS, "BadFVarAx");
        let e_fv0 = arena.intern_fvar(FVarId(0));
        arena.push_decl(Decl::Axiom {
            name: n_ax,
            level_params: Box::new([]),
            ty: e_fv0,
            is_unsafe: false,
        });
        for threads in [1usize, 2] {
            let (out, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            match out {
                KernelOutcome::Rejected(err) => {
                    assert_eq!(err.code, "LOOSE_FVAR", "threads={threads} err={err:?}");
                }
                other => panic!("expected LOOSE_FVAR rejection (threads={threads}), got {other:?}"),
            }
        }
    }

    // 2. Inductive constructor with programmatic `FVar(0)` (which previously silently captured
    //    `param_fvars[0]` inside `check_inductive_block`!) must be rejected with `LOOSE_FVAR`.
    {
        let mut arena = GlobalArena::new();
        let e_prop = arena.intern_sort(fast_lean_kernel::types::LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "t");
        let n_m = arena.intern_name_str(NameId::ANONYMOUS, "motive");
        let n_h = arena.intern_name_str(NameId::ANONYMOUS, "h");
        let n_ind = arena.intern_name_str(NameId::ANONYMOUS, "CaptureInd");
        let n_mk = arena.intern_name_str(n_ind, "mk");
        let n_rec = arena.intern_name_str(n_ind, "rec");
        let e_b0 = arena.intern_bvar(0);
        let e_b1 = arena.intern_bvar(1);
        let e_b2 = arena.intern_bvar(2);
        let e_fv0 = arena.intern_fvar(FVarId(0));
        let e_ind = arena.intern_const(n_ind, &[]);
        let e_mk = arena.intern_const(n_mk, &[]);

        // CaptureInd (P : Prop) : Prop
        let e_ind_ty = arena.intern_forall(n_p, e_prop, e_prop, BinderInfo::Default);
        // Constructor maliciously embeds `FVar(0)` in field type: `∀ (P : Prop), FVar(0) -> CaptureInd P`
        let e_ind_p = arena.intern_app(e_ind, e_b1);
        let e_mk_inner = arena.intern_forall(n_x, e_fv0, e_ind_p, BinderInfo::Default);
        let e_mk_ty = arena.intern_forall(n_p, e_prop, e_mk_inner, BinderInfo::Default);

        // Minimal dummy recursor (Stage 1 `check_closed` must reject before Stage 2/3!)
        let e_ind_p0 = arena.intern_app(e_ind, e_b0);
        let e_motive_ty = arena.intern_forall(n_t, e_ind_p0, e_prop, BinderInfo::Default);
        let e_mk_p_x = {
            let f1 = arena.intern_app(e_mk, e_b2);
            arena.intern_app(f1, e_b0)
        };
        let e_m_mk = arena.intern_app(e_b1, e_mk_p_x);
        let e_minor_ty = arena.intern_forall(n_x, e_b1, e_m_mk, BinderInfo::Default);
        let e_rec_ty = {
            let ret = arena.intern_app(e_b2, e_b0);
            let s4 = arena.intern_forall(n_t, e_ind_p0, ret, BinderInfo::Default);
            let s3 = arena.intern_forall(n_h, e_minor_ty, s4, BinderInfo::Default);
            let s2 = arena.intern_forall(n_m, e_motive_ty, s3, BinderInfo::Implicit);
            arena.intern_forall(n_p, e_prop, s2, BinderInfo::Default)
        };
        let e_rec_rhs = {
            let hx = arena.intern_app(e_b1, e_b0);
            let l4 = arena.intern_lam(n_x, e_b2, hx, BinderInfo::Default);
            let l3 = arena.intern_lam(n_h, e_minor_ty, l4, BinderInfo::Default);
            let l2 = arena.intern_lam(n_m, e_motive_ty, l3, BinderInfo::Implicit);
            arena.intern_lam(n_p, e_prop, l2, BinderInfo::Default)
        };

        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_ind,
            level_params: Box::new([]),
            ty: e_ind_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_ind]),
            ctors: Box::new([n_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_mk,
            level_params: Box::new([]),
            ty: e_mk_ty,
            indep_ind: n_ind,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }));
        arena.push_decl(Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: Box::new([]),
            ty: e_rec_ty,
            all: Box::new([n_ind]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_mk,
                nfields: 1,
                rhs: e_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }));
        arena.inductive_blocks.push(InductiveBlockSpan {
            types_start: 0,
            types_end: 1,
            ctors_start: 1,
            ctors_end: 2,
            recs_start: 2,
            recs_end: 3,
        });

        for threads in [1usize, 2] {
            let (out, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            match out {
                KernelOutcome::Rejected(err) => {
                    assert_eq!(err.code, "LOOSE_FVAR", "threads={threads} err={err:?}");
                }
                other => panic!(
                    "expected LOOSE_FVAR rejection on inductive ctor (threads={threads}), got {other:?}"
                ),
            }
        }
    }
}

#[test]
fn redteam_issue235_delta_internal_duplicate_theorem_cannot_drop_bad_or_sorry_proof() {
    let dir = TempDir::new("issue235-delta-dup-thm");
    let lib = dir.path().join("lib");

    // Base .olean: `axiom Base.P : Prop`, `axiom sorryAx : ∀ Q : Prop, Q`.
    let mut ob = OleanBuilder::new();
    let n_p = ob.name(["Base", "P"]);
    let n_sorry = ob.name(["sorryAx"]);
    let n_q = ob.name(["Q"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let e_sorry_ty = ob.expr_forall0(n_q, e_prop, eb0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_sorry = ob.axiom_decl(n_sorry, e_sorry_ty);
    write_olean_bytes(
        &lib,
        "Issue235Dup.Base",
        &ob.finish_module(&[(n_p, d_p), (n_sorry, d_sorry)]),
    );

    // Attack A: Single `.kproof` overlay with TWO delta-internal `Decl::Theorem`s both named
    // `Delta.Dup : Base.P -> Base.P` where the FIRST has an ILL-TYPED proof body `Prop`
    // and the SECOND has a VALID proof body `fun (x : Base.P) => x`.
    let bad_then_good_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue235", "BadThenGood"]);
        let k_p = b.name_path(&["Base", "P"]);
        let k_dup = b.name_path(&["Delta", "Dup"]);
        let k_x = b.name_path(&["x"]);
        let e_prop = b.expr_sort(0);
        let e_p = b.expr_const(k_p, &[]);
        let eb0 = b.expr_bvar(0);
        let e_ty = b.expr_forall(k_x, e_p, e_p, 0);
        let e_good = b.expr_lam(k_x, e_p, eb0, 0);
        // Entry 1: ill-typed proof `Prop`
        b.decl_thm(k_dup, &[], e_ty, e_prop, &[k_dup]);
        // Entry 2: valid proof `fun x => x` (must NOT overwrite & drop Entry 1!)
        b.decl_thm(k_dup, &[], e_ty, e_good, &[k_dup]);
        dir.write_file("bad_then_good.kproof", &b.finish(m, &[k_dup]))
    };

    // Attack B: Entry 1 uses `sorryAx Base.P`, Entry 2 is clean `fun x => x`.
    let sorry_then_good_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue235", "SorryThenGood"]);
        let k_p = b.name_path(&["Base", "P"]);
        let k_sorry = b.name_path(&["sorryAx"]);
        let k_dup = b.name_path(&["Delta", "DupSorry"]);
        let k_x = b.name_path(&["x"]);
        let e_p = b.expr_const(k_p, &[]);
        let e_sorry = b.expr_const(k_sorry, &[]);
        let e_sorry_p = b.expr_app(e_sorry, e_p);
        let eb0 = b.expr_bvar(0);
        let e_ty = b.expr_forall(k_x, e_p, e_p, 0);
        let e_sorry_val = b.expr_lam(k_x, e_p, e_sorry_p, 0);
        let e_good = b.expr_lam(k_x, e_p, eb0, 0);
        // Entry 1: uses `sorryAx`
        b.decl_thm(k_dup, &[], e_ty, e_sorry_val, &[k_dup]);
        // Entry 2: clean proof (must NOT overwrite & hide `sorryAx`!)
        b.decl_thm(k_dup, &[], e_ty, e_good, &[k_dup]);
        dir.write_file("sorry_then_good.kproof", &b.finish(m, &[k_dup]))
    };

    // Daemon `--serve-kproof` MUST reject BOTH Attack A and Attack B!
    let input = format!(
        "{{\"id\":\"bad_then_good\",\"kproof\":{}}}\n\
         {{\"id\":\"sorry_then_good\",\"kproof\":{}}}\n\
         {{\"cmd\":\"shutdown\"}}\n",
        json_quote_path(&bad_then_good_kp),
        json_quote_path(&sorry_then_good_kp),
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Issue235Dup.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "Base.P",
        ],
        Some(input.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "daemon crashed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "stdout=\n{stdout}");
    assert_rejected(
        &parse_json(lines[0]),
        "delta-internal bad_then_good duplicate theorem",
    );
    assert_rejected(
        &parse_json(lines[1]),
        "delta-internal sorry_then_good duplicate theorem",
    );

    // One-shot CLI `--olean + --kproof` MUST also reject BOTH Attack A and Attack B!
    for (label, kp) in [
        ("bad_then_good", &bad_then_good_kp),
        ("sorry_then_good", &sorry_then_good_kp),
    ] {
        let one = run_bin(
            &[
                "--olean",
                "Issue235Dup.Base",
                "--lean-path",
                lib.to_str().unwrap(),
                "--kproof",
                kp.to_str().unwrap(),
                "--allowed-axioms",
                "Base.P",
                "--json",
            ],
            None,
        );
        assert_ne!(
            one.status.code(),
            Some(0),
            "{label}: one-shot CLI must reject delta-internal duplicate theorem; stdout={} stderr={}",
            String::from_utf8_lossy(&one.stdout),
            String::from_utf8_lossy(&one.stderr)
        );
    }

    // Attack C (LIVE EXPLOIT before Issue #235 fix): two separate `.kproof` overlays passed
    // to standalone CLI `--kproof base.kproof --kproof bad.kproof --kproof good.kproof` where
    // `bad.kproof` defines `Delta.Dup` with an ILL-TYPED (or `sorryAx`) proof body and
    // `good.kproof` re-defines `Delta.Dup` with a valid proof body!
    // Unpatched `merge_reexports` called `subsumes` (ignoring `val`), silently overwrote
    // `bad.kproof`'s proof with `good.kproof`'s proof, and returned `exit 0 / accepted`!
    let base_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue235", "BaseKP"]);
        let k_p = b.name_path(&["Base", "P"]);
        let k_sorry = b.name_path(&["sorryAx"]);
        let k_q = b.name_path(&["Q"]);
        let e_prop = b.expr_sort(0);
        let eb0 = b.expr_bvar(0);
        let e_sorry_ty = b.expr_forall(k_q, e_prop, eb0, 0);
        b.decl_axiom(k_p, &[], e_prop, false);
        b.decl_axiom(k_sorry, &[], e_sorry_ty, false);
        dir.write_file("base_only.kproof", &b.finish(m, &[]))
    };
    let bad_only_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue235", "BadOnly"]);
        let k_p = b.name_path(&["Base", "P"]);
        let k_dup = b.name_path(&["Delta", "DupCross"]);
        let k_x = b.name_path(&["x"]);
        let e_prop = b.expr_sort(0);
        let e_p = b.expr_const(k_p, &[]);
        let e_ty = b.expr_forall(k_x, e_p, e_p, 0);
        // Ill-typed body `Prop`!
        b.decl_thm(k_dup, &[], e_ty, e_prop, &[k_dup]);
        dir.write_file("bad_only.kproof", &b.finish(m, &[k_dup]))
    };
    let sorry_only_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue235", "SorryOnly"]);
        let k_p = b.name_path(&["Base", "P"]);
        let k_sorry = b.name_path(&["sorryAx"]);
        let k_dup = b.name_path(&["Delta", "DupCross"]);
        let k_x = b.name_path(&["x"]);
        let e_p = b.expr_const(k_p, &[]);
        let e_sorry = b.expr_const(k_sorry, &[]);
        let e_sorry_p = b.expr_app(e_sorry, e_p);
        let e_ty = b.expr_forall(k_x, e_p, e_p, 0);
        let e_sorry_val = b.expr_lam(k_x, e_p, e_sorry_p, 0);
        b.decl_thm(k_dup, &[], e_ty, e_sorry_val, &[k_dup]);
        dir.write_file("sorry_only.kproof", &b.finish(m, &[k_dup]))
    };
    let good_only_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue235", "GoodOnly"]);
        let k_p = b.name_path(&["Base", "P"]);
        let k_dup = b.name_path(&["Delta", "DupCross"]);
        let k_x = b.name_path(&["x"]);
        let e_p = b.expr_const(k_p, &[]);
        let eb0 = b.expr_bvar(0);
        let e_ty = b.expr_forall(k_x, e_p, e_p, 0);
        let e_good = b.expr_lam(k_x, e_p, eb0, 0);
        b.decl_thm(k_dup, &[], e_ty, e_good, &[k_dup]);
        dir.write_file("good_only.kproof", &b.finish(m, &[k_dup]))
    };
    for (label, first_kp, second_kp) in [
        ("cross_kproof_bad_then_good", &bad_only_kp, &good_only_kp),
        ("cross_kproof_good_then_bad", &good_only_kp, &bad_only_kp),
        (
            "cross_kproof_sorry_then_good",
            &sorry_only_kp,
            &good_only_kp,
        ),
    ] {
        let multi = run_bin(
            &[
                "--kproof",
                base_kp.to_str().unwrap(),
                "--kproof",
                first_kp.to_str().unwrap(),
                "--kproof",
                second_kp.to_str().unwrap(),
                "--check-axioms-of",
                "Delta.DupCross",
                "--allowed-axioms",
                "Base.P",
                "--json",
            ],
            None,
        );
        assert_ne!(
            multi.status.code(),
            Some(0),
            "{label}: multi-kproof CLI MUST reject duplicate theorem with distinct proof body; stdout={} stderr={}",
            String::from_utf8_lossy(&multi.stdout),
            String::from_utf8_lossy(&multi.stderr)
        );
    }
}

#[test]
fn redteam_issue241_global_arena_rollback_shrinks_peak_capacity() {
    use fast_lean_kernel::arena::intern::GlobalArena;
    use fast_lean_kernel::types::{Decl, LevelId, NameId};

    let mut arena = GlobalArena::new();
    let base_mod = arena.intern_name_str(NameId::ANONYMOUS, "Base");
    let prop = arena.intern_sort(LevelId::ZERO);
    let base_ax = arena.intern_name_str(base_mod, "P");
    arena.push_decl(Decl::Axiom {
        name: base_ax,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let ckpt = arena.checkpoint();

    // Simulate a large single-request spike in daemon mode: 150k exprs, 40k names, 12k decls.
    let spike_mod = arena.intern_name_str(NameId::ANONYMOUS, "Spike");
    let mut cur = prop;
    for i in 0..150_000u32 {
        let bv = arena.intern_bvar(i);
        cur = arena.intern_app(cur, bv);
    }
    for i in 0..40_000u64 {
        let nm = arena.intern_name_num(spike_mod, i);
        if i < 12_000 {
            arena.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
    }

    let peak_expr_cap = arena.exprs.nodes.capacity();
    let peak_name_cap = arena.names.capacity();
    let peak_decl_cap = arena.decls.capacity();
    let peak_map_cap = arena.decl_by_name.capacity();
    assert!(peak_expr_cap >= 150_000);
    assert!(peak_name_cap >= 40_000);
    assert!(peak_decl_cap >= 12_000);

    arena.rollback(ckpt);

    assert_eq!(arena.num_decls(), ckpt.decls_len);
    assert_eq!(arena.num_exprs(), ckpt.exprs_len());
    assert_eq!(arena.num_names(), ckpt.names_len);
    assert!(
        arena.exprs.nodes.capacity() < peak_expr_cap,
        "GlobalArena::rollback leaked exprs.nodes capacity: {} (peak {peak_expr_cap})",
        arena.exprs.nodes.capacity()
    );
    assert!(
        arena.names.capacity() < peak_name_cap,
        "GlobalArena::rollback leaked names capacity: {} (peak {peak_name_cap})",
        arena.names.capacity()
    );
    assert!(
        arena.decls.capacity() < peak_decl_cap,
        "GlobalArena::rollback leaked decls capacity: {} (peak {peak_decl_cap})",
        arena.decls.capacity()
    );
    assert!(
        arena.decl_by_name.capacity() < peak_map_cap,
        "GlobalArena::rollback leaked decl_by_name capacity: {} (peak {peak_map_cap})",
        arena.decl_by_name.capacity()
    );
}

// =============================================================================
// CATEGORY 11 (Issue #268): Daemon `roots: ["True"]` Bypass, `--kproof-root`
// Sandbox + I/O Sanitization, Implicit Literal/Nat Axiom Closure, Protocol &
// Incremental Compiler-Axiom Gate
// =============================================================================

#[test]
fn redteam_issue268_daemon_roots_true_cannot_bypass_server_allowed_axioms() {
    let dir = TempDir::new("issue268-roots-true-bypass");
    let lib = dir.path().join("lib");

    // Base .olean defines:
    //   - `True : Prop` (clean axiom-free theorem `∀ P : Prop, P -> P`)
    //   - `propext : Prop` (allowed by server CLI)
    //   - `sorryAx : ∀ P : Prop, P` (FORBIDDEN by server CLI)
    let mut ob = OleanBuilder::new();
    let n_true = ob.name(["True"]);
    let n_propext = ob.name(["propext"]);
    let n_sorry = ob.name(["sorryAx"]);
    let n_p = ob.name(["P"]);
    let n_x = ob.name(["x"]);
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let e_p_to_p = ob.expr_forall0(n_x, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_p, e_prop, e_p_to_p);
    let e_lam_x = ob.expr_lam0(n_x, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_p, e_prop, e_lam_x);
    let e_sorry_ty = ob.expr_forall0(n_p, e_prop, eb0);

    let d_true = ob.thm_decl(n_true, e_poly_id_ty, e_poly_id_val);
    let d_propext = ob.axiom_decl(n_propext, e_prop);
    let d_sorry = ob.axiom_decl(n_sorry, e_sorry_ty);
    write_olean_bytes(
        &lib,
        "Issue268Bypass.Base",
        &ob.finish_module(&[(n_true, d_true), (n_propext, d_propext), (n_sorry, d_sorry)]),
    );

    // Malicious `.kproof`: proves `Evil.Cheat : propext` using `sorryAx propext`.
    let cheat_kp = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue268", "Cheat"]);
        let k_propext = b.name_path(&["propext"]);
        let k_sorry = b.name_path(&["sorryAx"]);
        let k_cheat = b.name_path(&["Evil", "Cheat"]);
        let e_p = b.expr_const(k_propext, &[]);
        let e_s = b.expr_const(k_sorry, &[]);
        let e_val = b.expr_app(e_s, e_p);
        b.decl_thm(k_cheat, &[], e_p, e_val, &[k_cheat]);
        dir.write_file("cheat_sorry.kproof", &b.finish(m, &[k_cheat]))
    };

    // Clean `.kproof`: proves `Good.Ok : propext -> propext` using only `propext`.
    let clean_kp = dir.write_file(
        "clean_ok.kproof",
        &build_base_ax_dep_kproof("Issue268Clean", "Ok", &["propext"], false),
    );

    let q_cheat = json_quote_path(&cheat_kp);
    let q_clean = json_quote_path(&clean_kp);
    let script = format!(
        "{{\"id\":\"bypass-true\",\"kproof\":{q_cheat},\"roots\":[\"True\"]}}\n\
         {{\"id\":\"bypass-true-widen\",\"kproof\":{q_cheat},\"roots\":[\"True\"],\"allowed_axioms\":[\"propext\",\"sorryAx\"]}}\n\
         {{\"id\":\"clean-with-true\",\"kproof\":{q_clean},\"roots\":[\"True\"]}}\n\
         {{\"id\":\"clean-missing-root\",\"kproof\":{q_clean},\"roots\":[\"No.Such.Decl\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );

    // Server passes `--allowed-axioms propext` WITHOUT `--check-axioms-of`!
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "Issue268Bypass.Base",
            "--lean-path",
            lib.to_str().unwrap(),
            "--allowed-axioms",
            "propext",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 5, "lines={lines:?}");

    assert_rejected(
        &lines[0],
        "roots: [\"True\"] MUST NOT bypass server --allowed-axioms propext",
    );
    assert_eq!(
        lines[0]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"]),
        "resp={:?}",
        lines[0]
    );
    assert!(
        lines[0]
            .get("error")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .contains("DISALLOWED_AXIOM"),
        "resp={:?}",
        lines[0]
    );

    assert_rejected(
        &lines[1],
        "roots: [\"True\"] + widened allowed_axioms MUST NOT bypass server --allowed-axioms",
    );
    assert_eq!(
        lines[1]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["sorryAx"]),
        "resp={:?}",
        lines[1]
    );

    assert_accepted(
        &lines[2],
        "clean .kproof with extra root True should accept",
    );
    assert_eq!(
        lines[2].get("used_axioms").and_then(JsonVal::as_str_vec),
        Some(vec!["propext"])
    );
    assert_eq!(
        lines[2]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec![])
    );

    assert_rejected(
        &lines[3],
        "missing explicit client root must still reject with UNKNOWN_DECL",
    );
    assert!(
        lines[3]
            .get("error")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .contains("No.Such.Decl"),
        "resp={:?}",
        lines[3]
    );
}

#[test]
fn redteam_issue268_kproof_root_sandbox_blocks_traversal_symlink_and_sanitizes_io() {
    let dir = TempDir::new("issue268-kproof-sandbox");
    let sandbox_a = dir.path().join("sandbox_a");
    let sandbox_b = dir.path().join("sandbox_b");
    let sibling_evil = dir.path().join("sandbox_a_evil");
    let outside = dir.path().join("outside");
    fs::create_dir_all(sandbox_a.join("sub")).unwrap();
    fs::create_dir_all(&sandbox_b).unwrap();
    fs::create_dir_all(&sibling_evil).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let pure_bytes = build_pure_kproof("SandboxMod", "ok");
    let ok_a = sandbox_a.join("ok.kproof");
    let ok_nested = sandbox_a.join("sub").join("nested.kproof");
    let ok_b = sandbox_b.join("b.kproof");
    let secret_outside = outside.join("secret.kproof");
    let sibling_file = sibling_evil.join("sibling.kproof");
    fs::write(&ok_a, &pure_bytes).unwrap();
    fs::write(&ok_nested, &pure_bytes).unwrap();
    fs::write(&ok_b, &pure_bytes).unwrap();
    fs::write(&secret_outside, &pure_bytes).unwrap();
    fs::write(&sibling_file, &pure_bytes).unwrap();

    // Create an out-of-root link inside `sandbox_a` pointing to `outside` WITHOUT silent skip!
    let escape_dir_link = sandbox_a.join("escape_dir");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, &escape_dir_link)
            .expect("create unix symlink dir escape");
        let escape_file_link = sandbox_a.join("escape_file.kproof");
        std::os::unix::fs::symlink(&secret_outside, &escape_file_link)
            .expect("create unix symlink file escape");
    }
    #[cfg(windows)]
    {
        // NTFS directory junctions (`mklink /J`) work without Admin/Developer privileges on Windows
        // and are resolved by `std::fs::canonicalize`, exercising real out-of-root link escape!
        let status = Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                escape_dir_link.to_str().unwrap(),
                outside.to_str().unwrap(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("spawn cmd mklink /J");
        assert!(
            status.success(),
            "failed to create NTFS junction for sandbox escape test"
        );
    }

    let abs_traversal = format!("{}/../outside/secret.kproof", sandbox_a.display());
    let missing_outside = outside.join("definitely_nonexistent_secret.kproof");
    let escape_via_dir_abs = escape_dir_link.join("secret.kproof");

    let mut script = format!(
        "{{\"id\":\"ok-abs-a\",\"kproof\":{}}}\n\
         {{\"id\":\"ok-rel-a\",\"kproof\":\"sub/nested.kproof\"}}\n\
         {{\"id\":\"ok-abs-b\",\"kproof\":{}}}\n\
         {{\"id\":\"ok-rel-b\",\"kproof\":\"b.kproof\"}}\n\
         {{\"id\":\"trav-rel-1\",\"kproof\":\"../outside/secret.kproof\"}}\n\
         {{\"id\":\"trav-rel-2\",\"kproof\":\"sub/../../outside/secret.kproof\"}}\n\
         {{\"id\":\"trav-abs\",\"kproof\":{}}}\n\
         {{\"id\":\"abs-outside\",\"kproof\":{}}}\n\
         {{\"id\":\"sibling-prefix\",\"kproof\":{}}}\n\
         {{\"id\":\"link-dir-abs\",\"kproof\":{}}}\n\
         {{\"id\":\"link-dir-rel\",\"kproof\":\"escape_dir/secret.kproof\"}}\n\
         {{\"id\":\"missing-outside\",\"kproof\":{}}}\n\
         {{\"id\":\"dir-self\",\"kproof\":{}}}\n",
        json_quote_path(&ok_a),
        json_quote_path(&ok_b),
        json_quote(&abs_traversal),
        json_quote_path(&secret_outside),
        json_quote_path(&sibling_file),
        json_quote_path(&escape_via_dir_abs),
        json_quote_path(&missing_outside),
        json_quote_path(&sandbox_a),
    );
    #[cfg(unix)]
    {
        script.push_str(&format!(
            "{{\"id\":\"link-file-abs\",\"kproof\":{}}}\n\
             {{\"id\":\"link-file-rel\",\"kproof\":\"escape_file.kproof\"}}\n",
            json_quote_path(&sandbox_a.join("escape_file.kproof")),
        ));
    }
    script.push_str("{\"cmd\":\"shutdown\"}\n");

    let kroot_b_flag = format!("--kproof-root={}", sandbox_b.display());
    let out = run_bin(
        &[
            "--serve-kproof",
            "--kproof-root",
            sandbox_a.to_str().unwrap(),
            &kroot_b_flag,
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    let expected_total = if cfg!(unix) { 16 } else { 14 };
    assert_eq!(lines.len(), expected_total, "lines={lines:?}");

    assert_accepted(&lines[0], "absolute path inside sandbox_a");
    assert_accepted(&lines[1], "relative path inside sandbox_a");
    assert_accepted(&lines[2], "absolute path inside sandbox_b");
    assert_accepted(&lines[3], "relative path inside sandbox_b");

    let denied_end = expected_total - 1;
    let mut denied_errors = Vec::new();
    for (idx, resp) in lines[4..denied_end].iter().enumerate() {
        assert_error(resp, &format!("sandbox violation #{}", idx + 4));
        let err = resp.get("error").and_then(JsonVal::as_str).unwrap();
        for forbidden in [
            "secret.kproof",
            "outside",
            "sandbox_a_evil",
            "definitely_nonexistent",
            "os error",
            "No such file",
            "cannot find",
            "Permission denied",
            "Access is denied",
        ] {
            assert!(
                !err.contains(forbidden),
                "sanitized kproof_io leaked `{forbidden}` in response {resp:?}"
            );
        }
        denied_errors.push(err.to_string());
    }
    // Existing out-of-root file (lines[7]) and nonexistent out-of-root file (lines[11]) must
    // produce the exact same sanitized error string (no host file-existence oracle!).
    assert_eq!(
        denied_errors[3], denied_errors[7],
        "existence oracle leak: existing vs missing out-of-root errors differ"
    );

    // CLI validation: `--kproof-root` without `--serve-kproof`, empty root, and nonexistent root
    // must fail cleanly with exit code 2.
    let no_serve = run_bin(&["--kproof-root", sandbox_a.to_str().unwrap()], None);
    assert_eq!(no_serve.status.code(), Some(2));
    let empty_root = run_bin(&["--serve-kproof", "--kproof-root="], None);
    assert_eq!(empty_root.status.code(), Some(2));
    let missing_root = run_bin(
        &[
            "--serve-kproof",
            "--kproof-root",
            dir.path().join("no_such_root_dir").to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(missing_root.status.code(), Some(2));
    let file_as_root = run_bin(
        &["--serve-kproof", "--kproof-root", ok_a.to_str().unwrap()],
        None,
    );
    assert_eq!(file_as_root.status.code(), Some(2));
}

#[test]
fn redteam_issue268_implicit_literal_and_nat_cmp_axioms_in_daemon_and_cli() {
    let dir = TempDir::new("issue268-implicit-lit-axioms");

    // Build a single well-typed standalone `.kproof` with:
    // - Genuine inductive `Nat : Type 0 | zero : Nat | succ : Nat -> Nat` (plus `Nat.rec`)
    // - `Bool : Type 0`, `Bool.true : Bool`, `Bool.false : Bool` (axioms)
    // - `Nat.beq : Nat -> Nat -> Bool`, `Nat.ble : Nat -> Nat -> Bool` (axioms)
    // - `Char : Type 0`, `List.{u} : Type u -> Type u`, `sorryAx : Prop`,
    //   `Char.ofNat : Nat -> Char`, `String.raw : List.{0} Char -> String` (axioms),
    //   genuine inductive `String : Type 0 | mk : List.{0} Char -> String` (plus `String.rec`),
    //   and `String.ofList : List.{0} Char -> String` (def referencing `sorryAx`!)
    // And 4 theorems that NEVER explicitly reference `Bool.true`/`Bool.false`/
    // `String.ofList`/`Char`/`sorryAx`:
    //   1. `ThmLitNat : ∀ P : Prop, P -> P := let _n : Nat := 42 in fun P h => h` (clean inductive Nat!)
    //   2. `ThmLitStr : ∀ P : Prop, P -> P := let _s : String := "hi" in fun P h => h`
    //   3. `ThmNatBeq : Nat -> Nat -> Bool := fun a b => Nat.beq a b`
    //   4. `ThmNatBle : Nat -> Nat -> Bool := fun a b => Nat.ble a b`
    let kp_path = {
        let mut b = KProofBuilder::new();
        let m = b.name_path(&["Issue268", "ImplicitLit"]);
        let n_u = b.name_path(&["u"]);
        let n_motive = b.name_path(&["motive"]);
        let n_zero_case = b.name_path(&["zero"]);
        let n_succ_case = b.name_path(&["succ"]);
        let n_mk_case = b.name_path(&["mk"]);
        let n_t = b.name_path(&["t"]);
        let n_nat = b.name_path(&["Nat"]);
        let n_nat_zero = b.name_path(&["Nat", "zero"]);
        let n_nat_succ = b.name_path(&["Nat", "succ"]);
        let n_nat_rec = b.name_path(&["Nat", "rec"]);
        let n_bool = b.name_path(&["Bool"]);
        let n_bool_true = b.name_path(&["Bool", "true"]);
        let n_bool_false = b.name_path(&["Bool", "false"]);
        let n_nat_beq = b.name_path(&["Nat", "beq"]);
        let n_nat_ble = b.name_path(&["Nat", "ble"]);
        let n_string = b.name_path(&["String"]);
        let n_string_mk = b.name_path(&["String", "mk"]);
        let n_string_rec = b.name_path(&["String", "rec"]);
        let n_char = b.name_path(&["Char"]);
        let n_list = b.name_path(&["List"]);
        let n_char_of_nat = b.name_path(&["Char", "ofNat"]);
        let n_sorry = b.name_path(&["sorryAx"]);
        let n_str_raw = b.name_path(&["String", "raw"]);
        let n_str_of_list = b.name_path(&["String", "ofList"]);
        let n_thm_nat = b.name_path(&["ThmLitNat"]);
        let n_thm_str = b.name_path(&["ThmLitStr"]);
        let n_thm_beq = b.name_path(&["ThmNatBeq"]);
        let n_thm_ble = b.name_path(&["ThmNatBle"]);
        let n_p = b.name_path(&["P"]);
        let n_h = b.name_path(&["h"]);
        let n_a = b.name_path(&["a"]);
        let n_b = b.name_path(&["b"]);
        let n_xs = b.name_path(&["xs"]);
        let n_tmp = b.name_path(&["tmp"]);

        let l_one = b.level_succ(0);
        let l_u = b.level_param(n_u);
        let l_u_succ = b.level_succ(l_u);
        let e_prop = b.expr_sort(0);
        let e_type0 = b.expr_sort(l_one);
        let e_sort_u = b.expr_sort(l_u);
        let e_type_u = b.expr_sort(l_u_succ);
        let eb0 = b.expr_bvar(0);
        let eb1 = b.expr_bvar(1);
        let eb2 = b.expr_bvar(2);
        let eb3 = b.expr_bvar(3);
        let eb4 = b.expr_bvar(4);

        let e_nat = b.expr_const(n_nat, &[]);
        let e_nat_zero = b.expr_const(n_nat_zero, &[]);
        let e_nat_succ = b.expr_const(n_nat_succ, &[]);
        let e_nat_rec_u = b.expr_const(n_nat_rec, &[l_u]);
        let e_bool = b.expr_const(n_bool, &[]);
        let e_string = b.expr_const(n_string, &[]);
        let e_string_mk = b.expr_const(n_string_mk, &[]);
        let e_char = b.expr_const(n_char, &[]);
        let e_list0 = b.expr_const(n_list, &[0]);
        let e_sorry = b.expr_const(n_sorry, &[]);
        let e_str_raw = b.expr_const(n_str_raw, &[]);
        let e_nat_beq = b.expr_const(n_nat_beq, &[]);
        let e_nat_ble = b.expr_const(n_nat_ble, &[]);

        let e_nat_to_nat = b.expr_forall(n_a, e_nat, e_nat, 0);
        let e_nat_to_bool = b.expr_forall(n_b, e_nat, e_bool, 0);
        let e_nat_nat_to_bool = b.expr_forall(n_a, e_nat, e_nat_to_bool, 0);
        let e_typeu_to_typeu = b.expr_forall(n_a, e_type_u, e_type_u, 0);
        let e_nat_to_char = b.expr_forall(n_a, e_nat, e_char, 0);
        let e_list_char = b.expr_app(e_list0, e_char);
        let e_list_char_to_str = b.expr_forall(n_xs, e_list_char, e_string, 0);

        // Genuine `Nat.rec.{u}`
        let nat_motive_ty = b.expr_forall(n_t, e_nat, e_sort_u, 0);
        let nat_zero_minor = b.expr_app(eb0, e_nat_zero);
        let nat_m_a = b.expr_app(eb2, eb0);
        let nat_succ_a = b.expr_app(e_nat_succ, eb1);
        let nat_m_succ_a = b.expr_app(eb3, nat_succ_a);
        let nat_succ_minor_inner = b.expr_forall(n_h, nat_m_a, nat_m_succ_a, 0);
        let nat_succ_minor = b.expr_forall(n_a, e_nat, nat_succ_minor_inner, 0);
        let nat_rec_ret = b.expr_app(eb3, eb0);
        let nat_rec_t3 = b.expr_forall(n_t, e_nat, nat_rec_ret, 0);
        let nat_rec_t2 = b.expr_forall(n_succ_case, nat_succ_minor, nat_rec_t3, 0);
        let nat_rec_t1 = b.expr_forall(n_zero_case, nat_zero_minor, nat_rec_t2, 0);
        let nat_rec_ty = b.expr_forall(n_motive, nat_motive_ty, nat_rec_t1, 0);
        let nat_zero_rhs_2 = b.expr_lam(n_succ_case, nat_succ_minor, eb1, 0);
        let nat_zero_rhs_1 = b.expr_lam(n_zero_case, nat_zero_minor, nat_zero_rhs_2, 0);
        let nat_zero_rhs = b.expr_lam(n_motive, nat_motive_ty, nat_zero_rhs_1, 0);
        let rec_call_0 = b.expr_app(e_nat_rec_u, eb3);
        let rec_call_1 = b.expr_app(rec_call_0, eb2);
        let rec_call_2 = b.expr_app(rec_call_1, eb1);
        let rec_call = b.expr_app(rec_call_2, eb0);
        let succ_app_0 = b.expr_app(eb1, eb0);
        let succ_app = b.expr_app(succ_app_0, rec_call);
        let nat_succ_rhs_3 = b.expr_lam(n_a, e_nat, succ_app, 0);
        let nat_succ_rhs_2 = b.expr_lam(n_succ_case, nat_succ_minor, nat_succ_rhs_3, 0);
        let nat_succ_rhs_1 = b.expr_lam(n_zero_case, nat_zero_minor, nat_succ_rhs_2, 0);
        let nat_succ_rhs = b.expr_lam(n_motive, nat_motive_ty, nat_succ_rhs_1, 0);

        // Genuine `String.rec.{u}` for `inductive String : Type 0 | mk (xs : List.{0} Char) : String`
        let str_motive_ty = b.expr_forall(n_t, e_string, e_sort_u, 0);
        let str_mk_xs = b.expr_app(e_string_mk, eb0);
        let str_m_mk_xs = b.expr_app(eb1, str_mk_xs);
        let str_mk_minor = b.expr_forall(n_xs, e_list_char, str_m_mk_xs, 0);
        let str_rec_ret = b.expr_app(eb2, eb0);
        let str_rec_t2 = b.expr_forall(n_t, e_string, str_rec_ret, 0);
        let str_rec_t1 = b.expr_forall(n_mk_case, str_mk_minor, str_rec_t2, 0);
        let str_rec_ty = b.expr_forall(n_motive, str_motive_ty, str_rec_t1, 0);
        let str_mk_body = b.expr_app(eb1, eb0);
        let str_mk_rhs_2 = b.expr_lam(n_xs, e_list_char, str_mk_body, 0);
        let str_mk_rhs_1 = b.expr_lam(n_mk_case, str_mk_minor, str_mk_rhs_2, 0);
        let str_mk_rhs = b.expr_lam(n_motive, str_motive_ty, str_mk_rhs_1, 0);
        let _ = eb4;

        // `def String.ofList : List.{0} Char -> String := fun xs => let _ : Prop := sorryAx in String.raw xs`
        let e_raw_xs = b.expr_app(e_str_raw, eb1);
        let e_let_sorry = b.expr_let(n_tmp, e_prop, e_sorry, e_raw_xs, true);
        let e_str_of_list_val = b.expr_lam(n_xs, e_list_char, e_let_sorry, 0);

        // `∀ P : Prop, P -> P` and `fun P h => h`
        let e_p_to_p = b.expr_forall(n_h, eb0, eb1, 0);
        let e_poly_id_ty = b.expr_forall(n_p, e_prop, e_p_to_p, 0);
        let e_lam_h = b.expr_lam(n_h, eb0, eb0, 0);
        let e_poly_id_val = b.expr_lam(n_p, e_prop, e_lam_h, 0);

        let e_lit42 = b.expr_lit_nat(42);
        let e_lithi = b.expr_lit_str("hi");
        let e_thm_nat_val = b.expr_let(n_tmp, e_nat, e_lit42, e_poly_id_val, true);
        let e_thm_str_val = b.expr_let(n_tmp, e_string, e_lithi, e_poly_id_val, true);

        // `fun (a b : Nat) => Nat.beq a b` (NO LitNat!)
        let e_beq_a = b.expr_app(e_nat_beq, eb1);
        let e_beq_ab = b.expr_app(e_beq_a, eb0);
        let e_beq_lam_b = b.expr_lam(n_b, e_nat, e_beq_ab, 0);
        let e_beq_val = b.expr_lam(n_a, e_nat, e_beq_lam_b, 0);

        let e_ble_a = b.expr_app(e_nat_ble, eb1);
        let e_ble_ab = b.expr_app(e_ble_a, eb0);
        let e_ble_lam_b = b.expr_lam(n_b, e_nat, e_ble_ab, 0);
        let e_ble_val = b.expr_lam(n_a, e_nat, e_ble_lam_b, 0);

        // Genuine `Nat` inductive block
        b.decl_induct(
            n_nat,
            &[],
            e_type0,
            0,
            0,
            &[n_nat],
            &[n_nat_zero, n_nat_succ],
            0,
            true,
            false,
            false,
        );
        b.decl_ctor(n_nat_zero, &[], e_nat, n_nat, 0, 0, 0, false);
        b.decl_ctor(n_nat_succ, &[], e_nat_to_nat, n_nat, 1, 0, 1, false);
        b.decl_rec(
            n_nat_rec,
            &[n_u],
            nat_rec_ty,
            &[n_nat],
            0,
            0,
            1,
            2,
            &[(n_nat_zero, 0, nat_zero_rhs), (n_nat_succ, 1, nat_succ_rhs)],
            false,
            false,
        );
        b.decl_axiom(n_bool, &[], e_type0, false);
        b.decl_axiom(n_bool_true, &[], e_bool, false);
        b.decl_axiom(n_bool_false, &[], e_bool, false);
        b.decl_axiom(n_nat_beq, &[], e_nat_nat_to_bool, false);
        b.decl_axiom(n_nat_ble, &[], e_nat_nat_to_bool, false);
        b.decl_axiom(n_char, &[], e_type0, false);
        b.decl_axiom(n_list, &[n_u], e_typeu_to_typeu, false);
        b.decl_axiom(n_char_of_nat, &[], e_nat_to_char, false);
        b.decl_axiom(n_sorry, &[], e_prop, false);
        // Genuine `String` inductive block (`String.mk : List.{0} Char -> String`)
        b.decl_induct(
            n_string,
            &[],
            e_type0,
            0,
            0,
            &[n_string],
            &[n_string_mk],
            0,
            false,
            false,
            false,
        );
        b.decl_ctor(
            n_string_mk,
            &[],
            e_list_char_to_str,
            n_string,
            0,
            0,
            1,
            false,
        );
        b.decl_rec(
            n_string_rec,
            &[n_u],
            str_rec_ty,
            &[n_string],
            0,
            0,
            1,
            1,
            &[(n_string_mk, 1, str_mk_rhs)],
            false,
            false,
        );
        b.decl_axiom(n_str_raw, &[], e_list_char_to_str, false);
        b.decl_defn_abbrev(n_str_of_list, &[], e_list_char_to_str, e_str_of_list_val);
        b.decl_thm(n_thm_nat, &[], e_poly_id_ty, e_thm_nat_val, &[n_thm_nat]);
        b.decl_thm(n_thm_str, &[], e_poly_id_ty, e_thm_str_val, &[n_thm_str]);
        b.decl_defn_abbrev(n_thm_beq, &[], e_nat_nat_to_bool, e_beq_val);
        b.decl_defn_abbrev(n_thm_ble, &[], e_nat_nat_to_bool, e_ble_val);

        dir.write_file(
            "implicit_lits.kproof",
            &b.finish(m, &[n_thm_nat, n_thm_str, n_thm_beq, n_thm_ble]),
        )
    };
    let kp_s = kp_path.to_str().unwrap();

    // 0. Genuine inductive `Nat` gives `ThmLitNat` zero axiom dependencies in both CLI and daemon!
    let out_nat = run_bin(
        &[
            "--kproof",
            kp_s,
            "--check-axioms-of",
            "ThmLitNat",
            "--allowed-axioms",
            "",
            "--json",
        ],
        None,
    );
    assert_eq!(
        out_nat.status.code(),
        Some(0),
        "CLI ThmLitNat with genuine inductive Nat must be accepted with 0 axioms, stdout={} stderr={}",
        String::from_utf8_lossy(&out_nat.stdout),
        String::from_utf8_lossy(&out_nat.stderr),
    );

    // 1. One-shot CLI `--kproof --check-axioms-of ... --allowed-axioms ...`
    for (root, allowed, must_contain) in [
        (
            "ThmLitStr",
            "String",
            vec!["Char", "Char.ofNat", "List", "String.raw", "sorryAx"],
        ),
        ("ThmNatBeq", "Bool,Nat.beq", vec!["Bool.false", "Bool.true"]),
        ("ThmNatBle", "Bool,Nat.ble", vec!["Bool.false", "Bool.true"]),
    ] {
        let out = run_bin(
            &[
                "--kproof",
                kp_s,
                "--check-axioms-of",
                root,
                "--allowed-axioms",
                allowed,
                "--json",
            ],
            None,
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "CLI {root}: expected REJECTED (exit 1), stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        let run = parse_oneshot_run(&out);
        let disallowed = run
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec)
            .expect("disallowed_axioms");
        for expected in must_contain {
            assert!(
                disallowed.contains(&expected),
                "CLI {root}: missing implicit axiom `{expected}` in {disallowed:?}"
            );
        }
    }

    // 2. Daemon `--serve-kproof` MUST catch the exact same implicit axioms!
    let q_kp = json_quote_path(&kp_path);
    let script = format!(
        "{{\"id\":\"lit-nat\",\"kproof\":{q_kp},\"roots\":[\"ThmLitNat\"],\"allowed_axioms\":[]}}\n\
         {{\"id\":\"lit-str\",\"kproof\":{q_kp},\"roots\":[\"ThmLitStr\"],\"allowed_axioms\":[\"String\"]}}\n\
         {{\"id\":\"nat-beq\",\"kproof\":{q_kp},\"roots\":[\"ThmNatBeq\"],\"allowed_axioms\":[\"Bool\",\"Nat.beq\"]}}\n\
         {{\"id\":\"nat-ble\",\"kproof\":{q_kp},\"roots\":[\"ThmNatBle\"],\"allowed_axioms\":[\"Bool\",\"Nat.ble\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let out = run_bin(&["--serve-kproof"], Some(script.as_bytes()));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 5);
    assert_accepted(&lines[0], "daemon lit-nat with genuine inductive Nat");

    for (idx, expected_axioms) in [
        (
            1,
            vec!["Char", "Char.ofNat", "List", "String.raw", "sorryAx"],
        ),
        (2, vec!["Bool.false", "Bool.true"]),
        (3, vec!["Bool.false", "Bool.true"]),
    ] {
        assert_rejected(&lines[idx], &format!("daemon implicit case #{idx}"));
        let disallowed = lines[idx]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec)
            .unwrap();
        for ax in expected_axioms {
            assert!(
                disallowed.contains(&ax),
                "daemon case #{idx}: missing implicit axiom `{ax}` in {disallowed:?}"
            );
        }
    }
}

#[test]
fn redteam_issue268_daemon_protocol_hardening_null_control_fields_and_unbounded_stream() {
    let dir = TempDir::new("issue268-protocol");
    let valid_kp = dir.write_file("ok.kproof", &build_pure_kproof("Proto268", "ok"));
    let q_kp = json_quote_path(&valid_kp);

    // 1. Extraneous fields on `ping`, `stats`, `shutdown` must be rejected (with `id` preserved),
    //    and `shutdown` with extraneous fields must NOT terminate the daemon!
    // 2. Explicit JSON `null` on optional `allowed_axioms`, `roots`, `threads` must be accepted!
    let script = format!(
        "{{\"cmd\":\"ping\",\"id\":\"p-bad\",\"kproof\":{q_kp}}}\n\
         {{\"cmd\":\"stats\",\"id\":\"s-bad\",\"threads\":2}}\n\
         {{\"cmd\":\"shutdown\",\"id\":\"q-bad\",\"roots\":[\"True\"]}}\n\
         {{\"id\":\"null-opts\",\"kproof\":{q_kp},\"allowed_axioms\":null,\"roots\":null,\"threads\":null}}\n\
         {{\"cmd\":\"ping\",\"id\":\"still-alive\"}}\n\
         {{\"cmd\":\"shutdown\",\"id\":\"bye\"}}\n"
    );
    let out = run_bin(&["--serve-kproof"], Some(script.as_bytes()));
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 6, "lines={lines:?}");

    for (idx, expected_id) in [(0, "p-bad"), (1, "s-bad"), (2, "q-bad")] {
        assert_error(&lines[idx], &format!("control cmd extraneous field #{idx}"));
        assert_eq!(
            lines[idx].get("id").and_then(JsonVal::as_str),
            Some(expected_id),
            "resp={:?}",
            lines[idx]
        );
    }
    assert_accepted(&lines[3], "explicit null optional fields on check");
    assert_eq!(
        lines[3].get("id").and_then(JsonVal::as_str),
        Some("null-opts")
    );
    assert_eq!(lines[4].get("cmd").and_then(JsonVal::as_str), Some("ping"));
    assert_eq!(
        lines[4].get("id").and_then(JsonVal::as_str),
        Some("still-alive")
    );
    assert_eq!(
        lines[5].get("cmd").and_then(JsonVal::as_str),
        Some("shutdown")
    );

    // 3. Unbounded no-newline stream (> 8 MiB without LF) must terminate cleanly with I/O error
    //    (exit code 2) instead of spinning forever discarding unbounded bytes.
    let huge_no_nl = vec![b'x'; MAX_REQUEST_LINE_BYTES * 9];
    let out_huge = run_bin(&["--serve-kproof"], Some(&huge_no_nl));
    assert_eq!(
        out_huge.status.code(),
        Some(2),
        "unbounded no-newline stream must exit cleanly with code 2, stdout={} stderr={}",
        String::from_utf8_lossy(&out_huge.stdout),
        String::from_utf8_lossy(&out_huge.stderr),
    );
    assert!(
        !String::from_utf8_lossy(&out_huge.stderr).contains("panicked"),
        "stderr={}",
        String::from_utf8_lossy(&out_huge.stderr)
    );
}

#[test]
fn redteam_issue268_daemon_roots_incremental_compiler_gate_on_large_base() {
    let dir = TempDir::new("issue268-inc-roots");
    let lib = dir.path().join("lib");

    // Large preloaded base `.olean` with 2,000 axioms + `True` (clean) + `Lean.trustCompiler`.
    let mut ob = OleanBuilder::new();
    let e_prop = ob.expr_sort_prop();
    let n_p = ob.name(["P"]);
    let n_x = ob.name(["x"]);
    let eb0 = ob.expr_bvar(0);
    let eb1 = ob.expr_bvar(1);
    let e_p_to_p = ob.expr_forall0(n_x, eb0, eb1);
    let e_poly_id_ty = ob.expr_forall0(n_p, e_prop, e_p_to_p);
    let e_lam_x = ob.expr_lam0(n_x, eb0, eb0);
    let e_poly_id_val = ob.expr_lam0(n_p, e_prop, e_lam_x);

    let n_true = ob.name(["True"]);
    let n_tc = ob.name(["Lean", "trustCompiler"]);
    let mut entries = Vec::with_capacity(2002);
    entries.push((n_true, ob.thm_decl(n_true, e_poly_id_ty, e_poly_id_val)));
    entries.push((n_tc, ob.axiom_decl(n_tc, e_prop)));
    for i in 0..2000usize {
        let nm = ob.name(["LargeBase", &format!("ax{i}")]);
        let d = ob.axiom_decl(nm, e_prop);
        entries.push((nm, d));
    }
    write_olean_bytes(&lib, "LargeBase268", &ob.finish_module(&entries));

    // Malicious `.kproof` using base `Lean.trustCompiler` while client sends `"roots": ["True"]`.
    let tc_kp = dir.write_file(
        "smuggle_tc.kproof",
        &build_base_ax_dep_kproof("SmugTc268", "goal", &["Lean", "trustCompiler"], false),
    );
    let q_tc = json_quote_path(&tc_kp);
    let mut script = String::new();
    for i in 0..20usize {
        script.push_str(&format!(
            "{{\"id\":\"tc-{i}\",\"kproof\":{q_tc},\"roots\":[\"True\"]}}\n"
        ));
    }
    script.push_str("{\"cmd\":\"shutdown\"}\n");

    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "LargeBase268",
            "--lean-path",
            lib.to_str().unwrap(),
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 21);
    for (i, line) in lines.iter().enumerate().take(20) {
        assert_declined(
            line,
            &format!("round {i}: incremental compiler gate must decline"),
        );
    }
}

#[test]
fn redteam_issue268_non_kproof_compiler_axiom_root_does_not_preempt_unknown_or_disallowed() {
    let dir = TempDir::new("issue268-compiler-precedence-edge");
    let lib = dir.path().join("lib");

    // Base `.olean` contains:
    //   - `propext : Prop` (allowed by server CLI)
    //   - `Lean.trustCompiler : Prop` (compiler axiom in base library)
    //   - `Base.UsesTrust : Lean.trustCompiler -> Lean.trustCompiler := fun x => x`
    let mut ob = OleanBuilder::new();
    let e_prop = ob.expr_sort_prop();
    let eb0 = ob.expr_bvar(0);
    let n_p = ob.name(["propext"]);
    let n_tc = ob.name(["Lean", "trustCompiler"]);
    let n_uses_tc = ob.name(["Base", "UsesTrust"]);
    let n_x = ob.name(["x"]);
    let e_tc = ob.expr_const0(n_tc);
    let e_tc_imp = ob.expr_forall0(n_x, e_tc, e_tc);
    let e_tc_id = ob.expr_lam0(n_x, e_tc, eb0);
    let d_p = ob.axiom_decl(n_p, e_prop);
    let d_tc = ob.axiom_decl(n_tc, e_prop);
    let d_uses_tc = ob.thm_decl(n_uses_tc, e_tc_imp, e_tc_id);
    write_olean_bytes(
        &lib,
        "PrecEdge268.Base",
        &ob.finish_module(&[(n_p, d_p), (n_tc, d_tc), (n_uses_tc, d_uses_tc)]),
    );

    // Clean `.kproof` using ONLY `propext` (NO compiler axioms!).
    let clean_kp = dir.write_file(
        "clean.kproof",
        &build_base_ax_dep_kproof("PrecEdge268Clean", "Ok", &["propext"], false),
    );
    let q_clean = json_quote_path(&clean_kp);
    let lib_s = lib.to_str().unwrap();

    // Verify one-shot CLI parity first: `--check-axioms-of Base.UsesTrust --allowed-axioms propext`
    // on a CLEAN `.kproof` rejects with `DISALLOWED_AXIOM` (exit 1), NOT `Declined` (exit 2).
    let cli_disallowed = run_bin(
        &[
            "--olean",
            "PrecEdge268.Base",
            "--lean-path",
            lib_s,
            "--kproof",
            clean_kp.to_str().unwrap(),
            "--check-axioms-of",
            "Base.UsesTrust",
            "--allowed-axioms",
            "propext",
            "--json",
        ],
        None,
    );
    assert_eq!(
        cli_disallowed.status.code(),
        Some(1),
        "oneshot CLI parity: stdout={} stderr={}",
        String::from_utf8_lossy(&cli_disallowed.stdout),
        String::from_utf8_lossy(&cli_disallowed.stderr),
    );

    // Daemon under `--allowed-axioms propext`:
    // 1. Clean `.kproof` + `roots: ["Base.UsesTrust", "No.Such.Decl"]` -> MUST reject `UNKNOWN_DECL`
    //    (not `Declined` from non-kproof base root!).
    // 2. Clean `.kproof` + `roots: ["Base.UsesTrust"]` -> MUST reject `DISALLOWED_AXIOM`
    //    (not `Declined` from non-kproof base root!), matching one-shot CLI!
    let script = format!(
        "{{\"id\":\"unk-over-base-tc\",\"kproof\":{q_clean},\"roots\":[\"Base.UsesTrust\",\"No.Such.Decl\"]}}\n\
         {{\"id\":\"disallowed-over-base-tc\",\"kproof\":{q_clean},\"roots\":[\"Base.UsesTrust\"]}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let out = run_bin(
        &[
            "--serve-kproof",
            "--olean",
            "PrecEdge268.Base",
            "--lean-path",
            lib_s,
            "--allowed-axioms",
            "propext",
        ],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 3, "lines={lines:?}");

    assert_rejected(
        &lines[0],
        "non-kproof base compiler axiom must not preempt UNKNOWN_DECL",
    );
    assert!(
        lines[0]
            .get("error")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .contains("UNKNOWN_DECL"),
        "expected UNKNOWN_DECL, got {:?}",
        lines[0]
    );

    assert_rejected(
        &lines[1],
        "non-kproof base compiler axiom must not preempt DISALLOWED_AXIOM",
    );
    assert!(
        lines[1]
            .get("error")
            .and_then(JsonVal::as_str)
            .unwrap_or("")
            .contains("DISALLOWED_AXIOM"),
        "expected DISALLOWED_AXIOM, got {:?}",
        lines[1]
    );
    assert_eq!(
        lines[1]
            .get("disallowed_axioms")
            .and_then(JsonVal::as_str_vec),
        Some(vec!["Lean.trustCompiler"]),
    );
}

#[test]
fn redteam_issue268_kproof_root_preserves_leading_whitespace_in_dir_path() {
    let dir = TempDir::new("issue268-kproof-root-space");
    let spaced_root = dir.path().join(" lead_root");
    fs::create_dir_all(&spaced_root).expect("create leading-space dir");
    let ok_kp = spaced_root.join("ok.kproof");
    fs::write(&ok_kp, build_pure_kproof("LeadSpaceMod", "ok")).expect("write kproof");

    // Pass relative `" lead_root"` from `dir.path()` so the CLI arg string itself begins with
    // whitespace; trimming would look for nonexistent `"lead_root"` and fail startup!
    let script = "{\"id\":\"ok\",\"kproof\":\"ok.kproof\"}\n{\"cmd\":\"shutdown\"}\n";
    let mut cmd = Command::new(BIN);
    cmd.current_dir(dir.path())
        .args(["--serve-kproof", "--kproof-root", " lead_root"])
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn daemon");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait daemon");
    assert_eq!(
        out.status.code(),
        Some(0),
        "leading-space --kproof-root must not be trimmed; stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 2);
    assert_accepted(&lines[0], "kproof inside leading-space --kproof-root");
}

#[cfg(target_os = "linux")]
fn build_multi_decl_pure_kproof(mod_name: &str, count: usize) -> Vec<u8> {
    let mut b = KProofBuilder::new();
    let n_mod = b.name_path(&[mod_name]);
    let n_p = b.name_path(&["P"]);
    let n_h = b.name_path(&["h"]);
    let e_b0 = b.expr_bvar(0);
    let e_b1 = b.expr_bvar(1);
    let e_prop = b.expr_sort(0);
    let e_p2p = b.expr_forall(n_h, e_b0, e_b1, 0);
    let e_ty = b.expr_forall(n_p, e_prop, e_p2p, 0);
    let e_lam_h = b.expr_lam(n_h, e_b0, e_b0, 0);
    let e_val = b.expr_lam(n_p, e_prop, e_lam_h, 0);
    let mut extras = Vec::with_capacity(count);
    for i in 0..count {
        let thm_name = format!("thm_{i}");
        let n_thm = b.name_path(&[mod_name, &thm_name]);
        b.decl_thm(n_thm, &[], e_ty, e_val, &[n_thm]);
        extras.push(n_thm);
    }
    b.finish(n_mod, &extras)
}

#[test]
fn redteam_issue250_sandbox_dir_cli_validation() {
    let dir = TempDir::new("issue250-sandbox-cli");
    let sb = dir.path().join("sb");
    fs::create_dir_all(&sb).unwrap();
    let ok_kp = dir.write_file("sb/ok.kproof", &build_pure_kproof("CliSb250", "ok"));

    let no_serve = run_bin(&["--sandbox-dir", sb.to_str().unwrap()], None);
    assert_eq!(no_serve.status.code(), Some(2));

    let empty = run_bin(&["--serve-kproof", "--sandbox-dir="], None);
    assert_eq!(empty.status.code(), Some(2));

    let blank = run_bin(&["--serve-kproof", "--sandbox-dir", "   "], None);
    assert_eq!(blank.status.code(), Some(2));

    let dup = run_bin(
        &[
            "--serve-kproof",
            "--sandbox-dir",
            sb.to_str().unwrap(),
            "--sandbox-dir",
            sb.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(dup.status.code(), Some(2));

    let missing = run_bin(
        &[
            "--serve-kproof",
            "--sandbox-dir",
            dir.path().join("missing_sb").to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(missing.status.code(), Some(2));

    let file_as_dir = run_bin(
        &["--serve-kproof", "--sandbox-dir", ok_kp.to_str().unwrap()],
        None,
    );
    assert_eq!(file_as_dir.status.code(), Some(2));

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        use std::os::unix::fs::symlink;

        fs::create_dir_all(sb.join("sub")).unwrap();
        let link = dir.path().join("sb_link");
        symlink(&sb, &link).expect("create symlink to sandbox dir");

        let bare = link.to_str().unwrap().to_string();
        let trailing = format!("{bare}/");
        let intermediate = link.join("sub").to_str().unwrap().to_string();
        for (label, path) in [
            ("bare symlink", bare),
            ("trailing-slash symlink", trailing),
            ("intermediate symlink", intermediate),
        ] {
            let out = run_bin(&["--serve-kproof", "--sandbox-dir", &path], None);
            assert_eq!(out.status.code(), Some(2), "{label} must exit with code 2");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("symlink"),
                "{label} expected symlink rejection, got: {stderr}"
            );
        }

        let parent_traversal = format!("{}/../sb", sb.to_str().unwrap());
        let parent_out = run_bin(
            &["--serve-kproof", "--sandbox-dir", &parent_traversal],
            None,
        );
        assert_eq!(
            parent_out.status.code(),
            Some(2),
            "parent traversal --sandbox-dir must exit with code 2"
        );

        let file_trailing = format!("{}/", ok_kp.to_str().unwrap());
        let file_trailing_out = run_bin(&["--serve-kproof", "--sandbox-dir", &file_trailing], None);
        assert_eq!(
            file_trailing_out.status.code(),
            Some(2),
            "regular file with trailing slash must exit with code 2"
        );
    }

    #[cfg(not(target_os = "linux"))]
    {
        let non_linux = run_bin(
            &["--serve-kproof", "--sandbox-dir", sb.to_str().unwrap()],
            None,
        );
        assert_eq!(non_linux.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&non_linux.stderr);
        assert!(
            stderr.contains("--sandbox-dir is only supported on Linux"),
            "unexpected non-Linux stderr: {stderr}"
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn redteam_issue250_linux_sandbox_dir_landlock_and_seccomp_enforced() {
    use std::io::{BufRead, BufReader};
    use std::os::unix::fs::symlink;

    let dir = TempDir::new("issue250-linux-sandbox");
    let sandbox_dir = dir.path().join("sandbox");
    let outside_dir = dir.path().join("outside");
    let lib_dir = dir.path().join("lib");
    fs::create_dir_all(&sandbox_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    // Base `.olean` lives OUTSIDE `sandbox_dir` to verify `.olean` preload happens before
    // Landlock + seccomp confinement takes effect.
    let mut ob = OleanBuilder::new();
    let e_prop = ob.expr_sort_prop();
    let n_propext = ob.name(["propext"]);
    let d_propext = ob.axiom_decl(n_propext, e_prop);
    write_olean_bytes(
        &lib_dir,
        "Sandbox250.Base",
        &ob.finish_module(&[(n_propext, d_propext)]),
    );

    let multi_kp = dir.write_file(
        "sandbox/multi.kproof",
        &build_multi_decl_pure_kproof("Sandbox250Multi", 8),
    );
    let dep_kp = dir.write_file(
        "sandbox/dep.kproof",
        &build_base_ax_dep_kproof("Sandbox250Dep", "thm", &["propext"], false),
    );
    let outside_kp = dir.write_file(
        "outside/secret.kproof",
        &build_pure_kproof("Outside250", "secret"),
    );
    let escape_link = sandbox_dir.join("escape_link.kproof");
    symlink(&outside_kp, &escape_link).expect("create escape symlink");

    let q_multi = json_quote_path(&multi_kp);
    let q_dep = json_quote_path(&dep_kp);
    let q_outside = json_quote_path(&outside_kp);
    let q_link = json_quote_path(&escape_link);
    let q_missing_out = json_quote_path(&outside_dir.join("nonexistent_250.kproof"));

    // Verify WITHOUT `--kproof-root` at both `-j 1` and `-j 4` so kernel Landlock + seccomp
    // enforcement (not userspace path filtering) is proved end-to-end.
    for threads in ["1", "4"] {
        let mut cmd = Command::new(BIN);
        cmd.args([
            "--serve-kproof",
            "--olean",
            "Sandbox250.Base",
            "--lean-path",
            lib_dir.to_str().unwrap(),
            "--sandbox-dir",
            sandbox_dir.to_str().unwrap(),
            "-j",
            threads,
        ])
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let mut child = cmd.spawn().expect("spawn sandboxed daemon");
        let child_pid = child.id();
        let mut stdin = child.stdin.take().expect("piped stdin");
        let mut stdout_reader = BufReader::new(child.stdout.take().expect("piped stdout"));

        // Wait for `ping` round-trip so sandbox setup has finished before reading `/proc/<pid>/status`.
        writeln!(stdin, "{{\"cmd\":\"ping\",\"id\":\"ready\"}}").unwrap();
        stdin.flush().unwrap();
        let mut ping_line = String::new();
        stdout_reader.read_line(&mut ping_line).unwrap();
        if ping_line.is_empty() {
            drop(stdin);
            let out = child.wait_with_output().expect("wait sandboxed daemon");
            panic!(
                "sandboxed daemon exited before ping (-j {threads}, status={:?}): stderr={}",
                out.status.code(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let ping_json = parse_json(ping_line.trim_end_matches('\n'));
        assert_eq!(ping_json.get("cmd").and_then(JsonVal::as_str), Some("ping"));

        let proc_status = fs::read_to_string(format!("/proc/{child_pid}/status"))
            .expect("read child /proc/<pid>/status");
        assert!(
            proc_status.contains("NoNewPrivs:\t1"),
            "NoNewPrivs must be enabled (-j {threads}):\n{proc_status}"
        );
        assert!(
            proc_status.contains("Seccomp:\t2"),
            "Seccomp filter mode (2) must be active (-j {threads}):\n{proc_status}"
        );
        assert!(
            proc_status
                .lines()
                .any(|l| l.starts_with("Seccomp_filters:") && !l.ends_with("\t0")),
            "Seccomp_filters must be >= 1 (-j {threads}):\n{proc_status}"
        );

        let proc_limits = fs::read_to_string(format!("/proc/{child_pid}/limits"))
            .expect("read child /proc/<pid>/limits");
        assert!(
            proc_limits.lines().any(|l| {
                l.starts_with("Max core file size")
                    && l.split_whitespace().collect::<Vec<_>>()[4..6] == ["0", "0"]
            }),
            "RLIMIT_CORE must be 0 (-j {threads}):\n{proc_limits}"
        );

        let mut reqs = format!(
            "{{\"id\":\"in-multi\",\"kproof\":{q_multi},\"threads\":{threads}}}\n\
             {{\"id\":\"in-dep\",\"kproof\":{q_dep},\"threads\":{threads}}}\n\
             {{\"id\":\"out-kp\",\"kproof\":{q_outside}}}\n\
             {{\"id\":\"out-link\",\"kproof\":{q_link}}}\n\
             {{\"id\":\"out-missing\",\"kproof\":{q_missing_out}}}\n"
        );
        let has_etc_hostname = Path::new("/etc/hostname").is_file();
        if has_etc_hostname {
            reqs.push_str("{\"id\":\"etc-hostname\",\"kproof\":\"/etc/hostname\"}\n");
        }
        reqs.push_str("{\"cmd\":\"shutdown\"}\n");
        stdin.write_all(reqs.as_bytes()).unwrap();
        stdin.flush().unwrap();
        drop(stdin);

        let mut resp_lines = Vec::new();
        for line in stdout_reader.lines() {
            let line = line.unwrap();
            if !line.is_empty() {
                resp_lines.push(parse_json(&line));
            }
        }
        let status = child.wait().expect("wait sandboxed daemon");
        assert_eq!(
            status.code(),
            Some(0),
            "daemon exited abnormally at -j {threads}"
        );

        let expected_len = if has_etc_hostname { 7 } else { 6 };
        assert_eq!(resp_lines.len(), expected_len, "lines={resp_lines:?}");
        assert_accepted(&resp_lines[0], &format!("in-multi (-j {threads})"));
        assert_eq!(
            resp_lines[0].get("decls").and_then(JsonVal::as_u64),
            Some(8)
        );
        assert_accepted(&resp_lines[1], &format!("in-dep (-j {threads})"));
        assert_error(
            &resp_lines[2],
            &format!("outside valid .kproof (-j {threads})"),
        );
        assert_error(&resp_lines[3], &format!("outside symlink (-j {threads})"));
        assert_error(&resp_lines[4], &format!("outside missing (-j {threads})"));
        assert_eq!(
            resp_lines[2].get("error").and_then(JsonVal::as_str),
            resp_lines[4].get("error").and_then(JsonVal::as_str),
            "sanitized error must not leak outside file existence"
        );
        if has_etc_hostname {
            assert_error(&resp_lines[5], &format!("/etc/hostname (-j {threads})"));
        }
    }

    // Combined `--sandbox-dir` + `--kproof-root` + leading-whitespace directory path.
    let spaced_sb = dir.path().join(" lead_sandbox");
    fs::create_dir_all(&spaced_sb).unwrap();
    fs::write(
        spaced_sb.join("ok.kproof"),
        build_pure_kproof("LeadSb250", "ok"),
    )
    .unwrap();
    let combo_script = format!(
        "{{\"id\":\"rel-ok\",\"kproof\":\"ok.kproof\",\"threads\":4}}\n\
         {{\"id\":\"out-deny\",\"kproof\":{q_outside}}}\n\
         {{\"cmd\":\"shutdown\"}}\n"
    );
    let mut combo_cmd = Command::new(BIN);
    combo_cmd
        .current_dir(dir.path())
        .args([
            "--serve-kproof",
            "--sandbox-dir",
            " lead_sandbox",
            "--kproof-root",
            " lead_sandbox",
            "-j",
            "4",
        ])
        .env_remove("IN")
        .env_remove("LEAN_PATH")
        .env_remove("LEAN_INIT_LIB")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut combo_child = combo_cmd.spawn().expect("spawn combo sandboxed daemon");
    combo_child
        .stdin
        .take()
        .unwrap()
        .write_all(combo_script.as_bytes())
        .unwrap();
    let combo_out = combo_child.wait_with_output().unwrap();
    assert_eq!(
        combo_out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&combo_out.stderr)
    );
    let combo_lines = parse_jsonl(&combo_out);
    assert_eq!(combo_lines.len(), 3);
    assert_accepted(&combo_lines[0], "combined --sandbox-dir + --kproof-root");
    assert_error(
        &combo_lines[1],
        "combined --sandbox-dir + --kproof-root outside denial",
    );

    // Issue #329: symlinked `--sandbox-dir` MUST be rejected atomically (zero canonicalize TOCTOU).
    let symlink_sb = dir.path().join("symlink_sandbox");
    symlink(&sandbox_dir, &symlink_sb).expect("create symlink to sandbox dir");
    let sym_out = run_bin(
        &[
            "--serve-kproof",
            "--sandbox-dir",
            symlink_sb.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(
        sym_out.status.code(),
        Some(2),
        "symlinked --sandbox-dir must be rejected with exit code 2"
    );
    let sym_stderr = String::from_utf8_lossy(&sym_out.stderr);
    assert!(
        sym_stderr.contains("symlink"),
        "expected symlink rejection message, got: {sym_stderr}"
    );
}

#[cfg(unix)]
#[test]
fn redteam_issue301_kproof_root_pinned_open_blocks_intermediate_dir_escape_and_fifo() {
    use fast_lean_kernel::parse::olean_loader::open_regular_file_within_roots;
    use std::os::unix::fs::symlink;

    let dir = TempDir::new("issue301-kproof-root-pinned");
    let root = dir.path().join("root");
    let outside = dir.path().join("outside");
    fs::create_dir_all(root.join("sub")).unwrap();
    fs::create_dir_all(&outside).unwrap();

    let inside_kp = root.join("sub").join("ok.kproof");
    fs::write(&inside_kp, build_pure_kproof("Pin301", "ok")).unwrap();
    let outside_kp = outside.join("secret.kproof");
    fs::write(&outside_kp, build_pure_kproof("Out301", "secret")).unwrap();

    // Intermediate directory symlink inside root pointing outside root.
    let evil_sub = root.join("evil_sub");
    symlink(&outside, &evil_sub).expect("create intermediate symlink");

    // FIFO inside root must be rejected immediately without hanging.
    let fifo_kp = root.join("trap.kproof");
    let mkfifo = Command::new("mkfifo").arg(&fifo_kp).status().unwrap();
    assert!(mkfifo.success(), "mkfifo failed");

    let canon_root = fs::canonicalize(&root).unwrap();
    let in_root = |p: &Path| p.starts_with(&canon_root) && p != canon_root;

    // 1. Library pinned open accepts valid contained regular file and rejects escape + FIFO.
    let (resolved, _f, meta) = open_regular_file_within_roots(&inside_kp, in_root, "kproof_io")
        .expect("contained regular file must open");
    assert!(in_root(&resolved));
    assert!(meta.is_file());

    let esc_err =
        open_regular_file_within_roots(&evil_sub.join("secret.kproof"), in_root, "kproof_io")
            .expect_err("intermediate dir symlink escaping root must be rejected");
    assert_eq!(esc_err.code, "kproof_io");

    let fifo_err = open_regular_file_within_roots(&fifo_kp, in_root, "kproof_io")
        .expect_err("FIFO inside root must be rejected without blocking");
    assert_eq!(fifo_err.code, "kproof_io");

    // 2. End-to-end `--serve-kproof --kproof-root` rejects intermediate dir symlink & FIFO without hang.
    let script = concat!(
        "{\"id\":\"ok\",\"kproof\":\"sub/ok.kproof\"}\n",
        "{\"id\":\"evil-dir\",\"kproof\":\"evil_sub/secret.kproof\"}\n",
        "{\"id\":\"fifo\",\"kproof\":\"trap.kproof\"}\n",
        "{\"cmd\":\"shutdown\"}\n",
    );
    let out = run_bin(
        &["--serve-kproof", "--kproof-root", root.to_str().unwrap()],
        Some(script.as_bytes()),
    );
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines = parse_jsonl(&out);
    assert_eq!(lines.len(), 4, "lines={lines:?}");
    assert_accepted(&lines[0], "valid sub/ok.kproof inside --kproof-root");
    assert_error(&lines[1], "intermediate dir symlink escape");
    assert_error(&lines[2], "FIFO inside --kproof-root");
    assert_eq!(
        lines[1].get("error").and_then(JsonVal::as_str),
        lines[2].get("error").and_then(JsonVal::as_str),
        "both denials must return the same sanitized error"
    );
}

#[test]
fn issue391_sandbox_strict_cli_validation_e2e_rss_and_direct_builtins() {
    let dir = TempDir::new("issue391-sandbox-strict");
    let valid_ndjson = dir.write_file(
        "valid.ndjson",
        concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
        )
        .as_bytes(),
    );
    let forged_nat = dir.write_file(
        "forged_nat.ndjson",
        concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
        )
        .as_bytes(),
    );
    let sb = dir.path().join("sb");
    fs::create_dir_all(&sb).unwrap();

    // 1. CLI incompatibility rejections across all platforms.
    for args in [
        vec![
            "--serve-kproof",
            "--sandbox-strict",
            "--sandbox-dir",
            sb.to_str().unwrap(),
        ],
        vec!["--olean", "M", "--lazy-proofs", "--sandbox-strict"],
        vec![
            valid_ndjson.to_str().unwrap(),
            "--sandbox-strict",
            "--receipt-out",
            dir.path().join("r.json").to_str().unwrap(),
        ],
        vec![
            valid_ndjson.to_str().unwrap(),
            "--sandbox-strict",
            "--timing-sidecar-out",
            dir.path().join("t.json").to_str().unwrap(),
        ],
        vec![
            valid_ndjson.to_str().unwrap(),
            "--sandbox-strict",
            "--snapshot-out",
            dir.path().join("s.flksnap").to_str().unwrap(),
        ],
    ] {
        let out = run_bin(&args, None);
        assert_eq!(
            out.status.code(),
            Some(2),
            "expected exit 2 for {args:?}, got {:?} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[cfg(target_os = "linux")]
    {
        // 2. One-shot NDJSON under `--sandbox-strict --strict-arena --stats --verify-builtins`
        //    at both `-j 1` and `-j 4`: proves zero-open/openat Landlock + seccomp allows full
        //    multi-threaded verification AND `getrusage(RUSAGE_SELF)` reports non-zero peak RSS
        //    even with `/proc` blocked.
        for threads in ["1", "4"] {
            let ok = run_bin(
                &[
                    valid_ndjson.to_str().unwrap(),
                    "--strict-arena",
                    "--verify-builtins",
                    "--sandbox-strict",
                    "--stats",
                    "-j",
                    threads,
                ],
                None,
            );
            let ok_stderr = String::from_utf8_lossy(&ok.stderr);
            assert_eq!(
                ok.status.code(),
                Some(0),
                "--sandbox-strict -j {threads} valid NDJSON failed: stderr={ok_stderr}"
            );
            let rss_mib = ok_stderr
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix("rss="))
                .and_then(|v| v.strip_suffix("MiB").unwrap_or(v).parse::<f64>().ok())
                .unwrap_or_else(|| panic!("missing rss= in --stats stderr: {ok_stderr}"));
            assert!(
                rss_mib > 0.0,
                "peak_rss_mib() must report > 0.0 MiB under --sandbox-strict -j {threads} via getrusage, got {rss_mib} ({ok_stderr})"
            );
        }

        // 3. DirectProgram `--verify-builtins` under `--sandbox-strict` rejects forged `Nat`.
        let bad = run_bin(
            &[
                forged_nat.to_str().unwrap(),
                "--strict-arena",
                "--verify-builtins",
                "--sandbox-strict",
                "-j",
                "1",
            ],
            None,
        );
        let bad_stderr = String::from_utf8_lossy(&bad.stderr);
        assert_eq!(
            bad.status.code(),
            Some(1),
            "forged Nat must be rejected: stderr={bad_stderr}"
        );
        assert!(
            bad_stderr.contains("BUILTIN_PIN_VIOLATION"),
            "expected BUILTIN_PIN_VIOLATION, got: {bad_stderr}"
        );

        // 4. `--serve-kproof --sandbox-strict` blocks file-path `open`/`openat` while serving `ping`.
        let kp = dir.write_file("blocked.kproof", &build_pure_kproof("Strict391", "ok"));
        let q_kp = json_quote_path(&kp);
        let script = format!(
            "{{\"cmd\":\"ping\",\"id\":\"p1\"}}\n\
             {{\"id\":\"open-blocked\",\"kproof\":{q_kp}}}\n\
             {{\"cmd\":\"shutdown\"}}\n"
        );
        let srv = run_bin(
            &["--serve-kproof", "--sandbox-strict", "-j", "1"],
            Some(script.as_bytes()),
        );
        assert_eq!(
            srv.status.code(),
            Some(0),
            "--serve-kproof --sandbox-strict failed: stderr={}",
            String::from_utf8_lossy(&srv.stderr)
        );
        let lines = parse_jsonl(&srv);
        assert_eq!(lines.len(), 3, "lines={lines:?}");
        assert_eq!(lines[0].get("cmd").and_then(JsonVal::as_str), Some("ping"));
        assert_error(
            &lines[1],
            "file-path open must be blocked under --sandbox-strict",
        );

        // 5. `--snapshot-in` (alone and + `--kproof`) and `--olean + --kproof` under
        //    `--sandbox-strict` must enforce the sandbox without failing on post-sandbox opens.
        let parse_stats_rss_mib = |stderr: &str| -> f64 {
            stderr
                .split_whitespace()
                .find_map(|tok| tok.strip_prefix("rss="))
                .and_then(|v| v.strip_suffix("MiB").unwrap_or(v).parse::<f64>().ok())
                .unwrap_or_else(|| panic!("missing rss= in --stats stderr: {stderr}"))
        };
        let base_olean_dir = dir.path().join("olean_strict");
        write_olean_bytes(
            &base_olean_dir,
            "StrictBase",
            &OleanBuilder::new().finish_module(&[]),
        );
        let snap_file = dir.path().join("strict_base.flksnap");
        let make_snap = run_bin(
            &[
                "--olean",
                "StrictBase",
                "--lean-path",
                base_olean_dir.to_str().unwrap(),
                "--snapshot-out",
                snap_file.to_str().unwrap(),
                "-j",
                "1",
            ],
            None,
        );
        assert_eq!(
            make_snap.status.code(),
            Some(0),
            "snapshot creation failed: stderr={}",
            String::from_utf8_lossy(&make_snap.stderr)
        );

        let snap_only = run_bin(
            &[
                "--snapshot-in",
                snap_file.to_str().unwrap(),
                "--sandbox-strict",
                "--stats",
                "-j",
                "1",
            ],
            None,
        );
        assert_eq!(
            snap_only.status.code(),
            Some(0),
            "--snapshot-in --sandbox-strict failed: stderr={}",
            String::from_utf8_lossy(&snap_only.stderr)
        );
        let snap_only_rss = parse_stats_rss_mib(&String::from_utf8_lossy(&snap_only.stderr));
        assert!(snap_only_rss > 0.0, "expected getrusage RSS > 0");

        let snap_kp = run_bin(
            &[
                "--snapshot-in",
                snap_file.to_str().unwrap(),
                "--kproof",
                kp.to_str().unwrap(),
                "--sandbox-strict",
                "--stats",
                "-j",
                "1",
            ],
            None,
        );
        assert_eq!(
            snap_kp.status.code(),
            Some(0),
            "--snapshot-in --kproof --sandbox-strict failed: stderr={}",
            String::from_utf8_lossy(&snap_kp.stderr)
        );
        let snap_kp_rss = parse_stats_rss_mib(&String::from_utf8_lossy(&snap_kp.stderr));
        assert!(snap_kp_rss > 0.0, "expected getrusage RSS > 0");

        let olean_kp = run_bin(
            &[
                "--olean",
                "StrictBase",
                "--lean-path",
                base_olean_dir.to_str().unwrap(),
                "--kproof",
                kp.to_str().unwrap(),
                "--sandbox-strict",
                "--stats",
                "-j",
                "1",
            ],
            None,
        );
        assert_eq!(
            olean_kp.status.code(),
            Some(0),
            "--olean --kproof --sandbox-strict failed: stderr={}",
            String::from_utf8_lossy(&olean_kp.stderr)
        );
        let olean_kp_rss = parse_stats_rss_mib(&String::from_utf8_lossy(&olean_kp.stderr));
        assert!(olean_kp_rss > 0.0, "expected getrusage RSS > 0");
    }

    #[cfg(not(target_os = "linux"))]
    {
        let non_linux = run_bin(&[valid_ndjson.to_str().unwrap(), "--sandbox-strict"], None);
        assert_eq!(non_linux.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&non_linux.stderr);
        assert!(
            stderr.contains("--sandbox-strict is only supported on Linux"),
            "unexpected non-Linux stderr: {stderr}"
        );

        let base_olean_dir = dir.path().join("olean_strict_nonlinux");
        write_olean_bytes(
            &base_olean_dir,
            "StrictBase",
            &OleanBuilder::new().finish_module(&[]),
        );
        let snap_file = dir.path().join("strict_base_nl.flksnap");
        let make_snap = run_bin(
            &[
                "--olean",
                "StrictBase",
                "--lean-path",
                base_olean_dir.to_str().unwrap(),
                "--snapshot-out",
                snap_file.to_str().unwrap(),
                "-j",
                "1",
            ],
            None,
        );
        assert_eq!(make_snap.status.code(), Some(0));
        let kp_nl = dir.write_file("nl.kproof", &build_pure_kproof("StrictNL", "ok"));
        for args in [
            vec![
                "--snapshot-in",
                snap_file.to_str().unwrap(),
                "--sandbox-strict",
            ],
            vec![
                "--snapshot-in",
                snap_file.to_str().unwrap(),
                "--kproof",
                kp_nl.to_str().unwrap(),
                "--sandbox-strict",
            ],
            vec![
                "--olean",
                "StrictBase",
                "--lean-path",
                base_olean_dir.to_str().unwrap(),
                "--kproof",
                kp_nl.to_str().unwrap(),
                "--sandbox-strict",
            ],
        ] {
            let out = run_bin(&args, None);
            assert_eq!(
                out.status.code(),
                Some(2),
                "non-Linux must fail closed for {args:?}"
            );
            let se = String::from_utf8_lossy(&out.stderr);
            assert!(
                se.contains("--sandbox-strict is only supported on Linux"),
                "unexpected stderr for {args:?}: {se}"
            );
        }
    }
}
