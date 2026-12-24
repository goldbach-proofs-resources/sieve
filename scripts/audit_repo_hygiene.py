#!/usr/bin/env python3
"""Read-only pre-release repository hygiene audit (Python 3.10+)."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

try:
    import tomllib
except ModuleNotFoundError:
    tomllib = None


CHECKS = ("Cargo dependencies", "Rust unsafe", "Secret patterns", "Python scripts", "Shell scripts")
IGNORED = {".git", "target", "__pycache__"}
SECRET = re.compile(
    r"-{5}BEGIN [^\r\n]*?PRIVATE KEY-{5}"
    r"|AKID[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|(?<![A-Za-z0-9_-])sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}"
    r"|(?:~|/root|/home/[^/\s\"'`]+|/Users/[^/\s\"'`]+)/[^\s\"'`]*\.pe" r"m\b"
    r"|[^\s\"'`]*/\.ssh/[^\s\"'`]*\.pe" r"m\b"
)
BASH_LINE_RE = re.compile(r"line (\d+):")
SCAN_TARGETS = (
    ("src", {".rs"}),
    ("crates", {".rs", ".toml"}),
    ("tests", {".rs"}),
    ("scripts", {".py", ".sh"}),
    (".github/workflows", {".yml", ".yaml"}),
    ("docs", {".md"}),
)
DEP_TABLES = {"dependencies", "dev-dependencies", "build-dependencies",
              "dev_dependencies", "build_dependencies"}
BANNED = {"serde", "serde_json", "syn", "quote", "proc-macro2"}
CRATES_IO_SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_allowed_workspace_path_dep(path_val, manifest_dir, allowed_member_dirs):
    if not isinstance(path_val, str) or not path_val or manifest_dir is None or not allowed_member_dirs:
        return False
    try:
        resolved = (manifest_dir / path_val).resolve()
    except OSError:
        return False
    return resolved in allowed_member_dirs


def dependencies(doc, manifest_dir=None, allowed_member_dirs=None):
    groups = [doc, doc.get("workspace", {}), *doc.get("target", {}).values()]
    for group in groups:
        if not isinstance(group, dict):
            continue
        for table in DEP_TABLES.intersection(group):
            tbl = group[table]
            if not isinstance(tbl, dict):
                continue
            for name, spec in tbl.items():
                package = spec.get("package", name) if isinstance(spec, dict) else name
                if name in BANNED or package in BANNED:
                    yield name, package, f"forbidden dependency {name if name in BANNED else package}"
                if isinstance(spec, dict):
                    if "git" in spec:
                        yield name, package, f"forbidden git dependency {name}"
                    if "path" in spec and not _is_allowed_workspace_path_dep(
                        spec["path"], manifest_dir, allowed_member_dirs
                    ):
                        yield name, package, f"forbidden path dependency {name}"
                    if "registry" in spec:
                        yield name, package, f"forbidden custom registry dependency {name}"


def _fallback_cargo_findings(source, manifest_dir=None, allowed_member_dirs=None):
    in_dep = False
    sec_re = re.compile(r"^\s*\[([^\]]+)\]\s*$")
    key_re = re.compile(r'^\s*(?:"([^"]+)"|([A-Za-z0-9_-]+))\s*=\s*(.*)$')
    pkg_re = re.compile(r'package\s*=\s*["\']([^"\']+)["\']')
    path_re = re.compile(r'\bpath\s*=\s*["\']([^"\']+)["\']')
    for lineno, raw in enumerate(source.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        msec = sec_re.match(line)
        if msec:
            parts = [p.strip().strip('"').strip("'") for p in msec.group(1).split(".")]
            if parts and parts[0] in ("patch", "replace"):
                yield lineno, f"forbidden Cargo [{parts[0]}] override"
            in_dep = any(p in DEP_TABLES for p in parts)
            continue
        if in_dep:
            mkey = key_re.match(line)
            if mkey:
                name = mkey.group(1) or mkey.group(2)
                rhs = mkey.group(3)
                mpkg = pkg_re.search(rhs)
                pkg = mpkg.group(1) if mpkg else name
                if name in BANNED or pkg in BANNED:
                    yield lineno, "forbidden dependency " + (name if name in BANNED else pkg)
                if re.search(r"\bgit\s*=", rhs):
                    yield lineno, f"forbidden git dependency {name}"
                mpath = path_re.search(rhs)
                if mpath and not _is_allowed_workspace_path_dep(
                    mpath.group(1), manifest_dir, allowed_member_dirs
                ):
                    yield lineno, f"forbidden path dependency {name}"
                elif not mpath and re.search(r"\bpath\s*=", rhs):
                    yield lineno, f"forbidden path dependency {name}"


def cargo_findings(source, manifest_dir=None, allowed_member_dirs=None):
    if tomllib is None:
        yield from _fallback_cargo_findings(source, manifest_dir, allowed_member_dirs)
        return
    try:
        doc = tomllib.loads(source)
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        yield 1, "invalid dependency manifest"
        return
    lines = source.splitlines(keepends=True)
    for forbidden_sec in ("patch", "replace"):
        if forbidden_sec in doc:
            lineno = next(
                (i for i, ln in enumerate(lines, 1)
                 if re.match(rf"^\s*\[{forbidden_sec}(?:\.|\])", ln)),
                1,
            )
            yield lineno, f"forbidden Cargo [{forbidden_sec}] override"
    pending = set(dependencies(doc, manifest_dir, allowed_member_dirs))
    # Locate each parsed dependency finding at its first complete TOML declaration.
    for number in range(1, len(lines) + 1):
        if not pending:
            break
        try:
            found = pending.intersection(
                dependencies(tomllib.loads("".join(lines[:number])), manifest_dir, allowed_member_dirs)
            )
        except tomllib.TOMLDecodeError:
            continue
        for item in sorted(found):
            yield number, item[2]
        pending -= found
    for item in sorted(pending):
        yield 1, item[2]


def cargo_lock_findings(source, local_pkg_names):
    if isinstance(local_pkg_names, str):
        local_pkg_names = {local_pkg_names}
    if tomllib is None:
        pkg_name = None
        pkg_line = 1
        has_source = False
        has_checksum = False
        for lineno, raw in enumerate(source.splitlines(), 1):
            stripped = raw.strip()
            if stripped == "[[package]]":
                if pkg_name is not None and pkg_name not in local_pkg_names:
                    if not has_source:
                        yield pkg_line, f"Cargo.lock package {pkg_name} missing crates.io source"
                    if not has_checksum:
                        yield pkg_line, f"Cargo.lock package {pkg_name} missing valid checksum"
                pkg_name, pkg_line, has_source, has_checksum = None, lineno, False, False
            elif stripped.startswith("name = "):
                pkg_name = stripped.split("=", 1)[1].strip().strip('"')
                if pkg_name in BANNED:
                    yield lineno, f"forbidden Cargo.lock package {pkg_name}"
            elif stripped.startswith("source = "):
                val = stripped.split("=", 1)[1].strip().strip('"')
                has_source = (val == CRATES_IO_SOURCE)
                if not has_source:
                    yield lineno, f"non-crates.io Cargo.lock source for {pkg_name}: {val}"
            elif stripped.startswith("checksum = "):
                val = stripped.split("=", 1)[1].strip().strip('"')
                has_checksum = bool(HEX64_RE.match(val))
                if not has_checksum:
                    yield lineno, f"invalid Cargo.lock checksum for {pkg_name}"
        if pkg_name is not None and pkg_name not in local_pkg_names:
            if not has_source:
                yield pkg_line, f"Cargo.lock package {pkg_name} missing crates.io source"
            if not has_checksum:
                yield pkg_line, f"Cargo.lock package {pkg_name} missing valid checksum"
        return
    try:
        doc = tomllib.loads(source)
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        yield 1, "invalid Cargo.lock"
        return
    lines = source.splitlines()
    name_lines = {}
    for lineno, raw in enumerate(lines, 1):
        m = re.match(r'^\s*name\s*=\s*"([^"]+)"', raw)
        if m:
            name_lines.setdefault(m.group(1), []).append(lineno)
    seen_counts = {}
    for pkg in doc.get("package", []):
        if not isinstance(pkg, dict):
            continue
        name = pkg.get("name", "<unknown>")
        idx = seen_counts.get(name, 0)
        seen_counts[name] = idx + 1
        lineno = (name_lines.get(name) or [1])[min(idx, len(name_lines.get(name) or [1]) - 1)]
        if name in BANNED:
            yield lineno, f"forbidden Cargo.lock package {name}"
        if name in local_pkg_names and "source" not in pkg:
            continue
        src = pkg.get("source")
        if src != CRATES_IO_SOURCE:
            yield lineno, f"Cargo.lock package {name} has non-crates.io source: {src!r}"
        ck = pkg.get("checksum")
        if not isinstance(ck, str) or not HEX64_RE.match(ck):
            yield lineno, f"Cargo.lock package {name} missing valid crates.io SHA-256 checksum"


# Match literals before interpreting their contents as Rust punctuation or keywords.
RUST = re.compile(r'''//[^\n]*|/\*|\b(?:br|cr|r)(?P<h>\#*)".*?"(?P=h)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'|\bunsafe\b''', re.S)
DELIMITER = re.compile(r"/\*|\*/")
SANDBOX_SYSCALL = re.compile(
    r"\s+(?:fn\s+raw_syscall6\s*\(|\{\s*raw_syscall6\s*\([^};]*\}\s*;?)"
)


SANDBOX_FILES = frozenset({"crates/flk-cli/src/sandbox_linux.rs"})
FFI_FILES = frozenset({"crates/flk-ffi/src/lib.rs"})
RSS_TELEMETRY_FILES = frozenset({"crates/flk-cli/src/report.rs"})
FFI_BOUNDARY = re.compile(
    r'\s+(?:extern\s+"C"\s+fn\s+flk_[a-z0-9_]+\s*\('
    r'|\{\s*(?:std::slice::from_raw_parts(?:_mut)?|CStr::from_ptr|Box::from_raw|flk_[a-z0-9_]+)\s*\([^};]*\}\s*;?)'
)
RSS_TELEMETRY_FFI = re.compile(
    r"\s+\{\s*(?:getrusage|GetCurrentProcess|K32GetProcessMemoryInfo)\s*\([^};]*\}\s*;?"
)


def rust_findings(source, path):
    pos = 0
    while match := RUST.search(source, pos):
        pos = match.end()
        if match[0] == "/*":
            depth = 1
            for mark in DELIMITER.finditer(source, pos):
                depth += 1 if mark[0] == "/*" else -1
                if depth == 0:
                    pos = mark.end()
                    break
            else:
                break
        elif match[0] == "unsafe":
            if path in SANDBOX_FILES and SANDBOX_SYSCALL.match(source, pos):
                continue
            if path in FFI_FILES and FFI_BOUNDARY.match(source, pos):
                continue
            if path in RSS_TELEMETRY_FILES and RSS_TELEMETRY_FFI.match(source, pos):
                continue
            yield source.count("\n", 0, match.start()) + 1, "unregistered unsafe"


def python_findings(source):
    try:
        tree = ast.parse(source)
        compile(tree, "<audit>", "exec")
    except SyntaxError as error:
        yield error.lineno or 1, "invalid Python syntax"
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "shell":
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                yield node.lineno, "shell=True"


def shell_findings(file_path):
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        return
    if os.name == "nt":
        # On Windows, `bash` on PATH is often WSL `bash.exe`, which rejects native
        # `C:\...` paths and `\r\n` pipe encoding from `text=True`; stream LF bytes via stdin.
        script_bytes = file_path.read_bytes().replace(b"\r\n", b"\n")
        proc = subprocess.run(
            [bash_bin, "-n"],
            input=script_bytes,
            shell=False, capture_output=True,
        )
        stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
        stdout_txt = (proc.stdout or b"").decode("utf-8", errors="replace")
    else:
        proc = subprocess.run(
            [bash_bin, "-n", str(file_path)],
            shell=False, capture_output=True, text=True, errors="replace",
        )
        stderr_txt = proc.stderr or ""
        stdout_txt = proc.stdout or ""
    if proc.returncode != 0:
        err = (stderr_txt or stdout_txt or "invalid bash syntax").strip()
        lines = [ln for ln in err.splitlines() if ln.strip() and not ln.strip().startswith("wsl:")]
        first = lines[0] if lines else (err.splitlines()[0] if err else "invalid bash syntax")
        m = BASH_LINE_RE.search(first)
        lineno = int(m.group(1)) if m else 1
        yield lineno, f"invalid bash syntax: {first}"


def files(root):
    def unreadable(error):
        raise error

    for top_name in ("Cargo.toml", "Cargo.lock", "build.rs", "README.md"):
        top = root / top_name
        if top.resolve() == top and top.is_file():
            yield top
    for folder, suffixes in SCAN_TARGETS:
        start = root / folder
        if start.resolve() != start or not start.is_dir():
            continue
        for directory, dirs, names in os.walk(start, onerror=unreadable):
            base = Path(directory)
            dirs[:] = sorted(d for d in dirs if d not in IGNORED and
                             (base / d).resolve() == base / d)
            for name in sorted(names):
                path = base / name
                if path.suffix in suffixes and path.resolve() == path and path.is_file():
                    yield path


def _parse_pkg_name(manifest_path):
    raw = manifest_path.resolve().read_text(encoding="utf-8", errors="replace")
    if tomllib is not None:
        try:
            name = tomllib.loads(raw).get("package", {}).get("name")
            if isinstance(name, str) and name:
                return name
        except tomllib.TOMLDecodeError:
            pass
    m = re.search(r'^\s*name\s*=\s*"([^"]+)"', raw, re.M)
    return m.group(1) if m else None


def _discover_workspace_info(root):
    root_resolved = root.resolve()
    local_pkg_names = set()
    allowed_member_dirs = set()
    cargo_toml = root / "Cargo.toml"
    if not cargo_toml.is_file():
        return {"fast-lean-kernel"}, allowed_member_dirs
    root_name = _parse_pkg_name(cargo_toml)
    local_pkg_names.add(root_name or "fast-lean-kernel")
    raw = cargo_toml.resolve().read_text(encoding="utf-8", errors="replace")
    members = []
    if tomllib is not None:
        try:
            ws = tomllib.loads(raw).get("workspace", {})
            if isinstance(ws, dict) and isinstance(ws.get("members"), list):
                members = [m for m in ws["members"] if isinstance(m, str)]
        except tomllib.TOMLDecodeError:
            pass
    else:
        m = re.search(r"(?ms)^\s*\[workspace\].*?^\s*members\s*=\s*\[([^\]]*)\]", raw)
        if m:
            members = re.findall(r'"([^"]+)"', m.group(1))
    for rel in members:
        if rel.startswith("/") or ".." in Path(rel).parts:
            continue
        mdir = (root_resolved / rel).resolve()
        if root_resolved not in mdir.parents or not mdir.is_dir():
            continue
        m_toml = mdir / "Cargo.toml"
        if m_toml.is_file():
            allowed_member_dirs.add(mdir)
            mname = _parse_pkg_name(m_toml)
            if mname:
                local_pkg_names.add(mname)
    return local_pkg_names, allowed_member_dirs


def audit(root, allowed):
    violations = []
    local_pkg_names, allowed_member_dirs = _discover_workspace_info(root)
    for file in files(root):
        path = file.relative_to(root).as_posix()
        source = file.resolve().read_text(encoding="utf-8", errors="replace")
        checks = [(CHECKS[2], ((i, "possible hardcoded secret") for i, line in
                               enumerate(source.splitlines(), 1) if SECRET.search(line)))]
        if path == "Cargo.toml" or (path.startswith("crates/") and path.endswith("/Cargo.toml")):
            checks.append((CHECKS[0], cargo_findings(source, file.parent.resolve(), allowed_member_dirs)))
        elif path == "Cargo.lock":
            checks.append((CHECKS[0], cargo_lock_findings(source, local_pkg_names)))
        elif path == "build.rs" or path.endswith("/build.rs"):
            checks.append((CHECKS[0], [(1, "forbidden build.rs build script")]))
        elif (path.startswith("src/") or (path.startswith("crates/") and path.endswith(".rs"))) and path not in allowed:
            checks.append((CHECKS[1], rust_findings(source, path)))
        elif path.startswith("scripts/") and path.endswith(".py"):
            checks.append((CHECKS[3], python_findings(source)))
        elif path.startswith("scripts/") and path.endswith(".sh"):
            checks.append((CHECKS[4], shell_findings(file.resolve())))
        for check, hits in checks:
            violations.extend(dict(check=check, path=path, line=n, reason=r) for n, r in hits)
    summary = []
    for name in CHECKS:
        count = sum(v["check"] == name for v in violations)
        summary.append(dict(check=name, status="FAIL" if count else "PASS", findings=count))
    return dict(root=str(root), ok=not violations, checks=summary, violations=violations)


def self_test():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        kernel = root / "src/kernel"
        kernel.mkdir(parents=True)
        (kernel / "decl.rs").write_text("pub fn safe_only() -> u32 { 42 }\n", encoding="utf-8")
        good_lock = (
            '[[package]]\nname = "fast-lean-kernel"\nversion = "0.1.0"\n\n'
            '[[package]]\nname = "memchr"\nversion = "2.8.4"\n'
            f'source = "{CRATES_IO_SOURCE}"\n'
            'checksum = "' + "a" * 64 + '"\n'
        )
        bad_lock_git = (
            '[[package]]\nname = "evil"\nversion = "0.1.0"\n'
            'source = "git+https://example.invalid/evil.git"\n'
        )
        bad_lock_ck = (
            '[[package]]\nname = "memchr"\nversion = "2.8.4"\n'
            f'source = "{CRATES_IO_SOURCE}"\n'
        )
        bad_lock_pm = (
            '[[package]]\nname = "syn"\nversion = "2.0.0"\n'
            f'source = "{CRATES_IO_SOURCE}"\n'
            'checksum = "' + "b" * 64 + '"\n'
        )
        cases = [
            (None, "", 0),
            ("Cargo.lock", good_lock, 0),
            ("Cargo.lock", bad_lock_git, 1),
            ("Cargo.lock", bad_lock_ck, 1),
            ("Cargo.lock", bad_lock_pm, 1),
            ("Cargo.toml", '[dependencies]\nserde="1"\n', 1),
            ("Cargo.toml", '[dependencies]\nfoo = { git = "https://example.invalid/foo" }\n', 1),
            ("Cargo.toml", '[patch.crates-io]\nmemchr = { path = "../evil" }\n', 1),
            ("build.rs", "fn main() {}\n", 1),
            ("src/kernel/decl.rs", "let m = unsafe { Mmap::map(&file) };\n", 1),
            ("src/lib.rs", "unsafe fn example() {}\n", 1),
            ("src/sandbox_linux.rs", "unsafe fn raw_syscall6(nr: usize) -> isize { 0 }\n", 1),
            ("crates/flk-cli/src/sandbox_linux.rs", "unsafe fn raw_syscall6(nr: usize) -> isize { 0 }\nfn call() { let _ = unsafe { raw_syscall6(0) }; }\n", 0),
            ("crates/flk-cli/src/sandbox_linux.rs", "unsafe fn arbitrary_evil() {}\n", 1),
            ("crates/flk-cli/src/report.rs", "fn rss() { let _ = unsafe { getrusage(0, &mut u) }; let p = unsafe { GetCurrentProcess() }; let _ = unsafe { K32GetProcessMemoryInfo(p, &mut c, cb) }; }\n", 0),
            ("crates/flk-cli/src/report.rs", "unsafe fn arbitrary_evil() {}\n", 1),
            ("crates/flk-cli/src/report.rs", "fn bad() { unsafe { GetCurrentProcess(); arbitrary_evil(); } }\n", 1),
            ("crates/flk-ffi/src/lib.rs", 'pub unsafe extern "C" fn flk_verify_ndjson(p: *const u8, n: usize) -> i32 { let _ = unsafe { std::slice::from_raw_parts(p, n) }; 0 }\npub unsafe extern "C" fn flk_session_free(p: *mut u8) { if !p.is_null() { drop(unsafe { Box::from_raw(p) }); } }\n', 0),
            ("crates/flk-ffi/src/lib.rs", "unsafe fn arbitrary_evil() {}\n", 1),
            ("crates/flk-ffi/src/lib.rs", "fn bad() { unsafe { flk_version(); arbitrary_evil(); } }\n", 1),
            ("crates/flk-kernel/src/bad.rs", "unsafe fn forbidden_in_workspace_crate() {}\n", 1),
            ("crates/flk-ir/build.rs", "fn main() {}\n", 1),
            ("tests/test.rs", "// " + "-" * 5 + "BEGIN PRIVATE KEY-----\n", 1),
            ("scripts/job.py", "run(shell=True)\n", 1),
            ("scripts/job.py", "def (\n", 1),
            ("scripts/ok.sh", "#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", 0),
            ("scripts/bad.sh", "#!/usr/bin/env bash\nif [ 1 -eq 1 ; then\n", 1),
            ("scripts/leak.sh", 'KEY="/root/.ssh/' + 'spot.pe' + 'm"\n', 1),
            (".github/workflows/ci.yml", "env:\n  AWS_KEY: " + "AKIA" + "0123456789ABCDEF\n", 1),
            ("docs/leak_gh.md", "token: " + "ghp_" + "A" * 36 + "\n", 1),
            ("docs/leak_sk.md", "api_key=" + "sk-" + "a" * 24 + "\n", 1),
        ]
        cmd = [sys.executable, __file__, "--strict", "--json", "--root"]
        for name, sample, expected in cases:
            saved = None
            if name:
                file = root / name
                if file.exists():
                    saved = file.read_text(encoding="utf-8")
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(sample, encoding="utf-8")
            result = subprocess.run([*cmd, tmp], capture_output=True)
            if result.returncode != expected or json.loads(result.stdout)["ok"] != (expected == 0):
                raise RuntimeError(f"self-test failed for {name}: rc={result.returncode}, out={result.stdout}")
            if name:
                if saved is not None:
                    file.write_text(saved, encoding="utf-8")
                else:
                    file.unlink()
        if subprocess.run([*cmd, root / "missing"], capture_output=True).returncode != 2:
            raise RuntimeError("missing root accepted")
    print("Self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository directory")
    parser.add_argument("--allow-unsafe-file", action="extend", nargs="+", default=[],
                        metavar="RELPATH", help="allow unsafe in these additional Rust files")
    parser.add_argument("--strict", action="store_true", help="exit 1 on findings")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    parser.add_argument("--self-test", action="store_true", help="exercise synthetic repositories")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    root = args.root.resolve()
    if not root.is_dir():
        parser.error("--root must be an existing directory")
    allowed = set()
    for entry in map(Path, args.allow_unsafe_file):
        if entry.anchor or ".." in entry.parts:
            parser.error("--allow-unsafe-file requires repository-relative paths")
        allowed.add(entry.as_posix())
    try:
        report = audit(root, allowed)
    except OSError:
        parser.error("could not read repository inputs")
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print("# Repository hygiene audit\n\n| Check | Status | Findings |\n|---|---|---:|")
        for row in report["checks"]:
            print("| {check} | {status} | {findings} |".format(**row))
        if report["violations"]:
            print("\n## Violations (first 20)\n")
            for hit in report["violations"][:20]:
                print("- {path}:{line}: {reason}".format(**hit))
    return int(args.strict and not report["ok"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
