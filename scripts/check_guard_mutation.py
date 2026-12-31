#!/usr/bin/env python3
"""Single-guard mutation testing runner with anti-crash-masquerading checks.

Reads guard definitions from `tests/guard_mutation/guards.toml` (or `--guards`),
mutates one guard at a time inside an isolated temporary directory, recompiles
only the affected Rust target(s) directly via `rustc -C debuginfo=0`, and
verifies both:
  1. `positive_test` passes (the mutant compiled and did not break the kernel);
  2. `negative_test` fails cleanly via assertion failure without crashes,
     signals, timeouts, or production-code panics.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

try:
    import tomllib as _tomllib
except ModuleNotFoundError:
    _tomllib = None


class TOMLDecodeError(ValueError):
    """TOML parse error raised by the Python 3.10 pure-stdlib fallback parser."""


TOML_DECODE_ERRORS: tuple[type[BaseException], ...] = (
    (_tomllib.TOMLDecodeError, TOMLDecodeError)
    if _tomllib is not None
    else (TOMLDecodeError,)
)

_BARE_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
_DEC_INT_RE = re.compile(r"^[+-]?(?:0|[1-9](?:_?[0-9])*)$")
_HEX_INT_RE = re.compile(r"^0x[0-9A-Fa-f](?:_?[0-9A-Fa-f])*$")
_OCT_INT_RE = re.compile(r"^0o[0-7](?:_?[0-7])*$")
_BIN_INT_RE = re.compile(r"^0b[01](?:_?[01])*$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:(?:0|[1-9](?:_?[0-9])*)(?:\.[0-9](?:_?[0-9])*)?(?:[eE][+-]?[0-9](?:_?[0-9])*)?|inf|nan)$"
)


class _MiniTomlParser:
    """Minimal TOML 1.0 subset parser for Python 3.10 compatibility."""

    def __init__(self, text: str) -> None:
        self.text = text.replace("\r\n", "\n")
        self.n = len(self.text)
        self.i = 0

    def _err(self, msg: str) -> TOMLDecodeError:
        lineno = self.text.count("\n", 0, self.i) + 1
        return TOMLDecodeError(f"TOML parse error at line {lineno}: {msg}")

    def _skip_ws_inline(self) -> None:
        while self.i < self.n and self.text[self.i] in (" ", "\t"):
            self.i += 1

    def _skip_ws_and_comments(self) -> None:
        while self.i < self.n:
            ch = self.text[self.i]
            if ch in (" ", "\t", "\n"):
                self.i += 1
            elif ch == "#":
                nl = self.text.find("\n", self.i)
                self.i = self.n if nl == -1 else nl + 1
            else:
                break

    def _expect_eol(self) -> None:
        self._skip_ws_inline()
        if self.i < self.n and self.text[self.i] == "#":
            nl = self.text.find("\n", self.i)
            self.i = self.n if nl == -1 else nl
        if self.i < self.n:
            if self.text[self.i] != "\n":
                raise self._err(f"unexpected trailing character {self.text[self.i]!r}")
            self.i += 1

    def _parse_escape(self) -> str:
        if self.i >= self.n:
            raise self._err("unterminated escape sequence")
        esc = self.text[self.i]
        self.i += 1
        simple = {
            "b": "\b",
            "t": "\t",
            "n": "\n",
            "f": "\f",
            "r": "\r",
            '"': '"',
            "\\": "\\",
        }
        if esc in simple:
            return simple[esc]
        if esc in ("u", "U"):
            width = 4 if esc == "u" else 8
            hex_part = self.text[self.i : self.i + width]
            if len(hex_part) != width or not re.fullmatch(r"[0-9A-Fa-f]+", hex_part):
                raise self._err(f"invalid unicode escape \\{esc}{hex_part}")
            self.i += width
            codepoint = int(hex_part, 16)
            if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
                raise self._err(f"invalid unicode scalar value U+{codepoint:04X}")
            return chr(codepoint)
        raise self._err(f"unknown escape sequence \\{esc}")

    def _parse_basic_string(self) -> str:
        assert self.text[self.i] == '"'
        self.i += 1
        out: list[str] = []
        while self.i < self.n:
            ch = self.text[self.i]
            if ch == '"':
                self.i += 1
                return "".join(out)
            if ch == "\n":
                raise self._err("newline inside single-line basic string")
            if ch == "\\":
                self.i += 1
                out.append(self._parse_escape())
            else:
                out.append(ch)
                self.i += 1
        raise self._err("unterminated basic string")

    def _parse_multiline_basic_string(self) -> str:
        assert self.text.startswith('"""', self.i)
        self.i += 3
        if self.i < self.n and self.text[self.i] == "\n":
            self.i += 1
        out: list[str] = []
        while self.i < self.n:
            if self.text.startswith('"""', self.i):
                qend = self.i
                while qend < self.n and self.text[qend] == '"':
                    qend += 1
                qlen = qend - self.i
                if qlen > 5:
                    raise self._err("too many consecutive quotes in multiline basic string")
                if qlen > 3:
                    out.append('"' * (qlen - 3))
                self.i = qend
                return "".join(out)
            ch = self.text[self.i]
            if ch == "\\":
                self.i += 1
                # Line-ending backslash trims trailing whitespace and newlines.
                j = self.i
                while j < self.n and self.text[j] in (" ", "\t"):
                    j += 1
                if j < self.n and self.text[j] == "\n":
                    self.i = j + 1
                    while self.i < self.n and self.text[self.i] in (" ", "\t", "\n"):
                        self.i += 1
                else:
                    out.append(self._parse_escape())
            else:
                out.append(ch)
                self.i += 1
        raise self._err("unterminated multiline basic string")

    def _parse_literal_string(self) -> str:
        assert self.text[self.i] == "'"
        self.i += 1
        start = self.i
        while self.i < self.n:
            ch = self.text[self.i]
            if ch == "'":
                val = self.text[start : self.i]
                self.i += 1
                return val
            if ch == "\n":
                raise self._err("newline inside single-line literal string")
            self.i += 1
        raise self._err("unterminated literal string")

    def _parse_multiline_literal_string(self) -> str:
        assert self.text.startswith("'''", self.i)
        self.i += 3
        if self.i < self.n and self.text[self.i] == "\n":
            self.i += 1
        out: list[str] = []
        while self.i < self.n:
            if self.text.startswith("'''", self.i):
                qend = self.i
                while qend < self.n and self.text[qend] == "'":
                    qend += 1
                qlen = qend - self.i
                if qlen > 5:
                    raise self._err("too many consecutive quotes in multiline literal string")
                if qlen > 3:
                    out.append("'" * (qlen - 3))
                self.i = qend
                return "".join(out)
            out.append(self.text[self.i])
            self.i += 1
        raise self._err("unterminated multiline literal string")

    def _parse_key_segment(self) -> str:
        if self.i >= self.n:
            raise self._err("expected key, got EOF")
        ch = self.text[self.i]
        if ch == '"':
            return self._parse_basic_string()
        if ch == "'":
            return self._parse_literal_string()
        m = _BARE_KEY_RE.match(self.text, self.i)
        if m is None:
            raise self._err(f"invalid key starting with {ch!r}")
        self.i = m.end()
        return m.group(0)

    def _parse_dotted_key(self) -> list[str]:
        parts = [self._parse_key_segment()]
        while True:
            self._skip_ws_inline()
            if self.i < self.n and self.text[self.i] == ".":
                self.i += 1
                self._skip_ws_inline()
                parts.append(self._parse_key_segment())
            else:
                break
        return parts

    def _parse_array(self) -> list[object]:
        assert self.text[self.i] == "["
        self.i += 1
        items: list[object] = []
        while True:
            self._skip_ws_and_comments()
            if self.i >= self.n:
                raise self._err("unterminated array")
            if self.text[self.i] == "]":
                self.i += 1
                return items
            items.append(self._parse_value())
            self._skip_ws_and_comments()
            if self.i >= self.n:
                raise self._err("unterminated array")
            if self.text[self.i] == ",":
                self.i += 1
            elif self.text[self.i] == "]":
                self.i += 1
                return items
            else:
                raise self._err(f"expected ',' or ']' in array, got {self.text[self.i]!r}")

    def _parse_inline_table(self) -> dict[str, object]:
        assert self.text[self.i] == "{"
        self.i += 1
        table: dict[str, object] = {}
        self._skip_ws_inline()
        if self.i < self.n and self.text[self.i] == "}":
            self.i += 1
            return table
        while True:
            self._skip_ws_inline()
            keys = self._parse_dotted_key()
            self._skip_ws_inline()
            if self.i >= self.n or self.text[self.i] != "=":
                raise self._err("expected '=' in inline table")
            self.i += 1
            self._skip_ws_inline()
            val = self._parse_value()
            self._assign_dotted(table, keys, val)
            self._skip_ws_inline()
            if self.i >= self.n:
                raise self._err("unterminated inline table")
            if self.text[self.i] == ",":
                self.i += 1
            elif self.text[self.i] == "}":
                self.i += 1
                return table
            else:
                raise self._err(f"expected ',' or '}}' in inline table, got {self.text[self.i]!r}")

    def _parse_value(self) -> object:
        self._skip_ws_inline()
        if self.i >= self.n:
            raise self._err("expected value, got EOF")
        if self.text.startswith("'''", self.i):
            return self._parse_multiline_literal_string()
        if self.text.startswith('"""', self.i):
            return self._parse_multiline_basic_string()
        ch = self.text[self.i]
        if ch == "'":
            return self._parse_literal_string()
        if ch == '"':
            return self._parse_basic_string()
        if ch == "[":
            return self._parse_array()
        if ch == "{":
            return self._parse_inline_table()
        start = self.i
        while self.i < self.n and self.text[self.i] not in " \t\n,]}#":
            self.i += 1
        tok = self.text[start : self.i]
        if not tok:
            raise self._err(f"unexpected character {ch!r} while parsing value")
        if tok == "true":
            return True
        if tok == "false":
            return False
        if _DEC_INT_RE.match(tok):
            return int(tok.replace("_", ""), 10)
        if _HEX_INT_RE.match(tok):
            return int(tok.replace("_", ""), 16)
        if _OCT_INT_RE.match(tok):
            return int(tok.replace("_", ""), 8)
        if _BIN_INT_RE.match(tok):
            return int(tok.replace("_", ""), 2)
        if _FLOAT_RE.match(tok):
            return float(tok.replace("_", ""))
        raise self._err(f"invalid TOML scalar value {tok!r}")

    def _assign_dotted(
        self, target: dict[str, object], keys: list[str], value: object
    ) -> None:
        cur = target
        for part in keys[:-1]:
            nxt = cur.get(part)
            if nxt is None:
                nxt = {}
                cur[part] = nxt
            elif not isinstance(nxt, dict):
                raise self._err(f"cannot traverse non-table key {part!r}")
            cur = nxt
        leaf = keys[-1]
        if leaf in cur:
            raise self._err(f"duplicate key {leaf!r}")
        cur[leaf] = value

    def _navigate_table(
        self, root: dict[str, object], keys: list[str]
    ) -> dict[str, object]:
        cur: dict[str, object] = root
        for part in keys:
            nxt = cur.get(part)
            if nxt is None:
                nxt = {}
                cur[part] = nxt
                cur = nxt
            elif isinstance(nxt, list):
                if not nxt or not isinstance(nxt[-1], dict):
                    raise self._err(f"expected array of tables for {part!r}")
                cur = nxt[-1]
            elif isinstance(nxt, dict):
                cur = nxt
            else:
                raise self._err(f"key {part!r} is not a table")
        return cur

    def parse(self) -> dict[str, object]:
        root: dict[str, object] = {}
        cur: dict[str, object] = root
        while True:
            self._skip_ws_and_comments()
            if self.i >= self.n:
                break
            if self.text.startswith("[[", self.i):
                self.i += 2
                self._skip_ws_inline()
                keys = self._parse_dotted_key()
                self._skip_ws_inline()
                if not self.text.startswith("]]", self.i):
                    raise self._err("expected ']]' closing array-of-tables header")
                self.i += 2
                self._expect_eol()
                parent = self._navigate_table(root, keys[:-1])
                leaf = keys[-1]
                arr = parent.get(leaf)
                if arr is None:
                    arr = []
                    parent[leaf] = arr
                elif not isinstance(arr, list):
                    raise self._err(f"cannot redefine non-array key {leaf!r} as [[{leaf}]]")
                entry: dict[str, object] = {}
                arr.append(entry)
                cur = entry
            elif self.text[self.i] == "[":
                self.i += 1
                self._skip_ws_inline()
                keys = self._parse_dotted_key()
                self._skip_ws_inline()
                if self.i >= self.n or self.text[self.i] != "]":
                    raise self._err("expected ']' closing table header")
                self.i += 1
                self._expect_eol()
                cur = self._navigate_table(root, keys)
            else:
                keys = self._parse_dotted_key()
                self._skip_ws_inline()
                if self.i >= self.n or self.text[self.i] != "=":
                    raise self._err("expected '=' after key")
                self.i += 1
                self._skip_ws_inline()
                val = self._parse_value()
                self._expect_eol()
                self._assign_dotted(cur, keys, val)
        return root


def _parse_toml_fallback(text: str) -> dict[str, object]:
    return _MiniTomlParser(text).parse()


def parse_toml(text: str) -> dict[str, object]:
    if _tomllib is not None:
        return _tomllib.loads(text)
    return _parse_toml_fallback(text)


NON_KILL_ERROR_MARKERS = (
    "PANIC",
    "SIGSEGV",
    "SIGABRT",
    "SIGBUS",
    "SIGILL",
    "SIGFPE",
    "fatal runtime error",
    "stack overflow",
    "memory allocation of",
    "entered unreachable code",
    "index out of bounds",
    "called `Option::unwrap()`",
    "called `Result::unwrap()`",
    "attempt to subtract with overflow",
    "attempt to add with overflow",
    "attempt to multiply with overflow",
    "attempt to divide by zero",
    "timed out",
)

SIGNAL_EXIT_CODES = {132, 134, 135, 136, 137, 139}

FAIL_CLOSED_FILES = {
    "Cargo.toml",
    "Cargo.lock",
    ".github/workflows/ci.yml",
    "scripts/check_guard_mutation.py",
    "tests/guard_mutation/guards.toml",
    "src/lib.rs",
    "src/main.rs",
    "crates/flk-ir/Cargo.toml",
    "crates/flk-ir/src/lib.rs",
    "crates/flk-ir/src/types.rs",
    "crates/flk-kernel/Cargo.toml",
    "crates/flk-kernel/src/lib.rs",
    "crates/flk-kernel/src/audit_support.rs",
    "crates/flk-kernel/src/readback.rs",
    "crates/flk-kernel/src/session.rs",
    "crates/flk-builtins-audit/Cargo.toml",
    "crates/flk-builtins-audit/src/lib.rs",
    "crates/flk-frontend/Cargo.toml",
    "crates/flk-cli/Cargo.toml",
}

FAIL_CLOSED_DIR_PREFIXES = (
    "crates/flk-ir/src/arena/intern/",
    "crates/flk-builtins-audit/src/",
    "crates/flk-cli/src/",
    "crates/flk-frontend/src/parse/olean/",
    "crates/flk-kernel/src/source/",
    "crates/flk-kernel/src/tcb_core/",
    "crates/flk-kernel/src/accel_vm/",
)


def is_fail_closed_path(rel_path: str, fail_closed_set: set[str]) -> bool:
    return rel_path in fail_closed_set or any(
        rel_path.startswith(prefix) and rel_path.endswith(".rs")
        for prefix in FAIL_CLOSED_DIR_PREFIXES
    )

TEST_PASS_RE = re.compile(r"test result: ok\. (\d+) passed; (\d+) failed;")
TEST_FAIL_RE = re.compile(r"test result: FAILED\. (\d+) passed; (\d+) failed;")
# Rust paths can contain drive letters and spaces. Use the :line:column:
# suffix as the delimiter without consuming the following message line.
PANIC_LOC_RE = re.compile(r"panicked at ([^\r\n]+?):(\d+):(\d+):")
MOD_TESTS_RE = re.compile(r"^\s*mod\s+tests\s*\{", re.MULTILINE)


@dataclass(frozen=True)
class GuardSpec:
    guard_id: str
    category: str
    file: str
    anchor: str
    replacement: str
    target: str
    positive_test: str
    negative_test: str
    positive_target: str
    negative_target: str
    description: str = ""


@dataclass
class CrateInfo:
    pkg_name: str
    crate_name: str
    rel_dir: str
    edition: str
    pkg_version: str
    lib_src_rel: str | None
    direct_deps: dict[str, str]
    features: set[str]
    prebuilt_lib_rlib: str | None = None


@dataclass
class BuildContext:
    root: Path
    pkg_name: str
    crate_name: str
    edition: str
    pkg_version: str
    dep_args: list[str]
    prebuilt_lib_rlib: str
    prebuilt_bin_exe: str | None
    target_srcs: dict[tuple[str, str], Path]
    mod_tests_line: dict[str, int | None]
    dep_dirs: list[str] = None  # type: ignore[assignment]
    ext_rlibs: dict[str, str] = None  # type: ignore[assignment]
    crates: dict[str, CrateInfo] = None  # type: ignore[assignment]
    workspace_topo: list[str] = None  # type: ignore[assignment]


_CFG_TEST_MOD_TESTS_RE = re.compile(
    r"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+tests\s*;"
)


def find_mod_tests_start_line(text: str) -> int | None:
    best: int | None = None
    lines = text.splitlines()
    for idx, line in enumerate(lines, 1):
        if re.match(r"^\s*mod\s+tests\s*\{", line):
            best = idx
            break
    return best


def find_test_module_start_line(root: Path, rs_path: Path) -> int | None:
    inline = find_mod_tests_start_line(rs_path.read_text(encoding="utf-8", errors="replace"))
    if inline is not None:
        return inline
    stem = rs_path.stem
    if stem and stem.isidentifier() and rs_path.name not in ("lib.rs", "main.rs", "mod.rs"):
        cfg_mod_re = re.compile(
            rf"#\[cfg\(test\)\]\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+{re.escape(stem)}\s*;"
        )
        for parent_mod in (
            rs_path.parent.with_suffix(".rs"),
            rs_path.parent / "mod.rs",
            rs_path.parent / "lib.rs",
        ):
            if parent_mod.is_file():
                parent_txt = parent_mod.read_text(encoding="utf-8", errors="replace")
                if cfg_mod_re.search(parent_txt):
                    return 1
    return None


def load_guards(guards_path: Path) -> list[GuardSpec]:
    raw = parse_toml(guards_path.read_text(encoding="utf-8"))
    entries = raw.get("guards")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{guards_path}: expected non-empty [[guards]] list")

    seen_ids: set[str] = set()
    guards: list[GuardSpec] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError(f"{guards_path}: guard #{idx} is not a table")
        gid = str(item.get("id", "")).strip()
        if not gid or not re.match(r"^[A-Za-z0-9_.-]+$", gid):
            raise ValueError(f"{guards_path}: guard #{idx} has invalid id {gid!r}")
        if gid in seen_ids:
            raise ValueError(f"{guards_path}: duplicate guard id {gid!r}")
        seen_ids.add(gid)

        file_rel = str(item.get("file", "")).strip().replace("\\", "/")
        anchor = str(item.get("anchor", ""))
        replacement = str(item.get("replacement", ""))
        target = str(item.get("target", "")).strip()
        pos_test = str(item.get("positive_test", "")).strip()
        neg_test = str(item.get("negative_test", "")).strip()
        pos_target = str(item.get("positive_target", target)).strip()
        neg_target = str(item.get("negative_target", target)).strip()
        category = str(item.get("category", "kernel")).strip()
        desc = str(item.get("description", "")).strip()

        if not file_rel or file_rel.startswith("/") or ".." in Path(file_rel).parts:
            raise ValueError(f"{guards_path}: guard {gid!r} has invalid file {file_rel!r}")
        if not anchor or not replacement or anchor == replacement:
            raise ValueError(f"{guards_path}: guard {gid!r} has empty or noop mutation")
        if not pos_test or not neg_test:
            raise ValueError(f"{guards_path}: guard {gid!r} missing positive_test/negative_test")
        if not pos_target or not neg_target:
            raise ValueError(f"{guards_path}: guard {gid!r} missing target")

        guards.append(
            GuardSpec(
                guard_id=gid,
                category=category,
                file=file_rel,
                anchor=anchor,
                replacement=replacement,
                target=target or pos_target,
                positive_test=pos_test,
                negative_test=neg_test,
                positive_target=pos_target,
                negative_target=neg_target,
                description=desc,
            )
        )
    return guards


def _parse_direct_deps(manifest: dict) -> dict[str, str]:
    deps: dict[str, str] = {}
    for section in ("dependencies", "dev-dependencies"):
        tbl = manifest.get(section, {})
        if not isinstance(tbl, dict):
            continue
        for dep_key, spec in tbl.items():
            alias = dep_key.replace("-", "_")
            real_pkg = (
                spec.get("package", dep_key) if isinstance(spec, dict) else dep_key
            ).replace("-", "_")
            deps[real_pkg] = alias
    return deps


def _topo_sort_crates(crates: dict[str, CrateInfo]) -> list[str]:
    in_deg: dict[str, int] = {k: 0 for k in crates}
    rev: dict[str, list[str]] = {k: [] for k in crates}
    for cname, cinfo in crates.items():
        for dep in cinfo.direct_deps:
            if dep in crates and dep != cname:
                in_deg[cname] += 1
                rev[dep].append(cname)
    queue = sorted(k for k, d in in_deg.items() if d == 0)
    order: list[str] = []
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        for nxt in sorted(rev[cur]):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    for k in sorted(crates):
        if k not in order:
            order.append(k)
    return order


def discover_cargo_context(root: Path, locked: bool) -> BuildContext:
    root_res = root.resolve()
    manifest = parse_toml((root / "Cargo.toml").read_text(encoding="utf-8"))
    pkg = manifest["package"]
    pkg_name = pkg["name"]
    crate_name = pkg_name.replace("-", "_")
    ws_pkg = manifest.get("workspace", {}).get("package", {})
    if not isinstance(ws_pkg, dict):
        ws_pkg = {}

    def _resolve_pkg_field(tbl: dict, key: str, default: str) -> str:
        val = tbl.get(key)
        if isinstance(val, dict) and val.get("workspace") is True:
            val = ws_pkg.get(key)
        return str(val) if val is not None else default

    edition = _resolve_pkg_field(pkg, "edition", "2021")
    pkg_version = _resolve_pkg_field(pkg, "version", "0.1.0")

    ws_members_raw = manifest.get("workspace", {}).get("members", [])
    ws_members = [m for m in ws_members_raw if isinstance(m, str)] if isinstance(ws_members_raw, list) else []

    crates: dict[str, CrateInfo] = {}
    manifest_to_crate: dict[Path, str] = {}
    root_lib_rel = "src/lib.rs" if (root / "src" / "lib.rs").is_file() else None
    crates[crate_name] = CrateInfo(
        pkg_name=pkg_name,
        crate_name=crate_name,
        rel_dir="",
        edition=edition,
        pkg_version=pkg_version,
        lib_src_rel=root_lib_rel,
        direct_deps=_parse_direct_deps(manifest),
        features=set(),
    )
    manifest_to_crate[(root_res / "Cargo.toml").resolve()] = crate_name

    for rel in ws_members:
        rel_norm = rel.replace("\\", "/").strip("/")
        m_toml = root_res / rel_norm / "Cargo.toml"
        if not m_toml.is_file():
            continue
        m_doc = parse_toml(m_toml.read_text(encoding="utf-8"))
        m_pkg = m_doc.get("package", {})
        if not isinstance(m_pkg, dict) or "name" not in m_pkg:
            continue
        m_pkg_name = str(m_pkg["name"])
        m_crate_name = m_pkg_name.replace("-", "_")
        m_lib = f"{rel_norm}/src/lib.rs" if (root_res / rel_norm / "src" / "lib.rs").is_file() else None
        crates[m_crate_name] = CrateInfo(
            pkg_name=m_pkg_name,
            crate_name=m_crate_name,
            rel_dir=rel_norm,
            edition=_resolve_pkg_field(m_pkg, "edition", edition),
            pkg_version=_resolve_pkg_field(m_pkg, "version", pkg_version),
            lib_src_rel=m_lib,
            direct_deps=_parse_direct_deps(m_doc),
            features=set(),
        )
        manifest_to_crate[m_toml.resolve()] = m_crate_name

    cmd = ["cargo", "test", "--no-run", "--message-format=json"]
    if ws_members:
        cmd.insert(2, "--workspace")
    if locked:
        cmd.append("--locked")
    proc = subprocess.run(
        cmd,
        cwd=root,
        shell=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo test --no-run failed (exit={proc.returncode}):\n{proc.stderr}"
        )

    dep_dirs: set[str] = set()
    ext_rlibs: dict[str, str] = {}
    prebuilt_lib_rlib: str | None = None
    prebuilt_bin_exe: str | None = None
    target_srcs: dict[tuple[str, str], Path] = {}

    for line in proc.stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact":
            continue
        manifest_raw = msg.get("manifest_path", "")
        manifest_p = Path(manifest_raw).resolve() if manifest_raw else None
        owner = manifest_to_crate.get(manifest_p) if manifest_p is not None else None
        target = msg.get("target", {})
        kinds = target.get("kind", [])
        t_name = target.get("name", "")
        t_norm = t_name.replace("-", "_")
        is_test = bool(msg.get("profile", {}).get("test", False))
        filenames = msg.get("filenames", [])
        exe = msg.get("executable")

        if any(k in ("lib", "rlib", "proc-macro") for k in kinds) and not is_test:
            for fn in filenames:
                if fn.endswith((".rlib", ".so", ".dylib")):
                    dep_dirs.add(str(Path(fn).parent))
                    if fn.endswith(".rlib"):
                        ext_rlibs[t_norm] = fn

        if owner is not None:
            cinfo = crates[owner]
            for feat in msg.get("features", []):
                if isinstance(feat, str) and feat:
                    cinfo.features.add(feat)
            src_path = Path(target["src_path"])
            if "lib" in kinds:
                if exe is None and not is_test:
                    for fn in filenames:
                        if fn.endswith(".rlib"):
                            cinfo.prebuilt_lib_rlib = fn
                            if owner == crate_name:
                                prebuilt_lib_rlib = fn
                if owner == crate_name:
                    target_srcs[("lib", crate_name)] = src_path
            elif "bin" in kinds and owner == crate_name:
                target_srcs[("bin", t_name)] = src_path
                if not is_test and exe:
                    prebuilt_bin_exe = exe
            elif "test" in kinds and owner == crate_name:
                target_srcs[("test", t_name)] = src_path

    if prebuilt_lib_rlib is None:
        raise RuntimeError("could not locate prebuilt library .rlib from cargo output")

    root_info = crates[crate_name]
    dep_args: list[str] = []
    for feat in sorted(root_info.features):
        dep_args.extend(["--cfg", f'feature="{feat}"'])
    for d in sorted(dep_dirs):
        dep_args.extend(["-L", f"dependency={d}"])
    for real_pkg, alias in sorted(root_info.direct_deps.items()):
        if real_pkg in ext_rlibs:
            dep_args.extend(["--extern", f"{alias}={ext_rlibs[real_pkg]}"])

    mod_tests_line: dict[str, int | None] = {}
    scan_dirs: list[Path] = []
    if (root / "src").is_dir():
        scan_dirs.append(root / "src")
    for cinfo in crates.values():
        if cinfo.rel_dir:
            msrc = root / cinfo.rel_dir / "src"
            if msrc.is_dir():
                scan_dirs.append(msrc)
    for src_root in scan_dirs:
        for rs in src_root.rglob("*.rs"):
            rel = rs.relative_to(root).as_posix()
            mod_tests_line[rel] = find_test_module_start_line(root, rs)

    return BuildContext(
        root=root,
        pkg_name=pkg_name,
        crate_name=crate_name,
        edition=edition,
        pkg_version=pkg_version,
        dep_args=dep_args,
        prebuilt_lib_rlib=prebuilt_lib_rlib,
        prebuilt_bin_exe=prebuilt_bin_exe,
        target_srcs=target_srcs,
        mod_tests_line=mod_tests_line,
        dep_dirs=sorted(dep_dirs),
        ext_rlibs=ext_rlibs,
        crates=crates,
        workspace_topo=_topo_sort_crates(crates),
    )


def validate_anchors(root: Path, guards: list[GuardSpec]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for g in guards:
        fpath = (root / g.file).resolve()
        if root.resolve() not in fpath.parents or not fpath.is_file():
            errors.append(
                {
                    "id": g.guard_id,
                    "status": "ERROR",
                    "reason": f"target source file not found: {g.file}",
                }
            )
            continue
        text = fpath.read_text(encoding="utf-8")
        count = text.count(g.anchor)
        if count != 1:
            errors.append(
                {
                    "id": g.guard_id,
                    "status": "ERROR",
                    "reason": f"anchor must match exactly once in {g.file}, matched {count} times",
                }
            )
    return errors


def _norm_slash_path(raw: str) -> str:
    norm = raw.replace("\\", "/")
    if norm.startswith("//?/"):
        norm = norm[4:]
    if len(norm) >= 3 and norm[1:3] == ":/" and norm[0].isalpha():
        norm = norm[0].upper() + norm[1:]
    return norm


def _normalize_repo_panic_path(
    raw_path: str,
    root: Path,
    work_dir: Path | None,
) -> str | None:
    norm = _norm_slash_path(raw_path)
    prefixes: list[str] = []
    for base in (work_dir, root):
        if base is None:
            continue
        for candidate in (base, base.resolve()):
            prefix = _norm_slash_path(candidate.as_posix()).rstrip("/") + "/"
            if prefix not in prefixes:
                prefixes.append(prefix)
    for prefix in prefixes:
        if norm.startswith(prefix):
            return norm[len(prefix) :]
    if norm.startswith("./"):
        return norm[2:]
    if not norm.startswith("/") and not re.match(r"^[A-Za-z]:/", norm):
        return norm
    return None


def detect_crash_or_production_panic(
    combined_output: str,
    returncode: int,
    ctx: BuildContext,
    *,
    mod_tests_line: dict[str, int | None] | None = None,
    work_dir: Path | None = None,
) -> str | None:
    if returncode < 0:
        return f"killed by signal {-returncode}"
    if returncode in SIGNAL_EXIT_CODES:
        return f"process exited with signal code {returncode}"
    for marker in NON_KILL_ERROR_MARKERS:
        if marker in combined_output:
            return f"non-kill error marker detected: {marker!r}"

    effective_mod_tests = ctx.mod_tests_line if mod_tests_line is None else mod_tests_line
    for m in PANIC_LOC_RE.finditer(combined_output):
        raw_path = m.group(1).replace("\\", "/")
        lineno = int(m.group(2))
        rel = _normalize_repo_panic_path(raw_path, ctx.root, work_dir)
        if rel is not None and ".." not in Path(rel).parts:
            if rel.startswith("tests/"):
                continue
            if rel.startswith("src/") or (rel.startswith("crates/") and "/src/" in rel):
                mod_start = effective_mod_tests.get(rel)
                if mod_start is not None and lineno >= mod_start:
                    continue
                return f"production-code panic at {rel}:{lineno}"
        return f"non-test panic at {raw_path}:{lineno}"
    return None


def compile_rustc(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            shell=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"rustc timed out after {timeout_s}s"
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout).strip()[-1200:]
    return True, ""


def _owning_crate_for_file(ctx: BuildContext, rel_file: str) -> CrateInfo:
    if ctx.crates:
        best: CrateInfo | None = None
        best_len = -1
        for cinfo in ctx.crates.values():
            if cinfo.rel_dir:
                prefix = cinfo.rel_dir + "/"
                if rel_file.startswith(prefix) and len(prefix) > best_len:
                    best = cinfo
                    best_len = len(prefix)
        if best is not None:
            return best
        if ctx.crate_name in ctx.crates:
            return ctx.crates[ctx.crate_name]
    return CrateInfo(
        pkg_name=ctx.pkg_name,
        crate_name=ctx.crate_name,
        rel_dir="",
        edition=ctx.edition,
        pkg_version=ctx.pkg_version,
        lib_src_rel="src/lib.rs",
        direct_deps={},
        features=set(),
        prebuilt_lib_rlib=ctx.prebuilt_lib_rlib,
    )


def _crate_rustc_dep_args(
    ctx: BuildContext,
    cinfo: CrateInfo,
    out_dir: Path,
    rlib_overrides: dict[str, str],
) -> list[str]:
    if not ctx.crates:
        return list(ctx.dep_args)
    args: list[str] = []
    for feat in sorted(cinfo.features):
        args.extend(["--cfg", f'feature="{feat}"'])
    args.extend(["-L", f"dependency={out_dir}"])
    for d in ctx.dep_dirs or []:
        args.extend(["-L", f"dependency={d}"])
    for real_pkg, alias in sorted(cinfo.direct_deps.items()):
        rlib = rlib_overrides.get(real_pkg) or (ctx.ext_rlibs or {}).get(real_pkg)
        if rlib:
            args.extend(["--extern", f"{alias}={rlib}"])
    return args


def build_mutant_targets(
    ctx: BuildContext,
    guard: GuardSpec,
    work_dir: Path,
    compile_timeout: float,
) -> tuple[dict[str, Path] | None, str | None]:
    if (ctx.root / "src").is_dir():
        shutil.copytree(ctx.root / "src", work_dir / "src")
    if (ctx.root / "crates").is_dir():
        shutil.copytree(ctx.root / "crates", work_dir / "crates")
    mutated_file = work_dir / guard.file
    orig_text = mutated_file.read_text(encoding="utf-8")
    if orig_text.count(guard.anchor) != 1:
        return None, f"anchor count != 1 in {guard.file}"
    mutated_file.write_text(
        orig_text.replace(guard.anchor, guard.replacement, 1), encoding="utf-8"
    )

    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = {guard.positive_target, guard.negative_target}
    built_bins: dict[str, Path] = {}

    owner = _owning_crate_for_file(ctx, guard.file)
    root_info = (ctx.crates or {}).get(ctx.crate_name, owner)

    base_env = os.environ.copy()
    base_env["CARGO_MANIFEST_DIR"] = str(ctx.root)
    base_env["CARGO_PKG_NAME"] = ctx.pkg_name
    base_env["CARGO_PKG_VERSION"] = ctx.pkg_version

    mutated_main_only = guard.file == "src/main.rs"
    need_non_test_lib = any(t != "lib" for t in needed)

    rlib_overrides: dict[str, str] = {}
    if need_non_test_lib and not mutated_main_only:
        affected: set[str] = {owner.crate_name}
        topo = ctx.workspace_topo or [ctx.crate_name]
        for cname in topo:
            cinfo = (ctx.crates or {}).get(cname)
            if cinfo is None:
                continue
            if any(dep in affected for dep in cinfo.direct_deps):
                affected.add(cname)
        for cname in topo:
            if cname not in affected:
                continue
            cinfo = (ctx.crates or {}).get(cname)
            if cinfo is None or not cinfo.lib_src_rel:
                continue
            c_env = dict(base_env)
            c_env["CARGO_MANIFEST_DIR"] = str((ctx.root / cinfo.rel_dir) if cinfo.rel_dir else ctx.root)
            c_env["CARGO_PKG_NAME"] = cinfo.pkg_name
            c_env["CARGO_PKG_VERSION"] = cinfo.pkg_version
            c_deps = _crate_rustc_dep_args(ctx, cinfo, out_dir, rlib_overrides)
            lib_cmd = [
                "rustc",
                "--crate-name",
                cinfo.crate_name,
                "--edition",
                cinfo.edition,
                str(work_dir / cinfo.lib_src_rel),
                "--crate-type",
                "lib",
                "-C",
                "debuginfo=0",
                "--cap-lints",
                "allow",
                "--out-dir",
                str(out_dir),
                *c_deps,
            ]
            ok, err = compile_rustc(lib_cmd, ctx.root, c_env, compile_timeout)
            if not ok:
                return None, f"compile error (lib {cinfo.crate_name}): {err}"
            rlib_overrides[cinfo.crate_name] = str(out_dir / f"lib{cinfo.crate_name}.rlib")

    lib_rlib_path = rlib_overrides.get(ctx.crate_name, ctx.prebuilt_lib_rlib)

    def need_bin_exe_for_test(src_file: Path) -> bool:
        if not src_file.is_file():
            return False
        return f"CARGO_BIN_EXE_{ctx.pkg_name}" in src_file.read_text(
            encoding="utf-8", errors="replace"
        )

    bin_exe_path: str | None = ctx.prebuilt_bin_exe
    any_needs_bin = any(
        t != "lib"
        and t != "bin"
        and ("test", t) in ctx.target_srcs
        and need_bin_exe_for_test(ctx.target_srcs[("test", t)])
        for t in needed
    )
    if any_needs_bin or (mutated_main_only and "bin" not in needed):
        bin_src = work_dir / "src" / "main.rs"
        if bin_src.is_file():
            mutant_bin = out_dir / ctx.pkg_name
            root_dep_args = _crate_rustc_dep_args(ctx, root_info, out_dir, rlib_overrides)
            bin_cmd = [
                "rustc",
                "--crate-name",
                ctx.crate_name,
                "--edition",
                ctx.edition,
                str(bin_src),
                "--crate-type",
                "bin",
                "-C",
                "debuginfo=0",
                "--cap-lints",
                "allow",
                "-o",
                str(mutant_bin),
                *root_dep_args,
                "--extern",
                f"{ctx.crate_name}={lib_rlib_path}",
            ]
            ok, err = compile_rustc(bin_cmd, ctx.root, base_env, compile_timeout)
            if not ok:
                return None, f"compile error (bin): {err}"
            bin_exe_path = str(mutant_bin)

    for t in sorted(needed):
        if t == "lib":
            if not owner.lib_src_rel:
                return None, f"no lib target for crate {owner.crate_name}"
            out_bin = out_dir / f"{owner.crate_name}_lib_test"
            o_env = dict(base_env)
            o_env["CARGO_MANIFEST_DIR"] = str((ctx.root / owner.rel_dir) if owner.rel_dir else ctx.root)
            o_env["CARGO_PKG_NAME"] = owner.pkg_name
            o_env["CARGO_PKG_VERSION"] = owner.pkg_version
            o_deps = _crate_rustc_dep_args(ctx, owner, out_dir, rlib_overrides)
            cmd = [
                "rustc",
                "--crate-name",
                owner.crate_name,
                "--edition",
                owner.edition,
                str(work_dir / owner.lib_src_rel),
                "--test",
                "-C",
                "debuginfo=0",
                "--cap-lints",
                "allow",
                "-o",
                str(out_bin),
                *o_deps,
            ]
            ok, err = compile_rustc(cmd, ctx.root, o_env, compile_timeout)
            if not ok:
                return None, f"compile error (lib --test {owner.crate_name}): {err}"
            built_bins[t] = out_bin
        elif t == "bin":
            out_bin = out_dir / f"{ctx.crate_name}_bin_test"
            root_dep_args = _crate_rustc_dep_args(ctx, root_info, out_dir, rlib_overrides)
            cmd = [
                "rustc",
                "--crate-name",
                ctx.crate_name,
                "--edition",
                ctx.edition,
                str(work_dir / "src" / "main.rs"),
                "--test",
                "-C",
                "debuginfo=0",
                "--cap-lints",
                "allow",
                "-o",
                str(out_bin),
                *root_dep_args,
                "--extern",
                f"{ctx.crate_name}={lib_rlib_path}",
            ]
            ok, err = compile_rustc(cmd, ctx.root, base_env, compile_timeout)
            if not ok:
                return None, f"compile error (bin --test): {err}"
            built_bins[t] = out_bin
        else:
            src_path = ctx.target_srcs.get(("test", t))
            if src_path is None:
                return None, f"unknown integration test target: {t!r}"
            out_bin = out_dir / f"test_{t}"
            test_env = dict(base_env)
            if bin_exe_path is not None:
                test_env[f"CARGO_BIN_EXE_{ctx.pkg_name}"] = bin_exe_path
            root_dep_args = _crate_rustc_dep_args(ctx, root_info, out_dir, rlib_overrides)
            cmd = [
                "rustc",
                "--crate-name",
                t.replace("-", "_"),
                "--edition",
                ctx.edition,
                str(src_path),
                "--test",
                "-C",
                "debuginfo=0",
                "--cap-lints",
                "allow",
                "-o",
                str(out_bin),
                *root_dep_args,
                "--extern",
                f"{ctx.crate_name}={lib_rlib_path}",
            ]
            ok, err = compile_rustc(cmd, ctx.root, test_env, compile_timeout)
            if not ok:
                return None, f"compile error ({t}): {err}"
            built_bins[t] = out_bin

    return built_bins, None


def run_single_test(
    bin_path: Path,
    test_name: str,
    cwd: Path,
    timeout_s: float,
) -> tuple[int | None, str, bool]:
    try:
        proc = subprocess.run(
            [str(bin_path), "--exact", test_name],
            cwd=cwd,
            shell=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
        combined = f"{proc.stdout}\n{proc.stderr}"
        return proc.returncode, combined, False
    except subprocess.TimeoutExpired as exc:
        out = ""
        if exc.stdout:
            out += exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", "replace")
        if exc.stderr:
            out += "\n" + (exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", "replace"))
        return None, out, True


def evaluate_guard(
    ctx: BuildContext,
    guard: GuardSpec,
    compile_timeout: float,
    test_timeout: float,
) -> dict[str, object]:
    t0 = time.monotonic()
    with TemporaryDirectory(prefix=f"gm_{guard.guard_id}_") as tmp:
        work_dir = Path(tmp)
        built_bins, build_err = build_mutant_targets(
            ctx, guard, work_dir, compile_timeout
        )
        if build_err is not None or built_bins is None:
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "ERROR",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": build_err or "build failed",
            }

        mutated_mod_tests = dict(ctx.mod_tests_line)
        mutated_mod_tests[guard.file] = find_test_module_start_line(
            work_dir, work_dir / guard.file
        )

        # 1. Positive soundness/sanity test MUST pass cleanly.
        pos_bin = built_bins[guard.positive_target]
        pos_rc, pos_out, pos_to = run_single_test(
            pos_bin, guard.positive_test, ctx.root, test_timeout
        )
        if pos_to:
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "ERROR",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": f"positive_test {guard.positive_test!r} timed out after {test_timeout}s",
            }
        assert pos_rc is not None
        crash = detect_crash_or_production_panic(
            pos_out, pos_rc, ctx, mod_tests_line=mutated_mod_tests, work_dir=work_dir
        )
        if crash is not None:
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "ERROR",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": f"positive_test crashed ({crash})",
            }
        m_pos = TEST_PASS_RE.search(pos_out)
        if (
            pos_rc != 0
            or m_pos is None
            or int(m_pos.group(1)) < 1
            or int(m_pos.group(2)) != 0
            or f"test {guard.positive_test} ... ok" not in pos_out
        ):
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "ERROR",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": f"positive_test {guard.positive_test!r} failed (rc={pos_rc}): {pos_out[-600:]}",
            }

        # 2. Negative redteam test MUST fail via assertion failure without crashing.
        neg_bin = built_bins[guard.negative_target]
        neg_rc, neg_out, neg_to = run_single_test(
            neg_bin, guard.negative_test, ctx.root, test_timeout
        )
        if neg_to:
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "ERROR",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": f"negative_test {guard.negative_test!r} timed out after {test_timeout}s",
            }
        assert neg_rc is not None
        crash = detect_crash_or_production_panic(
            neg_out, neg_rc, ctx, mod_tests_line=mutated_mod_tests, work_dir=work_dir
        )
        if crash is not None:
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "ERROR",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": f"anti-crash-masquerading rejected kill ({crash})",
            }

        m_pass = TEST_PASS_RE.search(neg_out)
        if neg_rc == 0 and m_pass is not None and int(m_pass.group(1)) >= 1:
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "SURVIVED",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": f"negative_test {guard.negative_test!r} passed despite guard mutation",
            }

        m_fail = TEST_FAIL_RE.search(neg_out)
        if (
            neg_rc != 0
            and m_fail is not None
            and int(m_fail.group(2)) >= 1
            and f"test {guard.negative_test} ... FAILED" in neg_out
        ):
            return {
                "id": guard.guard_id,
                "category": guard.category,
                "file": guard.file,
                "status": "KILLED",
                "seconds": round(time.monotonic() - t0, 3),
                "reason": "",
            }

        return {
            "id": guard.guard_id,
            "category": guard.category,
            "file": guard.file,
            "status": "ERROR",
            "seconds": round(time.monotonic() - t0, 3),
            "reason": f"negative_test {guard.negative_test!r} did not produce clean FAILED summary (rc={neg_rc}): {neg_out[-600:]}",
        }


def select_guards_for_diff(
    root: Path,
    guards: list[GuardSpec],
    diff_base: str,
    guards_rel: str,
) -> tuple[list[GuardSpec], str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", diff_base],
        cwd=root,
        shell=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0:
        return guards, f"fail-closed-all (git diff {diff_base!r} failed)"

    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=root,
        shell=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    changed = {
        line.strip().replace("\\", "/")
        for line in (proc.stdout + "\n" + untracked.stdout).splitlines()
        if line.strip()
    }
    fail_closed_set = set(FAIL_CLOSED_FILES)
    fail_closed_set.add(guards_rel.replace("\\", "/"))
    triggers = sorted(p for p in changed if is_fail_closed_path(p, fail_closed_set))
    if triggers:
        return guards, f"fail-closed-all (changed: {', '.join(triggers)})"

    selected: list[GuardSpec] = []
    for g in guards:
        related = {g.file}
        for t in (g.positive_target, g.negative_target):
            if t == "lib":
                related.add("src/lib.rs")
            elif t == "bin":
                related.add("src/main.rs")
            else:
                related.add(f"tests/{t}.rs")
        if changed & related:
            selected.append(g)
    return selected, f"incremental ({len(selected)}/{len(guards)} guards)"


def run_suite(
    root: Path,
    guards_path: Path,
    *,
    locked: bool = True,
    diff_base: str | None = None,
    shard: int = 0,
    num_shards: int = 1,
    jobs: int = 1,
    ids: set[str] | None = None,
    compile_timeout: float = 120.0,
    test_timeout: float = 30.0,
) -> dict[str, object]:
    if num_shards < 1 or shard < 0 or shard >= num_shards:
        raise ValueError(f"invalid shard {shard}/{num_shards}")
    if jobs < 1:
        raise ValueError("--jobs must be >= 1")

    all_guards = load_guards(guards_path)
    if ids:
        missing = sorted(ids - {g.guard_id for g in all_guards})
        if missing:
            raise ValueError(f"unknown guard id(s): {', '.join(missing)}")
        selected = [g for g in all_guards if g.guard_id in ids]
        mode = f"ids ({len(selected)})"
    elif diff_base:
        try:
            guards_rel = guards_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            guards_rel = guards_path.as_posix()
        selected, mode = select_guards_for_diff(root, all_guards, diff_base, guards_rel)
    else:
        selected = all_guards
        mode = f"all ({len(selected)})"

    sharded = [g for idx, g in enumerate(selected) if idx % num_shards == shard]

    anchor_errors = validate_anchors(root, sharded)
    if anchor_errors:
        return {
            "ok": False,
            "mode": mode,
            "shard": shard,
            "num_shards": num_shards,
            "total": len(sharded),
            "killed": 0,
            "survived": 0,
            "errors": len(anchor_errors),
            "total_s": 0.0,
            "results": anchor_errors,
        }

    if not sharded:
        return {
            "ok": True,
            "mode": mode,
            "shard": shard,
            "num_shards": num_shards,
            "total": 0,
            "killed": 0,
            "survived": 0,
            "errors": 0,
            "total_s": 0.0,
            "results": [],
        }

    t0 = time.monotonic()
    ctx = discover_cargo_context(root, locked=locked)
    results_by_id: dict[str, dict[str, object]] = {}

    if jobs == 1:
        for g in sharded:
            results_by_id[g.guard_id] = evaluate_guard(
                ctx, g, compile_timeout, test_timeout
            )
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(sharded))) as pool:
            futs = {
                pool.submit(evaluate_guard, ctx, g, compile_timeout, test_timeout): g.guard_id
                for g in sharded
            }
            for fut in as_completed(futs):
                gid = futs[fut]
                results_by_id[gid] = fut.result()

    ordered_results = [results_by_id[g.guard_id] for g in sharded]
    killed = sum(1 for r in ordered_results if r["status"] == "KILLED")
    survived = sum(1 for r in ordered_results if r["status"] == "SURVIVED")
    errors = sum(1 for r in ordered_results if r["status"] == "ERROR")
    total = len(ordered_results)
    ok = killed == total and survived == 0 and errors == 0

    return {
        "ok": ok,
        "mode": mode,
        "shard": shard,
        "num_shards": num_shards,
        "total": total,
        "killed": killed,
        "survived": survived,
        "errors": errors,
        "total_s": round(time.monotonic() - t0, 3),
        "results": ordered_results,
    }


def render_markdown(report: dict[str, object]) -> str:
    state = "PASS" if report["ok"] else "FAIL"
    lines = [
        f"Guard-Mutation CI: {state} "
        f"(killed={report['killed']}/{report['total']}, "
        f"survived={report['survived']}, errors={report['errors']}, "
        f"shard={report['shard']}/{report['num_shards']}, "
        f"mode={report['mode']}, total_s={report['total_s']:.3f})",
        "",
        "| Guard | Category | File | Status | Seconds | Detail |",
        "|---|---|---|---|---:|---|",
    ]
    for r in report["results"]:
        detail = str(r.get("reason", "")).replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {r.get('category', '')} | {r.get('file', '')} "
            f"| {r['status']} | {r.get('seconds', 0.0):.3f} | {detail} |"
        )
    return "\n".join(lines)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def self_test() -> None:
    with TemporaryDirectory(prefix="guard_mutation_selftest_") as tmp:
        root = Path(tmp)
        (root / "src").mkdir()
        (root / "tests").mkdir()
        (root / "tests" / "guard_mutation").mkdir(parents=True)

        (root / "Cargo.toml").write_text(
            '[package]\nname = "mini-kernel"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        (root / "src" / "lib.rs").write_text(
            """pub fn check_pair(a: u32, b: u32, must_eq: bool) -> Result<bool, &'static str> {
    if must_eq && a != b {
        return Ok(false);
    }
    if a == 999 {
        return Err("BAD_INPUT");
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_pos() {
        assert_eq!(check_pair(3, 3, true), Ok(true));
    }

    #[test]
    fn unit_neg() {
        assert_eq!(check_pair(1, 2, true), Ok(false));
    }
}
""",
            encoding="utf-8",
        )
        (root / "tests" / "integ.rs").write_text(
            """use mini_kernel::check_pair;

#[test]
fn integ_pos() {
    assert_eq!(check_pair(5, 5, true), Ok(true));
}

#[test]
fn integ_neg() {
    assert_eq!(check_pair(5, 6, true), Ok(false));
}
""",
            encoding="utf-8",
        )

        # 1. Valid guard (both lib --test and integration test) -> KILLED (exit 0)
        g_ok = root / "tests" / "guard_mutation" / "ok.toml"
        g_ok.write_text(
            """[[guards]]
id = "g_lib_kill"
category = "unit"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if false && a != b {"
target = "lib"
positive_test = "tests::unit_pos"
negative_test = "tests::unit_neg"

[[guards]]
id = "g_integ_kill"
category = "integ"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if false && a != b {"
target = "integ"
positive_test = "integ_pos"
negative_test = "integ_neg"
""",
            encoding="utf-8",
        )
        r_ok = run_suite(root, g_ok, locked=False, num_shards=1, shard=0)
        _check(r_ok["ok"] and r_ok["killed"] == 2 and r_ok["errors"] == 0, f"expected 2 kills: {r_ok}")

        # 1b. Sharding splits deterministically
        r_s0 = run_suite(root, g_ok, locked=False, num_shards=2, shard=0)
        r_s1 = run_suite(root, g_ok, locked=False, num_shards=2, shard=1)
        _check(r_s0["total"] == 1 and r_s1["total"] == 1, f"sharding failed: {r_s0}, {r_s1}")
        _check(
            {r_s0["results"][0]["id"], r_s1["results"][0]["id"]} == {"g_lib_kill", "g_integ_kill"},
            "shard ids mismatch",
        )

        # 2. Syntax error mutant -> ERROR (NEVER KILLED)
        g_syn = root / "tests" / "guard_mutation" / "syn.toml"
        g_syn.write_text(
            """[[guards]]
id = "g_syntax_err"
category = "unit"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if @@@ broken syntax {"
target = "lib"
positive_test = "tests::unit_pos"
negative_test = "tests::unit_neg"
""",
            encoding="utf-8",
        )
        r_syn = run_suite(root, g_syn, locked=False)
        _check(
            not r_syn["ok"] and r_syn["killed"] == 0 and r_syn["errors"] == 1,
            f"syntax error must report ERROR not KILLED: {r_syn}",
        )

        # 3. Production panic crash-masquerading mutant -> ERROR (NEVER KILLED)
        g_panic = root / "tests" / "guard_mutation" / "panic.toml"
        g_panic.write_text(
            """[[guards]]
id = "g_prod_panic"
category = "unit"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if must_eq && a != b { panic!(\\"PANIC in kernel\\"); } if false {"
target = "integ"
positive_test = "integ_pos"
negative_test = "integ_neg"
""",
            encoding="utf-8",
        )
        r_panic = run_suite(root, g_panic, locked=False)
        _check(
            not r_panic["ok"] and r_panic["killed"] == 0 and r_panic["errors"] == 1,
            f"production panic must report ERROR not KILLED: {r_panic}",
        )

        # 4. Surviving mutant (dead guard) -> SURVIVED (exit != 0)
        g_surv = root / "tests" / "guard_mutation" / "surv.toml"
        g_surv.write_text(
            """[[guards]]
id = "g_survive"
category = "unit"
file = "src/lib.rs"
anchor = "if a == 999 {"
replacement = "if false && a == 999 {"
target = "integ"
positive_test = "integ_pos"
negative_test = "integ_neg"
""",
            encoding="utf-8",
        )
        r_surv = run_suite(root, g_surv, locked=False)
        _check(
            not r_surv["ok"] and r_surv["killed"] == 0 and r_surv["survived"] == 1,
            f"dead guard must report SURVIVED: {r_surv}",
        )

        # 5. Positive test fails -> ERROR (broken mutant)
        g_posfail = root / "tests" / "guard_mutation" / "posfail.toml"
        g_posfail.write_text(
            """[[guards]]
id = "g_pos_fail"
category = "unit"
file = "src/lib.rs"
anchor = "Ok(true)"
replacement = "Ok(false)"
target = "integ"
positive_test = "integ_pos"
negative_test = "integ_neg"
""",
            encoding="utf-8",
        )
        r_pf = run_suite(root, g_posfail, locked=False)
        _check(
            not r_pf["ok"] and r_pf["killed"] == 0 and r_pf["errors"] == 1,
            f"broken positive_test must report ERROR: {r_pf}",
        )

        # 6. Duplicate anchor / missing anchor -> ERROR
        g_ambig = root / "tests" / "guard_mutation" / "ambig.toml"
        g_ambig.write_text(
            """[[guards]]
id = "g_ambig"
category = "unit"
file = "src/lib.rs"
anchor = "return"
replacement = "return // mut"
target = "lib"
positive_test = "tests::unit_pos"
negative_test = "tests::unit_neg"
""",
            encoding="utf-8",
        )
        r_amb = run_suite(root, g_ambig, locked=False)
        _check(
            not r_amb["ok"] and r_amb["errors"] == 1,
            f"ambiguous anchor must report ERROR: {r_amb}",
        )

        # 7. Typo in negative_test name (0 tests matched) -> ERROR (NEVER KILLED)
        g_typo = root / "tests" / "guard_mutation" / "typo.toml"
        g_typo.write_text(
            """[[guards]]
id = "g_typo"
category = "integ"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if false && a != b {"
target = "integ"
positive_test = "integ_pos"
negative_test = "nonexistent_test_name"
""",
            encoding="utf-8",
        )
        r_typo = run_suite(root, g_typo, locked=False)
        _check(
            not r_typo["ok"] and r_typo["killed"] == 0 and r_typo["errors"] == 1,
            f"typo test name must report ERROR: {r_typo}",
        )

        # 8. Git diff incremental selection & fail-closed behavior
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

        sel_none, _ = select_guards_for_diff(root, load_guards(g_ok), "HEAD", "tests/guard_mutation/ok.toml")
        _check(len(sel_none) == 0, f"expected 0 changed guards on clean tree, got {sel_none}")

        (root / "Cargo.toml").write_text(
            '[package]\nname = "mini-kernel"\nversion = "0.1.1"\nedition = "2021"\n',
            encoding="utf-8",
        )
        sel_fc, mode_fc = select_guards_for_diff(root, load_guards(g_ok), "HEAD", "tests/guard_mutation/ok.toml")
        _check(len(sel_fc) == 2 and "fail-closed-all" in mode_fc, f"expected fail-closed: {mode_fc}")

        # 9. Bare lowercase production panic (exercises PANIC_LOC_RE < mod_tests_line without "PANIC" marker)
        g_bare_panic = root / "tests" / "guard_mutation" / "bare_panic.toml"
        g_bare_panic.write_text(
            """[[guards]]
id = "g_bare_prod_panic"
category = "unit"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if must_eq && a != b { panic!(\\"boom in prod\\"); } if false {"
target = "lib"
positive_test = "tests::unit_pos"
negative_test = "tests::unit_neg"
""",
            encoding="utf-8",
        )
        r_bp = run_suite(root, g_bare_panic, locked=False)
        _check(
            not r_bp["ok"]
            and r_bp["killed"] == 0
            and r_bp["errors"] == 1
            and "production-code panic" in r_bp["results"][0]["reason"],
            f"bare production panic must report ERROR via PANIC_LOC_RE: {r_bp}",
        )

        # 10. Negative test timeout -> ERROR (never KILLED)
        g_timeout = root / "tests" / "guard_mutation" / "timeout.toml"
        g_timeout.write_text(
            """[[guards]]
id = "g_neg_timeout"
category = "unit"
file = "src/lib.rs"
anchor = "if must_eq && a != b {"
replacement = "if must_eq && a != b { std::thread::sleep(std::time::Duration::from_millis(600)); } if false {"
target = "integ"
positive_test = "integ_pos"
negative_test = "integ_neg"
""",
            encoding="utf-8",
        )
        r_to = run_suite(root, g_timeout, locked=False, test_timeout=0.15)
        _check(
            not r_to["ok"]
            and r_to["killed"] == 0
            and r_to["errors"] == 1
            and "timed out" in r_to["results"][0]["reason"],
            f"negative test timeout must report ERROR: {r_to}",
        )

        # 11. Pure-stdlib TOML fallback parser regression checks (Python 3.10 parity)
        sample_toml = '''# Leading comment
[package]
name = "mini-kernel"
edition = '2021'
count = 42
enabled = true
tags = ["a", "b", # inline comment
  "c",]

[dependencies]
foo = { version = "1.0", package = "foo_real", default-features = false }

[profile.release]
opt-level = 3
strip = false

[[guards]]
id = "g_multi"
anchor = """
line1 \\"quoted\\"
line2\\nend"""
replacement = \'\'\'
raw 'a &'static str
line2\'\'\'
'''
        parsed = _parse_toml_fallback(sample_toml)
        _check(parsed["package"]["name"] == "mini-kernel", f"bad package name: {parsed}")
        _check(parsed["package"]["count"] == 42 and parsed["package"]["enabled"] is True, f"bad scalar: {parsed}")
        _check(parsed["package"]["tags"] == ["a", "b", "c"], f"bad array: {parsed}")
        _check(parsed["dependencies"]["foo"]["package"] == "foo_real", f"bad inline table: {parsed}")
        _check(parsed["profile"]["release"]["opt-level"] == 3 and parsed["profile"]["release"]["strip"] is False, f"bad dotted table: {parsed}")
        _check(parsed["guards"][0]["anchor"] == 'line1 "quoted"\nline2\nend', f"bad multiline basic string: {parsed['guards'][0]}")
        _check(parsed["guards"][0]["replacement"] == "raw 'a &'static str\nline2", f"bad multiline literal string: {parsed['guards'][0]}")
        bad_toml_failed = False
        try:
            _parse_toml_fallback('[[guards]\nid = "broken"\n')
        except TOMLDecodeError:
            bad_toml_failed = True
        _check(bad_toml_failed, "malformed TOML must raise TOMLDecodeError")

        # 12. Anti-crash hardening: PARSE_ERROR allowed, non-test panics caught, mutated mod_tests shift respected
        fake_ctx = BuildContext(
            root=root.resolve(),
            pkg_name="mini-kernel",
            crate_name="mini_kernel",
            edition="2021",
            pkg_version="0.1.0",
            dep_args=[],
            prebuilt_lib_rlib="",
            prebuilt_bin_exe=None,
            target_srcs={},
            mod_tests_line={"src/lib.rs": 12},
        )
        _check(
            detect_crash_or_production_panic(
                f"thread 't' panicked at {root.resolve()}/tests/integ.rs:10:5:\nleft: PARSE_ERROR\nright: OK",
                101,
                fake_ctx,
            )
            is None,
            "PARSE_ERROR in test assertion must not trigger false crash rejection",
        )
        # Exercise rustc paths from both platforms on every CI host.
        for work_dir, source in (
            (Path("C:/mutant"), r"C:\mutant\src\lib.rs"),
            (Path("c:/mutant"), r"\\?\C:\mutant\src\lib.rs"),
            (Path("/tmp/guard suite"), "/tmp/guard suite/src/lib.rs"),
        ):
            assertion = f"thread 'test' panicked at {source}:14:5:\nassertion failed"
            production = f"thread 'worker' panicked at {source}:2:5:\nboom"
            _check(
                detect_crash_or_production_panic(
                    assertion, 101, fake_ctx, work_dir=work_dir
                )
                is None,
                f"test assertion must remain eligible for a kill: {source}",
            )
            crash = detect_crash_or_production_panic(
                f"{assertion}\n{production}", 101, fake_ctx, work_dir=work_dir
            )
            _check(
                crash == "production-code panic at src/lib.rs:2",
                f"production panic after test assertion was misclassified: {source}: {crash}",
            )
        std_crash = detect_crash_or_production_panic(
            "thread 't' panicked at library/alloc/src/raw_vec.rs:518:17:\ncapacity overflow",
            101,
            fake_ctx,
        )
        _check(
            std_crash is not None and "non-test panic" in std_crash,
            f"stdlib panic must be caught as non-test panic: {std_crash}",
        )
        dep_crash = detect_crash_or_production_panic(
            "thread 't' panicked at /root/.cargo/registry/src/index/num-bigint-0.4.6/src/lib.rs:50:5:\nboom",
            101,
            fake_ctx,
        )
        _check(
            dep_crash is not None and "non-test panic" in dep_crash,
            f"dependency crate panic must be caught as non-test panic: {dep_crash}",
        )
        shifted_down = detect_crash_or_production_panic(
            "thread 't' panicked at src/lib.rs:14:5:\nboom",
            101,
            fake_ctx,
            mod_tests_line={"src/lib.rs": 16},
        )
        _check(
            shifted_down is not None and "production-code panic" in shifted_down,
            f"mutated mod_tests shift-down must catch prod panic: {shifted_down}",
        )
        shifted_up = detect_crash_or_production_panic(
            "thread 't' panicked at src/lib.rs:10:5:\nassertion failed",
            101,
            fake_ctx,
            mod_tests_line={"src/lib.rs": 8},
        )
        _check(
            shifted_up is None,
            f"mutated mod_tests shift-up must allow test panic: {shifted_up}",
        )

        # 13. External #[cfg(test)] mod tests; submodules (e.g. src/kernel/defeq/tests.rs)
        ext_mod_dir = root / "src" / "ext_sub"
        ext_mod_dir.mkdir(parents=True, exist_ok=True)
        (root / "src" / "ext_sub.rs").write_text("#[cfg(test)]\nmod tests;\n", encoding="utf-8")
        ext_tests_rs = ext_mod_dir / "tests.rs"
        ext_tests_rs.write_text("#[test]\nfn sub_test() { assert!(true); }\n", encoding="utf-8")
        ext_prod_rs = ext_mod_dir / "prod.rs"
        ext_prod_rs.write_text("pub fn prod_fn() {}\n", encoding="utf-8")
        _check(
            find_test_module_start_line(root, ext_tests_rs) == 1,
            "external #[cfg(test)] mod tests; file must resolve test start line to 1",
        )
        _check(
            find_test_module_start_line(root, ext_prod_rs) is None,
            "production submodule file must not be treated as tests.rs",
        )
        root_lib_rs = root / "src" / "lib.rs"
        root_lib_rs.write_text(
            "#[cfg(test)]\nmod tests;\n#[cfg(test)]\nmod extra_ws_tests;\nmod prod_mod;\n",
            encoding="utf-8",
        )
        root_tests_rs = root / "src" / "tests.rs"
        root_tests_rs.write_text("#[test]\nfn root_t() { assert!(true); }\n", encoding="utf-8")
        root_extra_rs = root / "src" / "extra_ws_tests.rs"
        root_extra_rs.write_text("#[test]\nfn extra_t() { assert!(true); }\n", encoding="utf-8")
        root_prod_rs = root / "src" / "prod_mod.rs"
        root_prod_rs.write_text("pub fn p() {}\n", encoding="utf-8")
        _check(
            find_test_module_start_line(root, root_tests_rs) == 1,
            "crate-root #[cfg(test)] mod tests; file must resolve test start line to 1",
        )
        _check(
            find_test_module_start_line(root, root_extra_rs) == 1,
            "crate-root #[cfg(test)] mod <name>; file must resolve test start line to 1",
        )
        _check(
            find_test_module_start_line(root, root_prod_rs) is None,
            "crate-root production module must not be treated as a test module",
        )

        # 14. Newly added unguarded core workspace kernel files & fail-closed crate prefixes
        for fc_file in (
            "crates/flk-builtins-audit/src/lib.rs",
            "crates/flk-kernel/src/lib.rs",
            "crates/flk-kernel/src/session.rs",
        ):
            _check(fc_file in FAIL_CLOSED_FILES, f"missing fail-closed file: {fc_file}")

        for sub_file in (
            "crates/flk-ir/src/arena/intern/mod.rs",
            "crates/flk-ir/src/arena/intern/table.rs",
            "crates/flk-ir/src/arena/intern/hash.rs",
            "crates/flk-kernel/src/tcb_core/decl.rs",
            "crates/flk-kernel/src/tcb_core/nat.rs",
            "crates/flk-kernel/src/accel_vm/compute/mod.rs",
            "crates/flk-kernel/src/accel_vm/nat_fast.rs",
            "crates/flk-ir/src/arena/intern/bulk.rs",
            "crates/flk-ir/src/arena/intern/unpack.rs",
            "crates/flk-builtins-audit/src/spec.rs",
            "crates/flk-builtins-audit/src/families.rs",
            "crates/flk-builtins-audit/src/nat_ops.rs",
            "crates/flk-builtins-audit/src/string_ops.rs",
            "crates/flk-builtins-audit/src/subset.rs",
            "crates/flk-builtins-audit/src/future_submodule.rs",
            "crates/flk-cli/src/args.rs",
            "crates/flk-cli/src/base_env.rs",
            "crates/flk-cli/src/daemon.rs",
            "crates/flk-cli/src/ndjson.rs",
            "crates/flk-cli/src/report.rs",
            "crates/flk-cli/src/runner.rs",
            "crates/flk-frontend/src/parse/olean/mod.rs",
            "crates/flk-frontend/src/parse/olean/header.rs",
            "crates/flk-frontend/src/parse/olean/discover.rs",
            "crates/flk-frontend/src/parse/olean/fast.rs",
            "crates/flk-frontend/src/parse/olean/remap.rs",
            "crates/flk-frontend/src/parse/olean/private.rs",
            "crates/flk-frontend/src/parse/olean/lazy.rs",
            "crates/flk-kernel/src/source/mod.rs",
            "crates/flk-kernel/src/source/expr.rs",
            "crates/flk-kernel/src/source/classify.rs",
            "crates/flk-kernel/src/source/program.rs",
        ):
            _check(
                is_fail_closed_path(sub_file, FAIL_CLOSED_FILES),
                f"fail-closed crate submodule must be fail-closed: {sub_file}",
            )
        _check(
            not is_fail_closed_path("crates/flk-builtins-audit/README.md", FAIL_CLOSED_FILES),
            "non-Rust file under fail-closed dir prefix must not falsely trigger",
        )
        # End-to-end git diff check: modifying a new submodule under crates/flk-builtins-audit/src/
        # triggers fail-closed-all in select_guards_for_diff even when not listed in guards.toml.
        subprocess.run(["git", "checkout", "--", "Cargo.toml"], cwd=root, check=True)
        audit_sub = root / "crates" / "flk-builtins-audit" / "src" / "spec.rs"
        audit_sub.parent.mkdir(parents=True, exist_ok=True)
        audit_sub.write_text("pub fn check() {}\n", encoding="utf-8")
        sel_sub, mode_sub = select_guards_for_diff(
            root, load_guards(g_ok), "HEAD", "tests/guard_mutation/ok.toml"
        )
        _check(
            len(sel_sub) == 2 and "fail-closed-all" in mode_sub and "spec.rs" in mode_sub,
            f"expected fail-closed-all for flk-builtins-audit submodule: {mode_sub}",
        )
        # Modifying an unanchored submodule under crates/flk-kernel/src/source/ also fails closed.
        audit_sub.unlink()
        source_sub = root / "crates" / "flk-kernel" / "src" / "source" / "classify.rs"
        source_sub.parent.mkdir(parents=True, exist_ok=True)
        source_sub.write_text("pub fn classify() {}\n", encoding="utf-8")
        sel_src, mode_src = select_guards_for_diff(
            root, load_guards(g_ok), "HEAD", "tests/guard_mutation/ok.toml"
        )
        _check(
            len(sel_src) == 2 and "fail-closed-all" in mode_src and "classify.rs" in mode_src,
            f"expected fail-closed-all for flk-kernel/src/source submodule: {mode_src}",
        )

    print("Self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root directory",
    )
    parser.add_argument(
        "--guards",
        type=Path,
        default=None,
        help="path to guards TOML catalog (default: <root>/tests/guard_mutation/guards.toml)",
    )
    parser.add_argument(
        "--diff-base",
        type=str,
        default=None,
        help="git ref for incremental selection (fail-closed on harness/lockfile changes)",
    )
    parser.add_argument("--shard", type=int, default=0, help="0-based shard index")
    parser.add_argument("--num-shards", type=int, default=1, help="total shard count")
    parser.add_argument("--jobs", type=int, default=1, help="parallel mutant workers")
    parser.add_argument("--ids", type=str, default=None, help="comma-separated guard ids")
    parser.add_argument("--compile-timeout", type=float, default=120.0)
    parser.add_argument("--test-timeout", type=float, default=30.0)
    parser.add_argument("--no-locked", action="store_true", help="omit --locked on cargo test --no-run")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 unless every selected guard is KILLED (default behavior)",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON report to stdout")
    parser.add_argument("--out", type=Path, default=None, help="write JSON report to path")
    parser.add_argument("--self-test", action="store_true", help="run isolated regression self-test")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0

    root = args.root.resolve()
    guards_path = (
        args.guards.resolve()
        if args.guards is not None
        else root / "tests" / "guard_mutation" / "guards.toml"
    )
    if not guards_path.is_file():
        parser.error(f"guards file not found: {guards_path}")

    ids = (
        {part.strip() for part in args.ids.split(",") if part.strip()}
        if args.ids
        else None
    )
    try:
        report = run_suite(
            root,
            guards_path,
            locked=not args.no_locked,
            diff_base=args.diff_base,
            shard=args.shard,
            num_shards=args.num_shards,
            jobs=args.jobs,
            ids=ids,
            compile_timeout=args.compile_timeout,
            test_timeout=args.test_timeout,
        )
    except (OSError, ValueError, RuntimeError, *TOML_DECODE_ERRORS) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(render_markdown(report))

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
