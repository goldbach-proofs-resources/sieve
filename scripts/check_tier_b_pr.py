#!/usr/bin/env python3
"""Enforce WEAK_MODEL_SOP.md Tier-B PR guardrails: ALLOWED_FILES, <=200 LOC, Tier-S ban."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

TIER_S_FORBIDDEN = {
    "Cargo.toml",
    "Cargo.lock",
    "NOTICE",
    "LICENSE",
    "src/lib.rs",
    "src/main.rs",
    "scripts/check_tier_b_pr.py",
    "scripts/audit_repo_hygiene.py",
}
TIER_S_FORBIDDEN_PREFIXES = (
    "crates/flk-ir/",
    "crates/flk-kernel/",
    "crates/flk-frontend/",
    "crates/flk-cli/",
    "crates/flk-builtins-audit/",
    "crates/flk-ffi/",
    "crates/flk-wasm/",
    ".github/workflows/",
)
PATH_TOKEN = re.compile(
    r"`((?:\./)?(?:(?:(?:\.[A-Za-z0-9_-]+)+|[A-Za-z0-9_-][A-Za-z0-9_.-]*)/)*"
    r"(?:(?:\.[A-Za-z0-9_-]+)+|[A-Za-z0-9_-][A-Za-z0-9_.-]*\.[A-Za-z0-9_]+))`"
)


def normalize_rel_path(path):
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def is_tier_s_forbidden(path):
    norm = normalize_rel_path(path)
    return norm in TIER_S_FORBIDDEN or any(norm.startswith(prefix) for prefix in TIER_S_FORBIDDEN_PREFIXES)


def parse_allowed_files(text):
    allowed = []
    in_section = False
    for line in text.splitlines():
        low = line.lower()
        if "allowed_files" in low:
            in_section = True
            allowed.extend(PATH_TOKEN.findall(line))
            continue
        if in_section:
            if line.strip().startswith("#") or "禁止修改" in line or "forbidden" in low:
                in_section = False
                continue
            hits = PATH_TOKEN.findall(line)
            if hits:
                allowed.extend(hits)
            elif line.strip() == "":
                continue
    return sorted(set(normalize_rel_path(p) for p in allowed))


def parse_numstat(text):
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add_s, del_s, path = parts[0], parts[1], parts[-1].strip()
        added = 0 if add_s == "-" else int(add_s)
        deleted = 0 if del_s == "-" else int(del_s)
        rows.append((path, added, deleted))
    return rows


def check_diff(rows, allowed, max_loc):
    violations = []
    total_loc = 0
    allowed_set = {normalize_rel_path(p) for p in allowed if p and p.strip()}
    if not allowed_set:
        violations.append("empty ALLOWED_FILES whitelist (refusing to bypass whitelist)")
    for path, added, deleted in rows:
        norm = normalize_rel_path(path)
        total_loc += added + deleted
        if is_tier_s_forbidden(norm):
            violations.append(f"touches Tier-S forbidden file: {norm}")
        if allowed_set and norm not in allowed_set:
            violations.append(f"outside ALLOWED_FILES whitelist: {norm}")
    if not rows:
        violations.append("empty diff")
    if total_loc > max_loc:
        violations.append(f"diff size {total_loc} exceeds max_loc {max_loc}")
    return {
        "ok": not violations,
        "files_changed": [r[0] for r in rows],
        "total_loc": total_loc,
        "max_loc": max_loc,
        "allowed_files": sorted(allowed_set),
        "violations": violations,
    }


def git_numstat(base_ref, head_ref, repo):
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--no-renames", "--numstat", f"{base_ref}...{head_ref}"],
        shell=False, capture_output=True, text=True, errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git diff failed")
    return proc.stdout


def _git(repo, *git_args):
    proc = subprocess.run(
        ["git", "-C", str(repo), *git_args],
        shell=False, capture_output=True, text=True, errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(git_args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def self_test():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        issue = root / "issue.md"
        issue.write_text(
            "## ALLOWED_FILES\n- `scripts/foo.py`\n- 禁止修改：`src/lib.rs`\n",
            encoding="utf-8",
        )
        allowed = parse_allowed_files(issue.resolve().read_text(encoding="utf-8"))
        assert allowed == ["scripts/foo.py"], allowed
        ok_res = check_diff(parse_numstat("190\t10\tscripts/foo.py\n"), allowed, 200)
        assert ok_res["ok"] and ok_res["total_loc"] == 200
        bad_wl = check_diff(parse_numstat("5\t0\tscripts/bar.py\n"), allowed, 200)
        assert not bad_wl["ok"] and any("outside" in v for v in bad_wl["violations"])

        # Negative test 1: empty ALLOWED_FILES whitelist must FAIL (never silently bypass)
        bad_empty_wl = check_diff(parse_numstat("5\t0\tscripts/foo.py\n"), [], 200)
        assert not bad_empty_wl["ok"] and any("empty ALLOWED_FILES" in v for v in bad_empty_wl["violations"])
        empty_issue = root / "empty_issue.md"
        empty_issue.write_text("No whitelist here.\n", encoding="utf-8")
        diff_file = root / "diff.txt"
        diff_file.write_text("10\t2\tscripts/foo.py\n", encoding="utf-8")
        r_empty = subprocess.run(
            [sys.executable, __file__, "--issue-md", str(empty_issue), "--numstat-file", str(diff_file), "--json"],
            shell=False, capture_output=True, text=True,
        )
        assert r_empty.returncode == 1 and json.loads(r_empty.stdout)["ok"] is False

        # Negative test 2: all expanded TIER_S_FORBIDDEN files & prefixes must FAIL even if whitelisted
        for forbidden_path in (
            "Cargo.toml",
            "Cargo.lock",
            "NOTICE",
            "LICENSE",
            "src/lib.rs",
            "src/main.rs",
            "crates/flk-kernel/src/reduce.rs",
            "crates/flk-ir/src/types.rs",
            "crates/flk-frontend/src/parse/ndjson.rs",
            "crates/flk-cli/src/lib.rs",
            "crates/flk-builtins-audit/src/lib.rs",
            "crates/flk-ffi/src/lib.rs",
            "crates/flk-wasm/src/lib.rs",
            ".github/workflows/ci.yml",
            "scripts/check_tier_b_pr.py",
            "scripts/audit_repo_hygiene.py",
        ):
            bad_ts = check_diff(parse_numstat(f"1\t0\t{forbidden_path}\n"), [forbidden_path], 200)
            assert not bad_ts["ok"] and any("Tier-S" in v for v in bad_ts["violations"]), forbidden_path

        # Leading-dot file parsing (and rejection of bare `.`, `..`, `...`, traversal, trailing dots)
        dot_issue = root / "dot_issue.md"
        dot_issue.write_text(
            "## ALLOWED_FILES\n"
            "- `.gitignore`, `.gitattributes`, `dir/.gitignore`, `./.env.example`, `.github/workflows/ci.yml`\n"
            "- invalid: `.`, `..`, `...`, `../foo.py`, `dir/..`, `dir/.`, `.hidden.`, `foo.`\n",
            encoding="utf-8",
        )
        dot_allowed = parse_allowed_files(dot_issue.read_text(encoding="utf-8"))
        assert dot_allowed == sorted(
            [".env.example", ".gitattributes", ".github/workflows/ci.yml", ".gitignore", "dir/.gitignore"]
        ), dot_allowed
        assert check_diff(parse_numstat("2\t0\t.gitignore\n"), dot_allowed, 200)["ok"] is True

        # Negative test 3: max_loc > 200 must FAIL
        bad_loc = check_diff(parse_numstat("181\t20\tscripts/foo.py\n"), allowed, 200)
        assert not bad_loc["ok"] and any("exceeds" in v for v in bad_loc["violations"])

        # CLI green check
        r = subprocess.run(
            [sys.executable, __file__, "--issue-md", str(issue), "--numstat-file", str(diff_file), "--json"],
            shell=False, capture_output=True, text=True,
        )
        assert r.returncode == 0 and json.loads(r.stdout)["ok"] is True

        # Negative & positive test 4: three-dot base...head diff excludes commits advanced on base
        repo = root / "repo"
        repo.mkdir()
        _git(repo, "init")
        _git(repo, "config", "user.name", "Test User")
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "commit.gpgsign", "false")
        (repo / "scripts").mkdir()
        (repo / "crates" / "flk-frontend" / "src").mkdir(parents=True)
        (repo / "src").mkdir()
        (repo / "scripts" / "foo.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", "base")
        base_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip()

        _git(repo, "checkout", "-b", "junior/test-pr")
        (repo / "scripts" / "foo.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
        _git(repo, "add", "scripts/foo.py")
        _git(repo, "commit", "-m", "pr change")

        # Advance base with a huge Tier-S edit; three-dot base...head must NOT include it
        _git(repo, "checkout", base_branch)
        (repo / "src" / "main.rs").write_text("fn main() {\n" + "    let _ = 1;\n" * 250 + "}\n", encoding="utf-8")
        _git(repo, "add", "src/main.rs")
        _git(repo, "commit", "-m", "advance main with Tier-S change")

        r_three_dot_ok = subprocess.run(
            [
                sys.executable, __file__,
                "--repo", str(repo),
                "--base", base_branch,
                "--head", "junior/test-pr",
                "--issue-md", str(issue),
                "--max-loc", "200",
                "--json",
            ],
            shell=False, capture_output=True, text=True,
        )
        assert r_three_dot_ok.returncode == 0, r_three_dot_ok.stdout + r_three_dot_ok.stderr
        three_dot_data = json.loads(r_three_dot_ok.stdout)
        assert three_dot_data["ok"] is True and three_dot_data["files_changed"] == ["scripts/foo.py"]

        # Adding a Tier-S file on the PR branch must FAIL
        _git(repo, "checkout", "junior/test-pr")
        (repo / "crates" / "flk-frontend" / "src" / "bad.rs").write_text("// forbidden\n", encoding="utf-8")
        _git(repo, "add", "crates/flk-frontend/src/bad.rs")
        _git(repo, "commit", "-m", "touch Tier-S frontend dir")
        r_three_dot_fail = subprocess.run(
            [
                sys.executable, __file__,
                "--repo", str(repo),
                "--base", base_branch,
                "--head", "junior/test-pr",
                "--issue-md", str(issue),
                "--max-loc", "200",
                "--json",
            ],
            shell=False, capture_output=True, text=True,
        )
        assert r_three_dot_fail.returncode == 1
        fail_data = json.loads(r_three_dot_fail.stdout)
        assert any("Tier-S" in v and "crates/flk-frontend/src/bad.rs" in v for v in fail_data["violations"])
    print("Self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", help="git base ref")
    ap.add_argument("--head", default="HEAD", help="git head ref")
    ap.add_argument("--repo", type=Path, default=Path("."), help="git repo path")
    ap.add_argument("--numstat-file", type=Path, help="precomputed git diff --numstat file")
    ap.add_argument("--issue-md", type=Path, help="markdown file containing ALLOWED_FILES")
    ap.add_argument("--allowed", action="append", default=[], help="explicit allowed relative path")
    ap.add_argument("--max-loc", type=int, default=200, help="max added+deleted lines")
    ap.add_argument("--json", action="store_true", help="output JSON")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.max_loc <= 0:
        ap.error("--max-loc must be positive")
    allowed = list(args.allowed)
    if args.issue_md:
        p = args.issue_md.resolve()
        if not p.is_file():
            ap.error("--issue-md file not found")
        allowed.extend(parse_allowed_files(p.read_text(encoding="utf-8")))
    if args.numstat_file:
        p = args.numstat_file.resolve()
        if not p.is_file():
            ap.error("--numstat-file not found")
        raw = p.read_text(encoding="utf-8")
    elif args.base:
        try:
            raw = git_numstat(args.base, args.head, args.repo.resolve())
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        ap.error("provide either --base or --numstat-file")
    result = check_diff(parse_numstat(raw), allowed, args.max_loc)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(f"Tier-B PR Guard: {status} (files={len(result['files_changed'])}, loc={result['total_loc']}/{result['max_loc']})")
        for v in result["violations"]:
            print(f"  - {v}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
