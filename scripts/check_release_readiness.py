#!/usr/bin/env python3
"""Aggregate lean-kernel-arena release readiness gates into a GO/NO-GO report."""

from __future__ import annotations

import argparse, contextlib, io, json, math, re, shlex, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
POS_INT_RE = re.compile(r"^[1-9][0-9]*$")
FORBIDDEN_DEP_RE = re.compile(r"(?m)^\s*serde(?:_json)?\s*=")
REQUIRED_LAZY_MODE = "end_to_end_streaming_full_proofs_verified"
CODE_BUILD_PATHS = ("Cargo.toml", "Cargo.lock", "build.rs", "src", "crates")


def git_head_rev(root: Path) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        shell=False, capture_output=True, text=True, errors="replace",
    )
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if HEX40_RE.match(sha) else None


def git_rev_matches_code_head(root: Path, rev: str) -> tuple[bool, str]:
    head_rev = git_head_rev(root)
    if head_rev is None:
        return False, f"yaml_rev={rev}, git_head=unavailable"
    if rev == head_rev:
        return True, f"yaml_rev={rev}, git_head={head_rev}"
    if not HEX40_RE.match(rev):
        return False, f"yaml_rev={rev} is not a 40-char hex SHA (git_head={head_rev})"
    anc = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", rev, "HEAD"],
        shell=False, capture_output=True, text=True, errors="replace",
    )
    if anc.returncode != 0:
        return False, f"yaml_rev={rev} is not an ancestor of git_head={head_rev}"
    diff = subprocess.run(
        ["git", "-C", str(root), "diff", "--name-only", f"{rev}..HEAD", "--", *CODE_BUILD_PATHS],
        shell=False, capture_output=True, text=True, errors="replace",
    )
    if diff.returncode != 0:
        return False, f"git diff failed for {rev}..HEAD (git_head={head_rev})"
    changed = [line.strip() for line in diff.stdout.splitlines() if line.strip()]
    if not changed:
        return (
            True,
            f"yaml_rev={rev} is code-identical ancestor of git_head={head_rev} (0 Cargo/src changes)",
        )
    return (
        False,
        f"yaml_rev={rev} stale vs git_head={head_rev} (code changed: {', '.join(changed[:5])})",
    )


def extract_run_threads(run_cmd: str) -> int | None:
    try:
        tokens = shlex.split(run_cmd)
    except ValueError:
        return None
    found: list[int] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        raw_val: str | None = None
        if tok in ("-j", "--threads"):
            if i + 1 >= len(tokens):
                return None
            raw_val = tokens[i + 1]
            i += 2
        elif tok.startswith("-j="):
            raw_val = tok[3:]
            i += 1
        elif tok.startswith("--threads="):
            raw_val = tok[len("--threads="):]
            i += 1
        else:
            i += 1
            continue
        if not POS_INT_RE.match(raw_val):
            return None
        found.append(int(raw_val))
    if not found or len(set(found)) != 1:
        return None
    return found[0]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"non-finite JSON: {t}")))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def pos_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val) and val > 0


def parse_yaml_scalars(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line[0].isspace() or line.lstrip().startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def check_all(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    root = Path(args.repo_root)
    cargo_path = root / "Cargo.toml"
    yaml_path = Path(args.yaml) if Path(args.yaml).is_absolute() or Path(args.yaml).is_file() else (root / args.yaml)
    if not cargo_path.is_file():
        raise FileNotFoundError(f"Cargo.toml not found: {cargo_path}")
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YAML file not found: {yaml_path}")
    arena = load_json(Path(args.arena))
    profile = load_json(Path(args.profile)) if args.profile else None
    lazy_rss = load_json(Path(args.lazy_rss)) if args.lazy_rss else None
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, evidence: str) -> None:
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "evidence": evidence})

    summary = arena.get("summary") or {}
    bad = summary.get("bad") or {}
    good = summary.get("good") or {}
    unsound = arena.get("unsound")
    bad_pass, bad_unsound = bad.get("PASS"), bad.get("UNSOUND_FALSE_ACCEPT", 0)
    add("soundness_bad98", bad_pass == 98 and bad_unsound == 0 and isinstance(unsound, list) and len(unsound) == 0, f"bad.PASS={bad_pass}, bad.UNSOUND_FALSE_ACCEPT={bad_unsound}, unsound={len(unsound) if isinstance(unsound, list) else 'invalid'}")
    good_pass, total_tests = good.get("PASS"), summary.get("total_tests")
    add("correctness_good140", good_pass == 140 and total_tests == 238, f"good.PASS={good_pass}, total_tests={total_tests}")

    if profile is not None:
        sc = profile.get("status_counts")
        lat = profile.get("latency_s") or {}
        p50, p90 = lat.get("p50"), lat.get("p90")
        add("profile_zero_fail", sc == {"PASS": 238} and pos_finite(p50) and pos_finite(p90), f"status_counts={sc}, p50={p50}, p90={p90}")

    cargo_txt = cargo_path.read_text(encoding="utf-8")
    has_abort = bool(re.search(r'(?m)^\s*panic\s*=\s*"abort"', cargo_txt))
    has_lto = bool(re.search(r'(?m)^\s*lto\s*=\s*"fat"', cargo_txt))
    has_serde = bool(FORBIDDEN_DEP_RE.search(cargo_txt))
    add("cargo_release_safety", has_abort and has_lto and not has_serde, f"panic_abort={has_abort}, lto_fat={has_lto}, forbidden_serde={has_serde}")

    ym = parse_yaml_scalars(yaml_path.read_text(encoding="utf-8"))
    lang, rev, build, run = ym.get("language", ""), ym.get("rev", ""), ym.get("build", ""), ym.get("run", "")
    threads_raw = ym.get("threads", "")
    y_ok = (lang == "rust" and bool(HEX40_RE.match(rev)) and "--strict-arena" in run and '"$IN"' in run and "scripts/pgo.sh" not in build and "rustup" not in build)
    add("arena_yaml_contract", y_ok, f"language={lang}, rev_hex40={bool(HEX40_RE.match(rev))}, build={build!r}, run={run!r}")

    if args.allow_stale_rev:
        add("arena_yaml_rev_matches_head", True, f"skipped via --allow-stale-rev (yaml_rev={rev})")
    else:
        rev_ok, rev_evidence = git_rev_matches_code_head(root, rev)
        add("arena_yaml_rev_matches_head", rev_ok, rev_evidence)

    yaml_threads = int(threads_raw) if POS_INT_RE.match(threads_raw) else None
    run_threads = extract_run_threads(run)
    add(
        "arena_yaml_threads_match",
        yaml_threads is not None and run_threads is not None and yaml_threads == run_threads,
        f"yaml_threads={yaml_threads}, run_threads={run_threads}",
    )

    if lazy_rss is not None:
        l_unsound = lazy_rss.get("unsound")
        closures = lazy_rss.get("closures")
        v_mode = lazy_rss.get("verification_mode")
        drops_ok = isinstance(closures, list) and len(closures) > 0 and all(
            isinstance(c, dict) and pos_finite(c.get("eager_peak_rss_mib")) and pos_finite(c.get("lazy_peak_rss_mib")) and c["lazy_peak_rss_mib"] < c["eager_peak_rss_mib"]
            for c in closures
        )
        add("lazy_rss_sound", isinstance(l_unsound, list) and len(l_unsound) == 0 and drops_ok, f"unsound={len(l_unsound) if isinstance(l_unsound, list) else 'invalid'}, closures={len(closures) if isinstance(closures, list) else 0}, all_drop_gt_0={drops_ok}")

        proof_reasons: list[str] = []
        if v_mode != REQUIRED_LAZY_MODE:
            proof_reasons.append(f"verification_mode={v_mode!r} != {REQUIRED_LAZY_MODE!r}")
        if not isinstance(closures, list) or not closures:
            proof_reasons.append("closures missing or empty")
        else:
            for idx, c in enumerate(closures):
                if not isinstance(c, dict):
                    proof_reasons.append(f"closures[{idx}] is not an object")
                    continue
                mod = c.get("module", f"closures[{idx}]")
                fpv = c.get("full_proof_verification")
                psk = c.get("post_strip_kernel_check")
                thms = c.get("theorems_verified_and_stripped")
                if fpv != "ACCEPTED":
                    proof_reasons.append(f"{mod}: full_proof_verification={fpv!r} != 'ACCEPTED'")
                if psk == "LOAD_ONLY":
                    proof_reasons.append(f"{mod}: post_strip_kernel_check is forbidden LOAD_ONLY")
                if isinstance(thms, bool) or not isinstance(thms, int) or thms <= 0:
                    proof_reasons.append(f"{mod}: theorems_verified_and_stripped={thms!r} <= 0")
        add(
            "lazy_rss_full_proof_verified",
            not proof_reasons,
            f"verification_mode={v_mode!r}, closures={len(closures) if isinstance(closures, list) else 0}"
            if not proof_reasons
            else "; ".join(proof_reasons),
        )

        parity_reasons: list[str] = []
        if not isinstance(closures, list) or not closures:
            parity_reasons.append("closures missing or empty")
        else:
            for idx, c in enumerate(closures):
                if not isinstance(c, dict):
                    parity_reasons.append(f"closures[{idx}] is not an object")
                    continue
                mod = c.get("module", f"closures[{idx}]")
                se = c.get("safe_checked_eager")
                sl = c.get("safe_checked_lazy")
                # Multi-wave lazy proof streaming re-verifies cross-wave re-exported theorems
                # whose earlier wave's proof body was already stripped, so `safe_checked_lazy`
                # must NEVER be less than `safe_checked_eager` (`sl >= se`; equal in 1-wave mode).
                if isinstance(se, bool) or not isinstance(se, int) or se <= 0:
                    parity_reasons.append(f"{mod}: invalid safe_checked_eager={se!r}")
                elif isinstance(sl, bool) or not isinstance(sl, int) or sl < se:
                    parity_reasons.append(f"{mod}: safe_checked_lazy({sl!r}) < safe_checked_eager({se!r})")
        add(
            "lazy_rss_safe_checked_parity",
            not parity_reasons,
            f"all {len(closures)} closures satisfied safe_checked_lazy >= safe_checked_eager"
            if not parity_reasons
            else "; ".join(parity_reasons),
        )

    all_ok = all(c["status"] == "PASS" for c in checks)
    return (0 if all_ok else 1), {"verdict": "GO" if all_ok else "NO-GO", "checks": checks}


def render_markdown(rep: dict[str, Any]) -> str:
    lines = [f"# Release Readiness: **{rep['verdict']}**", "", "| Check | Status | Evidence |", "| --- | --- | --- |"]
    for c in rep["checks"]:
        lines.append(f"| `{c['name']}` | {c['status']} | {c['evidence']} |")
    return "\n".join(lines) + "\n"


def _git_init_head(repo: Path) -> str:
    for cmd in (
        ["git", "-C", str(repo), "init"],
        ["git", "-C", str(repo), "config", "user.name", "Test User"],
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        ["git", "-C", str(repo), "config", "commit.gpgsign", "false"],
        ["git", "-C", str(repo), "commit", "--allow-empty", "-m", "init"],
    ):
        proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, errors="replace")
        assert proc.returncode == 0, proc.stderr
    head = git_head_rev(repo)
    assert head is not None
    return head


def self_test() -> int:
    def run(*argv: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(list(argv))

    def run_json(*argv: str) -> tuple[int, dict[str, Any]]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = main([*argv, "--json"])
        return code, json.loads(buf.getvalue())

    arena_ok = {"summary": {"bad": {"PASS": 98}, "good": {"PASS": 140}, "total_tests": 238}, "unsound": []}
    prof_ok = {"status_counts": {"PASS": 238}, "latency_s": {"p50": 0.001, "p90": 0.01}}
    lazy_ok = {
        "verification_mode": REQUIRED_LAZY_MODE,
        "unsound": [],
        "closures": [{
            "module": "Init",
            "theorems_verified_and_stripped": 45588,
            "safe_checked_eager": 66020,
            "safe_checked_lazy": 66020,
            "eager_peak_rss_mib": 500.0,
            "lazy_peak_rss_mib": 200.0,
            "post_strip_kernel_check": "ACCEPTED",
            "full_proof_verification": "ACCEPTED",
        }],
    }
    cargo_ok = '[profile.release]\npanic = "abort"\nlto = "fat"\n'
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        head_sha = _git_init_head(r)
        yaml_ok = (
            f"language: rust\nrev: {head_sha}\nthreads: 4\n"
            'build: cargo build --release --locked\nrun: ./target/release/sieve --strict-arena -j 4 "$IN"\n'
        )
        (r / "Cargo.toml").write_text(cargo_ok, encoding="utf-8")
        (r / "k.yaml").write_text(yaml_ok, encoding="utf-8")
        (r / "a.json").write_text(json.dumps(arena_ok), encoding="utf-8")
        (r / "p.json").write_text(json.dumps(prof_ok), encoding="utf-8")
        (r / "l.json").write_text(json.dumps(lazy_ok), encoding="utf-8")
        out = r / "out.json"
        base = ["--repo-root", str(r), "--arena", str(r / "a.json"), "--profile", str(r / "p.json"), "--yaml", str(r / "k.yaml"), "--lazy-rss", str(r / "l.json")]
        assert run(*base, "--json", "-o", str(out)) == 0 and json.loads(out.read_text(encoding="utf-8"))["verdict"] == "GO"

        # Positive: docs-only commit after YAML rev (zero Cargo/src diff) must PASS without --allow-stale-rev
        (r / "docs.md").write_text("release notes\n", encoding="utf-8")
        for cmd in (
            ["git", "-C", str(r), "add", "docs.md"],
            ["git", "-C", str(r), "commit", "-m", "docs only"],
        ):
            assert subprocess.run(cmd, shell=False, capture_output=True).returncode == 0
        assert run(*base) == 0

        # Negative: code change under src/ after YAML rev must FAIL unless --allow-stale-rev
        (r / "src").mkdir(exist_ok=True)
        (r / "src" / "lib.rs").write_text("// changed\n", encoding="utf-8")
        for cmd in (
            ["git", "-C", str(r), "add", "src/lib.rs"],
            ["git", "-C", str(r), "commit", "-m", "code change"],
        ):
            assert subprocess.run(cmd, shell=False, capture_output=True).returncode == 0
        code, rep = run_json(*base)
        assert code == 1 and any(c["name"] == "arena_yaml_rev_matches_head" and c["status"] == "FAIL" for c in rep["checks"])
        assert run(*base, "--allow-stale-rev") == 0
        # Refresh YAML rev to new HEAD after code change
        new_head = git_head_rev(r)
        assert new_head is not None
        yaml_ok = yaml_ok.replace(head_sha, new_head)
        head_sha = new_head
        (r / "k.yaml").write_text(yaml_ok, encoding="utf-8")

        # Negative: non-ancestor stale YAML rev must FAIL by default, PASS only with --allow-stale-rev
        stale_sha = ("b" if head_sha[0] != "b" else "c") * 40
        (r / "k.yaml").write_text(yaml_ok.replace(head_sha, stale_sha), encoding="utf-8")
        code, rep = run_json(*base)
        assert code == 1 and any(c["name"] == "arena_yaml_rev_matches_head" and c["status"] == "FAIL" for c in rep["checks"])
        assert run(*base, "--allow-stale-rev") == 0
        (r / "k.yaml").write_text(yaml_ok, encoding="utf-8")

        # Positive: multi-wave conservative re-verification (`safe_checked_lazy > safe_checked_eager`) must PASS
        (r / "l.json").write_text(
            json.dumps({**lazy_ok, "closures": [{**lazy_ok["closures"][0], "safe_checked_lazy": 66096}]}),
            encoding="utf-8",
        )
        assert run(*base) == 0
        (r / "l.json").write_text(json.dumps(lazy_ok), encoding="utf-8")

        # Negative: YAML threads != run -j/--threads must FAIL
        (r / "k.yaml").write_text(yaml_ok.replace("threads: 4", "threads: 8"), encoding="utf-8")
        code, rep = run_json(*base)
        assert code == 1 and any(c["name"] == "arena_yaml_threads_match" and c["status"] == "FAIL" for c in rep["checks"])
        (r / "k.yaml").write_text(yaml_ok, encoding="utf-8")

        # Negative: LOAD_ONLY / empty hook / 0 stripped theorems / safe_checked mismatch must FAIL
        for bad_lazy, expected_check in (
            ({**lazy_ok, "verification_mode": "LOAD_ONLY"}, "lazy_rss_full_proof_verified"),
            ({**lazy_ok, "closures": [{**lazy_ok["closures"][0], "full_proof_verification": "LOAD_ONLY"}]}, "lazy_rss_full_proof_verified"),
            ({**lazy_ok, "closures": [{**lazy_ok["closures"][0], "post_strip_kernel_check": "LOAD_ONLY"}]}, "lazy_rss_full_proof_verified"),
            ({**lazy_ok, "closures": [{**lazy_ok["closures"][0], "theorems_verified_and_stripped": 0}]}, "lazy_rss_full_proof_verified"),
            ({**lazy_ok, "closures": [{**lazy_ok["closures"][0], "safe_checked_lazy": 66012}]}, "lazy_rss_safe_checked_parity"),
        ):
            (r / "l.json").write_text(json.dumps(bad_lazy), encoding="utf-8")
            code, rep = run_json(*base)
            assert code == 1, bad_lazy
            assert any(c["name"] == expected_check and c["status"] == "FAIL" for c in rep["checks"]), (expected_check, rep)
        (r / "l.json").write_text(json.dumps(lazy_ok), encoding="utf-8")

        (r / "a.json").write_text(json.dumps({**arena_ok, "unsound": ["x"]}), encoding="utf-8")
        assert run(*base) == 1
        (r / "a.json").write_text(json.dumps(arena_ok), encoding="utf-8")
        (r / "Cargo.toml").write_text('[profile.release]\nlto = "fat"\n', encoding="utf-8")
        assert run(*base) == 1
        (r / "Cargo.toml").write_text(cargo_ok + 'serde = "1"\n', encoding="utf-8")
        assert run(*base) == 1
        (r / "Cargo.toml").write_text(cargo_ok, encoding="utf-8")
        (r / "k.yaml").write_text(yaml_ok.replace("cargo build", "rustup run stable cargo build"), encoding="utf-8")
        assert run(*base) == 1
        assert run("--repo-root", str(r), "--arena", str(r / "missing.json")) == 2
        (r / "bad.json").write_text("{bad", encoding="utf-8")
        assert run("--repo-root", str(r), "--arena", str(r / "bad.json"), "--yaml", str(r / "k.yaml")) == 2
    repo = Path(__file__).resolve().parent.parent
    a_real, p_real = repo / "bench_data/baselines/m5_cp08_32c_arena238.json", repo / "bench_data/baselines/m5_cp08_32c_profile238.json"
    if a_real.is_file() and p_real.is_file():
        assert run("--repo-root", str(repo), "--arena", str(a_real), "--profile", str(p_real), "--allow-stale-rev") == 0
    print("check_release_readiness self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate lean-kernel-arena release readiness gates.")
    p.add_argument("--repo-root", default=".", help="Repository root directory (default: .)")
    p.add_argument("--arena", help="Path to Arena 238 JSON report (required)")
    p.add_argument("--profile", default=None, help="Optional path to profile 238 JSON report")
    p.add_argument("--yaml", default="docs/arena/sieve.yaml", help="Path to arena checker YAML")
    p.add_argument("--lazy-rss", default=None, help="Optional path to lazy RSS baseline JSON")
    p.add_argument("--allow-stale-rev", action="store_true", help="Skip YAML rev == git HEAD check (for historical baseline self-tests only)")
    p.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    p.add_argument("-o", "--output", default=None, help="Write report to file")
    p.add_argument("--self-test", action="store_true", help="Run built-in offline self-test")
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.arena:
        print("error: --arena is required", file=sys.stderr)
        return 2
    try:
        code, report = check_all(args)
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = (json.dumps(report, indent=2) + "\n") if args.json else render_markdown(report)
    Path(args.output).write_text(text, encoding="utf-8") if args.output else sys.stdout.write(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
