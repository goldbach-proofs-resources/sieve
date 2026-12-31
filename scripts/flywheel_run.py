#!/usr/bin/env python3
"""End-to-end Data Flywheel orchestrator for sieve.

Pipeline stages (all executed with shell=False):
  1. Hygiene gate        (audit_repo_hygiene.py --strict, unless --skip-hygiene)
  2. Arena soundness     (run_arena_bench.py; hard fail exit 1 if unsound or rc != 0)
  3. Latency profiling   (profile_slowest.py --top 20 --json -> <out>/profile.json)
  4. Optional gates      (bench_diff.py if --baseline-arena; check_perf_budget.py if --budget)
  5. Optional .olean     (bench_olean_suite.py -> <out>/olean_suite.json;
                          render_olean_vs_leck.py if --leck-baseline -> <out>/olean_vs_leck.{json,md})
  6. Optional arena PK   (compare_arena_leaderboard.py if --leaderboard-ref -> <out>/leaderboard.{json,md})
  7. Release card        (render_release_card.py -> <out>/release_card.md)
  8. Optional dashboard  (render_demo2_dashboard.py if --dashboard-out -> <FILE>)
  9. Optional history    (update_bench_history.py if present and --history/--doc set)

Exit status: 0 = all executed stages ok, 1 = gate/pipeline failure, 2 = invalid args or paths.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
BUDGET_KEYS = frozenset(
    {"max_total_wall_s", "max_p90_ms", "max_p99_ms", "max_case_ms", "per_case_max_ms"}
)
STAGE_ORDER = (
    "hygiene",
    "arena",
    "profile",
    "bench_diff",
    "budget_check",
    "olean_suite",
    "olean_vs_leck",
    "leaderboard",
    "release_card",
    "dashboard",
    "history",
)


def read_json(path: Path) -> object:
    """Read and decode a JSON file via a resolved Path."""
    return json.loads(path.resolve().read_text(encoding="utf-8-sig"))


def write_text_file(path: Path, text: str) -> Path:
    """Write UTF-8 text via a resolved Path and return the resolved Path."""
    resolved = path.resolve()
    resolved.write_text(text, encoding="utf-8")
    return resolved


def write_json(path: Path, payload: object) -> Path:
    """Serialize payload as indented UTF-8 JSON via a resolved Path."""
    return write_text_file(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def parse_json_text(text: str) -> object | None:
    """Decode JSON text, returning None if malformed."""
    try:
        return json.loads(text)
    except ValueError:
        return None


def first_err_line(stderr: str, stdout: str = "") -> str:
    """Extract a concise single-line diagnostic from process output."""
    for blob in (stderr, stdout):
        for line in blob.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    return "no diagnostic output"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str, float]:
    """Execute a subprocess without a shell and return (rc, stdout, stderr, wall_s)."""
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        shell=False,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout, proc.stderr, round(time.perf_counter() - started, 4)


def resolve_git_commit() -> str:
    """Return short HEAD commit SHA if inside git repo, else 'unknown'."""
    rc, out, _err, _wall = run_cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"])
    return out.strip() if rc == 0 and out.strip() else "unknown"


def format_timeout(timeout_s: float) -> str:
    """Format timeout so integer seconds match int-only and float CLI parsers."""
    return str(int(timeout_s)) if timeout_s.is_integer() else str(timeout_s)


def has_arena_cases(tests_dir: Path) -> bool:
    """Return True if tests_dir has at least one .ndjson file under bad/ or good/."""
    for group in ("bad", "good"):
        sub = tests_dir / group
        if sub.is_dir() and any(p.is_file() for p in sub.rglob("*.ndjson")):
            return True
    return False


def parse_modules(text: str) -> list[str]:
    """Validate and normalize comma-separated Lean module names."""
    parts = [p.strip() for p in text.split(",")]
    if (
        not text.strip()
        or not all(parts)
        or any(any(c.isspace() for c in p) for p in parts)
        or len(set(parts)) != len(parts)
    ):
        raise ValueError("--olean-suite-modules must be unique non-empty module names")
    return parts


def validate_out_file(parser: argparse.ArgumentParser, flag: str, path: Path) -> Path:
    """Validate an output file argument (reject empty, '..', or existing directories)."""
    if not str(path).strip() or ".." in path.parts:
        parser.error(f"{flag} must not be empty or contain '..'")
    if path.exists() and path.is_dir():
        parser.error(f"{flag} must be a file path, not a directory: {path}")
    return path.resolve()


def validate_json_input(
    parser: argparse.ArgumentParser, path: Path | None, flag: str, check_fn, schema_msg: str
) -> Path | None:
    """Validate an optional JSON file argument and return its resolved Path."""
    if path is None:
        return None
    resolved = path.resolve()
    if not resolved.is_file():
        parser.error(f"{flag} file not found: {path}")
    try:
        data = read_json(resolved)
    except (OSError, ValueError) as exc:
        parser.error(f"invalid {flag} JSON: {exc}")
    if not check_fn(data):
        parser.error(schema_msg)
    return resolved


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    """Validate CLI arguments and paths (exits 2 via parser.error on invalid inputs)."""
    if not args.bin or not args.bin.strip() or args.tests is None or args.out_dir is None:
        parser.error("--bin, --tests, and --out-dir are required")
    if args.jobs < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--jobs must be >= 1 and --timeout a finite positive number")
    if args.olean_threads < 1:
        parser.error("--olean-threads must be >= 1")
    if args.label is not None and not args.label.strip():
        parser.error("--label must not be empty")
    if args.commit is not None and not args.commit.strip():
        parser.error("--commit must not be empty")
    if not str(args.out_dir).strip() or ".." in args.out_dir.parts:
        parser.error("--out-dir must not be empty or contain '..'")
    if args.out_dir.exists() and not args.out_dir.is_dir():
        parser.error("--out-dir must be a directory path, not an existing file")

    checker = shutil.which(os.path.expanduser(args.bin))
    if checker is None or not Path(checker).is_file():
        parser.error(f"checker executable not found: {args.bin}")
    bin_path = os.path.abspath(checker)

    tests_raw = Path(os.path.expanduser(str(args.tests)))
    if not tests_raw.is_dir() or not has_arena_cases(tests_raw):
        parser.error(f"--tests must be a directory with .ndjson cases under bad/ or good/: {args.tests}")
    tests_dir = tests_raw.resolve()

    if (args.olean_suite_modules is None) != (args.lean_path is None):
        parser.error("--olean-suite-modules and --lean-path must be provided together")
    olean_modules = None
    lean_path = None
    if args.olean_suite_modules is not None and args.lean_path is not None:
        try:
            olean_modules = ",".join(parse_modules(args.olean_suite_modules))
        except ValueError as exc:
            parser.error(str(exc))
        lean_raw = Path(os.path.expanduser(str(args.lean_path)))
        if not lean_raw.is_dir():
            parser.error(f"--lean-path must be an existing directory: {args.lean_path}")
        lean_path = lean_raw.resolve()

    baseline_path = validate_json_input(
        parser,
        args.baseline_arena,
        "--baseline-arena",
        lambda d: isinstance(d, dict) and isinstance(d.get("summary"), dict) and isinstance(d.get("unsound"), list),
        "--baseline-arena must be a run_arena_bench.py JSON object",
    )
    budget_path = validate_json_input(
        parser,
        args.budget,
        "--budget",
        lambda d: isinstance(d, dict) and set(d) <= BUDGET_KEYS,
        "--budget must be a JSON object with valid budget keys",
    )
    leck_baseline_path = validate_json_input(
        parser,
        args.leck_baseline,
        "--leck-baseline",
        lambda d: isinstance(d, dict) and isinstance(d.get("kernel", ""), str) and isinstance(d.get("runs"), list),
        "--leck-baseline must be a JSON object with string 'kernel' and list 'runs'",
    )
    leaderboard_ref_path = validate_json_input(
        parser,
        args.leaderboard_ref,
        "--leaderboard-ref",
        lambda d: (
            isinstance(d, dict)
            and isinstance(d.get("checkers"), list)
            and bool(d["checkers"])
            and all(isinstance(c, str) and c for c in d["checkers"])
            and len(set(d["checkers"])) == len(d["checkers"])
            and "sieve" not in d["checkers"]
            and isinstance(d.get("cases"), dict)
        ),
        "--leaderboard-ref must be a JSON object with unique non-empty 'checkers' and a 'cases' object",
    )

    if (args.history is None) != (args.doc is None):
        parser.error("--history and --doc must be provided together")
    history_path = None
    doc_path = None
    if args.history is not None and args.doc is not None:
        history_path = validate_out_file(parser, "--history", args.history)
        doc_path = validate_out_file(parser, "--doc", args.doc)

    dashboard_out = (
        validate_out_file(parser, "--dashboard-out", args.dashboard_out)
        if args.dashboard_out is not None
        else None
    )

    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"cannot create --out-dir {args.out_dir}: {exc}")

    return {
        "bin": bin_path,
        "tests": tests_dir,
        "out_dir": args.out_dir.resolve(),
        "label": args.label.strip() if args.label is not None else None,
        "commit": args.commit.strip() if args.commit is not None else None,
        "jobs": args.jobs,
        "timeout": args.timeout,
        "quick": args.quick,
        "baseline_arena": baseline_path,
        "budget": budget_path,
        "olean_suite_modules": olean_modules,
        "lean_path": lean_path,
        "olean_threads": args.olean_threads,
        "leck_baseline": leck_baseline_path,
        "leaderboard_ref": leaderboard_ref_path,
        "dashboard_out": dashboard_out,
        "history": history_path,
        "doc": doc_path,
        "skip_hygiene": args.skip_hygiene,
    }


def skipped_stage(reason: str) -> tuple[dict, float]:
    """Build a uniform skipped stage record and zero timing."""
    return {"status": "skipped", "ok": None, "reason": reason}, 0.0


def mark_remaining_skipped(stages: dict, timings: dict, from_index: int, reason: str) -> None:
    """Populate remaining stages as skipped after an earlier hard gate failure."""
    for name in STAGE_ORDER[from_index:]:
        stages[name], timings[f"{name}_s"] = skipped_stage(reason)


def stage_hygiene(cfg: dict, out_path: Path) -> tuple[dict, float, str | None, bool]:
    """Run Stage 1 repository hygiene audit unless skipped."""
    if cfg["skip_hygiene"]:
        record, wall = skipped_stage("--skip-hygiene")
        return record, wall, None, False
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "audit_repo_hygiene.py"),
        "--root",
        str(REPO_ROOT),
        "--strict",
        "--json",
    ]
    rc, out, err, wall = run_cmd(cmd)
    report = parse_json_text(out)
    saved = None
    if isinstance(report, dict):
        write_json(out_path, report)
        saved = str(out_path)
    passed = rc == 0 and isinstance(report, dict) and report.get("ok") is True
    record = {"status": "passed" if passed else "failed", "ok": passed, "exit_code": rc, "wall_s": wall, "path": saved}
    if not passed:
        record["error"] = first_err_line(err, out)
    return record, wall, saved, rc == 2


def stage_arena(cfg: dict, arena_json: Path) -> tuple[dict, float, str | None]:
    """Run Stage 2 Arena soundness gate; fails hard if unsound or rc != 0."""
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "run_arena_bench.py"),
        "--bin",
        cfg["bin"],
        "--tests",
        str(cfg["tests"]),
        "--jobs",
        str(cfg["jobs"]),
        "--timeout",
        format_timeout(cfg["timeout"]),
        *(["--quick"] if cfg["quick"] else []),
        "--out-json",
        str(arena_json),
    ]
    rc, out, err, wall = run_cmd(cmd)
    arena_data = None
    saved = None
    if arena_json.is_file():
        try:
            parsed = read_json(arena_json)
            if isinstance(parsed, dict):
                arena_data = parsed
                saved = str(arena_json)
        except (OSError, ValueError):
            arena_data = None
    unsound = arena_data.get("unsound", []) if isinstance(arena_data, dict) else []
    summary_block = arena_data.get("summary", {}) if isinstance(arena_data, dict) else {}
    bad_counts = summary_block.get("bad", {}) if isinstance(summary_block, dict) else {}
    good_counts = summary_block.get("good", {}) if isinstance(summary_block, dict) else {}
    false_accepts = max(len(unsound), bad_counts.get("UNSOUND_FALSE_ACCEPT", 0))
    passed = rc == 0 and arena_data is not None and not unsound and false_accepts == 0
    record = {
        "status": "passed" if passed else "failed",
        "ok": passed,
        "exit_code": rc,
        "wall_s": wall,
        "path": saved,
        "total_tests": summary_block.get("total_tests"),
        "bad": bad_counts,
        "good": good_counts,
        "unsound": unsound if not passed else [],
    }
    if not passed:
        record["error"] = "unsound false accept detected" if false_accepts > 0 else first_err_line(err, out)
    return record, wall, saved


def stage_profile(cfg: dict, profile_json: Path) -> tuple[dict, float, str | None, bool, bool]:
    """Run Stage 3 latency profiling and save profile.json."""
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "profile_slowest.py"),
        "--bin",
        cfg["bin"],
        "--tests",
        str(cfg["tests"]),
        "--jobs",
        str(cfg["jobs"]),
        "--timeout",
        format_timeout(cfg["timeout"]),
        "--top",
        "20",
        "--json",
    ]
    rc, out, err, wall = run_cmd(cmd)
    profile_data = parse_json_text(out)
    saved = None
    if isinstance(profile_data, dict) and isinstance(profile_data.get("cases"), list):
        write_json(profile_json, profile_data)
        saved = str(profile_json)
    else:
        profile_data = None
    passed = rc == 0 and profile_data is not None
    record: dict = {
        "status": "passed" if passed else "failed",
        "ok": passed,
        "exit_code": rc,
        "wall_s": wall,
        "path": saved,
    }
    if passed:
        record["total_tests"] = profile_data.get("total_tests")
        record["latency_s"] = profile_data.get("latency_s")
        record["status_counts"] = profile_data.get("status_counts")
        return record, wall, saved, False, False

    record["error"] = first_err_line(err, out)
    status_counts = profile_data.get("status_counts", {}) if profile_data else {}
    abort = profile_data is None or status_counts.get("UNSOUND_FALSE_ACCEPT", 0) > 0
    return record, wall, saved, rc == 2 and profile_data is None, abort


def stage_json_gate(
    cmd: list[str], out_path: Path, pass_check, extra_fields: tuple[str, ...]
) -> tuple[dict, float, str | None, bool]:
    """Run an optional JSON-emitting gate script and capture its verdict."""
    rc, out, err, wall = run_cmd(cmd)
    data = parse_json_text(out)
    saved = None
    if isinstance(data, dict):
        write_json(out_path, data)
        saved = str(out_path)
    passed = rc == 0 and isinstance(data, dict) and pass_check(data)
    record: dict = {
        "status": "passed" if passed else "failed",
        "ok": passed,
        "exit_code": rc,
        "wall_s": wall,
        "path": saved,
    }
    for key in extra_fields:
        if isinstance(data, dict) and key in data:
            record[key] = data[key]
    if not passed:
        record["error"] = first_err_line(err, out)
    return record, wall, saved, rc == 2


def stage_json_and_md(
    base_cmd: list[str],
    json_path: Path,
    md_path: Path,
    valid_json_fn,
    extra_fn,
) -> tuple[dict, float, str | None, str | None, bool]:
    """Run a script with --json and without --json to write JSON and Markdown outputs."""
    rc_j, out_j, err_j, wall_j = run_cmd([*base_cmd, "--json"])
    data = parse_json_text(out_j)
    saved_json = None
    if isinstance(data, dict) and valid_json_fn(data):
        write_json(json_path, data)
        saved_json = str(json_path)

    rc_m, out_m, err_m, wall_m = 0, "", "", 0.0
    saved_md = None
    if rc_j == 0 and saved_json is not None:
        rc_m, out_m, err_m, wall_m = run_cmd(base_cmd)
        if rc_m == 0 and out_m.strip():
            saved_md = str(write_text_file(md_path, out_m.rstrip("\n") + "\n"))

    wall = round(wall_j + wall_m, 4)
    passed = rc_j == 0 and saved_json is not None and rc_m == 0 and saved_md is not None
    record: dict = {
        "status": "passed" if passed else "failed",
        "ok": passed,
        "exit_code": rc_j if (rc_j != 0 or saved_json is None) else rc_m,
        "wall_s": wall,
        "path": saved_json,
        "md_path": saved_md,
    }
    if isinstance(data, dict):
        record.update(extra_fn(data))
    if not passed:
        record["error"] = (
            first_err_line(err_j, out_j)
            if (rc_j != 0 or saved_json is None)
            else first_err_line(err_m, out_m)
        )
    return record, wall, saved_json, saved_md, rc_j == 2 or rc_m == 2


def stage_olean_suite(cfg: dict, olean_json: Path) -> tuple[dict, float, str | None, bool]:
    """Run optional .olean module suite verification via bench_olean_suite.py."""
    if cfg["olean_suite_modules"] is None or cfg["lean_path"] is None:
        record, wall = skipped_stage("--olean-suite-modules/--lean-path not provided")
        return record, wall, None, False
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "bench_olean_suite.py"),
        "--bin",
        cfg["bin"],
        "--lean-path",
        str(cfg["lean_path"]),
        "--modules",
        cfg["olean_suite_modules"],
        "--threads",
        str(cfg["olean_threads"]),
        "--timeout",
        format_timeout(cfg["timeout"]),
        "--strict",
        "--json",
        "-o",
        str(olean_json),
    ]
    rc, out, err, wall = run_cmd(cmd)
    data = None
    saved = None
    if olean_json.is_file():
        try:
            parsed = read_json(olean_json)
            if isinstance(parsed, dict) and isinstance(parsed.get("runs"), list):
                data = parsed
                saved = str(olean_json)
        except (OSError, ValueError):
            data = None
    if data is None:
        parsed_out = parse_json_text(out)
        if isinstance(parsed_out, dict) and isinstance(parsed_out.get("runs"), list):
            data = parsed_out
            write_json(olean_json, data)
            saved = str(olean_json)
    passed = rc == 0 and data is not None and data.get("ok") is True
    record: dict = {
        "status": "passed" if passed else "failed",
        "ok": passed,
        "exit_code": rc,
        "wall_s": wall,
        "path": saved,
    }
    if isinstance(data, dict):
        record["modules"] = data.get("modules")
        record["threads"] = data.get("threads")
    if not passed:
        record["error"] = first_err_line(err, out)
    return record, wall, saved, rc == 2 and data is None


def stage_olean_vs_leck(
    cfg: dict,
    olean_json: Path,
    pk_json: Path,
    pk_md: Path,
    olean_status: str,
) -> tuple[dict, float, str | None, str | None, bool]:
    """Run optional render_olean_vs_leck.py PK comparison against --leck-baseline."""
    if cfg["leck_baseline"] is None:
        record, wall = skipped_stage("--leck-baseline not provided")
        return record, wall, None, None, False
    if olean_status == "skipped":
        record, wall = skipped_stage("--olean-suite-modules/--lean-path not provided")
        return record, wall, None, None, False
    if olean_status != "passed" or not olean_json.is_file():
        record, wall = skipped_stage("skipped due to olean_suite failure")
        return record, wall, None, None, False
    base_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "render_olean_vs_leck.py"),
        "--ours",
        str(olean_json),
        "--leck",
        str(cfg["leck_baseline"]),
    ]
    return stage_json_and_md(
        base_cmd,
        pk_json,
        pk_md,
        lambda d: isinstance(d.get("total"), dict) and isinstance(d.get("modules"), list),
        lambda d: {
            "total_ok": d["total"].get("ok"),
            "speedup": d["total"].get("speedup"),
            "mem_ratio": d["total"].get("mem_ratio"),
            "failed": d.get("failed"),
        },
    )


def stage_leaderboard(
    cfg: dict,
    profile_json: Path,
    lb_json: Path,
    lb_md: Path,
    profile_path: str | None,
) -> tuple[dict, float, str | None, str | None, bool]:
    """Run optional Arena leaderboard comparison against --leaderboard-ref."""
    if cfg["leaderboard_ref"] is None:
        record, wall = skipped_stage("--leaderboard-ref not provided")
        return record, wall, None, None, False
    if profile_path is None or not profile_json.is_file():
        record, wall = skipped_stage("skipped due to missing profile.json")
        return record, wall, None, None, False
    base_cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "compare_arena_leaderboard.py"),
        "--ours",
        str(profile_json),
        "--ref",
        str(cfg["leaderboard_ref"]),
        "--ours-name",
        "sieve",
    ]
    return stage_json_and_md(
        base_cmd,
        lb_json,
        lb_md,
        lambda d: isinstance(d.get("summary"), list) and isinstance(d.get("cases"), list),
        lambda d: {
            "common": d.get("common"),
            "cases_ok": d.get("ok"),
            "failed": d.get("failed"),
        },
    )


def stage_release_card(cfg: dict, arena_json: Path, profile_json: Path, card_md: Path) -> tuple[dict, float, str | None, bool]:
    """Run release card renderer and write release_card.md."""
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "render_release_card.py"),
        "--arena",
        str(arena_json),
        "--profile",
        str(profile_json),
        *(["--title", cfg["label"]] if cfg["label"] is not None else []),
        *(["--commit", cfg["commit"]] if cfg["commit"] is not None else []),
    ]
    rc, out, err, wall = run_cmd(cmd)
    if rc == 0 and out.strip():
        write_text_file(card_md, out.rstrip("\n") + "\n")
        saved = str(card_md)
        return {"status": "passed", "ok": True, "exit_code": rc, "wall_s": wall, "path": saved}, wall, saved, False
    return {
        "status": "failed",
        "ok": False,
        "exit_code": rc,
        "wall_s": wall,
        "path": None,
        "error": first_err_line(err, out),
    }, wall, None, rc == 2


def stage_dashboard(
    cfg: dict,
    arena_json: Path,
    profile_json: Path,
    olean_vs_leck_json: Path,
    leaderboard_json: Path,
    paths: dict[str, str | None],
) -> tuple[dict, float, str | None, bool]:
    """Run optional Demo 2.0 + M4 dashboard renderer and write --dashboard-out."""
    if cfg["dashboard_out"] is None:
        record, wall = skipped_stage("--dashboard-out not provided")
        return record, wall, None, False
    if paths["arena"] is None or not arena_json.is_file():
        record, wall = skipped_stage("skipped due to missing arena.json")
        return record, wall, None, False

    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "render_demo2_dashboard.py"),
        "--arena",
        str(arena_json),
    ]
    used_inputs = ["arena"]
    for flag, key, file_path in (
        ("--profile", "profile", profile_json),
        ("--pk", "olean_vs_leck", olean_vs_leck_json),
        ("--leaderboard", "leaderboard", leaderboard_json),
    ):
        if paths.get(key) is not None and file_path.is_file():
            cmd.extend([flag, str(file_path)])
            used_inputs.append(key)
    if cfg["label"] is not None:
        cmd.extend(["--title", cfg["label"]])
    if cfg["commit"] is not None:
        cmd.extend(["--commit", cfg["commit"]])

    rc, out, err, wall = run_cmd(cmd)
    if rc == 0 and out.strip():
        try:
            dest = cfg["dashboard_out"].resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            saved = str(write_text_file(dest, out.rstrip("\n") + "\n"))
        except OSError as exc:
            return {
                "status": "failed",
                "ok": False,
                "exit_code": rc,
                "wall_s": wall,
                "path": None,
                "inputs": used_inputs,
                "error": str(exc),
            }, wall, None, False
        return {
            "status": "passed",
            "ok": True,
            "exit_code": rc,
            "wall_s": wall,
            "path": saved,
            "inputs": used_inputs,
        }, wall, saved, False

    return {
        "status": "failed",
        "ok": False,
        "exit_code": rc,
        "wall_s": wall,
        "path": None,
        "inputs": used_inputs,
        "error": first_err_line(err, out),
    }, wall, None, rc == 2


def stage_history(cfg: dict, arena_json: Path, profile_json: Path, ok: bool) -> tuple[dict, float]:
    """Run Stage 6 optional benchmark history append if script and paths exist."""
    history_script = SCRIPTS_DIR / "update_bench_history.py"
    if not ok:
        return skipped_stage("skipped due to prior stage failure")
    if cfg["history"] is None or cfg["doc"] is None:
        return skipped_stage("--history/--doc not provided")
    if not history_script.is_file():
        return skipped_stage("update_bench_history.py not found")
    label = cfg["label"] or "flywheel"
    commit = cfg["commit"] or resolve_git_commit()
    cmd = [
        sys.executable,
        str(history_script),
        "--arena",
        str(arena_json),
        "--profile",
        str(profile_json),
        "--history",
        str(cfg["history"]),
        "--doc",
        str(cfg["doc"]),
        "--label",
        label,
        "--commit",
        commit,
    ]
    rc, out, err, wall = run_cmd(cmd)
    if rc == 0:
        return {
            "status": "passed",
            "ok": True,
            "exit_code": rc,
            "wall_s": wall,
            "history": str(cfg["history"]),
            "doc": str(cfg["doc"]),
        }, wall
    return {
        "status": "failed",
        "ok": False,
        "exit_code": rc,
        "wall_s": wall,
        "error": first_err_line(err, out),
    }, wall


def run_pipeline(cfg: dict) -> tuple[dict, int]:
    """Execute the Data Flywheel pipeline and write flywheel_summary.json."""
    total_started = time.perf_counter()
    out_dir = cfg["out_dir"]
    summary_path = (out_dir / "flywheel_summary.json").resolve()
    arena_json = (out_dir / "arena.json").resolve()
    profile_json = (out_dir / "profile.json").resolve()
    hygiene_json = (out_dir / "hygiene.json").resolve()
    diff_json = (out_dir / "bench_diff.json").resolve()
    budget_json = (out_dir / "budget_check.json").resolve()
    olean_suite_json = (out_dir / "olean_suite.json").resolve()
    olean_vs_leck_json = (out_dir / "olean_vs_leck.json").resolve()
    olean_vs_leck_md = (out_dir / "olean_vs_leck.md").resolve()
    leaderboard_json = (out_dir / "leaderboard.json").resolve()
    leaderboard_md = (out_dir / "leaderboard.md").resolve()
    release_card_md = (out_dir / "release_card.md").resolve()

    paths: dict[str, str | None] = {
        "out_dir": str(out_dir),
        "summary": str(summary_path),
        "hygiene": None,
        "arena": None,
        "profile": None,
        "bench_diff": None,
        "budget_check": None,
        "olean_suite": None,
        "olean_vs_leck": None,
        "olean_vs_leck_md": None,
        "leaderboard": None,
        "leaderboard_md": None,
        "release_card": None,
        "dashboard": None,
        "history": None,
        "doc": None,
    }
    stages: dict[str, dict] = {}
    timings: dict[str, float] = {}
    ok = True
    schema_error = False

    # Stage 1: Hygiene gate
    stages["hygiene"], timings["hygiene_s"], paths["hygiene"], hygiene_err = stage_hygiene(cfg, hygiene_json)
    if stages["hygiene"]["status"] == "failed":
        ok = False
        schema_error = schema_error or hygiene_err
        mark_remaining_skipped(stages, timings, 1, "aborted after hygiene gate failure")

    # Stage 2: Arena Soundness Gate
    if "arena" not in stages:
        stages["arena"], timings["arena_s"], paths["arena"] = stage_arena(cfg, arena_json)
        if stages["arena"]["status"] == "failed":
            ok = False
            mark_remaining_skipped(stages, timings, 2, "aborted after arena soundness gate failure")

    # Stage 3: Latency Profiling
    profile_abort = False
    if "profile" not in stages:
        stages["profile"], timings["profile_s"], paths["profile"], prof_err, profile_abort = stage_profile(
            cfg, profile_json
        )
        if stages["profile"]["status"] == "failed":
            ok = False
            schema_error = schema_error or prof_err
            if profile_abort:
                mark_remaining_skipped(stages, timings, 3, "aborted after profiling gate failure")

    # Stage 4a: Optional Baseline Diff
    if "bench_diff" not in stages:
        if cfg["baseline_arena"] is None:
            stages["bench_diff"], timings["bench_diff_s"] = skipped_stage("--baseline-arena not provided")
        else:
            cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "bench_diff.py"),
                str(cfg["baseline_arena"]),
                str(arena_json),
                "--json",
            ]
            stages["bench_diff"], timings["bench_diff_s"], paths["bench_diff"], diff_err = stage_json_gate(
                cmd, diff_json, lambda _d: True, ("verdict", "comparable", "speedup")
            )
            if stages["bench_diff"]["status"] == "failed":
                ok = False
                schema_error = schema_error or diff_err

    # Stage 4b: Optional Budget Gate
    if "budget_check" not in stages:
        if cfg["budget"] is None:
            stages["budget_check"], timings["budget_check_s"] = skipped_stage("--budget not provided")
        else:
            cmd = [
                sys.executable,
                str(SCRIPTS_DIR / "check_perf_budget.py"),
                str(profile_json),
                str(cfg["budget"]),
                "--json",
            ]
            stages["budget_check"], timings["budget_check_s"], paths["budget_check"], bud_err = stage_json_gate(
                cmd, budget_json, lambda d: d.get("ok") is True, ("violations",)
            )
            if stages["budget_check"]["status"] == "failed":
                ok = False
                schema_error = schema_error or bud_err

    # Stage 5a: Optional .olean Suite Benchmark
    if "olean_suite" not in stages:
        stages["olean_suite"], timings["olean_suite_s"], paths["olean_suite"], olean_err = stage_olean_suite(
            cfg, olean_suite_json
        )
        if stages["olean_suite"]["status"] == "failed":
            ok = False
            schema_error = schema_error or olean_err

    # Stage 5b: Optional .olean vs leck PK
    if "olean_vs_leck" not in stages:
        (
            stages["olean_vs_leck"],
            timings["olean_vs_leck_s"],
            paths["olean_vs_leck"],
            paths["olean_vs_leck_md"],
            pk_err,
        ) = stage_olean_vs_leck(
            cfg, olean_suite_json, olean_vs_leck_json, olean_vs_leck_md, stages["olean_suite"]["status"]
        )
        if stages["olean_vs_leck"]["status"] == "failed":
            ok = False
            schema_error = schema_error or pk_err

    # Stage 6: Optional Arena Leaderboard PK
    if "leaderboard" not in stages:
        (
            stages["leaderboard"],
            timings["leaderboard_s"],
            paths["leaderboard"],
            paths["leaderboard_md"],
            lb_err,
        ) = stage_leaderboard(cfg, profile_json, leaderboard_json, leaderboard_md, paths["profile"])
        if stages["leaderboard"]["status"] == "failed":
            ok = False
            schema_error = schema_error or lb_err

    # Stage 7: Release Card
    if "release_card" not in stages and not profile_abort:
        stages["release_card"], timings["release_card_s"], paths["release_card"], card_err = stage_release_card(
            cfg, arena_json, profile_json, release_card_md
        )
        if stages["release_card"]["status"] == "failed":
            ok = False
            schema_error = schema_error or card_err

    # Stage 8: Optional Full Dashboard
    if "dashboard" not in stages:
        stages["dashboard"], timings["dashboard_s"], paths["dashboard"], dash_err = stage_dashboard(
            cfg, arena_json, profile_json, olean_vs_leck_json, leaderboard_json, paths
        )
        if stages["dashboard"]["status"] == "failed":
            ok = False
            schema_error = schema_error or dash_err

    # Stage 9: Optional History Append
    if "history" not in stages:
        stages["history"], timings["history_s"] = stage_history(cfg, arena_json, profile_json, ok)
        if stages["history"]["status"] == "passed":
            paths["history"] = str(cfg["history"])
            paths["doc"] = str(cfg["doc"])
        elif stages["history"]["status"] == "failed":
            ok = False

    total_wall = round(time.perf_counter() - total_started, 4)
    timings["total_wall_s"] = total_wall
    exit_code = 2 if schema_error else (0 if ok else 1)
    failed_stages = [name for name in STAGE_ORDER if stages.get(name, {}).get("status") == "failed"]

    summary = {
        "ok": ok,
        "exit_code": exit_code,
        "label": cfg["label"],
        "commit": cfg["commit"],
        "bin": cfg["bin"],
        "tests": str(cfg["tests"]),
        "out_dir": str(out_dir),
        "jobs": cfg["jobs"],
        "timeout_s": cfg["timeout"],
        "quick": cfg["quick"],
        "total_wall_s": total_wall,
        "failed_stages": failed_stages,
        "paths": paths,
        "timings": timings,
        "stages": stages,
    }
    write_json(summary_path, summary)
    return summary, exit_code


def render_text(summary: dict) -> str:
    """Render a concise human-readable flywheel summary."""
    verdict = "PASS" if summary["ok"] else "FAIL"
    lines = [
        f"=== Data Flywheel Run: {verdict} (exit {summary['exit_code']}, {summary['total_wall_s']:.3f}s) ===",
        f"out_dir: {summary['out_dir']}",
    ]
    for name in STAGE_ORDER:
        st = summary["stages"].get(name, {})
        status = st.get("status", "unknown").upper()
        wall = summary["timings"].get(f"{name}_s", 0.0)
        extra = ""
        if st.get("reason"):
            extra = f" ({st['reason']})"
        elif st.get("error"):
            extra = f" ({st['error']})"
        lines.append(f"- {name}: {status} [{wall:.3f}s]{extra}")
    lines.append(f"summary: {summary['paths']['summary']}")
    for key in ("release_card", "olean_suite", "olean_vs_leck_md", "leaderboard_md", "dashboard"):
        if summary["paths"].get(key):
            lines.append(f"{key}: {summary['paths'][key]}")
    return "\n".join(lines)


def self_test() -> None:
    """Exercise passing, budget-gated, unsound hard-fail, and invalid-arg flows."""
    script_path = Path(__file__).resolve()

    def invoke(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(script_path), *argv],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    mock_source = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "a = sys.argv[1:]\n"
        "if a and a[0] == '--olean':\n"
        "    mod = a[a.index('--olean') + 1]\n"
        "    lean_dir = Path(a[a.index('--lean-path') + 1]).resolve()\n"
        "    threads = int(a[a.index('--threads') + 1])\n"
        "    if (lean_dir / f'{mod}.fail').is_file():\n"
        "        print(f'failed module {mod}', file=sys.stderr)\n"
        "        raise SystemExit(1)\n"
        "    rec = {\n"
        "        'module': mod,\n"
        "        'constants': 1000 + threads,\n"
        "        'wall_s': 0.05,\n"
        "        'check_s': 0.02,\n"
        "        'load_s': 0.01,\n"
        "        'peak_rss_mib': 12.5,\n"
        "        'ok': True,\n"
        "    }\n"
        "    print(json.dumps({'kernel': 'sieve', 'runs': [rec]}))\n"
        "    raise SystemExit(0)\n"
        "code = int(Path(a[0]).resolve().read_text(encoding='utf-8').strip())\n"
        "raise SystemExit(code)\n"
    )

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        mock_py = root / "mock_checker.py"
        write_text_file(mock_py, mock_source)

        if os.name == "nt":
            launcher = root / "mock_checker.cmd"
            write_text_file(launcher, f'@"{sys.executable}" "{mock_py}" %*\n')
        else:
            launcher = root / "mock_checker.sh"
            write_text_file(launcher, f'#!/bin/sh\nexec "{sys.executable}" "{mock_py}" "$@"\n')
            launcher.chmod(0o755)

        tests_dir = root / "tests"
        (tests_dir / "bad").mkdir(parents=True)
        (tests_dir / "good").mkdir(parents=True)
        bad_case = tests_dir / "bad" / "b1.ndjson"
        good_case = tests_dir / "good" / "g1.ndjson"
        write_text_file(bad_case, "1\n")
        write_text_file(good_case, "0\n")

        # 1. Passing run -> exit 0
        out_pass = root / "out_pass"
        res_pass = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_pass),
            "--label", "SelfTest-Pass",
            "--commit", "abc1234",
            "--jobs", "2",
            "--timeout", "10",
            "--quick",
            "--skip-hygiene",
            "--json",
        )
        assert res_pass.returncode == 0, res_pass.stderr
        pass_summary = json.loads(res_pass.stdout)
        assert pass_summary["ok"] is True
        assert pass_summary["stages"]["hygiene"]["status"] == "skipped"
        assert pass_summary["stages"]["arena"]["status"] == "passed"
        assert pass_summary["stages"]["arena"]["unsound"] == []
        assert pass_summary["stages"]["profile"]["status"] == "passed"
        assert pass_summary["stages"]["olean_suite"]["status"] == "skipped"
        assert pass_summary["stages"]["olean_vs_leck"]["status"] == "skipped"
        assert pass_summary["stages"]["leaderboard"]["status"] == "skipped"
        assert pass_summary["stages"]["release_card"]["status"] == "passed"
        assert pass_summary["stages"]["dashboard"]["status"] == "skipped"
        for name in ("arena.json", "profile.json", "release_card.md", "flywheel_summary.json"):
            assert (out_pass / name).is_file(), f"missing {name}"
        card_text = (out_pass / "release_card.md").resolve().read_text(encoding="utf-8")
        assert "SelfTest-Pass" in card_text and "abc1234" in card_text and "all green" in card_text

        # 2. Optional diff + budget passing and failing runs
        ok_budget = root / "budget_ok.json"
        write_json(ok_budget, {"max_total_wall_s": 60.0})
        out_gate = root / "out_gate"
        res_gate = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_gate),
            "--jobs", "2",
            "--timeout", "10",
            "--baseline-arena", str(out_pass / "arena.json"),
            "--budget", str(ok_budget),
            "--skip-hygiene",
            "--json",
        )
        assert res_gate.returncode == 0, res_gate.stderr
        gate_summary = json.loads(res_gate.stdout)
        assert gate_summary["ok"] is True
        assert gate_summary["stages"]["bench_diff"]["status"] == "passed"
        assert gate_summary["stages"]["budget_check"]["status"] == "passed"
        assert (out_gate / "bench_diff.json").is_file() and (out_gate / "budget_check.json").is_file()

        tight_budget = root / "budget_tight.json"
        write_json(tight_budget, {"max_case_ms": 0.0001})
        out_budget_fail = root / "out_budget_fail"
        res_bfail = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_budget_fail),
            "--jobs", "2",
            "--timeout", "10",
            "--budget", str(tight_budget),
            "--skip-hygiene",
            "--json",
        )
        assert res_bfail.returncode == 1
        bfail_summary = json.loads(res_bfail.stdout)
        assert bfail_summary["ok"] is False
        assert bfail_summary["stages"]["budget_check"]["status"] == "failed"

        # 2b. Optional olean-suite + leck PK + leaderboard + dashboard (E2E v2 stages)
        lean_dir = root / "lean_lib"
        lean_dir.mkdir()
        leck_baseline = root / "leck_baseline.json"
        write_json(
            leck_baseline,
            {
                "kernel": "leanchecker",
                "runs": [
                    {"module": "ModA", "constants": 1004, "wall_s": 0.25, "peak_rss_mib": 50.0, "ok": True},
                    {"module": "ModB", "constants": 1004, "wall_s": 0.50, "peak_rss_mib": 75.0, "ok": True},
                ],
            },
        )
        lb_ref = root / "leaderboard_ref.json"
        write_json(
            lb_ref,
            {
                "checkers": ["official", "alien"],
                "cases": {
                    "bad/b1.ndjson": {"official": 0.2, "alien": 0.1},
                    "good/g1.ndjson": {"official": 0.3, "alien": 0.2},
                },
            },
        )
        out_v2 = root / "out_v2"
        dash_out = root / "dash_dir" / "demo2_dashboard.md"
        res_v2 = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_v2),
            "--label", "SelfTest-V2",
            "--commit", "def5678",
            "--jobs", "2",
            "--timeout", "10",
            "--olean-suite-modules", "ModA,ModB",
            "--lean-path", str(lean_dir),
            "--olean-threads", "4",
            "--leck-baseline", str(leck_baseline),
            "--leaderboard-ref", str(lb_ref),
            "--dashboard-out", str(dash_out),
            "--skip-hygiene",
            "--json",
        )
        assert res_v2.returncode == 0, res_v2.stderr
        v2_summary = json.loads(res_v2.stdout)
        assert v2_summary["ok"] is True
        for st_name in ("olean_suite", "olean_vs_leck", "leaderboard", "release_card", "dashboard"):
            assert v2_summary["stages"][st_name]["status"] == "passed", (st_name, v2_summary["stages"][st_name])
        assert v2_summary["stages"]["olean_suite"]["threads"] == [4]
        for fname in (
            "olean_suite.json",
            "olean_vs_leck.json",
            "olean_vs_leck.md",
            "leaderboard.json",
            "leaderboard.md",
        ):
            assert (out_v2 / fname).is_file(), f"missing {fname}"
        assert dash_out.is_file()
        assert v2_summary["paths"]["dashboard"] == str(dash_out.resolve())
        assert v2_summary["paths"]["olean_suite"] == str((out_v2 / "olean_suite.json").resolve())
        assert v2_summary["paths"]["olean_vs_leck"] == str((out_v2 / "olean_vs_leck.json").resolve())
        assert v2_summary["paths"]["olean_vs_leck_md"] == str((out_v2 / "olean_vs_leck.md").resolve())
        assert v2_summary["paths"]["leaderboard"] == str((out_v2 / "leaderboard.json").resolve())
        assert v2_summary["paths"]["leaderboard_md"] == str((out_v2 / "leaderboard.md").resolve())
        pk_md_text = (out_v2 / "olean_vs_leck.md").resolve().read_text(encoding="utf-8")
        assert "ModA" in pk_md_text and "ModB" in pk_md_text and "**TOTAL**" in pk_md_text
        lb_md_text = (out_v2 / "leaderboard.md").resolve().read_text(encoding="utf-8")
        assert "Lean Kernel Arena PK Leaderboard" in lb_md_text and "official" in lb_md_text
        dash_text = dash_out.resolve().read_text(encoding="utf-8")
        for needle in ("SelfTest-V2", "def5678", "RELEASE READY", "全球检查器对照榜", "vs 官方 leck 核验对比"):
            assert needle in dash_text, f"missing {needle!r} in dashboard"

        # 2b-bis. Partial v2 run without --json (exercises default --olean-threads=8, skipped PK/LB, render_text)
        out_partial = root / "out_partial"
        dash_partial = root / "dash_partial.md"
        res_partial = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_partial),
            "--jobs", "2",
            "--timeout", "10",
            "--olean-suite-modules", "ModA",
            "--lean-path", str(lean_dir),
            "--dashboard-out", str(dash_partial),
            "--skip-hygiene",
        )
        assert res_partial.returncode == 0, res_partial.stderr
        for token in (
            "- olean_suite: PASSED",
            "- olean_vs_leck: SKIPPED",
            "- leaderboard: SKIPPED",
            "- dashboard: PASSED",
            f"dashboard: {dash_partial.resolve()}",
        ):
            assert token in res_partial.stdout, f"missing {token!r} in text summary"
        partial_summary = read_json(out_partial / "flywheel_summary.json")
        assert partial_summary["stages"]["olean_suite"]["threads"] == [8]
        assert partial_summary["stages"]["olean_vs_leck"]["status"] == "skipped"
        assert partial_summary["stages"]["leaderboard"]["status"] == "skipped"
        dash_partial_text = dash_partial.resolve().read_text(encoding="utf-8")
        assert "Arena 238" in dash_partial_text and "RELEASE READY" in dash_partial_text
        assert "全球检查器对照榜" not in dash_partial_text and "vs 官方 leck 核验对比" not in dash_partial_text

        # 2c. Olean-suite failure skips olean_vs_leck cleanly while still writing dashboard
        write_text_file(lean_dir / "ModB.fail", "1\n")
        out_ol_fail = root / "out_ol_fail"
        dash_fail = root / "dash_ol_fail.md"
        res_ol_fail = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_ol_fail),
            "--jobs", "2",
            "--timeout", "10",
            "--olean-suite-modules", "ModA,ModB",
            "--lean-path", str(lean_dir),
            "--leck-baseline", str(leck_baseline),
            "--dashboard-out", str(dash_fail),
            "--skip-hygiene",
            "--json",
        )
        assert res_ol_fail.returncode == 1, res_ol_fail.stderr
        ol_fail_summary = json.loads(res_ol_fail.stdout)
        assert ol_fail_summary["ok"] is False
        assert ol_fail_summary["stages"]["olean_suite"]["status"] == "failed"
        assert ol_fail_summary["stages"]["olean_vs_leck"]["status"] == "skipped"
        assert ol_fail_summary["stages"]["dashboard"]["status"] == "passed"
        assert dash_fail.is_file()
        assert not (out_ol_fail / "olean_vs_leck.json").exists()
        (lean_dir / "ModB.fail").unlink()

        # 2d. --leck-baseline alone skips cleanly; mismatched --leaderboard-ref exits 2
        disjoint_lb_ref = root / "disjoint_lb_ref.json"
        write_json(disjoint_lb_ref, {"checkers": ["official"], "cases": {"good/other.ndjson": {"official": 0.1}}})
        out_disjoint = root / "out_disjoint"
        res_disjoint = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_disjoint),
            "--jobs", "2",
            "--timeout", "10",
            "--leck-baseline", str(leck_baseline),
            "--leaderboard-ref", str(disjoint_lb_ref),
            "--skip-hygiene",
            "--json",
        )
        assert res_disjoint.returncode == 2, f"expected exit 2 for disjoint leaderboard ref, got {res_disjoint.returncode}"
        disjoint_summary = json.loads(res_disjoint.stdout)
        assert disjoint_summary["stages"]["olean_suite"]["status"] == "skipped"
        assert disjoint_summary["stages"]["olean_vs_leck"]["status"] == "skipped"
        assert disjoint_summary["stages"]["leaderboard"]["status"] == "failed"

        # 3. Unsound false-accept run -> HARD FAIL exit 1 (also skips v2 stages)
        write_text_file(bad_case, "0\n")
        out_unsound = root / "out_unsound"
        dash_unsound = root / "dash_unsound.md"
        res_unsound = invoke(
            "--bin", str(launcher),
            "--tests", str(tests_dir),
            "--out-dir", str(out_unsound),
            "--jobs", "2",
            "--timeout", "10",
            "--olean-suite-modules", "ModA",
            "--lean-path", str(lean_dir),
            "--leck-baseline", str(leck_baseline),
            "--leaderboard-ref", str(lb_ref),
            "--dashboard-out", str(dash_unsound),
            "--skip-hygiene",
            "--json",
        )
        assert res_unsound.returncode == 1
        unsound_summary = json.loads(res_unsound.stdout)
        assert unsound_summary["ok"] is False
        assert unsound_summary["stages"]["arena"]["status"] == "failed"
        assert len(unsound_summary["stages"]["arena"]["unsound"]) == 1
        assert unsound_summary["stages"]["profile"]["status"] == "skipped"
        assert unsound_summary["stages"]["olean_suite"]["status"] == "skipped"
        assert unsound_summary["stages"]["olean_vs_leck"]["status"] == "skipped"
        assert unsound_summary["stages"]["leaderboard"]["status"] == "skipped"
        assert unsound_summary["stages"]["release_card"]["status"] == "skipped"
        assert unsound_summary["stages"]["dashboard"]["status"] == "skipped"
        assert not (out_unsound / "profile.json").exists()
        assert not (out_unsound / "olean_suite.json").exists()
        assert not (out_unsound / "leaderboard.json").exists()
        assert not (out_unsound / "release_card.md").exists()
        assert not dash_unsound.exists()
        assert (out_unsound / "flywheel_summary.json").is_file()

        # 4. Invalid args -> exit 2
        empty_tests = root / "empty_tests"
        empty_tests.mkdir()
        not_a_dir = root / "existing_file"
        write_text_file(not_a_dir, "x")
        bad_json = root / "bad.json"
        write_text_file(bad_json, "{")

        base = ("--bin", str(launcher), "--tests", str(tests_dir), "--out-dir", str(root / "out_unused"))
        invalid_cases = [
            (),
            ("--bin", str(launcher)),
            (*base[:4], "--out-dir", str(root / ".." / "escape")),
            (*base[:4], "--out-dir", "../escape"),
            (*base[:4], "--out-dir", str(not_a_dir)),
            ("--bin", str(root / "no_such_bin"), *base[2:]),
            ("--bin", str(launcher), "--tests", str(root / "missing_tests"), *base[4:]),
            ("--bin", str(launcher), "--tests", str(empty_tests), *base[4:]),
            (*base, "--jobs", "0"),
            (*base, "--timeout", "0"),
            (*base, "--timeout", "-1"),
            (*base, "--timeout", "nan"),
            (*base, "--timeout", "inf"),
            (*base, "--label", " "),
            (*base, "--commit", ""),
            (*base, "--history", str(root / "h.jsonl")),
            (*base, "--doc", str(root / "d.md")),
            (*base, "--history", "../h.jsonl", "--doc", str(root / "d.md")),
            (*base, "--baseline-arena", str(bad_json)),
            (*base, "--budget", str(bad_json)),
            (*base, "--olean-suite-modules", "ModA"),
            (*base, "--lean-path", str(lean_dir)),
            (*base, "--olean-suite-modules", "", "--lean-path", str(lean_dir)),
            (*base, "--olean-suite-modules", "ModA,ModA", "--lean-path", str(lean_dir)),
            (*base, "--olean-suite-modules", "Mod A", "--lean-path", str(lean_dir)),
            (*base, "--olean-suite-modules", "ModA", "--lean-path", str(root / "missing_lean")),
            (*base, "--olean-threads", "0"),
            (*base, "--olean-threads", "-1"),
            (*base, "--leck-baseline", str(bad_json)),
            (*base, "--leck-baseline", str(root / "missing_leck.json")),
            (*base, "--leaderboard-ref", str(bad_json)),
            (*base, "--leaderboard-ref", str(root / "missing_lb.json")),
            (*base, "--dashboard-out", "../escape.md"),
            (*base, "--dashboard-out", str(lean_dir)),
            (*base, "--dashboard-out", " "),
        ]
        for argv in invalid_cases:
            res = invoke(*argv)
            assert res.returncode == 2, f"expected exit 2 for {argv}, got {res.returncode}: {res.stderr}"

    print("self-test passed")


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", help="path to checker executable")
    parser.add_argument("--tests", type=Path, help="directory containing bad/ and good/ .ndjson tests")
    parser.add_argument("--out-dir", type=Path, help="output directory (must not contain '..')")
    parser.add_argument("--label", help="milestone label / release card title")
    parser.add_argument("--commit", help="commit SHA recorded in release card and summary")
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4), help="parallel worker count")
    parser.add_argument("--timeout", type=float, default=30.0, help="per-case timeout in seconds")
    parser.add_argument("--quick", action="store_true", help="pass --quick to run_arena_bench.py")
    parser.add_argument("--baseline-arena", type=Path, help="baseline run_arena_bench.py JSON for bench_diff.py")
    parser.add_argument("--budget", type=Path, help="performance budget JSON for check_perf_budget.py")
    parser.add_argument(
        "--olean-suite-modules",
        help="comma-separated Lean modules for bench_olean_suite.py (paired with --lean-path)",
    )
    parser.add_argument(
        "--lean-path",
        type=Path,
        help="directory holding .olean files for bench_olean_suite.py (paired with --olean-suite-modules)",
    )
    parser.add_argument(
        "--olean-threads",
        type=int,
        default=8,
        help="thread count for bench_olean_suite.py (default: 8)",
    )
    parser.add_argument(
        "--leck-baseline",
        type=Path,
        help="official leck baseline JSON for render_olean_vs_leck.py PK comparison",
    )
    parser.add_argument(
        "--leaderboard-ref",
        type=Path,
        help="Arena reference JSON for compare_arena_leaderboard.py",
    )
    parser.add_argument(
        "--dashboard-out",
        type=Path,
        help="output Markdown path for render_demo2_dashboard.py (must not contain '..')",
    )
    parser.add_argument("--history", type=Path, help="history JSONL path (must be paired with --doc)")
    parser.add_argument("--doc", type=Path, help="history Markdown ledger path (must be paired with --history)")
    parser.add_argument("--skip-hygiene", action="store_true", help="skip Stage 1 audit_repo_hygiene.py")
    parser.add_argument("--json", action="store_true", help="print flywheel_summary JSON to stdout")
    parser.add_argument("--self-test", action="store_true", help="run isolated end-to-end self-tests")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    cfg = validate_args(parser, args)
    summary, exit_code = run_pipeline(cfg)
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(render_text(summary))
    return exit_code


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
