#!/usr/bin/env python3
"""Batch-verify Goldbach .kproof bundles with fast-lean-kernel and summarize timings/RSS."""

import argparse, json, math, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory


def _md_cell(val: object) -> str:
    return str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")

def _fmt_num(val: float | int | None, digits: int = 2) -> str:
    return "-" if val is None else (str(val) if isinstance(val, int) else f"{val:.{digits}f}")

def collect_kproofs(inputs: list[Path]) -> list[Path]:
    """Resolve inputs, recursively collect *.kproof in directories, sort and deduplicate."""
    unique: dict[str, Path] = {}
    for raw in inputs:
        rp = Path(raw).resolve()
        if not rp.exists():
            raise FileNotFoundError(f"path not found: {rp}")
        if rp.is_dir():
            for child in rp.rglob("*.kproof"):
                if child.is_file():
                    rc = child.resolve()
                    unique[str(rc)] = rc
        elif rp.is_file():
            unique[str(rp)] = rp
        else:
            raise FileNotFoundError(f"not a file or directory: {rp}")
    return [unique[k] for k in sorted(unique)]

def _parse_run(stdout: str, returncode: int) -> tuple[dict | None, str | None]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return None, f"empty stdout (exit={returncode})"
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg}"
    if isinstance(payload, dict) and "runs" in payload:
        runs = payload.get("runs")
        if isinstance(runs, list) and runs and isinstance(runs[0], dict):
            return runs[0], None
        return None, "invalid JSON: expected non-empty runs[0] object"
    return (payload, None) if isinstance(payload, dict) else (None, "invalid JSON: expected object")

def run_one(bin_path: Path, kproof_path: Path, args: argparse.Namespace) -> dict:
    """Invoke checker on one .kproof file and extract outcome/timing/RSS metrics."""
    rp = kproof_path.resolve()
    argv = [str(bin_path)]
    for flag, vals in (("--olean", args.olean), ("--lean-path", args.lean_path), ("--allowed-axioms", args.allowed_axioms)):
        for val in vals:
            argv.extend([flag, val])
    argv.extend(["-j", str(args.threads), "--kproof", str(rp), "--json"])
    rec = {"path": str(rp), "bytes": rp.stat().st_size, "status": "ERROR", "outcome": None, "exit_code": None,
           "decls": None, "kproof_parse_ms": None, "elapsed_ms": None, "wall_ms": 0.0, "peak_rss_mib": None, "error": None}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(argv, shell=False, capture_output=True, text=True, errors="replace", timeout=args.timeout)
    except subprocess.TimeoutExpired:
        rec.update(wall_ms=round((time.monotonic() - t0) * 1000.0, 3), status="TIMEOUT", error=f"timeout after {args.timeout:g}s")
        return rec
    except OSError as exc:
        rec.update(wall_ms=round((time.monotonic() - t0) * 1000.0, 3), error=str(exc))
        return rec
    rec.update(wall_ms=round((time.monotonic() - t0) * 1000.0, 3), exit_code=proc.returncode)
    run, parse_err = _parse_run(proc.stdout, proc.returncode)
    if parse_err is not None or run is None:
        rec.update(status="PARSE_ERR", error=parse_err)
        return rec
    outcome = run.get("outcome") or {0: "accepted", 1: "rejected", 2: "declined"}.get(run.get("exit_code", proc.returncode))
    rec.update(
        outcome=outcome, exit_code=run.get("exit_code", proc.returncode), decls=run.get("decls"),
        kproof_parse_ms=run.get("kproof_parse_ms"), elapsed_ms=run.get("elapsed_ms"),
        peak_rss_mib=run.get("peak_rss_mib"), error=run.get("error"),
        status={"accepted": "ACCEPTED", "rejected": "REJECTED", "declined": "DECLINED"}.get(outcome, "ERROR"),
    )
    return rec

def summarize(records: list[dict], bin_path: Path, args: argparse.Namespace) -> dict:
    accepted = sum(1 for r in records if r["status"] == "ACCEPTED")
    rejected = sum(1 for r in records if r["status"] == "REJECTED")
    declined = sum(1 for r in records if r["status"] == "DECLINED")
    rss_vals = [r["peak_rss_mib"] for r in records if isinstance(r["peak_rss_mib"], (int, float))]
    return {
        "bin": str(bin_path), "threads": args.threads, "timeout_s": args.timeout,
        "summary": {
            "total": len(records), "accepted": accepted, "rejected": rejected, "declined": declined,
            "errors": len(records) - accepted - rejected - declined,
            "total_bytes": sum(r["bytes"] for r in records),
            "total_decls": sum(r["decls"] for r in records if isinstance(r["decls"], int)),
            "total_wall_ms": round(sum(r["wall_ms"] for r in records), 3),
            "max_rss_mib": round(max(rss_vals), 3) if rss_vals else None,
        },
        "results": records,
    }

def format_markdown(report: dict) -> str:
    s = report["summary"]
    lines = ["| File | Status | Bytes | Decls | Parse ms | Elapsed ms | Wall ms | RSS MiB | Error |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in report["results"]:
        lines.append(
            f"| {_md_cell(Path(r['path']).name)} | {_md_cell(r['status'])} | {r['bytes']} | {_fmt_num(r['decls'], 0)} | "
            f"{_fmt_num(r['kproof_parse_ms'])} | {_fmt_num(r['elapsed_ms'])} | {_fmt_num(r['wall_ms'])} | "
            f"{_fmt_num(r['peak_rss_mib'])} | {_md_cell(r['error'] or '-')} |"
        )
    lines.append(f"\nSummary: total={s['total']}, accepted={s['accepted']}, rejected={s['rejected']}, declined={s['declined']}, "
                 f"errors={s['errors']}, total_bytes={s['total_bytes']}, total_decls={s['total_decls']}, "
                 f"total_wall_ms={s['total_wall_ms']:.3f}, max_rss_mib={_fmt_num(s['max_rss_mib'])}")
    return "\n".join(lines)

def self_test() -> None:
    if __package__:
        from .run_scripts_selftest import write_mock_checker
    else:
        from run_scripts_selftest import write_mock_checker

    script = str(Path(__file__).resolve())
    mock_src = (
        "import json, sys, time\nfrom pathlib import Path\n"
        "kp = Path(sys.argv[sys.argv.index('--kproof') + 1]).name\n"
        "if kp == 'timeout.kproof': time.sleep(2.0)\n"
        "elif kp == 'badjson.kproof': print('not-json'); sys.exit(0)\n"
        "elif kp == 'reject.kproof':\n"
        "    print(json.dumps({'runs': [{'outcome': 'rejected', 'exit_code': 1, 'decls': 50, 'kproof_parse_ms': 0.8, "
        "'elapsed_ms': 5.0, 'peak_rss_mib': 18.0, 'error': 'bad|proof'}]})); sys.exit(1)\n"
        "else:\n"
        "    assert '-j' in sys.argv and '--json' in sys.argv\n"
        "    if '--olean' in sys.argv: assert 'Goldbach' in sys.argv and '--lean-path' in sys.argv and '--allowed-axioms' in sys.argv\n"
        "    print(json.dumps({'runs': [{'outcome': 'accepted', 'exit_code': 0, 'decls': 100, 'kproof_parse_ms': 1.25, "
        "'elapsed_ms': 12.5, 'peak_rss_mib': 24.5}]}))\n"
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve(); sub = root / "sub"; sub.mkdir()
        checker = write_mock_checker(root, "mock_checker", mock_src)
        kp_pass = root / "pass.kproof"; kp_pass.resolve().write_bytes(b"KPRF\x01\x01")
        for name in ("reject.kproof", "timeout.kproof", "badjson.kproof"):
            (sub / name).resolve().write_bytes(b"KPRF\x01\x02")
        out_json = root / "out" / "report.json"

        def run_cli(*extra: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, script, "--bin", str(checker), *extra], shell=False, capture_output=True, text=True)

        r_pass = run_cli("--olean", "Goldbach", "--lean-path", str(root), "--allowed-axioms", "propext", "--threads", "2", "--strict", "--json", str(kp_pass))
        assert r_pass.returncode == 0 and json.loads(r_pass.stdout)["summary"]["accepted"] == 1, r_pass.stderr
        r_mix = run_cli("--timeout", "0.25", "--json", "-o", str(out_json), str(root), str(kp_pass))
        assert r_mix.returncode == 0, r_mix.stderr
        d_mix = json.loads(out_json.resolve().read_text(encoding="utf-8"))
        assert d_mix["summary"]["total"] == 4 and d_mix["summary"]["accepted"] == 1 and d_mix["summary"]["rejected"] == 1 and d_mix["summary"]["errors"] == 2
        statuses = {Path(r["path"]).name: r["status"] for r in d_mix["results"]}
        assert statuses["timeout.kproof"] == "TIMEOUT" and statuses["badjson.kproof"] == "PARSE_ERR"
        r_strict = run_cli("--timeout", "0.25", "--strict", str(sub))
        assert r_strict.returncode == 1 and "| File |" in r_strict.stdout and "bad\\|proof" in r_strict.stdout
        assert run_cli(str(root / "missing.kproof")).returncode == 2
    print("Self-test passed")

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path, help=".kproof files or directories")
    ap.add_argument("--bin", type=Path, metavar="FILE", help="checker binary path")
    ap.add_argument("--olean", action="append", default=[], metavar="MOD", help="olean module to pass")
    ap.add_argument("--lean-path", action="append", default=[], metavar="DIR", help="lean search path")
    ap.add_argument("--allowed-axioms", action="append", default=[], metavar="LIST", help="axiom whitelist")
    ap.add_argument("--threads", type=int, default=4, help="worker threads (default: 4)")
    ap.add_argument("--timeout", type=float, default=60.0, help="per-file timeout seconds (default: 60.0)")
    ap.add_argument("--json", action="store_true", help="output JSON report")
    ap.add_argument("-o", "--out", type=Path, metavar="FILE", help="write output to FILE")
    ap.add_argument("--strict", action="store_true", help="exit 1 if accepted != total or total == 0")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args()
    if args.self_test:
        self_test(); return 0
    if not args.bin or not args.paths:
        ap.error("--bin and at least one path are required unless --self-test is set")
    if args.threads < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--threads must be >= 0 and --timeout must be a finite number > 0")
    bin_path = args.bin.resolve()
    if not bin_path.is_file():
        ap.error(f"--bin file not found: {bin_path}")
    try:
        files = collect_kproofs(args.paths)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr); return 2
    report = summarize([run_one(bin_path, p, args) for p in files], bin_path, args)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_markdown(report)
    if args.out:
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    s = report["summary"]
    return 1 if args.strict and (s["total"] == 0 or s["accepted"] != s["total"]) else 0

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
