#!/usr/bin/env python3
"""Probe .olean/.olean.private module closures with RLIMIT_AS memory limits."""

import argparse, contextlib, io, json, math, os, shutil, signal, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
try: import resource
except ImportError: resource = None

DEFAULT_MODULES = "Init.Prelude,Init.Core,Init.Data.Nat.Basic,Init.Data.Char.Basic"
STATUS_FATAL_APP_EXIT = 0x40000015  # Windows ntstatus.h
STUB_CODE = """import json, os, signal, sys, time
mod = sys.argv[sys.argv.index("--olean") + 1]
if mod == "Init.PassWrap":
    print(json.dumps({"kernel": "sieve", "runs": [{"decls": 120, "modules_loaded": 3, "peak_rss_mib": 42.5, "wall_s": 0.12}]}))
elif mod == "Init.PassFlat":
    print("debug line\\n" + json.dumps({"decls": 55, "modules_loaded": 2, "peak_rss_mib": 18.0, "wall_s": 0.05}))
elif mod == "Init.Reject": sys.exit(1)
elif mod == "Init.Declined": sys.exit(2)
elif mod == "Init.SigAbrt":
    try:
        import ctypes as _ct; _ct.CDLL(None).prctl(4, 0, 0, 0, 0)
    except Exception: pass
    try:
        import resource as _r; _r.setrlimit(_r.RLIMIT_CORE, (0, 0))
    except Exception: pass
    # On Windows os.kill uses its argument as the process exit code.
    os.kill(os.getpid(), 0x40000015 if os.name == "nt" else signal.SIGABRT)
elif mod == "Init.AllocErr": print("fatal: memory allocation of 8589934592 bytes failed", file=sys.stderr); sys.exit(101)
elif mod == "Init.Timeout": time.sleep(2.0)
"""


def parse_modules(text: str) -> list[str]:
    parts = [p.strip() for p in text.split(",")]
    if not text.strip() or not all(parts) or any(any(c.isspace() for c in p) for p in parts) or len(set(parts)) != len(parts):
        raise ValueError("--modules must be unique non-empty module names")
    return parts


def _is_exec(bin_arg: str | None) -> str | None:
    if not bin_arg or not bin_arg.strip(): return None
    p = Path(bin_arg).expanduser()
    if os.name == "nt":
        # X_OK alone accepts ordinary text files on Windows, even for explicit paths.
        exe = shutil.which(str(p))
        return exe if exe and Path(exe).suffix.lower() in {".exe", ".com", ".cmd", ".bat"} else None
    return str(p) if p.is_file() and os.access(p, os.X_OK) else shutil.which(bin_arg)


def _make_preexec(mem_limit_gib: float):
    if mem_limit_gib <= 0 or resource is None or not hasattr(resource, "RLIMIT_AS"):
        return None
    limit_bytes = int(mem_limit_gib * (1024 ** 3))
    def _apply() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    return _apply


def _extract_metrics(stdout: str) -> dict[str, object]:
    last = next((ln.strip() for ln in reversed(stdout.splitlines()) if ln.strip()), "")
    try: data = json.loads(last) if last else None
    except ValueError: return {}
    if not isinstance(data, dict): return {}
    runs = data.get("runs")
    entry = runs[0] if isinstance(runs, list) and runs and isinstance(runs[0], dict) else data
    return {k: entry[k] for k in ("decls", "modules_loaded", "peak_rss_mib", "wall_s") if k in entry}


def _last_err_line(stderr: str) -> str:
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return lines[-1][:160] if lines else ""


def probe_module(bin_path: str, lean_path: str, mod: str, threads: int, timeout: float, mem_limit_gib: float) -> dict[str, object]:
    cmd = [bin_path, "--olean", mod, "--lean-path", lean_path, "--threads", str(threads), "--json"]
    t0 = time.perf_counter()
    row: dict[str, object] = {"module": mod, "status": "OTHER", "rc": None, "decls": None,
                              "modules_loaded": None, "peak_rss_mib": None, "wall_s": None, "detail": ""}
    try:
        proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, errors="replace",
                              timeout=timeout, preexec_fn=_make_preexec(mem_limit_gib))
    except subprocess.TimeoutExpired:
        row.update(status="TIMEOUT", wall_s=round(time.perf_counter() - t0, 4), detail=f"timeout after {timeout:g}s")
        return row
    except (OSError, ValueError) as exc:
        row.update(wall_s=round(time.perf_counter() - t0, 4), detail=str(exc))
        return row
    rc, stderr = proc.returncode, proc.stderr or ""
    row.update(rc=rc, wall_s=round(time.perf_counter() - t0, 4))
    if os.name == "nt" and rc == STATUS_FATAL_APP_EXIT:
        row.update(status="OOM_OR_ABORT", detail=_last_err_line(stderr) or "STATUS_FATAL_APP_EXIT")
    elif os.name == "nt" and rc >= 0xC0000000:
        row.update(status="OOM_OR_ABORT", detail=_last_err_line(stderr) or f"ntstatus 0x{rc:08x}")
    elif rc < 0 or "memory allocation" in stderr.lower():
        row.update(status="OOM_OR_ABORT", detail=_last_err_line(stderr) or f"signal {-rc}")
    elif rc == 0:
        row["status"] = "PASS"
        metrics = _extract_metrics(proc.stdout or "")
        for key in ("decls", "modules_loaded", "peak_rss_mib"): row[key] = metrics.get(key)
        if isinstance(metrics.get("wall_s"), (int, float)) and math.isfinite(metrics["wall_s"]):
            row["wall_s"] = round(float(metrics["wall_s"]), 4)
    elif rc == 1: row.update(status="REJECT", detail=_last_err_line(stderr))
    elif rc == 2: row.update(status="DECLINED", detail=_last_err_line(stderr))
    else: row["detail"] = _last_err_line(stderr) or f"exit {rc}"
    return row


def run_matrix(bin_path: str, lean_path: str, modules: list[str], threads: int, timeout: float, mem_limit_gib: float) -> dict[str, object]:
    started = time.perf_counter()
    results = [probe_module(bin_path, lean_path, m, threads, timeout, mem_limit_gib) for m in modules]
    counts = {s: sum(1 for r in results if r["status"] == s) for s in ("PASS", "REJECT", "OOM_OR_ABORT", "TIMEOUT")}
    summary = {"total": len(results), "passed": counts["PASS"], "rejected": counts["REJECT"],
               "oom_or_abort": counts["OOM_OR_ABORT"], "timeouts": counts["TIMEOUT"],
               "other": len(results) - sum(counts.values()), "total_wall_s": round(time.perf_counter() - started, 4)}
    return {"bin": bin_path, "lean_path": lean_path, "threads": threads, "timeout_s": timeout,
            "mem_limit_gib": mem_limit_gib, "summary": summary, "results": results}


def _md_cell(val: object) -> str:
    return ("-" if val is None else str(val)).replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def render_markdown(report: dict[str, object]) -> str:
    s = report["summary"]
    lines = [
        f"Init Matrix: total={s['total']}, passed={s['passed']}, rejected={s['rejected']}, "
        f"oom_or_abort={s['oom_or_abort']}, timeouts={s['timeouts']}, other={s['other']}, total_wall_s={s['total_wall_s']:.4f}s",
        "", "| Module | Status | RC | Decls | Modules | Peak RSS (MiB) | Wall (s) | Detail |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in report["results"]:
        rss = "-" if r["peak_rss_mib"] is None else f"{r['peak_rss_mib']:.2f}"
        wall = "-" if r["wall_s"] is None else f"{r['wall_s']:.4f}"
        lines.append(f"| {_md_cell(r['module'])} | {r['status']} | {_md_cell(r['rc'])} | "
                     f"{_md_cell(r['decls'])} | {_md_cell(r['modules_loaded'])} | {rss} | {wall} | {_md_cell(r['detail'])} |")
    return "\n".join(lines)


def self_test() -> None:
    if __package__:
        from .run_scripts_selftest import write_mock_checker
    else:
        from run_scripts_selftest import write_mock_checker

    def invoke(*argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            try: return main(list(argv)), buf.getvalue()
            except SystemExit as exc: return int(exc.code) if isinstance(exc.code, int) else 2, buf.getvalue()

    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        lean_dir, plain, out = root / "lean", root / "plain.txt", root / "report.json"
        lean_dir.mkdir(); plain.resolve().write_text("x", encoding="utf-8")
        checker = write_mock_checker(root, "mock_checker", STUB_CODE)
        mods = "Init.PassWrap,Init.PassFlat,Init.Reject,Init.Declined,Init.SigAbrt,Init.AllocErr,Init.Timeout"
        rc, txt = invoke("--bin", str(checker), "--lean-path", str(lean_dir), "--modules", mods,
                         "--threads", "2", "--timeout", "0.8", "--mem-limit-gib", "2.0", "--json", "-o", str(out), "--strict")
        rep = json.loads(out.resolve().read_text(encoding="utf-8"))
        assert rc == 1 and rep == json.loads(txt)
        assert rep["summary"]["total"] == 7 and rep["summary"]["passed"] == 2 and rep["summary"]["rejected"] == 1
        assert rep["summary"]["oom_or_abort"] == 2 and rep["summary"]["timeouts"] == 1 and rep["summary"]["other"] == 1
        by = {r["module"]: r for r in rep["results"]}
        assert by["Init.PassWrap"]["decls"] == 120 and by["Init.PassWrap"]["modules_loaded"] == 3
        assert by["Init.PassFlat"]["peak_rss_mib"] == 18.0 and by["Init.PassFlat"]["wall_s"] == 0.05
        assert by["Init.Reject"]["status"] == "REJECT" and by["Init.Declined"]["status"] == "DECLINED"
        assert by["Init.SigAbrt"]["status"] == "OOM_OR_ABORT" and by["Init.AllocErr"]["status"] == "OOM_OR_ABORT"
        assert by["Init.SigAbrt"]["rc"] == (STATUS_FATAL_APP_EXIT if os.name == "nt" else -signal.SIGABRT)
        assert by["Init.Timeout"]["status"] == "TIMEOUT"
        rc_ok, md_txt = invoke("--bin", str(checker), "--lean-path", str(lean_dir),
                               "--modules", "Init.PassWrap,Init.PassFlat", "--mem-limit-gib", "0", "--strict")
        assert rc_ok == 0 and "| Module | Status |" in md_txt and "| Init.PassWrap | PASS |" in md_txt
        base = ("--bin", str(checker), "--lean-path", str(lean_dir))
        for bad in ((), ("--bin", str(checker)), ("--bin", str(plain), "--lean-path", str(lean_dir)),
                    ("--bin", str(checker), "--lean-path", str(root / "absent")), (*base, "--modules", ""),
                    (*base, "--modules", "A,A"), (*base, "--threads", "0"), (*base, "--timeout", "0"),
                    (*base, "--mem-limit-gib", "-1"), (*base, "--mem-limit-gib", "nan"),
                    (*base, "-o", str(root / ".." / "x.json")), (*base, "-o", str(lean_dir))):
            assert invoke(*bad)[0] == 2, bad
    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", help="checker executable path"); ap.add_argument("--lean-path", type=Path, help="directory passed to checker")
    ap.add_argument("--modules", default=DEFAULT_MODULES, help="comma-separated module names")
    ap.add_argument("--threads", type=int, default=4, help="worker threads (default: 4)")
    ap.add_argument("--timeout", type=float, default=20.0, help="per-module timeout in seconds (default: 20.0)")
    ap.add_argument("--mem-limit-gib", type=float, default=6.0, help="RLIMIT_AS cap in GiB, 0 disables (default: 6.0)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of Markdown table")
    ap.add_argument("-o", "--out", type=Path, help="write JSON report to file")
    ap.add_argument("--strict", action="store_true", help="exit 1 if passed != total")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args(argv)
    if args.self_test: self_test(); return 0
    bin_path = _is_exec(args.bin)
    if bin_path is None or args.lean_path is None or not args.lean_path.expanduser().is_dir():
        ap.error("--bin must be executable and --lean-path an existing directory")
    try: modules = parse_modules(args.modules)
    except ValueError as exc: ap.error(str(exc))
    if args.threads < 1 or not math.isfinite(args.timeout) or args.timeout <= 0 or not math.isfinite(args.mem_limit_gib) or args.mem_limit_gib < 0:
        ap.error("--threads >= 1, --timeout > 0, and --mem-limit-gib >= 0 must be finite")
    if args.out is not None and (".." in args.out.parts or args.out.is_dir() or not args.out.resolve().parent.is_dir()):
        ap.error("-o/--out must not contain '..', must not be a directory, and its parent must exist")
    report = run_matrix(bin_path, str(args.lean_path.expanduser()), modules, args.threads, args.timeout, args.mem_limit_gib)
    json_text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        try: args.out.resolve().write_text(json_text + "\n", encoding="utf-8")
        except OSError as exc: ap.error(str(exc))
    print(json_text if args.json else render_markdown(report))
    return 1 if args.strict and report["summary"]["passed"] != report["summary"]["total"] else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
