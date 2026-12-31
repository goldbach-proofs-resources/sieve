#!/usr/bin/env python3
"""Drive `BIN --olean MOD --lean-path DIR --threads N --json` over modules and thread counts."""
import argparse, contextlib, io, json, math, os, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

STUB_ENV = "BENCH_OLEAN_SUITE_STUB"
STUB = '''import json, os, sys, time
from pathlib import Path
cfg = json.loads(os.environ["BENCH_OLEAN_SUITE_STUB"])
a = sys.argv[1:]
mod, t = a[a.index("--olean") + 1], a[a.index("--threads") + 1]
lp = Path(cfg["log"]).resolve()
prev = lp.read_text(encoding="utf-8") if lp.exists() else ""
n = sum(1 for ln in prev.splitlines() if f"--olean {mod} " in ln and f"--threads {t} " in ln)
lp.write_text(prev + " ".join(a) + "\\n", encoding="utf-8")
modes = cfg["modes"].get(f"{mod}:{t}", ["ok"])
mode = modes[n % len(modes)]
if mode == "timeout": time.sleep(cfg["sleep"])
elif mode == "crash": sys.exit(3)
elif mode == "badjson": print("not-json"); sys.exit(0)
walls = cfg["wall"].get(f"{mod}:{t}", [0.1])
w = walls[n % len(walls)]
rec = {"module": mod, "constants": (1000 if mod == "ModA" else 2000) + int(t), "wall_s": w,
       "check_s": w / 2, "load_s": w / 10, "peak_rss_mib": 100.0 + n, "ok": True}
print(json.dumps(rec if mode == "single" else {"kernel": "fast-lean-kernel", "runs": [rec]}))
'''

def parse_modules(text):
    parts = [p.strip() for p in text.split(",")]
    if not text.strip() or not all(parts) or any(any(c.isspace() for c in p) for p in parts) or len(set(parts)) != len(parts):
        raise ValueError("--modules must be unique non-empty module names")
    return parts

def parse_threads(text):
    parts = [p.strip() for p in text.split(",")]
    try:
        counts = [int(p) for p in parts] if text.strip() and all(parts) else []
    except ValueError:
        counts = []
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError("--threads must be unique positive integers")
    return counts

def opt_val(val, name, is_int=False):
    if val is None: return None
    if is_int:
        if type(val) is not int or val < 0: raise ValueError(f"{name} must be a non-negative int")
        return val
    if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(val)

def is_exec(bin_arg):
    if not bin_arg or not bin_arg.strip(): return False
    p = Path(bin_arg)
    if os.name == "nt":
        # X_OK alone accepts ordinary text files on Windows, even for explicit paths.
        exe = shutil.which(bin_arg)
        return bool(exe and Path(exe).suffix.lower() in {".exe", ".com", ".cmd", ".bat"})
    return shutil.which(bin_arg) is not None or (p.is_file() and os.access(p, os.X_OK))

def run_once(cmd, timeout):
    start = time.perf_counter()
    try:
        done = subprocess.run(cmd, shell=False, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, round(time.perf_counter() - start, 6), f"timeout after {timeout}s"
    except (OSError, ValueError) as exc:
        return None, round(time.perf_counter() - start, 6), f"spawn error: {exc}"
    elapsed = round(time.perf_counter() - start, 6)
    if done.returncode != 0:
        return None, elapsed, f"exit {done.returncode}"
    try:
        data = json.loads(done.stdout)
        if not isinstance(data, dict):
            raise ValueError("top-level JSON must be an object")
        run = data["runs"][0] if "runs" in data and isinstance(data["runs"], list) and data["runs"] else (None if "runs" in data else data)
        if not isinstance(run, dict):
            raise ValueError("invalid run entry")
        wall_s = opt_val(run.get("wall_s"), "wall_s")
        ok_val = run.get("ok", True)
        if wall_s is None or not isinstance(ok_val, bool):
            raise ValueError("missing wall_s or invalid ok")
        rec = {"wall_s": wall_s, "check_s": opt_val(run.get("check_s"), "check_s"), "load_s": opt_val(run.get("load_s"), "load_s"),
               "peak_rss_mib": opt_val(run.get("peak_rss_mib"), "peak_rss_mib"), "constants": opt_val(run.get("constants"), "constants", True), "ok": ok_val}
    except (ValueError, TypeError, KeyError) as exc:
        return None, elapsed, f"bad output: {exc}"
    return rec, wall_s, (None if rec["ok"] else "checker reported ok=false")

def bench(bin_path, lean_path, modules, threads, repeat, timeout, public_only):
    runs, extra = [], (["--public-only"] if public_only else [])
    for mod in modules:
        for t in threads:
            cmd = [bin_path, "--olean", mod, "--lean-path", lean_path, "--threads", str(t), "--json", *extra]
            rounds = [run_once(cmd, timeout) for _ in range(repeat)]
            valid = [rec for rec, _, _ in rounds if rec is not None and rec["ok"]]
            med = lambda k: statistics.median(r[k] for r in valid if r[k] is not None) if any(r[k] is not None for r in valid) else None
            rss = [r["peak_rss_mib"] for r in valid if r["peak_rss_mib"] is not None]
            consts = [r["constants"] for r in valid if r["constants"] is not None]
            runs.append({"module": mod, "threads": t, "constants": consts[0] if consts else 0, "wall_s": med("wall_s"),
                         "check_s": med("check_s"), "load_s": med("load_s"), "peak_rss_mib": max(rss) if rss else None,
                         "ok": len(valid) == repeat, "samples_wall_s": [s for _, s, _ in rounds], "errors": [e for _, _, e in rounds if e]})
    return {"kernel": "fast-lean-kernel", "modules": modules, "threads": threads, "ok": all(r["ok"] for r in runs), "runs": runs}

def render_md(report):
    lines = ["| Module | Threads | Constants | Wall (s) | Check (s) | Peak RSS (MiB) | Status |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in report["runs"]:
        mod = r["module"].replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        wall = "-" if r["wall_s"] is None else f"{r['wall_s']:.4f}"
        chk = "-" if r["check_s"] is None else f"{r['check_s']:.4f}"
        rss = "-" if r["peak_rss_mib"] is None else f"{r['peak_rss_mib']:.2f}"
        lines.append(f"| {mod} | {r['threads']} | {r['constants']} | {wall} | {chk} | {rss} | {'PASS' if r['ok'] else 'FAIL'} |")
    return "\n".join(lines)

def self_test():
    if __package__:
        from .run_scripts_selftest import write_mock_checker
    else:
        from run_scripts_selftest import write_mock_checker

    def run(*argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(argv), out.getvalue()
            except SystemExit as exc:
                return exc.code, out.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        launcher = write_mock_checker(root, "stub", STUB)
        lean_dir, nonexec, log = root / "lean", root / "plain.txt", root / "calls.log"
        lean_dir.mkdir(); nonexec.resolve().write_text("x", encoding="utf-8")
        modes = {"ModA:4": ["single"], "ModB:1": ["ok", "crash", "badjson"], "ModB:4": ["crash"]}
        wall = {"ModA:1": [0.3, 0.1, 0.2], "ModA:4": [0.08, 0.04, 0.06], "ModB:1": [0.4, 0.5, 0.6]}
        os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": 1.5, "modes": modes, "wall": wall})
        try:
            out, good = root / "out.json", ("--bin", str(launcher), "--lean-path", str(lean_dir), "--modules", "ModA,ModB")
            rc, txt = run(*good, "--threads", "1,4", "--repeat", "3", "--public-only", "-o", str(out), "--strict")
            assert rc == 1 and "| Module | Threads | Constants | Wall (s) | Check (s) | Peak RSS (MiB) | Status |" in txt
            rep = json.loads(out.resolve().read_text(encoding="utf-8"))
            assert rep["kernel"] == "fast-lean-kernel" and rep["modules"] == ["ModA", "ModB"] and rep["threads"] == [1, 4] and not rep["ok"]
            r0, r1, r2, r3 = rep["runs"]
            assert (r0["wall_s"], r0["check_s"], r0["load_s"], r0["peak_rss_mib"], r0["constants"], r0["ok"]) == (0.2, 0.1, 0.02, 102.0, 1001, True)
            assert r0["samples_wall_s"] == [0.3, 0.1, 0.2] and (r1["wall_s"], r1["constants"], r1["ok"]) == (0.06, 1004, True)
            assert not r2["ok"] and r2["wall_s"] == 0.4 and r2["constants"] == 2001 and len(r2["samples_wall_s"]) == 3
            assert not r3["ok"] and all(r3[k] is None for k in ("wall_s", "check_s", "load_s", "peak_rss_mib")) and r3["constants"] == 0
            assert all("--public-only" in ln for ln in log.resolve().read_text(encoding="utf-8").splitlines())
            rc_j, txt_j = run("--bin", str(launcher), "--lean-path", str(lean_dir), "--modules", "ModA", "--threads", "1", "--strict", "--json")
            assert rc_j == 0 and json.loads(txt_j)["ok"] is True
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": 1.5, "modes": {"ModA:1": ["timeout"]}, "wall": {}})
            t_rc, t_txt = run("--bin", str(launcher), "--lean-path", str(lean_dir), "--modules", "ModA", "--threads", "1", "--timeout", "0.25", "--json", "--strict")
            t_rep = json.loads(t_txt)["runs"][0]
            assert t_rc == 1 and not t_rep["ok"] and t_rep["wall_s"] is None and "timeout" in t_rep["errors"][0]
            before = len(log.resolve().read_text(encoding="utf-8").splitlines())
            for argv in [(), ("--bin", str(launcher)), ("--bin", str(root / "no"), "--lean-path", str(lean_dir), "--modules", "A"),
                         ("--bin", str(nonexec), "--lean-path", str(lean_dir), "--modules", "A"),
                         ("--bin", str(launcher), "--lean-path", str(root / "no"), "--modules", "A"),
                         (*good[:4], "--modules", ""), (*good[:4], "--modules", "A,A"), (*good, "--threads", "1,1"),
                         (*good, "--threads", "1,0"), (*good, "--threads", "1,x"), (*good, "--repeat", "0"),
                         (*good, "--timeout", "0"), (*good, "--timeout", "nan"), (*good, "-o", str(root / ".." / "x.json")),
                         (*good, "-o", str(lean_dir)), (*good, "-o", str(root / "missing" / "x.json"))]:
                assert run(*argv)[0] == 2, argv
            assert len(log.resolve().read_text(encoding="utf-8").splitlines()) == before
        finally:
            os.environ.pop(STUB_ENV, None)
    print("self-test passed")

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", help="checker executable"); p.add_argument("--lean-path", help="directory holding .olean files")
    p.add_argument("--modules", help="comma-separated module names"); p.add_argument("--threads", default="1,8", help="comma-separated thread counts (default 1,8)")
    p.add_argument("--repeat", type=int, default=1, help="rounds per (module, threads) (default 1)")
    p.add_argument("--timeout", type=float, default=300.0, help="seconds allowed per round (default 300.0)")
    p.add_argument("--public-only", action="store_true", help="forward --public-only to checker")
    p.add_argument("-o", "--out", type=Path, help="save JSON report to file")
    p.add_argument("--json", action="store_true", help="print JSON instead of Markdown table")
    p.add_argument("--strict", action="store_true", help="exit 1 if any run fails")
    p.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = p.parse_args(argv)
    if args.self_test: self_test(); return 0
    if not is_exec(args.bin) or args.lean_path is None or not Path(args.lean_path).is_dir() or args.modules is None:
        p.error("--bin must be executable, --lean-path an existing dir, and --modules provided")
    try:
        modules, threads = parse_modules(args.modules), parse_threads(args.threads)
    except ValueError as exc:
        p.error(str(exc))
    if args.repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("--repeat must be >= 1 and --timeout a finite positive number")
    if args.out is not None and (".." in args.out.parts or args.out.is_dir() or not args.out.parent.is_dir()):
        p.error("-o must not contain '..', must not be a directory, and its parent must exist")
    report = bench(args.bin, str(args.lean_path), modules, threads, args.repeat, args.timeout, args.public_only)
    json_text = json.dumps(report, indent=2)
    if args.out is not None:
        try: args.out.resolve().write_text(json_text + "\n", encoding="utf-8")
        except OSError as exc: p.error(str(exc))
    print(json_text if args.json else render_md(report))
    return 1 if args.strict and not report["ok"] else 0

if __name__ == "__main__":
    sys.exit(main())
