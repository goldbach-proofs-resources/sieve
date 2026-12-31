#!/usr/bin/env python3
"""Automated Lean Kernel Arena local scoreboard runner.
Runs bad/ + good/ tests, enforces 0 false accepts, and reports wall time & summary.
"""
import argparse, concurrent.futures, contextlib, io, json, math, os, subprocess, sys, tempfile, time
from pathlib import Path


def run_one(bin_path: str, file_path: Path, expected: str, timeout_s: float, threads: int | None = None):
    cmd = [bin_path, str(file_path)] if threads is None else [bin_path, "--threads", str(threads), str(file_path)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s)
        dt = time.perf_counter() - t0
        rc = p.returncode
        err = p.stderr.decode("utf-8", errors="replace").strip().splitlines()[:2]
    except subprocess.TimeoutExpired:
        return (expected, str(file_path), "TIMEOUT", -1, timeout_s, ["timeout"])
    if expected == "bad":
        if rc == 1:
            status = "PASS"
        elif rc == 0:
            status = "UNSOUND_FALSE_ACCEPT"
        elif rc == 2:
            status = "DECLINED"
        else:
            status = f"CRASH({rc})"
    else:
        if rc == 0:
            status = "PASS"
        elif rc == 1:
            status = "FALSE_REJECT"
        elif rc == 2:
            status = "DECLINED"
        else:
            status = f"CRASH({rc})"
    return (expected, str(file_path), status, rc, dt, err)


def _print_summary(tasks, bad_files, good_files, wall, jobs, summary, unsound, false_rej, declined, crashes):
    print(f"=== Arena Local Bench ({len(tasks)} tests in {wall:.2f}s, jobs={jobs}) ===")
    print(f"  BAD  ({len(bad_files):3d}): {summary['bad']}")
    print(f"  GOOD ({len(good_files):3d}): {summary['good']}")
    if unsound:
        print(f"  [!!! P0 SOUNDNESS ALERT !!!] {len(unsound)} false accepts:")
        for u in unsound[:10]:
            print(f"    - {u}")
    if false_rej:
        print(f"  [FALSE REJECTS] {len(false_rej)} (first 5):")
        for fp, err in false_rej[:5]:
            print(f"    - {fp}: {err}")
    if declined:
        print(f"  [DECLINED] {len(declined)} (first 5):")
        for fp, err in declined[:5]:
            print(f"    - {fp}: {err}")
    if crashes:
        print(f"  [CRASHES/TIMEOUTS] {len(crashes)} (first 5):")
        for fp, st, err in crashes[:5]:
            print(f"    - {fp} [{st}]: {err}")


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checker = root / "mock_checker.py"
        shebang = f"#!{sys.executable}" if " " not in sys.executable else "#!/usr/bin/env python3"
        checker.write_text(
            f"{shebang}\nimport sys, time\nfrom pathlib import Path\n"
            "a = sys.argv[1:]\n"
            "t = a[1] if len(a) >= 3 and a[0] == '--threads' else None\n"
            "cmd = Path(a[-1]).read_text(encoding='utf-8').strip()\n"
            "if cmd.startswith('sleep:'):\n"
            "    time.sleep(float(cmd.split(':', 1)[1]))\n    raise SystemExit(0)\n"
            "if cmd.startswith('req_t:'):\n"
            "    raise SystemExit(0 if t == cmd.split(':', 1)[1] else 4)\n"
            "raise SystemExit(int(cmd))\n",
            encoding="utf-8",
        )
        checker.chmod(0o755)
        for rel, body in (("bad/pass.ndjson", "1"), ("good/pass.ndjson", "req_t:4")):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")

        def run_cli(argv):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc = main(argv)
            return rc, buf.getvalue()

        out_json = root / "out.json"
        rc, stdout = run_cli(["--bin", str(checker), "--tests", str(root), "--jobs", "2", "--threads", "4", "--json", "--out-json", str(out_json)])
        assert rc == 0, f"expected rc 0 on all-PASS, got {rc}"
        data = json.loads(stdout)
        assert data == json.loads(out_json.read_text(encoding="utf-8"))
        assert data["summary"]["bad"] == {"PASS": 1}
        assert data["summary"]["good"] == {"PASS": 1}
        assert data["unsound"] == [] and data["meta"] == {"threads": 4, "jobs": 2, "timeout": 30}

        # FALSE_REJECT must fail with exit 1
        reject_case = root / "good/reject.ndjson"
        reject_case.write_text("1", encoding="utf-8")
        rc, stdout = run_cli(["--bin", str(checker), "--tests", str(root), "--jobs", "2", "--threads", "4", "--json"])
        assert rc == 1, f"expected rc 1 on FALSE_REJECT, got {rc}"
        assert json.loads(stdout)["summary"]["good"]["FALSE_REJECT"] == 1
        reject_case.unlink()

        # DECLINED on good/ or bad/ must fail with exit 1
        for rel in ("good/declined.ndjson", "bad/declined.ndjson"):
            dec_case = root / rel
            dec_case.write_text("2", encoding="utf-8")
            rc, stdout = run_cli(["--bin", str(checker), "--tests", str(root), "--jobs", "2", "--threads", "4", "--json"])
            assert rc == 1, f"expected rc 1 on DECLINED ({rel}), got {rc}"
            suite = rel.split("/")[0]
            assert json.loads(stdout)["summary"][suite]["DECLINED"] == 1
            dec_case.unlink()

        unsound_case = root / "bad/unsound.ndjson"
        unsound_case.write_text("0", encoding="utf-8")
        rc, stdout = run_cli(["--bin", str(checker), "--tests", str(root), "--jobs", "2", "--threads", "4", "--json"])
        assert rc == 1
        data = json.loads(stdout)
        assert data["summary"]["bad"]["UNSOUND_FALSE_ACCEPT"] == 1
        assert str(unsound_case) in data["unsound"]
        unsound_case.unlink()

        (root / "good/slow.ndjson").write_text("sleep:5", encoding="utf-8")
        rc, stdout = run_cli(["--bin", str(checker), "--tests", str(root), "--jobs", "2", "--threads", "4", "--timeout", "0.2", "--json"])
        assert rc == 1 and json.loads(stdout)["summary"]["good"]["TIMEOUT"] == 1
        assert run_one(str(checker), root / "bad/pass.ndjson", "bad", 2)[2] == "PASS"
        assert run_one(str(checker), root / "good/pass.ndjson", "good", 2, threads=4)[2] == "PASS"

        for bad_arg in ("0", "-2"):
            try:
                run_cli(["--threads", bad_arg])
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError(f"expected exit 2 for --threads {bad_arg}")
    print("self-test passed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default="./target/release/sieve")
    ap.add_argument("--tests", default=os.path.expanduser("~/arena-assets"))
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--threads", type=int, default=None, help="Pass --threads N to checker binary")
    ap.add_argument("--quick", action="store_true", help="Only run first 10 bad + 10 good")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic mock-checker self-tests")
    args = ap.parse_args(argv)
    if args.threads is not None and args.threads <= 0:
        ap.error("--threads must be a positive integer")
    if args.jobs <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--jobs and --timeout must be positive")
    if args.self_test:
        self_test()
        return 0

    root = Path(args.tests)
    bad_files = sorted(root.glob("bad/**/*.ndjson"))
    good_files = sorted(root.glob("good/**/*.ndjson"))
    if args.quick:
        bad_files = bad_files[:10]
        good_files = good_files[:10]

    tasks = [("bad", f) for f in bad_files] + [("good", f) for f in good_files]
    t_start = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(run_one, args.bin, f, exp, args.timeout, args.threads) for exp, f in tasks]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    wall = time.perf_counter() - t_start

    summary = {"bad": {}, "good": {}, "total_wall_s": round(wall, 3), "total_tests": len(tasks)}
    unsound, false_rej, declined, crashes = [], [], [], []
    for exp, fp, st, rc, dt, err in results:
        summary[exp][st] = summary[exp].get(st, 0) + 1
        if st == "UNSOUND_FALSE_ACCEPT":
            unsound.append(fp)
        elif st == "FALSE_REJECT":
            false_rej.append((fp, err))
        elif st == "DECLINED":
            declined.append((fp, err))
        elif st.startswith("CRASH") or st == "TIMEOUT":
            crashes.append((fp, st, err))

    payload = {
        "summary": summary,
        "unsound": unsound,
        "meta": {"threads": args.threads, "jobs": args.jobs, "timeout": args.timeout},
    }
    payload_json = json.dumps(payload, indent=2)
    if args.json:
        print(payload_json)
    else:
        _print_summary(tasks, bad_files, good_files, wall, args.jobs, summary, unsound, false_rej, declined, crashes)
    if args.out_json:
        Path(args.out_json).resolve().write_text(payload_json + "\n", encoding="utf-8")
    return 1 if (unsound or crashes or false_rej or declined) else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
