#!/usr/bin/env python3
"""Profile Arena checker wall time and per-process peak RSS, optionally under Linux perf stat."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from check_arena_266_parity import OUTCOMES


def windows_peak_mib(proc):
    """Read the retained checker process handle, including after exit (64- or 32-bit Windows)."""
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD),
                    ("peak_working_set", ctypes.c_size_t), ("remaining", ctypes.c_size_t * 7)]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(int(proc._handle)), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError()
    return counters.peak_working_set / 2**20


def timed_process(command, timeout, *, windows_rss=False, env=None):
    """Time through process exit. Kill the POSIX wrapper and its checker together on timeout."""
    started = time.perf_counter()
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          start_new_session=os.name == "posix", env=env) as proc:
        try:
            _, stderr = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                # GNU time ignores SIGINT while waiting; let it flush the checker's final
                # rusage. Escalate after a bounded grace period for unresponsive children.
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    _, stderr = proc.communicate(timeout=0.25)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    _, stderr = proc.communicate()
            else:
                proc.kill()
                _, stderr = proc.communicate()
            rc = None
        wall = time.perf_counter() - started
        peak = windows_peak_mib(proc) if windows_rss else None
    return rc, wall, peak, stderr.decode(errors="replace").strip()


def instruction_count(text):
    """Read one unscaled instructions event with 100% reported coverage from perf stat -x."""
    readings = []
    for line in text.splitlines():
        fields = line.split(";")
        if len(fields) >= 5 and fields[2].strip() in ("instructions", "instructions:u"):
            count, event = fields[0].strip(), fields[2].strip()
            try:
                coverage = float(fields[4])
            except ValueError:
                coverage = 0
            if not count.isdecimal() or int(count) == 0 or coverage != 100:
                return None, None
            readings.append((int(count), event))
    return readings[0] if len(readings) == 1 else (None, None)


def measure(path, *, root, checker_args, timeout, perf, linux_rss):
    relative = path.relative_to(root)
    size = path.stat().st_size
    command = [*checker_args, str(path)]
    instructions, event, error = None, None, None
    status = None
    with TemporaryDirectory() as directory:
        output = Path(directory, "measurement")
        if linux_rss:
            # GNU time waits for this checker only. A per-invocation file isolates parallel jobs.
            args = ["/usr/bin/time", "-f", "checker=%x rss_kib=%M", "-o", str(output), "--", *command]
            if perf:
                # Arena nests GNU time inside perf so the perf process is excluded from peak RSS.
                counter_file = Path(directory, "perf.csv")
                args = [perf, "stat", "--no-scale", "--no-big-num", "-x", ";", "-e", "instructions",
                        "-o", str(counter_file), "--", *args]
            wrapper_rc, seconds, peak, stderr = timed_process(args, timeout, env={**os.environ, "LC_ALL": "C"})
            lines = output.read_text().splitlines() if output.exists() else []
            rc = None
            if lines and lines[-1].startswith("checker="):
                exit_field, rss_field = lines[-1].split()
                rc = int(exit_field.removeprefix("checker="))
                peak = int(rss_field.removeprefix("rss_kib=")) / 1024
                for line in lines[:-1]:
                    if line.startswith("Command terminated by signal "):
                        rc = -int(line.split()[-1])
                expected_rc = 128 - rc if rc < 0 else rc
                if wrapper_rc is not None and wrapper_rc not in (rc, expected_rc):
                    error = f"wrapper exit {wrapper_rc} differs from checker exit {rc}"
            elif wrapper_rc is not None:
                status = "MEASUREMENT_ERROR"
                error = f"no checker exit/RSS record (wrapper exit {wrapper_rc}): {stderr[:240]}"
            if wrapper_rc is None:
                rc, status = None, "TIMEOUT"
            if perf:
                if counter_file.exists() and wrapper_rc is not None and rc is not None:
                    instructions, event = instruction_count(counter_file.read_text())
                if instructions is None and not error:
                    error = "no complete instructions reading"
        else:
            rc, seconds, peak, _ = timed_process(command, timeout, windows_rss=os.name == "nt")
    if status is None:
        status = "TIMEOUT" if rc is None else OUTCOMES[relative.parts[0]].get(rc, f"CRASH({rc})")
    return {
        "path": relative.as_posix(), "bytes": size, "status": status, "exit_code": rc,
        "seconds": seconds, "mib_per_s": size / (1024 ** 2 * seconds) if seconds else None,
        "peak_rss_mib": peak, "instructions": instructions, "perf_event": event, "measurement_error": error,
        "arena_virtual_s": instructions / 6e9 if instructions is not None else None,
    }


def latency_summary(seconds):
    ordered = sorted(seconds)
    # Nearest rank selects an observed latency even in very small suites.
    return {name: ordered[math.ceil(p * len(ordered) / 100) - 1]
            for name, p in (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))}


def cpu_model():
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                name, _, value = line.partition(":")
                if name.strip() in ("model name", "Hardware") and value.strip():
                    return value.strip()
        except OSError:
            pass
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return None


def profile(checker, root, jobs, timeout, top, threads=None, perf_instructions=False, strict_arena=False):
    paths = [path for group in ("bad", "good")
             for path in sorted((root / group).rglob("*.ndjson")) if path.is_file()]
    if not paths:
        raise ValueError(f"no cases found under {root}/bad or {root}/good")
    linux_rss = sys.platform.startswith("linux")
    if linux_rss and not os.access("/usr/bin/time", os.X_OK):
        raise ValueError("Linux peak RSS requires GNU time at /usr/bin/time")
    perf = shutil.which("perf") if perf_instructions and linux_rss else None
    if perf_instructions and not perf:
        raise ValueError("--perf-instructions requires Linux perf")
    checker_args = [checker]
    if strict_arena:
        checker_args.append("--strict-arena")
    if threads is not None:
        checker_args.extend(["--threads", str(threads)])
    run_case = partial(measure, root=root, checker_args=checker_args, timeout=timeout, perf=perf, linux_rss=linux_rss)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        cases = list(pool.map(run_case, paths))
    wall = time.perf_counter() - started
    cases.sort(key=lambda row: (-row["seconds"], row["path"]))
    counts = Counter(row["status"] for row in cases)
    failed = any(s != "PASS" for s in counts)
    return {
        "total_tests": len(cases), "total_wall_s": wall, "status_counts": dict(counts),
        "latency_s": latency_summary([row["seconds"] for row in cases]),
        "top": cases[:top], "cases": cases,
        "jobs": jobs, "threads": threads, "strict_arena": strict_arena, "perf_instructions": perf_instructions,
        "cpu_model": cpu_model(), "platform": platform.system(),
        "wall_source": "external elapsed time including measurement wrappers",
        "peak_rss_source": "GNU time %M" if linux_rss else ("PeakWorkingSetSize" if os.name == "nt" else "unavailable"),
    }, int(failed or any(row["measurement_error"] for row in cases))


def markdown(report):
    latency = report["latency_s"]
    counts = ", ".join(f"{key}={val}" for key, val in sorted(report["status_counts"].items()))
    lines = [
        f"## Arena latency ({report['total_tests']} cases)",
        f"\nWall time: {report['total_wall_s']:.3f} s. Outcomes: {counts}.",
        f"Jobs: {report['jobs']}; requested checker threads: {report['threads'] if report['threads'] is not None else 'default'}; "
        f"RSS source: {report['peak_rss_source']}. Case wall time includes the measurement wrappers.",
        "\nNearest-rank latency (ms): " +
        ", ".join(f"{key.upper()} {value * 1000:.3f}" for key, value in latency.items()),
        f"\n### Slowest {len(report['top'])} cases\n",
        "| Rank | Case | Result | Bytes | Time (ms) | MiB/s | Peak RSS (MiB) | Instructions | Virtual (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(report["top"], 1):
        name = row["path"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        rate = row["mib_per_s"]
        speed = f"{rate:.3f}" if rate is not None else "n/a"
        peak = "n/a" if row["peak_rss_mib"] is None else f"{row['peak_rss_mib']:.3f}"
        virtual = "n/a" if row["arena_virtual_s"] is None else f"{row['arena_virtual_s']:.6f}"
        lines.append(f"| {rank} | {name} | {row['status']} | {row['bytes']} | "
                     f"{row['seconds'] * 1000:.3f} | {speed} | {peak} | {row['instructions'] or 'n/a'} | {virtual} |")
    errors = sum(row["measurement_error"] is not None for row in report["cases"])
    if errors:
        lines.append(f"\nMeasurement errors: {errors} (per-case details in JSON).")
    return "\n".join(lines)


def self_test():
    assert latency_summary(range(1, 101)) == {"p50": 50, "p90": 90, "p99": 99, "max": 100}
    full = "6000000000;;instructions:u;1400000000;100.00;;"
    assert instruction_count(full) == (6_000_000_000, "instructions:u")
    for invalid in ("", full.replace("100.00", "20.00"), full.replace("6000000000", "<not counted>"),
                    full.replace("100.00", "unknown"), full + "\n" + full):
        assert instruction_count(invalid) == (None, None)
    # Python acts as the checker, executing each synthetic case as a tiny program.
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for name, code in (("bad/nested/reject", 1), ("good/accept", 0)):
            path = root / (name + ".ndjson")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"raise SystemExit({code})", encoding="utf-8")
        report, rc = profile(sys.executable, root, 2, 10, 2)
        assert rc == 0 and report["total_tests"] == 2 and len(report["top"]) == 2
        assert report["status_counts"] == {"PASS": 2}
        assert report["latency_s"]["max"] == report["top"][0]["seconds"]
        assert all(row["bytes"] and row["mib_per_s"] > 0 for row in report["cases"])

        # DECLINED and FALSE_REJECT must return rc == 1 (never silently exit 0)
        decline_case = root / "good/decline.ndjson"
        decline_case.write_text("raise SystemExit(2)", encoding="utf-8")
        report_dec, rc_dec = profile(sys.executable, root, 2, 10, 2)
        assert rc_dec == 1 and report_dec["status_counts"] == {"PASS": 2, "DECLINED": 1}
        reject_case = root / "good/reject.ndjson"
        reject_case.write_text("raise SystemExit(1)", encoding="utf-8")
        report_rej, rc_rej = profile(sys.executable, root, 2, 10, 2)
        assert rc_rej == 1 and report_rej["status_counts"] == {"PASS": 2, "DECLINED": 1, "FALSE_REJECT": 1}

        if sys.platform.startswith("linux") or os.name == "nt":
            assert all(row["peak_rss_mib"] > 0 for row in report_rej["cases"])
            heavy = root / "good/accept.ndjson"
            heavy.write_text("buf = bytearray(32 * 1024**2)", encoding="utf-8")
            separate, _ = profile(sys.executable, root, 2, 10, 2)
            peaks = {row["path"]: row["peak_rss_mib"] for row in separate["cases"]}
            assert peaks["good/accept.ndjson"] > peaks["good/reject.ndjson"] + 16, peaks
        assert all(row["instructions"] is None and row["arena_virtual_s"] is None for row in report_rej["cases"])
        assert "Slowest 2 cases" in markdown(report_rej)
        target = root / "bad/error.ndjson"
        for code, expected in ((0, "UNSOUND_FALSE_ACCEPT"), (7, "CRASH(7)")):
            target.write_text(f"raise SystemExit({code})", encoding="utf-8")
            report, rc = profile(sys.executable, root, 2, 10, 1)
            assert rc == 1 and report["status_counts"][expected] == 1
        target.write_text("import time; time.sleep(10)", encoding="utf-8")
        report, rc = profile(sys.executable, root, 2, 0.1, 1)
        assert rc == 1 and report["status_counts"]["TIMEOUT"] >= 1
        timed_out = next(row for row in report["cases"] if row["path"] == "bad/error.ndjson")
        assert timed_out["status"] == "TIMEOUT" and timed_out["exit_code"] is None
        if sys.platform.startswith("linux"):
            assert timed_out["peak_rss_mib"] is None or timed_out["peak_rss_mib"] > 0
            target.write_text("import os, signal; os.kill(os.getpid(), signal.SIGTERM)", encoding="utf-8")
            report, rc = profile(sys.executable, root, 2, 10, 1)
            assert rc == 1 and report["status_counts"].get("CRASH(-15)") == 1
            # Exercise the real GNU time wrapper and CLI with a deterministic perf stand-in.
            checker = root / "checker"
            checker.write_text("#!/bin/sh\n[ \"$1 $2 $3\" = '--strict-arena --threads 4' ] || exit 7\n"
                               "case \"$4\" in */bad/*) exit 1;; *) exit 0;; esac\n", encoding="utf-8")
            checker.chmod(0o755)
            perf = root / "perf"
            perf.write_text("#!/bin/sh\nwhile [ \"$1\" != '-o' ]; do shift; done\n"
                            "printf '6000000000;;instructions;10;100.00;;\\n' > \"$2\"\nshift 3\nexec \"$@\"\n", encoding="utf-8")
            perf.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"])
            cmd = [sys.executable, __file__, "--bin", str(checker), "--tests", str(root), "--threads", "4",
                   "--strict-arena", "--perf-instructions", "--jobs", "2", "--json"]
            data = json.loads(subprocess.check_output(cmd, env=env))
            assert data["threads"] == 4 and data["jobs"] == 2 and data["status_counts"] == {"PASS": 5}
            assert all(r["instructions"] == 6_000_000_000 and r["arena_virtual_s"] == 1 for r in data["cases"])
            perf.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            denied = subprocess.run(cmd, env=env, capture_output=True)
            assert denied.returncode == 1
            data = json.loads(denied.stdout)
            assert data["status_counts"] == {"MEASUREMENT_ERROR": 5}
            assert all(r["exit_code"] is None and r["instructions"] is None for r in data["cases"])
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default="./target/release/sieve", help="checker executable")
    parser.add_argument("--tests", type=Path, default=Path.home() / "arena-assets",
                        help="directory containing bad/ and good/")
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--threads", type=int, help="worker threads per checker (0 = auto; omitted uses checker default)")
    parser.add_argument("--perf-instructions", action="store_true", help="run Linux perf stat around GNU time and the checker")
    parser.add_argument("--strict-arena", action="store_true", help="pass --strict-arena to the checker")
    parser.add_argument("--timeout", type=float, default=30, help="seconds per case")
    parser.add_argument("--top", type=int, default=20, help="maximum rows in the ranking")
    parser.add_argument("--json", nargs="?", const="-", metavar="FILE",
                        help="write JSON to stdout, or to FILE alongside the Markdown report")
    parser.add_argument("--self-test", action="store_true", help="run synthetic checker tests")
    args = parser.parse_args()
    if args.jobs < 1 or args.top < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--jobs, --top and --timeout must be positive finite values")
    if args.threads is not None and args.threads < 0:
        parser.error("--threads must be a non-negative integer")
    if args.self_test:
        self_test()
        return 0
    checker = shutil.which(os.path.expanduser(args.bin))
    if checker is None:
        parser.error(f"checker executable not found: {args.bin}")
    try:
        report, rc = profile(checker, args.tests.expanduser(), args.jobs, args.timeout, args.top,
                             args.threads, args.perf_instructions, args.strict_arena)
        if args.json == "-":
            print(json.dumps(report, indent=2))
        else:
            if args.json is not None:
                Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(markdown(report))
        return rc
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
