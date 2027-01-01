#!/usr/bin/env python3
"""Discover and execute --self-test across Python scripts in a directory."""

import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


def write_mock_checker(root: Path, name: str, source: str) -> Path:
    """Launch a temporary Python checker through the current interpreter."""
    script = (root / f"{name}.py").resolve()
    script.write_text(source, encoding="utf-8", newline="\n")
    if sys.platform == "win32":
        launcher = script.with_suffix(".cmd")
        launcher.write_text(f'@"{sys.executable}" "%~dp0{script.name}" %*\n', encoding="utf-8")
    else:
        launcher = script.with_suffix(".sh")
        launcher.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n',
            encoding="utf-8", newline="\n",
        )
        launcher.chmod(0o755)
    return launcher


def _last_line(stderr: str | None, stdout: str | None) -> str:
    text = (stderr or "").strip() or (stdout or "").strip()
    return text.splitlines()[-1].strip() if text else ""


def _md_cell(value: object) -> str:
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def _normalize_excludes(names: list[str]) -> set[str]:
    excluded = {Path(__file__).name}
    for raw in names:
        item = Path(raw).name
        if item:
            excluded.add(item if item.endswith(".py") else f"{item}.py")
    return excluded


def run_suite(scripts_dir: Path, timeout: float, excludes: list[str]) -> dict[str, object]:
    excluded = _normalize_excludes(excludes)
    results: list[dict[str, object]] = []
    passed = failed = skipped = 0
    total_start = time.monotonic()

    for script_path in sorted(scripts_dir.glob("*.py"), key=lambda p: p.name):
        if not script_path.is_file() or script_path.name in excluded:
            continue
        try:
            source = script_path.resolve().read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            failed += 1
            results.append({"script": script_path.name, "status": "ERROR", "seconds": 0.0, "detail": str(exc)})
            continue
        if "--self-test" not in source:
            skipped += 1
            continue

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path), "--self-test"],
                shell=False,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
            elapsed = round(time.monotonic() - t0, 3)
            if proc.returncode == 0:
                status, detail = "PASS", ""
                passed += 1
            else:
                status = f"FAIL({proc.returncode})"
                detail = _last_line(proc.stderr, proc.stdout)
                failed += 1
        except subprocess.TimeoutExpired:
            elapsed = round(time.monotonic() - t0, 3)
            status, detail = "TIMEOUT", f"timed out after {timeout:g}s"
            failed += 1
        except OSError as exc:
            elapsed = round(time.monotonic() - t0, 3)
            status, detail = "ERROR", str(exc)
            failed += 1
        results.append({"script": script_path.name, "status": status, "seconds": elapsed, "detail": detail})

    total_s = round(time.monotonic() - total_start, 3)
    return {
        "scripts_dir": str(scripts_dir),
        "ok": failed == 0,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "total_s": total_s,
        "results": results,
    }


def render_markdown(report: dict[str, object]) -> str:
    state = "PASS" if report["ok"] else "FAIL"
    lines = [
        f"Scripts self-test: {state} (passed={report['passed']}, failed={report['failed']}, "
        f"skipped={report['skipped']}, total_s={report['total_s']:.3f})",
        "",
        "| Script | Status | Seconds | Detail |",
        "|---|---|---:|---|",
    ]
    for row in report["results"]:
        lines.append(
            f"| {_md_cell(row['script'])} | {_md_cell(row['status'])} | "
            f"{row['seconds']:.3f} | {_md_cell(row['detail'])} |"
        )
    return "\n".join(lines)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def self_test() -> None:
    self_path = str(Path(__file__).resolve())
    with TemporaryDirectory() as tmp:
        d = Path(tmp).resolve()
        stub_src = "import sys\nprint(sys.argv[1:])\nsys.exit(7)\n"
        fixtures = d / "checker with spaces"
        fixtures.mkdir()
        checker = write_mock_checker(fixtures, "stub", stub_src)
        if sys.platform == "win32":
            # On Windows, CreateProcessW runs `.cmd` targets via `cmd.exe /c <cmdline>`
            # without outer quotes; cmd.exe's legacy quoting rule strips the first and
            # last `"` when both argv[0] and the final argument are quoted. Test spaced
            # path and spaced arg independently, plus the combined case via `cmd /s /c`.
            p_dir = subprocess.run([str(checker), "--input", "ab"], capture_output=True, text=True, timeout=5)
            _check(p_dir.returncode == 7 and p_dir.stdout.strip() == "['--input', 'ab']",
                   f"launcher lost spaced path or exit code: {p_dir}")
            plain_dir = d / "checker_nospace"
            plain_dir.mkdir()
            checker_plain = write_mock_checker(plain_dir, "stub", stub_src)
            if " " not in str(checker_plain):
                p_arg = subprocess.run(
                    [str(checker_plain), "--input", "a b"], capture_output=True, text=True, timeout=5
                )
                _check(p_arg.returncode == 7 and p_arg.stdout.strip() == "['--input', 'a b']",
                       f"launcher lost spaced argument or exit code: {p_arg}")
            p_both = subprocess.run(
                f'cmd.exe /s /c ""{checker}" --input "a b""',
                capture_output=True, text=True, timeout=5,
            )
            _check(p_both.returncode == 7 and p_both.stdout.strip() == "['--input', 'a b']",
                   f"launcher lost spaced path+arg via cmd /s /c: {p_both}")
        else:
            proc = subprocess.run([str(checker), "--input", "a b"], capture_output=True, text=True, timeout=5)
            _check(proc.returncode == 7 and proc.stdout.strip() == "['--input', 'a b']",
                   f"launcher lost arguments or exit code: {proc}")
        (d / "a_pass.py").resolve().write_text(
            "import sys\nif '--self-test' in sys.argv:\n    print('ok')\n", encoding="utf-8"
        )
        (d / "b_fail.py").resolve().write_text(
            "import sys\nif '--self-test' in sys.argv:\n    print('line1\\nbad|err', file=sys.stderr)\n    sys.exit(3)\n",
            encoding="utf-8",
        )
        (d / "c_timeout.py").resolve().write_text(
            "import sys, time\nif '--self-test' in sys.argv:\n    time.sleep(5)\n", encoding="utf-8"
        )
        (d / "d_skip.py").resolve().write_text("print('helper only')\n", encoding="utf-8")

        base = [sys.executable, self_path, "--scripts-dir", str(d), "--timeout", "0.2"]

        r1 = subprocess.run(base, shell=False, capture_output=True, text=True, errors="replace")
        _check(r1.returncode == 0, f"normal exit={r1.returncode}: {r1.stderr}")
        _check("Script | Status | Seconds | Detail" in r1.stdout, "missing markdown header")
        _check("PASS" in r1.stdout and "FAIL(3)" in r1.stdout and "TIMEOUT" in r1.stdout, "missing status rows")
        _check("bad\\|err" in r1.stdout and "d_skip.py" not in r1.stdout, "pipe escape or skip check failed")

        r2 = subprocess.run([*base, "--json"], shell=False, capture_output=True, text=True, errors="replace")
        _check(r2.returncode == 0, f"json exit={r2.returncode}: {r2.stderr}")
        data = json.loads(r2.stdout)
        _check(data["ok"] is False and data["passed"] == 1 and data["failed"] == 2 and data["skipped"] == 1,
               f"unexpected json summary: {data}")
        _check(len(data["results"]) == 3, f"unexpected results len: {len(data['results'])}")

        r3 = subprocess.run([*base, "--strict"], shell=False, capture_output=True, text=True, errors="replace")
        _check(r3.returncode == 1, f"strict exit={r3.returncode}, expected 1")

        r4 = subprocess.run(
            [*base, "--exclude", "b_fail", "c_timeout.py", "--strict", "--json"],
            shell=False, capture_output=True, text=True, errors="replace",
        )
        _check(r4.returncode == 0, f"exclude strict exit={r4.returncode}: {r4.stderr}")
        d4 = json.loads(r4.stdout)
        _check(d4["ok"] is True and d4["passed"] == 1 and d4["failed"] == 0 and d4["skipped"] == 1,
               f"unexpected exclude summary: {d4}")

        for bad in (
            ["--scripts-dir", str(d / "missing")],
            ["--scripts-dir", str(d), "--timeout", "0"],
            ["--scripts-dir", str(d), "--timeout", "nan"],
        ):
            rb = subprocess.run(
                [sys.executable, self_path, *bad],
                shell=False, capture_output=True, text=True, errors="replace",
            )
            _check(rb.returncode == 2, f"expected exit 2 for {bad}, got {rb.returncode}")
    print("Self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="directory containing scripts to test")
    parser.add_argument("--timeout", type=float, default=30.0,
                        help="per-script timeout in seconds (default: 30.0)")
    parser.add_argument("--exclude", action="extend", nargs="+", default=[], metavar="NAME",
                        help="script name(s) to exclude (with or without .py)")
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any script fails")
    parser.add_argument("--self-test", action="store_true", help="run built-in self-test")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return 0
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite number > 0")
    scripts_dir = args.scripts_dir.resolve()
    if not scripts_dir.is_dir():
        parser.error("--scripts-dir must be an existing directory")

    report = run_suite(scripts_dir, args.timeout, args.exclude)
    print(json.dumps(report, ensure_ascii=False) if args.json else render_markdown(report))
    return int(args.strict and not report["ok"])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
