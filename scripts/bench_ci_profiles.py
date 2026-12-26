#!/usr/bin/env python3
"""Compare CI test profiles on one Linux runner with private, initially empty targets."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = "release-fast-no-lto"
PROFILES = ("release", PREFLIGHT)
STAGES = {
    "workspace": ["--workspace"],
    "force-iter-lib": ["--features", "force-iter", "-p", "flk-kernel", "--lib"],
    "force-iter-tests": [
        "--features", "force-iter",
        "--test", "unit_kernel_v2", "--test", "redteam_soundness_m4",
        "--test", "unit_quot_inductive", "--test", "unit_session_incremental",
    ],
}


def command(profile, stage):
    # Keep this override local to each cargo invocation. Never modify Cargo.toml.
    argv = ["cargo", "test", "--locked", "--profile"]
    if profile == PREFLIGHT:
        argv += ["release-fast", "--config", 'profile.release-fast.lto="off"',
                 "--config", "profile.release-fast.codegen-units=16"]
    else:
        argv.append(profile)
    return argv + STAGES[stage]


def preflight():
    check_recipe()
    env = dict(os.environ, CARGO_TARGET_DIR=str(ROOT / "target" / "ci-preflight"))
    for stage in STAGES:
        argv = command(PREFLIGHT, stage)
        print(PREFLIGHT, *argv, flush=True)
        subprocess.run(argv, cwd=ROOT, env=env, check=True)


def inventory(log):
    """Keep suite boundaries, duplicate names and ignored status. Reject incomplete logs."""
    suites = []
    passed = 0
    cases = []
    for line in log.splitlines():
        result = re.fullmatch(r"test (.+) \.\.\. (ok|ignored)(?:, .*)?", line)
        if result:
            cases.append(result.groups())
        elif line.startswith("test result:"):
            totals = re.match(
                r"test result: ok\. (\d+) passed; 0 failed; (\d+) ignored; "
                r"0 measured; 0 filtered out;", line
            )
            if not totals:
                raise ValueError(line)
            counts = tuple(sum(status == s for _, status in cases) for s in ("ok", "ignored"))
            if counts != tuple(map(int, totals.groups())):
                raise ValueError(f"partial test inventory {counts} for {line}")
            passed += counts[0]
            suites.append(sorted(cases))
            cases = []
    if cases or not passed:
        raise ValueError("incomplete output or no passing tests")
    return sorted(suites)


def check_recipe():
    # Keep the comparator aligned with the actual CI commands without executing workflow text.
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    actual = []
    for line in workflow.replace("\\\n", " ").splitlines():
        command = line.strip().removeprefix("run: ").split()
        if command[:2] == ["cargo", "test"]:
            actual.append(sorted(command[2:]))
    expected = [sorted(["--release", "--locked", *args]) for args in STAGES.values()]
    if actual != expected:
        raise ValueError("CI test recipe changed; review the comparison stages")


def self_test():
    check_recipe()
    for stage, flags in STAGES.items():
        for profile in ("release", "release-fast"):
            assert command(profile, stage) == ["cargo", "test", "--locked", "--profile", profile, *flags]
        preview = command(PREFLIGHT, stage)
        assert preview[4] == "release-fast" and preview[5:9] == [
            "--config", 'profile.release-fast.lto="off"', "--config", "profile.release-fast.codegen-units=16"
        ] and preview[9:] == flags
    sample = ("test a ... ok\ntest b ... ignored, needs assets\n"
              "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out;\n")
    assert inventory(sample) == inventory(sample.replace("test a ... ok\n", "").replace(
        "test result:", "test a ... ok\ntest result:"))
    assert inventory(sample) != inventory(sample.replace("test a ", "test c "))
    assert inventory(sample) != inventory(sample.replace("a ... ok", "b ... ok").replace(
        "b ... ignored", "a ... ignored"))
    for bad in ("", sample.split("test result")[0], sample.replace("1 passed", "2 passed"),
                sample.replace("0 failed", "1 failed"), sample.replace("0 filtered", "1 filtered")):
        try:
            inventory(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("CI commands, case identities, ignored tests and incomplete runs checked")


def measure(out, target, mode, profile, stage):
    prefix = out / f"{mode}-{profile}-{stage}"
    argv = command(profile, stage)
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_TERM_COLOR="never",
               CARGO_NET_OFFLINE="true", LC_ALL="C")
    print(mode, *argv, flush=True)
    start = time.monotonic()
    with prefix.with_suffix(".log").open("wb") as log:
        subprocess.run(["/usr/bin/time", "-f", "%U %S %M", "-o", str(prefix.with_suffix(".time")),
                        *argv], cwd=ROOT, env=env, stdout=log, check=True)
    elapsed = time.monotonic() - start
    user, system, rss = prefix.with_suffix(".time").read_text().split()
    cases = inventory(prefix.with_suffix(".log").read_text(encoding="utf-8"))
    statuses = [status for suite in cases for _, status in suite]
    row = dict(mode=mode, profile=profile, stage=stage, command=argv, wall_s=round(elapsed, 3),
               cpu_s=round(float(user) + float(system), 3), max_rss_kib=int(rss),
               passed=statuses.count("ok"), ignored=statuses.count("ignored"))
    print(json.dumps(row), flush=True)
    return row, cases


def compare(out, reverse, thin=False):
    check_recipe()
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "rustc": subprocess.check_output(["rustc", "-vV"], cwd=ROOT, text=True).strip(),
        "cargo": subprocess.check_output(["cargo", "-V"], cwd=ROOT, text=True).strip(),
        "measurements": [], "matched": False,
    }

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    save()
    subprocess.run(["cargo", "fetch", "--locked"], cwd=ROOT, check=True)
    reference = {}
    profiles = ("release", "release-fast") if thin else PROFILES
    order = profiles[::-1] if reverse else profiles
    with tempfile.TemporaryDirectory() as scratch:
        for mode in ("cold", "warm"):
            for profile in order:
                rows = []
                for stage in STAGES:
                    row, cases = measure(out, Path(scratch) / profile, mode, profile, stage)
                    rows.append(row)
                    report["measurements"].append(row)
                    save()
                    if cases != reference.setdefault(stage, cases):
                        raise ValueError(f"test inventory changed in {mode} {profile} {stage}")
                print(f"{mode} {profile} total: {sum(r['wall_s'] for r in rows):.3f}s", flush=True)
            order = order[::-1]
    report["matched"] = True
    save()
    print("All four runs matched by stage, suite contents, case name and status.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--self-test", action="store_true")
    action.add_argument("--preflight", action="store_true", help="run only the no-LTO test suite")
    action.add_argument("--out", type=Path, help="new output directory for paired report and logs")
    parser.add_argument("--reverse", action="store_true", help="start with the candidate")
    parser.add_argument("--thin", action="store_true", help="compare unmodified release-fast instead")
    args = parser.parse_args()
    if (args.thin or args.reverse) and not args.out:
        parser.error("--thin and --reverse require --out")
    if args.self_test:
        self_test()
    elif args.preflight:
        preflight()
    else:
        compare(args.out.resolve(), args.reverse, args.thin)
