#!/usr/bin/env python3
"""Compare CI test profiles on one Linux runner with private, initially empty targets."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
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
VALUE_FLAGS = frozenset({
    "--features", "-F", "-p", "--package", "--test", "--bin", "--example",
    "--bench", "--profile", "--target", "--manifest-path", "--config",
    "--target-dir", "-j", "--jobs",
})
ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def command(profile, stage):
    # Keep this override local to each cargo invocation. Never modify Cargo.toml.
    argv = ["cargo", "test", "--locked", "--profile"]
    if profile == PREFLIGHT:
        argv += ["release-fast", "--config", 'profile.release-fast.lto="off"',
                 "--config", "profile.release-fast.codegen-units=16"]
    else:
        argv.append(profile)
    return argv + STAGES[stage]


def clean_cargo_env(extra, *, scrub_all_profiles):
    """Strip ambient Cargo profile/incremental env vars that could silently alter builds."""
    prefix = "CARGO_PROFILE_" if scrub_all_profiles else "CARGO_PROFILE_RELEASE_FAST_"
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(prefix) and k != "CARGO_INCREMENTAL"
    }
    env.update(extra)
    return env


def normalize_cargo_test_args(tokens):
    """Normalize cargo test flags into sorted (flag, value) pairs so values stay bound to flags."""
    pairs = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            pairs.append(("--", " ".join(tokens[i + 1:])))
            break
        if tok.startswith("-") and "=" in tok:
            flag, val = tok.split("=", 1)
            pairs.append((flag, val))
            i += 1
        elif tok in VALUE_FLAGS and i + 1 < len(tokens):
            pairs.append((tok, tokens[i + 1]))
            i += 2
        else:
            pairs.append((tok, ""))
            i += 1
    return tuple(sorted(pairs))


def extract_cargo_test_commands(workflow_text):
    """Extract normalized `cargo test` commands from workflow YAML without executing shell text."""
    found = []
    for raw_line in workflow_text.replace("\\\n", " ").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("run:"):
            stripped = stripped[4:].strip()
            if stripped in ("|", ">", "|-", ">-"):
                continue
        for segment in re.split(r"&&|;", stripped):
            segment = segment.strip()
            if not segment:
                continue
            try:
                tokens = shlex.split(segment)
            except ValueError:
                continue
            idx = 0
            while idx < len(tokens) and ENV_ASSIGN_RE.match(tokens[idx]):
                idx += 1
            if tokens[idx:idx + 2] == ["cargo", "test"]:
                found.append(normalize_cargo_test_args(tokens[idx + 2:]))
    return found


def check_release_fast_profile(cargo_toml_text):
    """Verify `[profile.release-fast]` exists and inherits from `release`."""
    in_section = False
    found_section = False
    for raw_line in cargo_toml_text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            in_section = line == "[profile.release-fast]"
            if in_section:
                found_section = True
            continue
        if in_section and re.fullmatch(r'inherits\s*=\s*"release"', line):
            return
    if not found_section:
        raise ValueError("Cargo.toml is missing [profile.release-fast]")
    raise ValueError('Cargo.toml [profile.release-fast] must set inherits = "release"')


def preflight():
    check_recipe()
    env = clean_cargo_env(
        {"CARGO_TARGET_DIR": str(ROOT / "target" / "ci-preflight")},
        scrub_all_profiles=False,
    )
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


def check_recipe(workflow_text=None, cargo_toml_text=None):
    # Keep the comparator aligned with the actual CI commands without executing workflow text.
    if workflow_text is None:
        workflow_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    if cargo_toml_text is None:
        cargo_toml_text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    check_release_fast_profile(cargo_toml_text)
    actual = extract_cargo_test_commands(workflow_text)
    expected = [
        (stage, normalize_cargo_test_args(["--release", "--locked", *stage_args]))
        for stage, stage_args in STAGES.items()
    ]
    missing = [(stage, exp) for stage, exp in expected if exp not in actual]
    if missing:
        raise ValueError(
            "CI test recipe changed; review the comparison stages.\n"
            f"  missing:  {missing}\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}"
        )


def self_test():
    # Test check_recipe() on synthetic fixtures so unrelated ci.yml edits do not break selftest.
    good_toml = '[profile.release]\nopt-level = 3\n[profile.release-fast]\ninherits = "release"\nlto = "thin"\n'
    good_ci = "\n".join([
        'run: RUSTFLAGS="-D warnings" cargo test --no-default-features --features minimal-tcb -p flk-kernel --lib --release --locked',
        "run: cargo test --workspace --release --locked && echo ok",
        "  cargo test --release --locked --features force-iter -p flk-kernel --lib",
        "  cargo test --release --locked --features force-iter \\",
        "    --test unit_kernel_v2 --test redteam_soundness_m4 \\",
        "    --test unit_quot_inductive --test unit_session_incremental",
    ])
    check_recipe(good_ci, good_toml)

    # Swapped option values must NOT match.
    swapped_ci = good_ci.replace("--features force-iter -p flk-kernel", "--features flk-kernel -p force-iter")
    for bad_wf, bad_toml in (
        (swapped_ci, good_toml),
        (good_ci.replace("--test unit_session_incremental", ""), good_toml),
        (good_ci, "[profile.release]\nopt-level = 3\n"),
        (good_ci, '[profile.release-fast]\ninherits = "dev"\n'),
    ):
        try:
            check_recipe(bad_wf, bad_toml)
        except ValueError:
            continue
        raise AssertionError("check_recipe unexpectedly accepted invalid fixture")

    # Verify ambient CARGO_PROFILE_* / CARGO_INCREMENTAL scrubbing.
    orig_env = os.environ.copy()
    try:
        os.environ["CARGO_PROFILE_RELEASE_LTO"] = "off"
        os.environ["CARGO_PROFILE_RELEASE_FAST_LTO"] = "fat"
        os.environ["CARGO_INCREMENTAL"] = "1"
        full_clean = clean_cargo_env({"CARGO_TARGET_DIR": "t"}, scrub_all_profiles=True)
        assert "CARGO_PROFILE_RELEASE_LTO" not in full_clean
        assert "CARGO_PROFILE_RELEASE_FAST_LTO" not in full_clean
        assert "CARGO_INCREMENTAL" not in full_clean
        pre_clean = clean_cargo_env({"CARGO_TARGET_DIR": "t"}, scrub_all_profiles=False)
        assert "CARGO_PROFILE_RELEASE_FAST_LTO" not in pre_clean
        assert "CARGO_INCREMENTAL" not in pre_clean
    finally:
        os.environ.clear()
        os.environ.update(orig_env)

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
    print("CI commands, recipe fixtures, env scrubbing, case identities, ignored tests and incomplete runs checked")


def measure(out, target, mode, profile, stage):
    prefix = out / f"{mode}-{profile}-{stage}"
    argv = command(profile, stage)
    env = clean_cargo_env(
        {
            "CARGO_TARGET_DIR": str(target),
            "CARGO_TERM_COLOR": "never",
            "CARGO_NET_OFFLINE": "true",
            "LC_ALL": "C",
        },
        scrub_all_profiles=True,
    )
    print(mode, *argv, flush=True)
    start = time.monotonic()
    with prefix.with_suffix(".log").open("wb") as log:
        subprocess.run(["/usr/bin/time", "-f", "%U %S %M", "-o", str(prefix.with_suffix(".time")),
                        "--", *argv], cwd=ROOT, env=env, stdout=log, check=True)
    elapsed = time.monotonic() - start
    user, system, rss = prefix.with_suffix(".time").read_text().split()
    cases = inventory(prefix.with_suffix(".log").read_text(encoding="utf-8"))
    statuses = [status for suite in cases for _, status in suite]
    row = dict(mode=mode, profile=profile, stage=stage, command=argv, wall_s=round(elapsed, 3),
               cpu_s=round(float(user) + float(system), 3), max_rss_kib=int(rss),
               passed=statuses.count("ok"), ignored=statuses.count("ignored"))
    print(json.dumps(row), flush=True)
    return row, cases


def compare(out, reverse, thin=False, scratch_dir=None):
    if not os.access("/usr/bin/time", os.X_OK):
        raise SystemExit("error: /usr/bin/time (GNU time) is required for --out comparisons")
    check_recipe()
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "rustflags": os.environ.get("RUSTFLAGS", ""),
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
    with tempfile.TemporaryDirectory(dir=scratch_dir) as scratch:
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
    parser.add_argument("--scratch-dir", type=Path, default=None, help="parent directory for temporary target dirs")
    args = parser.parse_args()
    if (args.thin or args.reverse or args.scratch_dir is not None) and not args.out:
        parser.error("--thin, --reverse, and --scratch-dir require --out")
    if args.out is not None and args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    try:
        if args.self_test:
            self_test()
        elif args.preflight:
            preflight()
        else:
            scratch = str(args.scratch_dir.resolve()) if args.scratch_dir is not None else None
            compare(args.out.resolve(), args.reverse, args.thin, scratch_dir=scratch)
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode or 1)
