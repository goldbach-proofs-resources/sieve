#!/usr/bin/env python3
"""NDJSON v3.1.0 multi-kernel differential fuzzing CI gate (Anneal quorum contracts)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

try:
    import resource
except ImportError:
    resource = None

OPS = ("bad_bvar", "dup_id", "swap_level_params", "corrupt_nat", "drop_decl", "bad_tag")
DEFAULT_PERMITTED_AXIOMS = ("propext", "Classical.choice", "Quot.sound")
NANODA_STACK_TARGET_BYTES = 16 * 1024 * 1024 * 1024  # 16 GiB
PROFILE_CANDIDATES = {
    "official": ("official", "lean4lean", "lean4checker"),
    "nanoda": ("nanoda_bin", "nanoda"),
    "con-ron": ("con-ron",),
}
FLK_PROFILES = {
    "flk-1t": ["--threads=1"],
    "flk-4t": ["--threads=4"],
    "flk-builtins": ["--threads=4", "--verify-builtins"],
}
PANIC_CASE_SENSITIVE = ("PANIC at", "SIGABRT", "SIGSEGV", "SIGBUS")
PANIC_CASE_INSENSITIVE = (
    "panicked at",
    "stack overflow",
    "has overflowed its stack",
    "fatal runtime error",
)
DIVERGENCE_REPRO_KINDS = frozenset({
    "UNSOUND_DIVERGENCE",
    "CRASH",
    "TIMEOUT",
    "FALSE_REJECT",
    "VERDICT_DIVERGENCE",
    "AXIOM_DIVERGENCE",
})


@dataclass(frozen=True)
class OracleSpec:
    name: str
    profile: str
    cmd: str
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecVerdict:
    rc: int | None
    status: str  # ACCEPT | REJECT | DECLINE | CRASH | TIMEOUT
    timed_out: bool
    crashed: bool
    panic_marker: str | None
    axioms: list[str] | None
    sorry_declarations: list[str] | None
    attempts: int = 1
    stack_retried: bool = False
    stderr_excerpt: str = ""


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def resolve_bin(raw: str | None, label: str, parser: argparse.ArgumentParser) -> str | None:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_file():
        return str(p.resolve())
    found = shutil.which(raw)
    if found:
        return str(Path(found).resolve())
    parser.error(f"{label} not found: {raw}")
    return None


def infer_profile(name_or_cmd: str) -> str:
    stem = Path(name_or_cmd).stem.lower()
    raw = name_or_cmd.strip().lower()
    for token in (raw, stem):
        if token in ("nanoda", "nanoda_bin"):
            return "nanoda"
        if token in ("con-ron", "con_ron"):
            return "con-ron"
        if token in ("official", "lean4lean", "lean4checker"):
            return "official"
        if token in ("sieve", "fast-lean-kernel", "flk") or token.startswith("flk-"):
            return "flk"
    return "generic"


def parse_oracle_bins(raw_specs: list[str], parser: argparse.ArgumentParser) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for spec in raw_specs:
        name, sep, raw_path = spec.partition("=")
        name, raw_path = name.strip(), raw_path.strip()
        if not sep or not name or not raw_path:
            parser.error(f"invalid --oracle-bin {spec!r}: expected NAME=PATH")
        if name in mapping:
            parser.error(f"duplicate --oracle-bin name: {name!r}")
        resolved = resolve_bin(raw_path, f"--oracle-bin {name}", parser)
        assert resolved is not None
        mapping[name] = resolved
    return mapping


def _find_profile_bin(profile: str, oracle_bins: dict[str, str], parser: argparse.ArgumentParser) -> str:
    if profile in oracle_bins:
        return oracle_bins[profile]
    for candidate in PROFILE_CANDIDATES[profile]:
        found = shutil.which(candidate)
        if found:
            return str(Path(found).resolve())
    parser.error(f"oracle profile {profile!r} binary not found on PATH (pass --oracle-bin {profile}=PATH)")
    raise AssertionError("unreachable")


def resolve_oracles(
    legacy_oracle: str | None,
    oracles_raw: str | None,
    oracle_bins: dict[str, str],
    bin_cmd: str,
    parser: argparse.ArgumentParser,
) -> list[OracleSpec]:
    specs: list[OracleSpec] = []
    seen_names: set[str] = set()

    def _add(spec: OracleSpec) -> None:
        if spec.name in seen_names:
            parser.error(f"duplicate oracle name: {spec.name!r}")
        seen_names.add(spec.name)
        specs.append(spec)

    if oracles_raw is not None:
        parts = [p.strip() for p in oracles_raw.split(",")]
        if not parts or any(not p for p in parts):
            parser.error("--oracles must be a non-empty comma-separated list")
        for part in parts:
            if "=" in part:
                name, _, raw_path = part.partition("=")
                name, raw_path = name.strip(), raw_path.strip()
                if not name or not raw_path:
                    parser.error(f"invalid --oracles entry {part!r}: expected NAME=PATH")
                cmd = resolve_bin(raw_path, f"--oracles {name}", parser)
                assert cmd is not None
                prof = infer_profile(name)
                if prof == "generic":
                    prof = infer_profile(cmd)
                extra = tuple(FLK_PROFILES.get(name, ()))
                _add(OracleSpec(name=name, profile=prof, cmd=cmd, extra_args=extra))
            elif part in PROFILE_CANDIDATES:
                cmd = _find_profile_bin(part, oracle_bins, parser)
                _add(OracleSpec(name=part, profile=part, cmd=cmd))
            elif part in FLK_PROFILES:
                cmd = oracle_bins.get(part, bin_cmd)
                _add(OracleSpec(name=part, profile="flk", cmd=cmd, extra_args=tuple(FLK_PROFILES[part])))
            else:
                cmd = oracle_bins.get(part) or resolve_bin(part, f"--oracles {part}", parser)
                assert cmd is not None
                name = part if part in oracle_bins else Path(cmd).stem
                _add(OracleSpec(name=name, profile=infer_profile(cmd), cmd=cmd))
    elif oracle_bins:
        for name, cmd in oracle_bins.items():
            prof = infer_profile(name)
            if prof == "generic":
                prof = infer_profile(cmd)
            extra = tuple(FLK_PROFILES.get(name, ()))
            _add(OracleSpec(name=name, profile=prof, cmd=cmd, extra_args=extra))

    if legacy_oracle is not None:
        cmd = resolve_bin(legacy_oracle, "--oracle", parser)
        assert cmd is not None
        name = "oracle" if "oracle" not in seen_names else "legacy_oracle"
        _add(OracleSpec(name=name, profile=infer_profile(cmd), cmd=cmd))

    return specs


def collect_corpus(corpus: Path, limit: int, parser: argparse.ArgumentParser) -> list[Path]:
    p = corpus.resolve()
    if p.is_file():
        files = [p]
    elif p.is_dir():
        files = sorted((f.resolve() for f in p.rglob("*.ndjson") if f.is_file()), key=str)
    else:
        parser.error(f"--corpus not found: {corpus}")
        return []
    if not files:
        parser.error(f"no .ndjson files found in {corpus}")
    return files[:limit]


def _raise_rlimit_stack_16g() -> None:
    if resource is None or os.name == "nt":
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
        if hard == resource.RLIM_INFINITY:
            target = NANODA_STACK_TARGET_BYTES
        else:
            target = min(hard, max(soft, NANODA_STACK_TARGET_BYTES))
        if target > soft or (soft != target and hard == resource.RLIM_INFINITY):
            resource.setrlimit(resource.RLIMIT_STACK, (target, hard))
    except (OSError, ValueError):
        pass


def _kill_proc_group(proc: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        try:
            proc.kill()
        except OSError:
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass


def run_isolated_process(
    argv: list[str],
    timeout: float,
    *,
    raise_stack: bool = False,
) -> tuple[int | None, bool, str, str]:
    kwargs: dict[str, object] = {
        "shell": False,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
        if raise_stack and resource is not None:
            kwargs["preexec_fn"] = _raise_rlimit_stack_16g

    try:
        proc = subprocess.Popen(argv, **kwargs)
    except OSError as exc:
        return -1, False, "", f"launch error: {exc}"

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, False, stdout or "", stderr or ""
    except subprocess.TimeoutExpired:
        _kill_proc_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
        return None, True, stdout or "", stderr or ""


def scan_panic_marker(stderr_text: str) -> str | None:
    if not stderr_text:
        return None
    for marker in PANIC_CASE_SENSITIVE:
        if marker in stderr_text:
            return marker
    lower = stderr_text.lower()
    for marker in PANIC_CASE_INSENSITIVE:
        if marker in lower:
            return marker
    return None


def _is_crash_returncode(rc: int | None) -> bool:
    if rc is None:
        return False
    if rc < 0 or rc >= 128 or rc > 2:
        return True
    if os.name == "nt" and rc == 3:
        return True
    return False


def _is_stack_overflow_crash(rc: int | None, stdout_text: str, stderr_text: str) -> bool:
    combined = f"{stderr_text}\n{stdout_text}".lower()
    if "stack overflow" in combined or "has overflowed its stack" in combined or "stack_overflow" in combined:
        return True
    if rc in (-11, 139):
        return True
    if rc in (-6, 134, 101) and "stack" in combined:
        return True
    return False


def _normalize_str_list(raw: object) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    cleaned = sorted({x.strip() for x in raw if isinstance(x, str) and x.strip()})
    return cleaned


def parse_json_metadata(stdout_text: str) -> tuple[list[str] | None, list[str] | None]:
    txt = stdout_text.strip()
    if not txt.startswith("{"):
        return None, None
    try:
        data = json.loads(txt)
    except ValueError:
        return None, None
    if not isinstance(data, dict):
        return None, None

    containers: list[dict] = []
    runs = data.get("runs")
    if isinstance(runs, list) and runs and isinstance(runs[0], dict):
        containers.append(runs[0])
    receipt = data.get("receipt")
    if isinstance(receipt, dict):
        containers.append(receipt)
    containers.append(data)

    axioms: list[str] | None = None
    sorry_decls: list[str] | None = None
    for c in containers:
        if axioms is None:
            for key in ("axioms", "used_axioms"):
                if key in c:
                    axioms = _normalize_str_list(c[key])
                    break
        if sorry_decls is None:
            for key in ("sorry_declarations", "sorries"):
                if key in c:
                    sorry_decls = _normalize_str_list(c[key])
                    break
    return axioms, sorry_decls


def probe_json_capabilities(cmd: str) -> tuple[bool, bool]:
    rc, timed_out, stdout, stderr = run_isolated_process([cmd, "--help"], timeout=5.0)
    if timed_out or rc != 0:
        return False, False
    help_text = f"{stdout}\n{stderr}"
    return "--json" in help_text, "--allowed-axioms" in help_text


def _classify_process_result(
    rc: int | None,
    timed_out: bool,
    stdout_text: str,
    stderr_text: str,
    attempts: int = 1,
    stack_retried: bool = False,
) -> ExecVerdict:
    if timed_out:
        return ExecVerdict(
            rc=None,
            status="TIMEOUT",
            timed_out=True,
            crashed=False,
            panic_marker=None,
            axioms=None,
            sorry_declarations=None,
            attempts=attempts,
            stack_retried=stack_retried,
            stderr_excerpt=stderr_text.strip()[-240:],
        )
    panic_marker = scan_panic_marker(stderr_text)
    crashed = _is_crash_returncode(rc) or panic_marker is not None
    if crashed:
        status = "CRASH"
    elif rc == 0:
        status = "ACCEPT"
    elif rc == 1:
        status = "REJECT"
    else:
        status = "DECLINE"
    axioms, sorry_decls = parse_json_metadata(stdout_text)
    return ExecVerdict(
        rc=rc,
        status=status,
        timed_out=False,
        crashed=crashed,
        panic_marker=panic_marker,
        axioms=axioms,
        sorry_declarations=sorry_decls,
        attempts=attempts,
        stack_retried=stack_retried,
        stderr_excerpt=stderr_text.strip()[-240:],
    )


def run_candidate(
    bin_cmd: str,
    ndjson_file: Path,
    timeout: float,
    caps: tuple[bool, bool],
    allowed_axioms: list[str] | None,
) -> ExecVerdict:
    supports_json, supports_allowed = caps
    argv = [bin_cmd, str(ndjson_file.resolve())]
    if supports_json:
        argv.append("--json")
    if allowed_axioms is not None and supports_allowed:
        argv.append(f"--allowed-axioms={','.join(allowed_axioms)}")
    rc, timed_out, stdout_text, stderr_text = run_isolated_process(argv, timeout)
    return _classify_process_result(rc, timed_out, stdout_text, stderr_text)


def _write_nanoda_config(cfg_path: Path, ndjson_file: Path, permitted_axioms: list[str], num_threads: int) -> None:
    cfg = {
        "use_stdin": False,
        "export_file_path": str(ndjson_file.resolve()),
        "num_threads": num_threads,
        "permitted_axioms": permitted_axioms,
        "unpermitted_axiom_hard_error": True,
        "nat_extension": True,
        "string_extension": True,
        "print_success_message": True,
        "print_axioms": True,
        "pp_to_stdout": False,
    }
    cfg_path.write_text(json.dumps(cfg, separators=(",", ":")) + "\n", encoding="utf-8")


def run_oracle(
    spec: OracleSpec,
    ndjson_file: Path,
    timeout: float,
    work_dir: Path,
    caps: tuple[bool, bool],
    allowed_axioms: list[str] | None,
) -> ExecVerdict:
    resolved_input = ndjson_file.resolve()
    if spec.profile == "nanoda":
        permitted = list(allowed_axioms) if allowed_axioms is not None else list(DEFAULT_PERMITTED_AXIOMS)
        cfg_path = (work_dir / f"nanoda_{spec.name}_1.json").resolve()
        _write_nanoda_config(cfg_path, resolved_input, permitted, num_threads=2)
        rc, timed_out, stdout_text, stderr_text = run_isolated_process([spec.cmd, str(cfg_path)], timeout)
        if not timed_out and _is_stack_overflow_crash(rc, stdout_text, stderr_text):
            retry_cfg = (work_dir / f"nanoda_{spec.name}_retry.json").resolve()
            _write_nanoda_config(retry_cfg, resolved_input, permitted, num_threads=1)
            rc2, to2, out2, err2 = run_isolated_process(
                [spec.cmd, str(retry_cfg)],
                timeout,
                raise_stack=True,
            )
            return _classify_process_result(rc2, to2, out2, err2, attempts=2, stack_retried=True)
        return _classify_process_result(rc, timed_out, stdout_text, stderr_text)

    if spec.profile == "con-ron":
        argv = [spec.cmd, "--jobs=2", str(resolved_input)]
        rc, timed_out, stdout_text, stderr_text = run_isolated_process(argv, timeout)
        return _classify_process_result(rc, timed_out, stdout_text, stderr_text)

    argv = [spec.cmd, *spec.extra_args, str(resolved_input)]
    supports_json, supports_allowed = caps
    if supports_json:
        argv.append("--json")
    if allowed_axioms is not None and supports_allowed:
        argv.append(f"--allowed-axioms={','.join(allowed_axioms)}")
    rc, timed_out, stdout_text, stderr_text = run_isolated_process(argv, timeout)
    return _classify_process_result(rc, timed_out, stdout_text, stderr_text)


def _save_repro(repro_dir: Path, raw_bytes: bytes, sha256_hex: str, op: str) -> str:
    repro_dir.mkdir(parents=True, exist_ok=True)
    safe_op = re.sub(r"[^A-Za-z0-9_-]", "_", op) or "case"
    dest = (repro_dir / f"{sha256_hex[:12]}_{safe_op}.ndjson").resolve()
    if not dest.exists():
        dest.write_bytes(raw_bytes)
    written_sha = sha256_file(dest)
    if written_sha != sha256_hex:
        raise RuntimeError(f"repro SHA-256 verification failed for {dest}")
    return str(dest)


def _evaluate_case(
    *,
    bin_cmd: str,
    bin_caps: tuple[bool, bool],
    oracles: list[OracleSpec],
    oracle_caps: dict[str, tuple[bool, bool]],
    input_path: Path,
    op: str,
    input_sha256: str,
    timeout: float,
    work_dir: Path,
    allowed_axioms: list[str] | None,
    repro_dir: Path | None,
) -> tuple[str | None, ExecVerdict, dict[str, ExecVerdict], str | None, str]:
    cand = run_candidate(bin_cmd, input_path, timeout, bin_caps, allowed_axioms)
    ores: dict[str, ExecVerdict] = {
        spec.name: run_oracle(spec, input_path, timeout, work_dir, oracle_caps[spec.cmd], allowed_axioms)
        for spec in oracles
    }

    any_oracle_reject = any(ov.status == "REJECT" for ov in ores.values())
    any_oracle_crash = any(ov.crashed for ov in ores.values())
    any_oracle_timeout = any(ov.timed_out for ov in ores.values())

    kind: str | None = None
    detail = ""

    # P0 unsound divergence always takes priority (never masked by another oracle crashing).
    if cand.status == "ACCEPT" and any_oracle_reject:
        kind = "UNSOUND_DIVERGENCE"
        rejectors = [name for name, ov in ores.items() if ov.status == "REJECT"]
        detail = f"candidate accepted while oracle(s) rejected: {', '.join(rejectors)}"
    elif cand.crashed or any_oracle_crash:
        kind = "CRASH"
        crashed_who = (["candidate"] if cand.crashed else []) + [
            name for name, ov in ores.items() if ov.crashed
        ]
        detail = f"crash/panic detected in {', '.join(crashed_who)}"
    elif cand.timed_out or any_oracle_timeout:
        kind = "TIMEOUT"
        to_who = (["candidate"] if cand.timed_out else []) + [
            name for name, ov in ores.items() if ov.timed_out
        ]
        detail = f"timeout in {', '.join(to_who)}"
    elif ores:
        statuses = {ov.status for ov in ores.values()}
        if cand.status == "REJECT" and "ACCEPT" in statuses:
            kind = "FALSE_REJECT"
            detail = "candidate rejected while oracle accepted"
        elif len(statuses | {cand.status}) > 1:
            kind = "VERDICT_DIVERGENCE"
            summary = ", ".join([f"bin={cand.status}"] + [f"{n}={ov.status}" for n, ov in ores.items()])
            detail = f"status divergence ({summary})"
        elif cand.status == "ACCEPT":
            # Compare normalized axioms and sorry declarations when JSON metadata is available.
            mismatch_msgs = []
            for name, ov in ores.items():
                if cand.axioms is not None and ov.axioms is not None and cand.axioms != ov.axioms:
                    mismatch_msgs.append(f"{name}.axioms={ov.axioms}!=bin={cand.axioms}")
                if (
                    cand.sorry_declarations is not None
                    and ov.sorry_declarations is not None
                    and cand.sorry_declarations != ov.sorry_declarations
                ):
                    mismatch_msgs.append(
                        f"{name}.sorry={ov.sorry_declarations}!=bin={cand.sorry_declarations}"
                    )
            oracle_ax_sets = {
                tuple(ov.axioms) for ov in ores.values() if ov.status == "ACCEPT" and ov.axioms is not None
            }
            oracle_sorry_sets = {
                tuple(ov.sorry_declarations)
                for ov in ores.values()
                if ov.status == "ACCEPT" and ov.sorry_declarations is not None
            }
            if len(oracle_ax_sets) > 1:
                mismatch_msgs.append("oracles disagree on axioms")
            if len(oracle_sorry_sets) > 1:
                mismatch_msgs.append("oracles disagree on sorry_declarations")
            if mismatch_msgs:
                kind = "AXIOM_DIVERGENCE"
                detail = "; ".join(mismatch_msgs)
            else:
                kind = "ACCEPTED_MUTANT"
                detail = "unanimous accept"
    elif cand.status == "ACCEPT":
        kind = "ACCEPTED_MUTANT"
        detail = "accepted mutant"

    repro_file: str | None = None
    if repro_dir is not None and kind in DIVERGENCE_REPRO_KINDS:
        repro_file = _save_repro(repro_dir, input_path.read_bytes(), input_sha256, op)

    return kind, cand, ores, repro_file, detail


def _build_finding(
    kind: str,
    source: Path,
    op: str,
    input_sha256: str,
    seed_sha256: str,
    cand: ExecVerdict,
    ores: dict[str, ExecVerdict],
    repro_file: str | None,
    detail: str,
) -> dict[str, object]:
    first_oracle_rc = next(iter(ores.values())).rc if ores else None
    oracle_map = {
        name: {
            "rc": ov.rc,
            "status": ov.status,
            "panic_marker": ov.panic_marker,
            "axioms": ov.axioms,
            "sorry_declarations": ov.sorry_declarations,
            "attempts": ov.attempts,
            "stack_retried": ov.stack_retried,
            "stderr_excerpt": ov.stderr_excerpt,
        }
        for name, ov in ores.items()
    }
    return {
        "kind": kind,
        "source": str(source),
        "op": op,
        "sha256": input_sha256,
        "seed_sha256": seed_sha256,
        "bin_rc": cand.rc,
        "oracle_rc": first_oracle_rc,
        "bin_status": cand.status,
        "bin_panic_marker": cand.panic_marker,
        "bin_axioms": cand.axioms,
        "bin_sorry_declarations": cand.sorry_declarations,
        "oracles": oracle_map,
        "repro_file": repro_file,
        "detail": detail,
    }


def run_fuzz(
    bin_cmd: str,
    corpus_files: list[Path],
    oracles: list[OracleSpec],
    count: int,
    seed: int,
    timeout: float,
    strict: bool,
    allow_equivalent: bool,
    *,
    allowed_axioms: list[str] | None = None,
    repro_dir: Path | None = None,
    check_seeds: bool = False,
) -> dict[str, object]:
    mutator = (Path(__file__).resolve().parent / "mutate_ndjson.py").resolve()
    bin_caps = probe_json_capabilities(bin_cmd)
    oracle_caps = {spec.cmd: probe_json_capabilities(spec.cmd) for spec in oracles}

    mutants_run = rejected = accepted = crashes = timeouts = unsound_divergences = 0
    verdict_divergences = axiom_divergences = seeds_checked = 0
    findings: list[dict[str, object]] = []
    seed_hashes: dict[str, str] = {}

    with TemporaryDirectory() as tmp:
        tmp_root = Path(tmp).resolve()
        for f_idx, src in enumerate(corpus_files):
            seed_sha = sha256_file(src)
            seed_hashes[str(src)] = seed_sha

            if check_seeds:
                seeds_checked += 1
                seed_work = (tmp_root / f"seed_{f_idx}").resolve()
                seed_work.mkdir(parents=True, exist_ok=True)
                kind, cand, ores, repro_file, detail = _evaluate_case(
                    bin_cmd=bin_cmd,
                    bin_caps=bin_caps,
                    oracles=oracles,
                    oracle_caps=oracle_caps,
                    input_path=src,
                    op="seed",
                    input_sha256=seed_sha,
                    timeout=timeout,
                    work_dir=seed_work,
                    allowed_axioms=allowed_axioms,
                    repro_dir=repro_dir,
                )
                if kind == "UNSOUND_DIVERGENCE":
                    unsound_divergences += 1
                    if cand.crashed or any(ov.crashed for ov in ores.values()):
                        crashes += 1
                elif kind == "CRASH":
                    crashes += 1
                elif kind == "TIMEOUT":
                    timeouts += 1
                elif kind in ("FALSE_REJECT", "VERDICT_DIVERGENCE"):
                    verdict_divergences += 1
                elif kind == "AXIOM_DIVERGENCE":
                    axiom_divergences += 1
                if kind and kind != "ACCEPTED_MUTANT":
                    findings.append(
                        _build_finding(kind, src, "seed", seed_sha, seed_sha, cand, ores, repro_file, detail)
                    )

            generated, batch = 0, 0
            while generated < count:
                take = min(len(OPS), count - generated)
                ops_arg = "all" if take == len(OPS) else ",".join(OPS[:take])
                out_dir = (tmp_root / f"f{f_idx}_b{batch}").resolve()
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(mutator),
                        "--input",
                        str(src.resolve()),
                        "--out-dir",
                        str(out_dir),
                        "--seed",
                        str(seed + f_idx * 1000 + batch),
                        "--ops",
                        ops_arg,
                        "--json",
                    ],
                    shell=False,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=max(30.0, timeout),
                )
                if proc.returncode != 0:
                    raise RuntimeError(proc.stderr.strip() or f"mutator failed on {src}")
                manifest = json.loads(proc.stdout)
                for m_idx, entry in enumerate(manifest["entries"]):
                    mpath = Path(entry["file"]).resolve()
                    actual_sha = sha256_file(mpath)
                    expected_sha = entry.get("sha256")
                    if expected_sha and actual_sha != expected_sha:
                        # On Windows, mutate_ndjson.py writes text mode CRLF while hashing LF bytes.
                        lf_sha = (
                            hashlib.sha256(mpath.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                            if os.name == "nt"
                            else None
                        )
                        if lf_sha != expected_sha:
                            raise RuntimeError(
                                f"mutant SHA-256 mismatch on {mpath}: got {actual_sha}, expected {expected_sha}"
                            )
                    mutants_run += 1
                    work_dir = (out_dir / f"work_{m_idx}").resolve()
                    work_dir.mkdir(parents=True, exist_ok=True)
                    kind, cand, ores, repro_file, detail = _evaluate_case(
                        bin_cmd=bin_cmd,
                        bin_caps=bin_caps,
                        oracles=oracles,
                        oracle_caps=oracle_caps,
                        input_path=mpath,
                        op=entry["op"],
                        input_sha256=actual_sha,
                        timeout=timeout,
                        work_dir=work_dir,
                        allowed_axioms=allowed_axioms,
                        repro_dir=repro_dir,
                    )
                    if kind == "UNSOUND_DIVERGENCE":
                        unsound_divergences += 1
                        accepted += 1
                        if cand.crashed or any(ov.crashed for ov in ores.values()):
                            crashes += 1
                    elif kind == "CRASH":
                        crashes += 1
                    elif kind == "TIMEOUT":
                        timeouts += 1
                    elif kind in ("FALSE_REJECT", "VERDICT_DIVERGENCE"):
                        verdict_divergences += 1
                        if cand.status == "REJECT":
                            rejected += 1
                        elif cand.status == "ACCEPT":
                            accepted += 1
                    elif kind == "AXIOM_DIVERGENCE":
                        axiom_divergences += 1
                        accepted += 1
                    elif kind == "ACCEPTED_MUTANT":
                        accepted += 1
                    else:
                        rejected += 1

                    if kind:
                        findings.append(
                            _build_finding(
                                kind, src, entry["op"], actual_sha, seed_sha, cand, ores, repro_file, detail
                            )
                        )
                generated += len(manifest["entries"])
                batch += 1

    anomalies = timeouts + (0 if allow_equivalent else accepted)
    ok = (
        mutants_run > 0
        and crashes == 0
        and unsound_divergences == 0
        and verdict_divergences == 0
        and axiom_divergences == 0
        and (not strict or anomalies == 0)
    )
    return {
        "files_tested": len(corpus_files),
        "seeds_checked": seeds_checked,
        "seed_hashes": seed_hashes,
        "oracles": [{"name": o.name, "profile": o.profile, "cmd": o.cmd} for o in oracles],
        "mutants_run": mutants_run,
        "rejected": rejected,
        "accepted": accepted,
        "crashes": crashes,
        "timeouts": timeouts,
        "unsound_divergences": unsound_divergences,
        "verdict_divergences": verdict_divergences,
        "axiom_divergences": axiom_divergences,
        "repro_dir": str(repro_dir) if repro_dir is not None else None,
        "strict": strict,
        "allow_equivalent": allow_equivalent,
        "ok": ok,
        "findings": findings,
    }


def _write_mock_exec(root: Path, name: str, py_code: str) -> Path:
    py_path = (root / f"{name}.py").resolve()
    py_path.write_text(f"#!{sys.executable}\n{py_code}", encoding="utf-8", newline="\n")
    if os.name == "nt":
        cmd_path = (root / f"{name}.cmd").resolve()
        cmd_path.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_path}" %*\r\n',
            encoding="utf-8",
        )
        return cmd_path
    py_path.chmod(0o755)
    return py_path


def self_test() -> None:
    sample = "\n".join([
        '{"meta":{"format":{"version":"3.1.0"}}}',
        '{"in":1,"str":{"pre":0,"str":"T"}}',
        '{"in":2,"str":{"pre":0,"str":"f"}}',
        '{"in":3,"str":{"pre":0,"str":"u"}}',
        '{"il":1,"param":3}',
        '{"ie":0,"sort":0}',
        '{"ie":1,"bvar":0}',
        '{"ie":2,"natVal":"42"}',
        '{"ie":3,"const":{"name":2,"us":[]}}',
        '{"axiom":{"name":1,"type":0,"levelParams":[3],"isUnsafe":false}}',
        '{"def":{"name":2,"type":0,"value":2,"levelParams":[3],"all":[2],"hints":"opaque","safety":"safe"}}',
    ]) + "\n"
    self_path = str(Path(__file__).resolve())
    run_self = lambda *a: subprocess.run(
        [sys.executable, self_path, *a],
        shell=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        corpus_dir = (root / "corpus").resolve()
        corpus_dir.mkdir()
        seed_file = (corpus_dir / "seed.ndjson").resolve()
        seed_file.write_text(sample, encoding="utf-8", newline="\n")
        seed_sha = sha256_file(seed_file)

        good = _write_mock_exec(root, "good", "import sys\nsys.exit(1)\n")
        bad_acc = _write_mock_exec(
            root,
            "acc",
            "import sys\nsys.exit(0 if 'bad_tag' in sys.argv[1] else 1)\n",
        )
        bad_crash = _write_mock_exec(
            root,
            "crash",
            (
                "import os, signal, sys\n"
                "if os.name == 'nt':\n"
                "    sys.stderr.write('fatal runtime error: aborting\\n')\n"
                "    sys.exit(3)\n"
                "os.kill(os.getpid(), signal.SIGABRT)\n"
            ),
        )
        panic_exit1 = _write_mock_exec(
            root,
            "panic_exit1",
            "import sys\nsys.stderr.write('PANIC at kernel/whnf.rs:42: assertion failed\\n')\nsys.exit(1)\n",
        )
        slow = _write_mock_exec(
            root,
            "slow",
            (
                "import subprocess, sys, time\n"
                "if '--help' in sys.argv:\n"
                "    sys.exit(1)\n"
                "try:\n"
                "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
                "    p.wait()\n"
                "except Exception:\n"
                "    time.sleep(2)\n"
            ),
        )
        mock_conron = _write_mock_exec(
            root,
            "con-ron",
            (
                "import sys\n"
                "if '--jobs=2' not in sys.argv:\n"
                "    sys.stderr.write('PANIC at con-ron: missing --jobs=2\\n')\n"
                "    sys.exit(1)\n"
                "sys.exit(1)\n"
            ),
        )
        mock_nanoda = _write_mock_exec(
            root,
            "nanoda_bin",
            (
                "import json, os, sys\n"
                "try:\n"
                "    import resource\n"
                "except ImportError:\n"
                "    resource = None\n"
                "cfg_path = sys.argv[1]\n"
                "cfg = json.loads(open(cfg_path, encoding='utf-8').read())\n"
                "if cfg.get('unpermitted_axiom_hard_error') is not True:\n"
                "    sys.stderr.write('PANIC at nanoda: missing unpermitted_axiom_hard_error\\n')\n"
                "    sys.exit(2)\n"
                "if not cfg.get('export_file_path'):\n"
                "    sys.exit(2)\n"
                "if cfg.get('num_threads') != 1:\n"
                "    sys.stderr.write(\"thread 'worker' has overflowed its stack\\n\")\n"
                "    sys.exit(101)\n"
                "if resource is not None and os.name != 'nt':\n"
                "    soft, hard = resource.getrlimit(resource.RLIMIT_STACK)\n"
                "    expected = 16 * 1024**3 if hard == resource.RLIM_INFINITY else hard\n"
                "    if soft < min(expected, 16 * 1024**3):\n"
                "        sys.stderr.write(f'PANIC at nanoda: stack too low {soft} < {expected}\\n')\n"
                "        sys.exit(101)\n"
                "sys.exit(1)\n"
            ),
        )
        mock_json_cand = _write_mock_exec(
            root,
            "json_cand",
            (
                "import json, sys\n"
                "if '--help' in sys.argv:\n"
                "    print('sieve mock [--json] [--allowed-axioms]')\n"
                "    sys.exit(0)\n"
                "print(json.dumps({'runs':[{'outcome':'accepted','axioms':['Quot.sound','propext'],'sorry_declarations':[]}]}))\n"
                "sys.exit(0)\n"
            ),
        )
        mock_json_match = _write_mock_exec(
            root,
            "json_match",
            (
                "import json, sys\n"
                "if '--help' in sys.argv:\n"
                "    print('mock [--json]')\n"
                "    sys.exit(0)\n"
                "print(json.dumps({'receipt':{'axioms':['propext','Quot.sound','propext'],'sorry_declarations':[]}}))\n"
                "sys.exit(0)\n"
            ),
        )
        mock_json_diff = _write_mock_exec(
            root,
            "json_diff",
            (
                "import json, sys\n"
                "if '--help' in sys.argv:\n"
                "    print('mock [--json]')\n"
                "    sys.exit(0)\n"
                "print(json.dumps({'axioms':['propext'],'sorry_declarations':['bad_thm']}))\n"
                "sys.exit(0)\n"
            ),
        )

        # 1. Backwards-compatible pass + seed SHA-256 verification
        r_pass = run_self("--bin", str(good), "--corpus", str(corpus_dir), "--limit", "1", "--json")
        _check(r_pass.returncode == 0, f"r_pass rc={r_pass.returncode}: {r_pass.stderr}")
        d_pass = json.loads(r_pass.stdout)
        _check(
            d_pass["ok"] is True
            and d_pass["rejected"] == 6
            and d_pass["mutants_run"] == 6
            and d_pass["seed_hashes"][str(seed_file)] == seed_sha,
            f"unexpected r_pass: {d_pass}",
        )

        # 2. P0 UNSOUND_DIVERGENCE + --repro-dir artifact & SHA-256 match
        repro_dir = (root / "repros").resolve()
        r_uns = run_self(
            "--bin",
            str(bad_acc),
            "--oracle",
            str(good),
            "--corpus",
            str(seed_file),
            "--repro-dir",
            str(repro_dir),
            "--json",
        )
        _check(r_uns.returncode == 1, f"r_uns rc={r_uns.returncode}")
        d_uns = json.loads(r_uns.stdout)
        _check(d_uns["ok"] is False and d_uns["unsound_divergences"] == 1, f"r_uns={d_uns}")
        uns_finding = [f for f in d_uns["findings"] if f["kind"] == "UNSOUND_DIVERGENCE"][0]
        repro_files = list(repro_dir.glob("*.ndjson"))
        _check(len(repro_files) == 1, f"expected 1 repro file, got {repro_files}")
        expected_name = f"{uns_finding['sha256'][:12]}_bad_tag.ndjson"
        _check(repro_files[0].name == expected_name, f"repro filename {repro_files[0].name} != {expected_name}")
        _check(sha256_file(repro_files[0]) == uns_finding["sha256"], "repro SHA-256 mismatch")

        # 3. Strict / allow-equivalent / timeout (process group kill) / signal crash
        r_strict = run_self("--bin", str(bad_acc), "--corpus", str(seed_file), "--strict", "--json")
        _check(r_strict.returncode == 1 and json.loads(r_strict.stdout)["accepted"] == 1, "strict failed")
        r_eq = run_self("--bin", str(bad_acc), "--corpus", str(seed_file), "--strict", "--allow-equivalent", "--json")
        _check(r_eq.returncode == 0 and json.loads(r_eq.stdout)["ok"] is True, "allow-equivalent failed")

        r_to = run_self("--bin", str(slow), "--corpus", str(seed_file), "--count", "1", "--timeout", "0.15", "--strict", "--json")
        _check(r_to.returncode == 1 and json.loads(r_to.stdout)["timeouts"] == 1, f"timeout failed: {r_to.stdout}")

        r_cr = run_self("--bin", str(bad_crash), "--corpus", str(seed_file), "--json")
        d_cr = json.loads(r_cr.stdout)
        _check(r_cr.returncode == 1 and d_cr["ok"] is False and d_cr["crashes"] == 6, f"crash failed: {d_cr}")

        # 4. Stderr panic marker masquerading as clean exit 1 MUST be CRASH (both candidate & oracle)
        r_p_cand = run_self("--bin", str(panic_exit1), "--corpus", str(seed_file), "--json")
        d_p_cand = json.loads(r_p_cand.stdout)
        _check(
            r_p_cand.returncode == 1
            and d_p_cand["ok"] is False
            and d_p_cand["crashes"] == 6
            and d_p_cand["rejected"] == 0
            and d_p_cand["findings"][0]["bin_panic_marker"] == "PANIC at",
            f"candidate panic-exit-1 misclassified: {d_p_cand}",
        )
        r_p_ora = run_self("--bin", str(good), "--oracles", f"official={panic_exit1}", "--corpus", str(seed_file), "--json")
        d_p_ora = json.loads(r_p_ora.stdout)
        _check(
            r_p_ora.returncode == 1
            and d_p_ora["ok"] is False
            and d_p_ora["crashes"] == 6
            and d_p_ora["findings"][0]["oracles"]["official"]["panic_marker"] == "PANIC at",
            f"oracle panic-exit-1 misclassified: {d_p_ora}",
        )

        # 5. Multi-oracle quorum + con-ron --jobs=2 + nanoda unpermitted_axiom_hard_error & stack retry
        r_quorum = run_self(
            "--bin",
            str(good),
            "--oracles",
            "con-ron,nanoda",
            "--oracle-bin",
            f"con-ron={mock_conron}",
            "--oracle-bin",
            f"nanoda={mock_nanoda}",
            "--corpus",
            str(seed_file),
            "--count",
            "2",
            "--json",
        )
        _check(r_quorum.returncode == 0, f"quorum failed rc={r_quorum.returncode}: {r_quorum.stderr} {r_quorum.stdout}")
        d_q = json.loads(r_quorum.stdout)
        _check(d_q["ok"] is True and d_q["rejected"] == 2 and len(d_q["oracles"]) == 2, f"quorum={d_q}")

        r_q_div = run_self(
            "--bin",
            str(bad_acc),
            "--oracles",
            f"official={good},con-ron={mock_conron},nanoda={mock_nanoda}",
            "--corpus",
            str(seed_file),
            "--json",
        )
        d_q_div = json.loads(r_q_div.stdout)
        _check(
            r_q_div.returncode == 1
            and d_q_div["unsound_divergences"] == 1
            and d_q_div["findings"][0]["oracles"]["nanoda"]["stack_retried"] is True,
            f"quorum divergence / nanoda retry check failed: {d_q_div}",
        )

        # 6. JSON normalized axioms & sorry_declarations comparison
        r_ax_ok = run_self(
            "--bin",
            str(mock_json_cand),
            "--oracles",
            f"official={mock_json_match}",
            "--corpus",
            str(seed_file),
            "--count",
            "1",
            "--allow-equivalent",
            "--strict",
            "--check-seeds",
            "--json",
        )
        _check(r_ax_ok.returncode == 0 and json.loads(r_ax_ok.stdout)["ok"] is True, f"axiom match failed: {r_ax_ok.stdout}")

        r_ax_bad = run_self(
            "--bin",
            str(mock_json_cand),
            "--oracles",
            f"official={mock_json_diff}",
            "--corpus",
            str(seed_file),
            "--count",
            "1",
            "--repro-dir",
            str(repro_dir),
            "--json",
        )
        d_ax_bad = json.loads(r_ax_bad.stdout)
        _check(
            r_ax_bad.returncode == 1
            and d_ax_bad["ok"] is False
            and d_ax_bad["axiom_divergences"] == 1
            and d_ax_bad["findings"][0]["kind"] == "AXIOM_DIVERGENCE",
            f"axiom divergence check failed: {d_ax_bad}",
        )

        # 7. Exit-2 CLI validation
        for bad_args in (
            ["--bin", str(good)],
            ["--bin", str(root / "missing"), "--corpus", str(seed_file)],
            ["--bin", str(good), "--corpus", str(root / "none.ndjson")],
            ["--bin", str(good), "--corpus", str(seed_file), "--limit", "0"],
            ["--bin", str(good), "--corpus", str(seed_file), "--oracles", ""],
            ["--bin", str(good), "--corpus", str(seed_file), "--oracles", "nanoda,"],
            ["--bin", str(good), "--corpus", str(seed_file), "--oracle-bin", "badspec"],
            ["--bin", str(good), "--corpus", str(seed_file), "--oracle-bin", f"a={good}", "--oracle-bin", f"a={good}"],
            ["--bin", str(good), "--corpus", str(seed_file), "--repro-dir", str(seed_file)],
        ):
            rc_bad = run_self(*bad_args).returncode
            _check(rc_bad == 2, f"expected exit 2 for {bad_args}, got {rc_bad}")
    print("Self-test passed")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", help="candidate checker binary path")
    p.add_argument("--corpus", type=Path, help="valid NDJSON file or directory")
    p.add_argument("--oracle", help="optional oracle checker binary path")
    p.add_argument(
        "--oracles",
        help="comma-separated oracle specs (profiles: official, nanoda, con-ron; or NAME=PATH / binary paths)",
    )
    p.add_argument(
        "--oracle-bin",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="repeatable explicit binary path override for an oracle profile/name",
    )
    p.add_argument(
        "--allowed-axioms",
        help="comma-separated permitted axioms forwarded to nanoda config (default: propext,Classical.choice,Quot.sound)",
    )
    p.add_argument(
        "--repro-dir",
        type=Path,
        help="directory to preserve divergent/crash reproducible inputs as <sha256[:12]>_<op>.ndjson",
    )
    p.add_argument("--check-seeds", action="store_true", help="also evaluate unmodified corpus seed files")
    p.add_argument("--limit", type=int, default=10, help="max corpus files to test (default: 10)")
    p.add_argument("--seed", type=int, default=42, help="deterministic RNG seed (default: 42)")
    p.add_argument("--count", type=int, default=6, help="mutants generated per file (default: 6)")
    p.add_argument("--timeout", type=float, default=15.0, help="per-invocation timeout seconds (default: 15.0)")
    p.add_argument("--allow-equivalent", action="store_true", help="do not fail strict mode on ACCEPTED_MUTANT")
    p.add_argument("--strict", action="store_true", help="exit 1 on any timeout or unallowed accepted mutant")
    p.add_argument("--json", action="store_true", help="emit JSON report to stdout")
    p.add_argument("--self-test", action="store_true", help="run built-in self-test suite")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.bin or not args.corpus or args.limit <= 0 or args.count <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("invalid or missing required arguments")
    repro_dir: Path | None = None
    if args.repro_dir is not None:
        repro_dir = args.repro_dir.resolve()
        if repro_dir.exists() and not repro_dir.is_dir():
            p.error(f"--repro-dir exists and is not a directory: {args.repro_dir}")

    bin_cmd = resolve_bin(args.bin, "--bin", p)
    assert bin_cmd is not None
    oracle_bins = parse_oracle_bins(args.oracle_bin, p)
    oracles = resolve_oracles(args.oracle, args.oracles, oracle_bins, bin_cmd, p)
    corpus_files = collect_corpus(args.corpus, args.limit, p)
    allowed_axioms = (
        [x.strip() for x in args.allowed_axioms.split(",") if x.strip()]
        if args.allowed_axioms is not None
        else None
    )

    try:
        report = run_fuzz(
            bin_cmd,
            corpus_files,
            oracles,
            args.count,
            args.seed,
            args.timeout,
            args.strict,
            args.allow_equivalent,
            allowed_axioms=allowed_axioms,
            repro_dir=repro_dir,
            check_seeds=args.check_seeds,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print(
            f"Fuzz NDJSON CI: {'PASS' if report['ok'] else 'FAIL'} "
            f"(files={report['files_tested']}, mutants={report['mutants_run']}, rejected={report['rejected']}, "
            f"accepted={report['accepted']}, crashes={report['crashes']}, timeouts={report['timeouts']}, "
            f"unsound={report['unsound_divergences']}, verdict_div={report['verdict_divergences']}, "
            f"axiom_div={report['axiom_divergences']})"
        )
        for f in report["findings"]:
            print(
                f"  [{f['kind']}] {f['op']} {f['source']} (sha={f['sha256'][:12]}, "
                f"bin={f['bin_rc']}, oracle={f['oracle_rc']}, detail={f['detail']})"
            )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
