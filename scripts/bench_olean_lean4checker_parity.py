#!/usr/bin/env python3
"""Reproducible .olean parity benchmark: Sieve vs official Lean 4 C++ kernel (Lean.Kernel.Environment.replay).

Compares Sieve (`fast-lean-kernel --olean`, eager and optionally `--lazy-proofs`) against the
official Lean 4 C++ kernel replay engine (`Lean.Kernel.Environment.replay`, the core algorithm of
`lean4checker`) over any module closure (default: `Init.Prelude`, `Init`, `Std`, `Lean`; supports
Mathlib4 / Lake projects via `--lean-path` / `--modules`). Verifies:
  1. Verdict parity (both accept / both reject)
  2. Exact transitive constant count & axiom-set parity (exits non-zero on any mismatch)
  3. Wall-clock, CPU (`user+sys`), and Peak MaxRSS comparison
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
try:
    import resource
except ImportError:
    resource = None
import shutil
import subprocess
import sys
import threading
import time
from typing import Any


LEAN_REPLAY_DRIVER = r"""import Lean
open Lean

def findModuleParts (modName : Name) : IO (Array System.FilePath) := do
  let mFile ← findOLean modName
  let mut parts : Array System.FilePath := #[mFile]
  let srv := System.FilePath.mk (mFile.toString ++ ".server")
  if ← srv.pathExists then
    parts := parts.push srv
  let prv := System.FilePath.mk (mFile.toString ++ ".private")
  if ← prv.pathExists then
    parts := parts.push prv
  return parts

partial def collectClosure (root : Name) (visited : Std.HashSet Name) (order : Array Name) :
    IO (Std.HashSet Name × Array Name) := do
  if visited.contains root then
    return (visited, order)
  let visited := visited.insert root
  let parts ← findModuleParts root
  let modParts ← readModuleDataParts parts
  let mut vis := visited
  let mut ord := order
  for (modData, _) in modParts do
    for imp in modData.imports do
      let (v, o) ← collectClosure imp.module vis ord
      vis := v
      ord := o
  return (vis, ord.push root)

def runReplay (roots : Array Name) : IO Unit := do
  initSearchPath (← findSysroot)
  let t0 ← IO.monoNanosNow
  let mut visited : Std.HashSet Name := {}
  let mut order : Array Name := #[]
  for r in roots do
    let (v, o) ← collectClosure r visited order
    visited := v
    order := o
  let tDiscover ← IO.monoNanosNow
  let mut allConsts : Std.HashMap Name ConstantInfo := {}
  let mut rawCount : Nat := 0
  for modName in order do
    let parts ← findModuleParts modName
    let modParts ← readModuleDataParts parts
    for (modData, _) in modParts do
      for name in modData.constNames, ci in modData.constants do
        rawCount := rawCount + 1
        match allConsts.get? name with
        | some (.thmInfo _) => pure ()
        | some (.defnInfo _) =>
          match ci with
          | .axiomInfo _ => pure ()
          | _ => allConsts := allConsts.insert name ci
        | _ =>
          allConsts := allConsts.insert name ci
  let mut unsafeCount : Nat := 0
  let mut axioms : Std.HashSet Name := {}
  for (name, ci) in allConsts.toList do
    if ci.isUnsafe then
      unsafeCount := unsafeCount + 1
    if let .axiomInfo _ := ci then
      axioms := axioms.insert name
  let tDecode ← IO.monoNanosNow
  let env ← mkEmptyEnvironment
  let _kenv ← Kernel.Environment.replay allConsts env.toKernelEnv
  let tEnd ← IO.monoNanosNow
  let mut axArr : Array String := #[]
  for a in axioms do
    axArr := axArr.push a.toString
  let axSorted := axArr.qsort (· < ·)
  let discoverMs := (tDiscover - t0) / 1000000
  let decodeMs := (tDecode - tDiscover) / 1000000
  let replayMs := (tEnd - tDecode) / 1000000
  let totalMs := (tEnd - t0) / 1000000
  IO.println s!"PARITY_LEAN_OK modules={order.size} raw_consts={rawCount} unique_consts={allConsts.size} unsafe_consts={unsafeCount} discover_ms={discoverMs} decode_ms={decodeMs} replay_ms={replayMs} total_ms={totalMs}"
  IO.println ("PARITY_LEAN_AXIOMS " ++ ",".intercalate axSorted.toList)
"""

LEAN_OK_RE = re.compile(
    r"PARITY_LEAN_OK\s+"
    r"modules=(\d+)\s+"
    r"raw_consts=(\d+)\s+"
    r"unique_consts=(\d+)\s+"
    r"unsafe_consts=(\d+)\s+"
    r"discover_ms=(\d+)\s+"
    r"decode_ms=(\d+)\s+"
    r"replay_ms=(\d+)\s+"
    r"total_ms=(\d+)"
)

MODULE_IDENT_RE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")


def build_lean_driver_source(modules: list[str]) -> str:
    if not modules:
        raise ValueError("modules list must be non-empty")
    for m in modules:
        if "\n" in m or "\r" in m or MODULE_IDENT_RE.fullmatch(m) is None:
            raise ValueError(f"invalid Lean module identifier: {m!r}")
    roots_lit = ", ".join(f"`{m}" for m in modules)
    return f"{LEAN_REPLAY_DRIVER}\n#eval runReplay #[{roots_lit}]\n"


def parse_lean_replay_output(stdout: str) -> dict[str, Any]:
    m = LEAN_OK_RE.search(stdout)
    if not m:
        raise ValueError(f"missing PARITY_LEAN_OK marker in Lean output: {stdout[-400:]!r}")
    axioms: list[str] = []
    for line in stdout.splitlines():
        if line.startswith("PARITY_LEAN_AXIOMS "):
            payload = line[len("PARITY_LEAN_AXIOMS ") :].strip()
            if payload:
                axioms = sorted(set(a.strip() for a in payload.split(",") if a.strip()))
    return {
        "modules": int(m.group(1)),
        "raw_consts": int(m.group(2)),
        "unique_consts": int(m.group(3)),
        "unsafe_consts": int(m.group(4)),
        "discover_ms": int(m.group(5)),
        "decode_ms": int(m.group(6)),
        "replay_ms": int(m.group(7)),
        "total_ms": int(m.group(8)),
        "axioms": axioms,
    }


def _ru_maxrss_mib(ru: Any) -> float:
    if resource is None or ru is None:
        return 0.0
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return ru.ru_maxrss / (1024.0 * 1024.0)
    return ru.ru_maxrss / 1024.0


def _drain_stream(stream: Any, sink: list[bytes]) -> None:
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            sink.append(chunk)
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _feed_stdin(stream: Any, payload: bytes) -> None:
    try:
        stream.write(payload)
        stream.flush()
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _reap_posix(pid: int) -> tuple[int, Any]:
    while True:
        try:
            _, status, ru = os.wait4(pid, 0)
            return os.waitstatus_to_exitcode(status), ru
        except InterruptedError:
            continue
        except ChildProcessError:
            return -9, None


def run_with_rusage(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run a single child process with concurrent pipe draining, strict timeout, and os.wait4 rusage."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")

    t0 = time.monotonic()
    deadline = t0 + timeout
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        shell=False,
    )
    assert proc.stdout is not None and proc.stderr is not None

    # Drain stdout and stderr concurrently to avoid POSIX pipe-buffer deadlocks on large outputs.
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    t_in: threading.Thread | None = None
    if stdin_text is not None:
        assert proc.stdin is not None
        t_in = threading.Thread(
            target=_feed_stdin,
            args=(proc.stdin, stdin_text.encode("utf-8")),
            daemon=True,
        )
        t_in.start()

    use_wait4 = hasattr(os, "wait4") and resource is not None
    reaped = False
    rc = 0
    cpu_s = 0.0
    rss_mib = 0.0
    try:
        if use_wait4:
            poll_sleep = 0.001
            while True:
                try:
                    pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
                except InterruptedError:
                    continue
                if pid != 0:
                    rc = os.waitstatus_to_exitcode(status)
                    proc.returncode = rc
                    cpu_s = (
                        (ru.ru_utime + ru.ru_stime)
                        if (resource is not None and ru is not None)
                        else 0.0
                    )
                    rss_mib = _ru_maxrss_mib(ru)
                    reaped = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    rc, _ = _reap_posix(proc.pid)
                    proc.returncode = rc
                    reaped = True
                    t_out.join(timeout=2.0)
                    t_err.join(timeout=2.0)
                    if t_in is not None:
                        t_in.join(timeout=2.0)
                    raise TimeoutError(f"command timed out after {timeout:g}s: {cmd[0]}")
                time.sleep(min(poll_sleep, remaining))
                if poll_sleep < 0.01:
                    poll_sleep = min(0.01, poll_sleep * 2.0)
        else:
            try:
                rc = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
                reaped = True
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait()
                reaped = True
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                if t_in is not None:
                    t_in.join(timeout=2.0)
                raise TimeoutError(f"command timed out after {timeout:g}s: {cmd[0]}") from None
    except BaseException:
        if not reaped:
            try:
                proc.kill()
            except OSError:
                pass
            if use_wait4:
                rc, _ = _reap_posix(proc.pid)
                proc.returncode = rc
            else:
                proc.wait()
            t_out.join(timeout=2.0)
            t_err.join(timeout=2.0)
            if t_in is not None:
                t_in.join(timeout=2.0)
        raise

    t_out.join()
    t_err.join()
    if t_in is not None:
        t_in.join()

    wall_s = time.monotonic() - t0
    return {
        "returncode": rc,
        "stdout": b"".join(out_chunks).decode("utf-8", errors="replace"),
        "stderr": b"".join(err_chunks).decode("utf-8", errors="replace"),
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "rss_mib": rss_mib,
    }


def parse_sieve_json_output(stdout: str) -> dict[str, Any]:
    raw = stdout.strip()
    if not raw:
        raise ValueError("empty Sieve JSON output")
    data = json.loads(raw)
    run = data["runs"][0] if isinstance(data.get("runs"), list) and data["runs"] else data
    outcome = str(run.get("outcome") or run.get("status") or "").upper()
    return {
        "status": outcome,
        "total_decls": int(run.get("decls", run.get("total_decls", 0))),
        "safe_checked": int(run.get("safe_checked", 0)),
        "unsafe_skipped": int(run.get("unsafe_skipped", 0)),
        "trust_axioms": int(run.get("trust_axioms", 0)),
        "wall_s": float(run.get("wall_s", 0.0)),
        "rss_mib": float(run.get("peak_rss_mib", 0.0)),
        "axioms": sorted(set(str(a) for a in run.get("axioms", run.get("used_axioms", [])))),
    }


def compare_parity(lean_res: dict[str, Any], sieve_res: dict[str, Any]) -> dict[str, Any]:
    lean_axioms = set(lean_res["axioms"])
    sieve_axioms = set(sieve_res["axioms"])
    # Note: Sieve counts safe axioms + compiler-trust axioms in `used_axioms`; Lean's `ci.isAxiom`
    # covers all `ConstantInfo.axiomInfo` (including unsafe axioms if any). Report exact set diff.
    only_lean = sorted(lean_axioms - sieve_axioms)
    only_sieve = sorted(sieve_axioms - lean_axioms)
    decls_diff = sieve_res["total_decls"] - lean_res["unique_consts"]
    return {
        "verdict_match": sieve_res["status"] == "ACCEPTED",
        "decls_lean_unique": lean_res["unique_consts"],
        "decls_sieve_total": sieve_res["total_decls"],
        "decls_diff": decls_diff,
        "axioms_lean_count": len(lean_axioms),
        "axioms_sieve_count": len(sieve_axioms),
        "axioms_exact_match": (not only_lean and not only_sieve),
        "axioms_only_lean": only_lean,
        "axioms_only_sieve": only_sieve,
    }


def parity_ok(parity: dict[str, Any]) -> bool:
    return bool(
        parity.get("verdict_match")
        and parity.get("decls_diff") == 0
        and parity.get("axioms_exact_match")
    )


def collect_parity_failures(rows: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for r in rows:
        mod = r["module"]
        for mode, key in (("eager", "parity_eager"), ("lazy", "parity_lazy")):
            p = r.get(key)
            if p is None:
                continue
            if not parity_ok(p):
                reasons: list[str] = []
                if not p.get("verdict_match"):
                    reasons.append("verdict mismatch")
                if p.get("decls_diff") != 0:
                    reasons.append(
                        f"decls mismatch (lean={p.get('decls_lean_unique')}, "
                        f"sieve={p.get('decls_sieve_total')}, diff={p.get('decls_diff')})"
                    )
                if not p.get("axioms_exact_match"):
                    reasons.append(
                        f"axioms mismatch (only_lean={p.get('axioms_only_lean')}, "
                        f"only_sieve={p.get('axioms_only_sieve')})"
                    )
                failures.append(f"{mod} [{mode}]: " + "; ".join(reasons))
    return failures


def _fmt_axiom_parity(p: dict[str, Any]) -> str:
    if p["axioms_exact_match"]:
        return f"EXACT ({p['axioms_sieve_count']})"
    return f"DIFF (L={p['axioms_lean_count']}, S={p['axioms_sieve_count']})"


def render_markdown(rows: list[dict[str, Any]]) -> str:
    has_lazy = any("sieve_lazy" in r for r in rows)
    if has_lazy:
        lines = [
            "| Module | Decls (Lean / Eager / Lazy) | Axiom Parity (Eager / Lazy) | Lean C++ Replay (s) | Sieve Eager (s) | Eager Speedup | Sieve Lazy (s) | Lazy Speedup | Lean RSS (MiB) | Sieve Eager RSS (MiB) | Sieve Lazy RSS (MiB) |",
            "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| Module | Decls (Lean / Sieve) | Axiom Parity | Lean C++ Replay (s) | Sieve Eager (s) | Speedup | Lean RSS (MiB) | Sieve RSS (MiB) |",
            "|---|---:|:---:|---:|---:|---:|---:|---:|",
        ]
    for r in rows:
        p = r["parity_eager"]
        lean_s = r["lean_replay"]["replay_ms"] / 1000.0
        lean_tot_s = r["lean_replay"]["total_ms"] / 1000.0
        sieve_s = r["sieve_eager"]["wall_s"]
        speedup = (lean_tot_s / sieve_s) if sieve_s > 0 else 0.0
        ax_eager = _fmt_axiom_parity(p)
        if has_lazy:
            if "sieve_lazy" in r and "parity_lazy" in r:
                pl = r["parity_lazy"]
                lazy_s = r["sieve_lazy"]["wall_s"]
                lazy_speedup = (lean_tot_s / lazy_s) if lazy_s > 0 else 0.0
                lazy_decls = f"`{pl['decls_sieve_total']}`"
                ax_cell = f"{ax_eager} / {_fmt_axiom_parity(pl)}"
                lazy_wall_cell = f"`{lazy_s:.3f}s`"
                lazy_spd_cell = f"**`{lazy_speedup:.2f}×`**"
                lazy_rss_cell = f"`{r['sieve_lazy_proc']['rss_mib']:.1f}`"
            else:
                lazy_decls = "—"
                ax_cell = f"{ax_eager} / —"
                lazy_wall_cell = "—"
                lazy_spd_cell = "—"
                lazy_rss_cell = "—"
            lines.append(
                f"| `{r['module']}` | `{p['decls_lean_unique']}` / `{p['decls_sieve_total']}` / {lazy_decls} "
                f"| {ax_cell} | `{lean_tot_s:.3f}s` (`replay={lean_s:.3f}s`) | `{sieve_s:.3f}s` "
                f"| **`{speedup:.2f}×`** | {lazy_wall_cell} | {lazy_spd_cell} "
                f"| `{r['lean_proc']['rss_mib']:.1f}` | `{r['sieve_eager_proc']['rss_mib']:.1f}` | {lazy_rss_cell} |"
            )
        else:
            lines.append(
                f"| `{r['module']}` | `{p['decls_lean_unique']}` / `{p['decls_sieve_total']}` "
                f"| {ax_eager} | `{lean_tot_s:.3f}s` (`replay={lean_s:.3f}s`) | `{sieve_s:.3f}s` "
                f"| **`{speedup:.2f}×`** | `{r['lean_proc']['rss_mib']:.1f}` | `{r['sieve_eager_proc']['rss_mib']:.1f}` |"
            )
    return "\n".join(lines)


def self_test() -> None:
    src = build_lean_driver_source(["Init.Prelude", "Std"])
    assert "`Init.Prelude, `Std" in src
    for bad_mod in ("Bad;rm -rf /", "Init.Prelude\n", "Init.Prelude\r\n", ".Init", "Init.", ""):
        try:
            build_lean_driver_source([bad_mod])
            raise AssertionError(f"expected invalid module identifier rejection for {bad_mod!r}")
        except ValueError:
            pass

    # Windows/no-rusage fallback safety.
    assert _ru_maxrss_mib(None) == 0.0

    # Concurrent pipe draining (>128 KiB simultaneous stdout + stderr without POSIX deadlock).
    flood_code = (
        "import sys\n"
        "data = sys.stdin.read()\n"
        "assert data == 'ping-stdin'\n"
        "out_chunk = 'O' * 4096\n"
        "err_chunk = 'E' * 4096\n"
        "for _ in range(48):\n"
        "    sys.stderr.write(err_chunk); sys.stderr.flush()\n"
        "    sys.stdout.write(out_chunk); sys.stdout.flush()\n"
    )
    flood_res = run_with_rusage(
        [sys.executable, "-c", flood_code],
        stdin_text="ping-stdin",
        timeout=15.0,
    )
    assert flood_res["returncode"] == 0, f"unexpected rc: {flood_res['returncode']}"
    assert len(flood_res["stdout"]) == 48 * 4096, f"stdout len={len(flood_res['stdout'])}"
    assert len(flood_res["stderr"]) == 48 * 4096, f"stderr len={len(flood_res['stderr'])}"

    # Strict timeout enforcement on POSIX and non-POSIX.
    t_start = time.monotonic()
    try:
        run_with_rusage([sys.executable, "-c", "import time; time.sleep(5.0)"], timeout=0.2)
        raise AssertionError("expected TimeoutError on sleeping subprocess")
    except TimeoutError:
        elapsed = time.monotonic() - t_start
        assert elapsed < 3.0, f"timeout took too long: {elapsed:.2f}s"

    sample_lean = (
        "PARITY_LEAN_OK modules=12 raw_consts=4609 unique_consts=2362 unsafe_consts=37 "
        "discover_ms=5 decode_ms=25 replay_ms=180 total_ms=210\n"
        "PARITY_LEAN_AXIOMS propext,Quot.sound,Classical.choice\n"
    )
    parsed_lean = parse_lean_replay_output(sample_lean)
    assert parsed_lean["unique_consts"] == 2362
    assert parsed_lean["axioms"] == ["Classical.choice", "Quot.sound", "propext"]

    sample_sieve = json.dumps(
        {
            "status": "ACCEPTED",
            "total_decls": 2362,
            "safe_checked": 2325,
            "unsafe_skipped": 37,
            "trust_axioms": 0,
            "wall_s": 0.085,
            "peak_rss_mib": 142.5,
            "used_axioms": ["propext", "Classical.choice", "Quot.sound"],
        }
    )
    sample_lazy = json.dumps(
        {
            "status": "ACCEPTED",
            "total_decls": 2362,
            "safe_checked": 2325,
            "unsafe_skipped": 37,
            "trust_axioms": 0,
            "wall_s": 0.105,
            "peak_rss_mib": 98.4,
            "used_axioms": ["propext", "Classical.choice", "Quot.sound"],
        }
    )
    parsed_sieve = parse_sieve_json_output(sample_sieve)
    parsed_lazy = parse_sieve_json_output(sample_lazy)
    parity = compare_parity(parsed_lean, parsed_sieve)
    parity_lazy = compare_parity(parsed_lean, parsed_lazy)
    assert parity["verdict_match"] is True
    assert parity["decls_diff"] == 0
    assert parity["axioms_exact_match"] is True

    eager_row = {
        "module": "Init.Prelude",
        "lean_replay": parsed_lean,
        "lean_proc": {"rss_mib": 320.0},
        "sieve_eager": parsed_sieve,
        "sieve_eager_proc": {"rss_mib": 142.5},
        "parity_eager": parity,
    }
    md_eager = render_markdown([eager_row])
    assert "Init.Prelude" in md_eager and "EXACT (3)" in md_eager
    assert "Sieve Lazy (s)" not in md_eager

    lazy_row = {
        **eager_row,
        "sieve_lazy": parsed_lazy,
        "sieve_lazy_proc": {"rss_mib": 98.4},
        "parity_lazy": parity_lazy,
    }
    md_lazy = render_markdown([lazy_row])
    assert "Sieve Lazy (s)" in md_lazy
    assert "Lazy Speedup" in md_lazy
    assert "Sieve Lazy RSS (MiB)" in md_lazy
    assert "`0.105s`" in md_lazy and "`98.4`" in md_lazy
    assert "EXACT (3) / EXACT (3)" in md_lazy

    # Verify main() exit codes for full parity match (with --with-lazy) and mismatches.
    orig_runner = globals()["run_with_rusage"]
    try:
        def _run_stub_case(sieve_eager_json: str, sieve_lazy_json: str | None = None) -> tuple[int, str, str]:
            def _fake_run(cmd: list[str], **_kwargs: Any) -> dict[str, Any]:
                if "--stdin" in cmd:
                    out = sample_lean
                    rss = 320.0
                elif "--lazy-proofs" in cmd:
                    assert sieve_lazy_json is not None
                    out = sieve_lazy_json
                    rss = 98.4
                else:
                    out = sieve_eager_json
                    rss = 142.5
                return {
                    "returncode": 0,
                    "stdout": out,
                    "stderr": "",
                    "wall_s": 0.1,
                    "cpu_s": 0.1,
                    "rss_mib": rss,
                }

            globals()["run_with_rusage"] = _fake_run
            argv = [
                "--bin",
                sys.executable,
                "--lean-bin",
                sys.executable,
                "--modules",
                "Init.Prelude",
            ]
            if sieve_lazy_json is not None:
                argv.append("--with-lazy")
            buf_out, buf_err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                rc = main(argv)
            return rc, buf_out.getvalue(), buf_err.getvalue()

        rc_ok, out_ok, err_ok = _run_stub_case(sample_sieve, sample_lazy)
        assert rc_ok == 0, f"expected rc=0 on matching parity, got {rc_ok}: {err_ok}"
        assert "Sieve Lazy (s)" in out_ok and "`98.4`" in out_ok

        decl_mismatch_json = json.dumps(
            {
                "status": "ACCEPTED",
                "total_decls": 2361,
                "wall_s": 0.085,
                "peak_rss_mib": 142.5,
                "used_axioms": ["propext", "Classical.choice", "Quot.sound"],
            }
        )
        rc_decl, _, err_decl = _run_stub_case(decl_mismatch_json)
        assert rc_decl == 1 and "decls mismatch" in err_decl, f"rc={rc_decl}, err={err_decl!r}"

        axiom_mismatch_json = json.dumps(
            {
                "status": "ACCEPTED",
                "total_decls": 2362,
                "wall_s": 0.085,
                "peak_rss_mib": 142.5,
                "used_axioms": ["propext", "Classical.choice"],
            }
        )
        rc_ax, _, err_ax = _run_stub_case(axiom_mismatch_json)
        assert rc_ax == 1 and "axioms mismatch" in err_ax, f"rc={rc_ax}, err={err_ax!r}"

        rc_lazy_bad, _, err_lazy_bad = _run_stub_case(sample_sieve, axiom_mismatch_json)
        assert rc_lazy_bad == 1 and "[lazy]" in err_lazy_bad, f"rc={rc_lazy_bad}, err={err_lazy_bad!r}"
    finally:
        globals()["run_with_rusage"] = orig_runner

    print("self-test passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, help="Path to fast-lean-kernel / sieve binary")
    ap.add_argument("--lean-bin", type=Path, help="Path to lean executable (default: discover in PATH)")
    ap.add_argument("--lean-path", action="append", default=[], help="LEAN_PATH search directory (repeatable)")
    ap.add_argument("--modules", nargs="+", default=["Init.Prelude", "Init", "Std", "Lean"],
                    help="Root modules to verify and compare")
    ap.add_argument("-j", "--threads", type=int, default=4, help="Sieve worker threads")
    ap.add_argument("--with-lazy", action="store_true", help="Also benchmark --lazy-proofs")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-command timeout in seconds")
    ap.add_argument("--json-out", type=Path, help="Optional JSON output path")
    ap.add_argument("--self-test", action="store_true", help="Run isolated self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return 0

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be a finite positive number")
    if not args.bin or not args.bin.is_file():
        ap.error("--bin must point to a compiled fast-lean-kernel / sieve executable")
    lean_bin = str(args.lean_bin) if args.lean_bin else shutil.which("lean")
    if not lean_bin:
        ap.error("could not locate `lean` executable; pass --lean-bin /path/to/lean")

    env = os.environ.copy()
    if args.lean_path:
        env["LEAN_PATH"] = os.pathsep.join(args.lean_path)

    results: list[dict[str, Any]] = []
    for mod in args.modules:
        driver = build_lean_driver_source([mod])
        try:
            lean_proc = run_with_rusage(
                [lean_bin, "--stdin"],
                env=env,
                stdin_text=driver,
                timeout=args.timeout,
            )
        except TimeoutError as exc:
            print(f"ERROR: Lean replay timed out on {mod}: {exc}", file=sys.stderr)
            return 1
        if lean_proc["returncode"] != 0:
            print(f"ERROR: Lean replay failed on {mod}:\n{lean_proc['stderr']}", file=sys.stderr)
            return 1
        lean_parsed = parse_lean_replay_output(lean_proc["stdout"])

        sieve_cmd = [str(args.bin), "--olean", mod, "-j", str(args.threads), "--json"]
        for lp in args.lean_path:
            sieve_cmd.extend(["--lean-path", lp])
        try:
            sieve_proc = run_with_rusage(sieve_cmd, env=env, timeout=args.timeout)
        except TimeoutError as exc:
            print(f"ERROR: Sieve eager timed out on {mod}: {exc}", file=sys.stderr)
            return 1
        if sieve_proc["returncode"] != 0:
            print(f"ERROR: Sieve eager failed on {mod}:\n{sieve_proc['stderr']}", file=sys.stderr)
            return 1
        sieve_parsed = parse_sieve_json_output(sieve_proc["stdout"])
        parity_eager = compare_parity(lean_parsed, sieve_parsed)

        row: dict[str, Any] = {
            "module": mod,
            "lean_replay": lean_parsed,
            "lean_proc": {
                "wall_s": round(lean_proc["wall_s"], 4),
                "cpu_s": round(lean_proc["cpu_s"], 4),
                "rss_mib": round(lean_proc["rss_mib"], 1),
            },
            "sieve_eager": sieve_parsed,
            "sieve_eager_proc": {
                "wall_s": round(sieve_proc["wall_s"], 4),
                "cpu_s": round(sieve_proc["cpu_s"], 4),
                "rss_mib": round(sieve_proc["rss_mib"], 1),
            },
            "parity_eager": parity_eager,
        }

        if args.with_lazy:
            lazy_cmd = [*sieve_cmd, "--lazy-proofs"]
            try:
                lazy_proc = run_with_rusage(lazy_cmd, env=env, timeout=args.timeout)
            except TimeoutError as exc:
                print(f"ERROR: Sieve lazy timed out on {mod}: {exc}", file=sys.stderr)
                return 1
            if lazy_proc["returncode"] != 0:
                print(f"ERROR: Sieve lazy failed on {mod}:\n{lazy_proc['stderr']}", file=sys.stderr)
                return 1
            lazy_parsed = parse_sieve_json_output(lazy_proc["stdout"])
            row["sieve_lazy"] = lazy_parsed
            row["sieve_lazy_proc"] = {
                "wall_s": round(lazy_proc["wall_s"], 4),
                "cpu_s": round(lazy_proc["cpu_s"], 4),
                "rss_mib": round(lazy_proc["rss_mib"], 1),
            }
            row["parity_lazy"] = compare_parity(lean_parsed, lazy_parsed)

        results.append(row)

    print(render_markdown(results))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    failures = collect_parity_failures(results)
    if failures:
        for msg in failures:
            print(f"ERROR: parity mismatch: {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
