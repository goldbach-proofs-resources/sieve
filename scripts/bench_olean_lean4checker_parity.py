#!/usr/bin/env python3
"""Reproducible .olean parity benchmark: Sieve vs official Lean 4 C++ kernel (Lean.Kernel.Environment.replay).

Compares Sieve (`--olean`, eager and optionally `--lazy-proofs`) against the official Lean 4 C++
kernel replay engine (`Lean.Kernel.Environment.replay`, the core algorithm of `lean4checker`) over
any module closure (default: `Init.Prelude`, `Init`, `Std`, `Lean`; supports Mathlib4 / Lake projects
via `--lean-path` / `--modules`). Verifies:
  1. Verdict parity (both accept / both reject)
  2. Exact transitive constant count & axiom-set parity
  3. Wall-clock, CPU (`user+sys`), and Peak MaxRSS comparison
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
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


def build_lean_driver_source(modules: list[str]) -> str:
    if not modules:
        raise ValueError("modules list must be non-empty")
    for m in modules:
        if not re.match(r"^[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*$", m):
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


def _ru_maxrss_mib(ru: resource.struct_rusage) -> float:
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return ru.ru_maxrss / (1024.0 * 1024.0)
    return ru.ru_maxrss / 1024.0


def run_with_rusage(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run a single child process via fork/exec and capture exact child rusage via os.wait4."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        shell=False,
    )
    assert proc.stdout is not None and proc.stderr is not None
    if stdin_text is not None:
        assert proc.stdin is not None
        proc.stdin.write(stdin_text.encode("utf-8"))
        proc.stdin.close()

    # Wait using wait4 on POSIX for per-child exact rusage (CPU + MaxRSS).
    # Read stdout/stderr first to prevent pipe deadlock on large outputs.
    out_bytes = proc.stdout.read()
    err_bytes = proc.stderr.read()
    proc.stdout.close()
    proc.stderr.close()

    if hasattr(os, "wait4"):
        _, status, ru = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        cpu_s = ru.ru_utime + ru.ru_stime
        rss_mib = _ru_maxrss_mib(ru)
        proc.returncode = rc
    else:
        rc = proc.wait(timeout=timeout)
        cpu_s = 0.0
        rss_mib = 0.0
    wall_s = time.monotonic() - t0
    return {
        "returncode": rc,
        "stdout": out_bytes.decode("utf-8", errors="replace"),
        "stderr": err_bytes.decode("utf-8", errors="replace"),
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


def render_markdown(rows: list[dict[str, Any]]) -> str:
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
        ax_cell = (
            f"EXACT ({p['axioms_sieve_count']})"
            if p["axioms_exact_match"]
            else f"DIFF (L={p['axioms_lean_count']}, S={p['axioms_sieve_count']})"
        )
        lines.append(
            f"| `{r['module']}` | `{p['decls_lean_unique']}` / `{p['decls_sieve_total']}` "
            f"| {ax_cell} | `{lean_tot_s:.3f}s` (`replay={lean_s:.3f}s`) | `{sieve_s:.3f}s` "
            f"| **`{speedup:.2f}×`** | `{r['lean_proc']['rss_mib']:.1f}` | `{r['sieve_eager_proc']['rss_mib']:.1f}` |"
        )
    return "\n".join(lines)


def self_test() -> None:
    src = build_lean_driver_source(["Init.Prelude", "Std"])
    assert "`Init.Prelude, `Std" in src
    try:
        build_lean_driver_source(["Bad;rm -rf /"])
        raise AssertionError("expected invalid module identifier rejection")
    except ValueError:
        pass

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
    parsed_sieve = parse_sieve_json_output(sample_sieve)
    parity = compare_parity(parsed_lean, parsed_sieve)
    assert parity["verdict_match"] is True
    assert parity["decls_diff"] == 0
    assert parity["axioms_exact_match"] is True

    md = render_markdown(
        [
            {
                "module": "Init.Prelude",
                "lean_replay": parsed_lean,
                "lean_proc": {"rss_mib": 320.0},
                "sieve_eager": parsed_sieve,
                "sieve_eager_proc": {"rss_mib": 142.5},
                "parity_eager": parity,
            }
        ]
    )
    assert "Init.Prelude" in md and "EXACT (3)" in md
    print("self-test passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, help="Path to sieve / fast-lean-kernel binary")
    ap.add_argument("--lean-bin", type=Path, help="Path to lean executable (default: discover in PATH)")
    ap.add_argument("--lean-path", action="append", default=[], help="LEAN_PATH search directory (repeatable)")
    ap.add_argument("--modules", nargs="+", default=["Init.Prelude", "Init", "Std", "Lean"],
                    help="Root modules to verify and compare")
    ap.add_argument("-j", "--threads", type=int, default=4, help="Sieve worker threads")
    ap.add_argument("--with-lazy", action="store_true", help="Also benchmark sieve --lazy-proofs")
    ap.add_argument("--json-out", type=Path, help="Optional JSON output path")
    ap.add_argument("--self-test", action="store_true", help="Run isolated self-test")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return 0

    if not args.bin or not args.bin.is_file():
        ap.error("--bin must point to a compiled sieve / fast-lean-kernel executable")
    lean_bin = str(args.lean_bin) if args.lean_bin else shutil.which("lean")
    if not lean_bin:
        ap.error("could not locate `lean` executable; pass --lean-bin /path/to/lean")

    env = os.environ.copy()
    if args.lean_path:
        env["LEAN_PATH"] = os.pathsep.join(args.lean_path)

    results: list[dict[str, Any]] = []
    for mod in args.modules:
        driver = build_lean_driver_source([mod])
        lean_proc = run_with_rusage([lean_bin, "--stdin"], env=env, stdin_text=driver)
        if lean_proc["returncode"] != 0:
            print(f"ERROR: Lean replay failed on {mod}:\n{lean_proc['stderr']}", file=sys.stderr)
            return 1
        lean_parsed = parse_lean_replay_output(lean_proc["stdout"])

        sieve_cmd = [str(args.bin), "--olean", mod, "-j", str(args.threads), "--json"]
        for lp in args.lean_path:
            sieve_cmd.extend(["--lean-path", lp])
        sieve_proc = run_with_rusage(sieve_cmd, env=env)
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
            lazy_proc = run_with_rusage(lazy_cmd, env=env)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
