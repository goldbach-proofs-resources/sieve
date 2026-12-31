#!/usr/bin/env python3
"""Dual-kernel differential fuzzer, ddmin minimizer, and soundness mutator.

Subcommands:
  olean      Generate targeted Lean 4.36.0 modules across 10 kernel-corner
             families, compile with official `lean -o`, and differentially
             check `sieve` across 1T / 4T / --lazy-proofs with
             automatic declaration-level ddmin minimization.
  soundness  Run targeted + randomized semantic NDJSON v3.1.0 adversarial
             mutants across 1T and 4T to hunt CRITICAL_FALSE_ACCEPT bugs.
  --self-test Run offline unit tests (CI gate compatible).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


def _safe_print(msg: str) -> None:
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        sys.stdout.write(msg + "\n")
    except UnicodeEncodeError:
        sys.stdout.write(msg.encode(enc, errors="backslashreplace").decode(enc, errors="replace") + "\n")
    sys.stdout.flush()


def _resolve_exe(raw: str) -> str:
    p = Path(raw)
    if p.parent != Path(".") or p.is_absolute():
        return str(p.resolve())
    return shutil.which(raw) or raw


def _is_crash_code(rc: int) -> bool:
    if rc < 0 or rc >= 128:
        return True
    if os.name == "nt" and rc == 3:
        return True  # Windows CRT abort()
    return rc > 2


# ---------------------------------------------------------------------------
# 1. Structured Lean 4.36.0 Generators (10 kernel-corner families)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GeneratedCase:
    family: str
    seed: int
    module_name: str
    imports: tuple[str, ...]
    decls: tuple[str, ...]

    def render(self) -> str:
        imps = self.imports if self.imports else ("Init.Core",)
        hdr = "prelude\n" + "\n".join(f"import {imp}" for imp in imps)
        body = "\n\n".join(self.decls)
        return (hdr + "\n\n" + body + "\n") if body else (hdr + "\n")


def _gen_structure_eta_unit(rng: random.Random, idx: int) -> GeneratedCase:
    lvl = rng.choice(["0", "1", "u", "(u + 1)"])
    u_hdr = ".{u}" if "u" in lvl else ""
    decls = [
        f"structure UnitLike{idx}{u_hdr} : Type {lvl} where",
        f"structure UnitProp{idx} : Prop where",
        f"structure NestedUnit{idx}{u_hdr} : Type {lvl} where\n  a : UnitLike{idx}{u_hdr}\n  b : UnitProp{idx}",
        f"theorem eta_fvar_unit_{idx}{u_hdr} (f : Nat → UnitLike{idx}{u_hdr}) : f {rng.randint(0, 5)} = f {rng.randint(6, 20)} := rfl",
        f"theorem eta_fvar_punit_{idx}.{{u}} (f : Nat → PUnit.{{u + 1}}) : f {rng.randint(0, 3)} = f {rng.randint(4, 15)} := rfl",
        f"theorem eta_nested_unit_{idx}{u_hdr} (x : NestedUnit{idx}{u_hdr}) : NestedUnit{idx}.mk x.a x.b = x := rfl",
        f"theorem eta_lam_unit_{idx}{u_hdr} (x : UnitLike{idx}{u_hdr}) : (fun _ : Nat => x) 0 = UnitLike{idx}.mk := rfl",
        f"noncomputable def rec_unit_{idx}{u_hdr} (x : UnitLike{idx}{u_hdr}) : Nat := UnitLike{idx}.rec {rng.randint(1, 9)} x",
        f"theorem rec_unit_eq_{idx}{u_hdr} (x : UnitLike{idx}{u_hdr}) : rec_unit_{idx} x = rec_unit_{idx} UnitLike{idx}.mk := rfl",
    ]
    return GeneratedCase("structure_eta_unit", idx, f"FuzzUnitEta{idx}", ("Init.Core",), tuple(decls))


def _gen_structure_eta_1field(rng: random.Random, idx: int) -> GeneratedCase:
    k = rng.randint(1, 50)
    decls = [
        f"structure Box{idx}.{{u}} (α : Type u) where\n  val : α",
        f"structure DepPair{idx} (P : Nat → Prop) where\n  n : Nat\n  h : P n",
        f"theorem box_eta_{idx}.{{u}} {{α : Type u}} (b : Box{idx} α) : Box{idx}.mk b.val = b := rfl",
        f"theorem box_proj_app_{idx} (f : Nat → Box{idx} Nat) : Box{idx}.mk (f {k}).val = f {k} := rfl",
        f"theorem box_rec_eta_{idx} (b : Box{idx} Nat) : Box{idx}.rec (fun x => x + 1) b = b.val + 1 := rfl",
        f"theorem dep_pair_eta_{idx} (P : Nat → Prop) (x : DepPair{idx} P) : DepPair{idx}.mk x.n x.h = x := rfl",
        f"theorem dep_pair_proj_irrel_{idx} (P : Nat → Prop) (n : Nat) (h1 h2 : P n) : DepPair{idx}.mk n h1 = DepPair{idx}.mk n h2 := rfl",
    ]
    return GeneratedCase("structure_eta_1field", idx, f"FuzzBoxEta{idx}", ("Init.Core",), tuple(decls))


def _gen_nested_rec_proj(rng: random.Random, idx: int) -> GeneratedCase:
    extra = "\n  tag : String" if rng.choice([True, False]) else ""
    extra_val = ' "ok"' if extra else ""
    lbl = rng.randint(1, 99)
    decls = [
        f"structure RecTree{idx} where\n  label : Nat{extra}\n  kids : List RecTree{idx}",
        f"structure OptChain{idx} where\n  val : Nat\n  next : Option OptChain{idx}",
        f"def get_label_{idx} (t : RecTree{idx}) : Nat := t.label",
        f"def get_kids_{idx} (t : RecTree{idx}) : List RecTree{idx} := t.kids",
        f"def get_next_{idx} (c : OptChain{idx}) : Option OptChain{idx} := c.next",
        f"theorem proj_rec_tree_{idx} : (RecTree{idx}.mk {lbl}{extra_val} List.nil).label = {lbl} := rfl",
        f"theorem proj_opt_chain_{idx} (n : Nat) : (OptChain{idx}.mk n none).val = n := rfl",
        f"theorem proj_opt_next_{idx} (n : Nat) : (OptChain{idx}.mk n none).next = none := rfl",
    ]
    return GeneratedCase("nested_rec_proj", idx, f"FuzzNestedProj{idx}", ("Init.Core",), tuple(decls))


def _gen_universe_poly(rng: random.Random, idx: int) -> GeneratedCase:
    k1, k2 = rng.randint(0, 3), rng.randint(0, 3)
    decls = [
        f"def uId{idx}.{{u, v}} (α : Sort (imax u v)) (x : α) : α := x",
        f"def uMax{idx}.{{u, v, w}} (α : Sort (max (max u v) w)) (x : α) : α := x",
        f"def uLift{idx}.{{u, v}} (α : Type u) : Type (max u v) := PUnit.{{v + 1}} → α",
        f"theorem u_imax_zero_{idx}.{{u}} (P : Prop) (h : P) : uId{idx}.{{u, 0}} P h = h := rfl",
        f"theorem u_max_comm_{idx}.{{u, v}} (α : Sort (max u v)) (x : α) : uMax{idx}.{{u, v, 0}} α x = uMax{idx}.{{v, u, 0}} α x := rfl",
        f"theorem u_succ_reuse_{idx}.{{u, v}} (α : Sort (max (u + {k1}) (v + {k2}))) (x : α) : uMax{idx}.{{u + {k1}, v + {k2}, u + {k1}}} α x = x := rfl",
        f"theorem u_repeated_inst_{idx}.{{u, v, w}} (α : Sort (max u (max v w))) (x : α) : uMax{idx}.{{u, v, w}} α (uMax{idx}.{{u, v, w}} α x) = x := rfl",
    ]
    return GeneratedCase("universe_poly", idx, f"FuzzUniv{idx}", ("Init.Core",), tuple(decls))


def _gen_k_like_and_proof_irrel(rng: random.Random, idx: int) -> GeneratedCase:
    v = rng.randint(1, 30)
    decls = [
        f"inductive MyEq{idx}.{{u}} {{α : Sort u}} (a : α) : α → Prop where\n  | refl : MyEq{idx} a a",
        f"inductive MyAcc{idx} (n : Nat) : Prop where\n  | mk : MyAcc{idx} n",
        f"theorem k_like_elim_{idx} (h : MyEq{idx} {v} {v}) : MyEq{idx}.rec (motive := fun _ _ => Nat) {v + 1} h = {v + 1} := rfl",
        f"theorem k_like_irrel_{idx} (h1 h2 : MyEq{idx} {v} {v}) : h1 = h2 := rfl",
        f"theorem proof_irrel_binder_{idx} (P : Nat → Prop) (f g : ∀ n, P n) : f = g := rfl",
        f"theorem prop_elim_unit_{idx} (h : MyAcc{idx} {v}) : MyAcc{idx}.rec (motive := fun _ => Nat) {v} h = {v} := rfl",
        f"theorem subsingleton_app_{idx} (P : Prop) (a b : P) (f : P → Nat) : f a = f b := rfl",
    ]
    return GeneratedCase("k_like_and_proof_irrel", idx, f"FuzzKLike{idx}", ("Init.Core",), tuple(decls))


def _gen_quot_and_defeq(rng: random.Random, idx: int) -> GeneratedCase:
    c = rng.randint(1, 20)
    decls = [
        f"def rel{idx} (a b : Nat) : Prop := a % 2 = b % 2",
        f"def Q{idx} : Type := Quot rel{idx}",
        f"def qmk{idx} (n : Nat) : Q{idx} := Quot.mk rel{idx} n",
        f"def qpar{idx} : Q{idx} → Nat := Quot.lift (fun n => n % 2) (fun _ _ h => h)",
        f"theorem quot_lift_beta_{idx} (n : Nat) : qpar{idx} (qmk{idx} n) = n % 2 := rfl",
        f"theorem quot_lift_let_{idx} : (let x := qmk{idx} {c}; qpar{idx} x) = {c % 2} := rfl",
        f"theorem quot_sound_irrel_{idx} (a b : Nat) (h1 h2 : rel{idx} a b) : Quot.sound h1 = Quot.sound h2 := rfl",
        f"theorem quot_ind_prop_{idx} (P : Q{idx} → Prop) (h : ∀ n, P (qmk{idx} n)) (q : Q{idx}) : P q := Quot.ind h q",
    ]
    return GeneratedCase("quot_and_defeq", idx, f"FuzzQuot{idx}", ("Init.Core",), tuple(decls))


def _gen_nat_biglit_stuck(rng: random.Random, idx: int) -> GeneratedCase:
    big1 = rng.choice([0xD800, 0x110000, (1 << 32) - 1, (1 << 32) + 7, (1 << 64) + 13, (1 << 80) + 5])
    big2 = rng.choice([17, 255, 0xFFFF, (1 << 32) + 3, (1 << 64) - 1])
    small = rng.randint(1, 15)
    decls = [
        f"theorem nat_big_add_{idx} : ({big1} : Nat) + {big2} = {big1 + big2} := rfl",
        f"theorem nat_big_sub_{idx} : ({big1} : Nat) - {big2} = {max(0, big1 - big2)} := rfl",
        f"theorem nat_big_mul_{idx} : ({big1} : Nat) * {small} = {big1 * small} := rfl",
        f"theorem nat_big_div_{idx} : ({big1} : Nat) / {small} = {big1 // small} := rfl",
        f"theorem nat_big_mod_{idx} : ({big1} : Nat) % {small} = {big1 % small} := rfl",
        f"theorem nat_big_beq_{idx} : Nat.beq {big1} {big1} = true := rfl",
        f"theorem nat_big_ble_{idx} : Nat.ble {small} {big1} = true := rfl",
        f"theorem nat_stuck_fvar_add_{idx} (x : Nat) : x + {big1} = x + {big1} := rfl",
        f"theorem nat_stuck_fvar_ble_{idx} (x : Nat) : Nat.ble x {big1} = Nat.ble x {big1} := rfl",
        f"theorem nat_stuck_fvar_sub_{idx} (x : Nat) : {big1} - x = {big1} - x := rfl",
        f"theorem nat_stuck_fvar_mod_{idx} (x : Nat) : x % {big1} = x % {big1} := rfl",
    ]
    return GeneratedCase("nat_biglit_stuck", idx, f"FuzzNatBig{idx}", ("Init.Core",), tuple(decls))


def _gen_partial_opaque_unsafe(rng: random.Random, idx: int) -> GeneratedCase:
    k = rng.randint(1, 20)
    decls = [
        f"opaque opqVal{idx} : Nat := {k}",
        f"theorem opq_refl_{idx} : opqVal{idx} = opqVal{idx} := rfl",
        f"partial def partNonRec{idx} (n : Nat) : Nat := n + {k}",
        f"theorem part_nonrec_refl_{idx} (n : Nat) : partNonRec{idx} n = partNonRec{idx} n := rfl",
        f"partial def partSelfRec{idx} (n : Nat) : Nat :=\n  if n == 0 then 0 else partSelfRec{idx} (n - 1)",
        f"theorem part_selfrec_refl_{idx} (n : Nat) : partSelfRec{idx} n = partSelfRec{idx} n := rfl",
        f"private def privHelper{idx} (n : Nat) : Nat := n * 2 + {k}",
        f"theorem use_priv_{idx} : privHelper{idx} 3 = {6 + k} := rfl",
    ]
    return GeneratedCase("partial_opaque_unsafe", idx, f"FuzzPartial{idx}", ("Init.Core",), tuple(decls))


def _gen_string_and_char(rng: random.Random, idx: int) -> GeneratedCase:
    s1 = rng.choice(["", "a", "hello", "ℕ⊢→", "哥德巴赫"])
    s2 = rng.choice(["", "b", "world", "∀x"])
    decls = [
        f'def strA{idx} : String := "{s1}"',
        f'def strB{idx} : String := "{s2}"',
        f'theorem str_refl_{idx} : strA{idx} = "{s1}" := rfl',
        f'theorem str_b_refl_{idx} : strB{idx} = "{s2}" := rfl',
        f'theorem str_id_{idx} : (fun s : String => s) "{s1}" = "{s1}" := rfl',
        f'theorem str_let_{idx} : (let s := "{s1}"; s) = strA{idx} := rfl',
    ]
    return GeneratedCase("string_and_char", idx, f"FuzzStr{idx}", ("Init.Core",), tuple(decls))


def _gen_lazy_delta_and_let(rng: random.Random, idx: int) -> GeneratedCase:
    depth = rng.randint(4, 10)
    let_lines = [f"  let x0 : Nat := {rng.randint(1, 7)}"]
    for d in range(1, depth):
        let_lines.append(f"  let x{d} : Nat := x{d-1} + x{d-1}")
    let_expr = "\n".join(let_lines) + f"\n  x{depth-1}"
    decls = [
        f"abbrev abvAdd{idx} (a b : Nat) : Nat := a + b",
        f"def defAdd{idx} (a b : Nat) : Nat := abvAdd{idx} a b",
        f"def letChain{idx} : Nat :=\n{let_expr}",
        f"theorem let_chain_refl_{idx} : letChain{idx} = letChain{idx} := rfl",
        f"theorem delta_unfold_{idx} (n : Nat) : defAdd{idx} n 0 = n + 0 := rfl",
        f"def applyN{idx} (f : Nat → Nat) : Nat → Nat → Nat\n  | 0, x => x\n  | n + 1, x => f (applyN{idx} f n x)",
        f"theorem apply_n_beta_{idx} : applyN{idx} (fun x => x + 1) {depth} 0 = {depth} := rfl",
    ]
    return GeneratedCase("lazy_delta_and_let", idx, f"FuzzDeltaLet{idx}", ("Init.Core",), tuple(decls))


FAMILIES: dict[str, Callable[[random.Random, int], GeneratedCase]] = {
    "structure_eta_unit": _gen_structure_eta_unit,
    "structure_eta_1field": _gen_structure_eta_1field,
    "nested_rec_proj": _gen_nested_rec_proj,
    "universe_poly": _gen_universe_poly,
    "k_like_and_proof_irrel": _gen_k_like_and_proof_irrel,
    "quot_and_defeq": _gen_quot_and_defeq,
    "nat_biglit_stuck": _gen_nat_biglit_stuck,
    "partial_opaque_unsafe": _gen_partial_opaque_unsafe,
    "string_and_char": _gen_string_and_char,
    "lazy_delta_and_let": _gen_lazy_delta_and_let,
}


def generate_batch(seed: int, count: int, families: list[str] | None = None) -> list[GeneratedCase]:
    rng = random.Random(seed)
    chosen = families if families else list(FAMILIES.keys())
    return [FAMILIES[chosen[i % len(chosen)]](rng, i) for i in range(count)]


# ---------------------------------------------------------------------------
# 2. Declaration-level ddmin Minimizer (including empty-body check)
# ---------------------------------------------------------------------------

def minimize_case(case: GeneratedCase, still_reproduces: Callable[[GeneratedCase], bool]) -> GeneratedCase:
    decls = list(case.decls)
    n = 2
    while len(decls) >= 2:
        chunk_size = max(1, (len(decls) + n - 1) // n)
        reduced = False
        for start in range(0, len(decls), chunk_size):
            cand_decls = decls[:start] + decls[start + chunk_size :]
            if not cand_decls:
                continue
            cand = GeneratedCase(case.family, case.seed, case.module_name, case.imports, tuple(cand_decls))
            if still_reproduces(cand):
                decls = cand_decls
                n = max(2, n - 1)
                reduced = True
                break
        if not reduced:
            if n >= len(decls):
                break
            n = min(len(decls), n * 2)

    if len(decls) == 1:
        empty_cand = GeneratedCase(case.family, case.seed, case.module_name, case.imports, ())
        if still_reproduces(empty_cand):
            decls = []
    return GeneratedCase(case.family, case.seed, case.module_name, case.imports, tuple(decls))


# ---------------------------------------------------------------------------
# 3. Olean Differential Campaign Runner
# ---------------------------------------------------------------------------

@dataclass
class FlkRun:
    mode: str
    exit_code: int | None
    timed_out: bool
    wall_s: float
    outcome: str
    error: str


@dataclass
class CaseResult:
    family: str
    module: str
    lean_compile_ok: bool
    lean_wall_s: float
    divergence: str | None
    runs: list[FlkRun]
    minimized_path: str | None = None


def _run_lean_compile(lean_bin: str, src_path: Path, olean_path: Path, syslib: Path, timeout_s: float) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["LEAN_PATH"] = str(syslib.resolve())
    try:
        proc = subprocess.run(
            [lean_bin, f"--root={src_path.parent}", "-o", str(olean_path), str(src_path)],
            cwd=src_path.parent,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return proc.returncode == 0 and olean_path.is_file(), round(time.perf_counter() - t0, 3), (proc.stderr or proc.stdout).strip()
    except subprocess.TimeoutExpired:
        return False, round(time.perf_counter() - t0, 3), "lean compile timeout"
    except OSError as exc:
        return False, round(time.perf_counter() - t0, 3), f"launch error: {exc}"


def _run_flk_olean(flk_bin: str, module_name: str, lean_path: str, extra_args: list[str], mode_label: str, timeout_s: float) -> FlkRun:
    t0 = time.perf_counter()
    cmd = [flk_bin, "--olean", module_name, "--lean-path", lean_path, "--json", *extra_args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
        wall = round(time.perf_counter() - t0, 3)
        outcome, err = "unknown", ""
        if proc.stdout.strip():
            try:
                run = json.loads(proc.stdout.strip())["runs"][0]
                outcome = str(run.get("outcome", "unknown"))
                err = str(run.get("error") or "")
            except Exception:
                err = proc.stdout.strip()[-200:]
        if proc.returncode != 0 and not err:
            err = (proc.stderr or "").strip()[-300:]
        if _is_crash_code(proc.returncode):
            outcome = "crash"
        elif proc.returncode == 2:
            outcome = "declined_or_cli_err"
        return FlkRun(mode_label, proc.returncode, False, wall, outcome, err)
    except subprocess.TimeoutExpired:
        return FlkRun(mode_label, None, True, round(time.perf_counter() - t0, 3), "timeout", f"exceeded {timeout_s}s")
    except OSError as exc:
        return FlkRun(mode_label, -1, False, round(time.perf_counter() - t0, 3), "crash", f"launch error: {exc}")


def _classify_olean_divergence(runs: list[FlkRun]) -> str | None:
    if any(r.outcome == "crash" for r in runs):
        return "CRASH"
    if any(r.timed_out for r in runs):
        return "TIMEOUT"
    if len({(r.exit_code, r.outcome) for r in runs}) > 1:
        return "THREAD_DIVERGENCE"
    if any(r.exit_code != 0 or r.outcome != "accepted" for r in runs):
        return "FALSE_REJECT"
    return None


def _error_signature(div: str, runs: list[FlkRun]) -> str:
    failing = [(r.mode, re.sub(r"\d+", "<N>", r.error)[:100]) for r in runs if r.exit_code != 0 or r.outcome != "accepted"]
    return f"{div}:{failing[0] if failing else ''}"


def _evaluate_olean_case(
    case: GeneratedCase,
    work_dir: Path,
    lean_bin: str,
    flk_bin: str,
    syslib: Path,
    modes: list[tuple[str, list[str]]],
    timeout_s: float,
) -> tuple[bool, float, str | None, list[FlkRun], str]:
    src = work_dir / f"{case.module_name}.lean"
    olean = work_dir / f"{case.module_name}.olean"
    src.write_text(case.render(), encoding="utf-8", newline="\n")
    ok, lean_wall, lean_err = _run_lean_compile(lean_bin, src, olean, syslib, timeout_s=max(20.0, timeout_s))
    if not ok:
        return False, lean_wall, None, [], lean_err
    sep = ";" if os.name == "nt" else ":"
    lean_path = f"{work_dir}{sep}{syslib.resolve()}"
    runs = [_run_flk_olean(flk_bin, case.module_name, lean_path, args, label, timeout_s) for label, args in modes]
    return True, lean_wall, _classify_olean_divergence(runs), runs, ""


def _run_olean_campaign(args: argparse.Namespace) -> int:
    lean_bin = _resolve_exe(args.lean)
    flk_bin = _resolve_exe(args.flk)
    syslib = args.syslib.resolve()
    fams = None if args.families == "all" else [f.strip() for f in args.families.split(",") if f.strip()]
    cases = generate_batch(args.seed, args.count, fams)

    modes: list[tuple[str, list[str]]] = [("1T", ["--threads", "1"]), ("4T", ["--threads", "4"])]
    try:
        hp = subprocess.run([flk_bin, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10.0)
        if "--lazy-proofs" in (hp.stdout + hp.stderr):
            modes.append(("4T-lazy", ["--threads", "4", "--lazy-proofs"]))
    except (subprocess.TimeoutExpired, OSError):
        pass

    run_dir = args.out_dir / f"run_{int(time.time())}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results: list[CaseResult] = []
    seen_sigs: set[str] = set()
    repro_idx = 0
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="dual_kernel_fuzz_") as td:
        tmp_root = Path(td)

        def _worker(c: GeneratedCase) -> CaseResult:
            wdir = tmp_root / c.module_name
            wdir.mkdir(parents=True, exist_ok=True)
            ok, lwall, div, runs, lerr = _evaluate_olean_case(c, wdir, lean_bin, flk_bin, syslib, modes, args.timeout)
            if not ok:
                return CaseResult(c.family, c.module_name, False, lwall, None, [FlkRun("lean", 1, False, lwall, "compile_err", lerr[:200])])
            return CaseResult(c.family, c.module_name, True, lwall, div, runs)

        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = {ex.submit(_worker, c): c for c in cases}
            for fut in as_completed(futs):
                orig_case = futs[fut]
                res = fut.result()
                if res.divergence is not None:
                    sig = _error_signature(res.divergence, res.runs)
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        repro_idx += 1
                        cand_counter = 0

                        def _repro_check(cand: GeneratedCase) -> bool:
                            nonlocal cand_counter
                            cand_counter += 1
                            cdir = tmp_root / f"min_{orig_case.module_name}_{cand_counter}"
                            cdir.mkdir(parents=True, exist_ok=True)
                            ok_c, _, div_c, runs_c, _ = _evaluate_olean_case(cand, cdir, lean_bin, flk_bin, syslib, modes, args.timeout)
                            return ok_c and div_c == res.divergence and _error_signature(div_c, runs_c) == sig

                        minimized = minimize_case(orig_case, _repro_check)
                        final_dir = tmp_root / f"min_{orig_case.module_name}_final"
                        final_dir.mkdir(parents=True, exist_ok=True)
                        _, _, _, final_runs, _ = _evaluate_olean_case(minimized, final_dir, lean_bin, flk_bin, syslib, modes, args.timeout)
                        rdir = run_dir / f"repro_{repro_idx:03d}_{minimized.family}_{res.divergence.lower()}"
                        rdir.mkdir(parents=True, exist_ok=True)
                        lean_file = rdir / f"{minimized.module_name}.lean"
                        lean_file.write_text(minimized.render(), encoding="utf-8", newline="\n")
                        (rdir / "report.json").write_text(
                            json.dumps({"family": minimized.family, "divergence": res.divergence, "runs": [asdict(r) for r in final_runs]}, indent=2),
                            encoding="utf-8",
                            newline="\n",
                        )
                        res.minimized_path = str(lean_file)
                results.append(res)
                status = res.divergence or ("PASS" if res.lean_compile_ok else "LEAN_ERR")
                flk_ms = "/".join(f"{r.mode}:{r.wall_s}s" for r in res.runs if r.mode != "lean")
                _safe_print(f"[{res.family:22s}] {res.module:18s} -> {status:17s} (lean={res.lean_wall_s}s {flk_ms})")

    compiled = sum(1 for r in results if r.lean_compile_ok)
    compile_errs = len(results) - compiled
    divergences = sum(1 for r in results if r.divergence is not None)
    summary = {
        "seed": args.seed,
        "total_cases": len(results),
        "lean_compiled": compiled,
        "lean_compile_errors": compile_errs,
        "passed": sum(1 for r in results if r.lean_compile_ok and r.divergence is None),
        "divergences": divergences,
        "unique_repros": repro_idx,
        "modes": [m[0] for m in modes],
        "wall_s": round(time.perf_counter() - t_start, 2),
        "results": [asdict(r) for r in results],
    }
    report_path = run_dir / "campaign_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    _safe_print(f"Campaign complete in {summary['wall_s']}s: {summary['passed']}/{compiled} passed, {compile_errs} compile errors, {divergences} divergences. Report: {report_path}")
    return 1 if (divergences > 0 or compile_errs > 0 or compiled == 0) else 0


# ---------------------------------------------------------------------------
# 4. Adversarial NDJSON v3.1.0 Soundness Mutator (False-Accept Hunter)
# ---------------------------------------------------------------------------

class NdjsonBuilder:
    def __init__(self) -> None:
        self.lines: list[dict] = [{"meta": {"format": {"version": "3.1.0"}}}]
        self._next_name = 1
        self._next_level = 1
        self._next_expr = 0

    def name_str(self, parent: int, s: str) -> int:
        nid = self._next_name
        self._next_name += 1
        self.lines.append({"in": nid, "str": {"pre": parent, "str": s}})
        return nid

    def level_succ(self, u: int) -> int:
        lid = self._next_level
        self._next_level += 1
        self.lines.append({"il": lid, "succ": u})
        return lid

    def level_imax(self, u: int, v: int) -> int:
        lid = self._next_level
        self._next_level += 1
        self.lines.append({"il": lid, "imax": [u, v]})
        return lid

    def level_param(self, nid: int) -> int:
        lid = self._next_level
        self._next_level += 1
        self.lines.append({"il": lid, "param": nid})
        return lid

    def bvar(self, idx: int) -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "bvar": idx})
        return eid

    def sort(self, lid: int) -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "sort": lid})
        return eid

    def const(self, nid: int, levels: list[int] | None = None) -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "const": {"name": nid, "us": levels or []}})
        return eid

    def app(self, fn: int, arg: int) -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "app": {"fn": fn, "arg": arg}})
        return eid

    def lam(self, nid: int, ty: int, body: int, bi: str = "default") -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "lam": {"name": nid, "type": ty, "body": body, "binderInfo": bi}})
        return eid

    def forall(self, nid: int, ty: int, body: int, bi: str = "default") -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "forallE": {"name": nid, "type": ty, "body": body, "binderInfo": bi}})
        return eid

    def proj(self, type_name: int, idx: int, struct_expr: int) -> int:
        eid = self._next_expr
        self._next_expr += 1
        self.lines.append({"ie": eid, "proj": {"typeName": type_name, "idx": idx, "struct": struct_expr}})
        return eid

    def decl_axiom(self, name: int, ty: int, level_params: list[int] | None = None, is_unsafe: bool = False) -> None:
        self.lines.append({"axiom": {"name": name, "levelParams": level_params or [], "type": ty, "isUnsafe": is_unsafe}})

    def decl_def(self, name: int, ty: int, val: int, level_params: list[int] | None = None, safety: str = "safe") -> None:
        self.lines.append({"def": {"name": name, "levelParams": level_params or [], "type": ty, "value": val, "hints": "abbrev", "safety": safety, "all": [name]}})

    def decl_thm(self, name: int, ty: int, val: int, level_params: list[int] | None = None) -> None:
        self.lines.append({"thm": {"name": name, "levelParams": level_params or [], "type": ty, "value": val, "all": [name]}})

    def render(self) -> str:
        return "\n".join(json.dumps(x, separators=(",", ":")) for x in self.lines) + "\n"


def _build_valid_baseline() -> tuple[NdjsonBuilder, dict[str, int]]:
    b = NdjsonBuilder()
    u = b.name_str(0, "u")
    lu = b.level_param(u)
    l1 = b.level_succ(0)
    prop = b.sort(0)
    type0 = b.sort(l1)
    sort_u = b.sort(lu)
    b0, b1 = b.bvar(0), b.bvar(1)
    id_n = b.name_str(0, "MyId")
    a_n, x_n = b.name_str(0, "a"), b.name_str(0, "x")
    b.decl_def(id_n, b.forall(a_n, sort_u, b.forall(x_n, b0, b1)), b.lam(a_n, sort_u, b.lam(x_n, b0, b0)), level_params=[u])
    p_ty_n, p_val_n = b.name_str(0, "P"), b.name_str(0, "p")
    b.decl_axiom(p_ty_n, prop)
    p_ty_c = b.const(p_ty_n)
    b.decl_axiom(p_val_n, p_ty_c)
    t_n = b.name_str(0, "thm_ok")
    b.decl_thm(t_n, p_ty_c, b.app(b.app(b.const(id_n, [0]), p_ty_c), b.const(p_val_n)))
    return b, {"id_n": id_n, "l1": l1, "b0": b0, "prop": prop, "type0": type0}


def build_soundness_cases(seed: int, n_mutants: int) -> tuple[list[tuple[str, str, str]], int]:
    suite: list[tuple[str, str, str]] = []
    base, ids = _build_valid_baseline()
    suite.append(("baseline_valid_id", "accept", base.render()))

    # Targeted soundness traps (all must be rejected)
    b, bi = _build_valid_baseline()
    b.decl_thm(b.name_str(0, "bad_non_prop_thm"), bi["type0"], bi["prop"])
    suite.append(("non_prop_theorem", "reject", b.render()))

    b = NdjsonBuilder()
    prop, fn = b.sort(0), b.name_str(0, "False")
    b.decl_axiom(fn, prop)
    fc, bn = b.const(fn), b.name_str(0, "boom")
    b.decl_def(bn, fc, prop, safety="partial")
    b.decl_thm(b.name_str(0, "prove_false"), fc, b.const(bn))
    suite.append(("partial_inhabits_false", "reject", b.render()))

    b = NdjsonBuilder()
    prop, fn = b.sort(0), b.name_str(0, "False")
    b.decl_axiom(fn, prop)
    fc, ln = b.const(fn), b.name_str(0, "loop")
    lc = b.const(ln)
    b.decl_def(ln, fc, lc, safety="partial")
    b.decl_thm(b.name_str(0, "prove_false_loop"), fc, lc)
    suite.append(("self_rec_partial_leak", "reject", b.render()))

    b = NdjsonBuilder()
    u = b.name_str(0, "u")
    lu = b.level_param(u)
    su, simax = b.sort(lu), b.sort(b.level_imax(lu, 0))
    an, b0 = b.name_str(0, "a"), b.bvar(0)
    b.decl_def(b.name_str(0, "bad_imax_cast"), b.forall(an, su, simax), b.lam(an, su, b0), level_params=[u])
    suite.append(("universe_imax_lie", "reject", b.render()))

    b, bi = _build_valid_baseline()
    pn = b.name_str(0, "P2")
    b.decl_axiom(pn, bi["prop"])
    b.decl_def(b.name_str(0, "bad_level_arity"), bi["prop"], b.app(b.const(bi["id_n"], [0, 0]), b.const(pn)))
    suite.append(("level_arity_mismatch", "reject", b.render()))

    b, bi = _build_valid_baseline()
    b.decl_axiom(b.name_str(0, "P"), bi["prop"])
    suite.append(("duplicate_decl_name", "reject", b.render()))

    b = NdjsonBuilder()
    b.decl_axiom(b.name_str(0, "loose_bvar_decl"), b.bvar(0))
    suite.append(("loose_bvar_top_level", "reject", b.render()))

    b = NdjsonBuilder()
    tn, xn = b.name_str(0, "OpaqueT"), b.name_str(0, "x")
    b.decl_axiom(tn, b.sort(b.level_succ(0)))
    b.decl_axiom(xn, b.const(tn))
    b.decl_def(b.name_str(0, "bad_proj"), b.const(tn), b.proj(tn, 0, b.const(xn)))
    suite.append(("proj_on_non_structure", "reject", b.render()))

    b = NdjsonBuilder()
    lu = b.level_param(b.name_str(0, "u"))
    b.decl_axiom(b.name_str(0, "undeclared_lp"), b.sort(lu), level_params=[])
    suite.append(("undeclared_level_param", "reject", b.render()))

    b = NdjsonBuilder()
    an = b.name_str(0, "Later")
    b.decl_axiom(b.name_str(0, "Early"), b.const(an))
    b.decl_axiom(an, b.sort(0))
    suite.append(("forward_ref_decl", "reject", b.render()))

    # Randomized semantic mutants using exact builder-returned IDs
    rng = random.Random(seed)
    ops = ("corrupt_bvar", "swap_level_succ_zero", "corrupt_thm_val_to_type", "corrupt_def_safety_unsafe", "corrupt_const_extra_level", "corrupt_lam_type_to_bvar")
    for i in range(n_mutants):
        op = ops[i % len(ops)]
        lines = copy.deepcopy(base.lines)
        if op == "corrupt_bvar":
            for obj in lines:
                if "bvar" in obj:
                    obj["bvar"] = obj["bvar"] + rng.randint(1, 5)
                    break
        elif op == "swap_level_succ_zero":
            for obj in lines:
                if "const" in obj and obj["const"]["name"] == ids["id_n"] and obj["const"]["us"] == [0]:
                    obj["const"]["us"] = [ids["l1"]]
                    break
        elif op == "corrupt_thm_val_to_type":
            for obj in lines:
                if "thm" in obj:
                    obj["thm"]["value"] = obj["thm"]["type"]
                    break
        elif op == "corrupt_def_safety_unsafe":
            for obj in lines:
                if "def" in obj:
                    obj["def"]["safety"] = "unsafe"
                    break
        elif op == "corrupt_const_extra_level":
            for obj in lines:
                if "const" in obj and obj["const"]["name"] == ids["id_n"] and obj["const"]["us"] == [0]:
                    obj["const"]["us"] = [0, 0]
                    break
        elif op == "corrupt_lam_type_to_bvar":
            for obj in lines:
                if "lam" in obj and obj["lam"]["type"] != ids["b0"]:
                    obj["lam"]["type"] = ids["b0"]
                    break
        suite.append((f"mut_{i:03d}_{op}", "reject", "\n".join(json.dumps(x, separators=(",", ":")) for x in lines) + "\n"))

    distinct_payloads = len({text for _, _, text in suite})
    return suite, distinct_payloads


def classify_soundness_verdict(expected: str, r1: tuple[int | None, str], r4: tuple[int | None, str]) -> str:
    rc1, out1 = r1
    rc4, out4 = r4
    # CRITICAL_FALSE_ACCEPT always takes top priority (never shadowed by thread divergence/crash/timeout)
    if expected == "reject" and ((rc1 == 0 and out1 == "accepted") or (rc4 == 0 and out4 == "accepted") or rc1 == 0 or rc4 == 0):
        return "CRITICAL_FALSE_ACCEPT"
    if rc1 is None or rc4 is None:
        return "TIMEOUT"
    if _is_crash_code(rc1) or _is_crash_code(rc4):
        return "CRASH"
    if (rc1, out1) != (rc4, out4):
        return "THREAD_DIVERGENCE"
    if expected == "reject":
        return "OK" if (rc1 == 1 and out1 == "rejected") else "UNEXPECTED_DECLINE_OR_ERR"
    return "OK" if (rc1 == 0 and out1 == "accepted") else "FALSE_REJECT"


def _run_flk_ndjson(flk_bin: str, path: Path, threads: int, timeout_s: float) -> tuple[int | None, str, str]:
    try:
        proc = subprocess.run(
            [flk_bin, "--threads", str(threads), "--json", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        outcome, err = "unknown", ""
        if proc.stdout.strip():
            try:
                run = json.loads(proc.stdout.strip())["runs"][0]
                outcome = str(run.get("outcome", "unknown"))
                err = str(run.get("error") or "")
            except Exception:
                err = proc.stdout.strip()[-200:]
        if proc.returncode != 0 and not err:
            err = (proc.stderr or "").strip()[-200:]
        return proc.returncode, outcome, err
    except subprocess.TimeoutExpired:
        return None, "timeout", "timeout"
    except OSError as exc:
        return -1, "crash", f"launch error: {exc}"


def _run_soundness_campaign(args: argparse.Namespace) -> int:
    flk_bin = _resolve_exe(args.flk)
    cases, distinct_payloads = build_soundness_cases(args.seed, args.mutants)
    t_start = time.perf_counter()
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="flk_soundness_") as td:
        tmp = Path(td)
        for name, expected, text in cases:
            p = tmp / f"{name}.ndjson"
            p.write_text(text, encoding="utf-8", newline="\n")
            rc1, out1, err1 = _run_flk_ndjson(flk_bin, p, 1, args.timeout)
            rc4, out4, err4 = _run_flk_ndjson(flk_bin, p, 4, args.timeout)
            verdict = classify_soundness_verdict(expected, (rc1, out1), (rc4, out4))
            results.append({"name": name, "expected": expected, "rc_1t": rc1, "out_1t": out1, "rc_4t": rc4, "out_4t": out4, "verdict": verdict, "err": err1 or err4})
            if verdict != "OK":
                _safe_print(f"[ALERT] {name}: verdict={verdict} r1=({rc1},{out1}) r4=({rc4},{out4}) err={err1 or err4}")

    criticals = sum(1 for r in results if r["verdict"] == "CRITICAL_FALSE_ACCEPT")
    anomalies = sum(1 for r in results if r["verdict"] != "OK")
    summary = {
        "total_cases": len(results),
        "distinct_payloads": distinct_payloads,
        "ok": len(results) - anomalies,
        "critical_false_accepts": criticals,
        "anomalies": anomalies,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    _safe_print(f"Soundness hunt complete in {summary['wall_s']}s: {summary['ok']}/{summary['total_cases']} OK ({distinct_payloads} distinct payloads), {criticals} CRITICAL_FALSE_ACCEPT, {anomalies} anomalies.")
    return 1 if anomalies > 0 else 0


# ---------------------------------------------------------------------------
# 5. Offline Self-Test Suite (CI Gate)
# ---------------------------------------------------------------------------

def self_test() -> None:
    # 1. All 10 families + Type (u + 1) parenthesization
    cases = generate_batch(seed=123, count=40)
    assert {c.family for c in cases} == set(FAMILIES.keys())
    for c in cases:
        txt = c.render()
        assert "Type u + 1" not in txt, f"unparenthesized universe in {c.module_name}"

    # 2. ddmin shrinks to minimal trigger AND supports empty body
    orig = GeneratedCase("t", 1, "M", ("Init.Core",), ("def a := 1", "def b := 2", "theorem t : b = 2 := rfl"))
    shrunk = minimize_case(orig, lambda c: "def b" in c.render() and "theorem t" in c.render())
    assert shrunk.decls == ("def b := 2", "theorem t : b = 2 := rfl")
    empty_shrunk = minimize_case(GeneratedCase("t", 1, "M", ("Init.Core",), ("def a := 1",)), lambda _c: True)
    assert empty_shrunk.decls == ()

    # 3. CRITICAL_FALSE_ACCEPT takes top priority even on asymmetric (0, 1) or (0, None)
    assert classify_soundness_verdict("reject", (0, "accepted"), (1, "rejected")) == "CRITICAL_FALSE_ACCEPT"
    assert classify_soundness_verdict("reject", (1, "rejected"), (0, "accepted")) == "CRITICAL_FALSE_ACCEPT"
    assert classify_soundness_verdict("reject", (0, "accepted"), (None, "timeout")) == "CRITICAL_FALSE_ACCEPT"
    assert classify_soundness_verdict("reject", (2, "declined"), (2, "declined")) == "UNEXPECTED_DECLINE_OR_ERR"
    assert classify_soundness_verdict("reject", (1, "rejected"), (1, "rejected")) == "OK"
    assert classify_soundness_verdict("accept", (0, "accepted"), (0, "accepted")) == "OK"
    if os.name == "nt":
        assert classify_soundness_verdict("reject", (3, "unknown"), (3, "unknown")) == "CRASH"

    # 4. Exact builder IDs in NDJSON mutations (l1 = succ(0), b0 = bvar(0))
    suite, distinct = build_soundness_cases(seed=2026, n_mutants=12)
    assert distinct >= 15
    by_name = {n: txt for n, _, txt in suite}
    assert '"us":[2]' in by_name["mut_001_swap_level_succ_zero"]  # l1 == 2, not param u == 1
    assert '"type":3' in by_name["mut_005_corrupt_lam_type_to_bvar"]  # b0 == 3, not Sort 0 == 0
    _safe_print("PASS: dual_kernel_fuzz.py self-test (10 families, ddmin, false-accept priority, NDJSON IDs)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dual-kernel differential fuzzer, ddmin minimizer, and soundness mutator")
    ap.add_argument("--self-test", action="store_true", help="Run offline self-test suite and exit")
    sub = ap.add_subparsers(dest="cmd")

    p_ol = sub.add_parser("olean", help="Differential Lean 4.36.0 (.olean) fuzzing + ddmin minimization")
    p_ol.add_argument("--lean", required=True)
    p_ol.add_argument("--syslib", type=Path, required=True)
    p_ol.add_argument("--flk", required=True)
    p_ol.add_argument("--count", type=int, default=30)
    p_ol.add_argument("--seed", type=int, default=2026)
    p_ol.add_argument("--families", default="all")
    p_ol.add_argument("--jobs", type=int, default=4)
    p_ol.add_argument("--timeout", type=float, default=20.0)
    p_ol.add_argument("--out-dir", type=Path, default=Path("fuzz_out"))

    p_sd = sub.add_parser("soundness", help="Adversarial NDJSON v3.1.0 false-accept hunter")
    p_sd.add_argument("--flk", required=True)
    p_sd.add_argument("--mutants", type=int, default=30)
    p_sd.add_argument("--seed", type=int, default=2026)
    p_sd.add_argument("--timeout", type=float, default=10.0)
    p_sd.add_argument("--out", type=Path, default=Path("soundness_report.json"))

    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.cmd == "olean":
        return _run_olean_campaign(args)
    if args.cmd == "soundness":
        return _run_soundness_campaign(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
