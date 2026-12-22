#!/usr/bin/env python3
"""Diff two `run_arena_bench.py --out-json` results, baseline vs candidate, as a GitHub
Markdown report: bad correctly-rejected / false-accept changes, good pass changes, wall
time and speedup, and the verdict that gates a change on the P0 soundness red line.

Usage:
  python3 scripts/bench_diff.py baseline.json candidate.json          # Markdown report
  python3 scripts/bench_diff.py baseline.json candidate.json --json   # machine-readable JSON

Each input is what run_arena_bench.py writes: {"summary": {"bad": {status: count},
"good": {status: count}, "total_wall_s": float, "total_tests": int}, "unsound": [path]},
where total_tests is the sum of every status count (the bench counts each case once).
Every `CRASH(rc)` collapses into one `CRASH` bucket.

Regression rule. The candidate regresses when it has any false accept (bad
UNSOUND_FALSE_ACCEPT count, or a non-empty `unsound` list), or when per category its PASS
count decreased or any other status count (DECLINED, CRASH, TIMEOUT, FALSE_REJECT, ...)
increased. A false accept counts even when the baseline had it too; the unsound paths are
listed as NEW, UNCHANGED or fixed. The runs are comparable only when they cover the same
number of bad and of good cases; otherwise no count is called a regression, and the wall
time and speedup are reported as not comparable instead of as misleading numbers.
`--json` prints the same comparison as one object: verdict, exit_code, comparable,
false_accept, regressions, new_unsound, fixed_unsound, per-status diff, wall_s and speedup
(null when the runs are not comparable; speedup also when the candidate wall time is 0).

Exit status: 0 = no regression, 1 = false accept, regression, or not comparable (so "no
regression" cannot be certified), 2 = an input file is unreadable or violates the schema.
Conventions, not quoted issue text: the issue body was truncated before spelling out the
exit status for "no regression" (0 is inferred from context), and 2 for bad input follows
arena_manifest.py.
"""
import argparse, json, math, pathlib, subprocess, sys, tempfile

CATEGORIES = ("bad", "good")
# Statuses run_arena_bench.py emits per category, in report order; any other name is listed after them.
STATUSES = {"bad": ("PASS", "UNSOUND_FALSE_ACCEPT", "DECLINED", "CRASH", "TIMEOUT"),
            "good": ("PASS", "FALSE_REJECT", "DECLINED", "CRASH", "TIMEOUT")}
HINTS = {("bad", "PASS"): "correctly rejected", ("bad", "UNSOUND_FALSE_ACCEPT"): "false accepts"}

def md(text) -> str:
    """Escape text for a Markdown table cell or code span (pipes, backticks, newlines)."""
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")

def row(cells: list) -> str:
    """Join cells into one GitHub Markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"

def signed(n: int) -> str:
    """Signed count delta with an explicit sign: `+1`, `-3`, or `0`."""
    return f"{n:+d}" if n else "0"

def fold(statuses) -> dict:
    """Fold one category's `status -> count` map; every `CRASH(rc)` collapses into `CRASH`."""
    out = {}
    for status, n in statuses.items():
        if type(status) is not str or type(n) is not int or n < 0:
            raise ValueError(f"status counts must map a name to a non-negative integer, got {status!r}: {n!r}")
        key = "CRASH" if status.startswith("CRASH") else status
        out[key] = out.get(key, 0) + n
    return out

def load_run(path: str, label: str) -> dict:
    """Read one bench result JSON (schema in the module docstring); `bad` / `good` hold folded counts."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        s = data["summary"]
        wall, tests = s["total_wall_s"], s["total_tests"]
        if type(wall) not in (int, float) or not 0 <= wall < math.inf:
            raise ValueError("total_wall_s must be a finite non-negative number")
        if type(tests) is not int or tests < 0:
            raise ValueError("total_tests must be a non-negative integer")
        run = {"path": path, "bad": fold(s["bad"]), "good": fold(s["good"]), "unsound": data["unsound"],
               "wall": float(wall), "tests": tests}
        if sum(run["bad"].values()) + sum(run["good"].values()) != tests:
            raise ValueError(f"total_tests ({tests}) must equal the summed status counts of both categories")
        if not isinstance(run["unsound"], list) or not all(type(p) is str for p in run["unsound"]):
            raise ValueError("unsound must be a list of file paths")
        return run
    except (OSError, ValueError, OverflowError, KeyError, TypeError, AttributeError) as e:
        reason = f"missing key {e}" if isinstance(e, KeyError) else e
        print(f"error: cannot read {label} `{path}`: {reason}", file=sys.stderr)
        sys.exit(2)

def cases(run: dict) -> str:
    """Case counts of one run per category, e.g. `4 bad + 3 good cases`."""
    return " + ".join(f"{sum(run[c].values())} {c}" for c in CATEGORIES) + " cases"

def compare(base: dict, cand: dict) -> dict:
    """Diff the candidate against the baseline: per-status deltas, timing, unsound moves, verdict."""
    diff = {}
    for cat in CATEGORIES:
        names = set(base[cat]) | set(cand[cat])
        diff[cat] = {st: cand[cat].get(st, 0) - base[cat].get(st, 0)
                     for st in list(STATUSES[cat]) + sorted(names.difference(STATUSES[cat]))}
    comparable = all(sum(base[c].values()) == sum(cand[c].values()) for c in CATEGORIES)
    regs = [{"category": c, "status": st, "baseline": base[c].get(st, 0), "candidate": cand[c].get(st, 0)}
            for c in CATEGORIES for st, d in diff[c].items() if comparable and (d < 0 if st == "PASS" else d > 0)]
    false_accept = bool(cand["bad"].get("UNSOUND_FALSE_ACCEPT") or cand["unsound"])
    verdict = "REGRESSION" if false_accept or regs else "OK" if comparable else "NOT COMPARABLE"
    return {"baseline": base, "candidate": cand, "diff": diff, "comparable": comparable, "regressions": regs,
            "false_accept": false_accept, "new_unsound": sorted(set(cand["unsound"]) - set(base["unsound"])),
            "fixed_unsound": sorted(set(base["unsound"]) - set(cand["unsound"])), "verdict": verdict,
            "wall_s": round(cand["wall"] - base["wall"], 3) if comparable else None,
            "speedup": base["wall"] / cand["wall"] if comparable and cand["wall"] > 0 else None,
            "exit_code": int(verdict != "OK")}

def speedup(res: dict) -> str:
    """Speedup of the candidate (baseline wall / candidate wall) in words."""
    if not res["comparable"]:
        return "**not comparable**: no ratio for runs that cover different test cases."
    if res["speedup"] is None:
        return "undefined: the candidate wall time is 0 s."
    s = res["speedup"]
    if round(s, 2) == 1:
        return "1.00x (about the same wall time)."
    if s > 1:
        return f"**{s:.2f}x** (the candidate is faster)."
    if not s:
        return "**0.00x** (the baseline wall time is 0 s)."
    return f"**{s:.2f}x**, i.e. the candidate is **{1 / s:.2f}x slower** than the baseline."

def render(res: dict) -> str:
    """Render the comparison as a GitHub Markdown report."""
    base, cand, regs = res["baseline"], res["candidate"], res["regressions"]
    worse = {(r["category"], r["status"]) for r in regs}
    reasons = []
    if res["false_accept"]:
        reasons.append("the candidate has false accepts (P0 soundness red line)")
    if regs:
        reasons.append(f"{len(regs)} status count(s) are worse than in the baseline (listed below)")
    if not res["comparable"]:
        reasons.append('the runs cover different numbers of cases, so "no regression" cannot be certified')
    out = ["## Arena Bench Diff: baseline -> candidate", "",
           f"Verdict: **[{res['verdict']}]** (exit status {res['exit_code']}): "
           f"{'; '.join(reasons) or 'no false accept, no regression'}.", "",
           row(["Metric", "baseline", "candidate", "Delta"]), "|---|---:|---:|---:|"]
    for cat in CATEGORIES:
        for st, d in res["diff"][cat].items():
            hint = HINTS.get((cat, st))
            out.append(row([f"{cat} {st}" + (f" ({hint})" if hint else ""), base[cat].get(st, 0), cand[cat].get(st, 0),
                            f"**{signed(d)}**" if (cat, st) in worse else signed(d)]))
    out.append(row(["Tests", base["tests"], cand["tests"], signed(cand["tests"] - base["tests"])]))
    out.append(row(["Wall (s)", f"{base['wall']:.3f}", f"{cand['wall']:.3f}",
                    f"{res['wall_s']:+.3f}" if res["comparable"] else "not comparable"]))
    if not res["comparable"]:
        out += ["", f"**Not comparable**: the baseline covers {cases(base)}, the candidate {cases(cand)} "
                    "(e.g. a `--quick` run against a full one), so the count deltas above are raw differences, "
                    "not regressions."]
    out += ["", "Speedup vs baseline (baseline wall / candidate wall): " + speedup(res)]
    if regs:
        out += ["", "### Regressions (candidate worse than baseline)", ""]
        out += [f"- {r['category']} {r['status']}: {r['baseline']} -> {r['candidate']} "
                f"({signed(r['candidate'] - r['baseline'])})" for r in regs]
    if base["unsound"] or cand["unsound"]:
        out += ["", "### False accepts (P0 soundness red line)", ""]
        out += [f"- candidate: `{md(p)}` [{'NEW' if p not in base['unsound'] else 'UNCHANGED'}]"
                for p in cand["unsound"]]
        out += [f"- baseline only (fixed in the candidate): `{md(p)}`" for p in res["fixed_unsound"]]
    out += ["", "### Sources", "", f"- baseline: `{md(base['path'])}`", f"- candidate: `{md(cand['path'])}`"]
    return "\n".join(out)

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        def wr(n, bad, wall, good=None, unsound=()):
            p, good = pathlib.Path(tmp, n), good or {"PASS": 3}
            s = {"bad": bad, "good": good, "total_wall_s": wall, "total_tests": sum(bad.values()) + sum(good.values())}
            p.write_text(json.dumps({"summary": s, "unsound": list(unsound)}), encoding="utf-8")
            return str(p)
        b, f, s = wr("b", {"PASS": 2}, 2.0), wr("f", {"PASS": 2}, 1.0), wr("s", {"PASS": 1}, 1.0)
        r, u = wr("r", {"PASS": 2}, 1.0, {"PASS": 2, "FALSE_REJECT": 1}), {"UNSOUND_FALSE_ACCEPT": 2}
        ub, um = wr("ub", u, 2.0, unsound=["a", "c"]), wr("um", u, 2.0, unsound=["a", "b"])
        for n, t in (("bad", "{"), ("empty", "{}")): pathlib.Path(tmp, n).write_text(t, encoding="utf-8")
        for args, rc, ks in [((b, b), 0, ("[OK]", "1.00x")), ((b, f, "--json"), 0, ('"verdict": "OK"', '"speedup": 2.0')),
            ((b, r), 1, ("[REGRESSION]", "good FALSE_REJECT")), ((b, s), 1, ("[NOT COMPARABLE]", "not comparable")),
            ((ub, um), 1, ("[REGRESSION]", "[UNCHANGED]", "[NEW]", "`c`")), ((ub, f), 0, ("[OK]", "fixed in", "`a`", "`c`")),
            ((b, f"{tmp}/miss"), 2, ()), ((b, f"{tmp}/bad"), 2, ()), ((b, f"{tmp}/empty"), 2, ())]:
            p = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True, encoding="utf-8")
            assert p.returncode == rc and all(k in p.stdout for k in ks), (args, p.returncode, p.stdout)
    print("self-test passed")

def main():
    ap = argparse.ArgumentParser(
        description="Diff two run_arena_bench.py --out-json results (baseline vs candidate) as a GitHub Markdown "
                    "report, or as JSON with --json. Exit status: 0 = no regression, 1 = false accept, regression or "
                    "not comparable, 2 = an input file is unreadable or violates the schema.")
    ap.add_argument("baseline", nargs="?", help="bench result JSON of the baseline run")
    ap.add_argument("candidate", nargs="?", help="bench result JSON of the candidate run")
    ap.add_argument("--json", action="store_true", help="print a JSON object instead of the Markdown report")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args()
    if args.self_test: return self_test()
    if args.baseline is None or args.candidate is None: ap.error("baseline and candidate are required")
    res = compare(load_run(args.baseline, "baseline"), load_run(args.candidate, "candidate"))
    print(json.dumps(res, indent=2) if args.json else render(res))
    sys.exit(res["exit_code"])

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    main()
