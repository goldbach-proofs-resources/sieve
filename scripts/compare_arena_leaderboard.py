#!/usr/bin/env python3
"""Lean Kernel Arena PK leaderboard: our profile_slowest.py --json report against reference checker timings.

Usage: python3 scripts/compare_arena_leaderboard.py --ours PROFILE.json --ref REF.json [--ours-name NAME]
       [--title TITLE] [--json] [--strict] | --self-test
--ref is {"checkers": [...], "cases": {"good/a.ndjson": {"official": 0.38, "alien": null}}}; cases are aligned by path
(ascending). A case we did not pass is shown as 🔴 <status> and never counts as a win. Per passed case: rank among
the checkers with a reading (1 = fastest), speedup = ref_s / ours_s. Exit: 0 done, 1 --strict and a common case is
not PASS, 2 invalid arguments / input or no common case.
Reference timing_metric may be arena_virtual_seconds, wall_seconds or unknown (default).
Heavy and Tiny use local per-case wall times, including exactly 50 ms in Heavy and excluding 10 ms from Tiny.
"""
import argparse, contextlib, io, json, math, sys, tempfile
from pathlib import Path

def number(value, what, positive=False):
    """Finite non-negative number (positive when asked) or ValueError; booleans are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{what} must be a finite {'positive' if positive else 'non-negative'} number")
    return float(value)

def ratio(ref_s, ours_s):
    """ref_s / ours_s, or None when ours_s is 0 or the quotient is not finite (no division by zero, no inf)."""
    value = ref_s / ours_s if ours_s else None
    return value if value is not None and math.isfinite(value) else None

def load_ours(data):
    """profile_slowest.py --json payload -> {path: (seconds, status)}; ValueError if it violates the schema."""
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("--ours: expected an object with a 'cases' list")
    ours = {}
    for index, case in enumerate(data["cases"]):
        where = f"--ours: cases[{index}]"
        if not isinstance(case, dict) or not isinstance(case.get("path"), str) or not case["path"] \
                or not isinstance(case.get("status"), str):
            raise ValueError(f"{where} needs a non-empty string path and a string status")
        if case["path"] in ours:
            raise ValueError(f"{where}: duplicate path {case['path']}")
        ours[case["path"]] = (number(case.get("seconds"), f"{where} seconds"), case["status"])
    return ours

def load_ref(data, ours_name):
    """Reference payload -> (checkers, {path: {checker: seconds | None}}); ValueError if it violates the schema."""
    checkers = data.get("checkers") if isinstance(data, dict) else None
    if not isinstance(checkers, list) or not checkers or not all(isinstance(c, str) and c for c in checkers) \
            or len(set(checkers)) != len(checkers) or ours_name in checkers or not isinstance(data.get("cases"), dict):
        raise ValueError("--ref: needs unique non-empty checker names (not our name) and a 'cases' object")
    cases = {}
    for path, readings in data["cases"].items():
        if not isinstance(readings, dict) or not set(readings) <= set(checkers):
            raise ValueError(f"--ref: {path} must map listed checker names to seconds or null")
        cases[path] = {c: None if v is None else number(v, f"--ref: {path} / {c}", True) for c, v in readings.items()}
    return checkers, cases

def summarize(rows, checkers):
    """Aggregate only passed rows with a reference reading for that checker."""
    summary = []
    for checker in checkers:
        paired = [r for r in rows if r["passed"] and r["ref_s"][checker] is not None]
        wins = sum(r["ours_s"] < r["ref_s"][checker] for r in paired)
        logs = [math.log(r["speedup"][checker]) for r in paired if r["speedup"][checker]]
        summary.append({
            "checker": checker, "cases": len(paired), "wins": wins,
            "win_rate": wins / len(paired) if paired else None,
            "geomean_speedup": math.exp(sum(logs) / len(logs)) if logs else None,
            "total_speedup": ratio(sum(r["ref_s"][checker] for r in paired), sum(r["ours_s"] for r in paired)),
        })
    return sorted(summary, key=lambda s: (s["geomean_speedup"] is None, -(s["geomean_speedup"] or 0.0), s["checker"]))


def compare(ours, ours_name, checkers, ref, title, ref_metric="unknown"):
    """Align on the common paths; return the report (per-case rows, per-checker summary, pass/fail)."""
    paths = sorted(set(ours) & set(ref))
    if not paths:
        raise ValueError("no case in common between --ours and --ref")
    if ref_metric not in ("arena_virtual_seconds", "wall_seconds", "unknown"):
        raise ValueError("--ref: timing_metric must be arena_virtual_seconds, wall_seconds or unknown")

    def analyse(path):
        ours_s, status = ours[path]
        row = {"path": path, "ours_s": ours_s, "status": status, "passed": status == "PASS", "rank": None,
               "ref_s": {c: ref[path].get(c) for c in checkers}, "speedup": {c: None for c in checkers}}
        if row["passed"]:
            row["rank"] = 1 + sum(1 for v in ref[path].values() if v is not None and v < ours_s)
            for checker, ref_s in ref[path].items():
                if ref_s is None:
                    continue
                row["speedup"][checker] = ratio(ref_s, ours_s)
        return row

    rows = [analyse(path) for path in paths]
    heavy = [r for r in rows if r["ours_s"] >= 0.050]
    tiny = [r for r in rows if r["ours_s"] < 0.010]
    cohorts = {name: {"common": len(group), "summary": summarize(group, checkers)}
               for name, group in (("heavy", heavy), ("tiny", tiny))}
    return {"title": title, "ours": ours_name, "checkers": checkers, "common": len(paths),
            "ours_count": len(ours), "reference_count": len(ref), "reference_only": sorted(ref.keys() - ours.keys()),
            "ours_metric": "wall_seconds", "reference_metric": ref_metric, "cohort_metric": "ours_s",
            "cohorts": cohorts,
            "ok": all(row["passed"] for row in rows), "failed": [row["path"] for row in rows if not row["passed"]],
            "summary": summarize(rows, checkers), "cases": rows}

def ref_cell(row, checker):
    """One reference cell: the time, plus the speedup when we passed (inf when ours_s is 0 or it overflows)."""
    ref_s = row["ref_s"][checker]
    if ref_s is None:
        return "n/a"
    if not row["passed"]:
        return f"{ref_s:.3f}"
    speedup = row["speedup"][checker]
    return f"{ref_s:.3f} ({speedup:.2f}x)" if speedup is not None else f"{ref_s:.3f} (inf)"

def markdown(report):
    """Render the time basis, coverage, cohort comparisons and individual cases."""
    md = lambda text: str(text).replace("|", "\\|")
    speed = lambda value: "n/a" if value is None else f"{value:.2f}x"
    pct = lambda value: "n/a" if value is None else f"{100 * value:.1f}%"
    state = lambda row: f"{row['rank'] or 'n/a'} | {'PASS' if row['passed'] else '🔴 ' + md(row['status'])}"
    verdict = "✅ all passed" if report["ok"] else f"🔴 {len(report['failed'])} not passed"
    timing = {
        "arena_virtual_seconds": "Mixed metrics: local wall time vs Arena virtual time",
        "wall_seconds": "Local vs reference wall time",
        "unknown": "Local wall time vs unverified reference metric",
    }[report["reference_metric"]]
    lines = [f"## 🏆 {report['title']} — {timing}", "",
             f"**{md(report['ours'])}** vs {len(report['checkers'])} Arena checker(s): {verdict}. "
             f"Matched {report['common']} of {report['reference_count']} reference paths against {report['ours_count']} local paths.",
             "Ratios divide the reference value by local wall time. Wins count smaller local values among passed cases with a reference reading."]
    if report["reference_metric"] == "arena_virtual_seconds":
        lines.append("Arena uses instructions / 6e9 when counters are available, otherwise measured CPU time. "
                     "The reference table supplies seconds without per-reading counter provenance.")
    if report["reference_only"]:
        lines.append("Unmatched reference paths: " + ", ".join(md(path) for path in report["reference_only"]))
    groups = [("All", report["common"], report["summary"])]
    for key, label in (("heavy", "Heavy (local wall ≥50 ms)"), ("tiny", "Tiny (local wall <10 ms)")):
        cohort = report["cohorts"][key]
        groups.append((label, cohort["common"], cohort["summary"]))
    middle = report["common"] - report["cohorts"]["heavy"]["common"] - report["cohorts"]["tiny"]["common"]
    lines.append(f"All includes {middle} matched case(s) with local wall time ≥10 ms and <50 ms.")
    for label, count, summary in groups:
        lines += ["", f"### {label} — {count} common cases", "",
                  "| Checker | Paired cases | Wins | Win rate | Geomean ratio | Total ratio |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        lines += [f"| {md(s['checker'])} | {s['cases']} | {s['wins']} | {pct(s['win_rate'])} | {speed(s['geomean_speedup'])} | {speed(s['total_speedup'])} |"
                  for s in summary]
    lines += ["", "### All matched cases", "",
              "| Case | Ours (s) | " + " | ".join(f"{md(c)} (s)" for c in report["checkers"]) + " | Rank | Status |",
              "| --- | ---: | " + " | ".join("---:" for _ in report["checkers"]) + " | ---: | --- |"]
    lines += [f"| `{md(row['path'])}` | {row['ours_s']:.3f} | " + " | ".join(ref_cell(row, c) for c in report["checkers"])
              + f" | {state(row)} |" for row in report["cases"]]
    return "\n".join(lines)

def self_test():
    """Multi-checker comparison, missing readings, a failed case under --strict, ours_s == 0 and every exit-2 path."""
    def run(*argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    ours = {"cases": [{"path": "good/a.ndjson", "seconds": 0.2, "status": "PASS"},
                      {"path": "good/b.ndjson", "seconds": 0.0, "status": "PASS"},
                      {"path": "bad/c.ndjson", "seconds": 1.5, "status": "UNSOUND_FALSE_ACCEPT"}]}
    ref = {"checkers": ["official", "alien", "nano-lean"], "cases": {
        "good/a.ndjson": {"official": 0.4, "alien": 0.1, "nano-lean": None},
        "good/b.ndjson": {"official": 2.0, "alien": 0.5},
        "bad/c.ndjson": {"official": 1.0, "alien": 0.9, "nano-lean": 0.8}}}
    report = compare(load_ours(ours), "sieve", *load_ref(ref, "sieve"), "T")
    failed, a, b = report["cases"]
    assert [row["path"] for row in report["cases"]] == ["bad/c.ndjson", "good/a.ndjson", "good/b.ndjson"]
    assert not failed["passed"] and failed["rank"] is None and set(failed["speedup"].values()) == {None}
    assert (a["rank"], a["speedup"]) == (2, {"official": 2.0, "alien": 0.5, "nano-lean": None})
    assert (b["rank"], set(b["speedup"].values())) == (1, {None})          # ours_s == 0: no division by zero
    rnd = lambda value: None if value is None else round(value, 9)
    assert {s["checker"]: (s["cases"], s["wins"], rnd(s["win_rate"]), rnd(s["geomean_speedup"]), rnd(s["total_speedup"]))
            for s in report["summary"]} == {"official": (2, 2, 1.0, 2.0, 12.0), "alien": (2, 1, 0.5, 0.5, 3.0),
                                            "nano-lean": (0, 0, None, None, None)}
    card = markdown(report)
    assert [s["checker"] for s in report["summary"]] == ["official", "alien", "nano-lean"] and report["failed"] == ["bad/c.ndjson"]
    assert not report["ok"] and all(mark in card for mark in ("🔴 UNSOUND_FALSE_ACCEPT", "n/a", "(inf)", "🏆 T", "| 2 |"))
    assert "unverified reference metric" in card.splitlines()[0]
    # Thresholds refer to local wall seconds. Keep failures in cohort sizes and
    # omit them from paired comparisons, even when the reference has a value.
    local = {"fast": (0.009, "PASS"), "middle": (0.010, "PASS"),
             "heavy": (0.050, "PASS"), "failed": (0.051, "TIMEOUT"), "local-only": (1.0, "PASS")}
    reference = {p: {"official": 0.001} for p in ("fast", "middle", "heavy", "failed", "ref-only")}
    reference["fast"]["official"] = None
    grouped = compare(local, "ours", ["official"], reference, "T", "arena_virtual_seconds")
    heavy, tiny = grouped["cohorts"]["heavy"], grouped["cohorts"]["tiny"]
    assert (grouped["common"], grouped["reference_only"], grouped["summary"][0]["cases"]) == (4, ["ref-only"], 2)
    assert (heavy["common"], heavy["summary"][0]["cases"], heavy["summary"][0]["total_speedup"]) == (2, 1, 0.02)
    assert tiny["common"] == 1 and tiny["summary"][0]["win_rate"] is None
    assert "Mixed metrics" in markdown(grouped).splitlines()[0] and markdown(grouped).count("| official |") == 3
    ungrouped = compare({"middle": local["middle"]}, "ours", ["official"], reference, "T", "wall_seconds")
    assert all(g["common"] == 0 and g["summary"][0]["cases"] == 0 for g in ungrouped["cohorts"].values())
    assert "reference wall time" in markdown(ungrouped).splitlines()[0]

    with tempfile.TemporaryDirectory() as temp:
        ours_path, ref_path, bad_path = Path(temp, "ours.json"), Path(temp, "ref.json"), Path(temp, "bad.json")
        ours_path.write_text(json.dumps(ours), encoding="utf-8")
        ref_path.write_text(json.dumps(ref), encoding="utf-8")
        base = ("--ours", str(ours_path), "--ref", str(ref_path))
        assert run(*base) == 0 and run(*base, "--strict") == 1 and run(*base, "--json", "--strict") == 1
        ref_path.write_text(json.dumps(dict(ref, cases={p: ref["cases"][p] for p in ("good/a.ndjson", "good/b.ndjson")})), encoding="utf-8")
        assert run(*base, "--strict") == 0 and run(*base, "--ours-name", "ours", "--title", "X", "--json") == 0
        ref_path.write_text(json.dumps(ref), encoding="utf-8")
        case0, ref0, dump = ours["cases"][0], {"checkers": ["official"], "cases": {"good/a.ndjson": {"official": 0.4}}}, json.dumps
        bad_ours = ["{}", '{"cases": {}}', "not json", dump([case0, case0]), dump([dict(case0, path="")])]
        bad_ours += [dump([{**case0, key: value}]) for key, value in (("path", 1), ("seconds", -1), ("seconds", True),
                                                                     ("seconds", "0.1"), ("seconds", float("nan")), ("status", 1))]
        bad_ref = ["{}", "not json", dump(dict(ref0, checkers=[])), dump(dict(ref0, checkers=["o", "o"])), dump(dict(ref0, checkers=[""])),
                   dump(dict(ref0, checkers=["sieve"])), dump(dict(ref0, checkers=[1])), dump(dict(ref0, cases=[])),
                   dump(dict(ref0, cases={"good/a.ndjson": 0.4})), dump(dict(ref0, cases={"good/a.ndjson": {"alien": 0.4}})),
                   dump(dict(ref0, cases={"good/x.ndjson": {"official": 0.4}}))]
        bad_ref += [dump(dict(ref0, timing_metric="milliseconds"))]
        bad_ref += [dump(dict(ref0, cases={"good/a.ndjson": {"official": v}})) for v in (0, -1, float("nan"), float("inf"), True, "0.4")]
        for payload in bad_ours + bad_ref:          # every payload is invalid as --ours and as --ref
            bad_path.write_text(payload, encoding="utf-8")
            assert run("--ours", str(bad_path), "--ref", str(ref_path)) == 2 and run("--ours", str(ours_path), "--ref", str(bad_path)) == 2, payload
        for argv in (("--ours", str(ours_path)), (), ("--ours", str(ours_path), "--ref", str(Path(temp, "absent.json"))),
                     (*base, "--ours-name", "official"), (*base, "--ours-name", " "), (*base, "--title", " ")):
            assert run(*argv) == 2, argv
    print("self-test passed")

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Markdown is UTF-8 whatever the console code page is
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ours", type=Path, help="profile_slowest.py --json report")
    parser.add_argument("--ref", type=Path, help="Arena reference JSON: checkers + per-case seconds")
    parser.add_argument("--ours-name", default="sieve", help="our name in the tables (default: sieve)")
    parser.add_argument("--title", default="Lean Kernel Arena PK Leaderboard", help="leaderboard title")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 unless every common case is PASS")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.ours is None or args.ref is None or not args.ours_name.strip() or not args.title.strip():
        parser.error("provide --ours and --ref; --ours-name and --title must not be empty")
    try:
        ours = load_ours(json.loads(args.ours.resolve().read_text(encoding="utf-8-sig")))
        reference = json.loads(args.ref.resolve().read_text(encoding="utf-8-sig"))
        checkers, ref = load_ref(reference, args.ours_name)
        report = compare(ours, args.ours_name, checkers, ref, args.title, reference.get("timing_metric", "unknown"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return 1 if args.strict and not report["ok"] else 0

if __name__ == "__main__":
    sys.exit(main())
