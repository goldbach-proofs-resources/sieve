#!/usr/bin/env python3
"""Release milestone card: an Arena bench summary (+ optional latency profile) as Markdown for a Release / README.

Usage: python3 scripts/render_release_card.py --arena ARENA.json [--profile PROFILE.json] [--title T]
       [--commit SHA] [--json] [--strict] | --self-test
--arena is the run_arena_bench.py --out-json file, --profile a profile_slowest.py --json report. A bad/ case passes
when it is correctly rejected, a good/ case when it is accepted; the card is green only when every case passes
and there is no false accept, crash or timeout. Exit status: 0 ok, 1 with --strict if the card is not green,
2 invalid input.
"""
import argparse, io, json, math, sys
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_TITLE = "sieve Arena Release Card"


def number(value, what):
    """Finite non-negative number or ValueError; booleans are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} must be a finite non-negative number")
    return float(value)


def parse_arena(data):
    """Validated run_arena_bench.py --out-json payload -> arena dict; ValueError if malformed or inconsistent."""
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        raise ValueError("arena: expected an object with a 'summary'")
    summary, suites = data["summary"], {}
    for suite in ("bad", "good"):
        counts = summary.get(suite)
        if not isinstance(counts, dict) or not all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in counts.items()):
            raise ValueError(f"arena summary.{suite} must map status -> non-negative integer count")
        suites[suite] = dict(counts)
    unsound = data.get("unsound", [])
    if not isinstance(unsound, list) or not all(isinstance(path, str) for path in unsound):
        raise ValueError("arena 'unsound' must be a list of case paths")
    bad, good = suites["bad"], suites["good"]
    bad_total, good_total = sum(bad.values()), sum(good.values())
    total = bad_total + good_total
    if total == 0 or type(summary.get("total_tests", total)) is not int or summary.get("total_tests", total) != total:
        raise ValueError("arena summary has no cases or disagrees with summary.total_tests")
    passed = bad.get("PASS", 0) + good.get("PASS", 0)
    false_accepts = max(len(unsound), bad.get("UNSOUND_FALSE_ACCEPT", 0))
    crashes = sum(n for status, n in (Counter(bad) + Counter(good)).items() if status.startswith("CRASH") or status == "TIMEOUT")
    return {"bad": bad, "good": good, "bad_total": bad_total, "good_total": good_total,
            "rejected": bad.get("PASS", 0), "good_pass": good.get("PASS", 0), "false_accepts": false_accepts,
            "unsound": list(unsound), "crashes": crashes, "passed": passed, "total": total,
            "total_wall_s": number(summary.get("total_wall_s"), "arena summary.total_wall_s"),
            "bad_reject_pct": 100 * bad.get("PASS", 0) / bad_total if bad_total else None,
            "good_pass_pct": 100 * good.get("PASS", 0) / good_total if good_total else None,
            "ok": passed == total and false_accepts == 0 and crashes == 0}


def parse_profile(data):
    """Validated profile_slowest.py --json payload -> p50/p90/p99 in ms, case count and the 5 slowest cases."""
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not isinstance(data.get("latency_s"), dict):
        raise ValueError("profile: expected a profile_slowest.py report with 'cases' and 'latency_s'")
    latency, cases = data["latency_s"], []
    for index, case in enumerate(data["cases"]):
        if not isinstance(case, dict) or not isinstance(case.get("path"), str) or not isinstance(case.get("status"), str):
            raise ValueError(f"profile cases[{index}] needs a path and a status")
        cases.append({"path": case["path"], "status": case["status"], "ms": 1000 * number(case.get("seconds"), f"profile cases[{index}] seconds")})
    return {"cases": len(cases), "top5": sorted(cases, key=lambda case: (-case["ms"], case["path"]))[:5],
            **{f"{name}_ms": 1000 * number(latency.get(name), f"profile latency_s.{name}") for name in ("p50", "p90", "p99")}}


def build(arena, profile, title, commit):
    """Card payload: title, commit, the arena summary and the profile section (None without --profile)."""
    if not title.strip() or (commit is not None and not commit.strip()):
        raise ValueError("--title and --commit must not be empty")
    return {"title": title, "commit": commit, "ok": arena["ok"], "arena": arena,
            "profile": parse_profile(profile) if profile is not None else None}


def markdown(card):
    """Concise Markdown card: headline, one row per suite, then the optional latency block and Top-5 slowest cases."""
    a, profile = card["arena"], card["profile"]
    verdict = "✅ all green" if card["ok"] else "🔴 NOT GREEN"
    cell = lambda path: path.replace("|", "\\|")
    pct = lambda value: f"{value:.1f}%" if value is not None else "n/a"
    accepts = "**0** false accepts" if a["false_accepts"] == 0 else f"🔴 **{a['false_accepts']}** false accept(s)"
    good = f"{a['good_pass']} passed" + ("" if a["good_pass"] == a["good_total"] else f" · 🔴 {a['good_total'] - a['good_pass']} not passing")
    lines = [f"## 🏆 {card['title']}", "",
             (f"> commit `{card['commit']}` · " if card["commit"] else "> ") + f"{a['total']} cases · {a['total_wall_s']:.3f} s wall · {verdict}",
             "", "| Suite | Cases | Result | Rate |", "| --- | ---: | --- | ---: |",
             f"| `bad/` | {a['bad_total']} | {a['rejected']} rejected · {accepts} | {pct(a['bad_reject_pct'])} |",
             f"| `good/` | {a['good_total']} | {good} | {pct(a['good_pass_pct'])} |",
             f"| **Total** | {a['total']} | {a['passed']} / {a['total']} passed | {pct(100 * a['passed'] / a['total'])} |"]
    if a["unsound"]:
        lines += ["", "### 🔴 False accepts", ""] + [f"- `{cell(path)}`" for path in a["unsound"][:10]]
    if profile:
        lines += ["", f"**Latency** ({profile['cases']} profiled cases): P50 {profile['p50_ms']:.3f} ms · "
                      f"P90 {profile['p90_ms']:.3f} ms · P99 {profile['p99_ms']:.3f} ms",
                  "", "### Top-5 slowest cases", "", "| # | Case | Time (ms) | Status |", "| ---: | --- | ---: | --- |"]
        lines += [f"| {rank} | `{cell(case['path'])}` | {case['ms']:.3f} | {case['status']} |"
                  for rank, case in enumerate(profile["top5"], 1)]
    return "\n".join(lines)


def self_test():
    """Synthetic arena + profile reports: card contents, every --strict trigger and every exit-2 path."""
    def arena_of(bad, good, unsound=()):
        return {"summary": {"bad": bad, "good": good, "total_wall_s": 12.5, "total_tests": sum(bad.values()) + sum(good.values())},
                "unsound": list(unsound)}
    profile = {"total_tests": 3, "total_wall_s": 2.0, "latency_s": {"p50": 0.01, "p90": 0.4, "p99": 0.9, "max": 1.0},
               "cases": [{"path": "good/b.ndjson", "seconds": 0.9, "status": "PASS"},
                         {"path": "bad/a.ndjson", "seconds": 0.4, "status": "PASS"},
                         {"path": "good/c.ndjson", "seconds": 0.0, "status": "PASS"}]}
    green = build(parse_arena(arena_of({"PASS": 98}, {"PASS": 140})), profile, "Demo 1.0", "abc1234")
    a, p = green["arena"], green["profile"]
    assert (a["bad_total"], a["rejected"], a["false_accepts"], a["good_total"], a["good_pass"], a["crashes"], a["passed"], a["total"]) == (
        98, 98, 0, 140, 140, 0, 238, 238)
    assert green["ok"] and a["bad_reject_pct"] == a["good_pass_pct"] == 100.0 and a["total_wall_s"] == 12.5
    assert (p["p50_ms"], p["p90_ms"], p["p99_ms"], p["cases"]) == (10.0, 400.0, 900.0, 3)
    assert [case["path"] for case in p["top5"]] == ["good/b.ndjson", "bad/a.ndjson", "good/c.ndjson"]
    card = markdown(green)
    for needle in ("## 🏆 Demo 1.0", "`abc1234`", "238 cases", "12.500 s wall", "✅ all green", "100.0%", "P50 10.000 ms",
                   "Top-5 slowest cases", "| 1 | `good/b.ndjson` | 900.000 | PASS |"):
        assert needle in card, needle
    assert parse_arena(arena_of({"PASS": 2}, {"TIMEOUT": 0}))["good_pass_pct"] is None     # a suite of zero-count statuses
    bare = build(parse_arena(arena_of({"PASS": 98}, {"PASS": 140})), None, DEFAULT_TITLE, None)
    assert bare["profile"] is None and "P50" not in markdown(bare) and "commit" not in markdown(bare)
    red = [arena_of({"PASS": 97, "UNSOUND_FALSE_ACCEPT": 1}, {"PASS": 140}, ["bad/x.ndjson"]),
           arena_of({"PASS": 98}, {"PASS": 139, "CRASH(7)": 1}), arena_of({"PASS": 97, "TIMEOUT": 1}, {"PASS": 140}),
           arena_of({"PASS": 98}, {"PASS": 139, "FALSE_REJECT": 1}), arena_of({"PASS": 97, "UNSOUND_FALSE_ACCEPT": 1}, {"PASS": 140})]
    cards = [build(parse_arena(item), None, "t", None) for item in red]
    assert [card["ok"] for card in cards] == [False] * 5
    assert cards[0]["arena"]["false_accepts"] == cards[4]["arena"]["false_accepts"] == 1 and cards[1]["arena"]["crashes"] == 1
    red_card = markdown(cards[0])
    assert "🔴 NOT GREEN" in red_card and "`bad/x.ndjson`" in red_card

    def run(*argv):
        """main()'s exit status; argparse errors raise SystemExit(2), which is turned into the status here."""
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    with TemporaryDirectory() as temp:
        arena_path, profile_path, other = Path(temp, "arena.json"), Path(temp, "profile.json"), Path(temp, "other.json")
        profile_path.write_text(json.dumps(profile), encoding="utf-8")
        for index, item in enumerate([arena_of({"PASS": 98}, {"PASS": 140})] + red):
            arena_path.write_text(json.dumps(item), encoding="utf-8")
            base = ("--arena", str(arena_path), "--profile", str(profile_path))
            assert run(*base) == 0 and run(*base, "--json") == 0, index
            assert run(*base, "--strict") == (0 if index == 0 else 1), index
        sum0 = {"bad": {"PASS": 1}, "good": {"PASS": 1}, "total_wall_s": 1.0, "total_tests": 2}
        for summary, extra in ((None, {}), ({"bad": {}, "good": {}}, {}), ({"bad": []}, {}), ({"bad": {"PASS": -1}}, {}),
                               ({"bad": {"PASS": 1.0}}, {}), ({"bad": {"PASS": "1"}}, {}), ({"total_tests": 99}, {}),
                               ({"total_wall_s": None}, {}), ({"total_wall_s": -1}, {}), ({"total_wall_s": "1"}, {}),
                               ({"total_wall_s": True}, {}), ({"total_tests": True}, {}), (sum0, {"unsound": "x"}), (sum0, {"unsound": [1]})):
            payload = dict(extra) if summary is None else {"summary": {**sum0, **summary}, **extra}
            other.write_text(json.dumps(payload), encoding="utf-8")
            assert run("--arena", str(other)) == 2, payload
        for text in ('{"cases": []}', '{"cases": [{"status": "PASS", "seconds": 1}], "latency_s": {"p50": 1, "p90": 1, "p99": 1}}',
                     '{"cases": [{"path": "a", "seconds": 1}], "latency_s": {"p50": 1, "p90": 1, "p99": 1}}',
                     '{"cases": [{"path": "a", "status": "PASS", "seconds": 1}], "latency_s": {"p90": 1, "p99": 1}}',
                     '{"cases": [{"path": "a", "status": "PASS", "seconds": -1}], "latency_s": {"p50": 1, "p90": 1, "p99": 1}}',
                     '{"cases": [{"path": "a", "status": "PASS", "seconds": "1"}], "latency_s": {"p50": 1, "p90": 1, "p99": 1}}'):
            other.write_text(text, encoding="utf-8")
            assert run("--arena", str(arena_path), "--profile", str(other)) == 2, text
        for argv in (("--profile", str(profile_path)), ("--arena", str(Path(temp, "absent.json"))),
                     ("--arena", str(arena_path), "--profile", str(profile_path), "--title", ""), ("--arena", str(arena_path), "--commit", " ")):
            assert run(*argv) == 2, argv
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arena", type=Path, help="run_arena_bench.py --out-json file (required)")
    parser.add_argument("--profile", type=Path, help="profile_slowest.py --json report (optional)")
    parser.add_argument("--title", default=DEFAULT_TITLE, help=f"card title (default: {DEFAULT_TITLE})")
    parser.add_argument("--commit", help="short commit hash shown in the card headline")
    parser.add_argument("--json", action="store_true", help="print the card data as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 unless the card is green")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.arena is None:
        parser.error("--arena is required")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Markdown is UTF-8 whatever the console code page is
    try:
        load = lambda path: json.loads(Path(path).read_text(encoding="utf-8-sig")) if path is not None else None
        card = build(parse_arena(load(args.arena)), load(args.profile), args.title, args.commit)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(card, indent=2) if args.json else markdown(card))
    return 1 if args.strict and not card["ok"] else 0


if __name__ == "__main__":
    sys.exit(main())
