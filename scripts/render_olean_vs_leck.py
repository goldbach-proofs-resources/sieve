#!/usr/bin/env python3
"""Module-level PK report: sieve (--ours) vs the official leck on .olean verification runs.

Usage: python3 scripts/render_olean_vs_leck.py --ours OURS.json --leck LECK.json [--json] [--strict] [--require-1t] | --self-test
Each input is {"kernel": "...", "runs": [{"module": "Init", "constants": 52191, "wall_s": 1.23,
"peak_rss_mib": 420.5, "ok": true}, ...]}; modules are aligned by name and only the intersection is compared.
Speedup = leck wall / ours wall, throughput = constants / wall_s, memory ratio = ours peak RSS / leck peak RSS.
The TOTAL row uses the maximum per-module peak RSS on each side. Use constants=null when the
checker does not report a count. An optional top-level wall_source identifies each collector's clock.
Run-level threads are optional. --require-1t requires a recorded thread count of one on both sides
for every compared module. Exit status: 0 success, 1 requested check failed, 2 invalid input.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def number(value, what):
    """Finite positive number or ValueError; booleans are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be a finite positive number")
    return float(value)


def load_runs(data, what):
    """Read the kernel label, timing source and per-module observations."""
    if not isinstance(data, dict) or not isinstance(data.get("kernel", ""), str) or not isinstance(data.get("runs"), list):
        raise ValueError(f"{what}: expected an object with a string 'kernel' and a list 'runs'")
    wall_source = data.get("wall_source", "unrecorded")
    if not isinstance(wall_source, str) or not wall_source.strip():
        raise ValueError(f"{what}: wall_source must be a non-empty string")
    runs = {}
    for index, run in enumerate(data["runs"]):
        where = f"{what}: runs[{index}]"
        if not isinstance(run, dict) or not isinstance(run.get("module"), str) or not run["module"].strip():
            raise ValueError(f"{where} needs a non-empty string 'module'")
        module, constants = run["module"], run.get("constants")
        if module in runs:
            raise ValueError(f"{where}: module {module} appears twice")
        if "constants" not in run or (constants is not None and (type(constants) is not int or constants < 0)):
            raise ValueError(f"{where} needs non-negative integer or null 'constants'")
        if not isinstance(run.get("ok"), bool):
            raise ValueError(f"{where} needs a boolean 'ok'")
        threads = run.get("threads")
        if threads is not None and (type(threads) is not int or threads < 0):
            raise ValueError(f"{where} threads must be a non-negative integer or null")
        runs[module] = {"constants": constants, "wall_s": number(run.get("wall_s"), f"{where} wall_s"),
                        "peak_rss_mib": number(run.get("peak_rss_mib"), f"{where} peak_rss_mib"),
                        "threads": threads, "ok": run["ok"]}
    return data.get("kernel", ""), wall_source, runs


def compare(ours, leck):
    """Align both sides on their common modules and compute the per-module and total metrics."""
    (our_name, our_clock, our_runs), (leck_name, leck_clock, leck_runs) = ours, leck
    common = sorted(set(our_runs) & set(leck_runs))
    if not common:
        raise ValueError("the two inputs have no module in common")
    rows = []
    for module in common:
        row = {"module": module}
        for side, runs in (("ours", our_runs), ("leck", leck_runs)):
            run = runs[module]
            row[side] = dict(run, const_per_s=None if run["constants"] is None else run["constants"] / run["wall_s"])
        row["speedup"] = row["leck"]["wall_s"] / row["ours"]["wall_s"]
        row["mem_ratio"] = row["ours"]["peak_rss_mib"] / row["leck"]["peak_rss_mib"]
        row["failed"] = [side for side in ("ours", "leck") if not row[side]["ok"]]
        rows.append(row)
    total = {"ok": not any(row["failed"] for row in rows),
             "both_1t": all(row["ours"]["threads"] == row["leck"]["threads"] == 1 for row in rows)}
    for side in ("ours", "leck"):
        wall = sum(row[side]["wall_s"] for row in rows)
        counts = [row[side]["constants"] for row in rows]
        constants = None if None in counts else sum(counts)
        total[side] = {"constants": constants, "wall_s": wall,
                       "const_per_s": None if constants is None else constants / wall,
                       "peak_rss_mib": max(row[side]["peak_rss_mib"] for row in rows)}
    total["speedup"] = total["leck"]["wall_s"] / total["ours"]["wall_s"]
    total["mem_ratio"] = total["ours"]["peak_rss_mib"] / total["leck"]["peak_rss_mib"]
    return {"ours": our_name, "leck": leck_name, "wall_source": {"ours": our_clock, "leck": leck_clock},
            "modules": rows, "total": total,
            "failed": [row["module"] for row in rows if row["failed"]],
            "only_ours": sorted(set(our_runs) - set(leck_runs)), "only_leck": sorted(set(leck_runs) - set(our_runs))}


def markdown(report):
    """GitHub Markdown PK table; a module with ok == false is marked in red (bold name, red status cell)."""
    total = report["total"]

    def display_count(value):
        return "n/a" if value is None else str(round(value))

    def threads_label(side):
        if "threads" not in side:  # Thread settings belong to individual runs.
            return "—"
        return {None: "unknown", 0: "auto"}.get(side["threads"], side["threads"])

    def row(name, ours, leck, speedup, mem_ratio, status):
        return (f"| {name} | {display_count(ours['constants'])} | {display_count(leck['constants'])} | {threads_label(ours)} | {threads_label(leck)} | "
                f"{ours['wall_s']:.3f} | {leck['wall_s']:.3f} | {speedup:.2f}x | "
                f"{display_count(ours['const_per_s'])} | {display_count(leck['const_per_s'])} | {ours['peak_rss_mib']:.1f} | "
                f"{leck['peak_rss_mib']:.1f} | {mem_ratio:.2f}x | {status} |")

    lines = [f"=== .olean Verification PK: {report['ours'] or '?'} vs {report['leck'] or '?'} ===",
             f"modules compared: {len(report['modules'])}  (only in ours: {len(report['only_ours'])}, "
             f"only in leck: {len(report['only_leck'])})",
             f"recorded 1T vs 1T for all compared modules: {'yes' if total['both_1t'] else 'no'}",
             f"reported wall: {total['ours']['wall_s']:.3f} s vs {total['leck']['wall_s']:.3f} s  ->  ratio {total['speedup']:.2f}x",
             f"recorded timing sources (ours / leck): {report['wall_source']['ours']} / {report['wall_source']['leck']}",
             f"throughput using each side's reported counts: {display_count(total['ours']['const_per_s'])} vs {display_count(total['leck']['const_per_s'])} constants/s",
             f"maximum module peak RSS: {total['ours']['peak_rss_mib']:.1f} vs {total['leck']['peak_rss_mib']:.1f} MiB  "
             f"->  ratio {total['mem_ratio']:.2f}x",
             "",
             "| Module | Ours constants | Leck constants | Ours threads | Leck threads | Ours wall (s) | Leck wall (s) | Wall ratio (Leck/Ours) | Ours const/s | Leck const/s | "
             "Ours peak (MiB) | Leck peak (MiB) | Mem ratio | Status |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for module in report["modules"]:
        name = module["module"].replace("|", "\\|")
        status = "ok" if not module["failed"] else "🔴 FAIL (" + ", ".join(module["failed"]) + ")"
        lines.append(row(name if not module["failed"] else f"**{name}**", module["ours"],
                         module["leck"], module["speedup"], module["mem_ratio"], status))
    lines.append(row("**TOTAL**", total["ours"], total["leck"], total["speedup"],
                     total["mem_ratio"], "ok" if total["ok"] else "🔴 FAIL"))
    if report["failed"]:
        lines += ["", f"> 🔴 **WARNING**: {len(report['failed'])} module(s) reported `ok == false`: "
                      + ", ".join(name.replace("|", "\\|") for name in report["failed"])]
    return "\n".join(lines)


def self_test():
    """Synthetic benchmark pair: metrics, the red failure marking, --strict and every exit-2 path."""
    ours = {"kernel": "sieve", "runs": [
        {"module": "Init", "constants": 60000, "wall_s": 2.0, "peak_rss_mib": 300.0, "ok": True},
        {"module": "Std", "constants": 30000, "wall_s": 1.0, "peak_rss_mib": 100.0, "ok": True},
        {"module": "OnlyOurs", "constants": 1, "wall_s": 1.0, "peak_rss_mib": 1.0, "ok": True}]}
    leck = {"kernel": "leck", "runs": [
        {"module": "Init", "constants": 40000, "wall_s": 5.0, "peak_rss_mib": 600.0, "ok": True},
        {"module": "Std", "constants": 30000, "wall_s": 1.0, "peak_rss_mib": 50.0, "ok": True},
        {"module": "OnlyLeck", "constants": 1, "wall_s": 1.0, "peak_rss_mib": 1.0, "ok": True}]}
    report = compare(load_runs(ours, "ours"), load_runs(leck, "leck"))
    init, std, total = report["modules"][0], report["modules"][1], report["total"]
    assert [module["module"] for module in report["modules"]] == ["Init", "Std"]
    assert (init["speedup"], init["ours"]["const_per_s"], init["leck"]["const_per_s"], init["mem_ratio"]) == (2.5, 30000.0, 8000.0, 0.5)
    assert (std["speedup"], std["mem_ratio"], report["failed"], total["ok"]) == (1.0, 2.0, [], True)
    assert (total["ours"]["wall_s"], total["leck"]["wall_s"], total["speedup"]) == (3.0, 6.0, 2.0)
    assert (total["ours"]["const_per_s"], total["leck"]["const_per_s"], total["mem_ratio"]) == (30000.0, 70000 / 6, 0.5)
    assert (total["ours"]["peak_rss_mib"], total["leck"]["peak_rss_mib"]) == (300, 600)
    assert (report["only_ours"], report["only_leck"]) == (["OnlyOurs"], ["OnlyLeck"])
    assert "🔴" not in markdown(report) and "| **TOTAL** | 90000 | 70000 |" in markdown(report)
    assert "| Init | 60000 | 40000 | unknown | unknown |" in markdown(report)
    partial = dict(leck, wall_source="external process wall", runs=[dict(leck["runs"][0], constants=None), *leck["runs"][1:]])
    mixed = compare(load_runs(ours, "ours"), load_runs(partial, "leck"))
    assert mixed["modules"][0]["leck"]["const_per_s"] is None and mixed["modules"][1]["leck"]["const_per_s"] == 30000
    assert mixed["total"]["leck"]["constants"] is None and mixed["total"]["leck"]["const_per_s"] is None
    assert "| **TOTAL** | 90000 | n/a |" in markdown(mixed) and "unrecorded / external process wall" in markdown(mixed)
    leck["runs"][0]["ok"] = False
    report = compare(load_runs(ours, "ours"), load_runs(leck, "leck"))
    card = markdown(report)
    assert report["failed"] == ["Init"] and report["total"]["ok"] is False
    assert card.count("🔴") == 3 and "**Init**" in card and "| 🔴 FAIL (leck) |" in card and "**WARNING**" in card

    def run(*argv):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(argv)

    run0 = {"module": "Init", "constants": 60000, "wall_s": 5.0, "peak_rss_mib": 600.0, "ok": True}
    with TemporaryDirectory() as temp:
        ours_path, leck_path = Path(temp, "ours.json"), Path(temp, "leck.json")
        ours_path.write_text(json.dumps(ours), encoding="utf-8")
        leck_path.write_text(json.dumps(leck), encoding="utf-8")
        base = ("--ours", str(ours_path), "--leck", str(leck_path))
        assert run(*base) == 0 and run(*base, "--strict") == 1 and run(*base, "--strict", "--json") == 1
        assert run(*base, "--require-1t") == 1
        for data, path in ((ours, ours_path), (leck, leck_path)):
            for sample in data["runs"]:
                sample.update(threads=1, ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        assert run(*base, "--strict", "--require-1t") == 0
        for threads in (None, 0, 8):
            leck["runs"][1]["threads"] = threads
            leck_path.write_text(json.dumps(leck), encoding="utf-8")
            assert run(*base, "--require-1t", "--json") == 1 and run(*base, "--strict") == 0
        bad = ['{"kernel": "leck"}', '{"kernel": 1, "runs": []}', '{"runs": {}}', "not json",
               json.dumps({"kernel": "leck", "runs": [dict(run0, module="")]}),
               json.dumps({"kernel": "leck", "runs": [run0, run0]}),
               json.dumps({"kernel": "leck", "runs": [dict(run0, module="OnlyLeck")]})]
        for key, value in (("module", 7), ("constants", 1.5), ("constants", -1), ("constants", True), ("wall_s", 0),
                           ("wall_s", "5"), ("wall_s", True), ("peak_rss_mib", -1), ("peak_rss_mib", float("nan")),
                           ("ok", "yes"), ("ok", 1), ("threads", True), ("threads", -1), ("threads", "1")):
            bad.append(json.dumps({"kernel": "leck", "runs": [{**run0, key: value}]}))
        for text in bad:
            leck_path.write_text(text, encoding="utf-8")
            try:
                run(*base)
            except SystemExit as exc:
                assert exc.code == 2, text
            else:
                raise AssertionError(f"expected exit 2: {text}")
        for argv in (("--ours", str(ours_path)), (), ("--ours", str(ours_path), "--leck", str(Path(temp, "absent.json")))):
            try:
                run(*argv)
            except SystemExit as exc:
                assert exc.code == 2, argv
            else:
                raise AssertionError(f"expected exit 2: {argv}")
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ours", type=Path, help="module-level benchmark JSON of sieve")
    parser.add_argument("--leck", type=Path, help="module-level benchmark JSON of the official leck")
    parser.add_argument("--json", action="store_true", help="print the PK report as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any module has ok == false")
    parser.add_argument("--require-1t", action="store_true", help="exit 1 unless both sides record one thread for each compared module")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.ours is None or args.leck is None:
        parser.error("provide both --ours and --leck")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Markdown is UTF-8 whatever the console code page is
    try:
        load = lambda path, what: load_runs(json.loads(Path(path).read_text(encoding="utf-8-sig")), what)
        report = compare(load(args.ours, "ours"), load(args.leck, "leck"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    if args.require_1t and not report["total"]["both_1t"]:
        print("1T comparison requires threads=1 for both runs of every compared module", file=sys.stderr)
        return 1
    return 1 if args.strict and report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
