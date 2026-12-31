#!/usr/bin/env python3
"""Append a verified benchmark run to history.jsonl and render BENCHMARK_HISTORY.md."""

import argparse, json, math, socket, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory


def non_empty(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value.strip()


def check_num(value, name: str, as_int: bool = False):
    if as_int:
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be non-negative int")
        return value
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite >= 0")
    return float(value)


def load_json(raw: str, name: str) -> dict:
    resolved = Path(non_empty(raw, name)).resolve()
    if not resolved.is_file():
        raise ValueError(f"{name} file not found: {raw}")
    data = json.loads(resolved.read_text(encoding="utf-8-sig"),
                      parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"{name}: invalid {t}")))
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    return data


def parse_arena(data: dict) -> tuple[dict, int]:
    summary = data.get("summary")
    if not isinstance(summary, dict) or not isinstance(summary.get("bad"), dict) or not isinstance(summary.get("good"), dict):
        raise ValueError("--arena missing 'summary' with 'bad'/'good' counts")
    bad, good = summary["bad"], summary["good"]
    for grp, tbl in (("bad", bad), ("good", good)):
        for k, v in tbl.items():
            non_empty(k, f"arena.{grp} key")
            check_num(v, f"arena.{grp}.{k}", as_int=True)
    unsound = data.get("unsound", [])
    if not isinstance(unsound, list) or not all(isinstance(x, str) for x in unsound):
        raise ValueError("--arena 'unsound' must be a list of strings")
    bad_unsound = max(bad.get("UNSOUND_FALSE_ACCEPT", 0), len(unsound))
    rec = {"wall_s": round(check_num(summary.get("total_wall_s"), "arena.total_wall_s"), 2),
           "bad_pass": bad.get("PASS", 0), "bad_unsound": bad_unsound, "good_pass": good.get("PASS", 0)}
    jobs = summary.get("jobs", data.get("jobs"))
    if jobs is not None:
        rec["jobs"] = check_num(jobs, "arena.jobs", as_int=True)
    return rec, bad_unsound


def parse_profile(data: dict) -> dict:
    lat = data.get("latency_s")
    if not isinstance(lat, dict):
        raise ValueError("--profile missing 'latency_s' object")
    res = {"p50_ms": round(check_num(lat.get("p50"), "profile.p50") * 1000, 2),
           "p90_ms": round(check_num(lat.get("p90"), "profile.p90") * 1000, 2)}
    if "total_wall_s" in data:
        res["wall_s"] = round(check_num(data["total_wall_s"], "profile.total_wall_s"), 2)
    return res

def parse_olean(data: dict) -> dict:
    mods = data.get("modules")
    if not isinstance(mods, list) or not mods:
        raise ValueError("--olean missing non-empty 'modules' list")
    out = {}
    for entry in mods:
        if not isinstance(entry, dict):
            raise ValueError("--olean module entry must be an object")
        mod = non_empty(entry.get("module"), "olean module")
        out[f"{mod}_8t_s"] = check_num(entry.get("ours_8t_s"), f"{mod}.ours_8t_s")
        out[f"{mod}_leck_s"] = check_num(entry.get("leck_fresh_s"), f"{mod}.leck_fresh_s")
    return out


def fmt_cell(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").replace("`", "'")

def fmt_olean(olean: dict, mod: str) -> str:
    ours, leck = olean.get(f"{mod}_8t_s"), olean.get(f"{mod}_leck_s")
    return f"`{ours:g}s` vs `{leck:g}s` (**{leck / ours:.2f}×**)" if isinstance(ours, (int, float)) and isinstance(leck, (int, float)) and ours > 0 else "—"

def render_markdown(records: list[dict]) -> str:
    lines = [
        "# `sieve` Benchmark History (SSOT Ledger)", "",
        "> Canonical data source: `bench_data/history.jsonl`. Every entry is measured on real hardware with `bad.UNSOUND_FALSE_ACCEPT == 0`.",
        "", "## Arena 238 & `.olean.private` Milestone Ledger", "",
        "| Timestamp (UTC) | Label | Commit | Host | Arena 238 (`bad`/`unsound`/`good`) | Arena Wall | `p50` / `p90` | `Init.Prelude` (8T vs `leck --fresh`) | `Init.Core` (8T vs `leck --fresh`) |",
        "| :--- | :--- | :---: | :--- | :---: | ---: | :---: | :---: | :---: |",
    ]
    for r in sorted(records, key=lambda x: (str(x.get("timestamp", "")), str(x.get("label", "")))):
        a, o = r.get("arena_238") or {}, r.get("olean_vs_leck_fresh") or {}
        arena_col = (f"`{a['bad_pass']} / {a['bad_unsound']} / {a['good_pass']}` {'✅' if a['bad_unsound'] == 0 else '🔴'}"
                     if {"bad_pass", "bad_unsound", "good_pass"} <= a.keys() else "—")
        wall_col = f"`{a['wall_s']:.2f}s`" if "wall_s" in a else "—"
        lat_col = f"`{a['p50_ms']:.2f}ms / {a['p90_ms']:.1f}ms`" if {"p50_ms", "p90_ms"} <= a.keys() else "—"
        lines.append(f"| `{fmt_cell(r.get('timestamp', ''))}` | `{fmt_cell(r.get('label', ''))}` | `{fmt_cell(r.get('commit', ''))}` | "
                     f"`{fmt_cell(r.get('host', ''))}` | {arena_col} | {wall_col} | {lat_col} | "
                     f"{fmt_olean(o, 'Init.Prelude')} | {fmt_olean(o, 'Init.Core')} |")
    return "\n".join(lines) + "\n"


def self_test() -> int:
    script = str(Path(__file__).resolve())
    arena_ok = {"summary": {"bad": {"PASS": 98}, "good": {"PASS": 140}, "total_wall_s": 60.039}, "unsound": []}
    prof_ok = {"latency_s": {"p50": 0.00504, "p90": 1.04272}, "total_wall_s": 68.02}
    olean_ok = {"modules": [{"module": "Init.Prelude", "ours_8t_s": 0.109, "leck_fresh_s": 0.72},
                            {"module": "Init.Core", "ours_8t_s": 0.176, "leck_fresh_s": 1.05}]}
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for name, data in (("a.json", arena_ok), ("p.json", prof_ok), ("o.json", olean_ok)):
            (root / name).resolve().write_text(json.dumps(data), encoding="utf-8")
        (root / "bad.json").resolve().write_text("{", encoding="utf-8")
        hist, doc = root / "history.jsonl", root / "BENCHMARK_HISTORY.md"
        def run(code: int, *argv: str):
            proc = subprocess.run([sys.executable, script, *argv], cwd=root, capture_output=True, text=True)
            assert proc.returncode == code, f"{argv}: expected {code}, got {proc.returncode}: {proc.stderr}"
        base = ["--history", str(hist), "--doc", str(doc), "--label", "m1", "--commit", "abc1234", "--host", "48c"]
        run(0, *base, "--arena", "a.json", "--profile", "p.json", "--olean", "o.json")
        assert len(hist.resolve().read_text(encoding="utf-8").splitlines()) == 1 and "m1" in doc.resolve().read_text(encoding="utf-8")
        run(0, "--history", str(hist), "--doc", str(doc), "--label", "m2", "--commit", "def5678", "--arena", "a.json")
        assert len(hist.resolve().read_text(encoding="utf-8").splitlines()) == 2 and doc.resolve().read_text(encoding="utf-8").count("| `20") == 2
        (root / "u1.json").resolve().write_text(json.dumps({"summary": {"bad": {"PASS": 97, "UNSOUND_FALSE_ACCEPT": 1}, "good": {"PASS": 140}, "total_wall_s": 50.0}, "unsound": []}), encoding="utf-8")
        (root / "u2.json").resolve().write_text(json.dumps({**arena_ok, "unsound": ["bad/x.ndjson"]}), encoding="utf-8")
        run(1, *base, "--arena", "u1.json")
        run(1, *base, "--arena", "u2.json")
        assert len(hist.resolve().read_text(encoding="utf-8").splitlines()) == 2
        run(0, *base, "--arena", "u1.json", "--allow-unsound")
        assert len(hist.resolve().read_text(encoding="utf-8").splitlines()) == 3
        for bad_args in (
            ["--history", str(hist), "--doc", str(doc), "--label", " ", "--commit", "abc", "--arena", "a.json"],
            ["--history", str(hist), "--doc", str(doc), "--label", "m", "--commit", "", "--arena", "a.json"],
            ["--history", "../h.jsonl", "--doc", str(doc), "--label", "m", "--commit", "abc", "--arena", "a.json"],
            ["--history", str(hist), "--doc", "sub/../d.md", "--label", "m", "--commit", "abc", "--arena", "a.json"],
            ["--history", str(hist), "--doc", str(doc), "--label", "m", "--commit", "abc"],
            [*base, "--arena", "bad.json"], [*base, "--profile", "missing.json"],
        ):
            run(2, *bad_args)
    print("self-test passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for opt in ("--history", "--doc", "--label", "--commit", "--host", "--arena", "--profile", "--olean"):
        ap.add_argument(opt, help=opt.lstrip("-"))
    ap.add_argument("--allow-unsound", action="store_true", help="Allow unsound runs")
    ap.add_argument("--self-test", action="store_true", help="Run built-in self-tests")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    try:
        for opt, val in (("--history", args.history), ("--doc", args.doc)):
            if ".." in Path(non_empty(val, opt)).parts:
                raise ValueError(f"{opt} must not contain '..'")
        hist_path, doc_path = Path(args.history).resolve(), Path(args.doc).resolve()
        label, commit = non_empty(args.label, "--label"), non_empty(args.commit, "--commit")
        host = non_empty(args.host, "--host") if args.host is not None else (socket.gethostname() or "unknown")
        if not any((args.arena, args.profile, args.olean)):
            raise ValueError("at least one of --arena, --profile, --olean is required")
        arena_rec, bad_unsound = parse_arena(load_json(args.arena, "--arena")) if args.arena else ({}, 0)
        if args.profile:
            for k, v in parse_profile(load_json(args.profile, "--profile")).items():
                arena_rec.setdefault(k, v)
        olean_rec = parse_olean(load_json(args.olean, "--olean")) if args.olean else {}
        records = []
        if hist_path.exists():
            if not hist_path.is_file():
                raise ValueError("--history path is not a file")
            records = [json.loads(line) for line in hist_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if not all(isinstance(r, dict) for r in records):
                raise ValueError("--history lines must be JSON objects")
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        ap.error(str(exc))
    if bad_unsound > 0 and not args.allow_unsound:
        print(f"P0 SOUNDNESS GATE: refusing to record run with {bad_unsound} UNSOUND_FALSE_ACCEPT", file=sys.stderr)
        return 1
    records.append({"timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "label": label,
                    "commit": commit, "host": host, "arena_238": arena_rec, "olean_vs_leck_fresh": olean_rec})
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records), encoding="utf-8")
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(render_markdown(records), encoding="utf-8")
    return 0

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
