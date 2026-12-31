#!/usr/bin/env python3
"""Aggregate sieve --kproof/--allowed-axioms JSON outputs into an axiom audit report."""

import argparse, json, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory


def _md_cell(value: object) -> str:
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("|", "\\|")


def _str_list(value: object, field: str, path: Path) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"invalid '{field}' in {path}: expected list of strings")
    return list(value)


def collect_json_files(inputs: list[Path]) -> list[Path]:
    """Resolve input paths and recursively collect *.json files, sorted and deduplicated."""
    unique: dict[str, Path] = {}
    for raw in inputs:
        rp = Path(raw).resolve()
        if not rp.exists():
            raise FileNotFoundError(f"path not found: {rp}")
        if rp.is_dir():
            for child in rp.rglob("*.json"):
                if child.is_file():
                    unique[str(child.resolve())] = child.resolve()
        elif rp.is_file():
            unique[str(rp)] = rp
        else:
            raise FileNotFoundError(f"not a file or directory: {rp}")
    if not unique:
        raise FileNotFoundError("no JSON files found")
    return [unique[k] for k in sorted(unique)]


def load_runs(path: Path) -> list[dict[str, object]]:
    """Load one or more run records from a sieve JSON output file."""
    rp = path.resolve()
    try:
        payload = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read JSON {rp}: {exc}") from exc

    if isinstance(payload, dict) and "runs" in payload:
        runs_raw = payload.get("runs")
        if not isinstance(runs_raw, list) or not runs_raw or not all(isinstance(r, dict) for r in runs_raw):
            raise ValueError(f"invalid 'runs' array in {rp}: expected non-empty list of objects")
    elif isinstance(payload, dict):
        runs_raw = [payload]
    else:
        raise ValueError(f"invalid JSON root in {rp}: expected object")

    records: list[dict[str, object]] = []
    for run in runs_raw:
        out_raw = run.get("outcome")
        outcome = out_raw if isinstance(out_raw, str) and out_raw else (
            "accepted" if run.get("ok") is True else "rejected" if run.get("ok") is False else "unknown"
        )
        roots = run.get("checked_axiom_roots", run.get("roots", 0))
        roots = roots if isinstance(roots, int) and not isinstance(roots, bool) else 0
        used = _str_list(run.get("used_axioms"), "used_axioms", rp)
        allowed = _str_list(run.get("allowed_axioms"), "allowed_axioms", rp)
        disallowed = _str_list(run.get("disallowed_axioms"), "disallowed_axioms", rp)
        records.append({
            "source": str(rp), "module": str(run.get("module") or rp.stem),
            "outcome": outcome, "roots": roots, "used_axioms": used,
            "allowed_axioms": allowed, "disallowed_axioms": disallowed,
            "clean": outcome == "accepted" and not disallowed,
        })
    return records


def summarize(runs: list[dict[str, object]]) -> dict[str, object]:
    """Compute global axiom audit statistics across all parsed runs."""
    total = len(runs)
    clean_runs = sum(1 for r in runs if r["clean"])
    violation_runs = total - clean_runs
    return {
        "summary": {
            "total_runs": total, "clean_runs": clean_runs, "violation_runs": violation_runs,
            "unique_used_axioms": sorted({ax for r in runs for ax in r["used_axioms"]}),
            "unique_disallowed_axioms": sorted({ax for r in runs for ax in r["disallowed_axioms"]}),
            "ok": total > 0 and violation_runs == 0,
        },
        "runs": runs,
    }


def format_markdown(report: dict[str, object]) -> str:
    """Render a Markdown axiom audit table and summary."""
    s = report["summary"]
    lines = [
        "| Source | Module | Outcome | Roots | Used Axioms | Allowed Axioms | Disallowed Axioms | Status |",
        "| --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for r in report["runs"]:
        used = ", ".join(r["used_axioms"]) or "-"
        allowed = ", ".join(r["allowed_axioms"]) or "-"
        bad = f"🔴 {', '.join(r['disallowed_axioms'])}" if r["disallowed_axioms"] else "-"
        status = "CLEAN" if r["clean"] else "🔴 VIOLATION"
        lines.append(
            f"| {_md_cell(Path(r['source']).name)} | {_md_cell(r['module'])} | {_md_cell(r['outcome'])} | "
            f"{r['roots']} | {_md_cell(used)} | {_md_cell(allowed)} | {_md_cell(bad)} | {status} |"
        )
    used_all = ", ".join(s["unique_used_axioms"]) or "-"
    bad_all = f"🔴 {', '.join(s['unique_disallowed_axioms'])}" if s["unique_disallowed_axioms"] else "-"
    lines.extend([
        "",
        f"Summary: total_runs={s['total_runs']}, clean_runs={s['clean_runs']}, "
        f"violation_runs={s['violation_runs']}, ok={s['ok']}",
        f"Unique used axioms ({len(s['unique_used_axioms'])}): {used_all}",
        f"Unique disallowed axioms ({len(s['unique_disallowed_axioms'])}): {bad_all}",
    ])
    return "\n".join(lines)


def self_test() -> None:
    """Run built-in end-to-end tests covering clean, violation, multi-run, dir scan, and errors."""
    script = str(Path(__file__).resolve())
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        sub = (root / "nested").resolve()
        sub.mkdir()
        clean_file = (root / "clean.json").resolve()
        clean_file.write_text(json.dumps({
            "module": "Goldbach.Clean", "outcome": "accepted", "ok": True, "checked_axiom_roots": 2,
            "used_axioms": ["propext", "Classical.choice"],
            "allowed_axioms": ["propext", "Classical.choice", "Quot.sound"], "disallowed_axioms": [],
        }), encoding="utf-8")
        (sub / "multi.json").resolve().write_text(json.dumps({
            "kernel": "sieve",
            "runs": [
                {"module": "Goldbach.Aux", "outcome": "accepted", "ok": True, "checked_axiom_roots": 1,
                 "used_axioms": ["propext"], "allowed_axioms": ["propext"], "disallowed_axioms": []},
                {"module": "Goldbach.Main", "outcome": "rejected", "ok": False, "checked_axiom_roots": 1,
                 "used_axioms": ["propext", "sorryAx"], "allowed_axioms": ["propext"], "disallowed_axioms": ["sorryAx"]},
            ],
        }), encoding="utf-8")
        bad_file = (root / "broken.bad").resolve()
        bad_file.write_text("{not-valid-json", encoding="utf-8")
        out_md = (root / "out" / "audit.md").resolve()

        def run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, script, *cli_args], shell=False, capture_output=True, text=True)

        r_ok = run_cli(str(clean_file), "--json", "--strict")
        assert r_ok.returncode == 0 and json.loads(r_ok.stdout)["summary"]["ok"] is True
        r_md = run_cli(str(root), "-o", str(out_md))
        assert r_md.returncode == 0 and out_md.resolve().read_text(encoding="utf-8") == r_md.stdout
        assert all(tok in r_md.stdout for tok in ("🔴", "sorryAx", "Goldbach.Clean", "Goldbach.Main"))
        r_strict = run_cli(str(root), "--json", "--strict")
        assert r_strict.returncode == 1
        assert json.loads(r_strict.stdout)["summary"] == {
            "total_runs": 3, "clean_runs": 2, "violation_runs": 1,
            "unique_used_axioms": ["Classical.choice", "propext", "sorryAx"],
            "unique_disallowed_axioms": ["sorryAx"], "ok": False,
        }
        assert run_cli(str(bad_file)).returncode == 2
        assert run_cli(str(root / "missing.json")).returncode == 2
    print("Self-test passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="*", type=Path, help="JSON files or directories to scan recursively")
    ap.add_argument("--json", action="store_true", help="output JSON report")
    ap.add_argument("-o", "--out", type=Path, metavar="FILE", help="write output to FILE")
    ap.add_argument("--strict", action="store_true", help="exit 1 if summary.ok is false")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args()
    if args.self_test:
        self_test(); return 0
    if not args.paths:
        ap.error("provide at least one JSON file or directory unless --self-test is set")
    try:
        runs = [rec for f in collect_json_files(args.paths) for rec in load_runs(f)]
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = summarize(runs)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) if args.json else format_markdown(report)
    if args.out:
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 1 if args.strict and not report["summary"]["ok"] else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
