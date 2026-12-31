#!/usr/bin/env python3
"""Ingest Lean Kernel Arena HTML leaderboard into compare_arena_leaderboard.py --ref JSON."""
import argparse, contextlib, io, json, math, re, sys, tempfile
from html.parser import HTMLParser
from pathlib import Path

_UNITS = {"ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0}
_ABS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(ms|s|min|h)$")
_MUL_RE = re.compile(r"^([÷×x])\s*(\d+(?:\.\d+)?)$")
_PCT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*%$")
_NA = {"", "-", "🚫", "✋", "⌛", "💥", "n/a", "N/A"}

class _TableParser(HTMLParser):
    """Extract top-level HTML <table> elements as lists of whitespace-normalized rows."""

    def __init__(self):
        super().__init__()
        self.tables, self._depth, self._tbl, self._row, self._cell = [], 0, None, None, None

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "table":
            self._depth += 1
            self._tbl = [] if self._depth == 1 else self._tbl
        elif self._depth == 1 and t == "tr":
            self._row = []
        elif self._depth == 1 and self._row is not None and t in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        t = tag.lower()
        if t == "table" and self._depth > 0:
            if self._depth == 1:
                self.tables.append(self._tbl)
                self._tbl = self._row = self._cell = None
            self._depth -= 1
        elif self._depth == 1 and t == "tr" and self._row is not None:
            self._tbl.extend([self._row] if self._row else [])
            self._row = self._cell = None
        elif self._depth == 1 and t in ("td", "th") and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

def _pos(value):
    return round(value, 12) if math.isfinite(value) and value > 0 else None

def parse_abs_time(text):
    """Parse an absolute duration like '380 ms', '66.9 s', '1.85 min', '1.5 h' into seconds."""
    m = _ABS_RE.match(text.strip())
    return _pos(float(m.group(1)) * _UNITS[m.group(2)]) if m else None

def parse_cell(text, base):
    """Parse an Arena cell (absolute time or relative multiplier vs base) into seconds."""
    s = text.strip()
    if s in _NA:
        return None
    if (abs_s := parse_abs_time(s)) is not None:
        return abs_s
    if base is None:
        return None
    if m := _MUL_RE.match(s):
        val = float(m.group(2))
        return _pos(base / val if m.group(1) == "÷" else base * val) if val > 0 else None
    return _pos(base * (1.0 + float(m.group(1)) / 100.0)) if (m := _PCT_RE.match(s)) else None

def parse_checkers(raw, headers):
    """Resolve and validate requested checker names against the Arena table header."""
    available = {h: i for i, h in enumerate(headers) if h}
    if raw is None:
        selected = [h for h in headers[1:] if h and h.lower() != "size"]
    else:
        selected = [part.strip() for part in raw.split(",")]
        if not selected or any(not c for c in selected) or len(set(selected)) != len(selected):
            raise ValueError("--checkers must be a non-empty comma-separated list of unique names")
        if missing := [c for c in selected if c not in available]:
            raise ValueError(f"checker(s) not found in Arena table: {', '.join(missing)}")
    if not selected:
        raise ValueError("no checker columns found in Arena table")
    return selected, available

def parse_arena_html(html_text, checkers_raw=None):
    """Parse Arena's second <table> into compare_arena_leaderboard.py --ref payload."""
    parser = _TableParser()
    parser.feed(html_text)
    parser.close()
    if len(parser.tables) < 2 or len(parser.tables[1]) < 2 or not parser.tables[1][0]:
        raise ValueError("expected >= 2 HTML tables with a non-empty Arena matrix header and data rows")
    table = parser.tables[1]
    selected, col_idx = parse_checkers(checkers_raw, table[0])
    base_col, cases = col_idx.get("official"), {}
    for row in table[1:]:
        if not (name := row[0].strip() if row else ""):
            continue
        base = parse_abs_time(row[base_col]) if base_col is not None and base_col < len(row) else None
        readings = {c: parse_cell(row[col_idx[c]], base) if col_idx[c] < len(row) else None for c in selected}
        if base is None and all(v is None for v in readings.values()):
            continue
        if name in cases:
            raise ValueError(f"duplicate case in Arena table: {name}")
        cases[name] = readings
    if not cases:
        raise ValueError("no timing cases extracted from Arena table")
    return {"checkers": selected, "cases": cases}

def remap_cases(payload, tests_root):
    by_stem = {p.stem: p.relative_to(tests_root).as_posix()
               for g in ("bad", "good") if (tests_root / g).is_dir()
               for p in sorted((tests_root / g).rglob("*.ndjson"))}
    payload["cases"] = {by_stem.get(k, k): v for k, v in payload["cases"].items()}
    return payload

def markdown_summary(payload):
    """Format a brief Markdown summary of extracted Arena reference timings."""
    checkers, cases = payload["checkers"], payload["cases"]
    lines = [f"### Arena Leaderboard Ingest ({len(cases)} timing cases, {len(checkers)} checker(s))", "",
             "| Checker | Readings | Fastest (s) | Slowest (s) |", "| --- | ---: | ---: | ---: |"]
    for c in checkers:
        vals = [row[c] for row in cases.values() if row.get(c) is not None]
        lo, hi = (f"{min(vals):.3f}", f"{max(vals):.3f}") if vals else ("n/a", "n/a")
        lines.append(f"| {c} | {len(vals)}/{len(cases)} | {lo} | {hi} |")
    return "\n".join(lines)

def self_test():
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import compare_arena_leaderboard as cal

    sample_html = ("<html><body><table><tr><th>Checker</th></tr><tr><td>alien</td></tr></table><table>"
        "<tr><th>Name</th><th></th><th>official</th><th>alien</th><th>nano-lean</th><th>gruszka</th><th>Size</th></tr>"
        "<tr><td>init-prelude</td><td></td><td>380 ms</td><td>÷15</td><td>×2.5</td><td>-48%</td><td>3.6 MB</td></tr>"
        "<tr><td>init</td><td></td><td>66.9 s</td><td>+20%</td><td>1.5 s</td><td>0%</td><td>331 MB</td></tr>"
        "<tr><td>std</td><td></td><td>1.85 min</td><td>🚫</td><td>-</td><td></td><td>557 MB</td></tr>"
        "<tr><td>mathlib</td><td></td><td>0.5 h</td><td>✋</td><td>⌛</td><td>💥</td><td>5.9 GB</td></tr>"
        "<tr><td>bugs/ (2 tests)</td><td></td><td>2</td><td>2</td><td>2</td><td>2</td><td></td></tr>"
        "<tr><td>closure-level-subst</td><td></td><td>✋</td><td>✋</td><td>✋</td><td>✋</td><td></td></tr></table></body></html>")
    payload = parse_arena_html(sample_html, "alien,nano-lean,gruszka,official")
    assert payload["checkers"] == ["alien", "nano-lean", "gruszka", "official"]
    assert set(payload["cases"]) == {"init-prelude", "init", "std", "mathlib"}
    p0, p1 = payload["cases"]["init-prelude"], payload["cases"]["init"]
    assert abs(p0["official"] - 0.38) < 1e-9 and abs(p0["alien"] - 0.38 / 15) < 1e-9
    assert abs(p0["nano-lean"] - 0.38 * 2.5) < 1e-9 and abs(p0["gruszka"] - 0.38 * 0.52) < 1e-9
    assert abs(p1["alien"] - 66.9 * 1.2) < 1e-9 and p1["nano-lean"] == 1.5 and abs(p1["gruszka"] - 66.9) < 1e-9
    assert payload["cases"]["std"] == {"alien": None, "nano-lean": None, "gruszka": None, "official": 111.0}
    assert payload["cases"]["mathlib"]["official"] == 1800.0
    assert cal.load_ref(payload, "sieve")[0] == payload["checkers"]

    def run(*argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try: return main(argv)
            except SystemExit as exc: return exc.code

    with tempfile.TemporaryDirectory() as tmp:
        html_p, out_p = Path(tmp, "arena.html"), Path(tmp, "ref.json")
        html_p.resolve().write_text(sample_html, encoding="utf-8")
        Path(tmp, "good").mkdir(); Path(tmp, "good/init-prelude.ndjson").write_text("", encoding="utf-8")
        assert run("--input", str(html_p), "--tests-root", tmp, "-o", str(out_p), "--json") == 0 and run("--input", str(html_p)) == 0
        remapped = json.loads(out_p.resolve().read_text(encoding="utf-8"))
        assert "good/init-prelude.ndjson" in remapped["cases"] and len(cal.load_ref(remapped, "sieve")[1]) == 4
        bad_htmls = ("<table><tr><th>A</th></tr></table>", "<table></table><table><tr><th>Name</th><th>official</th></tr></table>",
                     "<table></table><table><tr><th>Name</th><th>official</th></tr><tr><td>x</td><td>✋</td></tr></table>")
        for idx, body in enumerate(bad_htmls):
            (bp := Path(tmp, f"b{idx}.html")).resolve().write_text(body, encoding="utf-8")
            assert run("--input", str(bp)) == 2
        for argv in ((), ("--input", str(Path(tmp, "missing.html"))), ("--input", str(html_p), "--checkers", "nope"),
                     ("--input", str(html_p), "--checkers", "alien,alien"), ("--input", str(html_p), "--checkers", "alien,"),
                     ("--input", str(html_p), "-o", "../escape.json"), ("--input", str(html_p), "-o", str(Path(tmp, "no_dir", "out.json")))):
            assert run(*argv) == 2, argv
    print("self-test passed")

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, help="Arena leaderboard HTML snapshot")
    parser.add_argument("--checkers", help="comma-separated checker names (default: all in matrix)")
    parser.add_argument("--tests-root", type=Path, help="optional local Arena tests dir to map short names to relpaths")
    parser.add_argument("-o", "--out", type=Path, help="write --ref JSON to this path")
    parser.add_argument("--json", action="store_true", help="print JSON payload to stdout")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test(); return 0
    if args.input is None or (args.out is not None and (".." in args.out.parts or args.out.is_dir() or not args.out.parent.is_dir())) or (args.tests_root is not None and not args.tests_root.resolve().is_dir()):
        parser.error("provide --input HTML_FILE and valid --tests-root / -o paths")
    try:
        payload = parse_arena_html(args.input.resolve().read_text(encoding="utf-8", errors="replace"), args.checkers)
        if args.tests_root is not None:
            payload = remap_cases(payload, args.tests_root.resolve())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(payload, indent=2)
    if args.out is not None:
        args.out.resolve().write_text(encoded + "\n", encoding="utf-8")
    print(encoded if args.json else markdown_summary(payload))
    return 0

if __name__ == "__main__":
    sys.exit(main())
