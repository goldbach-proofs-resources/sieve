#!/usr/bin/env python3
"""Render an offline performance and soundness dashboard using only Python 3.10+ stdlib."""

import argparse
from collections import Counter
import contextlib
import html
from html.parser import HTMLParser
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float), "expected a number, not a boolean or string")
    require(math.isfinite(value) and value >= 0, "expected a finite nonnegative number")
    return value


def text(value):
    require(isinstance(value, str) and value.strip(), "expected a nonempty string")
    return value


def rows(value):
    require(isinstance(value, list) and all(isinstance(row, dict) for row in value),
            "expected a list of objects")
    return value


def ratio(numerator, denominator):
    result = numerator / denominator if denominator and math.isfinite(numerator) and math.isfinite(denominator) else None
    return result if result is not None and math.isfinite(result) else None


def escape(value):
    return html.escape(str(value), quote=True)


def display(value, suffix=""):
    return "N/A" if value is None else f"{value:,.2f}{suffix}"


def safe_json(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False)
            .replace("</", "<\\/").replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("&", "\\u0026"))


def reject_constant(value):
    raise ValueError(f"nonfinite JSON value: {value}")


def read_json(path):
    return json.loads(Path(path).resolve().read_text(encoding="utf-8-sig"),
                      parse_constant=reject_constant)


def passed_case(row):
    expected = 1 if row["path"].startswith("bad/") else 0 if row["path"].startswith("good/") else None
    return row["status"] == "PASS" and (row["exit_code"] is None or expected is None or row["exit_code"] == expected)


def profile_report(label, data):
    cases = rows(data["cases"])
    seen = set()
    normalized = []
    for case in cases:
        path, status = text(case["path"]), text(case["status"])
        require(path not in seen, f"duplicate profile case: {path}")
        seen.add(path)
        seconds = number(case["seconds"])
        elapsed = number(seconds * 1000)
        size = case.get("bytes")
        if size is not None:
            require(type(size) is int and size >= 0, "bytes must be a nonnegative integer")
        code = case.get("exit_code")
        require(code is None or type(code) is int, "exit_code must be an integer or null")
        normalized.append(dict(path=path, status=status, ms=elapsed, seconds=seconds, bytes=size, exit_code=code))
        normalized[-1]["passed"] = passed_case(normalized[-1])
    if "total_tests" in data:
        require(type(data["total_tests"]) is int and data["total_tests"] == len(cases),
                "total_tests does not match cases")
    if "status_counts" in data:
        counts = data["status_counts"]
        require(isinstance(counts, dict) and all(type(value) is int and value >= 0 for value in counts.values()),
                "invalid status_counts")
        require(Counter(counts) == Counter(case["status"] for case in normalized),
                "status_counts does not match cases")
    latency = data.get("latency_s", {})
    require(isinstance(latency, dict), "latency_s must be an object")
    quantiles = {key: number(number(latency[key]) * 1000) if key in latency else None
                 for key in ("p50", "p90")}
    return dict(label=label, cases=normalized, **quantiles)


def history_report(path):
    history = []
    for index, line in enumerate(Path(path).resolve().read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        data = json.loads(line, parse_constant=reject_constant)
        require(isinstance(data, dict), f"history line {index} must be an object")
        arena = data.get("arena_238", {})
        require(isinstance(arena, dict), "arena_238 must be an object")
        record = dict(label=text(data.get("label", f"Record {index}")),
                      timestamp=str(data.get("timestamp", "")), commit=str(data.get("commit", "")))
        for key in ("p50_ms", "p90_ms", "bad_unsound", "bad_pass", "good_pass"):
            record[key] = number(arena[key]) if key in arena else None
        for key in ("bad_unsound", "bad_pass", "good_pass"):
            require(record[key] is None or type(record[key]) is int, f"{key} must be an integer")
        history.append(record)
    return history


def perf_report(label, data):
    values = {}
    for entry in rows(data["top"]):
        symbol = text(entry["symbol"])
        dso = entry.get("dso", "")
        require(isinstance(dso, str), "perf dso must be a string")
        key = f"{dso}: {symbol}" if dso else symbol
        weight = number(entry["self_pct"])
        require(weight <= 100, "perf self_pct exceeds 100")
        values[key] = values.get(key, 0) + weight
        require(values[key] <= 100, "aggregated symbol self_pct exceeds 100")
    return dict(label=label, values=values)


def olean_report(ours, leck):
    def runs(data):
        result = {}
        for row in rows(data["runs"]):
            module = text(row["module"])
            require(module not in result, "duplicate .olean module; supply one thread configuration per module")
            require(type(row["ok"]) is bool, ".olean ok must be boolean")
            for key in ("wall_s", "peak_rss_mib", "constants"):
                if row[key] is not None or row["ok"] or key == "constants":
                    number(row[key])
                if row["ok"] and key != "constants":
                    require(row[key] > 0, f"successful .olean {key} must be positive")
            require(type(row["constants"]) is int, "constants must be an integer")
            result[module] = row
        return result

    left, right = runs(ours), runs(leck)
    common = sorted(left.keys() & right.keys())
    compared = []
    for module in common:
        our, their = left[module], right[module]
        valid = our["ok"] and their["ok"]
        compared.append(dict(module=module, ok=valid, ours=our, leck=their,
                             speed=ratio(their["wall_s"], our["wall_s"]) if valid else None,
                             memory=ratio(our["peak_rss_mib"], their["peak_rss_mib"]) if valid else None))
    valid = bool(common) and all(row["ok"] for row in compared)
    speed = ratio(sum(right[key]["wall_s"] for key in common),
                  sum(left[key]["wall_s"] for key in common)) if valid else None
    return dict(rows=compared, speed=speed, only_ours=sorted(left.keys() - right.keys()),
                only_leck=sorted(right.keys() - left.keys()))


def leaderboard_report(profile, reference):
    checkers = reference["checkers"]
    require(isinstance(checkers, list) and all(isinstance(name, str) and name.strip() for name in checkers),
            "invalid checker names")
    require(len(checkers) == len(set(checkers)), "duplicate checker")
    timings = reference["cases"]
    require(isinstance(timings, dict), "leaderboard cases must be an object")
    for readings in timings.values():
        require(isinstance(readings, dict) and set(readings) <= set(checkers), "invalid checker readings")
        for value in readings.values():
            require(value is None or number(value) > 0, "reference seconds must be positive or null")
    ours = {row["path"]: row for row in profile["cases"]}
    common = ours.keys() & timings.keys()
    summary = []
    for checker in checkers:
        wins, count, failed, missing = 0, 0, 0, 0
        for path in common:
            reading = timings[path].get(checker)
            if reading is None:
                missing += 1
            elif not ours[path]["passed"]:
                failed += 1
            else:
                count += 1
                wins += ours[path]["seconds"] < reading
        summary.append(dict(checker=checker, wins=wins, count=count, failed=failed, missing=missing,
                            rate=ratio(100 * wins, count)))
    return dict(rows=summary, common=len(common), ours_only=len(ours.keys() - timings.keys()),
                ref_only=len(timings.keys() - ours.keys()))


def micro_report(data):
    benchmarks = data["benchmarks"]
    require(isinstance(benchmarks, dict), "benchmarks must be an object")
    units = {"mb_per_s": "MiB/s", "mops_per_s": "Mops/s", "aggregate_mops_per_s": "Mops/s",
             "ops_per_s": "ops/s", "p50_ms": "ms", "speedup_vs_full": "×"}
    metrics = []

    def visit(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in units:
                    metrics.append(dict(name=" / ".join(path + [key]), value=number(child), unit=units[key]))
                elif key != "detailed_stats":
                    visit(child, path + [key])
        elif isinstance(value, list):
            for index, child in enumerate(value):
                label = str(child.get("name", f"{child['threads']} threads" if "threads" in child else index)) if isinstance(child, dict) else str(index)
                visit(child, path + [label])

    visit(benchmarks, [])
    kproof = benchmarks.get("kproof_parse_and_intern", {})
    require(isinstance(kproof, dict), "invalid kproof benchmark")
    sample = kproof.get("real_file") or kproof.get("synthetic") or {}
    require(isinstance(sample, dict), "invalid kproof sample")
    throughput = number(sample["mb_per_s"]) if "mb_per_s" in sample else None
    return dict(metrics=metrics, kproof=throughput,
                sample="real_file" if kproof.get("real_file") else "synthetic")


def soundness(report):
    if report["profiles"]:
        latest = report["profiles"][-1]
        bad = [row for row in latest["cases"] if row["path"].startswith("bad/")]
        unsound = sum("UNSOUND" in row["status"] or (row["path"].startswith("bad/") and row["exit_code"] == 0)
                      for row in latest["cases"])
        incomplete = any(not row["passed"] for row in latest["cases"])
        if unsound:
            return f"{unsound} unsound", "danger", f"{latest['label']} · {len(bad)} bad cases observed"
        if not bad:
            return "Unknown", "warning", f"{latest['label']} · no bad-case coverage"
        return "0 unsound", "warning" if incomplete else "success", f"{latest['label']} · {len(bad)} bad cases · " + ("incomplete run" if incomplete else "all cases PASS")
    if report["history"]:
        latest = report["history"][-1]
        count = latest["bad_unsound"]
        if count is not None:
            state = "danger" if count else ("success" if latest["bad_pass"] else "warning")
            return f"{count} unsound", state, f"History: {latest['label']} · bad passes: {latest['bad_pass']}"
    return "Unknown", "warning", "No soundness evidence supplied"


COLORS = ("#4f93ff", "#24b8a6", "#b18aff", "#edac4a", "#e17caa")


def bars(items, unit, maximum=None):
    items = [(str(label), value) for label, value in items if value is not None]
    if not items:
        return '<p class="muted">No comparable measurements.</p>'
    ceiling = maximum or max(value for _, value in items) or 1
    height = 35 * len(items) + 35
    output = [f'<svg class="bar-chart" viewBox="0 0 900 {height}" role="img" aria-label="{escape(unit)} comparison">']
    for index, (label, value) in enumerate(items):
        position = 24 + index * 35
        width = 430 * min(value / ceiling, 1)
        short = label if len(label) <= 43 else label[:40] + "…"
        output.append(f'<g><title>{escape(label)}: {escape(display(value, " " + unit))}</title>'
                      f'<text x="0" y="{position}">{escape(short)}</text>'
                      f'<rect x="350" y="{position - 15}" width="{width:.3f}" height="20" rx="4" fill="{COLORS[index % len(COLORS)]}"/>'
                      f'<text x="790" y="{position}">{escape(display(value))}</text></g>')
    output.append(f'<text x="350" y="{height - 2}">0</text><text x="650" y="{height - 2}">{escape(display(ceiling, " " + unit))}</text></svg>')
    return "".join(output)


def cdf(profiles):
    active = [profile for profile in profiles if profile["cases"]]
    if not active:
        return '<p class="muted">No latency samples.</p>'
    maximum = max(row["ms"] for profile in active for row in profile["cases"]) or 1
    scale = math.log1p(maximum)
    output = ['<svg viewBox="0 0 900 310" role="img" aria-label="Empirical latency CDF, logarithmic milliseconds">']
    for level in (0, 25, 50, 75, 100):
        vertical = 255 - level * 2.2
        output.append(f'<line class="grid-line" x1="60" x2="860" y1="{vertical}" y2="{vertical}"/>'
                      f'<text x="5" y="{vertical}">{level}%</text>')
    for index in range(5):
        value = math.expm1(scale * index / 4)
        output.append(f'<text x="{60 + index * 200}" y="280" text-anchor="middle">{display(value)}</text>')
    for index, profile in enumerate(active):
        path = ["M60,255"]
        values = sorted(row["ms"] for row in profile["cases"])
        for count, value in enumerate(values, 1):
            horizontal = 60 + math.log1p(value) / scale * 800
            path.append(f"H{horizontal:.3f}V{255 - 220 * count / len(values):.3f}")
        path.append("H860")
        output.append(f'<path d="{" ".join(path)}" fill="none" stroke="{COLORS[index % len(COLORS)]}" stroke-width="2"><title>{escape(profile["label"])}</title></path>')
    output.append('<text x="400" y="307">Latency · log(1 + ms)</text></svg><div class="legend">')
    output.extend(f'<span><i style="background:{COLORS[index % len(COLORS)]}"></i>{escape(profile["label"])}</span>' for index, profile in enumerate(active))
    output.append('</div>')
    return "".join(output)


def table(headers, values):
    return '<div class="scroll"><table><thead><tr>' + "".join(f'<th>{escape(header)}</th>' for header in headers) + '</tr></thead><tbody>' + "".join('<tr>' + "".join(f'<td>{escape(value)}</td>' for value in row) + '</tr>' for row in values) + '</tbody></table></div>'


def panel(title, content, wide=False):
    return f'<section class="panel{" wide" if wide else ""}"><h2>{escape(title)}</h2>{content}</section>'


STYLE = """
:root{color-scheme:dark;--bg:#0b1220;--card:#141f32;--text:#e5edf9;--muted:#a6b5cb;--line:#30415b;--accent:#77b2ff}
:root[data-theme=light]{color-scheme:light;--bg:#eff3f9;--card:#fff;--text:#16233a;--muted:#52647e;--line:#cad5e4;--accent:#205dba}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}
main{max-width:1460px;margin:auto;padding:32px}header{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:26px}
h1{font-size:clamp(23px,3vw,34px);line-height:1.2;margin:8px 0}h2{font-size:19px;margin:0 0 18px}h3{font-size:15px}
.eyebrow{letter-spacing:.16em;color:var(--accent);font-size:12px}.muted,.note{color:var(--muted)}.note{font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-bottom:20px}.kpi,.panel{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px;min-width:0}
.kpi strong{display:block;font-size:28px;margin:9px 0;overflow-wrap:anywhere}.kpi p{font-size:12px;margin:0;color:var(--muted)}
.success strong{color:#24b8a6}.danger strong{color:#ee6677}.warning strong{color:#d39b37}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.wide{grid-column:1/-1}
svg{display:block;width:100%;height:auto}svg text{fill:var(--text);font:12px system-ui,sans-serif}.grid-line{stroke:var(--line);stroke-width:1}.legend{display:flex;flex-wrap:wrap;gap:15px;font-size:12px}.legend i{display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:50%}
button,input,select{font:inherit;background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px 12px}button{cursor:pointer}button:focus-visible,input:focus-visible,select:focus-visible{outline:2px solid var(--accent)}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:16px}.controls label{display:flex;align-items:center;gap:6px}input{min-width:230px}
.scroll{overflow:auto;max-height:640px}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}th{position:sticky;top:0;background:var(--card);z-index:1}td:first-child{overflow-wrap:anywhere;min-width:150px}th button{border:0;padding:0;background:none;font-size:inherit}td.numeric{font-variant-numeric:tabular-nums}tr[data-failed=true]{background:rgba(238,102,119,.12)}
.heat td:not(:first-child){text-align:center;min-width:80px}.heat td:first-child{max-width:550px}.empty{padding:30px;text-align:center;color:var(--muted)}footer{margin-top:24px;color:var(--muted);font-size:12px}noscript{display:block;padding:15px;border:1px solid var(--line)}
@media(max-width:850px){main{padding:16px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.grid{grid-template-columns:1fr}.wide{grid-column:auto}header{align-items:flex-start}}@media(max-width:480px){.kpis{grid-template-columns:1fr}.controls{display:block}.controls label{margin-bottom:10px}}
"""


SCRIPT = """
(() => {
  'use strict';
  const profiles = JSON.parse(document.getElementById('dashboard-data').textContent);
  const wave = document.getElementById('wave');
  const status = document.getElementById('status');
  const search = document.getElementById('search');
  const body = document.getElementById('case-rows');
  let sortKey = 'ms', ascending = false;
  const render = () => {
    const profile = profiles[Number(wave.value)];
    const all = profile ? profile.cases : [];
    const query = search.value.toLowerCase();
    const selected = all.filter(row => row.path.toLowerCase().includes(query) && (!status.value || row.status === status.value));
    selected.sort((left, right) => {
      const first = left[sortKey], second = right[sortKey];
      if (first === null) return second === null ? 0 : 1;
      if (second === null) return -1;
      const result = typeof first === 'number' ? first - second : first.localeCompare(second);
      return (ascending ? 1 : -1) * result;
    });
    const fragment = document.createDocumentFragment();
    selected.forEach(row => {
      const line = document.createElement('tr');
      line.dataset.failed = String(!row.passed);
      [row.path, row.status, row.ms.toFixed(3), row.bytes, row.exit_code].forEach(value => {
        const cell = document.createElement('td');
        cell.textContent = value === null ? 'N/A' : String(value);
        line.appendChild(cell);
      });
      fragment.appendChild(line);
    });
    body.replaceChildren(fragment);
    document.getElementById('case-count').textContent = `${selected.length} / ${all.length} cases`;
  };
  [wave, status, search].forEach(control => control.addEventListener('input', render));
  document.querySelectorAll('[data-sort]').forEach(button => button.addEventListener('click', () => {
    ascending = sortKey === button.dataset.sort ? !ascending : true;
    sortKey = button.dataset.sort;
    document.querySelectorAll('[data-sort]').forEach(other => other.parentElement.removeAttribute('aria-sort'));
    button.parentElement.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    render();
  }));
  const theme = document.getElementById('theme');
  theme.addEventListener('click', () => {
    const light = document.documentElement.dataset.theme !== 'light';
    document.documentElement.dataset.theme = light ? 'light' : 'dark';
    theme.textContent = light ? 'Dark mode' : 'Light mode';
    theme.setAttribute('aria-pressed', String(light));
  });
  render();
})();
"""


def render(report, title):
    profiles, history = report["profiles"], report["history"]
    latest = profiles[-1] if profiles else None
    state, severity, evidence = soundness(report)
    latency = f"{display(latest['p50'])} / {display(latest['p90'])} ms" if latest else (
        f"{display(history[-1]['p50_ms'])} / {display(history[-1]['p90_ms'])} ms" if history else "N/A")
    olean, micro = report["olean"], report["micro"]
    cards = [("Soundness", state, evidence, severity),
             ("Arena P50 / P90", latency, latest["label"] if latest else (f"History: {history[-1]['label']}" if history else "Supply --profile for case latency"), ""),
             (".olean speedup", display(olean["speed"], "×") if olean else "N/A", "Σ leck wall / Σ ours wall · matched modules; all must pass", ""),
             (".kproof throughput", display(micro["kproof"], " MiB/s") if micro else "N/A", micro["sample"] if micro else "Supply --microbench", "")]
    output = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
              f'<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>',
              f'<header><div><div class="eyebrow">FAST LEAN KERNEL / ENGINEERING OBSERVATORY</div><h1>{escape(title)}</h1><p class="muted">Soundness, latency and throughput · one offline snapshot</p></div><button id="theme" type="button" aria-pressed="false">Light mode</button></header>',
              '<div class="kpis">']
    output.extend(f'<article class="kpi {kind}"><span>{escape(label)}</span><strong>{escape(value)}</strong><p>{escape(note)}</p></article>' for label, value, note, kind in cards)
    output.append('</div><div class="grid">')
    output.append(panel("Wave comparison · P50", bars([(profile["label"], profile["p50"]) for profile in profiles], "ms")))
    output.append(panel("Wave comparison · P90", bars([(profile["label"], profile["p90"]) for profile in profiles], "ms")))
    output.append(panel("Latency distribution", cdf(profiles) + '<p class="note">Empirical CDF of all recorded outcomes. Profile order follows --profile arguments; the last is the current wave.</p>'))
    slow = sorted(latest["cases"], key=lambda row: row["ms"], reverse=True)[:15] if latest else []
    output.append(panel("Top 15 slow cases", bars([(row["path"], row["ms"]) for row in slow], "ms")))
    history_content = bars([(row["label"], row["p90_ms"]) for row in history], "P90 ms")
    history_content += table(["Wave", "Timestamp", "Commit", "P50 ms", "P90 ms", "Unsound", "Bad passes", "Good passes"],
                             [[row["label"], row["timestamp"], row["commit"], display(row["p50_ms"]), display(row["p90_ms"]),
                               *["N/A" if row[key] is None else row[key] for key in ("bad_unsound", "bad_pass", "good_pass")]] for row in history])
    output.append(panel("Recorded history", history_content + '<p class="note">History preserves input order and provenance; it is not assumed to be the same run as a supplied profile.</p>', True))
    for perf in report["perfs"]:
        top = sorted(perf["values"].items(), key=lambda item: (-item[1], item[0]))[:15]
        output.append(panel(f"Hotspots · {perf['label']}", bars(top, "self %", 100)))
    if report["perfs"]:
        symbols = sorted({symbol for perf in report["perfs"] for symbol in perf["values"]},
                         key=lambda symbol: (-max(perf["values"].get(symbol, 0) for perf in report["perfs"]), symbol))[:20]
        heat = '<div class="scroll"><table class="heat"><thead><tr><th>Symbol / DSO</th>' + "".join(f'<th>{escape(perf["label"])}</th>' for perf in report["perfs"]) + '</tr></thead><tbody>'
        for symbol in symbols:
            heat += f'<tr><td>{escape(symbol)}</td>'
            for perf in report["perfs"]:
                value = perf["values"].get(symbol)
                alpha = 0 if value is None else 0.08 + 0.65 * value / 100
                heat += f'<td style="background:rgba(79,147,255,{alpha:.3f})">{display(value, "%")}</td>'
            heat += '</tr>'
        heat += '</tbody></table></div><p class="note">Top 20 symbols by maximum self %. N/A means absent from the captured top list, not zero CPU cost.</p>'
        output.append(panel("Cross-case hotspot matrix", heat, True))
    if micro:
        selected = []
        for family, measurement in [("kproof_parse_and_intern", "mb_per_s"), ("dag_from_arena_range", "speedup_vs_full"),
                                    ("session_cache_mt_scaling", "ops_per_s"), ("nat_fast_hotpath", "aggregate_mops_per_s"),
                                    ("ndjson_parse_and_check", "mb_per_s")]:
            candidates = [metric for metric in micro["metrics"] if metric["name"].startswith(family + " / ") and metric["name"].endswith(" / " + measurement)]
            if candidates:
                selected.append(candidates[0])
        microcards = '<div class="kpis">' + "".join(f'<article class="kpi"><span>{escape(metric["name"].split(" / ")[0])}</span><strong>{display(metric["value"], " " + metric["unit"])}</strong><p>{escape(metric["name"])}</p></article>' for metric in selected) + '</div>'
        output.append(panel("Microbench · .kproof / Delta DAG / SessionCache / nat_fast / NDJSON", microcards + table(["Measurement", "Value", "Unit"],
                            [[metric["name"], display(metric["value"]), metric["unit"]] for metric in micro["metrics"]]) + '<p class="note">The benchmark field mb_per_s is computed with 1024² bytes and is displayed as MiB/s. Microbenchmarks are not end-to-end speedups.</p>', True))
    if olean:
        content = '<h3>Wall-time speedup · leck / ours</h3>' + bars([(row["module"], row["speed"]) for row in olean["rows"]], "×")
        content += '<h3>Peak RSS ratio · ours / leck</h3>' + bars([(row["module"], row["memory"]) for row in olean["rows"]], "×")
        content += table(["Module", "Status", "Ours s", "Leck s", "Ours constants", "Leck constants"], [[row["module"], "PASS" if row["ok"] else "FAIL", display(row["ours"]["wall_s"]), display(row["leck"]["wall_s"]), row["ours"]["constants"], row["leck"]["constants"]] for row in olean["rows"]])
        content += f'<p class="note">Matched modules only. Failed checks have no ratios. Module declaration counts may differ; these are measured runs, not identical workloads. Unmatched ours: {escape(", ".join(olean["only_ours"]) or "none")}; leck: {escape(", ".join(olean["only_leck"]) or "none")}.</p>'
        output.append(panel(".olean.private vs leanchecker --fresh", content))
    leaderboard = report["leaderboard"]
    if leaderboard:
        content = bars([(row["checker"], row["rate"]) for row in leaderboard["rows"]], "win %", 100)
        content += table(["Checker", "Wins", "Eligible", "Win %", "Failed excluded", "Missing timing"], [[row["checker"], row["wins"], row["count"], display(row["rate"]), row["failed"], row["missing"]] for row in leaderboard["rows"]])
        content += f'<p class="note">{leaderboard["common"]} exact-path overlaps; {leaderboard["ours_only"]} profile-only and {leaderboard["ref_only"]} reference-only cases. Denominator: our PASS cases with a reference timing. Ties are not wins. Failed checks and missing readings are excluded and counted above. Cross-host reference comparisons do not establish an official rank.</p>'
        output.append(panel("Arena reference comparison", content))
    all_statuses = sorted({row["status"] for profile in profiles for row in profile["cases"]})
    controls = '<div class="controls"><label>Wave <select id="wave">' + "".join(f'<option value="{index}"{" selected" if index == len(profiles) - 1 else ""}>{escape(profile["label"])}</option>' for index, profile in enumerate(profiles)) + '</select></label>'
    controls += '<label>Status <select id="status"><option value="">All statuses</option>' + "".join(f'<option value="{escape(status)}">{escape(status)}</option>' for status in all_statuses) + '</select></label><label>Search <input id="search" type="search" placeholder="Filter by case path"></label><span id="case-count" role="status"></span></div>'
    controls += '<div class="scroll"><table><thead><tr>' + "".join(f'<th><button type="button" data-sort="{key}">{label} ↕</button></th>' for key, label in [("path", "Case"), ("status", "Status"), ("ms", "Latency ms"), ("bytes", "Bytes"), ("exit_code", "Exit code")]) + '</tr></thead><tbody id="case-rows">'
    for row in slow if not latest else sorted(latest["cases"], key=lambda row: row["ms"], reverse=True):
        controls += f'<tr data-failed="{str(not row["passed"]).lower()}">' + "".join(f'<td>{escape("N/A" if value is None else value)}</td>' for value in [row["path"], row["status"], display(row["ms"]), row["bytes"], row["exit_code"]]) + '</tr>'
    controls += '</tbody></table></div><p class="note">Red rows are not PASS or contradict their supplied exit code (good expects 0; bad expects 1). Missing exit codes retain the recorded status.</p><noscript>JavaScript is disabled. The latest profile table and all charts remain available; enable JavaScript for filtering, sorting and theme switching.</noscript>'
    output.append(panel("Case explorer", controls, True))
    output.append('</div><footer>Inputs: ' + escape(" · ".join(report["sources"])) + '</footer></main>')
    output.append(f'<script id="dashboard-data" type="application/json">{safe_json(profiles)}</script><script>{SCRIPT}</script></body></html>')
    return "".join(output)


def load_report(args):
    sources = []

    def read(path):
        sources.append(str(Path(path).resolve()))
        return read_json(path)

    def labeled(values, loader):
        result, seen = [], set()
        for value in values:
            label, separator, path = value.partition("=")
            require(separator and label.strip() and path.strip(), "expected LABEL=FILE")
            require(label not in seen, f"duplicate label: {label}")
            seen.add(label)
            result.append(loader(label, read(path)))
        return result

    history = history_report(args.history)
    sources.append(str(Path(args.history).resolve()))
    profiles = labeled(args.profile, profile_report)
    perfs = labeled(args.perf, perf_report)
    require(bool(args.olean_ours) == bool(args.olean_leck), "--olean-ours and --olean-leck must be supplied together")
    olean = olean_report(read(args.olean_ours), read(args.olean_leck)) if args.olean_ours else None
    micro = micro_report(read(args.microbench)) if args.microbench else None
    require(not args.leaderboard_ref or profiles, "--leaderboard-ref requires --profile")
    leaderboard = leaderboard_report(profiles[-1], read(args.leaderboard_ref)) if args.leaderboard_ref else None
    return dict(history=history, profiles=profiles, perfs=perfs, olean=olean, micro=micro,
                leaderboard=leaderboard, sources=sources)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", default="bench_data/history.jsonl", help="JSONL history (input order retained)")
    parser.add_argument("--profile", action="append", default=[], metavar="LABEL=FILE", help="repeat in wave order; last is current")
    parser.add_argument("--perf", action="append", default=[], metavar="LABEL=FILE", help="repeat for captured perf summaries")
    parser.add_argument("--microbench")
    parser.add_argument("--olean-ours")
    parser.add_argument("--olean-leck")
    parser.add_argument("--leaderboard-ref")
    parser.add_argument("-o", "--out", default="flk_dashboard.html")
    parser.add_argument("--title", default="sieve Performance & Soundness Flywheel")
    parser.add_argument("--self-test", action="store_true", help="run stdlib-only end-to-end regression tests")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    try:
        report = load_report(args)
        output = Path(args.out).resolve()
        require(str(output) not in report["sources"], "output would overwrite an input file")
        require(not output.exists() or not any(output.samefile(source) for source in report["sources"]),
                "output aliases an input file")
        document = render(report, args.title)
        output.write_text(document, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as error:
        parser.error(f"cannot render dashboard: {error}")
    print(f"Dashboard written to {output} ({len(document.encode('utf-8')):,} bytes)")
    return 0


def self_test():
    class AuditHTML(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.stack = []
            self.ids = set()
            self.counts = Counter()
            self.json_text = []
            self.in_data = False

        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            self.counts[tag] += 1
            identifier = attributes.get("id")
            if identifier:
                assert identifier not in self.ids, identifier
                self.ids.add(identifier)
            assert not any(key.lower().startswith("on") for key in attributes), attributes
            assert "src" not in attributes and "href" not in attributes, attributes
            assert tag not in {"iframe", "object", "embed", "link", "img"}, tag
            if tag not in {"meta", "input", "br", "hr"}:
                self.stack.append(tag)
            self.in_data = tag == "script" and identifier == "dashboard-data"

        def handle_endtag(self, tag):
            assert self.stack and self.stack.pop() == tag, tag
            if tag == "script":
                self.in_data = False

        def handle_data(self, data):
            if self.in_data:
                self.json_text.append(data)

    def invoke(arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(arguments)
            except SystemExit as error:
                return error.code

    def raises(action):
        try:
            action()
        except (ValueError, KeyError, TypeError, OverflowError):
            return
        raise AssertionError("invalid data was accepted")

    attack = '</script><script>alert("x")</script>&\u2028'
    profile = {"cases": [
        {"path": "good/win.ndjson", "status": "PASS", "seconds": .1, "bytes": 100, "exit_code": 0},
        {"path": "bad/tie.ndjson", "status": "PASS", "seconds": .2, "bytes": 10, "exit_code": 1},
        {"path": "good/timeout.ndjson", "status": "TIMEOUT", "seconds": 1, "exit_code": None},
        {"path": "good/null.ndjson", "status": "PASS", "seconds": 0, "exit_code": 0},
        {"path": "good/missing.ndjson", "status": "PASS", "seconds": .2},
        {"path": "bad/unsound.ndjson", "status": "UNSOUND_FALSE_ACCEPT", "seconds": .01, "exit_code": 0},
        {"path": attack, "status": "PASS", "seconds": .5}],
        "latency_s": {"p50": .2, "p90": 1}, "total_tests": 7}
    reference = {"checkers": ["official", "missing"], "cases": {
        "good/win.ndjson": {"official": .2}, "bad/tie.ndjson": {"official": .2},
        "good/timeout.ndjson": {"official": 3}, "good/null.ndjson": {"official": None},
        "good/missing.ndjson": {}, "unmatched": {"official": 1}}}
    normalized = profile_report(attack, profile)
    assert normalized["p50"] == 200 and normalized["cases"][0]["ms"] == 100
    leaderboard = leaderboard_report(normalized, reference)
    official = leaderboard["rows"][0]
    assert (official["wins"], official["count"], official["rate"], official["failed"], official["missing"]) == (1, 2, 50, 1, 2)
    assert leaderboard["rows"][1]["rate"] is None
    assert (leaderboard["common"], leaderboard["ours_only"], leaderboard["ref_only"]) == (5, 2, 1)
    tied = profile_report("tie", {"cases": [{"path": "good/tie", "status": "PASS", "seconds": .00071}]})
    tied_ref = {"checkers": ["ref"], "cases": {"good/tie": {"ref": .00071}}}
    assert leaderboard_report(tied, tied_ref)["rows"][0]["wins"] == 0
    assert soundness(dict(profiles=[normalized], history=[]))[:2] == ("1 unsound", "danger")
    good_only = profile_report("good", {"cases": [profile["cases"][0]]})
    assert soundness(dict(profiles=[good_only], history=[]))[0] == "Unknown"
    incomplete = profile_report("partial", {"cases": profile["cases"][1:3]})
    assert soundness(dict(profiles=[incomplete], history=[]))[:2] == ("0 unsound", "warning")
    complete = profile_report("complete", {"cases": profile["cases"][:2]})
    assert soundness(dict(profiles=[complete], history=[]))[:2] == ("0 unsound", "success")
    assert soundness(dict(profiles=[], history=[]))[0] == "Unknown"
    contradiction = dict(profile["cases"][1], exit_code=0)
    assert soundness(dict(profiles=[profile_report("contradiction", {"cases": [contradiction]})], history=[]))[1] == "danger"
    for code in (2, 7, -9):
        contradictory = profile_report("contradiction", {"cases": [dict(profile["cases"][1], exit_code=code)]})
        assert soundness(dict(profiles=[contradictory], history=[]))[1] == "warning"
        assert not contradictory["cases"][0]["passed"]
        assert leaderboard_report(contradictory, reference)["rows"][0]["count"] == 0
    wrong_good = profile_report("contradiction", {"cases": [dict(profile["cases"][0], exit_code=1), profile["cases"][1]]})
    assert soundness(dict(profiles=[wrong_good], history=[]))[1] == "warning"
    for value in (True, -1, float("nan"), float("inf"), "1"):
        raises(lambda: number(value))
    raises(lambda: profile_report("bad", dict(profile, total_tests=8)))
    raises(lambda: profile_report("bad", dict(profile, status_counts={"PASS": 7})))
    raises(lambda: profile_report("bad", {"cases": profile["cases"] * 2}))
    assert ratio(1, 0) is None and ratio(1e308, 1e-308) is None
    assert ratio(2, float("inf")) is None
    assert "<" not in safe_json(attack) and json.loads(safe_json(attack)) == attack
    ours = {"runs": [{"module": attack, "ok": True, "wall_s": 1, "peak_rss_mib": 50, "constants": 100}]}
    leck = {"runs": [{"module": attack, "ok": True, "wall_s": 2, "peak_rss_mib": 100, "constants": 90}]}
    compared = olean_report(ours, leck)
    assert compared["speed"] == 2 and compared["rows"][0]["memory"] == .5
    failed = {"module": "Failed", "ok": False, "wall_s": None, "peak_rss_mib": None, "constants": 0}
    partial = olean_report({"runs": ours["runs"] + [failed]}, {"runs": leck["runs"] + [failed]})
    assert partial["speed"] is None and partial["rows"][0]["speed"] == 2
    assert all(row["speed"] is None for row in olean_report({"runs": [failed]}, {"runs": [failed]})["rows"])
    assert olean_report(ours, {"runs": [failed]})["only_ours"] == [attack]
    raises(lambda: olean_report({"runs": ours["runs"] * 2}, leck))
    raises(lambda: olean_report({"runs": [dict(ours["runs"][0], wall_s=0)]}, leck))
    raises(lambda: olean_report({"runs": [dict(ours["runs"][0], peak_rss_mib=0)]}, leck))
    huge = {"runs": [dict(ours["runs"][0], module=str(index), wall_s=1e308) for index in range(2)]}
    small = {"runs": [dict(leck["runs"][0], module=str(index)) for index in range(2)]}
    assert olean_report(huge, small)["speed"] is None
    perf = {"top": [{"symbol": attack, "dso": "test", "self_pct": 25}]}
    micro = {"benchmarks": {
        "kproof_parse_and_intern": {"synthetic": {"mb_per_s": 80, "p50_ms": 1}},
        "dag_from_arena_range": {"speedup_vs_full": 10},
        "session_cache_mt_scaling": {"mixed_scaling": [{"threads": 1, "ops_per_s": 100}]},
        "nat_fast_hotpath": {"aggregate_mops_per_s": 20},
        "ndjson_parse_and_check": {"parse_only": {"mb_per_s": 180}}}}
    assert micro_report(micro)["kproof"] == 80
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()

        def save(name, value):
            path = (root / name).resolve()
            path.write_text(json.dumps(value), encoding="utf-8")
            return str(path)

        history = save("history.jsonl", {"label": attack, "arena_238": {"bad_unsound": 0, "bad_pass": 1}})
        profile_path = save("profile.json", profile)
        perf_path = save("perf.json", perf)
        output = (root / "dashboard.html").resolve()
        args = ["--history", history, "--profile", f"{attack}={profile_path}",
                "--profile", f"Current={profile_path}", "--perf", f"{attack}={perf_path}",
                "--perf", f"Other={save('empty-perf.json', {'top': []})}",
                "--microbench", save("micro.json", micro), "--olean-ours", save("ours.json", ours),
                "--olean-leck", save("leck.json", leck), "--leaderboard-ref", save("ref.json", reference),
                "--title", attack, "--out", str(output)]
        assert invoke(args) == 0
        document = output.read_text(encoding="utf-8")
        audit = AuditHTML()
        audit.feed(document)
        audit.close()
        assert not audit.stack
        assert audit.counts["html"] == 1 and audit.counts["script"] == 2 and audit.counts["svg"] >= 7
        assert audit.counts["tbody"] >= 5
        assert attack not in document and escape(attack) in document
        assert "http://" not in document and "https://" not in document
        assert json.loads("".join(audit.json_text))[0]["label"] == attack
        assert "1 unsound" in document and "50.00" in document
        assert all(identifier in audit.ids for identifier in ("wave", "status", "search", "case-rows", "theme"))
        assert invoke(["--history", history, "--out", str(output)]) == 0
        assert "0 unsound" in output.read_text(encoding="utf-8")
        assert invoke(["--history", history, "--out", history]) == 2
        alias = (root / "alias.html").resolve()
        alias.hardlink_to(history)
        original = Path(history).resolve().read_bytes()
        assert invoke(["--history", history, "--out", str(alias)]) == 2
        assert Path(history).resolve().read_bytes() == original
        assert invoke(["--history", str(root / "missing.jsonl"), "--out", str(output)]) == 2
        assert invoke(["--history", history, "--profile", "missing-separator", "--out", str(output)]) == 2
        assert invoke(["--history", history, "--profile", f"x={profile_path}", "--profile", f"x={profile_path}"]) == 2
        assert invoke(["--history", history, "--olean-ours", str(root / "ours.json")]) == 2
        assert invoke(["--history", history, "--leaderboard-ref", str(root / "ref.json")]) == 2
        for invalid in (None, [], {}, {"cases": "wrong"}, {"cases": [{"path": "x", "status": "PASS", "seconds": True}]}, {"cases": [], "latency_s": {"p50": float("nan")}}):
            bad_path = save("bad.json", invalid)
            assert invoke(["--history", history, "--profile", f"bad={bad_path}", "--out", str(output)]) == 2
        bad_path = (root / "bad.json").resolve()
        bad_path.write_text("{", encoding="utf-8")
        assert invoke(["--history", history, "--profile", f"bad={bad_path}"]) == 2
        empty_history = (root / "empty.jsonl").resolve()
        empty_history.write_text("", encoding="utf-8")
        assert invoke(["--history", str(empty_history), "--out", str(output)]) == 0
        assert "Unknown" in output.read_text(encoding="utf-8")
    print("self-test passed: metrics, coverage, failure states, HTML structure, XSS, offline assets, and CLI exit codes")


if __name__ == "__main__":
    sys.exit(main())
