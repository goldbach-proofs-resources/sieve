#!/usr/bin/env python3
"""Benchmark --serve-kproof daemon latency, throughput, and RSS drift."""

from __future__ import annotations

import argparse, contextlib, io, json, math, queue, subprocess, sys, tempfile, threading, time
from pathlib import Path
from typing import Any


def read_rss_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024.0, 3)
    except (OSError, ValueError, IndexError):
        pass
    return None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return round(s[min(len(s) - 1, max(0, math.ceil(len(s) * pct / 100.0) - 1))], 3)


def collect_kproofs(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            files.append(p.resolve())
        elif p.is_dir():
            found = sorted(x.resolve() for x in p.rglob("*.kproof") if x.is_file())
            if not found:
                raise FileNotFoundError(f"no *.kproof files in directory: {raw}")
            files.extend(found)
        else:
            raise FileNotFoundError(f"kproof path not found: {raw}")
    return files


class LineClient:
    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self._q: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._q.put(line)
        finally:
            self._q.put(None)

    def request(self, payload: dict[str, Any], timeout: float) -> tuple[dict[str, Any], float]:
        assert self.proc.stdin is not None
        t0 = time.perf_counter()
        self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        try:
            raw = self._q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError(f"timeout waiting for {payload.get('cmd')}") from exc
        if raw is None:
            raise RuntimeError("daemon closed stdout unexpectedly")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("daemon response is not a JSON object")
        return obj, round((time.perf_counter() - t0) * 1000.0, 3)


def build_cmd(args: argparse.Namespace) -> list[str]:
    bin_path = Path(args.bin).resolve()
    if not bin_path.is_file():
        raise FileNotFoundError(f"binary not found: {args.bin}")
    cmd = ([sys.executable, str(bin_path)] if bin_path.suffix == ".py" else [str(bin_path)]) + ["--serve-kproof", "-j", str(args.threads)]
    for flag, items in (("--olean", args.olean), ("--lean-path", args.lean_path)):
        for it in items:
            cmd.extend([flag, it])
    if args.allowed_axioms:
        cmd.extend(["--allowed-axioms", args.allowed_axioms])
    return cmd


def render_markdown(rep: dict[str, Any]) -> str:
    s = rep["summary"]
    return "\n".join([
        "# KProof Daemon Benchmark", "", "| Metric | Value |", "| --- | --- |",
        f"| Requests | {s['total']} (accepted={s['accepted']}, rejected={s['rejected']}, declined={s['declined']}, error={s['errors']}, timeout={s['timeouts']}) |",
        f"| Ready (ms) | {s['ready_ms']} |",
        f"| p50 / p90 / p99 / max (ms) | {s['p50_ms']} / {s['p90_ms']} / {s['p99_ms']} / {s['max_ms']} |",
        f"| Throughput (req/s) | {s['throughput_rps']} |",
        f"| RSS start / end / drift (MiB) | {s['rss_start_mib']} / {s['rss_end_mib']} / {s['rss_drift_mib']} |",
        f"| Gate | {'PASS' if rep['gate_pass'] else 'FAIL'} ({', '.join(rep['gate_failures']) or 'ok'}) |",
    ]) + "\n"


def run_benchmark(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if args.repeat < 1 or args.threads < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("repeat/threads must be >= 1 and timeout > 0")
    for name, val in (("--max-p50-ms", args.max_p50_ms), ("--max-rss-drift-mib", args.max_rss_drift_mib)):
        if val is not None and (not math.isfinite(val) or val < 0):
            raise ValueError(f"{name} must be a finite non-negative number")
    kproofs, cmd, t_start = collect_kproofs(args.kproof), build_cmd(args), time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", shell=False,
    )
    client, results, stats_resp, timeouts = LineClient(proc), [], {}, 0
    try:
        ping, _ = client.request({"cmd": "ping", "id": "ready"}, args.timeout)
        if not ping.get("ok") or ping.get("cmd") != "ping":
            raise ValueError(f"bad ping response: {ping}")
        ready_ms, rss_start, idx, t_bench = round((time.perf_counter() - t_start) * 1000.0, 3), read_rss_mib(proc.pid), 0, time.perf_counter()
        for _ in range(args.repeat):
            for kp in kproofs:
                idx += 1; req_id = f"req-{idx}"
                try:
                    resp, client_ms = client.request({"cmd": "check", "id": req_id, "kproof": str(kp)}, args.timeout)
                    if resp.get("id") != req_id:
                        raise ValueError(f"response id mismatch: expected {req_id!r}, got {resp.get('id')!r}")
                    results.append({"id": req_id, "kproof": str(kp), "client_ms": client_ms, "elapsed_ms": resp.get("elapsed_ms"), "parse_ms": resp.get("parse_ms"), "outcome": resp.get("outcome", "error"), "exit_code": resp.get("exit_code"), "decls": resp.get("decls"), "used_axioms": resp.get("used_axioms", [])})
                except TimeoutError:
                    timeouts += 1; results.append({"id": req_id, "kproof": str(kp), "client_ms": None, "outcome": "TIMEOUT"}); break
            if timeouts: break
        bench_sec, rss_end = max(time.perf_counter() - t_bench, 1e-9), read_rss_mib(proc.pid)
        if timeouts == 0:
            stats_resp, _ = client.request({"cmd": "stats", "id": "stats"}, args.timeout)
            client.request({"cmd": "shutdown", "id": "bye"}, args.timeout)
            proc.wait(timeout=args.timeout)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=2.0)
    lat = [r["client_ms"] for r in results if isinstance(r.get("client_ms"), (int, float))]
    counts = {k: sum(1 for r in results if r.get("outcome") == k) for k in ("accepted", "rejected", "declined", "error")}
    rss_drift = round(rss_end - rss_start, 3) if (rss_start is not None and rss_end is not None) else None
    p50 = percentile(lat, 50)
    failures = [x for x in (
        f"timeouts={timeouts}" if timeouts else "", f"errors={counts['error']}" if counts["error"] else "",
        "strict_non_accepted" if (args.strict and counts["accepted"] != len(results)) else "",
        f"p50_ms={p50}>{args.max_p50_ms}" if (args.max_p50_ms is not None and p50 > args.max_p50_ms) else "",
        f"rss_drift_mib={rss_drift}>{args.max_rss_drift_mib}" if (args.max_rss_drift_mib is not None and rss_drift is not None and rss_drift > args.max_rss_drift_mib) else "",
    ) if x]
    report = {
        "summary": {"total": len(results), "accepted": counts["accepted"], "rejected": counts["rejected"], "declined": counts["declined"], "errors": counts["error"], "timeouts": timeouts, "ready_ms": ready_ms, "p50_ms": p50, "p90_ms": percentile(lat, 90), "p99_ms": percentile(lat, 99), "max_ms": round(max(lat), 3) if lat else 0.0, "throughput_rps": round(len(results) / bench_sec, 2), "rss_start_mib": rss_start, "rss_end_mib": rss_end, "rss_drift_mib": rss_drift},
        "daemon_stats": stats_resp, "gate_pass": not failures, "gate_failures": failures, "results": results,
    }
    return (0 if not failures else 1), report


def self_test() -> int:
    mock_code = (
        "import json, sys\nn = acc = err = 0\nfor line in sys.stdin:\n"
        "    req = json.loads(line); cmd = req.get('cmd'); rid = req.get('id'); n += 1\n"
        "    if cmd == 'ping': resp = {'ok': True, 'cmd': 'ping', 'id': rid}\n"
        "    elif cmd == 'check':\n"
        "        bad = 'err' in req.get('kproof', ''); err += int(bad); acc += int(not bad)\n"
        "        resp = {'ok': not bad, 'outcome': 'error' if bad else 'accepted', 'exit_code': 2 if bad else 0, 'decls': 1, 'elapsed_ms': 2, 'parse_ms': 1, 'used_axioms': [], 'id': rid}\n"
        "    elif cmd == 'stats': resp = {'ok': True, 'cmd': 'stats', 'requests': n, 'accepted': acc, 'errors': err, 'id': rid}\n"
        "    elif cmd == 'shutdown': print(json.dumps({'ok': True, 'cmd': 'shutdown', 'id': rid}), flush=True); break\n"
        "    else: resp = {'ok': False, 'outcome': 'error', 'id': rid}\n    print(json.dumps(resp), flush=True)\n"
    )
    def run(*argv: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(list(argv))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mock, kp1, kp2, err_kp = root / "mock_daemon.py", root / "a.kproof", root / "b.kproof", root / "err.kproof"
        mock.write_text(mock_code, encoding="utf-8")
        kp1.write_text("{}", encoding="utf-8"); kp2.write_text("{}", encoding="utf-8")
        out_json, out_md = root / "out.json", root / "out.md"
        assert run("--bin", str(mock), "--kproof", str(root), "--repeat", "2", "--strict", "--json", "-o", str(out_json)) == 0
        assert json.loads(out_json.read_text(encoding="utf-8"))["summary"]["accepted"] == 4
        assert run("--bin", str(mock), "--kproof", str(kp1), "-o", str(out_md)) == 0
        assert "# KProof Daemon Benchmark" in out_md.read_text(encoding="utf-8")
        assert run("--bin", str(mock), "--kproof", str(kp1), "--max-p50-ms", "0.0") == 1
        err_kp.write_text("{}", encoding="utf-8")
        assert run("--bin", str(mock), "--kproof", str(err_kp)) == 1
        assert run("--bin", str(mock), "--kproof", str(root / "missing.kproof")) == 2
        assert run("--bin", str(mock), "--kproof", str(kp1), "--repeat", "0") == 2
    print("bench_kproof_daemon self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Benchmark --serve-kproof daemon latency and RSS drift.")
    for name, kw in (
        ("--bin", {"help": "Path to sieve binary or mock script"}), ("--kproof", {"action": "append", "default": [], "help": ".kproof file/dir"}),
        ("--olean", {"action": "append", "default": [], "help": "Pass-through --olean"}), ("--lean-path", {"action": "append", "default": [], "help": "Pass-through --lean-path"}),
        ("--allowed-axioms", {"default": None, "help": "Pass-through --allowed-axioms"}), ("--repeat", {"type": int, "default": 1, "help": "Repeat rounds"}),
        ("--threads", {"type": int, "default": 4, "help": "Pass-through -j N"}), ("--timeout", {"type": float, "default": 60.0, "help": "Timeout (sec)"}),
        ("--max-p50-ms", {"type": float, "default": None, "help": "Max p50 gate (ms)"}), ("--max-rss-drift-mib", {"type": float, "default": None, "help": "Max RSS drift (MiB)"}),
        ("--strict", {"action": "store_true", "help": "Require all accepted"}), ("--json", {"action": "store_true", "help": "JSON output"}),
        ("-o", {"dest": "output", "default": None, "help": "Output file"}), ("--self-test", {"action": "store_true", "help": "Run offline self-test"}),
    ):
        p.add_argument(name, **kw)
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.bin or not args.kproof:
        print("error: --bin and --kproof are required", file=sys.stderr); return 2
    try:
        code, report = run_benchmark(args)
    except (FileNotFoundError, ValueError, RuntimeError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr); return 2
    text = (json.dumps(report, indent=2) + "\n") if args.json else render_markdown(report)
    Path(args.output).write_text(text, encoding="utf-8") if args.output else sys.stdout.write(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
