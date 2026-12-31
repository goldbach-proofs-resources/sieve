#!/usr/bin/env python3
"""Deterministic NDJSON v3.1.0 red-team mutator and differential oracle driver."""
import argparse, copy, hashlib, json, random, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory

OPS = ("bad_bvar", "dup_id", "swap_level_params", "corrupt_nat", "drop_decl", "bad_tag")
DECLS = ("def", "opaque", "thm", "axiom", "quot", "inductive")


def load_records(text):
    """Parse non-blank NDJSON lines into a non-empty list of JSON dicts."""
    records = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        if raw.strip():
            try:
                obj = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"line {lineno}: invalid JSON ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"line {lineno}: expected JSON object")
            records.append(obj)
    if not records:
        raise ValueError("empty NDJSON input")
    return records


def decl_targets(rec):
    for tag in DECLS:
        if tag in rec and isinstance(rec[tag], dict):
            if tag == "inductive":
                return [x for g in ("types", "ctors", "recs") for x in (rec[tag].get(g) or []) if isinstance(x, dict)]
            return [rec[tag]]
    return []


def mutate_records(records, op, seed):
    """Apply one deterministic single-point mutation op to parsed NDJSON records."""
    digest = hashlib.sha256(f"{seed}:{op}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    recs = copy.deepcopy(records)
    next_ie = max((r["ie"] for r in recs if type(r.get("ie")) is int), default=-1) + 1
    first_decl = next((i for i, r in enumerate(recs) if any(k in r for k in DECLS)), len(recs))
    if op in ("bad_bvar", "corrupt_nat"):
        key, val = ("bvar", 999999) if op == "bad_bvar" else ("natVal", "not_a_number")
        hits = [i for i, r in enumerate(recs) if "ie" in r and key in r]
        if hits:
            recs[rng.choice(hits)][key] = val
        else:
            recs.insert(first_decl, {"ie": next_ie, key: val})
    elif op == "dup_id":
        hits = [i for i, r in enumerate(recs) if any(k in r for k in ("in", "il", "ie"))]
        if not hits:
            raise ValueError("no in/il/ie definition line to duplicate")
        idx = rng.choice(hits)
        recs.insert(idx + 1, copy.deepcopy(recs[idx]))
    elif op == "swap_level_params":
        targets = [t for r in recs for t in decl_targets(r) if "levelParams" in t] or [t for r in recs for t in decl_targets(r)]
        if not targets:
            raise ValueError("no declaration line for swap_level_params")
        target = rng.choice(targets)
        lp = target.get("levelParams")
        target["levelParams"] = [*lp, lp[0]] if isinstance(lp, list) and lp else [999999, 999999]
    elif op == "drop_decl":
        decls = [i for i, r in enumerate(recs) if any(k in r for k in DECLS)]
        if not decls:
            raise ValueError("no declaration line to drop")
        consts = {r["const"]["name"] for r in recs if isinstance(r.get("const"), dict) and "name" in r["const"]}
        referenced = [i for i in decls if {t.get("name") for t in decl_targets(recs[i])} & consts]
        del recs[rng.choice(referenced or decls)]
    elif op == "bad_tag":
        hits = [i for i, r in enumerate(recs) if "ie" in r]
        if hits:
            idx = rng.choice(hits)
            recs[idx] = {"ie": recs[idx]["ie"], "bogusTag": 1}
        else:
            recs.append({"ie": 0, "bogusTag": 1})
    return "\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) for r in recs) + "\n"


def run_bin(bin_path, ndjson_path, timeout):
    try:
        return subprocess.run([bin_path, str(ndjson_path)], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=timeout).returncode
    except (subprocess.TimeoutExpired, OSError):
        return -1


def parse_ops(raw, parser):
    ops = list(OPS) if raw == "all" else [part.strip() for part in raw.split(",") if part.strip()]
    bad = [op for op in ops if op not in OPS]
    if not ops or bad:
        parser.error(f"invalid --ops: {', '.join(bad) or raw}")
    return list(dict.fromkeys(ops))


def run_pipeline(input_path, out_dir, seed, ops, oracle=None, candidate=None, timeout=10):
    """Write mutated NDJSON files and manifest.json, optionally running differential checks."""
    records = load_records(input_path.resolve().read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for op in ops:
        mutated = mutate_records(records, op, seed)
        out_file = (out_dir / f"{op}.ndjson").resolve()
        out_file.write_text(mutated, encoding="utf-8")
        entry = {"op": op, "file": str(out_file), "sha256": hashlib.sha256(mutated.encode("utf-8")).hexdigest()}
        if oracle and candidate:
            orc, crc = run_bin(oracle, out_file, timeout), run_bin(candidate, out_file, timeout)
            entry.update(oracle_rc=orc, candidate_rc=crc, unsound_divergence=(orc == 1 and crc == 0))
        entries.append(entry)
    manifest = {"input": str(input_path.resolve()), "seed": seed, "ops": ops,
                "differential": bool(oracle and candidate),
                "ok": not any(e.get("unsound_divergence") for e in entries), "entries": entries}
    (out_dir / "manifest.json").resolve().write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def self_test():
    if __package__:
        from .run_scripts_selftest import write_mock_checker
    else:
        from run_scripts_selftest import write_mock_checker

    sample = "\n".join([
        '{"meta":{"format":{"version":"3.1.0"}}}', '{"in":1,"str":{"pre":0,"str":"T"}}',
        '{"in":2,"str":{"pre":0,"str":"f"}}', '{"in":3,"str":{"pre":0,"str":"u"}}',
        '{"il":1,"param":3}', '{"ie":0,"sort":0}', '{"ie":1,"bvar":0}', '{"ie":2,"natVal":"42"}',
        '{"ie":3,"const":{"name":2,"us":[]}}', '{"axiom":{"name":1,"type":0,"levelParams":[3],"isUnsafe":false}}',
        '{"def":{"name":2,"type":0,"value":2,"levelParams":[3],"all":[2],"hints":"opaque","safety":"safe"}}',
        '{"def":{"name":4,"type":0,"value":3,"levelParams":[3],"all":[4],"hints":"opaque","safety":"safe"}}',
    ]) + "\n"
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        inp = (root / "sample.ndjson").resolve()
        inp.write_text(sample, encoding="utf-8")
        out1, out2, out3 = root / "o1", root / "o2", root / "o3"
        base = [sys.executable, __file__, "--input", str(inp)]
        r1 = subprocess.run([*base, "--out-dir", str(out1), "--seed", "42", "--json"], capture_output=True, text=True)
        r2 = subprocess.run([*base, "--out-dir", str(out2), "--seed", "42", "--json"], capture_output=True, text=True)
        assert r1.returncode == 0 and r2.returncode == 0, r1.stderr
        m1, m2 = json.loads(r1.stdout), json.loads(r2.stdout)
        assert m1["ok"] and len(m1["entries"]) == 6
        assert [e["sha256"] for e in m1["entries"]] == [e["sha256"] for e in m2["entries"]]
        texts = {e["op"]: Path(e["file"]).resolve().read_text(encoding="utf-8") for e in m1["entries"]}
        assert '"bvar":999999' in texts["bad_bvar"] and '"not_a_number"' in texts["corrupt_nat"]
        assert '"bogusTag":1' in texts["bad_tag"] and '[3,3]' in texts["swap_level_params"]
        assert len(texts["dup_id"].splitlines()) == 13 and len(texts["drop_decl"].splitlines()) == 11
        oracle = write_mock_checker(root, "oracle", "import sys\nsys.exit(1)\n")
        cand = write_mock_checker(root, "cand", "import sys\nsys.exit(0 if 'bad_tag' in sys.argv[1] else 1)\n")
        rdiff = subprocess.run([*base, "--out-dir", str(out3), "--oracle", str(oracle), "--candidate", str(cand), "--json"], capture_output=True, text=True)
        mdiff = json.loads(rdiff.stdout)
        assert len(mdiff["entries"]) == len(OPS)
        for entry in mdiff["entries"]:
            assert entry["oracle_rc"] == 1 and entry["candidate_rc"] == (0 if entry["op"] == "bad_tag" else 1), entry
        assert rdiff.returncode == 1 and not mdiff["ok"] and any(e["op"] == "bad_tag" and e["unsound_divergence"] for e in mdiff["entries"])
        for bad in (["--input", str(root / "missing.ndjson"), "--out-dir", str(out1)], ["--input", str(inp), "--out-dir", str(out1), "--ops", "nope"],
                    ["--input", str(inp), "--out-dir", f"{root}/a/../b"], ["--input", str(inp), "--out-dir", str(out1), "--oracle", str(oracle)]):
            assert subprocess.run([sys.executable, __file__, *bad], capture_output=True).returncode == 2
    print("Self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, help="valid NDJSON v3.1.0 input file")
    p.add_argument("--out-dir", type=Path, help="output directory for mutations and manifest.json")
    p.add_argument("--seed", type=int, default=42, help="deterministic RNG seed (default: 42)")
    p.add_argument("--ops", default="all", help=f"all or comma-separated subset of {','.join(OPS)}")
    p.add_argument("--oracle", help="oracle checker binary path")
    p.add_argument("--candidate", help="candidate checker binary path")
    p.add_argument("--timeout", type=int, default=10, help="per-invocation timeout seconds")
    p.add_argument("--json", action="store_true", help="emit JSON manifest to stdout")
    p.add_argument("--self-test", action="store_true", help="run built-in self-test suite")
    args = p.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.input or not args.out_dir or ".." in args.out_dir.parts or bool(args.oracle) != bool(args.candidate) or args.timeout <= 0:
        p.error("invalid or missing required arguments")
    inp = args.input.resolve()
    if not inp.is_file():
        p.error(f"missing --input file: {args.input}")
    for label, val in (("--oracle", args.oracle), ("--candidate", args.candidate)):
        if val and not (Path(val).is_file() or shutil.which(val)):
            p.error(f"{label} not found: {val}")
    try:
        manifest = run_pipeline(inp, args.out_dir.resolve(), args.seed, parse_ops(args.ops, p), args.oracle, args.candidate, args.timeout)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False))
    else:
        for e in manifest["entries"]:
            extra = f" oracle={e['oracle_rc']} cand={e['candidate_rc']} unsound={e['unsound_divergence']}" if "oracle_rc" in e else ""
            print(f"{e['op']}: {e['file']} ({e['sha256'][:12]}){extra}")
        print(f"ok={manifest['ok']}")
    return 0 if manifest["ok"] else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
