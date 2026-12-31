#!/usr/bin/env bash
# Three-stage LLVM Profile-Guided Optimization (PGO) build driver for sieve.
#
# Usage:
#   scripts/pgo.sh [--tests DIR] [--train-olean MODULE] [--out-dir DIR] [--offline]
#   scripts/pgo.sh --ab-compare [--allow-no-pgo] [--tests DIR] [--out-dir DIR] [--offline]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CARGO_BIN="${CARGO:-cargo}"
RUSTC_BIN="${RUSTC:-rustc}"

TESTS_DIR=""
TESTS_EXPLICIT=0
OUT_DIR=""
SYNTH_FILE=""
CARGO_BUILD_ARGS=()
TRAIN_MODULES=()
AB_COMPARE=0
ALLOW_NO_PGO=0
EXPECTED_OUTCOME="accepted"

usage() {
  cat <<'EOF'
Usage: scripts/pgo.sh [--tests DIR] [--train-olean MODULE] [--out-dir DIR] [--offline]
       scripts/pgo.sh --ab-compare [--allow-no-pgo] [--tests DIR] [--out-dir DIR] [--offline]

Options:
  --tests DIR     Directory of NDJSON profiling fixtures (defaults to ~/arena-assets
                  or /root/fast-lean-kernel-assets if present, else synthetic fixtures)
  --train-olean MODULE
                  Also verify this module and its imports during training (repeatable).
                  Set LEAN_PATH or LEAN_INIT_LIB to the directory containing the oleans.
  --out-dir DIR   Directory for raw/merged PGO profiles (default: <target>/pgo)
  --offline       Pass --offline to cargo build invocations
  --ab-compare    Benchmark default-release, target-cpu=native, and PGO release
                  on the first selected NDJSON fixture; report measured wall time
  --allow-no-pgo  With --ab-compare, exit 0 after default/native results when
                  matching llvm-profdata is unavailable (default: exit 1)
  --expect-outcome accepted|rejected|declined
                  Expected A/B fixture result (default: accepted). Negative fixtures
                  require an explicit outcome; all runs must match the baseline's
                  semantic JSON report. Requires python3 for --ab-compare.
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --train-olean)
      if [[ -z "${2:-}" || "$2" == -* ]]; then
        echo "error: --train-olean requires a module name" >&2
        exit 2
      fi
      TRAIN_MODULES+=("$2")
      shift 2
      ;;
    --tests)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "error: --tests requires a directory argument" >&2
        exit 2
      fi
      TESTS_DIR="$2"
      TESTS_EXPLICIT=1
      shift 2
      ;;
    --tests=*)
      TESTS_DIR="${1#--tests=}"
      if [[ -z "$TESTS_DIR" ]]; then
        echo "error: --tests= requires a non-empty directory argument" >&2
        exit 2
      fi
      TESTS_EXPLICIT=1
      shift
      ;;
    --out-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "error: --out-dir requires a directory argument" >&2
        exit 2
      fi
      OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#--out-dir=}"
      if [[ -z "$OUT_DIR" ]]; then
        echo "error: --out-dir= requires a non-empty directory argument" >&2
        exit 2
      fi
      shift
      ;;
    --offline)
      CARGO_BUILD_ARGS+=(--offline)
      shift
      ;;
    --ab-compare)
      AB_COMPARE=1
      shift
      ;;
    --allow-no-pgo)
      ALLOW_NO_PGO=1
      shift
      ;;
    --expect-outcome)
      case "${2:-}" in
        accepted|rejected|declined) EXPECTED_OUTCOME="$2" ;;
        *) echo "error: --expect-outcome requires accepted, rejected, or declined" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

find_llvm_profdata() {
  local sysroot candidate version directory
  local candidates=() path_dirs=()
  sysroot="$("$RUSTC_BIN" --print sysroot 2>/dev/null || true)"
  if [[ -n "$sysroot" && -n "$RUSTC_HOST" ]]; then
    candidates+=("$sysroot/lib/rustlib/$RUSTC_HOST/bin/llvm-profdata"
      "$sysroot/lib/rustlib/$RUSTC_HOST/bin/llvm-profdata.exe")
  fi
  if [[ -n "${LLVM_PROFDATA:-}" ]]; then
    candidate="$(command -v "$LLVM_PROFDATA" 2>/dev/null || true)"
    candidates+=("${candidate:-$LLVM_PROFDATA}")
  fi
  IFS=: read -r -a path_dirs <<< "$PATH"
  for directory in "${path_dirs[@]}"; do
    candidates+=("${directory:-.}/llvm-profdata")
  done
  for candidate in "${candidates[@]}"; do
    [[ -x "$candidate" ]] || continue
    version="$(profdata_llvm_version "$candidate" || true)"
    if [[ -n "$RUSTC_LLVM_VERSION" && "$version" == "$RUSTC_LLVM_VERSION" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
    echo "[pgo] skipping incompatible llvm-profdata: $candidate (LLVM=${version:-unknown}; rustc LLVM=${RUSTC_LLVM_VERSION:-unknown})" >&2
  done
  echo "[pgo] No matching llvm-profdata in the host sysroot, LLVM_PROFDATA, or PATH." >&2
  echo "[pgo] Run: rustup component add llvm-tools; or set LLVM_PROFDATA to a tool matching rustc LLVM ${RUSTC_LLVM_VERSION:-unknown}." >&2
  return 1
}

rustc_llvm_version() {
  "$RUSTC_BIN" -vV 2>/dev/null | sed -n 's/^LLVM version: //p' | head -n 1
}

profdata_llvm_version() {
  "$1" --version 2>&1 | sed -nE 's/.*LLVM version ([0-9]+(\.[0-9]+)*).*/\1/p' | head -n 1
}

if ! command -v "$CARGO_BIN" >/dev/null 2>&1; then
  if [[ -z "${CARGO:-}" && -n "${HOME:-}" && -x "$HOME/.cargo/bin/cargo" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
fi
if ! command -v "$RUSTC_BIN" >/dev/null 2>&1; then
  if [[ -z "${RUSTC:-}" && -n "${HOME:-}" && -x "$HOME/.cargo/bin/rustc" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
fi

if ! command -v "$CARGO_BIN" >/dev/null 2>&1; then
  echo "error: cargo executable '$CARGO_BIN' not found in PATH" >&2
  exit 1
fi
if ! command -v "$RUSTC_BIN" >/dev/null 2>&1; then
  echo "error: rustc executable '$RUSTC_BIN' not found in PATH" >&2
  exit 1
fi

RUSTC_LLVM_VERSION="$(rustc_llvm_version || true)"
RUSTC_HOST="$("$RUSTC_BIN" -vV | sed -n 's/^host: //p')"
# LLVM 23.1.1's select-instruction PGO instrumentation (-pgo-instr-select, enabled
# by default) can fold a union-tagged heap pointer into a select counter step
# (observed on num-bigint/whnf with gf3-matrix-product), yielding ~4e17 corrupted
# counters that llvm-profdata merge rejects. Keep -pgo-instr-select=false in both
# Stage 1 and Stage 3 so CFG hashes match while retaining full block/edge/call PGO.
PROFILE_USE_FLAGS=(-Cllvm-args=-pgo-instr-select=false)
PROFILE_RUNTIME_FLAGS=("${PROFILE_USE_FLAGS[@]}")
PROFILE_SUFFIX=""
if [[ "$RUSTC_HOST" == *-windows-* ]]; then
  # The checker calls process::exit. On Windows its CRT exit handler may never
  # flush a profile. Continuous counters survive exit; LLVM's continuous
  # mode cannot serialize value profiles.
  PROFILE_USE_FLAGS+=(-Cllvm-args=-disable-vp=true)
  PROFILE_RUNTIME_FLAGS=(-Cllvm-args=-runtime-counter-relocation "${PROFILE_USE_FLAGS[@]}")
  PROFILE_SUFFIX="%c"
fi
LLVM_PROFDATA_BIN=""
LLVM_MATCH=0
if LLVM_PROFDATA_BIN="$(find_llvm_profdata)"; then
  LLVM_MATCH=1
fi

if [[ "$LLVM_MATCH" -ne 1 && "$AB_COMPARE" -ne 1 ]]; then
  exit 1
fi
if [[ "$AB_COMPARE" -eq 1 ]] && ! command -v python3 >/dev/null 2>&1; then
  echo "error: --ab-compare requires python3 to validate benchmark results" >&2
  exit 1
fi

TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
mkdir -p "$TARGET_DIR"
TARGET_DIR="$(cd "$TARGET_DIR" && pwd)"

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$TARGET_DIR/pgo"
fi
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

PROFRAW_DIR="$OUT_DIR/profraw"
MERGED_PROFDATA="$OUT_DIR/merged.profdata"
rm -rf "$PROFRAW_DIR" "$MERGED_PROFDATA"
mkdir -p "$PROFRAW_DIR"

if [[ "$TESTS_EXPLICIT" -eq 1 ]]; then
  if [[ ! -d "$TESTS_DIR" ]]; then
    echo "error: --tests directory does not exist: $TESTS_DIR" >&2
    exit 2
  fi
  TESTS_DIR="$(cd "$TESTS_DIR" && pwd)"
else
  for candidate_dir in "${HOME:-}/arena-assets" "/root/fast-lean-kernel-assets"; do
    if [[ -n "$candidate_dir" && -d "$candidate_dir" ]]; then
      TESTS_DIR="$(cd "$candidate_dir" && pwd)"
      break
    fi
  done
fi

WORKLOAD_FILES=()
if [[ -n "$TESTS_DIR" ]]; then
  if [[ -f "$TESTS_DIR/good/init-prelude.ndjson" ]]; then
    WORKLOAD_FILES+=("$TESTS_DIR/good/init-prelude.ndjson")
  fi
  search_root="$TESTS_DIR"
  if [[ -d "$TESTS_DIR/good" ]]; then
    search_root="$TESTS_DIR/good"
  fi
  while IFS= read -r fixture; do
    if [[ "$fixture" != "$TESTS_DIR/good/init-prelude.ndjson" ]]; then
      WORKLOAD_FILES+=("$fixture")
    fi
    if [[ "${#WORKLOAD_FILES[@]}" -ge 25 ]]; then
      break
    fi
  done < <(find "$search_root" -maxdepth 3 -type f -name '*.ndjson' -size -4M 2>/dev/null | LC_ALL=C sort)

  if [[ "${#WORKLOAD_FILES[@]}" -eq 0 ]]; then
    echo "error: no .ndjson profiling fixtures found under $TESTS_DIR" >&2
    exit 2
  fi
else
  SYNTH_DIR="$OUT_DIR/fixtures"
  mkdir -p "$SYNTH_DIR"
  SYNTH_FILE="$SYNTH_DIR/synthetic-prelude.ndjson"
  cat > "$SYNTH_FILE" <<'EOF'
{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"P"}}
{"in":2,"str":{"pre":0,"str":"idProp"}}
{"in":3,"str":{"pre":0,"str":"x"}}
{"ie":0,"sort":0}
{"ie":1,"bvar":0}
{"ie":2,"bvar":1}
{"ie":3,"forallE":{"name":3,"type":1,"body":2,"binderInfo":"default"}}
{"ie":4,"forallE":{"name":1,"type":0,"body":3,"binderInfo":"default"}}
{"ie":5,"lam":{"name":3,"type":1,"body":1,"binderInfo":"default"}}
{"ie":6,"lam":{"name":1,"type":0,"body":5,"binderInfo":"default"}}
{"axiom":{"name":1,"levelParams":[],"type":0,"isUnsafe":false}}
{"def":{"name":2,"levelParams":[],"type":4,"value":6,"hints":"abbrev","safety":"safe","all":[2]}}
EOF
  WORKLOAD_FILES+=("$SYNTH_FILE")
fi

probe_profile_compatibility() {
  local probe_dir
  probe_dir="$(mktemp -d "$OUT_DIR/compatibility.XXXXXX")"
  printf 'fn main() { std::hint::black_box(1); std::process::exit(0); }\n' > "$probe_dir/probe.rs"
  if "$RUSTC_BIN" --crate-name pgo_probe -Cprofile-generate="$probe_dir" \
      "${PROFILE_RUNTIME_FLAGS[@]}" "$probe_dir/probe.rs" -o "$probe_dir/probe" &&
    LLVM_PROFILE_FILE="$probe_dir/probe${PROFILE_SUFFIX}.profraw" "$probe_dir/probe" &&
    "$LLVM_PROFDATA_BIN" merge -o "$probe_dir/probe.profdata" "$probe_dir/probe.profraw"; then
    rm -rf "$probe_dir"
    return 0
  fi
  echo "[pgo] Raw-profile compatibility probe failed (rustc LLVM=$RUSTC_LLVM_VERSION; tool=$LLVM_PROFDATA_BIN)." >&2
  echo "[pgo] Run: rustup component add llvm-tools; then set LLVM_PROFDATA to the matching host tool and retry." >&2
  echo "[pgo] Probe artifacts retained in $probe_dir. Reproduce merge with:" >&2
  printf '  %q merge -o %q %q\n' "$LLVM_PROFDATA_BIN" "$probe_dir/probe.profdata" "$probe_dir/probe.profraw" >&2
  return 1
}

if [[ "$LLVM_MATCH" -eq 1 ]] && ! probe_profile_compatibility; then
  LLVM_MATCH=0
  if [[ "$AB_COMPARE" -ne 1 ]]; then
    exit 1
  fi
fi

BASE_RUSTFLAGS="${RUSTFLAGS:-}"
STAGE1_BIN="$TARGET_DIR/release/sieve"

build_variant() {
  local name="$1" flags="$2" variant_target="$TARGET_DIR/ab-$1"
  echo "[pgo] building $name..."
  (cd "$REPO_ROOT" && RUSTFLAGS="${BASE_RUSTFLAGS:+$BASE_RUSTFLAGS }$flags" \
    CARGO_TARGET_DIR="$variant_target" "$CARGO_BIN" build --release --locked ${CARGO_BUILD_ARGS[@]+"${CARGO_BUILD_ARGS[@]}"})
}

BENCHMARK_REFERENCE=""
validate_benchmark_result() {
  python3 - "$1" "$2" "$EXPECTED_OUTCOME" <<'PYTHON'
import json
import sys

try:
    with open(sys.argv[1]) as source:
        report = json.load(source)
    runs = report["runs"]
    if report["kernel"] != "sieve" or len(runs) != 1:
        raise ValueError("expected one sieve run")
    run = runs[0]
    expected = sys.argv[3]
    code = {"accepted": 0, "rejected": 1, "declined": 2}[expected]
    if (int(sys.argv[2]) != code or run["exit_code"] != code
            or run["outcome"] != expected or run["ok"] is not (code == 0)):
        raise ValueError(f"expected {expected} (exit {code}), got exit {sys.argv[2]} / {run.get('outcome')}")
    for field in ("decls", "constants", "safe_checked", "inductive_blocks",
                  "unsafe_skipped", "trust_axioms", "dag_nodes", "dag_edges"):
        if type(run[field]) is not int or run[field] < 0:
            raise ValueError(f"invalid work counter: {field}")
    for field in ("wall_s", "elapsed_ms", "peak_rss_mib", "load_s", "dag_s",
                  "check_s", "ideal_weighted_speedup", "kproof_parse_ms"):
        run.pop(field, None)
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
except (OSError, ValueError, KeyError, TypeError) as error:
    print(f"error: invalid benchmark result: {error}", file=sys.stderr)
    sys.exit(1)
PYTHON
}

benchmark_variant() {
  local name="$1" binary="$2" fixture="$3" start end elapsed rc index signature
  local report="$OUT_DIR/benchmark-result.json" samples=()
  for index in 1 2 3; do
    rc=0
    start="$(date +%s%N)"
    "$binary" --json "$fixture" >"$report" || rc=$?
    end="$(date +%s%N)"
    if ! signature="$(validate_benchmark_result "$report" "$rc")"; then
      echo "error: benchmark validation failed: $name sample $index; no timing for this variant" >&2
      return 1
    fi
    if [[ -z "$BENCHMARK_REFERENCE" ]]; then
      BENCHMARK_REFERENCE="$signature"
    elif [[ "$signature" != "$BENCHMARK_REFERENCE" ]]; then
      echo "error: benchmark semantic result differs from default-release: $name sample $index" >&2
      return 1
    fi
    samples+=("$(( (end - start) / 1000000 ))")
  done
  elapsed="$(printf '%s\n' "${samples[@]}" | sort -n | sed -n '2p')"
  printf '%-18s %8d ms (median of 3; %s ms)\n' "$name" "$elapsed" "${samples[*]}"
}

if [[ "$AB_COMPARE" -eq 1 ]]; then
  fixture="${WORKLOAD_FILES[0]}"
  build_variant default-release ""
  build_variant native-release "-Ctarget-cpu=native"
  if [[ "$LLVM_MATCH" -eq 1 ]]; then
    echo "[pgo] running three-stage PGO build for A/B comparison..."
  else
    echo "[pgo] PGO unavailable; reporting measured default/native results only." >&2
    echo "[pgo] Install matching tools with: rustup component add llvm-tools" >&2
  fi
  echo "[pgo] A/B workload: $fixture (expected: $EXPECTED_OUTCOME; semantic equivalence required)"
  printf '%-18s %8s\n' variant wall
  benchmark_variant default-release "$TARGET_DIR/ab-default-release/release/sieve" "$fixture"
  benchmark_variant target-cpu=native "$TARGET_DIR/ab-native-release/release/sieve" "$fixture"
  if [[ "$LLVM_MATCH" -ne 1 ]]; then
    if [[ "$ALLOW_NO_PGO" -eq 1 ]]; then
      exit 0
    fi
    echo "error: --ab-compare failed because matching llvm-profdata is unavailable for the PGO arm (pass --allow-no-pgo to allow partial default/native-only results)" >&2
    exit 1
  fi
fi

echo "[pgo] Stage 1/3: building instrumented release binary..."
(
  cd "$REPO_ROOT"
  RUSTFLAGS="${BASE_RUSTFLAGS:+$BASE_RUSTFLAGS }-Ctarget-cpu=native ${PROFILE_RUNTIME_FLAGS[*]} -Cprofile-generate=${PROFRAW_DIR}" \
    CARGO_TARGET_DIR="$TARGET_DIR" \
    "$CARGO_BIN" build --release --locked ${CARGO_BUILD_ARGS[@]+"${CARGO_BUILD_ARGS[@]}"}
)

echo "[pgo] Stage 2/3: running profiling workload (${#WORKLOAD_FILES[@]} NDJSON fixture(s))..."
PROFRAW_FILES=()
shopt -s nullglob
expected_training_rc() {
  local fixture_path="$1"
  local base="${fixture_path##*/}"
  if [[ -n "$SYNTH_FILE" && "$fixture_path" == "$SYNTH_FILE" ]] || [[ "$base" == "init-prelude.ndjson" ]]; then
    printf '0\n'
    return 0
  fi
  if [[ -n "$TESTS_DIR" ]]; then
    local rel="${fixture_path#"$TESTS_DIR"/}"
    if [[ "$rel" == good/* || "/$rel" == */good/* ]]; then
      printf '0\n'
      return 0
    fi
    if [[ "$rel" == bad/* || "/$rel" == */bad/* ]]; then
      printf '1\n'
      return 0
    fi
    case "${TESTS_DIR##*/}" in
      good) printf '0\n'; return 0 ;;
      bad) printf '1\n'; return 0 ;;
    esac
  fi
  if [[ "/$fixture_path" == */good/* ]]; then
    printf '0\n'
    return 0
  fi
  if [[ "/$fixture_path" == */bad/* ]]; then
    printf '1\n'
    return 0
  fi
  case "$EXPECTED_OUTCOME" in
    accepted) printf '0\n' ;;
    rejected) printf '1\n' ;;
    declined) printf '2\n' ;;
  esac
}

run_workload_case() {
  local expected_rc="$1"
  shift
  local extra_flags=("$@") profiles=()
  local fixture_path="${extra_flags[${#extra_flags[@]}-1]}"
  local prefix="$PROFRAW_DIR/flk-${#PROFRAW_FILES[@]}-"
  local rc=0
  LLVM_PROFILE_FILE="${prefix}%p-%m${PROFILE_SUFFIX}.profraw" \
    "$STAGE1_BIN" "${extra_flags[@]}" >/dev/null || rc=$?
  if [[ "$rc" -ne "$expected_rc" ]]; then
    echo "error: profiling run exited with unexpected code $rc (expected $expected_rc) for $fixture_path: $STAGE1_BIN ${extra_flags[*]}" >&2
    if [[ "$rc" -gt 2 ]]; then
      exit "$rc"
    fi
    exit 1
  fi
  profiles=("$prefix"*.profraw)
  if [[ ${#profiles[@]} -eq 0 ]]; then
    echo "error: checker produced no training profile: $STAGE1_BIN ${extra_flags[*]}" >&2
    return 1
  fi
  PROFRAW_FILES+=("${profiles[@]}")
}

for fixture in "${WORKLOAD_FILES[@]}"; do
  run_workload_case "$(expected_training_rc "$fixture")" "$fixture"
done
# Also exercise the multi-threaded parallel DAG & session-cache path.
run_workload_case "$(expected_training_rc "${WORKLOAD_FILES[0]}")" -j 0 "${WORKLOAD_FILES[0]}"

# Collect the loader and full proof-checking paths as well. Use one worker
# for deterministic training without sharing instrumentation counters.
for module in "${TRAIN_MODULES[@]}"; do
  echo "[pgo] training on .olean closure: $module"
  run_workload_case 0 -j 1 --olean "$module"
done

shopt -u nullglob

echo "[pgo] Merging ${#PROFRAW_FILES[@]} raw profile(s) with $LLVM_PROFDATA_BIN..."
if ! "$LLVM_PROFDATA_BIN" merge -o "$MERGED_PROFDATA" "${PROFRAW_FILES[@]}"; then
  rustc_ver="$("$RUSTC_BIN" -vV 2>/dev/null | sed -n 's/^LLVM version: //p' | head -n 1 || echo unknown)"
  echo "error: llvm-profdata merge failed (rustc LLVM=${rustc_ver}, tool=${LLVM_PROFDATA_BIN})." >&2
  echo "If this is an LLVM version mismatch, install rustup's matching llvm-tools component:" >&2
  echo "  rustup component add llvm-tools" >&2
  echo "or point LLVM_PROFDATA to an llvm-profdata binary matching LLVM ${rustc_ver}." >&2
  exit 1
fi

echo "[pgo] Stage 3/3: building PGO-optimized release binary..."
(
  cd "$REPO_ROOT"
  RUSTFLAGS="${BASE_RUSTFLAGS:+$BASE_RUSTFLAGS }-Cprofile-use=${MERGED_PROFDATA} -Ctarget-cpu=native ${PROFILE_USE_FLAGS[*]}" \
    CARGO_TARGET_DIR="$TARGET_DIR" \
    "$CARGO_BIN" build --release --locked ${CARGO_BUILD_ARGS[@]+"${CARGO_BUILD_ARGS[@]}"}
)

echo "[pgo] Done."
echo "  profile: $MERGED_PROFDATA"
echo "  binary:  $STAGE1_BIN"
if [[ "$AB_COMPARE" -eq 1 ]]; then
  benchmark_variant pgo-release "$STAGE1_BIN" "${WORKLOAD_FILES[0]}"
fi
