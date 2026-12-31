#!/usr/bin/env bash
# Lean Kernel Arena build script for fast-lean-kernel.
#
# Builds the release binary with `-C target-cpu=native` (unless overridden in RUSTFLAGS)
# and optional LLVM Profile-Guided Optimization trained on Lean's standard `Init`
# (and `Std`, when exported cleanly by the host Lean toolchain) modules from
# `lean --print-prefix`. If `lean4export` (or legacy `leanexport`), a matching
# `llvm-profdata`, or any PGO stage fails in the container, falls back cleanly
# to a native release build.
set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TRAIN_INIT=0
if [[ "${1:-}" == "--train-init" ]]; then
  TRAIN_INIT=1
fi

HOST_TARGET="$(rustc -vV | sed -n 's/^host: //p')"
RUSTC_LLVM_VERSION="$(rustc -vV | sed -n 's/^LLVM version: //p' | head -n 1)"

if [[ "${RUSTFLAGS:-}" != *"target-cpu="* ]]; then
  export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-cpu=native"
fi

BUILD_CMD=(cargo build --release --locked)
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
BINARY="$TARGET_DIR/release/fast-lean-kernel"

find_matching_profdata() {
  local sysroot candidate ver
  sysroot="$(rustc --print sysroot 2>/dev/null || true)"
  local candidates=()
  if [[ -n "$sysroot" && -n "$HOST_TARGET" ]]; then
    candidates+=("$sysroot/lib/rustlib/$HOST_TARGET/bin/llvm-profdata")
  fi
  if command -v llvm-profdata >/dev/null 2>&1; then
    candidates+=("$(command -v llvm-profdata)")
  fi
  for candidate in "${candidates[@]}"; do
    [[ -x "$candidate" ]] || continue
    ver="$("$candidate" --version 2>&1 | sed -nE 's/.*LLVM version ([0-9]+(\.[0-9]+)*).*/\1/p' | head -n 1 || true)"
    if [[ -z "$RUSTC_LLVM_VERSION" || "$ver" == "$RUSTC_LLVM_VERSION" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

find_leanexport() {
  local prefix=""
  if command -v lean >/dev/null 2>&1; then
    prefix="$(lean --print-prefix 2>/dev/null || true)"
  fi
  local tool
  for tool in lean4export leanexport; do
    if [[ -n "$prefix" && -x "$prefix/bin/$tool" ]]; then
      printf '%s\n' "$prefix/bin/$tool"
      return 0
    fi
    if command -v "$tool" >/dev/null 2>&1; then
      command -v "$tool"
      return 0
    fi
  done
  return 1
}

PGO_TRAIN_FILES=()

run_pgo_train() {
  local label="$1"
  local out_dir="$2"
  local threads="$3"
  local corpus="$4"
  PGO_TRAIN_FILES=()

  mkdir -p -- "$out_dir"
  local rc=0
  if LLVM_PROFILE_FILE="$out_dir/run-%p-%m.profraw" \
    "$BINARY" --allow-unsafe -j "$threads" -- "$corpus" >/dev/null 2>&1; then
    rc=0
  else
    rc=$?
  fi
  if [[ "$rc" -ne 0 ]]; then
    echo "[arena_build] PGO train ${label} failed (exit=${rc}); discarding its profile data" >&2
    return 1
  fi

  local candidates=("$out_dir"/*.profraw)
  local non_empty=()
  local f
  for f in "${candidates[@]}"; do
    if [[ -s "$f" ]]; then
      non_empty+=("$f")
    fi
  done
  if [[ ${#non_empty[@]} -eq 0 ]]; then
    echo "[arena_build] PGO train ${label} produced no non-empty profraw files" >&2
    return 1
  fi
  if ! "$PROFDATA" merge -o "$out_dir/verify.profdata" "${non_empty[@]}" >/dev/null 2>&1 \
    || [[ ! -s "$out_dir/verify.profdata" ]]; then
    echo "[arena_build] PGO train ${label} produced invalid profraw files (${#non_empty[@]})" >&2
    return 1
  fi
  PGO_TRAIN_FILES=("${non_empty[@]}")
  echo "[arena_build] PGO train ${label} ok (exit=0, files=${#non_empty[@]})" >&2
  return 0
}

PGO_TUNE_FLAGS=()

build_pgo_tune_flags() {
  PGO_TUNE_FLAGS=()
  if [[ "${SIEVE_PGO_TUNE:-1}" != "1" ]]; then
    return 0
  fi
  PGO_TUNE_FLAGS=(
    "-Cllvm-args=-inline-enable-cost-benefit-analysis=false"
    "-Cllvm-args=-hot-callsite-threshold=40000"
    "-Cllvm-args=-inline-threshold=5000"
    "-Cllvm-args=-regalloc-csr-first-time-cost=16384"
    "-Cllvm-args=-enable-ext-tsp-block-placement=true"
    "-Cllvm-args=-tail-dup-placement-threshold=8"
    "-Cllvm-args=-tail-dup-size=12"
    "-Cllvm-args=-disable-select-optimize"
    "-Cllvm-args=-disable-cgp-select2branch"
    "-Cllvm-args=-unroll-allow-peeling=false"
    "-Cllvm-args=-disable-machine-licm"
    "-Cllvm-args=-disable-machine-cse"
  )
  if [[ "$HOST_TARGET" == x86_64-* ]]; then
    PGO_TUNE_FLAGS+=(
      "-Cllvm-args=-x86-cmov-converter=false"
      "-Cllvm-args=-x86-br-merging-base-cost=0"
      "-Cllvm-args=-undef-reg-clearance=0"
      "-Cllvm-args=-partial-reg-update-clearance=0"
    )
    if [[ "${RUSTFLAGS:-}" == *"target-cpu=native"* || "${RUSTFLAGS:-}" == *"target-feature=+avx2"* ]] \
      && [[ -r /proc/cpuinfo ]] && grep -qw avx2 /proc/cpuinfo; then
      PGO_TUNE_FLAGS+=("-Cllvm-args=-x86-use-vzeroupper=false")
    fi
  fi
}

if [[ "$TRAIN_INIT" == "1" ]]; then
  PROFDATA="$(find_matching_profdata || true)"
  LEANEXPORT="$(find_leanexport || true)"
  if [[ -n "$PROFDATA" && -n "$LEANEXPORT" ]]; then
    PROFILE_DIR="$(mktemp -d)"
    trap 'rm -rf -- "$PROFILE_DIR"' EXIT
    # Isolate instrumented build artifacts from per-run training directories so build scripts,
    # proc macros, or aborted runs can never contaminate the final llvm-profdata merge list.
    BUILD_RAW_DIR="$PROFILE_DIR/build_raw"
    mkdir -p -- "$BUILD_RAW_DIR"
    INIT_NDJSON="$PROFILE_DIR/init.ndjson"
    STD_NDJSON="$PROFILE_DIR/std.ndjson"
    # Keep -pgo-instr-select=false in both Stage 1 and Stage 3 to avoid LLVM 23
    # select-counter corruption while retaining full block/edge/call PGO.
    PGO_COMMON="-Cllvm-args=-pgo-instr-select=false"
    if "$LEANEXPORT" Init > "$INIT_NDJSON" 2>/dev/null && [[ -s "$INIT_NDJSON" ]]; then
      # Optional standard-library `Std` export enriches compute/Nat/ByteArray/HashMap
      # profile weights; silently falls back to `Init`-only if unavailable.
      if ! "$LEANEXPORT" Std > "$STD_NDJSON" 2>/dev/null || [[ ! -s "$STD_NDJSON" ]]; then
        rm -f -- "$STD_NDJSON"
      fi
      if RUSTFLAGS="$RUSTFLAGS $PGO_COMMON -Cprofile-generate=$BUILD_RAW_DIR" "${BUILD_CMD[@]}"; then
        # Lean's full `Init`/`Std` include unsafe/partial/compiler-trust declarations; train
        # under `--allow-unsafe` across `-j 1` and `-j 4` in isolated directories, requiring
        # a complete verified `Init` pair and either a complete verified `Std` pair or neither.
        init1_files=()
        init4_files=()
        std1_files=()
        std4_files=()
        if run_pgo_train "init1" "$PROFILE_DIR/init1" 1 "$INIT_NDJSON"; then
          init1_files=("${PGO_TRAIN_FILES[@]}")
          if run_pgo_train "init4" "$PROFILE_DIR/init4" 4 "$INIT_NDJSON"; then
            init4_files=("${PGO_TRAIN_FILES[@]}")
            verified_profraws=("${init1_files[@]}" "${init4_files[@]}")
            recipe="Init(1+4)"
            if [[ -s "$STD_NDJSON" ]]; then
              if run_pgo_train "std1" "$PROFILE_DIR/std1" 1 "$STD_NDJSON"; then
                std1_files=("${PGO_TRAIN_FILES[@]}")
                if run_pgo_train "std4" "$PROFILE_DIR/std4" 4 "$STD_NDJSON"; then
                  std4_files=("${PGO_TRAIN_FILES[@]}")
                  verified_profraws+=("${std1_files[@]}" "${std4_files[@]}")
                  recipe="Init(1+4)+Std(1+4)"
                else
                  echo "[arena_build] Std PGO pair incomplete; excluding both std1/std4 and continuing with Init(1+4)" >&2
                fi
              else
                echo "[arena_build] Std PGO pair incomplete; excluding both std1/std4 and continuing with Init(1+4)" >&2
              fi
            fi
            echo "[arena_build] merging PGO profile recipe=${recipe} files=${#verified_profraws[@]}" >&2
            if "$PROFDATA" merge -o "$PROFILE_DIR/merged.profdata" "${verified_profraws[@]}" 2>/dev/null; then
              build_pgo_tune_flags
              if [[ ${#PGO_TUNE_FLAGS[@]} -gt 0 ]]; then
                echo "[arena_build] building Stage 3 PGO with ${#PGO_TUNE_FLAGS[@]} LLVM backend tuning flags" >&2
                if RUSTFLAGS="$RUSTFLAGS $PGO_COMMON -Cprofile-use=$PROFILE_DIR/merged.profdata ${PGO_TUNE_FLAGS[*]}" "${BUILD_CMD[@]}"; then
                  exit 0
                fi
                echo "[arena_build] Stage 3 tuned PGO build failed; retrying plain Stage 3 PGO without tuning flags" >&2
              fi
              if RUSTFLAGS="$RUSTFLAGS $PGO_COMMON -Cprofile-use=$PROFILE_DIR/merged.profdata" "${BUILD_CMD[@]}"; then
                exit 0
              fi
            fi
          fi
        fi
      fi
    fi
    echo "[arena_build] PGO training skipped or failed; falling back to native release build" >&2
  else
    echo "[arena_build] matching llvm-profdata or lean4export/leanexport unavailable; building native release" >&2
  fi
fi

"${BUILD_CMD[@]}"
