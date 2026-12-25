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

if [[ "$TRAIN_INIT" == "1" ]]; then
  PROFDATA="$(find_matching_profdata || true)"
  LEANEXPORT="$(find_leanexport || true)"
  if [[ -n "$PROFDATA" && -n "$LEANEXPORT" ]]; then
    PROFILE_DIR="$(mktemp -d)"
    trap 'rm -rf -- "$PROFILE_DIR"' EXIT
    mkdir -p "$PROFILE_DIR/raw"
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
      if RUSTFLAGS="$RUSTFLAGS $PGO_COMMON -Cprofile-generate=$PROFILE_DIR/raw" "${BUILD_CMD[@]}"; then
        # Lean's full `Init`/`Std` include unsafe/partial/compiler-trust declarations; train
        # under `--allow-unsafe` across `-j 1` and `-j 4` so both single-thread and parallel
        # worker tiers receive profile weights, treating any `Init` failure as a safe fallback.
        if LLVM_PROFILE_FILE="$PROFILE_DIR/raw/init1-%p-%m.profraw" \
          "$BINARY" --allow-unsafe -j 1 -- "$INIT_NDJSON" >/dev/null 2>&1 \
          && LLVM_PROFILE_FILE="$PROFILE_DIR/raw/init4-%p-%m.profraw" \
          "$BINARY" --allow-unsafe -j 4 -- "$INIT_NDJSON" >/dev/null 2>&1; then
          if [[ -s "$STD_NDJSON" ]]; then
            LLVM_PROFILE_FILE="$PROFILE_DIR/raw/std1-%p-%m.profraw" \
              "$BINARY" --allow-unsafe -j 1 -- "$STD_NDJSON" >/dev/null 2>&1 || true
            LLVM_PROFILE_FILE="$PROFILE_DIR/raw/std4-%p-%m.profraw" \
              "$BINARY" --allow-unsafe -j 4 -- "$STD_NDJSON" >/dev/null 2>&1 || true
          fi
          profraws=("$PROFILE_DIR"/raw/*.profraw)
          if [[ ${#profraws[@]} -gt 0 ]] \
            && "$PROFDATA" merge -o "$PROFILE_DIR/merged.profdata" "${profraws[@]}" 2>/dev/null \
            && RUSTFLAGS="$RUSTFLAGS $PGO_COMMON -Cprofile-use=$PROFILE_DIR/merged.profdata" "${BUILD_CMD[@]}"; then
            exit 0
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
