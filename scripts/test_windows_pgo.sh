#!/usr/bin/env bash
# Exercise the production PGO driver on the native Windows gnullvm host.
set -euo pipefail
case "${1:-}" in
  positive|missing-profile) mode=$1 ;;
  *) echo "usage: bash scripts/test_windows_pgo.sh positive|missing-profile" >&2; exit 2 ;;
esac

repo="$(cd "$(dirname "$0")/.." && pwd)"
rustc -vV
host="$(rustc -vV | sed -n 's/^host: //p' | tr -d '\r')"
[[ $host == x86_64-pc-windows-gnullvm ]] || { echo "expected Windows gnullvm host" >&2; exit 1; }
sysroot="$(cygpath -u "$(rustc --print sysroot)")"
profdata="$sysroot/lib/rustlib/$host/bin/llvm-profdata.exe"
"$profdata" --version

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
export CARGO_TARGET_DIR="$work/target"
output="$work/profiles"
fixture="$work/fixtures/good/perf/app-lam.ndjson"
mkdir -p "$(dirname "$fixture")"
archive=lean-arena-round-2026-09-tests.tar.gz
(
  cd "$work/fixtures"
  curl -fsSL --retry 3 -o "$archive" "https://github.com/leanprover/lean-kernel-arena/releases/download/round-2026-09/$archive"
  echo "98a69742b538296c5f413d0527dfeef8c4d1815fe64b12c8623cd33de63bee0d  $archive" | sha256sum --check --strict
  tar -xzf "$archive" good/perf/app-lam.ndjson
  echo "3f7b7a595dc29b0e289c9031c4edaef42d0e12b8aee3cbb48cf15cb715adc09a  good/perf/app-lam.ndjson" | sha256sum --check --strict
)
driver=("$repo/scripts/pgo.sh" --tests "$work/fixtures" --out-dir "$output")

if [[ $mode == missing-profile ]]; then
  # Replace only Cargo's instrumented build. pgo.sh still compiles, runs and
  # merges its own compatibility probe with the real rustc and llvm-profdata.
  export PGO_TEST_DIR="$work"
  cat > "$work/mock-cargo" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
cd "$PGO_TEST_DIR"
printf 'fn main() { std::hint::black_box(42); }\n' > build_helper.rs
rustc -Cprofile-generate -Cllvm-args=-runtime-counter-relocation -Cllvm-args=-disable-vp=true build_helper.rs
LLVM_PROFILE_FILE="$(cygpath -m "$PWD")/profiles/profraw/default_build%c.profraw" ./build_helper.exe
mkdir -p "$CARGO_TARGET_DIR/release"
cat > "$CARGO_TARGET_DIR/release/sieve" <<'CHECKER'
#!/usr/bin/env bash
echo "mock checker exited successfully" > "$PGO_TEST_DIR/checker-ran"
exit 0
CHECKER
chmod +x "$CARGO_TARGET_DIR/release/sieve"
MOCK
  chmod +x "$work/mock-cargo"
  rc=0
  CARGO="$work/mock-cargo" bash "${driver[@]}" > "$work/training.log" 2>&1 || rc=$?
  cat "$work/training.log"
  [[ $rc == 1 && -s "$work/checker-ran" && ! -e "$output/merged.profdata" ]]
  grep -F 'checker produced no training profile' "$work/training.log"
  "$profdata" merge "$output/profraw/default_build.profraw" -o "$work/build-only.profdata"
  "$profdata" show --all-functions "$work/build-only.profdata" > "$work/build-functions.txt"
  grep -m1 'build_helper' "$work/build-functions.txt"
  echo "missing-profile passed: driver exit $rc, valid build profile, no merged.profdata"
  exit 0
fi

# Save the actual checker commands so two identical invocations cannot satisfy
# the test just by writing two sets of nonempty raw profiles.
BASH_XTRACEFD=3 bash -x "${driver[@]}" 3>"$work/trace"
grep -E '^\+ .*release/sieve .*/good/perf/app-lam\.ndjson' "$work/trace" > "$work/training-calls"
[[ $(wc -l < "$work/training-calls") -eq 2 ]]
grep -E 'sieve .*/good/perf/app-lam\.ndjson' "$work/training-calls" | grep -vF -- '-j '
grep -F -- '-j 0 ' "$work/training-calls"

shopt -s nullglob
raw=("$output"/profraw/flk-*.profraw)
[[ ${#raw[@]} -gt 0 ]]
groups=()
for file in "${raw[@]}"; do
  [[ -s $file && ${file##*/} =~ ^flk-([0-9]+)- ]]
  groups+=("${BASH_REMATCH[1]}")
  printf '%s %s bytes\n' "${file##*/}" "$(wc -c < "$file")"
done
[[ $(printf '%s\n' "${groups[@]}" | sort -u | wc -l) -eq 2 ]]
"$profdata" show --counts --all-functions "$output/merged.profdata" > "$work/functions.txt"
grep -m1 -E '(sieve|flk_kernel).*(whnf|infer|decl|defeq)' "$work/functions.txt"
grep -E 'Total functions|Maximum function count' "$work/functions.txt"
"$CARGO_TARGET_DIR/release/sieve" --json "$fixture" > "$work/optimized.json"
python - "$work/optimized.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
run, = report["runs"]
if (report["kernel"] != "sieve" or run["outcome"] != "accepted"
        or run["exit_code"] != 0 or run["ok"] is not True or run["decls"] != 34):
    sys.exit(f"unexpected optimized checker result: {run}")
print(f"positive passed: optimized checker accepted {run['decls']} declarations")
PY
