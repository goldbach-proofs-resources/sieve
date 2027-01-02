# `Sieve` (formerly `fast-lean-kernel`) Benchmark History (SSOT Ledger)

> **Canonical data source**: `bench_data/history.jsonl` and `bench_data/baselines/*.json`.  
> **Evidence status (`2027-01-02`, `origin/main @ fa87785`)**: The top section records the latest verified **Sieve v3 Tuned `Init + Std` PGO** Markdown snapshot on `origin/main @ fa87785` (Lean `v4.38.0-rc1`, `Ryzen 7 9800X3D`, hardware `instructions:u`), paired with the verified `3b3cb8f` `.olean` parity report against the official Lean 4 C++ kernel in [`docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md`](./benchmarks/OLEAN_LEAN4CHECKER_PARITY.md). Canonical JSON artifacts under `bench_data/baselines/` remain pinned to the historical `48c-goldbach-ci-xupt-linux-x86_64` Phase 1 v2 baseline (`80751db`, `2026-12-17`) and 32C M5 baselines (`174fbb2`, `2026-12-09`) preserved in full below.  
> **Terminology & comparability**: Never compare cross-machine rows directly, never compare **`.olean` `-j 16` wall time** against **Arena NDJSON `-j 4` virtual CPU time (`instructions:u / 6e9`)**, never compare **generic x86-64 builds** against **`-Ctarget-cpu=native` + PGO builds**, and distinguish **`leanchecker`** (official C++ checker) from **`leck-kernel`** ([`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck), independent Rust checker). Historical tables below preserve their original labels.

---

## Sieve v3 Tuned `Init + Std` PGO Snapshot (`origin/main @ fa87785`, Lean `v4.38.0-rc1`, `2027-01-02`)

- **Host & build**: Linux x86_64 (`AMD Ryzen 7 9800X3D`), `scripts/arena_build.sh --train-init` (`-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + Stage 3 Tuned `Init + Std` LLVM PGO `#584`), hardware `instructions:u` (`Arena s = instructions:u / 6e9`, calibration factor `~0.996` vs live `arena.lean-lang.org`), incorporating `--parse-threads 1` (`#585`), wide-parallel `-j 5..=8` Heap (`#579`), `TemplateVM` (`#595`/`#598`), zero-memset SLP `BigNatSlab` (`#578`/`#594`), and `#342`-verified `ListSnoc`/`ListSet` (`#591`).
- **Evidence form**: Markdown ledger snapshot (`bench_data/baselines/*.json` retains the canonical `80751db`/`174fbb2` JSON artifacts).
- **Correctness gates on `fa87785`**:
  - **Guard-Mutation**: `154/154 KILLED` (`tests/guard_mutation/guards.toml`, `0` survived / `0` errors).
  - **Arena-238 (`round-2026-12`)**: `98/98 BAD` (`0` unsound) + `140/140 GOOD`.
  - **Arena-494 + `either-12` (Lean `v4.38.0-rc1`)**: `234/234 BAD` + `260/260 GOOD` + `12/12 EITHER` (`0` declines).
  - **Archived Leck Suite (`--with-magma`)**: `11/11` fixtures, `78` mutation tests (`0` unexpected failures; `4/4` forged prims rejected under `--verify-builtins`), `7/7` corner-cases, `6/6 magma-*`.
  - **All 9 cached large NDJSON corpora**: `init-prelude`, `init`, `std`, `reachability`, `cedar`, `con-leche`, `navier-stokes-euler`, `cslib`, `mathlib` — **`9/9 ACCEPTED`**.

| Benchmark Suite (`v4.38.0-rc1`) | Verdict | `-j 1` Tuned PGO (`Arena s` / Peak RSS) | `-j 4 --parse-threads 1` (`Arena s` / Peak RSS) | `-j 8 --parse-threads 1` (`Arena s` / Wall / Peak RSS) | Delta vs `3b3cb8f` Base PGO |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`mathlib`** (`6.3 GB` NDJSON) | **ACCEPTED** | **`138.54B`** (`23.09s` / `2,999 MiB`) | **`142.40B`** (`23.73s` / `3,449 MiB`) | **`144.98B`** (`24.16s` / `13.40s` / `3,627 MiB`) | `-j 1` `-1.4%` / `-j 4` `-3.6%` / `-j 8` `-6.1%` |
| **`good/perf` (46/46)** | **46/46** | **`5.55B`** (`0.92s` / `298 MiB`) | — | **`6.27B`** (`1.04s` / `487 MiB`) | **`-30.3%`** (**#1**, ahead of `pluplu 6.72B`) |
| **`bad/perf` (8/8)** | **8/8** | **`0.56B`** (`0.09s` / `84 MiB`) | — | **`0.58B`** (`0.10s` / `383 MiB`) | **`-90.6%` (`10.6×`)** (**#1**, ahead of `pluplu 0.74B`) |

- **Real-world `.olean` parity vs official Lean 4 C++ kernel (`Kernel.Environment.replay`)**:
  - Full verified `-j 4` parity report on `origin/main @ 3b3cb8f` (`#582`) is recorded verbatim in [`docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md`](./benchmarks/OLEAN_LEAN4CHECKER_PARITY.md): **100%** declaration-count & transitive-axiom parity across `Init.Prelude`, `Init` (`1.53s` vs `43.26s`, **`28.34×`**), `Std` (`2.21s` vs `61.42s`, **`27.84×`**), and `Lean` (`3.10s` vs `67.21s`, **`21.65×`**; `--lazy-proofs` `943.4 MiB` vs `5,078.7 MiB`, **`5.38×` lower Peak RSS**).
  - Follow-up PR `#592` (`ad2ff69`, framing-only 1-bit bitmap scan + zero-double-decode monotonic lowerer) measured an additional isolated **`-19.4%`** speedup on `Lean.olean` (reported separately without extrapolating into the `3b3cb8f` parity table).

---

## Live Official `arena.lean-lang.org` Snapshot (`2026-12-17`, upstream `checkers/sieve.yaml`)

Upstream `leanprover/lean-kernel-arena` registers this repository as **`sieve`** (PR `#443` / `#448`), currently still pinned at **v1 `41d90a1e8789f1fe0aa4ec28b46d4fc12b4d62ec` (`2026-12-10`, `-j 4`, `--strict-arena`)**:

- **Overall verdict**: `bad` **`98/0/0`** (`0` unsound), `good` **`145 ✅ / 1 ❌ / 4 🚫`**, `🤷` **`28 ✅ / 2 ⌛`** (`eta-struct-major-no-whnf`, `eta-struct-major-and-no-whnf` timed out).
- **5 failing/incomplete large `good` cases** (mandatory verification targets for v2 in `IND-102` before bumping upstream `checkers/sieve.yaml`):
  - `navier-stokes-euler`: `✋` **false reject**
  - `cedar`: `💥` **crash / OOM**
  - `mathlib`: `💥` **crash / OOM**
  - `con-leche`: `⌛` **timeout**
  - `cslib`: `⌛` **timeout**
- **Selected passing cases (`sieve @ 41d90a1`, virtual time `instructions / 6e9`)**:
  - `init`: `31.5s` (`188.8G`) | `std`: `82.1s` (`492.9G`) | `reachability`: `11.4s` (`68.6G`)
  - `grind-field-kernel-cancel`: `4.99s` (`30.0G`) | `magma-list-deep-n36`: `2.08s` (`12.5G`) | `magma-list-pair-n21`: `2.89s` (`17.4G`)
  - `magma-string-n4`: `1.64s` (`9.9G`) | `magma-string-pair-n9`: `2.78s` (`16.7G`) | `shared-subterm`: `6.33 ms` (`38.0M`)

### Upstream Leaderboard Reference (`mathlib` 6.33 GB NDJSON, `2026-12-17`)

| Checker | Language / Threads | `mathlib` Virtual Time (Instructions) | `mathlib` Wall Time | Peak Memory | `init` Virtual |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `lean-jl` (#1) | Julia | `48.8s` (`292.7G`) | — | `11.4 GB` | `2.68s` |
| `leck-kernel` (#2) | Rust / `-j 4` | `51.2s` (`307.3G`) | `24.0s` | `1.6 GB` | `2.82s` |
| `alien` (#3) | Common Lisp | `52.3s` (`314.0G`) | — | `14.4 GB` | `2.61s` |
| `nano-lean` (#4) | Rust / `-j 4` | `53.6s` (`321.3G`) | — | `5.4 GB` | `3.19s` |
| `rpylean` (#5) | RPython | `65.9s` (`395.6G`) | `16.8s` | `1.9 GB` | `3.74s` |
| `slean` (#6) | Rust / `-j 4` | `70.6s` (`423.9G`) | — | `4.6 GB` | `3.71s` |
| `gruszka` (#7) | Rust / `-j 4` | `74.9s` (`449.6G`) | `25.8s` | `1.8 GB` | `4.01s` |
| `official` (`v4.35.0`) | C++ / 1T | `33.5 min` (`12.1T`) | — | `9.9 GB` | `66.9s` |
| **`sieve` (`41d90a1`, v1)** | Rust / `-j 4` | `💥` (crash/OOM) | — | — | `31.5s` |

---

## Phase 1 Canonical Same-Machine 48C A/B (`48c-goldbach-ci-xupt-linux-x86_64`, `2026-12-17`, `IND-101`–`IND-103`)

- **Host & isolation**: `48c-goldbach-ci-xupt-linux-x86_64` (`Intel Xeon Gold 6330 @ 2.00GHz`, KVM 48T = `12 sockets × 4 cores × 1T`, 1 NUMA node, unthrottled cgroup `cpu.max = max 100000`, `251 GiB` RAM, Linux `7.0.0-44-generic` x86_64, inputs stored in `/tmp` `96 GiB` `tmpfs` RAM disk to eliminate disk I/O jitter). Strictly sequential execution with zero competing user workloads (`loadavg` `0.28` at start). `kernel.perf_event_paranoid` was temporarily set to `2` for `instructions:u` capture and restored to `4` immediately afterward.
- **Measurement coverage**: `100.00%` unscaled `instructions:u` coverage across all 7 `profile238` runs (`238/238` measured each) and all 65 `large_ndjson_ab` rows (`0` measurement errors, `0` timeouts). Peak RSS via GNU `/usr/bin/time %M`.
- **Compiler flags (apples-to-apples)**: All 4 binaries compiled once with `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo build --release --locked` (generic x86-64, `lto = "fat"`, `codegen-units = 1`, **no** `-Ctarget-cpu=native`, **no** PGO), executed as identical ELFs on glibc `2.39`.
  - *Why upstream `leck-kernel` reports `307.3G` on `mathlib` while generic `leck_v055` here reports `398.1B` (`~23%` diff)*: verified in upstream `leanprover/lean-kernel-arena` `checkers/leck-kernel.yaml`, which builds with `-Ctarget-cpu=native` plus `Init` PGO (`--train-init`). `Sieve`'s [`docs/arena/sieve.yaml`](./arena/sieve.yaml) and `scripts/arena_build.sh` already enable the equivalent flags; upstream `sieve` is simply still pinned at v1 `41d90a1`.

| Label | Role | Commit (40-char) | Binary SHA-256 | CLI Flags |
| :--- | :--- | :--- | :--- | :--- |
| `sieve_863df71` | Pre-Phase-0 baseline (pre `IND-001`) | `863df711065fb4b3e37f991b4f0e0cf70d93d84f` | `d7927d7ec19bf69b2ffcd02d033c9d07721cf1c5eaf3f447395971266e71a396` | `--strict-arena --threads N` |
| **`sieve_80751db`** | **Post-Phase-0 `main` baseline** (0 Rust/Cargo diff vs `3edc106` & `34c9629`) | `80751db322c4dc4d7fffddf12b8cf2ae02258c1c` | `21446aba78cb4c0269de48037e308f78c82a0e28fe4c6c72455bc7bbd668354f` | `--strict-arena --threads N` |
| `sieve_pr318` | Candidate PR `#318` (**unmerged at capture**; test-merged onto `34c9629` as `c0ac7662a350`) | `32b7c0b1637c8aca6e52a4e0bf780f7c97fc4995` | `99002f37cfb07fa3bd53377d4b568ad6a0f9a2bfce3db57f0a79db2c5c524058` | `--strict-arena --threads N` |
| `leck_v055` | Reference `Goldbach-Proofs/leck` v0.5.5 (`--features malachite`) | `f2cb370e180c7c7a3e121455ed2735604bfdaa18` | `8ac2a6de8ab1ee7c6dedda10a221564341fe7c0c56d7bbd3d55f9d233177782c` | `--jobs N` |

- **Canonical JSON artifacts**:
  - `bench_data/baselines/p1_v2_80751db_xupt_arena238.json` (4T, `jobs=8`)
  - `bench_data/baselines/p1_v2_80751db_xupt_arena266_4t.json` / `p1_v2_80751db_xupt_arena266_1t.json` (with `release.sha256` manifest)
  - `bench_data/baselines/p1_v2_80751db_xupt_profile238_4t.json` / `p1_v2_80751db_xupt_profile238_1t.json` (sequential `jobs=1`, `perf`)
  - `bench_data/baselines/p1_v2_xupt_4way_ab.json` (full 4-way Arena-238/266 + 65-row 10-corpus NDJSON + `eta-struct` + SHA-256 provenance)

### Arena-266 & Arena-238 Same-Machine Summary (`IND-101`, `0` Unsound)

- **Arena-266 strict parity** (`98/98 bad`, `140/140 good`, `28/28 extra`, `0 declined`, `0 unsound`, `0 timeout`, `0 crash`, `release.sha256` verified):
  - `sieve_80751db`: 1T **`12.460s`**, 4T **`12.609s`** | `sieve_pr318`: 1T **`4.027s`**, 4T **`4.094s`**
- **Arena-238 concurrent (`jobs=8, threads=4`, `238/238 PASS`)**:
  - `sieve_863df71`: `12.507s` | **`sieve_80751db`: `12.449s`** | `sieve_pr318`: **`4.082s`** (**`3.05×` faster** than `80751db`)
- **Arena-238 sequential (`jobs=1`, `perf stat` + GNU time)**:
  - *Wrapper note*: `leck_v055` used a minimal `/bin/sh` wrapper in `scripts/profile_slowest.py` to translate `--threads N` to `--jobs N` (`~0.15–0.5M` instr/file). For per-case win rate, use the `Heavy >= 100M instr` subset (`n = 20`).

| Checker / Mode | Pass / Measured | Total `instructions:u` (`virt s`) | Total Wall | `p50` / `p90` / `p99` / `max` | Max Peak RSS | Heavy (`n=20`) vs `leck` |
| :--- | :---: | ---: | ---: | :---: | ---: | :--- |
| `sieve_863df71` 4T | `238/238` | `98.009B` (`16.33s`) | `19.71s` | `11.38 / 18.36 / 810 / 11,330 ms` | `3,209.2 MiB` | — |
| **`sieve_80751db` 4T** | `238/238` | **`109.232B` (`18.21s`)** | `21.96s` | `11.29 / 18.19 / 920 / 11,402 ms` | `3,284.1 MiB` | instr `14/20` (`1.240×` gm), wall `13/20` (`1.174×`) |
| `sieve_pr318` 4T | `238/238` | `121.810B` (`20.30s`) | **`13.87s`** | `11.38 / 18.06 / 910 / 3,510 ms` | **`865.3 MiB`** | instr `13/20` (`1.178×` gm), wall `14/20` (`1.275×`) |
| `leck_v055` 4T | `238/238` | `114.344B` (`19.06s`) | `16.83s` | `11.04 / 19.47 / 1,890 / 4,110 ms` | `978.4 MiB` | baseline |
| **`sieve_80751db` 1T** | `238/238` | **`104.015B` (`17.34s`)** | `23.59s` | `9.04 / 16.58 / 2,530 / 11,420 ms` | `3,276.2 MiB` | — |
| `sieve_pr318` 1T | `238/238` | `117.065B` (`19.51s`) | **`15.61s`** | `9.05 / 17.01 / 2,540 / 3,550 ms` | **`815.0 MiB`** | — |
| `leck_v055` 1T | `238/238` | `111.961B` (`18.66s`) | `19.11s` | `9.80 / 20.99 / 2,320 / 4,030 ms` | `1,019.0 MiB` | — |

Key Arena-238 4T case breakdown (`instructions:u / wall / peak RSS`):

| Case | `sieve_863df71` | `sieve_80751db` | `sieve_pr318` | `leck_v055` |
| :--- | :---: | :---: | :---: | :---: |
| `good/perf/magma-list-deep-n36` | `29.01B / 11.33s / 3,209M` | `29.25B / 11.40s / 3,284M` | `39.80B / 3.51s / 156M` | `42.57B / 4.11s / 108M` |
| `good/perf/magma-list-deep-n21` | `1.82B / 0.66s / 322M` | `1.82B / 0.60s / 306M` | `4.54B / 0.44s / 144M` | `3.69B / 0.37s / 97M` |
| `good/perf/magma-list-pair-n21` | `9.78B / 0.94s / 148M` | `9.61B / 0.92s / 156M` | `9.61B / 0.91s / 132M` | `11.22B / 1.26s / 97M` |
| `good/perf/grind-field-kernel-cancel` | `23.99B / 0.68s / 558M` | `24.68B / 0.67s / 392M` | `24.68B / 0.68s / 368M` | `20.03B / 0.82s / 297M` |
| `bad/perf/short-circuit-and-bad` | `7.80B / 0.73s / 192M` | `18.48B / 3.11s / 866M` | `17.89B / 3.06s / 865M` | `5.05B / 1.85s / 978M` |
| `bad/perf/ite-taken-branch-bad` | `0.87B / 0.12s / 176M` | `3.19B / 0.32s / 176M` | `3.18B / 0.32s / 168M` | `4.94B / 1.89s / 944M` |
| `bad/perf/proj-applied-struct-arg-bad` | `6.71B / 0.34s / 346M` | `6.55B / 0.25s / 341M` | `6.55B / 0.24s / 322M` | `3.09B / 0.19s / 299M` |
| `bad/perf/unfold-before-literal-bad` | `4.44B / 0.45s / 150M` | `2.17B / 0.24s / 148M` | `2.17B / 0.24s / 152M` | `1.03B / 0.17s / 137M` |
| `good/perf/unfold-before-literal-fallback` | `0.02B / 0.01s / 50M` | `0.02B / 0.01s / 48M` | `0.02B / 0.02s / 50M` | `6.24B / 0.34s / 360M` |
| `good/perf/gf3-matrix-product` | `4.91B / 0.81s / 168M` | `4.91B / 0.82s / 176M` | `4.91B / 0.84s / 202M` | `9.45B / 2.31s / 577M` |

### Full 10/10 Large NDJSON + 2 `eta-struct` 4-Way A/B (`IND-102`, Direct Binary, No Wrapper)

All 10/10 large corpora return **`rc = 0` (`ACCEPTED`)** across all 4 checkers — **all 5 upstream v1 `41d90a1` failures (`navier-stokes-euler` `✋`, `cedar` `💥`, `mathlib` `💥`, `con-leche` `⌛`, `cslib` `⌛`) are resolved**. `8/10` inputs match `bench_data/manifests/issue238-3efc637b/sources.json` byte-for-byte; `con-leche` (`1,556,173,625 B` vs `701,947,717 B`, full `ConLecheTests` superset at `cd2eceab2e9b` because upstream `export-decls` referenced renamed `ConLeche.no_proof_of_False`) and `cslib` (`2,500,956,516 B` vs `2,500,956,112 B`, `+404 B` at `e60b7760d630`) are the exact same files for all 4 checkers.

#### `-j 4` (3× median `[min..max]`, except `magma-string-pair-n9` & `eta-struct-*` 1×)

| Corpus (Size, `sources.json` SHA-256) | v1 `41d90a1` | `sieve_80751db` (`wall / instr / RSS`) | `sieve_pr318` (`wall / instr / RSS`) | `leck_v055` (`wall / instr / RSS`) | `pr318` vs `leck` (`wall / instr / RSS`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `init` (`332 MiB`, exact) | `31.5s` | `2.10s [2.05..2.10]` / `22.98B` / `526M` | `2.01s [1.96..2.06]` / `22.49B` / `494M` | `1.99s [1.98..2.01]` / `22.42B` / `489M` | `+1.0%` / `+0.3%` / `1.01×` |
| `std` (`557 MiB`, exact) | `82.1s` | `3.51s [3.50..3.53]` / `38.04B` / `561M` | `3.42s [3.35..3.70]` / `37.06B` / `549M` | `3.38s [3.37..3.39]` / `37.51B` / `506M` | `+1.2%` / **`-1.2%`** / `1.09×` |
| `cedar` (`863 MiB`, exact) | `💥` | `5.29s [5.29..5.43]` / `59.08B` / `672M` | **`5.15s [5.10..5.25]` / `57.67B`** / `663M` | `5.29s [5.15..5.44]` / `60.20B` / `606M` | **`-2.6%` / `-4.2%`** / `1.09×` |
| `con-leche`* (`1.45 GiB`, full module) | `⌛` | `9.54s [9.32..9.62]` / `112.34B` / `894M` | **`8.96s [8.93..9.25]` / `110.05B`** / `898M` | `9.64s [9.48..9.65]` / `120.27B` / `779M` | **`-7.1%` / `-8.5%`** / `1.15×` |
| `cslib`* (`2.33 GiB`, `+404 B`) | `⌛` | `14.58s [14.41..14.87]` / `143.99B` / `1,356M` | **`14.16s [14.05..14.27]` / `139.82B`** / `1,356M` | `14.28s [14.18..14.44]` / `144.97B` / `920M` | **`-0.8%` / `-3.6%`** / `1.47×` |
| `mathlib` (`5.89 GiB`, exact) | `💥` | `38.38s [38.22..38.67]` / `399.51B` / `3,279M` | **`36.83s [36.25..36.86]` / `388.70B`** / `3,248M` | `38.18s [38.17..38.56]` / `398.06B` / `1,659M` | **`-3.5%` / `-2.4%`** / `1.96×` 🔴 |
| `navier-stokes-euler` (`1.45 GiB`, exact) | `✋` | `8.41s [8.40..8.44]` / `89.41B` / `1,210M` | `8.07s [7.99..8.18]` / `87.89B` / `1,198M` | `7.95s [7.90..8.41]` / `84.80B` / `801M` | `+1.5%` / `+3.7%` / `1.49×` |
| `reachability` (`18 MiB`, exact) | `11.4s` | **`0.60s [0.60..0.60]`** / `14.79B` / `517M` | **`0.60s [0.59..0.60]`** / `14.78B` / `494M` | `1.21s [1.19..1.21]` / `13.91B` / `335M` | **`-50.4%`** / `+6.3%` / `1.47×` |
| `magma-string-n4` (`17 MiB`, exact) | `1.64s` | `3.40s` / `36.35B` / `284M` | `3.36s` / `36.33B` / `264M` | **`0.13s` / `1.32B`** / `263M` | `25.8×` / `27.4×` 🔴 |
| `magma-string-pair-n9` (`17 MiB`, exact) | `2.78s` | `47.60s` / `522.00B` / `594M` | `48.31s` / `521.75B` / `605M` | **`0.30s` / `2.62B`** / `263M` | `161×` / `199.5×` 🔴 |
| `eta-struct-major-no-whnf` (`🤷`) | `⌛` | `rc=0`, `<0.01s` / `0.002B` | `rc=0`, `<0.01s` / `0.002B` | `rc=0`, `<0.01s` / `0.003B` | exact parity |
| `eta-struct-major-and-no-whnf` (`🤷`) | `⌛` | `rc=1`, `<0.01s` / `0.002B` | `rc=1`, `<0.01s` / `0.002B` | `rc=1`, `<0.01s` / `0.002B` | exact parity (`either`) |

- **Pre-Phase-0 (`863df71`) vs Post-Phase-0 (`80751db`) at `-j 4`** (measured `IND-001`–`IND-007` cost): `mathlib` `38.34s / 398.63B` → `38.38s / 399.51B` (**`+0.10%` wall / `+0.22%` instr**); `cslib` `14.64s / 143.79B` → `14.58s / 143.99B` (`-0.41%` / `+0.14%`); `navier-stokes-euler` `8.61s / 89.29B` → `8.41s / 89.41B` (`-2.32%` / `+0.13%`); `reachability` `0.60s / 15.11B` → `0.60s / 14.79B` (`-2.07%` instr); `init` `2.02s / 22.94B` → `2.10s / 22.98B` (`+0.17%` instr); `magma-string-n4` `1.05s / 10.91B` → `3.40s / 36.35B` (**`3.33×` instr**, from removing `ite`/`dite`/`List.*`); `magma-string-pair-n9` `49.40s / 536.12B` → `47.60s / 522.00B` (`-2.63%` instr — regression predates `IND-001`).

#### `-j 1` Single-Thread Summary (3× median, `magma-string-pair-n9` 1×)

| Corpus | `sieve_80751db` (`wall / instr / RSS`) | `leck_v055` (`wall / instr / RSS`) | RSS Ratio (`sieve / leck`) |
| :--- | :---: | :---: | :---: |
| `init` | `5.67s` / `22.72B` / `308.2M` | `5.48s` / `21.75B` / `211.1M` | `1.46×` |
| `std` | `9.82s` / `37.58B` / `446.6M` | `9.99s` / `36.97B` / `272.3M` | `1.64×` |
| `cedar` | `14.61s` / `58.71B` / `553.5M` | `15.41s` / `60.15B` / `341.5M` | `1.62×` |
| `con-leche`* | `27.29s` / `111.82B` / `877.5M` | `28.96s` / `119.57B` / `465.4M` | `1.89×` |
| `cslib`* | `41.11s` / `143.36B` / `1,331.9M` | `41.92s` / `144.16B` / `659.7M` | `2.02×` |
| `mathlib` | `114.05s` / `397.24B` / `3,181.7M` | `116.80s` / `396.77B` / `1,483.2M` | **`2.15×`** |
| `navier-stokes-euler` | `23.97s` / `87.19B` / `1,038.5M` | `22.83s` / `83.56B` / `460.8M` | **`2.25×`** |
| `reachability` | `1.55s` / `14.71B` / `196.6M` | `1.69s` / `13.81B` / `157.0M` | `1.25×` |
| `magma-string-n4` | `3.55s` / `36.23B` / `174.2M` | `0.29s` / `1.12B` / `137.0M` | `1.27×` |
| `magma-string-pair-n9` | `48.10s` / `521.84B` / `593.9M` | `0.44s` / `2.42B` / `157.0M` | `3.78×` |

### `IND-103` Written Decision (`compute.rs`, Peak RSS Attribution, and `PR #318`)

1. **`compute.rs` shortcuts — KEEP unpinned shortcuts removed**:
   - **Measured**: Removing unpinned `dite`/`ite`/`List.*` (`IND-001`) plus all other Phase 0 fixes changed full `mathlib` by only `+0.10%` wall / `+0.22%` instructions, while regressing `magma-string-n4` (`3.33×` instr), `short-circuit-and-bad` (`2.37×` instr, `4.26×` wall, `4.51×` RSS), and `ite-taken-branch-bad` (`3.67×` instr).
   - **Inferred (static diff vs `leck`)**: `magma-string-pair-n9`'s `199.6×` gap (`522.0B` vs `2.62B`) is **not** caused by `IND-001` or missing `String` shortcuts (`leck` has zero `String` shortcuts). `Sieve` only caches 0-free-var closed terms (`self.s.closed`), whereas `leck` keeps a single-free-var call-by-need cache (`captured: Map<(E, T), T>`, `~35 LOC`, zero prelude TCB), preventing `let vals := extractDigits s` from re-evaluating `32,805+` times and exhausting the 2B compute fuel.
   - **Decision**: (a) **Never** restore name-only / symbolic-probe `ite`/`dite`/`List.*` shortcuts. (b) In Phase 2, add the zero-prelude-TCB `captured: Map<(E, T), T>` single-free-var thunk cache. (c) Only restore `ite`/`dite`/`List.*` if gated by `leck`-style **transitive SHA-256 pinning** of the defining declarations (or separately tune `separated()`'s 30M fuel gate for `short-circuit-and-bad`). (d) Retain `nat_fast.rs` pending a dedicated ablation.
2. **Peak RSS `1.6×–2.25×` gap at `-j 1` — root cause (inferred from source inspection, corroborated by `-j 1` scaling)**:
   - Linear fit on `init`–`cslib` (`-j 1`): `Sieve ≈ 155.0 + 0.481 × file_MiB` vs `leck ≈ 151.5 + 0.209 × file_MiB` (predicting a `+1,641 MiB` gap on `6,033 MiB` `mathlib`; measured `+1,698.5 MiB`). Both use `mimalloc 0.1.52` / `libmimalloc-sys 0.1.49` (v3) and retain theorem proofs on NDJSON.
   - **#1 Dual-representation overlap (`~+16 B/expr`)**: `check_arena_v2_consuming` calls `OwnedProgram::from_arena()` (`crates/flk-kernel/src/lib.rs:2421`), allocating `owned.exprs` (`8 B/expr`) while `GlobalArena::expr_hot` (`16 B/expr`) + `expr_uses` (`2 B/expr`) remain 100% live (`26 B/expr` vs `leck`'s single `10 B/expr`); `release_expr_hot_and_tables()` only runs at line `2441`.
   - **#2 `mimalloc` v3 `1000 ms` delayed arena purge + `/ 59` pre-sizing**: `expr_hot` (`≤ 2 GiB`) lives in mimalloc v3 arenas whose freed slices wait `1000 ms` before `MADV_DONTNEED`, and `est_exprs = byte_len / 59` (vs `leck`'s `/ 52`) can trigger `2×` `realloc` doubling on smaller corpora with shorter IDs (`init`/`std`/`cedar`).
   - **#3 Throwaway `GlobalArena` tables + uninterned `NameNode::Str`**: `cold_binders` (`8 B/binder`), un-deduplicated `cold_levels`, `Decl` (`88 B/decl` vs `28 B`), unused `decl_meta` (`16 B/decl`), over-sized `decl_by_name` (`18 MiB`), and uninterned `Box<str>` per `NameNode` (`~40 B/name`) + retained `name_table` (`~32 MiB` on `mathlib`).
   - **Decision**: Prioritize **direct NDJSON → `OwnedProgram` streaming decode** (already tracked by `#326`), plus testing `/ 52` pre-sizing, `MIMALLOC_PURGE_DELAY=0` (or `mimalloc` v2 `10 ms` purge delay), and `Name` segment interning + `name_table` pruning.
3. **PR `#318` trade-off (measured)**:
   - On large real corpora (`-j 4`), PR `#318` wins across the board vs `80751db` (`mathlib` `-4.0%` wall / `-2.7%` instr / `-4.9%` user; beats `leck_v055` on `cedar`, `con-leche`, `cslib`, and `mathlib` on both wall and instructions) and cuts Arena-238 concurrent wall `3.05×` (`12.45s → 4.08s`) and `magma-list-deep-n36` RSS `21×` (`3,284 → 156 MiB`).
   - **Known negative trade-off**: keeping `magma-list-deep-n36` / `n21` in the GC'd compute machine increases retired `instructions:u` (`n36` `29.25B → 39.80B`, `n21` `1.82B → 4.54B`), raising total sequential Arena-238 instructions from `109.23B` to `121.81B` (`+11.5%`, above `leck`'s `114.34B`), even though wall drops `21.96s → 13.87s` and `n36` stays below `leck`'s `42.57B`.

---

## v2 Unified-Val `.olean` Ledger (`48c-goldbach-ci-xupt`, Lean 4.36.0, 2026-12-16)

> **Caveat**: Binary `.olean` format at `-j 16` (default `OleanLibrary` policy; skips `unsafe` declarations and includes no NDJSON parsing). **Not** directly comparable to the Arena NDJSON virtual-time table above. No JSON artifact is archived in `bench_data/` yet (`IND-101`–`IND-103`). Note also that `2026-12-17` static audit identified `IND-001`–`IND-004` P0 bugs in this revision range; re-measure after Phase 0.

Same-machine progression on `goldbach-ci-xupt` (48C / 251 GiB Linux x86_64, `rustc 1.100.1`, Lean 4.36.0 `.olean` corpus, all `ACCEPTED`, Guard-Mutation `63/63 KILLED`, Arena-238 `238/238 PASS`):

| Workload | B0 (`583bdca`) | B1 (`883217f`) | B2.1 (`a9f1b30`) | B3.1 (`c0d8b88`) |
| :--- | :---: | :---: | :---: | :---: |
| `Init` eager `-j 4` | `2.14s / 685 MiB` | `1.95s` | `2.00s / 582 MiB` | **`1.87s / 552 MiB`** |
| `Init` eager `-j 16` | `0.99s / 1,421 MiB` | `0.91s` | `0.87s / 1,443 MiB` | **`0.86s / 1,391 MiB`** |
| `Batteries` eager `-j 16` (`#310`) | `1.44s / 1,653 MiB` | — | `1.37s / 1,603 MiB` | **`1.37s / 1,523 MiB`** |
| `Mathlib` eager `-j 16` (11,125 mods) | `14.04s / 6,284 MiB` | `13.25s / 6,239 MiB` | `11.76s / 5,153 MiB` | **`11.94s / 5,135 MiB`** (`user 141.0s`) |
| `Mathlib --lazy-proofs -j 16` | `88.47s / 3,242 MiB` | — | `40.22s / 3,368 MiB` | **`41.93s / 3,143 MiB`** (`2.1×` vs B0) |
| `Goldbach Main` eager `-j 16` (11,928 mods) | `23.98s / 10,277 MiB` | `22.65s / 10,166 MiB` | `20.73s / 7,016 MiB` | **`21.12s / 7,021 MiB`** (`-3.26 GiB`) |
| `Goldbach Main --lazy-proofs -j 16` | `107.4s` (B2) | — | `59.83s / 3,502 MiB` | **`61.43s / 3,514 MiB`** (`3.0×` lower RSS) |
| `Mathlib .flksnap` (922 MB) SAVE / LOAD / VERIFY | ~6–9 GiB OOM | — | **`45.1s / 3,167 MiB`** / **`4.91s / 1,693 MiB`** / **`7.61s / 1,707 MiB`** | — |

- **Post-Phase-0 `.olean` smoke (`3edc106`, same host, `--release -j 16 --allow-unsafe`, single-run, all `exit=0`)**: `Init` `0.86s / 1,414.7 MiB` (`user 9.40s`); `Batteries` `1.36s / 1,519.0 MiB` (`user 14.18s`); `Mathlib` eager `11.87s / 5,133.7 MiB` (`user 143.98s`), `--lazy-proofs` `41.74s / 3,095.9 MiB` (`user 231.30s`); `Goldbach Main` eager `20.73s / 7,043.1 MiB` (`user 228.13s`).

---

## Arena 238 & `.olean.private` Milestone Ledger

| Timestamp (UTC) | Label | Commit | Host | Arena 238 (`bad`/`unsound`/`good`) | Arena Wall | `p50` / `p90` | `Init.Prelude` (8T vs `leck --fresh`) | `Init.Core` (8T vs `leck --fresh`) |
| :--- | :--- | :---: | :--- | :---: | ---: | :---: | :---: | :---: |
| `2026-12-08T03:15:00Z` | `M3-Demo2-48c-baseline` | `93dcc35` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `60.04s` | `5.04ms / 1042.7ms` | `0.109s` vs `0.72s` (**6.61×**) | `0.176s` vs `1.05s` (**5.97×**) |
| `2026-12-08T04:11:12Z` | `M4-Infra-Flywheel-48c` | `cedc9a1` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `62.53s` | `4.89ms / 1222.0ms` | — | — |
| `2026-12-08T06:31:01Z` | `M4-Wave1-48c` | `a3d5954` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `62.60s` | `2.15ms / 180.9ms` | — | — |
| `2026-12-08T10:30:13Z` | `M4-Wave2a-48c` | `96990a9` | `48c-linux-x86_64` | `98 / 0 / 140` ✅ | `26.46s` | `2.33ms / 28.7ms` | `0.068s` vs `0.715s` (**10.51×**) | `0.112s` vs `1.064s` (**9.50×**) |
| `2026-12-08T13:08:49Z` | `M4-Wave2b-32c` | `239e9ca` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | `8.59s` | `1.24ms / 12.8ms` | — | — |
| `2026-12-08T15:34:34Z` | `M5-Checkpoint08-32c` | `d394fd4` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | `8.78s` | `1.28ms / 11.5ms` | — | — |
| `2026-12-09T05:59:08Z` | `M5-CP08-48c-same-machine` | `d394fd4` | `48c-xeon-5118-linux-x86_64` | `98 / 0 / 140` ✅ | `17.08s` (`-j 4`, 8 jobs) | `3.61ms / 15.6ms` | — | — |
| `2026-12-09T05:59:29Z` | `M5-WaveA-118-48c-same-machine` | `90810e7` | `48c-xeon-5118-linux-x86_64` | `98 / 0 / 140` ✅ | `21.44s` (`-j 4`, 8 jobs) | `3.64ms / 15.2ms` | — | — |
| `2026-12-09T14:23:00Z` | `M5-PR289-32c-same-machine` | `2292476` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | `7.87s` (`-j 4`, 8 jobs) | `2.37ms / 9.93ms` | — | — |
| `2026-12-09T18:02:00Z` | `M5-PR252-Issue171-32c-same-machine` | `174fbb2` | `32c-sa5-8xlarge64-linux-x86_64` | `98 / 0 / 140` ✅ | **`3.31s`** (`-j 4`, 8 jobs) | `2.36ms / 10.54ms` | — | — |
| `2026-12-17T09:01:43Z` | `P1-v2-80751db-xupt-48c-baseline` | `80751db` | `48c-goldbach-ci-xupt-linux-x86_64` | `98 / 0 / 140` ✅ | `12.45s` (`-j 4`, 8 jobs) | `11.29ms / 18.19ms` (perf-wrapped) | — | — |

---

## Canonical Same-Machine 32C Linux 3-Way A/B: CP08 (`d394fd4`) vs PR #289 (`2292476`) vs M5 `#171` HEAD (`174fbb2`)

> **Latest canonical baseline (`origin/main @ 174fbb2`)**: Incorporates `#216` (PR `#276`), `#287` (PR `#288`), `#249` (PR `#282` input anti-ambiguity + `--verify-builtins`, zero `mmap`), `#248` (PR `#291` 2-layer TCB isolation, `#![forbid(unsafe_code)]` library core, `wasm32` zero-I/O CI gate), `#250` (PR `#292` multi-oracle NDJSON quorum + Linux Landlock/seccomp `--sandbox-dir`), and **`#171` (PR `#252` Value-domain `is_def_eq_val` + compact 24-byte `NbeVal`)**.

- **Host**: `32c-sa5-8xlarge64-linux-x86_64` (16C/32T AMD EPYC 9754, 61 GiB RAM, Ubuntu 24.04 Linux `6.8.0-139-generic` x86_64, `rustc 1.100.1`, `perf_event_paranoid = 1`, 100.00% hardware `instructions:u` coverage, 0 measurement errors).
- **Binaries**: All three built on this exact host via `cargo build --release --locked --offline` in isolated target directories:
  - CP08 (`d394fd407218`): SHA-256 `a770ad2f58986406ce1cf51ce0d086606d2a9d8d64f7241d74437113d9e96076`
  - PR #289 (`229247660fee`): SHA-256 `ad710966172d76ed8505559e78d79916a02bc1f507ce5b6054ccd111f0501498`
  - **HEAD (`174fbb27bcd5`, PR #252 / `#171`)**: SHA-256 `ccaa4ed408d5a31c0f7bcb33321e73144fbb521197143fe18f0d189e2e25f54b`
- **Canonical Artifacts**:
  - Structured 238-case 3-way A/B report: `bench_data/baselines/m5_pr252_32c_3way_ab.json`
  - HEAD 4T parallel (`jobs=8`): `bench_data/baselines/m5_head_32c_arena238.json`
  - HEAD 4T sequential (`jobs=1`): `bench_data/baselines/m5_head_32c_profile238_4t.json`
  - HEAD 1T sequential (`jobs=1`): `bench_data/baselines/m5_head_32c_profile238_1t.json`
  - Tightened 32C budget (`1.25×` headroom): `bench_data/budgets/m5_32c_default.json`
  - Lean 4.36.0 `.olean` eager vs lazy RSS (`Init`/`Std`/`Lean`): `bench_data/baselines/m5_head_32c_olean_lazy_rss.json`

### Suite-Level 3-Way Summary (Same-Machine 32C AMD EPYC 9754, 238/238 PASS, 0 Unsound)

| Mode | Metric | CP08 (`d394fd4`) | PR #289 (`2292476`) | **HEAD (`174fbb2`)** | Delta (`174fbb2` vs CP08 / vs PR #289) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **4T Parallel** (`--threads 4 --jobs 8`) | Full-suite wall | `10.084 s` | `8.107 s` | **`3.311 s`** | **`3.05×` faster** vs CP08 / **`2.45×`** vs PR #289 🟢 |
| **4T Sequential** (`--threads 4 --jobs 1`) | Total wall | `22.510 s` | `20.007 s` | **`9.367 s`** | **`2.40×` faster** vs CP08 / **`2.14×`** vs PR #289 🟢 |
| **4T Sequential** | P50 / P90 / P99 / Max | `2.25 / 10.93 / 1855.2 / 8821.0 ms` | `2.31 / 9.57 / 1360.2 / 7414.7 ms` | **`2.36 / 10.54 / 859.8 / 2844.7 ms`** | P99 **`-53.7%`**, Max **`-67.8%`** vs CP08 (`-36.8%` / `-61.6%` vs PR #289) 🟢 |
| **4T Sequential** | Suite Max Peak RSS | `7992.0 MiB` | `628.7 MiB` | **`441.4 MiB`** | **`18.1×` lower peak RSS** (`-94.5%` vs CP08 / `-29.8%` vs PR #289) 🟢 |
| **4T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `251.65B` (`41.941 s`) | `251.00B` (`41.834 s`) | **`108.35B` (`18.059 s`)** | **`2.32×` fewer instructions** (`-56.9%` vs CP08 / `-56.8%` vs PR #289) 🟢 |
| **1T Sequential** (`--threads 1 --jobs 1`) | Total wall | `27.136 s` | `24.662 s` | **`12.291 s`** | **`2.21×` faster** vs CP08 / **`2.01×`** vs PR #289 🟢 |
| **1T Sequential** | P50 / P90 / P99 / Max | `1.80 / 11.99 / 3379.6 / 8815.9 ms` | `1.85 / 10.96 / 4436.0 / 7597.6 ms` | **`1.90 / 13.41 / 1056.6 / 3205.0 ms`** | P99 **`-68.7%`**, Max **`-63.6%`** vs CP08 🟢 |
| **1T Sequential** | Suite Max Peak RSS | `7989.5 MiB` | `626.2 MiB` | **`438.8 MiB`** | **`18.2×` lower peak RSS** (`-94.5%` vs CP08 / `-29.9%` vs PR #289) 🟢 |
| **1T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `236.89B` (`39.482 s`) | `235.02B` (`39.169 s`) | **`100.98B` (`16.829 s`)** | **`2.35×` fewer instructions** (`-57.4%` vs CP08 / `-57.0%` vs PR #289) 🟢 |

### Key-Case Same-Machine 32C 3-Way A/B (`d394fd4` → `2292476` → `174fbb2`, 4T & 1T)

| Case | 4T Wall: CP08 → PR#289 → HEAD | 4T Speedup (vs CP08 / PR#289) | 4T Peak RSS: CP08 → PR#289 → HEAD | 4T Instructions: CP08 → PR#289 → HEAD | 1T Wall: CP08 → PR#289 → HEAD |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `good/perf/magma-list-deep-n36.ndjson` | `8.821s → 7.415s → 1.050s` | **8.40×** / **7.06×** 🟢 | `7992.0 → 73.2 → 54.9 MiB` (**145.6×**) | `86.02B → 87.83B → 12.60B` | `8.816s → 7.598s → 1.057s` |
| `good/perf/magma-list-pair-n21.ndjson` | `1.855s → 4.433s → 2.845s` | `0.65×` / **1.56×** 🟢 | `1719.6 → 628.7 → 441.4 MiB` (**3.9×**) | `17.26B → 24.34B → 18.04B` | `1.872s → 4.436s → 2.851s` |
| `good/perf/grind-field-kernel-cancel.ndjson` | `1.836s → 1.360s → 0.860s` | **2.14×** / **1.58×** 🟢 | `1001.4 → 50.1 → 179.8 MiB` (**5.6×**) | `52.21B → 58.13B → 31.12B` | `5.766s → 5.248s → 3.205s` |
| `good/perf/gf3-matrix-product.ndjson` | `3.461s → 0.511s → 0.510s` | **6.79×** / `1.00×` 🟢 | `3752.5 → 22.2 → 22.8 MiB` (**164.6×**) | `19.73B → 4.46B → 4.38B` | `3.380s → 0.516s → 0.563s` |
| `bad/perf/ite-taken-branch-bad.ndjson` | `1.371s → 1.340s → 0.567s` | **2.42×** / **2.36×** 🟢 | `614.2 → 90.3 → 130.9 MiB` (**4.7×**) | `15.07B → 16.13B → 5.20B` | `1.438s → 1.411s → 0.640s` |
| `good/perf/magma-list-deep-n21.ndjson` | `1.030s → 0.824s → 0.110s` | **9.33×** / **7.47×** 🟢 | `915.7 → 33.7 → 47.3 MiB` (**19.4×**) | `9.95B → 10.16B → 1.20B` | `1.059s → 0.838s → 0.124s` |
| `bad/perf/proj-applied-struct-arg-bad.ndjson` | `0.565s → 0.850s → 0.328s` | **1.72×** / **2.59×** 🟢 | `744.9 → 512.5 → 397.6 MiB` (**1.9×**) | `14.35B → 19.79B → 8.58B` | `0.457s → 0.756s → 0.284s` |
| `bad/perf/unfold-before-literal-bad.ndjson` | `0.444s → 0.661s → 0.432s` | **1.03×** / **1.53×** 🟢 | `252.3 → 184.2 → 137.0 MiB` (**1.8×**) | `4.69B → 6.05B → 4.97B` | `0.440s → 0.654s → 0.429s` |
| `bad/perf/short-circuit-and-bad.ndjson` | `0.494s → 0.554s → 0.675s` | `0.73×` / `0.82×` 🔴 | `340.8 → 96.3 → 142.1 MiB` (**2.4×**) | `5.13B → 5.13B → 4.46B` (**-13.1%**) | `0.568s → 0.617s → 0.694s` |
| `bad/perf/proj-applied-struct-bad.ndjson` | `0.289s → 0.417s → 0.288s` | `1.01×` / **1.45×** 🟢 | `252.9 → 158.1 → 140.4 MiB` (**1.8×**) | `2.58B → 3.39B → 2.87B` | `0.289s → 0.406s → 0.278s` |
| `good/perf/magma-list-pair-n7.ndjson` | `0.209s → 0.286s → 0.171s` | **1.22×** / **1.68×** 🟢 | `178.8 → 99.9 → 70.6 MiB` (**2.5×**) | `1.86B → 2.28B → 1.62B` | `0.207s → 0.291s → 0.177s` |
| `good/perf/grind-ring-5.ndjson` | `0.363s → 0.413s → 0.307s` | **1.18×** / **1.35×** 🟢 | `31.0 → 30.0 → 31.2 MiB` (`1.0×`) | `6.42B → 6.13B → 4.35B` | `0.691s → 0.654s → 0.498s` |
| `good/perf/shared-subterm.ndjson` | `0.714s → 0.012s → 0.271s` | **2.63×** / `0.045×` 🔴 | `7.5 → 8.0 → 36.6 MiB` (`0.2×`) | `7.71B → 0.09B → 2.35B` | `0.715s → 0.011s → 0.269s` |
| `good/perf/ite-taken-branch.ndjson` | `0.084s → 0.065s → 0.057s` | **1.47×** / **1.13×** 🟢 | `16.8 → 17.8 → 19.0 MiB` (`0.9×`) | `1.40B → 1.06B → 0.91B` | `0.181s → 0.136s → 0.125s` |
| `good/init-prelude.ndjson` | `0.039s → 0.032s → 0.032s` | **1.21×** / `1.00×` 🟢 | `15.3 → 16.0 → 17.0 MiB` (`0.9×`) | `0.66B → 0.53B → 0.49B` | `0.088s → 0.070s → 0.072s` |

**Honest Regression & Caveat Disclosure (`174fbb2`)**:
- **Coverage boundary**: Local 238 corpus matches **45 / 55** official Arena reference paths (excludes 10 external large libraries pinned in `bench_data/manifests/issue238-3efc637b/sources.json`).
- **`good/perf/shared-subterm.ndjson` regression vs PR #289**: Wall time moved from `0.012s` (`0.09B` ins) at `2292476` to `0.271s` (`2.35B` ins) at `174fbb2` (`36.6 MiB` RSS) because value-domain `is_def_eq_val` bypasses the previous syntactic `ExprId` memo hit on deeply shared DAG subterms (still `2.63×` faster than CP08's `0.714s`). Tracked for value-closure DAG caching follow-up.
- **`bad/perf/short-circuit-and-bad.ndjson` wall vs instructions**: 4T wall moved `0.554s → 0.675s` (`0.82×`) even though retired `instructions:u` dropped `-13.1%` (`5.13B → 4.46B`), pointing to cache-miss / branch latency sensitivity on its 3.98 MB payload.
- **`good/perf/magma-list-pair-n21.ndjson`**: Recovered `1.56×` vs PR #289 (`4.433s → 2.845s`, `441.4 MiB` vs `1,719.6 MiB` CP08), though still `0.65×` vs CP08's `1.855s` wall (`18.04B` vs `17.26B` ins).

### 10-Checker Arena Leaderboard (`174fbb2`, 45 / 55 Common Cases — All 10 Checkers Disclosed)

> Reference: `bench_data/baselines/arena_leaderboard_ref.json` (45 matched / 10 unmatched large libraries). Both Local 4T Wall (mixed-metric) and Same-Metric Virtual (`instructions:u / 6e9`) are shown below across all 10 competitors.

| Checker | Local 4T Wall (`9.367s`) Wins / Geomean / Total | Same-Metric Virtual 4T (`18.059s`) Wins / Geomean / Total | Virtual 4T Heavy (18) Wins / Geomean / Total | Virtual 4T Tiny (23) Wins / Geomean | Same-Metric Virtual 1T (`16.829s`) Geomean / Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `official` | `44/45` (`97.8%`) · **25.85×** / **25.13×** | `44/45` (`97.8%`) · **21.98×** / **12.46×** | `17/18` (`94.4%`) · **8.06×** / **9.53×** | `23/23` (`100%`) · **56.02×** | **26.81×** / **13.34×** |
| `con-ron` | `44/45` (`97.8%`) · **18.43×** / **17.48×** | `44/45` (`97.8%`) · **15.67×** / **8.66×** | `17/18` (`94.4%`) · **5.12×** / **6.42×** | `23/23` (`100%`) · **43.85×** | **19.11×** / **9.28×** |
| `nanoda` | `34/45` (`75.6%`) · **8.24×** / **20.97×** | `35/45` (`77.8%`) · **7.01×** / **10.40×** | `17/18` (`94.4%`) · **5.13×** / **7.73×** | `14/23` (`60.9%`) · **8.77×** | **8.55×** / **11.13×** |
| `alien` | `42/45` (`93.3%`) · **6.05×** / **18.36×** | `34/45` (`75.6%`) · **5.14×** / **9.10×** | `8/18` (`44.4%`) · **1.44×** / **6.49×** | `23/23` (`100%`) · **17.60×** | **6.27×** / **9.75×** |
| `pestka` | `34/45` (`75.6%`) · **2.12×** / **6.13×** | `32/45` (`71.1%`) · **1.80×** / **3.04×** | `8/18` (`44.4%`) · **1.26×** / **2.23×** | `22/23` (`95.7%`) · **2.44×** | **2.20×** / **3.25×** |
| `mathgraph` | `21/45` (`46.7%`) · **1.40×** / **3.47×** | `17/45` (`37.8%`) · **1.19×** / **1.72×** | `11/18` (`61.1%`) · **1.10×** / **1.44×** | `5/23` (`21.7%`) · **1.43×** | **1.45×** / **1.84×** |
| `gruszka` | `15/45` (`33.3%`) · **1.03×** / **1.84×** | `17/45` (`37.8%`) · `0.88×` / `0.91×` | `4/18` (`22.2%`) · `0.47×` / `0.70×` | `12/23` (`52.2%`) · **1.50×** | **1.07×** / `0.98×` |
| `kefir` | `21/45` (`46.7%`) · `0.92×` / **1.63×** | `17/45` (`37.8%`) · `0.78×` / `0.81×` | `6/18` (`33.3%`) · `0.68×` / `0.80×` | `10/23` (`43.5%`) · `0.84×` | `0.95×` / `0.86×` |
| `rpylean` | `12/45` (`26.7%`) · `0.73×` / **4.34×** | `10/45` (`22.2%`) · `0.62×` / **2.15×** | `3/18` (`16.7%`) · `0.41×` / **1.81×** | `7/23` (`30.4%`) · `0.98×` | `0.76×` / **2.30×** |
| `nano-lean` | `9/45` (`20.0%`) · `0.64×` / **1.90×** | `7/45` (`15.6%`) · `0.55×` / `0.94×` | `4/18` (`22.2%`) · `0.39×` / `0.65×` | `3/23` (`13.0%`) · `0.77×` | `0.66×` / **1.01×** |

- **Highlights**: Under **Local 4T Wall (`9.367s`)**, `174fbb2` beats **all 10/10 Arena checkers in total time** (`1.63×–25.13×`). Under **Same-Metric Virtual 4T (`18.059s`)**, `174fbb2` beats **6/10 checkers on Heavy geomean & total** (`official` `8.06×`/`9.53×`, `nanoda` `5.13×`/`7.73×`, `con-ron` `5.12×`/`6.42×`, `alien` `1.44×`/`6.49×`, `pestka` `1.26×`/`2.23×`, `mathgraph` `1.10×`/`1.44×`) and beats `rpylean` `2.15×` in total time; under **Same-Metric Virtual 1T (`16.829s`)**, it beats **8/10 checkers in total time** (including `nano-lean` `1.01×`) and **all 10/10 checkers on Tiny geomean (`1.06×–76.83×`)**, while still trailing `gruszka` (`0.98×` total / `0.51×` Heavy geomean), `kefir` (`0.86×` / `0.74×`), `rpylean` (`0.45×` Heavy geomean), and `nano-lean` (`0.42×` Heavy geomean) on heavy `magma-*`/`grind-*` workloads. Sole loss vs `official` across all 45 cases is `good/perf/shared-subterm.ndjson` (`0.392s` virtual vs `0.062s`).

### Verified Lean 4.36.0 `.olean` + `.olean.private` Lazy Proof-Reclamation RSS & Security Gates (`174fbb2`, 32C, `-j 4`)

Canonical baseline: `bench_data/baselines/m5_head_32c_olean_lazy_rss.json` (`32c-sa5-8xlarge64-linux-x86_64`, `--threads 4`, `--wave-budget-mib 24`, `end_to_end_streaming_full_proofs_verified`, `unsound = []`):

| Closure | Modules / Decls | Waves | Theorems Verified & Stripped | `safe_checked` (Eager → Lazy) | Eager Peak RSS | Lazy Peak RSS | RSS Drop | Exprs Reclaimed | Eager Wall (`check_s`) → Lazy Wall (`check_s`) |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Init` | `668 / 66,150` | `16` | `45,588` | `66,020 → 66,091` (**+71**) ✅ | `389.1 MiB` | `197.5 MiB` | **-49.2%** | `81.5%` | **`7.296s`** (`5.741s`) → `9.901s` (`5.984s`, `+35.7%`) |
| `Std` | `994 / 111,901` | `27` | `76,428` | `111,689 → 111,787` (**+98**) ✅ | `504.7 MiB` | `258.8 MiB` | **-48.7%** | `77.1%` | **`11.618s`** (`9.125s`) → `17.122s` (`10.607s`, `+47.4%`) |
| `Lean` | `2,419 / 212,552` | `70` | `89,752` | `211,469 → 211,584` (**+115**) ✅ | `972.6 MiB` | `430.8 MiB` | **-55.7%** | `64.3%` | **`15.204s`** (`11.428s`) → `22.824s` (`13.414s`, `+50.1%`) |

- **Same-Machine `.olean` Eager Speedup vs PR #289 (`2292476` → `174fbb2`)**: `Init` `10.47s → 7.30s` (**`1.43×`**), `Std` `15.77s → 11.62s` (**`1.36×`**), `Lean` `20.66s → 15.20s` (**`1.36×`**).
- **`--verify-builtins` Overhead (`Init`, 44/44 Lean 4.36.0 builtin pins)**: `7.303s / 390.0 MiB` (`check_s = 5.754s`, `+0.007s` / `<0.1%` vs Eager `7.296s`), `ACCEPTED`.
- **32C Security & CI Gates (`174fbb2`)**:
  - `scripts/check_guard_mutation.py --jobs 16 --strict`: **`57/57 KILLED`**, `0` survived, `0` errors (`53.084s`).
  - `cargo test --release --locked --test redteam_daemon_m6`: **`36/36 PASS`** (live Linux `6.8.0` Landlock ABI v4 + seccomp-BPF sandbox).
  - `scripts/run_scripts_selftest.py --strict`: **PASS**.
- **Tightened 32C Budget (`bench_data/budgets/m5_32c_default.json`)**: Extracted at `1.25×` headroom (`max_total_wall_s = 11.709 s`, `max_p90_ms = 13.177 ms`, `max_p99_ms = 1074.721 ms`, `max_case_ms = 500.0 ms`, `7` per-case caps `> 500 ms`, down from `10` at `2292476`); `174fbb2` passes both `m5_32c_default.json` and `m4_48c_default.json` with **0 violations**.

---

## Archived Same-Machine 32C Linux A/B: CP08 (`d394fd4`) vs PR #289 (`2292476`)

> **Supersedes the archived `90810e7` 48C snapshot below**: `90810e7` was measured on a pre-merge local branch before Wave-A (`5237e76`) landed; actual merged `5237e76..75558fd` suffered O(N²) `levels_due` GC thrashing (`37.09s` parallel on 32C, `99.50B` instructions on `magma-list-pair-n21`) and a `shared-subterm` cache-harvest regression (`34.8×` slower). PR #289 (`2292476`) fixed all three regressions and is verified directly on the merged `origin/main` SHA below.

- **Host**: `32c-sa5-8xlarge64-linux-x86_64` (16C/32T AMD EPYC 9754, 61 GiB RAM, Ubuntu 24.04 Linux x86_64, `rustc 1.100.1`, `perf_event_paranoid = 1`).
- **Binaries**: All three built on this exact host via `cargo build --release --locked --offline` in isolated target directories:
  - CP08 (`d394fd407218`): SHA-256 `a770ad2f58986406ce1cf51ce0d086606d2a9d8d64f7241d74437113d9e96076`
  - Pre-PR#289 Wave-A HEAD (`75558fd16c68`): SHA-256 `c49045cce16a58ba71a84d02b1074d1eafa67082a15b9910998eaa4724465746`
  - **HEAD (`229247660fee`, PR #289)**: SHA-256 `ad710966172d76ed8505559e78d79916a02bc1f507ce5b6054ccd111f0501498`
- **Canonical Artifacts**:
  - Structured 238-case A/B report: `bench_data/baselines/m5_pr289_32c_cp08_vs_head_ab.json`
  - HEAD 4T parallel (`jobs=8`): `bench_data/baselines/m5_head_32c_arena238.json`
  - HEAD 4T sequential (`jobs=1`): `bench_data/baselines/m5_head_32c_profile238_4t.json`
  - HEAD 1T sequential (`jobs=1`): `bench_data/baselines/m5_head_32c_profile238_1t.json`
  - Tightened 32C budget (`1.25×` headroom): `bench_data/budgets/m5_32c_default.json`
  - Lean 4.36.0 `.olean` eager vs lazy RSS (`Init`/`Std`/`Lean`): `bench_data/baselines/m5_head_32c_olean_lazy_rss.json`

### Suite-Level A/B Summary (Same-Machine 32C AMD EPYC 9754, 238/238 PASS, 0 Unsound)

| Mode | Metric | CP08 (`d394fd4`) | Pre-PR#289 (`75558fd`) | **HEAD (`2292476`)** | Delta (`2292476` vs CP08) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **4T Parallel** (`--threads 4 --jobs 8`) | Full-suite wall | `9.909 s` | `37.088 s` | **`7.866 s`** | **`1.26×` faster** (**`4.71×`** vs `75558fd`) 🟢 |
| **4T Sequential** (`--threads 4 --jobs 1`) | Total wall | `22.732 s` | `57.118 s` | **`19.859 s`** | **`-12.6%` faster** (`1.14×`) 🟢 |
| **4T Sequential** | P50 / P90 / P99 / Max | `2.30 / 10.91 / 1918.8 / 8982.2 ms` | `1.91 / 9.29 / 1820.4 / 35233.5 ms` | **`2.37 / 9.93 / 1351.6 / 7281.3 ms`** | P90 **`-9.0%`**, P99 **`-29.6%`**, Max **`-18.9%`** 🟢 |
| **4T Sequential** | Suite Max Peak RSS | `7991.9 MiB` | `422.5 MiB` | **`628.7 MiB`** | **`12.7×` lower peak RSS** (`-92.1%`) 🟢 |
| **4T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `249.67B` (`41.612 s`) | — | **`251.07B` (`41.846 s`)** | `+0.56%` instructions (near parity at `12.7×` lower RSS) |
| **1T Sequential** (`--threads 1 --jobs 1`) | Total wall | `27.485 s` | — | **`24.440 s`** | **`-11.1%` faster** (`1.12×`) 🟢 |
| **1T Sequential** | Suite Max Peak RSS | `7989.8 MiB` | — | **`626.2 MiB`** | **`12.8×` lower peak RSS** (`-92.2%`) 🟢 |
| **1T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `236.90B` (`39.483 s`) | — | **`235.00B` (`39.167 s`)** | **`-0.80%` fewer instructions** 🟢 |

### Key-Case Same-Machine 32C A/B (CP08 `d394fd4` → HEAD `2292476`, 4T & 1T)

| Case | 4T Wall: CP08 → HEAD | 4T Speedup | 4T Peak RSS: CP08 → HEAD | 4T RSS Drop | 4T Instructions: CP08 → HEAD | 1T Wall: CP08 → HEAD |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| `good/perf/magma-list-deep-n36.ndjson` | `8.982s → 7.281s` | **1.23×** 🟢 | `7991.9 → 73.1 MiB` | **109.3×** 🟢 | `86.02B → 87.83B` | `8.996s → 7.449s` |
| `good/perf/magma-list-pair-n21.ndjson` | `1.919s → 4.540s` | `0.42×` (vs `35.23s` pre-PR#289: **7.76×** 🟢) | `1719.3 → 628.7 MiB` | **2.7×** 🟢 | `17.27B → 24.35B` | `1.914s → 4.608s` |
| `good/perf/gf3-matrix-product.ndjson` | `3.461s → 0.507s` | **6.82×** 🟢 | `3752.2 → 22.4 MiB` | **167.8×** 🟢 | `17.69B → 4.52B` | `3.394s → 0.515s` |
| `good/perf/grind-field-kernel-cancel.ndjson` | `1.805s → 1.288s` | **1.40×** 🟢 | `1000.8 → 50.4 MiB` | **19.9×** 🟢 | `52.22B → 58.13B` | `5.870s → 5.028s` |
| `bad/perf/ite-taken-branch-bad.ndjson` | `1.336s → 1.352s` | `0.99×` | `613.2 → 90.5 MiB` | **6.8×** 🟢 | `15.09B → 16.14B` | `1.438s → 1.433s` |
| `good/perf/magma-list-deep-n21.ndjson` | `1.056s → 0.819s` | **1.29×** 🟢 | `915.9 → 34.0 MiB` | **27.0×** 🟢 | `9.96B → 10.15B` | `1.085s → 0.825s` |
| `bad/perf/proj-applied-struct-arg-bad.ndjson` | `0.594s → 0.799s` | `0.74×` | `745.3 → 512.1 MiB` | **1.5×** 🟢 | `14.34B → 19.79B` | `0.466s → 0.715s` |
| `bad/perf/unfold-before-literal-bad.ndjson` | `0.448s → 0.654s` | `0.69×` | `252.6 → 183.4 MiB` | **1.4×** 🟢 | `4.69B → 6.06B` | `0.445s → 0.650s` |
| `bad/perf/short-circuit-and-bad.ndjson` | `0.479s → 0.565s` | `0.85×` | `340.0 → 96.5 MiB` | **3.5×** 🟢 | `5.15B → 5.13B` | `0.547s → 0.637s` |
| `bad/perf/proj-applied-struct-bad.ndjson` | `0.297s → 0.391s` | `0.76×` | `252.8 → 158.1 MiB` | **1.6×** 🟢 | `2.59B → 3.39B` | `0.292s → 0.394s` |
| `good/perf/magma-list-pair-n7.ndjson` | `0.213s → 0.294s` | `0.72×` | `178.3 → 99.9 MiB` | **1.8×** 🟢 | `1.85B → 2.28B` | `0.208s → 0.295s` |
| `good/perf/grind-ring-5.ndjson` | `0.357s → 0.404s` | `0.89×` | `31.0 → 30.5 MiB` | `1.0×` | `6.41B → 6.13B` | `0.684s → 0.643s` |
| `good/perf/shared-subterm.ndjson` | `0.721s → 0.012s` | **60.95×** 🟢 | `7.0 → 7.8 MiB` | `0.9×` | `7.70B → 0.09B` | `0.694s → 0.011s` |
| `good/perf/ite-taken-branch.ndjson` | `0.098s → 0.064s` | **1.54×** 🟢 | `17.8 → 17.8 MiB` | `1.0×` | `1.41B → 1.05B` | `0.184s → 0.136s` |
| `good/init-prelude.ndjson` | `0.039s → 0.032s` | **1.21×** 🟢 | `14.8 → 16.5 MiB` | `0.9×` | `0.65B → 0.53B` | `0.089s → 0.070s` |

### 10-Checker Arena Leaderboard (`2292476`, 4T, 45 Common Cases — **45/45 vs `official`**)

| Checker | Local 4T Wall Wins / Geomean / Total | Same-Metric Virtual (`instructions:u / 6e9`) Wins / Geomean / Total | Virtual Heavy (17) Wins / Geomean | Virtual Tiny (23) Wins / Geomean |
| :--- | :---: | :---: | :---: | :---: |
| `official` | **`45 / 45` (`100.0%`)** · **24.21×** / **11.48×** | **`45 / 45` (`100.0%`)** · **20.20×** / **5.33×** | `17 / 17` (`100.0%`) · **6.05×** | `23 / 23` (`100.0%`) · **60.21×** |
| `con-ron` | **`45 / 45` (`100.0%`)** · **17.26×** / **7.98×** | **`45 / 45` (`100.0%`)** · **14.40×** / **3.71×** | `17 / 17` (`100.0%`) · **3.82×** | `23 / 23` (`100.0%`) · **47.13×** |
| `nanoda` | `35 / 45` (`77.8%`) · **7.72×** / **9.57×** | `37 / 45` (`82.2%`) · **6.44×** / **4.45×** | `17 / 17` (`100.0%`) · **3.83×** | `16 / 23` (`69.6%`) · **9.42×** |
| `alien` | `41 / 45` (`91.1%`) · **5.67×** / **8.38×** | `34 / 45` (`75.6%`) · **4.73×** / **3.89×** | `7 / 17` (`41.2%`) · **1.02×** | `23 / 23` (`100.0%`) · **18.92×** |
| `pestka` | `32 / 45` (`71.1%`) · **1.98×** / **2.80×** | `33 / 45` (`73.3%`) · **1.65×** / **1.30×** | `7 / 17` (`41.2%`) · `0.86×` | `23 / 23` (`100.0%`) · **2.62×** |
| `mathgraph` | `17 / 45` (`37.8%`) · **1.31×** / **1.59×** | `12 / 45` (`26.7%`) · **1.09×** / `0.74×` | `5 / 17` (`29.4%`) · `0.85×` | `6 / 23` (`26.1%`) · **1.54×** |
| `gruszka` | `13 / 45` (`28.9%`) · `0.97×` / `0.84×` | `18 / 45` (`40.0%`) · `0.81×` / `0.39×` | `4 / 17` (`23.5%`) · `0.34×` | `13 / 23` (`56.5%`) · **1.61×** |
| `kefir` | `19 / 45` (`42.2%`) · `0.86×` / `0.74×` | `16 / 45` (`35.6%`) · `0.72×` / `0.34×` | `5 / 17` (`29.4%`) · `0.50×` | `10 / 23` (`43.5%`) · `0.91×` |
| `rpylean` | `10 / 45` (`22.2%`) · `0.69×` / **1.98×** | `10 / 45` (`22.2%`) · `0.57×` / `0.92×` | `3 / 17` (`17.6%`) · `0.31×` | `7 / 23` (`30.4%`) · **1.05×** |
| `nano-lean` | `8 / 45` (`17.8%`) · `0.60×` / `0.87×` | `5 / 45` (`11.1%`) · `0.50×` / `0.40×` | `2 / 17` (`11.8%`) · `0.29×` | `3 / 23` (`13.0%`) · `0.83×` |

### Verified Lean 4.36.0 `.olean` + `.olean.private` Lazy Proof-Reclamation RSS (`2292476`, 32C, `-j 4`)

Canonical baseline: `bench_data/baselines/m5_head_32c_olean_lazy_rss.json` (`32c-sa5-8xlarge64-linux-x86_64`, `--threads 4`, `--wave-budget-mib 24`, full proof verification `ACCEPTED`, `unsound = []`, Guard-Mutation CI `57/57 KILLED`):

| Closure | Modules / Decls | Waves | Theorems Verified & Stripped | `safe_checked` (Eager → Lazy) | Eager Peak RSS | Lazy Peak RSS | RSS Drop | Exprs Reclaimed | Eager Wall → Lazy Wall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Init` | `668 / 66,150` | `16` | `45,588` | `66,020 → 66,091` (**+71**) ✅ | `397.3 MiB` | `191.3 MiB` | **-51.8%** | `81.5%` | `10.47s → 13.65s` (`+30.5%`) |
| `Std` | `994 / 111,901` | `27` | `76,428` | `111,689 → 111,787` (**+98**) ✅ | `519.2 MiB` | `276.8 MiB` | **-46.7%** | `77.1%` | `15.77s → 21.97s` (`+39.3%`) |
| `Lean` | `2,419 / 212,552` | `70` | `89,752` | `211,469 → 211,584` (**+115**) ✅ | `1089.6 MiB` | `420.9 MiB` | **-61.4%** | `64.3%` | `20.66s → 31.49s` (`+52.4%`) |

- **32C Budget (`bench_data/budgets/m5_32c_default.json`)**: Extracted at `1.25×` headroom (`max_total_wall_s = 24.825 s`, `max_p90_ms = 12.412 ms`, `max_p99_ms = 1689.545 ms`, `10` per-case caps `> 500 ms`); `2292476` passes both `m5_32c_default.json` and `m4_48c_default.json` with **0 violations**.

---

## Archived Same-Machine 48C Linux A/B: CP08 (`d394fd4`) vs Pre-Wave-A Local Branch (`90810e7`, Issue #238)

- **Host**: `48c-xeon-5118-linux-x86_64` (2×12C / 48 logical CPUs, Intel Xeon Gold 5118 @ 2.30 GHz, Linux x86_64).
- **Binaries**: Both built on this exact host via `cargo build --release --locked --offline` in isolated target directories:
  - CP08 (`d394fd407218`): SHA-256 `d880c9b9e181f57253dada67849d7d651d0d1d4f786a7604c8d435b6f7e88735`
  - HEAD (`90810e721efe`): SHA-256 `e7363a4cc1efe5f9bba6b7a4157d1329356c32f4dd6710479d54ca8828a9e165`
- **Artifacts**:
  - Structured A/B report: `bench_data/baselines/m5_issue238_48c_cp08_vs_head_ab.json`
  - HEAD 4T parallel (`jobs=8`): `bench_data/baselines/m5_head_48c_arena238.json`
  - HEAD 4T sequential (`jobs=1`): `bench_data/baselines/m5_head_48c_profile238_4t.json`
  - HEAD 1T sequential (`jobs=1`): `bench_data/baselines/m5_head_48c_profile238_1t.json`
- **Measurement Methodology**:
  - **Wall time & Peak RSS**: `scripts/profile_slowest.py` with `--strict-arena --jobs 1 --timeout 120` (GNU `/usr/bin/time %M`, ~0.6 ms wrapper overhead) for both `--threads 1` and `--threads 4`, plus `scripts/run_arena_bench.py` (`--threads 4 --jobs 8 --timeout 120`) for parallel throughput.
  - **Hardware Instructions (`perf stat`)**: `perf_event_paranoid = 2` allows user-space `instructions:u` with 100% counter coverage and 0 measurement errors across all 238 cases. Because wrapping each process in native `perf stat` adds ~15.5 ms of startup overhead on tiny cases (inflating `p50` from `3.6 ms` to `18.4 ms`), hardware instruction counts were collected in a separate paired `--perf-instructions` pass rather than polluting the clean wall-time baselines.

### Suite-Level A/B Summary (Same-Machine 48C Linux, 238/238 PASS, 0 Unsound)

| Mode | Metric | CP08 (`d394fd4`) | HEAD (`90810e7`) | Delta (HEAD vs CP08) |
| :--- | :--- | ---: | ---: | :--- |
| **4T Parallel** (`--threads 4 --jobs 8`) | Full-suite wall | `17.083 s` | `21.438 s` | **+25.5% slower** (`0.80×`; critical path = `magma-list-deep-n36`) |
| **4T Sequential** (`--threads 4 --jobs 1`) | Total wall | `38.229 s` | `53.910 s` | **+41.0% slower** (`0.71×`) |
| **4T Sequential** | P50 / P90 / P99 / Max | `3.61 / 15.62 / 3562.9 / 15845.4 ms` | `3.64 / 15.16 / 3540.4 / 19260.9 ms` | P50 flat; P90 `-3.0%`; P99 `-0.6%`; Max `+21.5%` |
| **4T Sequential** | Suite Max Peak RSS | `7992.4 MiB` | `483.8 MiB` | **16.5× lower peak RSS** (`-93.9%`) |
| **4T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `216.20B` (`36.033 s`) | `335.02B` (`55.836 s`) | `+55.0%` instructions |
| **1T Sequential** (`--threads 1 --jobs 1`) | Total wall | `46.009 s` | `61.084 s` | **+32.8% slower** (`0.75×`) |
| **1T Sequential** | P50 / P90 / P99 / Max | `3.28 / 19.83 / 4728.8 / 15823.0 ms` | `3.28 / 19.15 / 10644.4 / 19621.2 ms` | P50 flat; P90 `-3.4%`; P99 `+125%` (`grind-cancel` -> `magma-pair-n21`); Max `+24.0%` |
| **1T Sequential** | Suite Max Peak RSS | `7989.9 MiB` | `481.2 MiB` | **16.6× lower peak RSS** (`-94.0%`) |
| **1T Sequential** (`perf` pass) | Total `instructions:u` (`virtual s`) | `205.14B` (`34.189 s`) | `316.54B` (`52.756 s`) | `+54.3%` instructions |

### Key-Case Same-Machine A/B (4T & 1T Wall, Peak RSS, and Hardware Instructions)

| Case | 4T Wall: CP08 → HEAD | 4T Speedup | 4T Peak RSS: CP08 → HEAD | 4T RSS Drop | 4T Instructions: CP08 → HEAD | 1T Wall: CP08 → HEAD |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: |
| `good/perf/magma-list-deep-n36.ndjson` | `15.845s → 19.261s` | `0.82×` 🔴 | `7992.4 → 20.7 MiB` | **385.6×** 🟢 | `73.54B → 121.61B` | `15.823s → 19.621s` |
| `good/perf/magma-list-pair-n21.ndjson` | `3.563s → 15.678s` | `0.23×` 🔴 | `1719.7 → 483.8 MiB` | **3.6×** 🟢 | `14.61B → 44.02B` | `3.197s → 13.566s` |
| `good/perf/gf3-matrix-product.ndjson` | `4.958s → 0.942s` | **5.26×** 🟢 | `3752.2 → 23.1 MiB` | **162.8×** 🟢 | `13.44B → 4.31B` | `4.729s → 1.109s` |
| `good/perf/grind-field-kernel-cancel.ndjson` | `3.055s → 2.708s` | **1.13×** 🟢 | `1002.2 → 21.9 MiB` | **45.9×** 🟢 | `44.88B → 65.80B` | `10.104s → 10.644s` |
| `bad/perf/ite-taken-branch-bad.ndjson` | `2.380s → 3.540s` | `0.67×` 🔴 | `614.9 → 31.7 MiB` | **19.4×** 🟢 | `14.10B → 21.99B` | `2.451s → 3.635s` |
| `good/perf/magma-list-deep-n21.ndjson` | `1.756s → 2.111s` | `0.83×` 🔴 | `916.5 → 12.8 MiB` | **71.6×** 🟢 | `8.54B → 13.63B` | `1.829s → 2.126s` |
| `bad/perf/proj-applied-struct-arg-bad.ndjson` | `0.928s → 1.836s` | `0.51×` 🔴 | `746.0 → 401.2 MiB` | **1.9×** 🟢 | `13.09B → 24.43B` | `0.771s → 1.569s` |
| `bad/perf/unfold-before-literal-bad.ndjson` | `0.781s → 1.646s` | `0.47×` 🔴 | `252.8 → 140.8 MiB` | **1.8×** 🟢 | `4.28B → 7.71B` | `0.748s → 1.633s` |
| `bad/perf/short-circuit-and-bad.ndjson` | `0.790s → 1.639s` | `0.48×` 🔴 | `340.9 → 58.8 MiB` | **5.8×** 🟢 | `4.62B → 7.18B` | `0.911s → 1.646s` |
| `bad/perf/proj-applied-struct-bad.ndjson` | `0.493s → 0.886s` | `0.56×` 🔴 | `252.8 → 132.4 MiB` | **1.9×** 🟢 | `2.19B → 4.08B` | `0.465s → 0.855s` |
| `good/perf/magma-list-pair-n7.ndjson` | `0.331s → 0.858s` | `0.39×` 🔴 | `178.9 → 52.4 MiB` | **3.4×** 🟢 | `1.58B → 3.28B` | `0.344s → 0.856s` |
| `good/perf/grind-ring-5.ndjson` | `0.631s → 0.683s` | `0.92×` | `31.7 → 29.8 MiB` | `1.1×` | `6.34B → 6.17B` | `1.176s → 1.119s` |
| `good/perf/shared-subterm.ndjson` | `1.095s → 0.628s` | **1.74×** 🟢 | `7.9 → 8.5 MiB` | `0.9×` | `7.65B → 5.02B` | `1.020s → 0.611s` |
| `good/perf/ite-taken-branch.ndjson` | `0.121s → 0.100s` | **1.21×** 🟢 | `18.0 → 18.9 MiB` | `1.0×` | `1.36B → 1.04B` | `0.290s → 0.216s` |
| `good/init-prelude.ndjson` | `0.057s → 0.048s` | **1.18×** 🟢 | `15.6 → 15.3 MiB` | `1.0×` | `0.63B → 0.52B` | `0.159s → 0.119s` |
| `good/perf/app-lam.ndjson` | `0.025s → 0.024s` | **1.07×** 🟢 | `12.8 → 12.9 MiB` | `1.0×` | `0.08B → 0.08B` | `0.039s → 0.032s` |
| `good/perf/prop-struct-projections.ndjson` | `0.019s → 0.015s` | **1.23×** 🟢 | `8.0 → 8.0 MiB` | `1.0×` | `0.25B → 0.21B` | `0.041s → 0.033s` |
| `good/perf/unfold-before-literal.ndjson` | `0.006s → 0.006s` | `0.92×` | `6.4 → 6.9 MiB` | `0.9×` | `0.01B → 0.01B` | `0.006s → 0.006s` |
| `good/perf/unfold-before-literal-fallback.ndjson` | `0.006s → 0.007s` | `0.84×` | `6.5 → 6.9 MiB` | `0.9×` | `0.01B → 0.01B` | `0.006s → 0.007s` |

**Honest Trade-off Assessment**:
- **Memory & Cache Victory (#206 NbE GC + Batch-1)**: Peak RSS collapsed from `7.8 GiB` to `20.7 MiB` on `magma-list-deep-n36` (**386×**), from `3.66 GiB` to `23.1 MiB` on `gf3-matrix-product` (**163×**, simultaneously yielding a **5.26×** speedup), and from `1.0 GiB` to `21.9 MiB` on `grind-field-kernel-cancel` (**46×**, yielding a **1.13×** 4T wall speedup despite `+46.6%` more instructions due to cache residency).
- **Real Latency Regressions**: `magma-list-pair-n21` regressed **4.40×** at 4T (`3.563s → 15.678s`, `+12.11s`, `3.01×` instructions) while retaining `483.8 MiB` peak RSS — a clear signal of repeated NbE GC mark/sweep overhead when the live graph approaches the collection threshold. `magma-list-deep-n36` (+21.5% wall, +65.4% instructions) and several `bad/perf/*` cases (`1.49×–2.11×` slower) show similar GC-frequency vs memory trade-offs. Future work should make the NbE GC trigger adaptive to post-GC live-set survival ratio.

---

## Full Arena 266 Corpus Parity & 10 External Large Inputs

### 266-Case Packaged + Static Parity (`90810e7`, `--strict-arena -j 4`)

Verified via `scripts/check_arena_266_parity.py` with `--release-manifest bench_data/manifests/issue238-3efc637b/release.sha256` against the upstream snapshot `leanprover/lean-kernel-arena@3efc637b` (266 paths, 242 unique SHA-256 digests):

- **Verdict**: **PASS (266/266)** in `21.472 s` (`--threads 4 --jobs 8`):
  - `bad`: `98 / 98` PASS (`0` `UNSOUND_FALSE_ACCEPT`, `0` declined, `0` crashes, `0` timeouts)
  - `good`: `140 / 140` PASS (`0` false rejects, `0` declined, `0` crashes, `0` timeouts)
  - `lean-kernel-arena/tests` (`extra`): `28 / 28` PASS
- **Per-Path Upstream Expectation Audit (`bench_data/manifests/issue238-3efc637b/sources.json` `static_outcomes`)**:
  - **28 / 28 exact match** (`20/20 reject` → exit `1`, `4/4 accept` → exit `0`, `4/4 either` → conservatively rejected with exit `1`: `corner-cases/large-elim-maybe-prop.ndjson`, `corner-cases/let-value-type-mismatch.ndjson`, `corner-cases/positivity-whnf.ndjson`, `corner-cases/proof-param-swap.ndjson`).

### 10 Unmatched External Large Arena Inputs (Frozen Manifest + Windows Pilot Boundary)

The 10 large positive Arena inputs outside the 266-file archive are tracked with pinned upstream SHA-256 digests and export recipes in `bench_data/manifests/issue238-3efc637b/sources.json`:
- **6 prioritized large inputs** (`init`, `std`, `cedar`, `con-leche`, `perf/magma-string-n4`, `perf/magma-string-pair-n9`): Previously measured on a separate Windows 11 desktop (`Intel Core i5-12400`, commit `76c9c48`, recorded in `bench_data/manifests/issue238-3efc637b/windows-large.json` — **not** comparable to 48C Linux timings). In that Windows pilot, `init` (`14.62s`, `614 MiB`), `std` (`21.85s`, `963 MiB`), `perf/magma-string-n4` (`14.84s`, `388 MiB`), and follow-up `con-leche` (`238.61s`, `7588 MiB`) were `accept`; `perf/magma-string-pair-n9` hit its `120s` timeout (`4503 MiB`), and `cedar` hit the local working-set guard (`9240 MiB` at `42.84s`). Those exported NDJSON artifacts are not bundled on this 48C Linux host.
- **4 additional large inputs** (`cslib` 2.50 GB, `mathlib` 6.33 GB, `navier-stokes-euler` 1.56 GB, `reachability` 19.0 MB): Pinned in `sources.json` with SHA-256, sizes, and Lean versions (`4.36.0`, `4.34.0-rc2`, `4.34.1`); not yet exported or timed locally.

---

## Full 10-Checker Arena Leaderboard Comparison (`90810e7`, 4T, 45 Common Cases)

Reference dataset: `bench_data/baselines/arena_leaderboard_ref.json` (`timing_metric: arena_virtual_seconds`, 55 reference paths; 45 matched against the local 238 corpus, 10 unmatched external large inputs listed above).

### A. Mixed Metrics — Local 4T Wall Time vs Arena Virtual Time (`scripts/compare_arena_leaderboard.py --strict`)

> **Timing-basis disclosure**: Local values are 4T sequential wall time (`bench_data/baselines/m5_head_48c_profile238_4t.json`, GNU `time` wrapper included), whereas the Arena reference reports virtual time (`instructions / 6e9` when counters are available, otherwise CPU time). On tiny cases (`< 10 ms`), process startup (~3.6 ms wall) dominates local wall time while virtual time measures sub-millisecond instruction counts. All 45 matched cases = `PASS` (17 Heavy `≥ 50 ms`, 7 Middle `10–50 ms`, 21 Tiny `< 10 ms`).

| Checker | All (45) Wins / Win% | All Geomean / Total | Heavy ≥50ms (17) Wins / Win% | Heavy Geomean / Total | Tiny <10ms (21) Wins / Win% | Tiny Geomean / Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `official` | `44 / 45` (`97.8%`) | **13.13×** / **4.18×** | `16 / 17` (`94.1%`) | **4.88×** / **3.17×** | `21 / 21` (`100.0%`) | **25.56×** / **403.50×** |
| `con-ron` | `43 / 45` (`95.6%`) | **9.36×** / **2.91×** | `15 / 17` (`88.2%`) | **3.15×** / **2.14×** | `21 / 21` (`100.0%`) | **19.93×** / **297.19×** |
| `nanoda` | `32 / 45` (`71.1%`) | **4.19×** / **3.49×** | `15 / 17` (`88.2%`) | **3.20×** / **2.58×** | `10 / 21` (`47.6%`) | **3.46×** / **371.16×** |
| `alien` | `34 / 45` (`75.6%`) | **3.07×** / **3.05×** | `6 / 17` (`35.3%`) | `0.89×` / **2.16×** | `21 / 21` (`100.0%`) | **10.04×** / **415.54×** |
| `pestka` | `19 / 45` (`42.2%`) | **1.08×** / **1.02×** | `9 / 17` (`52.9%`) | `0.76×` / `0.74×` | `4 / 21` (`19.0%`) | **1.13×** / **126.42×** |
| `mathgraph` | `9 / 45` (`20.0%`) | `0.71×` / `0.58×` | `4 / 17` (`23.5%`) | `0.68×` / `0.48×` | `3 / 21` (`14.3%`) | `0.72×` / **44.10×** |
| `gruszka` | `5 / 45` (`11.1%`) | `0.53×` / `0.31×` | `2 / 17` (`11.8%`) | `0.28×` / `0.23×` | `1 / 21` (`4.8%`) | `0.75×` / **32.22×** |
| `kefir` | `12 / 45` (`26.7%`) | `0.47×` / `0.27×` | `6 / 17` (`35.3%`) | `0.39×` / `0.27×` | `1 / 21` (`4.8%`) | `0.40×` / `0.52×` |
| `rpylean` | `7 / 45` (`15.6%`) | `0.37×` / `0.72×` | `3 / 17` (`17.6%`) | `0.24×` / `0.60×` | `3 / 21` (`14.3%`) | `0.47×` / **55.49×** |
| `nano-lean` | `4 / 45` (`8.9%`) | `0.33×` / `0.32×` | `2 / 17` (`11.8%`) | `0.23×` / `0.22×` | `2 / 21` (`9.5%`) | `0.42×` / **46.31×** |

### B. Same-Metric Arena Virtual Time — Local 4T `instructions:u / 6e9` vs Arena Virtual Time

> **Timing-basis disclosure**: Both sides use Arena's virtual-second formula (`instructions:u / 6e9` on 4T `--strict-arena`, 100% hardware counter coverage, 0 measurement errors; cohort partition kept identical to Table A for side-by-side comparability). Note that `instructions:u` sums retired user instructions across all 4 worker threads (e.g., `grind-field-kernel-cancel` is `2.71 s` wall across 4 threads = `10.97 s` virtual).

| Checker | All (45) Wins / Win% | All Geomean / Total | Heavy ≥50ms (17) Wins / Win% | Heavy Geomean / Total | Tiny <10ms (21) Wins / Win% | Tiny Geomean / Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `official` | `44 / 45` (`97.8%`) | **27.19×** / **3.98×** | `16 / 17` (`94.1%`) | **4.02×** / **3.02×** | `21 / 21` (`100.0%`) | **137.91×** / **1429.50×** |
| `con-ron` | `43 / 45` (`95.6%`) | **19.39×** / **2.77×** | `15 / 17` (`88.2%`) | **2.59×** / **2.03×** | `21 / 21` (`100.0%`) | **107.50×** / **1052.88×** |
| `nanoda` | `43 / 45` (`95.6%`) | **8.67×** / **3.32×** | `15 / 17` (`88.2%`) | **2.64×** / **2.45×** | `21 / 21` (`100.0%`) | **18.66×** / **1314.94×** |
| `alien` | `33 / 45` (`73.3%`) | **6.36×** / **2.91×** | `7 / 17` (`41.2%`) | `0.73×` / **2.06×** | `21 / 21` (`100.0%`) | **54.16×** / **1472.16×** |
| `pestka` | `29 / 45` (`64.4%`) | **2.23×** / `0.97×` | `4 / 17` (`23.5%`) | `0.62×` / `0.71×` | `21 / 21` (`100.0%`) | **6.09×** / **447.88×** |
| `mathgraph` | `25 / 45` (`55.6%`) | **1.47×** / `0.55×` | `4 / 17` (`23.5%`) | `0.56×` / `0.46×` | `19 / 21` (`90.5%`) | **3.89×** / **156.24×** |
| `gruszka` | `24 / 45` (`53.3%`) | **1.09×** / `0.29×` | `3 / 17` (`17.6%`) | `0.23×` / `0.22×` | `19 / 21` (`90.5%`) | **4.06×** / **114.16×** |
| `kefir` | `27 / 45` (`60.0%`) | `0.96×` / `0.26×` | `3 / 17` (`17.6%`) | `0.32×` / `0.25×` | `20 / 21` (`95.2%`) | **2.14×** / **1.83×** |
| `rpylean` | `18 / 45` (`40.0%`) | `0.77×` / `0.69×` | `3 / 17` (`17.6%`) | `0.20×` / `0.57×` | `12 / 21` (`57.1%`) | **2.53×** / **196.57×** |
| `nano-lean` | `14 / 45` (`31.1%`) | `0.67×` / `0.30×` | `2 / 17` (`11.8%`) | `0.19×` / `0.20×` | `12 / 21` (`57.1%`) | **2.26×** / **164.08×** |

- **Key Takeaways**:
  - Under same-metric virtual seconds, `fast-lean-kernel` beats **all 10 checkers on Tiny** (`2.14×–137.91×` geomean), beats **7 of 10 checkers on All geomean**, and beats `official` on **44 / 45 cases** (sole loss: `good/perf/shared-subterm.ndjson`, `0.837 s` virtual vs `0.062 s`).
  - On the **17 Heavy cases**, `fast-lean-kernel` beats `official`, `nanoda`, and `con-ron` decisively (and beats `nano-lean`/`gruszka`/`kefir` on `gf3-matrix-product`: `0.718 s` virtual), while trailing `pestka`..`nano-lean` in total/geomean due primarily to four heavy cases: `magma-list-deep-n36` (`20.27 s`), `grind-field-kernel-cancel` (`10.97 s`), `magma-list-pair-n21` (`7.34 s`), and `shared-subterm` (`0.84 s`).

---

## Refreshed Lean 4.36.0 `.olean` + `.olean.private` Lazy Proof-Reclamation RSS Parity (`90810e7`)

Canonical baseline: `bench_data/baselines/m5_cp08_olean_lazy_rss.json` (`48c-xeon-5118-linux-x86_64`, `--threads 4`, `--wave-budget-mib 24`, full proof verification `ACCEPTED`, `unsound = []`).

| Closure | Modules / Decls | Waves | Theorems Verified & Stripped | `safe_checked` (Eager → Lazy) | Eager Peak RSS | Lazy Peak RSS | RSS Drop | Exprs Reclaimed | Eager Wall → Lazy Wall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `Init` | `668 / 66,150` | `16` | `45,588` | `66,020 → 66,091` (**+71**) ✅ | `373.4 MiB` | `197.4 MiB` | **-47.1%** | `81.5%` | `17.87s → 22.21s` (`+24.3%`) |
| `Std` | `994 / 111,901` | `27` | `76,428` | `111,689 → 111,787` (**+98**) ✅ | `533.4 MiB` | `282.1 MiB` | **-47.1%** | `77.1%` | `26.64s → 35.57s` (`+33.5%`) |
| `Lean` | `2,419 / 212,552` | `70` | `89,752` | `211,469 → 211,584` (**+115**) ✅ | `1056.4 MiB` | `418.4 MiB` | **-60.4%** | `64.3%` | `34.75s → 50.71s` (`+45.9%`) |

- **Why `safe_checked_lazy >= safe_checked_eager` (Zero Deficit)**: Prior CP08 baselines reported a `-8 / -4 / -8` `safe_checked` deficit between lazy and eager modes. After commit `218ae6f` calibrated wave counting and cross-wave handling, multi-wave lazy streaming conservatively re-verifies cross-wave re-exported theorems whose proof body from an earlier wave was already stripped, guaranteeing `safe_checked_lazy >= safe_checked_eager` (`+71 / +98 / +115` conservative re-checks; zero skipped proofs).
- **Honest Wall-Time Trade-off**: Streaming across 16–70 waves adds `+24.3%` to `+45.9%` wall time (`load_s` + `dag_s` per-wave overhead plus cross-wave re-checks) in exchange for `47.1%` to `60.4%` Peak RSS reduction.

---

## Tightened 48C Performance Budget (`bench_data/budgets/m4_48c_default.json`)

Regenerated from `bench_data/baselines/m5_head_48c_profile238_4t.json` via `scripts/extract_perf_budget.py` (`--headroom 1.25 --default-cap-ms 500`) and verified PASS (`0` violations) by `scripts/check_perf_budget.py`:

| Budget Cap | Previous M4 Budget | Tightened M5 Budget (`1.25×` headroom) | Change |
| :--- | ---: | ---: | :--- |
| `max_total_wall_s` | `79.222 s` | **`67.388 s`** | `-14.9%` tighter |
| `max_p90_ms` | `1649.740 ms` | **`18.952 ms`** | **87.0× tighter** |
| `max_p99_ms` | `59432.271 ms` | **`4425.443 ms`** | **13.4× tighter** |
| `max_case_ms` (default cap) | `500.0 ms` | **`500.0 ms`** | Unchanged |
| `per_case_max_ms` overrides (`> 500 ms`) | `28` cases | **`13` cases** | 15 former slow cases now under `500 ms` default cap |
| `good/perf/magma-list-deep-n36.ndjson` | `78503.032 ms` | **`24076.162 ms`** | **3.26× tighter** |
| `good/perf/gf3-matrix-product.ndjson` | `22278.060 ms` | **`1177.438 ms`** | **18.9× tighter** |
| `good/perf/grind-field-kernel-cancel.ndjson` | `43083.182 ms` | **`3385.505 ms`** | **12.7× tighter** |
| `good/perf/magma-list-pair-n21.ndjson` | `11808.904 ms` | `19596.955 ms` | Widened `+66%` to reflect measured 4T regression (`15.678 s`) pending NbE GC tuning |
