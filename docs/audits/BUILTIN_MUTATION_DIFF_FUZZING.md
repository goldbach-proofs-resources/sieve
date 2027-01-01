# Builtin-Declaration Mutation & Ring 0 vs Ring 1 Differential Fuzzing

This document describes Sieve's systematic builtin-mutation and Ring 0 vs Ring 1 differential fuzzing suite (`tests/common/builtin_fuzzer.rs`, `tests/fuzz_differential_soundness.rs`, and `fuzz/fuzz_targets/fuzz_builtin_soundness.rs`).

## 1. Threat Model & Target Vulnerability Classes

In high-performance Lean 4 proof checkers, the highest-severity soundness bugs (P0 false accepts of axiom-free `False`) typically arise at the boundary between **untrusted builtin declarations** and **kernel literal expansion / native arithmetic / Ring 1 accelerators**:

- **`#342` / `#366` (Stdlib & container shape forgery)**: swapped `List.cons` field order, mutated `Decidable` / `ite` branches, or backdoored `List.{length,get,get?,getLast}` definitions disagreeing with symbolic accelerators.
- **`#423` (Lean 4.38 `ByteArray` / `UInt8.ofNat` forgery & declaration-order traps)**: forged `ByteArray.size` / `ByteArray.getAsNat!` / `UInt8.ofNat`, or `UInt8.ofNat` declared after `ByteArray.getAsNat!`.
- **`IND-205(a)/(e)` (Canonical primitive & literal caching traps)**: forged `Nat`/`Bool`/`Char`/`String` inductives, ill-typed `String.ofList`, or deferred ill-typed `Char.ofNat` declared after an earlier `String` literal check.
- **`#586` (`ByteArray.IsValidUTF8` witness forgery)**: mutating `ByteArray.IsValidUTF8` kind/sort/domain/constructors. *(Note: the `#586` 1-field `ByteArray.IsValidUTF8.intro (h : False)` mutation hook is documented in `tests/common/builtin_fuzzer.rs` under `Utf8Mut` for immediate activation once PR `#589` merges.)*
- **Ring 0 vs Ring 1 divergence**: subtle discrepancies between Ring 0 (`tcb_core/`) and Ring 1 (`accel_vm/`: `PlanVm` `DEF_PLAN`/`RET_PLAN`, `CasesVm`, `TelePatNode`, `quick_ind`, and `compute/` + `TemplateVm`), or between `GlobalArena` (`check_arena_v2`) and `DirectProgram` (`check_direct_program`) across single-threaded (`-j 1`) and work-stealing (`-j 2`/`-j 4`) execution.

## 2. Architecture

1. **Shared Pure-Safe Mutation Engine (`tests/common/builtin_fuzzer.rs`)**:
   - 100% safe Rust (`#![forbid(unsafe_code)]` enforced directly on the module, zero external crates, zero root `Cargo.lock` additions).
   - Consumes arbitrary `&[u8]` bytes via a deterministic `ByteCursor` + SplitMix64 tail generator and emits complete, axiom-free Lean 4 (`3.1.0` and `3.2.0`) NDJSON environments with 1..=3 simultaneous mutations across `Eq`, `Bool`, `Nat`, `Decidable`, `Option`, `List`, `Array`, `Fin`, `BitVec`, `UInt8`, `ByteArray`, `ByteArray.IsValidUTF8`, `Char`, `String`, `Nat.{add,sub,mul,pow,div,mod,gcd,beq,ble}`, `ByteArray.{size,getAsNat!}`, `UInt8.ofNat`, `Char.ofNat`, `List.utf8Encode`, `String.ofList`, `ite`, and `List.{length,get,get?,getLast}`.
   - Appends realistic axiom-free `theorem exploit : False := ...` attack skeletons targeting the exact mutated builtin (using generalized `Eq.rec` + `natEqProp`/`isTrueP` discriminators supporting arbitrary `forged_val != native_val` plus open-lambda `hDelta` theorems that bypass closed-literal shortcuts on free variables, alongside bounded random CIC expression generation).
   - Verifies every generated environment through **both** `GlobalArena` (`parse_ndjson` + `check_arena_v2`) and `DirectProgram` (`parse_ndjson_direct` + `check_direct_program`) at `-j 1` and `-j N`, forwarding `verify_cache_rate = active_verify_rate()` (`1` when compiled with `--features verify-caches`, `0` otherwise) and asserting:
     - zero panics / aborts;
     - zero `CACHE_VERIFY_MISMATCH` errors between Ring 0 and Ring 1;
     - zero `KernelOutcome::Accepted` when `collect_all_axioms(&arena).is_empty()` and `exploit : False` is present;
     - exact `GlobalArena` vs `DirectProgram` and `-j 1` vs `-j N` outcome parity.

2. **Coverage-Guided `cargo-fuzz` Target (`fuzz/fuzz_targets/fuzz_builtin_soundness.rs`)**:
   - Registered in `fuzz/Cargo.toml` and documented in `fuzz/README.md`.
   - Run continuously with:
     ```bash
     cargo +nightly fuzz run fuzz_builtin_soundness -- -max_len=4096
     ```

3. **Fast Deterministic Workspace Integration Suite (`tests/fuzz_differential_soundness.rs`)**:
   - Runs in default workspace CI (`cargo test --offline --locked --workspace --release`) AND under a dedicated live Ring 0 vs Ring 1 CI gate in `.github/workflows/ci.yml`:
     ```bash
     cargo test --offline --locked --release --features verify-caches --test fuzz_differential_soundness
     ```
   - Covers:
     - Positive canonical prelude & value checks across `3.1.0` and `3.2.0` (`String.mk`, `String.ofByteArray`, `FinStyle::ByteArrayCompat`, `FinStyle::ListGetStrict`, `Nat.*`, `ite` on both `isTrue` and `isFalse`, `List.{length,get,get?,getLast}`, `ByteArray.{size,getAsNat!}`);
     - Exhaustive targeted matrix of `99` single-family builtin mutations × `{3.1.0, 3.2.0}` (`198` environments);
     - Mechanical non-vacuity self-check (`targeted_builtin_mutation_non_vacuity_self_check`) verifying all `36` well-typed semantic forgeries × 2 versions (`72` envs) actually delta-reduce `target_expr ≡ forged_val != native_val` (with open-lambda `hDelta` passing), all `4` `opaque` mutations × 2 versions (`8` envs) accept as preludes while rejecting `op args = native_val`, and all `59` structural/literal-validation mutations reject either at prelude check or on literal reflexivity probes;
     - `120`-seed deterministic multi-mutation & random-CIC fuzz corpus × `{3.1.0, 3.2.0}` (`240` environments; `438` total mutated environments with live `verify_cache_rate = 1` under `--features verify-caches`);
     - `verify_builtins` vs `verify_builtins_direct` differential audit parity;
     - Live Ring 0 vs Ring 1 differential parity workloads saturating `PlanVm` (`DEF_PLAN` + `RET_PLAN`), `CasesVm`, `TelePatNode`, `quick_ind`, and `compute` + `TemplateVm` self-recursion fusion (plus fail-closed `Declined` verification when built without `--features verify-caches`).
