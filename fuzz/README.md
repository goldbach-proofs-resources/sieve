# `cargo-fuzz` Targets for Sieve

Standalone coverage-guided libFuzzer harnesses (kept in their own Cargo workspace so the root `Cargo.lock` stays minimal and free of fuzzer dependencies).

## Available Targets

| Target | Entrypoints Exercised |
|---|---|
| `fuzz_ndjson_direct` | `parse_ndjson_direct`, `DirectNdjsonStream`, `check_direct_program` |
| `fuzz_olean_parser` | `load_olean_into_arena`, `topo_sort_olean_arena` |
| `fuzz_kproof_parser` | `load_kproof_bytes`, `load_kproof_overlay_daemon_bytes` |
| `fuzz_snapshot_decoder` | `decode_snapshot_bytes` (`FLKSNAP\x01` & `FLKSNAP\x02` integrity + bounds) |
| `fuzz_builtin_soundness` | Structure-aware builtin-declaration mutation & differential soundness fuzzer (`v3.1.0` + `v3.2.0`, `GlobalArena` `check_arena_v2` vs `DirectProgram` `check_direct_program`, `-j 1` vs `-j 2`, zero axiom-free `False` accepts, zero panics) |

## `fuzz_builtin_soundness` Invariants

`fuzz_builtin_soundness` shares its pure-safe (`#![forbid(unsafe_code)]`) mutation engine (`tests/common/builtin_fuzzer.rs`) with the deterministic workspace integration suite (`tests/fuzz_differential_soundness.rs`). For every arbitrary byte input, it synthesizes mutated Lean 4 (`3.1.0` and `3.2.0`) environments covering `False`, `Eq`, `Nat`, `Bool`, `Decidable`, `Option`, `List`, `Array`, `Fin`, `BitVec`, `UInt8`, `ByteArray`, `ByteArray.IsValidUTF8`, `Char`, `String`, `Nat.{add,sub,mul,div,mod,gcd,beq,ble}`, `ByteArray.{size,getAsNat!}`, `UInt8.ofNat`, `Char.ofNat`, `List.utf8Encode`, `String.ofList`, `ite`, and `List.{length,get,get?,getLast}`, appends an axiom-free `theorem exploit : False := ...` attempt, and asserts:

1. **Zero panics / crashes / OOM** across both frontends and thread counts;
2. **Zero axiom-free `False` accepts** (any `KernelOutcome::Accepted` when `collect_all_axioms(&arena).is_empty()` panics immediately to surface P0 soundness bugs);
3. **Exact frontend & concurrency parity** (`GlobalArena` vs `DirectProgram` and `-j 1` vs `-j 2` agree on `Accepted`/`Rejected`/`Declined`).

## Running Locally

```bash
cargo +nightly fuzz run fuzz_ndjson_direct -- -max_len=262144
cargo +nightly fuzz run fuzz_olean_parser -- -max_len=524288
cargo +nightly fuzz run fuzz_kproof_parser -- -max_len=262144
cargo +nightly fuzz run fuzz_snapshot_decoder -- -max_len=1048576
cargo +nightly fuzz run fuzz_builtin_soundness -- -max_len=4096
```
