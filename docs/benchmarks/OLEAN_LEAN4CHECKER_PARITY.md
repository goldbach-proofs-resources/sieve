# Reproducible `.olean` Parity Benchmark: Sieve (`fast-lean-kernel`) vs Official Lean 4 C++ Kernel (`lean4checker` / `Kernel.Environment.replay`)

This benchmark directly validates Sieve's real-world `.olean` verification fidelity and engineering performance against the official Lean 4 C++ kernel replay engine (`Lean.Kernel.Environment.replay`, the authoritative kernel algorithm behind `lean4checker`) across the full multi-part Lean `v4.38.0-rc1` standard library and compiler closure (`Init.Prelude`, `Init`, `Std`, `Lean`).

## 1. Environment & Reproducible Command

- **Host**: Linux x86_64 (`Ryzen 7 9800X3D`), Native `-C target-cpu=native` release build (`origin/main @ 3b3cb8f`)
- **Lean 4 Toolchain**: `leanprover/lean4:v4.38.0-rc1` (multi-part `.olean` + `.olean.server` + `.olean.private`)
- **Harness**: `scripts/bench_olean_lean4checker_parity.py` (reads all `.olean*` module parts via `Lean.readModuleDataParts`, replays all unique constants into a fresh `Kernel.Environment`, and compares verdict, unique declaration count, and full axiom set against `fast-lean-kernel --olean <Module> -j 4` in both eager and `--lazy-proofs` modes)

```bash
python3 scripts/bench_olean_lean4checker_parity.py \
  --bin target/release/fast-lean-kernel \
  --lean-bin "$(which lean)" \
  --lean-path "$(lean --print-libdir)" \
  --modules Init.Prelude Init Std Lean \
  -j 4 --with-lazy
```

To run the exact same parity check on a local **Mathlib4** or Lake project, pass repeatable `--lean-path` flags pointing at `.lake/build/lib/lean`, `.lake/packages/*/build/lib/lean`, and the toolchain `lib/lean`, and pass `--modules Mathlib` (or any target module).

---

## 2. Measured Parity & Performance (`Lean v4.38.0-rc1`, `-j 4`)

### 2.1 Correctness & Axiom-Set Parity

| Root Module | Modules Loaded | Raw Constants (`.olean` + `.server` + `.private`) | Unique Decls (`Lean` / `Sieve`) | Unsafe Decls (`Lean` / `Sieve`) | Transitive Axiom Set Parity (Eager & Lazy) | Verdict |
|---|---:|---:|---:|---:|:---:|:---:|
| `Init.Prelude` | `1` | `6,856` | **`2,362` / `2,362`** (`0` diff) | `37` / `37` | **EXACT (`15/15`)** | `ACCEPTED` |
| `Init` | `687` | `173,678` | **`70,738` / `70,738`** (`0` diff) | `213` / `213` | **EXACT (`16/16`)** | `ACCEPTED` |
| `Std` | `1,019` | `296,747` | **`118,862` / `118,862`** (`0` diff) | `246` / `246` | **EXACT (`16/16`)** | `ACCEPTED` |
| `Lean` | `2,701` | `565,532` | **`237,565` / `237,565`** (`0` diff) | `1,331` / `1,331` | **EXACT (`16/16`)** | `ACCEPTED` |

- **100% Declaration-Count Agreement** across all 2,701 modules and 237,565 unique declarations (`0` discrepancies in both eager and `--lazy-proofs` modes).
- **100% Axiom-Set Agreement** across all 4 closures (`Classical.choice`, `Quot.sound`, `propext`, `sorryAx`, plus the 12 Lean compiler/runtime primitives `Quot.lcInv`, `isScalarObj`, `lcAny`..`lcVoid`).

### 2.2 Wall-Clock & Peak RSS Comparison

| Root Module | Official Lean C++ Replay Wall (Replay-Only) | Sieve Eager `-j 4` Wall | Eager Speedup | Sieve `--lazy-proofs` `-j 4` Wall | Lazy Speedup | Lean C++ Peak RSS | Sieve Eager Peak RSS | Sieve Lazy Peak RSS (Reduction) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Init.Prelude` | `0.150s` (`0.124s`) | `0.137s` | **`1.09×`** | `0.137s` | **`1.09×`** | `1,290.3 MiB` | `114.6 MiB` | **`123.3 MiB`** (`10.5×`) |
| `Init` | `43.257s` (`41.467s`) | `1.526s` | **`28.34×`** | `2.795s` | **`15.48×`** | `2,114.1 MiB` | `1,716.3 MiB` | **`583.6 MiB`** (`3.62×`) |
| `Std` | `61.423s` (`58.420s`) | `2.206s` | **`27.84×`** | `2.291s` | **`26.82×`** | `2,663.0 MiB` | `2,008.8 MiB` | **`778.3 MiB`** (`3.42×`) |
| `Lean` | `67.213s` (`61.685s`) | `3.104s` | **`21.65×`** | `3.750s` | **`17.92×`** | `5,078.7 MiB` | `2,201.3 MiB` | **`943.4 MiB`** (`5.38×`) |

*(Note: passing `--json-out <path>` to `scripts/bench_olean_lean4checker_parity.py` also captures per-child `cpu_s` (`user+sys`) via `os.wait4` alongside `wall_s` and `rss_mib`.)*

### Key Engineering Takeaways
1. **21.6×–28.3× End-to-End Speedup** over official Lean 4 C++ kernel replay across `Init`, `Std`, and `Lean` (`237,565` declarations verified in `3.104s` vs `67.213s`), while remaining 100% pure-safe Rust (`#![forbid(unsafe_code)]`).
2. **2.31× Lower Peak RSS (Eager) / 5.38× Lower Peak RSS (`--lazy-proofs`)** on the full `Lean` compiler closure (`943.4 MiB` lazy / `2.20 GiB` eager vs `5.08 GiB` in Lean C++), without sacrificing full proof verification or exact transitive axiom auditing.
3. **Zero Lean Runtime Required**: Sieve (`fast-lean-kernel`) decodes multi-part `.olean` + `.olean.server` + `.olean.private` files directly in safe Rust, with zero dependency on the Lean 4 runtime or C++ FFI.
