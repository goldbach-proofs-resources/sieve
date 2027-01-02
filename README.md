# `Sieve`

> **Rust 独立 Lean 4 校验内核（原 `fast-lean-kernel` · 仓库 [`goldbach-proofs-resources/sieve`](https://github.com/goldbach-proofs-resources/sieve)）**
>
> *说明：项目对外名称、Cargo package、CLI 二进制名与仓库名已统一为 **`sieve`**（对应 [`arena.lean-lang.org`](https://arena.lean-lang.org/) 的 `checkers/sieve.yaml`）。*

---

## 定位与差异化

- **生产验证底座（Goldbach / AI4S / Lean 生态）**：脱离 Lean 进程的纯安全 Rust `.olean`（支持 Lean `v4.36` / `v4.37` `.olean` v4 / `v4.38-rc1` `.olean` v5 + `.olean.private`/`.olean.server`；framing-only 1-bit bitmap 扫描与零二次解码降级 `#592`）校验闭环、开箱即用的 `sieve lake` / `lean4checker` 兼容 CLI 与人类可读 Lean 表达错误诊断（`#580`）、默认 OS 小栈与 `wasm32` `cdylib` 兼容（附零依赖 JS/TS `@sieve-lean/wasm` 与 Python `sieve-lean` 绑定 `#581`）、`--lazy-proofs` 两阶段证明剥离（`Lean` 完整编译器闭包峰值内存 `943 MiB`，较 Lean 4 C++ 降低 **`5.4×`**）、零 `Vec<ExprHot>` 单遍流式 `FLKSNAP` v2 状态快照、`KPRF\x01`（`.kproof`）增量与 `--serve-kproof` 常驻守护（含 `--max-request-mib` 请求级内存配额 `#580`）、Linux Landlock/seccomp 自沙箱（含 `--sandbox-strict`）、确定性 `ReceiptV1` 污点跟踪、独立非 TCB `flk-builtins-audit` 原语校验，以及 `cargo-fuzz` + Ring 0 vs Ring 1 原语变异差分 Fuzzer（`#581`, `#593`）。
- **公开 Arena（`arena.lean-lang.org` / `sieve`）**：严格遵守 `0` 误放行、`0` 误拒收与退出码契约（`0` accept / `1` reject / `2` decline），基于同机同口径硬件 `instructions:u` 与 Peak RSS 实测持续演进；在 Lean `v4.38.0-rc1` 上达成 `good/perf`（`5.55 B` / `6.27 B`）与 `bad/perf`（`0.56 B` / `0.58 B`）**双榜全球第一**（双双领先 `pluplu`），`mathlib` 压至 **`23.09 s` (`-j 1`) / `24.16 s` (`-j 8 --parse-threads 1`)**，相比官方 Lean 4 C++ 内核指令数减少 **~50×**、真实 `.olean` 校验加速 **`21.6×–28.3×`**（`3b3cb8f` 官方 C++ 内核对拍实测；后续 `#592` 独立再降 `Lean.olean` **`-19.4%`**）。
- **来源与致谢（Apache-2.0）**：`crates/flk-kernel` 的统一值域 `Val` 核心内核派生并改编自 **[`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（`leck-kernel`）**（Apache-2.0）。完整归属与修改说明见根级 [`NOTICE`](./NOTICE) 与 [`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)。本项目在人工监督下结合 AI 辅助开发。

---

## 工作区结构（7-Crate Workspace · Sieve v3 双环统一 IR 架构）

| Crate / 目录 | 文件数 | 总 LOC | 安全属性 | 职责 |
| :--- | ---: | ---: | :--- | :--- |
| `crates/flk-ir` | 11 | 9,157 | `#![forbid(unsafe_code)]` | 规范统一 `ExprStore`（12B `SrcNode` + `PagedHighUses` + 有界 `Lists`）、`GlobalArena`、`SnapshotExprStoreBuilder`、零 `from_utf8` 纯安全 SWAR `AsciiNameBytes` |
| `crates/flk-kernel` | 58 | 116,145 | `#![forbid(unsafe_code)]` | 物理双环内核（全 crate 生产代码 `79,389` LOC / `73,510` SLOC，按 Rust `cfg(not(test))` 精确剔除全部 `#[cfg(test)]`、`#[cfg(all(test, ...))]` 及外部测试文件）：**Ring 0 `tcb_core/`**（17 文件 / `23,984` 生产 LOC，`22,333` SLOC，权威 CIC 核，独立通过 `--no-default-features --features minimal-tcb` 门禁）与 **Ring 1 `accel_vm/`**（23 文件 / `38,422` 生产 LOC，`35,612` SLOC，含 `SharedCodeStore`/`PlanVm`/`CasesVm`/`quick_ind`/`telescope`/`compute/` `TemplateVM` + 零 memset SLP `BigNatSlab` + `#342` `ListSnoc`/`ListSet` + `nat_fast`/`prim_cert`/`scheduler`），通过 `wasm32`、`force-iter` 与 `--features verify-caches` 交叉审计 |
| `crates/flk-builtins-audit` | 7 | 5,148 | `#![forbid(unsafe_code)]` | 独立非 TCB 声明式符号原语校验器（`--verify-builtins`，受 `builtins-audit` 特性门隔离） |
| `crates/flk-frontend` | 36 | 42,219 | `#![forbid(unsafe_code)]` | 零 `mmap`/零 `serde` NDJSON（Lean `v4.38` `3.2.0` + 窗口并行 SWAR）、`.olean` v2–v5（含 framing-only 1-bit bitmap 扫描、`--lazy-proofs`）、`.kproof`、单遍流式 `FLKSNAP` v1/v2 快照（*无密钥完整性校验，非加密认证*）、`ReceiptV1`、守护协议与统一 `verify` 会话接口 |
| `crates/flk-cli` | 10 | 10,392 | `#![deny(unsafe_code)]` | `sieve` CLI 编排、`sieve lake` / `lean4checker` 自动发现（`lake.rs`）、可读 Lean 表达错误诊断、`--parse-threads`、`--max-request-mib` 与受控 Linux Landlock v1–v6 / `seccomp(TSYNC)` 自沙箱；受控 `unsafe` 仅存于 `crates/flk-cli/src/sandbox_linux.rs`（原始 syscall）与 `crates/flk-cli/src/report.rs`（RSS 遥测 FFI），均受白名单审计 |
| `crates/flk-ffi` | 1 | 2,242 | `#![deny(unsafe_op_in_unsafe_fn)]` | 有状态/一次性 C ABI 绑定（`crates/flk-ffi/include/flk.h`，与 `flk-wasm` 解耦，配套 `bindings/python/` `sieve-lean`） |
| `crates/flk-wasm` | 2 | 1,395 | `#![deny(unsafe_code)]` | 纯零 I/O `wasm32` 会话与线性内存 ABI（`rlib` + `cdylib`，零 `unsafe` 块，仅 `#[no_mangle]` 导出符号窄域放行；配套 `bindings/js/` `@sieve-lean/wasm`） |
| `src/` | 2 | 24 | `#![forbid(unsafe_code)]` | 根 crate 重导出与 `sieve` 二进制入口 |
| `tests/` + `benches/` | 41 | 85,024 | — | 集成测试、红队健全性/守护测试、Ring 0 vs Ring 1 原语变异差分 Fuzzer（`tests/fuzz_differential_soundness.rs`）、微基准、Guard-Mutation（**154** 守卫） |
| `fuzz/` | 5 | 97 | — | 独立 `cargo-fuzz` 工作区（`fuzz_ndjson_direct`、`fuzz_olean_parser`、`fuzz_kproof_parser`、`fuzz_snapshot_decoder`、`fuzz_builtin_soundness`） |

全仓共 **271,746 行 Rust**（168 个 `.rs` 文件）+ `fuzz/`（5 目标 / 97 LOC）+ `scripts/`（54 文件 / 18,986 LOC）；锁定依赖（`Cargo.lock`）共 **19 个包**（含 8 个工作区 crate），核心 `--no-default-features` 构建仅依赖 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（零 `serde`、零 `memmap2`、零 `libc`、零 `proc-macro`；native CLI 可选启用 `mimalloc`）。

---

## 实测状态速览（`origin/main @ fa87785`，Lean `v4.38.0-rc1`，严格区分口径）

### 1. 健全性与门禁状态
- **Guard-Mutation**：**`154/154 KILLED`**（`tests/guard_mutation/guards.toml`，0 survived / 0 errors，覆盖 `#589`/`#591`/`#595`/`#598` 全部新守卫）。
- **Arena-238 (`round-2026-12`)**：`98/98 BAD`（0 误放行）+ `140/140 GOOD`（0 误拒收）。
- **Arena-494 + `either-12`（Lean `v4.38.0-rc1`）**：`234/234 BAD` + `260/260 GOOD` + `12/12 EITHER`（0 declines）。
- **Archived Leck 测试套件（`--with-magma`）**：`11/11` 夹具通过、`78` 变异用例 `0` 非预期失败（`4/4` 伪造原语在 `--verify-builtins` 下全部拒收）、`7/7` 边界用例 `0` 崩溃、`6/6 magma-*` 全通过。
- **9 大缓存 NDJSON 语料**：`init-prelude` / `init` / `std` / `reachability` / `cedar` / `con-leche` / `navier-stokes-euler` / `cslib` / `mathlib` **`9/9 ACCEPTED`**。
- **原语变异与 Ring 0 vs Ring 1 差分 Fuzz（`#593`）**：`tests/fuzz_differential_soundness.rs` + `fuzz/fuzz_targets/fuzz_builtin_soundness.rs`（`GlobalArena` vs `DirectProgram`、`-j 1` vs `-j 2`、`--features verify-caches` 实时交叉审计均 **0 mismatch / 0 axiom-free `False`**）。
- **真实 `.olean` 工具链闭环与官方 C++ 内核对拍（`#582`, `#592`）**：Lean `v4.36.0`、`v4.37.0`（`.olean` v4）与 `v4.38.0-rc1`（`.olean` v5）的 `Init` / `Std` / `Lean`（eager 与 `--lazy-proofs`）全部 `ACCEPTED`，与官方 Lean 4 C++ 内核（`Kernel.Environment.replay`）达成 **100% 声明数与传递公理集合一致**。

### 2. Tuned Init+Std PGO 性能实测（`fa87785`，Ryzen 7 9800X3D，`Arena s = instructions:u / 6e9`）
> **口径说明**：采用与 `scripts/arena_build.sh --train-init`（Stage 3 Tuned LLVM PGO `#584`）一致的 `-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + `Init + Std` PGO 编译，结合 `--parse-threads 1`（`#585`）、宽并行 `-j 8` Heap（`#579`）、`TemplateVM`（`#595`）、零 memset SLP `BigNatSlab`（`#578`/`#594`）与 `#342` `ListSnoc`/`ListSet`（`#591`），通过硬件 `instructions:u` 采集（与线上 `arena.lean-lang.org` 标定系数 `~0.996`）。

| 基准集 | 状态 | `-j 1` Tuned PGO (`Arena s` / RSS) | `-j 4 --parse-threads 1` (`Arena s` / RSS) | `-j 8 --parse-threads 1` (`Arena s` / 墙钟 / RSS) | 全球定位 |
| :--- | :---: | ---: | ---: | ---: | :--- |
| **`mathlib`** (`6.3 GB` NDJSON) | **ACCEPTED** | **`138.54B` (`23.09s` / `2,999 MiB`)** | **`142.40B` (`23.73s` / `3,449 MiB`)** | **`144.98B` (`24.16s` / `13.40s` / `3,627 MiB`)** | 100% 纯安全低内存领先梯队 |
| **`good/perf` (46/46)** | **46/46** | **`5.55B` (`0.92s` / `298 MiB`)** | — | **`6.27B` (`1.04s` / `487 MiB`)** | **#1 全球第一**（领先 `pluplu 6.72B`） |
| **`bad/perf` (8/8)** | **8/8** | **`0.56B` (`0.09s` / `84 MiB`)** | — | **`0.58B` (`0.10s` / `383 MiB`)** | **#1 全球第一**（领先 `pluplu 0.74B`） |

### 3. 真实 `.olean` 对拍官方 Lean 4 C++ 内核（Lean `v4.38.0-rc1`，`-j 4`，`3b3cb8f` 基线，`#582`）

| 根模块 | 模块数 / 唯一声明数 | 声明 & 传递公理一致率 | 官方 Lean 4 C++ Replay | Sieve Eager `-j 4`（加速比） | Sieve `--lazy-proofs` Peak RSS（对比 C++） |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **`Init`** | `687` / `70,738` | **100%** (`16/16`) | `43.26s` / `2,114 MiB` | **`1.53s`** (**`28.34×`**) | `584 MiB` (`3.62×` 更低) |
| **`Std`** | `1,019` / `118,862` | **100%** (`16/16`) | `61.42s` / `2,663 MiB` | **`2.21s`** (**`27.84×`**) | `778 MiB` (`3.42×` 更低) |
| **`Lean`** | `2,701` / `237,565` | **100%** (`16/16`) | `67.21s` / `5,079 MiB` | **`3.10s`** (**`21.65×`**) | **`943 MiB`** (**`5.38×` 更低**) |

> **后续优化说明**：PR `#592`（`ad2ff69`，framing-only 1-bit bitmap 扫描与零二次解码单调降级）在同机独立 A/B 中将 `Lean.olean` 额外加速 **`-19.4%`**；为保证单基线可复现口径，该独立测量不拼接推算回上表 `3b3cb8f` 对拍数据。

详细历史演进、`fa87785` Tuned PGO 快照、历史多语料同机 A/B 与上游榜单对比见 [`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md)，`.olean` 完整对拍明细见 [`docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md`](./docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md)。

---

## 文档导航

### 活跃核心文档
- **主干现状与活跃路线图（SSOT）**：[`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md)
- **v3 架构、依赖、归属与信任边界**：[`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)
- **Ring 0 `lean4lean` 形式规范映射矩阵**：[`docs/specs/LEAN4LEAN_TRACEABILITY.md`](./docs/specs/LEAN4LEAN_TRACEABILITY.md)
- **`.olean` 对拍官方 Lean 4 C++ 内核报告**：[`docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md`](./docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md)
- **协作总章程、安全分级与赛道指南**：[`docs/agents/TEAM_CHARTER.md`](./docs/agents/TEAM_CHARTER.md) | [`docs/agents/WEAK_MODEL_SOP.md`](./docs/agents/WEAK_MODEL_SOP.md)
- **基准演进账本**：[`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md) | [`bench_data/README.md`](./bench_data/README.md)
- **Arena 提交清单与 Checker YAML**：[`docs/arena/SUBMISSION_CHECKLIST.md`](./docs/arena/SUBMISSION_CHECKLIST.md) | [`docs/arena/sieve.yaml`](./docs/arena/sieve.yaml)
- **多语言绑定与持久化 Fuzz**：[`bindings/js/README.md`](./bindings/js/README.md) | [`bindings/python/README.md`](./bindings/python/README.md) | [`fuzz/README.md`](./fuzz/README.md)
- **数据飞轮与 Goldbach 接入**：[`docs/DATA_FLYWHEEL.md`](./docs/DATA_FLYWHEEL.md) | [`docs/GOLDBACH_INTEGRATION_GUIDE.md`](./docs/GOLDBACH_INTEGRATION_GUIDE.md)
- **开源归属与许可证**：[`NOTICE`](./NOTICE) | [`LICENSE`](./LICENSE)

### 历史归档文档
- [`docs/INDUSTRIALIZATION_DISPATCH.md`](./docs/INDUSTRIALIZATION_DISPATCH.md) | [`docs/M4_TO_M6_DISPATCH_BLUEPRINT.md`](./docs/M4_TO_M6_DISPATCH_BLUEPRINT.md) | [`docs/agents/TASK_M0_M1_PLAN.md`](./docs/agents/TASK_M0_M1_PLAN.md) | [`docs/CHECKPOINT_LOG.md`](./docs/CHECKPOINT_LOG.md)

---

## 常用构建与门禁命令

```bash
# 1. 构建发布版 sieve 二进制（支持 NDJSON / --olean / sieve lake / --kproof / --serve-kproof）
cargo build --release --locked --bin sieve
./target/release/sieve --help
./target/release/sieve lake --project-dir /path/to/lean-project MyModule

# 2. 格式、Clippy 零告警、WASM32 零 I/O、Ring 0 minimal-tcb、全量测试与 force-iter / 差分 Fuzzer 门禁
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo check -p flk-ir -p flk-kernel -p flk-builtins-audit -p flk-frontend -p flk-wasm \
  --no-default-features --target wasm32-unknown-unknown --locked
cargo test --no-default-features --features minimal-tcb -p flk-kernel --lib --release --locked
cargo test --workspace --release --locked
cargo test --release --locked --features force-iter -p flk-kernel --lib
cargo test --release --locked --features verify-caches --test fuzz_differential_soundness

# 3. 仓库卫生、文档链接、Arena YAML、基线 Schema 与脚本自检
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/sieve.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/run_scripts_selftest.py --strict

# 4. 守卫变异门禁（154 guards）
python3 scripts/check_guard_mutation.py --jobs 4 --strict
```
