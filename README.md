# `Sieve`

> **Rust 独立 Lean 4 校验内核（原 `fast-lean-kernel` · 仓库 [`goldbach-proofs-resources/sieve`](https://github.com/goldbach-proofs-resources/sieve)）**
>
> *说明：项目对外名称、Cargo package、CLI 二进制名与仓库名已统一为 **`sieve`**（对应 [`arena.lean-lang.org`](https://arena.lean-lang.org/) 的 `checkers/sieve.yaml`）。*

---

## 定位与差异化

- **生产验证底座（Goldbach / AI4S）**：脱离 Lean 进程的纯安全 Rust `.olean`（支持 Lean `v4.36` / `v4.37` `.olean` v4 / `v4.38-rc1` `.olean` v5 + `.olean.private`/`.olean.server`）校验闭环、默认 OS 小栈与 `wasm32` 兼容、`--lazy-proofs` 两阶段证明剥离（`Init`/`Std`/`Lean` 峰值内存 `245–871 MiB`）、零 `Vec<ExprHot>` 单遍流式 `FLKSNAP` v2 状态快照、`KPRF\x01`（`.kproof`）增量与 `--serve-kproof` 常驻守护、Linux Landlock/seccomp 自沙箱（含 `--sandbox-strict`）、确定性 `ReceiptV1` 污点跟踪与独立非 TCB `flk-builtins-audit` 原语校验。
- **公开 Arena（`arena.lean-lang.org` / `sieve`）**：严格遵守 `0` 误放行、`0` 误拒收与退出码契约（`0` accept / `1` reject / `2` decline），基于同机同口径硬件 `instructions:u` 与 Peak RSS 实测持续演进；相比官方 Lean 4 C++ 内核指令数减少 **~50×**、墙钟加速 **~60×**、内存减半。
- **来源与致谢（Apache-2.0）**：`crates/flk-kernel` 的统一值域 `Val` 核心内核派生并改编自 **[`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（`leck-kernel`）**（Apache-2.0）。完整归属与修改说明见根级 [`NOTICE`](./NOTICE) 与 [`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)。本项目在人工监督下结合 AI 辅助开发。

---

## 工作区结构（7-Crate Workspace · Sieve v3 双环统一 IR 架构）

| Crate / 目录 | 文件数 | 总 LOC | 安全属性 | 职责 |
| :--- | ---: | ---: | :--- | :--- |
| `crates/flk-ir` | 11 | 9,157 | `#![forbid(unsafe_code)]` | 规范统一 `ExprStore`（12B `SrcNode` + `PagedHighUses` + 有界 `Lists`）、`GlobalArena`、`SnapshotExprStoreBuilder`、零 `from_utf8` 纯安全 SWAR `AsciiNameBytes` |
| `crates/flk-kernel` | 54 | 100,671 | `#![forbid(unsafe_code)]` | 物理双环内核：**Ring 0 `tcb_core/`**（权威 CIC 核，独立通过 `--no-default-features --features minimal-tcb` 门禁）与 **Ring 1 `accel_vm/`**（`SharedCodeStore`/`PlanVm`/`CasesVm`/`quick_ind`/`telescope`/`compute/`/`nat_fast`/`prim_cert`/`scheduler`），通过 `wasm32`、`force-iter` 与 `--features verify-caches` 交叉审计 |
| `crates/flk-builtins-audit` | 7 | 3,902 | `#![forbid(unsafe_code)]` | 独立非 TCB 声明式符号原语校验器（`--verify-builtins`，受 `builtins-audit` 特性门隔离） |
| `crates/flk-frontend` | 35 | 39,346 | `#![forbid(unsafe_code)]` | 零 `mmap`/零 `serde` NDJSON（Lean `v4.38` `3.2.0` + 窗口并行 SWAR）、`.olean` v2–v5（含 `--lazy-proofs`）、`.kproof`、单遍流式 `FLKSNAP` v1/v2 快照（*无密钥完整性校验，非加密认证*）、`ReceiptV1`、守护协议 |
| `crates/flk-cli` | 9 | 9,443 | `#![deny(unsafe_code)]` | `sieve` CLI 编排、one-shot NDJSON 极速退出与受控 Linux Landlock v1–v6 / `seccomp(TSYNC)` 自沙箱（`sandbox_linux.rs`，白名单审计） |
| `crates/flk-ffi` | 1 | 2,098 | `#![deny(unsafe_op_in_unsafe_fn)]` | 有状态/一次性 C ABI 绑定（`crates/flk-ffi/include/flk.h`，受白名单审计） |
| `crates/flk-wasm` | 1 | 1,145 | `#![forbid(unsafe_code)]` | 纯零 I/O `wasm32` 会话与核验封装（`rlib`） |
| `src/` | 2 | 24 | `#![forbid(unsafe_code)]` | 根 crate 重导出与 `sieve` 二进制入口 |
| `tests/` + `benches/` | 39 | 72,100 | — | 集成测试、红队健全性/守护测试、微基准、Guard-Mutation（**133** 守卫） |

全仓锁定依赖（`Cargo.lock`）共 **19 个包**（含 8 个工作区 crate），核心 `--no-default-features` 构建仅依赖 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（零 `serde`、零 `memmap2`、零 `libc`、零 `proc-macro`；native CLI 可选启用 `mimalloc`）。

---

## 实测状态速览（`origin/main @ 3b3cb8f` + `#341` `sieve`，严格区分口径）

### 1. 健全性与门禁状态
- **Guard-Mutation**：**`133/133 KILLED`**（`tests/guard_mutation/guards.toml`，0 survived / 0 errors）。
- **Arena-238 (`round-2026-12`)**：`98/98 BAD`（0 误放行）+ `140/140 GOOD`（0 误拒收）。
- **Arena-494 + `either-12`（Lean `v4.38.0-rc1`）**：`234/234 BAD` + `260/260 GOOD` + `12/12 EITHER`（0 declines）。
- **Archived Leck 测试套件（`--with-magma`）**：`11/11` 夹具通过、`69/78` 精确对齐 + `9` 预期策略差异（`0` 非预期失败；`4/4` 伪造原语在 `--verify-builtins` 下全部拒收）、`8/8` 边界用例 `0` 崩溃、`6/6 magma-*` 全通过。
- **真实 `.olean` 工具链闭环**：Lean `v4.36.0`、`v4.37.0`（`.olean` v4）与 `v4.38.0-rc1`（`.olean` v5）的 `Init` / `Std` / `Lean`（eager 与 `--lazy-proofs`）全部 `ACCEPTED`。
- **实时缓存交叉审计（`--features verify-caches`）**：`init`/`std` NDJSON 与 `Init`/`Std --lazy-proofs` `.olean` 均实测 **0 mismatch**。

### 2. 9 大 NDJSON 语料 + `good/perf` 本地 Init+Std PGO 实测（`3b3cb8f`，`Arena s = instructions:u / 6e9`）
> **口径说明**：本机（Linux x86_64 Ryzen 7 9800X3D）采用与 `scripts/arena_build.sh --train-init` 一致的 `-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + `Init + Std` (`-j 1` & `-j 4`) LLVM PGO 编译与硬件 `instructions:u` 采集（与线上 `arena.lean-lang.org` 标定系数 `~0.996`）。

| 语料 | 状态 | `-j 1` PGO (`Arena s`) | `-j 4` PGO (`Arena s`) | `-j 8` PGO (`Arena s` / 墙钟) | Peak RSS (`-j 1` / `-j 4`) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `init-prelude` | ACCEPTED | `0.09B` (`0.02s`) | `0.11B` (`0.02s`) | — | `76.6M` / `225.2M` |
| `init` | ACCEPTED | `8.60B` (`1.43s`) | `9.53B` (`1.59s`) | — | `1,125.9M` / `1,779.2M` |
| `std` | ACCEPTED | `14.87B` (`2.48s`) | `16.10B` (`2.68s`) | — | `1,637.9M` / `2,114.6M` |
| `reachability` | ACCEPTED | `1.86B` (`0.31s`) | `1.91B` (`0.32s`) | — | `228.9M` / `329.4M` |
| `cedar` | ACCEPTED | `19.10B` (`3.18s`) | `20.88B` (`3.48s`) | — | `1,600.5M` / `2,145.5M` |
| `con-leche` | ACCEPTED | `20.19B` (`3.36s`) | `21.42B` (`3.57s`) | — | `1,684.4M` / `2,323.1M` |
| `navier-stokes-euler` | ACCEPTED | `32.76B` (`5.46s`) | `34.80B` (`5.80s`) | — | `1,840.0M` / `2,108.6M` |
| `cslib` | ACCEPTED | `51.12B` (`8.52s`) | `54.39B` (`9.06s`) | `57.01B` (`9.50s` / `4.83s`) | `2,126.4M` / `2,458.1M` |
| **`mathlib`** | **ACCEPTED** | **`140.51B` (`23.42s`)** | **`147.76B` (`24.63s`)** | **`154.47B` (`25.75s` / `10.1–11.9s`)** | **`2,937.5M` / `3,544.1M`** |
| **`good/perf` (46 用例合计)** | **46/46** | **`7.963B` (`1.33s`)** | — | — | `<= 323.1M` |

详细历史演进与上游榜单对比见 [`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md)。

---

## 文档导航

### 活跃核心文档
- **主干现状与活跃路线图（SSOT）**：[`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md)
- **v3 架构、依赖、归属与信任边界**：[`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)
- **协作总章程、安全分级与赛道指南**：[`docs/agents/TEAM_CHARTER.md`](./docs/agents/TEAM_CHARTER.md) | [`docs/agents/WEAK_MODEL_SOP.md`](./docs/agents/WEAK_MODEL_SOP.md)
- **基准演进账本**：[`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md) | [`bench_data/README.md`](./bench_data/README.md)
- **Arena 提交清单与 Checker YAML**：[`docs/arena/SUBMISSION_CHECKLIST.md`](./docs/arena/SUBMISSION_CHECKLIST.md) | [`docs/arena/sieve.yaml`](./docs/arena/sieve.yaml)
- **数据飞轮与 Goldbach 接入**：[`docs/DATA_FLYWHEEL.md`](./docs/DATA_FLYWHEEL.md) | [`docs/GOLDBACH_INTEGRATION_GUIDE.md`](./docs/GOLDBACH_INTEGRATION_GUIDE.md)
- **开源归属与许可证**：[`NOTICE`](./NOTICE) | [`LICENSE`](./LICENSE)

### 历史归档文档
- [`docs/INDUSTRIALIZATION_DISPATCH.md`](./docs/INDUSTRIALIZATION_DISPATCH.md) | [`docs/M4_TO_M6_DISPATCH_BLUEPRINT.md`](./docs/M4_TO_M6_DISPATCH_BLUEPRINT.md) | [`docs/agents/TASK_M0_M1_PLAN.md`](./docs/agents/TASK_M0_M1_PLAN.md) | [`docs/CHECKPOINT_LOG.md`](./docs/CHECKPOINT_LOG.md)

---

## 常用构建与门禁命令

```bash
# 1. 构建发布版 sieve 二进制
cargo build --release --locked --bin sieve
./target/release/sieve --help

# 2. 格式、Clippy 零告警、WASM32 零 I/O、Ring 0 minimal-tcb、全量测试与 force-iter 门禁
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo check -p flk-ir -p flk-kernel -p flk-builtins-audit -p flk-frontend -p flk-wasm \
  --no-default-features --target wasm32-unknown-unknown --locked
cargo test --no-default-features --features minimal-tcb -p flk-kernel --lib --release --locked
cargo test --workspace --release --locked
cargo test --release --locked --features force-iter -p flk-kernel --lib

# 3. 仓库卫生、文档链接、Arena YAML、基线 Schema 与脚本自检
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/sieve.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/run_scripts_selftest.py --strict

# 4. 守卫变异门禁（133 guards）
python3 scripts/check_guard_mutation.py --jobs 4 --strict
```
