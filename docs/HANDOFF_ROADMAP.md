# Sieve 主干现状与交接账本 (`HANDOFF_ROADMAP.md`)

> **用途**：本文件是 `Sieve`（原 `fast-lean-kernel`，`https://github.com/goldbach-proofs-resources/sieve`）的**单一状态事实源（SSOT）与跨会话交接入口**。  
> **快照时间**：`2026-12-31`（对照 `origin/main @ 3b3cb8f` + `#341` `sieve` 原子更名，已合入 Sieve v3 架构 4-PR `#549`–`#552` 与后续 18-PR 工程波 `#553`–`#571`）。  
> **当前阶段**：Sieve v3 物理双环（Ring 0 `tcb_core/` vs Ring 1 `accel_vm/`）、规范统一 `ExprStore`、`SharedCodeStore`/`PlanVm`/`CasesVm`/`quick_ind`、Lean `v4.37`/`v4.38` `.olean` v4/v5、`FLKSNAP v2` 单遍流式加载与 one-shot NDJSON 快速退出均已合入 `main`；现转入 **P0 产品化/跨平台 CI/发布（`#341`、`#572`）→ P1 真实墙钟与 `bad/perf` 突破（`#573`）+ Lake/诊断/韧性/生态封装（`#574`）→ P2 Ring 0 TCB 瘦身与 Mathlib4 `.olean` 权威对拍（`#575`）**。

---

## 一、主干实况盘点（`origin/main @ 3b3cb8f` + `#341` `sieve`）

| 维度 | 实测数值 | 状态与说明 |
| :--- | :--- | :--- |
| **Rust 总代码量** | **237,886 LOC**（159 个 `.rs` 文件） | `flk-kernel` 100,671 / `flk-frontend` 39,346 / `flk-cli` 9,443 / `flk-ir` 9,157 / `tests/` 69,178 / `benches/` 2,922 |
| **核心双环内核（`flk-kernel`）** | **Ring 0 `tcb_core/` 19,572 prod LOC** / **Ring 1 `accel_vm/` 35,047 prod LOC** | `#![forbid(unsafe_code)]`；通过 `wasm32`、`minimal-tcb`（139/139）、`force-iter` 与 `--features verify-caches`（0 mismatch） |
| **Guard-Mutation 守卫** | **133 条**（`tests/guard_mutation/guards.toml`） | 全量 **133/133 KILLED**（0 survived / 0 errors，fail-closed-all） |
| **直接/锁定依赖** | `Cargo.lock` **19 个包**（含 8 个 workspace crate） | 核心 `--no-default-features` 仅 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（无 `serde`/`memmap2`/`libc`） |
| **正确性回归基线** | **全绿（0 declines）** | Arena-238 (`round-2026-12`) **`98/98 BAD` + `140/140 GOOD`**；Lean `v4.38.0-rc1` Arena-494 + `either-12` **`234/234 BAD` + `260/260 GOOD` + `12/12 EITHER`**；Archived Leck `69/78` exact + `9` 预期策略差异（`0` 失败，`4/4` 伪造原语 `--verify-builtins` 拒收）+ `8/8` 边界 + `6/6 magma-*`；**9/9 大型语料 + Lean `v4.36/v4.37/v4.38-rc1` `.olean` 全通** |

---

## 二、本地同机 Native + Init+Std PGO 实测基线（Live Lean `v4.38.0-rc1`）

采用与 `scripts/arena_build.sh --train-init` 一致的 `-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + `Init + Std` (`-j 1` & `-j 4`) PGO 编译，通过硬件 `instructions:u`（`Arena s = instr / 6e9`）+ `--stats` 单调墙钟 + CPU + `maxrss` 采集（Ryzen 7 9800X3D）：

| 语料 | `3b3cb8f` `-j 1` PGO (`Arena s`) | `3b3cb8f` `-j 4` PGO (`Arena s`) | `3b3cb8f` `-j 8` PGO (`Arena s`) | Native `-j 4`（无 PGO） | 峰值 RSS (`-j 1` / `-j 4`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `init-prelude` | `0.09B` (`0.02s`) | `0.11B` (`0.02s`) | — | `0.11B` | `76.6M` / `225.2M` |
| `init` | `8.60B` (`1.43s`) | `9.53B` (`1.59s`) | — | `10.01B` | `1,125.9M` / `1,779.2M` |
| `std` | `14.87B` (`2.48s`) | `16.10B` (`2.68s`) | — | `17.00B` | `1,637.9M` / `2,114.6M` |
| `reachability` | `1.86B` (`0.31s`) | `1.91B` (`0.32s`) | — | `2.03B` | `228.9M` / `329.4M` |
| `cedar` | `19.10B` (`3.18s`) | `20.88B` (`3.48s`) | — | `21.99B` | `1,600.5M` / `2,145.5M` |
| `con-leche` | `20.19B` (`3.36s`) | `21.42B` (`3.57s`) | — | `22.38B` | `1,684.4M` / `2,323.1M` |
| `navier-stokes-euler` | `32.76B` (`5.46s`) | `34.80B` (`5.80s`) | — | `36.21B` | `1,840.0M` / `2,108.6M` |
| `cslib` | `51.12B` (`8.52s`) | `54.39B` (`9.06s`) | `57.01B` (`9.50s`) | `57.13B` | `2,126.4M` / `2,458.1M` |
| **`mathlib`** | **`140.51B` (`23.42s`)** | **`147.76B` (`24.63s`)** | **`154.47B` (`25.75s`)** | **`154.33B`** | **`2,937.5M` / `3,544.1M`** |
| **`good/perf` (46)** | **`7.963B` (`1.33s`)** | — | — | — | `<= 323.1M` |
| **`bad/perf` (8)** | **`5.934B` (`0.99s`)** | — | — | — | `<= 151.5M` |

完整历史基线与演进账本见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)。

---

## 三、当前活跃路线图（P0 → P1 → P2）

1. **P0（产品化、跨平台 CI 与发布基础 — `#341`, `#572`）**：
   - `#341`：完成 Cargo package 与 CLI 二进制原子更名 `fast-lean-kernel` → `sieve`；
   - `#572`：PR CI 升级至 `round-2026-12`（238 用例）并补齐 `macos-latest` / `windows-latest` 跨平台矩阵，新增多平台 `release.yml`（Linux x86_64/aarch64、macOS arm64、Windows x64 + `SHA256SUMS.txt`），刷新 `README.md` / `HANDOFF_ROADMAP.md` / `ARCHITECTURE_AND_METHODS.md` / `docs/arena/sieve.yaml`。
2. **P1-Perf（`#573` — 真实墙钟、`bad/perf` 与 `good/perf` #1 突破）**：
   - 攻克 `bad/perf`（`5.93B` → `< 1.5B`）与 `good/perf` 前 4 大头（`7.96B` → `< 6.5B` 夺回全球第一）；
   - 优化单指针 `WorkerSlab` / `commit_slab` 串行解析瓶颈与 `-j 8` 多核 L3 局部性（提升 IPC 与真实墙钟），并将 `#568` `AsciiNameBytes` 接入 `.olean` 前端。
3. **P1-Eco（`#574` — Lean 生态、诊断与生产韧性）**：
   - 新增 `sieve lake` / `lean4checker` 兼容入口与人类可读 Lean 表达式错误 Pretty-Printer；
   - 清除生产路径上的 `unwrap/expect` 风险并为 `--serve-kproof` 增加请求级内存上限；
   - 发布正式可加载 `flk-wasm` (`cdylib` + JS/TS)、Python 绑定与 `cargo-fuzz` 持久化目标。
4. **P2-TCB（`#575` — 极简可审计 Ring 0 与权威对拍）**：
   - Ring 0 `tcb_core/` 从 `19.6K` 生产 LOC 瘦身至 `<= 6K–8K` LOC 并建立 `lean4lean` 规范逐条映射；
   - 发布 Mathlib4 真实 `.olean` 端到端对拍官方 `lean4checker` 的可复现基准报告。

---

## 四、下次会话唤醒步骤

1. 阅读本文件与 [`docs/agents/TEAM_CHARTER.md`](./agents/TEAM_CHARTER.md)，确认当前活跃 PR 与文件锁。
2. 执行 `git fetch --all --prune` 同步 `origin/main`，在独立 `git worktree` 中开发。
3. 提交 PR 前必须本地跑通全套离线 CI 门禁、`wasm32`、`minimal-tcb`、`force-iter`、`check_guard_mutation.py --strict`、Arena-238、Arena-494、Archived Leck Suite（`--with-magma`）与 9 大库同口径 A/B。

---

## 附录：历史里程碑摘要

- **M0–M5（2026-12-07 → 2026-12-09，v1）**：建成双世界 `ExprPool` ↔ `NbeArena` 引擎、显式栈 Lazy NbE、`.olean`/`.olean.private` 两阶段 `--lazy-proofs`、`KPRF\x01` 守护、`ReceiptV1` 与 Guard-Mutation CI。
- **v2 切换与工业化 Phase 0–2（2026-12-16 → 2026-12-20，PR `#315`–`#417`）**：引入派生自 `Goldbach-Proofs/leck` 的单值域统一 `Val` 内核，拆分为 7-Crate 工作区，补齐 `NOTICE`、自沙箱、FFI/WASM 与 `DirectProgram`（`mathlib` `-j 4` 压至 `270.34B` / `45.06s`）。
- **Sieve v6–v12 与 Lean 4.38 完备性（2026-12-21 → 2026-12-28，PR `#418`–`#543`）**：模块化拆解与 Lean `v4.38.0-rc1` 全套兼容，将 `mathlib` Init+Std PGO 压至 `167.88B` (`-j 4`) / `158.88B` (`-j 1`)。
- **Sieve v3 双环统一架构与 Wave 1–4（2026-12-29 → 2026-12-31，PR `#549`–`#571`）**：落地智能 `pin_end`、Ring 0/Ring 1 物理隔离（`minimal-tcb`）、统一 `ExprStore`（12B `SrcNode`）、`SharedCodeStore`/`PlanVm`/`CasesVm`/`quick_ind`、Compute Template VM 融合 + `v320` String/ByteArray、纯安全 SWAR `AsciiNameBytes`、Lean `v4.37/v4.38` `.olean` v4/v5、`FLKSNAP v2` 单遍流式加载与 one-shot NDJSON 快速退出，将 `mathlib` Init+Std PGO 推进至 **`140.51B` (`23.42s`, `-j 1`, `2.94 GiB`) / `147.76B` (`24.63s`, `-j 4`) / `154.47B` (`25.75s`, `-j 8`)**，`good/perf` 46 用例压至 **`7.963B` (`1.33s`)**。
