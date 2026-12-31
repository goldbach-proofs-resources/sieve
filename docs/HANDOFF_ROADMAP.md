# Sieve 主干现状与交接账本 (`HANDOFF_ROADMAP.md`)

> **用途**：本文件是 `Sieve`（原 `fast-lean-kernel`，`https://github.com/goldbach-proofs-resources/sieve`）的**单一状态事实源（SSOT）与跨会话交接入口**。  
> **快照时间**：`2026-12-28`（对照 `origin/main @ ab42f00`，已合入 Sieve v9 `#530`、增量快照 `#533`、Sieve v10 `#532` 与 Sieve v11 `#535`）。  
> **当前阶段**：v2 架构大拆解（`#418`–`#426`）、Lean `v4.38.0-rc1` (`lean4export 3.2.0`) 全套完备性、以及 Sieve v6–v11 纯安全 `Val`-first NbE 性能跃升均已合入 `main`；现转入**代码精简、剩余单体模块化、高价值存量 Issue 落地与稳健工程演进阶段**。

---

## 一、主干实况盘点（`origin/main @ ab42f00` + `arena/intern/` 模块化）

| 维度 | 实测数值 | 状态与说明 |
| :--- | :--- | :--- |
| **Rust 总代码量** | **214,462 LOC**（142 个 `.rs` 文件） | `crates/` **144,789** + `src/` **23** + `tests/` **66,725** + `benches/` **2,925** |
| **核心内核（`flk-kernel`）** | **79,686 LOC**（40 个 `.rs` 文件） | `#![forbid(unsafe_code)]`；通过 `wasm32-unknown-unknown --no-default-features`、`--features force-iter` 与 `--features verify-caches`；`compute/` 受 `compute-accel` 特性门隔离 |
| **Rust `#[test]` 计数** | **831 条**（`crates/` 368 + `tests/` 453 + `benches/` 10） | 全量 `cargo test --workspace --release --locked` 与 `--features force-iter` (166/166) 全绿 |
| **Guard-Mutation 守卫** | **128 条**（`tests/guard_mutation/guards.toml`） | 全量 **128/128 KILLED**（覆盖 37 个源文件；`flk-ir/src/arena/intern/` 全目录 fail-closed 保护） |
| **直接/锁定依赖** | `Cargo.lock` **19 个包**（含 8 个 workspace crate） | 核心 `--no-default-features` 仅 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（无 `serde`/`memmap2`/`libc`） |
| **`scripts/` 工具池** | **54 个文件**（51 `.py` + 3 `.sh`） | 保持冻结新建冗余脚本原则 |
| **开源归属（`NOTICE`）** | **已完备** | 根级 [`NOTICE`](../NOTICE) 与 `README.md` / `docs/arena/sieve.yaml` 写明派生自 `Goldbach-Proofs/leck`（Apache-2.0） |
| **正确性回归基线** | **全绿（0 declines）** | Arena-238 **`98/98 BAD` + `140/140 GOOD`**；Lean `v4.38.0-rc1` Arena-494 + `either-12` **`234/234 BAD` + `260/260 GOOD` + `12/12 EITHER`**；Archived Leck Suite `69/78` exact + `9` 预期策略差异（`0` 失败，`4/4` 伪造原语 `--verify-builtins` 拒收）+ `8/8` 边界 + `6/6 magma-*`；**9/9 大型语料全通** |

---

## 二、本地同机 Native + Init+Std PGO 实测基线（Live Lean `v4.38.0-rc1`）

采用与 `scripts/arena_build.sh --train-init` 一致的 `-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + `Init + Std` (`-j 1` & `-j 4`) PGO 编译，通过硬件 `instructions:u`（`Arena s = instr / 6e9`）+ `--stats` 单调墙钟 + CPU + `maxrss` 采集（Ryzen 7 9800X3D）：

| 语料 | `origin/main` (v11 `#535`) `-j 4` PGO | `origin/main` (v11 `#535`) `-j 1` PGO | Native `-j 4` / `-j 1`（无 PGO） | 峰值 RSS (`-j 4` / `-j 1`) |
| :--- | ---: | ---: | ---: | ---: |
| `init-prelude` | `0.112B` (`0.02s`) | `0.100B` (`0.02s`) | `0.117B` / `0.105B` | `191M` / `65M` |
| `init` | `13.099B` (`2.18s`) | `11.610B` (`1.94s`) | `14.143B` / `12.400B` | `1,915M` / `1,571M` |
| `std` | `20.533B` (`3.42s`) | `18.980B` (`3.16s`) | `21.896B` / `20.238B` | `2,216M` / `1,752M` |
| `reachability` | `2.523B` (`0.42s`) | `2.471B` (`0.41s`) | `2.735B` / `2.668B` | `342M` / `249M` |
| `cedar` | `25.772B` (`4.30s`) | `23.858B` (`3.98s`) | `27.227B` / `25.305B` | `2,180M` / `1,716M` |
| `con-leche` | `25.550B` (`4.26s`) | `24.128B` (`4.02s`) | `27.111B` / `25.613B` | `2,146M` / `1,712M` |
| `navier-stokes-euler` | `38.399B` (`6.40s`) | `35.796B` (`5.97s`) | `40.347B` / `37.570B` | `2,296M` / `1,767M` |
| `cslib` | `65.191B` (`10.87s`) | `60.587B` (`10.10s`) | `68.618B` / `63.763B` | `2,511M` / `2,310M` |
| **`mathlib`** | **`173.681B` (`28.95s`)** | **`164.145B` (`27.36s`)** | **`182.184B` / `172.320B`** | **`3,445M` / `3,283M`** |

完整历史基线与演进账本见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)。

---

## 三、当前活跃路线图与架构精简队列

### 1. 架构精简与代码治理队列（零性能退化前提）
- **已完成（PR `#537` / `#536`）**：拆分 `crates/flk-ir/src/arena/intern.rs`（5,924 LOC 单体）为 `intern/{mod,table,hash,bulk,unpack,tests}.rs`，去重 ~200 LOC `unpack_expr_at`/`const_levels_of_packed` 重复实现，补齐 `check_guard_mutation.py` 目录级 fail-closed 保护，并刷新 `ARCHITECTURE_AND_METHODS.md` 与本手册至 `origin/main @ ab42f00`。
- **下一波**：
  1. 拆分全库最大单体 `crates/flk-kernel/src/source.rs`（7,431 LOC）为 `source/{mod,expr,classify,lower,program,tests}.rs` 并同步 10 条 `guards.toml` 锚点与目录级 fail-closed 保护；
  2. 去重 `crates/flk-frontend/src/parse/ndjson/{compact.rs,parallel.rs}` 间的双份 SWAR `app`/`name` 解码循环（~600 LOC）；
  3. 筛选并落地高价值存量 Open Issues（健全性测试缺口、快照内存峰值、经 A/B 实证收益的内核/前端改进）；
  4. 择机通过独立原子 PR 完成 **`#341`（`IND-302`）** Cargo package 与二进制改名 `fast-lean-kernel` → `sieve`。

### 2. 存量性能边界记录
- `#465`（旧 v5 Wave 3 单）已结单归档：大量实证消融（含纯安全 AST-first Kill-Gate `ABL-97` 与 90+ 项负消融记录）证实，在 `#![forbid(unsafe_code)]` + `~3.3 GiB` 内存约束下，Sieve 现有 `Val`-first NbE 已接近纯安全物理边界，后续以代码精简、真实 `.olean`/增量工程体验与严格 A/B 验证的稳健改进为主。

---

## 四、下次会话唤醒步骤

1. 阅读本文件与 [`docs/agents/TEAM_CHARTER.md`](./agents/TEAM_CHARTER.md)，确认当前活跃 PR 与文件锁。
2. 执行 `git fetch --all --prune` 同步 `origin/main`，在独立 `git worktree` 中开发。
3. 提交 PR 前必须本地跑通全套离线 CI 门禁、`wasm32`、`force-iter`、`check_guard_mutation.py --strict`、Arena-238、Archived Leck Suite（`--with-magma`）与 9 大库同口径 A/B。

### CI 测试配置对照

提交前可运行 `python3 scripts/bench_ci_profiles.py --preflight`。它在独立的
`target/ci-preflight` 中依次执行工作区和两组 `force-iter` 测试。仅在这三个
Cargo 命令中覆盖 `release-fast` 的 LTO 为 `off`，保留 16 个代码生成单元。
这组配置记为 `release-fast-no-lto`，仓库原有的 `release-fast` 仍使用 ThinLTO。

手动运行 `Paired Cargo test profiles`，或在干净的 Linux 检出中用 GNU time 执行
`python3 scripts/bench_ci_profiles.py --out /tmp/sieve-profiles`（输出目录须不存在）。
脚本先用锁文件预取依赖，再在独立空目标目录中分别执行正式 `release` 和上述
预检的同一套测试，随后按相反顺序复用各自的目录重跑。冷启动只指目标目录，
文件系统缓存仍由两组共享。可用 `--reverse` 交换首轮顺序，用 `--thin` 对照
原有的 `release-fast`，或用 `--scratch-dir` 指定临时目标根目录。

检查产物中的 `report.json`、每阶段测试日志及 GNU time 原始值。只有四轮测试
均成功、分阶段测试名和忽略状态一致时才写入 `matched=true`。墙钟、CPU 和单进程
峰值 RSS 用于衡量 CI 测试成本。该对照不测 Arena 内核性能，也不替代正式发布、
差分、CLI 冒烟或 Arena 检查。

---

## 附录：历史里程碑摘要

- **M0–M5（2026-12-07 → 2026-12-09，v1）**：建成双世界 `ExprPool` ↔ `NbeArena` 引擎、显式栈 Lazy NbE、`.olean`/`.olean.private` 两阶段 `--lazy-proofs`、`KPRF\x01` 守护、`ReceiptV1` 与 Guard-Mutation CI。
- **v2 切换与工业化 Phase 0–2（2026-12-16 → 2026-12-20，PR `#315`–`#417`）**：引入派生自 `Goldbach-Proofs/leck` 的单值域统一 `Val` 内核，拆分为 7-Crate 工作区，补齐 `NOTICE`、自沙箱、FFI/WASM 与 `DirectProgram`（`mathlib` `-j 4` 压至 `270.34B` / `45.06s`）。
- **架构拆解 + Lean 4.38 完备性 + Sieve v6–v11（2026-12-21 → 2026-12-28，PR `#418`–`#535`）**：拆解 `lib.rs`/`compute.rs`/`flk-cli`/`olean`/`ndjson`/`snapshot`/`flk-builtins-audit`，打通 Lean `v4.38.0-rc1` (`3.2.0`) `234/234 BAD + 260/260 GOOD + 12/12 EITHER`（0 declines），Guard-Mutation 增至 `128/128 KILLED`，并借 32B `ValEntry`、64B `Binding`、64B `RecEntry::major`（零 `vzeroupper`）、L2 `const`/`reg1`/`reg2` 缓存、编译望远镜、`RelatedOrder`+实例分组、`GroupFact`、`proj_step_cache` 与零 `tzcnt` SWAR 解析将 `mathlib` Init+Std PGO 从 `270.34B` 压至 **`173.68B` (`28.95s`, `-j 4`) / `164.15B` (`27.36s`, `-j 1`)**，同时将默认峰值内存锁定在 `3.28–3.45 GiB`。
