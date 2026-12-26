# Sieve 主干现状与交接账本 (`HANDOFF_ROADMAP.md`)

> **用途**：本文件是 `Sieve`（原 `fast-lean-kernel`，`https://github.com/goldbach-proofs-resources/sieve`）的**单一状态事实源（SSOT）与跨会话交接入口**。  
> **快照时间**：`2026-12-21`（对照 `origin/main @ 2c322ce`）。  
> **当前阶段**：工业化收口 Phase 0–2 及第一轮全面性能优化（`#348`–`#417`）已合入 `main`；当前进入**架构精简、两层 TCB 隔离、Lean `v4.38.0-rc1` (`3.2.0`) 完备性与全场景性能升级阶段（`#418`–`#426`）**。

---

## 一、主干实况盘点（`origin/main @ 2c322ce`）

| 维度 | 实测数值 | 状态与说明 |
| :--- | :--- | :--- |
| **Rust 总代码量** | **173,270 LOC**（72 个 `.rs` 文件） | `crates/` **109,310** + `src/` **23** + `tests/` **63,937** |
| **核心内核（`flk-kernel`）** | **50,798 LOC**（17 个 `.rs` 文件） | `#![forbid(unsafe_code)]`；通过 `wasm32-unknown-unknown --no-default-features` 与 `--features force-iter`；`#418`–`#420` 正在清理死代码并拆出 `compute-accel` 特性门 |
| **Rust `#[test]` 计数** | **705 条**（`crates/` 259 + `tests/` 446，含 28 `#[ignore]`） | 全量 `cargo test --workspace --release --locked` 与 `--features force-iter` 全绿 |
| **Guard-Mutation 守卫** | **104 条**（`tests/guard_mutation/guards.toml`） | 全量 **104/104 KILLED**（覆盖 20 个源文件） |
| **直接/锁定依赖** | `Cargo.lock` **19 个包**（含 8 个 workspace crate） | 核心 `--no-default-features` 仅 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（无 `serde`/`memmap2`/`libc`） |
| **`scripts/` 工具池** | **53 个文件**（50 `.py` + 3 `.sh`，17,874 LOC） | `#418` 已清理 7 个零引用历史脚本；保持冻结新建冗余脚本原则 |
| **开源归属（`NOTICE`）** | **已完备** | 根级 [`NOTICE`](../NOTICE) 与 `README.md` / `docs/arena/sieve.yaml` 写明派生自 `Goldbach-Proofs/leck`（Apache-2.0） |
| **正确性回归基线** | **全绿** | Arena-238 **`98/98 BAD` + `140/140 GOOD`**；Archived Leck Suite `73/78` + `5` 默认策略差异（`0` 失败，`4/4` 伪造原语 `--verify-builtins` 拒收）+ `7/7` 边界 + `6/6 magma-*`；**9/9 大型 NDJSON 语料全通** |

---

## 二、本地同机 Native + Init-PGO 实测基线（`origin/main @ 2c322ce`，`-j 4`）

采用与 `arena.lean-lang.org` 一致的 `-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + `init.ndjson` PGO 编译，通过硬件 `instructions:u`（`Arena s = instr / 6e9`）+ `--stats` 单调墙钟 + CPU + `maxrss` 采集：

| 语料 | 状态 | `instructions:u` | Arena 虚拟时间 | 墙钟 / CPU | Peak RSS |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `init-prelude` | ACCEPTED | 0.10B | 0.02s | 0.032s / 0.08s | 120.4 MiB |
| `init` | ACCEPTED | 15.67B | 2.61s | 1.320s / 3.88s | 848.6 MiB |
| `std` | ACCEPTED | 24.92B | 4.15s | 2.188s / 6.50s | 934.4 MiB |
| `reachability` | ACCEPTED | 6.79B | 1.13s | 0.334s / 0.48s | 302.5 MiB |
| `cedar` | ACCEPTED | 38.88B | 6.48s | 3.096s / 9.55s | 970.6 MiB |
| `con-leche` | ACCEPTED | 34.61B | 5.77s | 2.726s / 8.77s | 1,083.5 MiB |
| `navier-stokes-euler` | ACCEPTED | 58.65B | 9.78s | 5.361s / 15.69s | 1,124.5 MiB |
| `cslib` | ACCEPTED | 97.15B | 16.19s | 10.024s / 28.64s | 1,264.5 MiB |
| `mathlib` | ACCEPTED | 270.34B | 45.06s | 26.282s / 74.71s | 2,003.6 MiB |
| `magma-list-deep-n21` | ACCEPTED | 0.07B | 0.01s | 0.011s / 0.02s | 98.5 MiB |
| `magma-list-deep-n36` | ACCEPTED | 0.21B | 0.04s | 0.019s / 0.02s | 92.4 MiB |
| `magma-list-pair-n7` | ACCEPTED | 0.62B | 0.10s | 0.037s / 0.03s | 104.2 MiB |
| `magma-list-pair-n21` | ACCEPTED | 5.95B | 0.99s | 0.311s / 0.28s | 122.1 MiB |
| `magma-string-n4` | ACCEPTED | 0.91B | 0.15s | 0.078s / 0.18s | 206.3 MiB |
| `magma-string-pair-n9` | ACCEPTED | 1.51B | 0.25s | 0.091s / 0.21s | 224.3 MiB |

完整历史基线与多对手演进账本见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)。

---

## 三、当前活跃路线图（`#418`–`#426` 与存量跟踪单）

### Wave 1–2：架构精简与两层 TCB 隔离
- **`#418`** `refactor(ir,tests,repo)`：清理 `flk-ir`/`decl.rs` 死代码与重复 DFS/拓扑排序、抽离 `tests/common/` 与 `benches/`、精简过期脚本与刷新文档。
- **`#419`** `refactor(frontend,bindings,kernel)`：消除跨 crate 重复健全性写面（统一 `flk-ffi`/`flk-wasm` `VerifySession`、合并 `fs_safe`/`sha256`/`json`/`axiom_audit`、统一 `source`/`direct` 声明构造与 `ProgramView` 审计）。
- **`#420`** `refactor(kernel,cli)`：新增默认开启的 `compute-accel` 特性门实现最小 TCB 编译隔离，拆分 `compute.rs` / `flk-kernel/lib.rs` / `flk-cli/lib.rs` 三大巨石文件，统一线程池与迭代单步辅助函数。
- **`#421`** `refactor(frontend)`：将 5 个 `.olean` 文件整合为 `parse/olean/`（消除循环依赖与头部漂移），模块化 `snapshot/`、`receipt/`、`kproof`、`reexport`（关联 `#310`）。

### Wave 3：Lean 4.38 完备性与声明式内置原语校验
- **`#422`** `feat(frontend,kernel)`：模块化 `parse/ndjson/` 并完整支持 Lean `v4.38.0-rc1` / `lean4export 3.2.0`（逐归纳块标志、`byteArrayVal`、严格 `natVal`/Unicode、`Sort(max 1 u)` `Quot`、完备宇宙比较与扩展 eta）。
- **`#423`** `refactor(audit,kernel)`：声明式 `FamilySpec` + `RecHarness` 重构 `flk-builtins-audit` 与常驻 O(1) 过滤原语校验（零拒绝覆盖 `bad-prelude/*`）。

### Wave 4：全场景吞吐与内存升级
- **`#424`** `perf(frontend,kernel)`：纯安全 `64 MiB` 窗口并行 NDJSON 解析 + 证明感知 Forward-Factoring + Reverse-Tail LPT 调度。
- **`#425`** `perf(ir,kernel)`：2-bit `uses`、`CompactNames` 下沉与统一 8B 紧凑存储（消除 `.olean` 双份驻留并进一步压低 `mathlib` RSS，关联 `#310`）。
- **`#426`** `perf(kernel,compute,arena)`：NbE 热路径升级（8B stored-hash 表、冷 Pi/`Bound` 单探针旁路、统一 DAG 派生规则、`decl_epoch` 负向缓存、熔断 `AlphaCache`、修复 6 处 `perf/*` 缺口、升级 `Init + Std` PGO 与 `docs/arena/sieve.yaml`）。

### 其他存量开放单
- **`#310`**：外部 `.olean` `Batteries`/`Mathlib` 内存与性能跟踪（由 `#421` + `#425` 联合收口）。
- **`#338`（PR `#365`）**：`docs/GOLDBACH_INTEGRATION_GUIDE.md` 对齐 v2。
- **`#341`（`IND-302`）**：Cargo package 与二进制原子改名 `fast-lean-kernel` → `sieve`（安排在大规模重构稳定后落地）。

---

### CI 测试配置对照

提交前可运行 `python3 scripts/bench_ci_profiles.py --preflight`。它在独立的
`target/ci-preflight` 中依次执行工作区和两组 `force-iter` 测试。仅在这三个
Cargo 命令中覆盖 `release-fast` 的 LTO 为 `off`，保留 16 个代码生成单元。
这组配置记为 `release-fast-no-lto`，仓库原有的 `release-fast` 仍使用 ThinLTO。

手动运行 `Paired Cargo test profiles`，或在干净的 Linux 检出中用 GNU time 执行
`python3 scripts/bench_ci_profiles.py --out /tmp/sieve-profiles`（输出目录须不存在）。
脚本先用锁文件预取依赖，再在独立空目标目录中分别执行正式 `release` 和上述
预检的同一套测试，随后按相反顺序复用各自的目录重跑。冷启动只指目标目录，
文件系统缓存仍由两组共享。可用 `--reverse` 交换首轮顺序，或用 `--thin` 对照
原有的 `release-fast`。

检查产物中的 `report.json`、每阶段测试日志及 GNU time 原始值。只有四轮测试
均成功、分阶段测试名和忽略状态一致时才写入 `matched=true`。墙钟、CPU 和单进程
峰值 RSS 用于衡量 CI 测试成本。该对照不测 Arena 内核性能，也不替代正式发布、
差分、CLI 冒烟或 Arena 检查。

## 四、下次会话唤醒步骤

1. 阅读本文件与 [`docs/agents/TEAM_CHARTER.md`](./agents/TEAM_CHARTER.md)，确认当前活跃 PR 与文件锁。
2. 执行 `git fetch --all --prune` 同步 `origin/main`，在独立 `git worktree` 中开发。
3. 提交 PR 前必须本地跑通全套离线 CI 门禁、`wasm32`、`force-iter`、`check_guard_mutation.py --strict`、Arena-238、Archived Leck Suite（`--with-magma`）与 9 大库同口径 A/B。

---

## 附录：历史里程碑摘要

- **M0–M5（2026-12-07 → 2026-12-09，v1）**：建成双世界 `ExprPool` ↔ `NbeArena` 引擎、显式栈 Lazy NbE、`.olean`/`.olean.private` 两阶段 `--lazy-proofs`、`KPRF\x01` 守护、`ReceiptV1` 与 Guard-Mutation CI。
- **v2 切换（2026-12-16，PR `#315`）**：引入派生自 `Goldbach-Proofs/leck` 的单值域统一 `Val` 内核并拆分为 7-Crate 工作区。
- **工业化收口与第一轮性能突破（2026-12-17 → 2026-12-20，PR `#333`–`#417`）**：补齐 `NOTICE` 与 Phase 0–2 全部安全/沙箱/快照/FFI/WASM 收口，Guard-Mutation 增至 `104/104 KILLED`，新增 `DirectProgram`、16B `Memo`/`Cell`、直映缓存、L3 `Heap` 保持、纯安全 `uf_parent` 同余等优化，将本地 Native + Init-PGO `mathlib` `-j 4` 压至 `270.34B`（`45.06s`）。
