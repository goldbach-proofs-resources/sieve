# Sieve v2 架构、归属与信任边界手册 (`ARCHITECTURE_AND_METHODS.md`)

> **对齐基线**：`origin/main @ 2c322ce`（`2026-12-21`，7-Crate Workspace；v1 已于 PR `#315` 退役）。  
> **安全边界**：核心库 crate（`flk-ir`、`flk-kernel`、`flk-builtins-audit`、`flk-frontend`、`flk-wasm`、`src/`）全线 **`#![forbid(unsafe_code)]`**；受控 `unsafe` 仅存于 `crates/flk-cli/src/sandbox_linux.rs`（原始 syscall）与 `crates/flk-ffi/src/lib.rs`（C ABI 边界），受 `scripts/audit_repo_hygiene.py --strict` 白名单约束。  
> **发布配置**：`opt-level = 3`、`lto = "fat"`、`codegen-units = 1`、`panic = "abort"`（另提供 `release-fast`：`lto = "thin"`、`codegen-units = 16`）。

---

## 一、7-Crate 工作区实盘盘点（`2c322ce`）

全仓共 **173,270 行 Rust**（72 个 `.rs` 文件，**705 条 `#[test]`**，含 28 条 `#[ignore]`）+ **17,874 行脚本**（53 个文件：50 `.py` + 3 `.sh`）：

| Crate / 目录 | 文件数 | 总 LOC | 安全属性 | 职责与当前架构重点 |
| :--- | ---: | ---: | :--- | :--- |
| `crates/flk-ir` | 5 | 9,320 | `#![forbid(unsafe_code)]` | 16B `ExprHot`、`GlobalArena`、`nat_fast.rs`（`u64` 快路径与自定义大整数算术）；`#418`/`#425` 清理死代码并下沉紧凑存储 |
| `crates/flk-kernel` | 17 | 50,798 | `#![forbid(unsafe_code)]` | **核心内核**：统一值域 `Val` 引擎、调度器、`DirectProgram`、`V2Session`/`V2Transaction`、`compute.rs`（12,997）、`lib.rs`（11,434）；`#420` 拆分大文件并以 `compute-accel` 特性实现两层 TCB 隔离 |
| `crates/flk-builtins-audit` | 1 | 6,915 | `#![forbid(unsafe_code)]` | 非 TCB 可选原语锁固器（`--verify-builtins`，支持 `GlobalArena` 与 `DirectProgram`）；`#423` 重构为声明式 `FamilySpec` |
| `crates/flk-frontend` | 15 | 29,387 | `#![forbid(unsafe_code)]` | NDJSON、`.olean`/`.olean.private`/`.olean.server`、`KPRF\x01`、`FLKSNAP` v1/v2、`ReceiptV1`、守护协议、`equiv.rs`；`#421`/`#422` 统一 `.olean` 解码并升级 Lean `v4.38.0-rc1` (`3.2.0`) |
| `crates/flk-cli` | 2 | 9,710 | `#![deny(unsafe_code)]` | CLI 编排与 Linux Landlock v1–v6 / `seccomp(TSYNC)` 自沙箱（含 `--sandbox-strict` 零 `open/openat` 门禁） |
| `crates/flk-ffi` | 1 | 2,384 | `#![deny(unsafe_op_in_unsafe_fn)]` | 有状态/一次性 C ABI 绑定（`crates/flk-ffi/include/flk.h`）；`#419` 统一复用 `flk-wasm::VerifySession` |
| `crates/flk-wasm` | 1 | 796 | `#![forbid(unsafe_code)]` | 纯零 I/O `wasm32` 会话与核验封装（`rlib`） |
| `src/` | 2 | 23 | `#![forbid(unsafe_code)]` | 根 crate 重导出与二进制入口 |
| `tests/` | 28 | 63,937 | — | 集成测试、红队健全性/守护测试、Guard-Mutation（**104** 守卫）；`#418` 抽离 `tests/common/` 与 `benches/` |

### 依赖面（`Cargo.lock` 共 19 个包）
- **核心纯 Rust（`--no-default-features`）**：`memchr`、`rustc-hash`、`num-bigint`、`num-traits`（传递依赖仅 `num-integer`、`autocfg`），**零 `serde`、零 `memmap2`、零 `libc`、零 `proc-macro`**。
- **Native CLI 可选**：`mimalloc`（`libmimalloc-sys`，构建期拉取 `cc`、`find-msvc-tools`、`shlex`）。

---

## 二、核心内核架构与 `Goldbach-Proofs/leck` 血缘说明

### 2.1 血缘与差异（Apache-2.0，详见根级 [`NOTICE`](../NOTICE)）
`crates/flk-kernel` 的 v2 引擎（PR `#315`）派生并改编自 **[`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（`leck/kernel/src/check/`，Apache-2.0）**，复用了其核心 `Val`/`Scope` 表示、模块划分、`index.rs` 哈希指纹与 `ValueCache`、`capture.rs` 稀疏环境裁剪、`locals.rs` `ABS` 位图槽位复用、`level.rs` `HIGH_VALUE = 1 << 16` `IMax` 判定、`inductive.rs` 递归器重建与 `quot.rs` 校验。

**`Sieve` 相对 `leck-kernel` 的主要增量与结构治理目标**：
- **增量价值**：① 混合栈 + 堆迭代执行（`force-iter`），默认小栈与 `wasm32` 兼容；② `DirectProgram` 直写降级与单分配路径；③ 脱离 Lean 进程的纯安全 `.olean`/`.olean.private`/`.olean.server` 与 `--lazy-proofs`、`KPRF\x01` daemon、`FLKSNAP` v1/v2、`ReceiptV1`、`flk-builtins-audit`、Linux 自沙箱（含 `--sandbox-strict`）、`V2Transaction` 与 FFI/WASM 有状态会话。
- **架构精简路线（`#418`–`#426`）**：当前 `flk-kernel` 达 `50.8k` LOC（主要由 `compute.rs` `13.0k`、`lib.rs` `11.4k`、`source.rs` `4.1k`、`direct.rs` `3.5k`、`decl.rs` `3.3k` 构成）。后续按 `#418`–`#423` 系统收口：清理死代码与跨 crate 重复写面、以默认开启的 `compute-accel` 特性实现最小 TCB 隔离编译、拆分三大巨石文件、统一 `source`/`direct` 与 `.olean` 管线，并补齐 Lean `v4.38.0-rc1` (`lean4export 3.2.0`) 完备性。

### 2.2 `crates/flk-kernel` 内部模块分工（`2c322ce`）

| 模块 | 总 LOC | 职责 |
| :--- | ---: | :--- |
| `compute.rs` | 12,997 | 按需（call-by-need）Cheney GC 抽象机、`SharedNaturals`、结构分离器 `separated()`、递归模板与大数运算加速（`#420` 拆分并挂入 `compute-accel` 特性门） |
| `lib.rs` | 11,434 | `Val`/`Scope`/`Binding`/`Heap`/`Memo`、`eval`/`replace`、连续权重 LPT 调度器、`V2Session`/`V2Transaction`、`audit_support` |
| `source.rs` | 4,106 | `GlobalArena` → 8B `SrcExpr` 降级、`MData` 剥离、`OwnedProgram`、`ProgramView` |
| `direct.rs` | 3,497 | NDJSON 直写零中转 `DirectProgram`、`CompactNames`、单分配降级 |
| `decl.rs` | 3,280 | 拓扑排序、增量 DAG、流式波次定理环检测、声明头校验 |
| `nat.rs` | 2,792 | 原生 `Nat` 算子与字面量/字符串校验展开 |
| `equality.rs` | 2,559 | `same_syntax`、`eq`/`compare`、`eq_iter`、纯安全 `uf_parent` 同余、eta、proof irrelevance |
| `infer.rs` | 2,170 | 双向 `infer`/`check`、`known_type`（`ABS` 位隔离）、`.proj` 安全检查 |
| `reduce.rs` | 2,028 | `core`/`whnf`/`delta`/`iota`/`quot` 与 `reduce_iter` |
| `readback.rs` | 1,562 | 有界迭代 DAG 回读与冷路径 PrettyPrinter |
| `level.rs` | 1,075 | 宇宙池、`leq`/`eq` 与 `IMax` 分裂决策 |
| `capture.rs` | 971 | 基于 `expr_uses` 位图的稀疏闭包环境裁剪 |
| `inductive.rs` | 915 | 互递归/嵌套归纳、严格正性、大消除/`is_k`、递归器与 iota 规则重建 |
| `index.rs` | 598 | 开放寻址 hash-cons 索引、直映 `EqCache`/`LevelLeqCache` 与 16B `ValueCache` |
| `bignat_slab.rs` | 570 | 紧凑大整数 slab 存储 |
| `quot.rs` | 149 | `Eq`/`Quot`/`Quot.mk`/`Quot.lift`/`Quot.ind` 校验 |
| `locals.rs` | 95 | 可复用 eigen-variable 槽位位图 |

---

## 三、信任边界与架构说明（诚实清单）

1. **检查策略（`CheckPolicy`）**：
   - `.ndjson` 与独立 `.kproof` 默认 **`StrictArena`**：拒收 `unsafe`/`partial`（exit 1），对 `Lean.trustCompiler`/`ofReduceBool`/`ofReduceNat` 返回 `Declined`（exit 2）。
   - 加载 `.olean` 基座时默认 **`OleanLibrary`**：跳过 `unsafe`（记入 `unsafe_skipped` 且对安全声明不可见）；编译器偏定义在隔离 Phase 2 核验且不可见于安全声明；接受编译器信任公理（记入 `trust_axioms`），`ReceiptV1` 标记为 **`tainted_verified`**。
   - `--serve-kproof`、FFI/WASM 会话叠加的 `.kproof` 始终强制 `StrictArena` 与编译器信任公理门禁。
2. **原生 `Nat` 调度与 `--verify-builtins`**：默认关闭 `--verify-builtins` 时，内置原语按名字与轻量签名分发；对不可信导出建议启用 `--verify-builtins`（`#423` 将推进常驻 O(1) 过滤前置原语校验）。
3. **`.flksnap` 快照不是加密认证**：`FLKSNAP` v1/v2 使用单层**无密钥** SHA-256 防止意外损坏，仅用于同一可信边界内的缓存预热；FFI/WASM 会话明确拒收 `--lazy-proofs` 快照。
4. **`--lazy-proofs` 确实校验全部证明**：`olean_lazy.rs` 按波次核验并跨波检测依赖环，CLI 保守附加 `LazyProofsPartial` 污点标记。
5. **当前架构与演进待办（跟踪于 GitHub Issues `#418`–`#426`、`#310`、`#338`、`#341`）**：
   - `#418`–`#421`：死代码与测试公共夹具收口、跨 crate 重复写面消除、`compute-accel` 两层 TCB 隔离与巨石文件拆分、`.olean`/前端模块化；
   - `#422`：Lean `v4.38.0-rc1` (`lean4export 3.2.0`) 完整支持；
   - `#423`：声明式 `flk-builtins-audit` 与 O(1) 过滤常驻原语校验；
   - `#424`–`#426`：纯安全窗口并行 NDJSON 解析、2-bit `uses` / 紧凑 IR 消除 `.olean` 双份驻留（`#310`）、NbE 热路径与 `Init + Std` PGO 升级。

---

## 四、`scripts/` 工具池分类（53 文件 / 17,874 LOC）

> **治理原则**：禁止新建冗余脚本；仅允许复用、修复缺陷或在确认零引用后删重（`#418` 已清理 7 个历史运维/零引用脚本）。

| 用途域 | 活跃脚本 |
| :--- | :--- |
| **CI 与卫生门禁** | `scripts/audit_repo_hygiene.py`、`scripts/check_repo_docs.py`、`scripts/verify_arena_yaml.py`、`scripts/validate_baselines_schema.py`、`scripts/run_scripts_selftest.py`、`scripts/run_mt_arena_matrix.py`、`scripts/check_tier_b_pr.py`、`scripts/check_release_readiness.py`、`scripts/check_guard_mutation.py` |
| **构建与 PGO** | `scripts/arena_build.sh`、`scripts/pgo.sh`、`scripts/test_windows_pgo.sh` |
| **Arena 语料与回归** | `scripts/run_arena_bench.py`、`scripts/profile_slowest.py`、`scripts/bench_diff.py`、`scripts/check_perf_budget.py`、`scripts/extract_perf_budget.py`、`scripts/compare_arena_leaderboard.py`、`scripts/ingest_arena_leaderboard.py`、`scripts/arena_manifest.py`、`scripts/check_arena_266_parity.py`、`scripts/audit_bad98_coverage.py`、`scripts/bench_7way_local.py` |
| **`.olean` / `KProof` / 守护** | `scripts/bench_olean_suite.py`、`scripts/bench_leck_baseline.py`、`scripts/render_olean_vs_leck.py`、`scripts/bench_init_matrix.py`、`scripts/render_lazy_rss_report.py`、`scripts/bench_goldbach_kproof.py`、`scripts/bench_kproof_daemon.py`、`scripts/check_kproof_axioms_report.py`、`scripts/inspect_kproof.py`、`scripts/audit_local_oleans.py`、`scripts/scan_olean_tree.py`、`scripts/analyze_olean_imports.py`、`scripts/inspect_olean_header.py`、`scripts/inspect_olean_region.py` |
| **排障与差分 Fuzz** | `scripts/inspect_ndjson.py`、`scripts/check_ndjson_refs.py`、`scripts/minimize_ndjson.py`、`scripts/mutate_ndjson.py`、`scripts/fuzz_ndjson_ci.py`、`scripts/dual_kernel_fuzz.py`、`scripts/kproof_shrink.py` |
| **飞轮与报表** | `scripts/flywheel_run.py`、`scripts/update_bench_history.py`、`scripts/render_html_dashboard.py`、`scripts/render_release_card.py`、`scripts/render_demo2_dashboard.py`、`scripts/export_flamegraph_summary.py`、`scripts/diff_flamegraph_summary.py`、`scripts/diff_microbench.py`、`scripts/pack_bench_bundle.py` |
