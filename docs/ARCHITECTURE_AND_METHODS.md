# Sieve v2 架构、归属与信任边界手册 (`ARCHITECTURE_AND_METHODS.md`)

> **对齐基线**：`origin/main @ ab42f00`（`2026-12-28`，7-Crate Workspace，已含 Sieve v10 `#532` 与 Sieve v11 `#535`；v1 已于 PR `#315` 退役；本手册随 `flk-ir/arena/intern/` 模块化同步更新）。  
> **安全边界**：核心库 crate（`flk-ir`、`flk-kernel`、`flk-builtins-audit`、`flk-frontend`、`flk-wasm`、`src/`）全线 **`#![forbid(unsafe_code)]`**；受控 `unsafe` 仅存于 `crates/flk-cli/src/sandbox_linux.rs`（原始 syscall）与 `crates/flk-ffi/src/lib.rs`（C ABI 边界），受 `scripts/audit_repo_hygiene.py --strict` 白名单约束。  
> **发布配置**：`opt-level = 3`、`lto = "fat"`、`codegen-units = 1`、`panic = "abort"`（另提供 `release-fast`：`lto = "thin"`、`codegen-units = 16`）。

---

## 一、7-Crate 工作区实盘盘点（`ab42f00` + `arena/intern/` 模块化）

全仓共 **214,462 行 Rust**（142 个 `.rs` 文件，**831 条 `#[test]`**）+ **18,040 行脚本**（53 个文件：50 `.py` + 3 `.sh`）：

| Crate / 目录 | 文件数 | 总 LOC | 安全属性 | 职责与当前架构状态 |
| :--- | ---: | ---: | :--- | :--- |
| `crates/flk-ir` | 10 | 7,777 | `#![forbid(unsafe_code)]` | 纯不可变 IR：8B `PackedExpr` + `WideStore`、`CompactNames`（12B 扁平名表）、模块化 `arena/intern/{mod,table,hash,bulk,unpack,tests}.rs`（`nat_fast.rs` 已迁入 `flk-kernel/src/accel_vm/`） |
| `crates/flk-kernel` | 48 | 88,200 | `#![forbid(unsafe_code)]` | **物理双环内核**：**Ring 0 `tcb_core/`**（17 文件，19.2k prod LOC 权威 CIC 内核，可独立通过 `--no-default-features --features minimal-tcb` 编测与 WASM32 校验）与 **Ring 1 `accel_vm/`**（16 文件，25.3k prod LOC：`compute/`、`nat_fast.rs`、`prim_cert.rs`、`telescope.rs`、`copies.rs`、`scheduler.rs`，受 `accel-vm`/`compute-accel`/`prim-cert` 特性门物理隔离）+ `source/`/`direct`/`session`/`tx`/`readback`/`verify_cache` |
| `crates/flk-builtins-audit` | 7 | 3,902 | `#![forbid(unsafe_code)]` | 非 TCB 声明式原语审计器（`--verify-builtins`，`FamilySpec` + `RecHarness`，支持 `GlobalArena` 与 `DirectProgram`） |
| `crates/flk-frontend` | 35 | 36,850 | `#![forbid(unsafe_code)]` | 模块化 `parse/ndjson/`（完整支持 Lean `v4.38.0-rc1` / `lean4export 3.2.0` + 窗口并行零 `tzcnt` SWAR）、`parse/olean/`（`.olean`/`.olean.private`/`.olean.server` + `--lazy-proofs`）、`KPRF\x01`、`snapshot/`（`FLKSNAP` v1/v2）、`receipt/`、`axiom_audit`、`fs_safe`、`json`、`sha256`、`equiv` |
| `crates/flk-cli` | 9 | 9,112 | `#![deny(unsafe_code)]` | 模块化 CLI 编排（`args`/`base_env`/`daemon`/`ndjson`/`report`/`runner`）与 Linux Landlock v1–v6 / `seccomp(TSYNC)` 自沙箱（含 `--sandbox-strict` 零 `open/openat` 门禁） |
| `crates/flk-ffi` | 1 | 2,098 | `#![deny(unsafe_op_in_unsafe_fn)]` | 有状态/一次性 C ABI 绑定（`crates/flk-ffi/include/flk.h`），复用 `flk-wasm::VerifySession` 统一会话逻辑 |
| `crates/flk-wasm` | 1 | 1,145 | `#![forbid(unsafe_code)]` | 纯零 I/O `wasm32` 会话与核验封装（`rlib`） |
| `src/` | 2 | 23 | `#![forbid(unsafe_code)]` | 根 crate 重导出与二进制入口 |
| `tests/` | 34 | 66,725 | — | 共享 `tests/common/` 夹具、红队健全性/守护测试、Guard-Mutation（**128** 条守卫，覆盖 37 个文件） |
| `benches/` | 2 | 2,925 | — | 内核与 `.olean` 闭包独立微基准（与日常 `cargo test` 解耦） |

### 依赖面（`Cargo.lock` 共 19 个包）
- **核心纯 Rust（`--no-default-features`）**：`memchr`、`rustc-hash`、`num-bigint`、`num-traits`（传递依赖仅 `num-integer`、`autocfg`），**零 `serde`、零 `memmap2`、零 `libc`、零 `proc-macro`**。
- **Native CLI 可选**：`mimalloc`（`libmimalloc-sys`，构建期拉取 `cc`、`find-msvc-tools`、`shlex`）。

---

## 二、核心内核架构与 `Goldbach-Proofs/leck` 血缘说明

### 2.1 血缘与差异（Apache-2.0，详见根级 [`NOTICE`](../NOTICE)）
`crates/flk-kernel` 的 v2 引擎（PR `#315`）派生并改编自 **[`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（`leck/kernel/src/check/`，Apache-2.0）**，复用了其核心 `Val`/`Scope` 表示、模块划分、`index.rs` 哈希指纹与 `ValueCache`、`capture.rs` 稀疏环境裁剪、`locals.rs` `ABS` 位图槽位复用、`level.rs` `HIGH_VALUE = 1 << 16` `IMax` 判定、`inductive.rs` 递归器重建与 `quot.rs` 校验。

**`Sieve` 相对 `leck-kernel` 的主要增量与已完成的模块化演进**：
- **工程增量**：① 混合栈 + 堆迭代执行（`force-iter`），默认小栈与 `wasm32` 兼容；② `DirectProgram` 直写降级与单分配路径；③ 脱离 Lean 进程的纯安全 `.olean`/`.olean.private`/`.olean.server` 与 `--lazy-proofs`、`KPRF\x01` daemon、`FLKSNAP` v1/v2、`ReceiptV1`、声明式 `flk-builtins-audit`、Linux 自沙箱（含 `--sandbox-strict`）、`V2Transaction` 与 FFI/WASM 有状态会话；④ 完整 Lean `v4.38.0-rc1` (`lean4export 3.2.0`) 兼容。
- **已完成的结构收口（`#418`–`#535`）**：已将旧 `lib.rs`（11.4k）拆为 `heap`/`check`/`eval`/`replace`/`scheduler`/`session`/`tx`/`audit_support`；将旧 `compute.rs`（13.0k）拆为 `compute/` 10 文件并纳入默认开启的 `compute-accel` 特性门；将 `flk-cli/lib.rs` 拆为 9 文件；统一 `parse/olean/`、`parse/ndjson/`、`snapshot/`、`receipt/` 与 `flk-builtins-audit`（6.9k → 3.9k）；拆分 `flk-ir/arena/intern/`（去重 `unpack_expr_at`）。
- **下一阶段精简目标**：拆分当前最大单体 `crates/flk-kernel/src/source.rs`（~7.4k LOC），并去重 `parse/ndjson/{compact.rs,parallel.rs}` 间的双份 SWAR 解析循环。

### 2.2 `crates/flk-kernel` 内部模块分工（`ab42f00`）

| 模块 / 子目录 | 总 LOC | 职责 |
| :--- | ---: | :--- |
| `source.rs` | 7,431 | `GlobalArena` → 8B `SrcExpr` 降级、静态分类器（`DefFast`/`decl_prop_dom`/`decl_sort_arity`/`NOT_PROOF`/`TYPE_IND`）、64B `RecEntry::major`、`OwnedProgram` 与 `ProgramView`（下轮重点拆分目标） |
| `compute/`（10 文件） | 16,340 | 按需（call-by-need）Cheney GC 抽象机、`SharedNaturals`、结构分离器 `separated()`、递归模板与大数运算加速（受 `compute-accel` 特性门控，含 3,650 LOC 单测） |
| `equality.rs` | 4,424 | `same_syntax`、`eq`/`compare`、`eq_iter`、`eq_path_spill`、纯安全 `uf_parent` 同余、eta、proof irrelevance 与 `decl_prop_dom`/`NOT_PROOF` 位图跳过 |
| `nat.rs` / `prim_cert.rs` | 6,440 | 原生 `Nat` 算子、字面量/字符串校验展开与 O(1) 原语证书过滤 |
| `reduce.rs` | 3,509 | `core`/`whnf`/`delta`/`iota`/`quot`、多 λ 批量剥离、`reduce_iter` 与多跳 `proj_def_cache`/`proj_step_cache` |
| `infer.rs` / `telescope.rs` | 5,051 | 双向 `infer`/`check`、`known_type`、`.proj` 安全检查、编译常量望远镜（8B `TeleBinder` / 24B `TeleApp`）与 `GroupFact` 前缀缓存 |
| `scheduler.rs` / `decl.rs` | 6,293 | `RelatedOrder` 命名空间树 + 首类型类实例分组调度、中点前向窃取、作用域工作池、拓扑排序、增量 DAG 与跨波环检测 |
| `direct.rs` / `session.rs` / `tx.rs` | 6,061 | NDJSON 直写零中转 `DirectProgram`、有状态 `V2Session` 与事务回滚 `V2Transaction` |
| `heap.rs` / `check.rs` / `eval.rs` / `replace.rs` | 4,445 | 32B `ValEntry` AoS、64B `Binding`、L2 `const`/`reg1`/`reg2` 驻留缓存、`Heap` 池与求值/替换主循环 |
| `index.rs` / `level.rs` / `capture.rs` / `inductive.rs` / `quot.rs` / `locals.rs` | 6,415 | 开放寻址 hash-cons 索引、零分配 `Levels` 与 `IMax` 决策、`capture_mask_fast8`/8-step 稀疏环境裁剪、归纳/正性/递归器重建与 `Quot` 校验 |
| `readback.rs` / `verify_cache.rs` / `audit_support.rs` / `copies.rs` / `error.rs` / `lib.rs` | 4,239 | 有界迭代 DAG 回读、`--features verify-caches` 差分校验、审计视图、副本共享与错误类型 |
| `tests.rs` / `eval_workspace_tests.rs` | 9,038 | 内核单元测试与优化/健全性回归套件 |

---

## 三、信任边界与架构说明（诚实清单）

1. **检查策略（`CheckPolicy`）**：
   - `.ndjson` 与独立 `.kproof` 默认 **`StrictArena`**：拒收 `unsafe`/`partial`（exit 1），对 `Lean.trustCompiler`/`ofReduceBool`/`ofReduceNat` 返回 `Declined`（exit 2）。
   - 加载 `.olean` 基座时默认 **`OleanLibrary`**：跳过 `unsafe`（记入 `unsafe_skipped` 且对安全声明不可见）；编译器偏定义在隔离 Phase 2 核验且不可见于安全声明；接受编译器信任公理（记入 `trust_axioms`），`ReceiptV1` 标记为 **`tainted_verified`**。
   - `--serve-kproof`、FFI/WASM 会话叠加的 `.kproof` 始终强制 `StrictArena` 与编译器信任公理门禁。
2. **原生 `Nat` 调度与 `--verify-builtins`**：常驻 `prim_cert` 轻量证书与可选 `--verify-builtins`（声明式 `FamilySpec`）配合覆盖伪造原语校验（Lean 4.38 `bad-prelude/*` 全通）；对不可信导出建议启用 `--verify-builtins`。
3. **`.flksnap` 快照不是加密认证**：`FLKSNAP` v1/v2 使用单层**无密钥** SHA-256 防止意外损坏，仅用于同一可信边界内的缓存预热；FFI/WASM 会话明确拒收 `--lazy-proofs` 快照。
4. **`--lazy-proofs` 确实校验全部证明**：`parse/olean/lazy.rs` 按波次核验并跨波检测依赖环，CLI 保守附加 `LazyProofsPartial` 污点标记。
5. **纯安全物理边界（实测归档）**：在 `#![forbid(unsafe_code)]` 与默认 `~3.0–3.5 GiB` 内存约束下，独立 Kill-Gate（`ABL-97`）已证实 AST-first 符号核验在无 8k+ 行 AVX2/BMI2/直接线程化汇编支撑时劣于 `Val`-first NbE；Sieve 坚持 100% 纯安全、极低内存与全场景工程完整性优先。

---

## 四、`scripts/` 工具池分类（53 文件 / 18,040 LOC）

> **治理原则**：禁止新建冗余脚本；仅允许复用、修复缺陷或在确认零引用后删重。

| 用途域 | 活跃脚本 |
| :--- | :--- |
| **CI 与卫生门禁** | `scripts/audit_repo_hygiene.py`、`scripts/check_repo_docs.py`、`scripts/verify_arena_yaml.py`、`scripts/validate_baselines_schema.py`、`scripts/run_scripts_selftest.py`、`scripts/run_mt_arena_matrix.py`、`scripts/check_tier_b_pr.py`、`scripts/check_release_readiness.py`、`scripts/check_guard_mutation.py` |
| **构建与 PGO** | `scripts/arena_build.sh`、`scripts/pgo.sh`、`scripts/test_windows_pgo.sh` |
| **Arena 语料与回归** | `scripts/run_arena_bench.py`、`scripts/profile_slowest.py`、`scripts/bench_diff.py`、`scripts/check_perf_budget.py`、`scripts/extract_perf_budget.py`、`scripts/compare_arena_leaderboard.py`、`scripts/ingest_arena_leaderboard.py`、`scripts/arena_manifest.py`、`scripts/check_arena_266_parity.py`、`scripts/audit_bad98_coverage.py`、`scripts/bench_7way_local.py` |
| **`.olean` / `KProof` / 守护** | `scripts/bench_olean_suite.py`、`scripts/bench_leck_baseline.py`、`scripts/render_olean_vs_leck.py`、`scripts/bench_init_matrix.py`、`scripts/render_lazy_rss_report.py`、`scripts/bench_goldbach_kproof.py`、`scripts/bench_kproof_daemon.py`、`scripts/check_kproof_axioms_report.py`、`scripts/inspect_kproof.py`、`scripts/audit_local_oleans.py`、`scripts/scan_olean_tree.py`、`scripts/analyze_olean_imports.py`、`scripts/inspect_olean_header.py`、`scripts/inspect_olean_region.py` |
| **排障与差分 Fuzz** | `scripts/inspect_ndjson.py`、`scripts/check_ndjson_refs.py`、`scripts/minimize_ndjson.py`、`scripts/mutate_ndjson.py`、`scripts/fuzz_ndjson_ci.py`、`scripts/dual_kernel_fuzz.py`、`scripts/kproof_shrink.py` |
| **飞轮与报表** | `scripts/flywheel_run.py`、`scripts/update_bench_history.py`、`scripts/render_html_dashboard.py`、`scripts/render_release_card.py`、`scripts/render_demo2_dashboard.py`、`scripts/export_flamegraph_summary.py`、`scripts/diff_flamegraph_summary.py`、`scripts/diff_microbench.py`、`scripts/pack_bench_bundle.py` |
