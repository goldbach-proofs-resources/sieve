# Sieve v3 架构、归属与信任边界手册 (`ARCHITECTURE_AND_METHODS.md`)

> **对齐基线**：`origin/main @ fa87785`（Lean `v4.38.0-rc1`，7-Crate Workspace，已合入 Sieve v3 双环统一 IR `#549`–`#552`、Wave 1–4 `#553`–`#571` 及产品化/性能/生态/TCB/健全性波 `#576`–`#598`；v1 已于 PR `#315` 退役）。  
> **安全边界**：核心库 crate（`flk-ir`、`flk-kernel`、`flk-builtins-audit`、`flk-frontend`、`src/`）全线 **`#![forbid(unsafe_code)]`**；`flk-wasm` 执行 `#![deny(unsafe_code)]` 且零 `unsafe` 块（仅 `#[no_mangle]` WASM32 导出符号窄域放行）；受控 `unsafe` 仅存于 `crates/flk-cli/src/sandbox_linux.rs`（原始 syscall）、`crates/flk-cli/src/report.rs`（RSS 遥测 FFI）与 `crates/flk-ffi/src/lib.rs`（C ABI 边界），全受 `scripts/audit_repo_hygiene.py --strict` 白名单约束。  
> **发布配置**：`opt-level = 3`、`lto = "fat"`、`codegen-units = 1`、`panic = "abort"`（另提供 `release-fast`：`lto = "thin"`、`codegen-units = 16`）。

---

## 一、7-Crate 工作区实盘盘点（`origin/main @ fa87785`）

全仓共 **271,746 行 Rust**（168 个 `.rs` 文件）+ `fuzz/`（5 目标 / 97 LOC）+ **18,986 行脚本**（54 个文件：51 `.py` + 3 `.sh`）：

| Crate / 目录 | 文件数 | 总 LOC | 安全属性 | 职责与当前架构状态 |
| :--- | ---: | ---: | :--- | :--- |
| `crates/flk-ir` | 11 | 9,157 | `#![forbid(unsafe_code)]` | 规范统一 `ExprStore`（12B `SrcNode` + `PagedHighUses` + 有界 `Lists`）、零 `from_utf8` SWAR `AsciiNameBytes`、`GlobalArena` 与单遍流式 `SnapshotExprStoreBuilder` |
| `crates/flk-kernel` | 58 | 116,145 | `#![forbid(unsafe_code)]` | **物理双环内核**（全 crate 生产代码 `79,389` LOC / `73,510` SLOC，按 Rust `cfg(not(test))` 精确剔除全部 `#[cfg(test)]`、`#[cfg(all(test, ...))]` 及外部测试文件）：**Ring 0 `tcb_core/`**（17 文件，`23,984` 生产 LOC / `22,333` SLOC，权威 CIC 内核，可独立通过 `--no-default-features --features minimal-tcb` 编测与 WASM32 校验）与 **Ring 1 `accel_vm/`**（23 文件，`38,422` 生产 LOC / `35,612` SLOC，含 `compute/` 10 文件 / `18,799` 生产 LOC，受特性门物理隔离）+ 模块化 `source/`（8 文件 / `4,542` 生产 LOC）+ 顶层编排（10 文件 / `12,441` 生产 LOC） |
| `crates/flk-builtins-audit` | 7 | 5,148 | `#![forbid(unsafe_code)]` | 非 TCB 声明式原语审计器（`--verify-builtins`，`FamilySpec` + `RecHarness`，含 Lean v4.38 `ByteArray`/`IsValidUTF8` 链式钉扎，受可选 `builtins-audit` 特性门控） |
| `crates/flk-frontend` | 36 | 42,219 | `#![forbid(unsafe_code)]` | 模块化 `parse/ndjson/`（Lean `v4.38.0-rc1` / `lean4export 3.2.0` + 窗口并行零 `tzcnt` SWAR）、`parse/olean/`（v2–v5 覆盖 Lean `v4.36`–`v4.38-rc1` + framing-only 1-bit bitmap 扫描与零二次解码降级 `#592` + `--lazy-proofs`）、`KPRF\x01`、单遍流式 `FLKSNAP` v1/v2、`receipt/`、`axiom_audit`、`fs_safe`、`json`、`sha256` 与统一无 I/O `verify` 会话模块 |
| `crates/flk-cli` | 10 | 10,392 | `#![deny(unsafe_code)]` | 模块化 `sieve` CLI 编排、`lake.rs`（`sieve lake` / `lean4checker` 项目与工具链自动发现 `#580`）、可读 Lean 表达错误诊断、`--parse-threads`（`#585`）、`--max-request-mib` 请求配额（`#580`）、one-shot NDJSON 快速退出与 Linux Landlock v1–v6 / `seccomp(TSYNC)` 自沙箱（含 `--sandbox-strict`） |
| `crates/flk-ffi` | 1 | 2,242 | `#![deny(unsafe_op_in_unsafe_fn)]` | 有状态/一次性 C ABI 绑定（`crates/flk-ffi/include/flk.h`），已于 `#581` 与 `flk-wasm` 解耦，直接复用 `flk-frontend::verify::VerifySession`；配套零依赖 Python 绑定 `bindings/python/`（`sieve-lean`） |
| `crates/flk-wasm` | 2 | 1,395 | `#![deny(unsafe_code)]` | 纯零 I/O `wasm32` 会话与线性内存 ABI（`rlib` + `cdylib`，`wasm_abi.rs`，零 `unsafe` 块，仅 `#[no_mangle]` 导出符号窄域放行）；配套零依赖 JS/TS 包装 `bindings/js/`（`@sieve-lean/wasm`） |
| `src/` | 2 | 24 | `#![forbid(unsafe_code)]` | 根 crate 重导出与 `sieve` 二进制入口 |
| `tests/` | 39 | 82,102 | — | 共享 `tests/common/` 夹具、红队健全性/守护测试、Ring 0 vs Ring 1 原语变异差分 Fuzzer（`tests/fuzz_differential_soundness.rs`）、Guard-Mutation（**154** 条守卫，fail-closed-all） |
| `benches/` | 2 | 2,922 | — | 内核与 `.olean` 闭包独立微基准（与日常 `cargo test` 解耦） |
| `fuzz/` | 5 | 97 | — | 独立 `cargo-fuzz` libFuzzer 工作区（`fuzz_ndjson_direct`、`fuzz_olean_parser`、`fuzz_kproof_parser`、`fuzz_snapshot_decoder`、`fuzz_builtin_soundness`），与主 `Cargo.lock` 物理隔离 |

### 依赖面（`Cargo.lock` 共 19 个包）
- **核心纯 Rust（`--no-default-features`）**：`memchr`、`rustc-hash`、`num-bigint`、`num-traits`（传递依赖仅 `num-integer`、`autocfg`），**零 `serde`、零 `memmap2`、零 `libc`、零 `proc-macro`**。
- **Native CLI 可选**：`mimalloc`（`libmimalloc-sys`，构建期拉取 `cc`、`find-msvc-tools`、`shlex`）。

---

## 二、核心内核架构与 `Goldbach-Proofs/leck` 血缘说明

### 2.1 血缘与差异（Apache-2.0，详见根级 [`NOTICE`](../NOTICE)）
`crates/flk-kernel` 的 v2/v3 引擎（PR `#315` 起）派生并改编自 **[`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（`leck/kernel/src/check/`，Apache-2.0）**，复用了其核心 `Val`/`Scope` 表示、模块划分、`index.rs` 哈希指纹与 `ValueCache`、`capture.rs` 稀疏环境裁剪、`locals.rs` `ABS` 位图槽位复用、`level.rs` `HIGH_VALUE = 1 << 16` `IMax` 判定、`inductive.rs` 递归器重建与 `quot.rs` 校验。

**`Sieve` 相对 `leck-kernel` 的主要增量与已完成的结构演进**：
- **工程增量**：① 混合栈 + 堆迭代执行（`force-iter`），默认小栈与 `wasm32` `cdylib` 兼容；② 物理双环隔离（Ring 0 `tcb_core/` 独立 `minimal-tcb` 门禁 vs Ring 1 `accel_vm/`）与规范统一 `ExprStore`（12B `SrcNode`）；③ 脱离 Lean 进程的纯安全 `.olean`/`.olean.private`/`.olean.server`（v2–v5，含 `--lazy-proofs` 与 framing-only 1-bit bitmap 扫描 `#592`）、`sieve lake` / `lean4checker` 自动发现 CLI 与 Lean 表达 Pretty-Printer（`#580`）、`KPRF\x01` daemon（含 `--max-request-mib`）、`FLKSNAP` v1/v2、`ReceiptV1`、声明式 `flk-builtins-audit`、Linux 自沙箱（含 `--sandbox-strict`）、`V2Transaction`、JS/TS & Python 绑定与 `cargo-fuzz`；④ 完整 Lean `v4.38.0-rc1` (`lean4export 3.2.0`) 兼容。
- **已完成的结构收口（`#418`–`#598`）**：完成 `flk-kernel` 物理双环拆分（`tcb_core/` 17 文件 vs `accel_vm/` 23 文件，`#550`/`#583` 抽离 `topo.rs` 与 `eq_accel`/`nat_accel`/`reduce_accel` 使 Ring 0 按精确 `cfg(not(test))` 剥离口径缩减 **`-4,924` 生产 LOC**（`28,169 → 23,245`，**`-17.5%`**）/ **`-4,602` SLOC**（`26,250 → 21,648`，**`-17.5%`**；PR `#583` 标题中的 `-25%` 源于早期朴素 pre-test-mod 截断口径 `19.6K`；合入 `#589` UTF-8 加固后 `fa87785` 为 `23,984` 生产 LOC / `22,333` SLOC））；将原单体 `source.rs` 拆分为模块化 8 文件 `source/` 目录（`4,542` 生产 LOC）；统一 `flk-frontend/src/verify.rs` 并在 `#581` 解耦 `flk-ffi` 与 `flk-wasm`；将 `flk-cli` 拆为 10 文件（含 `lake.rs`）；在 `accel_vm/compute/` 落地 `TemplateVM`（`#595`/`#598`）、零 memset SLP `BigNatSlab`（`#578`/`#594`）与 `#342` 符号验证 `ListSnoc`/`ListSet`（`#591`）。
- **持续精简方向**：进一步去重 `parse/ndjson/{compact.rs,parallel.rs}` 间的双份 SWAR 解析循环，并在保持 `lean4lean` 逐条映射的前提下持续收敛 Ring 0 `tcb_core/` 审计体积。

### 2.2 `crates/flk-kernel` 物理双环与模块分工（`origin/main @ fa87785`，58 文件 / 116,145 总 LOC / 79,389 生产 LOC / 73,510 SLOC）

> **生产代码统计口径**：按 Rust `cfg(not(test))` 精确词法/语法剥离全部 `#[cfg(test)]` 与 `#[cfg(all(test, ...))]` 条目、模块、内联测试钩子及其附着文档注释与外部测试文件（含 `accel_vm/mod.rs` 1,901L、`scheduler.rs` 1,635L、`tcb_core/heap.rs` 114L 等 `#[cfg(all(test, ...))]` 测试模块），且保留含参数级 `#[cfg(test)]` 的生产函数（如 `scheduler.rs::run_locality_worker_core`）；剥离后的纯生产代码经 `cargo check` 全 5 组构建目标（default、`minimal-tcb`、`verify-caches`、`wasm32`、`--bin sieve`）零错误零告警验证。

| 分层 / 模块 | 文件数 | 生产 LOC（总 LOC） | 职责 |
| :--- | ---: | ---: | :--- |
| **Ring 0 `tcb_core/`** | **17** | **23,984**（28,922） | **权威 CIC 信任基（22,333 SLOC，`--no-default-features --features minimal-tcb` 独立编测，映射详见 [`docs/specs/LEAN4LEAN_TRACEABILITY.md`](./specs/LEAN4LEAN_TRACEABILITY.md)）** |
| └─ `tcb_core/{equality,reduce,infer,check}.rs` | 4 | —（12,699） | `same_syntax` / `eq` / `eq_iter` / proof irrelevance / 函数与结构 eta、`core`/`whnf`/`delta`/`iota`/`Quot`、双向 `infer`/`check`/`.proj` 安全检查与声明前缀可见性 |
| └─ `tcb_core/{nat,level,inductive,quot}.rs` | 4 | —（7,905） | 权威 `Nat`/`String`/`ByteArray`/`IsValidUTF8`（`#589`）字面量校验与展开、`Levels` 多项式/析取 `IMax`/`≤` 判定、互归纳严格正性与递归器重建、`Quot` 四原语校验 |
| └─ `tcb_core/{index,heap,capture,eval,replace,mod,error,decl,locals}.rs` | 9 | —（8,318） | 开放寻址 hash-cons 索引、32B `ValEntry` / 16B `Memo` / 64B `Binding` 与宽并行 `-j 5..=8` Heap 档位（`#579`）、稀疏环境裁剪、求值/捕获避免替换、4B `V2Error` 与声明元数据 |
| **Ring 1 `accel_vm/`** | **23** | **38,422**（57,634） | **可选性能加速器（35,612 SLOC，`minimal-tcb` 下零编入；通过 `--features verify-caches` 与 `fuzz_differential_soundness` 实时差分审计）** |
| └─ `accel_vm/compute/` | 10 | 18,799（31,141） | 按需 Cheney-GC 抽象机（`machine.rs`、`gc.rs`、`state.rs`、`disjoint.rs`）、`TemplateVM` 递归融合/统一 `finish_val`/幂等 `PropProof` 折叠与 `expr_uses_params_runtime` 守卫（`template.rs`，`#595`/`#598`）、零 memset PGO-proof SLP `BigNatSlab`（`bignat_slab.rs`、`nat_ops.rs`，`#578`/`#594`）、`#342` 符号验证 `List.concat` (`Cell::ListSnoc`) & `List.set`（`stdlib_probe.rs`，`#591`）及 11.3K LOC 单测 |
| └─ `accel_vm/{prim_cert,scheduler,nat_fast,telescope,mod}.rs` | 5 | —（18,826） | O(1) 原语证书（`prim_cert.rs`）、`RelatedOrder` 命名空间树 + 首实例分组 + 中点前向窃取调度器（`scheduler.rs`）、Karatsuba/NTT/Lehmer-GCD 大整数（`nat_fast.rs`）、编译常量望远镜 `TelePatNode`/`GroupFact`（`telescope.rs`）与 Ring 0 桩件桥接（`mod.rs`） |
| └─ `accel_vm/{reduce_accel,quick_ind,plan_vm,copies,eq_accel,cases_vm,nat_accel,code_store}.rs` | 8 | —（7,667） | 无锁两级 L1/L2 字节码存储（`code_store.rs`）、确定性 AST 寄存器机 `PlanVm`、`CasesVm` 决策树、只接受快速归纳核验 `quick_ind`、alpha 副本规范化 `copies` 及从 Ring 0 抽离的 `eq_accel`/`nat_accel`/`reduce_accel`（`#583`） |
| **模块化 `source/`** | **8** | **4,542**（5,461） | `classify.rs`（静态分类与位图）、`sync.rs`（`CheckPolicy` 策略门）、`program.rs`（`OwnedProgram`/`ProgramView`）、`subset.rs`（DAG 环检测）、`lower.rs`（保留名与降级）、`expr.rs`（crate 内 8B `SrcExpr`）、`mod.rs`、`tests.rs` |
| **顶层编排与测试** | **10** | **12,441**（24,128） | `direct.rs`（NDJSON 零中转 `DirectProgram`）、`topo.rs`（不可信外围拓扑排序，从 Ring 0 抽离 `#583`）、`readback.rs`（有界迭代 DAG 回读与 Lean 表达 `PrettyPrinter` `#580`）、`session.rs`、`tx.rs`、`verify_cache.rs`、`audit_support.rs`、`lib.rs` + `eval_workspace_tests.rs`/`tests.rs`（10.5K LOC） |

---

## 三、信任边界与架构说明（诚实清单）

1. **检查策略（`CheckPolicy`）**：
   - `.ndjson` 与独立 `.kproof` 默认 **`StrictArena`**：拒收 `unsafe`/`partial`（exit 1），对 `Lean.trustCompiler`/`ofReduceBool`/`ofReduceNat` 返回 `Declined`（exit 2）。
   - 加载 `.olean` 基座时默认 **`OleanLibrary`**：跳过 `unsafe`（记入 `unsafe_skipped` 且对安全声明不可见）；编译器偏定义在隔离 Phase 2 核验且不可见于安全声明；接受编译器信任公理（记入 `trust_axioms`），`ReceiptV1` 标记为 **`tainted_verified`**。
   - `--serve-kproof`（支持 `--max-request-mib` 请求级内存配额 `#580`）、FFI/WASM 会话叠加的 `.kproof` 始终强制 `StrictArena` 与编译器信任公理门禁。
2. **原生 `Nat` 调度与 `--verify-builtins`**：常驻 `prim_cert` 轻量证书与可选 `--verify-builtins`（声明式 `FamilySpec`，含 `#589` `ByteArray`/`IsValidUTF8` 校验）配合覆盖伪造原语校验（Lean 4.38 `bad-prelude/*` 全通）；对不可信导出建议启用 `--verify-builtins`。
3. **`.flksnap` 快照不是加密认证**：`FLKSNAP` v1/v2 使用单层**无密钥** SHA-256 防止意外损坏，仅用于同一可信边界内的缓存预热；FFI/WASM 会话默认拒收 `--lazy-proofs` 快照，仅在显式 opt-in `allow_lazy_v2 = true` 且携带 `SEC_LAZY_META` 的 `FLKSNAP\x02` 时接受（`#581`；旧版 v1 惰性快照恒拒收）。
4. **`--lazy-proofs` 确实校验全部证明**：`parse/olean/lazy.rs` 按波次核验并跨波检测依赖环，CLI 保守附加 `LazyProofsPartial` 污点标记。
5. **纯安全物理边界（实测归档）**：在 `#![forbid(unsafe_code)]` 与默认 `~3.0–3.6 GiB` 内存约束下，独立 Kill-Gate（`ABL-97`）已证实 AST-first 符号核验在无 8k+ 行 AVX2/BMI2/直接线程化汇编支撑时劣于 `Val`-first NbE；Sieve 坚持 100% 纯安全、极低内存与全场景工程完整性优先。

---

## 四、`scripts/` 工具池分类（54 文件 / 18,986 LOC）

> **治理原则**：禁止新建冗余脚本；仅允许复用、修复缺陷或在确认零引用后删重。

| 用途域 | 活跃脚本 |
| :--- | :--- |
| **CI 与卫生门禁** | `scripts/audit_repo_hygiene.py`、`scripts/check_repo_docs.py`、`scripts/verify_arena_yaml.py`、`scripts/validate_baselines_schema.py`、`scripts/run_scripts_selftest.py`、`scripts/run_mt_arena_matrix.py`、`scripts/check_tier_b_pr.py`、`scripts/check_release_readiness.py`、`scripts/check_guard_mutation.py` |
| **构建与 PGO** | `scripts/arena_build.sh`、`scripts/pgo.sh`、`scripts/test_windows_pgo.sh` |
| **Arena 语料与回归** | `scripts/run_arena_bench.py`、`scripts/profile_slowest.py`、`scripts/bench_diff.py`、`scripts/check_perf_budget.py`、`scripts/extract_perf_budget.py`、`scripts/compare_arena_leaderboard.py`、`scripts/ingest_arena_leaderboard.py`、`scripts/arena_manifest.py`、`scripts/check_arena_266_parity.py`、`scripts/audit_bad98_coverage.py`、`scripts/bench_7way_local.py` |
| **`.olean` / `KProof` / 守护** | `scripts/bench_olean_lean4checker_parity.py`、`scripts/bench_olean_suite.py`、`scripts/bench_leck_baseline.py`、`scripts/render_olean_vs_leck.py`、`scripts/bench_init_matrix.py`、`scripts/render_lazy_rss_report.py`、`scripts/bench_goldbach_kproof.py`、`scripts/bench_kproof_daemon.py`、`scripts/check_kproof_axioms_report.py`、`scripts/inspect_kproof.py`、`scripts/audit_local_oleans.py`、`scripts/scan_olean_tree.py`、`scripts/analyze_olean_imports.py`、`scripts/inspect_olean_header.py`、`scripts/inspect_olean_region.py` |
| **排障与差分 Fuzz** | `scripts/inspect_ndjson.py`、`scripts/check_ndjson_refs.py`、`scripts/minimize_ndjson.py`、`scripts/mutate_ndjson.py`、`scripts/fuzz_ndjson_ci.py`、`scripts/dual_kernel_fuzz.py`、`scripts/kproof_shrink.py` |
| **飞轮与报表** | `scripts/flywheel_run.py`、`scripts/update_bench_history.py`、`scripts/render_html_dashboard.py`、`scripts/render_release_card.py`、`scripts/render_demo2_dashboard.py`、`scripts/export_flamegraph_summary.py`、`scripts/diff_flamegraph_summary.py`、`scripts/diff_microbench.py`、`scripts/pack_bench_bundle.py` |
