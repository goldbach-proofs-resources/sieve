# Sieve 主干现状与交接账本 (`HANDOFF_ROADMAP.md`)

> **用途**：本文件是 `Sieve`（原 `fast-lean-kernel`，`https://github.com/goldbach-proofs-resources/sieve`）的**单一状态事实源（SSOT）与跨会话交接入口**。  
> **快照基线**：`origin/main @ fa87785`（Lean `v4.38.0-rc1`，已完整合入 Sieve v3 架构 `#549`–`#552`、工程波 `#553`–`#571` 与产品化/性能/生态/TCB/健全性里程碑 **`#341` & `#572`–`#598`**）。  
> **当前阶段**：P0（`#341` 更名、`#577` 跨平台 CI + release 工作流）、P1-Perf（`#578`–`#579`, `#584`–`#585`, `#591`–`#592`, `#594`–`#595` — `good/perf` & `bad/perf` 双榜全球 #1、`mathlib` `23.09s`/`24.16s`、`Lean.olean` `-19.4%`）、P1-Eco（`#580` `sieve lake` + 诊断 + `--max-request-mib`、`#581` WASM `cdylib` + JS/TS & Python 绑定 + `cargo-fuzz`、`#588` Windows CI、`#593` 原语变异与 Ring 0 vs Ring 1 差分 Fuzzer）、P2-TCB（`#582` `lean4lean` 规范映射 + C++ `.olean` 对拍、`#583` Ring 0 `-4,924` prod LOC / `-4,602` SLOC `-17.5%` 瘦身）及两项 P0 健全性加固（`#589`/`#586` UTF-8、`#598`/`#597` `expr_uses_params_runtime`）均已合入 `main`。下一阶段聚焦 **`v1.0.0` 多平台正式发布、上游 `leanprover/lean-kernel-arena` `checkers/sieve.yaml` 升级与持续健全性/边界加固**（开放中的在研 PR 待合入后再同步更新本 SSOT 快照）。

---

## 一、主干实况盘点（`origin/main @ fa87785`）

| 维度 | 实测数值 | 状态与说明 |
| :--- | :--- | :--- |
| **Rust 总代码量** | **271,746 LOC**（168 个 `.rs` 文件）+ `fuzz/`（5 目标 / 97 LOC） | `flk-kernel` 116,145 / `flk-frontend` 42,219 / `flk-cli` 10,392 / `flk-ir` 9,157 / `flk-builtins-audit` 5,148 / `flk-ffi` 2,242 / `flk-wasm` 1,395 / `src/` 24 / `tests/` 82,102 / `benches/` 2,922；`scripts/` 54 文件（51 `.py` + 3 `.sh`，18,986 LOC） |
| **核心双环内核（`flk-kernel`）** | **Ring 0 `tcb_core/` 23,984 prod LOC（22,333 SLOC）** / **Ring 1 `accel_vm/` 38,422 prod LOC（35,612 SLOC）** | `#![forbid(unsafe_code)]`；按 Rust `cfg(not(test))` 精确剔除全部 `#[cfg(test)]` 与 `#[cfg(all(test, ...))]` 测试代码（全 crate 生产代码 `79,389` prod LOC / `73,510` SLOC）：Ring 0 17 文件、Ring 1 23 文件（含 `compute/` 10 文件 / `18,799` prod LOC）、`source/` 8 文件 / `4,542` prod LOC、顶层 10 文件 / `12,441` prod LOC；通过 `wasm32`、`minimal-tcb`、`force-iter` 与 `--features verify-caches`（0 mismatch） |
| **Guard-Mutation 守卫** | **154 条**（`tests/guard_mutation/guards.toml`） | `fa87785` 实测全量 **154/154 KILLED**（0 survived / 0 errors，fail-closed-all） |
| **直接/锁定依赖与多语言生态** | `Cargo.lock` **19 个包**（含 8 个 workspace crate） | 核心 `--no-default-features` 仅 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（无 `serde`/`memmap2`/`libc`）；`fuzz/` 独立工作区；零第三方依赖 `bindings/js/`（`@sieve-lean/wasm`）与 `bindings/python/`（`sieve-lean`） |
| **正确性回归基线** | **全绿（0 declines）** | Arena-238 (`round-2026-12`) **`98/98 BAD` + `140/140 GOOD`**；Lean `v4.38.0-rc1` Arena-494 + `either-12` **`234/234 BAD` + `260/260 GOOD` + `12/12 EITHER`**；Archived Leck `11/11` 夹具 + `78` 变异（`0` 非预期失败，`4/4` 伪造原语 `--verify-builtins` 拒收）+ `7/7` 边界 + `6/6 magma-*`；**9/9 大型 NDJSON 语料 + Lean `v4.36/v4.37/v4.38-rc1` `.olean` 全通**；`tests/fuzz_differential_soundness.rs` + `fuzz_builtin_soundness` 0 mismatch |

---

## 二、本地同机 Tuned Init+Std PGO 与 `.olean` 实测基线（`fa87785`，Lean `v4.38.0-rc1`）

### 2.1 Tuned Init+Std PGO NDJSON 基线（Ryzen 7 9800X3D，`Arena s = instructions:u / 6e9`）
采用 `scripts/arena_build.sh --train-init`（Stage 3 Tuned LLVM PGO `#584`）+ `--parse-threads 1`（`#585`），与上轮 `3b3cb8f` Base PGO 同口径对比（9/9 缓存大型语料 `init-prelude`/`init`/`std`/`reachability`/`cedar`/`con-leche`/`navier-stokes-euler`/`cslib`/`mathlib` 全部 `ACCEPTED`）：

| 基准集 | `fa87785` `-j 1` Tuned PGO | `fa87785` `-j 4 --parse-threads 1` | `fa87785` `-j 8 --parse-threads 1` | 对比 `3b3cb8f` Base PGO |
| :--- | ---: | ---: | ---: | :--- |
| **`mathlib`** (`6.3 GB`) | **`138.54B` (`23.09s`, `2,999 MiB`)** | **`142.40B` (`23.73s`, `3,449 MiB`)** | **`144.98B` (`24.16s`, `13.40s` 墙钟, `3,627 MiB`)** | `-j 1` `-1.4%` / `-j 4` `-3.6%` / `-j 8` `-6.1%` |
| **`good/perf` (46/46)** | **`5.55B` (`0.92s`, `298 MiB`)** | — | **`6.27B` (`1.04s`, `487 MiB`)** | **`-30.3%`**（**全球 #1**，领先 `pluplu 6.72B`） |
| **`bad/perf` (8/8)** | **`0.56B` (`0.09s`, `84 MiB`)** | — | **`0.58B` (`0.10s`, `383 MiB`)** | **`-90.6%`（`10.6×`）**（**全球 #1**，领先 `pluplu 0.74B`） |

### 2.2 真实 `.olean` 对拍官方 Lean 4 C++ 内核（`-j 4`，`3b3cb8f` 基线，`#582`）

| 根模块 | 唯一声明数 / 传递公理一致率 | 官方 Lean 4 C++ Replay | Sieve Eager `-j 4` | Sieve `--lazy-proofs` Peak RSS |
| :--- | :---: | ---: | ---: | ---: |
| **`Init`** (`687` mods) | `70,738` / **100%** (`16/16`) | `43.26s` / `2,114 MiB` | **`1.53s` (`28.34×`)** | `584 MiB` (`3.62×` 更低) |
| **`Std`** (`1,019` mods) | `118,862` / **100%** (`16/16`) | `61.42s` / `2,663 MiB` | **`2.21s` (`27.84×`)** | `778 MiB` (`3.42×` 更低) |
| **`Lean`** (`2,701` mods) | `237,565` / **100%** (`16/16`) | `67.21s` / `5,079 MiB` | **`3.10s` (`21.65×`)** | **`943 MiB` (`5.38×` 更低)** |

> **后续优化说明**：PR `#592`（`ad2ff69`）在同机独立 A/B 中将 `Lean.olean` 额外加速 **`-19.4%`**；为维持单一基线可复现口径，该独立测量不拼接推算回上表 `3b3cb8f` 对拍数据。

完整历史基线、`fa87785` Tuned PGO 快照与演进账本见 [`docs/BENCHMARK_HISTORY.md`](./BENCHMARK_HISTORY.md)，`.olean` 完整对拍报告见 [`docs/benchmarks/OLEAN_LEAN4CHECKER_PARITY.md`](./benchmarks/OLEAN_LEAN4CHECKER_PARITY.md)。

---

## 三、已完成里程碑（`#341`, `#572`–`#598`）与下阶段路线图

### 已合入 `origin/main`（全部完成 ✅）
- **P0 产品化与跨平台 CI（`#341`, `#572`）**：
  - ✅ `#576`（`#341`）：Cargo package 与 CLI 二进制原子更名 `fast-lean-kernel` → `sieve`；
  - ✅ `#577`（`#572`）：PR CI 升级至 `round-2026-12`（238 用例），补齐 `macos-latest`/`windows-latest` 跨平台矩阵与多平台 `release.yml`（`SHA256SUMS.txt`）；
  - ✅ `#588`（`#587`）：修复 Windows 并发解码测试抖动与 Python 3.13 脚本自检，全跨平台 CI 稳定绿灯。
- **P1-Perf 双榜 #1 与真实墙钟突破（`#573`）**：
  - ✅ `#578`：`bad/perf` `4.9×` 加速、SLP `BigNatSlab` 与 GC 安全列表缓存；
  - ✅ `#579`：`-j 5..=8` 宽并行 Heap 档位与 `.olean` 零 `from_utf8` `AsciiNameBytes`；
  - ✅ `#584`：`scripts/arena_build.sh` Stage 3 LLVM PGO 后端调优与优雅回退；
  - ✅ `#585`：`--parse-threads` 零拷贝串行解析 + 多核并行核验；
  - ✅ `#591`：`#342` 符号验证 `List.concat`（`Cell::ListSnoc`）与 `List.set`（`bad/perf` 再降 `-48%`）；
  - ✅ `#592`：`.olean` framing-only 1-bit bitmap 扫描与零二次解码单调降级（`Lean.olean` `-19.4%`）；
  - ✅ `#594`：零 memset `BigNatSlab`、PGO-proof SLP limb 核、稀疏掩码传播与 `Ones` 除模；
  - ✅ `#595`：`TemplateVM` 统一 `finish_val`、内联 `NUM_TAG`/switch、`lam_fast_index` 与幂等闭包折叠（`good/perf` `-18.9%`）。
- **P1-Eco 生态封装、诊断、韧性与 Fuzz（`#574`）**：
  - ✅ `#580`：`sieve lake` / `lean4checker` 自动发现 CLI、人类可读 Lean 表达诊断、生产路径 panic 加固与 `--max-request-mib` 守护请求配额；
  - ✅ `#581`：真 `flk-wasm` `cdylib` + 零依赖 JS/TS (`@sieve-lean/wasm`) 与 Python (`sieve-lean`) 绑定、解耦 `flk-ffi`、`FLKSNAP v2` `--lazy-proofs` 显式 opt-in 与 `cargo-fuzz` 持久化目标；
  - ✅ `#593`：结构感知原语声明变异 Fuzzer（`fuzz_builtin_soundness`）与 Ring 0 vs Ring 1 确定性差分套件（`tests/fuzz_differential_soundness.rs`）。
- **P2-TCB 规范映射与 Ring 0 瘦身（`#575`）+ P0 健全性加固**：
  - ✅ `#582`：[`docs/specs/LEAN4LEAN_TRACEABILITY.md`](./specs/LEAN4LEAN_TRACEABILITY.md) 与官方 Lean 4 C++ 内核 `.olean` 对拍脚本/报告（`scripts/bench_olean_lean4checker_parity.py`）；
  - ✅ `#583`：抽离 `topo.rs` 与 Ring 1 `eq_accel`/`nat_accel`/`reduce_accel`，按精确 `cfg(not(test))` 剥离口径将 Ring 0 `tcb_core/` 生产代码由 `28,169 → 23,245` prod LOC（`-4,924` / **`-17.5%`**）、`26,250 → 21,648` prod SLOC（`-4,602` / **`-17.5%`**；此前 PR 标题中的 `-25%` 源于早期朴素 pre-test-mod 截断口径 `19.6K`；合入 `#589` 后 `fa87785` 为 `23,984` prod LOC / `22,333` SLOC）；
  - ✅ `#589`（`#586`）：严格校验 `ByteArray.IsValidUTF8` 构造子并无条件校验 `ByteArray` 前置条件；
  - ✅ `#598`（`#597`）：收紧 `TemplateCompiler::expr_uses_params_runtime`（遍历 `TAG_PI`、`TAG_LAM` 域与 `brecOn` 参数/motive，仅对严格 `PropProof` 跳过）。

### 下阶段待办（Next Phase）
1. **`v1.0.0` 多平台正式发版**：打 `v1.0.0` tag 触发 `.github/workflows/release.yml` 产物与 `SHA256SUMS.txt`，同步发布 `@sieve-lean/wasm` 与 `sieve-lean` 绑定说明。
2. **上游 `leanprover/lean-kernel-arena` 升级 PR**：将上游 `checkers/sieve.yaml` 从旧 v1 `41d90a1` 升级至合入后的最新 `origin/main` / `v1.0.0` SHA（`threads: 8` + `-j 8 --parse-threads 1` + Tuned Init/Std PGO）。
3. **持续健全性加固与长期深化**：跟进开放中的边界健全性/硬化 PR（合入后同步更新守卫总数与 SSOT 快照）；在本地 Mathlib4 全量 `.olean` 上复跑 `scripts/bench_olean_lean4checker_parity.py` 发布端到端报告，并持续压缩 Ring 0 `tcb_core/` 审计体积。

---

## 四、下次会话唤醒步骤

1. 阅读本文件与 [`docs/agents/TEAM_CHARTER.md`](./agents/TEAM_CHARTER.md)，确认当前活跃 PR 与文件锁。
2. 执行 `git fetch --all --prune` 同步 `origin/main`，在独立 `git worktree` 中开发。
3. 提交 PR 前必须本地跑通全套离线 CI 门禁、`wasm32`、`minimal-tcb`、`force-iter`、`check_guard_mutation.py --strict`（`154/154`）、`fuzz_differential_soundness`（`--features verify-caches`）、Arena-238、Arena-494、Archived Leck Suite（`--with-magma`）与 9 大库同口径 A/B。

---

## 附录：历史里程碑摘要

- **M0–M5（2026-12-07 → 2026-12-09，v1）**：建成双世界 `ExprPool` ↔ `NbeArena` 引擎、显式栈 Lazy NbE、`.olean`/`.olean.private` 两阶段 `--lazy-proofs`、`KPRF\x01` 守护、`ReceiptV1` 与 Guard-Mutation CI。
- **v2 切换与工业化 Phase 0–2（2026-12-16 → 2026-12-20，PR `#315`–`#417`）**：引入派生自 `Goldbach-Proofs/leck` 的单值域统一 `Val` 内核，拆分为 7-Crate 工作区，补齐 `NOTICE`、自沙箱、FFI/WASM 与 `DirectProgram`（`mathlib` `-j 4` 压至 `270.34B` / `45.06s`）。
- **Sieve v6–v12 与 Lean 4.38 完备性（2026-12-21 → 2026-12-28，PR `#418`–`#543`）**：模块化拆解与 Lean `v4.38.0-rc1` 全套兼容，将 `mathlib` Init+Std PGO 压至 `167.88B` (`-j 4`) / `158.88B` (`-j 1`)。
- **Sieve v3 双环统一架构与 Wave 1–4（2026-12-29 → 2026-12-31，PR `#549`–`#571`）**：落地智能 `pin_end`、Ring 0/Ring 1 物理隔离（`minimal-tcb`）、统一 `ExprStore`（12B `SrcNode`）、`SharedCodeStore`/`PlanVm`/`CasesVm`/`quick_ind`、Compute Template VM 融合 + `v320` String/ByteArray、纯安全 SWAR `AsciiNameBytes`、Lean `v4.37/v4.38` `.olean` v4/v5、`FLKSNAP v2` 单遍流式加载与 one-shot NDJSON 快速退出，将 `mathlib` Base PGO 推至 `140.51B` (`-j 1`) / `147.76B` (`-j 4`) / `154.47B` (`-j 8`)。
- **产品化、双榜 #1、多语言生态与健全性加固波（PR `#576`–`#598`，`origin/main @ fa87785`）**：完成 `sieve` 更名、跨平台 CI/release、`sieve lake` + 诊断 + `--max-request-mib`、真 WASM `cdylib`/JS/Python 绑定、`cargo-fuzz` + 原语差分 Fuzzer、Ring 0 `-4,924` prod LOC / `-4,602` SLOC（`-17.5%`）瘦身 + `lean4lean` 规范映射 + 官方 C++ `.olean` 100% 对拍（`3b3cb8f` 实测 `21.6×–28.3×`，后续 `#592` 独立再降 `Lean.olean` `-19.4%`）、Stage 3 Tuned PGO + `--parse-threads 1` + `TemplateVM`/`BigNatSlab`/`ListSnoc`/`ListSet` 与 `#589`/`#598` 健全性加固（**`154/154` 守卫**），将 `mathlib` 推进至 **`138.54B` (`23.09s`, `-j 1`) / `142.40B` (`23.73s`, `-j 4 --parse-threads 1`) / `144.98B` (`24.16s`, `-j 8 --parse-threads 1`)**，`good/perf`（**`5.55B`/`6.27B`**）与 `bad/perf`（**`0.56B`/`0.58B`**）双双登顶全球第一。
