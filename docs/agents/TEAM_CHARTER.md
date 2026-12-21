# Sieve 工程协作章程与赛道指南 (`TEAM_CHARTER.md`)

> **项目名**：`Sieve`（原 `fast-lean-kernel`，仓库 `https://github.com/goldbach-proofs-resources/sieve`）  
> **状态入口**：当前主干进展与活跃路线图（`#418`–`#426`）统一维护于 [`docs/HANDOFF_ROADMAP.md`](../HANDOFF_ROADMAP.md)；历史收口台账见 [`docs/INDUSTRIALIZATION_DISPATCH.md`](../INDUSTRIALIZATION_DISPATCH.md)。  
> **说明**：原 7 份独立角色卡（`ROLE_0_LEAD`–`ROLE_5_PERF_RACER`、`ROLE_JUNIOR_POOL`）已于 `#418` 收敛合并至本文件，避免多份规范漂移。

本项目构建基于 **Rust** 的 Lean 4 独立校验内核（7-Crate 工作区），核心内核 `crates/flk-kernel` 派生并演进自 [`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（Apache-2.0，详见根级 `NOTICE`）。

### 双轨目标
1. **生产验证主战场（Goldbach / AI4S）**：不依赖 Lean 进程的纯安全 Rust `.olean`/`.olean.private`/`.olean.server` 校验闭环、默认小栈 / WASM32 兼容、`--lazy-proofs` 两阶段证明剥离、`KPRF\x01`（`.kproof`）常驻守护、Linux 沙箱隔离、确定性 `ReceiptV1` 与 `flk-builtins-audit`。
2. **公开 Arena 回归（`arena.lean-lang.org` / `checkers/sieve.yaml`）**：保持 `0` 误放行（`98/98 bad`）与 `0` 误拒收，基于真实同机 `instructions:u` 与 Peak RSS 证据稳步演进。

> **术语消歧（强制）**：本文档与所有 PR 中，官方 C++ 校验器统一写为 **`leanchecker`**；**严禁**再将其简写为 `leck`（`leck` / `leck-kernel` 专指 `Goldbach-Proofs/leck` 的独立 Rust 内核）。

---

## 一、安全分级与权限矩阵

所有 GitHub Issue 与代码领地划分为 **三个安全等级**：

| 任务等级 | 允许承接者 | 代码领地（v2 7-Crate） | 合并门禁 |
| :--- | :--- | :--- | :--- |
| **Tier-S（核心可信区）** | **高可靠推理模型 / 核心维护者** | `Cargo.toml`、`Cargo.lock`、`NOTICE`、`LICENSE`、`.github/workflows/**`、`src/{lib,main}.rs`、`crates/flk-ir/**`、`crates/flk-kernel/**`、`crates/flk-builtins-audit/**` | 最小负向回归测试 + `force-iter` + Guard-Mutation + Arena/Leck/9 大库回归 + 主维护者逐行审查 |
| **Tier-A（系统边界区）** | **中高级工程模型 / 维护者** | `crates/flk-frontend/**`、`crates/flk-cli/**`、`crates/flk-ffi/**`、`crates/flk-wasm/**`、核心门禁/基准 `scripts/**` | 全量单测 + 卫生/unsafe 审计 + 沙箱/边界测试 + 无性能/RSS 退化 |
| **Tier-B（受限贡献池）** | **受限模型 / 外部贡献者（Junior Pool）** | `tests/**`（非红队核心基建）、`docs/**`、经主维护者显式列明 `ALLOWED_FILES` 的独立单测或文档单 | 严格遵守 [`WEAK_MODEL_SOP.md`](./WEAK_MODEL_SOP.md) 与 `scripts/check_tier_b_pr.py`（`<= 200 LOC`、零越界、禁止触碰 Tier-S/A） |

---

## 二、五条不可逾越的工程铁律与反形式主义红线

1. **Soundness 零容忍**：任何导致 `bad/` 出现 **1 例误放行**，或在对抗性 `StrictArena` 输入下可绕过校验的提交，无论提速多少倍，一律拒合或立即回滚。
2. **文件独占与串行内核集成**：每位执行者在独立 `git worktree` 与独立分支工作；`crates/flk-kernel/src/{lib,compute,equality,infer}.rs` 等核心文件同一时刻只允许 **1 张**活跃 PR，严禁多手并发叠加未实测补丁。
3. **小步原子 PR**：一单只解决一个明确问题；禁止将功能修复、格式刷新、文档重写与投机优化打包进同一提交。
4. **反形式主义与数据诚实**：
   - **严禁伪验证**：禁止用空钩子、仅加载（`LOAD_ONLY`）或把 `Decl::Theorem` 降级为 `Decl::Axiom` 冒充全量核验；任何省内存/懒回收/快照机制必须配反向红队证伪测试并如实标注 `taint`。
   - **严禁口径不对等与跨机混比**：`arena.lean-lang.org` 榜为 NDJSON + 虚拟时间（`instructions:u / 6 GIPS`），不得拿 `.olean` 多核墙钟直比 Arena NDJSON 4T 虚拟时间；性能宣称必须附同机同配置 `instructions:u` + `--stats` 单调墙钟 + CPU + Peak RSS A/B 实测，且负面结果（超时/OOM/误拒/回退）同等披露。
   - **严禁刷冗余脚本与合入未接线代码**：新增 `scripts/*.py` 必须说明为何既有脚本无法复用并具备真实调用方；禁止橡皮图章门禁与“找不到本机绝对路径就静默 PASS”的假绿测试（环境依赖测试必须显式标记 `#[ignore = "..."]`）。
   - **严禁安全策略降级**：`--kproof` / `--serve-kproof` 增量声明强制 `StrictArena`，客户端参数不得削弱服务端 `--allowed-axioms` / `--check-axioms-of`；跨请求/跨波次共享缓存失败回滚后严禁残留未验证条目或清除 `failed` 标记。
5. **归属与文档同步**：严禁删除或弱化根级 `NOTICE` 对 `Goldbach-Proofs/leck` 的 Apache-2.0 归属说明；架构、策略、CLI 契约或基准变化必须在同一 PR 同步更新 [`docs/HANDOFF_ROADMAP.md`](../HANDOFF_ROADMAP.md) 与对应文档。

---

## 三、四条专职赛道指南

| 赛道 | 核心职责 | 独占写范围 | 关键约束 |
| :--- | :--- | :--- | :--- |
| **Track A · Core** | 统一值域 `Val` 求值/归约/DefEq/归纳/商类型、`compute` 加速层、`V2Session`/`V2Transaction`、源码/声明降级 | `crates/flk-kernel/**`、`crates/flk-ir/**`、内核对应 `tests/**`、`tests/guard_mutation/guards.toml` | TCB 最小化优先于投机特判；递归/迭代混合路径须在**默认特性 + 小栈**与 `--features force-iter` 双重通过；`Memo::ty` `ABS` 位、缓存 `OPEN_LEVELS` 键与 `loose_bvar_range == u16::MAX` 精确回退严禁破坏；资源超限返回 `Declined`（exit 2）。 |
| **Track B · Security & Surface** | NDJSON / `.olean` / `.olean.private` / `KPRF\x01` 前端、`.flksnap`、`ReceiptV1`、Linux 沙箱、CLI、FFI/WASM | `crates/flk-frontend/**`、`crates/flk-cli/**`、`crates/flk-ffi/**`、`crates/flk-wasm/**`、前端/CLI/守护测试 | `flk-frontend` / `flk-wasm` 全线 `#![forbid(unsafe_code)]`，零 `serde` / 零 `mmap`；受控 `unsafe` 仅限 `sandbox_linux.rs` 与 `flk-ffi/src/lib.rs` 并通过 `audit_repo_hygiene.py --strict`；保持重复 JSON 键拒绝、TOCTOU `FileIdentity` 校验与 `.flksnap` 无密钥完整性说明。 |
| **Track C · Perf & TCB** | 同机基准、Arena 9 大库 + Leck 套件实测、`compute` 收益审计、`flk-builtins-audit` | `bench_data/**`、`crates/flk-builtins-audit/**`、`docs/BENCHMARK_HISTORY.md`、既有基准 `scripts/**` | 统一使用 `instructions:u / 6e9` + `--stats` 单调墙钟 + CPU + `maxrss` 同机同配置 A/B；正式基线落盘 `bench_data/baselines/` 并通过 `validate_baselines_schema.py --strict`。 |
| **Track D · Maintainer & QA** | 主干集成、独立红队审计、CI/门禁、合规 `NOTICE`、SSOT 文档与发布 | `.github/workflows/**`、`Cargo.toml`、`Cargo.lock`、`NOTICE`、`LICENSE`、`README.md`、`docs/**`、门禁 `scripts/**`、`tests/redteam_*.rs` | 红队审计保持独立，缺陷必配最小复现反例（MWE）与 `guards.toml` 正/负双向守卫；合并前必须完成第四节全部门禁自检。 |

### 受限贡献池（Tier-B）契约
- 完整纪律见 [`WEAK_MODEL_SOP.md`](./WEAK_MODEL_SOP.md)。
- 仅可认领由维护者签发、带 `tier:B-junior-safe` + `status:ready` 标签且明确列出 `ALLOWED_FILES` 的 Issue，单 PR 净改动严格 `<= 200 LOC` 并通过 `scripts/check_tier_b_pr.py`。
- 连续 3 轮未通过验收命令须立即停止并标记 `status:blocked`。

---

## 四、合入前强制自检（全勾选方可放行）

- [ ] **真核验**：健全性/栈安全/沙箱/快照修复是否附有修前必挂、修后必过的负向回归测试，并在适当时登记至 `tests/guard_mutation/guards.toml`？
- [ ] **真接线与小步**：是否单卡单 PR、无无关改动、无重复死代码、未无故扩大 TCB？
- [ ] **真同口径**：涉及性能/RSS 或核心改动时，是否附同机同配置 Native + PGO `instructions:u` + `--stats` 单调墙钟 + CPU + Peak RSS A/B 表？
- [ ] **真门禁**：`cargo fmt --all -- --check`、`cargo clippy --workspace --all-targets --locked -- -D warnings`、`wasm32-unknown-unknown --no-default-features`、`cargo test --workspace --release --locked`、`--features force-iter`、`check_guard_mutation.py --strict`、`audit_repo_hygiene.py --strict`、`check_repo_docs.py`、`verify_arena_yaml.py docs/arena/sieve.yaml`、`validate_baselines_schema.py --root bench_data --strict`、`run_scripts_selftest.py --strict`、Arena-238（`98/98` & `140/140`）、Leck 套件与 9 大库全绿？
- [ ] **真同步与合规**：`HANDOFF_ROADMAP.md` / `ARCHITECTURE_AND_METHODS.md` / `NOTICE` 与 `HEAD` 事实一致？

---

## 五、GitHub 协作规范（`goldbach-proofs-resources/sieve`）

- **PR 标题格式**：`<type>(<scope>): <concise summary> (#<issue>)`（或历史工业化单 `[Track-X][IND-NNN] ...`）。
- **分支命名**：`<type>/<english-kebab-description>`（例如 `refactor/418-ir-decl-cleanup`、`feat/422-lean438-ndjson`）。
- **标签约定**：
  - 安全分级：`tier:S-critical`、`tier:A-system`、`tier:B-junior-safe`
  - 状态：`status:ready`、`status:in-progress`、`status:blocked`、`status:needs-redteam`、`status:done`
