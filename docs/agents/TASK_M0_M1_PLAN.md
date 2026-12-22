> [!IMPORTANT]
> **已归档（Archived）**：本文件为 `2026-12-07` M0+M1 原型期已结项任务书，已被 **[`docs/INDUSTRIALIZATION_DISPATCH.md`](../INDUSTRIALIZATION_DISPATCH.md)** 取代，仅保留作历史追溯。

# 历史批次任务书：M0 + M1（契约冻结与核心原型）

> **调度总控**：0 号（历史角色） | **阶段**：`M0-Arena-Bootstrap` → `M1-Core-Prototype`
> **代码同步双端**：竞价机 `<spot-host>:~/fast-lean-kernel` ↔ 本机备份 `/root/fast-lean-kernel` ↔ GitHub `goldbach-proofs-resources/sieve`（原 `fast-lean-kernel`）

---

## 一、全员分工清单（可并发执行，零文件冲突）

### [Task-0.1] 0 号总控（`agent:0-lead`, `tier:S-critical`）
* **目标**：完成 M0 环境初始化、冻结 `src/types.rs`、`Cargo.toml` 与全模块编译骨架，同步测试集到竞价机，跑通空壳 `run_arena_bench.py`，为 1/2/3/4 号开好独立 `git worktree`。
* **独占文件**：`Cargo.toml`, `src/lib.rs`, `src/main.rs`, `src/types.rs`, `scripts/**`, `docs/HANDOFF_ROADMAP.md`
* **验收命令**：`cargo check && python3 scripts/run_arena_bench.py --quick`

---

### [Task-4.1] 4 号红队 & 规格考古（`agent:4-redteam`, `tier:S-critical`）— **立即启动！**
* **目标**：
  1. 实测分析 `/root/fast-lean-kernel-assets/` 下真实的 `lean4export` NDJSON 样本（`good/`, `bad/`, `tutorial/`），输出精确到字段名的 **`docs/agents/NDJSON_SPEC_NOTES.md`**（含 `meta` 版本、每类 JSON key、Name/Level/Expr 编码规则、`inductive/ctor/rec/quot` 顺序与边界）；
  2. 扫描全部 **98 个 `bad/` 用例**，按攻击类型分类整理出 **`docs/audits/BAD_98_TAXONOMY.md`**，标明每个反例归属哪位哈基米负责拦截（1 号解析 / 2 号 Level & DefEq / 3 号 Inductive & Proj）。
* **独占文件**：`docs/agents/NDJSON_SPEC_NOTES.md`, `docs/audits/BAD_98_TAXONOMY.md`
* **禁止修改**：`src/**`
* **验收标准**：两份文档全部基于真实文件样本核实，给出至少 5 条真实 NDJSON 原始行示例与 98 个 `bad/` 完整覆盖统计。

---

### [Task-1.1] 1 号底座 & 前端哈基米（`agent:1-frontend`, `tier:A-system`）— **M1 核心**
* **目标**：
  1. 在 `src/arena/intern.rs` 实现 Tier-1 热冷分离 Arena：`NamePool`、`LevelPool`、`ExprHot`（`assert!(size_of::<ExprHot>() == 16)`）+ `ExprCold` + **忽略 `BinderName`/`BinderInfo` 的全局 Hash-Consing** + `loose_bvar_range` / `has_level_param` / `used_args` 位图预计算；
  2. 在 `src/arena/scratch.rs` 实现线程私有 Tier-2 Bump Arena + `GenMap<K, V>`（Generation Counter 开放寻址哈希表，`clear()` 严格 1 条指令）；
  3. 在 `src/parse/ndjson.rs` 实现**零 `serde`、零临时 `String` 的手写流式 NDJSON v3.1.0 解析器**（严格对齐 4 号输出的 `NDJSON_SPEC_NOTES.md`）。
* **独占文件**：`src/parse/**`, `src/arena/**`
* **验收命令**：`cargo test --lib parse arena` + 对全部 238 个官方 NDJSON 测试文件实现 **100% 零报错解析**（并打印解析吞吐 MB/s 与总节点数）。

---

### [Task-2.1] 2 号 NbE & 等价判定哈基米（`agent:2-nbe`, `tier:S-critical`）— **M1 核心**
* **目标**：
  1. 在 `src/kernel/level.rs` 实现完整 Universe Level 规范化、`is_equiv`、`is_leq`（含 `imax` 零/非零参数情况分裂！）与参数替换；
  2. 在 `src/kernel/nat_fast.rs` 实现 `u64` 内联快路径 + `BigUint` 溢出回退的 Lean `Nat` 原生运算；
  3. 在 `src/kernel/whnf.rs`、`infer.rs`、`defeq.rs` 实现 **Lazy NbE 核心骨架**（`Val`/`Closure`/`Env`/`Spine` + 显式堆上栈 + $\beta/\zeta/\delta$ + Lazy Delta 按 height 展开 + Proof Irrelevance + Spine 短路）。
* **独占文件**：`src/kernel/{level,whnf,defeq,infer,nat_fast}.rs`
* **验收命令**：`cargo test --lib kernel::level kernel::nat_fast` + 通过 `tutorial/` 全部非归纳基础用例。

---

### [Task-3.1] 3 号归纳类型攻坚哈基米（`agent:3-inductive`, `tier:S-critical`）— **M1–M2 核心**
* **目标**：
  1. 在 `src/kernel/decl.rs` 实现声明总检框架（`Axiom`/`Def`/`Thm`/`Opaque`）+ `Declined`（`exit 2`）识别；
  2. 在 `src/kernel/quot.rs` 实现 `Quot` / `Quot.mk` / `Quot.lift` / `Quot.ind` 校验；
  3. 在 `src/kernel/inductive.rs` 设计并实现普通 `Inductive` + `Rec` + `Proj` 安全校验（M1），紧接 M2 攻克 **Mutual & Nested Inductive 严格正性检查、宇宙约束、K-like 与大消去判定**。
* **独占文件**：`src/kernel/{inductive,quot,decl}.rs`
* **验收命令**：`cargo test --lib kernel::decl kernel::quot kernel::inductive` + 拦截 `BAD_98_TAXONOMY.md` 中所有归纳/投影类反例。

---

### [Task-J1 ~ J3] J 号池（菜逼模型安全任务池，`agent:junior-pool`, `tier:B-junior-safe`）
* **`[#J1]` `tests/unit/level_props.rs`**：为 `src/kernel/level.rs` 编写 40+ 组宇宙层级化简与 `imax` 边界单元测试（只允许改该单测文件）；
* **`[#J2]` `tests/unit/nat_fast_props.rs`**：为 `src/kernel/nat_fast.rs` 编写 `0 / 1 / u64::MAX / 2^128` 边界算术单测；
* **`[#J3]` `render_bench_report`（已于 `#418` 清理）**：将 `run_arena_bench.py` 输出的 JSON 渲染成 GitHub Markdown 记分板（含相对官方内核加速倍数）。
