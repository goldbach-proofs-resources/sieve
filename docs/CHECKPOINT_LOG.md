# Checkpoint 留档日志 (`CHECKPOINT_LOG.md`)

> [!NOTE]
> **历史归档日志**：本文件记录 v1 冲刺期（`2026-12-07`–`2026-12-08`，曾用仓名 `goldbach-proofs-resources/fast-lean-kernel`）的原始 Checkpoint，正文保留历史称谓与数字。当前 v2 现状与任务请见 [`docs/HANDOFF_ROADMAP.md`](./HANDOFF_ROADMAP.md) 与 [`docs/INDUSTRIALIZATION_DISPATCH.md`](./INDUSTRIALIZATION_DISPATCH.md)。

## Checkpoint 08 — Wave-2b (`#131`/`#203`/`#205`) 实盘提速 3.35× + M5 零冲突双 PR 合入（PR `#212` Gruszka 惰性回收 `-57%~-63%` RSS + PR `#213` `prop-struct-projections` `69.1×`）@ 2026-12-08 23:35 CST
- **里程碑**：合入 M4-Wave2b 收尾修复（`#199`–`#205`、`#131` `NbeVal: Copy`、Structure-Eta 互递归对齐、`#208` Windows PGO `scripts/pgo.sh`）并落地 M5 首批两笔零冲突核心 PR——**PR `#212` (`fc713bb`, `#172` `src/parse/olean_lazy.rs`)** 与 **PR `#213` (`d394fd4`, `src/kernel/inductive.rs` `loose_bvar_range` 剪枝)**；在 32 核竞价机（`SA5.8XLARGE64` 32C64G）+ 本地 Docker 容器双端完成实盘数据飞轮与 `perf` 热点摸底，随后安全销毁云端实例（`0` 运行中，`0 CNY` 闲置费用）
- **32 核实盘数据飞轮跃迁（`96990a9` Wave-2a → `239e9ca` Wave-2b → `d394fd4` M5-CP08）**：
  - **Arena 238 健全性与吞吐**：全程 **`98/98 bad` (0 unsound, A–I 九大域 100%) + `140/140 good` = `238/238 PASS`**（`--jobs 10` 及 `--threads 4 --jobs 8` 全绿）
  - **总 CPU 和大幅坍缩**：`517.08s (Base) → 308.87s (Wave1) → 92.68s (Wave2a) → 27.69s (Wave2b) →` **`26.30s` (M5-CP08)**（较 Base **`19.66×`**、较 Wave-2a **`3.52×`**）
  - **墙钟与分位延迟**：`--jobs 10` 墙钟 `26.46s → 8.59s (Wave2b) / 8.78s (CP08)`（**`3.01×–3.08×`** vs Wave-2a）；`P50 = 1.24–1.28 ms`、**`P90 = 11.48 ms`**（较 Base `1,042.7 ms` 提速 **`90.8×`**、较 Wave-2a `28.71 ms` 提速 **`2.50×`**）、`P99 = 3.25 s`（vs Wave-2a `12.40 s` = **`3.82×`**）
  - **PR `#213` (`d394fd4`) 外科剪枝收益**：`perf record` 查明 `good/perf/prop-struct-projections.ndjson` (`2.004s`, Rank #11) **97.5% CPU 耗在 `inductive.rs::has_loose_bvar_in` 重复分配与哈希**；接入 `loose_bvar_range` O(1) 子树剪枝（严格保留 `u16::MAX` 饱和安全语义）后耗时直降至 **`0.029s` (Rank #5，提速 `69.1×`)**
  - **全球 Arena 45 公共用例 PK（`45/45` PASS, `d394fd4`）**：
    - vs **`official`**：胜率 **`95.6%` (43/45)**、几何平均 **`22.70×`**、总耗时 **`8.54×`**
    - vs **`con-ron`**：胜率 **`97.8%` (44/45)**、几何平均 **`16.18×`**、总耗时 **`5.94×`**
    - vs **`alien`**：胜率 **`77.8%` (35/45)**、几何平均 **`5.31×`**、总耗时 **`6.24×`**
    - vs **`nanoda`**：胜率 **`77.8%` (35/45)**、几何平均 **`7.24×`**、总耗时 **`7.13×`**
    - vs **`pestka`**：胜率 **`71.1%` (32/45)**、几何平均 **`1.86×`**、总耗时 **`2.08×`**
- **PR `#212` (`fc713bb`, `#172`) Gruszka 式 `.olean` 惰性证明块物化与即验即毁实测（Lean 4.36.0 真库, 24 MiB waves）**：
  - **`Init`（668 模块 / 66,150 声明）**：峰值 RSS **`549.5 → 202.4 MiB` (`-63.2%`)**，回收 `5,389,968` expr (`81.5%`)，常驻表达式 `6.33M → 1.23M` (`-80.6%`)，剥离后全量内核校验 **`ACCEPTED PASS`**
  - **`Std`（994 模块 / 111,901 声明）**：峰值 RSS **`631.3 → 274.4 MiB` (`-56.5%`)**，回收 `7,854,685` expr (`77.1%`)，常驻表达式 `9.80M → 2.33M` (`-76.2%`)，剥离后全量内核校验 **`ACCEPTED PASS`**
  - **`Lean`（2,419 模块 / 212,552 声明）**：加载峰值 RSS **`849.0 → 364.8 MiB` (`-57.0%`)**，回收 `8,770,169` expr (`64.3%`)
- **Post-`#131` 32C64G `perf record` 剩余头号热点（已回写 `#171` 并解除 `status:blocked`）**：
  - `magma-list-deep-n36` (`8.24s / 7.80 GiB`)：`49.36% eval_to_val_inner` + `~20%` Linux 缺页 + `5.40% LevelPool::instantiate_level_params` + `4.23% try_reduce_recursor_with_major`
  - `grind-field-kernel-cancel` (`5.29s / 256 MiB`)：`59.23% eval_to_val_inner` + `~15%` 缺页
  - `gf3-matrix-product` (`3.23s / 3.66 GiB`)：`47.30% num_bigint::mac3` + `~23%` 缺页
  - `shared-subterm` (`0.69s / 5.5 MiB`)：`~31% HashMap` rehash/insert + `15.0% subst_levels` + `8.45% instantiate_bvars`
- **基线归档 & 离线仪表舱验证**：归档 `bench_data/baselines/{m4_wave2b_32c_arena238,m4_wave2b_32c_profile238,m5_cp08_32c_arena238,m5_cp08_32c_profile238,m5_cp08_olean_lazy_rss}.json`，同步追加 `bench_data/history.jsonl`、`docs/BENCHMARK_HISTORY.md`、`bench_data/README.md`、`docs/HANDOFF_ROADMAP.md`，通过 `scripts/validate_baselines_schema.py --root bench_data --strict`（31/31）及 `scripts/render_html_dashboard.py` 全基线渲染验证
- **下一步入口**：PR `#207`（`8cd89cc`, `#174` `--serve-kproof` 常驻守护模式 + `#197` 无借用耦合 `MonotonicSessionCache`）已同步合入 `main`，已彻底解锁 `#172` `--lazy-proofs` CLI 端到端接线（将 `IncrementalCheckSession::check_delta` 接入 `src/parse/olean_lazy.rs`，冲刺全量 Mathlib `< 2.5 GB` RSS）；在途 Draft PR `#206`（NbE 内存界限）等待作者响应；并行推进零冲突 CI/发布加固队列（`#209` `scripts/check_arena_266_parity.py`、`#210` Arena MT 冒烟、`#211` Windows PGO 回归）与 `#171` Value-Level DefEq / `shared-subterm` 热点优化

## Checkpoint 07 — Wave-5 (13/13) 全胜合入（日累计 56/56）+ 全量 668 模块 `Init` 首通（20.42s / 1.33 GiB）+ Arena 238 总 CPU 4.68× 提速与 `.olean` 10.22× 超越官方 `leck` @ 2026-12-08 18:30 CST
- **里程碑**：Wave-5 全部 **13 / 13 路并发任务**（5×独立内核主轨 `#158`/`#169`/`#170`/`#132`/`#133` + 8×Junior Pool `#175`–`#182`）+ 4 项外包 PR（`#188` `src/daemon.rs`、`#189` 离线 HTML 指挥舱、`#190` NDJSON 快路径、`#192` Mathlib 语料画像）+ `fueled-chain` 回归外科修复（`96990a9`）全部完成验收，11 阶段数据飞轮（`scripts/flywheel_run.py`）全绿通关（`budget_check` 0 违规、`98/98 bad` 0 误放行、`140/140 good` 全绿）
- **历史性三大实盘突破（48 核 Linux，`96990a9`）**：
  - **突破 #1 — 全量 668 模块 Lean 4.36.0 `Init`（66,150 声明）首次通关**：由原先 **80 GiB OOM 崩溃**降至 **`20.42s` / `1,329.8 MiB` 峰值 RSS PASS**（**58× 内存压缩**）；其中 `Init.Data.Char.Basic` `0.146s / 31.5 MiB`、`Init.Classical` `0.268s / 55.0 MiB`（`Std` 994 模块在 8 GiB 上限下 25.19s 触发 `OOM_OR_ABORT`，留作 Wave-2b 下一目标）
  - **突破 #2 — Arena 238 总 CPU 4.68× 提速、P90 42.6× 提速、世界榜 45/45 全面反超官方与 `alien`**：
    - 238 用例总 CPU 和：**`433.68s (Base) -> 308.87s (Wave1) -> 92.68s (Wave2a)`**（**`4.68×` vs Base、`3.33×` vs Wave1**）；`--jobs 10` 墙钟 **`62.67s -> 26.46s` (`2.37×`)**
    - 分位延迟：`P50 = 2.33ms`、`P90 = 28.71ms`（vs Base `1,222ms` = **`42.6×`**）、`P99 = 12,399ms`（vs Base `44,024ms` = **`3.55×`**）
    - 单项世界级战绩：`unfold-before-literal` **`41.61s -> 5ms` (`2,934×` vs 官方, 世界 #4)**、`unfold-before-literal-fallback` **`52.55s -> 6ms` (`2,381×` vs 官方 / `3,857×` vs `alien`, 世界 #2)**、`beta-ladder` **`5.52s -> 14ms` (`118×` vs 官方, 世界 #2)**、`app-lam` **`22.31s -> 23ms` (`213×` vs 官方, 世界 #4)**、`fueled-chain` 经自适应 eager/lazy binder 修复回落至 **`89ms`**（`28.62s / 613 MB -> 0.08s / 9.1 MB`，**`358×`**）
    - 全球 Arena 45 公共用例 PK（`45/45` PASS）：对 **`official`** 胜率 **`86.7%` (39/45)、几何平均 `8.26×`、总耗时 `2.41×`**；对 **`con-ron`** `73.3%`（`5.89×`）；对 **`nanoda`** `55.6%`（`2.63×`）；对世界 #1 **`alien`** **`64.4%` (29/45)、几何平均 `1.93×`、总耗时 `1.76×`**
  - **突破 #3 — `.olean.private` 8 核首次突破 `10×` 官方 `leanchecker --fresh`**：4 模块（18,290 声明）总耗时 **`0.456s` vs `4.658s`（`10.22×` 加速、`40,119` vs `960` const/s）**，峰值 RSS 仅官方 **`0.22×`**（`94.0` vs `434.8 MiB`）
- **Wave-5 五轨核心内核交付清单**：
  - `K-1a` (`#158`, `7bb46de`): `whnf.rs` + `defeq.rs` — `pending_spine_args` 修复 `HSub`/`Nat.sub` 提前展开 `Nat.brecOn`、闭合数值 `try_eval_native_nat_before_unfold` + `def_reaches_rec_ind`、`ProjShortcutArgs` 全参数 cheap-first、`is_ordinary_regular` `DefShortcutArgs`
  - `K-2` (`#169`, `f5f4405` + `96990a9`): `infer.rs` — 批量 `App` 书脊 `instantiate_bvars` + 二次访问自动缓存共享前缀 + 自适应 eager/lazy binder 打开（兼顾 `app-lam` `1,000×` 与 `fueled-chain` 1.87 亿树 DAG hash-consing 折叠）
  - `K-3` (`#170`, `f298462`): `level.rs` — `Succ^k(Zero/Param)` 与单层 `Max`/`IMax` 零分配快路径
  - `K-4` (`#132`, `ee4dab4`): `kernel/mod.rs` + `arena/intern.rs` — `ParallelEnv`/`KernelEnv` 稠密数组索引（`get_rec` `4.41% -> 0.04%`）+ $O(\Delta)$ 无墓碑 `GlobalArena::checkpoint()`/`rollback()`
  - `K-5` (`#133`, `46eda48`): `kernel/decl.rs` — 单线程启用 `MonotonicSessionCache`、缓存行对齐每 worker 无锁 `TcState`、零克隆 `InductiveScratch` 与 Top-K 慢声明遥测
- **基线归档 & CI 收紧**：归档 `bench_data/baselines/m4_wave2a_48c_{arena238,profile238,olean_suite,olean_vs_leck,init_matrix}.json` 并更新 `bench_data/history.jsonl` / `docs/BENCHMARK_HISTORY.md`；`.github/workflows/ci.yml` 新增 `scripts/validate_baselines_schema.py --root bench_data --strict`（26/26 全绿）；`docs/CHECKPOINT_LOG.md` & `docs/HANDOFF_ROADMAP.md` 同步更新
- **下一步入口**：审查并集成收尾外包 PR（`#199` PGO、`#200` `nat_fast.rs`、`#201` 语料画像修正、`#202` `#194`/`#195`/`#196` 审计修复），解锁 `#174`（M6 `--serve-kproof` CLI 接线），随后启动 Wave-2b `#131`（`NbeVal: Copy` 外置 `BigUint` 与零 `.to_vec()`，直攻剩余占总 CPU `82.5%` 的 Top-6 用例 `magma-n36`/`grind-cancel`/`gf3`/`ite-taken-branch-bad`）

## Checkpoint 06 — Wave-4 (9/9) 零失败合入（日累计 43/43）+ Mathlib.Init 1,372 模块 11.79s 实盘加载 + M4-Wave2→M6 五轨规划 @ 2026-12-08 15:02 CST
- **里程碑**：Wave-4 全部 **9 / 9 路并发任务**（4×独立 Gemini `pro` `#159`–`#162` + 5×Junior Pool `flash` `#163`–`#167`）全部首轮通过并串行合入 `main`（当日累计 **43 / 43 并发任务 0 失败**），同时归档 4 份 Wave-1 实测火焰图（`bench_data/baselines/m4_wave1_perf_{magma,unfold_fb,app_lam,grind_cancel}.json`）并落地总控规划 `docs/M4_TO_M6_DISPATCH_BLUEPRINT.md`
- **Wave-4 9 路交付亮点**：
  - **`#159`（`19ed696`）**：`src/main.rs` 升级 `--allowed-axioms` 为显式双工作栈 $O(V+E)$ 传递公理闭包并新增 `--check-axioms-of <DECL>`（`tests/unit_kproof_cli.rs` **16/16 PASS**）；实测 Lean 4.36.0 `Init.Data.Nat.Basic` `Nat.add_comm`（`0.121s`, `used=[]`）与 `Init.Core` `funext`（`0.106s`, `used=["Quot.sound"]`）100% 精准对齐 `#print axioms` 与 `CheckLemma.lean`
  - **`#160`（`dec8bbe`）**：`tests/unit_goldbach_searchpath.rs`（11 常驻 + 1 真实环境多根 Lake 冒烟），实盘 10 根 Lake 搜索路径 **`11.79s` 完整加载+拓扑排序真实 `Mathlib.Init`（1,372 模块 / 940.8 MB / 137,219 声明 / 908 万表达式 / 53,766 `.olean.private` 升级）**，`Batteries.Logic`（1,120 模块 / 747.4 MB）仅 **`2.08s`**
  - **`#161`（`1f5ac4b`）**：`scripts/flywheel_run.py` 升级至 11 阶段（新增 `--olean-suite-modules`、`--leck-baseline`、`--leaderboard-ref`、`--dashboard-out`）
  - **`#162`（`403f4e8`）**：`docs/GOLDBACH_INTEGRATION_GUIDE.md` 生产接入指南落地（`0 missing references`）
  - **5 路 Junior (`flash`，5/5 通过 `check_tier_b_pr.py` ≤200 行)**：`#163` `scripts/bench_goldbach_kproof.py`（实测 2 份真实 `.kproof` 共 3,171 声明 `211.4ms`）、`#164` `scripts/bench_init_matrix.py`（6 GiB 内存上限安全复现 `Init.Data.Char.Basic` `OOM_OR_ABORT`）、`#165` `scripts/diff_microbench.py`（33 维微基准对比）、`#166` `scripts/run_mt_arena_matrix.py`（`--json-out` + `--jobs` 并发）、`#167` `scripts/fuzz_ndjson_ci.py`（实测 30 变异对 `con-ron` oracle `0` 误放行/`0` 崩溃）
- **Wave-1 火焰图新发现 & M4-Wave2→M6 15 张新单 (`#168`–`#182`)**：
  - `perf record` 查明 `good/perf/app-lam.ndjson`（`22.31s`）**96% CPU 耗在 `infer.rs` 逐参 `instantiate_bvar0` 重建 `ExprPool::mk_app`/`ScratchInternTable::grow`**；已拆出独立零重叠轨道 Track K-2 (`#169`) 与 K-3 (`#170` `level.rs`)，与 K-1 (`#158`→`#131`→`#168`)、K-4 (`#132`)、K-5 (`#133`) 构成 **5 条 0 冲突内核并行轨道**，并补齐 M5/M6 架构单（`#171`–`#174`）与 Wave-5 Junior 单（`#175`–`#182`）
- **全仓门禁**：`scripts/run_scripts_selftest.py --strict` 达 **`58 / 58 PASS`**，`scripts/check_repo_docs.py` **0 missing**，`scripts/audit_repo_hygiene.py --strict` **4/4 PASS**

## Checkpoint 05 — Wave-3 12 路全胜合入（日累计 34/34）、Goldbach CLI/微基准/Arena 包齐发与 Init 80GiB OOM 根因定位 @ 2026-12-08 13:26 CST
- **里程碑**：Wave-3 全部 **12 / 12 路并发任务**（4 名独立 Gemini `pro` + 8 名 Junior Pool `flash`）零失败零冲突合入 `main`（当日累计 **34 / 34 并发任务**，与家用机 Wave-1 `f450b9f` 及 `#118` 100% 零冲突）
- **Wave-3 12 路交付清单**：
  - **4 路独立 Gemini (`pro`)**：
    - `#146`（`200a586`）：`src/main.rs` 接通 `--kproof`（支持单跑与 `--olean` 叠加）及 `--allowed-axioms`，新增 `tests/unit_kproof_cli.rs` **11/11 PASS**、`tests/cli_e2e.rs` **10/10 PASS**
    - `#147`（`adbfaec`）：`tests/unit_kproof_wire.rs`（2,383 行，**30/30 PASS** in `0.02s`，全字节截断 fuzz + 240× PRNG 变异 + BigNat 64KB 边界 + 互递归乱序归纳块）
    - `#148`（`2c45a3f`）：`tests/bench_kernel_micro.rs`（2,752 行，零外部依赖、`#![forbid(unsafe_code)]`，常驻冒烟 `0.01s` + 5 维完整微基准 JSON 报表）
    - `#149`（`16e7438`）：`docs/arena/fast-lean-kernel.yaml`（通过 `verify_arena_yaml.py` 校验）与 `docs/arena/SUBMISSION_CHECKLIST.md`（10 项官方 Arena 提交机械清单）
  - **8 路 Junior Pool (`flash`，8/8 通过 `check_tier_b_pr.py` ≤200 行白名单)**：
    - `#150` `scripts/inspect_ndjson.py`、`#151` `scripts/render_demo2_dashboard.py`、`#152` `ROLE_JUNIOR_POOL`（已并入 `docs/agents/TEAM_CHARTER.md`，实现全仓 **0 missing references**）、`#153` `scripts/inspect_kproof.py`、`#154` `scripts/verify_arena_yaml.py`、`#155` `gen_dispatch_brief`（已清理）、`#156` `scripts/diff_flamegraph_summary.py`、`#157` `sync_spot_dynamic`（已清理）
- **CI 收紧与全量门禁**：
  - `.github/workflows/ci.yml` 收紧 `scripts/check_repo_docs.py` 为严格门禁（**57 Python scripts / 0 syntax errors / 19 docs / 97 refs / 0 missing**），并新增 `scripts/verify_arena_yaml.py docs/arena/fast-lean-kernel.yaml` 门禁
  - `scripts/run_scripts_selftest.py --strict`：**`54 / 54 PASS`**（`0 failed`, `2 skipped`）
  - `scripts/audit_repo_hygiene.py --strict`：**4/4 PASS (0 findings)**
  - `cargo test --offline --release`：全仓单测 + 集成测试（含 160 lib + 39 redteam + 30 kproof_wire + 11 kproof_cli + 10 cli_e2e + microbench smoke）**0 failures**
- **M4 Wave-1 (`4b14b12` + `a3d5954`) 无冲突合入与全链路飞轮实盘验收**：
  - Wave-3 全部 13 提交与 Wave-1（7 个内核核心文件）**0 文件重叠（`Overlap = 0`）**，无冲突 rebase 至 `a3d5954` 之上，`cargo test --offline --release`（171 lib + 39 redteam + 30 kproof_wire + 19 parallel_kernel + 11 kproof_cli + 10 cli_e2e 等）**0 failures**
  - **`scripts/flywheel_run.py`（`--jobs 10 --timeout 120`）六段全绿**：`98/98 bad (0 误放行)` + `140/140 good` = **`238 / 238 PASS`**；`P50` 从 `4.89ms → 2.15ms`（**`2.28×`**）、`P90` 从 `1222.0ms → 180.9ms`（**`6.75×`**）、238 用例几何平均提速 **`1.80×`**、总耗时 `433.7s → 308.9s`（`1.40×`）；其中 `proj-applied-struct` **`5,803×`**（`40.34s → 6.95ms`）、`proj-cheap-struct` **`1,949×`**、`ite-taken-branch` **`47.85×`**；仅 `unfold-before-literal-fallback`（`+19.4%`）与超卖并发时 `magma-list-deep-n36`（单进程 `53.56s PASS`）留待 Wave-2 攻坚
  - **全球 Arena 45 公共用例 PK（45/45 全绿）**：对官方 Lean 4 胜率升至 **`62.2%` (28/45)**、几何平均加速 **`2.87×`**；对 `con-ron` 胜率 **`57.8%`**（`2.05×`）；对世界第一 `alien` 胜率 **`51.1%` (23/45)**
  - **`.olean.private` 8 核 vs 官方 `leanchecker --fresh`**：4 模块（18,290 声明）总加速跃升至 **`9.92×`**（`0.470s` vs `4.658s`：`Init.Prelude 10.21×`、`Init.Data.List.Basic 10.05×`、`Init.Data.Nat.Basic 9.89×`、`Init.Core 9.57×`），峰值内存仅官方 **`0.22×`**（`95.5` vs `434.8 MiB`）
  - **Wave-2 解锁**：已解除 `#131`–`#133` 的 `status:blocked` 标签，并将 `Init.Data.Char.Basic`（Wave-1 下仍在 `5.24s` 触发 `2.68 GiB RawVec<NbeVal>::grow_one` OOM）建单 `#158` 列为 Wave-2 头号 P0 任务
- **实盘数据基线归档与两大 P0 发现**：
  - 归档 3 份标准 `perf` 火焰图基线（`bench_data/baselines/m4_infra_perf_{proj,magma,init}.json`）与 1 份真实 Goldbach 微基准基线（`bench_data/baselines/m4_wave3_48c_microbench.json`：真实 795 KB `.kproof` 解析 **`p50 = 8.78 ms` / `11.39M exprs/s` / `85.24 MB/s`**、`from_arena_range` Delta DAG **`140.8×`**、`SessionCache` 16T 空桶 **`473.2M ops/s`**）
  - **P0 根因发现 #1（全量 `Init` 668 模块 80 GiB OOM）**：在 `origin/main`（pre-Wave-1）上扫描全部 48 个 `Init.*` 顶层模块并二分沿导入链定位至最小根因模块 **`Init.Data.Char.Basic`**（其全部直接导入 `Init.Data.BitVec.BasicAux` `0.62s`、`Init.Data.UInt.BasicAux` `0.88s`、`Init.Data.Nat.Div.Basic` `0.78s` 均通过，而 `Init.Data.Char.Basic` 在 `7.45s` 内单次 `RawVec<NbeVal>::grow_one` 申请 `5.37 GiB` 触发 OOM；主因 pre-Wave-1 `whnf`/`defeq` 对含自由变量+大字面量 `0x110000`/`2^32` 的原生 `Nat` 算子退化为 `DeltaUnfold` 展开 `Nat.rec`）。已建立 `#158` 作为晚间合入 `f450b9f` 后的头号验收门禁。
  - **P0 工程发现 #2（`--olean` + `--kproof` 公理审计语义）**：实测联合加载 `Init.Data.Nat.Basic` + 真实 `.kproof` 时，`Init.Prelude` 环境自带 `sorryAx`/`lcAny` 等声明会导致全表扫描误报；已建 Wave-4 任务 `#159` 升级为目标声明的传递公理闭包审计（对齐 Lean `#print axioms` 与 Goldbach `CheckLemma.lean`）。

## Checkpoint 04 — M4 基建与数据飞轮全线打通 + 22 路并发军团零冲突收官 @ 2026-12-08 12:12 CST
- **里程碑**：CI 门禁 + 端到端数据飞轮 + Goldbach `KProof (KPRF\x01)` 前端 + `.olean.private` 大闭包扩容 + 单遍融合 DAG/Delta DAG + 无锁 `SessionCache` + 39 项 M4 红队回归套全部合入 `main`（**与家用机 Wave-1 `f450b9f` 及 `#118` 文件 100% 零冲突**）
- **22 / 22 路并发验收战果**：
  - **7 路强哈基米**：`#117`（39 项红队套 `tests/redteam_soundness_m4.rs` 0.09s 全绿）、`#125`（零 `serde` Goldbach `KProof` 前端，实测 4.71 MB / 619K 表达式 `109.7 ms`）、`#126`（`olean_loader`/`olean_private` `private import` 发现 + 动态内存预算，`Init` 668 模块 `1.68s` / `Std` 994 模块 `2.57s`）、`#127`（单遍 DAG+权重融合 + 72 线程零丢唤醒 + `from_arena_range` Delta DAG）、`#128`（`SessionCache` 空桶无锁 + 三表独立 TLS + `DetailedCacheStats` + `retain_below`）、`#129`（CLI E2E 10/10 + `--lean-path` 冒号切分 + `scripts/pgo.sh`）、`#130`（`scripts/flywheel_run.py` 飞轮总控）
  - **15 / 15 路菜逼池**：`#120`–`#122`、`#134`–`#145` 全部通过 `scripts/check_tier_b_pr.py`（≤200 行单文件白名单），全仓 `scripts/run_scripts_selftest.py --strict` 达 **`47 / 47 PASS`**
- **实机全链路数据飞轮验证（48 核 Linux，`cedc9a1`）**：
  - **`scripts/flywheel_run.py` 六段全绿**：`hygiene` PASS + `arena` **98/98 bad (0 误放行) + 140/140 good** + `profile` **238/238 PASS**（`p50=4.89ms`）+ `bench_diff` OK + `release_card` + `bench_data/history.jsonl` & `docs/BENCHMARK_HISTORY.md` 自动落盘
  - **`.olean.private` vs 官方 `leanchecker --fresh` 同口径实测**：4 模块（18,290 声明）总加速 **`7.46×`**（`Init.Prelude 8.38×`、`Init.Core 8.13×`、`Init.Data.List.Basic 7.59×`、`Init.Data.Nat.Basic` 升级后进一步提速 13% 至 `0.175s`），峰值 RSS 降至 **`0.24×`**
  - **全球 Arena 45 用例 × 10 强内核 PK 榜贯通**：`scripts/ingest_arena_leaderboard.py --tests-root` → `scripts/compare_arena_leaderboard.py` 产出 `bench_data/baselines/arena_leaderboard_ref.json`；本机 8,731 Mathlib + 30 Goldbach `.olean` 审计 0 损坏头
  - **GitHub Actions CI**：`.github/workflows/{ci,junior-guard}.yml` 上线并连绿 4 轮
- **外部异步补仓**：已新建 12 张零冲突 Wave-3 `status:ready` Issue（`#146`–`#157`，4 张强哈基米 + 8 张菜逼单）与 3 张 `status:blocked` Wave-2 内核单（`#131`–`#133`，等晚间 `f450b9f` 合入后解锁）

## Checkpoint 03 — M3 / Demo 2.0 圆满达成 & `origin/main` (`231fe12`) 全绿验收
- **里程碑**：M3 / Demo 2.0（`.olean` + `.olean.private` 并行 DAG 内核、`--olean` CLI、`topo_sort_olean_arena` 修复与 `shrink_if_bloated()`）；`origin/main` 已快进对齐至 `231fe12`（继承 PR #89、#90、#94、#96、#99）
- **Arena 238 实机战果（Spot VM）**：
  - **`--jobs 16`**：**`98 / 98` `bad/` Rejected**（`0` unsound false accepts）、**`140 / 140` `good/` Accepted**（`0` false rejects/crashes/timeouts），总耗时 **`33.371s`**（`--jobs 1` 单线程基线：**`222.387s`**）
  - **多线程等价验证**：`--threads 4`（`47.31s`）与 `--threads 8`（`79.64s`）同样 **`98 / 98` `bad/` Rejected + `140 / 140` `good/` Accepted**
- **Lean 4.36.0 `.olean` + `.olean.private` 实测**：
  - **`Init.Prelude`**（`--threads 8`）：**`ACCEPTED`**，`wall=0.114s`，`rss=13.7MiB`（`2,352` decls，`127` inductive blocks）
  - **`Init.Core`**（`--threads 8`）：**`ACCEPTED`**，`wall=0.283s`，`rss=26.7MiB`（`4,487` decls，`197` inductive blocks）
- **`cargo test --release` 验收**：
  - **`212` passed, `0` failed, `12` ignored**（含新增 `tests/unit_parallel_kernel.rs` **12 / 12** 全绿及 `138` lib 单元测试）
- **M3 核心工程修复与交付**：
  - **`topo_sort_olean_arena` & `DeclDag::build` 去伪环**：移除 `UnitSpan::Block` / `Decl::Inductive` 对 `outParam`/`semiOutParam`/`optParam`/`autoParam` 的无条件依赖边（保留真实 `ExprTag::Const` 边与传递边），消除 `Init.Core` 的 `InductiveBlock -> autoParam` 人造环
  - **`shrink_if_bloated()` 内存防膨胀**：在 `TcState::reset_for_decl`（`src/kernel/mod.rs`、`src/kernel/expr_pool.rs`、`src/kernel/level.rs`、`src/arena/scratch.rs`）回收极端声明后残余的超阈值容量，防止多核常驻内存膨胀
  - **并行 DAG 内核与 CLI**：`ParallelEnv` 前缀截断、单调跨线程会话缓存（`MonotonicSessionCache`）、加权工作窃取调度（`WeightedSchedule`）以及 `--olean`/`--lean-path`/`--public-only`/`--strict-arena`/`--allow-unsafe`/`--threads`/`--stats`/`--json` CLI 全部合入
- **下一步入口**：见 `docs/HANDOFF_ROADMAP.md` 第五节（**M4 单线程性能外科手术：Wave 1 P1–P6 & Wave 2 P7–P9**，目标 238 Arena `< 2–3s` 与全量 668 模块 `Init` 中的 `Array.extract_*` / `String.utf8EncodeChar_*` 证明提速通关）

## Checkpoint 02 — Wave-2 圆满收官 & Demo 1.0 (238/238) 全绿达成
- **里程碑**：M2 / Wave-2（Demo 1.0 主引擎联调）全绿达成；`#4` (NbE `whnf`/`infer`/`defeq`) 与 `#5` (`decl`/`inductive`/`recursor`) 闭环
- **Arena 238 实机战果（Spot VM，`scripts/run_arena_bench.py --jobs 16 --timeout 60`，post-PR-#77）**：
  - **`98 / 98` `bad/` Rejected**（`0` unsound false accepts）
  - **`140 / 140` `good/` Accepted**（`0` false rejects、`0` crashes、`0` timeouts）
  - 总耗时：**`33.581s`**（238 用例）
- **`cargo test --release` 验收**：
  - **`183` passed, `0` failed, `3` env-gated ignored (`LEAN_INIT_LIB`)**
  - `134` lib unit tests passed (`0` failed)
  - `49` integration tests passed across `level_nat_boundary` (12), `unit_level_nat` (4), `unit_olean` (4), `unit_olean_fast` (2 + 1 `LEAN_INIT_LIB` ignored), `unit_olean_loader` (5 + 1 `LEAN_INIT_LIB` ignored), `unit_parse_arena` (9), `unit_quot_inductive` (2), `unit_sched_cache` (3), `unit_sched_dag` (4), `unit_sched_weighted` (4 + 1 `LEAN_INIT_LIB` ignored)
- **核心 Soundness 与性能加固**：
  - `#4`：显式栈迭代 NbE `whnf`/`infer_type`/`is_def_eq`（`src/kernel/{expr_pool,whnf,infer,defeq}.rs`）、红队 5 大防线、Recursor major Structure-Eta、`RecShortcutArgs` 正向 pre-`whnf_core` `Nat.rec` 同余归约、可扩容 `GenMap`（`src/arena/scratch.rs`）、unit-like Structure-Eta `Recursor`/`Quot` 对称性修复
  - `#5`：`src/kernel/{decl,inductive}.rs` 声明与 6 阶段归纳/嵌套归纳/递归器流水线、`unsafe`/`partial` exit `1` 拒收、未实现编译器公理 exit `2`（Declined）、严格身份等价 `VerifiedTypeAnnotations`（`outParam`/`semiOutParam`/`optParam`/`autoParam`）、传递性 `restore_nested_rec` 恢复
  - 边界与兼容修复：`IdMap::set` 跨 sparse/dense 边界重复 ID 绕过修复（`src/parse/ndjson.rs`），以及 `src/sched/{dag,weighted}.rs` 与 `src/parse/olean_fast.rs` 的 `ExprTag::FVar` 兼容
- **下一步入口**：见 `docs/HANDOFF_ROADMAP.md` 第五节（M3 / Demo 2.0：`.olean` 直读 + DAG 多核并发对标官方 `leck`）

## Checkpoint 01 — Wave-1 全员交卷 & 下班前安全留档 @ 2026-12-07 19:46 CST
- **里程碑**：M0 完成 + M1 第一波（1/2/3/4 号）全绿验收
- **验证结果**：`cargo test --release --lib` **89 passed, 0 failed (0.58s)**；266/266 官方 NDJSON 100% 零报错解析（EPYC 9754 单线程 230.3 MiB/s / 0.235s）；`cargo build --release` 通过（11.97s）
- **云端资产**：竞价机 `ins-1zs17qvf` 已由腾讯云自然回收，实耗 0.04 元，`TX1-HX` 余额 103.71 元，无夜间空烧
- **代码同步**：本机 `/root/fast-lean-kernel` + GitHub `goldbach-proofs-resources/fast-lean-kernel` (`main`) 双端对齐
- **下次唤醒入口**：见 `docs/HANDOFF_ROADMAP.md` 第四、五节（Wave-2 直冲 Demo 1.0 过 238 用例）
