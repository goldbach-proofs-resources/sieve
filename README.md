# `Sieve`

> **Rust 独立 Lean 4 校验内核（原 `fast-lean-kernel` · 仓库 [`goldbach-proofs-resources/sieve`](https://github.com/goldbach-proofs-resources/sieve)）**
>
> *说明：项目对外名称与仓库名已统一为 **Sieve**（对应 [`arena.lean-lang.org`](https://arena.lean-lang.org/) 的 `checkers/sieve.yaml`）。Cargo package 与 CLI 二进制名在独立原子改名 PR（`#341` / `IND-302`）完成前暂保持 `fast-lean-kernel`。*

---

## 定位与差异化

- **生产验证底座（Goldbach / AI4S）**：脱离 Lean 进程的纯安全 Rust `.olean`/`.olean.private`/`.olean.server` 校验闭环、默认 OS 小栈与 `wasm32` 兼容、`--lazy-proofs` 两阶段证明剥离、`KPRF\x01`（`.kproof`）增量与 `--serve-kproof` 常驻守护、Linux Landlock/seccomp 自沙箱（含 `--sandbox-strict`）、确定性 `ReceiptV1` 污点跟踪与独立非 TCB `flk-builtins-audit` 原语校验。
- **公开 Arena（`arena.lean-lang.org` / `sieve`）**：严格遵守 `0` 误放行、`0` 误拒收与退出码契约（`0` accept / `1` reject / `2` decline），基于同机同口径硬件 `instructions:u` 与 Peak RSS 实测持续演进。
- **来源与致谢（Apache-2.0）**：`crates/flk-kernel` 的 v2 统一值域 `Val` 核心内核派生并改编自 **[`Goldbach-Proofs/leck`](https://github.com/Goldbach-Proofs/leck)（`leck-kernel`）**（Apache-2.0）。完整归属与修改说明见根级 [`NOTICE`](./NOTICE) 与 [`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)。本项目在人工监督下结合 AI 辅助开发。

---

## 工作区结构（7-Crate Workspace · v2）

| Crate / 目录 | 文件数 | 总 LOC | 安全属性 | 职责 |
| :--- | ---: | ---: | :--- | :--- |
| `crates/flk-ir` | 5 | 9,320 | `#![forbid(unsafe_code)]` | 16B `ExprHot`、`GlobalArena`、`nat_fast` |
| `crates/flk-kernel` | 17 | 50,798 | `#![forbid(unsafe_code)]` | 统一值域 `Val` 类型检查、归约、DefEq、归纳/商类型、`DirectProgram`、`compute` 加速层、`V2Session`/`V2Transaction`；通过 `wasm32-unknown-unknown --no-default-features` 与 `--features force-iter` 门禁 |
| `crates/flk-builtins-audit` | 1 | 6,915 | `#![forbid(unsafe_code)]` | 独立非 TCB 符号原语校验器（`--verify-builtins`） |
| `crates/flk-frontend` | 15 | 29,387 | `#![forbid(unsafe_code)]` | 零 `mmap`/零 `serde` NDJSON、`.olean`/`.olean.private`、`.kproof`、流式 `FLKSNAP` v1/v2 快照（*无密钥完整性校验，非加密认证*）、`ReceiptV1`、守护协议 |
| `crates/flk-cli` | 2 | 9,710 | `#![deny(unsafe_code)]` | CLI 编排与受控 Linux Landlock v1–v6 / `seccomp(TSYNC)` 自沙箱（`sandbox_linux.rs`，白名单审计） |
| `crates/flk-ffi` | 1 | 2,384 | `#![deny(unsafe_op_in_unsafe_fn)]` | 有状态/一次性 C ABI 绑定（`crates/flk-ffi/include/flk.h`，受白名单审计） |
| `crates/flk-wasm` | 1 | 796 | `#![forbid(unsafe_code)]` | 纯零 I/O `wasm32` 会话与核验封装（`rlib`） |
| `src/` | 2 | 23 | `#![forbid(unsafe_code)]` | 根 crate 重导出与二进制入口 |
| `tests/` | 28 | 63,937 | — | 集成测试、红队健全性/守护测试、Guard-Mutation（**104** 守卫） |

全仓锁定依赖（`Cargo.lock`）共 **19 个包**（含 8 个工作区 crate），核心 `--no-default-features` 构建仅依赖 `memchr`、`rustc-hash`、`num-bigint`、`num-traits`（零 `serde`、零 `memmap2`、零 `libc`、零 `proc-macro`；native CLI 可选启用 `mimalloc`）。

---

## 实测状态速览（`origin/main @ 2c322ce`，严格区分口径）

### 1. 健全性与门禁状态
- **Guard-Mutation**：`104/104 KILLED`（`tests/guard_mutation/guards.toml`）。
- **Arena-238 本地全套**：`98/98 BAD`（0 误放行）+ `140/140 GOOD`（0 误拒收）。
- **Archived Leck 测试套件（`--with-magma`）**：`11/11` 夹具通过、`73/78` 精确对齐 + `5` 预期默认策略差异（`0` 非预期失败；`4/4` 伪造原语在 `--verify-builtins` 下全部拒收）、`7/7` 边界用例 `0` 崩溃、`6/6 magma-*` 全通过。

### 2. 9 大 NDJSON 语料本地 Native + Init-PGO 实测（`2c322ce`，`-j 4`，`Arena s = instructions:u / 6e9`）
> **口径说明**：本机采用与 `arena.lean-lang.org` 对齐的 `-C target-cpu=native -Cllvm-args=-pgo-instr-select=false` + `init.ndjson` LLVM PGO 编译与硬件 `instructions:u` 采集（与线上 `arena.lean-lang.org` 标定系数 `~0.996`）。

| 语料 | 状态 | `instructions:u` | Arena 虚拟时间 | `--stats` 墙钟 / CPU | Peak RSS |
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

详细历史演进与上游榜单对比见 [`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md)。

---

## 文档导航

### 活跃核心文档
- **主干现状与活跃路线图（SSOT）**：[`docs/HANDOFF_ROADMAP.md`](./docs/HANDOFF_ROADMAP.md)
- **v2 架构、依赖、归属与信任边界**：[`docs/ARCHITECTURE_AND_METHODS.md`](./docs/ARCHITECTURE_AND_METHODS.md)
- **协作总章程、安全分级与赛道指南**：[`docs/agents/TEAM_CHARTER.md`](./docs/agents/TEAM_CHARTER.md) | [`docs/agents/WEAK_MODEL_SOP.md`](./docs/agents/WEAK_MODEL_SOP.md)
- **基准演进账本**：[`docs/BENCHMARK_HISTORY.md`](./docs/BENCHMARK_HISTORY.md) | [`bench_data/README.md`](./bench_data/README.md)
- **Arena 提交清单与 Checker YAML**：[`docs/arena/SUBMISSION_CHECKLIST.md`](./docs/arena/SUBMISSION_CHECKLIST.md) | [`docs/arena/sieve.yaml`](./docs/arena/sieve.yaml)
- **数据飞轮与 Goldbach 接入**：[`docs/DATA_FLYWHEEL.md`](./docs/DATA_FLYWHEEL.md) | [`docs/GOLDBACH_INTEGRATION_GUIDE.md`](./docs/GOLDBACH_INTEGRATION_GUIDE.md)
- **开源归属与许可证**：[`NOTICE`](./NOTICE) | [`LICENSE`](./LICENSE)

### 历史归档文档
- [`docs/INDUSTRIALIZATION_DISPATCH.md`](./docs/INDUSTRIALIZATION_DISPATCH.md) | [`docs/M4_TO_M6_DISPATCH_BLUEPRINT.md`](./docs/M4_TO_M6_DISPATCH_BLUEPRINT.md) | [`docs/agents/TASK_M0_M1_PLAN.md`](./docs/agents/TASK_M0_M1_PLAN.md) | [`docs/CHECKPOINT_LOG.md`](./docs/CHECKPOINT_LOG.md)

---

## 常用构建与门禁命令

```bash
# 如本机 cargo 未加入默认 PATH，先执行：
# export PATH="$HOME/.cargo/bin:$PATH"

# 1. 格式、Clippy 零告警、WASM32 零 I/O、全量测试与 force-iter 差分门禁
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo check -p flk-ir -p flk-kernel -p flk-builtins-audit -p flk-frontend -p flk-wasm \
  --no-default-features --target wasm32-unknown-unknown --locked
cargo test --workspace --release --locked
cargo test --release --locked --features force-iter -p flk-kernel --lib

# 2. 仓库卫生、文档链接、Arena YAML、基线 Schema 与脚本自检
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/sieve.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/run_scripts_selftest.py --strict

# 3. 守卫变异门禁（104 guards）与发布就绪度检查
python3 scripts/check_guard_mutation.py --jobs 4 --strict
python3 scripts/check_release_readiness.py \
  --arena bench_data/baselines/m5_head_32c_arena238.json \
  --profile bench_data/baselines/m5_head_32c_profile238_4t.json \
  --yaml docs/arena/sieve.yaml \
  --lazy-rss bench_data/baselines/m5_head_32c_olean_lazy_rss.json
```
