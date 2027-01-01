# `lean-kernel-arena` 官方提交与合规检查清单 (`SUBMISSION_CHECKLIST.md`)

> [!NOTE]
> **当前上游同步状态（`origin/main @ fa87785`）**：上游 `leanprover/lean-kernel-arena` 早期已收录本项目为 **`checkers/sieve.yaml`**（PR `#443` / `#448`，最初锁定 v1 `41d90a1`）。[`docs/INDUSTRIALIZATION_DISPATCH.md`](../INDUSTRIALIZATION_DISPATCH.md) 的 Phase 0/1 及 Sieve v3 双环、Lean `v4.38.0-rc1` 全套里程碑（`#549`–`#598`）均已合入 `main`；当前 [`docs/arena/sieve.yaml`](./sieve.yaml) 已对齐至 `origin/main @ fa87785`（`threads: 8`、`-j 8 --parse-threads 1`、Stage 3 Tuned Init/Std PGO），在完成下表全部门禁后即可提交上游升级 PR。

> **适用目标**：向 [`leanprover/lean-kernel-arena`](https://github.com/leanprover/lean-kernel-arena) 更新 `checkers/sieve.yaml` PR 前的**强制 10 项机械门禁**。  
> **配置文件真源**：[`docs/arena/sieve.yaml`](./sieve.yaml)（对应仓库 `https://github.com/goldbach-proofs-resources/sieve`，原 `fast-lean-kernel`）  
> **默认约定**：以下所有命令均在仓库根目录执行；`~/arena-assets`（或 `/root/fast-lean-kernel-assets`）为本地 Arena 语料库根目录，`$ARENA_REPO` 为本地 `leanprover/lean-kernel-arena` 克隆路径。CLI 二进制名已统一为 `sieve`（原 `fast-lean-kernel`）。

---

## 总览速查矩阵

| # | 检查域 | 核心工具 / 证据源 | 阻塞级通过标准 |
| :---: | :--- | :--- | :--- |
| 1 | Soundness 绝对红线 | `scripts/run_arena_bench.py`, `tests/redteam_soundness_m4.rs`, `scripts/audit_bad98_coverage.py` | `98/98 bad` = `0` 误放行 + `redteam_soundness_m4` `45/45 PASS` |
| 2 | Correctness 全覆盖与退出码契约 | `scripts/arena_manifest.py`, `scripts/check_arena_266_parity.py`, `tests/cli_e2e.rs`, Arena `lka` | `140/140 good` + 全量 266 `.ndjson` 冻结清单 + `trustCompiler` 严格退出码 `2` |
| 3 | Schema 静态校验 | `scripts/verify_arena_yaml.py`, `schemas/checker.json` | `additionalProperties: false`、`oneOf` 命中 Git 检查器、40 位 `rev`、`threads == -j`、含 `"$IN"` |
| 4 | 干净环境可复现构建 | `Cargo.toml`, `Cargo.lock`, `cargo build --release --locked` | `Cargo.lock` 同步、`0` 外部非 Cargo 依赖、`clippy -D warnings` 与 `fmt --check` 全绿 |
| 5 | 栈深度与防 OOM 边界 | 显式堆工作栈（`force-iter` 门禁）、`crates/flk-kernel/src/accel_vm/nat_fast.rs`, `crates/flk-frontend/src/parse/kproof.rs`, `panic = "abort"` | 深嵌套/超大 `pow`/`shl`（`MAX_NAT_RESULT_BITS = 1 << 24`）无 `SIGSEGV`、无 OOM 误报 exit `1` |
| 6 | 性能基线与 Top-K 回归 | `scripts/flywheel_run.py`, `scripts/bench_diff.py`, `scripts/compare_arena_leaderboard.py` | 零退化（`bench_diff` exit `0`）、无超时/崩溃、预算达标、全 10 家 Heavy/Tiny 披露 |
| 7 | `.olean` / `--lazy-proofs` 一致性 | `scripts/bench_leck_baseline.py`, `scripts/bench_olean_suite.py`, `scripts/render_olean_vs_leck.py`, `scripts/render_lazy_rss_report.py` | 与官方 `leanchecker --fresh` 同线程口径一致，真证明 `--lazy-proofs` 全绿 |
| 8 | 构建与容器兼容性 | `Cargo.toml` (`lto = "fat"`), `scripts/arena_build.sh`, Arena `flake.nix` | `docs/arena/sieve.yaml` 的 `build` 在缺少 `lean4export`/`llvm-profdata` 时干净回退，不依赖 `rustup` 或外网下载 |
| 9 | 文档、Schema 与仓库卫生门禁 | `scripts/audit_repo_hygiene.py`, `scripts/check_repo_docs.py`, `scripts/validate_baselines_schema.py`, `scripts/run_scripts_selftest.py`, `scripts/check_release_readiness.py`, `NOTICE` | Hygiene `--strict` 5/5 PASS；`NOTICE` 保留 `Goldbach-Proofs/leck` 归属；全仓 `0` 缺失引用；`bench_data` schema 全绿；脚本自检全绿 |
| 10 | 官方 PR 模板与版本更新流程 | `docs/arena/sieve.yaml`, `docs/BENCHMARK_HISTORY.md` | `rev` 与目标已合入 `origin/main` SHA 对齐、PR 附同机硬件实测与 `leck` 致谢 |

---

## 1. Soundness 绝对红线（P0 零容忍）

**目的**：确保 `sieve` 在默认和与 Arena 一致的 `--threads 8 --parse-threads 1`（或本地 `-j 4` 并发回归）及 `--strict-arena` 配置下，对所有非法证明和已知 CVE 攻击面保持 `0` 误放行（`UNSOUND_FALSE_ACCEPT == 0`）。

### 执行命令
```bash
cargo build --release --locked
cargo test --release --locked --test redteam_soundness_m4

# 注：保持 jobs * threads <= CPU 核数（如 48C 上 --threads 4 --jobs 8），避免与 Arena 槽位约定冲突导致超时
python3 scripts/run_arena_bench.py \
  --bin ./target/release/sieve \
  --tests ~/arena-assets \
  --threads 4 \
  --jobs 8 \
  --timeout 120 \
  --out-json /tmp/arena_4t.json

python3 scripts/audit_bad98_coverage.py \
  --tests ~/arena-assets \
  --bench-json /tmp/arena_4t.json
```

### 通过标准
- `tests/redteam_soundness_m4.rs`：**`45 passed; 0 failed`**（覆盖 DefEq 非传递防线、`.proj` 矩阵、1+14 原生 `Nat` DoS 防线、1/2/4/8 线程并行隔离、归纳块/嵌套归纳/正性/注解伪造、以及 `#266` Sort/Quot/Nat/String 伪造边界）。
- `scripts/run_arena_bench.py`：`summary.bad.PASS == 98`，`summary.bad.UNSOUND_FALSE_ACCEPT` 不存在（`0`），`unsound == []`，`CRASH == 0`，`TIMEOUT == 0`。
- `scripts/audit_bad98_coverage.py`：退出码 `0`，A–I 九大攻击域 `98/98` 全拦截（对照 `docs/audits/BAD_98_TAXONOMY.md`）。

---

## 2. Correctness 全覆盖与 Exit Code 契约

**目的**：验证 `140/140 good`、全量 266 个 `.ndjson`（含 `lean-kernel-arena/tests/` 内 28 个静态导出的 `bugs/`/`corner-cases/`/`other/`），以及 `lean-kernel-arena` 的退出码契约（`0` = accept、`1` = reject、`2` = decline、`>=3` or signal = error）。

### 执行命令
```bash
# 1) 校验 98 bad + 140 good = 238 语料完整性与 SHA-256 指纹
python3 scripts/arena_manifest.py ~/arena-assets

# 2) 验证 `140/140 good`（基于上一步生成的 /tmp/arena_4t.json）
python3 -c '
import json
d = json.load(open("/tmp/arena_4t.json"))
assert d["summary"]["bad"] == {"PASS": 98}, d["summary"]
assert d["summary"]["good"] == {"PASS": 140}, d["summary"]
print("Arena 238 PASS: 98/98 bad, 140/140 good")
'

# 3) 验证 CLI E2E 与 Lean.trustCompiler 严格退出码 2 契约
cargo test --release --locked --test cli_e2e -- ndjson_trust_compiler_strict_arena_exits_two
cargo test --release --locked --test cli_e2e

# 4) 验证全量 266 .ndjson（冻结清单 140 good + 98 bad + 28 static）及官方 lka 联调
python3 scripts/check_arena_266_parity.py \
  --bin ./target/release/sieve \
  --assets ~/arena-assets \
  --release-manifest bench_data/manifests/issue238-3efc637b/release.sha256

find "$ARENA_REPO/tests" -name '*.ndjson' | sort | while read -r f; do
  IN="$f" /bin/sh -c './target/release/sieve --strict-arena -j 8 --parse-threads 1 -- "$IN"' >/dev/null 2>&1
  rc=$?
  echo "rc=$rc $f"
  test "$rc" -le 2
done
```

若本机已安装 `lean-kernel-arena` 依赖（`uv` 或 Nix `devShell`），在 `$ARENA_REPO` 中执行真实检查器端到端验收：
```bash
cp docs/arena/sieve.yaml "$ARENA_REPO/checkers/sieve.yaml"
(
  cd "$ARENA_REPO"
  ./lka.py build-checker sieve
  ./lka.py build-test
  ./lka.py run --checker sieve
)
```

### 通过标准
- `scripts/arena_manifest.py` 退出码 `0`（`bad=98 good=140 total=238 [OK]`）。
- `summary.good.PASS == 140`（`FALSE_REJECT == 0`，`DECLINED == 0`）。
- `tests/cli_e2e.rs` 全绿：在 `--strict-arena` 下 `Lean.trustCompiler` / `Lean.ofReduceBool` / `Lean.ofReduceNat` 严格返回退出码 **`2`**（`DECLINED:`），`unsafe`/`partial` 严格返回退出码 **`1`**（`REJECTED:`）。
- 266 个 `.ndjson` 全量遍历无任何非 `{0, 1, 2}` 异常退出或超时；在 `$ARENA_REPO` 联调中 `good`/`bad`/`perf` 及目标大型语料符合预期。

---

## 3. Schema 静态校验（`schemas/checker.json`）

**目的**：确保 `docs/arena/sieve.yaml` 100% 满足 `lean-kernel-arena` 的 `schemas/checker.json`（Draft-07 Schema、`additionalProperties: false`、`oneOf`、`rev` 格式、`threads` 槽位与 `$IN` 变量）。

### 执行命令
```bash
# 1) 本仓离线 YAML 校验器（CI 必跑）
python3 scripts/verify_arena_yaml.py docs/arena/sieve.yaml

# 2) 上游 schemas/checker.json Draft-07 全量校验
python3 - "$ARENA_REPO/schemas/checker.json" docs/arena/sieve.yaml <<'PY'
import json, re, sys, yaml
from pathlib import Path

schema_path = Path(sys.argv[1])
cfg_path = Path(sys.argv[2])
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
assert isinstance(cfg, dict), "YAML root must be a mapping"

allowed = {
    "version", "language", "description", "url", "ref", "rev",
    "dir", "build", "run", "timeout", "disable", "declines", "threads",
}
extra = set(cfg) - allowed
assert not extra, f"disallowed top-level keys: {sorted(extra)}"
assert {"run", "language"} <= set(cfg), "missing required key(s)"
assert {"url", "run"} <= set(cfg) and "dir" not in cfg, "must match Git repository checker oneOf branch"
assert cfg["language"] == "rust", f"unexpected language: {cfg['language']}"
assert re.fullmatch(r"[a-fA-F0-9]{40}", cfg["rev"]), f"rev must be 40-char hex SHA: {cfg['rev']}"
assert type(cfg.get("threads")) is int and cfg["threads"] >= 1, "threads must be integer >= 1"
assert "--strict-arena" in cfg["run"], "run must pass --strict-arena"
assert "$IN" in cfg["run"], "run must reference $IN"
m = re.search(r"(?:-j|--threads)(?:=|\s+)(\d+)", cfg["run"])
assert m and int(m.group(1)) == cfg["threads"], f"-j/--threads ({m and m.group(1)}) != threads ({cfg['threads']})"

if schema_path.is_file():
    import jsonschema
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(cfg, schema)
    print("jsonschema validation PASS")
else:
    print("structural validation PASS (upstream checker.json not provided)")
PY
```

### 通过标准
- 退出码 `0`；打印 `jsonschema validation PASS`（或提供 `$ARENA_REPO/schemas/checker.json` 后的完整 Draft-07 校验通过）。
- 顶层无任何额外键，严格匹配 `Git repository checker` 分支，`rev` 为 40 位 hex，`threads` 与 `run` 中的 `-j 8` 完全一致，且包含 `--strict-arena` 与 `"$IN"`。

---

## 4. 干净环境离线/在线可复现构建

**目的**：确保 Arena 构建机克隆指定 `rev` 后仅依靠标准 `rustc` + `cargo` 即可一步编出稳定二进制，不依赖外部 C 库、Python 生成器或未锁定的依赖版本。

### 执行命令
```bash
# 验证 Cargo.lock 与 Cargo.toml 完全同步（离线 & 在线模式）
cargo fmt --check
cargo build --release --locked --offline
cargo clippy --all-targets --locked --offline -- -D warnings
cargo test --release --locked --offline

# 模拟 Arena `lka.py` 干净目录克隆构建（单 commit fetch + /bin/sh 执行）
TMP_ARENA_SRC="$(mktemp -d)"
git init --quiet "$TMP_ARENA_SRC"
git -C "$TMP_ARENA_SRC" remote add origin "file://$(pwd)"
git -C "$TMP_ARENA_SRC" fetch --depth 1 origin "$(git rev-parse HEAD)"
git -C "$TMP_ARENA_SRC" checkout --quiet FETCH_HEAD
(cd "$TMP_ARENA_SRC" && /bin/sh -c 'cargo build --release --locked')
"$TMP_ARENA_SRC/target/release/sieve" --help
rm -rf "$TMP_ARENA_SRC"
```

### 通过标准
- `Cargo.toml` 为 7-Crate 工作区（`Cargo.lock` 共 19 个包，含 8 个工作区 crate）；核心 `--no-default-features` 仅依赖 4 个纯 Rust crate（`memchr`、`rustc-hash`、`num-bigint`、`num-traits`，零 `serde` / `memmap2` / `libc` / `proc-macro`）；native CLI 可选启用 `mimalloc`（`libmimalloc-sys`）。
- `cargo build --release --locked` 在干净浅克隆目录中退出码 `0`，不修改 `Cargo.lock`。

---

## 5. 栈深度与防 OOM 边界（DoS 防护）

**目的**：Arena 测试集包含深度嵌套表达树、`Nat.pow` / `Nat.shiftLeft` 巨指数攻击与大体积 `.ndjson` / `.olean`。提交前必须核实不会因系统栈溢出触发 `SIGSEGV` 或因无界分配触发 OOM 并被误记为拒收（exit `1`）。

### 架构不变量核对（Sieve v3）
- **混合栈与堆迭代回退**：`crates/flk-kernel/src/tcb_core/{check,infer,reduce,equality,nat,inductive,level}.rs` 采用浅层原生递归 + 深层堆续延迭代；`crates/flk-frontend/src/parse/ndjson/` 跳过未知字段受限于 `MAX_SKIP_DEPTH = 1024`。**注意**：`--features force-iter`（`NATIVE_DEPTH_LIMIT = 0`）会跳过原生递归入口路径，**必须同时在默认特性 + 1 MiB 线程栈下**验证深嵌套回归（见 `IND-004`、`IND-006`）。
- **算术与内存 DoS 防护**：`NatVal::checked_pow` / `checked_shift_left`（`crates/flk-kernel/src/accel_vm/nat_fast.rs`）与 `crates/flk-kernel/src/tcb_core/nat.rs` 的位数上限须保持一致（`MAX_NAT_RESULT_BITS = 1 << 24`，超限须返回 `Declined` exit `2` 而非误报 `Rejected` exit `1`）；`crates/flk-frontend/src/parse/kproof.rs` 限制 `DEFAULT_MAX_KPROOF_FILE_BYTES = 256 MiB`。
- **OOM 安全退出契约**：`Cargo.toml` 设置 `[profile.release]` `panic = "abort"`，任何不可恢复 Panic 或 OOM 中止均走 `SIGABRT`（非 exit `0/1/2`），绝不会伪装成 `exit 1`（误拒收合法证明）。

### 执行命令
```bash
# 1) Nat 巨指数/移位 DoS 防护单测与红队集成测试
cargo test --release --locked --test redteam_soundness_m4 m4_nat_dos_guard
cargo test --release --locked --lib

# 2) 在受限 OS 栈（8 MiB）下运行全量 238 Arena 基准验证零 SIGSEGV / 零 OOM
(
  ulimit -s 8192
  python3 scripts/run_arena_bench.py \
    --bin ./target/release/sieve \
    --tests ~/arena-assets \
    --threads 4 \
    --jobs 8 \
    --timeout 120
)
```

### 通过标准
- `m4_nat_dos_guard_huge_pow_and_shift_left_no_oom_or_panic` 与全量 `--lib` 单测全绿。
- 8 MiB OS 栈限制下跑完 Arena 238 语料，`CRASH == 0`、`TIMEOUT == 0`。

---

## 6. 性能基线与 Top-K 回归核验

**目的**：通过端到端数据飞轮对拍延迟分布（`p50` / `p90` / `p99` / Top-20 慢用例）及与全球 Arena Top-10 检查器的相对速度，确认无回退。

### 执行命令
```bash
python3 scripts/flywheel_run.py \
  --bin ./target/release/sieve \
  --tests ~/arena-assets \
  --out-dir /tmp/arena_flywheel \
  --label "Arena-PreSubmit-$(git rev-parse --short HEAD)" \
  --commit "$(git rev-parse --short HEAD)" \
  --jobs 8 \
  --timeout 120 \
  --baseline-arena bench_data/baselines/m5_head_48c_arena238.json \
  --budget bench_data/budgets/m4_48c_default.json

python3 scripts/bench_diff.py \
  bench_data/baselines/m5_head_48c_arena238.json \
  /tmp/arena_flywheel/arena.json

python3 scripts/compare_arena_leaderboard.py \
  --ours /tmp/arena_flywheel/profile.json \
  --ref bench_data/baselines/arena_leaderboard_ref.json \
  --strict
```

### 已冻结实测基线（来自 `bench_data/history.jsonl` 与 `docs/BENCHMARK_HISTORY.md`）
- **Arena 238（M5 `48c-xeon-5118-linux-x86_64` @ `33a5b6d`）**：`bench_data/baselines/m5_head_48c_arena238.json`（`--threads 4 --jobs 8 --timeout 120`）实测 `98/98 bad`（`0` unsound）、`140/140 good`、`total_wall_s = 21.438s`；4T 独立延迟剖析（`bench_data/baselines/m5_head_48c_profile238_4t.json`）：`238/238 PASS`、`total_wall = 53.91s`、`p50 = 3.64 ms`、`p90 = 15.16 ms`、`p99 = 3540.35 ms`、`max = 19.26s`（`good/perf/magma-list-deep-n36.ndjson`），`scripts/check_perf_budget.py` 对照 `bench_data/budgets/m4_48c_default.json` 全绿 `PASS`。
- **4 路本地 NDJSON 对拍历史参考（`bench_data/baselines/m4_infra_48c_4way_pk.json`）**：`good/init-prelude.ndjson` 上 `fast-lean-kernel` 4T **`0.076s`**（1T `0.205s`；当前 `33a5b6d` 实测 4T **`0.047s`** / 1T `0.113s`）vs `con-ron` 4T `0.793s` / `con-leche` 4T `0.676s`；`good/perf/short-circuit-and.ndjson` 上 4T **`0.228s`** vs `con-ron` / `con-leche` 双双 `TIMEOUT (15.3s)`。

### 通过标准
- `scripts/flywheel_run.py` 退出码 `0`（`hygiene` / `arena` / `profile` / `bench_diff` / `budget_check` / `release_card` 全绿）。
- `scripts/bench_diff.py` 退出码 `0`（`verdict: OK`，`regressions: []`，`false_accept: false`）。
- `scripts/compare_arena_leaderboard.py --strict` 退出码 `0`（共同对拍用例 100% `PASS`）。

---

## 7. `.olean` / `Init` / `Std` 实盘一致性核验

**目的**：在真实 Lean 4.36.0 `.olean` + `.olean.private` 传递闭包上与官方 `leanchecker --fresh` 同口径核对正确性、吞吐与峰值 RSS，确保与 Arena 之外的实盘库验证一致。

### 执行命令
```bash
# 1) 审计本地 Lean .olean 头与 .olean.private 伴随文件完整性
python3 scripts/audit_local_oleans.py --root "$LEAN_INIT_LIB" --strict

# 2) 运行 sieve 多线程 .olean 套件（1T / 4T / 8T）
python3 scripts/bench_olean_suite.py \
  --bin ./target/release/sieve \
  --lean-path "$LEAN_INIT_LIB" \
  --modules Init.Prelude,Init.Core,Init.Data.Nat.Basic,Init.Data.List.Basic \
  --threads 1,4,8 \
  --repeat 2 \
  --strict \
  -o /tmp/flk_olean.json

# 3) 采集官方 leanchecker --fresh 同口径基线
python3 scripts/bench_leck_baseline.py \
  --cmd leanchecker \
  --fresh \
  --lean-path "$LEAN_INIT_LIB" \
  --modules Init.Prelude,Init.Core,Init.Data.Nat.Basic,Init.Data.List.Basic \
  --repeat 2 \
  --strict \
  -o /tmp/leck_fresh.json

# 4) 生成同口径对比表
python3 scripts/render_olean_vs_leck.py \
  --ours /tmp/flk_olean.json \
  --leck /tmp/leck_fresh.json \
  --strict

# 5) 核验真证明 --lazy-proofs RSS 基线门禁
python3 scripts/render_lazy_rss_report.py \
  --input bench_data/baselines/m5_cp08_olean_lazy_rss.json \
  --require-accepted
```

### 已冻结实测基线
- **同线程 1T vs 1T 外部进程墙钟基线（`issue238_ed31908_win_1t_flk.json` vs `issue238_ed31908_win_1t_leck.json`，Windows `ed31908`）**：4 模块（`Init.Prelude`/`Init.Core`/`Init.Data.Nat.Basic`/`Init.Data.List.Basic`，我方闭包 `18,290` 声明）总墙钟 **`1.293s` vs `4.102s`（`3.17×`）**，最大单模块峰值 RSS **`21.7 MiB` vs `62.8 MiB`（`0.35×`）**。
- **历史 48C 多线程参考（`bench_data/baselines/m4_infra_48c_olean_suite.json` vs `m4_infra_48c_leck_fresh.json`，注：非 1T 同线程口径）**：

| 模块 | 常量数 | `fast-lean-kernel` 4T | `fast-lean-kernel` 8T | 官方 `leanchecker --fresh` |
| :--- | ---: | ---: | ---: | ---: |
| `Init.Prelude` | 2,352 | `0.097s` / `12.87 MiB` | `0.090s` / `14.79 MiB` | `0.715s` / `101.52 MiB` |
| `Init.Core` | 4,487 | `0.241s` / `21.12 MiB` | `0.137s` / `24.72 MiB` | `1.064s` / `108.23 MiB` |
| `Init.Data.Nat.Basic` | 5,349 | `0.219s` / `24.25 MiB` | `0.175s` / `25.69 MiB` | `1.303s` / `111.34 MiB` |
| `Init.Data.List.Basic` | 6,102 | `0.300s` / `29.22 MiB` | `0.206s` / `32.20 MiB` | `1.576s` / `113.76 MiB` |

- **M5 全闭包流式惰性证明基线（`bench_data/baselines/m5_cp08_olean_lazy_rss.json`，4T、`end_to_end_streaming_full_proofs_verified`）**：`Init`（668 模块，`197.4 MiB` vs eager `373.4 MiB`，`-47.1%`）、`Std`（994 模块，`282.1 MiB` vs `533.4 MiB`，`-47.1%`）、`Lean`（2,419 模块，`418.4 MiB` vs `1056.4 MiB`，`-60.4%`），全部 `full_proof_verification = ACCEPTED` 且 `safe_checked_lazy >= safe_checked_eager`。

### 通过标准
- 上述 4 条命令全部退出码 `0`；所有模块 `ok == true`。
- 全量 `Init` / `Std` 实盘扩展验证可通过 `--olean Init --lean-path "$LEAN_INIT_LIB" --threads 4 --stats` 验证退出码 `0`。

---

## 8. 构建与 Arena 容器兼容边界（`arena_build.sh` vs 便携构建）

**目的**：确保 `docs/arena/sieve.yaml` 的 `build` 命令在 Arena 构建机中可稳定复现、无外网下载，并明确说明是否启用 `target-cpu=native` / Init-PGO。

### 关键边界核对
1. **当前 YAML 构建命令**：`docs/arena/sieve.yaml` 使用 `bash scripts/arena_build.sh --train-init`（启用 `-C target-cpu=native` 并在宿主机同时存在 `lean4export` 与匹配 LLVM 版本的 `llvm-profdata` 时仅用标准库 `Init` 训练 PGO，任一条件缺失时自动回退至 `cargo build --release --locked`）。若上游要求纯便携构建或 A/B 证明 `-C target-cpu=native` 在目标 CPU 上回退，可随时切回 `cargo build --release --locked`（`[profile.release]` 已内置 `opt-level = 3`、`lto = "fat"`、`codegen-units = 1`、`panic = "abort"`）。
   - **禁止**在 `docs/arena/sieve.yaml` 中直接调用 `scripts/pgo.sh`（该脚本依赖本地 Arena `.ndjson` 语料路径）。
   - 上游 Arena `flake.nix` 不包含 `rustup`，构建过程不得依赖 `rustup` 或外网下载。
2. **Runner 执行契约兼容性**：
   - Arena 的 lka.py 在克隆目录 `src/` 下以 `/bin/sh -c` 执行 `build` 与 `run`，并通过环境变量 `IN` 传入 `.ndjson` 路径；`run` 必须双引号包裹 `"$IN"`。
   - `run` 不附加 `--stats` 或 `--json`（避免额外统计打印与 `BoundedOutput` 8 KiB / 100 行截断干扰，且 Arena 通过 `GNU time` + `perf stat` 外置采集墙钟、CPU、指令数与峰值 RSS）。
3. **本地 PGO 自测命令（仅限本地/发版压测参考，不写入 Arena YAML）**：
   - `scripts/pgo.sh` 要求宿主机 `llvm-profdata` 与 `rustc` 内置 LLVM 版本严格一致（可通过 `rustup component add llvm-tools` 安装），默认在 `--ab-compare` 缺少匹配工具时以退出码 `1` 失败（仅显式传 `--allow-no-pgo` 才允许回退为 default/native 部分结果）；Stage-2 训练严格校验每个夹具的预期退出码（`good/` 与合成有效夹具必为 `0`，`bad/` 必为 `1`），所有 `cargo build --release` 均带 `--locked`，并在 Stage 1/3 统一附加 `-Cllvm-args=-pgo-instr-select=false` 规避 LLVM 23.1.1 select 计数器误把堆指针累加到 `.profraw` 的缺陷。
```bash
bash scripts/pgo.sh --ab-compare --tests ~/arena-assets --offline
```

### 通过标准
- 确认 `docs/arena/sieve.yaml` 的 `build` 在无 `rustup` / 无外网 / 无本地 `arena-assets` 条件下能成功构建（`scripts/arena_build.sh --train-init` 回退路径经实测）。

---

## 9. 文档与仓库卫生检查

**目的**：确保向本仓库提交 Arena 配置与文档后，不引入任何 `unsafe` 违规、禁用依赖（`serde`/`serde_json`）、敏感凭据、Python 语法问题或文档断链。

### 执行命令
```bash
python3 scripts/audit_repo_hygiene.py --strict
python3 scripts/check_repo_docs.py
python3 scripts/verify_arena_yaml.py docs/arena/sieve.yaml
python3 scripts/validate_baselines_schema.py --root bench_data --strict
python3 scripts/run_scripts_selftest.py --strict
python3 scripts/check_release_readiness.py \
  --arena bench_data/baselines/m5_head_32c_arena238.json \
  --profile bench_data/baselines/m5_head_32c_profile238_4t.json \
  --yaml docs/arena/sieve.yaml \
  --lazy-rss bench_data/baselines/m5_head_32c_olean_lazy_rss.json
```

### 通过标准
- `scripts/audit_repo_hygiene.py --strict` 退出码 `0`（五项全部 `PASS` / `0` findings，含 `scripts/*.sh` 语法检查）。
- `scripts/check_repo_docs.py` 退出码 `0`（`0 syntax errors`，**全仓 `README.md` 与 `docs/**/*.md` 共 `0` 条 `missing` 引用**）。
- `scripts/validate_baselines_schema.py --root bench_data --strict` 与 `scripts/check_release_readiness.py`（10/10 `GO`）退出码 `0`。
- `scripts/run_scripts_selftest.py --strict` 在 Linux CI 退出码 `0`（全量脚本 `--self-test` 通过）。

---

## 10. 提交官方 PR 模板与版本号更新步骤

### 10.1 同步 `rev` SHA 与推送前准备
```bash
# 1) 确保 sieve 目标分支已合入并推送到 GitHub origin/main（或发布 tag）
RELEASE_REV="$(git rev-parse HEAD)"
echo "Target 40-char SHA: $RELEASE_REV"

# 2) 更新 docs/arena/sieve.yaml 中的 rev 字段（如打 tag 则同步更新 ref）
#    验证该 commit 在 GitHub 远端可达：git ls-remote origin main
# 3) 复制到 lean-kernel-arena fork 仓库的 checkers/sieve.yaml 并重跑第 3 项 Schema 校验
cp docs/arena/sieve.yaml "$ARENA_REPO/checkers/sieve.yaml"
```

### 10.2 上游 `leanprover/lean-kernel-arena` PR 描述模板

```markdown
## Summary

Update `sieve` (`checkers/sieve.yaml`, repository [`goldbach-proofs-resources/sieve`](https://github.com/goldbach-proofs-resources/sieve), formerly `fast-lean-kernel`) to `<40-char-SHA>` (Sieve v3 Two-Ring). Developed with AI assistance under human supervision.

### Attribution & Lineage (Apache-2.0)
The unified single-value-domain `Val` kernel core (`crates/flk-kernel`) is derived from and adapted from [Leck (`leck-kernel`)](https://github.com/Goldbach-Proofs/leck) (Apache-2.0; see root `NOTICE` for details). Key changes include physical Two-Ring isolation (Ring 0 `tcb_core/` standalone `minimal-tcb` vs Ring 1 `accel_vm/` with `TemplateVM`, zero-memset SLP `BigNatSlab`, and `#342`-verified `ListSnoc`/`ListSet`), hybrid native/iterative stack execution (`force-iter`, avoiding a 192 MiB worker stack and supporting `wasm32`), pure-Rust core builds without `serde`/`memmap2`/`smallvec`/`dashu`/`malachite`, and standalone `.olean`/`--lazy-proofs`/`sieve lake`/`KPRF\x01`/sandbox/receipt tooling.

### Verification (Attach actual measurements for target release SHA)
- **Arena-238 / Arena-494 (`--strict-arena -j 8 --parse-threads 1`)**: `98/98 bad`, `140/140 good` + Lean `v4.38.0-rc1` `234/234 bad`, `260/260 good`, `12/12 either`, `0` unsound, `0` crashes/timeouts.
- **Large external NDJSON inputs** (all 9 cached corpora: `init-prelude`, `init`, `std`, `reachability`, `cedar`, `con-leche`, `navier-stokes-euler`, `cslib`, `mathlib`, plus `good/perf` 46/46 & `bad/perf` 8/8): `<attach exact outcomes, hardware instructions:u / virtual times, wall times, peak RSS>`.
- **Gates**: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --locked -- -D warnings`, `wasm32-unknown-unknown --no-default-features`, `--no-default-features --features minimal-tcb`, `cargo test --workspace --release --locked`, `--features force-iter`, `--features verify-caches --test fuzz_differential_soundness`, Guard-Mutation CI (`154/154 KILLED`), and `scripts/verify_arena_yaml.py`.

## Schema & Checklist

- [ ] Validated `checkers/sieve.yaml` against `schemas/checker.json`.
- [ ] Confirmed `threads: 8` matches `-j 8` in `run`, `url` points to `goldbach-proofs-resources/sieve`, and `NOTICE` attribution is intact.
- [ ] Verified clean release build with `build` command in a shallow clone without `rustup` or network access.
```

---

## 11. Historical v1 Verification & LLVM 23.1.1 PGO A/B Record (Archived)

> **注**：以下第 11 节记录为 **v1（`33a5b6d` / `2292476`）时期**的历史实测，仅作追溯（`fast-lean-kernel.yaml` 已重命名为 `sieve.yaml`）。v2 最新实测见 `IND-101`–`IND-103` 与 [`docs/BENCHMARK_HISTORY.md`](../BENCHMARK_HISTORY.md)。

- **Host & Toolchain**: `48c-xeon-5118-linux-x86_64`, `rustc 1.99.1 (58cf8f9c3 2026-10-13)` (`LLVM version: 23.1.1`), `llvm-profdata` (`LLVM version 23.1.1-rust-1.99.1-stable` via `rustup component add llvm-tools`).
- **Verified Code Commit (`docs/arena/fast-lean-kernel.yaml` `rev`)**: `33a5b6d717488dd4a20bebd224b11878c0d2539e`.

### 11.1 10 / 10 Arena Submission Checklist Gate Results

| # | Gate | Measured Result | Key Evidence |
| :---: | :--- | :---: | :--- |
| 1 | Soundness 红线 | **PASS** | `redteam_soundness_m4`: **45 / 45 PASS** (`0.08s`); `audit_bad98_coverage.py`: A–I 9 域 **98 / 98 PASS** (`0` unsound / declined / crash) |
| 2 | Correctness 与退出码契约 | **PASS** | `arena_manifest.py`: `bad=98 good=140 total=238 [OK]`; `cli_e2e`: **10 / 10 PASS** (`trustCompiler` exit `2`); 全量 **266** `.ndjson`（`140 good` + `98 bad` + `28 static` 退出码分布 `{0: 4, 1: 24, 2: 0}`）全在 `{0, 1, 2}` |
| 3 | Schema 静态校验 | **PASS** | `scripts/verify_arena_yaml.py`: `PASS: docs/arena/fast-lean-kernel.yaml`; 对照上游 `schemas/checker.json` Draft-07 规则全部通过（40 位 `rev`、`threads: 4 == -j 4`、`--strict-arena`、`"$IN"`） |
| 4 | 干净离线可复现构建 | **PASS** | `cargo build --release --locked --offline` PASS；`cargo clippy --all-targets --locked --offline -- -D warnings` `0` warnings；`cargo test --release --locked --offline --lib` **251 / 251 PASS** (`0.78s`) |
| 5 | 8 MiB 栈深度与防 OOM 边界 | **PASS** | `ulimit -s 8192` 下 `run_arena_bench.py --threads 4 --jobs 8 --timeout 120` 实测 `20.47s`，`98/98 bad`、`140/140 good`，`0` crash / timeout |
| 6 | 性能预算与排行榜对拍 | **PASS** | `check_perf_budget.py`（`m5_head_48c_profile238_4t.json` vs `m4_48c_default.json`）：`PASS`（`total = 53.910s`, `p90 = 15.161 ms`, `p99 = 3540.354 ms`）；`compare_arena_leaderboard.py --strict`：`45 / 45` 共同用例全绿（对 `official` 44/45 胜、`13.13x` geomean） |
| 7 | `.olean` 一致性与惰性 RSS | **PASS** | `check_release_readiness.py` 校验 `m5_cp08_olean_lazy_rss.json` 三项惰性门禁全绿（`Init`/`Std`/`Lean` 均 `full_proof_verification = ACCEPTED`、`safe_checked_lazy >= safe_checked_eager`、RSS 降幅 `47.1%–60.4%`） |
| 8 | PGO / LTO 与容器兼容性 | **PASS** | 真实 3 阶段 LLVM 23.1.1 PGO 闭环跑通（下表实测）；`docs/arena/fast-lean-kernel.yaml` 保持 POSIX `/bin/sh` 兼容 `cargo build --release --locked`（不含 `scripts/pgo.sh` / `rustup` / `-C target-cpu=native`） |
| 9 | 文档与仓库卫生门禁 | **PASS** | `audit_repo_hygiene.py --strict` 5/5 项 `PASS` (`0` findings)；`check_repo_docs.py` `0` syntax errors / **`0` missing references**；`run_scripts_selftest.py --strict` 在 `33a5b6d` 为 **70 / 70 PASS**（`#242` 精简 21 个无引用脚本后收束为全量 50 脚本自检，`0` failed） |
| 10 | 发布就绪度聚合门禁 | **PASS** | `check_release_readiness.py` **10 / 10 PASS** -> Verdict **`GO`**（含 `arena_yaml_rev_matches_head` 与 `arena_yaml_threads_match`） |

### 11.2 Honest 3-Stage LLVM 23.1.1 PGO vs `native-release` vs `default-release` A/B Benchmark

- **Stage-2 Profiling Corpus & LLVM 23.1.1 Finding**:
  - 25 Arena `good/` fixtures (`init-prelude.ndjson` + 24 sorted `<4 MiB` fixtures) + 1 parallel `-j 0` run = **26 raw `.profraw` files** merged cleanly by `llvm-profdata 23.1.1` (`2,208` functions, `43,035` blocks, max function count `89,091,246`, max internal block count `180,416,485`, total count `5,550,761,310`).
  - **Root-caused & fixed LLVM 23.1.1 PGO defect**: with default `-pgo-instr-select=true`, LLVM 23.1.1 emitted `add %r14, [counter]` / `vpaddq` using a 64-bit `malloc` heap pointer register inside `num_bigint::BigUint::bitand`, `div_rem_core`, and `whnf` on `gf3-matrix-product.ndjson`, producing ~`4.4e17` corrupted counters that caused `llvm-profdata merge` to abort. Passing `-Cllvm-args=-pgo-instr-select=false` in both Stage 1 and Stage 3 of `scripts/pgo.sh` eliminated all counter corruption (`0` merge warnings, `0` Stage-3 CFG-hash mismatch warnings).
- **Semantic Equivalence**: All three binaries (`default-release`, `native-release`, `pgo-release`) produced **100% identical** Arena verdicts (`98/98 bad`, `140/140 good`, `0 unsound`) and exact identical JSON work counters (`decls`, `constants`, `safe_checked`, `inductive_blocks`, `unsafe_skipped`, `trust_axioms`, `dag_nodes`, `dag_edges`) on every benchmarked fixture.

| Workload | `default-release` (`lto="fat"`) | `native-release` (`-Ctarget-cpu=native`) | `pgo-release` (`native` + LLVM 23.1.1 PGO) | PGO vs Default | PGO vs Native |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Full Arena 238** (`-j 4 --jobs 8`) | `21.66 s` | `22.27 s` (`+2.82%`) | **`21.08 s`** | **`-2.68%`** | **`-5.34%`** |
| `good/perf/magma-list-deep-n36.ndjson` (`-j 4`, med/3) | `19.314 s` | `19.598 s` (`+1.47%`) | **`18.336 s`** | **`-5.07%`** | **`-6.44%`** |
| `good/perf/magma-list-pair-n21.ndjson` (`-j 4`, med/3) | `13.650 s` | `13.256 s` (`-2.89%`) | **`13.178 s`** | **`-3.46%`** | **`-0.58%`** |
| `bad/perf/ite-taken-branch-bad.ndjson` (`-j 4`, med/3) | **`3.502 s`** | `3.889 s` (`+11.02%`) | `3.563 s` | `+1.72%` | **`-8.38%`** |
| `good/perf/grind-field-kernel-cancel.ndjson` (`-j 4`, med/3) | **`2.740 s`** | `3.087 s` (`+12.65%`) | `2.958 s` | `+7.96%` | **`-4.17%`** |
| `good/perf/gf3-matrix-product.ndjson` (`-j 4`, med/3) | **`0.911 s`** | `0.965 s` (`+5.95%`) | `0.976 s` | `+7.15%` | `+1.13%` |
| `good/init-prelude.ndjson` (`-j 4`, med/3) | **`0.047 s`** | `0.051 s` (`+9.01%`) | `0.048 s` | `+3.65%` | **`-4.92%`** |
| `good/init-prelude.ndjson` (`pgo.sh --ab-compare`, 1T, med/3) | **`113 ms`** | `133 ms` (`+17.70%`) | `123 ms` | `+8.85%` | **`-7.52%`** |

- **Honest Takeaway**:
  - On `48c-xeon-5118-linux-x86_64` (Skylake-SP), adding `-Ctarget-cpu=native` alone **regresses** 6 of 7 workloads (`+1.47%` to `+17.70%`), consistent with AVX-512 frequency downclocking / larger code footprint on branch-heavy kernel code.
  - Adding LLVM 23.1.1 PGO consistently accelerates `native-release` on 7 of 8 rows (`-0.58%` to `-8.38%`, `-5.34%` on full Arena 238 wall), yielding a net win over generic `default-release` on the two heaviest cases (`magma-list-deep-n36` `-5.07%`, `magma-list-pair-n21` `-3.46%`) and full Arena 238 wall (`-2.68%`), while still trailing generic `default-release` on the four medium/small workloads (`+1.72%` to `+8.85%`).
  - Therefore, keeping `docs/arena/fast-lean-kernel.yaml` on portable `cargo build --release --locked` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`) is both required for Arena container reproducibility and empirically competitive across the mixed workload distribution.

### 11.3 Post-PR #289 (`2292476`) 32C AMD EPYC 9754 Re-Pin & 10/10 GO Verification

- **Verified Merged Code Commit (`docs/arena/fast-lean-kernel.yaml` `rev`)**: `229247660feeab4550027768c1c9eeb8547fe02f` (merged to `origin/main` via PR #289).
- **Host & Toolchain**: `32c-sa5-8xlarge64-linux-x86_64` (`AMD EPYC 9754`, 16C/32T, 61 GiB RAM, `rustc 1.100.1`, `perf_event_paranoid = 1`, 100% hardware `instructions:u` coverage).
- **Re-verified Gate Highlights**:
  - **Arena 238 Parallel (`-j 4 --jobs 8`)**: **`7.866 s`** (`98/98 bad`, `140/140 good`, `0 unsound` — `4.71×` faster than pre-PR#289 `75558fd` `37.088 s` and `1.26×` faster than CP08 `d394fd4` `9.909 s`).
  - **Arena 238 4T Profile & Budgets**: **`19.859 s`** total wall (`p50 = 2.37 ms`, `p90 = 9.93 ms`, `p99 = 1351.64 ms`, `max = 7281.31 ms`, max peak RSS `628.7 MiB` = `12.7×` lower than CP08); **PASS (0 violations)** against both `bench_data/budgets/m4_48c_default.json` and tightened `bench_data/budgets/m5_32c_default.json`.
  - **10-Checker Leaderboard (`compare_arena_leaderboard.py --strict`)**: **`45 / 45` (`100.0%` win rate)** against `official` (`24.21×` local-wall geomean / `20.20×` same-metric `instructions:u / 6e9` virtual geomean) and **`45 / 45`** against `con-ron`.
  - **Lean 4.36.0 `.olean` Lazy RSS (`m5_head_32c_olean_lazy_rss.json`, 4T, 24 MiB waves)**: `Init` `-51.8%` (`191.3 MiB`), `Std` `-46.7%` (`276.8 MiB`), `Lean` `-61.4%` (`420.9 MiB`), all `ACCEPTED` with `safe_checked_lazy >= safe_checked_eager`.
  - **Guard-Mutation CI**: **`57 / 57 KILLED, 0 SURVIVED, 0 ERROR`** on `2292476`.
  - **Release Readiness (`check_release_readiness.py`)**: **10 / 10 PASS (`GO`)** with `arena_yaml_rev_matches_head` verified against `229247660feeab4550027768c1c9eeb8547fe02f`.
