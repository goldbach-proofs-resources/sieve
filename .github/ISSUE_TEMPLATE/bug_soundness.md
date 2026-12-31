---
name: "[P0-Soundness] 内核健全性漏洞 / 误放行报告"
about: 由 4 号红队或差分测试发现的任何 bad/ 误放行、崩溃或语义偏差
labels: ["tier:S-critical", "bug:soundness", "status:ready"]
---

## 复现用例 (MWE)
- 测试文件路径：`tests/redteam/...`
- 官方内核预期退出码：`1 (Rejected)`
- 当前内核实际退出码：`0 (Accepted)` / `panic` / `timeout`

## 根因定位与归属角色
- 疑似模块：`src/kernel/...`
- 需修复角色：`agent:1-frontend` / `agent:2-nbe` / `agent:3-inductive`

## 验收命令
```bash
./target/release/sieve < tests/redteam/...
echo "exit=$?" # 必须为 1
```
