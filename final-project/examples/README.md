# 原始奖励运行样例

文档更新：2026-12-04。本目录用于模型加载、回放兼容性和数据格式联调，不是团队新奖励的结果，也不表示已学会跑步。

| 文件 | 内容 |
| --- | --- |
| reference_smoke.pt | 固定上游 PPO、原 classic_100m 奖励，种子 1，4 环境 × 64 步 × 5 次更新，共 1,280 步；两层 64 单元 |
| reference_failure.bin | 从该模型随机采样动作（种子 1），71 动作，约 1.2 米、2.367 秒，以失败结束，网页已核对 |
| training_log.txt | 原运行日志，仅将本机工作区路径替换成占位文字 |
| [manifest.json](manifest.json) | 来源、哈希、参数和用途；仅整理检查点中的路径元数据，权重不变 |
| [random/](random/) | 团队 random 入口实际生成的逐局 JSON/CSV |

项目完成 setup 后，在 final-project 中运行：

```powershell
.\Start.cmd replay --checkpoint examples/reference_smoke.pt --output output/replays/example.bin --stochastic --seed 1 --verify
```

预期重演与失败样例一致。若输出已存在，请换文件名。去掉 stochastic 会采用确定性动作，结果可与此随机采样样例不同。

“随机动作策略”和“从训练后策略随机采样动作”是两种不同策略，不要混称。完整模型评估由 5 号按 [数据约定](../docs/DATA_CONTRACT.md) 实现，4 号使用原始逐局数据分析；各人开工见 [HANDOFF](../docs/HANDOFF.md)。
