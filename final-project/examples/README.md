# 可运行样例：原始奖励短测试

- reference_smoke.pt：本机使用固定上游 PPO 和原始 classic_100m 奖励，种子 1，4 环境 × 64 步 × 5 次更新，共 1,280 步；两层 64 单元网络。
- reference_failure.bin：从该短测试模型随机采样动作（种子 1），71 步，失败时约 1.2 米、2.367 秒；已在网页播放核对。
- training_log.txt：该运行的实际日志，仅把本机工作区绝对路径替换为占位文字。
- manifest.json：版本、原检查点与样例哈希、来源和用途。检查点中路径元数据已改为项目相对路径，模型权重保持不变。
- random/：由团队 random 入口实际生成的逐局 JSON/CSV，供数据格式联调。

这些是格式与运行验证样例，不代表模型已经学会跑步，也不是团队奖励改动的结果。不要把随机动作策略与随机采样训练后策略混为一谈。

在项目完成 setup 后，可直接导出样例模型回放：

```powershell
.\Start.cmd replay --checkpoint examples/reference_smoke.pt --output output/replays/example.bin --stochastic --seed 1 --verify
```

该命令预期得到与失败样例一致的距离和用时。模型比较的统一评估程序仍由评估负责人实现。
