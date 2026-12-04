# 输出约定 v1

相对路径统一相对于 final-project，所有运行输出在 output。JSON 为 UTF-8，CSV 带 UTF-8 BOM。

## 随机动作逐局记录

random 命令输出 episodes.json 和 episodes.csv。

| 字段 | 定义 |
| --- | --- |
| episode | 从 1 起的回合号 |
| action_seed | 本局动作采样种子，基种子 + 回合序号 |
| steps | 动作次数，不是局数 |
| distance | 环境返回距离，米，允许负值 |
| sim_time | 仿真秒数，不是电脑耗时 |
| episode_return | 本局环境奖励和 |
| success / failed | 原始成功标记、观测中的失败标记 |
| terminated / truncated | 两个原始结束标记 |
| completed | 是否由环境结束，外部步数限制时为 False |
| end_reason | success/failed/timeout/terminated/step_limit |

JSON 外层包含 schema_version=1、策略名、source_commit 和 physics_reset_randomized=false。重合条件下 end_reason 的优先级见 team.environment.end_reason，分析仍须保留原始标记。

此为评估程序的起始格式，当前只提供随机动作。5 号后续加入 checkpoint/run_name/training_seed/evaluation_seed 等字段时，与 4 号协商，必要时升级 schema，不能悄悄改变含义。

## 训练与回放

- checkpoints/<run-name>.pt：上游格式 model/optimizer/config/update/global_step；只加载来源清楚的检查点。
- configs/<run-name>.json：实际配置，运行时将路径转为本机绝对路径；源配置可移植。
- manifests/<run-name>.json：上游版本、配置哈希、设备、耗时、状态、模型位置、更新数及累计步数。
- process_logs/<run-name>.txt：实际训练输出；runs/<run-name>/：TensorBoard。
- 同名训练运行被拒绝，避免覆盖和混合日志。失败记录保留，重跑改名。续训 updates 表示本次新增更新数。
- .bin 使用上游 RUNR v1，含规则集、动作数和 CRC。同名 .json 记录校验；--verify 在本地重演。命令不会向排行榜提交成绩。

不同奖励的总回报不能直接比较优劣。正式实验先统一距离、成功率、失败/超时率；成功用时只在成功局统计，同时报告成功率。策略评估和统计图表仍由 5、4 号实现。
