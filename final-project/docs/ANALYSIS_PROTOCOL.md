# 实验分析协议（4 号）

本文说明如何用仓库已有档案做**固定预算、固定种子、单因素对照**的分析。数值只来自 `docs/experiment_index.csv`、`docs/success_models.csv` 与 `output/dqn/` 下原始记录；分析脚本不重新训练，也不调用游戏 DLL。

## 公平性约定

| 约定 | 做法 |
| --- | --- |
| 计算预算 | 以物理帧 `--total-steps` 计。同一对照表内预算相同，或明确按预算分层（如 V4 的 500k / 1M / 2M）。 |
| 随机种子 | 主要对照使用 Seed 1–3；通关扩展使用 Seed 1–7。物理环境重置本身不随机，种子控制训练采样与网络初始化。 |
| 状态编码 | 正式训练档案全部为 `classic68_v1`（68 维）。80 维仅作接口对照，**没有**匹配训练曲线。 |
| 奖励 | 交付通关配置统一为 `v3a_f10`。早期原型常把 `config.reward_mode` 记为 `improved`，需结合运行名与 `reward_parameters.json`。不同奖励的**回报数值不可直接横比**，统一用距离 / 是否通关。 |
| 评估 | 贪心评估；选检查点规则为 success-then-distance。报告最优评估与预算末尾评估。 |
| 失败也保留 | 索引收录失败与成功运行；退化（预算末尾失败）必须写明。 |

## 现有档案支持的对照

1. **早期奖励**：`baseline68_100k_*` vs `improved68_100k_*`（Seed 1–3，100k）。无 `evaluation.csv`，分析改用训练回合最大距离，并在表中标注来源。
2. **V3 奖励原型**：100k、Action Repeat 8、Seed 1–3；按运行名区分 baseline / gait_v3 / no_posture / v3a / v3a_f10 / v3b_f10。
3. **V4 算法 × 奖励 × 预算**：Vanilla / Double DQN × baseline / `v3a_f10`，预算 500k、1M、2M（1M 层仅有 `v3a_f10`），Seed 1–3，AR=8。
4. **V5–V11 超参**：学习率衰减、ε 下限、ε 提前衰减、目标网络间隔、经验池容量；多数为 Seed 1–3、奖励 `v3a_f10`。
5. **V14 固定配置多种子**：2M 帧、`v3a_f10`、replay=100k、ε 在 500k 降至 0.05；Seed 1/2/4/5/6/7。
6. **通关与退化**：七份 `success_models.csv` 记录；学习曲线来自对应 `evaluation.csv`。

## 不能诚实宣称的对照

- 68 维 vs 80 维**训练**优劣（无 80 维训练运行）。
- PPO 与 DQN 的本组实测对比（未跑 PPO）。
- 把预算末尾权重当作通关策略（七个成功运行的末尾评估均失败）。

## 复现分析

在 `final-project/`：

```bash
python3 analyze_experiments.py
```

产出目录：`output/analysis/`。说明见该目录 `README.md`。协议与归档总览见 [EXPERIMENTS.md](EXPERIMENTS.md)；复现训练见 [DELIVERY.md](DELIVERY.md)。
