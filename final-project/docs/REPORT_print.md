# 基于 DQN 的 QWOP 风格百米跑步强化学习期末项目报告

**课程**：MUST 强化学习（学期 2609，BSAI402EX1-6D3A1E）  
**项目**：经典 100 米跑步游戏 + Deep Q-Network（课堂 Week 8 / Lab 3 范围）  
**报告整合**：4 号（实验分析）  
**文档日期**：2026-12-07（Asia/Shanghai）  
**仓库**：`reinforcement-learning-2609` / `final-project`

> 封面信息按分工编号列出。其他组员姓名以小组最终封面为准；本报告不编造未在仓库出现的姓名。组内目标完工日 2026-12-08 仅为内部计划，**不是**已核实的课程正式截止日期。

| 编号 | 主要职责（见分工表） |
| --- | --- |
| 1 号 | 游戏连接、reset/step 接口、状态编码、奖励接入位置、代码集成 |
| 2 号 | Q 网络、经验回放、目标网络、探索策略与训练程序 |
| 3 号 | 基础/改进及可切换奖励，公式与计算检查 |
| 4 号 | 固定预算与种子、对照组织、数据整理与绘图、报告整合 |
| 5 号 | 模型评估、指标统计、失败分析、回放导出与 Demo/PPT 整合 |

---

## 1. Introduction

控制欠驱动双足角色在固定规则的百米赛道上前进，是强化学习中常见的连续决策练习题。本项目使用 LYiHub 发布的 QWOP 风格跑步物理后端（固定档案版本），任务为经典 100 米：智能体需在仿真时限内前进并完成跳远落地，且不能摔倒。动作空间为 16 个按键组合（Q/W/O/P 掩码），观测来自游戏原始身体与任务字段，经组内实现的状态编码器变为固定长度向量。

相关工作方面，深度 Q 网络（DQN）将 Q 学习与深度函数逼近结合，通过经验回放与目标网络缓解非平稳与样本相关问题[1]。Double DQN 用在线网络选择动作、目标网络估值，以减轻过估计[2]。动作重复（action repeat）在电子游戏控制中用于降低决策频率。本组方法严格限制在本学期教材与课堂已介绍的价值学习路线，**不采用**上游示例工程中的 PPO 作为正式方法。

项目动机有三点：第一，把课堂 DQN 接到真实可步进的物理接口，而不是只停留在玩具网格世界；第二，用可切换奖励与固定预算种子组织可复核的对照；第三，交付可在浏览器播放的原生动作回放，使结果可演示。本文贡献概括如下：

1. 共用 reset/step 环境与 68/80 维编码切换（1 号）；  
2. 可训练的 Vanilla DQN 程序、检查点与续训（2 号）；  
3. 六种可切换奖励及公式验证（3 号）；  
4. 基于 176 组归档运行的实验协议、离线分析脚本与图表（4 号）；  
5. 通关模型核验与回放导出流程（5 号）。

本节不展开算法公式与训练超参，这些内容见 Methods。

---

## 2. Methods

### 2.1 问题与接口

环境类 `RunningEnv` 提供 `reset()` / `step(action)`，返回观测、奖励、`terminated`、`truncated` 与信息字典。这是普通 Python 接口约定，**不宣称**已完整继承 `Gymnasium.Env`。成功判定为跳远落地且未摔倒、未超时；距离取游戏报告分数，不能简单用“距离 ≥ 100”替代成功标志。默认仿真时限 120 秒。

状态编码默认 `classic68_v1`（68 维）；`classic80_sincos_v1` 仅将 12 个角度改为 sin/cos。两种编码共用原始帧与奖励回调。奖励函数签名为 `(previous_frame, action, next_frame, info)`，与观测维数解耦。

### 2.2 算法：课堂范围内的 DQN

2 号实现的训练程序（`train_dqn.py`）包含：

- Q 网络：输入维等于观测长度，隐藏层默认 `[128, 128]`，输出 16 个动作价值；  
- 经验回放与目标网络；  
- ε-greedy 探索，可按物理帧线性衰减；  
- 可选 Double DQN、n-step、梯度裁剪等对照开关；  
- 训练侧 Action Repeat：同一动作连续执行多帧，遇终止提前结束。

折扣因子 γ=0.99，批大小 64，默认每 4 帧更新在线网络、每 500 帧同步目标网络。预算、评估间隔与 ε 日程均以**物理帧**计；经验池容量以动作决策计。检查点按“先成功、后距离”保存最优模型。

### 2.3 奖励设计

3 号提供可切换模式。基线奖励使用分数变化加失败/成功项；改进奖励加入水平位移、姿态变化与时间代价。交付通关配置使用 `v3a_f10`：

    r = 5 * (Δx / 400) - 0.01 * Δτ - 10 F + 10 S

其中 F、S 为失败/成功指示。另有 `gait_v2`、`gait_v3`、`no_posture` 等用于对照。公式、参数与计算检查见 `docs/REWARD.md`。不同奖励的回报尺度不同，实验比较统一采用距离与通关与否。

### 2.4 实验协议（4 号）

公平对照要求：**固定计算预算、固定种子、一次尽量只改一个因素**。归档共 176 组运行（`docs/experiment_index.csv`）。主要阶段包括早期奖励尝试、V3 原型、V4 算法/奖励/预算网格、V5–V11 超参扫描，以及 V11–V16 的加长训练与续训。成功配置的代表性复现命令见 `docs/DELIVERY.md`。

离线分析脚本 `analyze_experiments.py` 只读取 CSV/JSON 并重绘图表，不调用 Windows 游戏 DLL，也不在 Mac 上重新训练。协议细节见 `docs/ANALYSIS_PROTOCOL.md`。

### 2.5 尝试过但表现不佳的方法

按课程要求，失败尝试也需交代：

| 尝试 | 现象（归档指标） | 可能原因 |
| --- | --- | --- |
| 仅 baseline 奖励、较短预算 | V4 中同预算下最优距离整体低于 `v3a_f10` | 稀疏/阶梯式分数反馈不利于早期塑形 |
| Double DQN 对照 | 在本组 500k–2M、`v3a_f10` 网格中，均值最优距离未稳定超过 Vanilla | 任务与超参下过估计未必是主瓶颈；样本与探索日程影响更大 |
| 更小经验池（V10 的 25k） | 同预算下均值最优距离低于 100k 池 | 容量不足，易遗忘长程步态 |
| 预算末尾权重 | 七个通关运行的末尾评估均失败 | 持续学习导致策略漂移；必须保存过程最优检查点 |
| 80 维 sin/cos 训练 | **未形成对照数据** | 接口已交付，但训练档案全为 68 维；不能声称 80 维更优 |

---

## 3. Results and Discussions

### 3.1 通关结果

`docs/success_models.csv` 记录七份经 Windows DLL 验证的通关检查点（Seed 1–7）。通关距离约 100.2–101.1 m，仿真用时约 70.3–117.9 s。演示优先 Seed 4（约 70.30 s）或 Seed 6（约 70.43 s），可用浏览器上传 `replays/seed*_success.bin` 播放。

重要事实：这七个运行在**训练预算末尾**的贪心评估均未通关，末尾距离显著低于 100 m。因此交付物是过程最优 `best_model.pt`，不是最终一步权重。图 `output/analysis/fig_success_vs_budget_end.png` 对比了通关用时与末尾距离；`fig_success_learning_curves.png` 给出对应评估曲线。

### 3.2 固定对照：奖励与算法

**早期 100k（Seed 1–3）**：`baseline68` 与 `improved68` 缺少贪心评估表，分析使用训练回合最大距离。两者均值都在约 22–23 m，差距很小，说明短预算下尚未拉开可通关差距（见 `fig_early_reward_100k.png`）。

**V3 原型（100k，AR=8，Seed 1–3）**：按运行名区分的原型在最优评估距离上互有高低，但均远未通关；该阶段用于筛选塑形方向（`fig_v3_reward_prototypes_100k.png`）。需注意早期配置常把 `reward_mode` 写成 `improved`，不能只看该字段。

**V4 网格（最主要的公平对照）**：在 Seed 1–3、Action Repeat=8 下比较 Vanilla/Double DQN 与 baseline/`v3a_f10`，并按 500k/1M/2M 分层。归档显示，2M 预算时 Vanilla + `v3a_f10` 的均值最优距离约 67.1 m，高于同预算 baseline 组合；同设置下 Double DQN + `v3a_f10` 约 57.3 m。该层仍未出现通关，说明还需要更长预算或后续超参组合。图表：`fig_v4_algo_reward_best_distance.png`、`fig_v4_vanilla_v3af10_2m_curves.png`、`fig_seed2_2m_algo_reward_curves.png`。

### 3.3 超参与多种子

V7 将 ε 提前在 250k 或 500k 帧降到 0.05；V10/V11 比较经验池 25k/50k/100k。V11 在 1.5M、replay=100k、Seed 3 上首次留下归档通关（约 1.39M 帧检查点）。V14 将近似成功配置扩展到 Seed 1/2/4/5/6/7、2M 帧：其中 Seed 2/5/7 在预算内通关，Seed 1/4/6 需 V15/V16 续训后通关（见 `fig_v14_multiseed.png`、`table_hyperparam_sweeps.csv`）。


### 3.4 归档数值摘要（由分析脚本重生成）

下列表格与 `output/analysis/` 中 CSV 一致，便于报告正文直接引用。

**表 A. V4 算法 × 奖励 × 预算（Seed 1-3，最优评估距离均值±标准差）**

| budget_frames | reward_mode | algo | n | mean_best_distance | std_best_distance | mean_final_distance | any_best_success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 500000 | baseline | Vanilla DQN | 3 | 39.2 | 10.133 | 20.867 | False |
| 500000 | baseline | Double DQN | 3 | 37.067 | 4.4 | 23.767 | False |
| 500000 | v3a_f10 | Vanilla DQN | 3 | 42.1 | 9.873 | 19.8 | False |
| 500000 | v3a_f10 | Double DQN | 3 | 44.033 | 9.704 | 28.0 | False |
| 1000000 | v3a_f10 | Vanilla DQN | 3 | 55.133 | 9.985 | 32.2 | False |
| 1000000 | v3a_f10 | Double DQN | 3 | 53.733 | 7.032 | 16.3 | False |
| 2000000 | baseline | Vanilla DQN | 3 | 55.033 | 1.193 | 27.2 | False |
| 2000000 | baseline | Double DQN | 3 | 53.1 | 5.631 | 21.467 | False |
| 2000000 | v3a_f10 | Vanilla DQN | 3 | 67.067 | 6.7 | 27.3 | False |
| 2000000 | v3a_f10 | Double DQN | 3 | 57.3 | 11.094 | 15.1 | False |

**表 B. V14 固定配置多种子（2M，`v3a_f10`）**

| seed | budget_frames | best_distance | best_success | best_environment_steps | final_distance | final_success |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2000000 | 94.80000305175781 | False | 1770000 | 16.100000381469727 | False |
| 2 | 2000000 | 100.19999694824219 | True | 960000 | 15.5 | False |
| 4 | 2000000 | 96.5999984741211 | False | 1520000 | 17.799999237060547 | False |
| 5 | 2000000 | 100.80000305175781 | True | 1940000 | 55.70000076293945 | False |
| 6 | 2000000 | 99.80000305175781 | False | 1890000 | 33.599998474121094 | False |
| 7 | 2000000 | 100.19999694824219 | True | 1990000 | 13.5 | False |

**表 C. 七份通关检查点**

| seed | budget_frames | best_training_frame | distance_m | sim_time_s | budget_end_success | budget_end_distance_m |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2500000 | 2050000 | 100.30000305175781 | 74.13333129882812 | False | 55.0 |
| 2 | 2000000 | 960000 | 100.19999694824219 | 117.86666870117188 | False | 15.5 |
| 3 | 1500000 | 1390000 | 100.5999984741211 | 86.4000015258789 | False | 68.69999694824219 |
| 4 | 3000000 | 2910000 | 100.5 | 70.30000305175781 | False | 23.200000762939453 |
| 5 | 2000000 | 1940000 | 100.80000305175781 | 76.5 | False | 55.70000076293945 |
| 6 | 2500000 | 2230000 | 101.0999984741211 | 70.43333435058594 | False | 21.200000762939453 |
| 7 | 2000000 | 1990000 | 100.19999694824219 | 83.63333129882812 | False | 13.5 |

**表 D. 超参扫描摘要（节选）**

| experiment_version | factor | level | budget_frames | n | mean_best_distance | std_best_distance | n_best_success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V5 | learning_rate_schedule | lrdecay030 | 1000000 | 3 | 50.767 | 4.771 | 0 |
| V5 | learning_rate_schedule | lrdecay100 | 1000000 | 3 | 49.333 | 12.851 | 0 |
| V6 | epsilon_end | 0.005 | 1000000 | 3 | 50.233 | 6.414 | 0 |
| V6 | epsilon_end | 0.020 | 1000000 | 3 | 55.033 | 7.805 | 0 |
| V7 | epsilon_decay_end | 250000 | 1000000 | 3 | 75.867 | 3.215 | 0 |
| V7 | epsilon_decay_end | 500000 | 1000000 | 3 | 76.7 | 9.853 | 0 |
| V9 | target_interval | 1000 | 1000000 | 3 | 63.167 | 9.938 | 0 |
| V9 | target_interval | 2000 | 1000000 | 3 | 68.133 | 6.726 | 0 |
| V10 | replay_capacity | 100000 | 1000000 | 3 | 77.467 | 8.979 | 0 |
| V10 | replay_capacity | 25000 | 1000000 | 3 | 69.367 | 3.113 | 0 |
| V11 | replay_capacity | 100000 | 1500000 | 3 | 93.8 | 7.79 | 1 |
| V11 | replay_capacity | 50000 | 1500000 | 3 | 83.267 | 14.361 | 0 |

### 3.5 数据缺口

1. **没有** 68 vs 80 的匹配训练对照；  
2. **没有** 本组 PPO 实测；  
3. V4 的 1M 层缺少 baseline 因子，不能把该层解读为完整 2×2；  
4. 本报告中的曲线由 Mac 离线重绘，**未**在 Mac 重新训练。

---

## 4. Conclusion

本组在课堂 DQN 框架下，完成了跑步游戏的接口、奖励、训练、分析与回放交付链路。关键经验是：连续位移塑形（`v3a_f10`）、足够长的固定预算、经验池与 ε 日程，以及**按评估保存最优检查点**，共同支撑了 Seed 1–7 的通关模型；同时，预算末尾退化说明持续更新可能破坏已学步态。80 维编码仍待在同一协议下补齐训练对照。后续若扩展，应优先补 80 维匹配实验与更系统的失败案例统计（5 号 Demo/PPT）。

---

## References

[1] V. Mnih et al., “Human-level control through deep reinforcement learning,” *Nature*, vol. 518, pp. 529–533, 2015.  
[2] H. van Hasselt, A. Guez, and D. Silver, “Deep Reinforcement Learning with Double Q-learning,” in *Proc. AAAI*, 2016.  
[3] R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.  
[4] LYiHub, “QWOP_rl_training_public,” GitHub repository, commit a8b29747c03e297f115975f60b8ba11157a1634f.  
[5] MUST BSAI402EX1-6D3A1E course materials: Final Project development/testing guide and submission guide (semester 2609).  
[6] Project artifacts: `docs/INTERFACE.md`, `docs/REWARD.md`, `docs/EXPERIMENTS.md`, `docs/DELIVERY.md`, `docs/success_models.csv`.

---

## APPENDIX A — Team Contributions

下列比例由报告整合时按仓库交付物归纳，**不是** “equally distributed”。最终百分比须经全体组员确认后用于正式提交封面。

| 编号 | 实际完成内容 | 建议贡献占比 |
| --- | --- | --- |
| 1 号 | `game_connection.py` / `environment.py` / `state_encoder.py`、68/80 字段表、接口检查与交接文档 | 22% |
| 2 号 | `train_dqn.py`（Q 网络、回放、目标网络、探索、训练/续训/检查点） | 24% |
| 3 号 | `reward.py`、奖励公式与验证说明 `docs/REWARD.md` | 18% |
| 4 号 | 实验协议、`analyze_experiments.py`、`output/analysis/` 图表、本整合报告 | 18% |
| 5 号 | `export_replay.py`、通关回放、`success_models` 验证流程与 Demo/PPT 整合 | 18% |

4 号不把 1–3、5 号的核心模块算作本人实现；本报告只负责协议、分析复现与文字整合。

---

## APPENDIX B — Comments on this course

**优点**：Final Project 把环境管理（uv）、相对路径、固定种子与 `output/` 规范写清楚，有利于小组协作与复现；Week 8 / Lab 3 的 DQN 内容可以直接迁移到有物理后端的任务。

**不足与建议**：提交指南中 data 大小出现 40 MB 与 50 MB 两种口径，建议统一；若鼓励使用外部物理 DLL，希望提供官方的跨平台说明或明确“训练仅 Windows、演示可用回放”的验收路径，减少小组在环境问题上的重复消耗。增加一次中期对照表检查（预算/种子是否对齐），可提高报告中的实验质量。

---


## 主要结果图

![V4 algo x reward](../output/analysis/fig_v4_algo_reward_best_distance.png)

![Success learning curves](../output/analysis/fig_success_learning_curves.png)

![Success vs budget end](../output/analysis/fig_success_vs_budget_end.png)

![V14 multiseed](../output/analysis/fig_v14_multiseed.png)

![Hyperparameter sweeps](../output/analysis/fig_hyperparam_sweeps.png)

![Seed2 curves](../output/analysis/fig_seed2_2m_algo_reward_curves.png)

## 附图索引（均由分析脚本生成）

1. `output/analysis/fig_early_reward_100k.png`  
2. `output/analysis/fig_v3_reward_prototypes_100k.png`  
3. `output/analysis/fig_v4_algo_reward_best_distance.png`  
4. `output/analysis/fig_v4_vanilla_v3af10_2m_curves.png`  
5. `output/analysis/fig_seed2_2m_algo_reward_curves.png`  
6. `output/analysis/fig_hyperparam_sweeps.png`  
7. `output/analysis/fig_v14_multiseed.png`  
8. `output/analysis/fig_success_learning_curves.png`  
9. `output/analysis/fig_success_vs_budget_end.png`  

重新生成：在 `final-project/` 执行 `python3 analyze_experiments.py`。
