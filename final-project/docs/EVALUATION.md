# 5 号分工交付：模型评估、指标统计、失败分析与回放验证

> 2026-12-08补充：本文保留原68维档案的分析范围。新增80维从零训练、续训和热启动优化结果见 [80维补充实验](STATE80_RESULTS.md)，不与旧固定预算对照混用。


本文档汇总 **5 号（评估演示）** 的评估脚本、逐局数据、失败分析与复现方法，所有实验数值均来自本地 Windows 物理 DLL 实测（`evaluate_models.py`）与仓库 176 组归档日志离线分析（`analyze_failures.py`）。

---

## 1. 环境约定与复现命令

- **确定性重置声明**：`RunningEnv` 物理初始状态不随机化（`physics_reset_randomized=False`），因此单模型在贪心模式（$\varepsilon=0$）下的结果是完全确定性的；统计方差主要来源于不同训练随机种子（Seed 1–7）或评估阶段显式注入的动作扰动。
- **元数据严格校验**：评估脚本加载检查点时按 `接口交接.txt` 要求严格核对 `state_dim`、`state_encoding`、`action_dim`、`hidden_sizes`、`reward_mode`、`time_limit` 及线性层张量形状，**不**静默默认 68 维。
- **运行命令**（在 `final-project/` 目录下执行）：

```powershell
# 使用项目 uv 环境（Windows 交付机）
uv run --locked python evaluate_models.py
uv run --locked python analyze_failures.py

# 或使用已安装 numpy / torch / matplotlib 的 Python 3.12 环境
python evaluate_models.py
python analyze_failures.py
```

---

## 2. 通关模型复核与综合评估（Seed 1–7）

`evaluate_models.py` 对 `docs/success_models.csv` 中全部 7 份交付模型完成三项核验：
1. **文件完整性**：7 份模型文件 SHA-256 与 `delivery_sha256` 全部一致；
2. **原生回放一致**：7 份 `replays/seed*_success.bin` 均通过 `export_replay.verify_replay` 的 CRC-32 与本地 DLL 复播验证；
3. **补全 7 种子逐帧与分段档案**：在验证原有 Seed 2、3、5、7 记录完全一致后，补齐缺失的 Seed 1、4、6，`replays/frame_trace.csv` 与 `replays/splits_10m.csv` 现已覆盖全部 7 个通关种子。

### 2.1 七份通关检查点指标总表（贪心评估，`action_repeat=8`，`v3a_f10`）

| Seed | 最佳帧 / 总预算 | 距离 (m) | 用时 (s) | 物理帧 / 决策数 | 平均速度 (m/s) | 最快 10m 分段 | 最慢 10m 分段 | 回报 (`v3a_f10`) | 动作熵 (bits) | 使用动作数 | 预算末尾距离 (m) | $\varepsilon=0.01$ 通关率 |
| ---: | --- | ---: | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.05M / 2.50M | 100.30 | 74.13 | 2224 / 278 | 1.353 | 20–30m (1.685 m/s) | 0–10m (0.855 m/s) | 507.87 | 3.127 | 13 | 55.0 (`failed`) | 10% |
| 2 | 0.96M / 2.00M | 100.20 | 117.87 | 3536 / 442 | 0.850 | 20–30m (1.523 m/s) | 90–100m (0.389 m/s) | 504.69 | 3.119 | 15 | 15.5 (`failed`) | 0% |
| 3 | 1.39M / 1.50M | 100.60 | 86.40 | 2592 / 324 | 1.164 | 10–20m (1.775 m/s) | 90–100m (0.607 m/s) | 511.97 | 3.276 | 14 | 68.7 (`failed`) | 10% |
| **4** | **2.91M / 3.00M** | **100.50** | **70.30** | **2109 / 264** | **1.430** | 80–90m (1.765 m/s) | 0–10m (1.154 m/s) | 508.94 | 3.208 | 15 | 23.2 (`failed`) | 0% |
| 5 | 1.94M / 2.00M | 100.80 | 76.50 | 2295 / 287 | 1.318 | 30–40m (1.622 m/s) | 90–100m (1.056 m/s) | 508.65 | 3.370 | 14 | 55.7 (`failed`) | 0% |
| **6** | **2.23M / 2.50M** | **101.10** | **70.43** | **2113 / 265** | **1.435** | 40–50m (1.714 m/s) | 50–60m (1.068 m/s) | 510.51 | 3.517 | 16 | 21.2 (`failed`) | 20% |
| 7 | 1.99M / 2.00M | 100.20 | 83.63 | 2509 / 314 | 1.198 | 20–30m (1.442 m/s) | 90–100m (0.698 m/s) | 507.52 | 3.364 | 16 | 13.5 (`failed`) | 20% |

- **Demo 推荐**：**Seed 4**（70.30 秒，起跑最快且后程 80–90m 达 1.765 m/s）与 **Seed 6**（70.43 秒，101.10 米距离最长，全程平均速度 1.435 m/s 最高）。
- **动作空间偏好**：所有 7 个通关模型均集中使用对角/混合按键组合（如 `14:WOP`、`11:QWP`、`6:WO`、`9:QP`、`10:WP` 及单键 `2:W`），对应双腿交替跨步与重心前倾控制，而非随机乱按；动作分布热力图见 [fig_eval_action_distribution.png](../output/evaluation/fig_eval_action_distribution.png)，10 米分段速度剖面见 [fig_eval_speed_splits_all7.png](../output/evaluation/fig_eval_speed_splits_all7.png)。

### 2.2 与随机策略、早期模型、退化模型及噪声扰动基线对比

| 策略组 | 局数 | 通关率 | 摔倒率 (`failed`) | 超时率 (`timeout`) | 平均距离 ± 标准差 (m) | 平均用时 (s) | 平均回报 (`v3a_f10`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 随机策略 (`random_ar1`) | 20 | 0.00% | 75.00% | 25.00% | 5.76 ± 8.21 | 31.97 | 18.56 |
| 随机策略 (`random_ar8`) | 20 | 0.00% | 100.00% | 0.00% | 0.55 ± 0.82 | 5.05 | -8.71 |
| 早期冒烟模型 (`smoke68_seed1`, `baseline`) | 1 | 0.00% | 0.00% | 100.00% | 21.20 | 120.00 | 20.90 |
| **通关交付模型 (`winning_greedy_all7`)** | **7** | **100.00%** | **0.00%** | **0.00%** | **100.53 ± 0.34** | **82.75** | **508.59** |
| 交付模型扰动 ($\varepsilon=0.01$, 每模型 10 局) | 70 | 8.57% | 91.43% | 0.00% | 55.45 ± 28.97 | 43.15 | 266.56 |
| 交付模型扰动 ($\varepsilon=0.02$, 每模型 10 局) | 70 | 4.29% | 95.71% | 0.00% | 43.33 ± 30.03 | 34.06 | 205.34 |
| 交付模型扰动 ($\varepsilon=0.05$, 每模型 10 局) | 70 | 1.43% | 98.57% | 0.00% | 24.40 ± 20.53 | 20.21 | 110.15 |
| 归档预算末尾模型 (`archived_budget_end_all7`) | 7 | 0.00% | 100.00% | 0.00% | 36.11 ± 22.83 | — | — |

完整逐局数据已按 `docs/DATA_CONTRACT.md` 约定保存至 `output/evaluation/evaluation_episodes.json` 与 `output/evaluation/evaluation_episodes.csv`（含 68 维主档案 258 局 + 80 维补充评估 62 局，共 320 局实测记录）。

### 2.3 80 维（`classic80_sincos_v1`）补充模型独立评估与 68-d vs 80-d 对比

为补齐 [STATE80_RESULTS.md](STATE80_RESULTS.md) 中尚未开展的独立抗扰动评估，`evaluate_models.py` 在不改动原 68 维 7 种子主统计口径的前提下，对两份交付的 80 维模型完成了贪心复播、`export_replay.verify_replay` 回放校验与 $\varepsilon\in\{0.01, 0.02, 0.05\}$ 噪声压测（每模型每档 10 局，共 62 局，详见 `output/evaluation/state80_model_summary.csv`、`state80_vs_state68_comparison.csv` 与 [fig_eval_68d_vs_80d_comparison.png](../output/evaluation/fig_eval_68d_vs_80d_comparison.png)）：

| 模型 / 编码组 | 距离 (m) | 用时 (s) | 平均速度 (m/s) | 回报 (`v3a_f10`) | 回放校验 | $\varepsilon=0.01$ 通关率 / 均距 | $\varepsilon=0.05$ 通关率 / 均距 |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `dqn80_seed1_success` (80-d 续训) | **101.30** | 74.77 | 1.355 | 512.56 | 通过 | 0.0% / 37.93 m | 0.0% / 15.96 m |
| `dqn80_seed3_speed` (80-d 热启动优化) | 100.30 | **70.27** | 1.427 | 507.98 | 通过 | **20.0%** / 59.81 m | 0.0% / 18.22 m |
| **80-d 交付汇总（2 模型）** | **100.80** | **72.52**（最快 70.27） | 1.391 | 510.27 | 2/2 | **10.0%** / 48.87 m | 0.0% / 17.09 m |
| **68-d 交付汇总（7 种子）** | **100.53** | **82.75**（最快 70.30） | 1.249 | 508.59 | 7/7 | **8.57%** / 55.45 m | **1.43%** / 24.40 m |

- **68-d vs 80-d 客观结论**：在同预算 2M 从零训练对照（`output/state80/comparison_2m.csv`）中，Seed 1 上 80-d 略高（`96.2m vs 94.8m`，均未通关），Seed 2 上 68-d 通关而 80-d 超时（`100.2m vs 94.2m`）；两份 80-d 交付模型在贪心模式下均收敛到与 68-d 相同的 5 个核心步态掩码（`14:WOP / 11:QWP / 6:WO / 9:QP / 2:W`），且在 $\varepsilon=0.01$ 轻微噪声下通关率同样骤降至 **10.0%**（68-d 为 **8.57%**）。因此 80 维 `sin/cos` 编码在当前课堂 DQN 下可取得相近最优表现（热启动最快 `70.27s`），但不构成对 68 维的普遍优势。

---

## 3. 失败分析与退化机制

### 3.1 全量 176 组归档实验的失败模式分布

`analyze_failures.py` 统计了仓库中全部 **11,720 次归档贪心评估** 与 **433,888 局归档训练回合**（详见 `output/failure_analysis/failure_eval_modes_summary.csv` 与 `failure_train_modes_summary.csv`）：

- **归档贪心评估（n = 11,720）**：
  - `short_range_fall`（5–25m 摔倒）：**49.86%**（5,844 次，主瓶颈区间，说明多数中间阶段策略只能走出数步但未能维持长程周期步态）；
  - `early_start_fall`（<5m 起跑跌倒）：**18.30%**（2,145 次）；
  - `mid_course_fall`（25–50m 摔倒）：**16.89%**（1,979 次）；
  - `timeout`（120 秒未完赛）：**8.19%**（960 次，平均距离仅 13.14 m，多为保守低速磨蹭/原地保持平衡）；
  - `hurdle_zone_fall`（50–60m 跨栏区跌倒）：**3.41%**（400 次）；
  - `late_course_fall`（60–95m 跌倒）：**3.08%**（361 次）；
  - `finish_zone_fall`（≥95m 跌倒，含未起跳落地）：**0.16%**（19 次）；
  - `success`（通关）：**0.10%**（12 次，集中在 V11、V14、V15、V16）。
- **奖励机制差异**（见 `output/failure_analysis/failure_by_reward_and_stage.csv` 与 [fig_failure_modes_by_reward.png](../output/failure_analysis/fig_failure_modes_by_reward.png)）：
  - `baseline`（2,000 次评估）：0% 通关，15.10% 超时，76.70% 在 25m 内摔倒（均值 10.49m，最高 59.6m）；
  - `v3a_f10`（9,266 次评估）：超时率降至 6.14%，评估均距提升至 20.73m（p90 达 47.80m，最高 101.1m），且全部 12 次通关均来自该奖励方案。

### 3.2 通关后的灾难性遗忘统计（Seed 1–7 拼接评估）

在 V11/V14–V16 拼接时间线中（`output/failure_analysis/degradation_seed1_to_7.csv` 与 [fig_policy_degradation_timeline.png](../output/failure_analysis/fig_policy_degradation_timeline.png)），**7 个成功种子自首次通关起，后续继续训练的评估通关率普遍偏低，且无一例外在预算末尾退化失败**：

| Seed | 首次通关帧 | 评估总次数 | 通关次数 | 首次通关起后继通关率 | 峰值后最大跌落 (m) | 预算末尾帧 / 距离 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 2,050,000 | 250 | 2 | 4.35% (2/46) | 93.0 | 2.50M / 55.0m (`failed`) |
| 2 | 960,000 | 200 | 1 | 0.95% (1/105) | 100.0 | 2.00M / 15.5m (`failed`) |
| 3 | 1,390,000 | 150 | 1 | 8.33% (1/12) | 89.4 | 1.50M / 68.7m (`failed`) |
| 4 | 2,910,000 | 300 | 1 | 10.00% (1/10) | 88.8 | 3.00M / 23.2m (`failed`) |
| 5 | 1,940,000 | 200 | 1 | 14.29% (1/7) | 87.7 | 2.00M / 55.7m (`failed`) |
| 6 | 2,010,000 | 250 | 3 | 6.00% (3/50) | 95.4 | 2.50M / 21.2m (`failed`) |
| 7 | 1,990,000 | 200 | 1 | 50.00% (1/2) | 86.7 | 2.00M / 13.5m (`failed`) |

原因分析：在固定 $\varepsilon=0.05$ 探索与单线程连续训练下，少数高质量通关轨迹样本容易在后续经验回放与梯度更新中被高频率的早期失败/局部步态样本覆盖，导致 Q 值对关键姿态转换动作的估计漂移。这直接证明了训练中必须按 `success_then_distance` 规则保存 `best_model.pt`（或启用 `--stop-on-success`）。

### 3.3 动作噪声敏感性与典型失败案例

- **轻微噪声敏感性**（[fig_eval_robustness_perturbation.png](../output/evaluation/fig_eval_robustness_perturbation.png) 与 [fig_perturbation_failure_zones.png](../output/failure_analysis/fig_perturbation_failure_zones.png)）：在确定性物理环境中通过 Q 网络学会的是高度贴合单条步态流形的开环/弱闭环轨迹；仅注入 $\varepsilon=0.01$ 的按键扰动，整体通关率即从 100% 降至 **8.57%（6/70）**，后半程 60–95m 跌倒占 32.86%，中段 25–50m 占 25.71%。
- **典型可追溯失败案例**（摘自 `output/failure_analysis/typical_failure_cases.csv`）：

| 编号 | 失败类型 | 来源记录 | 距离 / 用时 | 根因诊断 |
| --- | --- | --- | --- | --- |
| `CASE_01` | 随机策略起跑失衡 | `random_ar8 (action_seed=0)` | 0.7m / 2.1s (`failed`) | 未学步态的随机按键迅速前后倾倒 |
| `CASE_02` | Baseline 稀疏奖励停滞 | `dqn_v4_vanilla_baseline_ar8_2m_seed1` @ 1.01M | 16.9m / 24.4s (`failed`) | 缺乏连续位移塑形，无法稳定维持长步态 |
| `CASE_03` | 120s 保守拖步超时 | `dqn_v4_baseline_nstep4_ar8_100k_seed3` @ 85k | 6.8m / 120.0s (`timeout`) | 低速保守姿态不摔倒但远低于完赛所需速度 |
| `CASE_04` | 50m 跨栏区绊倒 | `dqn_v4_vanilla_v3af10_ar8_2m_seed1` @ 1.63M | 54.1m / 70.3s (`failed`) | 未及时抬腿越栏或过栏后落地重心失稳 |
| `CASE_05` | 99.8m 终点起跳前跌倒 | `dqn_v14_..._seed6` @ 1.89M | 99.8m / 71.9s (`failed`) | 已近百米但未能有效起跳落入沙坑 |
| `CASE_06` | 通关后灾难性遗忘 | `dqn_v14_..._seed7` @ 2.00M | 13.5m (`failed`) | 1.99M 刚通关（100.2m），续训 1 万帧即退化 |
| `CASE_07` | 噪声扰动失稳 | `seed6_best` ($\varepsilon=0.05$, `action_seed=0`) | 33.7m / 23.9s (`failed`) | 仅 2 次随机按键偏离即中断节律导致摔倒 |

---

## 4. 产出文件索引与诚实边界

### 产出文件索引
- `evaluate_models.py`、`analyze_failures.py`、`docs/EVALUATION.md`
- `replays/frame_trace.csv`（补全 Seed 1–7 逐帧轨迹）、`replays/splits_10m.csv`（补全 Seed 1–7 分段数据）
- `output/evaluation/`：`evaluation_episodes.{csv,json}`、`model_summary.csv`、`policy_group_summary.csv`、`splits_10m_all7.csv`、`action_profile_all7.csv`、3 张评估图表
- `output/failure_analysis/`：`failure_eval_modes_summary.csv`、`failure_train_modes_summary.csv`、`failure_by_reward_and_stage.csv`、`degradation_seed1_to_7.csv`、`perturbation_failure_zones.csv`、`typical_failure_cases.csv`、4 张失败分析图表

### 诚实边界说明
1. 主实验 176 组归档训练全部使用 68 维编码（`classic68_v1`）；新增 80 维（`classic80_sincos_v1`）补充实验包含 2 个从零 2M 对照种子与 2 个续训/热启动通关模型，实测与 68 维表现相近且同样存在轻微噪声敏感性，不宣称 80 维普遍优于 68 维；
2. 未运行 PPO 对照，评估对象严格限定在小组自研课堂 DQN 框架内；
3. 游戏网页演示（`https://run.lyihub.com/`）需在浏览器中手动上传 `replays/seed4_success.bin` 或 `replays/seed6_success.bin` 播放，本离线脚本仅完成了本地 Windows DLL 复播与校验，未在网页端自动上传或提交排行榜。

