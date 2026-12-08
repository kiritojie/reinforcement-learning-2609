# 跑步强化学习：共用接口与 68/80 维状态对照

更新于 2026-12-08。小组项目包括游戏接口、68/80 维状态编码、DQN 训练及奖励函数。本页记录训练和成功模型验证的入口。

## 80维补充结果

已补充80维实验：原通关模型为101.3米、74.77秒；热启动优化后为100.3米、70.27秒，均已通过模型重载和本地游戏回放核验。只有两个种子从零训练，Seed 3属于热启动优化；不据此宣称80维普遍更好。

[结果、模型、回放和原始记录](docs/STATE80_RESULTS.md)。快速检查：`uv run --locked python train_dqn.py check-model models/dqn80_seed3_speed.pt`。

## 运行

Windows x64、Python 3.12.4，uv 管理 `.venv`，依赖由 uv.lock 固定。首次同步需联网。

```powershell
uv sync --locked
uv run --locked python main.py check --state-dim 68
uv run --locked python main.py check --state-dim 80
uv run --locked python main.py random --state-dim 68 --episodes 3 --seed 0 --run-name demo68
uv run --locked python main.py random --state-dim 80 --episodes 3 --seed 0 --run-name demo80
```

也可 `.\Start.cmd check --state-dim 80`。PyCharm 选本项目 `.venv/Scripts/python.exe`，右键运行 main.py 默认检查 68 维。详见 [操作说明](PyCharm操作说明.txt)。每次用新 run-name，不覆盖数据。

## 一套接口，两种编码

| 部分 | 内容 |
| --- | --- |
| game_connection.py | 直接连接游戏 DLL，返回有名称的原始字段 |
| state_encoder.py | 68 维基线与 80 维 sin/cos 对照及选择函数 |
| environment.py | 共用 reset/step、结束、截断和奖励接入 |
| reward.py | 提供六种奖励及选择函数 |
| train_dqn.py | 训练 DQN，保存检查点并验证已保存模型 |
| export_replay.py | 导出成功模型的原生动作回放，并用本地 DLL 验证回放 |
| project_setup.py | 校验完整原始档案，仅准备游戏 DLL 和许可 |
| check_environment.py | 依赖计算、所选编码和全部 16 个动作检查 |
| random_actions.py | 随机接口检查及记录，不是模型评估 |
| main.py | setup/check/random 单一入口 |

默认 68 维。80 维只把 12 个角度换成 sin/cos，其他字段和任务信息相同，均为 float32。动作仍为 16 个按键组合，奖励基于原始数据，两种模式不用两套环境。
这是候选表示对照，不预先声称 80 维更好。sin/cos 不保留累计旋转圈数。

详见 [环境接口](docs/INTERFACE.md)、[状态说明](68与80维状态说明.txt)、[68 维字段表](docs/observations_68.csv)、[80 维字段表](docs/observations_80.csv)、[完整交接](接口交接.txt)。

2 号共用一份 Q 网络定义，但要分别训练与保存两个输入长度的模型；3 号写奖励，4 号组织实验分析，5 号评估和 Demo。检查点须保存并核对编码与维数，不能静默默认 68。1 号不代写这些模块。
奖励未接入时 reward=None，不能开始模型训练；调用 check_training_ready() 会明确拒绝。

## 奖励函数（Reward Function）

- Baseline Reward（基线奖励）：根据游戏分数变化计算，失败时扣分，成功时加分。
- Improved Reward（改进奖励）：结合连续水平位移、姿态变化和仿真时间惩罚，并在失败或成功时施加相应的终止惩罚或奖励。
- V3-A-F10（`v3a_f10`）使用 5 倍连续位移、每仿真秒 0.01 的时间惩罚、10 分失败惩罚与 10 分成功奖励。通关模型使用此模式。
- `gait_v2`、`gait_v3` 与 `no_posture` 可用于对照实验。

六种奖励均基于原始游戏数据，兼容 68/80 维状态编码。将选中的奖励函数传给 `RunningEnv` 的 `reward_fn` 参数，或在训练命令中使用 `--reward`。

```python
from reward import get_reward_function

baseline_reward_fn = get_reward_function("baseline")
improved_reward_fn = get_reward_function("improved")
```

此前的基线与改进奖励检查通过了 15 项单元测试。离线验证覆盖 10 局随机动作采样的 1,276 次状态转移。Windows 联调覆盖两种状态编码与两种奖励的四种组合，共 12 局、1,916 次状态转移，均通过。相同奖励在两种编码下结果一致，在线与离线计算在记录精度内一致。

详见[奖励函数说明](docs/REWARD.md)中的公式、参数与完整接入示例。

## DQN 训练与模型验证

68维交付的七份 `best_model.pt` 均在 Windows DLL 上验证通关，对应的七个 `.bin` 也已通过本地复播。训练预算结束时，七个实验的最终评估均未通关。演示首选 Seed 4 或 Seed 6，Mac 和 Windows 均可通过浏览器播放。

[复现、模型下载与播放](docs/DELIVERY.md) · [实验分析协议](docs/ANALYSIS_PROTOCOL.md) · [整合报告](docs/REPORT.md)

### 实验分析（离线，无需 DLL）

在 `final-project/` 用已有 CSV/JSON 重绘对照表与学习曲线：

```bash
python3 analyze_experiments.py
```

产出写入 `output/analysis/`。本命令不训练、不连接游戏。Mac 需已安装 numpy 与 matplotlib；Windows 训练机可用 `uv add matplotlib` 后 `uv run python analyze_experiments.py`（禁止 `pip install` 安装项目依赖）。

[模型和校验值](docs/success_models.csv) · [V1–V16 实验档案](docs/EXPERIMENTS.md)

从 `final-project` 运行以下 PowerShell 命令。正式训练使用新的 `--run-name`，原实验可直接用 `check-model` 复播。

```powershell
uv run --locked python train_dqn.py train --state-dim 68 --reward v3a_f10 --seed 3 `
  --total-steps 1500000 --eval-every 10000 --action-repeat 8 --n-step 1 `
  --gamma 0.99 --learning-rate 0.0003 --epsilon-decay-end 500000 `
  --replay-capacity 100000 --run-name dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3_repro

uv run --locked python train_dqn.py check-model output/dqn/dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3/best_model.pt
```

成功配置为 Vanilla DQN，隐藏层为 `128, 128`，批大小 64，预热 1,000 帧，每 4 帧更新一次在线网络，每 500 帧同步目标网络，梯度裁剪关闭。`--total-steps`、`--epsilon-decay-end`、`--eval-every` 均以物理帧计，`--replay-capacity` 以动作决策计。省略两个新参数时，epsilon 在训练末尾达到 `0.05`，经验池容量为 `50000`。epsilon 在预热后线性衰减，到达指定帧后维持 `0.05`，每次选动作时取当前值。

运行时每 10,000 帧、每次评估和训练结束时输出一行进度，包含 `run`、`step`、`progress`（百分比）、`epsilon`、`distance`、`best`、`success`。评估行的距离和结果来自贪心评估，其余行来自当前训练帧。启用评估时，`best` 是按成功优先、再按距离所选检查点的距离，首次评估前为 `null`。关闭评估时，`best` 使用已完成训练回合和当前帧的最高距离。

原实验的 [配置](output/dqn/dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3/config.json)、[成功模型](output/dqn/dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3/best_model.pt) 和 [原始记录目录](output/dqn/dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3/) 保存在同一路径下。`best_model.pt` 对应 1,390,000 训练帧的检查点，复播为 100.6 米、86.4 仿真秒、2,592 物理帧、324 次动作决策，`success=True`。模型 SHA-256 为 `f445bf3f6f227ff436aeada0fd6ac210db76964e6d87dcc6a25110fd5878b5b8`。

### Warm Start 与断点续训

| 方式 | 接续内容 | 帧数口径 |
| --- | --- | --- |
| `train --init-checkpoint <路径>` | 加载在线网络权重，目标网络从在线网络复制，重新初始化 Adam、经验池和随机数生成器。旧检查点的 `model`、`config`、`environment_steps` 支持这种方式。 | `--total-steps` 是本次新训练的帧数，从 0 开始计数。 |
| `resume <路径>` | 恢复在线和目标网络、Adam、经验池和写入计数、Python 与 PyTorch 随机状态、训练计数、当前回合及未完成的动作与 N-step 转移。 | `--total-steps` 是累计帧数，可沿用原预算或延长预算。已完成原预算时必须传入更大的值。 |

新生成的 `model.pt` 和 `best_model.pt` 保存完整训练状态。`--checkpoint-every N` 还会每隔 N 个物理帧原子更新一次 `resume_model.pt`，便于接续中断的运行。每次 Warm Start 或 `resume` 都必须指定新的 `--run-name`。续训按累计帧数执行原有优化、评估和 epsilon 调度，指标文件和最佳模型评选从新目录开始记录。

游戏 DLL 提供重置和逐帧推进。回合内续训时，训练器通过重放当前回合的动作重建进度，核对原始帧后再继续。回合边界直接重置到下一局。原始帧不匹配时续训会报错。这个核对适用于同一游戏版本，DLL 内部状态没有独立的快照可供逐字段验证。自然跑完预算后保存的最终检查点保留了预算末尾对未完成动作和 N-step 转移的收尾处理，延长预算会从该处理后的状态继续。

以下示例同时将初始和最终 epsilon 设为 `0.05`。预热仍收集 1,000 个物理帧，达到更新条件后开始优化。

```powershell
uv run --locked python train_dqn.py train --state-dim 68 --reward v3a_f10 --seed 3 `
  --action-repeat 8 --replay-capacity 100000 --initial-epsilon 0.05 --total-steps 500000 `
  --init-checkpoint output/dqn/dqn_v11_replay100k_early500k_v3af10_ar8_1500k_seed3/best_model.pt `
  --eval-every 10000 --checkpoint-every 50000 --run-name warm_seed3_500k

uv run --locked python train_dqn.py resume output/dqn/warm_seed3_500k/resume_model.pt `
  --total-steps 600000 --run-name warm_seed3_500k_resume
```

在 PowerShell 中运行 [warm_start_500k.ps1](warm_start_500k.ps1) 可为 Seed 1、2、4、5、6、7 并行启动六个 V13 进程，每个进程额外训练 500,000 物理帧，使用独立的输出目录和日志。脚本从本地 68 维、`v3a_f10`、动作重复 8 的可用最佳检查点中按成功优先、再按距离选定来源，同分时选用训练预算更大的实验。Seed 4 选用评估达到 78.0 米的 1M 实验。

V13 统一使用学习率 `0.0001`、经验池容量 `100000` 和恒定 `epsilon=0.05`。`--warmup-steps 50000` 让前 50,000 帧使用已加载的模型按 epsilon-greedy 收集经验。每 4 帧更新的节奏从第 50,004 帧开始允许梯度更新。`--eval-initial` 在第 0 帧评估源模型并纳入最佳模型选择，之后每 10,000 帧评估一次。每 100,000 帧刷新完整的 `resume_model.pt`，最后一个周期包含第 500,000 帧。其余训练配置沿用原设置。

```powershell
.\warm_start_500k.ps1
```

这段脚本需要本地保存的六个 V13 源权重，路径与校验值见 [Release 文件清单](docs/release_checkpoints.csv)。如需在定期贪心评估通关后自动结束，可使用 `--stop-on-success`。参数默认关闭，示例见 [自动停止](docs/DELIVERY.md#自动停止)。

## 来源与进度

游戏、物理引擎和 ABI 来自 LYiHub，固定版本 a8b29747c03e297f115975f60b8ba11157a1634f；68 维布局和缩放参考公开 classic 环境，采用本地实现，不导入原状态打包函数。sin/cos 是已有数学表示，不称为团队发明。
完整原始档案及许可保留在 references/qwop，原项目源码只作参考；正式流程不导入其 Python 包装、PPO、网络、奖励或回放导出。

[验收记录](docs/VALIDATION.md)保留早期的真实游戏接口检查与人工边界案例。当前可使用上面的命令检查已交付的成功模型。
仓库同步由负责人确认后进行；日常开发不自动提交。本版按负责人要求发布。

