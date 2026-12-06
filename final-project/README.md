# 跑步强化学习：共用接口与 68/80 维状态对照

更新：2026-12-04。本机项目在 F:/强化学习。小组选 DQN；本版完成 1 号的游戏接入、状态编码、接入约定和基础验收，不实现队友的网络、训练、奖励或模型评估。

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
| reward.py | 提供基线奖励、改进奖励及选择函数 |
| project_setup.py | 校验完整原始档案，仅准备游戏 DLL 和许可 |
| check_environment.py | 依赖计算、所选编码和全部 16 个动作检查 |
| random_actions.py | 随机接口检查及记录，不是模型评估 |
| main.py | setup/check/random 单一入口 |

默认 68 维。80 维只把 12 个角度换成 sin/cos，其他字段和任务信息相同，均为 float32。动作仍为 16 个按键组合，奖励基于原始数据，两种模式不用两套环境。
这是候选表示对照，不预先声称 80 维更好。sin/cos 不保留累计旋转圈数。

详见 [状态说明](68与80维状态说明.txt)、[68 维字段表](docs/observations_68.csv)、[80 维字段表](docs/observations_80.csv)、[完整交接](接口交接.txt)。

2 号共用一份 Q 网络定义，但要分别训练与保存两个输入长度的模型；3 号写奖励，4 号组织实验分析，5 号评估和 Demo。检查点须保存并核对编码与维数，不能静默默认 68。1 号不代写这些模块。
奖励未接入时 reward=None，不能开始模型训练；调用 check_training_ready() 会明确拒绝。

## 奖励函数（Reward Function）

- Baseline Reward（基线奖励）：根据游戏分数变化计算，失败时扣分，成功时加分。
- Improved Reward（改进奖励）：结合连续水平位移、姿态变化和仿真时间惩罚，并在失败或成功时施加相应的终止惩罚或奖励。

两种奖励均基于原始游戏数据，兼容 68/80 维状态编码。将选中的奖励函数传给 `RunningEnv` 的 `reward_fn` 参数。

```python
from reward import get_reward_function

baseline_reward_fn = get_reward_function("baseline")
improved_reward_fn = get_reward_function("improved")
```

15 项单元测试全部通过。离线验证覆盖 10 局随机动作采样的 1,276 次状态转移。Windows 联调覆盖两种状态编码与两种奖励的四种组合，共 12 局、1,916 次状态转移，均通过。相同奖励在两种编码下结果一致，在线与离线计算在记录精度内一致。DQN 训练性能尚未验证。

详见[奖励函数说明](docs/REWARD.md)中的公式、参数与完整接入示例。

## 来源与进度

游戏、物理引擎和 ABI 来自 LYiHub，固定版本 a8b29747c03e297f115975f60b8ba11157a1634f；68 维布局和缩放参考公开 classic 环境，采用本地实现，不导入原状态打包函数。sin/cos 是已有数学表示，不称为团队发明。
完整原始档案及许可保留在 references/qwop，原项目源码只作参考；正式流程不导入其 Python 包装、PPO、网络、奖励或回放导出。

[验收记录](docs/VALIDATION.md)区分真实游戏检查与人工边界案例，不把它们称为模型成绩。pre、队友模块、模块到齐后的整体联调及另一台电脑验收仍待完成。
仓库同步由负责人确认后进行；日常开发不自动提交。本版按负责人要求发布。
