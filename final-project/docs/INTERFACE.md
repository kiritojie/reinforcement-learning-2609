# 共用接口与两种编码

详见 [完整交接](../接口交接.txt) 和 [状态说明](../68与80维状态说明.txt)。

## 游戏连接与回合接口

在 Windows x64 的项目环境中，`project_setup.prepare_game()` 校验固定的游戏档案并返回 `running_physics.dll` 的路径。`GameConnection` 通过 `ctypes` 管理独立的 `classic_100m` 实例。调用 `close()` 释放实例。

| 调用 | 行为 |
| --- | --- |
| `RunningEnv(dll_path, encode_state=..., reward_fn=...)` | 选择状态编码与奖励函数。默认时限为 120 个仿真秒，可设置 `max_steps`。 |
| `check_training_ready()` | 检查训练所需的状态编码和奖励函数均已接入。 |
| `reset()` | 返回 `(observation, info)`，将物理帧计数清零并恢复固定的初始状态。 |
| `step(action)` | 推进一个物理帧，返回 `(observation, reward, terminated, truncated, info)`。调用方在回合结束后负责 `reset()`。 |

动作是整数掩码 `0`–`15`，`Q=1`、`W=2`、`O=4`、`P=8`。例如 `0` 表示无按键，`5` 表示同时按 Q 和 O。DQN 的 `--action-repeat` 在训练侧重复调用 `step()`，遇到回合结束立即停止当前动作。

摔倒或跳远落地设置 `terminated`。达到仿真时限设置 `truncated`，即使同帧自然结束也会设置。`max_steps` 只在没有自然结束或超时的情况下设置 `truncated`。成功要求已落地、未摔倒且未超时。`end_reason` 按 `failed`、`success`、`timeout`、`step_limit` 的优先级报告结果，进行中为 `running`。`info["distance"]` 取游戏报告的赛道分数，`info["time"]` 和 `info["steps"]` 分别为仿真秒数与物理帧数。

## 状态编码与奖励接入

`get_state_encoder(68)` 生成 `classic68_v1`，包含 12 个身体块的 5 项特征和 8 项任务特征。`get_state_encoder(80)` 生成 `classic80_sincos_v1`，将 12 个弧度角各换成一对 sin/cos。两种编码都返回有限的一维 `float32` 向量，DQN 用 `--state-dim` 选择。

奖励回调接收 `(previous_frame, action, next_frame, info)`，每个物理帧调用一次，返回有限实数。两个状态编码向奖励回调传入同样的原始帧与结果标记。未提供回调时，接口检查仍可运行，`step()` 的奖励为 `None`。接入示例及可用模式见 [奖励函数说明](REWARD.md)。

[68 维字段表](observations_68.csv) · [80 维字段表](observations_80.csv)

## 模型检查与动作回放

`check-model` 从固定初始状态执行一次贪心评估，读取检查点的状态编码、奖励和 Action Repeat。`training_steps` 是保存权重时的累计训练物理帧，`steps` 和 `episode_decisions` 是该次评估的物理帧数和策略决策数。`sim_time` 使用仿真秒。

当前回放导出入口接收 68 维、Action Repeat 8 的成功检查点。RUNR v1 的规则集 1 对应经典 100 米，每个物理帧记录一个 4 位动作掩码，载荷带 CRC-32。播放器按掩码推进游戏物理。导出的七份回放均按原始帧数完成本地 DLL 复播。命令及浏览器播放步骤见 [复现与交付](DELIVERY.md#导出验证与演示)。
