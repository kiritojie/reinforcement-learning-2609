# 经典百米接口说明

依据固定 commit 的 `training_env.cpp`、`course_rules.cpp`、`python_module.cpp` 和公开 ABI 整理，并在本机验证。当前只研究 classic_100m；另两种模式字段不同。智能体接收数值状态，不依赖截图识别。

```python
from team.environment import ClassicEnv
env = ClassicEnv()
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(1)  # Q
if terminated or truncated:
    obs, info = env.reset()
```

团队单环境不自动重置。obs 为 float32 `(68,)`；动作是整数；奖励为标量。info 保留 score/distance/time/success，并从观测恢复 failed/jumped/left_foot_grounded/right_foot_grounded。

## 68 维状态（索引从 0 开始）

| 索引 | 含义 | 原始计算 |
| --- | --- | --- |
| `5*i`，i=0…11 | 身体块 i 的相对横坐标 | `(body.x - view_target_x)/40` |
| `5*i+1` | 纵坐标 | `body.y/40` |
| `5*i+2` | 角度，弧度 | `angle_degrees*pi/180` |
| `5*i+3` | 横向速度 | 原样 velocity_x |
| `5*i+4` | 纵向速度 | 原样 velocity_y |
| 60 | 当前赛道距离/得分 | frame.score，经典模式按米报告 |
| 61 | 仿真用时 | frame.sim_time，秒 |
| 62 | 障碍相对视图位置 | `(hurdle_location-view_target_x)/40` |
| 63 | 沙坑/终点相对视图位置 | `(sandPitLocation-view_target_x)/40` |
| 64 | 失败标记 | failed，0/1 |
| 65 | 已起跳标记 | jumped，0/1 |
| 66 | 左脚接地 | left_foot_grounded，0/1 |
| 67 | 右脚接地 | right_foot_grounded，0/1 |

12 个身体块共 60 维，加 8 个任务字段。公开头文件明确标记槽位 3=左脚、5=躯干、10=头、11=右脚；其他槽位保留编号，不猜身体名称。逐项表见 observations.csv。

位置除以 40 不是转换成赛道米；赛道配置每米对应 400 个参考单位。速度公开接口未声明物理单位，不能直接标 m/s。body.y/40 也不是离地高度。frame_stack=4 时网络输入为 272 维，但单帧接口仍是 68 维，初期统一单帧。

## 16 种动作

位掩码 Q=1、W=2、O=4、P=8；没有设置的位表示本步松开该键。

| 值 | 按键 | 值 | 按键 |
| --- | --- | --- | --- |
| 0 | 全松开 | 8 | P |
| 1 | Q | 9 | Q+P |
| 2 | W | 10 | W+P |
| 3 | Q+W | 11 | Q+W+P |
| 4 | O | 12 | O+P |
| 5 | Q+O | 13 | Q+O+P |
| 6 | W+O | 14 | W+O+P |
| 7 | Q+W+O | 15 | Q+W+O+P |

动作不是预先写好的跑步姿态，结果由物理模拟决定。

## 结束、随机性和批量接口

- 经典模式 terminated 对应底层 failed 或 jump_landed；truncated 对应仿真时间达到 120 秒。
- success = terminated and not truncated and not failed。**使用 info['success']，不能自己写成 distance >= 100。**
- failed 是底层失败标记，是否全部属于摔倒需结合录像确认；报告中可先称失败率。两个结束标记可能同时为 True，原样保留。
- 外部 max_steps 提前停止记为 step_limit，不能算成功或自然失败。
- 规则配置有 50 米障碍位置；具体物理场景由 DLL 决定，展示前结合回放核对，不能凭 classic 名称假设是无障碍平地。
- 已观察到训练 120 秒截断后网页仍继续计时。网页用于展示，正式指标取本地结束记录，避免误读影子角色成绩。
- 上游 reset(seed=...) 未向物理后端传种子。团队随机入口的种子只控制动作采样，明确记录 physics_reset_randomized=false，不能声称获得了随机初始姿态或地形。
- 算法负责人使用上游 VectorRunningGameEnv 时，它会自动 reset。返回 obs 已是下一局；上一局必须读取 has_final 对应的 final_score/final_distance/final_time/final_success，同时保留本步 terminated/truncated。不能用 reset 后 obs[64] 判断上一局失败。

物理后端只支持 Windows，并单独授权；不能混用其他 qwop-gym 或原版网页 QWOP 的接口和成绩。
