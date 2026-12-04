"""68 维基线与 80 维角度编码对照，不调用原项目状态打包函数。

字段布局和缩放约定参考 LYiHub/QWOP_rl_training_public 的 classic 状态说明，
固定版本 a8b29747c03e297f115975f60b8ba11157a1634f。
参考文件：src/training_env.cpp 和 src/course_rules.h/cpp。
这是参考布局的本地实现，不将 68 维布局或数学换算宣称为新方法。
80 维仅把每个角度换成 sin/cos；不保证更好，也不保留累计旋转圈数。
"""

import math

import numpy as np


STATE_SIZE = 68
STATE_ENCODING = "classic68_v1"
STATE_ENCODING_80 = "classic80_sincos_v1"
CLASSIC_FINISH_X = 100.0 * 400.0  # 公开 classic 规则：100 米，每米 400 参考坐标单位。


def encode_state_68(frame):
    if frame["body_count"] != 12 or len(frame["bodies"]) != 12:
        raise ValueError("68 维方案需要游戏提供 12 个身体块。")

    state = []
    for body in frame["bodies"]:
        state.extend([
            (body["x"] - frame["view_target_x"]) / 40.0,
            body["y"] / 40.0,
            math.radians(body["angle_degrees"]),
            body["velocity_x"],
            body["velocity_y"],
        ])

    # 上面有 12 × 5 = 60 项，下面补 8 项任务信息。
    state.extend([
        frame["score"],
        frame["sim_time"],
        (frame["hurdle_location"] - frame["view_target_x"]) / 40.0,
        (CLASSIC_FINISH_X - frame["view_target_x"]) / 40.0,
        float(frame["failed"]),
        float(frame["jumped"]),
        float(frame["left_foot_grounded"]),
        float(frame["right_foot_grounded"]),
    ])

    state = np.asarray(state, dtype=np.float32)
    if state.shape != (STATE_SIZE,) or not np.isfinite(state).all():
        raise ValueError("状态必须是 68 维、数值有限的向量。")
    return state


def encode_state_80(frame):
    # 复用同一份基础数据，确保对照只改变角度表示。
    base = encode_state_68(frame)
    state = []
    for body_index in range(12):
        start = body_index * 5
        x, y, angle, vx, vy = base[start:start + 5]
        state.extend([x, y, math.sin(angle), math.cos(angle), vx, vy])

    state.extend(base[60:68])  # 原来的 8 项任务信息保持不变。
    return np.asarray(state, dtype=np.float32)


def get_state_encoder(state_dim):
    if type(state_dim) is not int:
        raise ValueError("state_dim 必须是整数 68 或 80。")
    if state_dim == 68:
        return encode_state_68
    if state_dim == 80:
        return encode_state_80
    raise ValueError("state_dim 只能选择 68 或 80。")
