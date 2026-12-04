"""PyCharm 可直接运行：检查 Python、依赖和独立游戏连接。"""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from environment import RunningEnv
from project_setup import prepare_game
from state_encoder import get_state_encoder


def check_environment(state_dim=68):
    dll_path = prepare_game()
    env = RunningEnv(dll_path, encode_state=get_state_encoder(state_dim))
    try:
        first_state, first_info = env.reset()
        if first_state.shape != (state_dim,) or first_state.dtype != np.float32:
            raise RuntimeError("状态编码的长度或 float32 类型不符合所选方案。")
        for action in range(16):
            env.reset()
            state, reward, terminated, truncated, info = env.step(action)
            if state.shape != (state_dim,) or not np.isfinite(state).all():
                raise RuntimeError("执行动作后状态格式发生变化。")
            frame = info["raw_frame"]
            for body in frame["bodies"]:
                if not all(math.isfinite(value) for value in body.values()):
                    raise RuntimeError("游戏返回了无效数值。")
    finally:
        env.close()

    # 只检验 PyTorch 基本计算，不包含 DQN 网络或训练算法。
    value = torch.tensor([1.0, 2.0], requires_grad=True)
    value.square().sum().backward()
    if not torch.allclose(value.grad, torch.tensor([2.0, 4.0])):
        raise RuntimeError("PyTorch 基本计算检查失败。")

    result = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "python_bits": struct.calcsize("P") * 8,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_backward_checked": True,
        "body_count": first_info["raw_frame"]["body_count"],
        "all_16_actions_checked": True,
        "observation_size": len(first_state),
        "state_dtype": str(first_state.dtype),
        "game_dll": str(dll_path),
        "state_encoding": first_info["state_encoding"],
        "reward_configured": False,
        "algorithm": "DQN planned; not implemented here",
    }
    output = Path(__file__).resolve().parent / "output"
    output.mkdir(exist_ok=True)
    for filename in ("environment_check.json", "environment_check_" + str(state_dim) + ".json"):
        (output / filename).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return result


if __name__ == "__main__":
    print(json.dumps(check_environment(), ensure_ascii=False, indent=2))
    print("环境检查通过，可以开始操作游戏接口。")
