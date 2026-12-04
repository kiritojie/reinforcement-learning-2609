"""共用的回合接口：默认 68 维，也可切换 80 维，不实现奖励方案。"""

import copy
import math
from numbers import Real

import numpy as np

from game_connection import GameConnection
from state_encoder import STATE_ENCODING, STATE_ENCODING_80, encode_state_68, encode_state_80


class RunningEnv:
    def __init__(self, dll_path, encode_state=encode_state_68, reward_fn=None,
                 time_limit=120.0, max_steps=None):
        if isinstance(time_limit, bool) or not isinstance(time_limit, Real) or not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("time_limit 必须是正的有限数值。")
        if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
            raise ValueError("max_steps 必须是正整数或 None。")
        if encode_state is not None and not callable(encode_state):
            raise TypeError("encode_state 必须是函数或 None。")
        if reward_fn is not None and not callable(reward_fn):
            raise TypeError("reward_fn 必须是函数或 None。")

        self.game = GameConnection(dll_path)
        self.encode_state = encode_state
        self.reward_fn = reward_fn
        self.time_limit = time_limit
        self.max_steps = max_steps
        self.action_space_n = 16
        self.observation_size = None
        self.frame = None
        self.steps = 0
        self.ended = False

    def check_training_ready(self):
        """2 号开始训练前调用，避免把缺失奖励误当成 0。"""
        if self.encode_state is None:
            raise RuntimeError("尚未接入状态编码函数，不能开始模型训练。")
        if self.reward_fn is None:
            raise RuntimeError("尚未接入奖励函数，不能开始模型训练。")

    def _state(self):
        frame_copy = copy.deepcopy(self.frame)
        if self.encode_state is None:
            return frame_copy  # 当前可以检查原始数据，不假装已有模型输入。

        values = np.asarray(self.encode_state(frame_copy))
        if values.dtype.kind not in "biuf":
            raise ValueError("状态编码只能包含实数数值，不能包含复数或字符串。")
        state = values.astype(np.float32)
        if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
            raise ValueError("状态编码必须返回非空、数值有限的一维向量。")
        if self.observation_size is None:
            self.observation_size = len(state)
        elif len(state) != self.observation_size:
            raise ValueError("同一个环境实例的状态维数发生了变化。")
        return state.copy()

    def _info(self):
        if self.encode_state is encode_state_68:
            state_encoding = STATE_ENCODING
        elif self.encode_state is encode_state_80:
            state_encoding = STATE_ENCODING_80
        elif self.encode_state is None:
            state_encoding = "raw_game_frame"
        else:
            state_encoding = "custom_encoder"
        failed = self.frame["failed"]
        landed = self.frame["jump_landed"]
        terminated = bool(failed or landed)
        timeout = self.frame["sim_time"] >= self.time_limit
        # 自然结束与步数上限重合时，保留自然结束，不记成人为截断。
        step_limit = (self.max_steps is not None and self.steps >= self.max_steps
                      and not terminated and not timeout)
        truncated = bool(timeout or step_limit)
        success = bool(landed and not failed and not timeout)

        if failed:
            reason = "failed"
        elif success:
            reason = "success"
        elif timeout:
            reason = "timeout"
        elif step_limit:
            reason = "step_limit"
        else:
            reason = "running"

        return {
            "score": self.frame["score"],
            "distance": self.frame["score"],  # classic 模式沿用游戏报告的赛道距离。
            "time": self.frame["sim_time"],
            "steps": self.steps,
            "failed": bool(failed),
            "success": success,
            "terminated": terminated,
            "truncated": truncated,
            "completed": bool(terminated or timeout),
            "end_reason": reason,
            "physics_reset_randomized": False,
            "reward_configured": self.reward_fn is not None,
            "state_encoder_configured": self.encode_state is not None,
            "state_encoding": state_encoding,
            "observation_size": self.observation_size,
            "raw_frame": copy.deepcopy(self.frame),
        }

    def reset(self):
        self.frame = self.game.reset()
        self.steps = 0
        self.ended = False
        return self._state(), self._info()

    def step(self, action):
        if self.frame is None:
            raise RuntimeError("请先调用 reset()。")
        if self.ended:
            raise RuntimeError("这一局已经结束，请先调用 reset()。")

        previous = copy.deepcopy(self.frame)
        self.frame = self.game.step(action)
        self.steps += 1
        info = self._info()
        self.ended = info["terminated"] or info["truncated"]

        reward = None
        if self.reward_fn is not None:
            reward = self.reward_fn(previous, int(action),
                                    copy.deepcopy(self.frame), copy.deepcopy(info))
            if isinstance(reward, bool) or not isinstance(reward, Real):
                raise ValueError("奖励函数必须返回一个有限数值。")
            reward = float(reward)
            if not math.isfinite(reward):
                raise ValueError("奖励函数返回了无效数值。")

        return self._state(), reward, info["terminated"], info["truncated"], info

    def close(self):
        self.game.close()
        self.ended = True
