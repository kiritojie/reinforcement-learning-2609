"""游戏底层连接，不包含状态编码、奖励、网络或训练算法。

"""

import ctypes
import sys
from numbers import Integral
from pathlib import Path


# 下面三种结构用来接收 DLL 的数据，不能随意改变字段顺序和类型。
class _Body(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("angle_degrees", ctypes.c_float),
        ("velocity_x", ctypes.c_float),
        ("velocity_y", ctypes.c_float),
    ]


class _Course(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("game_mode", ctypes.c_uint32),
    ]


class _Frame(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("body_count", ctypes.c_uint32),
        ("bodies", _Body * 12),
        ("score", ctypes.c_float),
        ("sim_time", ctypes.c_float),
        ("view_target_x", ctypes.c_float),
        ("hurdle_location", ctypes.c_float),
        ("long_jump_distance", ctypes.c_float),
        ("long_jump_landing_body_x", ctypes.c_float),
        ("active_hurdle_count", ctypes.c_uint32),
        ("failed", ctypes.c_uint8),
        ("jumped", ctypes.c_uint8),
        ("jump_landed", ctypes.c_uint8),
        ("race_finished", ctypes.c_uint8),
        ("left_foot_grounded", ctypes.c_uint8),
        ("right_foot_grounded", ctypes.c_uint8),
        ("long_jump_landing_started", ctypes.c_uint8),
        ("long_jump_exited_sand", ctypes.c_uint8),
    ]


class GameConnection:
    """管理一局 classic_100m 游戏。使用完毕后必须调用 close()。"""

    def __init__(self, dll_path):
        if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise RuntimeError("游戏 DLL 需要 64 位 Windows 和 64 位 Python。")

        path = Path(dll_path).resolve()
        if not path.is_file():
            raise FileNotFoundError("找不到游戏 DLL：" + str(path))

        self._dll = ctypes.CDLL(str(path))
        self._handle = ctypes.c_void_p()
        self._has_reset = False

        # 声明每个 C 函数的参数和返回类型，避免 Python 错读指针。
        self._dll.rg_create.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._dll.rg_create.restype = ctypes.c_int
        self._dll.rg_destroy.argtypes = [ctypes.c_void_p]
        self._dll.rg_destroy.restype = None
        self._dll.rg_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Course)]
        self._dll.rg_reset.restype = ctypes.c_int
        self._dll.rg_step.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        self._dll.rg_step.restype = ctypes.c_int
        self._dll.rg_read_frame.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Frame)]
        self._dll.rg_read_frame.restype = ctypes.c_int
        self._dll.rg_last_error.argtypes = [ctypes.c_void_p]
        self._dll.rg_last_error.restype = ctypes.c_char_p

        result = self._dll.rg_create(ctypes.byref(self._handle))
        self._check_result(result, "创建游戏")
        if not self._handle.value:
            raise RuntimeError("创建游戏后没有得到有效句柄。")

    def _check_result(self, result, operation):
        if result != 0:
            message = self._dll.rg_last_error(self._handle)
            detail = message.decode("utf-8", errors="replace") if message else "未知错误"
            raise RuntimeError(operation + "失败：" + detail)

    def _check_open(self):
        if not self._handle.value:
            raise RuntimeError("游戏连接已关闭，请重新创建 GameConnection。")

    def reset(self):
        """重开 classic_100m，返回原始数据。此接口没有随机初始状态种子。"""
        self._check_open()
        self._has_reset = False
        course = _Course()
        course.struct_size = ctypes.sizeof(_Course)
        course.game_mode = 0  # 游戏协议中，0 表示 classic_100m。
        result = self._dll.rg_reset(self._handle, ctypes.byref(course))
        self._check_result(result, "重置游戏")
        self._has_reset = True
        return self.read_frame()

    def step(self, action_mask):
        """按位掩码执行一个底层游戏步，返回原始数据；不会自动重置。"""
        self._check_open()
        if not self._has_reset:
            raise RuntimeError("执行动作前，请先调用 reset()。")
        if isinstance(action_mask, bool) or not isinstance(action_mask, Integral):
            raise ValueError("动作必须是 0 到 15 的整数。")
        if not 0 <= action_mask <= 15:
            raise ValueError("动作必须是 0 到 15 的整数。")

        # 游戏协议：Q=1、W=2、O=4、P=8；组合时相加，例如 Q+O=5。
        result = self._dll.rg_step(self._handle, int(action_mask))
        self._check_result(result, "执行动作")
        return self.read_frame()

    def read_frame(self):
        """读取当前数据，不推进游戏；每次返回独立的字典和列表。"""
        self._check_open()
        if not self._has_reset:
            raise RuntimeError("读取数据前，请先调用 reset()。")

        frame = _Frame()
        frame.struct_size = ctypes.sizeof(_Frame)
        result = self._dll.rg_read_frame(self._handle, ctypes.byref(frame))
        self._check_result(result, "读取游戏数据")
        if frame.body_count != 12:
            raise RuntimeError("游戏返回的身体块数量不符合公开接口约定。")

        bodies = []
        for body in frame.bodies:
            bodies.append({
                "x": body.x,
                "y": body.y,
                "angle_degrees": body.angle_degrees,
                "velocity_x": body.velocity_x,
                "velocity_y": body.velocity_y,
            })

        return {
            "body_count": frame.body_count,
            "bodies": bodies,
            "score": frame.score,
            "sim_time": frame.sim_time,
            "view_target_x": frame.view_target_x,
            "hurdle_location": frame.hurdle_location,
            "long_jump_distance": frame.long_jump_distance,
            "long_jump_landing_body_x": frame.long_jump_landing_body_x,
            "active_hurdle_count": frame.active_hurdle_count,
            "failed": bool(frame.failed),
            "jumped": bool(frame.jumped),
            "jump_landed": bool(frame.jump_landed),
            "race_finished": bool(frame.race_finished),
            "left_foot_grounded": bool(frame.left_foot_grounded),
            "right_foot_grounded": bool(frame.right_foot_grounded),
            "long_jump_landing_started": bool(frame.long_jump_landing_started),
            "long_jump_exited_sand": bool(frame.long_jump_exited_sand),
        }

    def close(self):
        """释放这一个游戏实例；重复调用不会重复释放。"""
        if self._handle.value:
            self._dll.rg_destroy(self._handle)
            self._handle.value = None
        self._has_reset = False
