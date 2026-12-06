"""soccer_env.py —— 高速批量训练环境的 Python 接口（仅依赖 numpy）。

首次使用前请在选手包根目录运行：
    python build.py --init

基本用法：
    from train.soccer_env import SoccerEnv
    env = SoccerEnv(n_games=64, seed=1, threads=4)
    obs = env.obs()                      # [n,4,48] float32，自带特征（见 train/nnfeat.hpp；可选用）
    raw = env.raw()                      # [n,4,30] int64，裁判发给选手程序的原始局面（自定义特征用）
    rew, done, score = env.step(act)     # act: [n,4,2] int32 自带离散动作（移动 0..8、踢球 0..48）
    rew, done, score = env.step_raw(a)   # a: [n,4,5] int64 原始动作 AX AY KX KY MSG（自定义动作空间用）
    env.set_opp(g, 'baseline')           # 第 g 局的 B 队（2、3 号）交给内置 bot；'' = 自我对弈

4 名球员的下标：0、1 = A 队（队内 0 号、1 号），2、3 = B 队。每人的观察和动作都是"自己向右进攻"视角，
所以一个策略可以同时控制 4 个人（输入里带"我是队内几号"）。
rew[...,0] 进球 +1/失球 -1（队内共享）；rew[...,1] 球向对方球门推进的距离 /12000（开球重置不算）；rew[...,2] 本步有效踢球。
一局 1200 步结束时 done=1，score 是终局比分 (A, B)，这局随即用新种子自动重开（开球方轮换）。

内置 bot（与三档官方陪练同源，编进了环境库，速度快得多）：
  'roles'（最弱，按分工冲球、守门）、'baseline'（基准）、'midfield'（中档陪练）、'sparring'（强陪练）。
  set_opp(g, 名字) 让第 g 局的 B 队由它控制；expert(名字) 返回它在当前局面下会给 4 名球员的动作（模仿学习用）。
"""
from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_KIT_ROOT = _HERE.parent


def _shared_lib_name() -> str:
    if os.name == "nt":
        return "soccer_env.dll"
    if platform.system() == "Darwin":
        return "libsoccer_env.dylib"
    return "libsoccer_env.so"


def _load_env_lib() -> ctypes.CDLL:
    lib_name = _shared_lib_name()
    candidates = [_KIT_ROOT / "build" / lib_name, _HERE / lib_name]
    for path in candidates:
        if path.is_file():
            return ctypes.CDLL(str(path))
    raise FileNotFoundError(
        f"找不到已编译的训练环境动态库 {lib_name}（已查找：{', '.join(str(p) for p in candidates)}）。\n"
        "请先在选手包根目录运行一次初始化命令编译本地裁判、陪练与训练环境：\n"
        "  python build.py --init"
    )


_lib = _load_env_lib()
_P = ctypes.c_void_p
_lib.env_create.restype = _P
_lib.env_create.argtypes = [ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int]
_lib.env_free.argtypes = [_P]
_lib.env_set_opp.argtypes = [_P, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
_lib.env_reset.argtypes = [_P, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_int]
_lib.env_obs.argtypes = [_P, _P]
_lib.env_raw.argtypes = [_P, _P]
_lib.env_step.argtypes = [_P, _P, _P, _P, _P, _P]
_lib.env_state.argtypes = [_P, _P, _P]
_lib.env_expert.argtypes = [_P, ctypes.c_char_p, _P]

OBS_DIM = _lib.env_obs_dim()
RAW_DIM = _lib.env_raw_dim()
N_MOVE = _lib.env_n_move()
N_KICK = _lib.env_n_kick()
BUILTIN = ["roles", "plan16", "plan32_b1.5", "pro_b0_n128"]
BUILTIN_ALIAS = {
    "roles": "roles",
    "baseline": "plan16",
    "midfield": "plan32_b1.5",
    "sparring": "pro_b0_n128",
}


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return a.ctypes.data_as(ctypes.c_void_p)


class SoccerEnv:
    def __init__(self, n_games: int = 64, seed: int = 1, threads: int = 4):
        self.n = int(n_games)
        self.h = _lib.env_create(self.n, int(seed), int(threads))
        self._obs = np.zeros((self.n, 4, OBS_DIM), np.float32)
        self._raw = np.zeros((self.n, 4, RAW_DIM), np.int64)
        self._rew = np.zeros((self.n, 4, 3), np.float32)
        self._done = np.zeros(self.n, np.int32)
        self._score = np.zeros((self.n, 2), np.int32)
        self.opp = [""] * self.n

    def close(self) -> None:
        if getattr(self, "h", None):
            _lib.env_free(self.h)
            self.h = None

    __del__ = close

    def _check_open(self) -> None:
        if not self.h:
            raise RuntimeError("SoccerEnv 已关闭")

    def set_opp(self, g: int, name: str, immediate: bool = True) -> None:
        self._check_open()
        if not (0 <= g < self.n):
            raise IndexError(f"局号 {g} 越界（共 {self.n} 局）")
        name = BUILTIN_ALIAS.get(name, name)
        if _lib.env_set_opp(self.h, g, name.encode("ascii"), 1 if immediate else 0) != 0:
            raise ValueError(f"不认识的内置 bot：{name}")
        self.opp[g] = name

    def reset(self, g: int, seed: int, first_kick: int = 0) -> None:
        self._check_open()
        if not (0 <= g < self.n):
            raise IndexError(f"局号 {g} 越界（共 {self.n} 局）")
        _lib.env_reset(self.h, g, int(seed), int(first_kick))

    def obs(self) -> np.ndarray:
        self._check_open()
        _lib.env_obs(self.h, _ptr(self._obs))
        return self._obs.copy()

    def raw(self) -> np.ndarray:
        self._check_open()
        _lib.env_raw(self.h, _ptr(self._raw))
        return self._raw.copy()

    def step(self, act: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._check_open()
        act = np.ascontiguousarray(act, np.int32)
        if act.shape != (self.n, 4, 2):
            raise ValueError(f"step 需要形状 {(self.n, 4, 2)}，收到 {act.shape}")
        self._done[:] = 0
        _lib.env_step(self.h, _ptr(act), None, _ptr(self._rew), _ptr(self._done), _ptr(self._score))
        return self._rew.copy(), self._done.copy(), self._score.copy()

    def step_raw(self, act: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._check_open()
        act = np.ascontiguousarray(act, np.int64)
        if act.shape != (self.n, 4, 5):
            raise ValueError(f"step_raw 需要形状 {(self.n, 4, 5)}，收到 {act.shape}")
        self._done[:] = 0
        _lib.env_step(self.h, None, _ptr(act), _ptr(self._rew), _ptr(self._done), _ptr(self._score))
        return self._rew.copy(), self._done.copy(), self._score.copy()

    def expert(self, name: str) -> np.ndarray:
        """内置 bot 在当前局面下给 4 人的动作 [n,4,5]（int64，自己视角），模仿学习用。"""
        self._check_open()
        name = BUILTIN_ALIAS.get(name, name)
        out = np.zeros((self.n, 4, 5), np.int64)
        if _lib.env_expert(self.h, name.encode("ascii"), _ptr(out)) != 0:
            raise ValueError(f"不认识的内置 bot：{name}")
        return out

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        self._check_open()
        s = np.zeros((self.n, 2), np.int32)
        t = np.zeros(self.n, np.int32)
        _lib.env_state(self.h, _ptr(s), _ptr(t))
        return s, t
