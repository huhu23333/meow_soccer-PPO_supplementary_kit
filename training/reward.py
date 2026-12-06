"""训练用逐步奖励。把纯函数加入 REWARD_FUNCTIONS 即可按名字配置，默认名称为 "default"。

函数接收 (step, shaping)，为每局的 A0、A1 各返回一个奖励；比赛评测以终场比分计胜平负。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardStep:
    """G 局比赛的一次环境转移。奖励函数只读使用这些数组。

    obs 和 next_obs 是动作前后的 A 队两席原始 int64 观测，形状均为 (G, 2, 30)，字段顺序与 kit 的 raw() 一致。
    actions 是提交给裁判的 AX AY KX KY MSG 原始 int64 控制，形状为 (G, 2, 5)。
    kit_rewards 是官方环境的 (G, 4, 3) 浮点数组。球员顺序为 A0、A1、B0、B1，
    三个分量依次为本队进球或失球、球朝对方球门的推进量、本席有效踢球标记。
    done 是 (G,) 布尔数组，score 形状为 (G, 2)。done 为真时，该行给出本步终场的 (A 队分数, B 队分数)，
    next_obs 对应行已是自动开局的新观测。仅在 done 行使用 score，其余行可能保留旧比分。
    repositioned 是 (G,) 布尔数组，标记进球、僵局重开或换局造成的位置重置。
    """

    obs: np.ndarray
    next_obs: np.ndarray
    actions: np.ndarray
    kit_rewards: np.ndarray
    done: np.ndarray
    score: np.ndarray
    repositioned: np.ndarray


RewardFunction = Callable[[RewardStep, float], np.ndarray]


def _ball_distance(raw_obs: np.ndarray) -> np.ndarray:
    # 官方 nnfeat 的距离项使用双精度几何，除以 6000 后保存为 float32。
    dx = raw_obs[..., 5].astype(np.float64) - raw_obs[..., 9]
    dy = raw_obs[..., 6].astype(np.float64) - raw_obs[..., 10]
    return (np.sqrt(dx * dx + dy * dy) / 6000.0).astype(np.float32)


def default_reward(step: RewardStep, shaping: float) -> np.ndarray:
    """A 队各席的进球与推进奖励，加上连续局面中接近球的塑形奖励。"""
    rewards = step.kit_rewards[:, :2, 0] + step.kit_rewards[:, :2, 1]
    if shaping:
        closer = np.clip(_ball_distance(step.obs) - _ball_distance(step.next_obs), -0.1, 0.1)
        closer[step.repositioned] = 0
        rewards += shaping * closer
    return rewards


DEFAULT_REWARD_NAME = "default"
REWARD_FUNCTIONS: dict[str, RewardFunction] = {DEFAULT_REWARD_NAME: default_reward}


def resolve_reward(name: str) -> RewardFunction:
    """返回已注册的训练奖励函数。"""
    if not isinstance(name, str) or name not in REWARD_FUNCTIONS:
        choices = ", ".join(sorted(REWARD_FUNCTIONS))
        raise ValueError(f"未知奖励函数 {name!r}，可选名称为 {choices}")
    fn = REWARD_FUNCTIONS[name]
    if not callable(fn):
        raise TypeError(f"REWARD_FUNCTIONS[{name!r}] 必须是可调用的奖励函数")
    return fn


def compute_reward(fn: RewardFunction, step: RewardStep, shaping: float) -> np.ndarray:
    """执行一次奖励函数，返回 (G, 2) 连续 float32 数组，可直接展平给训练器。"""
    output = fn(step, shaping)
    if np.ma.is_masked(output):
        raise ValueError("奖励输出含有被遮盖的缺失值，须为有限 float32")
    values = np.asarray(output)
    expected = (step.obs.shape[0], 2)
    if values.shape != expected:
        raise ValueError(f"奖励输出应为 {expected}，实际形状为 {values.shape}")
    if values.dtype.kind not in "biuf":
        raise TypeError(f"奖励输出须为实数或布尔标记，实际 dtype 为 {values.dtype}")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rewards = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(rewards).all():
        raise ValueError("奖励输出含有无法表示为有限 float32 的值")
    return rewards
