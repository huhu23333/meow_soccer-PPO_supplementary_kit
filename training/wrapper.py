"""模型包装器 Wrapper：前处理 -> Actor/Critic -> 后处理，以及和环境同步的 reset。

当前实现对应既有训练流程：
    前处理：环境自带的 48 维特征直接转成 tensor；
    模型：Actor 输出 58 个 logit（移动 9 + 踢球 49），Critic 输出 1 个价值；
    后处理：把 58 个 logit 拆成两个 Categorical 分别采样/算 logprob/熵。

模型输入/输出维度由本包装器声明（训练器据此自动构造模型，不在 config 里配置）：
    INPUT_DIM      = 48
    ACTOR_OUT_DIM  = 58
    CRITIC_OUT_DIM = 1

训练器与包装器约定的固定输出（act / evaluate 返回的 dict，游戏语义可自定义，但键固定）：
    "action"  (num_envs, 2) int64  —— 训练环境 step 直接使用的动作
    "logprob" (num_envs,)          —— PPO 旧策略 log 概率
    "entropy" (num_envs,)          —— PPO 熵
    "value"   (num_envs,)          —— 状态价值
若需要维护辅助历史状态，可在 preprocess/postprocess 里更新，并在 reset() 里清空。
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from config import TRAIN

if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from models import build_model  # noqa: E402
from soccer_env import N_KICK, N_MOVE, OBS_DIM  # noqa: E402


class Wrapper(nn.Module):
    # 包装器声明的模型输入/输出维度；模型构造时据此自动建立输入头 / 输出头
    INPUT_DIM = OBS_DIM
    ACTOR_OUT_DIM = N_MOVE + N_KICK
    CRITIC_OUT_DIM = 1

    # 训练器需要的固定输出键（act / evaluate 的返回值）
    OUTPUT_KEYS = ("action", "logprob", "entropy", "value")

    def __init__(self, actor_model: str, critic_model: str):
        super().__init__()
        # 子模块名保持 pi / vf：与历史检查点的 state_dict 键（pi.* / vf.*）兼容
        self.pi = build_model(actor_model, self.INPUT_DIM, self.ACTOR_OUT_DIM, out_std=0.01)
        self.vf = build_model(critic_model, self.INPUT_DIM, self.CRITIC_OUT_DIM, out_std=1.0)
        self.reset()

    def dims(self) -> dict:
        """返回检查点里记录的模型输入/输出尺寸。"""
        return {
            "input": self.INPUT_DIM,
            "actor_out": self.ACTOR_OUT_DIM,
            "critic_out": self.CRITIC_OUT_DIM,
        }

    # ---------------- 前处理 ----------------
    def preprocess(self, obs, device=None):
        """obs（numpy 或 tensor）-> 模型输入 tensor。当前直接转 float32；可在此拼更多特征/维护历史。"""
        if isinstance(obs, torch.Tensor):
            return obs.to(dtype=torch.float32)
        return torch.as_tensor(obs, dtype=torch.float32, device=device)

    # ---------------- 后处理 ----------------
    def postprocess(self, actor_out, action=None):
        """模型原始输出 -> 固定键 dict。当前实现：58 个 logit 拆成移动/踢球两个 Categorical。"""
        move_probs = Categorical(logits=actor_out[:, :N_MOVE])
        kick_probs = Categorical(logits=actor_out[:, N_MOVE:])
        if action is None:
            action = torch.stack([move_probs.sample(), kick_probs.sample()], dim=-1)
        move, kick = action[..., 0].long(), action[..., 1].long()
        return {
            "action": action,
            "logprob": move_probs.log_prob(move) + kick_probs.log_prob(kick),
            "entropy": move_probs.entropy() + kick_probs.entropy(),
        }

    # ---------------- 训练器接口 ----------------
    def act(self, obs, device=None):
        """采样动作，返回 action/logprob/entropy/value。"""
        x = self.preprocess(obs, device)
        out = self.postprocess(self.pi(x))
        out["value"] = self.vf(x).flatten()
        return out

    def evaluate(self, obs, action, device=None):
        """对给定动作重算 logprob/entropy/value（PPO 更新用）。"""
        x = self.preprocess(obs, device)
        out = self.postprocess(self.pi(x), action)
        out["value"] = self.vf(x).flatten()
        return out

    def value(self, obs, device=None):
        x = self.preprocess(obs, device)
        return self.vf(x).flatten()

    def greedy_action(self, obs, device=None):
        """确定性动作（评测用）：对移动、踢球 logit 分别取 argmax。"""
        x = self.preprocess(obs, device)
        logits = self.pi(x)
        return torch.stack([logits[:, :N_MOVE].argmax(dim=1), logits[:, N_MOVE:].argmax(dim=1)], dim=-1)

    # ---------------- 与环境同步的 reset ----------------
    def reset(self):
        """环境 episode 重置时调用。当前模型没有辅助历史状态，直接返回。"""
        return None
