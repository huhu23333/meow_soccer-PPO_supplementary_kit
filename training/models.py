"""Actor / Critic 模型定义（按名称注册，可单独修改本文件增加新模型）。

前馈模型（可直接复制到 config.py 的 actor_model / critic_model）：
    "mlp"           # 两层 tanh MLP：in -> 128 -> 128 -> out（与历史检查点兼容）
    "mlp_shallow"   # 一层 tanh MLP：in -> 128 -> out
    "linear"        # 单层线性：in -> out

循环 Actor（ppo_soccer_tbptt.py，config 的 player0_model / player1_model）：
    "lstm"          # 手写单步 LSTM 单元(128) -> 动作 / 消息头
    "lstm_small"    # 手写单步 LSTM 单元(64) -> 动作 / 消息头
循环 Critic（同一训练器，config 的 critic0_model / critic1_model）：
    "lstm"          # 手写单步 LSTM 单元(128) -> 价值头
    "lstm_small"    # 手写单步 LSTM 单元(64) -> 价值头
注意：循环 Actor / Critic 内部都不使用 torch 内置 LSTM/GRU/RNN；只含线性层等单步结构，
h/c 状态由包装器在时间步之间显式传递。

前馈模型的隐藏层宽度直接写死在各模型类里（不再作为 config 参数），构造为
cls(in_dim, out_dim, out_std=...)：输入头按 in_dim、输出头按 out_dim 自动建立。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

MODEL_CLASSES: dict[str, type[nn.Module]] = {}


def register_model(name: str):
    def deco(cls):
        MODEL_CLASSES[name] = cls
        return cls

    return deco


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


@register_model("mlp")
class MLP(nn.Sequential):
    """与历史检查点结构完全相同的两层 tanh MLP（state_dict 键为 0/2/4）。"""

    HIDDEN = 128

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0):
        hidden = self.HIDDEN
        super().__init__(
            layer_init(nn.Linear(in_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, out_dim), std=out_std),
        )


@register_model("mlp_shallow")
class MLPShallow(nn.Sequential):
    """一层 tanh MLP。"""

    HIDDEN = 128

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0):
        hidden = self.HIDDEN
        super().__init__(
            layer_init(nn.Linear(in_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, out_dim), std=out_std),
        )


@register_model("linear")
class LinearModel(nn.Sequential):
    """单层线性模型。"""

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0):
        super().__init__(layer_init(nn.Linear(in_dim, out_dim), std=out_std))


def build_model(name: str, in_dim: int, out_dim: int, out_std: float = 1.0) -> nn.Module:
    """按名字构造模型；in_dim / out_dim 决定输入头与输出头。"""
    cls = MODEL_CLASSES.get(name)
    if cls is None:
        raise SystemExit(f"未知模型 {name!r}；可用模型：{sorted(MODEL_CLASSES)}（见 training/models.py）")
    return cls(in_dim, out_dim, out_std=out_std)


def model_structure(model: nn.Module):
    """返回 [(参数名, shape), ...]，用于比较检查点与 config 指定模型的结构是否一致。"""
    return sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())


# ================= 循环模型（ppo_soccer_tbptt.py 的队友 Actor / Critic） =================
# 不使用 torch 内置的 LSTM/GRU/RNN（它们把时间步状态藏在模块内部）。
# 这里只实现“单步”的线性门控单元，h/c 由包装器显式传入/传出，
# 时间步之间的状态传递全部在 TeamLSTMWrapper 里完成。
# 队友之间传递的消息维度；所有循环模型共用同一个消息维度，方便互换/共享网络。
MSG_DIM = 8

RECURRENT_MODEL_CLASSES: dict[str, type[nn.Module]] = {}
RECURRENT_CRITIC_CLASSES: dict[str, type[nn.Module]] = {}


def register_recurrent_model(name: str):
    def deco(cls):
        RECURRENT_MODEL_CLASSES[name] = cls
        return cls

    return deco


def register_recurrent_critic_model(name: str):
    def deco(cls):
        RECURRENT_CRITIC_CLASSES[name] = cls
        return cls

    return deco


class _LSTMCell(nn.Module):
    """单步 LSTM 门控，全部由线性层组成，不保存任何时间步状态。"""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear_ih = nn.Linear(input_size, 4 * hidden_size)
        self.linear_hh = nn.Linear(hidden_size, 4 * hidden_size)
        nn.init.orthogonal_(self.linear_ih.weight)
        nn.init.orthogonal_(self.linear_hh.weight)
        nn.init.zeros_(self.linear_ih.bias)
        nn.init.zeros_(self.linear_hh.bias)
        # 遗忘门偏置初始化为 1，训练初期更容易保留历史
        with torch.no_grad():
            self.linear_ih.bias[hidden_size : 2 * hidden_size].fill_(1.0)
            self.linear_hh.bias[hidden_size : 2 * hidden_size].fill_(1.0)

    def forward(self, x, h, c):
        gates = self.linear_ih(x) + self.linear_hh(h)
        i, f, g, o = gates.chunk(4, dim=-1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class _LSTMPolicy(nn.Module):
    """单步循环 Actor：当前步特征 + 显式 h/c -> 动作 logit / 消息 + 新 h/c。

    模块内部不保存任何跨时间步状态；forward(x, (h, c)) 返回
    (action_logits, message, (new_h, new_c))，h/c 由 TeamLSTMWrapper 传递。
    Critic 已拆成独立网络（见 _LSTMCritic / build_recurrent_critic_model）。
    """

    HIDDEN = 128

    def __init__(self, in_dim: int, action_dim: int):
        super().__init__()
        self.cell = _LSTMCell(in_dim, self.HIDDEN)
        self.actor = layer_init(nn.Linear(self.HIDDEN, action_dim), std=0.01)
        self.message = layer_init(nn.Linear(self.HIDDEN, MSG_DIM), std=0.01)

    def forward(self, x, state):
        h, c = state
        h, c = self.cell(x, h.squeeze(0), c.squeeze(0))
        return (
            self.actor(h),
            torch.tanh(self.message(h)),
            (h.unsqueeze(0), c.unsqueeze(0)),
        )


class _LSTMCritic(nn.Module):
    """单步循环 Critic：当前步特征 + 显式 h/c -> 价值 + 新 h/c。

    模块内部不保存任何跨时间步状态；forward(x, (h, c)) 返回
    (value, (new_h, new_c))，h/c 由 TeamLSTMWrapper 传递。
    """

    HIDDEN = 128

    def __init__(self, in_dim: int):
        super().__init__()
        self.cell = _LSTMCell(in_dim, self.HIDDEN)
        self.value = layer_init(nn.Linear(self.HIDDEN, 1), std=1.0)

    def forward(self, x, state):
        h, c = state
        h, c = self.cell(x, h.squeeze(0), c.squeeze(0))
        return self.value(h).flatten(), (h.unsqueeze(0), c.unsqueeze(0))


@register_recurrent_model("lstm")
class LSTMPolicy(_LSTMPolicy):
    HIDDEN = 128


@register_recurrent_model("lstm_small")
class LSTMPolicySmall(_LSTMPolicy):
    HIDDEN = 64


@register_recurrent_critic_model("lstm")
class LSTMCritic(_LSTMCritic):
    HIDDEN = 128


@register_recurrent_critic_model("lstm_small")
class LSTMCriticSmall(_LSTMCritic):
    HIDDEN = 64


def build_recurrent_model(name: str, in_dim: int, action_dim: int) -> nn.Module:
    """按名字构造循环 Actor；输入维度由包装器决定（obs + 队友消息），输出动作维度。"""
    cls = RECURRENT_MODEL_CLASSES.get(name)
    if cls is None:
        raise SystemExit(f"未知循环 Actor 模型 {name!r}；可用：{sorted(RECURRENT_MODEL_CLASSES)}（见 training/models.py）")
    return cls(in_dim, action_dim)


def build_recurrent_critic_model(name: str, in_dim: int) -> nn.Module:
    """按名字构造循环 Critic；输入维度由包装器决定（obs + 队友消息），输出 1 维价值。"""
    cls = RECURRENT_CRITIC_CLASSES.get(name)
    if cls is None:
        raise SystemExit(f"未知循环 Critic 模型 {name!r}；可用：{sorted(RECURRENT_CRITIC_CLASSES)}（见 training/models.py）")
    return cls(in_dim)
