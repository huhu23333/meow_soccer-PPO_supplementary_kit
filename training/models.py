"""统一模型定义（按名字注册，可单独修改本文件增加新模型）。

所有模型使用同一套构造/前向接口，Actor、Critic、普通 PPO 和 TBPTT 都可以选任意内置模型：

    build_model(name, in_dim, out_dim, *, out_std=1.0, msg_dim=0)
    forward(x, state=None) -> (out, msg, new_state)

    - out:       (B, out_dim)，动作 logit 或价值（由 out_dim 决定）
    - msg:       (B, msg_dim)，msg_dim=0 时是空张量 (B, 0)（普通 PPO / Critic 用空值代替）
    - new_state: None（无状态模型）或 (h, c)（循环模型；MLP 收到 state 也不使用，返回 None）

内置模型：
    "mlp"           # 两层 tanh MLP（无状态）
    "mlp_shallow"   # 一层 tanh MLP（无状态）
    "linear"        # 单层线性（无状态）
    "lstm"          # 手写单步 LSTM(128)（有状态）
    "lstm_small"    # 手写单步 LSTM(64)（有状态）

循环模型内部不使用 torch 内置 LSTM/GRU/RNN；只有线性层组成的单步门控，
h/c 由包装器在时间步之间显式传递。MLP/linear 在 BPTT 里作为无状态网络使用；
LSTM 在普通 PPO 里每次收到 state=None，等价于固定零状态（状态功能退化）。
Actor/Critic 只是 out_dim / msg_dim 不同，模型类本身完全通用。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# 队友之间传递的消息维度（TBPTT 的 Actor 用；Critic / 普通 PPO 用 0 维空消息）
MSG_DIM = 8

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
    """与历史前馈检查点结构相同的两层 tanh MLP（msg_dim=0 时 state_dict 键仍为 0/2/4）。"""

    STATEFUL = False
    HIDDEN = 128

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        hidden = self.HIDDEN
        nn.Sequential.__init__(
            self,
            layer_init(nn.Linear(in_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, out_dim), std=out_std),
        )
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(out_dim, msg_dim), std=0.01)

    def forward(self, x, state=None):
        out = x
        for name, layer in self.named_children():
            if name.isdigit():
                out = layer(out)
        if self.msg_dim > 0:
            return out, torch.tanh(self.msg_head(out)), None
        return out, out.new_empty((out.shape[0], 0)), None


@register_model("mlp_shallow")
class MLPShallow(nn.Sequential):
    """一层 tanh MLP。"""

    STATEFUL = False
    HIDDEN = 128

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        hidden = self.HIDDEN
        nn.Sequential.__init__(
            self,
            layer_init(nn.Linear(in_dim, hidden)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden, out_dim), std=out_std),
        )
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(out_dim, msg_dim), std=0.01)

    def forward(self, x, state=None):
        out = x
        for name, layer in self.named_children():
            if name.isdigit():
                out = layer(out)
        if self.msg_dim > 0:
            return out, torch.tanh(self.msg_head(out)), None
        return out, out.new_empty((out.shape[0], 0)), None


@register_model("linear")
class LinearModel(nn.Sequential):
    """单层线性模型。"""

    STATEFUL = False

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        nn.Sequential.__init__(self, layer_init(nn.Linear(in_dim, out_dim), std=out_std))
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(out_dim, msg_dim), std=0.01)

    def forward(self, x, state=None):
        out = x
        for name, layer in self.named_children():
            if name.isdigit():
                out = layer(out)
        if self.msg_dim > 0:
            return out, torch.tanh(self.msg_head(out)), None
        return out, out.new_empty((out.shape[0], 0)), None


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


@register_model("lstm")
class LSTMPolicy(nn.Module):
    """单步有状态 LSTM(128)：out 头 / 可选 msg 头 + 新 h/c。state=None 时从零状态开始。"""

    STATEFUL = True
    HIDDEN = 128

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        super().__init__()
        self.cell = _LSTMCell(in_dim, self.HIDDEN)
        self.head = layer_init(nn.Linear(self.HIDDEN, out_dim), std=out_std)
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(self.HIDDEN, msg_dim), std=0.01)

    def forward(self, x, state=None):
        batch = x.shape[0]
        if state is None:
            h = x.new_zeros((1, batch, self.HIDDEN))
            c = x.new_zeros((1, batch, self.HIDDEN))
        else:
            h, c = state
        h, c = self.cell(x, h.squeeze(0), c.squeeze(0))
        out = self.head(h)
        msg = torch.tanh(self.msg_head(h)) if self.msg_dim > 0 else out.new_empty((batch, 0))
        return out, msg, (h.unsqueeze(0), c.unsqueeze(0))


@register_model("lstm_small")
class LSTMPolicySmall(nn.Module):
    """单步有状态 LSTM(64)：out 头 / 可选 msg 头 + 新 h/c。state=None 时从零状态开始。"""

    STATEFUL = True
    HIDDEN = 64

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        super().__init__()
        self.cell = _LSTMCell(in_dim, self.HIDDEN)
        self.head = layer_init(nn.Linear(self.HIDDEN, out_dim), std=out_std)
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(self.HIDDEN, msg_dim), std=0.01)

    def forward(self, x, state=None):
        batch = x.shape[0]
        if state is None:
            h = x.new_zeros((1, batch, self.HIDDEN))
            c = x.new_zeros((1, batch, self.HIDDEN))
        else:
            h, c = state
        h, c = self.cell(x, h.squeeze(0), c.squeeze(0))
        out = self.head(h)
        msg = torch.tanh(self.msg_head(h)) if self.msg_dim > 0 else out.new_empty((batch, 0))
        return out, msg, (h.unsqueeze(0), c.unsqueeze(0))


def build_model(name: str, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0) -> nn.Module:
    """按名字构造统一模型；Actor/Critic、普通 PPO / TBPTT 都用这一个入口。"""
    cls = MODEL_CLASSES.get(name)
    if cls is None:
        raise SystemExit(f"未知模型 {name!r}；可用模型：{sorted(MODEL_CLASSES)}（见 training/models.py）")
    return cls(in_dim, out_dim, out_std=out_std, msg_dim=msg_dim)


def model_structure(model: nn.Module):
    """返回 [(参数名, shape), ...]，用于比较检查点与 config 指定模型的结构是否一致。"""
    return sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())
