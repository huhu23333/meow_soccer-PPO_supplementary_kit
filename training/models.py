"""统一模型定义（按名字注册，可单独修改本文件增加新模型）。

所有模型使用同一套构造/前向接口，Actor、Critic、普通 PPO 和 TBPTT 都可以选任意内置模型：

    build_model(name, in_dim, out_dim, *, out_std=1.0, msg_dim=0)
    model(x, state=None) -> (out, msg, new_state)

    - out:       (B, out_dim)，动作 logit 或价值（由 out_dim 决定）
    - msg:       (B, msg_dim)，msg_dim=0 时是空张量 (B, 0)
    - state:     跨步状态列表，列表元素都是 (B, 宽度) 张量；外部不关心每个张量的语义
    - new_state: 下一时刻的跨步状态列表

每个模型用类属性 STATE_SIZES: list[int] 声明自己要跨步传递的张量宽度：
    STATE_SIZES = []        # 无状态模型（MLP / linear）
    STATE_SIZES = [128, 128]  # 例如 LSTM 的 h/c；数量与宽度由模型自己决定
外部包装器按 STATE_SIZES 分配零状态、按局索引、在 episode 结束时清零，
不区分 h、c 或其他状态名称。状态数量不设上限，与 STATE_SIZES 的长度一致即可。

内置模型：
    "mlp"           # 两层 tanh MLP（无状态）
    "mlp_shallow"   # 一层 tanh MLP（无状态）
    "linear"        # 单层线性（无状态）
    "lstm"          # 手写单步 LSTM，STATE_SIZES=[128, 128]
    "lstm_small"    # 手写单步 LSTM，STATE_SIZES=[64, 64]

循环模型内部不使用 torch 内置 LSTM/GRU/RNN；只有线性层组成的单步门控。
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

    STATE_SIZES = []

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        hidden = 128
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
            return out, torch.tanh(self.msg_head(out)), []
        return out, out.new_empty((out.shape[0], 0)), []


@register_model("mlp_shallow")
class MLPShallow(nn.Sequential):
    """一层 tanh MLP。"""

    STATE_SIZES = []

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        hidden = 128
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
            return out, torch.tanh(self.msg_head(out)), []
        return out, out.new_empty((out.shape[0], 0)), []


@register_model("linear")
class LinearModel(nn.Sequential):
    """单层线性模型。"""

    STATE_SIZES = []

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
            return out, torch.tanh(self.msg_head(out)), []
        return out, out.new_empty((out.shape[0], 0)), []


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
    """单步有状态 LSTM：STATE_SIZES 声明 h/c 的宽度；state 是张量列表。"""

    STATE_SIZES = [128, 128]

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        super().__init__()
        hidden = self.STATE_SIZES[0]
        self.cell = _LSTMCell(in_dim, hidden)
        self.head = layer_init(nn.Linear(hidden, out_dim), std=out_std)
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(hidden, msg_dim), std=0.01)

    def forward(self, x, state=None):
        batch = x.shape[0]
        if state is None or len(state) == 0:
            h = x.new_zeros((batch, self.STATE_SIZES[0]))
            c = x.new_zeros((batch, self.STATE_SIZES[1]))
        else:
            h, c = state
        h, c = self.cell(x, h, c)
        out = self.head(h)
        msg = torch.tanh(self.msg_head(h)) if self.msg_dim > 0 else out.new_empty((batch, 0))
        return out, msg, [h, c]


@register_model("lstm_small")
class LSTMPolicySmall(nn.Module):
    """单步有状态 LSTM：STATE_SIZES 声明 h/c 的宽度；state 是张量列表。"""

    STATE_SIZES = [64, 64]

    def __init__(self, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0):
        super().__init__()
        hidden = self.STATE_SIZES[0]
        self.cell = _LSTMCell(in_dim, hidden)
        self.head = layer_init(nn.Linear(hidden, out_dim), std=out_std)
        self.msg_dim = msg_dim
        if msg_dim > 0:
            self.msg_head = layer_init(nn.Linear(hidden, msg_dim), std=0.01)

    def forward(self, x, state=None):
        batch = x.shape[0]
        if state is None or len(state) == 0:
            h = x.new_zeros((batch, self.STATE_SIZES[0]))
            c = x.new_zeros((batch, self.STATE_SIZES[1]))
        else:
            h, c = state
        h, c = self.cell(x, h, c)
        out = self.head(h)
        msg = torch.tanh(self.msg_head(h)) if self.msg_dim > 0 else out.new_empty((batch, 0))
        return out, msg, [h, c]


def build_model(name: str, in_dim: int, out_dim: int, out_std: float = 1.0, msg_dim: int = 0) -> nn.Module:
    """按名字构造统一模型；Actor/Critic、普通 PPO / TBPTT 都用这一个入口。"""
    cls = MODEL_CLASSES.get(name)
    if cls is None:
        raise SystemExit(f"未知模型 {name!r}；可用模型：{sorted(MODEL_CLASSES)}（见 training/models.py）")
    return cls(in_dim, out_dim, out_std=out_std, msg_dim=msg_dim)


def model_structure(model: nn.Module):
    """返回 [(参数名, shape), ...]，用于比较检查点与 config 指定模型的结构是否一致。"""
    return sorted((k, tuple(v.shape)) for k, v in model.state_dict().items())
