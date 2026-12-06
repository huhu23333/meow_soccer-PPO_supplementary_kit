"""Actor / Critic 模型定义（按名称注册，可单独修改本文件增加新模型）。

受支持的模型名（可直接复制到 config.py 的 actor_model / critic_model）：
    "mlp"           # 两层 tanh MLP：in -> 128 -> 128 -> out（与历史检查点兼容）
    "mlp_shallow"   # 一层 tanh MLP：in -> 128 -> out
    "linear"        # 单层线性：in -> out

隐藏层宽度直接写死在各模型类里（不再作为 config 参数）；模型统一构造为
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
