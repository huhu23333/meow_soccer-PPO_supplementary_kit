"""训练器和导出器共用的检查点读取与原子写入。"""
import os
import pickle
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

CHECKPOINT_FORMAT_VERSION = 4


def uses_builtin_inference(wrapper, base_type, *inference_methods: str) -> bool:
    """内置 C++ 模板只实现默认的特征、动作分布和协议映射。"""
    methods = ("preprocess", "_model_input", "policy_step", "decode_action", "postprocess", "_environment_action",
               *inference_methods)
    return all(
        getattr(getattr(wrapper, name, None), "__func__", None) is getattr(base_type, name)
        for name in methods
    )


def read_training_checkpoint(path: Path, trainer: str | None = None) -> dict:
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise SystemExit(f"无法读取训练检查点 {path}（{type(exc).__name__}）") from exc
    if not isinstance(data, dict) or data.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise SystemExit(f"检查点需要原始协议格式 v{CHECKPOINT_FORMAT_VERSION}，请用当前训练器重新训练")
    kind = data.get("trainer")
    if kind not in ("ff", "team_lstm") or (trainer is not None and kind != trainer):
        raise SystemExit(f"检查点训练器类型为 {kind!r}，需要 {trainer or 'ff / team_lstm'}")
    if not isinstance(data.get("builtin_inference"), bool):
        raise SystemExit("检查点缺少有效的 builtin_inference 声明")
    if any(not isinstance(data.get(key), dict) for key in ("agent", "config", "models")):
        raise SystemExit("检查点的 agent、config 和 models 必须为字典")
    if not all(isinstance(key, str) for key in data["agent"]):
        raise SystemExit("agent 参数名必须是字符串")
    return data


@contextmanager
def atomic_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
