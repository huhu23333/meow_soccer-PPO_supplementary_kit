"""训练器和导出器共用的检查点读取与原子写入。"""
import os
import pickle
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def read_checkpoint(path: Path) -> dict:
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise SystemExit(f"无法读取训练检查点 {path}（{type(exc).__name__}）") from exc
    if not isinstance(data, dict) or not isinstance(data.get("agent"), dict):
        raise SystemExit(f"训练检查点 {path} 缺少模型参数字典 agent")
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
