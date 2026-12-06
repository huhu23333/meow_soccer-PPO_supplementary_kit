"""将足球原始观测批量转换成官方 48 维特征。

每个进程首次转换时按桥接源码、官方头文件、平台和编译参数选择 training/build 的动态库。
没有可用缓存时调用 C++17 编译器（默认 g++，CXX 可指定可执行文件）。
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import sys
import sysconfig
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

RAW_DIM = 30
OBS_DIM = 48
_SOURCE = Path(__file__).resolve().with_suffix(".cpp")
_BUILD_DIR = _SOURCE.parent / "build"


def _bind(path: Path):
    fn = ctypes.CDLL(str(path)).kit_features_batch
    fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    fn.restype = ctypes.c_int
    return fn


def _cached(path: Path):
    if path.is_file():
        try:
            return _bind(path)
        except (OSError, AttributeError):
            pass  # 缓存文件损坏或 ABI 不匹配时重新编译。
    return None


@lru_cache(maxsize=1)
def _native_batch():
    # 奖励或包装器可以单独导入本模块；仅在转换时才依赖训练配置中的 kit 路径。
    if __package__:
        from .config import KIT
    else:
        from config import KIT

    compiler = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-O2", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    flags.append("-static" if os.name == "nt" else "-fPIC")
    suffix = ".dll" if os.name == "nt" else ".dylib" if sys.platform == "darwin" else ".so"
    digest = hashlib.sha256("\0".join([sysconfig.get_platform(), compiler, *flags]).encode())
    for source in (_SOURCE, KIT / "train" / "nnfeat.hpp", KIT / "soccer.hpp"):
        digest.update(b"\0" + source.read_bytes())
    library = _BUILD_DIR / f"kit_features_{digest.hexdigest()[:24]}{suffix}"
    fn = _cached(library)
    if fn is not None:
        return fn

    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    with (_BUILD_DIR / "kit_features.lock").open("a+b") as lock:
        # 关闭文件即可释放锁，包括编译器失败和进程退出。持锁后再检查其他进程的产物。
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        fn = _cached(library)
        if fn is not None:
            return fn
        with tempfile.TemporaryDirectory(dir=_BUILD_DIR) as work:
            built = Path(work) / library.name
            cmd = [compiler, *flags, "-I", str(KIT), "-I", str(KIT / "train"), str(_SOURCE), "-o", str(built)]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except FileNotFoundError as exc:
                raise RuntimeError(f"构建官方特征需要 C++17 编译器，找不到 {compiler!r}（可用 CXX 指定）") from exc
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"编译官方特征桥接失败（退出码 {exc.returncode}）\n{exc.stderr}") from exc
            os.replace(built, library)
        return _bind(library)


def kit_features(raw: np.ndarray | torch.Tensor, device=None) -> torch.Tensor:
    """将 (..., 30) 整数观测转为 (..., 48) 的 float32 Tensor，保留全部批次维度。

    官方 C++ 函数在 CPU 上批处理。Tensor 输入默认返回原设备，NumPy 输入默认返回 CPU；
    指定 device 可直接取得训练所需设备上的结果。输入只读，可使用非连续切片。
    """
    if isinstance(raw, torch.Tensor):
        if raw.is_floating_point() or raw.is_complex() or raw.dtype == torch.bool or raw.is_quantized:
            raise TypeError(f"官方原始观测须为整数，收到 {raw.dtype}")
        if device is None:
            device = raw.device
        if raw.layout != torch.strided:
            raw = raw.to_dense()
        raw = raw.detach().cpu().resolve_neg().numpy()
    values = np.asarray(raw)
    if values.ndim == 0 or values.shape[-1] != RAW_DIM:
        raise ValueError(f"官方原始观测末维须为 {RAW_DIM}，收到形状 {values.shape}")
    if values.dtype.kind not in "iu":
        raise TypeError(f"官方原始观测须为整数，收到 {values.dtype}")
    if values.dtype.kind == "u" and values.dtype.itemsize == 8 and values.size and int(values.max()) > 2**63 - 1:
        raise OverflowError("原始观测超出官方有符号 int64 范围")
    output = np.empty((*values.shape[:-1], OBS_DIM), dtype=np.float32)
    if output.size:
        values = np.require(values, dtype=np.int64, requirements=("C", "A"))
        if _native_batch()(values.ctypes.data, values.size // RAW_DIM, output.ctypes.data):
            raise MemoryError("官方特征转换无法分配球轨内存")
    return torch.from_numpy(output).to(device=device)
