"""把训练好的 .pt 检查点转换为可直接提交的单文件 C++17 player.cpp。

用法：
    python training/export_player.py --checkpoint training/checkpoints/xxx.pt --out player.cpp
    python training/export_player.py --checkpoint xxx.pt --out player.cpp --enc i8

权重编码：
    - 先按 --enc 量化/打包（i8 = 二维张量逐行 int8 + fp16 比例；f16 / f32 逐元素）；
    - 再把字节流按每 20 bit 一个 UTF-8 字符编码（20 bit/字符）。字符取 U+0800 以上、
      避开代理区，因此 C++ 源码里不会出现 NUL/引号/反斜杠/ASCII 控制字符；
    - 生成的 C++ 自带 UTF-8 解码 + 反量化代码。

目前只适配训练脚本里的内置模型和包装器：
    - 前馈包装器 Wrapper（ppo_soccer_ff.py）：actor_model ∈ {mlp, mlp_shallow, linear}
      导出 pi 网络；每名球员独立用同一网络做 argmax，MSG 恒为 0。
    - 联合队友包装器 TeamLSTMWrapper（ppo_soccer_tbptt.py）：
      player*_model ∈ {lstm, lstm_small}，导出自己球员的循环网络（手写 LSTM 单元）。
      单进程协议只有 1 字节 MSG，所以把训练时的连续消息近似成 MSG 的 8 个符号位（±1）；
      如需严格一致，需要把训练消息改成离散/符号消息或自定义导出。
    - 自定义模型、自定义包装器（以及改了 preprocess/postprocess/消息语义的包装器）
      需要自己实现转换；本文件的权重解码/编码格式可以复用。
    - 跨模式的自动导出也有限制：普通 PPO 自动导出的是前馈 actor，BPTT 自动导出的是 LSTM actor；
      其它组合（普通 PPO 选 LSTM、BPTT 选 MLP actor 等）训练支持，但需要自行实现导出。

注意：torch 里保存的 state_dict 名称、模型结构必须与训练时一致；检查点必须来自
training/ 下两个内置训练脚本保存的格式，遇到其他格式会给出明确的检查点格式错误。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from config import TRAIN  # noqa: E402

if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from pack_tensors import pack_tensors_bytes  # noqa: E402

MAX_SOURCE_CHARS = 262144
MAX_SOURCE_BYTES = 1048576
MSG_DIM = 8
OBS_DIM = 48
ACTION_DIM = 58

FF_MODELS = {"mlp", "mlp_shallow", "linear"}
LSTM_MODELS = {"lstm", "lstm_small"}


def _fail(message: str) -> None:
    raise SystemExit("导出失败：" + message)


# ---------------------------------------------------------------- 20 bit/字符编码
def _value_to_char(v: int) -> str:
    """20 bit -> 合法 UTF-8 字符（U+0800 以上，避开代理区）。"""
    cp = 0x800 + v
    if cp >= 0xD800:
        cp += 0x800
    return chr(cp)


def encode_20bit(data: bytes) -> str:
    """字节流 -> 每 20 bit 一个 UTF-8 字符。"""
    chars = []
    acc = 0
    nbits = 0
    for byte in data:
        acc = (acc << 8) | int(byte)
        nbits += 8
        while nbits >= 20:
            nbits -= 20
            chars.append(_value_to_char((acc >> nbits) & 0xFFFFF))
            acc &= (1 << nbits) - 1
    if nbits:
        chars.append(_value_to_char((acc << (20 - nbits)) & 0xFFFFF))
    return "".join(chars)


def decode_20bit(text: str, nbytes: int) -> bytes:
    """encode_20bit 的逆过程（仅用于自测）。"""
    out = bytearray()
    acc = 0
    nbits = 0
    for ch in text:
        cp = ord(ch)
        v = cp - 0x1000 if cp >= 0xE000 else cp - 0x800
        acc = (acc << 20) | v
        nbits += 20
        while nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
            if len(out) >= nbytes:
                return bytes(out)
    return bytes(out)


# ---------------------------------------------------------------- 检查点解析
def _to_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float32)


def _ff_tensors(config: dict, state: dict) -> tuple[dict, list]:
    model_name = config.get("actor_model") or "mlp"
    if model_name not in FF_MODELS:
        _fail(
            f"普通 PPO 自动导出目前只支持前馈 actor {sorted(FF_MODELS)}；"
            f"当前 actor_model={model_name!r} 需要自行实现转换（可复用本脚本的权重编码格式）。"
        )
    idxs = sorted(
        int(k.split(".")[1])
        for k in state
        if k.startswith("pi.") and k.endswith(".weight")
    )
    if not idxs:
        _fail("检查点缺少内置 Wrapper 的 pi.* 权重；自定义包装器需自行实现转换。")
    tensors = {}
    layers = []
    for i, li in enumerate(idxs, start=1):
        w = state.get(f"pi.{li}.weight")
        b = state.get(f"pi.{li}.bias")
        if w is None or b is None:
            _fail(f"检查点缺少 pi.{li}.weight / pi.{li}.bias")
        w_np, b_np = _to_np(w), _to_np(b)
        if w_np.ndim != 2 or b_np.shape != (w_np.shape[0],):
            _fail(f"pi.{li} 形状异常：weight={tuple(w_np.shape)} bias={tuple(b_np.shape)}")
        tensors[f"l{i - 1}.w"] = w_np
        tensors[f"l{i - 1}.b"] = b_np
        layers.append((int(w_np.shape[1]), int(w_np.shape[0])))
    if layers[0][0] != OBS_DIM or layers[-1][1] != ACTION_DIM:
        _fail(f"前馈网络输入/输出必须为 {OBS_DIM}/{ACTION_DIM}，当前为 {layers}")
    return tensors, layers


def _lstm_player_tensors(state: dict, model_idx: int, prefix: str) -> dict:
    base = f"models.{model_idx}."
    names = {
        "cell.w_ih": "cell.linear_ih.weight",
        "cell.b_ih": "cell.linear_ih.bias",
        "cell.w_hh": "cell.linear_hh.weight",
        "cell.b_hh": "cell.linear_hh.bias",
        "actor.w": "head.weight",
        "actor.b": "head.bias",
        "message.w": "msg_head.weight",
        "message.b": "msg_head.bias",
    }
    tensors = {}
    for short, full in names.items():
        t = state.get(base + full)
        if t is None:
            _fail(
                f"检查点缺少 {base}{full}：只支持内置 TeamLSTMWrapper 的网络结构；"
                "自定义包装器/改过 preprocess 的模型需要自行实现转换。"
            )
        tensors[prefix + short] = _to_np(t)
    w_ih = tensors[prefix + "cell.w_ih"]
    w_hh = tensors[prefix + "cell.w_hh"]
    actor = tensors[prefix + "actor.w"]
    msg = tensors[prefix + "message.w"]
    H = int(w_hh.shape[0] // 4) if w_hh.ndim == 2 else 0
    if (
        H <= 0
        or w_ih.shape != (4 * H, OBS_DIM + MSG_DIM)
        or w_hh.shape != (4 * H, H)
        or actor.shape != (ACTION_DIM, H)
        or msg.shape != (MSG_DIM, H)
    ):
        _fail(
            "循环网络形状不符合内置手写 LSTM 单元："
            f"w_ih={tuple(w_ih.shape)} w_hh={tuple(w_hh.shape)} actor={tuple(actor.shape)} message={tuple(msg.shape)}"
        )
    return tensors


def load_checkpoint(path: Path) -> tuple[str, dict, dict, dict]:
    """返回 (wrapper 类型, config, state_dict, models 元数据)。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    config = ckpt.get("config") or {}
    state = ckpt.get("agent") or {}
    models = ckpt.get("models") or {}
    fmt = ckpt.get("format_version")
    if fmt == 2 and any(k.startswith("pi.") for k in state):
        return "ff", config, state, models
    if fmt == 3 and any(k.startswith("models.") for k in state):
        return "team_lstm", config, state, models
    if fmt in (1, 2) and any(k.startswith("models.") for k in state):
        _fail("旧版 TBPTT 检查点（模型接口/ Critic 结构旧版）已不兼容，请用新版训练器重新训练后再导出。")
    _fail(
        "无法识别的检查点格式：只适配 ppo_soccer_ff.py（前馈 Wrapper）和 "
        "ppo_soccer_tbptt.py（TeamLSTMWrapper）保存的 .pt；自定义包装器需自行实现转换。"
    )


# ---------------------------------------------------------------- C++ 代码生成
def _weights_cpp(tensors: dict, enc: str) -> str:
    raw, meta = pack_tensors_bytes(tensors, enc=enc)
    payload = encode_20bit(raw)
    lines = "\n".join(f'    "{payload[i:i + 4000]}"' for i in range(0, len(payload), 4000))
    specs = "\n".join(
        f'        {{"{name}", {mode}, {rows}, {cols}}},' for name, _, mode, rows, cols in meta
    )
    return f'''// ---- 自动生成的权重区（20 bit / UTF-8 字符；量化 enc={enc}） ----
namespace weights {{
struct Tensor {{
    const char* name;
    int mode;  // 0=f32, 1=f16, 2=row_i8
    int rows, cols;
    std::vector<float> data;
}};
static std::vector<Tensor> ALL;
static const char* PAYLOAD =
{lines};
static const size_t RAW_BYTES = {len(raw)};

static std::vector<uint8_t> decode_bytes() {{
    std::vector<uint8_t> out;
    out.reserve(RAW_BYTES);
    uint64_t acc = 0;
    int nbits = 0;
    const unsigned char* p = (const unsigned char*)PAYLOAD;
    while (*p) {{
        unsigned cp = 0;
        int len = 0;
        if (*p < 0x80) {{ cp = *p; len = 1; }}
        else if ((*p & 0xE0) == 0xC0) {{ cp = *p & 0x1F; len = 2; }}
        else if ((*p & 0xF0) == 0xE0) {{ cp = *p & 0x0F; len = 3; }}
        else {{ cp = *p & 0x07; len = 4; }}
        for (int k = 1; k < len; ++k) cp = (cp << 6) | (p[k] & 0x3F);
        p += len;
        unsigned v = cp >= 0xE000u ? cp - 0x1000u : cp - 0x800u;
        acc = (acc << 20) | v;
        nbits += 20;
        while (nbits >= 8) {{
            nbits -= 8;
            out.push_back((uint8_t)((acc >> nbits) & 0xFF));
            acc &= (1ULL << nbits) - 1;
            if (out.size() >= RAW_BYTES) return out;
        }}
    }}
    return out;
}}

struct Spec {{ const char* name; int mode, rows, cols; }};
static const Spec SPECS[] = {{
{specs}
}};

static void init() {{
    std::vector<uint8_t> bytes = decode_bytes();
    size_t off = 0;
    auto rf32 = [&]() -> float {{
        float f;
        std::memcpy(&f, bytes.data() + off, 4);
        off += 4;
        return f;
    }};
    auto rf16 = [&]() -> float {{
        unsigned h = (unsigned)bytes[off] | ((unsigned)bytes[off + 1] << 8);
        off += 2;
        unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
        if (e == 31) return m ? NAN : (s ? -INFINITY : INFINITY);
        float v = (e == 0) ? std::ldexp(float(m), -24) : std::ldexp(float(m | 1024), int(e) - 25);
        return s ? -v : v;
    }};
    ALL.clear();
    ALL.reserve(sizeof(SPECS) / sizeof(SPECS[0]));
    for (const auto& sp : SPECS) {{
        Tensor t{{sp.name, sp.mode, sp.rows, sp.cols, std::vector<float>((size_t)sp.rows * sp.cols)}};
        if (sp.mode == 2) {{
            std::vector<float> sc(sp.rows);
            for (int r = 0; r < sp.rows; ++r) sc[r] = rf16();
            for (int r = 0; r < sp.rows; ++r) {{
                float s = sc[r];
                float* dst = t.data.data() + (size_t)r * sp.cols;
                for (int c = 0; c < sp.cols; ++c) dst[c] = s * float((int8_t)bytes[off++]);
            }}
        }} else if (sp.mode == 1) {{
            for (size_t i = 0; i < t.data.size(); ++i) t.data[i] = rf16();
        }} else {{
            for (size_t i = 0; i < t.data.size(); ++i) t.data[i] = rf32();
        }}
        ALL.push_back(std::move(t));
    }}
}}

static const Tensor* find(const char* name) {{
    for (const auto& t : ALL) if (std::strcmp(t.name, name) == 0) return &t;
    std::fprintf(stderr, "weights: missing tensor %s\\n", name);
    return nullptr;
}}

static const float* get(const char* name) {{
    const Tensor* t = find(name);
    return t ? t->data.data() : nullptr;
}}
}}  // namespace weights
'''


def _ff_model_cpp(layers: list) -> str:
    wnames = ",\n    ".join(f'"{f"l{i}.w"}"' for i in range(len(layers)))
    bnames = ",\n    ".join(f'"{f"l{i}.b"}"' for i in range(len(layers)))
    return f'''// ---- 内置前馈模型前向（mlp / mlp_shallow / linear） ----
static const char* FF_W[] = {{
    {wnames}
}};
static const char* FF_B[] = {{
    {bnames}
}};
static const int FF_LAYERS = {len(layers)};

static std::vector<float> ff_forward(const float* x, int n_in) {{
    std::vector<float> cur(x, x + n_in), nxt;
    for (int l = 0; l < FF_LAYERS; ++l) {{
        const weights::Tensor* w = weights::find(FF_W[l]);
        const weights::Tensor* b = weights::find(FF_B[l]);
        const int no = w->rows, ni = w->cols;
        nxt.assign(no, 0.f);
        for (int o = 0; o < no; ++o) {{
            float s = b->data[o];
            const float* row = w->data.data() + (size_t)o * ni;
            for (int i = 0; i < ni; ++i) s += row[i] * cur[i];
            nxt[o] = (l + 1 < FF_LAYERS) ? std::tanh(s) : s;
        }}
        cur.swap(nxt);
    }}
    return cur;
}}
'''


def _lstm_model_cpp(load_expr: str) -> str:
    return f'''// ---- 内置手写单步 LSTM（TeamLSTMWrapper 的 lstm / lstm_small） ----
struct LstmNet {{
    const weights::Tensor *wih, *bih, *whh, *bhh, *aw, *ab, *mw, *mb;
    int IN, H;
}};

static LstmNet load_lstm(const char* prefix) {{
    std::string p(prefix);
    LstmNet n;
    n.wih = weights::find((p + "cell.w_ih").c_str());
    n.bih = weights::find((p + "cell.b_ih").c_str());
    n.whh = weights::find((p + "cell.w_hh").c_str());
    n.bhh = weights::find((p + "cell.b_hh").c_str());
    n.aw = weights::find((p + "actor.w").c_str());
    n.ab = weights::find((p + "actor.b").c_str());
    n.mw = weights::find((p + "message.w").c_str());
    n.mb = weights::find((p + "message.b").c_str());
    n.H = n.whh->rows / 4;
    n.IN = n.wih->cols;
    return n;
}}

static void lstm_step(const LstmNet& n, const float* x, float* h, float* c, float* logits, float* msg) {{
    const int H = n.H, IN = n.IN;
    std::vector<float> gates(4 * H);
    for (int j = 0; j < 4 * H; ++j) {{
        float s = n.bih->data[j] + n.bhh->data[j];
        const float* wi = n.wih->data.data() + (size_t)j * IN;
        const float* wh = n.whh->data.data() + (size_t)j * H;
        for (int i = 0; i < IN; ++i) s += wi[i] * x[i];
        for (int i = 0; i < H; ++i) s += wh[i] * h[i];
        gates[j] = s;
    }}
    for (int j = 0; j < H; ++j) {{
        const float ig = 1.f / (1.f + std::exp(-gates[j]));
        const float fg = 1.f / (1.f + std::exp(-gates[H + j]));
        const float gg = std::tanh(gates[2 * H + j]);
        const float og = 1.f / (1.f + std::exp(-gates[3 * H + j]));
        c[j] = fg * c[j] + ig * gg;
        h[j] = og * std::tanh(c[j]);
    }}
    for (int o = 0; o < n.aw->rows; ++o) {{
        float s = n.ab->data[o];
        const float* row = n.aw->data.data() + (size_t)o * H;
        for (int i = 0; i < H; ++i) s += row[i] * h[i];
        logits[o] = s;
    }}
    for (int o = 0; o < n.mw->rows; ++o) {{
        float s = n.mb->data[o];
        const float* row = n.mw->data.data() + (size_t)o * H;
        for (int i = 0; i < H; ++i) s += row[i] * h[i];
        msg[o] = std::tanh(s);
    }}
}}
'''


MAIN_TEMPLATE = r'''@@HEADER@@
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "soccer.hpp"

// ---------------------------------------------------------------- 环境自带特征（kit/train/nnfeat.hpp 原样内联）
@@NNFEAT@@

// ---------------------------------------------------------------- 权重（20 bit / UTF-8 字符）
@@WEIGHTS@@

// ---------------------------------------------------------------- 内置模型
@@MODEL@@

static const int INPUT_DIM = @@INPUT_DIM@@;
static const int MSG_DIM = @@MSG_DIM@@;
static const int ACTION_DIM = @@ACTION_DIM@@;

int main() {
    std::ios::sync_with_stdio(false);
    std::string magic;
    long long ver = 0;
    if (!(std::cin >> magic >> ver)) return 0;
    soccer::Config c;
    long long msg_max, idx, step_ms, first_ms;
    std::cin >> c.w >> c.h >> c.goal >> c.chamfer >> c.rp >> c.rb
            >> c.acc_max >> c.pf_n >> c.pf_d >> c.bf_n >> c.bf_d
            >> c.kick_max >> c.kick_reach >> c.kick_cooldown
            >> c.e_wall_n >> c.e_wall_d >> c.e_ball_n >> c.e_ball_d >> c.e_pp_n >> c.e_pp_d
            >> c.steps >> c.stall >> msg_max >> idx >> step_ms >> first_ms;
    c.msg_max = msg_max;

    weights::init();
@@INIT@@

    soccer::Obs o;
    o.idx = int(idx);
    float f[nnf::OBS_DIM];
    char buf[128];
    while (std::cin >> o.t >> o.left >> o.my_score >> o.opp_score >> o.mate_msg
             >> o.bx >> o.by >> o.bvx >> o.bvy) {
        for (auto& p : o.pl) std::cin >> p.x >> p.y >> p.vx >> p.vy >> p.cd;
        nnf::features(c, o, f);
@@STEP@@
        const soccer::Action a = nnf::decode(mv, kk);
        std::snprintf(buf, sizeof buf, "%lld %lld %lld %lld %d\n", a.ax, a.ay, a.kx, a.ky, msg_out);
        std::fputs(buf, stdout);
        std::fflush(stdout);
    }
    return 0;
}
'''


def _nnfeat_inline() -> str:
    text = (TRAIN / "nnfeat.hpp").read_text(encoding="utf-8")
    text = text.replace("#pragma once", "").replace('#include "soccer.hpp"', "")
    return text.strip()


def build_source(wrapper: str, tensors: dict, enc: str, ckpt_path: Path, details: str) -> str:
    if wrapper == "ff":
        model_cpp = _ff_model_cpp(details["layers"])  # type: ignore[index]
        init_cpp = ""
        step_cpp = '''        std::vector<float> z = ff_forward(f, nnf::OBS_DIM);
        int mv = 0, kk = 0;
        for (int i = 1; i < nnf::N_MOVE; ++i) if (z[i] > z[mv]) mv = i;
        for (int i = 1; i < nnf::N_KICK; ++i) if (z[nnf::N_MOVE + i] > z[nnf::N_MOVE + kk]) kk = i;
        int msg_out = 0;'''
        header = (
            "// 自动生成：由 training/export_player.py 从内置前馈 Wrapper 导出。\n"
            "// 结构：48 维环境特征 -> 前馈 actor 网络（mlp / mlp_shallow / linear）-> 58 logit argmax。\n"
            "// 每名球员独立使用同一前馈 actor 网络，MSG 恒为 0；Critic 只用于训练，不导出。\n"
        )
    else:
        model_cpp = _lstm_model_cpp(details["load_expr"])  # type: ignore[index]
        init_cpp = (
            f'    const LstmNet NET = {details["load_expr"]};\n'  # type: ignore[index]
            "    std::vector<float> h_state(NET.H, 0.f), c_state(NET.H, 0.f);"
        )
        step_cpp = '''        float x[INPUT_DIM];
        std::memcpy(x, f, nnf::OBS_DIM * sizeof(float));
        // 训练时消息是连续 tanh 向量；单进程协议只有 1 字节 MSG，这里用 8 个符号位近似。
        // t=0 时队友还没有发出过消息，按训练初始状态用全 0。
        for (int i = 0; i < MSG_DIM; ++i) {
            x[nnf::OBS_DIM + i] = (o.t == 0) ? 0.f : (((o.mate_msg >> i) & 1) ? 1.f : -1.f);
        }
        float logits[ACTION_DIM];
        float m[MSG_DIM];
        lstm_step(NET, x, h_state.data(), c_state.data(), logits, m);
        int mv = 0, kk = 0;
        for (int i = 1; i < nnf::N_MOVE; ++i) if (logits[i] > logits[mv]) mv = i;
        for (int i = 1; i < nnf::N_KICK; ++i) if (logits[nnf::N_MOVE + i] > logits[nnf::N_MOVE + kk]) kk = i;
        int msg_out = 0;
        for (int i = 0; i < MSG_DIM; ++i) if (m[i] >= 0.f) msg_out |= (1 << i);'''
        header = (
            "// 自动生成：由 training/export_player.py 从内置 TeamLSTMWrapper 导出。\n"
            "// 结构：48 维环境特征 + 8 维队友消息 -> 手写单步 LSTM -> 动作 logit + 8 维消息。\n"
            "// 每名球员进程只跑自己 IDX 对应的 Actor；队友消息用上一行 MATE_MSG 的 8 个符号位近似。\n"
            "// Critic 只用于训练，不导出（C++ 推理不需要价值）。\n"
        )
    header += (
        "//\n"
        "// !! 目前只适配内置模型/包装器：\n"
        "//   - 前馈 Wrapper: actor_model ∈ {mlp, mlp_shallow, linear}\n"
        "//   - TeamLSTMWrapper: player*_model ∈ {lstm, lstm_small}\n"
        "// 自定义模型、自定义包装器（或改过 preprocess/postprocess/消息语义）需要自行实现转换；\n"
        "// 本文件的 20bit/UTF-8 权重编码与反量化代码可以复用。\n"
        f"// 来源检查点：{ckpt_path.name}\n"
        f"// 量化编码：{enc}；权重字符编码：20 bit/字符（UTF-8）\n"
    )
    source = MAIN_TEMPLATE
    source = source.replace("@@HEADER@@", header)
    source = source.replace("@@NNFEAT@@", _nnfeat_inline())
    source = source.replace("@@WEIGHTS@@", _weights_cpp(tensors, enc=enc))
    source = source.replace("@@MODEL@@", model_cpp)
    source = source.replace("@@INIT@@", init_cpp)
    source = source.replace("@@STEP@@", step_cpp)
    source = source.replace(
        "@@INPUT_DIM@@",
        str(OBS_DIM + MSG_DIM),
    )
    source = source.replace("@@INPUT_DIM@@", str(OBS_DIM + MSG_DIM))
    source = source.replace("@@MSG_DIM@@", str(MSG_DIM))
    source = source.replace("@@ACTION_DIM@@", str(ACTION_DIM))
    return source


# ---------------------------------------------------------------- 主流程
def convert(checkpoint: Path, out: Path, enc: str = "f16") -> None:
    if enc not in ("i8", "f16", "f32"):
        _fail(f"不支持的 enc={enc!r}（可选 i8 / f16 / f32）")
    if not checkpoint.is_file():
        _fail(f"找不到检查点：{checkpoint}")
    wrapper, config, state, models = load_checkpoint(checkpoint)

    if wrapper == "ff":
        tensors, layers = _ff_tensors(config, state)
        details = {"layers": layers}
        desc = f"前馈 Wrapper actor_model={config.get('actor_model') or 'mlp'}，层={layers}"
    else:
        p0 = models.get("player0") or config.get("player0_model", "lstm")
        p1 = models.get("player1") or config.get("player1_model", "lstm")
        share = bool(models.get("share", config.get("share_teammate_network", True)))
        if p0 not in LSTM_MODELS or p1 not in LSTM_MODELS:
            _fail(
                f"循环模型 {p0!r}/{p1!r} 不在内置转换器支持列表 {sorted(LSTM_MODELS)} 中；"
                "自定义模型/包装器需要自行实现转换。"
            )
        if share and p0 != p1:
            _fail("检查点 metadata 显示 share=True 但 player0_model != player1_model，无法导出")
        tensors = _lstm_player_tensors(state, 0, "p0.")
        if share:
            load_expr = 'load_lstm("p0.")'
            details_note = f"TeamLSTMWrapper 共享网络 {p0}"
        else:
            tensors.update(_lstm_player_tensors(state, 1, "p1."))
            load_expr = 'load_lstm(idx == 0 ? "p0." : "p1.")'
            details_note = f"TeamLSTMWrapper 分开网络 p0={p0}, p1={p1}"
        details = {"load_expr": load_expr}
        desc = details_note

    n_params = sum(int(np.asarray(v).size) for v in tensors.values())
    source = build_source(wrapper, tensors, enc, checkpoint, details)
    # 20bit/字符编码需要用到的常量在 STEP 里通过 @@ 替换；这里再替换一次以防顺序问题
    source = source.replace("@@INPUT_DIM@@", str(OBS_DIM + MSG_DIM))
    source = source.replace("@@MSG_DIM@@", str(MSG_DIM))
    source = source.replace("@@ACTION_DIM@@", str(ACTION_DIM))
    if "@@" in source:
        # 仅允许检查点路径里出现的字符，避免漏替换
        leftovers = [s for s in ("@@HEADER@@", "@@NNFEAT@@", "@@WEIGHTS@@", "@@MODEL@@", "@@INIT@@", "@@STEP@@") if s in source]
        if leftovers:
            _fail(f"内部模板占位符未替换：{leftovers}")

    n_chars = len(source)
    raw_bytes = len(source.encode("utf-8"))
    if n_chars > MAX_SOURCE_CHARS:
        _fail(
            f"源码 {n_chars:,} 字符，超过提交上限 {MAX_SOURCE_CHARS:,}；"
            f"总参数 {n_params:,}（enc={enc}），请改用更小的模型、--enc i8，或自定义导出"
        )
    if raw_bytes > MAX_SOURCE_BYTES:
        _fail(
            f"源码 {raw_bytes:,} 字节，超过提交上限 {MAX_SOURCE_BYTES:,}；"
            f"总参数 {n_params:,}（enc={enc}），请改用 --enc i8 或更小的模型"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(source, encoding="utf-8", newline="\n")
    os.replace(tmp, out)
    print(
        f"已导出 {out}（{desc}，参数 {n_params:,}，{n_chars:,} 字符 / {raw_bytes:,} 字节，enc={enc}）",
        flush=True,
    )


def _cli() -> int:
    ap = argparse.ArgumentParser(description="把训练好的 .pt 转成可提交的单文件 C++17 player.cpp")
    ap.add_argument("--checkpoint", required=True, help="训练脚本保存的 .pt")
    ap.add_argument("--out", default="player.cpp", help="输出 .cpp（默认 player.cpp）")
    ap.add_argument("--enc", default="f16", choices=("i8", "f16", "f32"), help="权重量化编码（默认 f16）")
    args = ap.parse_args()
    convert(Path(args.checkpoint).expanduser().resolve(), Path(args.out).expanduser().resolve(), args.enc)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
