"""对手配组 / 解析（唯一入口）。

受支持的对手（可直接复制到 config.py 的 train_opponents / eval_opponents）：
    ["builtin_roles", "builtin_baseline", "builtin_midfield", "builtin_sparring",
     "ep8_roles", "ep8_baseline", "ep8_midfield", "ep8_sparring",
     "ep8_team1_a", "ep8_team1_b", "ep8_team2_a", "ep8_team2_b", "ep8_team3_a", "ep8_team3_b",
     "ep8_team4_a", "ep8_team4_b", "ep8_team5_a", "ep8_team5_b", "ep8_team6_a", "ep8_team6_b",
     "ep13_astra", "ep13_opus", "ep13_neon", "ep13_qwen", "ep13_minimax",
     "ep13_deepseek", "ep13_kimi", "ep13_glm", "ep13_doubao",
     "ep13_ctl-astra", "ep13_ctl-neon", "ep13_ctl-deepseek",
     "ep13_baseline", "ep13_midfield", "ep13_sparring"]

- builtin_*：4 个内置 bot，由 kit/train/envlib.cpp 编进 libsoccer_env 内部实现（最快，无子进程）。
- ep8_*：ep8_bots/ 下的第 8 集官方 bot。ep8_baseline / ep8_midfield / ep8_sparring 是一份程序
  打两个位置；ep8_team* 按“同前缀主程序 + .partner”成队，不拆散（主程序 IDX 0，.partner IDX 1），
  没有 .partner 的 ep8_team3_b / ep8_team5_a 两个位置都用主程序；
  ep8_bots 里没有 roles 可执行文件，ep8_roles 复用内置 roles。
- ep13_*：ep13_bots/ 下的第 13 期官方 bot，一份程序同时打两个位置（B 队 0/1 号都用同一个文件）。
- 本文件只按 kit/RULES.md 实现选手协议（7 行 header、每步 6 行局面、1 行动作）；
  物理/裁判仍由 kit 的 soccer_env 跑（env.raw / env.step_raw），不修改 kit 里的任何代码。
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import time
from dataclasses import dataclass

import numpy as np

from config import KIT, ROOT

EP8_DIR = ROOT / "ep8_bots"
EP13_DIR = ROOT / "ep13_bots"

# 内置实现的选项名 -> 传给 SoccerEnv.set_opp 的内置 bot 名
BUILTIN_OPTIONS = {
    "builtin_roles": "roles",
    "builtin_baseline": "baseline",
    "builtin_midfield": "midfield",
    "builtin_sparring": "sparring",
}

# ep8_bots 里没有 roles 可执行文件；ep8_roles 复用内置 roles
EP8_ROLES_OPTION = "ep8_roles"
EP8_ROLES_BUILTIN = "roles"

# ep8 选项名 -> (B 队 0 号程序, B 队 1 号程序)；程序名相对于 ep8_bots/；None 表示用主程序兼任
EP8_FILES = {
    "ep8_baseline": ("baseline", None),
    "ep8_midfield": ("midfield", None),
    "ep8_sparring": ("sparring", None),
    "ep8_team1_a": ("team1_a", "team1_a.partner"),
    "ep8_team1_b": ("team1_b", "team1_b.partner"),
    "ep8_team2_a": ("team2_a", "team2_a.partner"),
    "ep8_team2_b": ("team2_b", "team2_b.partner"),
    "ep8_team3_a": ("team3_a", "team3_a.partner"),
    "ep8_team3_b": ("team3_b", None),
    "ep8_team4_a": ("team4_a", "team4_a.partner"),
    "ep8_team4_b": ("team4_b", "team4_b.partner"),
    "ep8_team5_a": ("team5_a", None),
    "ep8_team5_b": ("team5_b", "team5_b.partner"),
    "ep8_team6_a": ("team6_a", "team6_a.partner"),
    "ep8_team6_b": ("team6_b", "team6_b.partner"),
}

# 第 13 期 bot 名 -> ep13_bots/ 下的程序名；一份程序同时打两个位置（B 队 0/1 号共用）
EP13_FILES = {
    "ep13_astra": "astra",
    "ep13_opus": "opus",
    "ep13_neon": "neon",
    "ep13_qwen": "qwen",
    "ep13_minimax": "minimax",
    "ep13_deepseek": "deepseek",
    "ep13_kimi": "kimi",
    "ep13_glm": "glm",
    "ep13_doubao": "doubao",
    "ep13_ctl-astra": "ctl-astra",
    "ep13_ctl-neon": "ctl-neon",
    "ep13_ctl-deepseek": "ctl-deepseek",
    "ep13_baseline": "baseline",
    "ep13_midfield": "midfield",
    "ep13_sparring": "sparring",
}

SUPPORTED_OPPONENTS = (
    tuple(BUILTIN_OPTIONS) + (EP8_ROLES_OPTION,) + tuple(EP8_FILES) + tuple(EP13_FILES)
)

# 协议 header 的数值：物理参数取 kit/soccer.hpp 的 Config 默认值（envlib 也用这份默认值），
# 步数 / 僵局步数 / 每步时限取 kit/config.json 的 limits，MSG 上限取 kit/RULES.md。
_LIMITS = json.loads((KIT / "config.json").read_text(encoding="utf-8"))["limits"]
_STEPS = int(_LIMITS["steps"])
_STALL = int(_LIMITS["stall_steps"])
_STEP_MS = int(_LIMITS["step_cpu_ms"])
_FIRST_MS = int(_LIMITS["first_cpu_ms"])
_MSG_MAX = 255

# W H GOAL CHAMFER RP RB ACC_MAX PF_N PF_D BF_N BF_D KICK_MAX KICK_REACH KICK_COOLDOWN
# E_WALL_N E_WALL_D E_BALL_N E_BALL_D E_PP_N E_PP_D
_PHYS = (12000, 8000, 2000, 1000, 300, 150, 40, 9, 10, 97, 100, 800, 500, 5, 4, 5, 1, 2, 1, 2)


@dataclass(frozen=True)
class OpponentSpec:
    name: str
    builtin: str | None      # 传给 SoccerEnv.set_opp 的名字；外部对手为 None
    exes: tuple[str, str] | None  # 外部对手的两个可执行文件（B 队 0 号、1 号）


def resolve_opponent(name: str) -> OpponentSpec:
    """把 config 里的对手名解析成内置 bot（builtin_*）、第 8 集 bot（ep8_*）或第 13 期 bot（ep13_*）。"""
    if name in BUILTIN_OPTIONS:
        return OpponentSpec(name=name, builtin=BUILTIN_OPTIONS[name], exes=None)
    if name == EP8_ROLES_OPTION:
        return OpponentSpec(name=name, builtin=EP8_ROLES_BUILTIN, exes=None)
    if name in EP8_FILES:
        main, partner = EP8_FILES[name]
        exes = (str(EP8_DIR / main), str(EP8_DIR / (partner or main)))
    elif name in EP13_FILES:
        exe = str(EP13_DIR / EP13_FILES[name])
        exes = (exe, exe)  # 一份程序同时打两个位置
    else:
        ep8_names = [EP8_ROLES_OPTION] + list(EP8_FILES)
        raise SystemExit(
            f"未知对手 {name!r}。支持的内置实现：{list(BUILTIN_OPTIONS)}；"
            f"支持的第 8 集 bot（ep8_bots/）：{ep8_names}；"
            f"支持的第 13 期 bot（ep13_bots/）：{list(EP13_FILES)}"
        )
    for path in exes:
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            raise SystemExit(f"对手 {name!r} 的程序不存在或不可执行：{path}")
    return OpponentSpec(name=name, builtin=None, exes=exes)


def protocol_header(idx: int) -> str:
    """开局 7 行 header（内容与 soccer::protocol_header 一致）。"""
    (w, h, goal, chamfer, rp, rb, acc_max, pf_n, pf_d, bf_n, bf_d, kick_max, kick_reach,
     kick_cooldown, e_wall_n, e_wall_d, e_ball_n, e_ball_d, e_pp_n, e_pp_d) = _PHYS
    return (
        f"SOCCER2V2 1\n"
        f"{w} {h} {goal} {chamfer} {rp} {rb}\n"
        f"{acc_max} {pf_n} {pf_d} {bf_n} {bf_d}\n"
        f"{kick_max} {kick_reach} {kick_cooldown}\n"
        f"{e_wall_n} {e_wall_d} {e_ball_n} {e_ball_d} {e_pp_n} {e_pp_d}\n"
        f"{_STEPS} {_STALL} {_MSG_MAX}\n"
        f"{idx} {_STEP_MS} {_FIRST_MS}\n"
    )


def format_obs(raw) -> str:
    """把 env.raw() 的一行（长度 30 的 int64 数组）格式化成每步 6 行局面。"""
    v = raw.tolist()
    lines = [
        f"{v[0]} {v[1]} {v[2]} {v[3]} {v[4]}",
        f"{v[5]} {v[6]} {v[7]} {v[8]}",
    ]
    for i in range(4):
        s = 9 + 5 * i
        lines.append(f"{v[s]} {v[s + 1]} {v[s + 2]} {v[s + 3]} {v[s + 4]}")
    return "\n".join(lines) + "\n"


class BotProcess:
    """一个选手进程：发送协议、读取动作；超时/崩溃/非法输出按 0 动作处理（与裁判规则一致）。"""

    def __init__(self, exe: str, idx: int):
        self.exe = exe
        self.idx = idx
        self.proc: subprocess.Popen | None = None
        self.buf = b""
        self.dead = False
        self.step_index = 0

    def start(self) -> None:
        self.close()
        try:
            self.proc = subprocess.Popen(
                [self.exe],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # 与 kit/arena_soccer.cpp 启动选手进程时一样用干净环境
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
            )
        except OSError as exc:
            raise SystemExit(f"无法启动外部 bot：{self.exe}（{exc}）") from exc
        self.buf = b""
        self.dead = False
        self.step_index = 0
        self.send(protocol_header(self.idx))

    def send(self, text: str) -> None:
        if self.dead or self.proc is None:
            return
        try:
            self.proc.stdin.write(text.encode("ascii"))
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            self.dead = True

    def recv(self):
        """读一行动作；返回 5 个 int 的列表，失败返回 None（本步按 0 动作处理）。"""
        if self.dead or self.proc is None:
            return None
        timeout = 5.0 if self.step_index == 0 else 1.0  # 与 RULES.md 的墙钟预算一致
        self.step_index += 1
        line = self._read_line(timeout)
        if line is None:
            self._kill()
            return None
        try:
            vals = [int(x) for x in line.split()]
        except ValueError:
            return None
        return vals if len(vals) == 5 else None

    def _read_line(self, timeout: float):
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            remain = deadline - time.monotonic()
            if remain <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], remain)
            if not ready:
                return None
            chunk = os.read(fd, 4096)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("ascii", "ignore").strip()

    def _kill(self) -> None:
        self.dead = True
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.kill()
                p.wait(timeout=1)
            except Exception:
                pass
        self.buf = b""

    close = _kill


class ExternalBots:
    """一组外部队伍进程：每个外部对局有 B 队 0/1 两个进程。

    每步先给所有进程发局面、再统一读动作，让各个 bot 的思考时间互相重叠。
    """

    def __init__(self, specs: dict[int, OpponentSpec], num_games: int):
        self.specs = dict(specs)
        self.num_games = num_games
        self.procs: dict[int, tuple[BotProcess, BotProcess]] = {}
        self.start_all()

    def start_all(self) -> None:
        self.close_all()
        for game, spec in self.specs.items():
            self._start(game, spec)

    def _start(self, game: int, spec: OpponentSpec) -> None:
        p0 = BotProcess(spec.exes[0], 0)
        p1 = BotProcess(spec.exes[1], 1)
        p0.start()
        p1.start()
        self.procs[game] = (p0, p1)

    def restart(self, game: int) -> None:
        if game in self.procs:
            for p in self.procs[game]:
                p.close()
        self._start(game, self.specs[game])

    def send(self, raw_obs) -> None:
        for game, (p0, p1) in self.procs.items():
            p0.send(format_obs(raw_obs[game, 2]))
            p1.send(format_obs(raw_obs[game, 3]))

    def recv(self):
        acts = np.zeros((self.num_games, 4, 5), dtype=np.int64)
        for game, (p0, p1) in self.procs.items():
            for slot, proc in ((2, p0), (3, p1)):
                action = proc.recv()
                if action is not None:
                    acts[game, slot] = action
        return acts

    def close_all(self) -> None:
        for pair in self.procs.values():
            for p in pair:
                p.close()
        self.procs.clear()
