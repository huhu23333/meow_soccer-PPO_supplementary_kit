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
- 本文件按 kit/soccer.hpp 和 kit/arena_soccer.cpp 实现选手协议（7 行 header、每步 6 行局面、1 行动作）；
  物理由 kit 的 soccer_env 推进（env.raw / env.step_raw）。随包外部程序用于 Linux；每步独立计时，
  两步间允许训练器暂停。整场比赛的墙钟终止与线上沙箱由比赛裁判负责。
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import select
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

if __package__:
    from .config import KIT, ROOT
else:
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
STALL_STEPS = int(_LIMITS["stall_steps"])
_STEP_MS = int(_LIMITS["step_cpu_ms"])
_FIRST_MS = int(_LIMITS["first_cpu_ms"])
_MSG_MAX = 255
_STEP_WALL = _LIMITS["step_wall_ms"] / 1000
_FIRST_WALL = _LIMITS["first_wall_ms"] / 1000
_MATCH_CPU_MS = _LIMITS["match_cpu_limit_sec"] * 1000
_MAX_TIMEOUTS = int(_LIMITS["max_timeouts"])
_MAX_LINE_BYTES = 1000
_MAX_STDOUT_BYTES = 8 * 1024 * 1024
_ACTION_ABS_MAX = 10**9
_ACTION_LINE = re.compile(rb"[ \t\r]*[+-]?[0-9]+(?:[ \t\r]+[+-]?[0-9]+){4}[ \t\r]*")
_GET_CPU_CLOCK = getattr(ctypes.CDLL(None), "clock_getcpuclockid", None) if os.name == "posix" else None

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
        f"{_STEPS} {STALL_STEPS} {_MSG_MAX}\n"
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


def _bot_command(exe: str) -> list[str]:
    if not sys.platform.startswith("linux"):
        return [exe]
    # 与本地裁判一样在 exec 前为子进程设置 rlimit。父进程事后 prlimit
    # 会与 exec 重设栈上限竞争；训练器有线程，不能在 preexec_fn 中调用 Python。
    # 参数单独传递；exec 后仍是同一 PID。宿主已有较低硬限制时保留它。
    limits_and_exec = (
        'ulimit -v "$1"\n'
        'ulimit -s "$2"\n'
        'ulimit -t "$3"\n'
        'ulimit -c 0\n'
        'ulimit -f 0\n'
        'ulimit -n 64\n'
        'exec "$4"'
    )
    cpu_seconds = max(5, math.ceil(_MATCH_CPU_MS / 1000) + 5)
    return [
        "/bin/sh", "-c", limits_and_exec, "soccer-bot",
        str(_LIMITS["mem_mb"] * 1024), str(_LIMITS["stack_mb"] * 1024), str(cpu_seconds), exe,
    ]


def _wait_pipe(fd: int, event: int, deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False
    poller = select.poll()
    poller.register(fd, event)
    return bool(poller.poll(math.ceil(remaining * 1000)))


class BotProcess:
    """一个比赛席位的独立进程、协议缓冲及预算。退场后该席位持续填零。"""

    def __init__(self, exe: str, idx: int):
        self.exe = exe
        self.idx = idx
        self.proc: subprocess.Popen | None = None
        self.dead = True
        self.status = "closed"
        self.buf = b""

    def start(self) -> None:
        self.close()
        self.step_index = 0
        self.timeouts = 0
        self.stdout_bytes = 0
        self.total_cpu_ms = 0.0
        self._cpu_before = 0.0
        self._cpu_clock = None
        try:
            self.proc = subprocess.Popen(
                _bot_command(self.exe), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                bufsize=0, env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
            )
            os.set_blocking(self.proc.stdin.fileno(), False)
            os.set_blocking(self.proc.stdout.fileno(), False)
            clock = ctypes.c_int()
            if _GET_CPU_CLOCK is not None and _GET_CPU_CLOCK(self.proc.pid, ctypes.byref(clock)) == 0:
                self._cpu_clock = clock.value
        except OSError as exc:
            self._retire("start_fail")
            warnings.warn(f"外部 bot 启动失败，IDX {self.idx} 本局退场：{self.exe}（{exc}）", stacklevel=2)
            return
        self.dead = False
        self.status = "ok"
        self._wall_before = time.monotonic()
        self._deadline = self._wall_before + _FIRST_WALL
        if not self._write(protocol_header(self.idx)):
            self._retire("header_write_failed")

    def _cpu_ms(self) -> float:
        if self._cpu_clock is not None:
            try:
                return time.clock_gettime_ns(self._cpu_clock) / 1_000_000
            except OSError:
                pass  # 子进程已经退出，沿用裁判最后一次取得的累计 CPU。
        return self.total_cpu_ms

    def _write(self, text: str) -> bool:
        fd = self.proc.stdin.fileno()
        data = memoryview(text.encode("ascii"))
        while data and time.monotonic() < self._deadline:
            try:
                count = os.write(fd, data)
            except BlockingIOError:
                if _wait_pipe(fd, select.POLLOUT, self._deadline):
                    continue
                return False
            except OSError:
                return False
            if count == 0:
                return False
            data = data[count:]
        return not data

    def send(self, text: str) -> None:
        if self.dead:
            return
        first = self.step_index == 0
        self._cpu_before = 0.0 if first else self._cpu_ms()
        self._wall_before = time.monotonic()
        self._deadline = self._wall_before + (_FIRST_WALL if first else _STEP_WALL)
        if not self._write(text):
            if self._cpu_ms() > _MATCH_CPU_MS:
                self._retire("match_cpu_limit")
            else:
                self._retire("lost" if time.monotonic() >= self._deadline else "crash")

    def _read_line(self) -> bytes | None:
        fd = self.proc.stdout.fileno()
        while True:
            line, sep, rest = self.buf.partition(b"\n")
            # CRLF 的末尾 CR 不计入 1000 字节，也可能在下一个读取块才收到 LF。
            size = len(line) - int(line.endswith(b"\r"))
            if size > _MAX_LINE_BYTES:
                return self._retire("output_limit")
            if sep:
                self.buf = rest
                if line.strip(b" \t\r"):
                    return line
                continue
            if not _wait_pipe(fd, select.POLLIN, self._deadline):
                return self._retire("lost")
            try:
                chunk = os.read(fd, 2048)
            except BlockingIOError:
                continue
            except OSError:
                return self._retire("crash")
            if not chunk:
                return self._retire("crash")
            self.stdout_bytes += len(chunk)
            if self.stdout_bytes > _MAX_STDOUT_BYTES:
                return self._retire("output_limit")
            self.buf += chunk

    def recv(self) -> list[int] | None:
        """读取本步第一个非空回复。故障返回 None，由 ExternalBots 填零。"""
        if self.dead:
            return None
        limit_ms = _FIRST_MS if self.step_index == 0 else _STEP_MS
        self.step_index += 1
        line = self._read_line()
        if line is None:
            return None
        cpu_after = self._cpu_ms()
        step_cpu = cpu_after - self._cpu_before
        if step_cpu < 0:
            step_cpu = (time.monotonic() - self._wall_before) * 1000
        self.total_cpu_ms = max(self.total_cpu_ms + step_cpu, cpu_after)
        if self.total_cpu_ms > _MATCH_CPU_MS:
            return self._retire("match_cpu_limit")
        if step_cpu > limit_ms:
            self.timeouts += 1
            if _MAX_TIMEOUTS > 0 and self.timeouts >= _MAX_TIMEOUTS:
                self._retire("timeout_limit")
            return None
        if _ACTION_LINE.fullmatch(line) is None:
            return None
        values = []
        for token in line.split():
            # 官方允许任意多个前导零。只将有效数字转为 int，避免依赖解释器的十进制位数上限。
            digits = token.lstrip(b"+-0")
            if len(digits) > 10:
                return None
            value = int(digits or b"0")
            if value > _ACTION_ABS_MAX:
                return None
            values.append(-value if token.startswith(b"-") else value)
        return values

    def _retire(self, reason: str) -> None:
        self.status = reason
        self.close()

    def close(self) -> None:
        self.dead = True
        self.buf = b""
        proc, self.proc = self.proc, None
        if proc is not None:
            with proc:  # Popen 的上下文同时关闭两端管道并 wait，回收已崩溃的进程。
                proc.kill()


class ExternalBots:
    """跨局并行，同一局内按裁判顺序逐人发送局面、等待读取动作。"""

    def __init__(self, specs: dict[int, OpponentSpec], num_games: int):
        self.specs = dict(specs)
        self.num_games = num_games
        self.procs: dict[int, tuple[BotProcess, BotProcess]] = {}
        self._pool = None
        self._pending = {}
        self.start_all()

    def start_all(self) -> None:
        self.close_all()
        try:
            for game, spec in self.specs.items():
                self._start(game, spec)
            if self.procs:
                self._pool = ThreadPoolExecutor()
        except BaseException:
            self.close_all()
            raise

    def _start(self, game: int, spec: OpponentSpec) -> None:
        pair = (BotProcess(spec.exes[0], 0), BotProcess(spec.exes[1], 1))
        self.procs[game] = pair
        try:
            for bot in pair:
                bot.start()
        except BaseException:
            for bot in pair:
                bot.close()
            raise

    def restart(self, game: int) -> None:
        pending = self._pending.pop(game, None)
        if pending is not None:
            pending.result()
        for bot in self.procs.pop(game, ()):
            bot.close()
        self._start(game, self.specs[game])

    @staticmethod
    def _play_step(pair, observations):
        actions = []
        for bot, observation in zip(pair, observations):
            bot.send(observation)
            actions.append(bot.recv())
        return actions

    def send(self, raw_obs) -> None:
        if self._pending:
            raise RuntimeError("请先用 recv() 取回上一步的外部对手动作")
        for game, pair in self.procs.items():
            observations = (format_obs(raw_obs[game, 2]), format_obs(raw_obs[game, 3]))
            self._pending[game] = self._pool.submit(self._play_step, pair, observations)

    def recv(self):
        acts = np.zeros((self.num_games, 4, 5), dtype=np.int64)
        for game, result in self._pending.items():
            for slot, action in enumerate(result.result(), start=2):
                if action is not None:
                    acts[game, slot] = action
        self._pending.clear()
        return acts

    def close_all(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._pending.clear()
        for pair in self.procs.values():
            for bot in pair:
                bot.close()
        self.procs.clear()
