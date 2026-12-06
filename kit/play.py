#!/usr/bin/env python3
"""2v2 足球本地对战与模拟体检脚本。

首次使用前请先运行：
  python build.py --init

常用命令：
  python play.py player.cpp --opp baseline --replay out.txt
  python play.py player.cpp --opp midfield --seed 42 --swap
  python play.py player.cpp --opp other.cpp --games 2
  python play.py player.cpp --preflight
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from build import BUILD_DIR, EXE_SUFFIX, HERE, compile_cpp, effective_flags, load_config


def require_arena() -> Path:
    arena = BUILD_DIR / f"arena_soccer{EXE_SUFFIX}"
    if not arena.is_file():
        raise SystemExit(
            f"找不到已编译的本地裁判：{arena}\n"
            "请先运行一次初始化命令生成裁判与陪练：\n"
            "  python build.py --init"
        )
    return arena


def resolve_bot(spec: str, cfg: dict) -> tuple[str, Path]:
    levels = set(cfg.get("levels") or ["baseline", "midfield", "sparring"])
    if spec in levels:
        exe = BUILD_DIR / f"{spec}{EXE_SUFFIX}"
        if not exe.is_file():
            raise SystemExit(
                f"找不到已编译的陪练 {spec}：{exe}\n"
                "请先运行一次初始化命令生成裁判与陪练：\n"
                "  python build.py --init"
            )
        return spec, exe
    p = Path(spec)
    if p.suffix.lower() in (".cpp", ".cc", ".cxx"):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:10]
        out = BUILD_DIR / f"{p.stem}_{digest}{EXE_SUFFIX}"
        if not out.is_file():
            compile_cpp(p.resolve(), out, effective_flags(cfg), check_limits=True, cfg=cfg)
        return p.stem, out
    if p.is_file():
        return p.stem, p.resolve()
    raise SystemExit(f"找不到对手或源码文件：{spec}（可选陪练：{', '.join(sorted(levels))}，或传 .cpp / 可执行文件路径）")


def run_match(
    arena: Path,
    team_a: tuple[str, Path],
    team_b: tuple[str, Path],
    *,
    seed: int,
    first_kick: int = 0,
    steps: int = 1200,
    step_ms: int = 10,
    first_ms: int = 1000,
    replay: Path | None = None,
    retire_player: str | None = None,
) -> dict:
    na, ea = team_a
    nb, eb = team_b
    cmd = [
        str(arena),
        "--seed", str(seed),
        "--first-kick", str(first_kick),
        "--steps", str(steps),
        "--step-ms", str(step_ms),
        "--first-ms", str(first_ms),
        "--bot", str(ea), "--name", na,
        "--bot", str(ea), "--name", na,
        "--bot", str(eb), "--name", nb,
        "--bot", str(eb), "--name", nb,
        "--team-name", na, "--team-name", nb,
    ]
    if replay is not None:
        replay.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--replay", str(replay)])
    if retire_player:
        cmd.extend(["--retire-player", retire_player])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"裁判异常退出（{r.returncode}）：{r.stderr}")
    return json.loads(r.stdout)


def run_preflight(arena: Path, cand: tuple[str, Path], cfg: dict, step_ms: int) -> int:
    base = resolve_bot("baseline", cfg)
    fixtures = [
        ("stadium_smoke_200", 11011, 200, None),
        ("stadium_mirror_200", 17171, 200, "2@12"),
    ]
    ok = True
    for fid, seed, steps, retire in fixtures:
        res = run_match(arena, cand, base, seed=seed, steps=steps, step_ms=step_ms, retire_player=retire)
        s0 = res["seats"][0]
        bad = [f for f in s0.get("faults") or [] if f[1] in ("invalid", "bad_action")]
        passed = (not s0.get("retired")) and (not bad)
        status = "PASS" if passed else "FAIL"
        print(
            f"[{status}] {fid} (seed={seed}, steps={steps}): score={res['score']} "
            f"p50={s0['p50_step_ms']}ms p99={s0['p99_step_ms']}ms max={s0['max_step_ms']}ms "
            f"faults={len(s0.get('faults') or [])}",
            flush=True,
        )
        if not passed:
            ok = False
            if s0.get("faults"):
                print("  faults:", s0["faults"][:5])
            if s0.get("stderr"):
                print("  stderr:", s0["stderr"][:500])
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="2v2 足球本地对战脚本")
    parser.add_argument("bot", help="我方 .cpp 源码或可执行文件")
    parser.add_argument("--opp", default="baseline", help="对手：baseline | midfield | sparring 或 .cpp / 可执行文件")
    parser.add_argument("--seed", type=int, default=42, help="比赛种子（默认 42）")
    parser.add_argument("--games", type=int, default=1, help="局数（2 = 同种子换边各先手一局）")
    parser.add_argument("--swap", action="store_true", help="我方坐 B 队（右半场）")
    parser.add_argument("--steps", type=int, default=1200, help="步数（默认 1200）")
    parser.add_argument("--step-ms", type=int, default=10, help="每步 CPU 预算毫秒（默认 10）")
    parser.add_argument("--replay", help="保存回放路径（多局时自动附加 _g1/_g2）")
    parser.add_argument("--preflight", action="store_true", help="运行与线上相同的 2 局 200 步本地体检")
    args = parser.parse_args()

    cfg = load_config()
    arena = require_arena()
    me = resolve_bot(args.bot, cfg)

    if args.preflight:
        return run_preflight(arena, me, cfg, args.step_ms)

    opp = resolve_bot(args.opp, cfg)
    for gi in range(max(1, args.games)):
        swapped = args.swap ^ (gi % 2 == 1)
        seed = args.seed + (gi // 2)
        team_a, team_b = (opp, me) if swapped else (me, opp)
        rep = None
        if args.replay:
            rp = Path(args.replay)
            rep = rp if args.games == 1 else rp.with_stem(f"{rp.stem}_g{gi + 1}")
        res = run_match(arena, team_a, team_b, seed=seed, first_kick=0, steps=args.steps, step_ms=args.step_ms, replay=rep)
        sa, sb = res["score"]
        my_g, opp_g = (sb, sa) if swapped else (sa, sb)
        verdict = "胜" if my_g > opp_g else ("负" if my_g < opp_g else "平")
        my_s = res["seats"][1 if swapped else 0]
        print(
            f"第 {gi + 1} 局（seed={seed}, {'B队' if swapped else 'A队'}）: {verdict} {my_g}:{opp_g} "
            f"| p50={my_s['p50_step_ms']}ms p99={my_s['p99_step_ms']}ms max={my_s['max_step_ms']}ms "
            f"| faults={len(my_s['faults'])} | wall={res['wall_ms']:.0f}ms | digest={res['digest']}"
        )
        if rep:
            print(f"  回放已保存：{rep}（用 viewer.html 打开）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
