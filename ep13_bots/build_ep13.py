#!/usr/bin/env python3
"""把第 13 期《训练 AI 踢足球》的全部官方 bot 编译成本机可执行文件。

官方 bot = 9 位训练选手 + 3 位手写对照组 + 三档内置陪练（baseline / midfield / sparring），共 15 份。

编译方式与 manual_supervised/soccer/bots/ 里的 ep8 官方 bot 完全一致：
  g++ -std=c++17 -O2 -static -s -ftemplate-depth=128 -fconstexpr-depth=128 \
      -fconstexpr-ops-limit=10000000 -fmax-errors=20 -fno-diagnostics-show-caret \
      -Werror=return-type ...

用法：
  python3 build_ep13.py --only all        # 编译全部 15 份
  python3 build_ep13.py --only train      # 只编译 9 位训练选手
  python3 build_ep13.py --only control    # 只编译 3 位手写对照组
  python3 build_ep13.py --only sparring   # 只编译三档陪练
  python3 build_ep13.py --only all --check-only   # 只校验源码哈希 / 字符数

产物输出到本脚本所在目录。源码只读，不会修改 arena-latest 里的任何文件。
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent            # ep13_bots/
WORKSPACE = HERE.parent                           # meow-ai-arena/
REPO = WORKSPACE / 'arena-latest'                 # 最新版 meow-ai-arena（git 6de12b7）
EP13 = REPO / 'soccer-train'
KIT = EP13 / 'workspace'                          # 含官方 soccer.hpp
EP8_SPARRING = REPO / 'soccer' / 'sparring'

# 与 manual_supervised/soccer/bots/ 的 ep8 官方 bot 相同的一套编译参数
FLAGS = [
    '-std=c++17', '-O2', '-static', '-s',
    '-ftemplate-depth=128', '-fconstexpr-depth=128', '-fconstexpr-ops-limit=10000000',
    '-fmax-errors=20', '-fno-diagnostics-show-caret', '-Werror=return-type',
]
CHAR_LIMIT = 262144
BYTE_LIMIT = 1048576

# 席位名 -> (源码相对 soccer-train 的路径, 源码应有 sha256)
TRAIN = {
    'astra':    ('bots/gpt-6.2-astra/player.cpp',        '5f9a980291aea46ab31c6ee48f5f811944b01bb6622eb53afde1ed977b786664'),
    'opus':     ('bots/claude-opus-5.5/player.cpp',      '644541fcd0cb9a60ce52619313c8bf7d323db8e110940e7e6ebb3de6fca8b44d'),
    'neon':     ('bots/gemini-4-neon/player.cpp',        'bec6455a4337c9b574eb3eacc5a926855dd957a26ea6eb3926bb4f4986d1bf15'),
    'qwen':     ('bots/qwen4-max-preview/player.cpp',    '6d3b619646193ddf79a1cbb7e0b234e33ff658d209d3b3da66a1e0005f7bfcc1'),
    'minimax':  ('bots/minimax-m4/player.cpp',           '02b4fe378c74c170bce6ae6803127960a5ebd26c7a2a1a4093ae058dd923ba45'),
    'deepseek': ('bots/deepseek-v4.1-flash/player.cpp',  'e8a934cd1c86656503c783a42c8c7d01500f9bca776cfec15a7683e9b6aa516b'),
    'kimi':     ('bots/kimi-k3.1-pro/player.cpp',        'b5cd0484b5ee8b77a948f1aeb7b1e060ec2cf08521394782528ce11ae0eeba8d'),
    'glm':      ('bots/glm-5.4/player.cpp',              '2ffcc2f0acf027540a9f0aa2eb74c0ac5d1686bbe6f588ab37df7017b6dc912f'),
    'doubao':   ('bots/doubao-seed-evolving/player.cpp', '2fe99648a53d6cb4b1d086bfe76237d256d10d4663c4003757a2edf8d89eb90c'),
}
CONTROL = {
    'ctl-astra':    ('control/gpt-6.2-astra/player.cpp',      '34033bd3eec71d5b228279b6a684ec4274cd65a0f304f8c1883e3f9611f7560f'),
    'ctl-neon':     ('control/gemini-4-neon/player.cpp',      'b4569de66bab7a3a87fba8ce27af216159e65a55ee3f25dd5ad91dbbcc00aea1'),
    'ctl-deepseek': ('control/deepseek-v4.1-flash/player.cpp','823b23ba1048cd1cf8b5a3e085d96b82eb193e14d08d3d7825467f7a586a45a5'),
}
# 三档陪练：编译期用 -DBOT_NAME=<变体> 包同一个 bot_main.cpp；两座共用同一程序
SPARRING = {
    'baseline':  'plan16',
    'midfield':  'plan32_b1.5',
    'sparring':  'pro_b0_n128',
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def find_compiler() -> str:
    for name in ('g++', 'clang++'):
        p = shutil.which(name)
        if p:
            return p
    raise SystemExit('找不到 C++ 编译器（g++ / clang++）')


def check_source(name: str, path: Path, expected_sha: str) -> bytes:
    if not path.is_file():
        raise SystemExit(f'[{name}] 找不到源码：{path}')
    data = path.read_bytes()
    sha = sha256_bytes(data)
    if sha != expected_sha:
        raise SystemExit(f'[{name}] 源码哈希不符：{path}\n  实际 {sha}\n  应为 {expected_sha}')
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise SystemExit(f'[{name}] 源码不是合法 UTF-8：{exc}')
    if len(text) > CHAR_LIMIT:
        raise SystemExit(f'[{name}] 源码 {len(text)} 字符，超过 {CHAR_LIMIT}')
    if len(data) >= BYTE_LIMIT:
        raise SystemExit(f'[{name}] 源码 {len(data)} 字节，超过 {BYTE_LIMIT}')
    return data


def compile_player(name: str, src: Path, out: Path) -> None:
    cmd = [find_compiler(), *FLAGS, f'-I{KIT}', str(src), '-o', str(out)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0 or not out.is_file():
        sys.stderr.write(r.stderr or r.stdout)
        raise SystemExit(f'[{name}] 编译失败（退出码 {r.returncode}）')
    out.chmod(0o755)
    print(f'  [OK] {name:<12s} {out.name:<14s} {out.stat().st_size:>9,d} B  sha256={sha256_file(out)[:16]}…  {time.time() - t0:.1f}s')


def compile_sparring(name: str, variant: str, out: Path) -> None:
    src = EP8_SPARRING / 'bot_main.cpp'
    if not src.is_file():
        raise SystemExit(f'找不到陪练源码：{src}')
    cmd = [find_compiler(), *FLAGS, f'-DBOT_NAME="{variant}"', src.name, '-o', str(out)]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=EP8_SPARRING, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0 or not out.is_file():
        sys.stderr.write(r.stderr or r.stdout)
        raise SystemExit(f'[{name}] 编译失败（退出码 {r.returncode}）')
    out.chmod(0o755)
    print(f'  [OK] {name:<12s} {out.name:<14s} {out.stat().st_size:>9,d} B  sha256={sha256_file(out)[:16]}…  {time.time() - t0:.1f}s')


def main() -> None:
    ap = argparse.ArgumentParser(description='编译第 13 期全部官方 bot')
    ap.add_argument('--only', choices=('all', 'train', 'control', 'sparring'), default='all')
    ap.add_argument('--check-only', action='store_true', help='只校验源码，不编译')
    args = ap.parse_args()

    if not REPO.is_dir():
        raise SystemExit(f'找不到最新版仓库：{REPO}')
    HERE.mkdir(parents=True, exist_ok=True)

    groups = []
    if args.only in ('all', 'train'):
        groups.append(('训练选手', TRAIN))
    if args.only in ('all', 'control'):
        groups.append(('手写对照组', CONTROL))

    for label, table in groups:
        print(f'== {label}（{len(table)}）==')
        for name, (rel, sha) in table.items():
            src = EP13 / rel
            data = check_source(name, src, sha)
            print(f'  [SRC] {name:<12s} {len(data):>7,d} B  {len(data.decode("utf-8")):>7,d} 字符  {rel}')
            if not args.check_only:
                compile_player(name, src, HERE / name)

    if args.only in ('all', 'sparring'):
        print(f'== 三档陪练（{len(SPARRING)}）==')
        for name, variant in SPARRING.items():
            src = EP8_SPARRING / 'bot_main.cpp'
            print(f'  [SRC] {name:<12s} BOT_NAME={variant:<12s} {src.relative_to(REPO)}')
            if not args.check_only:
                compile_sparring(name, variant, HERE / name)

    print('完成。')


if __name__ == '__main__':
    main()
