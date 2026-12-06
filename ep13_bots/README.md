# 第 13 期官方 bot 可执行文件（soccer-train · 2v2 简化足球）

本目录收录 **最新一期（第 13 期《训练 AI 踢足球》）全部 15 份官方 bot** 的 Linux x86-64 可执行文件，编译格式与 [`manual_supervised/soccer/bots/`](../manual_supervised/soccer/bots/) 中的第 8 集官方 bot 一致：**ELF 64-bit LSB executable, x86-64, statically linked, stripped**。

官方 bot 共 15 份：

- **9 位训练选手**（给 TPU、150 分钟训练后交卷）：`astra` `opus` `neon` `qwen` `minimax` `deepseek` `kimi` `glm` `doubao`
- **3 位手写对照组**（不给 TPU、同样 150 分钟纯写 C++）：`ctl-astra` `ctl-neon` `ctl-deepseek`
- **三档内置陪练**：`baseline`（基准） `midfield`（中档） `sparring`（强档）

## 来源

| 项 | 值 |
|---|---|
| 仓库 | `https://github.com/chen-006/meow-ai-arena` |
| 拉取方式 | `https_proxy=http://127.0.0.1:7897 git clone --depth 1 ...`，克隆到 `arena-latest/` |
| commit | `6de12b7f625d212222246ab9b8242f46b37446f5`（2026-12-06 05:59:01 +0000，`更新社区榜`） |
| 源码目录 | `arena-latest/soccer-train/`（bots/ 与 control/）；三档陪练复用 `arena-latest/soccer/sparring/` |
| 编译器 | `g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0` |

所有源码的 SHA-256 已对照第 13 期官方 `arena-latest/soccer-train/source_manifest.json` 校验通过；字符数均 ≤ 262,144（最大 kimi 259,513），字节数均 < 1 MiB。

## 文件清单

| 文件 | 类别 | 席位 / 模型 | 第 13 期正式名次 / BT | 大小 (B) | 源码 |
|---|---|---|---:|---:|---|
| `astra` | 训练 | GPT-6.2 Astra | #1 / +1703 | 1,389,496 | `bots/gpt-6.2-astra/player.cpp` |
| `opus` | 训练 | Claude Opus 5.5 | #4 / +1037 | 2,196,760 | `bots/claude-opus-5.5/player.cpp` |
| `neon` | 训练 | Gemini 4 Neon | #5 / +979 | 2,311,448 | `bots/gemini-4-neon/player.cpp` |
| `qwen` | 训练 | Qwen4-Max-Preview | #6 / +565 | 2,102,584 | `bots/qwen4-max-preview/player.cpp` |
| `minimax` | 训练 | MiniMax M4（补赛） | #7 / +523 | 2,131,192 | `bots/minimax-m4/player.cpp` |
| `deepseek` | 训练 | DeepSeek-V4.1-Flash | #8 / +229 | 2,086,136 | `bots/deepseek-v4.1-flash/player.cpp` |
| `kimi` | 训练 | Kimi K3.1 Pro | #9 / +201 | 2,221,336 | `bots/kimi-k3.1-pro/player.cpp` |
| `glm` | 训练 | GLM-5.4（重赛） | #11 / +48 | 2,176,280 | `bots/glm-5.4/player.cpp` |
| `doubao` | 训练 | 豆包 Seed Evolving（重赛） | #12 / −394 | 2,065,656 | `bots/doubao-seed-evolving/player.cpp` |
| `ctl-astra` | 手写对照 | GPT-6.2 Astra（手写） | #2 / +1537 | 1,284,824 | `control/gpt-6.2-astra/player.cpp` |
| `ctl-neon` | 手写对照 | Gemini 4 Neon（手写） | #3 / +1225 | 2,143,512 | `control/gemini-4-neon/player.cpp` |
| `ctl-deepseek` | 手写对照 | DeepSeek-V4.1-Flash（手写） | #10 / +95 | 1,963,480 | `control/deepseek-v4.1-flash/player.cpp` |
| `baseline` | 陪练 | 基准陪练（`plan16`） | 参照 / 0 | 2,008,344 | `soccer/sparring/bot_main.cpp` |
| `midfield` | 陪练 | 中档陪练（`plan32_b1.5`） | 参照 / +63 | 2,008,344 | `soccer/sparring/bot_main.cpp` |
| `sparring` | 陪练 | 强档陪练（`pro_b0_n128`） | 参照 / +299 | 2,008,344 | `soccer/sparring/bot_main.cpp` |

> 全量 SHA-256、源码哈希、编译命令见 [`MANIFEST.json`](MANIFEST.json)。

## 编译方式

```bash
# 前提：默认目录结构为  meow-ai-arena/{arena-latest,ep13_bots,manual_supervised,...}
cd /media/huhu233/Data2/AI2/meow-ai-arena
python3 ep13_bots/build_ep13.py --only all          # 编译全部 15 份
python3 ep13_bots/build_ep13.py --only all --check-only   # 只校验源码哈希/字符数
```

每份选手的编译命令（与第 8 集正式编译命令 / `manual_supervised/soccer/bots/` 的产物完全同一套参数）：

```
g++ -std=c++17 -O2 -static -s \
    -ftemplate-depth=128 -fconstexpr-depth=128 -fconstexpr-ops-limit=10000000 \
    -fmax-errors=20 -fno-diagnostics-show-caret -Werror=return-type \
    -I arena-latest/soccer-train/workspace <player.cpp> -o <name>
```

三档陪练：

```
cd arena-latest/soccer/sparring
g++ <同上参数> -DBOT_NAME="plan16"       bot_main.cpp -o baseline
g++ <同上参数> -DBOT_NAME="plan32_b1.5"  bot_main.cpp -o midfield
g++ <同上参数> -DBOT_NAME="pro_b0_n128"  bot_main.cpp -o sparring
```

编译脚本只读取 `arena-latest/` 源码，不会修改仓库；产物已 `chmod +x`。

## 怎么使用

第 13 期规则是"**一份程序同时控制本方两名球员**"：每局启动两个独立进程，分别以 `IDX=0`（前锋/开球位）与 `IDX=1`（后卫）运行**同一个可执行文件**。

- 和 `manual_supervised/soccer/bots/` 的 `(主程序, .partner)` 约定不同：**第 13 期的每份 bot 没有 `.partner`，两个座位都用同一个文件**。
  - 若训练环境要求传两个 exe 路径：`(path/to/ep13_bots/astra, path/to/ep13_bots/astra)` 即可。
  - 若沿用 `manual_supervised/soccer/training/opponents.py` 的 `TEAM_FILES` 写法，可加 `"ep13_astra": ("astra", None)`（`None` 表示两座共用 `astra`），并把该文件的 `BOTS_DIR` 指向本目录。
- 第 8 集 6 支终场战队（`team1_a` … `team6_b` 及所需 `.partner`）已存在于 `manual_supervised/soccer/bots/`，不属于第 13 期新产生的官方 bot，本目录不重复收录。

本地直接对局示例（用 `manual_supervised/soccer/kit/build/arena_soccer` 作裁判）：

```bash
./arena_soccer --seed 11011 --first-kick 0 --steps 200 --step-ms 10 --first-ms 1000 \
  --bot /abs/ep13_bots/astra --name astra --bot /abs/ep13_bots/astra --name astra \
  --bot /abs/ep13_bots/doubao --name doubao --bot /abs/ep13_bots/doubao --name doubao \
  --team-name astra --team-name doubao
```

## 验证结果

- **格式**：15/15 `file` 检查为 `ELF 64-bit LSB executable, x86-64, statically linked, stripped`（与参考目录一致）。
- **运行体检**：15/15 份都跑了 2 局 200 步（seed 11011；seed 17171 含对手 2 号球员第 12 步退场），共 30/30 局 `ok=true`、`faults=[]`、`retired=false`、进程退出码 0；单步 p99 最大 3.75 ms、单步最大 3.93 ms（均远低于 10 ms 预算）。
- **跨对局**（1200 步，双方均为真实 bot，0 faults）：`astra` 20:0 `doubao`；`deepseek` 0:0 `ctl-deepseek`；`minimax` 13:8 `sparring`。
- **工具链一致性**：三档陪练产物与 `manual_supervised/soccer/bots/` 对应文件**逐字节相同**（md5 全等，见 `MANIFEST.json` 的 `reference_equivalence`），证明编译器与参数同参考产物一致。
- **独立复核**：另由独立验证者重新核对官方清单、12 份交卷源码 SHA-256（对照 `source_manifest.json`）、三档陪练逐字节一致性及上述全部运行时测试，结论 **PASS**，未发现 fault / 超时 / 崩溃。

## 目录内容

| 文件 | 说明 |
|---|---|
| 15 个无后缀文件 | 上述官方 bot 可执行文件（直接运行，走 stdin/stdout 协议） |
| `build_ep13.py` | 可复现编译脚本（源码哈希校验 + 字符上限 + 官方编译参数） |
| `MANIFEST.json` | 来源 commit、编译参数、每份 bot 的源码/产物 SHA-256、陪练参考一致性 |
| `README.md` | 本文件 |
