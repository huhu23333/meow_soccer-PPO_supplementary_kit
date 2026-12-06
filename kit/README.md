# 2v2 足球排位赛 · 选手包

> **第一次使用请先运行一次初始化构建命令！**
> 本选手包为纯源码分发，未附带预编译二进制文件。解压后请先在选手包根目录执行：
>
> ```bash
> python build.py --init
> ```
>
> 该命令会用本机 `g++` 编译：
> 1. 本地裁判（`build/arena_soccer`）
> 2. 三档官方陪练（`build/baseline`、`build/midfield`、`build/sparring`）
> 3. 高速批量训练环境动态库（`build/soccer_env.dll` / `build/libsoccer_env.so` / `build/libsoccer_env.dylib`）

---

## 快速上手（写规则 / 搜索 Bot）

1. **首次初始化编译**（只需运行一次）：
   ```bash
   python build.py --init
   ```
2. **编写或修改自己的程序**：起步模板是 `template.cpp`（复制一份 `player.cpp` 改写）。
   - 你的 1 份 C++17 源码会分别启动 **2 个独立进程**控制本队 0 号（前锋/开球位）与 1 号（后卫）球员，通过开局第 7 行 `IDX`（`0` 或 `1`）区分角色。
   - 源码硬上限：**262,144 个 Unicode 字符** 且 **≤ 1 MiB UTF-8 字节**。既可以写规则/搜索算法，也可以把神经网络权重内嵌进源码。
3. **本地编译与源码检查**：
   ```bash
   python build.py player.cpp
   ```
4. **本地对打三档陪练并保存回放**：
   ```bash
   python play.py player.cpp --opp baseline --replay out.txt
   python play.py player.cpp --opp midfield --seed 42 --replay out.txt
   python play.py player.cpp --opp sparring --swap
   ```
   用浏览器直接打开 `viewer.html`，把 `out.txt` 拖进去即可离线看回放。
5. **本地一键模拟线上体检**（与线上 `compile_preflight` 同款两局 200 步自检，对手 `baseline`）：
   ```bash
   python play.py player.cpp --preflight
   ```

---

## 训练 AI 并把权重打包进单文件 C++

选手包 `train/` 目录内置了高速批量训练环境与权重打包工具（不含任何特定算力平台运维脚本，可在本机 CPU/GPU 或任意服务器上使用）：

1. **2 秒冒烟验证环境 + 权重打包 + 本地体检**（只需 `numpy`，无需 PyTorch）：
   ```bash
   python train/train_example.py --random-export --out player_nn.cpp
   ```
2. **跑最小强化学习示例**（需安装 `pip install torch`）：
   ```bash
   python train/train_example.py --minutes 2 --games 32 --threads 4 --out player_nn.cpp
   ```
   脚本会调用 C++ 高速批量环境 `SoccerEnv`（物理与裁判逐位一致，支持并行数十上百局和内置陪练对手 `roles` / `baseline` / `midfield` / `sparring`），训练结束后自动通过 `train/pack_tensors.py` 把权重编码为 Base85 + 逐行 int8（约 1.25 字符/参数，单文件可装 18～20 万参数）注入 `train/infer_template.cpp`，并跑一遍 `play.py --preflight`。
3. **打包你自己的权重（`.npz` → 单文件 `.cpp`）**：
   ```bash
   python train/pack_tensors.py --template train/infer_template.cpp --weights my_weights.npz --out player.cpp --enc i8 --inline-nnfeat
   ```
   你也可以在 Python 中直接调用 `from train.pack_tensors import export_source`，自由替换网络结构、特征（`env.raw()`）与动作空间（`env.step_raw()`）。

---

## 命令行试打与提交上榜

先在网站 Studio 页面用 GitHub 登录生成个人 Token（`meow_...`），设好环境变量 `MEOW_TOKEN`：

```bash
python rank_cli.py me --game soccer_2v2
python rank_cli.py opponents --game soccer_2v2
python rank_cli.py test player.cpp --game soccer_2v2 --opp ai:soccer:midfield
python rank_cli.py submit player.cpp --game soccer_2v2 --note "v1 起步版" --wait
python rank_cli.py board --game soccer_2v2 --around-me
python rank_cli.py matches --game soccer_2v2 --mine --page 1
python rank_cli.py replay <match_id> -o match.txt
python rank_cli.py logs <match_id>
```

---

## 包内文件一览

| 文件 | 用途 |
|---|---|
| `README.md` | 本说明 |
| `RULES.md` | 2v2 足球完整物理与协议规则 |
| `REPLAY_FORMAT.md` | `SOCCER2V2-REPLAY 2` 回放格式说明 |
| `AGENTS.md` | 给 AI Agent 的排位 API 说明书 |
| `soccer.hpp` | 权威物理与协议 C++17 头文件（与线上裁判逐位一致） |
| `arena_soccer.cpp` | 本地/线上同源裁判源码（由 `python build.py --init` 编译） |
| `template.cpp` | 最小可编译规则起步模板 |
| `sparring/{baseline,midfield,sparring}.cpp` | 三档官方陪练源码（基准 / 中档 / 强） |
| `train/envlib.cpp`、`train/bots.hpp`、`train/nnfeat.hpp` | 高速批量训练环境 C++ 源码、内置陪练与 48 维自带特征/动作解码 |
| `train/soccer_env.py` | 批量训练环境 Python 接口（`SoccerEnv`，仅依赖 `numpy`） |
| `train/pack_tensors.py` | 通用权重打包脚本（`i8`/`f16`/`f32` → Base85 注入单文件 C++，自动查 262,144 字上限） |
| `train/infer_template.cpp` | 配套的神经网络推理单文件模板（`//@@NNFEAT@@` + `//@@WEIGHTS@@`） |
| `train/train_example.py` | 最小端到端训练与导出示例（含 `--random-export` 纯 NumPy 冒烟模式） |
| `build.py` | 一键初始化编译裁判/陪练/训练环境、校验源码上限并编译选手源码 |
| `play.py` | 本地对战、换边对打、本地体检脚本 |
| `rank_cli.py` | 排位赛命令行工具（所有示例均显式带 `--game soccer_2v2`） |
| `viewer.html` | 离线 2D 回放查看器（浏览器直接打开） |
| `config.json` | 与线上一致的编译参数、时限与服务器配置 |

---

## 常见问题

- **提示找不到 `arena_soccer`、陪练或 `soccer_env` 动态库**：请先在选手包根目录运行 `python build.py --init`。
- **依赖**：Python 3.9+（核心对战/提交仅用标准库；训练工具需 `numpy`，跑示例 PPO 另需 `torch`）与支持 C++17 的 `g++`（Linux / macOS / Windows w64devkit 或 MSYS2）。macOS 上 `build.py` 会自动去掉 `-static`，若编译器无 OpenMP 也会自动回退为单线程编译 `libsoccer_env.dylib`。
