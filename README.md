# Soccer 2v2 训练工作区

本仓库在官方 2v2 足球 kit（`kit/`）之上，增加了可配置的 PPO 训练、双队友通信/循环策略训练、
多对手配组，以及 `.pt -> player.cpp` 导出工具。**`kit/` 保持原样，没有被修改**；
训练和评测都复用 kit 的 `soccer_env`、协议和 `nnfeat` 特征。

> 更短的一页式说明见 [SUMMARY.md](SUMMARY.md)；规则/提交接口以 [kit/AGENTS.md](kit/AGENTS.md) 和
> [kit/RULES.md](kit/RULES.md) 为准。

## 目录结构

~~~text
.
├── kit/                     # 官方选手包（只读；规则/协议/env/编译/本地对战/提交 CLI）
├── ep8_bots/                # 第 8 集官方 bot 可执行文件（team* / baseline / midfield / sparring）
├── ep13_bots/               # 第 13 期官方 bot 可执行文件（ep13_*）
└── training/
    ├── config.py            # 唯一参数入口；按“共用 / 仅前馈 PPO / 仅 TBPTT”分区
    ├── models.py            # 前馈与手写单步循环模型（按名字注册）
    ├── wrapper.py           # Wrapper（前馈）与 TeamLSTMWrapper（双队友整体 + 消息）
    ├── reward.py            # 每步训练奖励的输入、默认公式及自定义函数注册表
    ├── opponents.py         # 35 个对手名的解析、外部 bot 进程驱动、协议实现
    ├── checkpoint_io.py     # 检查点与导出文件的原子写入
    ├── ppo_soccer_ff.py     # 普通 PPO：每名球员独立前馈策略（无 BPTT）
    ├── ppo_soccer_tbptt.py  # 双队友整体 + 消息通信 + 可选截断 TBPTT
    └── export_player.py     # .pt -> 可提交的单文件 C++17 player.cpp
~~~

训练脚本都不接收命令行参数，只读 `training/config.py` 里的 `CONFIG`；所有路径按文件位置解析，
可以从任意工作目录运行。

## 环境准备

- Python 3.10+、PyTorch、numpy、tensorboard；
- 仓库自带的 `ep8_*` 和 `ep13_*` 外部陪练是 Linux x86-64 可执行程序，内置对手直接使用本机编译的环境库；
- 本地编译/对战/导出需要 g++（C++17）；
- 首次使用先初始化官方 kit（编译裁判、陪练和 `libsoccer_env`）：

~~~bash
python kit/build.py --init
~~~

初始化后可从仓库根目录运行模板回归测试。

~~~bash
python3 -m unittest discover -s training/tests -v
~~~

## 快速开始

1. 编辑 `training/config.py`。至少确认：
   - `num_games` 与 `train_opp_games` 之和相等；
   - 首次训练/换训练器时把 `resume_from` 置为 `""`；
   - TBPTT 版本与普通 PPO 版本的检查点格式不同，不要混用 `resume_from`；
   - 当前仓库的 config 是**演示配置**：训练只用 3 个内置 bot（roles/baseline/midfield），
     评测只取 `builtin_baseline`；具体局数与分配看 `num_games/train_opp_games`，
     完整 35 个可选对手见 `training/opponents.py` 开头。
2. 普通 PPO（前馈、每名球员独立策略）：

~~~bash
python training/ppo_soccer_ff.py
~~~

3. 双队友整体训练 + 消息/循环策略（可选截断 TBPTT）：

~~~bash
python training/ppo_soccer_tbptt.py
~~~

4. 训练产物在 `training/checkpoints/`（文件名见下），TensorBoard 在 `training/runs/`：

~~~bash
tensorboard --logdir training/runs
~~~

5. 把检查点导出成可直接提交的 C++：

~~~bash
python training/export_player.py   --checkpoint training/checkpoints/<xxx>.pt   --out player.cpp --enc f16
python kit/build.py player.cpp -o build/player
python kit/play.py player.cpp --preflight
~~~

提交方式、Token、线上接口见 `kit/AGENTS.md` / `kit/README.md`。

## 配置分区

`training/config.py` 用注释分成三块：

- **共用参数**：实验/seed、`num_games`、`threads`、对手列表与每对手局数、`reward_fn`、`reward_shaping`、
  `total_timesteps`、PPO 超参（`learning_rate`、`num_steps`、`gamma`、`gae_lambda`、
  `num_minibatches`、`update_epochs`、`clip_coef` 等）、评测、日志、检查点；
- **仅普通 PPO（`ppo_soccer_ff.py`）**：`actor_model`、`critic_model`（任意内置模型名）；
- **仅 TBPTT（`ppo_soccer_tbptt.py`）**：`player0_model`、`player1_model`、
  `player0_msg_dim`、`player1_msg_dim`、`share_teammate_network`，`critic0_model`、`critic1_model`、
  `share_teammate_critic`（任意内置模型名），以及 `use_tbptt`、`sequence_length`、`chunk_stride`、
  `initial_steps`、`burn_in`。

## 对手

`training/opponents.py` 开头有完整可复制列表，共 35 个：

| 前缀 | 数量 | 含义 |
|---|---|---|
| `builtin_*` | 4 | 走 kit 内置实现（`builtin_roles/baseline/midfield/sparring`），最快，无子进程 |
| `ep8_*` | 16 | `ep8_bots/` 下的第 8 集 bot：`ep8_team1_a` … `ep8_team6_b`、`ep8_baseline/midfield/sparring`；`ep8_roles` 没有对应可执行文件，复用内置 roles |
| `ep13_*` | 15 | `ep13_bots/` 下的第 13 期 bot，一份程序同时打两个位置 |

训练时按 `train_opponents` / `train_opp_games` 把 `num_games` 局分给多个对手；
评测对 `eval_opponents` 里每个对手各打 `eval_games` 局。外部 bot 进程由 Python 侧按
`kit/RULES.md` 的选手协议驱动，物理仍由 `soccer_env` 计算。

## 自定义训练奖励

在 `training/reward.py` 中实现 `fn(step: RewardStep, shaping: float) -> np.ndarray`，把函数登记到 `REWARD_FUNCTIONS`，再将 `Config.reward_fn` 设为对应名称。默认名称为 `"default"`，奖励由进球或失球、球向对方球门的推进量、球员接近球的距离变化组成。最后一项乘以 `reward_shaping`，重新摆球时为零。

每一步，函数收到以下 NumPy 数组。`G` 是并行局数，输入按只读数据使用。

| `RewardStep` 字段 | 形状 | 含义 |
|---|---|---|
| `obs`、`next_obs` | `(G, 2, 48)` | A 队两名球员执行动作前后的官方特征。终局时 `next_obs` 已是新一局的开球观测 |
| `actions` | `(G, 2, 2)` | A 队两名球员本步选择的移动、踢球离散索引 |
| `kit_rewards` | `(G, 4, 3)` | 四名球员的官方分量，依次为进球或失球、球的推进量、有效踢球标记。前两名为 A 队 |
| `done`、`repositioned` | `(G,)` | 布尔标记，前者表示终局，后者表示进球、僵局或换局导致重新摆球 |
| `score` | `(G, 2)` | `done` 为真的行给出刚结束那一局的 A、B 队比分 |

例如，以下函数分别计算两名球员的进球和有效踢球奖励。将它添加到 `training/reward.py` 的注册表定义之后，再把配置里的 `reward_fn` 设为 `"goals_and_kicks"`。

~~~python
def goals_and_kicks(step: RewardStep, shaping: float) -> np.ndarray:
    players = step.kit_rewards[:, :2]
    return players[..., 0] + shaping * players[..., 2]


REWARD_FUNCTIONS["goals_and_kicks"] = goals_and_kicks
~~~

返回值形状为 `(G, 2)`，每名球员一个有限数值。前馈 PPO 用各自的奖励计算优势，双队友 PPO 用同一局两人的平均奖励计算队伍优势。胜平负和进失球评测直接读取官方终局比分。也可以在启动脚本中导入 `training.reward.REWARD_FUNCTIONS` 后注册函数。检查点保存奖励名称，续训时需要注册对应实现。

## 模型与包装器

- **统一模型接口**（`models.py`）：
  ```python
  build_model(name, in_dim, out_dim, out_std=1.0, msg_dim=0)
  model(x, state=None) -> (out, msg, new_state)
  ```
  `out` 是动作 logit 或价值；`msg` 在 `msg_dim=0` 时为空张量；`state` 和 `new_state` 都是张量列表，
  列表元素形状为 `(B, 宽度)`，外部按列表处理，不区分每个张量的语义。
- 内置模型：`mlp`、`mlp_shallow`、`linear`（`STATE_SIZES = []`）；`lstm`、`lstm_small`
  （`STATE_SIZES = [128, 128]` 或 `[64, 64]`，手写单步 LSTM，不用 torch 内置 RNN）。
- **Actor/Critic、两种模式、各模型名都通用**：Actor 输出 `out_dim=58`，消息维度由
  `player0_msg_dim` / `player1_msg_dim` 决定；Critic 输出 `out_dim=1, msg_dim=0`。
  - 无状态模型放进 TBPTT：`STATE_SIZES = []`，状态列表不占槽位，只看当前输入；
  - 有状态模型放进普通 PPO：普通 PPO 每次传空状态列表，模型从固定零状态开始；
  - 内置 Critic 和普通 PPO 的 Actor 默认使用 `msg_dim=0`，返回空的 `msg` 张量。
- **内置 `msg` 输出**仅用于需要跨时间步反向传播（BPTT）的队友消息，使后续时间步的损失能沿消息传回发送方。
  若要单独训练不依赖 BPTT 的消息，可在 Actor 的普通输出头 `out` 中追加消息维度，在自定义 wrapper 中拆分动作 logits 和消息输出，并将消息接入对应的训练目标。
- `player0_msg_dim` 表示 0 号球员发给 1 号 Actor 和 1 号 Critic 的消息维度；`player1_msg_dim` 表示
  1 号球员发给 0 号 Actor 和 0 号 Critic 的消息维度。维度为 0 时关闭该方向的内置消息通道。
  两个方向可以不同，非零时输入维度分别为 `48 + player1_msg_dim` 与 `48 + player0_msg_dim`。
- 普通 PPO 的 `Wrapper` 不维护跨步状态；TBPTT 的 `TeamLSTMWrapper` 按各模型 `STATE_SIZES` 和
  非零消息槽位构造状态列表，统一处理清零、按局索引、burn-in 重放和 BPTT。
- `TeamLSTMWrapper.information_paths()` 返回模型间的跨步信息边和有状态模型；
  `bptt_horizon()` 返回最大回看步数，存在循环状态或消息环时返回 None。
- Actor 和 Critic 的配置：`player0/1_model` + `share_teammate_network`；
  `critic0/1_model` + `share_teammate_critic`。value 取两个队友 Critic 输出的平均。
- `share_*` 为 `True` 时要求两个对应模型名相同，并且两个消息维度相同；
  不同名或消息维度不同会直接拒绝运行，需要把对应 share 设为 `False`。

### 给 wrapper 增加监督损失

在包装器子类中实现 `supervised_losses(self, obs, action, actor_out, value)`，返回 `{名称: 损失张量}`。钩子复用 PPO 更新时的前向计算，`actor_out` 包含完整的普通输出头。可以在同一个字典中返回多项，并在每项上乘以需要的系数。默认返回空字典。

| 钩子输入或返回值 | 前馈 `Wrapper` | 双队友 `TeamLSTMWrapper` |
|---|---|---|
| `obs`、`action` | `(B, 48)`、`(B, 2)` | `(B, 2, 48)`、`(B, 2, 2)` |
| `actor_out`、`value` | `(B, D)`、`(B,)` | `(B, 2, D)`、`(B,)` |
| 每项损失 | 每名球员一个值，形状 `(B,)` | 每局一个值，形状 `(B,)`。两名球员各有误差时，在钩子中按队友维度归约 |

`D` 是 Actor 输出宽度。循环重放时 `B` 是当前分段的并行局数，无跨步依赖时会把时间和局数展平。每项使用与策略同设备的浮点张量，逐样本保留梯度。稀疏标签可用逐样本掩码；整步省略某个名称时，该步对这一项的贡献为零。标量会广播给每个样本，适合与样本无关的正则项。随样本变化的误差应保留样本维度，让训练器能在重叠分段中按覆盖次数加权。

例如，下面的前馈 wrapper 用第 59 个输出监督预测球员与球的归一化距离，前 58 个输出仍负责比赛动作。从仓库根目录运行这个 Python 示例即可使用自定义包装器。

~~~python
from training.ppo_soccer_ff import CONFIG, Wrapper, run


class DistanceWrapper(Wrapper):
    ACTOR_OUT_DIM = Wrapper.ACTOR_OUT_DIM + 1

    def supervised_losses(self, obs, action, actor_out, value):
        error = actor_out[:, -1] - obs[:, 26]
        return {"ball_distance": 0.1 * error.square()}


run(CONFIG, wrapper_factory=DistanceWrapper)
~~~

双队友训练同样接受 `run(cfg, wrapper_factory=MyTeamWrapper)`。可以在子类中扩展 `TeamLSTMWrapper.ACTION_DIM`，并用 `actor_out[..., -1]` 取两人的预测。若自行实现整个 `evaluate`，可通过可选的 `supervised_losses` 字段返回具名损失，其逐样本形状与 `logprob` 一致，分别为 `(B,)` 和 `(T, G)`。训练器把各项加入 PPO 目标一起反传，在 TensorBoard 的 `losses/supervised/<名称>` 记录实际参与优化的均值。采样、burn-in 和比赛推理只执行各自的前向计算。

## TBPTT

`ppo_soccer_tbptt.py` 的固定接口和消息流在 `TeamLSTMWrapper` 的 docstring 中说明。关键点：

- `state` 是张量列表，元素形状为 `(G, 宽度)`：
  依次拼接 Actor0、Actor1、Critic0、Critic1 的 `STATE_SIZES`，再拼接非零消息槽位；
  状态数量等于这些长度之和，不设上限；`done=1` 时自动清零该局状态；
- 训练时消息由 Actor 模型输出确定性产生，下一步喂给对应队友和 Critic；
- 训练器读取 `wrapper.bptt_horizon()` 自动收敛 BPTT 参数：
  - 全部模型无状态且无消息边时，使用整段展平计算，不做序列重放；
  - 有有限回看步数时，把分段长度限制在 `horizon + 1`，分段步长限制在不超过 horizon，
    burn-in 限制在不超过 horizon，开头密集分段关闭；
  - 存在循环状态或消息环时，保留用户配置的 `sequence_length`、`chunk_stride`、`initial_steps`、`burn_in`；
- `use_tbptt=False`：整个 `num_steps` 一次反传；
- `use_tbptt=True`：按 `sequence_length` 长度、`chunk_stride` 步长分段反传，段间 state detach，
  训练器保存预热起点的采样状态。`burn_in=0` 时直接使用该段起点的采样状态；大于 0 时先用当前网络无梯度重放前 `burn_in` 步。
  `chunk_stride` 等于 `sequence_length` 时各段首尾相接；小于该值时相邻段重叠，重叠步按覆盖次数分摊 loss 权重；
  要求 `1 <= chunk_stride <= sequence_length`；
- `initial_steps`：前若干步每一步都作为段起点，不按 `chunk_stride` 跨步，用于加强初始状态附近的分段覆盖；
  要求 `0 <= initial_steps <= num_steps`，设为 0 可关闭开头的密集分段；
- BPTT minibatch 按“局”划分，要求 `num_games % num_minibatches == 0`；
- 训练时使用连续消息。双向各 8 维的内置 LSTM 在确定性评测和 C++ 导出中都使用 1 字节 `MSG`，每一位表示一维消息的符号；
  `player0_msg_dim` / `player1_msg_dim` 取 8 以外数值时，当前不自动导出，需要自行实现转换。

## 检查点与续训

- 使用 `wrapper_factory` 添加了可训练参数时，续训传入相同的包装器构造器。
- 普通 PPO：`training/checkpoints/<exp_name>_iterNNNNNNN.pt`；
- TBPTT：`training/checkpoints/<exp_name>_lstm_iterNNNNNNN.pt`；
- 两个训练器格式不同：把 TBPTT 的 `resume_from` 指向普通 PPO 检查点会明确报错；
- 续训恢复模型、优化器、轮数和 `global_step`。改变并行局数或 rollout 长度后，从已有 `global_step` 计算剩余的完整批次和学习率进度。
- 续训从开球重新开始，环境、动作和洗牌种子由 `seed` 与断点的 `global_step` 派生。同一断点可复现，不同断点使用不同采样流；TBPTT 的 Actor/Critic 状态和消息从零开始。
- TBPTT 新版检查点使用统一模型接口（format 3），**旧版 TBPTT 检查点不再兼容**，
  需要重新训练；普通 PPO 与 TBPTT 检查点也互不通用；
- `training/runs`、`training/checkpoints`、`__pycache__`、`build` 已在 `.gitignore` 中。

## 导出 player.cpp

`training/export_player.py` 支持：

- 前馈 Wrapper：`mlp` / `mlp_shallow` / `linear`（只导出 actor，跳过 critic）；
- TeamLSTMWrapper：`lstm` / `lstm_small`（共享或分开网络均可；跳过 critic）；
- 内置导出器使用 58 维动作头。自定义 wrapper 扩展了 Actor 输出宽度时，提交需要对应的 C++ 转换；
- 其它模型组合（例如普通 PPO 选 LSTM actor、TBPTT 选 MLP actor）目前没有自动导出，
  需要自行实现转换；训练本身是支持的；
- 权重先量化为 `i8` / `f16` / `f32`，再按 **20 bit/UTF-8 字符**编码；
- 自动检查提交上限（262,144 字符 / 1 MiB UTF-8），超限会报错并建议 `--enc i8/f16`；
- 生成源码内联 `nnfeat.hpp`，包含协议主循环和动作解码，可直接提交。

**只适配这些内置模型/包装器**；自定义模型、自定义包装器，或改过
preprocess/postprocess/消息语义的包装器，需要自行实现转换（权重编码/解码代码可复用）。
更详细的可自定义点见 [SUMMARY.md](SUMMARY.md)。

# 第三方参考

PPO及带BPTT的PPO分别由 https://github.com/vwxyzjn/cleanrl 中的 `cleanrl/ppo_atari_envpool.py` 和 `cleanrl/ppo_atari_lstm.py` 作为模版改造而来。

## License

本仓库新增代码以 MIT 许可发布，见 [LICENSE](LICENSE)。官方 `kit/` 自带
[kit/LICENSE](kit/LICENSE)（同为 MIT）。
