# Soccer 2v2 训练工作区

本仓库在官方 2v2 足球 kit（`kit/`）之上，增加了可配置的 PPO 训练、双队友通信/循环策略训练、
多对手配组，以及 `.pt -> player.cpp` 导出工具。**`kit/` 保持原样，没有被修改**；
训练和评测共用 kit 的 `soccer_env` 原始协议。默认 wrapper 用官方 `nnfeat` 生成模型特征并解码动作，也可以替换为自定义输入和输出。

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
    ├── wrapper.py           # 原始观测的前处理、策略动作分组和五整数控制解码
    ├── kit_features.py      # 默认 wrapper 调用的官方 48 维特征转换
    ├── reward.py            # 每步训练奖励的输入、默认公式及自定义函数注册表
    ├── opponents.py         # 35 个对手名的解析、外部 bot 进程驱动、协议实现
    ├── checkpoint_io.py     # 检查点与导出文件的原子写入
    ├── ppo_core.py          # 两种训练器共用的 GAE、PPO 目标、KL 早停和梯度裁剪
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

默认 wrapper 首次转换原始观测时，会调用 C++17 编译器构建小型特征转换库，并缓存在 `training/build/`。覆盖 `preprocess` 的 wrapper 可直接使用自己的特征处理。

初始化后可从仓库根目录运行模板回归测试。

~~~bash
python3 -m unittest discover -s training/tests -v
~~~

## 快速开始

1. 编辑 `training/config.py`。至少确认：
   - `num_games` 与 `train_opp_games` 之和相等；
   - 首次训练/换训练器时把 `resume_from` 置为 `""`；
   - 续训使用同一训练器生成的原始协议 v4 检查点；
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
  `num_minibatches`、`update_epochs`、`clip_coef`、`value_clip_coef`、`target_kl` 等）、评测、日志、检查点；
- **仅普通 PPO（`ppo_soccer_ff.py`）**：`actor_model`、`critic_model`（任意内置模型名）；
- **仅 TBPTT（`ppo_soccer_tbptt.py`）**：`player0_model`、`player1_model`、
  `player0_msg_dim`、`player1_msg_dim`、`share_teammate_network`，`critic0_model`、`critic1_model`、
  `share_teammate_critic`（任意内置模型名），以及 `use_tbptt`、`sequence_length`、`chunk_stride`、
  `initial_steps`、`burn_in`、`refresh_recurrent_state`。

## PPO 更新

前馈 PPO 每名球员产生一个样本，双队友 PPO 每局产生一个联合策略样本。两个训练器共用以下计算规则。

- GAE 按每局的真实终止位置截断。在 rollout 结束且对局仍在进行时使用末状态的价值估计。价值目标使用原始优势加采样时的价值。
- 开启 `norm_adv` 时，在整份 rollout 上用总体标准差标准化一次策略优势。打乱样本、改变 minibatch 大小或 TBPTT 分段都复用这组数值。单样本 rollout 使用原优势。
- `clip_coef` 控制策略概率比。实现先根据优势符号在对数域选择裁剪边界，再计算策略目标，避免已经被裁剪的分支在反传中产生溢出。`clip_vloss=True` 时，Critic 使用独立的 `value_clip_coef`（默认 0.1），其单位与奖励相同。
- `target_kl` 默认关闭。设定后，每个完整 minibatch 在 Adam 更新前检查采样动作的平均近似 KL。超限时丢弃这一批梯度并结束该 rollout 的优化，之前成功的更新保留。双队友模式使用两名球员的联合对数概率，重叠段按覆盖次数分摊。该阈值衡量检查时的策略漂移。
- TensorBoard 的 `charts/optimizer_steps` 是本轮实际执行的 Adam 步数。`losses/approx_kl`、`losses/clipfrac`、策略、价值、熵和监督指标按已接受的样本数取平均。发生早停时，`losses/stop_kl` 单独记录触发停止的批次。优化目标或参数梯度出现非有限值时会报告错误，避免把坏梯度写入 Adam。

整批优势标准化可对照 OpenAI Baselines 的 `baselines/ppo1/pposgd_simple.py`，裁剪价值损失可对照 `baselines/ppo2/model.py`（本次参考版本 `ea25b9e`）。按局重放循环策略的参照是 CleanRL 的 `cleanrl/ppo_atari_lstm.py`（`fe8d8a0`）。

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
| `obs`、`next_obs` | `(G, 2, 30)` | A 队两名球员动作前后的官方原始 `int64` 观测。终局时 `next_obs` 已是新一局的开球观测 |
| `actions` | `(G, 2, 5)` | 提交给环境的 `AX AY KX KY MSG` 原始 `int64` 控制，数值为裁判限幅前的本席视角 |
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
- 默认 Actor 输出 `out_dim=58`（9 种移动、49 种踢球），内置消息维度由
  `player0_msg_dim` / `player1_msg_dim` 决定；Critic 输出 `out_dim=1, msg_dim=0`。
  - 无状态模型放进 TBPTT：`STATE_SIZES = []`，状态列表不占槽位，只看当前输入；
  - 有状态模型放进普通 PPO：普通 PPO 每次传空状态列表，模型从固定零状态开始；
  - 内置 Critic 和普通 PPO 的 Actor 默认使用 `msg_dim=0`，返回空的 `msg` 张量。
- **内置 `msg` 输出**仅用于需要跨时间步反向传播（BPTT）的队友消息，使后续时间步的损失能沿消息传回发送方。
  若要单独训练不依赖 BPTT 的消息，可在 Actor 的普通输出头 `out` 中追加消息维度，在自定义 wrapper 中拆分动作 logits 和消息输出，并将消息接入对应的训练目标。
- `player0_msg_dim` 表示 0 号球员发给 1 号 Actor 和 1 号 Critic 的消息维度；`player1_msg_dim` 表示
  1 号球员发给 0 号 Actor 和 0 号 Critic 的消息维度。维度为 0 时关闭该方向的内置消息通道。
  两个方向可以不同。每席的网络输入宽度为 wrapper 的 `INPUT_DIM` 加队友发来的消息维度，默认 `INPUT_DIM=48`。
- 普通 PPO 的 `Wrapper` 不维护跨步状态；TBPTT 的 `TeamLSTMWrapper` 按各模型 `STATE_SIZES` 和
  非零消息槽位构造状态列表，统一处理清零、按局索引、burn-in 重放和 BPTT。
- `TeamLSTMWrapper.information_paths()` 返回模型间的跨步信息边和有状态模型；
  `bptt_horizon()` 返回最大回看步数，存在循环状态或消息环时返回 None。
- Actor 和 Critic 的配置：`player0/1_model` + `share_teammate_network`；
  `critic0/1_model` + `share_teammate_critic`。value 取两个队友 Critic 输出的平均。
- `share_*` 为 `True` 时要求两个对应模型名相同，并且两个消息维度相同；
  不同名或消息维度不同会直接拒绝运行，需要把对应 share 设为 `False`。

### 自定义原始观测和动作

环境、采样、PPO 重放和确定性评测都使用官方 `SoccerEnv.raw()` 的观测。每席有 30 个 `int64` 字段，前 29 项是每帧协议，末项是开局头里的 `IDX`。每名球员都以自己向右进攻的视角观察和出招。

| Python 下标 | 内容 |
|---|---|
| `0:5` | `T LEFT MY_SCORE OPP_SCORE MATE_MSG`，最后一项是队友上一步发送的字节 |
| `5:9` | `BX BY BVX BVY` |
| `9:14`、`14:19`、`19:24`、`24:29` | 自己、队友、对手 0、对手 1 的 `X Y VX VY CD` |
| `29` | 本席的 `IDX`（0 或 1） |

`preprocess(raw_obs, device)` 决定模型特征和归一化。默认实现把 30 项原始数据转为官方的 48 维特征。改变特征宽度时，在前馈或双队友 wrapper 子类声明相应的 `INPUT_DIM`。

`policy_step(actor_out, policy_action=None, *, deterministic=False)` 定义动作分布、采样、确定性选择和每席的对数概率与熵。`decode_action(policy_action, raw_obs, *, message=None)` 把样本映射为 `AX AY KX KY MSG`，五项均为绝对值不超过 10⁹ 的整数，消息范围为 0–255。移动与踢球向量由裁判按比赛规则限幅。训练时 `act` 的 `action` 交给环境，`policy_action` 交给 `evaluate` 重算概率。训练器保留样本的形状与 dtype，支持标量、多分量和浮点采样。自定义 `act` 省略 `policy_action` 时，训练器使用原始五元控制作为重放样本。若整体覆盖 `postprocess`，请接收 `deterministic` 关键字，以便评测和采样共用同一动作布局。

以下前馈策略只看球相对自己的位置和队友的上一步消息。它用一个三分类分布控制向左、静止、向右，并把所选索引作为消息发给队友。双队友 wrapper 也可覆盖这三个方法，动作分布的批次维度包含两名球员。

~~~python
import torch
from torch.distributions import Categorical
from training.ppo_soccer_ff import CONFIG, Wrapper, run


class HorizontalWrapper(Wrapper):
    INPUT_DIM = 3
    ACTOR_OUT_DIM = 3

    def preprocess(self, obs, device=None):
        raw = torch.as_tensor(obs, device=next(self.parameters()).device if device is None else device)
        dx = (raw[..., 5] - raw[..., 9]).float() / 6000
        dy = (raw[..., 6] - raw[..., 10]).float() / 4000
        return torch.stack((dx, dy, raw[..., 4].float() / 255), dim=-1)

    def policy_step(self, actor_out, policy_action=None, *, deterministic=False):
        dist = Categorical(logits=actor_out)
        if policy_action is None:
            policy_action = actor_out.argmax(-1) if deterministic else dist.sample()
        return policy_action, dist.log_prob(policy_action), dist.entropy()

    def decode_action(self, policy_action, raw_obs, *, message=None):
        control = policy_action.new_zeros((*policy_action.shape, 5), dtype=torch.int64)
        control[..., 0] = (policy_action - 1) * 40
        control[..., 4] = policy_action
        return control


run(CONFIG, wrapper_factory=HorizontalWrapper)
~~~

### 给 wrapper 增加监督损失

在包装器子类中实现 `supervised_losses(self, obs, action, actor_out, value)`，返回 `{名称: 损失张量}`。钩子复用 PPO 更新时的前向计算，`actor_out` 包含完整的普通输出头。可以在同一个字典中返回多项，并在每项上乘以需要的系数。默认返回空字典。

| 钩子输入或返回值 | 前馈 `Wrapper` | 双队友 `TeamLSTMWrapper` |
|---|---|---|
| `obs` | `(B, 30)` 原始观测 | `(B, 2, 30)` 原始观测 |
| `action` | wrapper 的重放样本，默认 `(B, 2)` | wrapper 的重放样本，默认 `(B, 2, 2)` |
| `actor_out`、`value` | `(B, D)`、`(B,)` | `(B, 2, D)`、`(B,)` |
| 每项损失 | 每名球员一个值，形状 `(B,)` | 每局一个值，形状 `(B,)`。两名球员各有误差时，在钩子中按队友维度归约 |

`D` 是 Actor 输出宽度。循环重放时 `B` 是当前分段的并行局数，无跨步依赖时会把时间和局数展平。每项使用与策略同设备的浮点张量，逐样本保留梯度。稀疏标签可用逐样本掩码；整步省略某个名称时，该步对这一项的贡献为零。标量会广播给每个样本，适合与样本无关的正则项。随样本变化的误差应保留样本维度，让训练器能在重叠分段中按覆盖次数加权。

例如，下面的前馈 wrapper 用第 59 个输出监督预测球员与球的归一化距离，前 58 个输出仍负责比赛动作。从仓库根目录运行这个 Python 示例即可使用自定义包装器。

~~~python
import torch
from training.ppo_soccer_ff import CONFIG, Wrapper, run


class DistanceWrapper(Wrapper):
    ACTOR_OUT_DIM = Wrapper.ACTOR_OUT_DIM + 1

    def supervised_losses(self, obs, action, actor_out, value):
        delta = (obs[:, 5:7] - obs[:, 9:11]).float()
        distance = torch.linalg.vector_norm(delta, dim=-1) / 6000
        error = actor_out[:, -1] - distance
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
- `refresh_recurrent_state=True` 时，有更新的循环策略在下一轮采样前，从刚完成的 rollout 起点状态出发，用新参数和原始观测无梯度重放这一段，沿用每局原有的 `done` 掩码。更早的历史由起点状态概括。可设为 `False` 节省这次重放。自定义有状态 wrapper 实现 `advance_state(obs_seq, done_seq, state)` 即可参与刷新。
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
- 开发版检查点统一使用 `format_version=4`。`trainer` 区分 `ff` 和 `team_lstm`，`builtin_inference` 记录特征和动作映射能否使用内置导出器。续训会核对训练器类型。
- 续训恢复模型、优化器、轮数和 `global_step`。改变并行局数或 rollout 长度后，从已有 `global_step` 计算剩余的完整批次和学习率进度。
- 续训从开球重新开始，环境、动作和洗牌种子由 `seed` 与断点的 `global_step` 派生。同一断点可复现，不同断点使用不同采样流；TBPTT 的 Actor/Critic 状态和消息从零开始。
- 切换到原始观测和五整数动作的开发版时，请从头训练生成 v4 权重，再用于续训或导出。
- `training/runs`、`training/checkpoints`、`__pycache__`、`build` 已在 `.gitignore` 中。

## 导出 player.cpp

`training/export_player.py` 支持：

- 前馈 Wrapper：`mlp` / `mlp_shallow` / `linear`（只导出 actor，跳过 critic）；
- TeamLSTMWrapper：`lstm` / `lstm_small`（共享或分开网络均可；跳过 critic）；
- 内置导出器使用官方 48 维特征和 9+49 动作解码。新的检查点会标记自定义推理逻辑，即使权重尺寸相同，自定义特征、动作分组或控制映射也需要对应的 C++ 实现。只添加训练监督项且维度相符的模型可继续使用内置导出器；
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
