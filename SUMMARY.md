# 项目简短说明：在官方 kit 之上增加了什么

官方 `kit/` 提供环境、规则和协议层；本仓库在 `training/` 里增加了一套可配置的强化学习训练与导出流程。
**`kit/` 未被修改**；训练、评测、导出都复用它。

更完整的使用说明见 [README.md](README.md)。

## 一、相对官方 kit 增加的功能

| 功能 | 位置 | 说明 |
|---|---|---|
| 配置化训练入口 | `training/config.py` | 全部参数集中在一个 dataclass，训练脚本不接收命令行参数；配置按“共用 / 仅前馈 PPO / 仅 TBPTT”分区 |
| 普通 PPO 训练 | `training/ppo_soccer_ff.py` | 每名球员独立策略（默认前馈；任意内置模型都可选，循环模型在该模式下退化为固定零状态）；支持多对手、TensorBoard、周期评测、检查点/续训 |
| 双队友整体训练 | `training/ppo_soccer_tbptt.py` | 两名队友的 Actor/Critic 循环状态和互传消息放在同一条序列里做 BPTT，训练器按一个整体处理；两个方向的消息维度可分别配置 |
| 依赖路径与自动收缩 | `training/wrapper.py` + `training/ppo_soccer_tbptt.py` | 包装器给出跨步信息传播路径和 `bptt_horizon()`；训练器据此限制分段长度、步长、burn-in 与开头密集段，无跨步依赖时使用展平计算 |
| 统一模型接口 | `training/models.py` | 所有模型统一为 `build_model(name, in_dim, out_dim, out_std, msg_dim)` + `forward(x, state=None) -> (out, msg, new_state)`；用 `STATE_SIZES` 列表声明跨步状态张量宽度，无状态模型为空列表，循环模型按需要填写任意数量 |
| 手写循环单元 | `training/models.py` | `lstm` / `lstm_small` 不用 torch 内置 LSTM/RNN，只由线性层组成单步门控；时间步状态由包装器传递 |
| Critic 独立配置 | `training/config.py` + `training/wrapper.py` | BPTT 的 Critic 从 Actor 中拆出，`critic0_model/critic1_model` 分别配置，`share_teammate_critic` 控制是否共用；value 取两个 Critic 平均 |
| PPO 更新 | `training/ppo_core.py` | 共用 GAE、整轮优势标准化、独立策略与价值裁剪，以及按 minibatch 的 KL 早停。更新前检查损失与梯度，指标按成功更新的样本数汇总 |
| 包装器抽象 | `training/wrapper.py` | `Wrapper` 与 `TeamLSTMWrapper` 约定前处理、后处理、reset 和输出键，可在 `supervised_losses` 中返回随 PPO 一起反传的具名监督项 |
| 截断 TBPTT | `training/config.py` + `training/ppo_soccer_tbptt.py` | `use_tbptt`、`sequence_length`、`chunk_stride`、`initial_steps`、`burn_in` 可配置；段间 state detach，从预热起点的采样状态无梯度重放；重叠段按覆盖次数分摊 loss 权重；开头若干步可逐起步分块 |
| 35 个对手的统一配组 | `training/opponents.py` | `builtin_*`（4，内置）、`ep8_*`（16，`ep8_bots/`）、`ep13_*`（15，`ep13_bots/`）；自动解析、外部 bot 进程协议驱动 |
| 多对手训练/评测 | `training/config.py` | `train_opponents/train_opp_games` 按局分配；`eval_opponents` 每个对手各打 `eval_games` 局，TB 里同一指标按对手叠线 |
| 检查点与续训 | `training/*.py` | 保存模型/优化器/轮数/global_step；普通 PPO 与 TBPTT 检查点分开命名、互不混用 |
| pt → cpp 导出 | `training/export_player.py` | 把内置训练器的 `.pt` 转成可提交的单文件 C++17；权重按 **20 bit/UTF-8 字符**编码，自动检查源码上限 |

官方 kit 仍然负责：物理/裁判（`soccer.hpp`、`arena_soccer`）、`soccer_env` 批量环境、
`nnfeat` 特征、选手协议、官方 bot、本地对战 `play.py`、提交 `rank_cli.py`。

## 二、可以自定义的部分

| 想改什么 | 改哪里 | 说明 |
|---|---|---|
| 训练超参/局数/对手/评测/日志/检查点 | `training/config.py` | 唯一参数入口；注意共用参数与两个脚本专属参数的分区 |
| 模型结构 | `training/models.py` | 在 `MODEL_CLASSES` 注册新模型；统一实现 `forward(x, state=None) -> (out, msg, new_state)`；用 `STATE_SIZES` 声明跨步状态宽度（空列表表示无状态），`msg_dim=0` 返回空消息 |
| BPTT 的 Actor/Critic 选择 | `training/config.py` | `player0/1_model` + `player0/1_msg_dim` + `share_teammate_network`；`critic0/1_model` + `share_teammate_critic`；所有内置模型名可任填 Actor/Critic；share 为 True 时要求同名且消息维度相同 |
| 原始观测和动作 | `training/wrapper.py` | `preprocess` 接受官方 30 项整数观测，`policy_step` 定义分布及重放概率，`decode_action` 生成 `AX AY KX KY MSG`。PPO 独立保存 `policy_action` |
| 队友消息的语义/形式 | `training/wrapper.py` | `player0_msg_dim` / `player1_msg_dim` 控制两个方向的消息维度，0 表示该方向不通信；内置训练通过连续消息计算跨步梯度。自定义协议消息可由 `decode_action` 写入第 5 个控制字段，下一步从原始观测的 `MATE_MSG` 读取 |
| 对手列表与解析 | `training/opponents.py` | 增删对手名/程序路径；外部 bot 仍按 `kit/RULES.md` 协议执行，不修改 kit |
| 训练奖励 | `training/reward.py` | 注册 `fn(step, shaping)`，通过 `Config.reward_fn` 选择。Reward 接收原始 30 字段观测及五整数控制，返回每局两人的奖励，双队友策略使用队内平均值 |
| 评测指标 | `training/ppo_soccer_ff.py` | 两个训练器共用 `evaluate_games` 与 `EVAL_TB_METRICS`，胜平负来自官方终局比分 |
| TBPTT 分段策略 | `training/config.py` | `use_tbptt`、`sequence_length`、`chunk_stride`、`initial_steps`、`burn_in`；改 `num_steps` 会同时影响 rollout 长度和 BPTT 上限 |
| 自定义包装器导出 | `training/export_player.py` | 内置模型/包装器已适配；自定义包装器需自行实现转换，20 bit/字符的编码/解码代码可复用 |

## 三、使用边界/注意事项

- **kit 不改**：所有新功能都在 `training/`；不要为了训练去改 `kit/`，否则线上裁判/本地评测可能不一致。
- **对手依赖**：`ep8_*` 使用 `ep8_bots/`，`ep13_*` 使用 `ep13_bots/`，随仓库提供的可执行程序面向 Linux x86-64。内置对手使用本机环境库。
  `ep8_roles` 没有对应可执行文件，复用内置 roles。
- **共享网络约束**：`share_teammate_network=True` 时必须 `player0_model == player1_model` 且
  `player0_msg_dim == player1_msg_dim`；`share_teammate_critic=True` 时必须
  `critic0_model == critic1_model` 且消息维度相同；想分别建两个网络请设为 `False`。
- **开发版检查点**：两种训练器都写入原始协议格式 v4，显式记录训练器类型和内置推理标记。请用当前版本生成权重进行续训和导出。
- **TBPTT 比赛消息**：策略训练使用连续消息。可导出的双向 8 维 LSTM 在确定性评测和 C++ 推理时，都用官方 `MSG` 的 8 个符号位。
- **检查点格式**：普通 PPO 与 TBPTT 的 `.pt` 不通用，`resume_from` 不要混指；
  TBPTT 续训不恢复 Actor/Critic 的状态/消息（无状态模型没有状态；环境重新开局）。
- **导出组合**：普通 PPO 目前自动导出前馈 actor，TBPTT 自动导出 LSTM actor；
  其它组合（如普通 PPO 选 LSTM、TBPTT 选 MLP actor、非 8 维消息）训练支持但需自行实现导出。
- **提交上限**：262,144 Unicode 字符 / 1 MiB UTF-8；默认 `f16` 编码下 TBPTT 双网络通常可放入，
  `f32` 可能超限；导出脚本会报错并建议 `i8/f16`。

## 四、最短使用路径

~~~bash
python kit/build.py --init                     # 官方 kit 初始化
# 编辑 training/config.py：resume_from=""、num_games 等于 train_opp_games 之和
python training/ppo_soccer_ff.py               # 或 ppo_soccer_tbptt.py
python training/export_player.py \
  --checkpoint training/checkpoints/<xxx>.pt --out player.cpp --enc f16
python kit/build.py player.cpp -o build/player
python kit/play.py player.cpp --preflight
~~~
