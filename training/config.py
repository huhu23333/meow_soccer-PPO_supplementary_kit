"""训练用全部参数（唯一参数来源）。

两个训练脚本共用本文件，都不接收命令行参数：
  - training/ppo_soccer_ff.py     普通 PPO：每名球员独立前馈策略（无 BPTT）
  - training/ppo_soccer_tbptt.py  双队友整体训练 + 消息通信 + 可选截断 TBPTT

参数按下面三块分区，改参数时先看分区标题：
  一、共用参数（两个脚本都会读）
  二、仅普通 PPO（ppo_soccer_ff.py）使用
  三、仅 TBPTT（ppo_soccer_tbptt.py）使用

路径解析也集中在这里：从本文件所在目录向上查找包含 kit/train/soccer_env.py 的目录，
因此无论从哪个工作目录运行，都能直接跑。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

if __package__:
    from .reward import DEFAULT_REWARD_NAME, resolve_reward
else:
    from reward import DEFAULT_REWARD_NAME, resolve_reward

HERE = Path(__file__).resolve().parent


def find_root(start: Path) -> Path:
    """向上找到选手包根目录（即包含 kit/train/soccer_env.py 的目录）。"""
    for path in (start, *start.parents):
        if (path / "kit" / "train" / "soccer_env.py").is_file():
            return path
    raise FileNotFoundError(f"从 {start} 向上找不到 kit/train/soccer_env.py，无法定位选手包")


ROOT = find_root(HERE)
KIT = ROOT / "kit"
TRAIN = KIT / "train"


@dataclass
class Config:
    # =========================================================================
    # 一、共用参数（ppo_soccer_ff.py 与 ppo_soccer_tbptt.py 都会使用）
    # =========================================================================

    # ---------------- 实验 ----------------
    exp_name: str = "ppo_soccer_demo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True

    # ---------------- 环境与对手 ----------------
    num_games: int = 15
    """并行局数；每局只控制 A 队 2 人，所以 PPO 的 num_envs = 2 * num_games（演示：3 个对手共 15 局）"""
    threads: int = 4
    """环境与 torch 共用的 CPU 线程数"""
    train_opponents: list[str] = field(default_factory=lambda: [
        "builtin_roles", "builtin_baseline", "builtin_midfield",
    ])
    """演示用训练对手：3 个内置 bot，不依赖 ep8_bots/ 或 ep13_bots/ 外部文件。
    完整 35 个可用对手及文件映射见 training/opponents.py 开头。"""
    train_opp_games: list[int] = field(default_factory=lambda: [4, 5, 6])
    """每个训练对手分到多少局；各局数之和必须等于 num_games（演示：4 + 5 + 6 = 15）"""
    reward_fn: str = field(default=DEFAULT_REWARD_NAME, kw_only=True)
    """训练奖励函数在 reward.REWARD_FUNCTIONS 中的注册名。"""
    reward_shaping: float = 0.3
    """传入奖励函数的 shaping 参数。默认函数用它缩放接近球的距离奖励，0 可关闭该项。"""

    # ---------------- PPO 算法 ----------------
    total_timesteps: int = 10_000_000
    learning_rate: float = 2.5e-4
    num_steps: int = 128
    """每次 rollout 的步数；TBPTT 版本中它也是单条轨迹的最大长度"""
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 3
    update_epochs: int = 4
    norm_adv: bool = True
    """每轮在整份 rollout 上一次性标准化策略优势，所有小批次和重叠序列复用。"""
    clip_coef: float = 0.1
    clip_vloss: bool = True
    value_clip_coef: float = field(default=0.1, kw_only=True)
    """价值更新的裁剪半径，单位与奖励相同，仅在 clip_vloss=True 时使用。"""
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    """可选的每个 minibatch 平均近似 KL 上限，超过时放弃该批和本轮后续更新。"""

    # ---------------- 评测 ----------------
    eval_every_iters: int = 20
    """每训练多少轮（iter）评测一次，在当前轮更新 / 日志之后执行；0 = 关闭评测。
    续训时按恢复后的轮数继续，只在 iteration 为该值整数倍时评测。"""
    eval_games: int = 4
    """每个评测对手各打多少局（指标取这些局的平均）"""
    eval_opponents: list[str] = field(default_factory=lambda: [
        "builtin_baseline",
    ])
    """演示用评测对手：只评测三个训练对手中的 builtin_baseline。
    每个评测对手各打 eval_games 局；完整 35 个可选名单见 training/opponents.py 开头。"""
    eval_seed: int = 1001
    """评测使用的固定种子（每次评测使用同一个种子）"""

    # ---------------- 日志 ----------------
    track: bool = False
    """是否用 Weights & Biases 记录"""
    wandb_project_name: str = "soccer"
    wandb_entity: str | None = None
    tensorboard_dir: str = "runs"
    """TensorBoard 输出目录（相对本文件所在目录）"""

    # ---------------- 检查点 ----------------
    checkpoint_dir: str = "checkpoints"
    """检查点目录（相对本文件所在目录）"""
    save_every_iters: int = 20
    """每多少轮保存一次 .pt（0 = 只在训练结束时保存）"""
    resume_from: str = ""
    """从哪个 .pt 恢复训练（模型 / 优化器 / 轮数）；空串 = 从头训练。
    两个训练器都使用 v4 检查点，resume_from 需要与当前 trainer 类型一致。
    续训从新对局开始，采样种子由 seed 与断点的 global_step 派生。相对路径按本文件所在目录解析。"""

    # =========================================================================
    # 二、仅普通 PPO（training/ppo_soccer_ff.py）使用
    # =========================================================================
    actor_model: str = "mlp"
    """Actor 使用的模型名（任意内置模型；普通 PPO 传空状态列表，循环模型从固定零状态开始）"""
    critic_model: str = "mlp"
    """Critic 使用的模型名（任意内置模型；msg_dim=0，不接收消息）"""

    # =========================================================================
    # 三、仅 TBPTT（training/ppo_soccer_tbptt.py）使用
    # =========================================================================

    # ---------------- 两名队友的 Actor / Critic 网络 ----------------
    player0_model: str = "lstm"
    """0 号队友的 Actor 模型名（任意内置模型；MLP 的 STATE_SIZES 为空列表）"""
    player1_model: str = "lstm"
    """1 号队友的 Actor 模型名"""
    player0_msg_dim: int = 8
    """0 号队友向外发送的消息维度；0 表示不发送消息，队友与 Critic 的输入不拼接该消息"""
    player1_msg_dim: int = 8
    """1 号队友向外发送的消息维度；0 表示不发送消息"""
    share_teammate_network: bool = True
    """True 时必须 player0_model == player1_model，两名队友共用同一个 Actor 实例（共享权重）；
    True 但两个模型名不同会直接拒绝运行；
    False 时分别建两个 Actor（同名也建两套独立权重）"""
    critic0_model: str = "mlp"
    """0 号队友的 Critic 模型名（任意内置模型）；与 Actor 独立配置"""
    critic1_model: str = "mlp"
    """1 号队友的 Critic 模型名"""
    share_teammate_critic: bool = True
    """True 时必须 critic0_model == critic1_model，两名队友共用同一个 Critic 实例（共享权重）；
    True 但两个模型名不同会直接拒绝运行；
    False 时分别建两个 Critic（同名也建两套独立权重）"""

    # ---------------- 截断 TBPTT ----------------
    use_tbptt: bool = False
    """是否启用截断 TBPTT。False -> 整个 num_steps 一次反传；
    True -> 按 sequence_length 分段反传，每段之前用 burn_in 步（无梯度）重建循环状态。"""
    refresh_recurrent_state: bool = field(default=True, kw_only=True)
    """参数更新后从上轮采样起点无梯度重放，以刷新下轮开头沿用的循环状态及消息。"""
    sequence_length: int = 32
    """TBPTT 每段参与反传的步数（use_tbptt=True 时生效；要求 1 <= sequence_length <= num_steps）"""
    chunk_stride: int = 8
    """TBPTT 分块步长：相邻两段起点的间隔（use_tbptt=True 时生效）。
    等于 sequence_length 时各段首尾相接；要求 1 <= chunk_stride <= sequence_length。
    小于 sequence_length 时相邻段重叠，重叠步按覆盖次数分摊 loss 权重。"""
    initial_steps: int = 48
    """开头按步长 1 启动分块的步数（use_tbptt=True 时生效）。
    前 initial_steps 步每一步都作为一个段起点，不按 chunk_stride 跨步；
    用于加强初始状态附近的分段覆盖；要求 0 <= initial_steps <= num_steps。"""
    burn_in: int = 16
    """TBPTT 每段之前用于重建状态的无梯度步数（use_tbptt=True 时生效）。
    从 max(0, s-burn_in) 处保存的采样状态开始，用当前网络无梯度重放到段起点 s。
    设为 0 时直接使用段起点的采样状态。"""


def validate_common_config(cfg: Config) -> None:
    if __package__:
        from .opponents import resolve_opponent
    else:
        from opponents import resolve_opponent

    for name in ("num_games", "num_steps", "num_minibatches", "update_epochs", "threads", "total_timesteps"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise SystemExit(f"{name} 必须是正整数")
    for name in ("learning_rate", "gamma", "gae_lambda", "clip_coef", "value_clip_coef", "max_grad_norm",
                 "ent_coef", "vf_coef", "target_kl"):
        value = getattr(cfg, name)
        if name == "target_kl" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise SystemExit(f"{name} 必须是有限实数")
        if name in ("gamma", "gae_lambda") and not 0 <= value <= 1:
            raise SystemExit(f"{name} 必须在 [0, 1] 内")
        if name in ("learning_rate", "clip_coef", "value_clip_coef", "max_grad_norm", "target_kl") and value < 0:
            raise SystemExit(f"{name} 必须非负")
    resolve_reward(cfg.reward_fn)
    if cfg.save_every_iters < 0 or cfg.eval_every_iters < 0:
        raise SystemExit("save_every_iters 和 eval_every_iters 必须非负")
    if not cfg.train_opponents or len(cfg.train_opponents) != len(cfg.train_opp_games):
        raise SystemExit("train_opponents 与 train_opp_games 必须非空且等长")
    if any(not isinstance(n, Integral) or n <= 0 for n in cfg.train_opp_games):
        raise SystemExit("train_opp_games 里每个对手的局数必须是正整数")
    if sum(cfg.train_opp_games) != cfg.num_games:
        raise SystemExit(f"train_opp_games 之和必须等于 num_games={cfg.num_games}")
    opponents = set(cfg.train_opponents)
    if cfg.eval_every_iters:
        if cfg.eval_games <= 0 or not cfg.eval_opponents:
            raise SystemExit("启用评测时 eval_games 必须大于 0 且 eval_opponents 不能为空")
        opponents.update(cfg.eval_opponents)
    for name in sorted(opponents):
        resolve_opponent(name)


CONFIG = Config()
