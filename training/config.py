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

from dataclasses import dataclass, field
from pathlib import Path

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
    exp_name: str = "ppo_soccer"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True

    # ---------------- 环境与对手 ----------------
    num_games: int = 140
    """并行局数；每局只控制 A 队 2 人，所以 PPO 的 num_envs = 2 * num_games（35 对手 × 4 局）"""
    threads: int = 4
    """环境与 torch 共用的 CPU 线程数"""
    train_opponents: list[str] = field(default_factory=lambda: [
        "builtin_roles", "builtin_baseline", "builtin_midfield", "builtin_sparring",
        "ep8_roles", "ep8_baseline", "ep8_midfield", "ep8_sparring",
        "ep8_team1_a", "ep8_team1_b", "ep8_team2_a", "ep8_team2_b", "ep8_team3_a", "ep8_team3_b",
        "ep8_team4_a", "ep8_team4_b", "ep8_team5_a", "ep8_team5_b", "ep8_team6_a", "ep8_team6_b",
        "ep13_astra", "ep13_opus", "ep13_neon", "ep13_qwen", "ep13_minimax",
        "ep13_deepseek", "ep13_kimi", "ep13_glm", "ep13_doubao",
        "ep13_ctl-astra", "ep13_ctl-neon", "ep13_ctl-deepseek",
        "ep13_baseline", "ep13_midfield", "ep13_sparring",
    ])
    """训练对手列表：全部 35 个（4 个 builtin_* 内置实现 + ep8_bots/ 下 16 个第 8 集 bot
    （其中 ep8_roles 复用内置 roles）+ ep13_bots 的 15 份第 13 期 bot），与 train_opp_games 一一对应。
    完整可复制列表与文件映射见 training/opponents.py 开头。"""
    train_opp_games: list[int] = field(default_factory=lambda: [4] * 35)
    """每个训练对手分到多少局；各局数之和必须等于 num_games（当前 35 × 4 = 140）"""
    reward_shaping: float = 0.3
    """球靠近自己时的塑形奖励系数（0 = 只用进球 / 推进 / 失球奖励）"""

    # ---------------- PPO 算法 ----------------
    total_timesteps: int = 3_000_000_000
    learning_rate: float = 2.5e-4
    num_steps: int = 128
    """每次 rollout 的步数；TBPTT 版本中它也是单条轨迹的最大长度"""
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # ---------------- 评测 ----------------
    eval_every_iters: int = 100
    """每训练多少轮（iter）评测一次，在当前轮更新 / 日志之后执行；0 = 关闭评测。
    续训时按恢复后的轮数继续，只在 iteration 为该值整数倍时评测。"""
    eval_games: int = 4
    """每个评测对手各打多少局（指标取这些局的平均）"""
    eval_opponents: list[str] = field(default_factory=lambda: [
        "builtin_roles", "builtin_baseline", "builtin_midfield", "builtin_sparring",
        "ep8_roles", "ep8_baseline", "ep8_midfield", "ep8_sparring",
        "ep8_team1_a", "ep8_team1_b", "ep8_team2_a", "ep8_team2_b", "ep8_team3_a", "ep8_team3_b",
        "ep8_team4_a", "ep8_team4_b", "ep8_team5_a", "ep8_team5_b", "ep8_team6_a", "ep8_team6_b",
        "ep13_astra", "ep13_opus", "ep13_neon", "ep13_qwen", "ep13_minimax",
        "ep13_deepseek", "ep13_kimi", "ep13_glm", "ep13_doubao",
        "ep13_ctl-astra", "ep13_ctl-neon", "ep13_ctl-deepseek",
        "ep13_baseline", "ep13_midfield", "ep13_sparring",
    ])
    """评测对手列表：全部 35 个（4 个 builtin_* 内置实现 + ep8_bots/ 下 16 个第 8 集 bot
    + ep13_bots 的 15 份第 13 期 bot）。每个对手各打 eval_games 局，TensorBoard 里同一指标按对手叠线。"""
    eval_seed: int = 1001
    """评测使用的固定种子（每次评测相同，便于横向对比）"""

    # ---------------- 日志 ----------------
    track: bool = False
    """是否用 Weights & Biases 记录"""
    wandb_project_name: str = "cleanRL"
    wandb_entity: str | None = None
    tensorboard_dir: str = "runs"
    """TensorBoard 输出目录（相对本文件所在目录）"""

    # ---------------- 检查点 ----------------
    checkpoint_dir: str = "checkpoints"
    """检查点目录（相对本文件所在目录）"""
    save_every_iters: int = 200
    """每多少轮保存一次 .pt（0 = 只在训练结束时保存）"""
    resume_from: str = "/media/huhu233/Data2/AI2/meow-ai-arena/manual_supervised/soccer/training/checkpoints/ppo_soccer_iter0003400.pt"
    """从哪个 .pt 恢复训练（模型 / 优化器 / 轮数）；空串 = 从头训练。
    普通 PPO 与 TBPTT 的检查点格式不同，两个脚本不要共用同一个 resume_from 文件。
    续训不恢复随机数状态，config 未修改时结果与不中断训练统计一致。相对路径按本文件所在目录解析。"""

    # =========================================================================
    # 二、仅普通 PPO（training/ppo_soccer_ff.py）使用
    # =========================================================================
    actor_model: str = "mlp"
    """Actor 使用的模型名（见 training/models.py 开头的前馈模型列表）"""
    critic_model: str = "mlp"
    """Critic 使用的模型名（同上）；隐藏层宽度写死在 training/models.py 的模型类里"""

    # =========================================================================
    # 三、仅 TBPTT（training/ppo_soccer_tbptt.py）使用
    # =========================================================================

    # ---------------- 两名队友的网络 ----------------
    player0_model: str = "lstm"
    """0 号队友使用的循环模型名（见 training/models.py 的循环模型列表）"""
    player1_model: str = "lstm"
    """1 号队友的循环模型名"""
    share_teammate_network: bool = True
    """True 时必须 player0_model == player1_model，两名队友共用同一个网络实例（共享权重）；
    True 但两个模型名不同会直接拒绝运行；
    False 时分别建两个网络（同名也建两套独立权重）"""

    # ---------------- 截断 TBPTT ----------------
    use_tbptt: bool = False
    """是否启用截断 TBPTT。False -> 整个 num_steps 一次反传；
    True -> 按 sequence_length 分段反传，每段之前用 burn_in 步（无梯度）重建循环状态。"""
    sequence_length: int = 32
    """TBPTT 每段参与反传的步数（use_tbptt=True 时生效；要求 1 <= sequence_length <= num_steps）"""
    burn_in: int = 8
    """TBPTT 每段之前用于重建状态的无梯度步数（use_tbptt=True 时生效）。
    段起点 s 的状态这样得到：burn_in >= s 时从 rollout 起点用保存的初始状态精确重放；
    否则从 s-burn_in 处的零状态重放 burn_in 步（近似，0 表示非首段直接冷启动）。"""


CONFIG = Config()
