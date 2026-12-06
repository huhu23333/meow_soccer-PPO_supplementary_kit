"""2v2 足球 PPO 训练（由 cleanrl 的 ppo_atari_envpool 模板迁移并改造）。

- 全部参数都在同目录的 config.py 中，本脚本不接收任何命令行参数；包括学习率在内的训练超参
  始终以 config.py 为准（续训时也一样，不采用检查点里保存的旧值）。
- 输出只有训练检查点（.pt），不再导出 player.cpp：每 save_every_iters 轮保存模型、优化器状态、
  已训练轮数 / global_step 等；把 config.resume_from 指向该文件即可续训。
- 续训不恢复随机数状态：config 未修改时，权重、优化器状态、LR / 步数进度等与不中断训练在统计上
  一致，但随机序列不同，不保证逐位一致。
- 训练时按 train_opponents / train_opp_games 把 num_games 局分配给多个对手（局数之和须等于 num_games）。
- 对手名分三类：builtin_*（4 个内置实现）、ep8_*（ep8_bots/ 下的第 8 集 bot，
  ep8_team* 同前缀 <name> 与 <name>.partner 成队，ep8_roles 复用内置 roles）、
  ep13_*（ep13_bots/ 下的第 13 期 bot，一份程序同时打两个位置）；评测同样适用。
- 模型定义在 training/models.py，使用统一构造 / 前向接口；普通 PPO 不使用循环状态和消息：
  state 传 None、msg_dim=0（循环模型在此模式下退化为固定零状态）。前处理 / 后处理 / reset 在
  training/wrapper.py 的 Wrapper 包装器里，模型的输入输出维度由包装器声明自动确定。
  续训时结构或输入输出尺寸不一致会拒绝启动；仅名称不同、或旧检查点没有记录模型名时，都会在 CLI 询问是否确认转换。
- TensorBoard 的 charts/steps 同时记录当前 global_step（斜率 1 的直线）与 total_timesteps（水平线）。
- 每 eval_every_iters 轮（iter）在当前轮更新结束后评测一次：对 eval_opponents 里每个对手各打 eval_games 局，
  把进球 / 失球 / 胜平负等写入 TensorBoard；同一指标的不同对手曲线叠在一张图上（评测不消耗训练 RNG）。
- 所有路径都相对本文件解析，可从任意工作目录直接运行：
      python training/ppo_soccer_ff.py
"""
from __future__ import annotations

import copy
import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

# 让 “python training/ppo_soccer_ff.py” 和 “python -m training.ppo_soccer_ff” 都能找到同目录的 config.py
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from config import CONFIG, HERE, TRAIN, Config  # noqa: E402
from models import model_structure  # noqa: E402

if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from soccer_env import N_KICK, N_MOVE, OBS_DIM, SoccerEnv  # noqa: E402
from opponents import ExternalBots, OpponentSpec, resolve_opponent  # noqa: E402
from wrapper import Wrapper  # noqa: E402

CHECKPOINT_FORMAT_VERSION = 2

# 评测写入 TensorBoard 的指标；不同对手的同名指标会叠在同一张图上
EVAL_TB_METRICS = (
    "win_rate",
    "draw_rate",
    "loss_rate",
    "goals_for_per_game",
    "goals_against_per_game",
    "goal_diff_per_game",
)

# 只影响输出 / 日志的字段；续训时它们与检查点不同不影响训练结果
# 模型名差异由 check_resume_models 单独处理（结构一致时询问是否按更名转换），不走普通 config warning
RESUME_MODEL_FIELDS = frozenset({"actor_model", "critic_model"})

RESUME_FREE_FIELDS = frozenset(
    {
        "exp_name",
        "track",
        "wandb_project_name",
        "wandb_entity",
        "tensorboard_dir",
        "checkpoint_dir",
        "save_every_iters",
        "resume_from",
        "eval_every_iters",
        "eval_games",
        "eval_opponents",
        "eval_seed",
    }
)


def resolve_path(path_str: str) -> Path:
    """相对路径按本文件所在目录（training/）解析，绝对路径原样使用。"""
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else (HERE / path).resolve()


def _lround(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5))


def _build_decode_tables():
    """离散动作（移动 0..8、踢球 0..48）→ 原始动作，逐项与 kit/train/nnfeat.hpp 的 nnf::decode 一致。"""
    move = np.zeros((N_MOVE, 5), dtype=np.int64)
    for k in range(1, N_MOVE):
        ang = (k - 1) * math.pi / 4.0
        move[k, 0] = _lround(40.0 * math.cos(ang))
        move[k, 1] = _lround(40.0 * math.sin(ang))
    kick = np.zeros((N_KICK, 5), dtype=np.int64)
    for k in range(1, N_KICK):
        direction = (k - 1) % 24
        power = 800.0 if (k - 1) < 24 else 400.0
        ang = direction * (2.0 * math.pi / 24.0)
        kick[k, 2] = _lround(power * math.cos(ang))
        kick[k, 3] = _lround(power * math.sin(ang))
    return move, kick


MOVE_RAW, KICK_RAW = _build_decode_tables()


def decode_actions(action):
    """(num_envs, 2) 的 (移动, 踢球) → (num_games, 2, 5) 原始动作，与 nnf::decode 逐位一致。"""
    a = np.asarray(action, dtype=np.int32).reshape(-1, 2)
    raw = MOVE_RAW[a[:, 0]] + KICK_RAW[a[:, 1]]
    return raw.reshape(-1, 2, 5)


class SoccerVecEnv:
    """把 SoccerEnv（每局 4 名球员）包装成 cleanrl 风格的向量环境：只控制 A 队 2 名球员。

    每局 B 队既可以是 env 内置陪练（最快），也可以是 ep8_bots/ 下的外部队伍：外部队伍由 Python 侧
    按 kit/RULES.md 的选手协议驱动两个 bot 进程，局面从 env.raw() 取，动作用 env.step_raw() 送回，
    物理仍由 kit 的 soccer_env 计算。
    """

    def __init__(
        self,
        num_games: int,
        seed: int,
        threads: int,
        opponents: list[str],
        opp_games: list[int],
        shaping: float,
    ):
        self.num_games = num_games
        self.num_envs = 2 * num_games
        self.shaping = shaping
        # 按配置把 num_games 局连续分段分给多个对手（各段局数之和已在外层校验等于 num_games）
        self.game_opponents = [name for name, count in zip(opponents, opp_games) for _ in range(int(count))]
        if len(self.game_opponents) != num_games:
            raise ValueError(f"对手局数之和 {len(self.game_opponents)} 必须等于 num_games={num_games}")
        self.env = SoccerEnv(n_games=num_games, seed=seed, threads=threads)
        external_specs: dict[int, OpponentSpec] = {}
        for g, name in enumerate(self.game_opponents):
            spec = resolve_opponent(name)
            if spec.builtin is not None:
                self.env.set_opp(g, spec.builtin)
            else:
                self.env.set_opp(g, "")  # B 队由 Python 侧外部 bot 控制
                external_specs[g] = spec
        self.single_observation_space = SimpleNamespace(shape=(OBS_DIM,))
        self.single_action_space = SimpleNamespace(shape=(2,))
        self.external = ExternalBots(external_specs, num_games) if external_specs else None
        self.last_score = np.zeros((num_games, 2), dtype=np.int32)
        self.obs = self.env.obs()[:, :2]

    def reset_episodes(self, seeds, first_kicks):
        """用指定种子重开全部局（评测用），外部 bot 同步重启。"""
        for g in range(self.num_games):
            self.env.reset(g, int(seeds[g]), int(first_kicks[g]))
        if self.external is not None:
            self.external.start_all()
        self.last_score = np.zeros((self.num_games, 2), dtype=np.int32)
        self.obs = self.env.obs()[:, :2]
        return self.obs.reshape(-1, OBS_DIM)

    def reset(self):
        self.obs = self.env.obs()[:, :2]
        return self.obs.reshape(-1, OBS_DIM)

    def step(self, action):
        action = np.asarray(action, dtype=np.int32).reshape(self.num_envs, 2)
        if self.external is None:
            act = np.zeros((self.num_games, 4, 2), dtype=np.int32)
            act[:, :2] = action.reshape(self.num_games, 2, 2)
            rew, done, score = self.env.step(act)
        else:
            raw = np.zeros((self.num_games, 4, 5), dtype=np.int64)
            raw[:, :2] = decode_actions(action)
            self.external.send(self.env.raw())  # bot 需要这一步开始前的局面
            raw[:, 2:4] = self.external.recv()[:, 2:4]
            rew, done, score = self.env.step_raw(raw)
            if done.any():
                for g in np.where(done > 0)[0]:
                    if int(g) in self.external.specs:
                        self.external.restart(int(g))
        obs = self.env.obs()[:, :2]
        # 与 train_example.py 一致：进球/失球 + 球向对方球门推进 + 球靠近自己的塑形奖励
        closer = np.clip(self.obs[..., 26] - obs[..., 26], -0.1, 0.1) * (rew[:, :2, 0] == 0)
        rewards = (rew[:, :2, 0] + rew[:, :2, 1] + self.shaping * closer).reshape(-1).astype(np.float32)
        self.obs = obs
        self.last_score = np.asarray(score, dtype=np.int32).copy()
        dones = np.repeat(done, 2)
        return obs.reshape(-1, OBS_DIM), rewards, dones, {"reward": rewards, "terminated": dones}

    def close(self) -> None:
        if self.external is not None:
            self.external.close_all()
        self.env.close()


class RecordEpisodeStatistics:
    def __init__(self, env, deque_size=100):
        self.env = env
        self.num_envs = getattr(env, "num_envs", 1)
        self.episode_returns = None
        self.episode_lengths = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        observations = self.env.reset(**kwargs)
        self.episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        self.returned_episode_returns = np.zeros(self.num_envs, dtype=np.float32)
        self.returned_episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        return observations

    def step(self, action):
        observations, rewards, dones, infos = self.env.step(action)
        self.episode_returns += infos["reward"]
        self.episode_lengths += 1
        self.returned_episode_returns[:] = self.episode_returns
        self.returned_episode_lengths[:] = self.episode_lengths
        self.episode_returns *= 1 - infos["terminated"]
        self.episode_lengths *= 1 - infos["terminated"]
        infos["r"] = self.returned_episode_returns
        infos["l"] = self.returned_episode_lengths
        return (
            observations,
            rewards,
            dones,
            infos,
        )


@torch.no_grad()
def _evaluate_opponent(wrapper: Wrapper, cfg: Config, device: torch.device, opponent: str) -> dict:
    """用 SoccerVecEnv 与指定对手打 cfg.eval_games 局固定种子对局，返回进球 / 失球 / 胜平负等指标。"""
    n = cfg.eval_games
    env = SoccerVecEnv(n, cfg.eval_seed, cfg.threads, [opponent], [n], shaping=0.0)
    # 评测用独立副本，避免干扰训练时的包装器辅助历史状态
    eval_wrapper = copy.deepcopy(wrapper)
    try:
        seeds = np.array([cfg.eval_seed + g // 2 for g in range(n)], dtype=np.int64)
        first_kicks = np.array([g & 1 for g in range(n)], dtype=np.int32)
        env.reset_episodes(seeds, first_kicks)
        eval_wrapper.reset()
        for _ in range(10000):
            action = eval_wrapper.greedy_action(env.obs.reshape(-1, OBS_DIM), device=device).cpu().numpy()
            _, _, done, _ = env.step(action)
            if done.any():
                score = env.last_score
                break
        else:
            raise RuntimeError(f"评测对局（vs {opponent}）未在 10000 步内结束，无法统计结果")
    finally:
        env.close()
    goals_for = int(score[:, 0].sum())
    goals_against = int(score[:, 1].sum())
    wins = int((score[:, 0] > score[:, 1]).sum())
    draws = int((score[:, 0] == score[:, 1]).sum())
    losses = n - wins - draws
    return {
        "games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": wins / n,
        "draw_rate": draws / n,
        "loss_rate": losses / n,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "goals_for_per_game": goals_for / n,
        "goals_against_per_game": goals_against / n,
        "goal_diff_per_game": (goals_for - goals_against) / n,
    }


@torch.no_grad()
def evaluate(wrapper: Wrapper, cfg: Config, device: torch.device) -> dict[str, dict]:
    """对 cfg.eval_opponents 里每个对手各评测 cfg.eval_games 局，返回 {对手: 指标}。"""
    return {opponent: _evaluate_opponent(wrapper, cfg, device, opponent) for opponent in cfg.eval_opponents}


def checkpoint_path(cfg: Config, iteration: int) -> Path:
    return resolve_path(cfg.checkpoint_dir) / f"{cfg.exp_name}_iter{iteration:07d}.pt"


def save_checkpoint(
    cfg: Config,
    path: Path,
    *,
    iteration: int,
    global_step: int,
    wrapper: Wrapper,
    optimizer: optim.Optimizer,
    avg_returns: deque,
) -> None:
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "config": asdict(cfg),
        "models": {"actor": cfg.actor_model, "critic": cfg.critic_model},
        # 包装器声明的模型输入/输出尺寸；续训时不一致会拒绝加载
        "dims": wrapper.dims(),
        "iteration": iteration,
        "global_step": global_step,
        "agent": wrapper.state_dict(),
        "optimizer": optimizer.state_dict(),
        "avg_returns": [float(x) for x in avg_returns],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)
    print(f"[checkpoint] iter={iteration} global_step={global_step} -> {path}", flush=True)


def load_checkpoint(path: Path) -> dict:
    # 一律先读回 CPU：agent / optimizer 的 load_state_dict 会按参数所在设备放置
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise SystemExit(
            f"检查点格式版本不匹配：{checkpoint.get('format_version')} != {CHECKPOINT_FORMAT_VERSION}"
            "（旧版检查点只用于逐位复现，已不再兼容）"
        )
    return checkpoint


def _sub_structure(state_dict, prefix):
    return sorted((k[len(prefix) + 1 :], tuple(v.shape)) for k, v in state_dict.items() if k.startswith(prefix + "."))


def _ask_confirm(message: str) -> bool:
    print(message, flush=True)
    try:
        answer = input("确认按更名转换并继续？[y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes", "是")


def check_resume_models(checkpoint, cfg: Config, wrapper: Wrapper, confirm=_ask_confirm) -> None:
    """续训前检查检查点里的 Actor/Critic 结构与 config 指定的模型是否一致。

    - 检查点记录了模型输入/输出尺寸且与当前包装器声明不一致：拒绝启动（SystemExit）。
    - 结构不一致：拒绝启动（SystemExit）。
    - 结构一致、只是检查点记录的名称与 config 不同：在 CLI 询问是否按更名转换，确认则继续，否则退出。
    - 旧检查点没有记录模型名（models 字段缺失）：结构一致时也会询问是否按 config 模型转换，确认才继续。
    """
    saved_dims = checkpoint.get("dims")
    if saved_dims is not None:
        current_dims = wrapper.dims()
        dim_diffs = [
            f"  {name}: 检查点={saved_dims.get(name)!r} 当前={value!r}"
            for name, value in current_dims.items()
            if saved_dims.get(name) != value
        ]
        if dim_diffs:
            raise SystemExit(
                "续训失败：检查点模型输入/输出尺寸与当前包装器不一致，拒绝加载：\n" + "\n".join(dim_diffs)
            )
    saved = checkpoint.get("models") or {}
    saved_names = {"actor": saved.get("actor"), "critic": saved.get("critic")}
    config_names = {"actor": cfg.actor_model, "critic": cfg.critic_model}
    state = checkpoint["agent"]
    models = {"actor": wrapper.pi, "critic": wrapper.vf}
    prefixes = {"actor": "pi", "critic": "vf"}
    for role in ("actor", "critic"):
        ckpt_structure = _sub_structure(state, prefixes[role])
        cur_structure = model_structure(models[role])
        if ckpt_structure != cur_structure:
            raise SystemExit(
                f"续训失败：检查点里的 {role} 模型结构与 config 指定的 {config_names[role]!r} 不一致，拒绝启动。"
            )
    if any(saved_names[role] is None for role in ("actor", "critic")):
        # 旧检查点没有记录模型名（models 字段缺失或不全）：结构已校验一致，询问是否按 config 模型转换加载
        message = (
            "检查点没有记录模型名（旧格式），其结构与 config 指定的模型完全一致：\n"
            f"  actor = {config_names['actor']!r}（结构一致）\n"
            f"  critic = {config_names['critic']!r}（结构一致）\n"
            "是否按 config 指定的模型转换并继续加载？"
        )
        if not confirm(message):
            raise SystemExit("已取消续训（未确认旧检查点模型转换）。")
        print("已确认旧检查点按 config 指定的模型转换加载。", flush=True)
        return
    renamed = [
        (role, saved_names[role], config_names[role])
        for role in ("actor", "critic")
        if saved_names[role] != config_names[role]
    ]
    if not renamed:
        return
    lines = [f"  {role}: 检查点={old!r} -> config={new!r}（结构一致）" for role, old, new in renamed]
    message = "检查点模型与 config 指定模型结构完全一致，只是名称不同：\n" + "\n".join(lines)
    if not confirm(message):
        raise SystemExit("已取消续训（未确认模型更名转换）。")
    print("已确认按更名转换加载检查点模型。", flush=True)


def warn_config_differences(checkpoint: dict, cfg: Config) -> None:
    """续训时 config 应与保存检查点时相同；不同也能继续，但结果不再保证统计一致。"""
    archived = checkpoint.get("config") or {}
    diffs = []
    for name, old in archived.items():
        if name in RESUME_FREE_FIELDS or name in RESUME_MODEL_FIELDS or not hasattr(cfg, name):
            continue
        new = getattr(cfg, name)
        if old != new:
            diffs.append(f"  {name}: 检查点={old!r} 当前={new!r}")
    if diffs:
        print("[warning] 当前 config 与检查点不一致，续训结果不再保证与不中断训练统计一致：", flush=True)
        print("\n".join(diffs), flush=True)


def run(cfg: Config = CONFIG) -> None:
    device = torch.device("cuda" if cfg.cuda and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(cfg.threads)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.torch_deterministic

    num_envs = cfg.num_games * 2
    batch_size = int(num_envs * cfg.num_steps)
    minibatch_size = int(batch_size // cfg.num_minibatches)
    num_iterations = cfg.total_timesteps // batch_size
    if num_iterations <= 0:
        raise SystemExit(f"total_timesteps={cfg.total_timesteps} 不足一个 batch（{batch_size}）")
    if cfg.eval_every_iters < 0:
        raise SystemExit("eval_every_iters 不能为负（0 = 关闭评测）")
    if cfg.eval_every_iters > 0 and cfg.eval_games <= 0:
        raise SystemExit("eval_games 必须大于 0（或把 eval_every_iters 设为 0 关闭评测）")
    if not cfg.train_opponents or len(cfg.train_opponents) != len(cfg.train_opp_games):
        raise SystemExit("train_opponents 与 train_opp_games 必须非空且等长")
    if any(int(count) <= 0 for count in cfg.train_opp_games):
        raise SystemExit("train_opp_games 里每个对手的局数都必须大于 0")
    if sum(int(count) for count in cfg.train_opp_games) != cfg.num_games:
        raise SystemExit(
            f"train_opp_games 之和必须等于 num_games={cfg.num_games}，"
            f"当前为 {sum(int(count) for count in cfg.train_opp_games)}"
        )
    if not cfg.eval_opponents:
        raise SystemExit("eval_opponents 不能为空")
    # 提前解析对手名：未知名字直接报错并列出可选项
    for opponent in sorted(set(cfg.train_opponents) | set(cfg.eval_opponents)):
        resolve_opponent(opponent)
    print(
        "[train] 对手分布: "
        + ", ".join(f"{opp} x {count}" for opp, count in zip(cfg.train_opponents, cfg.train_opp_games)),
        flush=True,
    )

    checkpoint = None
    resume_path = None
    if cfg.resume_from:
        resume_path = resolve_path(cfg.resume_from)
        if not resume_path.is_file():
            raise SystemExit(f"找不到要恢复的检查点：{resume_path}")
        checkpoint = load_checkpoint(resume_path)

    start_iteration = 1
    global_step = 0
    if checkpoint is not None:
        start_iteration = int(checkpoint["iteration"]) + 1
        global_step = int(checkpoint["global_step"])

    if start_iteration > num_iterations:
        print(f"检查点已到目标轮数 {num_iterations}，无需继续训练", flush=True)
        return

    run_name = f"{cfg.exp_name}__{cfg.seed}__iter{start_iteration}__{int(time.time())}"
    if cfg.track:
        import wandb

        wandb.init(
            project=cfg.wandb_project_name,
            entity=cfg.wandb_entity,
            sync_tensorboard=True,
            config=asdict(cfg),
            name=run_name,
            save_code=True,
        )
    writer = SummaryWriter(str(resolve_path(cfg.tensorboard_dir) / run_name))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in asdict(cfg).items()])),
    )

    wrapper = Wrapper(cfg.actor_model, cfg.critic_model).to(device)
    optimizer = optim.Adam(wrapper.parameters(), lr=cfg.learning_rate, eps=1e-5)
    avg_returns = deque(maxlen=20)

    if checkpoint is not None:
        # 先检查模型结构 / 输入输出尺寸 / 命名（必要时在 CLI 询问是否按更名转换），再恢复权重
        check_resume_models(checkpoint, cfg, wrapper)
        warn_config_differences(checkpoint, cfg)
        try:
            wrapper.load_state_dict(checkpoint["agent"])
        except RuntimeError as exc:
            raise SystemExit(f"续训失败：检查点权重无法加载到 config 指定的模型（{exc}）") from exc
        optimizer.load_state_dict(checkpoint["optimizer"])
        # 训练超参一律以 config 为准：学习率不采用检查点里的旧值
        optimizer.param_groups[0]["lr"] = cfg.learning_rate
        avg_returns = deque([float(x) for x in checkpoint.get("avg_returns", [])], maxlen=20)
        print(f"[resume] {resume_path}：从第 {start_iteration} 轮 / global_step={global_step} 继续", flush=True)

    raw_env = SoccerVecEnv(
        cfg.num_games, cfg.seed, cfg.threads, cfg.train_opponents, cfg.train_opp_games, cfg.reward_shaping
    )
    envs = RecordEpisodeStatistics(raw_env)

    # ALGO Logic: Storage setup
    obs = torch.zeros((cfg.num_steps, num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((cfg.num_steps, num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((cfg.num_steps, num_envs)).to(device)
    rewards = torch.zeros((cfg.num_steps, num_envs)).to(device)
    dones = torch.zeros((cfg.num_steps, num_envs)).to(device)
    values = torch.zeros((cfg.num_steps, num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    next_obs = torch.Tensor(envs.reset()).to(device)
    next_done = torch.zeros(num_envs).to(device)
    wrapper.reset()  # 与环境同步：新 episode 开始时清空包装器的辅助历史状态

    start_time = time.time()
    sps_start_step = global_step
    for iteration in range(start_iteration, num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / num_iterations
            lrnow = frac * cfg.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, cfg.num_steps):
            global_step += num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                out = wrapper.act(next_obs)
                action, logprob, value = out["action"], out["logprob"], out["value"]
                values[step] = value
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, next_done, info = envs.step(action.cpu().numpy())
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            for idx, d in enumerate(next_done):
                if d:
                    print(f"global_step={global_step}, episodic_return={info['r'][idx]}")
                    avg_returns.append(info["r"][idx])
                    writer.add_scalar("charts/avg_episodic_return", np.average(avg_returns), global_step)
                    writer.add_scalar("charts/episodic_return", info["r"][idx], global_step)
                    writer.add_scalar("charts/episodic_length", info["l"][idx], global_step)

            # 与环境同步：本轮有 episode 结束（环境已自动重开）时清空包装器辅助状态
            if next_done.any():
                wrapper.reset()

        # bootstrap value if not done
        with torch.no_grad():
            next_value = wrapper.value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(cfg.num_steps)):
                if t == cfg.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + cfg.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the wrapper and value network
        b_inds = np.arange(batch_size)
        clipfracs = []
        for epoch in range(cfg.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_inds = b_inds[start:end]

                out = wrapper.evaluate(b_obs[mb_inds], b_actions.long()[mb_inds])
                newlogprob, entropy, newvalue = out["logprob"], out["entropy"], out["value"]
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if cfg.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Wrapper loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if cfg.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -cfg.clip_coef,
                        cfg.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * entropy_loss + v_loss * cfg.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(wrapper.parameters(), cfg.max_grad_norm)
                optimizer.step()

            if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalars(
            "charts/steps",
            {"global_step": global_step, "total_timesteps": cfg.total_timesteps},
            global_step,
        )
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/wrapper_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        sps = int((global_step - sps_start_step) / (time.time() - start_time))
        print("SPS:", sps)
        writer.add_scalar("charts/SPS", sps, global_step)

        if cfg.eval_every_iters > 0 and iteration % cfg.eval_every_iters == 0:
            results = evaluate(wrapper, cfg, device)
            # 同一指标的不同对手曲线叠在一张图上
            for metric in EVAL_TB_METRICS:
                writer.add_scalars(
                    f"eval/{metric}",
                    {opponent: results[opponent][metric] for opponent in cfg.eval_opponents},
                    global_step,
                )
            for opponent in cfg.eval_opponents:
                m = results[opponent]
                print(
                    f"[eval] global_step={global_step} vs {opponent}（{m['games']} 局）："
                    f"{m['wins']} 胜 {m['draws']} 平 {m['losses']} 负，"
                    f"进 {m['goals_for']} 失 {m['goals_against']}"
                    f"（场均 {m['goals_for_per_game']:.2f} / {m['goals_against_per_game']:.2f}）",
                    flush=True,
                )
        if cfg.save_every_iters and iteration % cfg.save_every_iters == 0:
            save_checkpoint(
                cfg,
                checkpoint_path(cfg, iteration),
                iteration=iteration,
                global_step=global_step,
                optimizer=optimizer,
                avg_returns=avg_returns,
                wrapper=wrapper,
            )

    save_checkpoint(
        cfg,
        checkpoint_path(cfg, num_iterations),
        iteration=num_iterations,
        global_step=global_step,
        optimizer=optimizer,
        avg_returns=avg_returns,
        wrapper=wrapper,
    )
    envs.close()
    writer.close()


if __name__ == "__main__":
    run(CONFIG)
