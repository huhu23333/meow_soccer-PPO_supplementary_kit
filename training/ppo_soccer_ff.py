"""2v2 足球 PPO 训练（由 cleanrl 的 ppo_atari_envpool 模板迁移并改造）。

- 全部参数都在同目录的 config.py 中，本脚本不接收任何命令行参数；包括学习率在内的训练超参
  始终以 config.py 为准（续训时也一样，不采用检查点里保存的旧值）。
- 输出只有训练检查点（.pt），不再导出 player.cpp：每 save_every_iters 轮保存模型、优化器状态、
  已训练轮数 / global_step 等；把 config.resume_from 指向该文件即可续训。
- 续训按已采样的 global_step 派生新的环境、动作和洗牌种子，同一断点可复现。环境从开球重新开始。
- 训练时按 train_opponents / train_opp_games 把 num_games 局分配给多个对手（局数之和须等于 num_games）。
- 对手名分三类：builtin_*（4 个内置实现）、ep8_*（ep8_bots/ 下的第 8 集 bot，
  ep8_team* 同前缀 <name> 与 <name>.partner 成队，ep8_roles 复用内置 roles）、
  ep13_*（ep13_bots/ 下的第 13 期 bot，一份程序同时打两个位置）；评测同样适用。
- 模型定义在 training/models.py，使用统一构造 / 前向接口；普通 PPO 不使用循环状态和消息：
  传空状态列表、msg_dim=0（循环模型在此模式下从固定零状态开始）。前处理 / 后处理 / reset 在
  training/wrapper.py 的 Wrapper 包装器里，模型的输入输出维度由包装器声明自动确定。
  续训使用当前原始协议格式；模型重命名但权重结构一致时会询问是否继续。
- evaluate 可返回具名的 supervised_losses，各项按样本求平均并随 PPO 一次反传。
- 训练奖励通过 config.reward_fn 选择，逐步数据和计算接口见 training/reward.py。
- TensorBoard 的 charts/steps 同时记录当前 global_step（斜率 1 的直线）与 total_timesteps（水平线）。
- 每 eval_every_iters 轮（iter）在当前轮更新结束后评测一次：对 eval_opponents 里每个对手各打 eval_games 局，
  把进球 / 失球 / 胜平负等写入 TensorBoard；同一指标的不同对手曲线叠在一张图上（评测不消耗训练 RNG）。
- 所有路径都相对本文件解析，可从任意工作目录直接运行：
      python training/ppo_soccer_ff.py
"""
from __future__ import annotations

import copy
import random
import sys
import time
from collections import deque
from contextlib import ExitStack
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

if __package__:
    from .checkpoint_io import CHECKPOINT_FORMAT_VERSION, atomic_output, read_training_checkpoint, uses_builtin_inference
    from .config import CONFIG, HERE, TRAIN, Config, validate_common_config
    from .models import model_structure
    from .opponents import STALL_STEPS, ExternalBots, OpponentSpec, resolve_opponent
    from .reward import DEFAULT_REWARD_NAME, RewardStep, compute_reward, resolve_reward
    from .wrapper import Wrapper, supervised_loss_terms
else:
    from checkpoint_io import CHECKPOINT_FORMAT_VERSION, atomic_output, read_training_checkpoint, uses_builtin_inference
    from config import CONFIG, HERE, TRAIN, Config, validate_common_config
    from models import model_structure
    from opponents import STALL_STEPS, ExternalBots, OpponentSpec, resolve_opponent
    from reward import DEFAULT_REWARD_NAME, RewardStep, compute_reward, resolve_reward
    from wrapper import Wrapper, supervised_loss_terms

if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from soccer_env import RAW_DIM, SoccerEnv  # noqa: E402

_BUILTIN_WRAPPER = Wrapper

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


def store_policy_action(buffer, step, sample, num_steps, batch_size, device):
    """按包装器实际采样的形状和 dtype 存储 PPO 重放数据。首维是球员或局。"""
    sample = torch.as_tensor(sample)
    if sample.ndim == 0 or sample.shape[0] != batch_size:
        raise ValueError(f"policy_action 的首维应为 {batch_size}，实际形状为 {tuple(sample.shape)}")
    if buffer is None:
        buffer = torch.empty((num_steps, *sample.shape), dtype=sample.dtype, device=device)
    elif buffer.shape[1:] != sample.shape or buffer.dtype != sample.dtype:
        raise ValueError("同一训练过程中 policy_action 的样本形状和 dtype 必须一致")
    buffer[step].copy_(sample.detach())
    return buffer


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
        *,
        reward_fn: str | None = DEFAULT_REWARD_NAME,
    ):
        if num_games <= 0:
            raise ValueError("num_games 必须大于 0")
        self.num_games = num_games
        self.num_envs = 2 * num_games
        self.reset_rng = np.random.default_rng(seed)
        self.shaping = shaping
        self.reward_fn = resolve_reward(reward_fn) if reward_fn is not None else None
        self.steps_since_kick = np.zeros(num_games, dtype=np.int32)
        # 按配置把 num_games 局连续分段分给多个对手（各段局数之和已在外层校验等于 num_games）
        self.game_opponents = [name for name, count in zip(opponents, opp_games, strict=True) for _ in range(count)]
        if len(self.game_opponents) != num_games:
            raise ValueError(f"对手局数之和 {len(self.game_opponents)} 必须等于 num_games={num_games}")
        self.env = SoccerEnv(n_games=num_games, seed=seed, threads=threads)
        self.external = None
        try:
            external_specs: dict[int, OpponentSpec] = {}
            for g, name in enumerate(self.game_opponents):
                spec = resolve_opponent(name)
                if spec.builtin is not None:
                    self.env.set_opp(g, spec.builtin)
                else:
                    self.env.set_opp(g, "")  # B 队由 Python 侧外部 bot 控制
                    external_specs[g] = spec
            self.single_observation_space = SimpleNamespace(shape=(RAW_DIM,), dtype=np.int64)
            self.single_action_space = SimpleNamespace(shape=(5,), dtype=np.int64)
            if external_specs:
                self.external = ExternalBots(external_specs, num_games)
            self.last_score = np.zeros((num_games, 2), dtype=np.int32)
            self._raw_obs = self.env.raw()
        except BaseException:
            self.close()
            raise

    @property
    def obs(self):
        """A 队两个席位的官方原始整数观测，每名球员各 30 个字段。"""
        return self._raw_obs[:, :2].copy()

    def reset_episodes(self, seeds, first_kicks):
        """用指定种子重开全部局（评测用），外部 bot 同步重启。"""
        seeds = np.asarray(seeds)
        first_kicks = np.asarray(first_kicks)
        if seeds.shape != (self.num_games,) or first_kicks.shape != (self.num_games,):
            raise ValueError("每局需要一个种子和一个开球方")
        if not np.isin(first_kicks, (0, 1)).all():
            raise ValueError("开球方编号必须为 0 或 1")
        for g in range(self.num_games):
            self.env.reset(g, int(seeds[g]), int(first_kicks[g]))
        if self.external is not None:
            self.external.start_all()
        self.steps_since_kick.fill(0)
        self.last_score.fill(0)
        self._raw_obs = self.env.raw()
        return self.obs.reshape(-1, RAW_DIM)

    def reset(self):
        # 构造或自动换局时环境已在开球位；中途 reset 必须同时重开物理和外部进程。
        _, ticks = self.env.state()
        if ticks.any():
            seeds = self.reset_rng.integers(0, 2**31, size=self.num_games)
            return self.reset_episodes(seeds, np.arange(self.num_games) % 2)
        return self.obs.reshape(-1, RAW_DIM)

    def step(self, action):
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()
        action = np.asarray(action)
        if action.shape not in ((self.num_envs, 5), (self.num_games, 2, 5)):
            raise ValueError(f"每名球员须提交 AX AY KX KY MSG，期望 {(self.num_games, 2, 5)} "
                             f"或 {(self.num_envs, 5)}，收到 {action.shape}")
        if action.dtype.kind not in "iu":
            raise TypeError(f"原始控制须为整数，收到 {action.dtype}")
        if action.dtype.kind == "u" and action.dtype.itemsize == 8 and int(action.max()) > np.iinfo(np.int64).max:
            raise ValueError("原始控制无法用 int64 表示")

        raw = np.zeros((self.num_games, 4, 5), dtype=np.int64)
        raw[:, :2] = action.reshape(self.num_games, 2, 5)
        if self.external is not None:
            self.external.send(self._raw_obs)
            raw[:, 2:] = self.external.recv()[:, 2:]
        rew, done, score = self.env.step_raw(raw)
        if self.external is not None:
            for g in np.flatnonzero(done):
                if int(g) in self.external.specs:
                    self.external.restart(int(g))
        previous_obs = self._raw_obs[:, :2]
        self._raw_obs = self.env.raw()
        self.last_score = np.asarray(score, dtype=np.int32).copy()
        if self.reward_fn is None:
            # 比赛评测只读取官方终局比分。
            rewards = np.zeros(self.num_envs, dtype=np.float32)
        else:
            terminal = done.astype(bool)
            self.steps_since_kick += 1
            self.steps_since_kick[rew[:, :, 2].any(axis=1)] = 0
            repositioned = (rew[:, 0, 0] != 0) | terminal
            if STALL_STEPS > 0:
                repositioned |= self.steps_since_kick >= STALL_STEPS
            self.steps_since_kick[repositioned] = 0
            transition = RewardStep(
                obs=previous_obs, next_obs=self._raw_obs[:, :2], actions=raw[:, :2],
                kit_rewards=rew, done=terminal, score=self.last_score, repositioned=repositioned,
            )
            rewards = compute_reward(self.reward_fn, transition, self.shaping).reshape(-1)
        dones = np.repeat(done, 2)
        return self.obs.reshape(-1, RAW_DIM), rewards, dones, {"reward": rewards, "terminated": dones}

    def close(self) -> None:
        try:
            if self.external is not None:
                self.external.close_all()
        finally:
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
    # 评测用独立副本，避免干扰训练时的包装器辅助历史状态。
    eval_wrapper = copy.deepcopy(wrapper).eval()
    eval_wrapper.reset()

    def choose_action(obs_pair, done):
        return eval_wrapper.greedy_action(obs_pair.reshape(-1, RAW_DIM), device=device)

    return evaluate_games(cfg, opponent, choose_action)


def evaluate_games(cfg: Config, opponent: str, choose_action) -> dict:
    """每局首次结束时保存终局比分，忽略已自动重开局的后续结果。"""
    n = cfg.eval_games
    env = SoccerVecEnv(n, cfg.eval_seed, cfg.threads, [opponent], [n], shaping=0.0, reward_fn=None)
    try:
        games = np.arange(n)
        env.reset_episodes(cfg.eval_seed + games // 2, games % 2)
        done = np.zeros(n, dtype=bool)
        finished = np.zeros(n, dtype=bool)
        score = np.zeros((n, 2), dtype=np.int32)
        for _ in range(10000):
            action = choose_action(env.obs, done)
            _, _, player_done, _ = env.step(action)
            done = player_done.reshape(n, 2)[:, 0].astype(bool)
            just_finished = done & ~finished
            score[just_finished] = env.last_score[just_finished]
            finished |= done
            if finished.all():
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
        "trainer": "ff",
        "builtin_inference": uses_builtin_inference(wrapper, _BUILTIN_WRAPPER, "greedy_action"),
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
    with atomic_output(path) as stream:
        torch.save(checkpoint, stream)
    print(f"[checkpoint] iter={iteration} global_step={global_step} -> {path}", flush=True)


def load_checkpoint(path: Path) -> dict:
    return read_training_checkpoint(path, "ff")


def _ask_confirm(message: str) -> bool:
    print(message, flush=True)
    try:
        answer = input("确认按更名转换并继续？[y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes", "是")


def check_resume_models(checkpoint, cfg: Config, wrapper: Wrapper, confirm=_ask_confirm) -> None:
    """校验当前包装器的特征维度、全部权重形状和模型名。"""
    if checkpoint.get("dims") != wrapper.dims():
        raise SystemExit("续训失败：检查点模型输入/输出尺寸与当前包装器不一致")
    saved_names = checkpoint["models"]
    config_names = {"actor": cfg.actor_model, "critic": cfg.critic_model}
    if any(not isinstance(saved_names.get(role), str) for role in config_names):
        raise SystemExit("续训失败：检查点缺少 Actor 或 Critic 模型名")
    state = checkpoint["agent"]
    if (not all(isinstance(v, torch.Tensor) for v in state.values())
            or sorted((key, tuple(v.shape)) for key, v in state.items()) != model_structure(wrapper)):
        raise SystemExit("续训失败：检查点与当前包装器的模型结构不一致")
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


def seed_training(seed: int, global_step: int) -> int:
    """同一断点重复运行时可复现，续训开局使用独立的采样流。"""
    if global_step:
        seed = int(np.random.SeedSequence([seed, global_step]).generate_state(1)[0])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return seed


def remaining_iterations(total_timesteps: int, steps_per_iter: int, completed_iteration: int, global_step: int) -> int:
    """按检查点实际已采样的步数计算最终轮号，续训可以改变每轮采样量。"""
    return completed_iteration + max(0, total_timesteps - global_step) // steps_per_iter


def run(cfg: Config = CONFIG, *, wrapper_factory=None) -> None:
    """可通过 wrapper_factory(actor_model, critic_model) 提供自定义包装器。"""
    if wrapper_factory is None:
        wrapper_factory = Wrapper
    with ExitStack() as resources:
        _train(cfg, resources, wrapper_factory)


def _train(cfg: Config, resources: ExitStack, wrapper_factory) -> None:
    validate_common_config(cfg)
    device = torch.device("cuda" if cfg.cuda and torch.cuda.is_available() else "cpu")
    torch.set_num_threads(cfg.threads)
    torch.backends.cudnn.deterministic = cfg.torch_deterministic

    num_envs = cfg.num_games * 2
    batch_size = num_envs * cfg.num_steps
    if cfg.num_minibatches > batch_size:
        raise SystemExit(f"num_minibatches={cfg.num_minibatches} 超过批次样本数 {batch_size}")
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

    num_iterations = remaining_iterations(cfg.total_timesteps, batch_size, start_iteration - 1, global_step)
    if start_iteration > num_iterations:
        if checkpoint is None:
            raise SystemExit(f"total_timesteps={cfg.total_timesteps} 不足一个 batch（{batch_size}）")
        print(f"global_step={global_step}，剩余步数不足一个 batch（{batch_size}）", flush=True)
        return
    final_step = global_step + (num_iterations - start_iteration + 1) * batch_size
    env_seed = seed_training(cfg.seed, global_step)

    run_name = f"{cfg.exp_name}__{cfg.seed}__iter{start_iteration}__{int(time.time())}"
    if cfg.track:
        import wandb

        tracked_run = wandb.init(
            project=cfg.wandb_project_name,
            entity=cfg.wandb_entity,
            sync_tensorboard=True,
            config=asdict(cfg),
            name=run_name,
            save_code=True,
        )
        resources.callback(tracked_run.finish)
    writer = resources.enter_context(SummaryWriter(str(resolve_path(cfg.tensorboard_dir) / run_name)))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in asdict(cfg).items()])),
    )

    wrapper = wrapper_factory(cfg.actor_model, cfg.critic_model).to(device)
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
        cfg.num_games, env_seed, cfg.threads, cfg.train_opponents, cfg.train_opp_games, cfg.reward_shaping,
        reward_fn=cfg.reward_fn,
    )
    resources.callback(raw_env.close)
    envs = RecordEpisodeStatistics(raw_env)

    # ALGO Logic: Storage setup
    obs = torch.empty((cfg.num_steps, num_envs, RAW_DIM), dtype=torch.int64, device="cpu")
    actions = None  # 策略样本的形状和 dtype 由 wrapper 第一次采样决定。
    logprobs = torch.zeros((cfg.num_steps, num_envs)).to(device)
    rewards = torch.zeros((cfg.num_steps, num_envs)).to(device)
    dones = torch.zeros((cfg.num_steps, num_envs)).to(device)
    values = torch.zeros((cfg.num_steps, num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    next_obs = torch.from_numpy(envs.reset())
    next_done = torch.zeros(num_envs).to(device)
    wrapper.reset()  # 与环境同步：新 episode 开始时清空包装器的辅助历史状态

    start_time = time.time()
    sps_start_step = global_step
    for iteration in range(start_iteration, num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if cfg.anneal_lr:
            frac = 1.0 - global_step / final_step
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
            actions = store_policy_action(actions, step, out.get("policy_action", action), cfg.num_steps, num_envs, device)
            logprobs[step] = logprob

            observation, reward, done, info = envs.step(action)
            rewards[step] = torch.as_tensor(reward, device=device)
            next_obs = torch.from_numpy(observation)
            next_done = torch.as_tensor(done, dtype=torch.float32, device=device)

            finished = np.flatnonzero(done)
            for idx in finished:
                print(f"global_step={global_step}, episodic_return={info['r'][idx]}")
                avg_returns.append(info["r"][idx])
                writer.add_scalar("charts/avg_episodic_return", np.average(avg_returns), global_step)
                writer.add_scalar("charts/episodic_return", info["r"][idx], global_step)
                writer.add_scalar("charts/episodic_length", info["l"][idx], global_step)
            if finished.size:
                wrapper.reset()

        # bootstrap value if not done
        with torch.no_grad():
            next_value = wrapper.value(next_obs)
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
        b_obs = obs.flatten(0, 1)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.flatten(0, 1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the wrapper and value network
        b_inds = np.arange(batch_size)
        clipfracs = []
        supervised_totals = {}
        for epoch in range(cfg.update_epochs):
            epoch_kl = torch.zeros((), device=device)
            np.random.shuffle(b_inds)
            for mb_inds in np.array_split(b_inds, cfg.num_minibatches):
                out = wrapper.evaluate(b_obs[mb_inds], b_actions[mb_inds])
                newlogprob, entropy, newvalue = out["logprob"], out["entropy"], out["value"]
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    epoch_kl += (logratio.expm1() - logratio).sum()
                    clipfracs += [((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if cfg.norm_adv and mb_advantages.numel() > 1:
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
                for name, term in supervised_loss_terms(out).items():
                    term_sum = term.sum(dtype=torch.promote_types(term.dtype, torch.float32))
                    loss = loss + term_sum / len(mb_inds)
                    supervised_totals[name] = supervised_totals.get(name, 0.0) + term_sum.detach()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(wrapper.parameters(), cfg.max_grad_norm)
                optimizer.step()

            approx_kl = epoch_kl / batch_size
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
        for name, total in supervised_totals.items():
            writer.add_scalar(f"losses/supervised/{name}", total.item() / ((epoch + 1) * batch_size), global_step)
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
        if iteration == num_iterations or (cfg.save_every_iters and iteration % cfg.save_every_iters == 0):
            save_checkpoint(
                cfg,
                checkpoint_path(cfg, iteration),
                iteration=iteration,
                global_step=global_step,
                optimizer=optimizer,
                avg_returns=avg_returns,
                wrapper=wrapper,
            )


if __name__ == "__main__":
    run(CONFIG)
