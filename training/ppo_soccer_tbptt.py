"""LSTM / BPTT 版 PPO：两名队友作为一个整体训练（通信包含在 BPTT 里）。

本文件由 cleanrl 的 ppo_atari_lstm.py 模版改写而来，适配 soccer 2v2：
- 每局同时控制 A 队两名球员，两人共享同一个队伍奖励；
- 两名队友各自的循环状态 + 互相传递的消息放进同一条序列，默认对整段序列重放（BPTT）；
  config.use_tbptt=True 时按 sequence_length 长度、chunk_stride 步长分段反传，用 burn_in 预热状态；
  initial_steps 控制开头多少步逐起步分块（截断 TBPTT）；
  存在消息边时梯度沿传播路径穿过发送者的消息与接收者的后续决策；
  训练器按两名队友的整体联合策略处理；
- 两个队友的 Actor 可以共用（config 里 player0_model == player1_model），也可以分别指定；
  消息方向由 player0_msg_dim / player1_msg_dim 分别控制，0 表示该方向不通信；
  Critic 已从 Actor 中拆出来：critic0_model / critic1_model 分别配置，
  share_teammate_critic 控制两个队友是否共用一个 Critic；value 取两名队友 Critic 的平均；
- 模型走统一接口（training/models.py）：任意内置模型都可以当 Actor/Critic；
  每个模型用 STATE_SIZES 列表声明跨步状态张量的宽度，MLP/linear 的列表为空，
  LSTM 按需要填写；包装器按列表构造、清零、索引和重放状态，不区分每个张量的语义；
- 通信消息的实现在 training/wrapper.py 的 TeamLSTMWrapper 里，交给用户自行扩展。

与训练器约定好的固定 BPTT 接口（改动消息语义时保持不变即可）：
    state = [状态张量, ...]  # 按各模型 STATE_SIZES 拼接，元素形状 (G, 宽度)
    act(obs_pair, done, state) -> {"action","logprob","entropy","value","state"}
    evaluate(obs_seq, action_seq, done_seq, state0) -> {"logprob","entropy","value"}，(T,G)
    value(obs_pair, done, state) -> (G,)
    deterministic_action(obs_pair, done, state) -> (action, 新 state)
其中 obs_pair 是 (G, 2, OBS_DIM)，action 是 (G, 2, 2)（move/kick），done 是 (G,)；
状态列表长度由各模型 STATE_SIZES 和非零消息槽位决定；消息的具体形式（隐向量、离散符号、env msg 通道等）由包装器决定。

实现说明：
- BPTT 的 minibatch 按「局」划分，要求 num_games 能被 num_minibatches 整除；
- 截断 TBPTT 的 sequence_length / chunk_stride / initial_steps / burn_in 在 config 的「仅 TBPTT」分区里配置；
  chunk_stride 小于 sequence_length 时相邻段重叠，重叠步按覆盖次数分摊 loss 权重；
  initial_steps 指定的开头步数按步长 1 启动分块；
- 训练器读取 wrapper.bptt_horizon()：返回 0 时使用整段展平计算，返回有限值时收紧分段长度、步长、
  burn-in 与开头密集段，返回 None 时保留用户配置；
- 每轮迭代的 global_step 按 2 * num_games 累加（与 config 里 total_timesteps 的口径一致）；
- 续训只恢复模型 / 优化器 / 轮数，不恢复环境、Actor/Critic 的状态和消息（环境重新开局，状态清零）；
- 目前消息只在训练/评测进程内部传递，还没有导出成 C++ player 之间的协议消息。
"""
from __future__ import annotations

import os
import random
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from config import CONFIG, Config  # noqa: E402
from opponents import resolve_opponent  # noqa: E402
from ppo_soccer_ff import EVAL_TB_METRICS, SoccerVecEnv, resolve_path  # noqa: E402
from soccer_env import OBS_DIM  # noqa: E402
from wrapper import TeamLSTMWrapper  # noqa: E402

LSTM_CHECKPOINT_FORMAT = 3


def validate_config(cfg: Config) -> None:
    if cfg.share_teammate_network and cfg.player0_model != cfg.player1_model:
        raise SystemExit(
            "share_teammate_network=True 时要求 player0_model == player1_model；"
            f"当前 player0_model={cfg.player0_model!r} != player1_model={cfg.player1_model!r}。"
            "要分别使用两个 Actor，请把 share_teammate_network 改为 False。"
        )
    if cfg.share_teammate_critic and cfg.critic0_model != cfg.critic1_model:
        raise SystemExit(
            "share_teammate_critic=True 时要求 critic0_model == critic1_model；"
            f"当前 critic0_model={cfg.critic0_model!r} != critic1_model={cfg.critic1_model!r}。"
            "要分别使用两个 Critic，请把 share_teammate_critic 改为 False。"
        )
    if cfg.player0_msg_dim < 0 or cfg.player1_msg_dim < 0:
        raise SystemExit(
            f"消息维度必须非负，当前 player0_msg_dim={cfg.player0_msg_dim}, player1_msg_dim={cfg.player1_msg_dim}"
        )
    if cfg.share_teammate_network and cfg.player0_model == cfg.player1_model and cfg.player0_msg_dim != cfg.player1_msg_dim:
        raise SystemExit(
            "共享 Actor 要求 player0_msg_dim == player1_msg_dim，当前 "
            f"{cfg.player0_msg_dim} != {cfg.player1_msg_dim}；请改为分别建网络或统一消息维度。"
        )
    if cfg.share_teammate_critic and cfg.critic0_model == cfg.critic1_model and cfg.player0_msg_dim != cfg.player1_msg_dim:
        raise SystemExit(
            "共享 Critic 要求 player0_msg_dim == player1_msg_dim，当前 "
            f"{cfg.player0_msg_dim} != {cfg.player1_msg_dim}；请改为分别建网络或统一消息维度。"
        )
    if len(cfg.train_opponents) != len(cfg.train_opp_games):
        raise SystemExit("train_opponents 与 train_opp_games 长度不一致")
    if sum(int(x) for x in cfg.train_opp_games) != cfg.num_games:
        raise SystemExit(f"train_opp_games 之和必须等于 num_games={cfg.num_games}")
    if cfg.num_minibatches <= 0 or cfg.num_games % cfg.num_minibatches != 0:
        raise SystemExit("BPTT 按局分 minibatch，num_games 必须能被 num_minibatches 整除")
    if cfg.num_steps <= 0:
        raise SystemExit("num_steps 必须大于 0")
    if cfg.use_tbptt:
        if not (1 <= cfg.sequence_length <= cfg.num_steps):
            raise SystemExit(
                f"use_tbptt=True 时要求 1 <= sequence_length <= num_steps，当前 {cfg.sequence_length} / {cfg.num_steps}"
            )
        if not (1 <= cfg.chunk_stride <= cfg.sequence_length):
            raise SystemExit(
                "use_tbptt=True 时要求 1 <= chunk_stride <= sequence_length，"
                f"当前 chunk_stride={cfg.chunk_stride} / sequence_length={cfg.sequence_length}"
            )
        if not (0 <= cfg.initial_steps <= cfg.num_steps):
            raise SystemExit(
                f"use_tbptt=True 时要求 0 <= initial_steps <= num_steps，当前 {cfg.initial_steps} / {cfg.num_steps}"
            )
        if not (0 <= cfg.burn_in <= cfg.num_steps):
            raise SystemExit(f"use_tbptt=True 时要求 0 <= burn_in <= num_steps，当前 {cfg.burn_in}")
    for name in list(cfg.train_opponents) + list(cfg.eval_opponents):
        resolve_opponent(name)


def checkpoint_path(cfg: Config, iteration: int) -> Path:
    return resolve_path(cfg.checkpoint_dir) / f"{cfg.exp_name}_lstm_iter{iteration:07d}.pt"


def save_checkpoint(
    cfg: Config,
    path: Path,
    *,
    iteration: int,
    global_step: int,
    wrapper: TeamLSTMWrapper,
    optimizer: optim.Optimizer,
    avg_returns: deque,
) -> None:
    checkpoint = {
        "format_version": LSTM_CHECKPOINT_FORMAT,
        "config": asdict(cfg),
        "models": {
            "player0": cfg.player0_model,
            "player1": cfg.player1_model,
            "share": cfg.share_teammate_network,
            "critic0": cfg.critic0_model,
            "critic1": cfg.critic1_model,
            "share_critic": cfg.share_teammate_critic,
        },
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
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != LSTM_CHECKPOINT_FORMAT:
        raise SystemExit(
            f"检查点格式不匹配（{checkpoint.get('format_version')} != {LSTM_CHECKPOINT_FORMAT}）："
            "ppo_soccer_tbptt.py 只读自己保存的 *_lstm_iter*.pt；"
            "旧版（Critic/模型接口旧结构）的 TBPTT 检查点已不兼容，需要重新训练；"
            "ppo_soccer_ff.py 的检查点请用另一个训练器。"
        )
    return checkpoint


@torch.no_grad()
def _evaluate_opponent(
    wrapper: TeamLSTMWrapper, cfg: Config, device: torch.device, opponent: str
) -> dict:
    """用固定种子与指定对手打 cfg.eval_games 局，两名队友按确定性动作行动。"""
    n = cfg.eval_games
    env = SoccerVecEnv(n, cfg.eval_seed, cfg.threads, [opponent], [n], shaping=0.0)
    try:
        seeds = np.array([cfg.eval_seed + g // 2 for g in range(n)], dtype=np.int64)
        first_kicks = np.array([g & 1 for g in range(n)], dtype=np.int32)
        env.reset_episodes(seeds, first_kicks)
        state = wrapper.initial_state(n, device)
        done = np.zeros(n, dtype=np.float32)
        for _ in range(10000):
            action, state = wrapper.deterministic_action(env.obs, done, state, device=device)
            _, _, done_all, _ = env.step(action.reshape(-1, 2).cpu().numpy())
            done = done_all.reshape(n, 2)[:, 0].astype(np.float32)
            if done.any():
                score = env.last_score
                break
        else:
            raise RuntimeError(f"评测对局（vs {opponent}）未在 10000 步内结束")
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
def evaluate(wrapper: TeamLSTMWrapper, cfg: Config, device: torch.device) -> dict[str, dict]:
    return {opponent: _evaluate_opponent(wrapper, cfg, device, opponent) for opponent in cfg.eval_opponents}


def run(cfg: Config = CONFIG) -> None:
    validate_config(cfg)
    device = torch.device("cuda" if cfg.cuda and torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.deterministic = cfg.torch_deterministic
    torch.set_num_threads(cfg.threads)

    num_games = cfg.num_games
    num_steps = cfg.num_steps
    num_players = 2 * num_games
    steps_per_iter = num_players * num_steps
    num_iterations = cfg.total_timesteps // steps_per_iter
    if num_iterations <= 0:
        raise SystemExit(f"total_timesteps 太小：每轮需要 {steps_per_iter} 步，至少训练 1 轮")
    games_per_minibatch = num_games // cfg.num_minibatches
    print(
        f"[train] 对手分布: "
        + ", ".join(f"{opp} x {count}" for opp, count in zip(cfg.train_opponents, cfg.train_opp_games)),
        flush=True,
    )
    print(f"[train] num_games={num_games}, num_steps(BPTT)={num_steps}, num_iterations={num_iterations}", flush=True)

    checkpoint = None
    resume_path = None
    start_iteration = 1
    global_step = 0
    avg_returns = deque(maxlen=20)
    if cfg.resume_from:
        resume_path = resolve_path(cfg.resume_from)
        if not resume_path.is_file():
            raise SystemExit(f"找不到要恢复的检查点：{resume_path}")
        checkpoint = load_checkpoint(resume_path)
        start_iteration = int(checkpoint["iteration"]) + 1
        global_step = int(checkpoint["global_step"])
        avg_returns = deque([float(x) for x in checkpoint.get("avg_returns", [])], maxlen=20)
    if start_iteration > num_iterations:
        print(f"检查点已到目标轮数 {num_iterations}，无需继续训练", flush=True)
        return

    run_name = f"{cfg.exp_name}_lstm__{cfg.seed}__iter{start_iteration}__{int(time.time())}"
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

    wrapper = TeamLSTMWrapper(
        cfg.player0_model,
        cfg.player1_model,
        share_network=cfg.share_teammate_network,
        critic0_model=cfg.critic0_model,
        critic1_model=cfg.critic1_model,
        share_critic=cfg.share_teammate_critic,
        msg0_dim=cfg.player0_msg_dim,
        msg1_dim=cfg.player1_msg_dim,
    ).to(device)
    optimizer = optim.Adam(wrapper.parameters(), lr=cfg.learning_rate, eps=1e-5)

    horizon = wrapper.bptt_horizon()
    if cfg.use_tbptt:
        if horizon is None:
            seq_chunk = cfg.sequence_length
            stride = cfg.chunk_stride
            burn_in_eff = cfg.burn_in
            initial_steps_eff = cfg.initial_steps
        elif horizon == 0:
            seq_chunk = num_steps
            stride = num_steps
            burn_in_eff = 0
            initial_steps_eff = 0
        else:
            seq_chunk = min(cfg.sequence_length, horizon + 1)
            stride = max(
                1,
                min(cfg.chunk_stride, max(seq_chunk - 1, 1), horizon),
            )
            burn_in_eff = min(cfg.burn_in, horizon)
            initial_steps_eff = 0
    else:
        seq_chunk = num_steps
        stride = num_steps
        burn_in_eff = 0
        initial_steps_eff = 0
    print(
        f"[tbptt] horizon={horizon} sequence_length={seq_chunk} chunk_stride={stride} "
        f"burn_in={burn_in_eff} initial_steps={initial_steps_eff}",
        flush=True,
    )

    if checkpoint is not None:
        saved_models = checkpoint.get("models") or {}
        if saved_models and (
            saved_models.get("player0") != cfg.player0_model
            or saved_models.get("player1") != cfg.player1_model
            or saved_models.get("share", True) != cfg.share_teammate_network
            or saved_models.get("critic0") != cfg.critic0_model
            or saved_models.get("critic1") != cfg.critic1_model
            or saved_models.get("share_critic", True) != cfg.share_teammate_critic
        ):
            print(
                f"[resume] 检查点模型设置 {saved_models} 与 config 不同，将按 config 结构加载",
                flush=True,
            )
        try:
            wrapper.load_state_dict(checkpoint["agent"])
        except RuntimeError as exc:
            raise SystemExit(f"续训失败：检查点权重与 config 指定的队友网络不匹配（{exc}）") from exc
        optimizer.load_state_dict(checkpoint["optimizer"])
        optimizer.param_groups[0]["lr"] = cfg.learning_rate
        print(f"[resume] {resume_path}：从第 {start_iteration} 轮 / global_step={global_step} 继续", flush=True)

    env = SoccerVecEnv(
        num_games, cfg.seed, cfg.threads, cfg.train_opponents, cfg.train_opp_games, cfg.reward_shaping
    )
    next_obs = env.obs
    next_done = np.zeros(num_games, dtype=np.float32)
    next_state = wrapper.initial_state(num_games, device)

    # 只按局存观测/动作；两名队友的序列在包装器里作为整体重放（BPTT）
    obs_buf = torch.zeros((num_steps, num_games, 2, OBS_DIM), device=device)
    action_buf = torch.zeros((num_steps, num_games, 2, 2), device=device)
    logprob_buf = torch.zeros((num_steps, num_games), device=device)
    reward_buf = torch.zeros((num_steps, num_games), device=device)
    done_buf = torch.zeros((num_steps, num_games), device=device)
    value_buf = torch.zeros((num_steps, num_games), device=device)
    ep_returns = np.zeros(num_games, dtype=np.float64)
    ep_lengths = np.zeros(num_games, dtype=np.int64)

    start_time = time.time()
    sps_start_step = global_step
    for iteration in range(start_iteration, num_iterations + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / num_iterations
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        # BPTT 的初始状态：上一轮 rollout 结束时的 state（rollout 在 no_grad 下跑，这里无需 detach 图）
        initial_state = tuple(t.detach().clone() for t in next_state)

        for step in range(num_steps):
            global_step += num_players
            obs_buf[step] = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            done_buf[step] = torch.as_tensor(next_done, dtype=torch.float32, device=device)
            with torch.no_grad():
                out = wrapper.act(next_obs, next_done, next_state)
                action, logprob, value = out["action"], out["logprob"], out["value"]
                next_state = out["state"]
            action_buf[step] = action
            logprob_buf[step] = logprob
            value_buf[step] = value

            _, reward_all, done_all, _ = env.step(action.reshape(-1, 2).cpu().numpy())
            next_obs = env.obs
            next_done = done_all.reshape(num_games, 2)[:, 0].astype(np.float32)
            reward = reward_all.reshape(num_games, 2).mean(axis=1)
            reward_buf[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)

            ep_returns += reward
            ep_lengths += 1
            done_mask = next_done.astype(bool)
            for g in np.nonzero(done_mask)[0]:
                writer.add_scalar("charts/episodic_return", float(ep_returns[g]), global_step)
                writer.add_scalar("charts/episodic_length", float(ep_lengths[g]), global_step)
                avg_returns.append(float(ep_returns[g]))
                ep_returns[g] = 0.0
                ep_lengths[g] = 0
            if done_mask.any() and avg_returns:
                writer.add_scalar("charts/avg_episodic_return", float(np.mean(avg_returns)), global_step)

        # bootstrap + GAE（每个“样本”是一局，奖励/价值都是队伍级）
        with torch.no_grad():
            next_value = wrapper.value(next_obs, next_done, next_state).reshape(1, -1)
            next_nonterminal = 1.0 - torch.as_tensor(next_done, dtype=torch.float32, device=device)
            advantages = torch.zeros_like(reward_buf)
            lastgaelam = 0
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = next_nonterminal
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buf[t + 1]
                    nextvalues = value_buf[t + 1]
                delta = reward_buf[t] + cfg.gamma * nextvalues * nextnonterminal - value_buf[t]
                advantages[t] = lastgaelam = (
                    delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + value_buf

        b_logprobs = logprob_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = value_buf.reshape(-1)
        flat_inds = np.arange(num_steps * num_games).reshape(num_steps, num_games)
        game_inds = np.arange(num_games)

        # 分段长度、步长、burn_in、开头密集步数由包装器给出的信息传播路径自动收敛。
        chunk_starts = list(range(0, num_steps, stride))
        if cfg.use_tbptt and initial_steps_eff > 0:
            # 开头 initial_steps 步按步长 1 启动分块，不按 chunk_stride 跨步
            chunk_starts = sorted(set(chunk_starts) | set(range(0, initial_steps_eff)))
        coverage = torch.zeros(num_steps, device=device)
        for chunk_start in chunk_starts:
            coverage[chunk_start : min(chunk_start + seq_chunk, num_steps)] += 1.0
        step_weights = 1.0 / coverage

        stats = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0, "oldkl": 0.0, "clip": 0.0, "w": 0.0}
        for epoch in range(cfg.update_epochs):
            np.random.shuffle(game_inds)
            stats = {"pg": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0, "oldkl": 0.0, "clip": 0.0, "w": 0.0}
            for start in range(0, num_games, games_per_minibatch):
                mb_games = game_inds[start : start + games_per_minibatch]
                mb_flat_all = torch.as_tensor(
                    flat_inds[:, mb_games].reshape(-1), dtype=torch.long, device=device
                )
                # 在整个 minibatch 上计算 advantage 归一化统计量，各段共用
                mb_adv_mean = b_advantages[mb_flat_all].mean()
                mb_adv_std = b_advantages[mb_flat_all].std() + 1e-8
                mb_state0 = wrapper.select_state(initial_state, mb_games)
                optimizer.zero_grad()

                for chunk_start in chunk_starts:
                    chunk_end = min(chunk_start + seq_chunk, num_steps)
                    chunk_w = step_weights[chunk_start:chunk_end].repeat_interleave(len(mb_games))
                    wsum = chunk_w.sum()
                    if chunk_start == 0:
                        chunk_state = mb_state0
                    else:
                        # burn_in >= 段起点 -> 从 rollout 起点精确重放；否则从 s-burn_in 的零状态重放 burn_in 步
                        begin = max(0, chunk_start - burn_in_eff)
                        chunk_state = mb_state0 if begin == 0 else wrapper.zero_state(mb_state0)
                        if chunk_start > begin:
                            chunk_state = wrapper.advance_state(
                                obs_buf[begin:chunk_start, mb_games],
                                done_buf[begin:chunk_start, mb_games],
                                chunk_state,
                            )

                    chunk_flat = torch.as_tensor(
                        flat_inds[chunk_start:chunk_end, mb_games].reshape(-1),
                        dtype=torch.long,
                        device=device,
                    )
                    out = wrapper.evaluate(
                        obs_buf[chunk_start:chunk_end, mb_games],
                        action_buf[chunk_start:chunk_end, mb_games],
                        done_buf[chunk_start:chunk_end, mb_games],
                        chunk_state,
                    )
                    newlogprob = out["logprob"].reshape(-1)
                    entropy = out["entropy"].reshape(-1)
                    newvalue = out["value"].reshape(-1)

                    logratio = newlogprob - b_logprobs[chunk_flat]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        old_approx_kl = ((-logratio) * chunk_w).sum() / wsum
                        approx_kl = (((ratio - 1) - logratio) * chunk_w).sum() / wsum
                        clipfrac = (
                            (((ratio - 1.0).abs() > cfg.clip_coef).float() * chunk_w).sum() / wsum
                        ).item()

                    mb_advantages = b_advantages[chunk_flat]
                    if cfg.norm_adv:
                        mb_advantages = (mb_advantages - mb_adv_mean) / mb_adv_std
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    pg_terms = torch.max(pg_loss1, pg_loss2)
                    pg_sum = (pg_terms * chunk_w).sum()

                    if cfg.clip_vloss:
                        v_terms = 0.5 * torch.max(
                            (newvalue - b_returns[chunk_flat]) ** 2,
                            (
                                b_values[chunk_flat]
                                + torch.clamp(
                                    newvalue - b_values[chunk_flat],
                                    -cfg.clip_coef,
                                    cfg.clip_coef,
                                )
                                - b_returns[chunk_flat]
                            )
                            ** 2,
                        )
                    else:
                        v_terms = 0.5 * (newvalue - b_returns[chunk_flat]) ** 2
                    v_sum = (v_terms * chunk_w).sum()
                    ent_sum = (entropy * chunk_w).sum()
                    loss = (pg_sum - cfg.ent_coef * ent_sum + cfg.vf_coef * v_sum) / (
                        num_steps * len(mb_games)
                    )

                    loss.backward()
                    stats["pg"] += pg_sum.item()
                    stats["v"] += v_sum.item()
                    stats["ent"] += ent_sum.item()
                    stats["kl"] += approx_kl.item() * wsum.item()
                    stats["oldkl"] += old_approx_kl.item() * wsum.item()
                    stats["clip"] += clipfrac * wsum.item()
                    stats["w"] += wsum.item()

                nn.utils.clip_grad_norm_(wrapper.parameters(), cfg.max_grad_norm)
                optimizer.step()

            mean_kl = stats["kl"] / max(stats["w"], 1e-8)
            if cfg.target_kl is not None and mean_kl > cfg.target_kl:
                break

        n_stats = max(stats["w"], 1e-8)
        mean_pg_loss = stats["pg"] / n_stats
        mean_v_loss = stats["v"] / n_stats
        mean_entropy = stats["ent"] / n_stats
        mean_old_kl = stats["oldkl"] / n_stats
        mean_kl_all = stats["kl"] / n_stats
        mean_clipfrac = stats["clip"] / n_stats

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalars(
            "charts/steps",
            {"global_step": global_step, "total_timesteps": cfg.total_timesteps},
            global_step,
        )
        writer.add_scalar("losses/value_loss", mean_v_loss, global_step)
        writer.add_scalar("losses/policy_loss", mean_pg_loss, global_step)
        writer.add_scalar("losses/entropy", mean_entropy, global_step)
        writer.add_scalar("losses/old_approx_kl", mean_old_kl, global_step)
        writer.add_scalar("losses/approx_kl", mean_kl_all, global_step)
        writer.add_scalar("losses/clipfrac", mean_clipfrac, global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        sps = int((global_step - sps_start_step) / (time.time() - start_time))
        print("SPS:", sps, flush=True)
        writer.add_scalar("charts/SPS", sps, global_step)

        if cfg.eval_every_iters > 0 and iteration % cfg.eval_every_iters == 0:
            results = evaluate(wrapper, cfg, device)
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
                    f"进 {m['goals_for']} 失 {m['goals_against']}",
                    flush=True,
                )

        if cfg.save_every_iters and iteration % cfg.save_every_iters == 0:
            save_checkpoint(
                cfg,
                checkpoint_path(cfg, iteration),
                iteration=iteration,
                global_step=global_step,
                wrapper=wrapper,
                optimizer=optimizer,
                avg_returns=avg_returns,
            )

    save_checkpoint(
        cfg,
        checkpoint_path(cfg, num_iterations),
        iteration=num_iterations,
        global_step=global_step,
        wrapper=wrapper,
        optimizer=optimizer,
        avg_returns=avg_returns,
    )
    env.close()
    writer.close()


if __name__ == "__main__":
    run(CONFIG)
