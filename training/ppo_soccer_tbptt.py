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
evaluate 可额外返回 supervised_losses，将各具名监督损失（标量或 (T,G)）与 PPO 按相同分段权重一起反传。
其中 obs_pair 是 (G, 2, OBS_DIM)，action 是 (G, 2, 2)（move/kick），done 是 (G,)；
状态列表长度由各模型 STATE_SIZES 和非零消息槽位决定；消息的具体形式（隐向量、离散符号、env msg 通道等）由包装器决定。

实现说明：
- BPTT 的 minibatch 按「局」划分，要求 num_games 能被 num_minibatches 整除；
- 截断 TBPTT 的 sequence_length / chunk_stride / initial_steps / burn_in 在 config 的「仅 TBPTT」分区里配置；
  chunk_stride 小于 sequence_length 时相邻段重叠，重叠步按覆盖次数分摊 loss 权重；
  initial_steps 指定的开头步数按步长 1 启动分块；
- 训练器读取 wrapper.bptt_horizon()：返回 0 时使用整段展平计算，返回有限值时收紧分段长度、步长、
  burn-in 与开头密集段，返回 None 时保留用户配置；
- 每个环境步的 global_step 增加 2 * num_games（与 config 里 total_timesteps 的口径一致）；
- 续训只恢复模型 / 优化器 / 轮数，不恢复环境、Actor/Critic 的状态和消息（环境重新开局，状态清零）；
- 两个可导出的 LSTM Actor 均使用 8 维消息时，确定性评测按 C++ 选手的一字节符号消息回传。
"""
from __future__ import annotations

import sys
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

if __package__:
    from . import ppo_soccer_ff as _ff
    from .checkpoint_io import atomic_output, read_checkpoint
    from .config import CONFIG, Config, validate_common_config
    from .models import MSG_DIM
    from .wrapper import TeamLSTMWrapper, supervised_loss_terms
else:
    import ppo_soccer_ff as _ff
    from checkpoint_io import atomic_output, read_checkpoint
    from config import CONFIG, Config, validate_common_config
    from models import MSG_DIM
    from wrapper import TeamLSTMWrapper, supervised_loss_terms

OBS_DIM = _ff.OBS_DIM
EVAL_TB_METRICS = _ff.EVAL_TB_METRICS
SoccerVecEnv = _ff.SoccerVecEnv
evaluate_games = _ff.evaluate_games
remaining_iterations = _ff.remaining_iterations
resolve_path = _ff.resolve_path
seed_training = _ff.seed_training

LSTM_CHECKPOINT_FORMAT = 3


def validate_config(cfg: Config) -> None:
    validate_common_config(cfg)
    for name in ("player0_msg_dim", "player1_msg_dim"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise SystemExit(f"{name} 必须是非负整数")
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
    if cfg.num_games % cfg.num_minibatches != 0:
        raise SystemExit("BPTT 按局分 minibatch，num_games 必须能被 num_minibatches 整除")
    if cfg.use_tbptt:
        for name in ("sequence_length", "chunk_stride", "initial_steps", "burn_in"):
            value = getattr(cfg, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise SystemExit(f"{name} 必须是整数")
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
    with atomic_output(path) as stream:
        torch.save(checkpoint, stream)
    print(f"[checkpoint] iter={iteration} global_step={global_step} -> {path}", flush=True)


def load_checkpoint(path: Path) -> dict:
    checkpoint = read_checkpoint(path)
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
    protocol_options = {}
    if cfg.player0_msg_dim == cfg.player1_msg_dim == MSG_DIM and {cfg.player0_model, cfg.player1_model} <= {
        "lstm", "lstm_small"
    }:
        protocol_options["protocol_messages"] = True

    def choose_action(obs_pair, done):
        nonlocal state
        action, state = wrapper.deterministic_action(
            obs_pair, done, state, device=device, **protocol_options
        )
        return action.cpu().numpy()

    was_training = wrapper.training
    wrapper.eval()
    try:
        state = wrapper.initial_state(cfg.eval_games, device)
        return evaluate_games(cfg, opponent, choose_action)
    finally:
        wrapper.train(was_training)


@torch.no_grad()
def evaluate(wrapper: TeamLSTMWrapper, cfg: Config, device: torch.device) -> dict[str, dict]:
    return {opponent: _evaluate_opponent(wrapper, cfg, device, opponent) for opponent in cfg.eval_opponents}


def run(cfg: Config = CONFIG, *, wrapper_factory=None) -> None:
    """用指定构造器创建队伍包装器，构造参数与 TeamLSTMWrapper 相同。"""
    if wrapper_factory is None:
        wrapper_factory = TeamLSTMWrapper
    with ExitStack() as resources:
        _train(cfg, resources, wrapper_factory)


def _train(cfg: Config, resources: ExitStack, wrapper_factory) -> None:
    validate_config(cfg)
    device = torch.device("cuda" if cfg.cuda and torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    torch.backends.cudnn.deterministic = cfg.torch_deterministic
    torch.set_num_threads(cfg.threads)

    num_games = cfg.num_games
    num_steps = cfg.num_steps
    num_players = 2 * num_games
    steps_per_iter = num_players * num_steps
    games_per_minibatch = num_games // cfg.num_minibatches
    print(
        f"[train] 对手分布: "
        + ", ".join(f"{opp} x {count}" for opp, count in zip(cfg.train_opponents, cfg.train_opp_games)),
        flush=True,
    )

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
    num_iterations = remaining_iterations(cfg.total_timesteps, steps_per_iter, start_iteration - 1, global_step)
    if start_iteration > num_iterations:
        if checkpoint is None:
            raise SystemExit(f"total_timesteps={cfg.total_timesteps} 不足一轮（{steps_per_iter}）")
        print(f"global_step={global_step}，剩余步数不足一轮（{steps_per_iter}）", flush=True)
        return
    final_step = global_step + (num_iterations - start_iteration + 1) * steps_per_iter
    env_seed = seed_training(cfg.seed, global_step)
    print(f"[train] num_games={num_games}, num_steps(BPTT)={num_steps}, num_iterations={num_iterations}", flush=True)

    run_name = f"{cfg.exp_name}_lstm__{cfg.seed}__iter{start_iteration}__{int(time.time())}"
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

    wrapper = wrapper_factory(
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
        num_games, env_seed, cfg.threads, cfg.train_opponents, cfg.train_opp_games, cfg.reward_shaping,
        reward_fn=cfg.reward_fn,
    )
    resources.callback(env.close)
    next_obs = env.obs
    next_done = np.zeros(num_games, dtype=np.float32)
    next_state = wrapper.initial_state(num_games, device)

    # 只按局存观测/动作；两名队友的序列在包装器里作为整体重放（BPTT）
    obs_buf = torch.zeros((num_steps, num_games, 2, OBS_DIM), device=device)
    action_buf = torch.zeros((num_steps, num_games, 2, 2), dtype=torch.long, device=device)
    logprob_buf = torch.zeros((num_steps, num_games), device=device)
    reward_buf = torch.zeros((num_steps, num_games), device=device)
    done_buf = torch.zeros((num_steps, num_games), device=device)
    value_buf = torch.zeros((num_steps, num_games), device=device)
    ep_returns = np.zeros(num_games, dtype=np.float64)
    ep_lengths = np.zeros(num_games, dtype=np.int64)

    chunk_starts = sorted(set(range(0, num_steps, stride)).union(range(initial_steps_eff)))
    chunks = [(s, min(s + seq_chunk, num_steps), max(0, s - burn_in_eff)) for s in chunk_starts]
    replay_starts = {begin for _, _, begin in chunks}
    coverage = np.zeros(num_steps, dtype=np.int64)
    for start, end, _ in chunks:
        coverage[start:end] += 1
    # 权重沿局维广播，每个时间步在所有覆盖它的分段中合计贡献一次。
    step_weights = torch.as_tensor(1.0 / coverage, dtype=torch.float32, device=device).unsqueeze(1)

    start_time = time.time()
    sps_start_step = global_step
    for iteration in range(start_iteration, num_iterations + 1):
        if cfg.anneal_lr:
            frac = 1.0 - global_step / final_step
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        rollout_states = {}
        for step in range(num_steps):
            # 保存预热起点实际用于采样的状态，包括跨 rollout 的记忆和队友消息。
            if step in replay_starts:
                rollout_states[step] = tuple(t.detach().clone() for t in next_state)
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
            next_value = wrapper.value(next_obs, next_done, next_state).reshape(-1)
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

        game_inds = np.arange(num_games)
        samples_per_epoch = num_steps * num_games
        stats = {
            name: torch.zeros((), device=device)
            for name in ("policy_loss", "value_loss", "entropy", "old_approx_kl", "approx_kl", "clipfrac")
        }
        for epoch in range(cfg.update_epochs):
            np.random.shuffle(game_inds)
            epoch_kl_sum = torch.zeros((), device=device)
            for start in range(0, num_games, games_per_minibatch):
                mb_games = torch.as_tensor(game_inds[start : start + games_per_minibatch], device=device)
                mb_obs = obs_buf[:, mb_games]
                mb_actions = action_buf[:, mb_games]
                mb_dones = done_buf[:, mb_games]
                mb_logprobs = logprob_buf[:, mb_games]
                mb_returns = returns[:, mb_games]
                mb_values = value_buf[:, mb_games]
                mb_advantages = advantages[:, mb_games]
                if cfg.norm_adv and mb_advantages.numel() > 1:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                optimizer.zero_grad()

                for chunk_start, chunk_end, begin in chunks:
                    chunk_state = wrapper.select_state(rollout_states[begin], mb_games)
                    if begin < chunk_start:
                        chunk_state = wrapper.advance_state(
                            mb_obs[begin:chunk_start], mb_dones[begin:chunk_start], chunk_state
                        )
                    segment = slice(chunk_start, chunk_end)
                    out = wrapper.evaluate(mb_obs[segment], mb_actions[segment], mb_dones[segment], chunk_state)
                    weight = step_weights[segment]
                    logratio = out["logprob"] - mb_logprobs[segment]
                    ratio = logratio.exp()
                    advantage = mb_advantages[segment]
                    clipped_ratio = ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)
                    pg_sum = (torch.maximum(-advantage * ratio, -advantage * clipped_ratio) * weight).sum()

                    newvalue = out["value"]
                    target = mb_returns[segment]
                    v_error = (newvalue - target).square()
                    if cfg.clip_vloss:
                        oldvalue = mb_values[segment]
                        clipped_value = oldvalue + (newvalue - oldvalue).clamp(-cfg.clip_coef, cfg.clip_coef)
                        v_error = torch.maximum(v_error, (clipped_value - target).square())
                    v_sum = 0.5 * (v_error * weight).sum()
                    ent_sum = (out["entropy"] * weight).sum()
                    loss_sum = pg_sum - cfg.ent_coef * ent_sum + cfg.vf_coef * v_sum
                    for name, term in supervised_loss_terms(out).items():
                        term_sum = (term * weight).sum()
                        loss_sum = loss_sum + term_sum
                        metric = f"supervised/{name}"
                        stats[metric] = stats.get(metric, 0) + term_sum.detach()
                    (loss_sum / mb_advantages.numel()).backward()

                    with torch.no_grad():
                        stats["policy_loss"] += pg_sum
                        stats["value_loss"] += v_sum
                        stats["entropy"] += ent_sum
                        stats["old_approx_kl"] += (-logratio * weight).sum()
                        epoch_kl_sum += ((logratio.expm1() - logratio) * weight).sum()
                        stats["clipfrac"] += (((ratio - 1).abs() > cfg.clip_coef) * weight).sum()

                nn.utils.clip_grad_norm_(wrapper.parameters(), cfg.max_grad_norm)
                optimizer.step()

            stats["approx_kl"] += epoch_kl_sum
            if cfg.target_kl is not None and epoch_kl_sum.item() / samples_per_epoch > cfg.target_kl:
                break

        y_pred, y_true = value_buf.cpu().numpy(), returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalars(
            "charts/steps",
            {"global_step": global_step, "total_timesteps": cfg.total_timesteps},
            global_step,
        )
        samples_updated = (epoch + 1) * samples_per_epoch
        for name, total in stats.items():
            writer.add_scalar(f"losses/{name}", total.item() / samples_updated, global_step)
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

        if iteration == num_iterations or (cfg.save_every_iters and iteration % cfg.save_every_iters == 0):
            save_checkpoint(
                cfg,
                checkpoint_path(cfg, iteration),
                iteration=iteration,
                global_step=global_step,
                wrapper=wrapper,
                optimizer=optimizer,
                avg_returns=avg_returns,
            )


if __name__ == "__main__":
    run(CONFIG)
