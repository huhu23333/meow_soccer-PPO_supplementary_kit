"""普通 PPO 和 TBPTT 共用的 GAE、逐样本损失与 minibatch 更新。

损失和日志都先按样本求和。调用方用完整 minibatch 的样本数除每段损失后反传，
累加各段统计量，最后只调用一次 finish_minibatch。覆盖权重适用于全部目标和诊断。
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch


def _floating(value, name, shape=None, device=None):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} 必须是浮点张量")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name} 需要形状 {tuple(shape)}，收到 {tuple(value.shape)}")
    if device is not None and value.device != device:
        raise ValueError(f"{name} 在 {value.device}，需要 {device}")
    return value


@torch.no_grad()
def compute_gae(rewards, values, dones, next_value, next_done, gamma, gae_lambda):
    """对时间在首维的 rollout 沿各条轨迹计算原始 GAE 和 TD(lambda) 价值目标。

    dones[t] 表示 obs[t] 刚开局，因此转移 t 的终止掩码来自 t+1；最后一帧用
    next_done 和 next_value。终局的下一局价值及优势不进入这一步的回报。
    """
    _floating(rewards, "rewards")
    if rewards.ndim < 1 or not rewards.numel():
        raise ValueError("GAE 需要至少一个时间步和一个样本")
    _floating(values, "values", rewards.shape, rewards.device)
    _floating(next_value, "next_value", rewards.shape[1:], rewards.device)
    for name, flags, shape in (("dones", dones, rewards.shape), ("next_done", next_done, rewards.shape[1:])):
        if not isinstance(flags, torch.Tensor) or flags.shape != shape or flags.device != rewards.device:
            raise ValueError(f"{name} 需要形状 {tuple(shape)}，设备为 {rewards.device}")
        if flags.is_complex():
            raise TypeError(f"{name} 必须是布尔或 0/1 标记")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma 和 gae_lambda 必须在 [0,1] 内")

    dtype = torch.promote_types(torch.float32, torch.promote_types(rewards.dtype, values.dtype))
    dtype = torch.promote_types(dtype, next_value.dtype)
    values = values.to(dtype)
    ends = torch.cat((dones[1:], next_done.unsqueeze(0)))
    if ends.dtype != torch.bool and not ((ends == 0) | (ends == 1)).all().item():
        raise ValueError("GAE 的终止标记必须为 0 或 1")
    ends = ends.bool()
    if gamma == 0:
        targets = rewards.to(dtype).clone()
        return targets - values, targets
    successor = torch.cat((values[1:], next_value.to(dtype).unsqueeze(0)))
    targets = rewards.to(dtype) + gamma * successor.masked_fill(ends, 0)
    deltas = targets - values
    if gae_lambda == 0:
        return deltas, targets
    advantages = torch.empty_like(deltas)
    tail = torch.zeros_like(next_value, dtype=dtype)
    for t in reversed(range(rewards.shape[0])):
        tail = deltas[t] + gamma * gae_lambda * tail.masked_fill(ends[t], 0)
        advantages[t] = tail
    return advantages, advantages + values


def normalize_advantages(advantages):
    """对整个 rollout 用总体标准差标准化；单样本保留原优势及其训练信号。"""
    _floating(advantages, "advantages")
    if not advantages.numel():
        raise ValueError("不能标准化空优势张量")
    dtype = torch.promote_types(advantages.dtype, torch.float32)
    if advantages.numel() == 1:
        return advantages.to(dtype)
    work = advantages.double()
    # 标准化与统一缩放可交换；避免极大有限优势的方差先溢出。
    scale = work.abs().amax().clamp_min(1)
    scaled = work / scale
    std, mean = torch.std_mean(scaled, unbiased=False)
    return ((scaled - mean) / (std + 1e-8 / scale)).to(dtype)


@torch.no_grad()
def store_rollout_stat(buffer, step, value, num_steps, batch_size, device, name):
    """写入精确的 (B,) 浮点统计并返回缓冲区，float16/bfloat16 至少提升到 float32。

    状态间若出现 float64 则提升已有缓冲区；传入值的维数不会自动压缩或广播。
    """
    if num_steps <= 0 or batch_size <= 0 or not 0 <= step < num_steps:
        raise ValueError(f"{name} 的 rollout 步数或批大小无效")
    _floating(value, name, (batch_size,))
    target = torch.device(device)
    dtype = torch.promote_types(value.dtype, torch.float32)
    if buffer is None:
        buffer = torch.empty((num_steps, batch_size), dtype=dtype, device=target)
    else:
        _floating(buffer, f"{name} buffer", (num_steps, batch_size))
        if buffer.device.type != target.type or (target.index is not None and buffer.device.index != target.index):
            raise ValueError(f"{name} buffer 在 {buffer.device}，需要 {target}")
        buffer = buffer.to(dtype=torch.promote_types(buffer.dtype, dtype))
    buffer[step].copy_(value.detach())
    return buffer


def _objective(sums, cfg):
    loss = sums["policy_loss"] - cfg.ent_coef * sums["entropy"] + cfg.vf_coef * sums["value_loss"]
    for name, term in sums.items():
        if name.startswith("supervised/"):
            loss = loss + term
    return loss


def ppo_loss_sums(out, old_logprob, advantages, old_values, returns, cfg, *, weights=None, supervised_losses=None):
    """返回可反传的 PPO 损失和、各项已 detach 的覆盖加权和。样本形状为 (B,) 或 (T,G)。

    权重可与样本同形或为 (T,1)，零权重样本不贡献损失/统计。监督项可以是标量，
    其余输入必须逐样本对齐。计算保留 float64；非有限输入在 batch 汇总的 KL 中标为
    NaN，finish_minibatch 在改动参数前报告，避免按重放时间步同步 GPU。
    """
    reference = _floating(out["logprob"], "logprob")
    shape, device = reference.shape, reference.device
    if len(shape) not in (1, 2) or not reference.numel():
        raise ValueError("logprob 需要非空 (B,) 或 (T,G) 样本")
    if weights is not None:
        _floating(weights, "weights", device=device)
        if weights.shape != shape and not (len(shape) == 2 and weights.shape == (shape[0], 1)):
            raise ValueError(f"weights 需要与样本 {tuple(shape)} 同形或按时间取 (T,1)，收到 {tuple(weights.shape)}")
        weights = weights.detach().double()
    inactive = None if weights is None else weights == 0

    def sample(value, name):
        v = _floating(value, name, shape, device).double()
        return v if inactive is None else v.masked_fill(inactive, 0)

    def weighted_sum(v):
        return v.sum() if weights is None else (v * weights).sum()

    new_logp = sample(reference, "logprob")
    old_logp = sample(old_logprob, "old_logprob").detach()
    logratio = new_logp - old_logp
    adv = sample(advantages, "advantages").detach()
    value = sample(out["value"], "value")
    previous = sample(old_values, "old_values").detach()
    target = sample(returns, "returns").detach()
    entropy = sample(out["entropy"], "entropy")
    clip = cfg.clip_coef
    if not math.isfinite(clip) or clip < 0:
        raise ValueError("clip_coef 必须非负且有限")
    upper = math.log1p(clip)
    lower = math.log1p(-clip) if clip < 1 else -math.inf
    # A>=0 取比率上界，A<0 取下界。先合并 |A| 可避免 exp(logratio) 的中间溢出。
    chosen = torch.where(adv >= 0, logratio.clamp(max=upper), logratio.clamp(min=lower))
    log_magnitude = chosen + adv.abs().log()
    if weights is not None:
        log_magnitude = log_magnitude + weights.log()
    policy_sum = (-adv.sign() * log_magnitude.exp()).sum()
    value_error = (value - target).abs()
    if cfg.clip_vloss:
        vclip = cfg.value_clip_coef
        if not math.isfinite(vclip) or vclip < 0:
            raise ValueError("value_clip_coef 必须非负且有限")
        clipped_value = previous + (value - previous).clamp(-vclip, vclip)
        value_error = torch.maximum(value_error, (clipped_value - target).abs())
    # 先施加 0.5 和覆盖权重对应的平方根，防止原始平方溢出而真实加权误差有限。
    value_scale = math.sqrt(0.5) if weights is None else math.sqrt(0.5) * weights.sqrt()
    sums = {
        "policy_loss": policy_sum,
        "value_loss": (value_error * value_scale).square().sum(),
        "entropy": weighted_sum(entropy),
    }

    valid = torch.isfinite(new_logp) & torch.isfinite(old_logp) & torch.isfinite(adv)
    valid = valid & torch.isfinite(value) & torch.isfinite(previous) & torch.isfinite(target) & torch.isfinite(entropy)
    if weights is not None:
        valid = valid & torch.isfinite(weights) & (weights >= 0)
    terms = out.get("supervised_losses", {}) if supervised_losses is None else supervised_losses
    if not isinstance(terms, Mapping):
        raise TypeError("supervised_losses 必须是具名张量映射")
    for name, term in terms.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("监督项需要非空字符串名称")
        _floating(term, name, device=device)
        term = sample(term.expand(shape) if term.ndim == 0 else term, name)
        valid = valid & torch.isfinite(term)
        sums[f"supervised/{name}"] = weighted_sum(term)

    loss = _objective(sums, cfg)
    metrics = {name: term.detach() for name, term in sums.items()}
    with torch.no_grad():
        lr = logratio.detach()
        # 小量展开避免 expm1(x)-x 在接近零时丢失二阶项；大正 x 可能真的超出 float64。
        k3 = torch.where(lr.abs() < 1e-5, lr.square() * (0.5 + lr * (1 / 6 + lr / 24)), lr.expm1() - lr)
        k3 = k3.masked_fill(torch.isinf(lr), math.inf)  # 两个有限 logprob 相减本身也可能上溢。
        metrics["old_approx_kl"] = weighted_sum(-lr)
        metrics["approx_kl"] = weighted_sum(k3).masked_fill(~valid.all(), math.nan)
        metrics["clipfrac"] = weighted_sum(((lr < lower) | (lr > upper)).double())
    return loss, metrics


def accumulate_metrics(totals, sums):
    """将本段的标量和累加到 totals；名称可稀疏出现，精度随输入提升。"""
    for name, term in sums.items():
        _floating(term, name, ())
        term = term.detach()
        totals[name] = totals[name] + term if name in totals else term.clone()
    return totals


@torch.no_grad()
def _clip_gradients(parameters, limit):
    """优先使用 PyTorch 的批量裁剪；仅在范数非有限时检查梯度并以缩放的 FP64 范数重算。"""
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("max_grad_norm 必须非负且有限")
    params = list(parameters)
    try:
        torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)
        return
    except RuntimeError as exc:
        if "non-finite" not in str(exc):
            raise
    # error_if_nonfinite 在改动梯度前抛出；有限梯度自身的平方也可能超出其 dtype。
    grads = [p.grad for p in params if p.grad is not None and p.grad.numel()]
    device = grads[0].device
    maximum = torch.stack([g.abs().amax().to(device=device, dtype=torch.float64) for g in grads]).max()
    if not maximum.isfinite().item():
        raise FloatingPointError("PPO minibatch 的参数梯度包含 NaN 或 Inf")
    scale = torch.where(maximum == 0, torch.ones_like(maximum), maximum)
    squares = [(g.abs().double() / scale.to(g.device)).square().sum().to(device) for g in grads]
    norm_scaled = torch.stack(squares).sum().sqrt().clamp_min(1)
    factor = (limit / norm_scaled / scale).clamp(max=1)
    for g in grads:
        dtype = torch.complex128 if g.is_complex() else torch.float64
        g.copy_(g.to(dtype) * factor.to(g.device))


def finish_minibatch(optimizer, parameters, sums, sample_count, cfg):
    """在所有分段 backward 后门控这一个 minibatch，通过时裁剪并 step 一次。

    超阈值清梯度并返回 False。真实非有限输入、损失或梯度触发 FloatingPointError。
    无阈值时，有限 logratio 导致的独立 k3 诊断上溢可为 +inf；优化目标仍须有限。
    """
    try:
        if not math.isfinite(sample_count) or sample_count <= 0:
            raise ValueError("PPO minibatch 的有效样本数必须为正且有限")
        if cfg.target_kl is not None and (not math.isfinite(cfg.target_kl) or cfg.target_kl < 0):
            raise ValueError("target_kl 必须为空或非负有限数")
        kl_sum = _floating(sums["approx_kl"], "approx_kl", ())
        kl = (kl_sum / sample_count).item()
        if math.isnan(kl) or kl < 0:
            bad = [name for name, value in sums.items() if not value.isfinite().item()]
            raise FloatingPointError(f"PPO minibatch 输入或覆盖权重无效，KL 未定义；异常项 {bad}")
        if cfg.target_kl is not None and kl > cfg.target_kl:
            optimizer.zero_grad(set_to_none=True)
            return False
        checked = {k: _floating(v, k, (), kl_sum.device) for k, v in sums.items() if k != "approx_kl"}
        checked["total_loss"] = _objective(checked, cfg)
        if not torch.stack([v.isfinite() for v in checked.values()]).all().item():
            bad = [k for k, v in checked.items() if not v.isfinite().item()]
            raise FloatingPointError(f"PPO minibatch 的损失或统计量非有限：{', '.join(bad)}")
        _clip_gradients(parameters, cfg.max_grad_norm)
    except (FloatingPointError, RuntimeError, ValueError, TypeError, KeyError):
        optimizer.zero_grad(set_to_none=True)
        raise
    optimizer.step()
    return True
