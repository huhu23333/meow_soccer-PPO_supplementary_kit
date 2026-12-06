"""模型包装器 Wrapper：前处理 -> Actor/Critic -> 后处理，以及和环境同步的 reset。

当前实现对应既有训练流程：
    前处理：环境自带的 48 维特征直接转成 tensor；
    模型：Actor 输出 58 个 logit（移动 9 + 踢球 49），Critic 输出 1 个价值；
    后处理：把 58 个 logit 拆成两个 Categorical 分别采样/算 logprob/熵。

模型输入/输出维度由本包装器声明（训练器据此自动构造模型，不在 config 里配置）：
    INPUT_DIM      = 48
    ACTOR_OUT_DIM  = 58
    CRITIC_OUT_DIM = 1

训练器与包装器约定的固定输出（act / evaluate 返回的 dict，游戏语义可自定义，但键固定）：
    "action"  (num_envs, 2) int64  —— 训练环境 step 直接使用的动作
    "logprob" (num_envs,)          —— PPO 旧策略 log 概率
    "entropy" (num_envs,)          —— PPO 熵
    "value"   (num_envs,)          —— 状态价值
evaluate 还可返回 supervised_losses：名称到逐样本损失的映射，供训练器加权并反传。
若需要维护辅助历史状态，可在 preprocess/postprocess 里更新，并在 reset() 里清空。
"""
from __future__ import annotations

import sys
from collections.abc import Mapping

import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

if __package__:
    from .config import TRAIN
    from .models import MSG_DIM, build_model
else:
    from config import TRAIN
    from models import MSG_DIM, build_model

if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from soccer_env import N_KICK, N_MOVE, OBS_DIM  # noqa: E402


def supervised_loss_terms(output: Mapping) -> dict[str, torch.Tensor]:
    """读取 evaluate 的可选监督损失。缺少 supervised_losses 时返回空字典。

    每个非空名称对应与 logprob 同设备的浮点张量。标量扩张为每个样本的同一项，
    其余张量须与 logprob 形状完全一致。返回值保留原张量的计算图和精度。
    """
    losses = output.get("supervised_losses", {})
    if not isinstance(losses, Mapping):
        raise TypeError("supervised_losses 必须是名称到损失张量的映射")
    if not losses:
        return {}
    reference = output["logprob"]
    if not isinstance(reference, torch.Tensor):
        raise TypeError("logprob 必须是用于校验监督损失形状和设备的张量")
    terms = {}
    for name, loss in losses.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"supervised_losses 的名称必须是非空字符串，收到 {name!r}")
        if not isinstance(loss, torch.Tensor) or not loss.is_floating_point():
            raise TypeError(f"监督损失 {name!r} 必须是浮点张量")
        if loss.device != reference.device:
            raise ValueError(f"监督损失 {name!r} 在 {loss.device}，logprob 在 {reference.device}")
        if loss.ndim == 0:
            loss = loss.expand_as(reference)
        elif loss.shape != reference.shape:
            raise ValueError(f"监督损失 {name!r} 形状为 {tuple(loss.shape)}，需要标量或 {tuple(reference.shape)}")
        terms[name] = loss
    return terms


def _greedy_move_kick(logits):
    move = logits[:, :N_MOVE].argmax(dim=1)
    kick = logits[:, N_MOVE : N_MOVE + N_KICK].argmax(dim=1)
    return torch.stack((move, kick), dim=-1)


class _SupervisedWrapper(nn.Module):
    def supervised_losses(self, obs, action, actor_out, value) -> dict[str, torch.Tensor]:
        """在子类覆盖此方法，从原始观测和回放动作构造标签，返回各项逐样本损失。

        仅 evaluate 调用。输入均在模型设备上，actor_out 和 value 来自本次前向，保留梯度。
        普通 PPO 的四个形状为 (B,OBS)、(B,2)、(B,D)、(B,)；双队友为 (G,2,OBS)、
        (G,2,2)、(G,2,D)、(G,)，逐局返回一项。无跨步依赖时 G 包含展平的所有时间步。
        D 包含动作 logit 和用户追加的输出。启用钩子后，双队友包装器从 _forward 返回的
        logits0、logits1 合成 actor_out；默认路径直接将 _forward 结果交给 postprocess。
        返回字典的值为标量或形状 (B,)/(G,) 的浮点张量。
        同一批内可让缺少标签的样本贡献零。双队友循环重放时，某一步整批省略的项自动补零，
        保留该步在训练分母中的样本数。例如普通 PPO 追加一维预测后，可返回
        {"ball_x": (actor_out[:, N_MOVE + N_KICK] - obs[:, 20]).square()}。
        """
        return {}

    def _has_supervised_hook(self):
        # 实例上单独安装的可调用对象也应启用钩子。
        return getattr(self.supervised_losses, "__func__", None) is not _SupervisedWrapper.supervised_losses

    def _supervised_terms(self, output, obs, action, actor_out):
        losses = self.supervised_losses(obs, action, actor_out, output["value"])
        return supervised_loss_terms({"logprob": output["logprob"], "supervised_losses": losses})


class Wrapper(_SupervisedWrapper):
    # 包装器声明的模型输入/输出维度；模型构造时据此自动建立输入头 / 输出头
    INPUT_DIM = OBS_DIM
    ACTOR_OUT_DIM = N_MOVE + N_KICK
    CRITIC_OUT_DIM = 1

    # 训练器需要的固定输出键（act / evaluate 的返回值）
    OUTPUT_KEYS = ("action", "logprob", "entropy", "value")

    def __init__(self, actor_model: str, critic_model: str):
        super().__init__()
        # 子模块名保持 pi / vf：与历史检查点的 state_dict 键（pi.* / vf.*）兼容
        # 统一模型接口；普通 PPO 不使用循环状态和消息，msg_dim=0、state 传空列表
        self.pi = build_model(actor_model, self.INPUT_DIM, self.ACTOR_OUT_DIM, out_std=0.01, msg_dim=0)
        self.vf = build_model(critic_model, self.INPUT_DIM, self.CRITIC_OUT_DIM, out_std=1.0, msg_dim=0)
        self.reset()

    def dims(self) -> dict:
        """返回检查点里记录的模型输入/输出尺寸。"""
        return {
            "input": self.INPUT_DIM,
            "actor_out": self.ACTOR_OUT_DIM,
            "critic_out": self.CRITIC_OUT_DIM,
        }

    # ---------------- 前处理 ----------------
    def preprocess(self, obs, device=None):
        """obs（numpy 或 tensor）-> 模型输入 tensor。当前直接转 float32；可在此拼更多特征/维护历史。"""
        if device is None:
            device = next(self.parameters()).device
        return torch.as_tensor(obs, dtype=torch.float32, device=device)

    # ---------------- 后处理 ----------------
    def postprocess(self, actor_out, action=None):
        """模型原始输出 -> 固定键 dict。当前实现：58 个 logit 拆成移动/踢球两个 Categorical。"""
        move_probs = Categorical(logits=actor_out[:, :N_MOVE])
        kick_probs = Categorical(logits=actor_out[:, N_MOVE : N_MOVE + N_KICK])
        if action is None:
            action = torch.stack([move_probs.sample(), kick_probs.sample()], dim=-1)
        move, kick = action[..., 0].long(), action[..., 1].long()
        return {
            "action": action,
            "logprob": move_probs.log_prob(move) + kick_probs.log_prob(kick),
            "entropy": move_probs.entropy() + kick_probs.entropy(),
        }

    # ---------------- 训练器接口 ----------------
    def act(self, obs, device=None):
        """采样动作，返回 action/logprob/entropy/value。"""
        x = self.preprocess(obs, device)
        actor_out, _, _ = self.pi(x, [])
        out = self.postprocess(actor_out)
        out["value"] = self.vf(x, [])[0].flatten()
        return out

    def evaluate(self, obs, action, device=None):
        """对回放动作计算 logprob/entropy/value 及可选监督损失，每项形状为 (B,)。"""
        with_supervision = self._has_supervised_hook()
        if with_supervision:
            # 原始观测作为标签来源，允许自定义预处理原地变换输入。
            raw_obs = torch.as_tensor(obs, device=next(self.parameters()).device if device is None else device)
            obs = raw_obs.clone()
        x = self.preprocess(obs, device)
        actor_out, _, _ = self.pi(x, [])
        if with_supervision:
            raw_action = torch.as_tensor(action, device=actor_out.device)
            raw_actor = actor_out
            actor_out, action = raw_actor.clone(), raw_action.clone()
        out = self.postprocess(actor_out, action)
        out["value"] = self.vf(x, [])[0].flatten()
        if with_supervision:
            terms = self._supervised_terms(out, raw_obs, raw_action, raw_actor)
            if terms:
                out["supervised_losses"] = terms
        return out

    def value(self, obs, device=None):
        x = self.preprocess(obs, device)
        return self.vf(x, [])[0].flatten()

    def greedy_action(self, obs, device=None):
        """确定性动作（评测用）：对移动、踢球 logit 分别取 argmax。"""
        x = self.preprocess(obs, device)
        logits = self.pi(x, [])[0]
        return _greedy_move_kick(logits)

    # ---------------- 与环境同步的 reset ----------------
    def reset(self):
        """环境 episode 重置时调用。当前模型没有辅助历史状态，直接返回。"""
        return None


class TeamLSTMWrapper(_SupervisedWrapper):
    """两名队友作为一个整体训练的 LSTM 策略包装器（供 ppo_soccer_tbptt.py 使用）。

    训练器按两名队友的整体联合策略处理：两名队友的输入、循环状态、动作和互相传递的消息
    放在同一条序列里，BPTT 会穿过「队友消息 -> 另一名队友的后续决策」这条信息流。

    固定的 BPTT 状态形式（训练器只依赖下面这些接口；消息怎么算由本类决定）：
        state 是张量列表，元素形状均为 (G, 宽度)，按下面顺序拼接：
            Actor0 的 STATE_SIZES、Actor1 的 STATE_SIZES、
            Critic0 的 STATE_SIZES、Critic1 的 STATE_SIZES、
            非零消息维度的消息槽位（msg0_dim > 0 时一个，msg1_dim > 0 时一个）
        模型用 STATE_SIZES 声明自己要跨步传递的张量宽度；空列表表示无状态，不占槽位。
        状态数量不设上限，与该列表和消息维度一致。
        本包装器不区分每个张量的语义（h、c 或其他名称都由模型自己决定）。
        information_paths() 返回跨步信息传播边与有状态模型，供训练器判断依赖。
        bptt_horizon() 返回最大回看步数；有循环状态或消息环时返回 None。
        initial_state(G, device) -> 与该列表长度一致的零张量列表
        act(obs_pair, done, state)：
            obs_pair (G, 2, OBS_DIM)，done (G,) 标记该局是否刚结束（先清零该局状态），
            返回 {"action": (G,2,2) int64, "logprob": (G,), "entropy": (G,),
                  "value": (G,), "state": 新 state}
        evaluate(obs_seq, action_seq, done_seq, state0)：
            obs_seq (T,G,2,OBS_DIM)、action_seq (T,G,2,2)、done_seq (T,G)，
            重放整段序列（BPTT），返回逐局 logprob、entropy、value 及可选的具名监督损失，形状均为 (T,G)
        value(obs_pair, done, state) -> (G,) 价值
        deterministic_action(obs_pair, done, state) -> (action, 新 state)，评测用 argmax

    循环单元是手写单步门控（只有线性层，不含内置 LSTM/RNN）；跨步状态张量全部按列表传入传出，
    时间步之间的状态传递、消息传递和 episode 重置都由本包装器完成。

    模型配置：
      - Actor：player0_model / player1_model；share_network=True 时要求同名并共用一个网络实例，
        否则分别建网络（同名也建两套独立权重）；
      - Critic：critic0_model / critic1_model；share_critic=True 时要求同名并共用一个 critic 实例，
        否则分别建网络（同名也建两套独立权重）。
      share 为 True 但名字不同会直接拒绝运行。
    价值取两名队友 Critic 输出的平均（队伍共享奖励）。
    消息流是确定性的隐向量（tanh 到 MSG_DIM 维）；
    如果用户想换成自己的消息语义（离散消息、env msg 通道等），修改本类的
    preprocess / postprocess / _forward 和 state 形式即可，训练器依赖的固定契约不变。
    """

    ACTION_DIM = N_MOVE + N_KICK
    OUTPUT_KEYS = ("action", "logprob", "entropy", "value")

    def __init__(
        self,
        player0_model: str,
        player1_model: str,
        share_network: bool = True,
        critic0_model: str = "lstm",
        critic1_model: str = "lstm",
        share_critic: bool = True,
        msg0_dim: int = MSG_DIM,
        msg1_dim: int = MSG_DIM,
    ):
        super().__init__()
        if msg0_dim < 0 or msg1_dim < 0:
            raise SystemExit(f"消息维度必须非负，当前 msg0_dim={msg0_dim}, msg1_dim={msg1_dim}")
        if share_network and player0_model != player1_model:
            raise SystemExit(
                "share_teammate_network=True 只允许两名队友使用同一个 Actor 模型名（共享同一个网络实例）；"
                f"当前 player0_model={player0_model!r} != player1_model={player1_model!r}。"
                "如果要分别使用两个网络，请把 share_teammate_network 设为 False。"
            )
        if share_network and player0_model == player1_model and msg0_dim != msg1_dim:
            raise SystemExit(
                "共享 Actor 要求 msg0_dim == msg1_dim，当前 "
                f"msg0_dim={msg0_dim}, msg1_dim={msg1_dim}；请改为分别建网络或统一消息维度。"
            )
        in0 = OBS_DIM + msg1_dim
        in1 = OBS_DIM + msg0_dim
        net0 = build_model(player0_model, in0, self.ACTION_DIM, out_std=0.01, msg_dim=msg0_dim)
        if share_network and player0_model == player1_model:
            # 同一个网络实例：两名队友共享权重，但各自维护状态/消息
            self.models = nn.ModuleList([net0])
            self._player_indices = (0, 0)
        else:
            # 分别建两个网络（即使模型名相同也是两套独立权重）
            net1 = build_model(player1_model, in1, self.ACTION_DIM, out_std=0.01, msg_dim=msg1_dim)
            self.models = nn.ModuleList([net0, net1])
            self._player_indices = (0, 1)

        if share_critic and critic0_model != critic1_model:
            raise SystemExit(
                "share_teammate_critic=True 只允许两名队友使用同一个 Critic 模型名（共享同一个 critic 实例）；"
                f"当前 critic0_model={critic0_model!r} != critic1_model={critic1_model!r}。"
                "如果要分别使用两个 Critic，请把 share_teammate_critic 设为 False。"
            )
        if share_critic and critic0_model == critic1_model and msg0_dim != msg1_dim:
            raise SystemExit(
                "共享 Critic 要求 msg0_dim == msg1_dim，当前 "
                f"msg0_dim={msg0_dim}, msg1_dim={msg1_dim}；请改为分别建网络或统一消息维度。"
            )
        critic0 = build_model(critic0_model, in0, 1, out_std=1.0, msg_dim=0)
        if share_critic and critic0_model == critic1_model:
            self.critics = nn.ModuleList([critic0])
            self._critic_indices = (0, 0)
        else:
            critic1 = build_model(critic1_model, in1, 1, out_std=1.0, msg_dim=0)
            self.critics = nn.ModuleList([critic0, critic1])
            self._critic_indices = (0, 1)

        self._msg0_dim = msg0_dim
        self._msg1_dim = msg1_dim
        net1 = self.models[self._player_indices[1]]
        cnet0 = self.critics[self._critic_indices[0]]
        cnet1 = self.critics[self._critic_indices[1]]
        self._n_a0 = len(net0.STATE_SIZES)
        self._n_a1 = len(net1.STATE_SIZES)
        self._n_c0 = len(cnet0.STATE_SIZES)
        self._n_c1 = len(cnet1.STATE_SIZES)
        msg_sizes = ([msg0_dim] if msg0_dim > 0 else []) + ([msg1_dim] if msg1_dim > 0 else [])
        self._state_sizes = (
            list(net0.STATE_SIZES)
            + list(net1.STATE_SIZES)
            + list(cnet0.STATE_SIZES)
            + list(cnet1.STATE_SIZES)
            + msg_sizes
        )
        self.reset()

    def dims(self) -> dict:
        return {"action": self.ACTION_DIM, "msg0": self._msg0_dim, "msg1": self._msg1_dim}

    def information_paths(self) -> dict:
        """返回跨步信息传播路径与状态声明，训练器据此判断 BPTT 依赖。"""
        stateful = []
        if self.models[self._player_indices[0]].STATE_SIZES:
            stateful.append("actor0")
        if self.models[self._player_indices[1]].STATE_SIZES:
            stateful.append("actor1")
        if self.critics[self._critic_indices[0]].STATE_SIZES:
            stateful.append("critic0")
        if self.critics[self._critic_indices[1]].STATE_SIZES:
            stateful.append("critic1")
        edges = []
        if self._msg0_dim > 0:
            edges.append(("actor0", "actor1", 1))
            edges.append(("actor0", "critic1", 1))
        if self._msg1_dim > 0:
            edges.append(("actor1", "actor0", 1))
            edges.append(("actor1", "critic0", 1))
        return {
            "nodes": ("actor0", "actor1", "critic0", "critic1"),
            "stateful": tuple(stateful),
            "edges": tuple(edges),
        }

    def bptt_horizon(self):
        """返回跨步依赖的最大回看步数；存在循环状态或消息环时返回 None。"""
        info = self.information_paths()
        if info["stateful"]:
            return None
        adj = {node: [] for node in info["nodes"]}
        for src, dst, _delay in info["edges"]:
            adj[src].append(dst)
        color = {node: 0 for node in info["nodes"]}
        depth = {}

        def visit(node):
            if color[node] == 1:
                raise ValueError("cycle")
            if color[node] == 2:
                return depth[node]
            color[node] = 1
            best = 0
            for nxt in adj[node]:
                best = max(best, 1 + visit(nxt))
            color[node] = 2
            depth[node] = best
            return best

        try:
            return max(visit(node) for node in info["nodes"])
        except ValueError:
            return None

    def initial_state(self, num_games: int, device=None):
        """按各模型 STATE_SIZES 和非零消息槽位构造零状态列表。"""
        if device is None:
            device = next(self.parameters()).device
        return tuple(torch.zeros(num_games, size, device=device) for size in self._state_sizes)

    def zero_state(self, state):
        """返回形状相同的全零 state。"""
        return tuple(torch.zeros_like(t) for t in state)

    def advance_state(self, obs_seq, done_seq, state):
        """无梯度地重放一段观测，返回推进后的 state（TBPTT burn-in / 状态重建用）。"""
        with torch.no_grad():
            for t in range(obs_seq.shape[0]):
                state = self._forward(obs_seq[t], done_seq[t], state)["state"]
        return state

    def select_state(self, state, indices):
        """按局下标选出子 batch 的 state（BPTT 按局分 minibatch 用）。"""
        if len(state) == 0:
            return ()
        idx = indices if torch.is_tensor(indices) else torch.as_tensor(indices, dtype=torch.long)
        idx = idx.to(state[0].device)
        return tuple(t[idx] for t in state)

    # ---------------- 前处理 ----------------
    def preprocess(self, obs_pair, device=None):
        """obs_pair（numpy 或 tensor，(G,2,OBS_DIM)）-> float32 tensor。"""
        if device is None:
            device = next(self.parameters()).device
        return torch.as_tensor(obs_pair, dtype=torch.float32, device=device)

    def _reset_on_done(self, state, done, device):
        """episode 结束时把该局的 Actor/Critic 状态和消息清零，和环境的自动重开同步。"""
        if not state:
            return ()
        done_t = torch.as_tensor(done, dtype=torch.float32, device=device)
        keep = 1.0 - done_t.view(-1, 1)
        return tuple(t * keep for t in state)

    def _forward(self, obs_pair, done, state):
        device = next(self.parameters()).device
        obs = self.preprocess(obs_pair, device=device)
        state = self._reset_on_done(state, done, obs.device)
        i = 0

        def take(n):
            nonlocal i
            part = state[i : i + n]
            i += n
            return part

        s0 = take(self._n_a0)
        s1 = take(self._n_a1)
        cs0 = take(self._n_c0)
        cs1 = take(self._n_c1)
        if self._msg0_dim > 0:
            m0 = state[i]
            i += 1
        else:
            m0 = obs.new_empty((obs.shape[0], 0))
        if self._msg1_dim > 0:
            m1 = state[i]
            i += 1
        else:
            m1 = obs.new_empty((obs.shape[0], 0))
        # 0 号看队友 1 号上一步的消息，1 号看 0 号上一步的消息
        x0 = torch.cat([obs[:, 0], m1], dim=-1)
        x1 = torch.cat([obs[:, 1], m0], dim=-1)
        net0 = self.models[self._player_indices[0]]
        net1 = self.models[self._player_indices[1]]
        critic0 = self.critics[self._critic_indices[0]]
        critic1 = self.critics[self._critic_indices[1]]
        logits0, msg0, s0n = net0(x0, s0)
        logits1, msg1, s1n = net1(x1, s1)
        value0, _, cs0n = critic0(x0, cs0)
        value1, _, cs1n = critic1(x1, cs1)
        new_state = [*s0n, *s1n, *cs0n, *cs1n]
        if self._msg0_dim > 0:
            new_state.append(msg0)
        if self._msg1_dim > 0:
            new_state.append(msg1)
        new_state = tuple(new_state)
        return {
            "logits0": logits0,
            "logits1": logits1,
            "value": 0.5 * (value0.flatten() + value1.flatten()),  # 队友共享队伍奖励，取两名 Critic 平均
            "state": new_state,
        }

    # ---------------- 后处理 ----------------
    def postprocess(self, raw, action=None):
        """把两个队友的 58 维 logit 拆成移动/踢球两个 Categorical；返回固定键。"""
        move0 = Categorical(logits=raw["logits0"][:, :N_MOVE])
        kick0 = Categorical(logits=raw["logits0"][:, N_MOVE : N_MOVE + N_KICK])
        move1 = Categorical(logits=raw["logits1"][:, :N_MOVE])
        kick1 = Categorical(logits=raw["logits1"][:, N_MOVE : N_MOVE + N_KICK])
        if action is None:
            action = torch.stack(
                [
                    torch.stack([move0.sample(), kick0.sample()], dim=-1),
                    torch.stack([move1.sample(), kick1.sample()], dim=-1),
                ],
                dim=1,
            )
        move0_a, kick0_a = action[:, 0, 0].long(), action[:, 0, 1].long()
        move1_a, kick1_a = action[:, 1, 0].long(), action[:, 1, 1].long()
        return {
            "action": action,
            "logprob": move0.log_prob(move0_a) + kick0.log_prob(kick0_a) + move1.log_prob(move1_a) + kick1.log_prob(kick1_a),
            "entropy": move0.entropy() + kick0.entropy() + move1.entropy() + kick1.entropy(),
        }

    # ---------------- 训练器接口 ----------------
    def act(self, obs_pair, done, state, device=None):
        raw = self._forward(obs_pair, done, state)
        out = self.postprocess(raw)
        out["value"] = raw["value"]
        out["state"] = raw["state"]
        return out

    def evaluate(self, obs_seq, action_seq, done_seq, state):
        """重放训练序列；logprob、entropy、value 和每项可选监督损失均为 (T,G)。"""
        T, G = obs_seq.shape[:2]
        if self.bptt_horizon() == 0:
            # 相互独立的时间步并成一批，普通和辅助目标共用同一次前向。
            obs_seq = obs_seq.reshape(1, T * G, *obs_seq.shape[2:])
            action_seq = action_seq.reshape(1, T * G, *action_seq.shape[2:])
            done_seq = done_seq.reshape(1, T * G)

        fields = {name: [] for name in ("logprob", "entropy", "value")}
        losses_by_step = []
        examples = {}
        with_supervision = self._has_supervised_hook()
        if with_supervision:
            device = next(self.parameters()).device
        for t in range(obs_seq.shape[0]):
            obs, action = obs_seq[t], action_seq[t]
            if with_supervision:
                raw_obs = torch.as_tensor(obs, device=device)
                obs = raw_obs.clone()
            raw = self._forward(obs, done_seq[t], state)
            if with_supervision:
                actor_out = torch.stack((raw["logits0"], raw["logits1"]), dim=1)
                raw_action = torch.as_tensor(action, device=actor_out.device)
                action = raw_action.clone()
            out = self.postprocess(raw, action)
            out["value"] = raw["value"]
            for name, rows in fields.items():
                rows.append(out[name])
            if with_supervision:
                terms = self._supervised_terms(out, raw_obs, raw_action, actor_out)
                losses_by_step.append(terms)
                examples.update(terms)
            state = raw["state"]

        def time_by_game(rows):
            batch = rows[0] if len(rows) == 1 else torch.stack(rows)
            return batch.reshape(T, G)

        result = {name: time_by_game(rows) for name, rows in fields.items()}
        if examples:
            supervised = {}
            for name, example in examples.items():
                rows = [terms[name] if name in terms else torch.zeros_like(example) for terms in losses_by_step]
                supervised[name] = time_by_game(rows)
            result["supervised_losses"] = supervised
        return result

    def value(self, obs_pair, done, state, device=None):
        return self._forward(obs_pair, done, state)["value"]

    def deterministic_action(self, obs_pair, done, state, device=None, *, protocol_messages=False):
        raw = self._forward(obs_pair, done, state)
        action = torch.stack((_greedy_move_kick(raw["logits0"]), _greedy_move_kick(raw["logits1"])), dim=1)
        state = raw["state"]
        if protocol_messages:
            # 导出器用每一位表示一维消息的符号，首次观测仍由 initial_state 提供全零。
            if self._msg0_dim != MSG_DIM or self._msg1_dim != MSG_DIM:
                raise ValueError("协议评测要求两个方向各有 8 维消息")
            state = (*state[:-2], *(torch.where(m >= 0, 1.0, -1.0) for m in state[-2:]))
        return action, state

    # ---------------- 与环境同步的 reset ----------------
    def reset(self):
        """state 全部由训练器显式携带，这里没有内部缓冲需要清空。"""
        return None
