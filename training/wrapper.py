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
若需要维护辅助历史状态，可在 preprocess/postprocess 里更新，并在 reset() 里清空。
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from config import TRAIN

if str(TRAIN) not in sys.path:
    sys.path.insert(0, str(TRAIN))

from models import MSG_DIM, build_model  # noqa: E402
from soccer_env import N_KICK, N_MOVE, OBS_DIM  # noqa: E402


class Wrapper(nn.Module):
    # 包装器声明的模型输入/输出维度；模型构造时据此自动建立输入头 / 输出头
    INPUT_DIM = OBS_DIM
    ACTOR_OUT_DIM = N_MOVE + N_KICK
    CRITIC_OUT_DIM = 1

    # 训练器需要的固定输出键（act / evaluate 的返回值）
    OUTPUT_KEYS = ("action", "logprob", "entropy", "value")

    def __init__(self, actor_model: str, critic_model: str):
        super().__init__()
        # 子模块名保持 pi / vf：与历史检查点的 state_dict 键（pi.* / vf.*）兼容
        # 统一模型接口；普通 PPO 不使用循环状态和消息，msg_dim=0、state 传 None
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
        if isinstance(obs, torch.Tensor):
            return obs.to(dtype=torch.float32)
        return torch.as_tensor(obs, dtype=torch.float32, device=device)

    # ---------------- 后处理 ----------------
    def postprocess(self, actor_out, action=None):
        """模型原始输出 -> 固定键 dict。当前实现：58 个 logit 拆成移动/踢球两个 Categorical。"""
        move_probs = Categorical(logits=actor_out[:, :N_MOVE])
        kick_probs = Categorical(logits=actor_out[:, N_MOVE:])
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
        actor_out, _, _ = self.pi(x, None)
        out = self.postprocess(actor_out)
        out["value"] = self.vf(x, None)[0].flatten()
        return out

    def evaluate(self, obs, action, device=None):
        """对给定动作重算 logprob/entropy/value（PPO 更新用）。"""
        x = self.preprocess(obs, device)
        actor_out, _, _ = self.pi(x, None)
        out = self.postprocess(actor_out, action)
        out["value"] = self.vf(x, None)[0].flatten()
        return out

    def value(self, obs, device=None):
        x = self.preprocess(obs, device)
        return self.vf(x, None)[0].flatten()

    def greedy_action(self, obs, device=None):
        """确定性动作（评测用）：对移动、踢球 logit 分别取 argmax。"""
        x = self.preprocess(obs, device)
        logits = self.pi(x, None)[0]
        return torch.stack([logits[:, :N_MOVE].argmax(dim=1), logits[:, N_MOVE:].argmax(dim=1)], dim=-1)

    # ---------------- 与环境同步的 reset ----------------
    def reset(self):
        """环境 episode 重置时调用。当前模型没有辅助历史状态，直接返回。"""
        return None


class TeamLSTMWrapper(nn.Module):
    """两名队友作为一个整体训练的 LSTM 策略包装器（供 ppo_soccer_tbptt.py 使用）。

    这不是两个独立球员各训一套：两名队友的输入、循环状态、动作和互相传递的消息
    放在同一条序列里，BPTT 会穿过「队友消息 -> 另一名队友的后续决策」这条信息流。

    固定的 BPTT 状态形式（训练器只依赖下面这些接口；消息怎么算由本类决定）：
        state = (h0, c0, msg0, h1, c1, msg1, ch0, cc0, ch1, cc1)
            h0/c0, h1/c1: (1, G, H_actor)，两名队友各自的 Actor 状态；无状态模型（MLP）为 None
            msg0/msg1:    (G, MSG_DIM)，各自上一步发出的消息，下一步给队友用
            ch0/cc0, ch1/cc1: (1, G, H_critic)，两名队友各自的 Critic 状态；无状态模型为 None
        （MLP/linear 在 BPTT 中作为无状态 Actor/Critic 使用；LSTM 在普通 PPO 中每次收到 state=None，
         等价于固定零状态，循环功能退化为 stateless。）
        initial_state(G, device) -> 初始 state（h/c/msg 全零）
        act(obs_pair, done, state)：
            obs_pair (G, 2, OBS_DIM)，done (G,) 标记该局是否刚结束（先清零该局状态），
            返回 {"action": (G,2,2) int64, "logprob": (G,), "entropy": (G,),
                  "value": (G,), "state": 新 state}
        evaluate(obs_seq, action_seq, done_seq, state0)：
            obs_seq (T,G,2,OBS_DIM)、action_seq (T,G,2,2)、done_seq (T,G)，
            按同一套前向重放整段序列（BPTT），返回 {"logprob","entropy","value"}，形状 (T,G)
        value(obs_pair, done, state) -> (G,) 价值
        deterministic_action(obs_pair, done, state) -> (action, 新 state)，评测用 argmax

    循环单元是手写单步门控（只有线性层，不含内置 LSTM/RNN）；h/c 状态全部显式传入传出，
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

    INPUT_DIM = OBS_DIM + MSG_DIM  # 自己的 obs + 队友上一步消息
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
    ):
        super().__init__()
        if share_network and player0_model != player1_model:
            raise SystemExit(
                "share_teammate_network=True 只允许两名队友使用同一个 Actor 模型名（共享同一个网络实例）；"
                f"当前 player0_model={player0_model!r} != player1_model={player1_model!r}。"
                "如果要分别使用两个网络，请把 share_teammate_network 设为 False。"
            )
        net0 = build_model(
            player0_model, self.INPUT_DIM, self.ACTION_DIM, out_std=0.01, msg_dim=MSG_DIM
        )
        if share_network and player0_model == player1_model:
            # 同一个网络实例：两名队友共享权重，但各自维护状态/消息
            self.models = nn.ModuleList([net0])
            self._player_indices = (0, 0)
        else:
            # 分别建两个网络（即使模型名相同也是两套独立权重）
            net1 = build_model(
                player1_model, self.INPUT_DIM, self.ACTION_DIM, out_std=0.01, msg_dim=MSG_DIM
            )
            self.models = nn.ModuleList([net0, net1])
            self._player_indices = (0, 1)

        if share_critic and critic0_model != critic1_model:
            raise SystemExit(
                "share_teammate_critic=True 只允许两名队友使用同一个 Critic 模型名（共享同一个 critic 实例）；"
                f"当前 critic0_model={critic0_model!r} != critic1_model={critic1_model!r}。"
                "如果要分别使用两个 Critic，请把 share_teammate_critic 设为 False。"
            )
        critic0 = build_model(critic0_model, self.INPUT_DIM, 1, out_std=1.0, msg_dim=0)
        if share_critic and critic0_model == critic1_model:
            self.critics = nn.ModuleList([critic0])
            self._critic_indices = (0, 0)
        else:
            critic1 = build_model(critic1_model, self.INPUT_DIM, 1, out_std=1.0, msg_dim=0)
            self.critics = nn.ModuleList([critic0, critic1])
            self._critic_indices = (0, 1)
        self.reset()

    def dims(self) -> dict:
        return {"input": self.INPUT_DIM, "action": self.ACTION_DIM, "msg": MSG_DIM}

    @staticmethod
    def _state_pair(model, num_games: int, device=None):
        if getattr(model, "STATEFUL", False):
            return (
                torch.zeros(1, num_games, model.HIDDEN, device=device),
                torch.zeros(1, num_games, model.HIDDEN, device=device),
            )
        return None, None

    def initial_state(self, num_games: int, device=None):
        net0 = self.models[self._player_indices[0]]
        net1 = self.models[self._player_indices[1]]
        cnet0 = self.critics[self._critic_indices[0]]
        cnet1 = self.critics[self._critic_indices[1]]
        h0, c0 = self._state_pair(net0, num_games, device)
        h1, c1 = self._state_pair(net1, num_games, device)
        ch0, cc0 = self._state_pair(cnet0, num_games, device)
        ch1, cc1 = self._state_pair(cnet1, num_games, device)
        m0 = torch.zeros(num_games, MSG_DIM, device=device)
        m1 = torch.zeros(num_games, MSG_DIM, device=device)
        return (h0, c0, m0, h1, c1, m1, ch0, cc0, ch1, cc1)

    def zero_state(self, state):
        """返回形状相同的全零 state（TBPTT 非首段冷启动用）。"""
        return tuple(torch.zeros_like(t) if t is not None else None for t in state)

    def advance_state(self, obs_seq, done_seq, state):
        """无梯度地重放一段观测，返回推进后的 state（TBPTT burn-in / 状态重建用）。"""
        with torch.no_grad():
            for t in range(obs_seq.shape[0]):
                state = self._forward(obs_seq[t], done_seq[t], state)["state"]
        return state

    def select_state(self, state, indices):
        """按局下标选出子 batch 的 state（BPTT 按局分 minibatch 用）。"""
        idx = indices if torch.is_tensor(indices) else torch.as_tensor(indices, dtype=torch.long)
        device = next(t.device for t in state if t is not None)
        idx = idx.to(device)
        return tuple(
            None if t is None else (t[:, idx] if t.dim() == 3 else t[idx]) for t in state
        )

    # ---------------- 前处理 ----------------
    def preprocess(self, obs_pair, device=None):
        """obs_pair（numpy 或 tensor，(G,2,OBS_DIM)）-> float32 tensor。"""
        if isinstance(obs_pair, torch.Tensor):
            return obs_pair.to(dtype=torch.float32)
        return torch.as_tensor(obs_pair, dtype=torch.float32, device=device)

    def _reset_on_done(self, state, done, device):
        """episode 结束时把该局的 Actor/Critic 状态和消息清零，和环境的自动重开同步。"""
        done_t = done if torch.is_tensor(done) else torch.as_tensor(done, dtype=torch.float32, device=device)
        keep = 1.0 - done_t.to(device=device, dtype=torch.float32).view(-1, 1)
        keep_h = keep.unsqueeze(0)
        return tuple(
            None if t is None else t * (keep_h if t.dim() == 3 else keep) for t in state
        )

    def _forward(self, obs_pair, done, state):
        device = next(self.parameters()).device
        obs = self.preprocess(obs_pair, device=device)
        h0, c0, m0, h1, c1, m1, ch0, cc0, ch1, cc1 = self._reset_on_done(state, done, obs.device)
        # 0 号看队友 1 号上一步的消息，1 号看 0 号上一步的消息
        x0 = torch.cat([obs[:, 0], m1], dim=-1)
        x1 = torch.cat([obs[:, 1], m0], dim=-1)
        net0 = self.models[self._player_indices[0]]
        net1 = self.models[self._player_indices[1]]
        critic0 = self.critics[self._critic_indices[0]]
        critic1 = self.critics[self._critic_indices[1]]

        def pair(h, c):
            return None if h is None else (h, c)

        def unpack(new_state):
            return (None, None) if new_state is None else new_state

        logits0, msg0, s0 = net0(x0, pair(h0, c0))
        logits1, msg1, s1 = net1(x1, pair(h1, c1))
        value0, _, cs0 = critic0(x0, pair(ch0, cc0))
        value1, _, cs1 = critic1(x1, pair(ch1, cc1))
        h0n, c0n = unpack(s0)
        h1n, c1n = unpack(s1)
        ch0n, cc0n = unpack(cs0)
        ch1n, cc1n = unpack(cs1)
        return {
            "logits0": logits0,
            "logits1": logits1,
            "value": 0.5 * (value0.flatten() + value1.flatten()),  # 队友共享队伍奖励，取两名 Critic 平均
            "state": (h0n, c0n, msg0, h1n, c1n, msg1, ch0n, cc0n, ch1n, cc1n),
        }

    # ---------------- 后处理 ----------------
    def postprocess(self, raw, action=None):
        """把两个队友的 58 维 logit 拆成移动/踢球两个 Categorical；返回固定键。"""
        move0 = Categorical(logits=raw["logits0"][:, :N_MOVE])
        kick0 = Categorical(logits=raw["logits0"][:, N_MOVE:])
        move1 = Categorical(logits=raw["logits1"][:, :N_MOVE])
        kick1 = Categorical(logits=raw["logits1"][:, N_MOVE:])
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
        """对整段序列重放并重算 logprob/entropy/value；BPTT 的关键接口。"""
        logprobs, entropies, values = [], [], []
        for t in range(obs_seq.shape[0]):
            raw = self._forward(obs_seq[t], done_seq[t], state)
            out = self.postprocess(raw, action_seq[t])
            logprobs.append(out["logprob"])
            entropies.append(out["entropy"])
            values.append(raw["value"])
            state = raw["state"]
        return {"logprob": torch.stack(logprobs), "entropy": torch.stack(entropies), "value": torch.stack(values)}

    def value(self, obs_pair, done, state, device=None):
        return self._forward(obs_pair, done, state)["value"]

    def deterministic_action(self, obs_pair, done, state, device=None):
        raw = self._forward(obs_pair, done, state)
        action = torch.stack(
            [
                torch.stack([raw["logits0"][:, :N_MOVE].argmax(1), raw["logits0"][:, N_MOVE:].argmax(1)], dim=-1),
                torch.stack([raw["logits1"][:, :N_MOVE].argmax(1), raw["logits1"][:, N_MOVE:].argmax(1)], dim=-1),
            ],
            dim=1,
        )
        return action, raw["state"]

    # ---------------- 与环境同步的 reset ----------------
    def reset(self):
        """state 全部由训练器显式携带，这里没有内部缓冲需要清空。"""
        return None
