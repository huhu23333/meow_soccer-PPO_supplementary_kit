"""用真实比赛环境、训练入口、Adam 和事件日志验证 PPO 更新的边界。"""
import copy
import math
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training import ppo_soccer_ff as ff, ppo_soccer_tbptt as tb
from training.config import Config
from training.reward import REWARD_FUNCTIONS
from training.wrapper import TeamLSTMWrapper, Wrapper


def config(work, *, games=2, steps=4, iterations=1, **overrides):
    options = dict(
        num_games=games, num_steps=steps, total_timesteps=iterations * 2 * games * steps,
        num_minibatches=1, update_epochs=1, train_opponents=["builtin_roles"], train_opp_games=[games],
        threads=1, cuda=False, learning_rate=0.05, anneal_lr=False, gamma=0.0, gae_lambda=0.0,
        max_grad_norm=1e6, norm_adv=False, clip_vloss=False, ent_coef=0.0, vf_coef=0.0,
        actor_model="linear", critic_model="linear", player0_model="lstm_small", player1_model="lstm_small",
        critic0_model="linear", critic1_model="linear", player0_msg_dim=0, player1_msg_dim=0,
        eval_every_iters=0, save_every_iters=0, reward_shaping=0.0,
        tensorboard_dir=str(Path(work) / "logs"), checkpoint_dir=work,
    )
    options.update(overrides)
    return Config(**options)


def events(work):
    return EventAccumulator(str(next((Path(work) / "logs").iterdir()))).Reload()


@contextmanager
def observe_adam(trainer):
    """保留实际 Adam 的引用，以便同时核对权重、动量和步数。"""
    created = []
    adam = torch.optim.Adam

    def capture(*args, **kwargs):
        optimizer = adam(*args, **kwargs)
        created.append(optimizer)
        return optimizer

    with patch.object(trainer.optim, "Adam", side_effect=capture):
        yield created


class PPOUpdateTests(unittest.TestCase):
    def test_kl_rejection_preserves_accepted_parameters_adam_and_metrics(self):
        for trainer, base in ((ff, Wrapper), (tb, TeamLSTMWrapper)):
            with self.subTest(trainer=trainer.__name__), tempfile.TemporaryDirectory() as work, observe_adam(trainer) as opts:
                before_rejection = {}
                rejected_chunks = []

                class Gate(base):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.probe = torch.nn.Parameter(torch.tensor(0.0))

                    def act(self, *args, **kwargs):
                        out = super().act(*args, **kwargs)
                        out["logprob"] = torch.full_like(out["logprob"], -3.0)
                        return out

                    def evaluate(self, obs, *args, **kwargs):
                        out = super().evaluate(obs, *args, **kwargs)
                        shift = torch.zeros_like(out["logprob"])
                        if self.probe.detach().item() != 0.0:  # 首次接受的 Adam 更新触发第二批的 KL。
                            if not before_rejection:
                                before_rejection["moments"] = copy.deepcopy(opts[0].state_dict()["state"])
                                before_rejection["parameters"] = [p.detach().clone() for p in self.parameters()]
                            if trainer is ff:
                                shift.fill_(2.0)
                            else:
                                # 只有最后一帧偏离策略，这一帧被三个重叠分段覆盖。
                                shift = 2.0 * (obs[..., 0, 0] == 3).to(shift)
                            rejected_chunks.append(obs.shape[0])
                        out["logprob"] = self.probe * 0.0 - 3.0 + shift
                        out["supervised_losses"] = {"drive": (self.probe - 1.0).square()}
                        return out

                cfg = config(work, num_minibatches=2, update_epochs=3, target_kl=0.5,
                             use_tbptt=True, sequence_length=3, chunk_stride=1, initial_steps=0, burn_in=0)
                trainer.run(cfg, wrapper_factory=Gate)
                optimizer, = opts
                parameters = optimizer.param_groups[0]["params"]
                self.assertTrue(before_rejection["moments"])
                torch.testing.assert_close(optimizer.state_dict()["state"], before_rejection["moments"], rtol=0, atol=0)
                torch.testing.assert_close(parameters, before_rejection["parameters"], rtol=0, atol=0)
                self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in parameters))
                self.assertEqual(rejected_chunks, [8] if trainer is ff else [3, 3, 2, 1])
                written = events(work)
                self.assertEqual(written.Scalars("charts/optimizer_steps")[-1].value, 1)
                self.assertAlmostEqual(written.Scalars("losses/approx_kl")[-1].value, 0.0)
                self.assertAlmostEqual(written.Scalars("losses/supervised/drive")[-1].value, 1.0)
                expected_kl = (math.expm1(2.0) - 2.0) / (1 if trainer is ff else 4)
                self.assertAlmostEqual(written.Scalars("losses/stop_kl")[-1].value, expected_kl, places=5)

    def test_unequal_ff_minibatches_keep_each_samples_normalized_gradient_and_log_weight(self):
        whole = np.arange(10, dtype=np.float64)
        expected_grad = -(whole - whole.mean()) / whole.std()
        for minibatches in (1, 3):
            with self.subTest(minibatches=minibatches), tempfile.TemporaryDirectory() as work:
                gradients, sizes = [], []
                # float32 无法精确表示此旧对数概率；原策略自身重放应该得到恰好零的 KL。
                old_logprob = -262144.0 + 0.0125

                class BySeat(Wrapper):
                    def __init__(self, *args):
                        super().__init__(*args)
                        self.offsets = torch.nn.Parameter(torch.zeros(10, dtype=torch.float64))
                        self.offsets.register_hook(lambda grad: gradients.append(grad.detach().clone()))

                    def act(self, obs):
                        out = super().act(obs)
                        out["logprob"] = self.offsets.new_full((len(obs),), old_logprob)
                        out["value"] = torch.zeros_like(out["value"])
                        return out

                    def evaluate(self, obs, action):
                        ids = (2 * obs[:, 0] + obs[:, 29]).long()
                        sizes.append(len(ids))
                        shift = self.offsets[ids]
                        return {"logprob": shift + old_logprob, "value": shift * 0 + 2.0,
                                "entropy": (ids + 1).square().to(shift)}

                def seat_reward(step, shaping):
                    return 2 * step.obs[..., 0] + step.obs[..., 29]

                cfg = config(work, games=1, steps=5, num_minibatches=minibatches, norm_adv=True,
                             learning_rate=0.0, reward_fn="seat", clip_vloss=True, clip_coef=0.1)
                cfg.value_clip_coef = 0.25
                with patch.dict(REWARD_FUNCTIONS, seat=seat_reward):
                    ff.run(cfg, wrapper_factory=BySeat)
                self.assertEqual(sorted(sizes), [10] if minibatches == 1 else [3, 3, 4])
                self.assertEqual(len(gradients), len(sizes))
                recovered = sum(grad * count for grad, count in zip(gradients, sizes))
                np.testing.assert_allclose(recovered.numpy(), expected_grad, rtol=2e-6, atol=2e-7)
                written = events(work)
                self.assertEqual(written.Scalars("charts/optimizer_steps")[-1].value, minibatches)
                self.assertAlmostEqual(written.Scalars("losses/entropy")[-1].value, np.square(whole + 1).mean())
                # 旧价值为 0、新价值为 2；价值允许变化 0.25，策略裁剪系数为 0.1。
                value_error = np.maximum(np.square(2.0 - whole), np.square(0.25 - whole))
                self.assertAlmostEqual(written.Scalars("losses/value_loss")[-1].value, 0.5 * value_error.mean(), places=5)
                self.assertEqual(written.Scalars("losses/approx_kl")[-1].value, 0.0)

    def test_team_refresh_replays_new_weights_through_a_partial_batch_done(self):
        class StaggeredGames(ff.SoccerVecEnv):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                passive = np.zeros((2, 4, 5), np.int64)
                for _ in range(1198):
                    self.env.step_raw(passive)
                self.env.reset(1, 17171, 0)  # 两局真实时钟分别为 1198 和 0。
                self._raw_obs = self.env.raw()

        for refresh in (True, False):
            with self.subTest(refresh=refresh), tempfile.TemporaryDirectory() as work:
                samples = []

                class Memory(TeamLSTMWrapper):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.increment = torch.nn.Parameter(torch.tensor(1.0))

                    def initial_state(self, num_games, device=None):
                        return (torch.zeros(num_games, 1, device=device),)

                    def _forward(self, obs, done, state):
                        kept, = self._reset_on_done(state, done, self.increment.device)
                        value = (self.increment * 0).expand(len(obs))
                        logits = value[:, None].expand(-1, self.ACTION_DIM)
                        return {"value": value, "state": (kept + self.increment,), "logits0": logits, "logits1": logits}

                    def act(self, obs, done, state, device=None):
                        out = super().act(obs, done, state, device=device)
                        samples.append((self.increment.item(), state[0].flatten().clone(),
                                        out["state"][0].flatten().clone(), tuple(done)))
                        return out

                    def supervised_losses(self, obs, action, actor_out, value):
                        return {"learn_increment": (self.increment - 3.0).square()}

                cfg = config(work, iterations=2)
                cfg.refresh_recurrent_state = refresh
                with patch.object(tb, "SoccerVecEnv", StaggeredGames):
                    tb.run(cfg, wrapper_factory=Memory)
                self.assertEqual(len(samples), 8)
                self.assertEqual(samples[2][3], (True, False))
                torch.testing.assert_close(samples[2][2], torch.tensor([1.0, 3.0]))
                current_weight, next_input, _, _ = samples[4]
                self.assertGreater(current_weight, 1.0)
                # 第一局终场后的两帧和第二局全部四帧，分别构成下一轮的初态。
                expected = torch.tensor([2.0, 4.0]) * (current_weight if refresh else 1.0)
                torch.testing.assert_close(next_input, expected)

    def test_nonfinite_supervision_or_backward_never_mutates_adam(self):
        for trainer, base in ((ff, Wrapper), (tb, TeamLSTMWrapper)):
            for fault in ("loss", "backward"):
                with self.subTest(trainer=trainer.__name__, fault=fault), tempfile.TemporaryDirectory() as work:
                    initial = []

                    class Broken(base):
                        def __init__(self, *args, **kwargs):
                            super().__init__(*args, **kwargs)
                            self.probe = torch.nn.Parameter(torch.tensor(0.0))
                            initial.extend(p.detach().clone() for p in self.parameters())

                        def supervised_losses(self, obs, action, actor_out, value):
                            # sqrt(0) 的前向有限，导数为 +inf。
                            bad = self.probe * float("nan") if fault == "loss" else self.probe.sqrt()
                            return {"broken": bad}

                    with observe_adam(trainer) as opts, self.assertRaises((FloatingPointError, ValueError, RuntimeError)):
                        trainer.run(config(work, use_tbptt=True, sequence_length=3, chunk_stride=1,
                                           initial_steps=0, burn_in=0), wrapper_factory=Broken)
                    optimizer, = opts
                    self.assertFalse(optimizer.state)
                    params = optimizer.param_groups[0]["params"]
                    torch.testing.assert_close(params, initial, rtol=0, atol=0)
                    self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in params))

    def test_sampling_and_bootstrap_statistics_require_one_value_per_sample(self):
        for trainer, base, field in ((ff, Wrapper, "logprob"), (ff, Wrapper, "bootstrap"), (tb, TeamLSTMWrapper, "value"),
                                     (tb, TeamLSTMWrapper, "bootstrap")):
            with self.subTest(trainer=trainer.__name__, field=field), tempfile.TemporaryDirectory() as work:
                class BadShape(base):
                    def act(self, *args, **kwargs):
                        out = super().act(*args, **kwargs)
                        if field != "bootstrap":
                            out[field] = out[field][:1]  # 过去被广播到所有球员或局。
                        return out

                    def value(self, *args, **kwargs):
                        good = super().value(*args, **kwargs)
                        return good.unsqueeze(0) if field == "bootstrap" else good

                with observe_adam(trainer) as opts, self.assertRaises(ValueError):
                    trainer.run(config(work), wrapper_factory=BadShape)
                self.assertFalse(opts[0].state)


if __name__ == "__main__":
    unittest.main()
