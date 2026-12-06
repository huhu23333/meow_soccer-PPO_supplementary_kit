"""通过实际训练入口检验自定义监督梯度、Reward 和 TensorBoard 指标。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training import ppo_soccer_ff as ff, ppo_soccer_tbptt as tbptt
from training.config import Config
from training.reward import REWARD_FUNCTIONS
from training.wrapper import N_KICK, TeamLSTMWrapper, Wrapper, supervised_loss_terms


class TrainingExtensionTests(unittest.TestCase):
    def test_supervision_and_reward_reach_both_ppo_updates(self):
        for mode in ("ff", "flat", "full", "truncated"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                trainer = ff if mode == "ff" else tbptt
                base = Wrapper if mode == "ff" else TeamLSTMWrapper
                wrappers = []
                reward_steps = []

                def per_player_reward(step, shaping):
                    self.assertEqual(step.actions.shape, (2, 2, 5))
                    self.assertEqual(step.obs.shape, (2, 2, 30))
                    self.assertEqual(step.obs.dtype, np.int64)
                    self.assertEqual(step.kit_rewards.shape, (2, 4, 3))
                    reward_steps.append(step)
                    return np.tile([3.0, 7.0], (2, 1))

                class Policy(base):
                    ACTOR_OUT_DIM = Wrapper.ACTOR_OUT_DIM + 1
                    ACTION_DIM = TeamLSTMWrapper.ACTION_DIM + 1

                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.offset = torch.nn.Parameter(torch.zeros(()))
                        critics = self.vf if mode == "ff" else self.critics
                        with torch.no_grad():
                            for p in critics.parameters():
                                p.zero_()
                        wrappers.append(self)

                    def supervised_losses(self, obs, action, actor_out, value):
                        # 官方原始观测的 T 从 0 开始，五帧的标签依次为 1..5。
                        tick = obs[:, 0] if mode == "ff" else obs[:, 0, 0]
                        target = 1 + tick
                        head_error = (actor_out[..., -1] - 1).square()
                        if mode != "ff":
                            head_error = head_error.mean(dim=-1)
                        return {"time": (self.offset - target).square(),
                                "offset": 0.5 * (self.offset - 2).square(),
                                "extra_head": head_error,
                                "half_constant": actor_out.new_tensor(4096.0, dtype=torch.float16)}

                model = "linear" if mode == "flat" else "lstm_small"
                cfg = Config(
                    exp_name=mode, num_games=2, num_steps=5, num_minibatches=1, total_timesteps=20,
                    actor_model="linear", critic_model="linear", player0_model=model, player1_model=model,
                    critic0_model="linear", critic1_model="linear", player0_msg_dim=0, player1_msg_dim=0,
                    use_tbptt=mode == "truncated", sequence_length=3, chunk_stride=2, initial_steps=0,
                    burn_in=1, threads=1, cuda=False, update_epochs=1, gamma=0, max_grad_norm=1e6,
                    reward_fn="per_player", reward_shaping=0.0, train_opponents=["builtin_roles"],
                    train_opp_games=[2], eval_every_iters=int(mode == "ff"), eval_games=1,
                    eval_opponents=["builtin_roles"], save_every_iters=0, checkpoint_dir=work,
                    tensorboard_dir=str(Path(work) / "logs"),
                )
                with patch.dict(REWARD_FUNCTIONS, per_player=per_player_reward):
                    trainer.run(cfg, wrapper_factory=Policy)
                self.assertEqual(len(reward_steps), cfg.num_steps)
                policy, = wrappers
                # d/d offset [mean((offset-t)^2) + .5*(offset-2)^2] 在 0 处为 -8。
                self.assertAlmostEqual(policy.offset.grad.item(), -8.0, places=5)
                self.assertGreater(policy.offset.item(), 0)
                actor = policy.pi if mode == "ff" else policy.models[0]
                head = actor[0] if isinstance(actor, torch.nn.Sequential) else actor.head
                self.assertNotEqual(head.bias.grad[-1].item(), 0)
                events = EventAccumulator(str(next((Path(work) / "logs").iterdir())))
                events.Reload()
                self.assertAlmostEqual(events.Scalars("losses/supervised/time")[-1].value, 11.0, places=5)
                self.assertAlmostEqual(events.Scalars("losses/supervised/offset")[-1].value, 2.0, places=5)
                self.assertEqual(events.Scalars("losses/supervised/half_constant")[-1].value, 4096.0)
                # gamma=0，初始价值为零。FF 对 3、7 各算价值损失，队伍策略使用均值 5。
                expected_value_loss = 14.5 if mode == "ff" else 12.5
                self.assertAlmostEqual(events.Scalars("losses/value_loss")[-1].value, expected_value_loss, places=5)

    def test_extra_head_never_changes_the_kick_space(self):
        class Single(Wrapper):
            ACTOR_OUT_DIM = Wrapper.ACTOR_OUT_DIM + 1

        class Team(TeamLSTMWrapper):
            ACTION_DIM = TeamLSTMWrapper.ACTION_DIM + 1

        with torch.no_grad():
            obs = torch.zeros(16, 2, ff.RAW_DIM, dtype=torch.int64)
            done = torch.zeros(16)
            single = Single("linear", "linear")
            team = Team("linear", "linear", critic0_model="linear", critic1_model="linear", msg0_dim=0, msg1_dim=0)
            for layer in (single.pi[0], team.models[0][0]):
                layer.weight.zero_()
                layer.bias.zero_()
                layer.bias[-1] = 1000.0
            greedy, _ = team.deterministic_action(obs, done, ())
            self.assertTrue((greedy[..., :4] == 0).all())
            self.assertTrue((single.greedy_action(obs[:, 0])[..., :4] == 0).all())
            for out in (single.act(obs[:, 0]), team.act(obs, done, ())):
                self.assertEqual(out["action"].shape[-1], 5)
                self.assertTrue((out["policy_action"][..., 1] < N_KICK).all())

    def test_sparse_recurrent_supervision_preserves_each_terms_timestep(self):
        class Sparse(TeamLSTMWrapper):
            def supervised_losses(self, obs, action, actor_out, value):
                tick = int(obs[0, 0, 0])
                if tick == 1:
                    return {"early": value + 1}
                if tick == 3:
                    return {"late": value + 2}
                return {}

        model = Sparse("lstm_small", "lstm_small", critic0_model="linear", critic1_model="linear")
        obs = torch.zeros(4, 2, 2, ff.RAW_DIM, dtype=torch.int64)
        obs[:, 0, 0, 0] = torch.arange(4)
        out = model.evaluate(obs, torch.zeros(4, 2, 2, 2, dtype=torch.long), torch.zeros(4, 2),
                             model.initial_state(2))
        terms = supervised_loss_terms(out)
        for name, tick, offset in [("early", 1, 1), ("late", 3, 2)]:
            expected = torch.zeros(4, 2)
            expected[tick] = out["value"][tick].detach() + offset
            torch.testing.assert_close(terms[name], expected)
        (terms["early"] + terms["late"]).sum().backward()
        torch.testing.assert_close(model.critics[0][0].bias.grad, torch.tensor([4.0]))

    def test_legacy_team_keeps_its_private_actor_output_format(self):
        class LegacyTeam(TeamLSTMWrapper):
            def _forward(self, obs_pair, done, state):
                raw = super()._forward(obs_pair, done, state)
                return {"players": (raw["logits0"], raw["logits1"]), "state": raw["state"], "value": raw["value"]}

            def postprocess(self, raw, action=None):
                first, second = raw["players"]
                return super().postprocess({"logits0": first, "logits1": second}, action)

        model = LegacyTeam("linear", "linear", critic0_model="linear", critic1_model="linear", msg0_dim=0, msg1_dim=0)
        obs = torch.zeros(3, 2, 2, ff.RAW_DIM, dtype=torch.int64)
        done = torch.zeros(3, 2)
        samples = [model.act(frame, d, ()) for frame, d in zip(obs, done)]
        result = model.evaluate(obs, torch.stack([s["policy_action"] for s in samples]), done, ())
        torch.testing.assert_close(result["logprob"], torch.stack([s["logprob"] for s in samples]))
        self.assertEqual(supervised_loss_terms(result), {})

    def test_optional_loss_terms_reject_bad_shapes_and_types(self):
        output = {"logprob": torch.zeros(2, 3)}
        self.assertEqual(supervised_loss_terms(output), {})
        for term in (torch.zeros(2, 1), torch.zeros(2, 3, dtype=torch.long), 1.0):
            with self.subTest(term=term), self.assertRaises((ValueError, TypeError)):
                supervised_loss_terms({**output, "supervised_losses": {"bad": term}})

    def test_custom_reward_receives_reset_masks_even_with_zero_shaping(self):
        flags = []

        def from_restart(step, shaping):
            if step.repositioned[0]:
                flags.append((bool(step.done[0]), int(step.next_obs[0, 0, 1])))
            return np.repeat(step.repositioned[:, None], 2, axis=1)

        with patch.dict(REWARD_FUNCTIONS, restart=from_restart):
            env = ff.SoccerVecEnv(1, 3, 1, ["builtin_roles"], [1], shaping=0.0, reward_fn="restart")
        self.addCleanup(env.close)
        env.env.set_opp(0, "", immediate=False)
        env.reset_episodes([11011], [0])
        for tick in range(1, 1201):
            _, reward, _, _ = env.step([[-40, 0, 0, 0, 0], [-40, 0, 0, 0, 0]])
            np.testing.assert_array_equal(reward, [float(tick % 300 == 0)] * 2)
        self.assertEqual([done for done, _ in flags], [False, False, False, True])
        self.assertEqual(flags[-1][1], 1200)


if __name__ == "__main__":
    unittest.main()
