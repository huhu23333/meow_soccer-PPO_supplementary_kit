"""用真实比赛状态检验 wrapper/环境之间的原始协议和 PPO 私有样本。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.distributions import Normal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training import export_player, ppo_soccer_ff as ff, ppo_soccer_tbptt as tbptt
from training.checkpoint_io import CHECKPOINT_FORMAT_VERSION
from training.config import Config
from training.reward import REWARD_FUNCTIONS
from training.wrapper import TeamLSTMWrapper, Wrapper


class RawInterfaceTests(unittest.TestCase):
    def test_environment_passes_all_five_integers_to_kit(self):
        env = ff.SoccerVecEnv(2, 9, 1, ["builtin_baseline"], [2], shaping=0)
        official = ff.SoccerEnv(n_games=2, seed=9, threads=1)
        self.addCleanup(env.close)
        self.addCleanup(official.close)
        for game, seed in enumerate((13, 17)):
            official.set_opp(game, "baseline", immediate=False)
            official.reset(game, seed, game)
        first = env.reset_episodes([13, 17], [0, 1])
        np.testing.assert_array_equal(first.reshape(2, 2, 30), official.raw()[:, :2])
        first.fill(-1)
        np.testing.assert_array_equal(env.obs, official.raw()[:, :2])
        with self.assertRaises(ValueError):
            env.step(np.zeros((2, 2, 2), np.int64))
        with self.assertRaises(TypeError):
            env.step(np.zeros((2, 2, 5), np.float32))
        with self.assertRaisesRegex(ValueError, "int64"):
            env.step(np.full((2, 2, 5), 2**64 - 1, dtype=">u8"))
        rng = np.random.default_rng(3)
        for tick in range(20):
            full = np.zeros((2, 4, 5), dtype=np.int64)
            full[:, :2] = rng.integers(-777, 778, (2, 2, 5))
            full[:, :2, 4] = [[255, tick], [127, 233]]
            if tick == 0:
                full[0, 0, 0] = 2**24 + 1
            controls = full[:, :2]
            _, done, _ = official.step_raw(full)
            observed, _, actual_done, _ = env.step(controls if tick % 2 else controls.reshape(-1, 5))
            self.assertEqual(observed.dtype, np.int64)
            raw = observed.reshape(2, 2, 30)
            np.testing.assert_array_equal(raw, official.raw()[:, :2])
            np.testing.assert_array_equal(raw[:, :, 4], controls[:, ::-1, 4])
            np.testing.assert_array_equal(actual_done, np.repeat(done, 2))

    def test_team_protocol_reads_the_bytes_received_by_the_environment(self):
        model = TeamLSTMWrapper("lstm_small", "lstm_small", critic0_model="linear", critic1_model="linear")
        env = ff.SoccerVecEnv(1, 3, 1, ["builtin_roles"], [1], shaping=0)
        self.addCleanup(env.close)
        received = []
        handle = model.models[0].register_forward_pre_hook(
            lambda _, inputs: received.append(inputs[0][:, -8:].detach().clone())
        )
        self.addCleanup(handle.remove)
        with torch.no_grad():
            _, state = model.deterministic_action(env.obs, [0], model.initial_state(1))
            self.assertTrue(all(torch.count_nonzero(bits) == 0 for bits in received))
            received.clear()
            env.step([[0, 0, 0, 0, 37], [0, 0, 0, 0, 203]])
            controls, _ = model.deterministic_action(env.obs, [0], state)
        self.assertEqual(controls.shape, (1, 2, 5))
        for bits, byte in zip(received, (203, 37), strict=True):
            expected = (((byte >> torch.arange(8)) & 1) * 2 - 1).float().unsqueeze(0)
            torch.testing.assert_close(bits, expected)

    def test_new_checkpoints_distinguish_same_width_custom_controls(self):
        class Sender(Wrapper):
            def decode_action(self, policy_action, raw_obs, *, message=None):
                controls = super().decode_action(policy_action, raw_obs, message=message)
                controls[..., 4] = 199
                return controls

        with tempfile.TemporaryDirectory() as work:
            cfg = Config(actor_model="linear", critic_model="linear")
            path, source = Path(work) / "state.pt", Path(work) / "player.cpp"
            for kind in (Wrapper, Sender):
                model = kind("linear", "linear")
                ff.save_checkpoint(cfg, path, iteration=1, global_step=2, wrapper=model,
                                   optimizer=torch.optim.Adam(model.parameters()), avg_returns=[])
                state = ff.load_checkpoint(path)
                self.assertEqual((state["trainer"], state["format_version"]), ("ff", CHECKPOINT_FORMAT_VERSION))
                self.assertEqual(state["builtin_inference"], kind is Wrapper)
                with self.assertRaisesRegex(SystemExit, "训练器类型"):
                    tbptt.load_checkpoint(path)
                if kind is Wrapper:
                    export_player.convert(path, source)
                    self.assertTrue(source.is_file())
                else:
                    with self.assertRaisesRegex(SystemExit, "自定义"):
                        export_player.convert(path, source)

    def test_continuous_policy_samples_survive_integer_controls_and_replay(self):
        for trainer, base in ((ff, Wrapper), (tbptt, TeamLSTMWrapper)):
            with self.subTest(trainer=trainer.__name__), tempfile.TemporaryDirectory() as work:
                rollout, replayed, transitions = {}, set(), []
                case = self

                class Continuous(base):
                    INPUT_DIM = 3
                    ACTOR_OUT_DIM = ACTION_DIM = 1

                    def preprocess(self, obs, device=None):
                        raw = torch.as_tensor(obs, device=next(self.parameters()).device)
                        case.assertEqual(raw.dtype, torch.int64)
                        case.assertEqual(raw.shape[-1], 30)
                        return torch.stack((raw[..., 0] / 1200, raw[..., 4] / 255,
                                            (raw[..., 5] - raw[..., 9]) / 6000), dim=-1)

                    def policy_step(self, actor_out, policy_action=None, *, deterministic=False):
                        loc = actor_out[..., 0].double()
                        dist = Normal(loc, torch.ones_like(loc))
                        if policy_action is None:
                            policy_action = loc if deterministic else dist.sample()
                        return policy_action, dist.log_prob(policy_action), dist.entropy()

                    def decode_action(self, policy_action, raw_obs, *, message=None):
                        raw = torch.as_tensor(raw_obs, device=policy_action.device)
                        controls = policy_action.new_zeros((*policy_action.shape, 5), dtype=torch.int64)
                        controls[..., 0] = torch.where(policy_action >= 0, 2**24 + 1, -(2**24 + 1))
                        controls[..., 1] = -17
                        controls[..., 2] = 77
                        controls[..., 3] = -31
                        controls[..., 4] = 37 + 166 * raw[..., 29]
                        return controls

                    def act(self, obs, *args, **kwargs):
                        out = super().act(obs, *args, **kwargs)
                        samples = out["policy_action"].reshape(-1).cpu()
                        for row, sample in zip(torch.as_tensor(obs).reshape(-1, 30), samples, strict=True):
                            rollout[tuple(row.tolist())] = sample.item()
                        return out

                    def evaluate(self, obs, action, *args, **kwargs):
                        case.assertEqual(action.dtype, torch.float64)
                        for row, sample in zip(obs.reshape(-1, 30), action.reshape(-1), strict=True):
                            key = tuple(row.tolist())
                            case.assertEqual(sample.item(), rollout[key])
                            replayed.add(key)
                        return super().evaluate(obs, action, *args, **kwargs)

                def check_wire(step, shaping):
                    case.assertEqual(step.obs.dtype, np.int64)
                    case.assertEqual(step.actions.shape, (2, 2, 5))
                    np.testing.assert_array_equal(np.abs(step.actions[..., 0]), np.full((2, 2), 2**24 + 1))
                    np.testing.assert_array_equal(step.next_obs[..., 4], step.actions[:, ::-1, 4])
                    transitions.append(step)
                    return step.kit_rewards[:, :2, 0]

                cfg = Config(num_games=2, num_steps=4, total_timesteps=16, num_minibatches=2, threads=1,
                             cuda=False, learning_rate=0.0, update_epochs=2, train_opponents=["builtin_roles"],
                             train_opp_games=[2], eval_every_iters=0, checkpoint_dir=work, tensorboard_dir=work,
                             player0_model="lstm_small", player1_model="lstm_small", critic0_model="linear",
                             critic1_model="linear", player0_msg_dim=0, player1_msg_dim=0, use_tbptt=True,
                             sequence_length=2, chunk_stride=1, initial_steps=0, burn_in=1, reward_fn="wire")
                with patch.dict(REWARD_FUNCTIONS, wire=check_wire):
                    trainer.run(cfg, wrapper_factory=Continuous)
                self.assertEqual(len(transitions), cfg.num_steps)
                self.assertEqual(set(rollout), replayed)
                checkpoint = trainer.checkpoint_path(cfg, 1)
                self.assertFalse(trainer.load_checkpoint(checkpoint)["builtin_inference"])
                with self.assertRaisesRegex(SystemExit, "自定义"):
                    export_player.convert(checkpoint, Path(work) / "player.cpp")


if __name__ == "__main__":
    unittest.main()
