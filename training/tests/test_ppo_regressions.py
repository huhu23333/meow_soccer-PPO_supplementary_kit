"""使用官方环境和小批次锁定训练、评测和导出曾出现的回归。"""
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_player
import ppo_soccer_ff as ff
import ppo_soccer_tbptt as tbptt
from checkpoint_io import CHECKPOINT_FORMAT_VERSION
from config import Config
from opponents import BotProcess
from wrapper import TeamLSTMWrapper, Wrapper


class PPORegressionTests(unittest.TestCase):
    def test_training_and_resume_with_different_batch_sizes(self):
        for trainer, num_minibatches in [(ff, 2), (tbptt, 1)]:
            with self.subTest(trainer=trainer.__name__), tempfile.TemporaryDirectory() as work:
                cfg = Config(
                    num_games=1, num_steps=1, num_minibatches=num_minibatches, total_timesteps=4,
                    train_opponents=["builtin_roles"], train_opp_games=[1], update_epochs=1,
                    threads=1, cuda=False, eval_every_iters=0, eval_opponents=[], save_every_iters=0,
                    checkpoint_dir=work, tensorboard_dir=work, actor_model="linear", critic_model="linear",
                    player0_model="lstm_small", player1_model="lstm_small",
                )
                with patch.object(trainer, "SoccerVecEnv", wraps=ff.SoccerVecEnv) as make_env:
                    trainer.run(cfg)
                initial_seed = make_env.call_args.args[1]
                self.assertEqual(initial_seed, cfg.seed)
                path = trainer.checkpoint_path(cfg, 2)
                saved = trainer.load_checkpoint(path)
                self.assertEqual(saved["global_step"], 4)
                self.assertTrue(all(t.isfinite().all() for t in saved["agent"].values()))
                cfg = replace(cfg, num_steps=3, total_timesteps=16, resume_from=str(path),
                              num_minibatches=4 if trainer is ff else 1)
                with patch.object(trainer, "SoccerVecEnv", wraps=ff.SoccerVecEnv) as make_env:
                    trainer.run(cfg)
                self.assertNotEqual(make_env.call_args.args[1], initial_seed)
                resumed = trainer.load_checkpoint(trainer.checkpoint_path(cfg, 4))
                self.assertEqual(resumed["global_step"], 16)
                self.assertTrue(all(t.isfinite().all() for t in resumed["agent"].values()))

    def test_shaping_excludes_repositioned_ball(self):
        env = ff.SoccerVecEnv(1, 2, 1, ["builtin_roles"], [1], shaping=1.0)
        self.addCleanup(env.close)
        # 让 B 队保持静止，A 队远离球，从而触发 kit 的 300 步僵局规则。
        env.env.set_opp(0, "", immediate=False)
        env.reset_episodes([11011], [0])
        for step in range(1, 1201):
            _, reward, done, _ = env.step([[-40, 0, 0, 0, 0], [-40, 0, 0, 0, 0]])
            if step % 300 == 0:
                np.testing.assert_array_equal(reward, [0, 0])
                np.testing.assert_array_equal(done, [step == 1200] * 2)
        env.step([[-40, 0, 0, 0, 0], [-40, 0, 0, 0, 0]])
        env.reset()
        _, ticks = env.env.state()
        self.assertEqual(ticks.tolist(), [0])

    def test_flat_replay_uses_the_rollout_preprocessing(self):
        class ShiftedInput(TeamLSTMWrapper):
            def preprocess(self, obs_pair, device=None):
                return super().preprocess(obs_pair, device) + 1

        model = ShiftedInput("linear", "linear", critic0_model="linear", critic1_model="linear",
                             msg0_dim=0, msg1_dim=0)
        obs = torch.zeros(3, 2, 2, ff.RAW_DIM, dtype=torch.int64)
        done = torch.zeros(3, 2)
        with torch.no_grad():
            steps = [model.act(x, d, ()) for x, d in zip(obs, done)]
            actions = torch.stack([s["policy_action"] for s in steps])
            replay = model.evaluate(obs, actions, done, ())
        for name in ("logprob", "value"):
            torch.testing.assert_close(replay[name], torch.stack([s[name] for s in steps]))

    def test_truncated_replay_matches_unchanged_policy(self):
        recorded = {}
        replayed = []

        def key(obs):
            return torch.as_tensor(obs).cpu().contiguous().numpy().tobytes()

        class TracedPolicy(TeamLSTMWrapper):
            def act(self, obs, done, state):
                out = super().act(obs, done, state)
                recorded[key(obs)] = (out["logprob"], out["value"])
                return out

            def evaluate(self, obs, actions, done, state):
                out = super().evaluate(obs, actions, done, state)
                for t, frame in enumerate(obs):
                    lp, value = recorded[key(frame)]
                    torch.testing.assert_close(out["logprob"][t], lp)
                    torch.testing.assert_close(out["value"][t], value)
                    replayed.append(key(frame))
                return out

        with tempfile.TemporaryDirectory() as work, patch.object(tbptt, "TeamLSTMWrapper", TracedPolicy):
            cfg = Config(num_games=1, num_steps=6, total_timesteps=12, num_minibatches=1,
                         train_opponents=["builtin_roles"], train_opp_games=[1], eval_every_iters=0,
                         threads=1, cuda=False, update_epochs=1, learning_rate=0.0, use_tbptt=True,
                         sequence_length=2, chunk_stride=2, initial_steps=0, save_every_iters=0,
                         checkpoint_dir=work, tensorboard_dir=work, player0_model="lstm_small",
                         player1_model="lstm_small", critic0_model="linear", critic1_model="linear")
            for burn_in in (0, 1):
                with self.subTest(burn_in=burn_in):
                    recorded.clear()
                    replayed.clear()
                    tbptt.run(replace(cfg, burn_in=burn_in))
                    self.assertEqual(len(replayed), 6)
                    self.assertEqual(set(replayed), set(recorded))

    def test_deployed_messages_use_previous_sign_bits(self):
        model = TeamLSTMWrapper("lstm_small", "lstm_small", critic0_model="linear", critic1_model="linear")
        obs = torch.zeros(1, 2, ff.RAW_DIM, dtype=torch.int64)
        obs[..., 1] = 1200
        obs[:, 1, 29] = 1
        initial = model.initial_state(1)
        with torch.no_grad():
            _, continuous = model.deterministic_action(obs, [0], initial, protocol_messages=False)
            first, transmitted = model.deterministic_action(obs, [0], initial, protocol_messages=True)
            for idx, msg in enumerate(continuous[-2:]):
                bits = ((msg >= 0).long() * (1 << torch.arange(8))).sum(-1)
                torch.testing.assert_close(first[:, idx, 4], bits)
            reset, after_reset = model.deterministic_action(obs, [1], transmitted, protocol_messages=True)
            torch.testing.assert_close(reset, first)
            for state, other in zip(transmitted, after_reset):
                torch.testing.assert_close(state, other)

    def test_evaluation_uses_each_games_first_terminal_score(self):
        cfg = Config(eval_games=2)
        with patch.object(ff, "SoccerVecEnv") as constructor:
            env = constructor.return_value
            env.obs = np.zeros((2, 2, ff.RAW_DIM), dtype=np.int64)
            transitions = iter([([1, 0], [[2, 1], [0, 0]]), ([1, 1], [[0, 5], [1, 3]])])

            def step(action):
                done, score = next(transitions)
                env.last_score = np.array(score)
                return None, None, np.repeat(done, 2), {}

            env.step.side_effect = step
            metrics = ff.evaluate_games(cfg, "builtin_roles", lambda obs, done: np.zeros((2, 2, 5), dtype=np.int64))
        self.assertEqual((metrics["wins"], metrics["losses"]), (1, 1))
        self.assertEqual((metrics["goals_for"], metrics["goals_against"]), (3, 4))
        env.close.assert_called_once()

    @unittest.skipUnless(os.name == "posix", "外部对手通过 POSIX 管道启动")
    def test_external_bot_blank_and_invalid_replies_keep_frame_alignment(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "bot"
            exe.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "for _ in range(7): sys.stdin.readline()\n"
                "for reply in (b'\\n0 1 2 3 4', b'1_0 1 2 3 4', b'4 3 2 1 0'):\n"
                "    sys.stdin.readline()\n"
                "    sys.stdout.buffer.write(reply + b'\\n')\n"
                "    sys.stdout.buffer.flush()\n",
                encoding="utf-8",
            )
            exe.chmod(0o700)
            bot = BotProcess(str(exe), 0)
            try:
                bot.start()
                for expected in ([0, 1, 2, 3, 4], None, [4, 3, 2, 1, 0]):
                    bot.send("0\n")
                    self.assertEqual(bot.recv(), expected)
            finally:
                bot.close()

    def test_checkpoint_readers_only_accept_tensor_and_plain_data(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "policy.pt"
            for loader, kind, weight in [(ff.load_checkpoint, "ff", "pi.0.weight"),
                                         (tbptt.load_checkpoint, "team_lstm", "models.0.head.weight"),
                                         (export_player.load_checkpoint, "ff", "pi.0.weight")]:
                with self.subTest(loader=loader.__module__):
                    torch.save({"format_version": CHECKPOINT_FORMAT_VERSION, "trainer": kind,
                                "builtin_inference": True, "agent": {weight: torch.ones(1)},
                                "extra": SimpleNamespace(note="unsupported object")}, path)
                    with self.assertRaisesRegex(SystemExit, "无法读取训练检查点"):
                        loader(path)

    def test_invalid_layer_shapes_preserve_existing_export(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "policy.pt"
            out = Path(work) / "player.cpp"
            out.write_text("previous export", encoding="utf-8")
            state = Wrapper("mlp_shallow", "linear").state_dict()
            state["pi.2.weight"] = state["pi.2.weight"][:, :-1]
            torch.save({"format_version": CHECKPOINT_FORMAT_VERSION, "trainer": "ff", "builtin_inference": True,
                        "config": {}, "models": {"actor": "mlp_shallow", "critic": "linear"}, "agent": state}, path)
            with self.assertRaisesRegex(SystemExit, "维输入"):
                export_player.convert(path, out)
            self.assertEqual(out.read_text(encoding="utf-8"), "previous export")


if __name__ == "__main__":
    unittest.main()
