"""逐步奖励可独立于训练器和官方动态库验证。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import DEFAULT_REWARD_NAME, REWARD_FUNCTIONS, RewardStep, compute_reward, default_reward, resolve_reward


class RewardTests(unittest.TestCase):
    def setUp(self):
        # 前两局正常推进，随后三局分别进球、僵局重开、终场自动换局。
        games = 5
        obs = np.zeros((games, 2, 30), dtype=np.int64)
        obs[..., 5] = 6000  # BX
        obs[..., 9] = 3000  # 执行动作前与球相距 3000
        next_obs = obs.copy()
        next_distance = np.array([[1500, 3375], [4500, 2625], [4200, 1200], [1800, 4800], [6000, 0]])
        next_obs[..., 9] = 6000 - next_distance
        kit_rewards = np.zeros((games, 4, 3), dtype=np.float32)
        kit_rewards[:, :2, 0] = np.array([0, 0, 1, 0, -1])[:, None]
        kit_rewards[:, :2, 1] = np.array([0.125, -0.125, 0, 0, 0])[:, None]
        kit_rewards[:, 2:, :2] = -kit_rewards[:, :2, :2]
        kit_rewards[0, 1, 2] = 1
        self.step = RewardStep(
            obs=obs, next_obs=next_obs,
            actions=np.arange(games * 10, dtype=np.int64).reshape(games, 2, 5),
            kit_rewards=kit_rewards, done=np.array([False, False, False, False, True]),
            # 非终局行保留此前的比分；仅最后一行能用来计算本局的终场输赢。
            score=np.array([[9, 0], [0, 7], [5, 1], [0, 6], [1, 3]], dtype=np.int32),
            repositioned=np.array([False, False, True, True, True]),
        )
        for array in vars(self.step).values():
            array.setflags(write=False)

    def test_default_formula_skips_distance_at_all_three_restarts(self):
        self.assertEqual(DEFAULT_REWARD_NAME, "default")
        self.assertIs(resolve_reward(DEFAULT_REWARD_NAME), default_reward)
        base = np.array([[0.125, 0.125], [-0.125, -0.125], [1, 1], [0, 0], [-1, -1]], dtype=np.float32)
        np.testing.assert_array_equal(compute_reward(default_reward, self.step, 0.0), base)
        expected = base.copy()
        expected[:2] += np.array([[0.1, -0.0625], [-0.1, 0.0625]], np.float32) * 0.5
        np.testing.assert_array_equal(compute_reward(default_reward, self.step, 0.5), expected)
        np.testing.assert_array_equal(default_reward(self.step, 0.5), expected)

    def test_registered_reward_can_use_actions_and_only_terminal_scores(self):
        def terminal_margin(step, shaping):
            margin = np.zeros((step.done.size, 1), dtype=np.float64)
            final_scores = step.score[step.done]
            margin[step.done, 0] = final_scores[:, 0] - final_scores[:, 1]
            return step.actions[..., 0] + shaping * margin

        with patch.dict(REWARD_FUNCTIONS, {"terminal_margin": terminal_margin}):
            fn = resolve_reward("terminal_margin")
            actual = compute_reward(fn, self.step, 2.0)
            with self.assertRaisesRegex(ValueError, "terminal_margin"):
                resolve_reward("unknown")
        expected = self.step.actions[..., 0].astype(np.float32)
        expected[-1] -= 4
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.float32)

    def test_trainer_can_use_reversed_integer_and_boolean_rewards(self):
        values = np.arange(10, dtype=np.int16).reshape(5, 2)
        for output in (values[:, ::-1], values % 2 == 0):
            with self.subTest(dtype=output.dtype):
                actual = compute_reward(lambda *_: output, self.step, 0.0)
                np.testing.assert_array_equal(actual, output)
                self.assertEqual(actual.dtype, np.float32)
                self.assertTrue(actual.flags.c_contiguous)

    def test_invalid_rewards_are_rejected_before_training(self):
        for shape in ((), (10,), (5, 1), (2, 5)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "形状"):
                compute_reward(lambda *_: np.zeros(shape), self.step, 0.0)
        for value in (np.nan, np.inf, -np.inf, np.finfo(np.float64).max):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "有限 float32"):
                compute_reward(lambda *_: np.full((5, 2), value), self.step, 0.0)
        masked = np.ma.array(np.ones((5, 2)), mask=False)
        masked[0, 1] = np.ma.masked
        with self.assertRaisesRegex(ValueError, "缺失值"):
            compute_reward(lambda *_: masked, self.step, 0.0)
        for value in (1j, "1", None):
            with self.subTest(value=value), self.assertRaisesRegex(TypeError, "实数"):
                compute_reward(lambda *_: np.full((5, 2), value), self.step, 0.0)


if __name__ == "__main__":
    unittest.main()
