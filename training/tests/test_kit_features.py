"""与官方训练环境逐位比较默认特征，并验证原生转换的批次、设备和缓存契约。"""
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kit_features as adapter
from config import TRAIN

sys.path.insert(0, str(TRAIN))
from soccer_env import SoccerEnv


class KitFeaturesTests(unittest.TestCase):
    def assert_same_bits(self, output, expected):
        self.assertEqual(output.dtype, torch.float32)
        np.testing.assert_array_equal(output.cpu().numpy().view(np.uint32), expected.view(np.uint32))

    def test_all_seats_in_official_games_and_noncontiguous_batches(self):
        env = SoccerEnv(n_games=3, seed=11011, threads=1)
        self.addCleanup(env.close)
        for g, first in enumerate((0, 1, 0)):
            env.set_opp(g, ["roles", "baseline", "midfield"][g], immediate=False)
            env.reset(g, 11011 + g, first)
        raw_frames, features = [], []
        for tick in range(96):
            if tick % 3 == 0:
                raw_frames.append(env.raw())
                features.append(env.obs())
            env.step_raw(env.expert("baseline"))
        raw, expected = np.stack(raw_frames), np.stack(features)
        self.assertTrue(raw[..., 7:9].any())  # 局面确实含移动中的球。
        self.assert_same_bits(adapter.kit_features(raw), expected)
        self.assert_same_bits(adapter.kit_features(raw[::-3, ::2, ::-1]), expected[::-3, ::2, ::-1])
        batch = torch.from_numpy(raw).transpose(0, 2)
        self.assertFalse(batch.is_contiguous())
        self.assert_same_bits(adapter.kit_features(batch), expected.swapaxes(0, 2))
        one = np.zeros(60, dtype=">i4")[::2]
        one[:] = raw[-1, 2, 3]
        one.setflags(write=False)
        self.assert_same_bits(adapter.kit_features(one, device="cpu"), expected[-1, 2, 3])

    def test_official_prediction_at_wall_corners_goals_and_rest(self):
        # 各行是 soccer::predict_ball 返回的第 10、25 步整数坐标；提前停止时两者取终点。
        balls = [(6000, 200, 0, -200), (850, 580, -300, -220), (11920, 4000, 321, 0),
                 (11000, 7900, 100, 280), (3200, 4750, 0, 0), (200, 4000, -260, 0)]
        xy = np.array([(6000, 1371, 6000, 2716), (1982, 2414, 3407, 4550), (12241, 4000, 12241, 4000),
                       (11784, 6053, 11273, 4127), (3200, 4750, 3200, 4750), (-60, 4000, -60, 4000)])
        raw = np.zeros((len(balls), 30), dtype=np.int64)
        raw[:, 5:9] = balls
        scale = np.array([6000, 4000, 6000, 4000])
        expected = ((xy - scale) / scale).astype(np.float32)
        self.assert_same_bits(adapter.kit_features(raw)[:, 40:44], expected)

    def test_empty_leading_dimensions_and_invalid_observations(self):
        with patch.object(adapter, "_native_batch", side_effect=AssertionError("不应编译")):
            for shape in ((0, 30), (2, 0, 1, 30)):
                x = torch.empty(shape, dtype=torch.int32)
                y = adapter.kit_features(x)
                self.assertEqual(y.shape, (*shape[:-1], 48))
                self.assertEqual(y.device, x.device)
            for shape in ((), (48,), (2, 29)):
                with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "30"):
                    adapter.kit_features(np.zeros(shape, dtype=np.int64))
            for x in (np.zeros(30, dtype=bool), np.zeros(30), torch.zeros(30, dtype=torch.bfloat16)):
                with self.subTest(dtype=x.dtype), self.assertRaisesRegex(TypeError, "整数"):
                    adapter.kit_features(x)
            with self.assertRaisesRegex(OverflowError, "int64"):
                adapter.kit_features(np.full(30, 2**63, dtype=np.uint64))

    @unittest.skipUnless(torch.cuda.is_available() or torch.backends.mps.is_available(), "需要可用 CUDA 或 MPS 设备")
    def test_default_and_explicit_accelerator_devices(self):
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("mps", 0)
        raw = torch.zeros((3, 30), dtype=torch.int32)
        expected = adapter.kit_features(raw).numpy()
        gpu = raw.to(device)
        self.assertEqual(adapter.kit_features(gpu).device, gpu.device)
        self.assertEqual(adapter.kit_features(raw.numpy(), device=device).device, gpu.device)
        self.assert_same_bits(adapter.kit_features(gpu, device="cpu"), expected)

    def test_failed_build_is_retriable_and_racing_threads_reuse_cache(self):
        x = np.zeros(30, dtype=np.int64)
        adapter._native_batch.cache_clear()
        self.addCleanup(adapter._native_batch.cache_clear)
        with tempfile.TemporaryDirectory() as work, patch.object(adapter, "_BUILD_DIR", Path(work)):
            def broken_compile(cmd, **kwargs):
                Path(cmd[-1]).write_bytes(b"partial")
                raise subprocess.CalledProcessError(1, cmd, stderr="compiler failed")

            with patch.object(adapter.subprocess, "run", side_effect=broken_compile):
                with self.assertRaisesRegex(RuntimeError, "compiler failed"):
                    adapter.kit_features(x)
            self.assertTrue(all(p.suffix == ".lock" for p in Path(work).iterdir()))
            with patch.object(adapter.subprocess, "run", wraps=subprocess.run) as compiler:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    outputs = list(pool.map(adapter.kit_features, [x] * 4))
                self.assertEqual(compiler.call_count, 1)
            for y in outputs[1:]:
                self.assert_same_bits(y, outputs[0].numpy())
            adapter._native_batch.cache_clear()
            with patch.object(adapter.subprocess, "run", side_effect=AssertionError("磁盘缓存应可复用")):
                self.assert_same_bits(adapter.kit_features(x), outputs[0].numpy())


if __name__ == "__main__":
    unittest.main()
