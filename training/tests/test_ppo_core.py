"""以解析梯度、逐样本基准和真实 Adam 状态检验共享 PPO 数学。"""
import copy
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from training.ppo_core import (
    accumulate_metrics, compute_gae, finish_minibatch, normalize_advantages,
    ppo_loss_sums, store_rollout_stat,
)


def config(**overrides):
    values = dict(clip_coef=0.2, clip_vloss=True, value_clip_coef=0.5,
                  ent_coef=0.1, vf_coef=0.7, max_grad_norm=1.0, target_kl=None)
    return SimpleNamespace(**{**values, **overrides})


def losses(logprob, advantage, cfg, *, value=None, entropy=None, supervised=None, weights=None):
    zero = torch.zeros_like(logprob)
    out = {"logprob": logprob, "value": zero if value is None else value,
           "entropy": zero if entropy is None else entropy}
    return ppo_loss_sums(out, zero, advantage, zero, zero, cfg,
                         weights=weights, supervised_losses=supervised)


class PPOCoreTests(unittest.TestCase):
    def test_gae_uses_successor_done_and_final_bootstrap_independently(self):
        r = torch.tensor([[1, 4], [2, -1], [3, 2]], dtype=torch.float32)
        v = torch.tensor([[.5, 2], [1, 1], [2, 3]], dtype=torch.float64, requires_grad=True)
        done = torch.tensor([[1, 0], [0, 1], [1, 0]], dtype=torch.bool)
        adv, ret = compute_gae(r, v, done, torch.tensor([math.nan, 4.]), torch.tensor([True, False]), .5, .6)
        expected = torch.tensor([[1.3, 2], [1, -.2], [1, 1]], dtype=torch.float64)
        torch.testing.assert_close(adv, expected)
        torch.testing.assert_close(ret, expected + v.detach())
        self.assertFalse(adv.requires_grad or ret.requires_grad)
        normalized = normalize_advantages(adv)
        torch.testing.assert_close(normalized, (expected - expected.mean()) / (expected.std(unbiased=False) + 1e-8))
        torch.testing.assert_close(ret, expected + v.detach())
        with self.assertRaisesRegex(ValueError, 'next_value'):
            compute_gae(r, v, done, torch.zeros(2, 1), torch.ones(2), .5, .6)

    def test_zero_discount_or_zero_lambda_keeps_the_actual_td_target(self):
        rewards = torch.tensor([[2.]])
        values = torch.tensor([[1e20]])
        done = torch.zeros_like(rewards, dtype=torch.bool)
        for gamma, lam, bootstrap, want in ((0., .9, math.nan, 2.), (.5, 0., 3., 3.5)):
            with self.subTest(gamma=gamma, lam=lam):
                _, target = compute_gae(rewards, values, done, torch.tensor([bootstrap]), done[0], gamma, lam)
                self.assertEqual(target.item(), want)

    def test_whole_rollout_population_and_single_sample(self):
        adv = torch.tensor([[4., 7.], [-2., -9.]], dtype=torch.float32)
        ref = ((adv.double() - adv.double().mean()) / (adv.double().std(unbiased=False) + 1e-8)).float()
        torch.testing.assert_close(normalize_advantages(adv).flatten(), ref.flatten())
        self.assertEqual(normalize_advantages(torch.tensor([[-3.5]])).item(), -3.5)
        self.assertEqual(normalize_advantages(torch.full((3, 2), 5.)).count_nonzero().item(), 0)
        huge = torch.tensor([1e200, -1e200], dtype=torch.float64)
        torch.testing.assert_close(normalize_advantages(huge), huge.sign())

    def test_rollout_stat_rejects_broadcast_and_keeps_small_double_differences(self):
        buf = store_rollout_stat(None, 0, torch.tensor([1., 2.], dtype=torch.float16), 3, 2, 'cpu', 'logprob')
        self.assertEqual(buf.dtype, torch.float32)
        precise = torch.tensor([-1e10-0.125, -1e10+0.75], dtype=torch.float64, requires_grad=True)
        buf = store_rollout_stat(buf, 1, precise, 3, 2, 'cpu', 'logprob')
        self.assertEqual(buf.dtype, torch.float64)
        self.assertFalse(buf.requires_grad)
        torch.testing.assert_close(buf[1], precise.detach(), rtol=0, atol=0)
        torch.testing.assert_close(buf[0], torch.tensor([1., 2.], dtype=torch.float64))
        for bad in (torch.ones(()), torch.ones(2, 1), torch.ones(1, 2), torch.ones(2, dtype=torch.int64)):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises((ValueError, TypeError)):
                store_rollout_stat(buf, 2, bad, 3, 2, 'cpu', 'logprob')

    def test_weighted_surrogate_and_independent_value_clip_match_direct_autograd(self):
        cfg = config()
        ratio = torch.tensor([[1.5, .5, 1.1], [.6, 1.4, 1.]], dtype=torch.float64)
        old_lp = torch.full_like(ratio, -50.)
        logp = (ratio.log() + old_lp).requires_grad_()
        a = torch.tensor([[2., -2., 1.], [3., -3., 0.]], dtype=torch.float64)
        v = torch.tensor([[1., -1., .1], [.3, -.1, 1.2]], dtype=torch.float64, requires_grad=True)
        returns = torch.tensor([[2., -2., 2.], [-2., .3, 1.]], dtype=torch.float64)
        ent = torch.full_like(v, .75, requires_grad=True)
        sup = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[.5], [.25]], dtype=torch.float64)
        out = {"logprob": logp, "value": v, "entropy": ent, "supervised_losses": {"event": sup}}
        loss, sums = ppo_loss_sums(out, old_lp, a, torch.zeros_like(v), returns, cfg, weights=w)
        direct_ratio = (logp - old_lp).exp()
        direct_pg = (torch.maximum(-a * direct_ratio, -a * direct_ratio.clamp(.8, 1.2)) * w).sum()
        direct_v = .5 * (torch.maximum((v-returns).square(), (v.clamp(-.5, .5)-returns).square()) * w).sum()
        direct_ent = (ent * w).sum()
        direct_sup = (sup.expand_as(a) * w).sum()
        expected = direct_pg + cfg.vf_coef * direct_v - cfg.ent_coef * direct_ent + direct_sup
        torch.testing.assert_close(loss, expected, atol=1e-12, rtol=1e-12)
        gradients = torch.autograd.grad(loss, (logp, v, ent, sup))
        for got, want in zip(gradients, torch.autograd.grad(expected, (logp, v, ent, sup)), strict=True):
            torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
        analytical = torch.tensor([[0., 0., -1.1], [-1.8, 4.2, 0.]], dtype=torch.float64) * w
        torch.testing.assert_close(gradients[0], analytical)
        expected_sums = {"policy_loss": direct_pg, "value_loss": direct_v, "entropy": direct_ent,
                         "old_approx_kl": (-ratio.log() * w).sum(),
                         "approx_kl": ((ratio - 1 - ratio.log()) * w).sum(),
                         "clipfrac": (((ratio < .8) | (ratio > 1.2)) * w).sum(), "supervised/event": direct_sup}
        self.assertEqual(sums.keys(), expected_sums.keys())
        for name, want in expected_sums.items():
            self.assertFalse(sums[name].requires_grad)
            torch.testing.assert_close(sums[name], want)

    def test_extreme_clipped_zero_and_genuine_unbounded_branches(self):
        x = torch.tensor([1000., 1000., -1000., 720.], dtype=torch.float64, requires_grad=True)
        a = torch.tensor([1., 0., -2., -1e-300], dtype=torch.float64)
        loss, sums = losses(x, a, config())
        loss.backward()
        magnitude = math.exp(720. + math.log(1e-300))
        torch.testing.assert_close(x.grad, torch.tensor([0., 0., 0., magnitude], dtype=torch.float64))
        self.assertAlmostEqual(loss.item()/magnitude, (magnitude - 1.2 + 1.6)/magnitude)
        self.assertEqual(sums['approx_kl'].item(), math.inf)
        # 未加权的 e^710 已越过 float64；覆盖权重使实际目标和梯度可表示。
        y = torch.tensor([710.], dtype=torch.float64, requires_grad=True)
        loss, _ = losses(y, torch.tensor([-1.]), config(), weights=torch.tensor([.01], dtype=torch.float64))
        loss.backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertAlmostEqual(math.log(y.grad.item()), 710.+math.log(.01), places=11)
        z = torch.tensor([1000.], requires_grad=True)
        loss, _ = losses(z, -torch.ones_like(z), config())
        loss.backward()
        self.assertTrue(torch.isposinf(loss) and torch.isposinf(z.grad).all())
        high = torch.tensor([1.5e308], dtype=torch.float64, requires_grad=True)
        zero = torch.zeros_like(high)
        loss, sums = ppo_loss_sums({"logprob": high, "value": zero, "entropy": zero}, -high.detach(),
                                   torch.ones_like(high), zero, zero, config())
        self.assertAlmostEqual(loss.item(), -1.2)
        self.assertEqual(sums["approx_kl"].item(), math.inf)

    def test_finite_value_objective_when_unweighted_square_overflows(self):
        v = torch.tensor([1.5e154], dtype=torch.float64, requires_grad=True)
        cfg = config(vf_coef=1., clip_vloss=False)
        loss, sums = losses(torch.zeros_like(v), torch.zeros_like(v), cfg, value=v)
        self.assertTrue(torch.isinf(v.square()))
        self.assertTrue(torch.isfinite(sums['value_loss']))
        loss.backward()
        torch.testing.assert_close(v.grad, v.detach())
        self.assertAlmostEqual(loss.item() / 1.125e308, 1.)

    def test_k3_resolves_tiny_log_variations_and_zero_coverage_is_inert(self):
        points = torch.tensor([[math.nan, math.inf], [1e-20, -1e-20]], dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[0.], [1.]])
        loss, metrics = losses(points, torch.ones_like(points), config(), weights=w)
        self.assertAlmostEqual(metrics['approx_kl'].item()/1e-40, 1., places=12)
        loss.backward()
        torch.testing.assert_close(points.grad[0], torch.zeros(2, dtype=torch.float64))
        self.assertTrue(torch.isfinite(points.grad).all())
        with self.assertRaisesRegex(ValueError, 'weights'):
            losses(points, torch.ones_like(points), config(), weights=torch.ones(2))
        with self.assertRaisesRegex(ValueError, 'entropy'):
            losses(points, torch.ones_like(points), config(), entropy=torch.ones(2, 1))
        with self.assertRaisesRegex(ValueError, 'x'):
            losses(points, torch.ones_like(points), config(), supervised={'x': torch.zeros(2, 1)})
        with self.assertRaisesRegex(ValueError, 'value'):
            losses(points, torch.ones_like(points), config(), value=torch.zeros(2, 2, device='meta'))
        with self.assertRaisesRegex(TypeError, 'advantages'):
            losses(points, torch.ones_like(points, dtype=torch.int64), config())

    def test_minibatch_threshold_precedes_step_and_preserves_adam_state(self):
        p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float64))
        optimizer = torch.optim.Adam([p], lr=.01)
        cfg = config(target_kl=.2)
        # 先完成一次正常更新，让 Adam 已有步数及一、二阶矩。
        _, clean = losses(p*0, torch.ones_like(p), cfg)
        p.grad = torch.tensor([3., 4.], dtype=torch.float64)
        with patch.object(optimizer, 'step', wraps=optimizer.step) as update:
            self.assertTrue(finish_minibatch(optimizer, [p], clean, 2, cfg))
            update.assert_called_once()
        self.assertAlmostEqual(p.grad.norm().item(), 1., places=5)
        previous_p, previous_state = p.detach().clone(), copy.deepcopy(optimizer.state[p])
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        # 每段的 KL/2 都低于 .2；真实 minibatch 的两段合计 KL/2 约 .307。
        for _ in range(2):
            part, stats = losses(p*0+math.log(2.), torch.ones_like(p), cfg, weights=torch.full_like(p, .5))
            (part/2).backward()
            self.assertIs(accumulate_metrics(totals, stats), totals)
        with patch.object(optimizer, 'step', wraps=optimizer.step) as update:
            self.assertFalse(finish_minibatch(optimizer, [p], totals, 2, cfg))
            update.assert_not_called()
        self.assertIsNone(p.grad)
        torch.testing.assert_close(p, previous_p, atol=0, rtol=0)
        for key, want in previous_state.items():
            torch.testing.assert_close(optimizer.state[p][key], want, atol=0, rtol=0)

    def test_invalid_inputs_or_gradients_raise_before_optimizer_mutation(self):
        p = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.Adam([p])
        cfg = config(target_kl=.1)
        for bad_here in ('logprob', 'value', 'entropy', 'supervised/event'):
            with self.subTest(field=bad_here):
                fields = {k: p*0+v for k, v in {'logprob':1000., 'value':1., 'entropy':1.}.items()}
                if bad_here.startswith('supervised/'):
                    fields['supervised_losses'] = {'event':torch.full_like(p, math.inf)}
                else:
                    fields[bad_here] = p*0 + math.nan
                z = torch.zeros_like(p)
                loss, totals = ppo_loss_sums(fields, z, torch.ones_like(p), z, z, cfg)
                loss.backward()
                with self.assertRaisesRegex(FloatingPointError, 'minibatch'):
                    finish_minibatch(opt, [p], totals, 2, cfg)
                self.assertIsNone(p.grad)
                self.assertFalse(opt.state)
                torch.testing.assert_close(p, torch.ones_like(p))
        _, clean = losses(p*0, torch.ones_like(p), cfg)
        p.grad = torch.tensor([1., math.inf])
        with self.assertRaisesRegex(FloatingPointError, '梯度'):
            finish_minibatch(opt, [p], clean, 2, cfg)
        self.assertIsNone(p.grad)
        self.assertFalse(opt.state)

    def test_diagnostic_only_overflow_and_true_gradient_norm_overflow(self):
        p = torch.nn.Parameter(torch.tensor([0., 0.]))
        q = torch.nn.Parameter(torch.tensor([0.]))
        opt = torch.optim.Adam([p, q], lr=.01)
        cfg = config(max_grad_norm=5.)
        loss, metrics = losses(p*0+1000, torch.ones_like(p), cfg)
        self.assertTrue(torch.isfinite(loss) and torch.isposinf(metrics['approx_kl']))
        # 个别 float32 梯度有限，原生平方求范数却溢出。全局缩放应保留 3:4 方向。
        p.grad = torch.tensor([3e30, 0.])
        q.grad = torch.tensor([4e30])
        self.assertTrue(finish_minibatch(opt, [p, q], metrics, 2, cfg))
        torch.testing.assert_close(p.grad, torch.tensor([3., 0.]))
        torch.testing.assert_close(q.grad, torch.tensor([4.]))
        p.grad = torch.ones_like(p)
        q.grad = torch.ones_like(q)
        previous_step = int(opt.state[p]['step'])
        self.assertFalse(finish_minibatch(opt, [p, q], metrics, 2, config(target_kl=.1)))
        self.assertEqual(int(opt.state[p]['step']), previous_step)
        self.assertIsNone(p.grad)
        self.assertIsNone(q.grad)
        p.grad = torch.ones_like(p)
        with self.assertRaisesRegex(FloatingPointError, 'policy_loss'):
            finish_minibatch(opt, [p, q], {**metrics, 'policy_loss': torch.tensor(math.inf)}, 2, cfg)
        self.assertEqual(int(opt.state[p]['step']), previous_step)
        self.assertIsNone(p.grad)


if __name__ == '__main__':
    unittest.main()
