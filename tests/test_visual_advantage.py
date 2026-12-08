"""CPU checks for the implemented finite-floor target and view corruption."""
import importlib.util
from pathlib import Path
import unittest
import torch

spec = importlib.util.spec_from_file_location('visual_advantage', Path(__file__).parents[1] / 'verl/trainer/ppo/visual_advantage.py')
va = importlib.util.module_from_spec(spec)
spec.loader.exec_module(va)

class VisualAdvantageTests(unittest.TestCase):
    def setUp(self):
        self.pos = torch.tensor([[0.7, 0.25, 0.05]], dtype=torch.float64).log()
        self.neg = torch.tensor([[0.4, 0.3, 0.3]], dtype=torch.float64).log()

    def test_explicit_target_and_floor(self):
        result = va.visual_advantage_target(self.pos, self.neg, lam=1, gamma=0.1)
        expected = torch.tensor([[0.7**2/0.4, 0.25**2/0.3, 0]], dtype=torch.float64)
        expected /= expected.sum(-1, keepdim=True)
        torch.testing.assert_close(result.exp(), expected)
        self.assertTrue(torch.isfinite(result).all())
        self.assertLess(result[0, 2].item(), -9990)

    def test_zero_tilt_requires_gate_disabled_for_baseline(self):
        baseline = va.visual_advantage_target(self.pos, self.neg, lam=0, gamma=0)
        torch.testing.assert_close(baseline, self.pos)
        gated = va.visual_advantage_target(self.pos, self.neg, lam=0, gamma=0.1)
        self.assertFalse(torch.allclose(gated.exp(), self.pos.exp()))

    def test_shift_invariance_and_finite_jsd_gradient(self):
        target = va.visual_advantage_target(self.pos, self.neg)
        shifted = va.visual_advantage_target(self.pos + 7, self.neg - 5)
        torch.testing.assert_close(target.exp(), shifted.exp())
        logits = torch.tensor([[1.0, 0.0, -2.0]], dtype=torch.float64, requires_grad=True)
        student = logits.softmax(-1)
        teacher = target.exp()
        mix = 0.5 * (student + teacher)
        loss = (0.5 * student * (student.log() - mix.log()) + 0.5 * teacher * (target - mix.log())).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_corruption_endpoints(self):
        pixels = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        torch.testing.assert_close(va.corrupt_view(pixels, 1), pixels)
        torch.manual_seed(42)
        expected = torch.randn_like(pixels)
        torch.manual_seed(42)
        torch.testing.assert_close(va.corrupt_view(pixels, 0), expected)

if __name__ == '__main__':
    unittest.main()
