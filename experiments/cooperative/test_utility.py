import unittest
import torch

from .utility import UtilityRouter, choose, training_targets


class UtilityTests(unittest.TestCase):
    def test_paired_credit_and_censoring(self):
        solved = torch.tensor([[[0, 0, 1], [1, 1, 0]]], dtype=torch.bool)
        targets, informative = training_targets(solved, torch.ones_like(solved))
        self.assertTrue(targets.eq(0).all())
        self.assertEqual(informative.tolist(), [[[0, 0], [0, 0], [2, 0]]])
        with self.assertRaises(ValueError):
            training_targets(solved, torch.zeros_like(solved))

    def test_routing(self):
        scores = torch.tensor([[[0., 0.], [1., 0.], [4., 0.], [2., 9.]]])
        self.assertEqual(choose(scores).item(), 2)
        self.assertEqual(choose(scores, torch.tensor([[1, 0]])).item(), 3)
        self.assertEqual(choose(scores * 0).item(), 0)
        with self.assertRaises(ValueError):
            choose(scores, torch.tensor([[1, 1]]))

    def test_exchangeable_actions_and_backward(self):
        with torch.random.fork_rng():
            torch.manual_seed(17)
            model = UtilityRouter(4, 3)
            recipient, banks = torch.randn(2, 4), torch.randn(2, 6, 3)
            permutation = [0, 1, 5, 2, 3, 4]
            scores = model(recipient, banks)
            torch.testing.assert_close(scores[:, permutation], model(recipient, banks[:, permutation]))
            self.assertTrue(scores[:, 1].eq(0).all())
            scores.square().mean().backward()
            self.assertGreater(model.score[0].weight.grad.norm().item(), 0)
