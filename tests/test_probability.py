import random
import unittest
from math import inf, isfinite, log, nan, pi, sqrt
from random import Random
from unittest.mock import patch

from qutai import Categorical, Normal, Tensor, is_available, lm, quantum
from qutai.generation.diffusion import normal


class ProbabilityTests(unittest.TestCase):
    def assertGradient(self, function, point):
        tensor = Tensor(point, requires_grad=True)
        function(tensor).backward()
        for index, gradient in enumerate(tensor.grad.storage.tolist()):
            left, right = point.copy(), point.copy()
            left[index] -= 1e-6
            right[index] += 1e-6
            expected = (function(Tensor(right)).item() - function(Tensor(left)).item()) / 2e-6
            self.assertAlmostEqual(gradient, expected, delta=1e-7)

    def test_categorical_log_prob_and_entropy_gradients(self):
        for key in ('logits', 'probs'):
            with self.subTest(key=key):
                def distribution(x):
                    return Categorical(**{key: x.reshape((2, 3))})

                point = [0.4, 2.4, 0.7, 1.1, 1.2, 1.4]
                self.assertGradient(lambda x: distribution(x).log_prob([1, 2]).sum(), point)
                self.assertGradient(lambda x: distribution(x).entropy().sum(), point)

    def test_categorical_shapes_seeds_and_normalized_weights(self):
        weights = [[[1, 3], [2, 1]], [[3, 1], [1, 1]]]
        distribution = Categorical(probabilities=weights)
        self.assertEqual(distribution.batch_shape, (2, 2))
        self.assertEqual(distribution.logits.shape, (2, 2, 2))
        self.assertEqual(distribution.entropy().shape, (2, 2))
        rng = Random(9)
        expected = [[rng.choices(range(2), weights=row)[0] for row in group] for group in weights]
        self.assertEqual(distribution.sample(seed=9), expected)
        self.assertEqual(distribution.sample(seed=9), expected)
        self.assertAlmostEqual(distribution.probs[1, 0, 0].item(), 0.75)
        self.assertAlmostEqual(distribution.log_prob(Tensor([[0, 1], [0, 1]]))[0, 1].item(), log(1 / 3))
        self.assertEqual(Categorical(probs=[0, 3]).sample(seed=3), 1)
        self.assertEqual(Categorical(logits=[0, 0]).log_prob(0).shape, ())
        self.assertAlmostEqual(Categorical(logits=[0, 0]).entropy().item(), log(2))

    def test_zero_weight_log_probability_and_denominator_gradient(self):
        weights = Tensor([0, 2, 2], requires_grad=True)
        distribution = Categorical(probs=weights)
        self.assertEqual(distribution.log_prob(0).item(), -inf)
        self.assertAlmostEqual(distribution.entropy().item(), log(2))
        distribution.log_prob(1).backward()
        self.assertEqual(weights.grad.tolist(), [-0.25, 0.25, -0.25])
        weights.zero_grad()
        distribution.entropy().backward()
        self.assertTrue(all(isfinite(x) for x in weights.grad.tolist()))
        self.assertAlmostEqual(Categorical(probs=[1e308, 1e308]).log_prob(0).item(), -log(2))
        self.assertTrue(isfinite(Categorical(probs=[1e-250, 1e200]).log_prob(0).item()))

    def test_categorical_invalid_inputs(self):
        for kwargs in ({}, {'probs': [1], 'logits': [1]}, {'probs': [1], 'probabilities': [1]},
                       {'logits': 1}, {'logits': []}, {'probs': [[1, 0], [0, 0]]},
                       {'probs': [1, -1]}, {'probs': [inf, 1]}, {'probs': [nan, 1]},
                       {'logits': [[1, 2], [-inf, -inf]]}, {'logits': [1, inf]}, {'logits': [nan, 2]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Categorical(**kwargs)
        distribution = Categorical(logits=[[2, 1]])
        for action in (0, [2], [-1], [0.5], [False], Tensor([0.25])):
            with self.subTest(action=action), self.assertRaises((ValueError, IndexError, TypeError)):
                distribution.log_prob(action)

    def test_normal_density_entropy_and_joint_gradients(self):
        def distribution(x):
            return Normal(mean=x[:2, None], std=x[2:])

        point = [1.2, 0.4, 0.9, 1.3, 0.7]
        self.assertGradient(lambda x: distribution(x).log_prob([0.5, 1, 2]).sum(axis=-1).mean(), point)
        self.assertGradient(lambda x: distribution(x).entropy().sum(), point)
        normal_dist = distribution(Tensor(point))
        self.assertEqual(normal_dist.batch_shape, (2, 3))
        self.assertEqual(normal_dist.entropy().shape, (2, 3))
        self.assertEqual(normal_dist.log_prob([[[0.5]], [[1.1]]]).shape, (2, 2, 3))
        self.assertAlmostEqual(Normal(1, 2).log_prob(3).item(), -0.5 - log(2 * sqrt(2 * pi)))
        self.assertAlmostEqual(Normal(1, 2).entropy().item(), 0.5 + log(2 * sqrt(2 * pi)))

    def test_normal_sampling_is_local_and_detached(self):
        before = random.getstate()
        distribution = Normal(Tensor([[1], [3]], requires_grad=True), Tensor([2, 3], requires_grad=True))
        samples = distribution.sample(seed=123)
        self.assertFalse(samples.requires_grad)
        self.assertEqual(samples.parents, ())
        rng = Random(123)
        expected = [[rng.gauss(m, s) for s in [2, 3]] for m in [1, 3]]
        self.assertEqual(samples.tolist(), expected)
        self.assertEqual(distribution.sample(seed=123).tolist(), expected)
        self.assertNotEqual(distribution.sample(seed=98).tolist(), expected)
        Categorical(logits=Tensor([1, 2], requires_grad=True)).sample(seed=3)
        self.assertEqual(random.getstate(), before)

    def test_normal_rejects_invalid_parameters(self):
        for std in (0, -1, inf, -inf, nan, [2, 0]):
            with self.subTest(std=std), self.assertRaises(ValueError): Normal(0, std)
        for mean in (inf, -inf, nan):
            with self.subTest(mean=mean), self.assertRaises(ValueError): Normal(mean, 1)
        with self.assertRaises(ValueError): Normal([1, 2], [1, 2, 3])
        with self.assertRaises(ValueError): Normal(Tensor([1], dtype='float32'), Tensor([1]))

    def test_extreme_logits_masks_and_device_placement(self):
        for device in ('cpu', 'apple', 'cuda'):
            if not is_available(device): continue
            with self.subTest(device=device):
                x = Tensor([[10000, -10000], [-inf, 0]], device=device, dtype='float32', requires_grad=True)
                distribution = Categorical(logits=x)
                self.assertEqual(distribution.log_prob([1, 0]).tolist(), [-20000., -inf])
                self.assertEqual(distribution.entropy().tolist(), [0., 0.])
                (distribution.entropy() + distribution.log_prob([1, 1])).sum().backward()
                self.assertEqual(x.grad.tolist(), [[-1, 1], [0, 0]])
                for invalid in ([nan, 1], [1, inf], [-inf, -inf]):
                    with self.assertRaises(ValueError):
                        Categorical(logits=Tensor(invalid, device=device, dtype='float32'))
                weights = Tensor([0, 2], device=device, dtype='float32', requires_grad=True)
                dist = Categorical(probs=weights)
                self.assertEqual(dist.entropy().item(), 0.)
                self.assertEqual(dist.log_prob(0).item(), -inf)
                mean = Tensor([1, 2], device=device, dtype='float32', requires_grad=True)
                std = Tensor(2, device=device, dtype='float32', requires_grad=True)
                gaussian = Normal(mean, std)
                sample = gaussian.sample(seed=7)
                joint = (gaussian.log_prob(sample) + gaussian.entropy()).sum()
                joint.backward()
                for tensor in (distribution.probs, distribution.logits, x.grad, sample, joint, mean.grad, std.grad):
                    self.assertEqual((tensor.device, tensor.dtype), (device, 'float32'))
                with self.assertRaises(ValueError):
                    Normal(mean, [2, inf])

    def test_existing_samplers_keep_their_random_streams(self):
        rng, reference = Random(7), Random(7)
        for size in (3, 5):
            self.assertEqual(normal((size,), random=rng).tolist(), [reference.gauss(0, 1) for _ in range(size)])
        state = quantum.State(2).apply(quantum.RY(0, pi / 3)).apply(quantum.X(1))
        expected = Random(11).choices(['10', '11'], weights=[0.75, 0.25], k=20)
        self.assertEqual(state.sample(20, wires=(1, 0), seed=11), expected)
        self.assertEqual(state.measure((1, 0), seed=11), expected[0])
        self.assertEqual(state.sample(2, wires=(1, 0), seed=3), [expected[0]] * 2)
        model = lm.Model(lm.Tokenizer("abc"), context_length=2, features=2, heads=1, depth=1, seed=3)
        with patch.object(model, '_cached', return_value=Tensor([[[0, log(4), log(16)]]])):
            text = model.generate("a", length=20, temperature=2, top_k=2, seed=11)
        self.assertEqual(text, "a" + "".join(Random(11).choices("cb", weights=[2, 1], k=20)))


if __name__ == '__main__':
    unittest.main()
