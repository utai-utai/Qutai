import unittest
from math import expm1, inf, isfinite, log, nan

from qutai import Categorical, Normal, Tensor, is_available, lm, nn, rl


class RLLossTests(unittest.TestCase):
    def test_huber_linear_and_quadratic_regions(self):
        loss = nn.Huber(delta=2)
        prediction = Tensor([-4., -2., 1., 4.], requires_grad=True)
        target = Tensor([0.] * 4, requires_grad=True)
        result = loss(prediction, target)
        self.assertEqual(result.item(), (6 + 2 + 0.5 + 6) / 4)
        result.backward()
        self.assertEqual(prediction.grad.tolist(), [-0.5, -0.5, 0.25, 0.5])
        self.assertEqual(target.grad.tolist(), [0.5, 0.5, -0.25, -0.5])
        self.assertEqual(loss(1e200, 0).item(), 2e200)
        for delta in (0, -1, nan, inf):
            with self.assertRaises(ValueError):
                nn.Huber(delta=delta)
        with self.assertRaises(ValueError):
            loss([[1], [2]], [1, 2])

    def test_reinforce_direction_baseline_time_discount_and_mask(self):
        current = Tensor([-1, -2, nan], requires_grad=True)
        returns = Tensor([3, -1, inf], requires_grad=True)
        baseline = Tensor(1, requires_grad=True)
        discounts = Tensor([1, 0.5, 0.25], requires_grad=True)
        loss = rl.reinforce_loss(current, returns, baseline=baseline, weights=discounts, mask=[1, 1, 0])
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(current.grad.tolist(), [-1, 0.5, 0])
        for fixed in (returns, baseline, discounts):
            self.assertIsNone(fixed.grad)
        self.assertEqual(rl.reinforce_loss(current, 2, mask=[1, 1, 0], reduction="none").tolist(), [2, 4, 0])
        self.assertEqual(rl.reinforce_loss(current, 2, mask=[1, 1, 0], reduction="sum").item(), 6)

    def test_dqn_gradients_only_reach_selected_actions(self):
        for name, expected, gradients in (("huber", 0.8125, [[0, 0.25], [-0.5, 0]]),
                                           ("mse", 2.125, [[0, 0.5], [-2, 0]])):
            q = Tensor([[1, 5], [10, 3]], requires_grad=True)
            target = Tensor([4.5, 12], requires_grad=True)
            actions = Tensor([1, 0], requires_grad=True)
            loss = rl.dqn_loss(q, actions, target, loss=name)
            self.assertEqual(loss.item(), expected)
            loss.backward()
            self.assertEqual(q.grad.tolist(), gradients)
            self.assertIsNone(target.grad)
            self.assertIsNone(actions.grad)
        with self.assertRaises(ValueError):
            rl.dqn_loss(q, actions, [[1], [2]])

    def test_value_mask_and_detached_targets(self):
        values = Tensor([2., -1., nan], requires_grad=True)
        targets = Tensor([1., 1., -inf], requires_grad=True)
        loss = rl.value_loss(values, targets, mask=Tensor([1, 1, 0]))
        self.assertEqual(loss.item(), 2.5)
        loss.backward()
        self.assertEqual(values.grad.tolist(), [1., -2., 0.])
        self.assertIsNone(targets.grad)

    def test_ppo_clipping_for_both_advantage_signs(self):
        ratios = [0.5, 1, 1.5] * 2
        current = Tensor([log(r) - 2 for r in ratios], requires_grad=True)
        old = Tensor([-2.] * 6, requires_grad=True)
        advantages = Tensor([1] * 3 + [-1] * 3, requires_grad=True)
        loss = rl.ppo_loss(current, old, advantages, clip_eps=0.2)
        self.assertAlmostEqual(loss.item(), (-0.5 - 1 - 1.2 + 0.8 + 1 + 1.5) / 6)
        loss.backward()
        for actual, expected in zip(current.grad.tolist(), (-0.5, -1, 0, 0, 1, 1.5), strict=True):
            self.assertAlmostEqual(actual, expected / 6)
        self.assertIsNone(old.grad)
        self.assertIsNone(advantages.grad)

    def test_ppo_extreme_ratios_and_padding(self):
        for dtype in ("float32", "float64"):
            current = Tensor([0, -2000, 0, -inf, nan], dtype=dtype, requires_grad=True)
            old = [-2000, 0, -2000, -inf, inf]
            loss = rl.ppo_loss(current, old, [1, -1, -1, nan, inf], mask=[1, 1, 1, 0, 0], reduction="none")
            self.assertEqual(loss.dtype, dtype)
            self.assertAlmostEqual(loss.tolist()[0], -1.2, places=5)
            self.assertAlmostEqual(loss.tolist()[1], 0.8, places=5)
            self.assertTrue(isfinite(loss.tolist()[2]))
            self.assertEqual(loss.tolist()[3:], [0, 0])
            loss.sum().backward()
            self.assertEqual(current.grad.tolist(), [0.] * 5)

    def test_zero_probability_ratios_are_explicit(self):
        current = Tensor([-inf, -inf], requires_grad=True)
        loss = rl.ppo_loss(current, [-1, -1], [1, -1], reduction="none")
        self.assertEqual(loss.tolist(), [0, 0.8])
        loss.sum().backward()
        self.assertEqual(current.grad.tolist(), [0, 0])
        for value in (-inf, -1.0):
            with self.assertRaises(ValueError):
                rl.ppo_loss(Tensor([value]), [-inf], [1])
        with self.assertRaises(ValueError):
            rl.grpo_loss(current, [-1, -1], 1, ref_log_probs=[-1, -1], beta=0.1)

    def test_continuous_ppo_joint_log_probability(self):
        mean = Tensor([[0., 0.], [0., 0.]], requires_grad=True)
        policy = Normal(mean=mean, std=1.0)
        joint = policy.log_prob([[1., -1.], [-2., 1.]]).sum(axis=-1)
        rl.ppo_loss(joint, joint.detach(), [1, -1]).backward()
        self.assertEqual(mean.grad.tolist(), [[-0.5, 0.5], [-1., 0.5]])

    def test_grpo_token_sequence_reductions_and_disjoint_masks(self):
        rows = [[nan, -1., -inf, nan], [nan, -2., -1., -3.], [nan] * 4]
        padding = [[1, 1, 0, 0], [1] * 4, [1, 0, 0, 0]]
        completion = [[0, 1, 1, 1]] * 3
        for reduction, expected, first, second in (("token", 0, -0.75, 0.25), ("sequence", -1, -1.5, 1 / 6)):
            current = Tensor(rows, requires_grad=True)
            advantage = Tensor([3, -1, inf], requires_grad=True)
            loss = rl.grpo_loss(current, rows, advantage, ref_log_probs=rows, beta=0.03,
                                mask=padding, completion_mask=completion, reduction=reduction)
            self.assertAlmostEqual(loss.item(), expected)
            loss.backward()
            self.assertIsNone(advantage.grad)
            self.assertEqual(current.grad.tolist()[0], [0, first, 0, 0])
            self.assertEqual(current.grad.tolist()[2], [0] * 4)
            self.assertEqual(current.grad.tolist()[1][0], 0)
            for value in current.grad.tolist()[1][1:]:
                self.assertAlmostEqual(value, second)

    def test_grpo_kl_matches_sampled_token_estimator_and_finite_difference(self):
        old = Tensor([[-1.]], requires_grad=True)
        reference = Tensor([[-1. + log(2)]], requires_grad=True)
        current = Tensor([[-1.]], requires_grad=True)
        def objective(x):
            return rl.grpo_loss(x, old, [0.7], ref_log_probs=reference, beta=0.25)
        value = objective(current)
        self.assertAlmostEqual(value.item(), -0.7 + 0.25 * (1. - log(2)))
        value.backward()
        self.assertIsNone(old.grad)
        self.assertIsNone(reference.grad)
        self.assertAlmostEqual(current.grad.item(), -0.95)
        numerical = (objective(current + 1e-6).item() - objective(current - 1e-6).item()) / 2e-6
        self.assertAlmostEqual(current.grad.item(), numerical, places=7)
        self.assertEqual(rl.grpo_loss(current, old, [0.7], ref_log_probs=[[nan]], beta=0).item(), -0.7)

    def test_grpo_kl_small_log_ratio_stays_positive(self):
        for dtype, u in (("float32", 1e-6), ("float64", 1e-8)):
            current = Tensor([-u], dtype=dtype, requires_grad=True)
            loss = rl.grpo_loss(current, current.detach(), [0.], ref_log_probs=[0.], beta=1.)
            self.assertAlmostEqual(loss.item() / (u * u), 0.5, places=5)
            loss.backward()
            self.assertAlmostEqual(current.grad.item() / -expm1(u), 1, places=5)

    def test_empty_invalid_and_incompatible_inputs(self):
        scores = Tensor([-1., -2.])
        for invalid in ([0, 0], [1, 2], [1], [nan, 0]):
            with self.assertRaises(ValueError):
                rl.ppo_loss(scores, scores, [1, 2], mask=invalid)
        with self.assertRaises(ValueError):
            rl.reinforce_loss(Tensor([]), [])
        with self.assertRaises(ValueError):
            rl.ppo_loss(scores, scores, [[1], [2]])
        with self.assertRaises(ValueError):
            rl.ppo_loss(scores, [[-1.], [-2.]], [1, 2])
        with self.assertRaises(ValueError):
            rl.grpo_loss(scores, scores, 1, mask=[1, 0], completion_mask=[0, 1])
        with self.assertRaises(ValueError):
            rl.grpo_loss(scores, scores, 1, beta=0.1)
        for clip in (-0.1, 1, inf, nan):
            with self.assertRaises(ValueError):
                rl.ppo_loss(scores, scores, [1, 2], clip_eps=clip)

    def test_model_ppo_and_entropy_update_on_available_devices(self):
        for device in ("cpu", "apple", "cuda"):
            if not is_available(device):
                continue
            with self.subTest(device=device):
                actor = nn.Model([nn.Linear(2, 2, seed=5)], device=device, dtype="float32")
                optimizer = nn.AdamW(actor, learning_rate=0.001, weight_decay=0)
                policy = Categorical(logits=actor([[0., 1.], [1., 0.]]))
                log_probs = policy.log_prob([0, 1])
                loss = rl.ppo_loss(log_probs, log_probs.detach(), [1., -1.], mask=[1, 0]) - 0.01 * policy.entropy().mean()
                self.assertEqual((loss.device, loss.dtype, loss.shape), (device, "float32", ()))
                parameter = actor.parameters()[0]
                before = parameter.tolist()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.assertNotEqual(parameter.tolist(), before)

    def test_decoder_grpo_gradient_flows_to_tied_embedding(self):
        config = lm.Config(vocab_size=8, n_layers=1, d_model=4, n_heads=2, n_kv_heads=1,
                           d_ff=8, max_seq_len=3)
        for device in ("cpu", "apple", "cuda"):
            if not is_available(device): continue
            with self.subTest(device=device):
                model = lm.Decoder(config, device=device, seed=17)
                inputs = [[1, 2, 3], [1, 2, 4]]
                logits = model(inputs)
                policy = Categorical(logits=logits)
                log_probs = policy.log_prob([[2, 3, 5], [2, 4, 6]]).reshape((1, 2, 3))
                advantages = rl.group_advantage(Tensor([[1., 3.]], device=device))
                old = log_probs.detach()
                loss = rl.grpo_loss(log_probs, old, advantages, mask=[[[0, 1, 1], [0, 1, 0]]],
                                    ref_log_probs=old + 0.1, beta=0.04, reduction="sequence")
                loss.backward(retain_graph=False)
                grad = model.embedding.weight.grad.storage.tolist()
                self.assertTrue(all(isfinite(x) for x in grad))
                self.assertGreater(sum(abs(x) for x in grad), 0.0)


if __name__ == "__main__":
    unittest.main()
