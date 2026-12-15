import random
import unittest
from math import sqrt

from qutai import Tensor, is_available, rl


class BufferTests(unittest.TestCase):
    def test_replay_overwrites_in_order_and_samples_with_local_state(self):
        state = random.getstate()
        first, second = [rl.ReplayBuffer(3, seed=19) for _ in range(2)]
        for buffer in (first, second):
            for i in range(8):
                buffer.add([i], i, i / 2, [i + 1], i == 6, i == 7)
        self.assertEqual(len(first), 3)
        self.assertEqual(first.batch(), dict(states=[[5], [6], [7]], actions=[5, 6, 7], rewards=[2.5, 3, 3.5],
                                             next_states=[[6], [7], [8]], terminated=[False, True, False],
                                             truncated=[False, False, True]))
        for _ in range(4):
            batch = first.sample(2)
            self.assertEqual(batch, second.sample(2))
            self.assertEqual(len(set(batch['actions'])), 2)
        self.assertEqual(random.getstate(), state)
        first.clear()
        self.assertEqual(len(first), 0)
        first.add(1, 2, 3, 4, True)
        self.assertEqual(first.batch()['states'], [1])

    def test_rollout_splits_trajectories_and_preserves_detached_snapshots(self):
        buffer = rl.RolloutBuffer()
        state = Tensor([2, 3], requires_grad=True)
        action = [4, 5]
        for i in range(5):
            buffer.add(state, action, i, terminated=i == 1, truncated=i == 3,
                       old_log_prob=state[0] + i, value=state.sum())
        state.copy_(Tensor([0, 0]))
        action[0] = 0
        batch = buffer.batch()
        self.assertEqual(len(buffer), 5)
        self.assertEqual(batch['states'].tolist(), [[2, 3]] * 5)
        self.assertEqual(batch['old_log_probs'].tolist(), [2, 3, 4, 5, 6])
        self.assertEqual(batch['values'].tolist(), [5] * 5)
        for key in ('states', 'old_log_probs', 'values'):
            self.assertFalse(batch[key].requires_grad)
        batch['actions'][1][0] = 0
        self.assertEqual(buffer.batch()['actions'], [[4, 5]] * 5)
        self.assertEqual([t['rewards'] for t in buffer.trajectories()], [[0, 1], [2, 3], [4]])
        buffer.clear()
        self.assertEqual(buffer.trajectories(), [])

    def test_invalid_buffer_sizes_and_boundaries(self):
        for n in (0, -1, 2.5, True):
            with self.assertRaises(ValueError): rl.ReplayBuffer(n)
        replay = rl.ReplayBuffer(2)
        with self.assertRaises(ValueError): replay.add(1, 1, 1, 1, 2)
        self.assertEqual(len(replay), 0)
        replay.add(1, 1, 1, 1, False)
        for n in (0, -1, 2, True):
            with self.assertRaises(ValueError): replay.sample(n)


class ReturnTests(unittest.TestCase):
    def test_discounted_returns_bootstrap_and_masked_lengths(self):
        self.assertEqual(rl.discounted_returns([1, 2, 3], gamma=0.5).tolist(), [2.75, 3.5, 3])
        rewards = Tensor([[1, 2, 8, 4], [1, 2, 99, 99]], requires_grad=True)
        result = rl.discounted_returns(rewards, gamma=0.5, bootstrap=Tensor([6, 10], requires_grad=True),
                                       terminated=[[0, 1, 0, 0], [0, 0, 0, 0]],
                                       mask=[[1, 1, 1, 1], [1, 1, 0, 0]])
        self.assertEqual(result.tolist(), [[2, 2, 11.5, 7], [4.5, 7, 0, 0]])
        self.assertFalse(result.requires_grad)

    def test_time_limit_bootstraps_use_the_final_state_of_each_episode(self):
        result = rl.discounted_returns([1, 2, 3, 4, 5], gamma=1, next_values=[100, 10, 20, 99, 1],
                                       terminated=[0, 0, 0, 1, 0], truncated=[0, 1, 1, 1, 0])
        self.assertEqual(result.tolist(), [13, 12, 23, 4, 6])
        result = rl.discounted_returns([1, 2, 3], gamma=1, mask=[1, 0, 1])
        self.assertEqual(result.tolist(), [1, 0, 3])

    def test_dqn_and_double_dqn_bootstrap_only_nonterminal_states(self):
        target = Tensor([[1, 6], [4, 5], [5, 10]], requires_grad=True)
        online = Tensor([[5, 2], [3, 4], [2, 1]], requires_grad=True)
        kwargs = dict(rewards=Tensor([1, 2, 3], requires_grad=True), next_target_q=target,
                      gamma=0.5, terminated=[0, 1, 0], truncated=[0, 0, 1])
        dqn = rl.dqn_target(**kwargs)
        ddqn = rl.dqn_target(**kwargs, next_online_q=online, double=True)
        self.assertEqual(dqn.tolist(), [4, 2, 8])
        self.assertEqual(ddqn.tolist(), [1.5, 2, 5.5])
        self.assertFalse(dqn.requires_grad or ddqn.requires_grad)
        with self.assertRaises(ValueError): rl.dqn_target(**kwargs, double=True)
        with self.assertRaises(ValueError): rl.dqn_target(**kwargs, double=True, next_online_q=Tensor([1, 2]))
        with self.assertRaises(ValueError): rl.dqn_target([1], target)

    def test_scalar_dqn_and_zero_discount_still_validate_boundaries(self):
        self.assertEqual(rl.dqn_target(1, [1, 4], True).item(), 1)
        self.assertEqual(rl.dqn_target(1, [1, 4], False, gamma=0.5, truncated=True).item(), 3)
        self.assertEqual(rl.dqn_target(1, [float('nan'), 4], False, gamma=0).item(), 1)
        with self.assertRaises(ValueError): rl.dqn_target(1, [1, 4], [True], gamma=0)
        with self.assertRaises(ValueError): rl.dqn_target(1, [1, 4], truncated=2)
        with self.assertRaises(ValueError):
            rl.dqn_target(1, Tensor([1, 4]), Tensor(1, dtype='float32'), gamma=0)

    def test_gae_terminal_time_limit_and_rollout_cutoff(self):
        rewards = [[1, 2, 9, 4], [3, 1, 0, 0]]
        values = Tensor([[3, 4, 2, 3], [4, 3, 9, 9]], requires_grad=True)
        next_values = Tensor([[4, 100, 6, 2], [3, 6, 9, 9]], requires_grad=True)
        a, targets = rl.gae(rewards, values, next_values, terminated=[[0, 1, 0, 0], [0, 0, 0, 0]],
                            truncated=[[0, 0, 1, 0], [0, 0, 0, 0]], gamma=0.5, lam=0.5,
                            mask=[[1, 1, 1, 1], [1, 1, 0, 0]])
        self.assertEqual(a.tolist(), [[-0.5, -2, 10, 2], [0.75, 1, 0, 0]])
        self.assertEqual(targets.tolist(), [[2.5, 2, 12, 5], [4.75, 4, 0, 0]])
        self.assertFalse(a.requires_grad or targets.requires_grad)

    def test_normalization_uses_population_std_and_independent_groups(self):
        a = rl.group_advantage([[1, 3, 100], [0.1, 0.1, 0.1], [1, 2, 3]], epsilon=0.25,
                               mask=[[1, 1, 0], [1, 1, 1], [1, 1, 1]])
        self.assertEqual(a.tolist()[:2], [[-0.8, 0.8, 0.0], [0.0] * 3])
        self.assertAlmostEqual(a.tolist()[2][-1], 1 / (sqrt(2/3) + 0.25))
        self.assertEqual(rl.group_advantage([1]).tolist(), [0.0])
        values = Tensor([[1, 3], [50, 2]], requires_grad=True)
        scaled = rl.normalize_advantages(values, mask=[[1, 1], [0, 1]])
        self.assertFalse(scaled.requires_grad)
        self.assertEqual(scaled.tolist()[1], [0, 0])
        self.assertAlmostEqual(scaled.tolist()[0][1], 1 / (sqrt(2/3) + 1e-8))

    def test_invalid_trajectory_shapes_masks_and_coefficients(self):
        for bad in ([], [0, 0], [1, 2], [1]):
            with self.assertRaises(ValueError): rl.group_advantage([1, 2], mask=bad)
        for bad in (float('nan'), -1, 1.5):
            with self.assertRaises(ValueError): rl.discounted_returns([1], gamma=bad)
            with self.assertRaises(ValueError): rl.gae([1], [2], [3], lam=bad)
        with self.assertRaises(ValueError): rl.gae([1, 2], [0], [1, 2])
        with self.assertRaises(ValueError): rl.discounted_returns([1, 2], bootstrap=[1, 2])
        with self.assertRaises(ValueError): rl.normalize_advantages([0, 0], epsilon=0)

    def test_targets_follow_device_and_dtype(self):
        for device in ('cpu', 'apple', 'cuda'):
            if not is_available(device): continue
            with self.subTest(device=device):
                v = Tensor([1, 2], device=device, dtype='float32', requires_grad=True)
                q = Tensor([[2, 3], [1, 4]], device=device, dtype='float32', requires_grad=True)
                target = rl.dqn_target(v, q, terminated=[0, 1], gamma=1)
                self.assertEqual(target.tolist(), [4, 2])
                for result in (target, rl.discounted_returns(v), *rl.gae(v, v, v),
                               rl.group_advantage(v), rl.normalize_advantages(v)):
                    self.assertEqual((result.device, result.dtype), (device, 'float32'))
                    self.assertFalse(result.requires_grad)


if __name__ == '__main__':
    unittest.main()
