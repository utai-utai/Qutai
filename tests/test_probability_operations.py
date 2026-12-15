import unittest
from math import exp, fsum, log, nan

from qutai import Tensor, gather_last, is_available, log_softmax, set_recording, softmax


def placements():
    yield "cpu", "float64", 1e-11
    yield "cpu", "float32", 2e-5
    if is_available("apple"):
        yield "apple", "float32", 2e-5
    if is_available("cuda"):
        yield "cuda", "float32", 2e-5
        yield "cuda", "float64", 1e-11
        yield "cuda", "bfloat16", 0.05


class ProbabilityOperationTests(unittest.TestCase):
    def test_log_softmax_strided_axis_and_long_rows(self):
        for device, dtype, tolerance in placements():
            for width, inner in ((3, 2), (259, 1)):
                with self.subTest(device=device, dtype=dtype, width=width):
                    shape = (2, width, inner)
                    scores = [(i % 9 - 4) * 0.5 for i in range(2 * width * inner)]
                    seed = [i % 3 - 1 for i in range(len(scores))]
                    x = Tensor(scores, shape=shape, device=device, dtype=dtype, requires_grad=True)
                    y = log_softmax(x, axis=1)
                    y.backward(Tensor(seed, shape=shape, device=device, dtype=dtype))
                    for tensor in (y, x.grad):
                        self.assertEqual((tensor.shape, tensor.device, tensor.dtype), (shape, device, dtype))
                    logs = y.storage.tolist()
                    probs = softmax(x, axis=1).storage.tolist()
                    grad = x.grad.storage.tolist()
                    for row in range(2 * inner):
                        start = (row // inner) * width * inner + row % inner
                        positions = range(start, start + width * inner, inner)
                        total = fsum(exp(scores[i]) for i in positions)
                        upstream = sum(seed[i] for i in positions)
                        for i in positions:
                            p = exp(scores[i]) / total
                            self.assertAlmostEqual(logs[i], log(p), delta=tolerance)
                            self.assertAlmostEqual(probs[i], p, delta=tolerance)
                            self.assertAlmostEqual(grad[i], seed[i] - p * upstream, delta=tolerance)

    def test_broadcast_mask_clip_and_index_gradients(self):
        for device, dtype, _ in placements():
            with self.subTest(device=device, dtype=dtype):
                options = dict(device=device, dtype=dtype, requires_grad=True)
                data = Tensor([[nan, -1, 2], [nan, 1, -2]], **options)
                mask = Tensor([[1, 0, 0]], **options)
                clipped = data.masked_fill(mask, 0).clip(-1, 1)
                self.assertEqual(clipped.tolist(), [[0, -1, 1], [0, 1, -1]])
                actions = Tensor([1, 2], **options)
                chosen = gather_last(clipped, actions)
                self.assertEqual(chosen.tolist(), [-1, -1])
                (chosen.sum() + clipped.sum()).backward()
                self.assertEqual(data.grad.tolist(), [[0, 2, 0], [0, 1, 0]])
                self.assertIsNone(actions.grad)
                self.assertIsNone(mask.grad)

    def test_plain_data_detach_and_invalid_arguments(self):
        self.assertEqual(gather_last([[1, 2], [3, 4]], [0, 1]), [1, 4])
        self.assertEqual(log_softmax([10000, -10000]), [0, -20000])
        x = Tensor([1, 2], requires_grad=True)
        detached = x.detach()
        self.assertIs(detached.storage, x.storage)
        self.assertFalse(detached.requires_grad)
        with set_recording(False):
            self.assertFalse(gather_last(x.log_softmax(), 1).requires_grad)
        with self.assertRaises(ValueError): x.masked_fill([[1, 0]], 0)
        with self.assertRaises(ValueError): x.clip(1, -1)
        with self.assertRaises(ValueError): x.clip(maximum=nan)
        with self.assertRaises(ValueError): log_softmax([])


if __name__ == "__main__":
    unittest.main()
