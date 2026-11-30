import unittest
from types import SimpleNamespace
from unittest.mock import patch

from qutai import is_available, nn
from qutai.backends.cuda_runtime import get_runtime
from qutai.backends.precision import matmul_precision
from qutai.lm import Config, Decoder, train, train_step
from qutai.lm.precision import training_precision


class AutoPrecisionTests(unittest.TestCase):
    def test_auto_requires_uniform_cuda_fp32_and_sm80(self):
        def model(*placements):
            return SimpleNamespace(
                parameters=lambda: [
                    SimpleNamespace(device=d, dtype=t) for d, t in placements
                ]
            )

        with patch("qutai.lm.precision.get_runtime") as runtime:
            for placements in (
                (),
                (("cpu", "float32"),),
                (("apple", "float32"),),
                (("cuda", "float64"),),
                (("cuda", "float32"), ("cpu", "float32")),
            ):
                self.assertIsNone(training_precision(model(*placements), "auto"))
            runtime.assert_not_called()
            gpu = model(("cuda", "float32"))
            for capability, expected in [((7, 5), None), ((8, 0), "bfloat16")]:
                runtime.return_value.compute_capability = capability
                self.assertEqual(training_precision(gpu, "auto"), expected)
            self.assertIsNone(training_precision(gpu, None))

    @unittest.skipUnless(is_available("cuda"), "需要 CUDA 实卡")
    def test_both_training_entries_and_opt_out(self):
        if get_runtime().compute_capability < (8, 0):
            self.skipTest("需要原生 BF16 支持")
        cfg = Config(
            vocab_size=16,
            n_layers=1,
            d_model=16,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            max_seq_len=4,
        )
        model = Decoder(cfg, seed=3, device="cuda")
        optimizer = nn.AdamW(model, learning_rate=1e-4)
        batch = [([[1, 2, 3, 4]], None)]
        loss = model.loss
        observed = []

        def capture(*args, **kwargs):
            observed.append(matmul_precision())
            return loss(*args, **kwargs)

        with patch.object(model, "loss", side_effect=capture):
            train_step(model, optimizer, batch)
            list(train(model, optimizer, batch, steps=1))
            train_step(model, optimizer, batch, precision=None)
            train_step(model, optimizer, batch, precision="bfloat16")
        self.assertEqual(observed, ["bfloat16", "bfloat16", None, "bfloat16"])
        self.assertTrue(all(p.dtype == "float32" for p in model.parameters()))
