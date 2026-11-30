import math
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from qutai import is_available
from qutai.backends import cuda
from qutai.backends.cuda_runtime import CUDAOutOfMemory
from qutai.lm.precision import autocast


@unittest.skipUnless(is_available("cuda"), "需要 CUDA 实卡")
class CUDABlasTests(unittest.TestCase):
    def test_vendor_matches_native_transposes_and_accumulation(self):
        rt = cuda.get_runtime()
        with rt.blas_handle() as blas:
            if blas is None:
                self.skipTest("未找到兼容的 cuBLAS")
        m, k, n = 128, 256, 80
        a = cuda.storage([math.sin(i * 0.11) for i in range(m * k)], dtype="float32")
        b = cuda.storage([math.cos(i * 0.07) for i in range(k * n)], dtype="float32")
        modes = [(False, "float32")]
        if rt.compute_capability >= (8, 0):
            modes += [(True, "float32"), (True, "bfloat16")]
        for mixed, dtype in modes:
            for ta, tb in ((False, False), (True, False), (False, True), (True, True)):
                with (
                    self.subTest(mixed=mixed, dtype=dtype, ta=ta, tb=tb),
                    autocast(mixed),
                ):
                    opts = dict(transpose_left=ta, transpose_right=tb, out_dtype=dtype)
                    before = rt.blas_launches
                    actual = cuda.gemm(a, b, m, k, n, **opts)
                    cuda.gemm(a, b, m, k, n, out=actual, accumulate=True, **opts)
                    self.assertEqual(rt.blas_launches, before + 2)
                    with patch.object(
                        rt, "blas_handle", return_value=nullcontext(None)
                    ):
                        expected = cuda.gemm(a, b, m, k, n, **opts)
                        cuda.gemm(a, b, m, k, n, out=expected, accumulate=True, **opts)
                    ref, got = expected.tolist(), actual.tolist()
                    rel = sum((x - y) ** 2 for x, y in zip(ref, got)) / sum(
                        x * x for x in ref
                    )
                    self.assertLess(math.sqrt(rel), 0.005 if mixed else 1e-5)

    def test_unavailable_library_is_probed_once(self):
        rt = cuda.get_runtime()
        data = cuda.full(128**2, 0.5, dtype="float32")
        with (
            patch.object(rt, "_blas_checked", False),
            patch.object(rt, "_blas", None),
            patch("qutai.backends.cuda_runtime.Blas.open", return_value=None) as load,
        ):
            before = rt.blas_launches
            for _ in range(2):
                out = cuda.gemm(data, data, 128, 128, 128)
                self.assertEqual(cuda.gather(out, [0]).tolist(), [32.0])
            load.assert_called_once()
            self.assertEqual(rt.blas_launches, before)

    def test_cast_allocation_can_fall_back_without_losing_out(self):
        rt = cuda.get_runtime()
        if rt.compute_capability < (8, 0):
            self.skipTest("需要原生 BF16 支持")
        data = cuda.full(128**2, 0.5, dtype="float32")
        result = cuda.full(128**2, 0.25, dtype="float32")
        with (
            patch.object(rt, "blas_handle", return_value=nullcontext(object())),
            patch.object(
                cuda, "from_storage", side_effect=CUDAOutOfMemory("测试临时显存不足")
            ),
            autocast(),
        ):
            cuda.gemm(data, data, 128, 128, 128, out=result, accumulate=True)
        self.assertEqual(cuda.gather(result, [0]).tolist(), [32.25])

    def test_unsupported_dispatch_falls_back_and_execution_error_propagates(self):
        rt = cuda.get_runtime()
        data = cuda.full(128**2, 0.5, dtype="float32")
        out = cuda.full(128**2, 0.25, dtype="float32")
        blas = Mock()
        with patch.object(rt, "blas_handle", return_value=nullcontext(blas)):
            blas.gemm.return_value = False
            cuda.gemm(data, data, 128, 128, 128, out=out, accumulate=True)
            self.assertEqual(cuda.gather(out, [0]).tolist(), [32.25])
            blas.gemm.side_effect = RuntimeError("cuBLAS 执行错误")
            with self.assertRaisesRegex(RuntimeError, "cuBLAS 执行错误"):
                cuda.gemm(data, data, 128, 128, 128, out=out, accumulate=True)
