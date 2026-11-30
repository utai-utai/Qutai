"""CUDA Toolkit 的可选 cuBLAS 接口。句柄与 Qutai 共用设备上下文和默认流。"""

import ctypes
import ctypes.util
import sys


_FP32, _BF16 = 0, 14  # cudaDataType
_COMPUTE_32F, _COMPUTE_32F_PEDANTIC = 68, 69
_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
_UNSUPPORTED = (8, 15)  # ARCH_MISMATCH、NOT_SUPPORTED


def _libraries(roots):
    if sys.platform == "win32":
        for root in roots:
            for folder in (root / "bin/x64", root / "bin"):
                yield from sorted(folder.glob("cublas64_*.dll"), reverse=True)
        yield from ("cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll")
    else:
        for root in roots:
            for folder in (
                root / "lib64",
                root / "targets/x86_64-linux/lib",
                root / "targets/sbsa-linux/lib",
            ):
                yield from sorted(folder.glob("libcublas.so*"), reverse=True)
        yield ctypes.util.find_library("cublas") or "libcublas.so"


class Blas:
    def __init__(self, library):
        integer, pointer = ctypes.c_int, ctypes.c_void_p
        self.handle = pointer()
        self.create = library.cublasCreate_v2
        self.create.argtypes = [ctypes.POINTER(pointer)]
        self.destroy = library.cublasDestroy_v2
        self.destroy.argtypes = [pointer]
        self.set_math_mode = library.cublasSetMathMode
        self.set_math_mode.argtypes = [pointer, integer]
        self.multiply = library.cublasGemmEx
        matrix = (pointer, integer, integer)  # 设备地址、数据类型、leading dimension
        self.multiply.argtypes = [
            pointer, integer, integer, integer, integer, integer,  # handle, opA, opB, M, N, K
            pointer, *matrix, *matrix,  # alpha, A, B
            pointer, *matrix, integer, integer,  # beta, C, 计算精度、算法
        ]
        self.one, self.zero = ctypes.c_float(1), ctypes.c_float(0)

    @classmethod
    def open(cls, roots):
        load = ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL
        for name in dict.fromkeys(_libraries(roots)):
            try:
                blas = cls(load(str(name)))
            except (OSError, AttributeError):
                continue
            if blas.create(ctypes.byref(blas.handle)) != 0:
                continue
            # 分段归约也使用 FP32，最后才转换到输出精度。
            if (
                blas.set_math_mode(blas.handle, _DISALLOW_REDUCED_PRECISION_REDUCTION)
                == 0
            ):
                return blas
            blas.close()
        return None

    def close(self):
        self.destroy(self.handle)

    def gemm(
        self,
        left,
        right,
        result,
        rows,
        inner,
        cols,
        transpose_left,
        transpose_right,
        accumulate,
    ):
        # 行主序 C=A@B 等价于列主序 Cᵀ=Bᵀ@Aᵀ，输入不需要转置副本。
        mixed = left.dtype == "bfloat16"
        operand_type = _BF16 if mixed else _FP32
        status = self.multiply(
            self.handle,
            int(transpose_right),
            int(transpose_left),
            cols,
            rows,
            inner,
            ctypes.byref(self.one),
            right.ptr,
            operand_type,
            inner if transpose_right else cols,
            left.ptr,
            operand_type,
            rows if transpose_left else inner,
            ctypes.byref(self.one if accumulate else self.zero),
            result.ptr,
            _BF16 if result.dtype == "bfloat16" else _FP32,
            cols,
            _COMPUTE_32F if mixed else _COMPUTE_32F_PEDANTIC,
            -1,  # 默认算法
        )
        if status in _UNSUPPORTED:
            return False
        if status:
            raise RuntimeError(f"cuBLAS 矩阵乘执行失败，状态码 {status}")
        return True
