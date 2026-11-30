from contextlib import contextmanager

from ..backends.cuda_runtime import get_runtime
from ..backends.precision import set_matmul_precision


def training_precision(model, precision):
    if precision != "auto":
        return precision
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    placements = {(p.device, p.dtype) for p in parameters()}
    if placements == {("cuda", "float32")} and get_runtime().compute_capability >= (8, 0):
        return "bfloat16"
    return None


@contextmanager
def autocast(enabled: bool = True, *, dtype: str = "bfloat16"):
    if dtype != "bfloat16":
        raise ValueError("当前混合精度只支持 bfloat16")
    with set_matmul_precision(dtype if enabled else None):
        yield
