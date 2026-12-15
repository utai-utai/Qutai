from collections.abc import Callable
from functools import partial
from math import inf, isnan

from ...backends.device import get_backend
from ...backends.storage import Storage
from ..shape import broadcast_shape
from ..types import Computation, Operand, Shape


def _broadcast_operand(backend, operand: Operand, shape: Shape) -> Storage:
    if operand.shape == shape:
        return operand.storage
    return backend.broadcast(operand.storage, operand.shape, shape)


def _binary(left: Operand, right: Operand, operation: str, backward: Callable[[Storage, Operand, Operand], tuple[Storage, ...]]) -> Computation:
    """按输入设备广播，调用同名后端运算并绑定反向规则。"""
    backend = get_backend(left.storage, right.storage)
    shape = broadcast_shape(left.shape, right.shape)
    a = _broadcast_operand(backend, left, shape)
    b = _broadcast_operand(backend, right, shape)
    return getattr(backend, operation)(a, b), shape, partial(backward, left=left, right=right)


def add(left: Operand, right: Operand) -> Computation:
    return _binary(left, right, "add", _add_backward)


def _add_backward(gradient: Storage, left: Operand, right: Operand) -> tuple[Storage, ...]:
    """两边都接收 g，再把广播位置的梯度求和。"""
    backend = get_backend(gradient.device)
    shape = broadcast_shape(left.shape, right.shape)
    return backend.unbroadcast(gradient, shape, left.shape), backend.unbroadcast(gradient, shape, right.shape)


def subtract(left: Operand, right: Operand) -> Computation:
    return _binary(left, right, "subtract", _subtract_backward)


def _subtract_backward(gradient: Storage, left: Operand, right: Operand) -> tuple[Storage, ...]:
    """左边接收 g，右边接收 -g。"""
    a, b = _add_backward(gradient, left, right)
    return a, get_backend(gradient.device).negate(b)


def multiply(left: Operand, right: Operand) -> Computation:
    return _binary(left, right, "multiply", _multiply_backward)


def _multiply_backward(gradient: Storage, left: Operand, right: Operand) -> tuple[Storage, ...]:
    """两边分别接收 g*b、g*a，并还原广播。"""
    backend = get_backend(gradient.device)
    shape = broadcast_shape(left.shape, right.shape)
    a = _broadcast_operand(backend, left, shape)
    b = _broadcast_operand(backend, right, shape)
    return (backend.unbroadcast(backend.multiply(gradient, b), shape, left.shape),
            backend.unbroadcast(backend.multiply(gradient, a), shape, right.shape))


def divide(left: Operand, right: Operand) -> Computation:
    return _binary(left, right, "divide", _divide_backward)


def divide_scalar(data: Operand, value: float) -> Computation:
    backend = get_backend(data.storage)
    return backend.divide_scalar(data.storage, value), data.shape, partial(_divide_scalar_backward, value=value)


def _divide_scalar_backward(gradient: Storage, value: float) -> tuple[Storage, ...]:
    return (get_backend(gradient).divide_scalar(gradient, value),)


def _divide_backward(gradient: Storage, left: Operand, right: Operand) -> tuple[Storage, ...]:
    """两边分别接收 g/b、-g*a/b²，并还原广播。"""
    backend = get_backend(gradient.device)
    shape = broadcast_shape(left.shape, right.shape)
    a = _broadcast_operand(backend, left, shape)
    b = _broadcast_operand(backend, right, shape)
    ga = backend.divide(gradient, b)
    gb = backend.negate(backend.multiply(ga, backend.divide(a, b)))
    return backend.unbroadcast(ga, shape, left.shape), backend.unbroadcast(gb, shape, right.shape)


def _unary(data: Operand, operation: str, backward: Callable[[Storage, Operand], tuple[Storage, ...]]) -> Computation:
    """调用命名的一元后端运算，保留形状。"""
    values = getattr(get_backend(data.storage.device), operation)(data.storage)
    return values, data.shape, partial(backward, tensor=data)


def clip(data: Operand, minimum: float | None, maximum: float | None) -> Computation:
    low = -inf if minimum is None else float(minimum)
    high = inf if maximum is None else float(maximum)
    if isnan(low) or isnan(high) or low > high:
        raise ValueError("截断下界必须小于或等于上界")
    backend = get_backend(data.storage)
    values = backend.clip(data.storage, low, high)
    return values, data.shape, partial(_clip_backward, values=data.storage, low=low, high=high)


def _clip_backward(gradient: Storage, values: Storage, low: float, high: float) -> tuple[Storage, ...]:
    return (get_backend(gradient).clip(values, low, high, gradient=gradient),)


def masked_fill(data: Operand, mask: Operand, value: float) -> Computation:
    backend = get_backend(data.storage, mask.storage)
    if broadcast_shape(data.shape, mask.shape) != data.shape:
        raise ValueError("掩码必须可以广播到输入形状")
    flags = _broadcast_operand(backend, mask, data.shape)
    values = backend.masked_fill(data.storage, flags, float(value))
    return values, data.shape, partial(_masked_fill_backward, mask=flags)


def _masked_fill_backward(gradient: Storage, mask: Storage) -> tuple[Storage, ...]:
    return (get_backend(gradient).masked_fill(gradient, mask, 0.0),)


def negate(data: Operand) -> Computation:
    return _unary(data, "negate", _negate_backward)


def _negate_backward(gradient: Storage, tensor: Operand) -> tuple[Storage, ...]:
    return (get_backend(gradient.device).negate(gradient),)


def square(data: Operand) -> Computation:
    return _unary(data, "square", _square_backward)


def _square_backward(gradient: Storage, tensor: Operand) -> tuple[Storage, ...]:
    backend = get_backend(gradient.device)
    return (backend.scale(backend.multiply(gradient, tensor.storage), 2.0),)


def relu(data: Operand) -> Computation:
    return _unary(data, "relu", _relu_backward)


def _relu_backward(gradient: Storage, tensor: Operand) -> tuple[Storage, ...]:
    return (get_backend(gradient.device).relu_backward(gradient, tensor.storage),)


def gelu(data: Operand) -> Computation:
    return _unary(data, "gelu", _gelu_backward)


def _gelu_backward(gradient: Storage, tensor: Operand) -> tuple[Storage, ...]:
    return (get_backend(gradient.device).gelu_backward(gradient, tensor.storage),)


def exp(data: Operand) -> Computation:
    return _unary(data, "exp", _exp_backward)


def _exp_backward(gradient: Storage, tensor: Operand) -> tuple[Storage, ...]:
    backend = get_backend(gradient.device)
    return (backend.multiply(gradient, backend.exp(tensor.storage)),)


def log(data: Operand) -> Computation:
    return _unary(data, "log", _log_backward)


def tanh(data): return _unary(data, 'tanh', _tanh_backward)
def atan(data): return _unary(data, 'atan', _atan_backward)
def _tanh_backward(gradient, tensor): return (get_backend(gradient.device).tanh_backward(gradient, tensor.storage),)
def _atan_backward(gradient, tensor): return (get_backend(gradient.device).atan_backward(gradient, tensor.storage),)


def _log_backward(gradient: Storage, tensor: Operand) -> tuple[Storage, ...]:
    return (get_backend(gradient.device).divide(gradient, tensor.storage),)
