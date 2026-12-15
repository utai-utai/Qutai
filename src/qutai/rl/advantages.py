from math import fsum, hypot, isfinite, prod, sqrt

from ..core.tensor import Tensor
from ..core.types import Data
from .returns import _decay, _flat, _mask, _placement, _scan, _shape


def gae(rewards: Data | Tensor, values: Data | Tensor, next_values: Data | Tensor,
        terminated=None, truncated=None, *, gamma: float = 0.99, lam: float = 0.95,
        mask=None) -> tuple[Tensor, Tensor]:
    """沿最后一轴返回 GAE 优势及价值目标。所有逐步输入均与 rewards 同形。

    自然终止屏蔽下一状态价值。截断保留重置前的 next_values，但和自然终止、
    mask=0 的填充或一行的结尾一样，会切断优势递推。结果不记录梯度。
    """
    _decay(gamma, "gamma")
    _decay(lam, "lam")
    shape = _shape(rewards)
    if not shape: raise ValueError("GAE 至少需要一个时间轴")
    placement = _placement(rewards, values, next_values, terminated, truncated, mask)
    valid = _mask(mask, shape)
    done = _mask(terminated, shape, name="terminated")
    cutoff = _mask(truncated, shape, name="truncated")
    rewards = _flat(rewards, shape, "rewards")
    values = _flat(values, shape, "values")
    future = _flat(next_values, shape, "next_values")
    deltas = [r + (gamma * future[i] if gamma and not done[i] else 0.0) - values[i]
              for i, r in enumerate(rewards)]
    advantages = _scan(deltas, shape[-1], gamma * lam, valid, done, cutoff)
    targets = [a + values[i] if valid[i] else 0.0 for i, a in enumerate(advantages)]
    return Tensor(advantages, shape=shape, **placement), Tensor(targets, shape=shape, **placement)


def _normalize(data, mask, epsilon: float, *, grouped: bool) -> Tensor:
    if not isfinite(epsilon) or epsilon <= 0: raise ValueError("epsilon 必须是有限正数")
    shape = _shape(data)
    if grouped and not shape: raise ValueError("组内优势至少需要一个分组轴")
    placement = _placement(data, mask)
    valid = _mask(mask, shape)
    values = _flat(data, shape, "advantages")
    width = shape[-1] if grouped else prod(shape)
    result = [0.0] * len(values)
    for start in range(0, len(values), width):
        indices = [i for i in range(start, start + width) if valid[i]]
        if not indices: continue
        if any(not isfinite(values[i]) for i in indices): raise ValueError("有效样本必须为有限值")
        if all(values[i] == values[indices[0]] for i in indices): continue
        count = len(indices)
        mean = fsum(values[i] / count for i in indices)
        centered = [values[i] - mean for i in indices]
        std = hypot(*centered) / sqrt(count)
        for i, value in zip(indices, centered, strict=True):
            result[i] = value / (std + epsilon)
    return Tensor(result, shape=shape, **placement)


def group_advantage(rewards: Data | Tensor, epsilon: float = 1e-8, *, mask=None) -> Tensor:
    """末轴每组独立使用总体标准差（除以有效个数）。填充位置和零方差组返回零。"""
    return _normalize(rewards, mask, epsilon, grouped=True)


def normalize_advantages(advantages: Data | Tensor, epsilon: float = 1e-8, *, mask=None) -> Tensor:
    """对全部有效优势使用总体标准差做标准化，保持形状且不记录梯度。"""
    return _normalize(advantages, mask, epsilon, grouped=False)
