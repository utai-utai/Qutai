from collections.abc import Sequence
from math import inf, log, pi, prod
from random import Random

from ..backends.device import get_backend
from .context import set_recording
from .shape import broadcast_shape, unflatten
from .tensor import Tensor, _as_tensor, _pair, gather_last, log_softmax
from .types import Data, Indices, IntegerData, Shape


def _categorical_samples(weights: Sequence[float], random: Random, count: int = 1) -> list[int]:
    """按原有顺序抽取类别编号，复用调用者的随机序列。"""
    return random.choices(range(len(weights)), weights=weights, k=count)


def _standard_normal(shape: Shape, random: Random, like: Tensor | None = None) -> Tensor:
    """使用调用者的局部随机状态，返回不记录梯度的高斯噪声。"""
    return Tensor([random.gauss(0.0, 1.0) for _ in range(prod(shape))], shape=shape,
                  device=None if like is None else like.device, dtype=None if like is None else like.dtype)


def _zero_mask(tensor: Tensor) -> Tensor:
    return Tensor(get_backend(tensor.storage).zero_mask(tensor.storage), shape=tensor.shape)


def _log_weights(weights: Tensor) -> Tensor:
    backend = get_backend(weights.storage)
    if not backend.all_valid(weights.storage, "nonnegative"):
        raise ValueError("类别权重必须是有限的非负数")
    total = weights.sum(axis=-1, keepdims=True)
    if backend.all_valid(total.storage, "positive"):
        log_total = total.log()
    else:
        # 有限权重的和可能溢出。仅在此时按行缩放，零权重仍参与分母的梯度计算。
        peak = gather_last(weights.detach(), weights.argmax(axis=-1)).reshape(total.shape)
        if not backend.all_valid(peak.storage, "positive"):
            raise ValueError("每组类别权重至少要有一个正数")
        log_total = (weights / peak).sum(axis=-1, keepdims=True).log() + peak.log()
    zeros = _zero_mask(weights)
    return (weights.masked_fill(zeros, 1).log() - log_total).masked_fill(zeros, -inf)


class Categorical:
    """末轴表示类别，其余轴表示批次。输入 logits 或非负权重，逐组归一化。"""

    def __init__(self, *, logits: Data | Tensor | None = None, probs: Data | Tensor | None = None,
                 probabilities: Data | Tensor | None = None) -> None:
        if sum(value is not None for value in (logits, probs, probabilities)) != 1:
            raise ValueError("请只提供 logits、probs 或 probabilities 中的一项")
        if probabilities is not None: probs = probabilities
        values = _as_tensor(logits if logits is not None else probs)
        if not values.shape or not values.shape[-1]:
            raise ValueError("最后一轴至少需要一个类别")
        self.batch_shape = values.shape[:-1]
        if logits is None:
            self.logits = _log_weights(values)
        else:
            self.logits = log_softmax(values)
            if not get_backend(values.storage).all_valid(self.logits.storage, "logits"):
                raise ValueError("各组 logits 仅允许有限值或负无穷，并且至少需要一个有限值")

    @property
    def probs(self) -> Tensor:
        """归一化概率，形状与输入相同。"""
        return self.logits.exp()

    def sample(self, *, seed: int | None = None) -> Indices:
        """为每组独立抽取一个 Python 整数编号，返回形状与批次一致。"""
        random = Random(seed)
        width = self.logits.shape[-1]
        with set_recording(False):
            weights = self.probs.storage.tolist()
        indices = [_categorical_samples(weights[i:i + width], random)[0] for i in range(0, len(weights), width)]
        return unflatten(indices, self.batch_shape)

    def log_prob(self, action: IntegerData | Tensor) -> Tensor:
        """按每组的类别编号取对数概率，零概率对应负无穷。"""
        return gather_last(self.logits, action)

    def entropy(self) -> Tensor:
        """沿类别轴计算熵，零概率项贡献为零。"""
        probabilities = self.probs
        logs = self.logits.masked_fill(_zero_mask(probabilities), 0)
        return -(probabilities * logs).sum(axis=-1)


class Normal:
    """可广播的独立正态分量，多维动作的联合对数概率按动作轴求和。"""

    def __init__(self, mean: Data | Tensor, std: Data | Tensor) -> None:
        self.mean, self.std = _pair(mean, std)
        self.batch_shape = broadcast_shape(self.mean.shape, self.std.shape)
        backend = get_backend(self.mean.storage)
        if not backend.all_valid(self.mean.storage, "finite"):
            raise ValueError("均值必须为有限数")
        if not backend.all_valid(self.std.storage, "positive"):
            raise ValueError("标准差必须为有限正数")

    def sample(self, *, seed: int | None = None) -> Tensor:
        """按广播后的形状独立采样，不记录计算图。"""
        with set_recording(False):
            noise = _standard_normal(self.batch_shape, Random(seed), self.mean)
            return self.mean + self.std * noise

    def log_prob(self, value: Data | Tensor) -> Tensor:
        """计算各个分量的对数概率密度。"""
        z = (_as_tensor(value, self.mean) - self.mean) / self.std
        return -0.5 * z.square() - self.std.log() - 0.5 * log(2 * pi)

    def entropy(self) -> Tensor:
        """微分熵与均值无关，保留广播后的形状及均值的零梯度。"""
        return self.std.log() + 0.5 * (1 + log(2 * pi)) + self.mean * 0
