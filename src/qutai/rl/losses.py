"""策略、价值和动作价值损失。当前预测参与反向，采样时记录的数据作为常量。"""

from math import isfinite, log1p

from ..backends.device import get_backend
from ..core.shape import broadcast_shape
from ..core.tensor import Tensor, _as_tensor, gather_last, relu
from ..core.types import Data, IntegerData
from ..nn.losses import Huber, MSE
from .returns import _binary_mask


def _fixed(data: Data | Tensor, like: Tensor, *, broadcast: bool = False) -> Tensor:
    value = _as_tensor(data, like).detach()
    if value.shape != like.shape and not (broadcast and broadcast_shape(value.shape, like.shape) == like.shape):
        raise ValueError(f"目标形状 {value.shape} 与当前预测形状 {like.shape} 不匹配")
    return value


def _excluded(like: Tensor, mask: Data | Tensor | None, completion_mask: Data | Tensor | None = None) -> Tensor | None:
    if not like.size:
        raise ValueError("损失至少需要一个有效样本")
    valid = None
    for flags in (mask, completion_mask):
        if flags is None:
            continue
        flags = _binary_mask(flags, like)
        valid = flags if valid is None else valid * flags
    if valid is None:
        return None
    if not valid.sum().item():
        raise ValueError("损失至少需要一个有效样本")
    return 1 - valid


def _zero_padding(data: Tensor, excluded: Tensor | None) -> Tensor:
    return data if excluded is None else data.masked_fill(excluded, 0.0)


def _reduce(loss: Tensor, excluded: Tensor | None, reduction: str) -> Tensor:
    loss = _zero_padding(loss, excluded)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean() if excluded is None else loss.sum() / (1 - excluded).sum()
    raise ValueError("reduction 必须是 mean、sum 或 none")


def reinforce_loss(log_probs: Tensor, returns: Data | Tensor, *, baseline: Data | Tensor | None = None,
                   weights: Data | Tensor | None = None, mask: Data | Tensor | None = None,
                   reduction: str = "mean") -> Tensor:
    """使用回报或优势加权的负对数概率。weights 可传入逐步折扣 gamma ** t。"""
    excluded = _excluded(log_probs, mask)
    weight = _fixed(returns, log_probs, broadcast=True)
    if baseline is not None:
        weight = weight - _fixed(baseline, log_probs, broadcast=True)
    if weights is not None:
        weight = weight * _fixed(weights, log_probs, broadcast=True)
    return _reduce(-_zero_padding(log_probs, excluded) * weight, excluded, reduction)


def dqn_loss(q_values: Tensor, actions: IntegerData | Tensor, targets: Data | Tensor, *,
             loss: str = "huber", delta: float = 1.0) -> Tensor:
    """DQN 与 Double DQN 共用。只更新实际动作对应的 Q 值。"""
    prediction = gather_last(q_values, actions)
    target = _fixed(targets, prediction)
    if loss == "huber":
        return Huber(delta)(prediction, target)
    if loss == "mse":
        return MSE()(prediction, target)
    raise ValueError("loss 必须是 huber 或 mse")


def value_loss(values: Tensor, returns: Data | Tensor, *, mask: Data | Tensor | None = None,
               reduction: str = "mean") -> Tensor:
    """预测状态价值与固定回报目标之间的平方误差。"""
    excluded = _excluded(values, mask)
    target = _fixed(returns, values)
    error = _zero_padding(values - target, excluded)
    return _reduce(error.square(), excluded, reduction)


def _exp_limit(data: Tensor) -> float:
    # 为后续乘法和求和留出余量，避免极端概率比使 exp 溢出。
    return 700.0 if data.dtype == "float64" else 80.0


def _clipped_loss(log_probs: Tensor, old_log_probs: Data | Tensor, advantages: Tensor,
                  clip_eps: float, excluded: Tensor | None) -> Tensor:
    if not isfinite(clip_eps) or not 0 <= clip_eps < 1:
        raise ValueError("clip_eps 必须在 [0, 1) 内")
    old = _fixed(old_log_probs, log_probs)
    difference = log_probs - _zero_padding(old, excluded)
    if not get_backend(difference.storage).all_valid(difference.storage, "logits"):
        raise ValueError("有效动作的对数概率比不能为 NaN 或正无穷，请检查旧策略概率")
    # 正优势只截上界，负优势只截下界。在取指数前截断，避免先计算可能溢出的概率比。
    positive_ratio = difference.clip(maximum=log1p(clip_eps)).exp()
    negative_ratio = difference.clip(log1p(-clip_eps), _exp_limit(difference)).exp()
    return relu(-advantages) * negative_ratio - relu(advantages) * positive_ratio


def ppo_loss(log_probs: Tensor, old_log_probs: Data | Tensor, advantages: Data | Tensor, *,
             clip_eps: float = 0.2, mask: Data | Tensor | None = None, reduction: str = "mean") -> Tensor:
    """PPO-Clip 策略损失。独立连续动作各维的 log_prob 须先沿动作轴求和。"""
    excluded = _excluded(log_probs, mask)
    advantages = _fixed(advantages, log_probs, broadcast=True)
    loss = _clipped_loss(_zero_padding(log_probs, excluded), old_log_probs, advantages, clip_eps, excluded)
    return _reduce(loss, excluded, reduction)


def _sampled_kl(u: Tensor) -> Tensor:
    # 在零点附近用泰勒展开，避免 exp(u) - 1 - u 的相消误差和负估计值。
    values = u.detach()
    small = u.masked_fill(values - values.clip(-0.01, 0.01), 0.0)
    large = u - small
    return large.exp() - 1 - large + small.square() * (0.5 + small * (1 / 6 + small / 24))


def grpo_loss(log_probs: Tensor, old_log_probs: Data | Tensor, advantages: Data | Tensor, *,
              ref_log_probs: Data | Tensor | None = None, mask: Data | Tensor | None = None,
              completion_mask: Data | Tensor | None = None, clip_eps: float = 0.2,
              beta: float = 0.0, reduction: str = "token") -> Tensor:
    """末轴为 token。mask 和 completion_mask 取交集，KL 惩罚使用采样 token 的估计量。

    token 对所有有效位置平均，sequence 先在各序列内部平均，再对非空序列等权平均。
    """
    if not log_probs.ndim or reduction not in ("token", "sequence"):
        raise ValueError("GRPO 需要 token 轴，reduction 必须是 token 或 sequence")
    if not isfinite(beta) or beta < 0 or (beta > 0 and ref_log_probs is None):
        raise ValueError("beta 必须为有限非负数，启用 KL 惩罚时必须提供 ref_log_probs")
    excluded = _excluded(log_probs, mask, completion_mask)
    current = _zero_padding(log_probs, excluded)
    advantages = _as_tensor(advantages, log_probs).detach()
    if advantages.shape == log_probs.shape[:-1]:
        advantages = advantages.reshape((*advantages.shape, 1))
    elif advantages.shape not in (log_probs.shape, (*log_probs.shape[:-1], 1)):
        raise ValueError("GRPO 优势的形状应与序列或 token 对应")
    loss = _clipped_loss(current, old_log_probs, advantages, clip_eps, excluded)
    if beta:
        reference = _fixed(ref_log_probs, log_probs)
        u = _zero_padding(reference, excluded) - current
        if not get_backend(u.storage).all_valid(u.storage, "finite"):
            raise ValueError("启用 KL 惩罚时，有效位置的当前和参考对数概率必须为有限数")
        loss = loss + beta * _sampled_kl(u.clip(maximum=_exp_limit(current)))
    if reduction == "sequence" and excluded is not None:
        counts = (1 - excluded).sum(axis=-1)
        means = _zero_padding(loss, excluded).sum(axis=-1) / counts.clip(minimum=1)
        return means.sum() / counts.clip(maximum=1).sum()
    return _reduce(loss, excluded, "mean")
