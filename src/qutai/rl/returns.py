from math import isfinite, prod

from ..backends.device import get_backend
from ..core.shape import flatten, infer_shape
from ..core.tensor import Tensor, _as_tensor, gather_last
from ..core.types import Data, Shape


def _placement(*inputs) -> dict:
    tensors = [x for x in inputs if isinstance(x, Tensor)]
    if not tensors: return {}
    get_backend(*(x.storage for x in tensors))
    return {"device": tensors[0].device, "dtype": tensors[0].dtype}


def _shape(data: Data | Tensor) -> Shape:
    return data.shape if isinstance(data, Tensor) else infer_shape(data)


def _flat(data, shape: Shape, name: str) -> list[float]:
    if _shape(data) != shape: raise ValueError(f"{name} 的形状应为 {shape}")
    return data.storage.tolist() if isinstance(data, Tensor) else flatten(data)


def _binary_mask(data: Data | Tensor, like: Tensor) -> Tensor:
    """在目标设备上校验将参与张量运算的逐项标记。"""
    flags = _as_tensor(data, like).detach()
    if flags.shape != like.shape: raise ValueError(f"掩码形状应为 {like.shape}")
    if not get_backend(flags.storage).all_valid(flags.storage, "binary"):
        raise ValueError("掩码只能包含 0 或 1")
    return flags


def _mask(mask, shape: Shape, *, name: str = "mask") -> list[float]:
    boundary = name in ("terminated", "truncated")
    if mask is None:
        values = [0.0 if boundary else 1.0] * prod(shape)
    else:
        values = _flat(mask, shape, name)
        if any(x not in (0, 1) for x in values): raise ValueError(f"{name} 只能包含 0 或 1")
    if not boundary and not any(values): raise ValueError(f"{name} 至少需要一个有效样本")
    return values


def _decay(value: float, name: str) -> None:
    if not isfinite(value) or not 0 <= value <= 1: raise ValueError(f"{name} 必须在 [0, 1] 内")


def _scan(terms, width, decay, valid, terminated, truncated, bootstrap=None, next_values=None):
    """在最后一轴逆序递推。整批读取脱离计算图的轨迹，避免逐个时间步同步设备。"""
    result = [0.0] * len(terms)
    for start in range(0, len(terms), width):
        end = start + width
        for i in range(end - 1, start - 1, -1):
            if not valid[i]: continue
            future = 0.0
            if not terminated[i] and decay:
                if not truncated[i] and i + 1 < end and valid[i + 1]:
                    future = result[i + 1]
                elif next_values is not None:
                    future = next_values[i]
                elif bootstrap is not None:
                    future = bootstrap[start // width]
            result[i] = terms[i] + decay * future
    return result


def discounted_returns(rewards: Data | Tensor, gamma: float = 0.99, *, terminated=None,
                       truncated=None, bootstrap=0.0, next_values=None, mask=None) -> Tensor:
    """沿最后一轴计算折扣回报。mask=0 的填充位置返回零并切断递推。

    自然终止不自举。截断及每段末尾使用 bootstrap（标量或每条轨迹一个值）。
    如果同一行有多次截断，传入与 rewards 同形的 next_values，优先使用
    各段最后一个动作之后、环境重置之前的状态价值。
    """
    _decay(gamma, "gamma")
    shape = _shape(rewards)
    if not shape: raise ValueError("回报至少需要一个时间轴")
    placement = _placement(rewards, bootstrap, next_values, terminated, truncated, mask)
    valid = _mask(mask, shape)
    done = _mask(terminated, shape, name="terminated")
    cutoff = _mask(truncated, shape, name="truncated")
    future = None if next_values is None else _flat(next_values, shape, "next_values")
    initial = None
    if future is None:
        if _shape(bootstrap) == ():
            initial = _flat(bootstrap, (), "bootstrap") * prod(shape[:-1])
        else:
            initial = _flat(bootstrap, shape[:-1], "bootstrap")
    result = _scan(_flat(rewards, shape, "rewards"), shape[-1], gamma, valid, done, cutoff, initial, future)
    return Tensor(result, shape=shape, **placement)


def dqn_target(rewards: Data | Tensor, next_target_q: Data | Tensor, terminated=None, *, gamma: float = 0.99,
               next_online_q: Data | Tensor | None = None, double: bool = False, truncated=None) -> Tensor:
    """Q 的最后一轴为动作。DDQN 用在线网络选动作，两种算法都用目标网络估值。

    仅自然终止屏蔽未来价值。截断时 Q 应来自重置前的最终状态。
    """
    _decay(gamma, "gamma")
    like = rewards if isinstance(rewards, Tensor) else None
    if double and isinstance(next_online_q, Tensor): like = next_online_q
    target = _as_tensor(next_target_q, like).detach()
    if not target.size or not target.ndim: raise ValueError("Q 值需要非空的动作轴")
    shape = target.shape[:-1]
    reward = _as_tensor(rewards, target).detach()
    if reward.shape != shape: raise ValueError("奖励形状应为 Q 值去掉动作轴后的形状")
    selector = target
    if double:
        if next_online_q is None: raise ValueError("Double DQN 需要 next_online_q")
        selector = _as_tensor(next_online_q, target).detach()
        if selector.shape != target.shape: raise ValueError("在线和目标网络的 Q 值形状必须相同")
    if terminated is not None: terminated = _binary_mask(terminated, reward)
    if truncated is not None: _binary_mask(truncated, reward)
    if not gamma: return reward
    best = gather_last(target, selector.argmax(axis=-1))
    if terminated is not None: best = best.masked_fill(terminated, 0.0)
    return reward + gamma * best
