from copy import deepcopy
from random import Random

from ..core.tensor import Tensor, stack


def _snapshot(value):
    if isinstance(value, Tensor): return Tensor(value.storage.copy(), shape=value.shape)
    if isinstance(value, list): return [_snapshot(v) for v in value]
    if isinstance(value, tuple): return tuple(_snapshot(v) for v in value)
    if isinstance(value, dict): return {key: _snapshot(v) for key, v in value.items()}
    return deepcopy(value)


def _flag(value) -> bool:
    if isinstance(value, Tensor): value = value.item()
    if value not in (0, 1): raise ValueError("轨迹边界必须为布尔值或 0、1")
    return bool(value)


def _batch(names, rows) -> dict:
    if not rows: raise ValueError("读取批次至少需要一条记录")
    result = {}
    for name, data in zip(names, zip(*rows, strict=True), strict=True):
        if all(isinstance(x, Tensor) for x in data):
            result[name] = stack(data)
        else:
            result[name] = [_snapshot(x) for x in data]
    return result


class ReplayBuffer:
    """固定容量的经验回放。sample 无放回采样，batch 按加入顺序读取。"""
    _fields = ("states", "actions", "rewards", "next_states", "terminated", "truncated")

    def __init__(self, capacity: int, *, seed: int | None = None) -> None:
        if type(capacity) is not int or capacity <= 0: raise ValueError("容量必须是正整数")
        self.capacity = capacity
        self._random = Random(seed)
        self._rows = []
        self._cursor = 0

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, state, action, reward, next_state, terminated, truncated=False) -> None:
        row = _snapshot((state, action, reward, next_state, _flag(terminated), _flag(truncated)))
        if len(self) < self.capacity:
            self._rows.append(row)
        else:
            self._rows[self._cursor] = row
        self._cursor = (self._cursor + 1) % self.capacity

    def sample(self, batch_size: int) -> dict:
        if type(batch_size) is not int or not 0 < batch_size <= len(self):
            raise ValueError("批次大小必须为正整数且不能超过已有记录数")
        return _batch(self._fields, self._random.sample(self._rows, batch_size))

    def batch(self) -> dict:
        return _batch(self._fields, self._rows[self._cursor:] + self._rows[:self._cursor])

    def clear(self) -> None:
        self._rows.clear()
        self._cursor = 0


class RolloutBuffer:
    """按时间保存多段轨迹。Tensor 字段以脱离计算图的副本存储，批量读取时沿首轴堆叠。"""
    _fields = ("states", "actions", "rewards", "terminated", "truncated", "old_log_probs", "values")

    def __init__(self) -> None:
        self._rows = []

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, state, action, reward, terminated=False, truncated=False,
            old_log_prob=None, value=None) -> None:
        self._rows.append(_snapshot((state, action, reward, _flag(terminated), _flag(truncated),
                                     old_log_prob, value)))

    def batch(self) -> dict:
        return _batch(self._fields, self._rows)

    def trajectories(self) -> list[dict]:
        """遇到终止或截断时切分，也返回最后尚未结束的一段。"""
        result, start = [], 0
        for end, row in enumerate(self._rows, 1):
            if row[3] or row[4] or end == len(self):
                result.append(_batch(self._fields, self._rows[start:end]))
                start = end
        return result

    def clear(self) -> None:
        self._rows.clear()
