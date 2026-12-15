# 概率分布与强化学习 API

`Categorical` 和 `Normal` 属于 Core。它们可以单独使用，也可以把动作的对数概率和熵传给策略损失。`qutai.rl` 接收已计算的 Tensor，网络、环境交互、奖励和更新时机由调用方决定。

## 概率分布

```python
from qutai import Categorical, Normal, Tensor

scores = Tensor([[2, 0, -1], [-1, 1, 2]], requires_grad=True)
policy = Categorical(logits=scores)
actions = policy.sample(seed=7)
log_probs = policy.log_prob(actions)   # [2]
entropy = policy.entropy()             # [2]

mu = Tensor([[0, 1], [1, 0]], requires_grad=True)
gaussian = Normal(mean=mu, std=[0.5, 1.0])
samples = gaussian.sample(seed=7)
joint = gaussian.log_prob(samples).sum(axis=-1)  # 两个独立动作分量的联合对数密度
joint_entropy = gaussian.entropy().sum(axis=-1)
```

- `Categorical(logits=...)`、`Categorical(probs=...)` 和 `Categorical(probabilities=...)` 三选一。输入形状为 `[..., K]`，最后一轴为类别。每行 logits 允许负无穷，至少含一个有限值。权重必须有限且非负，每行至少有一项为正。分布的 `.logits` 是归一化后的对数概率，`.probs` 是概率。零概率类别的对数概率为负无穷，对熵的贡献为零。
- 离散采样对每行返回一个 Python 整数，批量结果为嵌套列表。`log_prob` 接受形状为 `[...]` 的整数编号或整数值 Tensor，编号从 0 到 `K - 1`。`entropy()` 沿类别轴归约。
- `Normal(mean, std)` 要求均值有限，标准差有限且大于零。参数按 Tensor 广播，`sample`、`log_prob` 和 `entropy` 保留各分量。用于独立连续动作时，先将各维对数密度相加再计算概率比。这里只支持无界正态分布，裁剪或变换动作后应按实际执行动作的分布重新计算概率。
- 两种分布的 `.batch_shape` 表示批次形状。`sample(seed=...)` 每次使用局部随机状态，不记录梯度。同一分布传入相同种子将得到相同结果。`log_prob()` 和 `entropy()` 支持反向传播。
- `from qutai import log_softmax, gather_last` 可直接使用稳定的 `log_softmax(x, axis=-1)` 和按行取值的 `gather_last(x, indices)`。Tensor 还提供 `.log_softmax()`、`.clip(minimum=None, maximum=None)`、`.masked_fill(mask, value)` 和 `.detach()`。掩码填充会替换非零位置。`detach()` 共享存储，需要独立快照时用 `.detach().to(copy=True)`。

## 经验与轨迹

`from qutai import rl` 后可用以下两个缓冲区。它们都支持 `len(buffer)`、`batch()` 和 `clear()`。批量读取返回按字段组织的字典，同一列为 Tensor 时沿首轴堆叠，其他列为列表。加入时会复制数据，Tensor 快照不保留计算图。

| 对象 | 加入一条记录 | 读取 |
| --- | --- | --- |
| `rl.ReplayBuffer(capacity, seed=None)` | `add(state, action, reward, next_state, terminated, truncated=False)` | 满容量后覆盖最旧记录。`sample(batch_size)` 使用实例自己的随机状态无放回采样，`batch()` 按时间排列 |
| `rl.RolloutBuffer()` | `add(state, action, reward, terminated=False, truncated=False, old_log_prob=None, value=None)` | `trajectories()` 按终止或截断切分，保留末尾未完成的一段 |

共有列为 `states`、`actions`、`rewards`、`terminated`、`truncated`。回放数据另含 `next_states`，轨迹数据另含 `old_log_probs` 和 `values`。

## 回报、优势与价值目标

时间放在最后一轴，单条轨迹用 `[T]`，并行环境可用 `[B, T]`。不同长度的轨迹先补齐，用同形的二值 `mask` 标出有效位置。填充位置返回零并切断递推。自然终止 `terminated` 关闭自举，时间截断 `truncated` 保留重置前最终状态的估值，两者都阻止递推跨到下一局。

| 函数 | 约定 |
| --- | --- |
| `rl.discounted_returns(rewards, gamma=0.99, *, terminated=None, truncated=None, bootstrap=0.0, next_values=None, mask=None)` | 每段未自然终止的末尾使用标量或每行一个的 `bootstrap`。给定同形的 `next_values` 时，优先使用每段最后一步对应的下一状态价值 |
| `rl.gae(rewards, values, next_values, terminated=None, truncated=None, *, gamma=0.99, lam=0.95, mask=None)` | 所有逐步输入同形。返回 `(advantages, value_targets)`，有效位置的价值目标为优势加当前价值 |
| `rl.normalize_advantages(advantages, epsilon=1e-8, *, mask=None)` | 在全体有效位置标准化 |
| `rl.group_advantage(rewards, epsilon=1e-8, *, mask=None)` | 在最后一轴独立标准化每组奖励，形状可为 `[B, G]`。组大小不等时用掩码补齐 |

标准化使用总体标准差，分母为 `std + epsilon`。零方差组、单样本组和局部空组返回零。全批没有有效样本时抛出 `ValueError`。回报、优势和目标均与计算图隔离。

## 损失与参数更新

```python
from qutai import Categorical, nn, rl

actor = nn.Model([nn.Linear(2, 2, seed=5)])
optimizer = nn.AdamW(actor, learning_rate=0.001)
policy = Categorical(logits=actor([[0, 1], [1, 0]]))
log_probs = policy.log_prob([0, 1])
old_log_probs = [-0.7, -0.6]  # 采样时保存的动作对数概率
loss = rl.ppo_loss(log_probs, old_log_probs, [1, -1]) - 0.01 * policy.entropy().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

策略损失只更新当前策略，价值损失只更新当前预测。旧策略、参考策略、回报、优势、基线、权重和 TD 目标均视为常量。所有 RL 损失中的 `mask` 使用与预测同形的 0/1 标记，1 表示有效。全批无有效样本时抛出 `ValueError`。

- **REINFORCE** 用 `rl.reinforce_loss(log_probs, returns, *, baseline=None, weights=None, mask=None, reduction="mean")`。可直接传优势作为 `returns`，或传回报并扣除基线。严格的初始状态折扣目标可给 `weights` 传入每段从零开始的 `gamma ** t`。
- **DQN 与 Double DQN** 共用 `rl.dqn_target(rewards, next_target_q, terminated=None, *, gamma=0.99, next_online_q=None, double=False, truncated=None)`。Q 值形状为 `[..., A]`，奖励和边界形状为 `[...]`。默认由目标网络选动作，设置 `double=True` 时由 `next_online_q` 选动作，两者都用目标网络估值。截断时传入重置前最终状态的 Q 值。`rl.dqn_loss(q_values, actions, targets, *, loss="huber", delta=1.0)` 仅选取执行动作的 Q 值，调用 `nn.Huber(delta)` 或在 `loss="mse"` 时调用 `nn.MSE()`，返回平均损失。
- **PPO** 用 `rl.ppo_loss(log_probs, old_log_probs, advantages, *, clip_eps=0.2, mask=None, reduction="mean")`。可加上 `rl.value_loss(values, returns, *, mask=None, reduction="mean")` 的加权均方误差，再减去加权策略熵。对于 REINFORCE、PPO 和价值损失，`reduction` 可选有效项均值 `"mean"`、总和 `"sum"` 或保留形状的 `"none"`。
- **GRPO** 用 `rl.grpo_loss(log_probs, old_log_probs, advantages, *, ref_log_probs=None, mask=None, completion_mask=None, clip_eps=0.2, beta=0.0, reduction="token")`。当前策略与旧策略使用同一批已采样 token，按位置对齐。给定语言模型输出 `[..., T, V]` 和已对齐的下一 token 编号 `[..., T]`，可用 `Categorical(logits=logits).log_prob(token_ids)` 得到逐 token 对数概率。所有编号都应在词表内，填充位置可先换成合法编号再用掩码排除。

### GRPO 的分组与归约

对数概率形状可为 `[B, G, T]`。优势可用 `rl.group_advantage(rewards)` 生成的 `[B, G]`，也可用 `[B, G, 1]` 或逐 token 优势。两个掩码都与对数概率同形，取交集后只对未填充的回答部分计分。`"token"` 对所有有效 token 求平均，`"sequence"` 先在每条回答内求平均，再对非空回答等权平均。

PPO 与 GRPO 共用裁剪目标。已采样动作在旧策略下的概率应大于零。当前概率可以为零，此时概率比为零。若有效位置出现未定义的概率比，损失会抛出 `ValueError`。参考策略只在 `beta > 0` 时用于 KL 惩罚，此时必须传 `ref_log_probs`，且当前和参考策略在有效位置的对数概率都必须有限。令 `u = ref_log_probs - log_probs`，惩罚使用采样 token 的估计量 `exp(u) - u - 1`，没有对整个词表求和。两种策略损失按优势的符号在对数空间裁剪，要求 `0 <= clip_eps < 1`。为防止指数溢出，指数输入上限为 float64 的 700 和其他精度的 80。

## 设备与数据移动

参与同一数学运算的 Tensor 使用相同的设备与精度。Python 数值和列表随对应 Tensor 放置。分布和策略损失使用 Qutai 的自动微分与设备运算。离散采样使用主机上的局部随机数生成器，正态噪声沿用生成模块的高斯采样顺序。索引遵循 Qutai 的整数编号约定。回报、GAE 和优势标准化会批量读取无需梯度的轨迹，在主机递推或统计后把结果放回输入设备。
