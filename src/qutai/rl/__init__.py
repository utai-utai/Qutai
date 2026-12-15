"""可组合的回报、优势、策略损失和经验缓冲区。"""

from .buffers import ReplayBuffer, RolloutBuffer
from .returns import discounted_returns, dqn_target
from .advantages import gae, group_advantage, normalize_advantages
from .losses import reinforce_loss, dqn_loss, ppo_loss, value_loss, grpo_loss
