import numpy as np
from utils.segment_tree import SumSegmentTree, MinSegmentTree

def _next_power_of_two(x: int) -> int:
    x = int(x)
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()

class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int,
        obs_shape,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 1e-6,
        eps: float = 1e-6,
    ):
        self.mem_size = int(capacity)
        self.mem_cntr = 0

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.beta_increment = float(beta_increment)
        self.eps = float(eps)

        self.state_memory = np.zeros((self.mem_size, *obs_shape), dtype=np.float32)
        self.new_state_memory = np.zeros((self.mem_size, *obs_shape), dtype=np.float32)
        self.action_memory = np.zeros(self.mem_size, dtype=np.int64)
        self.reward_memory = np.zeros(self.mem_size, dtype=np.float32)
        self.terminal_memory = np.zeros(self.mem_size, dtype=np.bool_)

        self.tree_capacity = _next_power_of_two(self.mem_size)
        self.sum_tree = SumSegmentTree(self.tree_capacity)
        self.min_tree = MinSegmentTree(self.tree_capacity)

        self.max_priority = 1.0

    def __len__(self):
        return min(self.mem_cntr, self.mem_size)

    def store_transition(self, state, action, reward, state_, done):
        idx = self.mem_cntr % self.mem_size

        self.state_memory[idx] = state
        self.new_state_memory[idx] = state_
        self.action_memory[idx] = int(action)
        self.reward_memory[idx] = float(reward)
        self.terminal_memory[idx] = bool(done)

        prio = (self.max_priority + self.eps) ** self.alpha
        self.sum_tree[idx] = prio
        self.min_tree[idx] = prio

        self.mem_cntr += 1

    def _sample_proportional(self, batch_size: int):
        idxs = np.empty(batch_size, dtype=np.int64)
        total = self.sum_tree.sum(0, self.tree_capacity)
        size = len(self)
        if size == 0 or total <= 0.0:
            return np.random.choice(size, batch_size, replace=False)

        segment = total / batch_size
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)
            idx = self.sum_tree.find_prefixsum_idx(s)
            if idx >= size:
                idx = np.random.randint(0, size)
            idxs[i] = idx
        return idxs

    def sample_buffer(self, batch_size: int):
        size = len(self)
        if batch_size > size:
            batch_size = size
        if batch_size <= 0:
            raise ValueError("Cannot sample from an empty buffer.")

        idxs = self._sample_proportional(batch_size)

        states = self.state_memory[idxs]
        actions = self.action_memory[idxs]
        rewards = self.reward_memory[idxs]
        states_ = self.new_state_memory[idxs]
        dones = self.terminal_memory[idxs]

        total = self.sum_tree.sum(0, self.tree_capacity)
        min_prio = self.min_tree.min(0, self.tree_capacity)
        if not np.isfinite(min_prio) or min_prio <= 0.0:
            min_prio = (self.max_priority + self.eps) ** self.alpha

        min_prob = min_prio / (total + 1e-12)
        max_weight = (size * min_prob) ** (-self.beta)
        if not np.isfinite(max_weight) or max_weight <= 0.0:
            max_weight = 1.0

        prios = np.array([self.sum_tree[int(i)] for i in idxs], dtype=np.float32)
        probs = prios / (total + 1e-12)

        weights = (size * probs) ** (-self.beta)
        weights = weights / (max_weight + 1e-12)
        weights = weights.astype(np.float32)

        self.beta = min(1.0, self.beta + self.beta_increment)

        return states, actions, rewards, states_, dones, idxs, weights

    def update_priorities(self, indices, priorities):
        indices = np.asarray(indices, dtype=np.int64)
        priorities = np.asarray(priorities, dtype=np.float32)
        for idx, p in zip(indices, priorities):
            p = float(abs(p) + self.eps)
            self.max_priority = max(self.max_priority, p)
            prio = p ** self.alpha
            self.sum_tree[int(idx)] = prio
            self.min_tree[int(idx)] = prio