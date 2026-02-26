import numpy as np

class ReplayBuffer():
    def __init__(self, max_size, input_shape, action_shape):
        self.max_size = max_size
        self.size = 0
        self.state_memory = np.zeros((self.max_size, *input_shape))
        self.next_state_memory = np.zeros((self.max_size, *input_shape))
        self.action_memory = np.zeros((self.max_size, *action_shape))
        self.reward_memory = np.zeros((self.max_size,))
        self.done_memory = np.zeros(self.max_size, dtype=np.float32)
        self.source_memory = np.zeros(self.max_size, dtype=np.float32)

    def add_transition(self, state, action, reward, next_state, done, source=1):
        index = self.size % self.max_size
        self.state_memory[index] = state
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        # self.reward_memory[index] = float(np.squeeze(reward))
        self.next_state_memory[index] = next_state
        self.done_memory[index] = float(done)
        self.source_memory[index] = source

        self.size += 1

    def sample_transitions(self, batch_size):
        current_size = min(self.max_size, self.size)

        batch = np.random.choice(current_size, batch_size)

        states = self.state_memory[batch]
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch]
        next_states = self.next_state_memory[batch]
        dones = self.done_memory[batch]
        sources = self.source_memory[batch]

        return states, actions, rewards, next_states, dones, sources

