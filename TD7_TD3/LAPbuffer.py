import numpy as np
import torch

class LAPBuffer():
    def __init__(self, max_size, input_shape, action_shape, 
                normalize_actions=True, max_action=1, source=1): # 0: offline | 1: online
        self.max_size = max_size
        self.size = 0
        self.state_memory = np.zeros((self.max_size, *input_shape))
        self.next_state_memory = np.zeros((self.max_size, *input_shape))
        self.action_memory = np.zeros((self.max_size, *action_shape))
        self.reward_memory = np.zeros((self.max_size,))
        self.done_memory = np.zeros(self.max_size, dtype=np.float32)
        self.source_memory = np.zeros(self.max_size, dtype=np.float32)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.priority_memory = torch.zeros(self.max_size, device = self.device)
        self.max_priority = 1
        self.normalize_actions = max_action if normalize_actions else 1

    def add_transition(self, state, action, reward, next_state, done, source=1):
        index = self.size % self.max_size
        self.state_memory[index] = state
        self.action_memory[index] = action/self.normalize_actions
        self.reward_memory[index] = reward
        # self.reward_memory[index] = float(np.squeeze(reward))
        self.next_state_memory[index] = next_state
        self.done_memory[index] = float(done)
        self.source_memory[index] = source
        self.priority_memory[index] = self.max_priority

        self.size = min(self.size + 1, self.max_size)

    def sample_transitions(self, batch_size):
        csum = torch.cumsum(self.priority_memory[:self.size], 0)
        val = torch.rand(size=(batch_size,), device=self.device)*csum[-1]
        self.batch = torch.searchsorted(csum, val).cpu().data.numpy()

        states = self.state_memory[self.batch]
        actions = self.action_memory[self.batch]
        rewards = self.reward_memory[self.batch]
        next_states = self.next_state_memory[self.batch]
        dones = self.done_memory[self.batch]
        sources = self.source_memory[self.batch]

        return states, actions, rewards, next_states, dones, sources
    
    def update_priority(self, priority):
        self.priority_memory[self.batch] = priority.reshape(-1).detach()
        self.max_priority = max(float(priority[:self.size].max().detach()), self.max_priority)
    
    def reset_max_priority(self):
        self.max_priority = float(self.priority_memory.max().detach())


