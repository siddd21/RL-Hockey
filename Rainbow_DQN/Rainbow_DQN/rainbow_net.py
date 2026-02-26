# rainbow_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.noisy import NoisyLinear

class RainbowDuelingC51(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, n_atoms: int = 51, hidden: int = 512):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.n_atoms = n_atoms

        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

        self.V = NoisyLinear(hidden, n_atoms)                
        self.A = NoisyLinear(hidden, n_actions * n_atoms)     

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        v = self.V(x).view(-1, 1, self.n_atoms)  
        a = self.A(x).view(-1, self.n_actions, self.n_atoms)  

        logits = v + (a - a.mean(dim=1, keepdim=True))  
        return logits

    def dist(self, x):
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        probs = probs.clamp(min=1e-6) 
        return probs

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()