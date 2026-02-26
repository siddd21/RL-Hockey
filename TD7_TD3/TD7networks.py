import torch
import torch.nn.functional as F 
import torch.nn as nn
import numpy as np
from torch import optim
from replayBuffer import ReplayBuffer

# Helper functions
class AvgL1NormLayer(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return x / x.abs().mean(-1, keepdim=True).clamp(min=self.eps)


# Critic Network
class criticNetwork(nn.Module):
    def __init__(self, hidden_dim, state_shape, action_shape, zs_dim, activ=F.elu):
        super(criticNetwork, self).__init__()
        self.hidden_dim = hidden_dim
        self.zs_dim = zs_dim
        self.state_shape = state_shape
        self.action_shape = action_shape
        action_dim = action_shape[0] if isinstance(action_shape, tuple) else action_shape
        self.activ = activ

        self.l0 = nn.Linear(self.state_shape[0]+action_dim , self.hidden_dim)
        self.norm = AvgL1NormLayer()
        self.l1 = nn.Linear(self.hidden_dim + 2*self.zs_dim, self.hidden_dim)
        self.l2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, 1)

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.to(self.device)

    def forward(self, state, action, zs, zsa):
        sa = torch.cat([state, action], dim=1)
        emb  = torch.cat([zs, zsa], dim=1)

        q = self.norm(self.l0(sa))
        q = torch.cat([q, emb], dim=1)

        q = self.activ(self.l1(q))
        q = self.activ(self.l2(q))
        return self.out(q)
    

# Actor Network
class actorNetwork(nn.Module):
    def __init__(self, hidden_dims, state_shape, action_shape, max_action, zs_dim, activ=F.relu):
        super(actorNetwork, self).__init__()
        self.hidden_dims = hidden_dims
        self.zs_dim = zs_dim
        self.state_shape = state_shape
        self.max_action = max_action
        self.action_shape = action_shape
        self.activ = activ

        self.l0 = nn.Linear(state_shape[0], hidden_dims)
        self.norm = AvgL1NormLayer()
        self.l1 = nn.Linear(hidden_dims+zs_dim, hidden_dims)
        self.l2 = nn.Linear(hidden_dims, hidden_dims)
        self.l3 = nn.Linear(hidden_dims, action_shape[0])

        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.to(self.device)

    def forward(self, state, zs):
        a = self.norm(self.l0(state))
        a = torch.cat([a, zs], dim=1)
        a = self.activ(self.l1(a))
        a = self.activ(self.l2(a))
        a = self.l3(a)
        return torch.tanh(a)

class encoder(nn.Module):
    def __init__(self, state_shape, action_shape, state_encode_dim=256, hidden_dim=256, activ = F.elu):
        super(encoder, self).__init__()
        self.state_encode_dim = state_encode_dim
        self.hidden_dim = hidden_dim
        action_dim = action_shape[0] if isinstance(action_shape, tuple) else action_shape
        self.activ = activ

        # state encoder
        self.zs1 = nn.Linear(state_shape[0], hidden_dim)
        self.zs2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = AvgL1NormLayer()
        self.zs3 = nn.Linear(hidden_dim, state_encode_dim)

        # state-action encoder
        self.zsa1 = nn.Linear(state_encode_dim+action_dim, hidden_dim)
        self.zsa2 = nn.Linear(hidden_dim, hidden_dim)
        self.zsa3 = nn.Linear(hidden_dim, state_encode_dim)

    def state_encoder(self, state):
        zs = self.activ(self.zs1(state))
        zs = self.activ(self.zs2(zs))
        zs = self.norm(self.zs3(zs))
        return zs
    
    def state_action_encoder(self, zs, action):
        zsa = torch.cat([zs, action], dim=1)
        zsa = self.activ(self.zsa1(zsa))
        zsa = self.activ(self.zsa2(zsa))
        zsa = self.zsa3(zsa)
        return zsa