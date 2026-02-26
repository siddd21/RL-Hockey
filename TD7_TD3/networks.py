import torch
import torch.nn.functional as F 
import torch.nn as nn
import numpy as np
from torch import optim
from replayBuffer import ReplayBuffer

# Critic Network
class criticNetwork(nn.Module):
    def __init__(self, layer1_dims, layer2_dims, state_shape, action_shape, beta):
        super(criticNetwork, self).__init__()
        self.layer1_dims = layer1_dims
        self.layer2_dims = layer2_dims
        self.beta = beta
        self.state_shape = state_shape
        self.action_shape = action_shape
        action_dim = action_shape[0] if isinstance(action_shape, tuple) else action_shape
        self.model = nn.Sequential(nn.Linear(self.state_shape[0]+action_dim , self.layer1_dims),
                                   nn.ReLU(),
                                   nn.Linear(self.layer1_dims, self.layer2_dims),
                                   nn.ReLU(),
                                   nn.Linear(self.layer2_dims, 1))

        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        # elif torch.backends.mps.is_available():
        #     self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.to(self.device)

    def forward(self, state, action):
        return self.model(torch.cat([state, action], dim=1))
    

# Actor Network
class actorNetwork(nn.Module):
    def __init__(self, alpha, layer1_dims, layer2_dims, state_shape, action_shape, max_action):
        super().__init__()
        self.layer1_dims = layer1_dims
        self.layer2_dims = layer2_dims
        self.alpha = alpha
        self.state_shape = state_shape
        self.max_action = max_action
        self.action_shape = action_shape
        # self.register_buffer("max_action", torch.as_tensor(max_action, dtype=torch.float32))

        self.model = nn.Sequential(nn.Linear(self.state_shape[0], self.layer1_dims),
                                   nn.ReLU(),
                                   nn.Linear(self.layer1_dims, self.layer2_dims),
                                   nn.ReLU(),
                                   nn.Linear(self.layer2_dims, self.action_shape[0]),
                                   nn.Tanh())

        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        # elif torch.backends.mps.is_available():
        #     self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.to(self.device)

    def forward(self, state):
        # return self.model(state) * self.max_action
        return self.model(state) * self.max_action.to(state.device)