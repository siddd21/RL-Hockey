import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import memory as mem
import wandb

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, max_action, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mean = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)
        self.max_action = max_action

    def forward(self, state):
        x = self.net(state)
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        std = log_std.exp()
        return mean, std

    def sample(self, state):
        mean, std = self.forward(state)
        normal = torch.distributions.Normal(mean, std)
        z = normal.rsample()
        action = torch.tanh(z)
        log_prob = normal.log_prob(z) - torch.log(1 - action.pow(2) + 1e-7)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action * self.max_action, log_prob


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class SACAgent:
    def __init__(self, conf, obs_dim, act_dim, max_action):
        self.device = torch.device(conf.device)

        self.actor = Actor(obs_dim, act_dim, max_action).to(self.device)
        self.critic = Critic(obs_dim, act_dim).to(self.device)
        self.critic_target = Critic(obs_dim, act_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=conf.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=conf.lr)

        init_alpha = getattr(conf, "init_alpha", getattr(conf, "alpha", 0.2))
        self.log_alpha = torch.tensor(
            np.log(init_alpha), device=self.device, dtype=torch.float32, requires_grad=True
        )
        alpha_lr = getattr(conf, "alpha_lr", conf.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.target_entropy = getattr(conf, "target_entropy", -float(act_dim))

        self.replay_buffer = mem.Memory(max_size=conf.buffer_size)
        self.batch_size = conf.batch_size
        self.gamma = conf.gamma
        self.tau = conf.tau

    @property
    def alpha(self):
        # always positive
        return self.log_alpha.exp()

    def store_transition(self, transition):
        self.replay_buffer.add_transition(transition)

    def act(self, obs, deterministic=False):
        obs = torch.FloatTensor(obs).to(self.device).unsqueeze(0)
        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor.forward(obs)
                action = torch.tanh(mean) * self.actor.max_action
            else:
                action, _ = self.actor.sample(obs)
        return action[0].cpu().numpy()

    def load(self, checkpoint_path, device):
        self.actor.load_state_dict(torch.load(f"{checkpoint_path}/actor.pth"))
        self.actor.to(torch.device(device))
        self.critic.load_state_dict(torch.load(f"{checkpoint_path}/critic.pth"))
        self.critic.to(torch.device(device))
        return self
    
    def train(self):
        detach_loss = lambda x: x.item()
        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.device, batch=self.batch_size
        )

        # Critic loss
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_states)
            q1_target, q2_target = self.critic_target(next_states, next_actions)
            min_q_target = torch.min(q1_target, q2_target) - self.alpha * next_log_probs
            target_q = rewards + self.gamma * (1 - dones) * min_q_target[..., 0]

        q1, q2 = self.critic(states, actions)
        ## Ccheck shape?
        assert q1[..., 0].shape == target_q.shape, (q1[..., 0].shape, target_q.shape)
        critic_loss = F.mse_loss(q1[..., 0], target_q) + F.mse_loss(q2[..., 0], target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor loss
        actions_pi, log_probs = self.actor.sample(states)
        q1_pi, q2_pi = self.critic(states, actions_pi)
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha * log_probs - min_q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
    
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        total_loss = critic_loss + actor_loss
        wandb.log({
            "Critic Loss": detach_loss(critic_loss),
            "Actor Loss": detach_loss(actor_loss),
            "Alpha Loss": detach_loss(alpha_loss),
            "Alpha": detach_loss(self.alpha),
            "Log prob": detach_loss(log_probs.mean()),
            "Q": detach_loss(min_q_pi.mean()),
            "Total Loss": detach_loss(total_loss),
            "Entropy": (-log_probs).mean(),
            "Target Entropy": self.target_entropy,
        })
        return total_loss