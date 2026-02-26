import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.noisy import NoisyLinear
from utils.per_buffer import PrioritizedReplayBuffer
from utils.nstep import NStepAdder


class RainbowDuelingNoC51(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 512):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)

        self.V = NoisyLinear(hidden, 1)
        self.A = NoisyLinear(hidden, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        v = self.V(x)
        a = self.A(x)
        q = v + (a - a.mean(dim=1, keepdim=True))
        return q

    def reset_noise(self):
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()


class RainbowAgentNoC51:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        device=None,
        gamma: float = 0.95,
        lr: float = 0.0001,
        n_atoms: int = 51,
        v_min: float = -15.0,
        v_max: float = 15.0,
        n_steps: int = 3,
        buffer_size: int = 1_000_000,
        batch_size: int = 256,
        per_alpha: float = 0.5,
        per_beta: float = 0.4,
        per_beta_inc: float = 1e-6,
        target_update_freq: int = 1000,
        use_soft_update: bool = False,
        tau: float = 0.005,
        grad_clip: float = 10.0,
    ):
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)

        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.gamma = float(gamma)
        self.lr = float(lr)
        self.n_atoms = int(n_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)

        self.n_steps = int(n_steps)
        self.gamma_n = self.gamma ** self.n_steps

        self.batch_size = int(batch_size)
        self.memory = PrioritizedReplayBuffer(
            capacity=buffer_size,
            obs_shape=(self.obs_dim,),
            alpha=per_alpha,
            beta=per_beta,
            beta_increment=per_beta_inc,
        )
        self.nstep = NStepAdder(n=self.n_steps, gamma=self.gamma, replay_buffer=self.memory)

        self.q_eval = RainbowDuelingNoC51(self.obs_dim, self.n_actions, hidden=512).to(self.device)
        self.q_next = RainbowDuelingNoC51(self.obs_dim, self.n_actions, hidden=512).to(self.device)
        self.q_next.load_state_dict(self.q_eval.state_dict())
        self.q_next.eval()

        self.optim = torch.optim.Adam(self.q_eval.parameters(), lr=self.lr)

        self.target_update_freq = int(target_update_freq)
        self.use_soft_update = bool(use_soft_update)
        self.tau = float(tau)
        self.learn_step = 0

        self.grad_clip = float(grad_clip)

    def store_step(self, s, a, r, s2, done: bool):
        self.nstep.push(s, a, r, s2, done)

    def on_episode_reset(self):
        self.nstep.reset()

    @torch.no_grad()
    def act(self, obs, eval_mode: bool = False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        if eval_mode:
            self.q_eval.eval()
        else:
            self.q_eval.train()
            self.q_eval.reset_noise()

        q = self.q_eval(obs_t)
        action = int(q.argmax(dim=1).item())
        return action

    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return None

        self.q_eval.train()
        self.q_eval.reset_noise()
        self.q_next.reset_noise()

        states, actions, rewards, next_states, dones, idxs, isw = self.memory.sample_buffer(self.batch_size)

        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        isw = torch.as_tensor(isw, dtype=torch.float32, device=self.device)

        q_pred_all = self.q_eval(states)
        q_pred = q_pred_all.gather(1, actions.view(-1, 1)).squeeze(1)

        with torch.no_grad():
            next_q_online = self.q_eval(next_states)
            a_star = next_q_online.argmax(dim=1)

            next_q_target_all = self.q_next(next_states)
            next_q = next_q_target_all.gather(1, a_star.view(-1, 1)).squeeze(1)

            q_target = rewards + (1.0 - dones) * self.gamma_n * next_q

        td_err = q_target - q_pred
        per_sample_loss = F.smooth_l1_loss(q_pred, q_target, reduction="none")
        loss = (isw * per_sample_loss).mean()

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_eval.parameters(), self.grad_clip)
        self.optim.step()

        self.memory.update_priorities(idxs, td_err.abs().detach().cpu().numpy())

        self.learn_step += 1
        if self.use_soft_update:
            with torch.no_grad():
                for p, tp in zip(self.q_eval.parameters(), self.q_next.parameters()):
                    tp.data.mul_(1.0 - self.tau)
                    tp.data.add_(self.tau * p.data)
        else:
            if self.learn_step % self.target_update_freq == 0:
                self.q_next.load_state_dict(self.q_eval.state_dict())

        return float(loss.item())

    def save(self, ckpt_dir: str, step: int):
        os.makedirs(ckpt_dir, exist_ok=True)
        path = os.path.join(ckpt_dir, f"rainbow_noc51_step_{step}.pt")
        torch.save(
            {
                "q_eval": self.q_eval.state_dict(),
                "q_next": self.q_next.state_dict(),
                "step": step,
            },
            path,
        )
        return path

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.q_eval.load_state_dict(ckpt["q_eval"])
        self.q_next.load_state_dict(ckpt["q_next"])
        self.q_next.eval()
        self.learn_step = int(ckpt.get("step", 0))


class RainbowAgent(RainbowAgentNoC51):
    pass
