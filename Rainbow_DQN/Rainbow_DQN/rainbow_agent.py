# rainbow_agent.py
import os
import numpy as np
import torch
import torch.nn.functional as F

from utils.per_buffer import PrioritizedReplayBuffer
from utils.nstep import NStepAdder
from Rainbow_DQN.rainbow_net import RainbowDuelingC51

class RainbowAgent:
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
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.gamma= float(gamma)
        self.lr= float(lr)
        self.n_atoms= int(n_atoms)
        self.v_min= float(v_min)
        self.v_max= float(v_max)
        
        self.delta_z= (self.v_max - self.v_min) / (self.n_atoms - 1)
        self.support= torch.linspace(self.v_min, self.v_max, self.n_atoms, device=self.device) 

        self.n_steps= int(n_steps)
        self.gamma_n= self.gamma ** self.n_steps

        self.batch_size= int(batch_size)
        self.memory= PrioritizedReplayBuffer(
            capacity=buffer_size,
            obs_shape=(obs_dim,),
            alpha=per_alpha,
            beta=per_beta,
            beta_increment=per_beta_inc,
        )
        self.nstep= NStepAdder(n=self.n_steps, gamma=self.gamma, replay_buffer=self.memory)

        self.q_eval= RainbowDuelingC51(obs_dim, n_actions, n_atoms=self.n_atoms, hidden=512).to(self.device)
        self.q_next= RainbowDuelingC51(obs_dim, n_actions, n_atoms=self.n_atoms, hidden=512).to(self.device)
        self.q_next.load_state_dict(self.q_eval.state_dict())
        self.q_next.eval()

        self.optim= torch.optim.Adam(self.q_eval.parameters(), lr=self.lr)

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

        dist = self.q_eval.dist(obs_t) 
        q = (dist * self.support.view(1, 1, -1)).sum(dim=-1) 
        action = int(q.argmax(dim=1).item())
        return action

    def _project_distribution(self, rewards, dones, next_dist):
        B = rewards.size(0)
        support = self.support 
        delta_z = self.delta_z

        Tz = rewards.unsqueeze(1) + (1.0 - dones.unsqueeze(1)) * self.gamma_n * support.view(1, -1)
        Tz = Tz.clamp(self.v_min, self.v_max)

        b = (Tz - self.v_min) / delta_z
        l = b.floor().long()
        u = b.ceil().long()

        l = l.clamp(0, self.n_atoms - 1)
        u = u.clamp(0, self.n_atoms - 1)

        m = torch.zeros(B, self.n_atoms, device=self.device)

        offset = (torch.arange(B, device=self.device) * self.n_atoms).unsqueeze(1)  # (B,1)

        next_dist_flat = next_dist.view(-1) 
        l_idx = (l + offset).view(-1)
        u_idx = (u + offset).view(-1)

        b_flat = b.view(-1).float()
        l_flat = l.view(-1).float()
        u_flat = u.view(-1).float()

        m_flat = m.view(-1)
        eq_mask = (l_idx == u_idx)

        m_flat.index_add_(0, l_idx[~eq_mask], next_dist_flat[~eq_mask] * (u_flat[~eq_mask] - b_flat[~eq_mask]))
        m_flat.index_add_(0, u_idx[~eq_mask], next_dist_flat[~eq_mask] * (b_flat[~eq_mask] - l_flat[~eq_mask]))

        m_flat.index_add_(0, l_idx[eq_mask], next_dist_flat[eq_mask])

        m = m_flat.view(B, self.n_atoms)
        return m

    def learn(self):
        if self.memory.mem_cntr < self.batch_size:
            return None

        self.q_eval.train()
        self.q_eval.reset_noise()
        self.q_next.reset_noise()  

        states, actions, rewards, next_states, dones, idxs, isw = self.memory.sample_buffer(self.batch_size)

        states= torch.as_tensor(states, dtype=torch.float32, device=self.device)         
        next_states= torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        actions= torch.as_tensor(actions, dtype=torch.long, device=self.device)           
        rewards= torch.as_tensor(rewards, dtype=torch.float32, device=self.device)        
        dones= torch.as_tensor(dones, dtype=torch.float32, device=self.device)          
        isw= torch.as_tensor(isw, dtype=torch.float32, device=self.device)           

        dist_all= self.q_eval.dist(states)  
        dist_a= dist_all.gather(1, actions.view(-1, 1, 1).expand(-1, 1, self.n_atoms)).squeeze(1)  

        with torch.no_grad():
            next_dist_online = self.q_eval.dist(next_states)  
            next_q_online = (next_dist_online * self.support.view(1, 1, -1)).sum(dim=-1)  
            a_star = next_q_online.argmax(dim=1)  
            
            next_dist_target = self.q_next.dist(next_states)  
            next_dist = next_dist_target.gather(
                1, a_star.view(-1, 1, 1).expand(-1, 1, self.n_atoms)
            ).squeeze(1)  

            m = self._project_distribution(rewards, dones, next_dist)  

        log_p = torch.log(dist_a) 
        per_sample_loss = -(m * log_p).sum(dim=1) 

        loss = (isw * per_sample_loss).mean()

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_eval.parameters(), self.grad_clip)
        self.optim.step()

        with torch.no_grad():
            q_pred = (dist_a * self.support.view(1, -1)).sum(dim=1)  
            q_tgt  = (m      * self.support.view(1, -1)).sum(dim=1) 
            td_err = (q_tgt - q_pred).abs().detach().cpu().numpy()
        self.memory.update_priorities(idxs, td_err)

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
        path = os.path.join(ckpt_dir, f"rainbow_step_{step}.pt")
        torch.save({
            "q_eval": self.q_eval.state_dict(),
            "q_next": self.q_next.state_dict(),
            "step": step,
        }, path)
        return path

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.q_eval.load_state_dict(ckpt["q_eval"])
        self.q_next.load_state_dict(ckpt["q_next"])
        self.q_next.eval()
        self.learn_step = int(ckpt.get("step", 0))