import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from networks import actorNetwork, criticNetwork
from replayBuffer import ReplayBuffer
from PinkNoise.sb3 import PinkActionNoise, ColoredActionNoise


class TD3Agent:
    def __init__(self, state_shape, action_shape, env, max_episode_steps, hp, noise_type=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.hp = hp

        action_dim = action_shape[0] if isinstance(action_shape, tuple) else int(action_shape)
        env_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        env_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)

        if env_high.shape[0] < action_dim:
            raise ValueError(
                f"Env action dim ({env_high.shape[0]}) < agent action dim ({action_dim})"
            )

        agent_high = env_high[:action_dim]
        agent_low = env_low[:action_dim]

        self.max_action = torch.tensor(agent_high,
                                       dtype=torch.float32,
                                       device=self.device)
        self.min_action = torch.tensor(agent_low,
                                       dtype=torch.float32,
                                       device=self.device)
        
        self.max_action_np = agent_high
        self.min_action_np = agent_low

        self.gamma = hp["gamma"]
        self.tau = hp["tau"]

        self.memory = ReplayBuffer(hp["buffer_size"], state_shape, action_shape)

        self.batch_size = hp["batch_size"]
        self.learn_step_cntr = 0
        self.time_step = 0
        self.warmup = hp["warmup"]
        self.update_actor_iter = hp["update_actor_interval"]
        self.noise_sigma = hp["exploration_noise"]
        self.target_noise_std = hp["target_policy_noise"]
        self.target_noise_clip = hp["target_noise_clip"]
        self.max_episode_steps = max_episode_steps
        self.action_shape = (action_dim,)
        
        self.rng = np.random.default_rng(hp["seed"])
        if noise_type is None:
            self.noise_type = hp["noise_type"]
        else:
            self.noise_type = noise_type
        if self.noise_type == "pink":
            self.action_noise = PinkActionNoise(
                sigma=self.noise_sigma,
                seq_len=self.max_episode_steps,
                action_dim=self.action_shape[0],
                rng=self.rng
            )
        elif self.noise_type == "brown":
            self.action_noise = ColoredActionNoise(
                beta=2,
                sigma=self.noise_sigma,
                seq_len=self.max_episode_steps,
                action_dim=self.action_shape[0],
                rng=self.rng
            )
        else:
            self.action_noise = None
        # networks 
        self.critic1 = criticNetwork(hp["layer1_size"], hp["layer2_size"], state_shape,
            action_shape, hp["beta"]).to(self.device)

        self.critic2 = criticNetwork(hp["layer1_size"], hp["layer2_size"], state_shape,
            action_shape, hp["beta"]).to(self.device)

        self.actor = actorNetwork(hp["alpha"], hp["layer1_size"], hp["layer2_size"], state_shape,
            action_shape, self.max_action).to(self.device)

        # targets
        self.target_critic1 = criticNetwork(hp["layer1_size"], hp["layer2_size"], state_shape,
            action_shape, hp["beta"]).to(self.device)

        self.target_critic2 = criticNetwork(hp["layer1_size"], hp["layer2_size"], state_shape,
            action_shape, hp["beta"]).to(self.device)

        self.target_actor = actorNetwork(hp["alpha"], hp["layer1_size"], hp["layer2_size"],
            state_shape, action_shape, self.max_action).to(self.device)

        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())
        
        # optimizers 
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=hp["alpha"])
        self.critic1_optimizer = optim.Adam(self.critic1.parameters(), lr=hp["beta"])
        self.critic2_optimizer = optim.Adam(self.critic2.parameters(), lr=hp["beta"])

    def choose_action(self, state, evaluate=False):
        if not evaluate and self.time_step < self.warmup:
            action = self.rng.uniform(
                self.min_action_np,
                self.max_action_np
            ).astype(np.float32)

            self.time_step += 1
            return action

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            action_t = self.actor(state_t)

        action = action_t.squeeze(0).cpu().numpy()  # shape (action_dim,)

        if not evaluate:
            if self.noise_type in ("pink", "brown"):
                noise = self.action_noise()
                noise = np.asarray(noise, dtype=np.float32).reshape(action.shape)
                action += noise
            else:
                action += self.rng.normal(0.0, self.noise_sigma, size=action.shape).astype(np.float32)

        action = np.clip(action, self.min_action_np, self.max_action_np)
        self.time_step += 1
        return action

    def remember(self, state, action, reward, new_state, done, source=1):
        self.memory.add_transition(state, action, reward, new_state, done, source)

    def tau_update(self, net, target_net):
        for p, tp in zip(net.parameters(), target_net.parameters()):
            tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

    def learn(self):
        if self.memory.size < self.batch_size:
            return

        state, action, reward, next_state, done, source = \
            self.memory.sample_transitions(self.batch_size)

        state = torch.tensor(state, dtype=torch.float32).to(self.device)
        action = torch.tensor(action, dtype=torch.float32).to(self.device)
        reward = torch.tensor(reward, dtype=torch.float32).to(self.device)
        next_state = torch.tensor(next_state, dtype=torch.float32).to(self.device)
        done = torch.tensor(done, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            target_action = self.target_actor(next_state)

            noise = torch.randn_like(target_action) * self.target_noise_std
            noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)

            target_action = (target_action + noise).clamp(self.min_action, self.max_action)

        q1_target = self.target_critic1(next_state, target_action)
        q2_target = self.target_critic2(next_state, target_action)

        q_target_min = torch.min(q1_target, q2_target).detach()

        reward = reward.view(-1, 1)
        done = done.view(-1, 1)

        target = reward + self.gamma * (1 - done) * q_target_min

        q1 = self.critic1(state, action)
        q2 = self.critic2(state, action)

        self.critic1_optimizer.zero_grad()
        self.critic2_optimizer.zero_grad()

        critic1_loss = F.mse_loss(target, q1)
        critic2_loss = F.mse_loss(target, q2)

        critic1_loss.backward()
        critic2_loss.backward()

        self.critic1_optimizer.step()
        self.critic2_optimizer.step()

        self.learn_step_cntr += 1
        
        actor_loss_val = None

        if self.learn_step_cntr % self.update_actor_iter != 0:
            return

        # actor update 
        self.actor_optimizer.zero_grad()
        actor_loss = -self.critic1(state, self.actor(state)).mean()
        actor_loss.backward()
        self.actor_optimizer.step()
        actor_loss_val = float(actor_loss.detach().cpu().item())

        # target update 
        self.tau_update(self.actor, self.target_actor)
        self.tau_update(self.critic1, self.target_critic1)
        self.tau_update(self.critic2, self.target_critic2)


        return {
            "critic1_loss": float(critic1_loss.detach().cpu().item()),
            "critic2_loss": float(critic2_loss.detach().cpu().item()),
            "actor_loss": actor_loss_val,
        }

    def save_models(self, save_dir="checkpoints"):
        os.makedirs(save_dir, exist_ok=True)

        torch.save(self.actor.state_dict(), os.path.join(save_dir, "actor.pth"))
        torch.save(self.target_actor.state_dict(), os.path.join(save_dir, "target_actor.pth"))
        torch.save(self.critic1.state_dict(), os.path.join(save_dir, "critic1.pth"))
        torch.save(self.critic2.state_dict(), os.path.join(save_dir, "critic2.pth"))
        torch.save(self.target_critic1.state_dict(), os.path.join(save_dir, "target_critic1.pth"))
        torch.save(self.target_critic2.state_dict(), os.path.join(save_dir, "target_critic2.pth"))


    def load_models(self, load_dir="checkpoints"):
        self.actor.load_state_dict(torch.load(os.path.join(load_dir, "actor.pth"), map_location=self.device))
        self.target_actor.load_state_dict(torch.load(os.path.join(load_dir, "target_actor.pth"), map_location=self.device))
        self.critic1.load_state_dict(torch.load(os.path.join(load_dir, "critic1.pth"), map_location=self.device))
        self.critic2.load_state_dict(torch.load(os.path.join(load_dir, "critic2.pth"), map_location=self.device))
        self.target_critic1.load_state_dict(torch.load(os.path.join(load_dir, "target_critic1.pth"), map_location=self.device))
        self.target_critic2.load_state_dict(torch.load(os.path.join(load_dir, "target_critic2.pth"), map_location=self.device))